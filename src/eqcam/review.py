"""review: the findings of each camera from a vision-language backend, in parallel

Each record is written to OUT/findings/<stage>/<camera_id>.json:
  {camera_id, stage, reviewed_by, model, reviewed_at, latency_s, usage, error, findings}
where findings follows eqcam.schema.FINDINGS_SCHEMA. A person or a Claude Code session can write the same
records by hand (reviewed_by "claude-code"); eqcam validate checks them.

A second stage reviews only the cameras the first one flagged (escalate_from), e.g., a cheap model on every
camera, then a stronger one on those of severity 2 or more or of low confidence.

A backend with people_pass (qwen) also locates the people on each full frame (backend.people); those boxes,
mapped onto the tile, replace the review's people_boxes, and the record says how in people_pass.
"""

import datetime as dt
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

from .schema import user_text, validate


def findings_path(out, stage, camera_id):
    return os.path.join(out, 'findings', stage, f'{camera_id}.json')


def unmasked(out, rel):
    """The path of a prepared image (the tile or a frame, relative to out) with the people as filmed: once eqcam
    report has blurred them in place (eqcam.mask), the copy prepare made is in original/ next to it. A review must
    see the people (their reactions are findings, and its boxes replace the earlier ones); only what is published
    is blurred."""
    orig = os.path.join(out, os.path.dirname(rel), 'original', os.path.basename(rel))
    return orig if os.path.exists(orig) else os.path.join(out, rel)


def load_record(out, stage, camera_id):
    path = findings_path(out, stage, camera_id)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def flagged(record, min_severity=2):
    """Whether a reviewed camera needs a second look: severity at least min_severity, low confidence, or no
    usable findings"""
    if record is None:
        return False
    fd = record.get('findings')
    if not fd or record.get('error'):
        return True
    return fd.get('severity', 0) >= min_severity or fd.get('confidence') == 'low'


def select_tasks(out, stage, only=None, escalate_from=None, min_severity=2, overwrite=False):
    with open(os.path.join(out, 'tasks.json')) as f:
        tasks = json.load(f)
    tasks = [t for t in tasks if t.get('tile')]                  # no video, nothing to review
    if only:
        tasks = [t for t in tasks if t['camera_id'] in only]
    if escalate_from:
        tasks = [t for t in tasks if flagged(load_record(out, escalate_from, t['camera_id']), min_severity)]
    if not overwrite:
        tasks = [t for t in tasks if not os.path.exists(findings_path(out, stage, t['camera_id']))]
    return tasks


def frame_to_tile(box, place, tile_size):
    """A box (x0, y0, x1, y1), 0-1000 of a frame placed at place = [x0, y0, width, height] in the tile (pixels), as
    a people box 0-1000 of the tile, widened to whole units"""
    px, py, pw, ph = place
    w, h = tile_size
    x0, y0, x1, y1 = ((px + box[0] * pw / 1000) * 1000 / w, (py + box[1] * ph / 1000) * 1000 / h,
                      (px + box[2] * pw / 1000) * 1000 / w, (py + box[3] * ph / 1000) * 1000 / h)
    return dict(x_min=max(0, math.floor(x0)), y_min=max(0, math.floor(y0)),
                x_max=min(1000, math.ceil(x1)), y_max=min(1000, math.ceil(y1)))


def in_frame(box, place, tile_size):
    """Whether a people box (0-1000 of the tile) overlaps the frame placed at place in the tile"""
    px, py, pw, ph = place
    w, h = tile_size
    try:
        x0, y0, x1, y1 = (float(box[k]) for k in ('x_min', 'y_min', 'x_max', 'y_max'))
    except (KeyError, TypeError, ValueError):
        return False
    return (min(x0, x1) * w / 1000 < px + pw and max(x0, x1) * w / 1000 > px and
            min(y0, y1) * h / 1000 < py + ph and max(y0, y1) * h / 1000 > py)


def people_pass(backend, out, task, layout, findings):
    """Locate the people on each full frame (backend.people, in parallel) and put their boxes, mapped onto the
    tile, in findings['people_boxes'] in place of the review's; in a frame whose call failed or was cut off, the
    review's boxes over that frame are kept too. The summary for the record."""
    frames = task.get('frames') or {}
    if not frames or not layout or any(k not in layout for k in frames):
        return dict(error='no tile layout (a run prepared by an older eqcam): the review\'s people_boxes kept')
    with Image.open(unmasked(out, task['tile'])) as im:
        size = im.size

    def locate(key):
        with open(unmasked(out, frames[key]['file']), 'rb') as f:   # the frame as filmed
            return backend.people(f.read())
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(frames)) as pool:
        found = dict(zip(frames, pool.map(locate, frames)))
    review_boxes = findings.get('people_boxes') or []
    boxes, errors = [], {}
    for key, people in found.items():
        boxes += [frame_to_tile(b, layout[key], size) for b in people.boxes]
        if people.error:
            errors[key] = people.error
            boxes += [b for b in review_boxes if in_frame(b, layout[key], size) and b not in boxes]
    findings['people_boxes'] = boxes
    return dict(model=getattr(backend, 'model', None), latency_s=round(time.monotonic() - t0, 2),
                usage=dict(input_tokens=sum(p.usage.get('input_tokens', 0) for p in found.values()),
                           output_tokens=sum(p.usage.get('output_tokens', 0) for p in found.values())),
                boxes_per_frame={k: len(p.boxes) for k, p in found.items()}, errors=errors or None,
                review_boxes=review_boxes)


def people_status(passed, findings):
    """One line on the people pass of a camera"""
    if passed.get('error'):
        return passed['error']
    line = f"{len(findings.get('people_boxes') or [])} boxes from the frames"
    if passed.get('errors'):
        problems = '; '.join(sorted(set(passed['errors'].values())))
        line += f"; the review's boxes also kept in {', '.join(passed['errors'])} ({problems})"
    return line


def review_one(backend, out, stage, task, layout=None):
    with open(unmasked(out, task['tile']), 'rb') as f:              # not the blurred tile
        image = f.read()
    t0 = time.monotonic()
    result = backend.review(image, user_text(task))
    usage = dict(result.usage or {})
    passed = None
    if result.findings is not None and getattr(backend, 'people_pass', False):
        passed = people_pass(backend, out, task, layout, result.findings)
        for k, v in (passed.get('usage') or {}).items():           # the cost of the camera, both calls
            usage[k] = (usage.get(k) or 0) + v
    record = dict(camera_id=task['camera_id'], stage=stage, reviewed_by=backend.name, model=result.model,
                  reviewed_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                  latency_s=round(time.monotonic() - t0, 2), usage=usage, error=result.error,
                  findings=result.findings)
    if passed is not None:
        record['people_pass'] = passed
    if result.error and result.raw:
        record['raw'] = result.raw[:4000]
    path = findings_path(out, stage, task['camera_id'])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(record, f, indent=1)
    return record


def review(out, backend, stage='review', workers=8, only=None, escalate_from=None, min_severity=2,
           overwrite=False):
    """Review the cameras of OUT/tasks.json (high priority first) with backend; returns the records"""
    tasks = select_tasks(out, stage, only, escalate_from, min_severity, overwrite)
    print(f'{len(tasks)} cameras to review with {backend.name} ({getattr(backend, "model", "")}), stage {stage}'
          + ('; the people located on each full frame' if getattr(backend, 'people_pass', False) else ''))
    layouts = {}
    if getattr(backend, 'people_pass', False) and os.path.exists(os.path.join(out, 'metrics.json')):
        with open(os.path.join(out, 'metrics.json')) as f:
            layouts = {m['camera_id']: m.get('tile_layout') for m in json.load(f)}
    records, t0 = [], time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(review_one, backend, out, stage, t, layouts.get(t['camera_id'])): t for t in tasks}
        for k, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                r = future.result()
            except Exception as err:                          # noqa: BLE001 - one camera must not stop the rest
                r = dict(camera_id=task['camera_id'], stage=stage, error=f'{type(err).__name__}: {err}',
                         findings=None)
            records.append(r)
            fd = r.get('findings') or {}
            status = f"error: {r['error']}" if r.get('error') else f"severity {fd.get('severity')}: {fd.get('summary')}"
            if r.get('people_pass'):
                status += ' [people: ' + people_status(r['people_pass'], fd) + ']'
            print(f"[{k}/{len(tasks)}] {r['camera_id']}: {status}")
    tokens_in = sum((r.get('usage') or {}).get('input_tokens') or 0 for r in records)
    tokens_out = sum((r.get('usage') or {}).get('output_tokens') or 0 for r in records)
    print(f'{len(records)} reviewed in {time.monotonic() - t0:.1f} s; {tokens_in} input and {tokens_out} output tokens')
    return records


def validate_stage(out, stage):
    """The problems of every record of a stage (for records written by hand or in a Claude Code session)"""
    folder = os.path.join(out, 'findings', stage)
    problems = {}
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith('.json'):
            continue
        with open(os.path.join(folder, name)) as f:
            try:
                record = json.load(f)
            except json.JSONDecodeError as err:
                problems[name] = [f'not JSON: {err}']
                continue
        issues = [] if record.get('camera_id') == name[:-5] else ['camera_id does not match the file name']
        issues += validate(record.get('findings'))
        if issues:
            problems[name] = issues
    return problems
