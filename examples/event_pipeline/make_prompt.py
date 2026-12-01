#!/usr/bin/env python3
"""The prompt for the review of one prepared event by Claude Code (review_session.sh): the cameras of the chosen
priorities that have a tile, split into three lists for parallel subagents, the eqcam review instructions and the
conventions. Exits with 3 (no prompt) for an event below --min-mag or listed in --skip.

usage: make_prompt.py <run> --out prompts/<event_id>.md [--min-mag 4.0] [--priority high] [--tz America/Los_Angeles]
                      [--mainshock 2026-01-01T00:00:00Z] [--skip skip_events.txt] [--context notes.txt]
                      [--validate "python -m eqcam.cli validate"]
<run> is the --out folder of eqcam prepare (event.json, tasks.json). Python 3 standard library only.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def utc(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--min-mag', type=float, default=0.0, help='no review below this magnitude (event.json)')
    ap.add_argument('--priority', default='high', help='the priorities reviewed, e.g. "high normal" (default high)')
    ap.add_argument('--tz', default='UTC', help='time zone of the local time in the prompt (default UTC)')
    ap.add_argument('--mainshock', default='', help='UTC time of the mainshock: later events are called aftershocks')
    ap.add_argument('--skip', type=Path, help='a file of event ids not to review (one per line)')
    ap.add_argument('--context', type=Path, help='a text file of notes added to the conventions (e.g., a fire '
                    'seen after the mainshock, a camera whose stream lags more)')
    ap.add_argument('--validate', default='eqcam validate', help='the validate command the reviewers may run')
    a = ap.parse_args()
    run = a.run.resolve()
    ev = json.load(open(run / 'event.json'))
    eid = ev['event_id']
    if a.skip and a.skip.exists() and eid in a.skip.read_text().split():
        print(f'{eid}: in {a.skip}, not reviewed'); sys.exit(3)
    mag = ev.get('magnitude')
    if mag is not None and mag < a.min_mag:
        print(f'{eid}: M{mag} below {a.min_mag}, not reviewed'); sys.exit(3)
    tasks = json.load(open(run / 'tasks.json'))
    ids = [t['camera_id'] for t in tasks if t.get('priority') in a.priority.split() and t.get('tile')]
    if not ids:
        print(f'{eid}: no camera to review'); sys.exit(3)
    depth = ev.get('depth_km') or 10.0
    when = ''
    if ev.get('origin_utc'):
        t0 = utc(ev['origin_utc']); local = t0.astimezone(ZoneInfo(a.tz))
        light = 'daylight' if 7 <= local.hour < 17 else 'night or twilight'
        when = f"origin {ev['origin_utc']} = {local:%H:%M} local ({light})"
        if a.mainshock:
            dt = (t0 - utc(a.mainshock)).total_seconds()
            if dt > 60:
                when += f', an aftershock {dt / 3600:.1f} h after the mainshock of {a.mainshock}'
    lists = '\n'.join(f"  {k}: {' '.join(ids[i::3])}" for i, k in enumerate('ABC') if ids[i::3])
    context = ('\n- ' + a.context.read_text().strip().replace('\n', '\n  ')) if a.context and a.context.exists() else ''
    text = f"""Use the eqcam skill, step 2b (review in this session), for one prepared event. Do not run prepare or report.

Event: {ev.get('magnitude_type', '')} {mag} ({eid}), {ev.get('place', '')}, depth {depth:.1f} km, {when}.
{ev.get('note', '')}

Run folder: {run}
Instructions: SYSTEM_PROMPT and FINDINGS_SCHEMA in src/eqcam/schema.py of the eqcam repository (the working folder).
Event: run/event.json. Tasks: run/tasks.json (camera_id, name, view, distance_km, priority, tile, frames,
motion_plot, motion_text; paths relative to the run folder).

Review only these {len(ids)} cameras, split among parallel subagents (Agent tool), one list each; give each subagent
the run folder, the instructions path, steps 1-4 and the conventions below:
{lists}

For each camera:
1. Read cameras/<id>/tile.jpg (BEFORE, PEAK SHAKING, AFTER, LATEST or LATE SHAKING) and its motion_text. Read the full
   frames only when something is small or ambiguous, motion.png only when timing matters.
2. Write run/findings/review/<camera_id>.json with the Write tool (no scripts); get the time for reviewed_at with
   `date -u +%Y-%m-%dT%H:%M:%SZ`:
   {{"camera_id": "...", "stage": "review", "reviewed_by": "claude-code", "model": "<your model id>",
    "reviewed_at": "<UTC ISO time>", "latency_s": null, "usage": {{}}, "error": null,
    "findings": {{ ...exactly per FINDINGS_SCHEMA... }}}}
   Add "video_window_s": [start, end] (s of the video) when you located the shaking or an effect more precisely than
   motion_text.
3. Compare BEFORE with AFTER and LATEST; report only what is visible; "uncertain" rather than a guess; common false
   alarms (fog, low sun, glare, headlights, rain on the lens, steam, traffic dust, waves, motion blur, compression
   noise, a camera that panned). A running timer in a corner of the videos is not part of the scene. Intensity only
   from visible effects by the MMI rubric, never from image motion. People only as counts and actions.
4. people_boxes: a box around every person or close group in any of the four frames, in 0-1000 of the whole tile
   (x from left, y from top), close around each (eqcam adds a 10 % margin; do not box whole beaches or sidewalks);
   include small, distant and partly hidden people; box each frame's people where they are in that frame; [] if none.

Conventions:
- Timing: S arrives at about sqrt(distance_km^2 + {depth:.1f}^2)/3.7 s after the origin. Live streams lag: the shaking
  can appear several seconds after the predicted S (typically 4-10 s on webcam streams, 10-15 s on traffic-camera
  streams; some streams lag more). Motion within that lag counts as the earthquake; motion tens of seconds later does
  not (pan, zoom, traffic, waves, noise): say so, and mark a clean but late burst "uncertain". If the video starts
  after the shaking, say the camera missed it (shaking_visible "uncertain").
- Camera-mount vibration at the arrival: shaking_visible "yes", severity 1, no intensity from mount motion alone
  (mmi_kind "not constrained").
- mmi_kind "estimate" only from effects seen; "upper bound" where frames during the shaking could show effects but show
  none (e.g., people visibly carrying on); otherwise "not constrained" (also when no frame falls in the shaking window).
- A stream that is clearly not live (a replay: wrong daylight or sky, or a wrong date and time together):
  camera_status "unusable"; a wrong overlay clock alone on a live-looking stream: "ok", say so. Tour or preset cameras:
  "ok"; "moved" only when the view stays changed.
- Doubtful figures: box them (an extra box only blurs a little more).
- Smoke or fire already in BEFORE is not caused by this event: say so, smoke_or_dust or fire "yes" only if visible, and
  do not raise the severity for it.{context}

When all {len(ids)} are written, run exactly:
  {a.validate} --out {run} --stage review
and fix every problem it lists. Touch no other files. Finish with a compact table (camera_id, severity, confidence,
shaking_visible, mmi/kind, people boxes, one-line summary) and the details of any severity 2 or 3.
"""
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(f'{eid}: {len(ids)} cameras -> {a.out}')


if __name__ == '__main__':
    main()
