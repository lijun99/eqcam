#!/usr/bin/env python3
"""add_video_urls.py <event folder> <base> [<web folder>]: the video_url of every camera,
<base>/<event_id>/labeled/<file>, in the run's metrics.json (read by eqcam report) and in videos.csv. <event folder>
holds videos.csv and run/ (the --out of prepare).

With <web folder> (the local folder the web server serves at <base>, holding <event_id>/labeled/*.mp4), each video is
matched to the file of the web copy by its camera number and the rest of its name, so the two copies can place the
distance differently (<km>km_####_<rest> or ####_<km>km_<rest>). A camera without a web copy is linked under its own
file name (not valid until that file is on the web). Without <web folder>, the web copy must use the same file names.
Python 3 standard library only."""
import csv
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

folder, base = Path(sys.argv[1]), sys.argv[2].rstrip('/')
web_dir = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
eid = json.load(open(folder / 'run' / 'event.json'))['event_id']


def key(name):
    """(camera number, rest of the name) without the distance, or the name if it has no camera number."""
    m = re.match(r'(?:[\d.]+km_)?(\d{4})_(?:[\d.]+km_)?(.+)$', name)
    return (m[1], m[2]) if m else name


web = {}
if web_dir:
    labeled = web_dir / eid / 'labeled'
    if not labeled.is_dir():
        print(f'{eid}: no web copy in {labeled}; links under the processed names', file=sys.stderr)
    web = {key(p.name): p.name for p in sorted(labeled.glob('*.mp4'))} if labeled.is_dir() else {}
missing = set()


def url(video):
    name = Path(video).name
    if web_dir and key(name) not in web:
        missing.add(name)
    return f'{base}/{quote(eid)}/labeled/{quote(web.get(key(name), name))}'


m = json.loads((folder / 'run' / 'metrics.json').read_text())
for c in m:
    if c.get('video'):
        c['video_url'] = url(c['video'])
(folder / 'run' / 'metrics.json').write_text(json.dumps(m, indent=1))
rows = list(csv.DictReader(open(folder / 'videos.csv')))
for row in rows:
    row['video_url'] = url(row['video'])
with open(folder / 'videos.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
n = sum(1 for c in m if c.get('video_url'))
if web_dir:
    print(f'{eid}: {n} video links, {n - len(missing)} to the web copy; not in it (linked under their own names): '
          f'{", ".join(sorted(missing)) or "none"}')
else:
    print(f'{eid}: {n} video links')
