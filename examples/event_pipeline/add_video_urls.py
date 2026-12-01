#!/usr/bin/env python3
"""add_video_urls.py <event folder> <base>: the video_url of every camera, <base>/<event_id>/labeled/<file>, in the
run's metrics.json (read by eqcam report) and in videos.csv. <event folder> holds videos.csv and run/ (the --out of
prepare); the web folder must serve the videos under the same file names. Python 3 standard library only."""
import csv
import json
import sys
from pathlib import Path
from urllib.parse import quote

folder, base = Path(sys.argv[1]), sys.argv[2].rstrip('/')
eid = json.load(open(folder / 'run' / 'event.json'))['event_id']


def url(video):
    return f'{base}/{quote(eid)}/labeled/{quote(Path(video).name)}'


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
print(f"{eid}: {sum(1 for c in m if c.get('video_url'))} video links")
