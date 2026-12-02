"""analysis: the data analysis of an event's camera motion, as its own product, to run (again) at any time after
prepare while the videos are at hand

  eqcam analyze --out RUN [--videos DIR] [--arrivals]

The vibration of each camera with shaking and of the objects in its view (eqcam.vibration: vibration.html,
vibration_summary.png, per camera vibration.png/.json/.npz), a table of it (vibration.csv), and with arrivals the P
and S picks and the data export (eqcam.arrivals, frozen: arrivals.html, vibration_data/). The survey map (map.html),
if made, is refreshed to link the figures. The videos are read where prepare found them, or by name in --videos.
"""

import csv
import json
import os

from .report import map_html, merge
from .vibration import vibration

FIELDS = ['camera_id', 'name', 'lat', 'lon', 'distance_km', 'video_fps', 'frequency_hz', 'concentration', 'peak_px',
          'rms_px', 'roll_rms_mrad', 'impulsive', 'kicks_per_s', 'mount_frequency_hz', 'mount_resonant', 'objects',
          'object_frequencies_hz', 'arrival_quality', 'p_s', 's_s', 'stream_delay_s', 'stream_delay_rough_s']


def locate_videos(rows, videos):
    """Point each camera's video to the file of the same name in the folder videos, where it exists; returns the
    cameras with shaking whose video cannot be found"""
    missing = []
    for r in rows:
        if not r.get('video'):
            continue
        if videos:
            p = os.path.join(videos, os.path.basename(r['video']))
            if os.path.exists(p):
                r['video'] = os.path.abspath(p)
        if r.get('shaking_detected') and not os.path.exists(r['video']):
            missing.append(r['camera_id'])
    return missing


def table(rows, out):
    with open(os.path.join(out, 'vibration.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in rows:
            v = r.get('vibration')
            if not v:
                continue
            cam, mount, arr = v.get('camera') or {}, r.get('mount') or {}, r.get('arrivals') or {}
            lin = cam.get('linearity') or {}
            vals = dict(r, video_fps=v.get('fps'), frequency_hz=cam.get('frequency_hz'),
                        concentration=cam.get('concentration'), peak_px=cam.get('peak_px'), rms_px=cam.get('rms_px'),
                        roll_rms_mrad=cam.get('roll_rms_mrad'), impulsive=lin.get('impulsive'),
                        kicks_per_s=lin.get('kicks_per_s'), mount_frequency_hz=mount.get('frequency_hz'),
                        mount_resonant=mount.get('resonant'), objects=len(v.get('objects') or []),
                        object_frequencies_hz=' '.join(str(o['frequency_hz']) for o in v.get('objects') or []
                                                       if o.get('frequency_hz') is not None),
                        arrival_quality=arr.get('quality'), p_s=arr.get('p_s'), s_s=arr.get('s_s'),
                        stream_delay_s=arr.get('delay_s_s'))
            w.writerow(['' if vals.get(k) is None else vals[k] for k in FIELDS])


def analyze(out, arrivals=False, only=None, videos=None, stages=('final', 'review', 'screen')):
    """The vibration (and with arrivals, the P and S picks) of the cameras of a prepared run; the survey map, if
    made, refreshed with the links"""
    with open(os.path.join(out, 'event.json')) as f:
        event = json.load(f)
    rows = merge(out, stages)
    if only:
        rows = [r for r in rows if r['camera_id'] in set(only)]
    missing = locate_videos(rows, videos)
    if missing:
        print(f"analyze: no video for {len(missing)} cameras with shaking ({', '.join(missing[:10])}"
              f"{', ...' if len(missing) > 10 else ''}); give --videos")
    vibration(out, rows, event, arrivals=arrivals)
    table(rows, out)
    print(f'-> {out}/vibration.csv')
    if os.path.exists(os.path.join(out, 'map.html')):
        map_html(merge(out, stages), event, out)
        print(f'survey map refreshed with the links -> {out}/map.html')
    return rows
