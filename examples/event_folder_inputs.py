#!/usr/bin/env python3
"""eqcam inputs (videos.csv, event.json) from an event folder written by an alert-triggered video recorder.

The event folder (named by the event id, e.g., 20261128_1730_M5.1_EEW1795887030) holds:
  <event_id>_sites_map.txt     the cameras (number, site, lat, lon, distances, video file) and the epicenter, with
                               the USGS id and origin time when the event is in the catalog
  <event_id>_map_cameras.txt   optional: the view direction of each camera (Looks)
  labeled/<km>km_####_<site>_<camera>_<length>min_<height>p_<yyyymmdd_hhmmss>.mp4
                               the videos, with a running timer since the origin; #### = camera number (1###:
                               traffic cameras), <km> = epicentral distance, yyyymmdd_hhmmss = UTC of the first frame;
                               also accepted: ####_<km>km_..., and no <km> (older events)
The distance is the Epi_km of the sites map (the one in the file name is not used). The folder name may carry a suffix
after the event id (e.g., <event_id>_Commerce): the event id is taken from the <event_id>_sites_map.txt in it.

usage:
  python3 event_folder_inputs.py <event_folder> --out runs/<event_id> [--max-km 30] [--url-base URL] [--no-usgs]

Writes <out>/videos.csv (video = file name in <event_folder>/labeled, so prepare takes --videos
<event_folder>/labeled; one video per camera, the longest) and <out>/event.json (from the USGS catalog when the
event is in it, else from the alert). Python 3 standard library only.
"""
import argparse
import csv
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DIRS = {"N": "north", "NNE": "north-northeast", "NE": "northeast", "ENE": "east-northeast", "E": "east",
        "ESE": "east-southeast", "SE": "southeast", "SSE": "south-southeast", "S": "south",
        "SSW": "south-southwest", "SW": "southwest", "WSW": "west-southwest", "W": "west",
        "WNW": "west-northwest", "NW": "northwest", "NNW": "north-northwest"}
VIDEO = re.compile(r"(?:([\d.]+)km_)?(\d{4})_(?:([\d.]+)km_)?(.+)_([\d.]+)min_\d+p_(\d{8})_(\d{6})(?:_\d+)?\.mp4$")


def read_tables(folder, eid):
    sites, looks = {}, {}
    text = (folder / f"{eid}_sites_map.txt").read_text()
    for line in text.splitlines():
        m = re.match(r"\s+(\d{4})\s+(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([\d.]+)\s", line)
        if m:
            sites[m[1]] = (m[2], float(m[3]), float(m[4]), float(m[5]))
    cams = folder / f"{eid}_map_cameras.txt"
    if cams.exists():
        for line in cams.read_text().splitlines():
            m = re.match(r"(\d{4})\s+\S+\s+[-\d.]+\s+[-\d.]+\s+[\d.]+\s+[\d.]+\s+\d+\s+([NSEW]{1,3})\b", line)
            if m:
                looks[m[1]] = m[2]
    return text, sites, looks


def videos_csv(folder, eid, out, max_km, url_base):
    _, sites, looks = read_tables(folder, eid)
    best = {}  # camera id -> (minutes, row): one video per camera, the longest
    for f in sorted((folder / "labeled").glob("*.mp4")):
        m = VIDEO.match(f.name)
        if not m:
            print("skipped (name):", f.name, file=sys.stderr)
            continue
        km1, num, km2, label, minutes, d, t = m.groups()
        if num not in sites:
            print("skipped (not in sites_map):", f.name, file=sys.stderr)
            continue
        name, lat, lon, km = sites[num]
        if km > max_km:
            continue
        if num.startswith("1"):
            view = "Caltrans traffic camera, " + label.replace("Caltrans_", "").replace("_", " ")
        else:
            view = name.replace("HDOT_", "").replace("_", " ")
            if num in looks:
                view += f", looking {DIRS[looks[num]]}"
        row = dict(camera_id=num, name=name, lat=lat, lon=lon, video=f.name,
                   start_utc=f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}Z", view=view,
                   video_url=f"{url_base.rstrip('/')}/{f.name}" if url_base else "")
        if num in best:
            print(f"camera {num}: several videos, keeping the longest", file=sys.stderr)
        if num not in best or float(minutes) > best[num][0]:
            best[num] = (float(minutes), row)
    rows = [best[k][1] for k in sorted(best)]
    if not rows:
        sys.exit(f"no videos within {max_km} km in {folder / 'labeled'}")
    with open(out / "videos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cameras within {max_km} km -> {out / 'videos.csv'}")


def event_json(folder, eid, out, use_usgs):
    text, _, _ = read_tables(folder, eid)
    ev = {"event_id": eid}
    m = re.search(r"Epicenter ([-\d.]+), ([-\d.]+), depth ([\d.]+) km \(USGS (\w+), origin (\S+ \S+) UTC", text)
    usgs_id = None
    if m:
        usgs_id = m[4]
        ev.update(usgs_id=usgs_id, origin_utc=m[5].replace(" ", "T") + "Z", lat=float(m[1]), lon=float(m[2]),
                  depth_km=float(m[3]))
    alert_mag = re.search(r"_M([\d.]+)_", eid)[1]
    ev.update(magnitude=float(alert_mag), magnitude_type="", place="")
    if usgs_id and use_usgs:
        try:
            url = f"https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={usgs_id}&format=geojson"
            with urllib.request.urlopen(url, timeout=30) as r:
                j = json.load(r)
            p, (lon, lat, depth) = j["properties"], j["geometry"]["coordinates"]
            t = datetime.fromtimestamp(p["time"] / 1000, timezone.utc)
            mtype = p["magType"][0].upper() + p["magType"][1:]  # mw -> Mw, ml -> Ml
            ev.update(origin_utc=t.isoformat(timespec="milliseconds").replace("+00:00", "Z"), lat=lat, lon=lon,
                      depth_km=depth, magnitude=round(p["mag"], 2), magnitude_type=mtype, place=p["place"],
                      url=p["url"])
            if f"{p['mag']:.1f}" != alert_mag:
                ev["note"] = (f"ShakeAlert first estimated M{alert_mag} (hence the event id); the catalog "
                              f"magnitude is {mtype} {p['mag']:.2f} ({p['status']}).")
        except Exception as exc:  # offline: keep the alert's values
            print("USGS lookup failed, using the alert:", exc, file=sys.stderr)
    ref = re.search(r"Reference time \(0\.00 s in the labeled videos\): (\S+ \S+) UTC", text)
    if ref:
        ev["note"] = (ev.get("note", "") + f" The timer in the labeled videos counts from {ref[1]} UTC.").strip()
    (out / "event.json").write_text(json.dumps(ev, indent=1) + "\n")
    print(f"event.json: M{ev['magnitude']} {ev.get('magnitude_type', '')} {ev.get('place', '')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event_folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-km", type=float, default=30.0, help="epicentral distance limit (default 30)")
    ap.add_argument("--url-base", default="", help="where the labeled videos are online (for video_url)")
    ap.add_argument("--no-usgs", action="store_true", help="do not look the event up in the USGS catalog")
    a = ap.parse_args()
    folder = a.event_folder.resolve()
    maps = sorted(folder.glob("*_sites_map.txt"))
    if len(maps) != 1:
        sys.exit(f"expected one <event_id>_sites_map.txt in {folder}, found {len(maps)}")
    eid = maps[0].name[:-len("_sites_map.txt")]
    a.out.mkdir(parents=True, exist_ok=True)
    videos_csv(folder, eid, a.out, a.max_km, a.url_base)
    event_json(folder, eid, a.out, not a.no_usgs)


if __name__ == "__main__":
    main()
