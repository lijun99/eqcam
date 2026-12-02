"""products: what an event's survey gives the shaking-map and response products (USGS, SCSN, CGS), in products/

  eqcam_dat.xml      ShakeMap 4 station data: the camera intensity estimates as macroseismic observations (network
                     INTENSITY), one per 1 km cell, each with its standard deviation (intensity_stddev)
  intensity.csv      every camera's intensity: estimate, upper bound or not constrained; the value and standard
  intensity.geojson  deviation given to ShakeMap, or why the camera was left out; the upper bounds are checks
                     (ShakeMap has no slot for a bound), to compare with the map's intensity at the camera
  impacts.geojson    the cameras that saw damage, fire, smoke, landslides, ground failure, water, outages or people
                     responding, and those that went dark or froze, with what and where, for responders and impact
                     products (PAGER, ground failure), which ShakeMap does not carry
  README.txt         the products and their caveats

The standard deviations are provisional until the camera intensities are validated against ShakeMap and DYFI over
events: a camera's estimate counts as one observer (SIGMA_BASE, as a single DYFI response), a range adds its width,
cameras in one cell are combined without lowering the standard deviation (their errors are correlated: the same
scene, the same model), and none goes below SIGMA_MIN (a DYFI cell of three responses). ShakeMap needs the standard
deviation: without it, an intensity counts as exact when other stations (DYFI) have one.
"""

import csv
import datetime as dt
import html
import json
import math
import os
from xml.etree import ElementTree as ET

from .schema import DETECTIONS

SIGMA_BASE = 1.0          # MMI units: one camera's estimate, like a single DYFI response (provisional)
SIGMA_MIN = 0.6           # never below a DYFI cell of three responses
MIN_CONFIDENCE = 20       # estimates with a lower mmi_confidence (0-100) are left out of the ShakeMap data
CELL_KM = 1.0             # the cells the cameras are combined in (as DYFI's 1 km cells)
ROMAN = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10, 'XI': 11,
         'XII': 12}
IMPACT_KEYS = [k for k in DETECTIONS]
PROBLEM_FLAGS = ('no_video', 'dark_at_the_end', 'frozen_at_the_end')
PROBLEM_STATUS = ('dark', 'frozen')


def parse_mmi(text):
    """An MMI range in Roman numerals ('V', 'IV-V', 'III–IV') as (low, high), or None"""
    if not text:
        return None
    parts = [p.strip().upper() for p in str(text).replace('–', '-').replace('—', '-').split('-') if p.strip()]
    try:
        values = [ROMAN[p] if p in ROMAN else float(p) for p in parts]
    except ValueError:
        return None
    return (min(values), max(values)) if values else None


def camera_intensity(r):
    """One camera's intensity for the products: kind, the range, the value and standard deviation of an estimate,
    and whether it goes to ShakeMap (or why not)"""
    fd = r.get('findings') or {}
    sh = fd.get('shaking') or {}
    kind = sh.get('mmi_kind') or ('not reviewed' if not fd else 'not constrained')
    conf = sh.get('mmi_confidence')
    rng = parse_mmi(sh.get('intensity_mmi'))
    out = dict(camera_id=r['camera_id'], name=r.get('name', ''), lat=r.get('lat'), lon=r.get('lon'),
               distance_km=r.get('distance_km'), mmi_kind=kind, intensity_mmi=sh.get('intensity_mmi') or '',
               mmi_confidence=conf, mmi=None, sigma=None, to_shakemap=False, note='')
    if r.get('lat') is None or r.get('lon') is None:
        out['note'] = 'no location'
    elif kind == 'estimate' and rng:
        lo, hi = rng
        out['mmi'] = round((lo + hi) / 2, 2)
        out['sigma'] = round(max(SIGMA_MIN, math.hypot(SIGMA_BASE, (hi - lo) / 2 / math.sqrt(3))), 2)
        if conf is not None and conf < MIN_CONFIDENCE:
            out['note'] = f'confidence {conf} below {MIN_CONFIDENCE}'
        else:
            out['to_shakemap'] = True
    elif kind == 'upper bound' and rng:
        out['mmi'] = rng[1]
        out['note'] = 'upper bound: a check, not ShakeMap data'
    elif kind == 'estimate':
        out['note'] = f"estimate not readable: {sh.get('intensity_mmi')!r}"
    return out


def cell_of(lat, lon, km=CELL_KM):
    """The cell of a point: rows of km in latitude, columns of km in longitude at the row's latitude"""
    row = math.floor(lat * 111.195 / km)
    lat_c = (row + 0.5) * km / 111.195
    col = math.floor(lon * 111.195 * math.cos(math.radians(lat_c)) / km)
    lon_c = (col + 0.5) * km / (111.195 * math.cos(math.radians(lat_c)))
    return f'{row}_{col}', round(lat_c, 5), round(lon_c, 5)


def cells(items):
    """The estimates going to ShakeMap, combined per cell: the mean weighted by 1/sigma^2; the standard deviation the
    smallest of the cell's, with the spread between its cameras added (not lowered by their number: correlated)"""
    groups = {}
    for it in items:
        if it['to_shakemap']:
            key, lat_c, lon_c = cell_of(it['lat'], it['lon'])
            it['cell'] = key
            groups.setdefault(key, dict(cell=key, lat=lat_c, lon=lon_c, cameras=[]))['cameras'].append(it)
    out = []
    for g in groups.values():
        cams = g['cameras']
        w = [1 / c['sigma'] ** 2 for c in cams]
        mean = sum(wi * c['mmi'] for wi, c in zip(w, cams)) / sum(w)
        spread = math.sqrt(sum((c['mmi'] - mean) ** 2 for c in cams) / len(cams))
        out.append(dict(g, mmi=round(mean, 2), sigma=round(math.hypot(min(c['sigma'] for c in cams), spread), 2),
                        camera_ids=[c['camera_id'] for c in cams]))
    return sorted(out, key=lambda c: c['cell'])


def shakemap_xml(cell_list, event, path):
    """ShakeMap 4 station data (macroseismic, network INTENSITY); nresp left out, so that ShakeMap's minimum number
    of DYFI responses does not apply"""
    root = ET.Element('shakemap-data', code_version='4.0', map_version='1')
    created = str(int(dt.datetime.now(dt.timezone.utc).timestamp()))
    sl = ET.SubElement(root, 'stationlist', created=created,
                       reference=f"eqcam camera survey of {event.get('event_id', '')}".strip())
    for c in cell_list:
        ET.SubElement(sl, 'station', code=f"eqcam_{c['cell']}", name=f"cameras {' '.join(c['camera_ids'])}",
                      insttype='OBSERVED', lat=f"{c['lat']:.5f}", lon=f"{c['lon']:.5f}", source='eqcam camera survey',
                      netid='INTENSITY', commtype='UNK', loc=f"{CELL_KM:g} km cell {c['cell']}",
                      intensity=f"{c['mmi']:.1f}", intensity_flag='0', intensity_stddev=f"{c['sigma']:.2f}")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)


def feature(lat, lon, props):
    return dict(type='Feature', geometry=dict(type='Point', coordinates=[lon, lat]), properties=props)


def impacts(rows):
    """The cameras with a detection (present or uncertain) or that went dark, froze or had no video"""
    out = []
    for r in rows:
        fd = r.get('findings') or {}
        found = {k: dict(present=fd[k].get('present'), description=fd[k].get('description', ''),
                         where=fd[k].get('where', ''))
                 for k in IMPACT_KEYS if isinstance(fd.get(k), dict) and fd[k].get('present') in ('yes', 'uncertain')}
        outage = [f for f in r.get('flags', []) if f in PROBLEM_FLAGS]
        if fd.get('camera_status') in PROBLEM_STATUS:
            outage.append(f"camera {fd['camera_status']}")
        if (found or outage) and r.get('lat') is not None:
            out.append(feature(r['lat'], r['lon'], dict(
                camera_id=r['camera_id'], name=r.get('name', ''), view=r.get('view', ''),
                distance_km=r.get('distance_km'), severity=fd.get('severity'), confidence=fd.get('confidence'),
                summary=fd.get('summary', ''), detections=found, camera_outage=outage,
                start_utc=r.get('start_utc'), tile=r.get('tile'), video_url=r.get('video_url'))))
    return out


README = """Camera survey products of {event_id} (eqcam {when})

{place}

eqcam_dat.xml       ShakeMap 4 station data: the camera intensity estimates as macroseismic observations (network
                    INTENSITY, intensity and intensity_stddev), one per {cell:g} km cell: {cells_text}.
                    For a ShakeMap operator: copy it into the event's current/ folder (files ending in _dat.xml
                    are read as station data).
intensity.csv       every camera's intensity ({n_cam} cameras): the kind (estimate, upper bound, not constrained),
intensity.geojson   the value and standard deviation of an estimate, whether it went to ShakeMap and why not. Upper
                    bounds ({n_bound}) are checks: ShakeMap's intensity at the camera should not exceed them by
                    much more than the standard deviations.
impacts.geojson     the cameras that saw damage, fire, smoke, landslides, ground failure, water or people responding,
                    or that went dark, froze or had no video ({n_imp} cameras): what, where, the severity (0-3) and
                    the confidence, for responders and impact products.

Caveats
- The findings are automated (a vision-language model on four frames per camera) and unverified: look at the
  tiles (survey map) before acting on them.
- An intensity comes only from visible effects, never from the camera's own vibration (its mount).
- The standard deviations are provisional (base {base:g} MMI, at least {smin:g}; a range adds its width; cameras in
  a cell are not averaged down), until the camera intensities are validated against ShakeMap and DYFI.
- Estimates with a confidence below {minconf} are left out of eqcam_dat.xml.
"""


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def write_products(rows, event, out):
    """products/: the ShakeMap station data, the intensities, the impacts and a README"""
    pdir = os.path.join(out, 'products')
    os.makedirs(pdir, exist_ok=True)
    items = [camera_intensity(r) for r in rows]
    cell_list = cells(items)
    shakemap_xml(cell_list, event, os.path.join(pdir, 'eqcam_dat.xml'))
    fields = ['camera_id', 'name', 'lat', 'lon', 'distance_km', 'mmi_kind', 'intensity_mmi', 'mmi_confidence', 'mmi',
              'sigma', 'to_shakemap', 'cell', 'note']
    with open(os.path.join(pdir, 'intensity.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fields, extrasaction='ignore')
        w.writeheader()
        for it in items:
            w.writerow({k: '' if it.get(k) is None else it.get(k) for k in fields})
    meta = {k: event.get(k) for k in ('event_id', 'origin_utc', 'lat', 'lon', 'depth_km', 'magnitude',
                                      'magnitude_type', 'place', 'url') if event.get(k) is not None}
    with open(os.path.join(pdir, 'intensity.geojson'), 'w') as f:
        json.dump(dict(type='FeatureCollection', event=meta, sigma_base=SIGMA_BASE, sigma_min=SIGMA_MIN,
                       features=[feature(it['lat'], it['lon'], {k: it.get(k) for k in fields})
                                 for it in items if it['lat'] is not None]), f, indent=1)
    imp = impacts(rows)
    with open(os.path.join(pdir, 'impacts.geojson'), 'w') as f:
        json.dump(dict(type='FeatureCollection', event=meta, features=imp), f, indent=1)
    n_est = sum(it['to_shakemap'] for it in items)
    with open(os.path.join(pdir, 'README.txt'), 'w') as f:
        f.write(README.format(event_id=event.get('event_id', ''), place=html.unescape(event.get('place') or ''),
                              when=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), cell=CELL_KM,
                              cells_text=f"{plural(len(cell_list), 'cell')} from {plural(n_est, 'camera')}", n_cam=len(items),
                              n_bound=sum(it['mmi_kind'] == 'upper bound' for it in items), n_imp=len(imp),
                              base=SIGMA_BASE, smin=SIGMA_MIN, minconf=MIN_CONFIDENCE))
    print(f"products: {plural(n_est, 'intensity estimate')} in {plural(len(cell_list), 'cell')} (eqcam_dat.xml), "
          f"{plural(sum(it['mmi_kind'] == 'upper bound' for it in items), 'upper bound')}, "
          f"{plural(len(imp), 'camera')} with impacts -> {pdir}/")
    return dict(cells=cell_list, intensities=items, impacts=imp)
