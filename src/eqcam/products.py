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

index.html          the products for people: a map of the camera intensities and impacts, and the tables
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


def cell_bounds(key, km=CELL_KM):
    """[[south, west], [north, east]] of a cell"""
    row, col = (int(v) for v in key.split('_'))
    lat_c = (row + 0.5) * km / 111.195
    dlon = km / (111.195 * math.cos(math.radians(lat_c)))
    return [[round(row * km / 111.195, 5), round(col * dlon, 5)],
            [round((row + 1) * km / 111.195, 5), round((col + 1) * dlon, 5)]]


# the Modified Mercalli colors of ShakeMap, I to X+
MMI_COLORS = ['#ffffff', '#ffffff', '#bfccff', '#a0e6ff', '#80ffff', '#7aff93', '#ffff00', '#ffc800', '#ff9100',
              '#ff0000', '#c80000']
ROMAN_OF = {v: k for k, v in ROMAN.items()}


def roman(x):
    return ROMAN_OF.get(int(round(x)), f'{x:g}') if x is not None else ''


def page_html(event, items, cell_list, imp, out):
    """products/index.html: the products for people: a map of the camera intensities (estimates colored by MMI,
    upper bounds as rings, the ShakeMap cells, the impacts outlined) and the tables, with the files"""
    from .report import BASEMAPS_JS, FIT_JS, PANEL_CSS, PANEL_JS, event_popup, title_of
    e = html.escape
    imp_ids = {f['properties']['camera_id']: f['properties'] for f in imp}
    points = []
    for it in items:
        if it['lat'] is None:
            continue
        p = imp_ids.get(it['camera_id']) or {}
        if it['mmi_kind'] == 'estimate' and it['mmi'] is not None:
            label = f"MMI {it['mmi']:g} ± {it['sigma']:g}" + ('' if it['to_shakemap'] else ' (not sent)')
        elif it['mmi_kind'] == 'upper bound' and it['mmi'] is not None:
            label = f"MMI ≤ {roman(it['mmi'])}"
        else:
            label = it['mmi_kind']
        tile = f"../cameras/{it['camera_id']}/tile.jpg"
        found = '; '.join(f"{k.replace('_', ' ')} ({v['present']})" for k, v in (p.get('detections') or {}).items())
        outage = '; '.join(p.get('camera_outage') or [])
        pop = (f"<b>{e(it['camera_id'])}</b> {e(it['name'] or '')}<br>{e(label)}"
               + (f" &middot; {e(str(it['mmi_confidence']))} % confidence" if it['mmi_confidence'] is not None
                  else '')
               + (f"<br><i>{e(it['note'])}</i>" if it['note'] else '')
               + (f"<br><b>Impacts</b>: {e(found)}" if found else '') + (f"<br><b>Camera</b>: {e(outage)}" if outage
                                                                          else '')
               + (f"<br>{e(p.get('summary') or '')}" if p.get('summary') else '')
               + (f'<br><a href="{e(tile)}" target="_blank"><img src="{e(tile)}" width="320"></a>'
                  if os.path.exists(os.path.join(out, 'cameras', it['camera_id'], 'tile.jpg')) else ''))
        points.append(dict(lat=it['lat'], lon=it['lon'], kind=it['mmi_kind'], label=f"{it['camera_id']}: {label}",
                           color=MMI_COLORS[min(10, max(1, int(round(it['mmi']))))] if it['mmi'] is not None else '#999',
                           impact=bool(p), popup=pop))
    cells_js = [dict(bounds=cell_bounds(c['cell']), color=MMI_COLORS[min(10, max(1, int(round(c['mmi']))))],
                     label=f"cell {c['cell']}: MMI {c['mmi']:g} ± {c['sigma']:g} ({', '.join(c['camera_ids'])})")
                for c in cell_list]
    epi = [event['lat'], event['lon']] if event.get('lat') is not None else None
    title = e(title_of(event))

    def table(head, rows, empty):
        if not rows:
            return f'<p class="empty">{empty}</p>'
        return ('<div class="wrap"><table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>'
                + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table></div>')
    t_cells = table(['cell', 'lat', 'lon', 'MMI', 'σ', 'cameras'],
                    [[e(c['cell']), f"{c['lat']:.4f}", f"{c['lon']:.4f}", f"{c['mmi']:g} ({roman(c['mmi'])})",
                      f"{c['sigma']:g}", e(', '.join(c['camera_ids']))] for c in cell_list],
                    'No intensity estimate: nothing for ShakeMap (the cameras gave upper bounds or no constraint); '
                    'the file has an empty station list.')
    bounds_rows = [it for it in items if it['mmi_kind'] == 'upper bound']
    t_bounds = table(['camera', 'name', 'km', 'MMI at most', 'confidence'],
                     [[e(it['camera_id']), e(it['name'] or ''), e(str(it['distance_km'] or '')), roman(it['mmi']),
                       e(str(it['mmi_confidence'] if it['mmi_confidence'] is not None else ''))] for it in bounds_rows],
                     'No upper bound.')
    t_imp = table(['camera', 'name', 'severity', 'confidence', 'what', 'summary'],
                  [[e(p['camera_id']), e(p.get('name') or ''), e(str(p.get('severity') if p.get('severity') is not None
                                                                     else '')),
                    e(str(p.get('confidence') or '')),
                    e('; '.join([f"{k.replace('_', ' ')} ({v['present']}): {v.get('description', '')}"
                                 for k, v in (p.get('detections') or {}).items()] + (p.get('camera_outage') or []))),
                    e(p.get('summary') or '')] for p in (f['properties'] for f in imp)],
                  'No camera saw damage, fire, ground failure or an outage.')
    n_nc = sum(it['mmi_kind'] in ('not constrained', 'not reviewed') for it in items)
    legend = (''.join(f'<span class="sw" style="background:{MMI_COLORS[k]}"></span>{ROMAN_OF[k]} ' for k in range(1, 11))
              + '<br><span class="sw" style="background:#7aff93"></span>estimate '
              '<span class="sw ring" style="border-color:#7aff93"></span>upper bound '
              '<span class="sw" style="background:#999"></span>not constrained '
              '<span class="sw ring" style="border-color:#d62728"></span>impacts '
              '<span class="sw sq"></span>ShakeMap cell')
    files = ' '.join(f'<a href="{f}">{t}</a>' for f, t in (
        ('eqcam_dat.xml', 'ShakeMap station data (eqcam_dat.xml)'), ('intensity.csv', 'intensities (CSV)'),
        ('intensity.geojson', 'intensities (GeoJSON)'), ('impacts.geojson', 'impacts (GeoJSON)'),
        ('README.txt', 'README'), ('../map.html', 'survey map')))
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Products {title}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>body{{margin:0;background:#fff;color:#1d2330;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:20px 16px 40px}} h1{{font-size:21px;margin:0 0 2px}}
h2{{font-size:16px;margin:22px 0 4px}} .sub,.note,.empty{{color:#5f6878;margin:0 0 8px}} a{{color:#1a5fb4}}
.files a{{display:inline-block;margin:0 12px 6px 0}} #map{{height:58vh;min-height:320px;border:1px solid #e3e6eb;border-radius:6px}}
.legend{{font-size:12px;color:#5f6878;margin:6px 0 0;line-height:2}}
.sw{{display:inline-block;width:12px;height:12px;border-radius:6px;border:1px solid #555;vertical-align:middle;margin:0 3px 0 8px}}
.sw.ring{{background:#fff;border-width:3px;width:8px;height:8px}} .sw.sq{{border-radius:0;border-style:dashed;background:none}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;font-size:13px;min-width:60%}}
th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid #e3e6eb;vertical-align:top}} th{{background:#f4f6f8}}
.pop{{font:12px/1.4 sans-serif}} .leaflet-popup-content img{{max-width:100%;height:auto;margin-top:4px}} {PANEL_CSS}</style>
</head><body><main>
<h1>Camera products</h1><p class="sub">{title}</p>
<p class="files">{files}</p>
<div id="map"></div><div class="legend">{legend}</div>
<h2>To ShakeMap: eqcam_dat.xml</h2>
<p class="note">The camera intensity estimates as macroseismic observations (network INTENSITY), one per
{CELL_KM:g} km cell, each with its standard deviation (provisional: {SIGMA_BASE:g} MMI as a single DYFI response, a
range adds its width, at least {SIGMA_MIN:g}; estimates below {MIN_CONFIDENCE} % confidence left out).</p>
{t_cells}
<h2>Upper bounds (checks, not sent)</h2>
<p class="note">The scene could show the effects of a higher intensity but shows none: ShakeMap's intensity at
these cameras should not be much higher. {plural(n_nc, 'camera')} gave no constraint.</p>
{t_bounds}
<h2>Impacts: impacts.geojson</h2>
<p class="note">For responders and impact products; automated and unverified: look at the tiles first.</p>
{t_imp}
</main><script>
const points = {json.dumps(points)};
const cells = {json.dumps(cells_js)};
const epi = {json.dumps(epi)};
const map = L.map('map');
{BASEMAPS_JS}{PANEL_JS}const bounds = [];
for (const c of cells) {{
  L.rectangle(c.bounds, {{color: '#333', weight: 1.5, dashArray: '4 3', fillColor: c.color, fillOpacity: 0.35}})
    .bindTooltip(c.label).addTo(map);
}}
for (const p of points) {{
  const est = p.kind === 'estimate', bound = p.kind === 'upper bound';
  const style = est ? {{radius: 8, color: p.impact ? '#d62728' : '#222', weight: p.impact ? 3 : 1, fillColor: p.color, fillOpacity: 0.95}}
    : bound ? {{radius: 7, color: p.impact ? '#d62728' : p.color, weight: 3, fillColor: '#fff', fillOpacity: 0.6}}
    : {{radius: 4, color: p.impact ? '#d62728' : '#666', weight: p.impact ? 3 : 1, fillColor: '#999', fillOpacity: 0.8}};
  if (bound && !p.impact) style.opacity = 1;
  const m = L.circleMarker([p.lat, p.lon], style).bindPopup('<div class="pop">' + p.popup + '</div>', popupOptions(360))
    .bindTooltip(p.label).addTo(map);
  if (bound) {{ const k = L.circleMarker([p.lat, p.lon], {{radius: 10, color: '#222', weight: 1, fill: false, interactive: false}}).addTo(map); }}
  bounds.push([p.lat, p.lon]);
}}
if (epi) {{ L.marker(epi).bindPopup({json.dumps(event_popup(event))}).addTo(map); bounds.push(epi); }}
{FIT_JS}</script></body></html>
"""
    with open(os.path.join(out, 'products', 'index.html'), 'w') as f:
        f.write(page)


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
                              cells_text=f"{plural(len(cell_list), 'cell')} from {plural(n_est, 'camera')}",
                              n_cam=len(items), n_bound=sum(it['mmi_kind'] == 'upper bound' for it in items),
                              n_imp=len(imp), base=SIGMA_BASE, smin=SIGMA_MIN, minconf=MIN_CONFIDENCE))
    page_html(event, items, cell_list, imp, out)
    print(f"products: {plural(n_est, 'intensity estimate')} in {plural(len(cell_list), 'cell')} (eqcam_dat.xml), "
          f"{plural(sum(it['mmi_kind'] == 'upper bound' for it in items), 'upper bound')}, "
          f"{plural(len(imp), 'camera')} with impacts -> {pdir}/")
    return dict(cells=cell_list, intensities=items, impacts=imp)
