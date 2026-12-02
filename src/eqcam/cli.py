"""eqcam: rapid survey of camera videos after an earthquake with vision-language models

  eqcam prepare   the motion of each video, and a tile of its frames before, during and after the shaking
  eqcam review    the findings of each camera from a backend (claude, gemini or qwen)
  eqcam validate  check findings written by hand or in a Claude Code session
  eqcam report    the products of the event: the survey (table, maps) and products/ for the shaking-map and
                  response products (ShakeMap station data, intensities, impacts)
  eqcam run       prepare, review (and escalate), report
  eqcam analyze   the data analysis of the camera motion (vibration; P and S picks, frozen): a separate product,
                  to run (again) at any time while the videos are at hand
  eqcam calibrate a catalog of the cameras (quality, views, ambient vibration) from clips outside events
  eqcam record    a clip of each live stream (calibrate --streams records and calibrates in one go)

examples:
  eqcam prepare --cameras videos.csv --videos /data/event123 --event event.json --out runs/event123
  eqcam review --out runs/event123 --backend claude --model claude-haiku-5-5 --stage screen
  eqcam review --out runs/event123 --backend claude --stage final --escalate-from screen
  eqcam report --out runs/event123
  eqcam analyze --out runs/event123 --videos /data/event123                # later, if wanted
  eqcam calibrate --streams streams.csv --out calibration/catalog      # periodically (cron)
  eqcam run --cameras videos.csv --videos /data/event123 --event event.json --out runs/event123 --backend qwen
"""

import argparse
import sys

from .backends import BACKENDS, make_backend
from .frames import prepare
from .report import report
from .review import review, validate_stage


def add_prepare_args(p):
    p.add_argument('--cameras', required=True, help='the cameras and their videos (.csv: camera_id, name, lat, lon, '
                   'video, and optionally start_utc, view)')
    p.add_argument('--videos', default='.', help='the folder the video paths are relative to (default: %(default)s)')
    p.add_argument('--event', help='the event (.json: event_id, origin_utc, lat, lon, depth_km, magnitude, place)')
    p.add_argument('--only', nargs='+', help='only these camera ids')
    p.add_argument('--motion-fps', type=float, default=15, help='frame rate for the motion (default: %(default)s)')
    p.add_argument('--motion-width', type=int, default=320, help='width for the motion, px (default: %(default)s)')
    p.add_argument('--max-seconds', type=float, default=600, help='longest part of a video to decode, s '
                   '(default: %(default)s)')


def add_backend_args(p):
    p.add_argument('--backend', choices=sorted(BACKENDS), required=True)
    p.add_argument('--model', help='the model (defaults: claude-opus-5-5, gemini-2.5-flash, '
                   'Qwen/Qwen3-VL-8B-Instruct)')
    p.add_argument('--platform', choices=['anthropic', 'vertex'], help='claude: through the Anthropic API '
                   '(default) or Google Vertex AI')
    p.add_argument('--effort', choices=['low', 'medium', 'high', 'xhigh', 'max'], help='claude: the effort '
                   '(default medium)')
    p.add_argument('--project', help='Vertex AI: the Google Cloud project (default: $GOOGLE_CLOUD_PROJECT)')
    p.add_argument('--region', help='claude on Vertex AI: the region (default global)')
    p.add_argument('--location', help='gemini: the Vertex AI location (default global)')
    p.add_argument('--base-url', help='qwen: the OpenAI-compatible server (default: $EQCAM_QWEN_URL or '
                   'http://localhost:8000/v1)')
    p.add_argument('--thinking', choices=['off', 'low', 'medium', 'xhigh'], help='qwen: answer directly (off, '
                   'the default) or reason first at this effort (Qwen3.5 and later; slower, 2-6k tokens a camera '
                   'at xhigh)')
    p.add_argument('--people-pass', action='store_true', help='qwen: also locate the people on each full frame '
                   'for the masking (closer than its boxes on the tile; a busy frame can take a minute)')
    p.add_argument('--workers', type=int, default=8, help='requests in parallel (default: %(default)s)')
    p.add_argument('--stage', default='review', help='the name of this review stage (default: %(default)s)')
    p.add_argument('--escalate-from', help='review only the cameras this earlier stage flagged')
    p.add_argument('--min-severity', type=int, default=2, help='with --escalate-from: the severity that flags '
                   'a camera (low confidence and errors always do; default: %(default)s)')
    p.add_argument('--overwrite', action='store_true', help='review again the cameras that have findings')


def backend_from(args, model=None):
    return make_backend(args.backend, model=model or args.model, platform=args.platform, effort=args.effort,
                        project=args.project, region=args.region, location=args.location, base_url=args.base_url,
                        thinking=args.thinking, people_pass=args.people_pass)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='eqcam', description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='the motion and the frames for review')
    add_prepare_args(p)
    p.add_argument('--out', required=True, help='the output folder')
    r = sub.add_parser('review', help='the findings from a vision-language backend')
    r.add_argument('--out', required=True, help='the folder written by prepare')
    r.add_argument('--only', nargs='+', help='only these camera ids')
    add_backend_args(r)
    v = sub.add_parser('validate', help='check the findings of a stage')
    v.add_argument('--out', required=True)
    v.add_argument('--stage', default='review')
    o = sub.add_parser('report', help='the survey (table, maps) and the products (products/)')
    o.add_argument('--out', required=True)
    o.add_argument('--stages', nargs='+', default=['final', 'review', 'screen'],
                   help='the stages to take the findings from, in order of preference (default: %(default)s)')
    o.add_argument('--no-mask', action='store_true', help='do not blur the people in the tiles and frames '
                   '(blurred by default, from the people_boxes of the review; an earlier blurring is undone)')
    y = sub.add_parser('analyze', help='the data analysis of the camera motion, a separate product')
    y.add_argument('--out', required=True, help='the folder written by prepare')
    y.add_argument('--videos', help='the folder with the videos, if no longer where prepare read them (by file name)')
    y.add_argument('--only', nargs='+', help='only these camera ids')
    y.add_argument('--arrivals', action='store_true', help='also the P and S picks in the camera motion and the data '
                   'export (arrivals.html, vibration_data/). Frozen: the camera motion is the mount\'s response, not '
                   'the ground motion')
    c = sub.add_parser('calibrate', help='a catalog of the cameras from clips recorded outside events')
    c.add_argument('--clips', help='the clips (.csv: camera_id, name, lat, lon, video, and optionally start_utc, '
                   'view, clip_id, start_s, end_s, wind_mps)')
    c.add_argument('--videos', default='.', help='the folder the video paths are relative to (default: %(default)s)')
    c.add_argument('--events', nargs='+', default=[], help='runs of earlier events (the folders with metrics.json) '
                   'to add: the mount at the shaking, the stream delays')
    c.add_argument('--only', nargs='+', help='only these camera ids')
    c.add_argument('--out', required=True, help='the catalog folder (clips and events are added to it)')
    c.add_argument('--streams', help='record a clip of each live stream first (.csv: camera_id, name, lat, lon, '
                   'stream, and optionally view) into OUT/recordings/<UTC time>/, then calibrate it')
    c.add_argument('--record', type=float, default=180, help='with --streams: seconds per clip (default: %(default)s)')
    c.add_argument('--wind', action='store_true', help='with --streams: the wind speed at the nearest weather '
                   'station (US, api.weather.gov)')
    c.add_argument('--keep-days', type=float, default=7, help='with --streams: delete the recorded videos older than '
                   'this (default: %(default)s)')
    c.add_argument('--workers', type=int, default=4, help='with --streams: streams recorded at a time '
                   '(default: %(default)s)')
    d = sub.add_parser('record', help='record a clip of each live stream (for calibrate)')
    d.add_argument('--streams', required=True, help='the streams (.csv: camera_id, name, lat, lon, stream, view)')
    d.add_argument('--seconds', type=float, default=180, help='per clip (default: %(default)s)')
    d.add_argument('--only', nargs='+', help='only these camera ids')
    d.add_argument('--wind', action='store_true', help='the wind speed at the nearest weather station (US)')
    d.add_argument('--workers', type=int, default=4, help='streams recorded at a time (default: %(default)s)')
    d.add_argument('--out', required=True, help='the folder; each run in a subfolder named by its UTC time')
    a = sub.add_parser('run', help='prepare, review, report (the survey and the products)')
    add_prepare_args(a)
    a.add_argument('--out', required=True)
    add_backend_args(a)
    a.add_argument('--no-mask', action='store_true', help='do not blur the people in the tiles and frames '
                   '(blurred by default)')
    a.add_argument('--escalate-model', help='a second model for the cameras the first one flags (stage final)')
    args = parser.parse_args(argv)

    if args.command == 'prepare':
        prepare(args.cameras, args.videos, args.out, args.event, args.only, motion_fps=args.motion_fps,
                motion_width=args.motion_width, max_seconds=args.max_seconds)
    elif args.command == 'review':
        review(args.out, backend_from(args), args.stage, args.workers, args.only, args.escalate_from,
               args.min_severity, args.overwrite)
    elif args.command == 'validate':
        problems = validate_stage(args.out, args.stage)
        for name, issues in problems.items():
            print(f'{name}: ' + '; '.join(issues))
        print(f'{len(problems)} files with problems' if problems else 'all findings valid')
        sys.exit(1 if problems else 0)
    elif args.command == 'report':
        report(args.out, args.stages, mask=not args.no_mask)
    elif args.command == 'analyze':
        from .analysis import analyze
        analyze(args.out, arrivals=args.arrivals, only=args.only, videos=args.videos)
    elif args.command == 'calibrate':
        from .calibrate import calibrate
        calibrate(args.clips, args.videos, args.out, args.events, args.only, args.streams, args.record, args.wind,
                  args.keep_days, args.workers)
    elif args.command == 'record':
        from .record import record
        record(args.streams, args.out, args.seconds, args.only, args.wind, args.workers)
    else:
        prepare(args.cameras, args.videos, args.out, args.event, args.only, motion_fps=args.motion_fps,
                motion_width=args.motion_width, max_seconds=args.max_seconds)
        review(args.out, backend_from(args), args.stage, args.workers, args.only, None, args.min_severity,
               args.overwrite)
        stages = [args.stage]
        if args.escalate_model:
            review(args.out, backend_from(args, args.escalate_model), 'final', args.workers, args.only, args.stage,
                   args.min_severity, args.overwrite)
            stages.insert(0, 'final')
        report(args.out, stages, mask=not args.no_mask)
    return 0


if __name__ == '__main__':
    sys.exit(main())
