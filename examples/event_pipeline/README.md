# Event pipeline: from the recorder's event folders to a published site

Scripts that run eqcam on many events on the host that records the videos, review them with Claude Code on that
host, and publish the results as a static site in the layout of
[eqcam_events](https://github.com/lijun99/eqcam_events). Every step is timed (`logs/timing.csv`), and the videos
never leave the host.

```
inputs_all.sh    videos.csv and event.json per event        (examples/event_folder_inputs.py)
prepare_all.sh   eqcam prepare per event, one at a time      (CPU; each uses all cores)
review_all.sh    Claude Code review per prepared event       (make_prompt.py + review_session.sh)
report_all.sh    eqcam report per event: survey + products   (add_video_urls.py; calibrate --events if CATALOG)
publish.sh       the events into the site                    (eqcam_events scripts/add_event.py)
timed.sh         runs one step of one event and records its wall time (and tokens, for the review)
```

## Setup (once)

On the host with the videos (Python >= 3.10, ffmpeg and ffprobe on the PATH):

```bash
git clone https://github.com/lijun99/eqcam && cd eqcam
python3 -m venv .venv && .venv/bin/pip install -e .
git clone https://github.com/lijun99/eqcam_events /path/to/site     # the site: scripts/add_event.py, about.html

mkdir -p /path/to/work && cp examples/event_pipeline/config.example.sh /path/to/work/config.sh
# edit config.sh: EVENTS, WORK, EQCAM, SITE, MIN_MAG, TZ_NAME, VIDEO_BASE, VIDEO_WEB ...
```

For the review, install [Claude Code](https://code.claude.com) on the same host and log in once in a terminal
(`claude`, then `/login`; the link opens in any browser). `claude -p` then runs without a terminal, on the plan
that is logged in (or on the API, if `ANTHROPIC_API_KEY` is set). A review runs from the eqcam folder, so the
`eqcam` skill (`.claude/skills/eqcam`) is loaded, and it can only read files, write the findings and run
`eqcam validate` (`--allowedTools` in `review_session.sh`).

## Run

From the work folder (the scripts read `./config.sh`, or `$EQCAM_CONFIG`), in tmux or screen:

```bash
P=/path/to/eqcam/examples/event_pipeline
$P/inputs_all.sh                      # all event folders, or: $P/inputs_all.sh <event_id> ...
$P/prepare_all.sh &                   # about 10-15 s of CPU per camera-minute of video
$P/review_all.sh                      # starts each event as soon as it is prepared
$P/report_all.sh                      # the reviewed events at or above MIN_MAG
$P/publish.sh                         # then look over the tiles, and publish the site
```

Each script takes event ids to limit it to those events, and skips work already done (prepared runs, reviewed
events), so it can be run again after an interruption.

- **Which events are reviewed:** those at or above `MIN_MAG` (the catalog magnitude in `event.json`, which can
  differ from the alert's magnitude in the event id), not listed in `skip_events.txt` (one event id per line, in the
  work folder), and with at least one camera of the `PRIORITY` levels. Events with no camera within `MAX_KM` get no
  videos.csv and are skipped from the start.
- **The review prompt** (`prompts/<event_id>.md`, from `make_prompt.py`) splits the cameras among three subagents and
  states the conventions: the stream lag, mount vibration, upper bounds, replays, people boxes. Event-specific notes
  (a fire seen after the mainshock, a camera whose stream lags more) go in `context/<event_id>.txt` in the work folder; `MAINSHOCK_UTC`
  makes the prompt call later events aftershocks.
- **Cost:** a review uses the Claude plan's usage limits (or the API's tokens). In our tests, about 6 minutes and
  3-4 million input tokens (mostly cached reads) plus about 100,000 output tokens per event of 25-30 cameras;
  `timing.csv` records them per event. Try one event first and check the usage.
- **The camera catalog:** with `CATALOG` (a folder) set, `report_all.sh` adds each event to the camera catalog
  (`eqcam calibrate --events`: per camera the mount and its linearity, the image amplitude and the stream delay), the
  log that a later calibration against the ground motion at each camera builds on. The data analysis
  (`eqcam analyze`) is separate; run it by hand where the videos are, when an event calls for it.
- **The products for USGS/SCSN:** `runs/<event_id>/run/products/` (ShakeMap station data `eqcam_dat.xml`, the
  intensities, the impacts, a README); see the eqcam README, Products.
- **Video links:** with `VIDEO_BASE`, the maps link each camera's video at `VIDEO_BASE/<event_id>/labeled/<file>`.
  With `VIDEO_WEB` (the local folder served at `VIDEO_BASE`), `<file>` is the name in the web copy, matched by the
  camera number and the rest of the name, so the copy can place the distance differently (`<km>km_####_...` or
  `####_<km>km_...`); a camera missing from it is linked under its own name, valid once the file is copied there.
  Without `VIDEO_WEB`, the web copy must use the names of `$EVENTS/<event_id>/labeled`. Links behind a login work
  for those who have it. After the web copy changes, run `report_all.sh` again for the new links.

## Work folder

```
config.sh, skip_events.txt
context/<event_id>.txt         optional notes for the review prompt of one event
runs/<event_id>/
  videos.csv, event.json       the inputs (event_folder_inputs.py)
  run/                          eqcam prepare, review (findings/review/), report (survey, maps, products/)
prompts/<event_id>.md          the review prompts
logs/
  timing.csv                    event, step, cameras, start_utc, end_utc, wall_s, status, input_tokens, output_tokens
  <step>_<event_id>.log         the output of each step (review_session: the JSON result of claude -p)
```

## Before publishing

The findings are automated and unverified. Look over every `cameras/<id>/tile.jpg` of the site's events for people
the review missed (they stay visible), and check any camera of severity 2 or 3 in its video before anyone relies
on it. `add_event.py` refuses runs whose people boxes were not applied, and `publish.sh` warns about local paths left
in the published files. The site holds no videos and no full-resolution frames.
