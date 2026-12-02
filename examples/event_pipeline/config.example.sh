# eqcam event pipeline: settings. Copy to <work folder>/config.sh, edit, and run the scripts from the work folder
# (or set EQCAM_CONFIG=/path/to/config.sh). Every script reads this file.

EVENTS=/path/to/Events           # the recorder's event folders (<event_id>/<event_id>_sites_map.txt, labeled/*.mp4)
WORK=/path/to/work               # runs/<event_id>/ (inputs and run), logs/ (logs, timing.csv), prompts/
EQCAM=/path/to/eqcam             # this repository, installed in $EQCAM/.venv (pip install -e .)
PIPE=$EQCAM/examples/event_pipeline
PY=$EQCAM/.venv/bin/python
EQ=$EQCAM/.venv/bin/eqcam

MAX_KM=30                        # cameras within this epicentral distance (event_folder_inputs.py --max-km)
MIN_MAG=4.0                      # review and report only events at or above it (catalog magnitude of event.json)
PRIORITY=high                    # the cameras reviewed: high, or "high normal", or "high normal low"
TZ_NAME=America/Los_Angeles      # local time of the events, in the review prompt (day or night)
MAINSHOCK_UTC=                   # optional, e.g. 2026-01-01T00:00:00Z: the prompt calls later events aftershocks

# Review with Claude Code on this machine (claude -p; uses the logged-in plan, or ANTHROPIC_API_KEY if set)
CLAUDE=claude
CLAUDE_MODEL=claude-opus-5-5

# Links to the videos on the maps (optional): VIDEO_BASE/<event_id>/labeled/<file>. Leave empty for no links.
VIDEO_BASE=
# The local folder served at VIDEO_BASE (optional): the links then use its file names, matched by camera number
# (its names can place the distance differently). Empty: the web copy must use the names of $EVENTS.
VIDEO_WEB=

# The camera catalog (optional): report_all.sh adds each event to it (eqcam calibrate --events). Empty: not added.
CATALOG=

# Publishing: a copy of the eqcam_events site (scripts/add_event.py, about.html; https://github.com/lijun99/eqcam_events)
SITE=/path/to/site
