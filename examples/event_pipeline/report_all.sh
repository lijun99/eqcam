#!/bin/bash
# report_all.sh [event_id ...]: the video links (if $VIDEO_BASE) and eqcam report --vibration of each reviewed event
# at or above $MIN_MAG (default: all reviewed): the people blurred in the tiles, the survey, the maps, the vibration and
# arrivals; timed (step report). It decodes the videos again: run it where they are.
source "${EQCAM_CONFIG:-./config.sh}"
events=("$@")
[ ${#events[@]} -gt 0 ] || events=($(cd $WORK/runs && for e in */; do e=${e%/}; [ -d $e/run/findings/review ] && echo $e; done))
for eid in "${events[@]}"; do
  r=$WORK/runs/$eid
  m=$(python3 -c "import json; print(json.load(open('$r/run/event.json')).get('magnitude', 0))")
  python3 -c "import sys; sys.exit(float('$m') < float('$MIN_MAG'))" || { echo "$eid: M$m below $MIN_MAG, skipped"; continue; }
  [ -n "$VIDEO_BASE" ] && $PY $PIPE/add_video_urls.py $r "$VIDEO_BASE" "$VIDEO_WEB"
  N=$(ls $r/run/findings/review | wc -l) $PIPE/timed.sh $eid report $EQ report --out $r/run --vibration
done
echo "$(date -u +%FT%TZ) all reports done"
