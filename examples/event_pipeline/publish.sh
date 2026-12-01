#!/bin/bash
# publish.sh [event_id ...]: each reported event into the site ($SITE/events/<event_id>/, index.html rebuilt) with the
# eqcam_events script: the maps, survey, findings, tiles (people blurred), figures and vibration data; not the
# full-resolution frames, the originals or the videos. Default: every event with a map.html. Look over the tiles
# before publishing the site: a person the review missed stays visible.
source "${EQCAM_CONFIG:-./config.sh}"
events=("$@")
[ ${#events[@]} -gt 0 ] || events=($(cd $WORK/runs && for e in */; do e=${e%/}; [ -f $e/run/map.html ] && echo $e; done))
for eid in "${events[@]}"; do
  python3 $SITE/scripts/add_event.py $WORK/runs/$eid/run --inputs $WORK/runs/$eid --force
done
for d in "$HOME" "$EVENTS" "$WORK"; do      # add_event.py checks $HOME; the video and work folders too
  grep -rlF "$d" $SITE/events --include=*.json --include=*.html --include=*.csv --include=*.txt 2>/dev/null \
    | sed "s|^|WARNING: local path $d in |"
done
