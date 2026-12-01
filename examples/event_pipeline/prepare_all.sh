#!/bin/bash
# prepare_all.sh [event_id ...]: eqcam prepare (the motion, the frames and the tiles) of every event with a videos.csv
# (default: all in runs/), one after another (each uses all cores), timed; skips the runs already prepared
source "${EQCAM_CONFIG:-./config.sh}"
events=("$@"); [ ${#events[@]} -gt 0 ] || events=($(cd $WORK/runs && ls -d */ | tr -d /))
for eid in "${events[@]}"; do
  r=$WORK/runs/$eid
  [ -f $r/videos.csv ] || continue
  [ -f $r/run/tasks.json ] && { echo "$eid: already prepared"; continue; }
  $PIPE/timed.sh $eid prepare $EQ prepare --cameras $r/videos.csv --videos $EVENTS/$eid/labeled \
    --event $r/event.json --out $r/run
done
echo "$(date -u +%FT%TZ) all prepared"
