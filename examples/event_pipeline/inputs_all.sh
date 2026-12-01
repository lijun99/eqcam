#!/bin/bash
# inputs_all.sh [event_id ...]: videos.csv and event.json (runs/<event_id>/) for every event folder in $EVENTS with
# labeled videos (default: all), the cameras within $MAX_KM km, the event from the USGS catalog when it is there
source "${EQCAM_CONFIG:-./config.sh}"
mkdir -p $WORK/runs $WORK/logs
events=("$@"); [ ${#events[@]} -gt 0 ] || events=($(cd $EVENTS && ls -d */ | tr -d /))
for eid in "${events[@]}"; do
  [ -d $EVENTS/$eid/labeled ] || { echo "$eid: no labeled/, skipped"; continue; }
  $PY $EQCAM/examples/event_folder_inputs.py $EVENTS/$eid --out $WORK/runs/$eid --max-km $MAX_KM 2>&1 | sed "s/^/$eid: /"
done
