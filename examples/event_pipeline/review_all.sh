#!/bin/bash
# review_all.sh [event_id ...]: the Claude Code review of each event, as soon as prepare_all.sh has prepared it
# (default: every event with a videos.csv and no findings yet); make_prompt.py skips the events below $MIN_MAG and
# those listed in skip_events.txt (one event id per line); notes for one event in context/<event_id>.txt go into its
# prompt. Run it in tmux or screen: each event takes minutes.
source "${EQCAM_CONFIG:-./config.sh}"
events=("$@")
[ ${#events[@]} -gt 0 ] || events=($(cd $WORK/runs && for e in */; do e=${e%/}
  [ -f $e/videos.csv ] && [ ! -d $e/run/findings/review ] && echo $e; done))
for eid in "${events[@]}"; do
  r=$WORK/runs/$eid/run    # prepared when tasks.json is written (last); a failed prepare is in timing.csv
  until [ -f $r/tasks.json ] || grep -q "^$eid,prepare,.*,failed" $WORK/logs/timing.csv 2>/dev/null; do sleep 60; done
  [ -f $r/tasks.json ] || { echo "$eid: prepare failed, skipped"; continue; }
  $PY $PIPE/make_prompt.py $WORK/runs/$eid/run --out $WORK/prompts/$eid.md --min-mag $MIN_MAG \
    --priority $PRIORITY --tz "$TZ_NAME" --mainshock "$MAINSHOCK_UTC" --skip $WORK/skip_events.txt \
    --context $WORK/context/$eid.txt \
    --validate "$PY -m eqcam.cli validate" && $PIPE/review_session.sh $eid
done
echo "$(date -u +%FT%TZ) all reviews done"
