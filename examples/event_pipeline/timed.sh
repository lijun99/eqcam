#!/bin/bash
# timed.sh <event_id> <step> <command...>: runs the command for one event, its output in logs/<step>_<event_id>.log,
# and appends a row to logs/timing.csv:
#   event,step,cameras,start_utc,end_utc,wall_s,status,input_tokens,output_tokens
# cameras: $N if set, else the rows of runs/<event_id>/videos.csv; tokens: from the JSON result of claude -p (steps
# review_session*), input = input + cache read + cache creation tokens.
source "${EQCAM_CONFIG:-./config.sh}"
T=$WORK/logs/timing.csv; mkdir -p $WORK/logs
eid=$1; step=$2; shift 2
[ -f $T ] || echo "event,step,cameras,start_utc,end_utc,wall_s,status,input_tokens,output_tokens" > $T
n=${N:-$(($(wc -l < $WORK/runs/$eid/videos.csv) - 1))}
start=$(date -u +%FT%TZ); t0=$(date +%s)
"$@" > $WORK/logs/${step}_$eid.log 2>&1; rc=$?
end=$(date -u +%FT%TZ); wall=$(( $(date +%s) - t0 ))
[ $rc -eq 0 ] && st=ok || st="failed($rc)"
tok=","
if [[ $step == review_session* ]]; then
  tok=$(python3 - "$WORK/logs/${step}_$eid.log" <<'P'
import json, sys
try:  # the JSON result is the last line starting with {; warnings may come before it
    d = json.loads([l for l in open(sys.argv[1]) if l.startswith("{")][-1])
    m = (d.get("modelUsage") or {}).values()
    print(f"{sum(x.get('inputTokens', 0) + x.get('cacheReadInputTokens', 0) + x.get('cacheCreationInputTokens', 0) for x in m)},"
          f"{sum(x.get('outputTokens', 0) for x in m)}")
except Exception:
    print(",")
P
)
fi
echo "$eid,$step,$n,$start,$end,$wall,$st,$tok" >> $T
echo "$end $eid: $step $st in ${wall} s"
exit $rc
