#!/bin/bash
# review_session.sh <event_id>: the review of one prepared event by Claude Code on this machine (claude -p), from
# prompts/<event_id>.md (make_prompt.py); the reviewers can read, write findings and run eqcam validate, nothing else.
# Timed (step review_session); the JSON result, with the tokens used, in logs/review_session_<event_id>.log.
source "${EQCAM_CONFIG:-./config.sh}"
eid=$1; P=$WORK/prompts/$eid.md
[ -f $P ] || { echo "no prompt $P"; exit 1; }
cd $EQCAM    # the eqcam skill is in this repository
N=$(grep -E "^  [A-Z]: " $P | sed 's/^  [A-Z]: //' | wc -w) \
  $PIPE/timed.sh $eid review_session $CLAUDE -p "$(cat $P)" --output-format json --model $CLAUDE_MODEL \
  --add-dir $WORK --permission-mode acceptEdits \
  --allowedTools Read Write Edit Agent Task "Bash($PY -m eqcam.cli validate:*)" "Bash(date:*)"
python3 - $WORK/logs/review_session_$eid.log <<'P'
import json, sys
try:
    d = json.loads([l for l in open(sys.argv[1]) if l.startswith("{")][-1])
except Exception as e:
    sys.exit(f"no JSON result: {e}")
print("error:", d.get("is_error"), "| turns:", d.get("num_turns"))
print((d.get("result") or "")[-3000:])
P
