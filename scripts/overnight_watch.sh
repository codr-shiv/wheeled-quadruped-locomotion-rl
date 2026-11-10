#!/usr/bin/env bash
# Run scripts/overnight_check.py on every XT_EVERY-th (default 100) checkpoint of a run, on its own,
# until training stops (the checks do not depend on an open Claude session).
#   XT_RUN=<run name> nohup scripts/overnight_watch.sh > analysis/checks/<run name>.watch.log 2>&1 &
# XT_EXP (default mjlab/dhav1w/gait), XT_FROM (first iteration to check), XT_STAGE_START, XT_FULL_EVERY.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PY:-python}"
RUN="${XT_RUN:?set XT_RUN}"
EXP="${XT_EXP:-mjlab/dhav1w/gait}"
mkdir -p "analysis/checks/$RUN"
STATUS="analysis/checks/$RUN/watch.status"
touch "$STATUS"
while true; do
  if [ -n "${XT_WATCH_PID:-}" ]; then  # started by train_gait.sh: run while the stage runner lives
    running=1; kill -0 "$XT_WATCH_PID" 2>/dev/null || running=0
  else
    running=1; pgrep -f -- "--run_name $RUN( |$)" >/dev/null || running=0
  fi
  for f in $(ls logs/him_rsl_rl/"$EXP"/*_"$RUN"/model_*.pt 2>/dev/null | awk -F'model_' '{print $NF+0, $0}' | sort -n | cut -d' ' -f2); do
    n=$(basename "$f" .pt); n=${n#model_}
    grep -qx "DONE $n" "$STATUS" && continue
    [ $((n % ${XT_EVERY:-100})) -eq 0 ] && [ "$n" -ge "${XT_FROM:-0}" ] || continue
    [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 60 ] || continue  # let the runner finish writing it
    echo "START $n $(date +%F_%T)" >> "$STATUS"
    XT_RUN="$RUN" XT_EXP="$EXP" "$PY" scripts/overnight_check.py "$n" 2>&1 | tail -40
    echo "DONE $n" >> "$STATUS"
  done
  [ "$running" = 1 ] || { echo "=== TRAINING ENDED $(date +%F_%T)"; break; }
  sleep 30
done
