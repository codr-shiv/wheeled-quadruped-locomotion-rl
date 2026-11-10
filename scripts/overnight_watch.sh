#!/usr/bin/env bash
# Run scripts/overnight_check.py on every XT_EVERY-th (default 100) checkpoint of a run, by itself, until
# training stops (so the checks do not depend on an open Claude session).
#   XT_RUN=skate_v16_overnight nohup scripts/overnight_watch.sh > analysis/overnight_watch.log 2>&1 &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/home/robotics/miniconda3/envs/dhav/bin/python
RUN="${XT_RUN:?set XT_RUN}"
R=$(ls -d logs/him_rsl_rl/mjlab/overnight/highspeed/*"$RUN" | head -1)
done_list=" "
while true; do
  running=1; pgrep -f "[r]un_name $RUN" >/dev/null || running=0
  for f in $(ls "$R"/model_*.pt 2>/dev/null | sort -V); do
    n=$(basename "$f" .pt); n=${n#model_}
    case "$done_list" in *" $n "*) continue ;; esac
    done_list="$done_list$n "
    [ $((n % ${XT_EVERY:-100})) -eq 0 ] && [ "$n" -ge "${XT_FROM:-0}" ] || continue
    echo "=== CHECK $n $(date +%H:%M)"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 XT_RUN="$RUN" "$PY" scripts/overnight_check.py "$n" 2>&1 | tail -20
  done
  [ "$running" = 1 ] || { echo "=== TRAINING ENDED $(date +%H:%M)"; break; }
  sleep 30
done
