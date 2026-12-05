#!/bin/bash
# Generic: wait for <run>'s last checkpoint (model_<iters-1>.pt), then eval_planB.sh at <cap> with <workers> plus a flat
# speed probe at 5.0 / 5.5 / 6.0. usage: eval_when_done.sh <run_name> <train_unit> <iters> [cap=5.5] [workers=5]
set -e
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
RUN=$1; UNIT=$2; LAST=$(( $3 - 1 )); CAP=${4:-5.5}; W=${5:-5}
while true; do
  CK=$(ls logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN"/model_$LAST.pt 2>/dev/null | head -1)
  [ -n "$CK" ] && break
  systemctl --user is-active --quiet "$UNIT" || { echo "$(date +%T) $UNIT not active and no model_$LAST"; exit 1; }
  sleep 60
done
sleep 30
echo "$(date +%T) evaluating $CK"
train/branches/eval_planB.sh "$CK" "$RUN" "$W" "$CAP"
OMP_NUM_THREADS=1 $PY train/eval/speed_probe.py logs/branches/eval/$RUN/export/final_unclamped.pt --cmds 5.0 5.5 6.0 \
  --payloads 0 10 --workers 3 --actuator-model xterra2026 --out logs/branches/eval/$RUN/speedprobe_6.json \
  > logs/branches/eval/$RUN/speedprobe_6.log 2>&1
$PY train/branches/summarize_planB.py branch_s6_control "$RUN" || true
echo "$(date +%T) $RUN done"
