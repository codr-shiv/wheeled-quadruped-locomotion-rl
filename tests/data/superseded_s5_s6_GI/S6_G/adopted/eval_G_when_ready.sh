#!/bin/bash
# Waits for branch G's last checkpoint (model_999.pt), then evaluates it like every speed branch (eval_planB.sh at cap
# 5.5, 5 CPU workers so it can overlap another evaluation within ~10 sim workers) plus a flat speed probe at 6.0.
set -e
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
RUN=${1:-branch_s6_G_acs}; TAG=$RUN
while true; do
  CK=$(ls logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN"/model_999.pt 2>/dev/null | head -1)
  [ -n "$CK" ] && break
  systemctl --user is-active --quiet xt-branch-G || { echo "$(date +%T) xt-branch-G not active and no model_999"; exit 1; }
  sleep 60
done
sleep 30   # let the trainer finish writing
echo "$(date +%T) evaluating $CK"
train/branches/eval_planB.sh "$CK" "$TAG" 5 5.5
OMP_NUM_THREADS=1 $PY train/eval/speed_probe.py logs/branches/eval/$TAG/export/final_unclamped.pt --cmds 5.0 5.5 6.0 \
  --payloads 0 10 --workers 3 --actuator-model xterra2026 --out logs/branches/eval/$TAG/speedprobe_6.json \
  > logs/branches/eval/$TAG/speedprobe_6.log 2>&1
$PY train/branches/summarize_planB.py branch_s6_control "$TAG" || true
echo "$(date +%T) $TAG done"
