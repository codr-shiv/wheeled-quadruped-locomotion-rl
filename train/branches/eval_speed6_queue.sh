#!/bin/bash
# Evaluates, one at a time and in order, S4V m3000 (reference, same procedure) and model_200 / model_399 of every
# speed-6 stage as soon as each checkpoint exists (train/branches/eval_speed6.py). Results: logs/speed6/eval/<tag>/.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
TB=logs/him_rsl_rl/mjlab/e2e/dhav1w; L=logs/speed6; mkdir -p $L/eval
ev() {   # ckpt tag
  [ -f $L/eval/$2/summary.json ] && return
  echo "$(date '+%F %T') eval $2 <- $1" >> $L/eval.log
  $PY train/branches/eval_speed6.py "$1" "$2" > $L/eval/$2.log 2>&1
  echo "$(date '+%F %T') eval $2 rc $?" >> $L/eval.log
}
ev logs/pipeline/S4V/selected/model_3000.pt S4V_m3000
for r in A2 P stage1 stage2 stage3; do
  for it in 200 399; do
    while :; do
      c=$(ls -d $TB/*_branch_speed6_$r 2>/dev/null | tail -1)/model_$it.pt
      [ -f "$c" ] && break
      [ -f $L/STOP ] && exit 0
      grep -q "FAILED" $L/chain.log 2>/dev/null && exit 0
      sleep 120
    done
    sleep 30   # let the checkpoint finish writing
    ev "$c" ${r}_m$it
  done
done
echo "$(date '+%F %T') eval queue complete" >> $L/eval.log
