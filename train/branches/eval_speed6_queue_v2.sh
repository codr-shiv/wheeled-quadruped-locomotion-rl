#!/bin/bash
# Evaluates, one at a time, the checkpoints that matter (user 2026-12-02 15:1x): stage1 model_200 (the doc's 1/72
# pick) and stage2 model_200 / model_399 (model_399 = the doc's 6.55 m/s), as soon as each exists, with
# train/branches/eval_speed6.py (S4V m3000 reference already in logs/speed6/eval/S4V_m3000/).
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
TB=logs/him_rsl_rl/mjlab/e2e/dhav1w; L=logs/speed6; mkdir -p $L/eval
ev() {   # ckpt tag
  [ -f $L/eval/$2/summary.json ] && return
  echo "$(date '+%F %T') eval $2 <- $1" >> $L/eval.log
  $PY train/branches/eval_speed6.py "$1" "$2" > $L/eval/$2.log 2>&1
  echo "$(date '+%F %T') eval $2 rc $?" >> $L/eval.log
}
for x in stage1:200 stage2:200 stage2:399; do
  r=${x%%:*}; it=${x##*:}
  while :; do
    c=$(ls -d $TB/*_branch_speed6_$r 2>/dev/null | tail -1)/model_$it.pt
    [ -f "$c" ] && break
    [ -f $L/STOP2 ] && exit 0
    grep -q "FAILED" $L/chain.log 2>/dev/null && exit 0
    sleep 120
  done
  sleep 30
  ev "$c" ${r}_m$it
done
echo "$(date '+%F %T') eval queue v2 complete" >> $L/eval.log
