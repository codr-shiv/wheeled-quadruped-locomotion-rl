#!/bin/bash
# FT2 gate, parallel (user 2026-12-06 ~13:50: "keep evaluating on parallel and on 14 workers"; replaces queue.sh after
# its FT1_300 evaluation, which keeps running with 12 workers). 14 simulation workers in total: two checkpoints at a
# time x 7 workers (FT2a_300 + FT2b_300, then FT2a_399 + FT2b_399), each pair as soon as its checkpoints exist and
# FT1_300's evaluation has ended; then the training health checks, the GPU self-collision census of all five (after
# both trainings ended) and the selection -> select.log.
cd "$(dirname "$0")/../../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
G="$PY train/branches/eval_robust.py"
Q=logs/finetune/FT2; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w; FT1=logs/finetune/FT1/selected/model_300.pt
ck() { echo "$(ls -d $RD/*_${1%_*} | tail -1)/model_${1#*_}.pt"; }
echo "$(date +%T) waiting for FT1_300's evaluation"
while pgrep -f "eval_robust.py eval FT2 FT1_300" >/dev/null; do sleep 20; done
tail -1 $Q/eval_FT1_300.log
for pair in "FT2a_300 FT2b_300" "FT2a_399 FT2b_399"; do
  for t in $pair; do until [ -f "$(ck $t)" ]; do sleep 30; done; done
  echo "$(date +%T) eval $pair (7 workers each)"
  for t in $pair; do
    $G eval FT2 $t "$(ck $t)" --cap 7.0 --workers 7 > $Q/eval_$t.log 2>&1 || echo "$(date +%T) eval $t FAILED" &
  done
  wait
  for t in $pair; do tail -1 $Q/eval_$t.log; done
done
for a in FT2a FT2b; do
  while pgrep -f -- "--run_name $a " >/dev/null; do sleep 30; done
  $PY train/branches/check_training.py logs/finetune/$a.train.log --lanes --json $Q/health_$a.json > $Q/health_$a.log 2>&1 \
    || echo "$(date +%T) HEALTH CHECK FAILED for $a (see $Q/health_$a.log)"
  tail -1 $Q/health_$a.log
done
echo "$(date +%T) census"
for t in FT1_300 FT2a_300 FT2a_399 FT2b_300 FT2b_399; do
  if [ $t = FT1_300 ]; then c=$FT1; else c=$(ck $t); fi
  $G eval FT2 $t $c --cap 7.0 --workers 7 --census > $Q/census_$t.log 2>&1 || echo "$(date +%T) census $t FAILED"
done
$G select FT2 --start FT1_300 --cands FT2a_300 FT2a_399 FT2b_300 FT2b_399 --cap 7.0 > $Q/select.log 2>&1
cat $Q/select.log
echo "$(date +%T) FT2 queue done"
