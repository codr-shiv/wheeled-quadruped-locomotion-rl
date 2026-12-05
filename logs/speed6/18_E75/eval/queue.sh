#!/bin/bash
# E75 selection battery (train/branches/eval_e75.py), one evaluation at a time, 12 workers.
cd "$(dirname "$0")/../../../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
R=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_17-05-44_E75
E=logs/speed6/18_E75/eval
$PY train/branches/eval_e75.py eval S75_300 logs/speed6/17_S75/selected/model_300.pt --workers 12 >> $E/queue.log 2>&1 || exit 1
for n in 300 399 200 100; do
  echo "$(date +%T) eval E75_$n" >> $E/queue.log
  $PY train/branches/eval_e75.py eval E75_$n $R/model_$n.pt --workers 12 >> $E/queue.log 2>&1 || exit 1
done
$PY train/branches/eval_e75.py select --start S75_300 --cands E75_100 E75_200 E75_300 E75_399 >> $E/queue.log 2>&1
echo "$(date +%T) QUEUE DONE" >> $E/queue.log
