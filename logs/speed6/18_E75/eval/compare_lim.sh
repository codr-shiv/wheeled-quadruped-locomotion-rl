#!/bin/bash
# user 2026-12-05 18:3x: evaluate the final E75 checkpoint (model_399) against Lim_33-35's submission (d32af8d), nothing else.
cd "$(dirname "$0")/../../../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
E=logs/speed6/18_E75/eval
echo "$(date +%T) eval E75_399" >> $E/compare_lim.log
$PY train/branches/eval_e75.py eval E75_399 logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_17-05-44_E75/model_399.pt --workers 12 >> $E/compare_lim.log 2>&1 || { echo FAILED >> $E/compare_lim.log; exit 1; }
echo "$(date +%T) eval LIM_d32af8d" >> $E/compare_lim.log
$PY train/branches/eval_e75.py eval LIM_d32af8d $E/LIM_d32af8d/src/final_weights.pt --workers 12 >> $E/compare_lim.log 2>&1 || { echo FAILED >> $E/compare_lim.log; exit 1; }
echo "$(date +%T) COMPARE DONE" >> $E/compare_lim.log
