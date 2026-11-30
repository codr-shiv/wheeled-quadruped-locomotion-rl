#!/bin/bash
# Waits for each branch's last checkpoint, then evaluates it (eval_planB.sh). 8 CPU workers (<= 10 total).
cd "$(dirname "$0")/../.."
for run in branch_s6_kneeB branch_s6_control; do
  until ls logs/him_rsl_rl/mjlab/e2e/dhav1w/*_${run}/model_999.pt >/dev/null 2>&1; do sleep 30; done
  sleep 20
  train/branches/eval_planB.sh $(ls logs/him_rsl_rl/mjlab/e2e/dhav1w/*_${run}/model_999.pt) $run 8
done
/home/team8914/miniconda3/envs/dhav/bin/python train/branches/summarize_planB.py branch_s6_kneeB branch_s6_control
