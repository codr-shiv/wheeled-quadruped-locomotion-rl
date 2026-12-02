#!/bin/bash
# X2b (user 2026-12-02 ~23:15 "Continue x2 for 400 more iterations, same recipe"): stage5 config, warm x2 model_399,
# 400 it, cap 7.0, KL anchor 0.3 to x2 model_399 at every command; then lite evals of m200 and m399 (after other evals).
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/speed6; TB=logs/him_rsl_rl/mjlab/e2e/dhav1w
M=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-02_20-04-52_branch_speed6_x2_anchor399/model_399.pt
bash train/branches/launch_speedlane.sh branch_speed6_x2b_cont configs/branches/speed6_stage5.yaml $M 0.3 "" 400 7.0 $M > $L/branch_speed6_x2b_cont.train.log 2>&1
echo "$(date '+%F %T') X2b training done" >> $L/chain.log
for n in 399 200; do
  ck=$(ls -d $TB/*_branch_speed6_x2b_cont | tail -1)/model_$n.pt; t=x2b_m$n
  [ -f "$ck" ] || { echo "$(date '+%F %T') eval $t skipped" >> $L/eval.log; continue; }
  while pgrep -f "eval_speed6.py|eval_speed6_lite.py|terrain_broad.py|deploy_audit.py" >/dev/null; do sleep 60; done
  echo "$(date '+%F %T') eval $t <- $ck" >> $L/eval.log
  $PY train/branches/eval_speed6_lite.py "$ck" $t > $L/eval/$t.log 2>&1
  echo "$(date '+%F %T') eval $t rc $?" >> $L/eval.log
done
