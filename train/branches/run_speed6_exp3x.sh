#!/bin/bash
# 2-hour stability-without-speed-loss experiments (user 2026-12-02 ~20:00 "Yes, start all three"):
#  X1 evaluate stage5 model_600 / model_700 (no training);
#  X2 stage5 config from stage4 m399, 400 it, KL anchor 0.3 to stage4 m399 at EVERY command (XT_ANCHOR_CMD_MAX unset);
#  X3 stage4 config from stage5 m800, 300 it (speed recovery), anchor as every speed-6 stage (S4V m3000, <= 5.5).
# X2 and X3 train in parallel (2 GPU trainings); evaluations one at a time (eval_speed6_lite.py), after other evals.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
L=logs/speed6; TB=logs/him_rsl_rl/mjlab/e2e/dhav1w; S4V=logs/pipeline/S4V/selected/model_3000.pt
ck() { ls -d $TB/*_"$1" 2>/dev/null | tail -1 | sed "s|$|/model_$2.pt|"; }
M399=$(ck branch_speed6_stage4 399); M800=$(ck branch_speed6_stage5 800)
echo "$(date '+%F %T') X2/X3 start" >> $L/chain.log
bash train/branches/launch_speedlane.sh branch_speed6_x2_anchor399 configs/branches/speed6_stage5.yaml $M399 0.3 "" 400 7.0 $M399 > $L/branch_speed6_x2_anchor399.train.log 2>&1 &
sleep 90
bash train/branches/launch_speedlane.sh branch_speed6_x3_recover configs/branches/speed6_stage4.yaml $S4V 0.3 5.5 300 7.0 $M800 > $L/branch_speed6_x3_recover.train.log 2>&1 &
ev() {   # ckpt tag
  [ -f "$1" ] || { echo "$(date '+%F %T') eval $2 skipped: no $1" >> $L/eval.log; return; }
  [ -f $L/eval/$2/summary.json ] && return
  while pgrep -f "eval_speed6.py|eval_speed6_lite.py|terrain_broad.py|deploy_audit.py" >/dev/null; do sleep 60; done
  echo "$(date '+%F %T') eval $2 <- $1" >> $L/eval.log
  $PY train/branches/eval_speed6_lite.py "$1" "$2" > $L/eval/$2.log 2>&1
  echo "$(date '+%F %T') eval $2 rc $?" >> $L/eval.log
}
ev $(ck branch_speed6_stage5 600) stage5_m600
ev $(ck branch_speed6_stage5 700) stage5_m700
wait
echo "$(date '+%F %T') X2/X3 training done" >> $L/chain.log
ev $(ck branch_speed6_x2_anchor399 399) x2_m399
ev $(ck branch_speed6_x3_recover 299) x3_m299
ev $(ck branch_speed6_x2_anchor399 200) x2_m200
echo "$(date '+%F %T') experiments complete" >> $L/chain.log
