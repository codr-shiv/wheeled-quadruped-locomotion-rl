#!/bin/bash
# Round 4 (2026-12-06 ~05:50): r75i = r75c.yaml continued from r75c_299 (+300 it); r75h = r75h.yaml (r75c + sustained_torque x2)
# from r75c_299. KL anchor 0.35 = s75_300, cap 7.5, seed 42. Waits for r75f / r75g to finish; smoke r75h (256 x 4).
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python; D=discarded_logs/r75hi_20261206; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
WARM=$(ls -d $RD/*_branch_speed6_r75c | tail -1)/model_299.pt; AN=logs/speed6/s75/selected/model_300.pt
while [ -n "$(ps -eo args | grep -E -- '--run_name branch_speed6_r75[fg] ' | grep -v grep)" ]; do sleep 20; done
( export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XT_E2E_CONFIG=$R/r75/r75h.yaml XT_CARRY_CURRICULUM=1 \
    XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json XT_ANCHOR_BETA=0.35 XT_ANCHOR_CKPT=$R/$AN XT_ANCHOR_CMD_MAX=7.5
  $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --num_envs 256 --device cuda:0 --max_iterations 4 \
    --experiment_name mjlab/dhav1w/e2e --run_name smoke_r75h --logger tensorboard --headless --seed 42 --warm_start $R/$WARM ) \
    > $D/smoke/smoke_r75h.log 2>&1 || { echo "$(date +%T) SMOKE r75h FAILED"; exit 1; }
mv $RD/*_smoke_r75h $D/smoke/; echo "$(date +%T) smoke r75h ok"
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75i r75/r75c.yaml $AN 0.35 7.5 300 7.5 $WARM > $D/train_r75i.log 2>&1 < /dev/null &
sleep 20
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75h r75/r75h.yaml $AN 0.35 7.5 300 7.5 $WARM > $D/train_r75h.log 2>&1 < /dev/null &
sleep 20
echo "$(date +%T) launched r75i r75h"
