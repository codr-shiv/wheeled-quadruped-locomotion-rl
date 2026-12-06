#!/bin/bash
# Round 8 (2026-12-06 ~11:20, user: "Yes, round 8" - yaw at speed): r75r = r75r.yaml (yaw-at-speed lane 20 % on flat /
# rough, envelope 2.943 unchanged), r75s = r75s.yaml (same at 10 %); 150 it each from r75l_299, KL anchor 0.35 =
# s75_300, cap 7.5, seed 42. Waits for r75p / r75q (GPU); smoke r75r (256 x 4).
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python; D=discarded_logs/r75rs_20261206; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
W=$(ls -d $RD/*_branch_speed6_r75l | tail -1)/model_299.pt; AN=logs/speed6/s75/selected/model_300.pt
until grep -q "launched r75p r75q" discarded_logs/r75pq_20261206/launch.log 2>/dev/null; do sleep 20; done
while [ -n "$(ps -eo args | grep -E -- '--run_name branch_speed6_r75[pq] ' | grep -v grep)" ]; do sleep 20; done
mkdir -p $D/smoke
( export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XT_E2E_CONFIG=$R/r75/r75r.yaml XT_CARRY_CURRICULUM=1 \
    XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json XT_ANCHOR_BETA=0.35 XT_ANCHOR_CKPT=$R/$AN XT_ANCHOR_CMD_MAX=7.5
  $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --num_envs 256 --device cuda:0 --max_iterations 4 \
    --experiment_name mjlab/dhav1w/e2e --run_name smoke_r75r --logger tensorboard --headless --seed 42 --warm_start $R/$W ) \
    > $D/smoke/smoke_r75r.log 2>&1 || { echo "$(date +%T) SMOKE r75r FAILED"; exit 1; }
mv $RD/*_smoke_r75r $D/smoke/; echo "$(date +%T) smoke r75r ok"
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75r r75/r75r.yaml $AN 0.35 7.5 150 7.5 $W > $D/train_r75r.log 2>&1 < /dev/null &
sleep 20
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75s r75/r75s.yaml $AN 0.35 7.5 150 7.5 $W > $D/train_r75s.log 2>&1 < /dev/null &
sleep 20
echo "$(date +%T) launched r75r r75s"
