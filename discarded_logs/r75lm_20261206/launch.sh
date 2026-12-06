#!/bin/bash
# Round 6 (2026-12-06 ~07:50): r75l = r75l.yaml from r75g_299; r75m = r75l.yaml from r75c_299.
# KL anchor 0.35 = s75_300, cap 7.5, 300 it, seed 42; smoke r75l (256 x 4).
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python; D=discarded_logs/r75lm_20261206; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
WJ=$(ls -d $RD/*_branch_speed6_r75g | tail -1)/model_299.pt; WK=$(ls -d $RD/*_branch_speed6_r75c | tail -1)/model_299.pt
AN=logs/speed6/s75/selected/model_300.pt
( export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XT_E2E_CONFIG=$R/r75/r75l.yaml XT_CARRY_CURRICULUM=1 \
    XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json XT_ANCHOR_BETA=0.35 XT_ANCHOR_CKPT=$R/$AN XT_ANCHOR_CMD_MAX=7.5
  $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --num_envs 256 --device cuda:0 --max_iterations 4 \
    --experiment_name mjlab/dhav1w/e2e --run_name smoke_r75l --logger tensorboard --headless --seed 42 --warm_start $R/$WJ ) \
    > $D/smoke/smoke_r75l.log 2>&1 || { echo "$(date +%T) SMOKE r75l FAILED"; exit 1; }
mv $RD/*_smoke_r75l $D/smoke/; echo "$(date +%T) smoke r75l ok"
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75l r75/r75l.yaml $AN 0.35 7.5 300 7.5 $WJ > $D/train_r75l.log 2>&1 < /dev/null &
sleep 20
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75m r75/r75l.yaml $AN 0.35 7.5 300 7.5 $WK > $D/train_r75m.log 2>&1 < /dev/null &
sleep 20
echo "$(date +%T) launched r75l r75m"
