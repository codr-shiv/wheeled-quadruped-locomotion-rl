#!/bin/bash
# Round 2 (2026-12-06 ~04:55): r75d (r75b + sustained_torque x2) and r75e (r75b + self_clearance x2); smoke 256 x 4
# each, then 300 it, warm r75_399, KL anchor 0.35 = s75_300, cap 7.5, seed 42.
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python; D=discarded_logs/r75de_20261206; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
WARM=$(ls -d $RD/*_branch_speed6_r75 | tail -1)/model_399.pt; AN=logs/speed6/s75/selected/model_300.pt
for a in r75d r75e; do
  ( export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XT_E2E_CONFIG=$R/r75/$a.yaml XT_CARRY_CURRICULUM=1 \
      XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json XT_ANCHOR_BETA=0.35 XT_ANCHOR_CKPT=$R/$AN XT_ANCHOR_CMD_MAX=7.5
    $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --num_envs 256 --device cuda:0 --max_iterations 4 \
      --experiment_name mjlab/dhav1w/e2e --run_name smoke_$a --logger tensorboard --headless --seed 42 --warm_start $WARM ) \
      > $D/smoke/smoke_$a.log 2>&1 || { echo "$(date +%T) SMOKE $a FAILED"; exit 1; }
  mv $RD/*_smoke_$a $D/smoke/
  echo "$(date +%T) smoke $a ok"
done
for a in r75d r75e; do
  setsid nohup train/branches/launch_speedlane.sh branch_speed6_$a r75/$a.yaml $AN 0.35 7.5 300 7.5 ${WARM#$R/} \
      > $D/train_$a.log 2>&1 < /dev/null &
  sleep 20
done
echo "$(date +%T) launched r75d r75e"
