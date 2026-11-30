#!/bin/bash
# Offline speed-push branch (NOT the pipeline run; SPEED_PUSH_PLAN.md plan B). Same env as the pipeline's S6_4.44
# (logs/pipeline/S6_4.44/stage_env.json: cap 4.44, carried S5 ranges, KL anchor 0.1 to the S5 winner, curriculum carry,
# seed 42), warm start from the S5 winner, 1000 iterations. Run names start with "branch_", so run_pipeline's
# run_dirs("e2e_S6...") never matches them.
# usage: train/branches/launch_s6_branch.sh <config.yaml> <run_name>
set -e
cd "$(dirname "$0")/../.."
R=$PWD
export OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XT_E2E_CONFIG=$R/$1 XT_CARRY_CURRICULUM=1 XT_ANCHOR_BETA=0.1 XT_ANCHOR_CKPT=$R/logs/pipeline/S4/selected/model_1500.pt
export XT_E2E_CAP=4.44 XT_E2E_CARRIED=$R/logs/pipeline/S5/carried_ranges.json
exec /home/team8914/miniconda3/envs/dhav/bin/python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S6 \
  --num_envs 4096 --device cuda:0 --max_iterations 1000 --experiment_name mjlab/dhav1w/e2e --run_name "$2" \
  --logger tensorboard --headless --seed 42 --warm_start $R/logs/pipeline/S4/selected/model_1500.pt
