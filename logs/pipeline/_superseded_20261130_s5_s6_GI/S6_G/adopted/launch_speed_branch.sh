#!/bin/bash
# Speed branches F / G (SPEED_RESEARCH.md; offline, NOT the pipeline run). Same env as the pipeline's S6 (carried S5
# ranges, curriculum carry, seed 42) at a FIXED forward cap (default 5.5; the S6 env already has the 20 % at-cap lane
# and the wide x kernel), warm start from the S5 winner (S4 model_1500), 1000 iterations, official leg curve with
# flipped braking (the training law; nothing here changes the motor). Run names start with "branch_", so
# run_pipeline's run_dirs("e2e_S6...") never matches them.
# usage: train/branches/launch_speed_branch.sh <config.yaml> <run_name> <anchor_beta> <anchor_ckpt> [cap] [iters]
#   F: train/branches/launch_speed_branch.sh configs/branches/s6_F_best_s2_anchor.yaml branch_s6_F_bests2anchor 0.1 \
#        logs/him_rsl_rl/mjlab/deploy/dhav1w/2026-11-28_07-53-32_s2_v1/model_700.pt
#   G: train/branches/launch_speed_branch.sh configs/branches/s6_G_acs.yaml branch_s6_G_acs 0.3 \
#        logs/pipeline/S4/selected/model_1500.pt
set -e
cd "$(dirname "$0")/../.."
R=$PWD
[ $# -ge 4 ] || { echo "usage: $0 <config.yaml> <run_name> <anchor_beta> <anchor_ckpt> [cap] [iters]"; exit 2; }
CFG=$R/$1; RUN=$2; BETA=$3; ANC=$R/$4; CAP=${5:-5.5}; IT=${6:-1000}
[ -f "$CFG" ] && [ -f "$ANC" ] || { echo "missing config or anchor checkpoint"; exit 2; }
if ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1 || pgrep -f -- "--run_name $RUN" >/dev/null; then
  echo "$(date +%T) branch $RUN already exists or is running; not starting it again"; exit 0
fi
START=${XT_BRANCH_START:-$R/logs/pipeline/S4/selected/model_1500.pt}   # warm start (branch I: G model_600)
export OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XT_E2E_CONFIG=$CFG XT_CARRY_CURRICULUM=1 XT_ANCHOR_BETA=$BETA XT_ANCHOR_CKPT=$ANC
export XT_E2E_CAP=$CAP XT_E2E_CARRIED=$R/logs/pipeline/S5/carried_ranges.json
exec /home/team8914/miniconda3/envs/dhav/bin/python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S6 \
  --num_envs 4096 --device cuda:0 --max_iterations $IT --experiment_name mjlab/dhav1w/e2e --run_name "$RUN" \
  --logger tensorboard --headless --seed 42 --warm_start $START
