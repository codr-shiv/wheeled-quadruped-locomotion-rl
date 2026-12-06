#!/bin/bash
# Convergence v2 (docs/convergence/ACTION_STD_CONVERGENCE.md; design: docs/handover/e2e_live/STD_CONVERGENCE.md).
# Takes a finished candidate policy to mean action std 0.25 (organisers: < 0.3) without the drift that broke v1
# (82/288 falls): anchor to the candidate itself scaled by the CURRENT std (XT_ANCHOR_SCALE=current, keeps pace with
# PPO's 1/sigma^2 pull), the old exploration noise moved into the environment (XT_ACT_PERTURB=1: total action noise
# stays at its start level while the policy's own std goes down), std set before each rollout (XT_STD_TIMING=after),
# a slower anneal (ANNEAL iterations) and a short hold, entropy 0. Same env as the candidate's own training.
# Method A = beta 3.0, method B = beta 0.3 (the only difference). train/run_all.py step 4 (C75) = method B on FT1_300.
# usage: train/branches/launch_conv2.sh <run_name> <candidate_ckpt> <config.yaml> <task> <cap> <carried.json>
#                                       [anneal_iters=1000] [iters=1200] [anchor_beta=0.3] [perturb=1.0] [seed=42]
# e.g. C75:  train/branches/launch_conv2.sh C75 logs/finetune/FT1/selected/model_300.pt configs/branches/FT1.yaml \
#              xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT 7 logs/pipeline/S4V/carried_ranges.json 1000 1200 0.3 1.0 42
set -e
cd "$(dirname "$0")/../.."
R=$PWD
[ $# -ge 6 ] || { sed -n 2,13p "$0"; exit 2; }
RUN=$1; CK=$R/$2; CFG=$R/$3; TASK=$4; CAP=$5; CAR=$R/$6; AN=${7:-1000}; IT=${8:-1200}; BETA=${9:-0.3}; PERT=${10:-1.0}
SEED=${11:-42}
for f in "$CK" "$CFG" "$CAR"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done
if ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1 || pgrep -f -- "--run_name $RUN " >/dev/null; then
  echo "$(date +%T) branch $RUN already exists or is running; not starting it again"; exit 0
fi
# every other XT_* switch scrubbed (as launch_finetune.sh does): the anchor applies at every command
# (no XT_ANCHOR_CMD_MAX) and the wheels are the organisers' 35 rad/s (XT_WHEEL_ERA unset = w35)
for v in XT_REWARD_SCALES XT_PBT_SCALES XT_E2E_PHASE XT_E2E_LAT_CEIL XT_ANCHOR_CMD_MAX XT_EVAL_WHEEL_WMAX \
         XT_EVAL_WHEEL_MODE XT_WHEEL_W XT_WHEEL_MODE XT_WHEEL_ERA XT_RUN_PREFIX; do unset "$v"; done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XT_E2E_CONFIG=$CFG XT_CARRY_CURRICULUM=1 XT_E2E_CAP=$CAP XT_E2E_CARRIED=$CAR
export XT_ANCHOR_BETA=$BETA XT_ANCHOR_CKPT=$CK XT_ANCHOR_SCALE=current
export XT_ENTROPY_COEF=0.0 XT_STD_ANNEAL=0.25,$AN XT_STD_TIMING=after XT_ACT_PERTURB=$PERT
if [ -n "${XT_PYTHON:-}" ]; then
  PY_BIN=$XT_PYTHON
elif [ -x ~/miniconda3/envs/dhav/bin/python ]; then
  PY_BIN=~/miniconda3/envs/dhav/bin/python
elif [ -x "$HOME/miniconda3/envs/dhav/bin/python" ]; then
  PY_BIN=$HOME/miniconda3/envs/dhav/bin/python
else
  PY_BIN=$(command -v python)
fi
echo "$(date '+%F %T') conv2 $RUN: start $2 beta $BETA anneal 0.25 over $AN it, $IT it, perturb $PERT, seed $SEED," \
     "task $TASK cap $CAP config $3 (sha256 $(sha256sum "$CK" | cut -c1-16))"
exec "$PY_BIN" scripts/mjlab/train.py --task $TASK \
  --num_envs 4096 --device cuda:0 --max_iterations $IT --experiment_name mjlab/dhav1w/e2e --run_name "$RUN" \
  --logger tensorboard --headless --seed $SEED --warm_start $CK
