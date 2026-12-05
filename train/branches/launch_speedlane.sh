#!/bin/bash
# Speed-6 curriculum stage (offline branch on top of S4V; rebuilt from s4v_high_speed.md, docs/speed6/SPEED6_REBUILD.md).
# Task S4V's environment + the config's `speed6` block; KL anchor (beta) to <anchor_ckpt>, gated to commands <= cmd_max
# (XT_ANCHOR_CMD_MAX); warm start from <warm_ckpt> with curriculum + terrain carry; ADR ranges carried from S4V.
# usage: train/branches/launch_speedlane.sh <run_name> <config.yaml> <anchor_ckpt> <beta> <cmd_max> <iters> <cap> <warm_ckpt> [seed=42]
set -e
cd "$(dirname "$0")/../.."
R=$PWD
[ $# -ge 8 ] || { sed -n 2,5p "$0"; exit 2; }
RUN=$1; CFG=$R/$2; AN=$R/$3; BETA=$4; CMAX=$5; IT=$6; CAP=$7; WARM=$R/$8; SEED=${9:-42}
CAR=$R/logs/pipeline/S4V/carried_ranges.json
for f in "$CFG" "$AN" "$WARM" "$CAR"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done
if ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1 || pgrep -f -- "--run_name $RUN " >/dev/null; then
  echo "$(date +%T) branch $RUN already exists or is running; not starting it again"; exit 0
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export XT_E2E_CONFIG=$CFG XT_CARRY_CURRICULUM=1 XT_E2E_CAP=$CAP XT_E2E_CARRIED=$CAR
export XT_ANCHOR_BETA=$BETA XT_ANCHOR_CKPT=$AN XT_ANCHOR_CMD_MAX=$CMAX
if [ -n "${XT_PYTHON:-}" ]; then
  PY_BIN=$XT_PYTHON
elif [ -x /home/team8914/miniconda3/envs/dhav/bin/python ]; then
  PY_BIN=/home/team8914/miniconda3/envs/dhav/bin/python
elif [ -x /home/robotiucs/miniconda3/envs/dhav/bin/python ]; then
  PY_BIN=/home/robotiucs/miniconda3/envs/dhav/bin/python
else
  PY_BIN=$(command -v python)
fi
exec "$PY_BIN" scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V \
  --num_envs 4096 --device cuda:0 --max_iterations $IT --experiment_name mjlab/dhav1w/e2e --run_name "$RUN" \
  --logger tensorboard --headless --seed $SEED --warm_start $WARM
