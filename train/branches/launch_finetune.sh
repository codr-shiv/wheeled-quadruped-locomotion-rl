#!/bin/bash
# Fine-tune stage FT<n> (docs/finetune/FT1.md): task E2E-PBT = S4V's environment + the config's speed6 block with the
# config's reward-group scales (fine_tune block); warm start from <warm_ckpt> with curriculum + terrain carry; KL anchor
# (beta) to <anchor_ckpt> at EVERY command (no XT_ANCHOR_CMD_MAX); domain-randomisation and (frozen) force ranges =
# S4V's carried ranges. The same environment variables the GPU3 PBT worker set (commit 055e690 fine_tune/pbt/worker.py),
# with every other XT_* switch scrubbed as it did.
# usage: train/branches/launch_finetune.sh <run_name> <config.yaml> <anchor_ckpt> <beta> <iters> <cap> <warm_ckpt> <seed>
#        XT_NUM_ENVS=512 (smoke runs; default 4096)
set -e
cd "$(dirname "$0")/../.."
R=$PWD
[ $# -ge 8 ] || { sed -n 2,8p "$0"; exit 2; }
RUN=$1; CFG=$R/$2; AN=$R/$3; BETA=$4; IT=$5; CAP=$6; WARM=$R/$7; SEED=$8
CAR=$R/logs/pipeline/S4V/carried_ranges.json
for f in "$CFG" "$AN" "$WARM" "$CAR"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done
if ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1 || pgrep -f -- "--run_name $RUN " >/dev/null; then
  echo "$(date +%T) fine-tune $RUN already exists or is running; not starting it again"; exit 0
fi
for v in XT_REWARD_SCALES XT_PBT_SCALES XT_E2E_PHASE XT_E2E_LAT_CEIL XT_STD_ANNEAL XT_ANCHOR_SCALE XT_STD_TIMING \
         XT_ACT_PERTURB XT_ANCHOR_CMD_MAX XT_EVAL_WHEEL_WMAX XT_EVAL_WHEEL_MODE XT_WHEEL_W XT_WHEEL_MODE XT_WHEEL_ERA \
         XT_RUN_PREFIX; do unset "$v"; done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export XT_E2E_CONFIG=$CFG XT_E2E_CAP=$CAP XT_E2E_CARRIED=$CAR XT_CARRY_CURRICULUM=1
export XT_ANCHOR_BETA=$BETA XT_ANCHOR_CKPT=$AN
if [ -n "${XT_PYTHON:-}" ]; then
  PY_BIN=$XT_PYTHON
elif [ -x /home/team8914/miniconda3/envs/dhav/bin/python ]; then
  PY_BIN=/home/team8914/miniconda3/envs/dhav/bin/python
else
  PY_BIN=$(command -v python)
fi
exec "$PY_BIN" scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT \
  --num_envs ${XT_NUM_ENVS:-4096} --device cuda:0 --max_iterations $IT --experiment_name mjlab/dhav1w/e2e --run_name "$RUN" \
  --logger tensorboard --headless --seed $SEED --warm_start $WARM
