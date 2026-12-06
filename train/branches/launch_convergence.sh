#!/bin/bash
# Convergence stage C<n> (docs/convergence/C75.md; method A of docs/convergence/ACTION_STD_CONVERGENCE.md): takes the
# last fine-tune stage's selected checkpoint to mean action std <std_target> (organisers: < 0.3) in that stage's OWN
# environment (task E2E-PBT, the same config, cap and carried ranges as launch_finetune.sh), with conv2's mechanism
# (xterra_loco/mjlab/rl/anchored_ppo.py):
#   * warm start AND frozen KL-anchor reference = <start_ckpt> itself, beta <beta> (method A: 3.0), at EVERY command;
#   * anchor scaled by the CURRENT std (XT_ANCHOR_SCALE=current);
#   * every std entry geometric to <std_target> over <anneal> iterations, then held, not learned (XT_STD_ANNEAL),
#     stepped after each update (XT_STD_TIMING=after);
#   * the removed policy noise put back into the environment as an action perturbation (XT_ACT_PERTURB=<perturb>);
#   * entropy bonus 0.
# Every other XT_* switch is scrubbed (as launch_finetune.sh does), so a stale shell cannot change the run.
# usage: train/branches/launch_convergence.sh <run_name> <config.yaml> <start_ckpt> <beta> <iters> <cap> <seed> \
#                                             <std_target> <anneal> <perturb>
set -e
cd "$(dirname "$0")/../.."
R=$PWD
[ $# -ge 10 ] || { sed -n 2,14p "$0"; exit 2; }
RUN=$1; CFG=$R/$2; CK=$R/$3; BETA=$4; IT=$5; CAP=$6; SEED=$7; STD=$8; AN=$9; PERT=${10}
CAR=$R/logs/pipeline/S4V/carried_ranges.json
for f in "$CFG" "$CK" "$CAR"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done
if ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1 || pgrep -f -- "--run_name $RUN " >/dev/null; then
  echo "$(date +%T) convergence $RUN already exists or is running; not starting it again"; exit 0
fi
for v in XT_REWARD_SCALES XT_PBT_SCALES XT_E2E_PHASE XT_E2E_LAT_CEIL XT_STD_ANNEAL XT_ANCHOR_SCALE XT_STD_TIMING \
         XT_ACT_PERTURB XT_ANCHOR_CMD_MAX XT_EVAL_WHEEL_WMAX XT_EVAL_WHEEL_MODE XT_WHEEL_W XT_WHEEL_MODE XT_WHEEL_ERA \
         XT_RUN_PREFIX XT_ENTROPY_COEF XT_WARM_STD_SCALE; do unset "$v"; done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export XT_E2E_CONFIG=$CFG XT_E2E_CAP=$CAP XT_E2E_CARRIED=$CAR XT_CARRY_CURRICULUM=1
export XT_ANCHOR_BETA=$BETA XT_ANCHOR_CKPT=$CK XT_ANCHOR_SCALE=current
export XT_ENTROPY_COEF=0.0 XT_STD_ANNEAL=$STD,$AN XT_STD_TIMING=after XT_ACT_PERTURB=$PERT
if [ -n "${XT_PYTHON:-}" ]; then
  PY_BIN=$XT_PYTHON
elif [ -x /home/team8914/miniconda3/envs/dhav/bin/python ]; then
  PY_BIN=/home/team8914/miniconda3/envs/dhav/bin/python
elif [ -x /home/robotiucs/miniconda3/envs/dhav/bin/python ]; then
  PY_BIN=/home/robotiucs/miniconda3/envs/dhav/bin/python
else
  PY_BIN=$(command -v python)
fi
exec "$PY_BIN" scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT \
  --num_envs 4096 --device cuda:0 --max_iterations $IT --experiment_name mjlab/dhav1w/e2e --run_name "$RUN" \
  --logger tensorboard --headless --seed $SEED --warm_start $CK
