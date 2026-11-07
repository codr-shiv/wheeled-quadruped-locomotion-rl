#!/usr/bin/env bash
# R1 training run (plan/single_run.md). Submit from the login node:
#   sbatch --job-name=r1_s1 scripts/hpc/train_r1.sbatch 1
#   sbatch --job-name=r1_s2 scripts/hpc/train_r1.sbatch 2
# Arg 1: seed. Optional env overrides: WS, DONOR, NUM_ENVS, MAX_ITER, TASK,
# LEG_STD (set LEG_STD= empty to keep the donor's leg std).
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail

SEED="${1:?usage: sbatch train_r1.sbatch <seed>}"
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
# DONOR= (empty) trains from scratch; unset uses the E2 donor.
DONOR="${DONOR-$WS/donors/baseline_e2_1798/model_1798.pt}"
NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITER="${MAX_ITER:-4000}"
TASK="${TASK:-xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2-R1}"
cd "$REPO"

# Shared, read-only env (never pip install into it); load OUR xterra_loco, not
# the editable install that points at another checkout.
CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Floor the 12 leg action stds after the warm start (wheels keep the donor's).
export XTERRA_WARM_START_LEG_STD="${LEG_STD-0.6}"

python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"
WARM=()
if [ -n "$DONOR" ]; then
  [ -f "$DONOR" ] || { echo "STOP: donor checkpoint missing: $DONOR"; exit 1; }
  WARM=(--warm_start "$DONOR")
else
  echo "from scratch (no donor)"
fi

COMMIT="$(cat "$REPO/.commit" 2>/dev/null || echo nocommit)"
RUN_NAME="${SLURM_JOB_NAME:-r1}_s${SEED}_${COMMIT}_$(date +%m%d_%H%M)"
echo "task=$TASK seed=$SEED envs=$NUM_ENVS iters=$MAX_ITER donor=$DONOR leg_std=$XTERRA_WARM_START_LEG_STD run=$RUN_NAME"
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python scripts/test_r1_mirror.py

python scripts/mjlab/train.py \
    --task "$TASK" \
    --num_envs "$NUM_ENVS" \
    --device cuda:0 \
    --max_iterations "$MAX_ITER" \
    --seed "$SEED" \
    --run_name "$RUN_NAME" \
    ${WARM[@]+"${WARM[@]}"} \
    --logger tensorboard \
    --headless

echo "=== R1 DONE: $RUN_NAME ==="
