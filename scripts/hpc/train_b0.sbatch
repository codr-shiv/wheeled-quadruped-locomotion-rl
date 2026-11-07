#!/usr/bin/env bash
# B0 training (MASTER_PLAN.md §6). Submit from the login node, e.g.
#   B1 probe : STAGE=B1 NUM_ENVS=4096 MAX_ITER=500  sbatch --job-name=b1_probe scripts/hpc/train_b0.sbatch 1
#   B1 full  : STAGE=B1 NUM_ENVS=4096 MAX_ITER=3000 sbatch --job-name=b1_full  scripts/hpc/train_b0.sbatch 1
#   G2 probe : STAGE=G2 NUM_ENVS=4096 MAX_ITER=800 DONOR=<B1 model_N.pt> sbatch --job-name=g2_probe_s1 scripts/hpc/train_b0.sbatch 1
#   resume   : STAGE=B1 NUM_ENVS=4096 MAX_ITER=3000 RESUME_RUN=<run dir name> RESUME_CKPT=model_N.pt \
#              sbatch --job-name=b1_full_part2 scripts/hpc/train_b0.sbatch 1   (MAX_ITER = iterations to ADD)
# Arg 1: seed. Env: STAGE (B1|G2), NUM_ENVS, MAX_ITER, DONOR (G2 fresh: required), RESUME_RUN/RESUME_CKPT.
# G2 sets the warm-start guards itself: leg std floor 0.6, critic warm-up 50 it.
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
SEED="${1:?usage: sbatch train_b0.sbatch <seed>}"
STAGE="${STAGE:?set STAGE=B1 or STAGE=G2}"
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITER="${MAX_ITER:-2500}"
TASK="xTerra-Mjlab-Velocity-Dhav1w-B0-$STAGE"
cd "$REPO"

CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"

WARM=()
if [ -n "${RESUME_RUN:-}" ]; then
  # Continue the SAME run: optimizer, iteration counter and curriculum restored.
  WARM=(--resume true --load_run "$RESUME_RUN" --checkpoint "${RESUME_CKPT:?set RESUME_CKPT=model_N.pt}")
elif [ "$STAGE" = "G2" ]; then
  DONOR="${DONOR:?G2 needs DONOR=<B1 model_N.pt>}"
  [ -f "$DONOR" ] || { echo "STOP: donor checkpoint missing: $DONOR"; exit 1; }
  WARM=(--warm_start "$(realpath "$DONOR")")
  export XTERRA_WARM_START_LEG_STD="${LEG_STD:-0.6}"
  export XT_CRITIC_WARMUP="${XT_CRITIC_WARMUP:-50}"
fi

COMMIT="$(cat "$REPO/.commit" 2>/dev/null || true)"
# Refuse to train on code of unknown version: an empty .commit (job b1_gate, 581409)
# meant the upload had not landed and the job ran the previous code.
[[ "$COMMIT" =~ ^[0-9a-f]{7,40}$ ]] || { echo "STOP: .commit is '$COMMIT' (empty or not a hash). Re-run the laptop commit + rsync first."; exit 1; }
RUN_NAME="${SLURM_JOB_NAME:-b0}_s${SEED}_${COMMIT}_$(date +%m%d_%H%M)"
echo "task=$TASK seed=$SEED envs=$NUM_ENVS iters=$MAX_ITER donor=${DONOR:-none} run=$RUN_NAME"
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -W ignore scripts/test_b0.py --unit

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

echo "=== B0 DONE: $RUN_NAME ==="
