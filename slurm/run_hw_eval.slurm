#!/usr/bin/env bash
# Slurm CPU launcher for the full 236-scenario XTerra DHAV-1W Hardware Readiness Evaluation Suite.
# Runs on CPU partition (no GPU queue wait required for MuJoCo sim2sim + CPU inference timing).
#
# Usage:
#   sbatch VINAMRA_RL/run_hw_eval.slurm
#   POLICY=logs/pipeline_cts/S4V/selected/export/final.pt TRAIN_LOG_DIR=logs/pipeline_cts/S4V sbatch VINAMRA_RL/run_hw_eval.slurm
#
#SBATCH --job-name=xt-hweval
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=VINAMRA_RL/hw_eval_%j.log

set -euo pipefail

REPO="/iitjhome/apaul_rs/Vinamra and Parneeka/VINAMRA_RL/xterra_high_speed_challenge"
CONDA_SH="/scratch/apps/packages/anaconda3/etc/profile.d/conda.sh"
CONDA_ENV="${CONDA_ENV:-dhav}"

POLICY="${POLICY:-submission/final.pt}"
DEPLOY="${DEPLOY:-submission/deploy.yaml}"
AGENT="${AGENT:-submission/agent.yaml}"
CHECKPOINT="${CHECKPOINT:-submission/final_weights.pt}"
TRAIN_LOG_DIR="${TRAIN_LOG_DIR:-logs/pipeline/S4V}"
ACTUATOR_MODEL="${ACTUATOR_MODEL:-xterra2026}"
WORKERS="${WORKERS:-16}"
OUT_DIR="${OUT_DIR:-analysis/hw_readiness_${SLURM_JOB_ID:-local}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "$REPO"
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV"

export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export GIT_PYTHON_REFRESH=quiet
# Avoid OpenGL/EGL import crash on CPU-only compute nodes lacking libEGL
if ! ldconfig -p 2>/dev/null | grep -q "libEGL.so"; then
  export MUJOCO_GL="${MUJOCO_GL:-glfw}"
fi

echo "[hw_eval] host=$(hostname) job=${SLURM_JOB_ID:-local} policy=$POLICY out=$OUT_DIR"
python -u train/eval/hw_readiness_eval.py \
  --policy "$POLICY" \
  --deploy "$DEPLOY" \
  --agent "$AGENT" \
  --checkpoint "$CHECKPOINT" \
  --train-log-dir "$TRAIN_LOG_DIR" \
  --actuator-model "$ACTUATOR_MODEL" \
  --workers "$WORKERS" \
  --out "$OUT_DIR" \
  $EXTRA_ARGS

