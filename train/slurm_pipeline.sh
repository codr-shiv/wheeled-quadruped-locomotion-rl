#!/usr/bin/env bash
# SLURM launcher for the symmetric-critic ablation (clusters have no systemd, so train/launch.sh does not apply).
#
#   cd <repo> && CONDA_ENV=dhav sbatch -p <gpu partition> train/slurm_pipeline.sh
#
# Runs `train/run_pipeline.py run`, which resumes from $XT_PIPE_DIR/state.json and the last checkpoint, so the same
# command restarts it after a time limit or a crash. The run writes to its own pipeline folder
# (logs/pipeline_symcritic, runs named symcritic_S*), never to the tracked reference logs in logs/pipeline/.
# Each job queues its successor (afterany) unless XT_NO_CHAIN=1; a paused or failed pipeline cancels the successor.
# Stop by hand: touch logs/pipeline_symcritic/STOP (clean stop after the current checkpoint), then scancel.
#
# Resources: 1 GPU (~9 GB), the trainer plus `gates.workers` (8) CPU simulation workers of up to ~5 GB RSS each.
#SBATCH --job-name=xt-symc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --time=5-00:00:00
#SBATCH --output=slurm-xt-symc-%j.out
set -uo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$REPO" || exit 1

# Python environment: CONDA_ENV (+ optional CONDA_SH), or whatever python is already active at submit time.
if [ -n "${CONDA_ENV:-}" ]; then
  # shellcheck disable=SC1090
  source "${CONDA_SH:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh}"
  conda activate "$CONDA_ENV"
fi
PY="${PY:-$(command -v python)}"

# PYTHONPATH must point at THIS repo: a shared env may have xterra_loco installed as a link to another copy.
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1 GIT_PYTHON_REFRESH=quiet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       PY
export XT_PIPE_DIR="${XT_PIPE_DIR:-logs/pipeline_symcritic}" XT_RUN_PREFIX="${XT_RUN_PREFIX:-symcritic}"
[ -n "${XT_E2E_CONFIG:-}" ] && export XT_E2E_CONFIG

STATE="$XT_PIPE_DIR/state.json"
STOP_FILE="$XT_PIPE_DIR/STOP"
mkdir -p "$XT_PIPE_DIR"

"$PY" -c "import xterra_loco, sys; p = xterra_loco.__file__; print('[slurm] xterra_loco from', p); \
sys.exit(0 if p.startswith('$REPO/') else 1)" || { echo "[slurm] xterra_loco is not loaded from $REPO: abort"; exit 1; }

if [ -f "$STATE" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$STATE')).get('final') else 1)"; then
  echo "[slurm] pipeline already finished ($STATE has 'final'); nothing to do"
  exit 0
fi
if [ -f "$STOP_FILE" ]; then
  echo "[slurm] $STOP_FILE exists: not starting (delete it to resume)"
  exit 0
fi

NEXT=""
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${XT_NO_CHAIN:-}" ]; then
  NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --export=ALL "$REPO/train/slurm_pipeline.sh")
  echo "[slurm] queued successor job $NEXT (runs after $SLURM_JOB_ID ends, resumes from $STATE)"
fi

echo "[slurm] $(date '+%F %T') job ${SLURM_JOB_ID:-local} on $(hostname): $PY train/run_pipeline.py run" \
     "(pipe $XT_PIPE_DIR, prefix $XT_RUN_PREFIX)"
"$PY" train/run_pipeline.py run
rc=$?
echo "[slurm] $(date '+%F %T') run_pipeline.py exited with $rc"
if [ "$rc" -ne 0 ] && [ -n "$NEXT" ]; then
  scancel "$NEXT"
  echo "[slurm] pipeline paused or failed (exit $rc): cancelled successor $NEXT. See $XT_PIPE_DIR/pipeline.log"
fi
exit "$rc"
