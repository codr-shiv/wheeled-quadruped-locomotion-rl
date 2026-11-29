#!/usr/bin/env bash
# SLURM launcher for the whole end-to-end pipeline (HPC has no systemd, so train/launch.sh does not apply).
#
#   cd <repo> && XT_ULTIMATE_TEST=/path/to/xterra_ultimate_test sbatch train/slurm_pipeline.sh
#
# The run needs several days, longer than most wall-time limits. Each job first queues its own successor
# (afterany = after this job ends for any reason: time limit, preemption, node failure), then runs
# `train/run_pipeline.py run`, which resumes from logs/pipeline/state.json and the last checkpoint.
# The chain ends by itself:
#   - when state.json records `final` (the next job sees it and exits);
#   - when the pipeline exits with an error or a deliberate pause (S0 pilot check failed, STOP file,
#     preflight check failed): the queued successor is cancelled so a paused / broken run is not retried forever.
# Stop by hand: `touch logs/pipeline/STOP` (clean stop after the current checkpoint), then `scancel` the queued job.
#
# Adjust the #SBATCH lines to your cluster (partition / account / wall time). Needs 1 GPU; the gates use up to
# 12 CPU simulation workers next to the trainer, hence 16 CPUs.
#SBATCH --job-name=xt-e2e
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-xt-e2e-%j.out
set -uo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$REPO" || exit 1
: "${XT_ULTIMATE_TEST:?set XT_ULTIMATE_TEST to the path of the organisers xterra_ultimate_test folder}"
export XT_ULTIMATE_TEST
PY="${PY:-$(command -v python)}"
export PY PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STATE=logs/pipeline/state.json
mkdir -p logs/pipeline

if [ -f "$STATE" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$STATE')).get('final') else 1)"; then
  echo "[slurm] pipeline already finished (state.json has 'final'); nothing to do"
  exit 0
fi
if [ -f logs/pipeline/STOP ]; then
  echo "[slurm] logs/pipeline/STOP exists: not starting (delete it to resume)"
  exit 0
fi

NEXT=""
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${XT_NO_CHAIN:-}" ]; then
  NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --export=ALL "$REPO/train/slurm_pipeline.sh")
  echo "[slurm] queued successor job $NEXT (runs after $SLURM_JOB_ID ends, resumes from $STATE)"
fi

echo "[slurm] $(date '+%F %T') job ${SLURM_JOB_ID:-local} on $(hostname): $PY train/run_pipeline.py run"
"$PY" train/run_pipeline.py run
rc=$?
echo "[slurm] $(date '+%F %T') run_pipeline.py exited with $rc"
if [ "$rc" -ne 0 ] && [ -n "$NEXT" ]; then
  scancel "$NEXT"
  echo "[slurm] pipeline paused or failed (exit $rc): cancelled successor $NEXT. See logs/pipeline/pipeline.log"
fi
exit "$rc"
