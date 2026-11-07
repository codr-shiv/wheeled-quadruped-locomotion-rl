#!/usr/bin/env bash
# Forward speed sweep on flat ground (scripts/eval_policy_dhav1w.py) as a CPU job.
# Submit from the login node:
#   sbatch --job-name=speed_r1b800 scripts/hpc/eval_speed.sbatch <policy.pt> [extra eval_policy_dhav1w.py args]
#SBATCH --partition=small
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
POLICY="$(realpath "${1:?usage: sbatch eval_speed.sbatch <policy.pt> [args]}")"; shift
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
cd "$REPO"
CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"
python scripts/eval_policy_dhav1w.py --policy "$POLICY" \
    --terrain flat --axes forward --spawn-yaw 0 --duration 10 \
    --vx 1.0 2.0 2.5 3.0 3.2 3.4 3.6 3.8 4.0 4.5 5.0 \
    "$@"
echo "=== SPEED EVAL DONE: $POLICY ==="
