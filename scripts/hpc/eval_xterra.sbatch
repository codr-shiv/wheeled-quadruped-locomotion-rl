#!/usr/bin/env bash
# xTerra's own evaluator (scripts/eval_hs_dhav1w.sh: command sweep, + terrain pass)
# on one checkpoint, as a cross-check of eval_battery.py. CPU only. Submit:
#   sbatch --job-name=xt_eval_b1 scripts/hpc/eval_xterra.sbatch <model_N.pt or final.pt>
#SBATCH --partition=small
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
POLICY="$(realpath "${1:?usage: sbatch eval_xterra.sbatch <checkpoint.pt>}")"
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
cd "$REPO"
CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"
TERRAIN=1 bash scripts/eval_hs_dhav1w.sh "$POLICY"
echo "=== XTERRA EVAL DONE: $POLICY (results under analysis/hs_dhav1w/) ==="
