#!/usr/bin/env bash
# Barebones limit battery (CPU only). Submit from ws_hs2/bb_eval:
#   GROUP=smoke sbatch --job-name=bb_smoke bb_eval.sbatch        # first: builds every scene + 4 quick runs
#   for g in speed turn push payload terrain misc; do GROUP=$g sbatch --job-name=bb_$g bb_eval.sbatch; done
# Env: GROUP (smoke|speed|turn|push|payload|terrain|misc|all), BB (clean export, default ../bb_346c1db).
#SBATCH --partition=small
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --time=08:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
GROUP="${GROUP:?set GROUP=smoke|speed|turn|push|payload|terrain|misc}"
HERE="${SLURM_SUBMIT_DIR:-$PWD}"
WS="$(dirname "$HERE")"
BB="${BB:-$WS/bb_346c1db}"
[ -f "$BB/submission/final.pt" ] || { echo "STOP: no clean export at $BB"; exit 1; }
[ ! -e "$BB/.git" ] || { echo "STOP: $BB has a .git: use an export, not a checkout"; exit 1; }
echo "export commit: $(cat "$BB.COMMIT" 2>/dev/null || echo unknown)"
sha256sum "$BB/submission/final.pt"

CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export BB PYTHONPATH="$BB" PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import mujoco, torch, numpy; print('mujoco', mujoco.__version__, 'torch', torch.__version__, 'numpy', numpy.__version__)"
hostname

OUT="${OUT:-$HERE/results}"
python -W ignore "$HERE/bb_harness.py" --bb "$BB" --out "$OUT" --group "$GROUP" --jobs "${SLURM_CPUS_PER_TASK:-4}"
echo "=== BB GROUP $GROUP DONE ==="
