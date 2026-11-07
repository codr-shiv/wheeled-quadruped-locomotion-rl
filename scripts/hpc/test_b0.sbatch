#!/usr/bin/env bash
# B0 self-test on the cluster's own environment (CPU, no GPU). Submit from the login node:
#   sbatch --job-name=test_b0 scripts/hpc/test_b0.sbatch [<model_N.pt for the rollout calibration>]
# Must end with "ALL PASSED" before any B0 training job is submitted.
#SBATCH --partition=small
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
cd "$REPO"
CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=""
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"
python -c "import mjlab, rsl_rl, importlib.metadata as m; print('mjlab', m.version('mjlab'), 'rsl-rl-lib', m.version('rsl-rl-lib'))"
python scripts/test_r1_mirror.py
if [ $# -ge 1 ]; then
  python -W ignore scripts/test_b0.py --policy "$(realpath "$1")"
else
  python -W ignore scripts/test_b0.py
fi
echo "=== TEST_B0 DONE ==="
