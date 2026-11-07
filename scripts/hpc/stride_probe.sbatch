#!/usr/bin/env bash
# Stride-roll Phase 0: hand-coded skating sweep (scripts/stride_probe/sweep.py) on CPU,
# at xTerra's default physics step (0.5 ms) and the 5 ms training step. Submit:
#   sbatch --job-name=stride_probe scripts/hpc/stride_probe.sbatch
# Optional: CONTRACT=<model_N.pt> (only its deploy.yaml is used; default R1b model_800),
#           OUT=<dir> (default analysis/stride_probe).
#SBATCH --partition=small
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=06:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
cd "$REPO"
CONTRACT="${CONTRACT:-$REPO/logs/him_rsl_rl/mjlab/r1b/baseline/2026-11-06_18-47-23_r1b_scratch_s1_d7d2084_1106_1847/model_800.pt}"
CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"
[ -f "$CONTRACT" ] || { echo "STOP: contract checkpoint missing: $CONTRACT"; exit 1; }
python -W ignore scripts/stride_probe/sweep.py --contract "$CONTRACT" --dts 0.0005 0.005 \
    --workers 15 --out "${OUT:-$REPO/analysis/stride_probe}"
echo "=== STRIDE PROBE DONE (results in ${OUT:-analysis/stride_probe}) ==="
