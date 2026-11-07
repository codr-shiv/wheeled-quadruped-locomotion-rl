#!/usr/bin/env bash
# PS test battery on one checkpoint (CPU). Submit one job per physics timestep:
#   for dt in 0.0005 0.005 0.01; do
#     VMAX=3.5 DT=$dt sbatch --job-name=bat_b1_${dt} scripts/hpc/eval_battery.sbatch <model_N.pt>
#   done
# Env: VMAX (top command, m/s; default = deploy.yaml lin_vel_x max), DT, QUICK=1 for a smoke run.
#SBATCH --partition=small
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=06:00:00
#SBATCH --output=../logs/%x_%j.log

set -euo pipefail
POLICY="$(realpath "${1:?usage: sbatch eval_battery.sbatch <model_N.pt>}")"
WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"
REPO="$WS/xterra_high_speed_challenge"
cd "$REPO"
CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"
export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate dhav_cu124
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$REPO') else 'STOP: wrong xterra_loco: ' + f)"
ARGS=(--policy "$POLICY" --dts "${DT:-0.005}")
[ -n "${VMAX:-}" ] && ARGS+=(--vmax "$VMAX")
[ "${QUICK:-0}" = "1" ] && ARGS+=(--quick)
OUT="$REPO/analysis/battery/$(basename "$(dirname "$POLICY")")/$(basename "$POLICY" .pt)_dt${DT:-0.005}"
python -W ignore scripts/eval_battery.py "${ARGS[@]}" --out "$OUT" || true
echo "=== BATTERY DONE: $POLICY dt=${DT:-0.005} -> $OUT ==="
