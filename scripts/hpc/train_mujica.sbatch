#!/usr/bin/env bash
#SBATCH --job-name=dhav-mujica
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%j.out
# MUJICA S1 training for MAX_ITER iterations (default 20k), then export + check + quick eval.
#   sbatch scripts/hpc/train_mujica.sbatch        (SLURM; add -p <partition> if needed)
#   bash   scripts/hpc/train_mujica.sbatch        (any GPU box, no SLURM)
# Knobs (env vars): MAX_ITER (20000), NUM_ENVS (4096), HOURS (safety stop, 23.5), VENV, SEED,
#                   WARM_START=<model_N.pt> to continue a previous run as a new stage.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; cd "$REPO"
mkdir -p logs
VENV="${VENV:-$REPO/.venv-dhav}"
if [[ -n "${CONDA_ROOT:-}" ]]; then            # cluster conda: CONDA_ROOT=... CONDA_ENV=<env>
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-dhav}"
elif [[ -f "$VENV/bin/activate" ]]; then
  source "$VENV/bin/activate"
fi
export PY="${PY:-python}"

HOURS="${HOURS:-11.5}"                      # safety stop only: saves before the 12 h slot ends
export XTERRA_WALLCLOCK_S="$("$PY" -c "print(int(float('$HOURS') * 3600))")"
export NUM_ENVS="${NUM_ENVS:-4096}"         # MUJICA used 4096; drop to 2048 on a <24 GB GPU
export MAX_ITER="${MAX_ITER:-20000}"        # the run ends here
export RUN_NAME="${RUN_NAME:-mujica_hpc_$(date +%Y%m%d_%H%M%S)}"
export EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/mujica}"
export FOREGROUND=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"

"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

EXTRA=(--seed "${SEED:-42}")
[[ -n "${WARM_START:-}" ]] && EXTRA+=(--warm_start "$WARM_START")
echo "[hpc] training $MAX_ITER iterations (safety stop ${HOURS} h) with $NUM_ENVS envs -> $EXPERIMENT/$RUN_NAME"
scripts/train_mujica_dhav1w.sh "${EXTRA[@]}" || echo "[hpc] trainer exited non-zero; exporting what was saved"

RUN_DIR="$(find "logs/him_rsl_rl" -type d -name "*${RUN_NAME}" | head -1)"
CKPT="$(ls -t "$RUN_DIR"/model_*.pt 2>/dev/null | head -1 || true)"
[[ -n "$CKPT" ]] || { echo "[hpc] no checkpoint found in $RUN_DIR"; exit 1; }
echo "[hpc] final checkpoint: $CKPT"
grep -A2 "lin_vel_x" "$RUN_DIR/params/deploy.yaml" | head -3 || true

OUT="$RUN_DIR/export/final.pt"                 # submission/ is NOT overwritten automatically
"$PY" scripts/export_final.py "$CKPT" --out "$OUT"
"$PY" scripts/export_final.py --check "$OUT"
# quick flat speed sweep with the organisers' evaluator (non-fatal)
OUT="$RUN_DIR/export/eval" "$PY" scripts/eval_policy_dhav1w.py --policy "$RUN_DIR/export/final.pt" \
  --terrain flat --axes forward yaw --vx 0.0 1.0 2.0 3.0 4.0 5.0 6.0 7.0 --wz -1.0 0.0 1.0 \
  --duration 8 --transient 2.5 --out "$RUN_DIR/export/eval" || echo "[hpc] eval skipped (no EGL?)"
echo "[hpc] done. Copy back: $RUN_DIR  (policy: $RUN_DIR/export/final.pt, TB: $RUN_DIR)"
