#!/usr/bin/env bash
# Skate10: fine-tune run 14's iteration 10,100 (task ...-TwoFold-Skate10).
#
#   scripts/train_skate10.sh                      # overnight run, detached
#   ITERS=50 RUN_NAME=skate10_smoke scripts/train_skate10.sh   # smoke test
#
# Resumes weights, iteration counter and curriculum state from the seed folder
# (a copy of run 14's model_10100.pt); the optimizer starts fresh because the
# actor and critic gained zero-initialised inputs (rl/estimator.py). ITERS is
# ADDED to 10,100 (rsl_rl learn() counts from the resumed iteration).
# Also starts the MuJoCo checker (scripts/skate10_probe.py watch, CPU) on the
# new run folder and writes the Skate10 TensorBoard dashboard.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY="${PY:-/home/robotics/miniconda3/envs/dhav/bin/python}"
ITERS="${ITERS:-4000}"
RUN_NAME="${RUN_NAME:-skate10_ft}"
NUM_ENVS="${NUM_ENVS:-4096}"
EXPERIMENT=mjlab/overnight
ROOT="$REPO/logs/him_rsl_rl/$EXPERIMENT/highspeed"
SEED_RUN="${SEED_RUN:-2026-11-14_00-00-00_skate10_seed}"
SEED_CKPT="${SEED_CKPT:-model_10100.pt}"
SRC="$REPO/logs/him_rsl_rl/previous_runs/2026-11-08_22-49-12_skate_v14_contact"

if [[ ! -f "$ROOT/$SEED_RUN/$SEED_CKPT" ]]; then
  mkdir -p "$ROOT/$SEED_RUN/params"
  cp "$SRC/model_10100.pt" "$ROOT/$SEED_RUN/"
  cp "$SRC/params/agent.yaml" "$SRC/params/env.yaml" "$SRC/params/deploy_model_10100.yaml" "$ROOT/$SEED_RUN/params/"
fi
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; then
  echo "[skate10] another python job is on the GPU; not starting (GPU queue rule)." >&2
  exit 1
fi

STDOUT="$REPO/logs/him_rsl_rl/$EXPERIMENT/${RUN_NAME}.stdout.log"
export XTERRA_RESUME_FRESH_OPTIMIZER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=(scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10
      --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$ITERS"
      --experiment_name "$EXPERIMENT" --run_name "$RUN_NAME" --logger tensorboard --headless
      --actor_arch lstm --resume true --load_run "$SEED_RUN" --checkpoint "$SEED_CKPT")
if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "${ARGS[@]}"
fi
nohup setsid "$PY" "${ARGS[@]}" >"$STDOUT" 2>&1 &
echo "[skate10] train pid $!  log $STDOUT"

# Wait for the run folder, then start the MuJoCo checker and the dashboard.
for _ in $(seq 1 60); do
  RUN_DIR="$(ls -dt "$ROOT"/*_"$RUN_NAME" 2>/dev/null | head -1 || true)"
  [[ -n "$RUN_DIR" ]] && break
  sleep 10
done
if [[ -n "${RUN_DIR:-}" && -z "${NO_PROBE:-}" ]]; then
  OMP_NUM_THREADS=1 nohup setsid "$PY" scripts/skate10_probe.py watch "$RUN_DIR" --every 200 --workers 12 \
    >"$RUN_DIR/_probe.log" 2>&1 &
  echo "[skate10] probe pid $!  log $RUN_DIR/_probe.log"
  "$PY" scripts/tb_dashboard.py "$RUN_DIR" --skate10
  echo "[skate10] tensorboard --logdir $RUN_DIR   (CUSTOM SCALARS tab)"
fi
