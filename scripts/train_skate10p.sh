#!/usr/bin/env bash
# Skate10P: Skate10 + 50-frame CNN predictor (rl/predictor.py, guide section 19).
#
#   MODE=warmup   scripts/train_skate10p.sh   # policy FROZEN, only the predictor learns (default 200 its)
#   MODE=finetune LOAD_RUN=<warm-up run folder> scripts/train_skate10p.sh   # continue: everything trains
#   MODE=fresh    scripts/train_skate10p.sh   # FROM SCRATCH (task ...-Skate10P-Scratch), trained predictor plugged in
#
# warmup  : resumes run 14's model_10100.pt (weights, iteration, curriculum; Adam
#           carried over by name), all ITERS iterations frozen except the predictor.
# finetune: plain resume of the warm-up run's last checkpoint (optimizer, learning
#           rate and predictor optimizer included), warm-up off, MuJoCo checker on.
# ITERS is ADDED to the checkpoint's iteration. FOREGROUND=1 runs attached.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-/home/robotics/miniconda3/envs/dhav/bin/python}"
MODE="${MODE:-warmup}"
NUM_ENVS="${NUM_ENVS:-4096}"
EXPERIMENT=mjlab/overnight
ROOT="$REPO/logs/him_rsl_rl/$EXPERIMENT/highspeed"
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P
SEED_RUN="2026-11-14_00-00-00_skate10_seed"
SRC="$REPO/logs/him_rsl_rl/previous_runs/2026-11-08_22-49-12_skate_v14_contact"

if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; then
  echo "[skate10p] another python job is on the GPU; not starting (GPU queue rule)." >&2
  exit 1
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset XTERRA_RESUME_FRESH_OPTIMIZER XTERRA_PREDICTOR_WARMUP XTERRA_PREDICTOR_INIT || true

case "$MODE" in
  warmup)
    ITERS="${ITERS:-200}"; RUN_NAME="${RUN_NAME:-skate10p_warmup}"
    if [[ ! -f "$ROOT/$SEED_RUN/model_10100.pt" ]]; then
      mkdir -p "$ROOT/$SEED_RUN/params"
      cp "$SRC/model_10100.pt" "$ROOT/$SEED_RUN/"
      cp "$SRC/params/agent.yaml" "$SRC/params/env.yaml" "$ROOT/$SEED_RUN/params/"
    fi
    export XTERRA_RESUME_FRESH_OPTIMIZER=1 XTERRA_PREDICTOR_WARMUP="$ITERS"
    LOAD=(--resume true --load_run "$SEED_RUN" --checkpoint model_10100.pt)
    PROBE=""
    ;;
  finetune)
    ITERS="${ITERS:-4000}"; RUN_NAME="${RUN_NAME:-skate10p_ft}"
    : "${LOAD_RUN:?set LOAD_RUN to the warm-up run folder name}"
    CK="${LOAD_CKPT:-$(ls "$ROOT/$LOAD_RUN"/model_*.pt | sort -t_ -k2 -n | tail -1 | xargs basename)}"
    export XTERRA_PREDICTOR_WARMUP=0
    LOAD=(--resume true --load_run "$LOAD_RUN" --checkpoint "$CK")
    PROBE=1
    ;;
  fresh)
    ITERS="${ITERS:-12000}"; RUN_NAME="${RUN_NAME:-skate10p_scratch}"
    TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P-Scratch
    export XTERRA_PREDICTOR_INIT="${PREDICTOR_INIT:-$REPO/models/privileged_predictor/warmup_predictor.pt}"
    [[ -f "$XTERRA_PREDICTOR_INIT" ]] || { echo "[skate10p] no predictor checkpoint $XTERRA_PREDICTOR_INIT" >&2; exit 1; }
    LOAD=()
    PROBE=1
    ;;
  *) echo "MODE must be warmup, finetune or fresh" >&2; exit 2 ;;
esac

STDOUT="$REPO/logs/him_rsl_rl/$EXPERIMENT/${RUN_NAME}.stdout.log"
ARGS=(scripts/mjlab/train.py --task "$TASK" --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$ITERS"
      --experiment_name "$EXPERIMENT" --run_name "$RUN_NAME" --logger tensorboard --headless
      --actor_arch lstm ${LOAD[@]+"${LOAD[@]}"})
echo "[skate10p] mode $MODE  task $TASK  iterations +$ITERS  run $RUN_NAME  ${LOAD[*]:-}"
if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "${ARGS[@]}"
fi
nohup setsid "$PY" "${ARGS[@]}" >"$STDOUT" 2>&1 &
echo "[skate10p] train pid $!  log $STDOUT"
for _ in $(seq 1 60); do
  RUN_DIR="$(ls -dt "$ROOT"/*_"$RUN_NAME" 2>/dev/null | head -1 || true)"
  [[ -n "$RUN_DIR" ]] && break
  sleep 10
done
if [[ -n "${RUN_DIR:-}" ]]; then
  "$PY" scripts/tb_dashboard.py "$RUN_DIR" --skate10
  if [[ -n "$PROBE" && -z "${NO_PROBE:-}" ]]; then
    OMP_NUM_THREADS=1 nohup setsid "$PY" scripts/skate10_probe.py watch "$RUN_DIR" --every 200 --workers 12 \
      >"$RUN_DIR/_probe.log" 2>&1 &
    echo "[skate10p] probe pid $!  log $RUN_DIR/_probe.log"
  fi
  echo "[skate10p] tensorboard --logdir $RUN_DIR   (CUSTOM SCALARS tab)"
fi
