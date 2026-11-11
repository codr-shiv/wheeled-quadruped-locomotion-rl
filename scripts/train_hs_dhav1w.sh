#!/usr/bin/env bash
# Train the DHAV-1W high-speed policy from scratch, tensorboard-only logging.
#
#   scripts/train_hs_dhav1w.sh                  # background, nohup
#   FOREGROUND=1 scripts/train_hs_dhav1w.sh     # watch it
#   NUM_ENVS=1024 MAX_ITER=25000 scripts/train_hs_dhav1w.sh
#   scripts/train_hs_dhav1w.sh --seed 7         # extra args pass through
#
# Task (default): xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World,
# which trains robustness first, then speed (see CLAUDE.md), with world-frame
# command tracking + a gated yaw reward on top of the plain -Skate task.
# TASK=... to change it (e.g. back to plain -Skate).
#
# With no --warm_start/--resume of your own, this launches warm-started
# (weights only; curriculum restarts fresh under the current terrain/reward/DR
# mix) from models/world_from9900/model_10900.pt, the furthest-trained
# checkpoint of this recipe so far. Pass your own --warm_start/--resume/
# --load_run/--checkpoint to override.
#
# ROLLING tops out at WHEEL_MAX_SPEED 40 rad/s x r 0.086 m = 3.44 m/s, where
# the wheel's available torque exactly cancels its own losses. That caps the
# WHEELS, not the robot: the legs can propel it too, so faster than 3.44 m/s
# is a legs problem, not an impossible one. (45 rad/s is the no-load
# intercept, not a reachable wheel speed.)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World}"
# Default warm-start checkpoint when the caller passes neither --warm_start
# nor --resume themselves (weights only; curriculum state restarts clean
# against the current terrain/reward/DR mix -- see header).
DEFAULT_WARM_START="${DEFAULT_WARM_START:-models/world_from9900/model_10900.pt}"
# Actor history encoder: mlp | gru | lstm (all 360-d in, 16-d out). On the
# skate task, 300 iterations each at 4096 envs, seed 1, MLP / GRU / LSTM ended at
# reward 13.4 / 13.9 / 14.7, tracking error 0.47 / 0.47 / 0.44 m/s and falls
# 16 / 17 / 15 %. LSTM is the default; it is ~1.5x slower per iteration than MLP.
ACTOR_ARCH="${ACTOR_ARCH:-lstm}"
DEVICE="${DEVICE:-cuda:0}"
# 1536 sits at ~89% of the laptop RTX 3060's 6 GB with terrain + the full
# sensor set; 2048 OOMs in warp's graph creation. warp and torch contend for
# the same memory, so an OOM here is intermittent rather than deterministic --
# drop to 1024 if it bites.
NUM_ENVS="${NUM_ENVS:-1536}"
# From scratch, not warm-started: the speed curriculum still has to walk x from
# 1.0 to 3.0, so this needs far more than phase1's inherited 5000.
MAX_ITER="${MAX_ITER:-20000}"
RUN_NAME="${RUN_NAME:-hs_scratch_$(date +%Y%m%d_%H%M%S)}"
EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/highspeed}"

# warp and torch fight over the same ~6 GB; expandable segments reduce
# fragmentation-driven OOMs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG_DIR="$REPO/logs/him_rsl_rl/$EXPERIMENT"
mkdir -p "$LOG_DIR"
STDOUT="$LOG_DIR/${RUN_NAME}.stdout.log"

ARGS=(
  scripts/mjlab/train.py
  --task "$TASK"
  --num_envs "$NUM_ENVS"
  --device "$DEVICE"
  --max_iterations "$MAX_ITER"
  --experiment_name "$EXPERIMENT"
  --run_name "$RUN_NAME"
  # Parity mode defaults the logger to wandb, which has no API key here and
  # crashes after the checkpoint loads, leaving an empty run dir.
  --logger tensorboard
  --headless
  --actor_arch "$ACTOR_ARCH"
)

# Only apply the default warm-start if the caller didn't already ask for a
# specific warm-start/resume of their own.
HAS_OWN_RESUME=0
for arg in "$@"; do
  case "$arg" in
    --warm_start|--resume) HAS_OWN_RESUME=1 ;;
  esac
done
if [[ "$HAS_OWN_RESUME" -eq 0 && -n "$DEFAULT_WARM_START" && -f "$REPO/$DEFAULT_WARM_START" ]]; then
  ARGS+=(--warm_start "$DEFAULT_WARM_START")
fi

ARGS+=("$@")

echo "[hs] task      : $TASK"
if [[ "$HAS_OWN_RESUME" -eq 0 && -n "$DEFAULT_WARM_START" && -f "$REPO/$DEFAULT_WARM_START" ]]; then
  echo "[hs] warm_start: $DEFAULT_WARM_START (default; pass --warm_start/--resume to override)"
fi
echo "[hs] actor     : $ACTOR_ARCH"
echo "[hs] envs      : $NUM_ENVS on $DEVICE"
echo "[hs] iterations: $MAX_ITER  (absolute total, not additional)"
echo "[hs] run        : $EXPERIMENT/$RUN_NAME"
echo "[hs] stdout    : $STDOUT"
echo "[hs] tensorboard: tensorboard --logdir $LOG_DIR"

if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "${ARGS[@]}"
fi

# No tmux on this box; setsid detaches so the run survives the shell closing.
nohup setsid "$PY" "${ARGS[@]}" >"$STDOUT" 2>&1 &
echo "[hs] pid       : $!"
echo "[hs] follow    : tail -f $STDOUT"
