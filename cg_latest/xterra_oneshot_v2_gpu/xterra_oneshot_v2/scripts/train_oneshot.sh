#!/usr/bin/env bash
# One-shot CG training with everything that runs beside it:
#   * training (scripts/mjlab/train.py, task ...-OneShot), CG limit curves recalibrated in-process
#     every 250 iterations into $ROOT/cg_band/current.json (XTERRA_CG_BAND);
#   * MuJoCo goal checks every GOAL_EVERY iterations on the CPU (scripts/cg_goal_probe.py watch):
#     top speeds per terrain, turning, pushes, xTerra's deployability gate, best model -> $ROOT/best_goal,
#     forward-cap ceiling -> $ROOT/cap_ceiling.txt (XT_CAP_CEILING_FILE);
#   * TensorBoard on port TB_PORT (default 6006) with the custom-scalars layout (scripts/tb_layout.py).
#
#   scripts/train_oneshot.sh                                   # fresh, 20,000 iterations
#   LOAD_RUN=<run folder> LOAD_CKPT=model_N.pt scripts/train_oneshot.sh   # resume (optimizer, stage, caps)
#
# Env: PY, NUM_ENVS (4096), TARGET (20000), DEVICE (cuda:0), GOAL=0 / TB=0 to skip, GOAL_WORKERS (4).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-/home/robotics/miniconda3/envs/dhav/bin/python}"
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot
EXPERIMENT=mjlab/oneshot
RUN_NAME="${RUN_NAME:-oneshot}"
ROOT="$REPO/logs/him_rsl_rl/mjlab/oneshot/highspeed"   # where train.py puts the run folders
NUM_ENVS="${NUM_ENVS:-4096}"
DEVICE="${DEVICE:-cuda:0}"
TARGET="${TARGET:-20000}"
mkdir -p "$ROOT/cg_band"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XTERRA_CG_BAND="$ROOT/cg_band/current.json"
export XT_CAP_CEILING_FILE="$ROOT/cap_ceiling.txt"

LOAD=()
ITERS="$TARGET"
if [[ -n "${LOAD_RUN:-}" ]]; then
  CK="${LOAD_CKPT:-$(ls "$ROOT/$LOAD_RUN" | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1)}"
  N="${CK//[^0-9]/}"
  ITERS=$(( TARGET - N ))
  LOAD=(--resume true --load_run "$LOAD_RUN" --checkpoint "$CK")
  echo "[oneshot] resuming $LOAD_RUN/$CK (+$ITERS iterations to $TARGET)"
fi
LOG="$ROOT/train_$(date +%Y%m%d_%H%M%S).log"
nohup setsid "$PY" scripts/mjlab/train.py --task "$TASK" --num_envs "$NUM_ENVS" --device "$DEVICE" \
  --max_iterations "$ITERS" --experiment_name "$EXPERIMENT" --run_name "$RUN_NAME" --logger tensorboard --headless \
  ${LOAD[@]+"${LOAD[@]}"} >"$LOG" 2>&1 &
echo "[oneshot] training pid $! log $LOG"

if [[ "${GOAL:-1}" != "0" ]] && ! pgrep -f "cg_goal_probe.py watch $ROOT" >/dev/null; then
  nohup setsid env CUDA_VISIBLE_DEVICES= "$PY" scripts/cg_goal_probe.py watch "$ROOT" --glob "*_${RUN_NAME}*" \
    --every "${GOAL_EVERY:-200}" --workers "${GOAL_WORKERS:-4}" --ceiling-file "$XT_CAP_CEILING_FILE" \
    --best-dir "$ROOT/best_goal" >>"$ROOT/goal_watch.log" 2>&1 &
  echo "[oneshot] MuJoCo goal checks pid $! log $ROOT/goal_watch.log"
fi
if [[ "${TB:-1}" != "0" ]]; then
  "$PY" scripts/tb_layout.py "$ROOT" >/dev/null
  if ! pgrep -f "tensorboard.main --logdir $ROOT" >/dev/null; then
    nohup setsid "$PY" -m tensorboard.main --logdir "$ROOT" --bind_all --port "${TB_PORT:-6006}" \
      --reload_interval 60 >"$ROOT/tensorboard.log" 2>&1 &
    echo "[oneshot] TensorBoard pid $! on http://localhost:${TB_PORT:-6006} (CUSTOM SCALARS tab)"
  fi
fi
