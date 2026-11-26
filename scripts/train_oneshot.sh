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
# Numba kernels for the CG geometry, self-gaps and Layer A (XT_NUMBA=1, ~-0.55 s/iteration on the A4000).
# Numba lives outside the conda env (pip --target NUMBA_LIB); without it the torch code runs unchanged.
NUMBA_LIB="${NUMBA_LIB:-/home/robotics/numba_lib}"
if [[ -d "$NUMBA_LIB/numba" && ":$PYTHONPATH:" != *":$NUMBA_LIB:"* ]]; then export PYTHONPATH="$PYTHONPATH:$NUMBA_LIB"; fi
export XT_NUMBA="${XT_NUMBA:-1}"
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

# One TensorBoard line per run: once the resumed run's folder exists, move the older folders' event files
# (training + goal_tb) into it. Old names sort first, so TensorBoard reads them in step order.
if [[ -n "${LOAD_RUN:-}" ]]; then
  nohup setsid bash -c '
    root=$1; name=$2; old=$3
    for _ in $(seq 120); do
      new=$(ls -d "$root"/*_"$name" 2>/dev/null | sort | tail -1)
      [[ -n "$new" && "$(basename "$new")" > "$old" ]] && break; new=""; sleep 5
    done
    [[ -z "$new" ]] && exit 0
    mkdir -p "$new/goal_tb"
    for d in "$root"/*_"$name"; do
      [[ "$d" == "$new" ]] && continue
      mv "$d"/events.out.tfevents.* "$new"/ 2>/dev/null
      mv "$d"/goal_tb/events.out.tfevents.* "$new"/goal_tb/ 2>/dev/null && rmdir "$d"/goal_tb 2>/dev/null
    done
    # TensorBoard reads a folder'"'"'s files once, in name order: restart it so it sees the moved history
    if pkill -f "tensorboard.main --logdir $root"; then
      sleep 3
      nohup setsid "$4" -m tensorboard.main --logdir "$root" --bind_all --port "$5" --reload_interval 60 \
        >"$root/tensorboard.log" 2>&1 &
    fi
  ' _ "$ROOT" "$RUN_NAME" "$LOAD_RUN" "$PY" "${TB_PORT:-6006}" >/dev/null 2>&1 &
fi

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
