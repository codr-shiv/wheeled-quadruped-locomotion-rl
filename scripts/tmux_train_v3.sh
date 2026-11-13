#!/usr/bin/env bash
# SprintV3 from scratch (50 Hz, PS) in a detached tmux session in its
# own systemd user scope (survives closing the terminal / IDE / Claude app).
#
#   scripts/tmux_train_v3.sh            # start (refuses if the session exists)
#   tmux attach -t dhav3                # watch; detach with Ctrl-b d
#   tmux kill-session -t dhav3          # stop everything
#
# Windows: train  - training (also tee'd to <run>.stdout.log)
#          eval   - per-speed checkpoint eval with 10 kg -> TensorBoard, every EVAL_EVERY its
#          suite  - full v3_eval_suite.py report every SUITE_EVERY its (CPU MuJoCo checks
#                   + mjlab tables), written to analysis/v3_suite/<run>/<ckpt>/summary.md
#          tb     - TensorBoard on :6006 (sprint runs)
#          awake  - idle-sleep inhibitor for AWAKE_HOURS
#
# Quoting: tmux runs each window command through `sh -c`, so a plain \$(...)
# inside "bash -lc \"...\"" would be expanded when the window is CREATED (run
# dir not there yet). The run-dir lookups are written \\\$(...) so they reach
# the inner bash intact and run after the `until` wait.
#
# Timing: re-measured in the smoke run before launch (4096 envs x 24 steps).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-/home/akshat-sinha/Research/robotics/environments/robo/bin/python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-SprintV3-D2-Dhav1w}"  # D2 = 100 Hz experiment; drop "-D2" for 50 Hz
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-8000}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SUITE_EVERY="${SUITE_EVERY:-1000}"
SESSION="${SESSION:-dhav3}"
AWAKE_HOURS="${AWAKE_HOURS:-12}"
EXPERIMENT="mjlab/dhav1w/sprint_v3"
# Resume: RESUME_RUN=<run folder name> [RESUME_CKPT=model_1000.pt] MAX_ITER=<iterations still to run>
# continues that run (weights, optimizer, iteration count, speed/yaw caps, rho, terrain levels)
# in a NEW run folder. MAX_ITER counts from the checkpoint, not from 0.
RESUME_RUN="${RESUME_RUN:-}"
RESUME_CKPT="${RESUME_CKPT:-model_.*}"
RESUME_ARGS=""
[[ -n "$RESUME_RUN" ]] && RESUME_ARGS="--resume true --load_run '$RESUME_RUN' --checkpoint '$RESUME_CKPT'"
RUN_NAME="${RUN_NAME:-v3$([[ $TASK == *D2* ]] && echo d2)_$([[ -n $RESUME_RUN ]] && echo resume || echo scratch)_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="$REPO/logs/him_rsl_rl/$EXPERIMENT"
STDOUT="$LOG_DIR/${RUN_NAME}.stdout.log"
mkdir -p "$LOG_DIR"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists: tmux attach -t $SESSION" >&2
  exit 1
fi

ENVV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
TRAIN="cd '$REPO' && $ENVV '$PY' scripts/mjlab/train.py --task '$TASK' \
--num_envs $NUM_ENVS --device cuda:0 --max_iterations $MAX_ITER \
--experiment_name '$EXPERIMENT' --run_name '$RUN_NAME' --logger tensorboard --headless $RESUME_ARGS \
2>&1 | tee '$STDOUT'; echo '[train exited]'; exec bash"
FIND_RUN="find logs/him_rsl_rl -type d -name *_${RUN_NAME}"
EVAL="cd '$REPO' && until $FIND_RUN | grep -q .; do sleep 10; done; \
$ENVV '$PY' scripts/mjlab/eval_ckpts_to_tb.py '$TASK' \\\$($FIND_RUN | head -1) --every $EVAL_EVERY \
--payload-kg 10 --speeds 0.5,1.0,2.0,3.0,4.0,5.0,6.0,7.0 --watch \
2>&1 | tee '$LOG_DIR/${RUN_NAME}.eval.log'; exec bash"
# full suite on every SUITE_EVERY-th checkpoint, newest first, each once
SUITE="cd '$REPO' && until $FIND_RUN | grep -q .; do sleep 10; done; \
scripts/v3_suite_watch.sh \\\$($FIND_RUN | head -1) '$TASK' $SUITE_EVERY \
2>&1 | tee '$LOG_DIR/${RUN_NAME}.suite.log'; exec bash"
TB="cd '$REPO' && '$(dirname "$PY")/tensorboard' --logdir logs/him_rsl_rl/mjlab/sprint --port 6006 --bind_all --reload_interval 30; exec bash"
AWAKE="systemd-inhibit --what=sleep:idle --who='dhav $RUN_NAME' --why='RL training' --mode=block sleep ${AWAKE_HOURS}h; echo '[inhibitor released]'; exec bash"

systemd-run --user --scope --quiet --unit="dhav3-train-$(date +%s)" \
  tmux new-session -d -s "$SESSION" -n train "bash -lc \"$TRAIN\""
# Eval/suite windows compete with training for the GPU/CPU (they doubled the
# iteration time) -> OFF unless asked: WITH_EVAL=1 scripts/tmux_train_v3.sh
if [[ "${WITH_EVAL:-0}" == 1 ]]; then
  tmux new-window -t "$SESSION" -n eval "bash -lc \"$EVAL\""
  tmux new-window -t "$SESSION" -n suite "bash -lc \"$SUITE\""
fi
tmux new-window -t "$SESSION" -n tb "bash -lc \"$TB\""
tmux new-window -t "$SESSION" -n awake "bash -lc \"$AWAKE\""
tmux select-window -t "$SESSION:train"

echo "[tmux] session : $SESSION   (tmux attach -t $SESSION ; detach: Ctrl-b d)"
echo "[tmux] run     : $RUN_NAME  ($NUM_ENVS envs, $MAX_ITER its, task $TASK)"
echo "[tmux] log     : $STDOUT"
echo "[tmux] suite   : analysis/v3_suite/<run>/model_<N>/summary.md every $SUITE_EVERY its"
echo "[tmux] tb      : http://localhost:6006"
