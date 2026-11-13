#!/usr/bin/env bash
# Launch the SprintV2 training in a detached tmux session that lives in its OWN
# systemd user scope, so it survives closing the terminal, the IDE / Claude app
# (whose scope would otherwise take child processes down with it) and logout.
#
#   scripts/tmux_train_v2.sh                 # start (fails if the session exists)
#   tmux attach -t dhav                      # watch; detach again with Ctrl-b d
#   tmux kill-session -t dhav                # stop everything
#
# Windows:  train  - the training run (foreground, logs also to the .stdout.log)
#           eval   - per-speed checkpoint eval -> TensorBoard (every EVAL_EVERY its)
#           tb     - TensorBoard on :6006 over all sprint runs
#           awake  - sleep inhibitor for the length of the run (idle suspend only;
#                    closing the lid can still suspend the laptop)
#
# Overrides: NUM_ENVS (4096 = largest stable on an 8 GB GPU), MAX_ITER, TASK,
#            EVAL_EVERY, SESSION, PY, AWAKE_HOURS.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY="${PY:-/home/akshat-sinha/Research/robotics/environments/robo/bin/python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-SprintV2-Dhav1w}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-10000}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SESSION="${SESSION:-dhav}"
AWAKE_HOURS="${AWAKE_HOURS:-10}"
EXPERIMENT="mjlab/dhav1w/sprint_v2"
RUN_NAME="${RUN_NAME:-v2_scratch_$(date +%Y%m%d_%H%M%S)}"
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
--experiment_name '$EXPERIMENT' --run_name '$RUN_NAME' --logger tensorboard --headless \
2>&1 | tee '$STDOUT'; echo '[train exited]'; exec bash"
# The checkpoint dir is created by train.py with a timestamp prefix; wait for it.
# No nested double quotes here: this string is itself wrapped in "..." for tmux.
FIND_RUN="find logs/him_rsl_rl -type d -name '*_${RUN_NAME}'"
EVAL="cd '$REPO' && until $FIND_RUN | grep -q .; do sleep 10; done; \
$ENVV '$PY' scripts/mjlab/eval_ckpts_to_tb.py '$TASK' \$($FIND_RUN | head -1) --every $EVAL_EVERY --watch \
2>&1 | tee '$LOG_DIR/${RUN_NAME}.eval.log'; exec bash"
TB="cd '$REPO' && '$(dirname "$PY")/tensorboard' --logdir logs/him_rsl_rl/mjlab/sprint --port 6006 --bind_all --reload_interval 30; exec bash"
AWAKE="systemd-inhibit --what=sleep:idle --who='dhav $RUN_NAME' --why='RL training' --mode=block sleep ${AWAKE_HOURS}h; echo '[inhibitor released]'; exec bash"

# Own systemd scope: tmux's server forks inside it and stays independent of
# whatever launched this script.
systemd-run --user --scope --quiet --unit="dhav-train-$(date +%s)" \
  tmux new-session -d -s "$SESSION" -n train "bash -lc \"$TRAIN\""
tmux new-window -t "$SESSION" -n eval "bash -lc \"$EVAL\""
tmux new-window -t "$SESSION" -n tb "bash -lc \"$TB\""
tmux new-window -t "$SESSION" -n awake "bash -lc \"$AWAKE\""
tmux select-window -t "$SESSION:train"

echo "[tmux] session : $SESSION   (tmux attach -t $SESSION ; detach: Ctrl-b d)"
echo "[tmux] run     : $RUN_NAME  ($NUM_ENVS envs, $MAX_ITER its, task $TASK)"
echo "[tmux] log     : $STDOUT"
echo "[tmux] tb      : http://localhost:6006"
