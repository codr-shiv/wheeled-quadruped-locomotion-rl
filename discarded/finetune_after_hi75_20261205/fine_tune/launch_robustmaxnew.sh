#!/usr/bin/env bash
# Start a robustmaxnew ("robusthope") search as a systemd user unit (fallback: detached nohup if no systemd user bus).
#   bash fine_tune/launch_robustmaxnew.sh [CONFIG]          default CONFIG = fine_tune/robustmaxnew.yaml
# The unit name (config `unit`), the log folder (parent of config `hub.root`) and the member-run folder
# (logs/him_rsl_rl/<config `experiment`>) all come from the config, so two configs can run side by side.
# Environment: PY = python of the dhav env (default: `python` on PATH, then the team PC's conda path);
#   CUDA_VISIBLE_DEVICES = which GPU this search uses (e.g. 1 for the second GPU of the same machine);
#   TB_PORT = live TensorBoard port (default 6009; another port for a second search on the same machine).
# See finetune_running_instruction.md.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG="${1:-fine_tune/robustmaxnew.yaml}"
if [ -z "${PY:-}" ]; then
  if command -v python >/dev/null 2>&1 && python -c "import mjlab, rsl_rl" 2>/dev/null; then PY="$(command -v python)";
  else PY=/home/team8914/miniconda3/envs/dhav/bin/python; fi
fi
read -r UNIT LOGD EXP < <(cd "$REPO" && "$PY" -c "
import yaml, os; C = yaml.safe_load(open('$CFG'))
print(C['unit'], os.path.dirname(C['hub']['root']), C['experiment'])")
mkdir -p "$REPO/$LOGD"
if systemctl --user is-active -q "$UNIT" 2>/dev/null; then
  echo "$UNIT is already running"; exit 1
fi
ENVS=(--setenv=PY="$PY")
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && ENVS+=(--setenv=CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
if systemctl --user reset-failed "$UNIT" 2>/dev/null || systemctl --user status >/dev/null 2>&1; then
  systemd-run --user --unit "$UNIT" --working-directory="$REPO" -p MemoryMax=28G "${ENVS[@]}" \
    /bin/bash "$REPO/fine_tune/run_robustmaxnew.sh" "$CFG"
  systemctl --user is-active -q "$UNIT-tb" || systemd-run --user --unit "$UNIT-tb" \
    --working-directory="$REPO" -p MemoryMax=4G "$(dirname "$PY")/tensorboard" \
    --logdir "logs/him_rsl_rl/$EXP" --port "${TB_PORT:-6009}" --bind_all --reload_interval 60 || true
  echo "started systemd unit $UNIT (config $CFG, log $LOGD/run.log, hub $LOGD/hub, TensorBoard :${TB_PORT:-6009})"
else
  nohup /bin/bash "$REPO/fine_tune/run_robustmaxnew.sh" "$CFG" </dev/null >/dev/null 2>&1 &
  echo "started detached run_robustmaxnew.sh pid=$! (config $CFG, log $LOGD/run.log, hub $LOGD/hub)"
fi
