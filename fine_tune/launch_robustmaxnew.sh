#!/usr/bin/env bash
# Start the robustmaxnew search loop as systemd user unit xt-robustmaxnew (fallback to detached nohup if no systemd user bus).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/team8914/miniconda3/envs/dhav/bin/python}"
CFG="$REPO/fine_tune/robustmaxnew.yaml"
mkdir -p "$REPO/logs/robustmaxnew"
if systemctl --user is-active -q xt-robustmaxnew 2>/dev/null; then
  echo "xt-robustmaxnew is already running"; exit 1
fi
if systemctl --user reset-failed xt-robustmaxnew 2>/dev/null || systemctl --user status >/dev/null 2>&1; then
  systemd-run --user --unit xt-robustmaxnew --working-directory="$REPO" -p MemoryMax=36G --setenv=PY="$PY" \
    /bin/bash "$REPO/fine_tune/run_robustmaxnew.sh"
  systemctl --user is-active -q xt-robustmaxnew-tb || systemd-run --user --unit xt-robustmaxnew-tb \
    --working-directory="$REPO" -p MemoryMax=4G "$(dirname "$PY")/tensorboard" \
    --logdir logs/him_rsl_rl/mjlab/robustmaxnew --port 6009 --bind_all --reload_interval 60 || true
  echo "started systemd unit xt-robustmaxnew (log logs/robustmaxnew/run.log, hub logs/robustmaxnew/hub)"
else
  nohup /bin/bash "$REPO/fine_tune/run_robustmaxnew.sh" </dev/null >/dev/null 2>&1 &
  echo "started detached run_robustmaxnew.sh pid=$! (log logs/robustmaxnew/run.log, hub logs/robustmaxnew/hub)"
fi
