#!/usr/bin/env bash
# Start the speedmaxnew (speed fine-tune) search loop as systemd user unit xt-speedmaxnew (fallback to detached nohup if no systemd user bus).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/team8914/miniconda3/envs/dhav/bin/python}"
CFG="$REPO/fine_tune_speed/speedmaxnew.yaml"
mkdir -p "$REPO/logs/speedmaxnew"
if systemctl --user is-active -q xt-speedmaxnew 2>/dev/null; then
  echo "xt-speedmaxnew is already running"; exit 1
fi
if systemctl --user reset-failed xt-speedmaxnew 2>/dev/null || systemctl --user status >/dev/null 2>&1; then
  systemd-run --user --unit xt-speedmaxnew --working-directory="$REPO" -p MemoryMax=28G --setenv=PY="$PY" \
    /bin/bash "$REPO/fine_tune_speed/run_speedmaxnew.sh"
  systemctl --user is-active -q xt-speedmaxnew-tb || systemd-run --user --unit xt-speedmaxnew-tb \
    --working-directory="$REPO" -p MemoryMax=4G "$(dirname "$PY")/tensorboard" \
    --logdir logs/him_rsl_rl/mjlab/speedmaxnew --port 6011 --bind_all --reload_interval 60 || true
  echo "started systemd unit xt-speedmaxnew (log logs/speedmaxnew/run.log, hub logs/speedmaxnew/hub)"
else
  nohup /bin/bash "$REPO/fine_tune_speed/run_speedmaxnew.sh" </dev/null >/dev/null 2>&1 &
  echo "started detached run_speedmaxnew.sh pid=$! (log logs/speedmaxnew/run.log, hub logs/speedmaxnew/hub)"
fi
