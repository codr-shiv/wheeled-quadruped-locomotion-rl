#!/usr/bin/env bash
# Start the speedmax search loop as systemd user unit xt-speedmax (docs/speed6/SPEEDMAX_METHOD.md). Needs
# `coordinator.py --config fine_tune/speedmax.yaml init` and `... ref` first. Clean stop: touch logs/speedmax/hub/STOP
# (and logs/speedmax/hub/NO_AUTORESUME before any deliberate stop). Never start it twice.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/team8914/miniconda3/envs/dhav/bin/python}"
CFG="$REPO/fine_tune/speedmax.yaml"
if systemctl --user is-active -q xt-speedmax; then echo "xt-speedmax is already running"; exit 1; fi
systemctl --user reset-failed xt-speedmax 2>/dev/null || true
mkdir -p "$REPO/logs/speedmax"
systemd-run --user --unit xt-speedmax --working-directory="$REPO" -p MemoryMax=24G --setenv=PY="$PY" \
  /bin/bash "$REPO/fine_tune/run_speedmax.sh"   # REF evaluation (skips what is done) then the round loop
# TensorBoard (transient unit, gone after a reboot): restart it too
# line = ONE continuous run S0 -> X2 -> the current best's speedmax segments; members = every segment as its own run
systemctl --user is-active -q xt-speedmax-tb || systemd-run --user --unit xt-speedmax-tb --working-directory="$REPO" \
  -p MemoryMax=4G "$(dirname "$PY")/tensorboard" \
  --logdir_spec "line:logs/tensorboard/speedmax,members:logs/him_rsl_rl/mjlab/speedmax" --port 6008 --bind_all \
  --reload_interval 60 || true
systemctl --user is-active -q xt-speedmax-tbsync || systemd-run --user --unit xt-speedmax-tbsync \
  --working-directory="$REPO" -p MemoryMax=8G "$PY" train/branches/tb_sync_speedmax.py --loop 120 || true
echo "started xt-speedmax (log logs/speedmax/run.log, decisions logs/speedmax/hub/PBT_LOG.md)"
# the single runner (train/run_all.py) waits for this search, then: speedmax final -> std convergence -> export
[ -f "$REPO/logs/speedmax/HOLD_RUN_ALL" ] || systemctl --user is-active -q xt-run-all || systemd-run --user --unit xt-run-all --working-directory="$REPO" \
  -p MemoryMax=24G --setenv=PY="$PY" /bin/bash -c "exec '$PY' train/run_all.py >> logs/run_all_unit.log 2>&1" || true
