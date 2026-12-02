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
  /bin/bash -c "exec '$PY' fine_tune/pbt/coordinator.py --config '$CFG' run >> logs/speedmax/run.log 2>&1"
echo "started xt-speedmax (log logs/speedmax/run.log, decisions logs/speedmax/hub/PBT_LOG.md)"
