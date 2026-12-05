#!/usr/bin/env bash
# Start the PBT search loop as systemd user unit xt-pbt (fine_tune/README.md). Needs `coordinator.py init` and
# `coordinator.py ref` first. Clean stop: touch logs/pbt/hub/STOP. Never start it twice.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/team8914/miniconda3/envs/dhav/bin/python}"
CFG="${1:-$REPO/fine_tune/pbt.yaml}"
if systemctl --user is-active -q xt-pbt; then echo "xt-pbt is already running"; exit 1; fi
systemctl --user reset-failed xt-pbt 2>/dev/null || true
mkdir -p "$REPO/logs/pbt"
systemd-run --user --unit xt-pbt --working-directory="$REPO" -p MemoryMax=24G --setenv=PY="$PY" \
  /bin/bash -c "exec '$PY' fine_tune/pbt/coordinator.py --config '$CFG' run >> logs/pbt/run.log 2>&1"
echo "started xt-pbt (log logs/pbt/run.log, decisions logs/pbt/hub/PBT_LOG.md)"
