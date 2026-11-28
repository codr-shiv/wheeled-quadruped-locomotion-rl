#!/usr/bin/env bash
# Launch (or resume) the whole end-to-end pipeline as a systemd user unit, so it survives the terminal / app closing
# and a reboot-restart of the unit resumes from logs/pipeline/state.json.
#   train/launch.sh            start  (asks nothing; run only after the go)
#   touch logs/pipeline/STOP   clean stop after the current checkpoint (remove the file to allow a later resume)
#   journalctl --user -u xt-e2e -f    /   python train/run_pipeline.py status
# KillMode=control-group: stopping the unit also stops the trainer and the gate workers (no orphaned children).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$(command -v python)}"
UNIT="${UNIT:-xt-e2e}"
mkdir -p "$REPO/logs/pipeline"
if systemctl --user is-active --quiet "$UNIT"; then echo "[launch] $UNIT already running"; exit 1; fi
systemd-run --user --unit="$UNIT" --collect -p KillMode=control-group -p MemoryMax=56G \
  -p WorkingDirectory="$REPO" -E PY="$PY" -E PATH="$PATH" \
  "$PY" "$REPO/train/run_pipeline.py" run
echo "[launch] started unit $UNIT; follow: journalctl --user -u $UNIT -f"
