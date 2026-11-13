#!/usr/bin/env bash
# Start the from-scratch run (MODE=fresh) once a given training process has exited.
#
#   nohup setsid scripts/queue_fresh_after.sh <train pid> <probe-watcher pid> <run dir of that training> &
#
# Waits for the training to end, lets its MuJoCo checker finish its last check
# (up to 40 min), stops that checker, then launches MODE=fresh from this worktree
# (GPU queue rule: never start while another job holds the GPU).
set -uo pipefail
TRAIN_PID="$1"; PROBE_PID="$2"; RUN_DIR="$3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[queue] $(date) waiting for training pid $TRAIN_PID"
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 60; done
echo "[queue] $(date) training ended"
last=$(ls "$RUN_DIR"/model_*.pt 2>/dev/null | sed -E 's/.*model_([0-9]+)\.pt/\1/' | sort -n | awk '$1 % 200 == 0' | tail -1)
for _ in $(seq 1 40); do
  [[ -z "$last" || -f "$RUN_DIR/_probe/$last.json" ]] && break
  sleep 60
done
kill "$PROBE_PID" 2>/dev/null || true
while nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; do sleep 60; done
echo "[queue] $(date) launching MODE=fresh"
cd "$HERE" && MODE=fresh scripts/train_skate10p.sh
