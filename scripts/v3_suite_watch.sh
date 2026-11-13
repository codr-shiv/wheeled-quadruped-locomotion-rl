#!/usr/bin/env bash
# Run scripts/v3_eval_suite.py on every EVERY-th checkpoint of a run, once each,
# oldest first, polling for new ones. Used by the `suite` window of
# scripts/tmux_train_v3.sh; safe to (re)start by hand at any time:
#
#   scripts/v3_suite_watch.sh <run_dir> <task> [EVERY=1000]
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
RUN="$1"; TASK="$2"; EVERY="${3:-1000}"
PY="${PY:-/home/akshat-sinha/Research/robotics/environments/robo/bin/python}"
NAME="$(basename "$RUN")"
echo "[suite-watch] run=$NAME task=$TASK every=$EVERY"
while true; do
  for c in $(ls "$RUN"/model_*.pt 2>/dev/null | sort -V); do
    i="$(basename "$c" .pt)"; i="${i#model_}"
    (( i > 0 && i % EVERY == 0 )) || continue
    out="analysis/v3_suite/$NAME/model_$i/summary.md"
    [[ -f "$out" ]] && continue
    echo "[suite-watch] $(date +%H:%M) checking model_$i"
    "$PY" scripts/v3_eval_suite.py "$c" --task "$TASK" > /dev/null 2>&1
    grep -E "instant launch|dash|turn_|push|Overall" "$out" 2>/dev/null | head -10
  done
  sleep 300
done
