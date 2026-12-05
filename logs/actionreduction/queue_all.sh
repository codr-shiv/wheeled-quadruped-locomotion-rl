#!/bin/bash
# One evaluation at a time (12 workers): b3_m1000, b03_m1000, b3_m1199, b03_m1199; select after each.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; export PYTHONPATH=$PWD
E="$PY train/branches/eval_actionreduction.py"; D=logs/him_rsl_rl/mjlab/e2e/dhav1w
DONE=()
for job in b3:1000 b03:1000 b3:1199 b03:1199; do
  ARM=${job%%:*}; IT=${job##*:}
  until f=$(ls $D/*_ar_${ARM}_hi75/model_$IT.pt 2>/dev/null) && [ -n "$f" ]; do sleep 30; done; sleep 30
  echo "$(date +%T) eval ${ARM}_m$IT <- $f"
  $E eval ${ARM}_m$IT "$f" --workers 12 || echo "$(date +%T) eval ${ARM}_m$IT FAILED"
  DONE+=(${ARM}_m$IT)
  $E select --start start --cands "${DONE[@]}"
done
echo "$(date +%T) QUEUE DONE"
