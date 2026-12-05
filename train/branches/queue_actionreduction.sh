#!/bin/bash
# Candidate eval queue for the action-std reduction (ACTION_REDUCTION_PLAN.md steps 5-6), one eval at a time:
# m1000 (anneal end, appears first) -> select -> m1199 (hold end) -> select -> m1100 only if nothing passed yet.
# usage: train/branches/queue_actionreduction.sh <arm> [workers=8]   (log: discarded_logs/actionreduction_on_s75_20261205/queue_<arm>.log)
set -e
cd "$(dirname "$0")/../.."
ARM=$1; W=${2:-8}
PY=${XT_PYTHON:-/home/team8914/miniconda3/envs/dhav/bin/python}
export PYTHONPATH=$PWD
E="$PY train/branches/eval_actionreduction.py"
D=logs/him_rsl_rl/mjlab/e2e/dhav1w
wait_ckpt() {   # model file appears and is no longer being written
  until f=$(ls $D/*_ar_${ARM}_s75/model_$1.pt 2>/dev/null) && [ -n "$f" ]; do sleep 30; done
  sleep 30; echo "$f"
}
DONE=()
for IT in 1000 1199 1100; do
  if [ "$IT" = 1100 ] && grep -q '"chosen": "' discarded_logs/actionreduction_on_s75_20261205/eval/selection.json 2>/dev/null; then
    echo "$(date +%T) a candidate already passes; skipping m1100"; break
  fi
  CK=$(wait_ckpt $IT)
  echo "$(date +%T) eval ${ARM}_m$IT <- $CK"
  $E eval ${ARM}_m$IT "$CK" --workers $W
  DONE+=(${ARM}_m$IT)
  echo "$(date +%T) select ${DONE[*]}"
  $E select --start start --cands "${DONE[@]}"
done
echo "$(date +%T) queue done"
