#!/bin/bash
# Evaluate a wheel34 branch's checkpoints, one after another (--workers 4): eval_wheel34.py (W 34 speed probes +
# 33 / 35 / v_nl, Terrain.py 72, audit, torque RMS) and gap_probe.py (ramp + instant steps), into
# logs/speed6/eval_wheel34/<tag>_m<N>/ and logs/speed6/eval_wheel34/gap_<tag>_m<N>.json.
# usage: eval_wheel34_branch.sh <run_name> <tag> <cap> <N> [<N> ...]   (waits for a running run_all --skip-std first)
set -e
cd "$(dirname "$0")/../.."
RUN=$1; TAG=$2; CAP=$3; shift 3
PY=${PY:-/home/team8914/miniconda3/envs/dhav/bin/python}
while pgrep -f "^[^ ]*python[^ ]* train/run_all.py --skip-std" >/dev/null; do sleep 30; done   # python processes only (a shell quoting the text would match itself)
until ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1; do sleep 60; done   # run may not have started yet
D=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" | tail -1)
for N in "$@"; do
  while [ ! -f "$D/model_$N.pt" ]; do sleep 30; done
  $PY train/branches/eval_wheel34.py "$D/model_$N.pt" "${TAG}_m$N" --cap "$CAP"
  XT_WHEEL_W=34 XT_WHEEL_MODE=damping $PY train/eval/gap_probe.py \
    "logs/speed6/eval_wheel34/${TAG}_m$N/export/final_unclamped.pt" --out "logs/speed6/eval_wheel34/gap_${TAG}_m$N.json" --workers 4
done
