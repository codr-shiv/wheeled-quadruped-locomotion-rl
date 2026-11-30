#!/bin/bash
# Diagnosis (2026-11-30 22:58): S4S's uphill curriculum stalled at ~row 5.8 (21-22 deg) over 1500 it with the KL anchor
# 0.1 to S4. Two 400-it runs from S4 model_1500 without the anchor (A: as S4S; B: + slope_hold x2) -> does the uphill
# terrain level rise past row 6? Offline branch runs; nothing in the lineage.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens
for spec in "noanchor anchor_beta=0.0" "noanchor_hold4 anchor_beta=0.0 slope.hold.weight=4.0"; do
  set -- $spec; n=$1; shift; mkdir -p $L/branch_s4s_$n
  $PY train/branches/launch_screen.py --stage S4S --run branch_s4s_$n --iters 400 --set "$@" > $L/branch_s4s_$n/train.log 2>&1 &
  sleep 60
done
wait; echo "$(date +%T) done"
