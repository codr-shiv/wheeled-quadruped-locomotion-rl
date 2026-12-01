#!/bin/bash
# S4V screens (SLOPE_PLAN.md 10.4 / 13; user 2026-12-01: run to the end of S4V with the defined checks).
# Needs S4T frozen (logs/pipeline/S4T/selected). Steps:
#   0. baseline: S4T winner exported at cap 6.5 (export wheel lock) -> eval_screen (slopes 15-25, audit, broad 72,
#      speed probe 5.0-6.5) + ww_probe (GPU, S4V env, cap 6.5)
#   1. 5-iteration smoke of the S4V task
#   2. screens, 400 it from the S4T winner, 2 at a time: V-G (same-side floor off) + V-4 ; V-4a (anchor 0.1) + V-4t
#      (thigh_drive 1.0); each evaluated like the baseline.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens; D=logs/him_rsl_rl/mjlab/e2e/dhav1w
CMDS="5.0 5.5 6.0 6.5"; S4T=$(ls logs/pipeline/S4T/selected/model_*.pt | head -1)
WW() { XT_E2E_CONFIG=configs/pipeline.yaml XT_E2E_CAP=6.5 XT_E2E_CARRIED=logs/pipeline/S4T/carried_ranges.json OMP_NUM_THREADS=1 \
       $PY train/eval/ww_probe.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --ckpt "$1" --out "$2" > "$2.log" 2>&1; }
echo "$(date +%T) baseline $S4T"
mkdir -p $L/eval/v_base
WW "$S4T" $L/eval/v_base/ww.json
bash train/branches/eval_screen.sh "$S4T" v_base 8 6.5 "$CMDS"
echo "$(date +%T) smoke"
mkdir -p $L/branch_s4v_smoke
$PY train/branches/launch_screen.py --stage S4V --run branch_s4v_smoke --iters 5 > $L/branch_s4v_smoke/train.log 2>&1 || { echo "SMOKE FAILED"; exit 1; }
run_pair() {   # tag1 "args1" tag2 "args2"
  for spec in "$1|$2" "$3|$4"; do T=${spec%%|*}; A=${spec#*|}; mkdir -p $L/branch_s4v_$T
    eval $PY train/branches/launch_screen.py --stage S4V --run branch_s4v_$T --iters 400 $A > $L/branch_s4v_$T/train.log 2>&1 &
    sleep 60; done
  wait; echo "$(date +%T) trained $1 $3"
  # one evaluation at a time (deploy_audit scene-file race; ww_probe on the GPU only with no trainer running)
  for T in $1 $3; do CK=$(ls -d $D/*_branch_s4v_$T | tail -1)/model_399.pt
    [ -f "$CK" ] || { echo "MISSING $CK"; continue; }
    WW "$CK" $L/eval/v_$T.ww.json; bash train/branches/eval_screen.sh "$CK" v_$T 8 6.5 "$CMDS"; mv $L/eval/v_$T.ww.json* $L/eval/v_$T/
  done
}
run_pair G "--set speed.same_side.enabled=false" 4 ""
run_pair 4a "--stage-set anchor_beta=0.1" 4t "--set speed.thigh_drive.weight=1.0"
wait
echo "$(date +%T) S4V screens done"
