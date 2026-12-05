#!/bin/bash
# S4S screen (SLOPE_PLAN.md 7, step 3): 400 iterations each from S4 model_1500, two trainings at a time, each pair
# evaluated (eval_screen.sh, 4 workers each) while the next pair trains.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
L=logs/branches/screens; mkdir -p $L
D=logs/him_rsl_rl/mjlab/e2e/dhav1w
run() {  # name, overrides...
  local n=$1; shift
  mkdir -p $L/branch_s4s_$n
  $PY train/branches/launch_screen.py --stage S4S --run branch_s4s_$n --iters 400 --set "$@" > $L/branch_s4s_$n/train.log 2>&1
}
evals() {
  for n in "$@"; do
    ck=$(ls -d $D/*_branch_s4s_$n | tail -1)/model_399.pt
    [ -f "$ck" ] && train/branches/eval_screen.sh "$ck" "s4s_$n" 4 > $L/eval_s4s_$n.log 2>&1 &
  done
}
echo "$(date +%T) pair 1: CTRL, CORE05"
run CTRL slope.relax_r=0.0 slope.hold.weight=0.0 slope.normal_vz=false & sleep 60
run CORE05 slope.relax_r=0.5 & wait
evals CTRL CORE05
echo "$(date +%T) pair 2: CORE08, CORECG"
run CORE08 slope.relax_r=0.8 & sleep 60
run CORECG slope.relax_r=0.5 slope.cg_k=2.0 & wait
evals CORE08 CORECG
wait
echo "$(date +%T) screen done"
