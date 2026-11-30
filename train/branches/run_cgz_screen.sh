#!/bin/bash
# Vertical-CG weight screen (stage S4Z, user 2026-11-30): 300 iterations each from S4 model_1500, two trainings at a
# time (GPU rule), each pair evaluated (eval_cgz.sh, 4 workers each) while the next pair trains.
# Candidates (|w_bound|, |w_rate|): CTRL 0/0 (critic input only), A 5/0.5, B 20/1, C 50/3 (S4 baseline probe: 0.02 %
# of steps outside 25-48 cm, mean |dh/dt| 0.073 m/s -> rate 0.5-3 costs ~1-3 % of the per-step reward).
cd "$(dirname "$0")/../.."
L=logs/branches/cgz; mkdir -p $L
D=logs/him_rsl_rl/mjlab/e2e/dhav1w
pair() {
  for spec in "$@"; do set -- $spec
    train/branches/launch_cgz.sh "branch_cgz_$1" "$2" "$3" 300 > "$L/branch_cgz_$1.log" 2>&1 &
    sleep 60
  done
  wait
}
evals() {
  for t in "$@"; do
    ck=$(ls -d $D/*_branch_cgz_$t | tail -1)/model_299.pt
    [ -f "$ck" ] && train/branches/eval_cgz.sh "$ck" "cgz_$t" 4 > "$L/eval_$t.log" 2>&1 &
  done
}
echo "$(date +%T) pair 1"; pair "CTRL 0 0" "A 5 0.5"; evals CTRL A
echo "$(date +%T) pair 2"; pair "B 20 1" "C 50 3"; evals B C
wait
echo "$(date +%T) screen done"
