#!/bin/bash
# S4T yaw validation (user go 2026-12-01 ~07:30, SLOPE_ROOT_CAUSE.md 17): 400 it from S4S m1000, S4T env (T30) with a
# tighter yaw reward: Y3 = std 0.25 weight 3, Y45 = std 0.25 weight 4.5. Then per variant: eval_screen (export with
# the pipeline's lock flags, slopes 15-25, audit, broad 72, speed) + the slope yaw / hold set (deploy_audit --slope-yaw).
# Pass (fixed in advance): turning while driving >= 0.85 of command on flat and <= 25 deg, spins >= 0.9; nothing worse
# than S4T m1000 (slopes 0 falls / 0 self-contacts, broad not significantly worse, audit not lower).
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens; D=logs/him_rsl_rl/mjlab/e2e/dhav1w
for spec in "Y3 {std: 0.25, weight: 3.0}" "Y45 {std: 0.25, weight: 4.5}"; do R=${spec%% *}; V=${spec#* }
  mkdir -p $L/branch_s4t_$R
  $PY train/branches/launch_screen.py --stage S4T --run branch_s4t_$R --iters 400 --set "slope_tilt.yaw_track=$V" > $L/branch_s4t_$R/train.log 2>&1 &
  sleep 60
done
wait
echo "$(date +%T) trained"
for n in Y3 Y45; do CK=$(ls -d $D/*_branch_s4t_$n | tail -1)/model_399.pt
  # one at a time: deploy_audit has a scene-file race (CLAUDE.md gotchas)
  bash train/branches/eval_screen.sh $CK val_$n 6 4.19 "4.19"
    OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $L/eval/val_$n/export/final.pt --slope-yaw --workers 6 \
      --actuator-model xterra2026 --out $L/eval/val_$n/slope_yaw > $L/eval/val_$n/slope_yaw.log 2>&1
done
echo "$(date +%T) yaw validation done"
