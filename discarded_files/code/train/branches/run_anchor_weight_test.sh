#!/bin/bash
# Anchor-vs-weight test (user go 2026-12-01, SLOPE_ROOT_CAUSE.md 13): A0 = stand_wheel 0.3 with NO KL anchor; W10 = stand_wheel 1.0 with the anchor (0.1). 400 it from S4S m1000.
# (share 0.3 / 0.5, <= 25 deg) + the zero-command stand_hold, then for each: corrected slope battery (15/20/25 deg),
# full flat audit (drift checks), 72-run broad screen. Pass (fixed in advance): flat drift < 0.05 m/s; <= 25 deg rows
# better than S4S m1000 (uphill at cmd 3 / 4.19, traverse drift, holds, no more falls / self-contacts); broad <= ~8/72.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens; D=logs/him_rsl_rl/mjlab/e2e/dhav1w
for spec in "A0 anchor_beta=0 slope_tilt.stand_wheel.weight=0.3" "W10 slope_tilt.stand_wheel.weight=1.0"; do set -- $spec; R=$1; shift
  mkdir -p $L/branch_s4t_$R
  $PY train/branches/launch_screen.py --stage S4T --run branch_s4t_$R --iters 400 --set "$@" > $L/branch_s4t_$R/train.log 2>&1 &
  sleep 60
done
wait
echo "$(date +%T) trained"
for n in A0 W10; do
  CK=$(ls -d $D/*_branch_s4t_$n | tail -1)/model_399.pt; E=$L/eval/val_$n; mkdir -p $E
  ( $PY scripts/export_deploy.py $CK --out $E/export --lat-acc 2.943 --vx-max 4.19 > $E/export.log 2>&1
    OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $E/export/final.pt --slopes --only slope15 slope20 slope25 --workers 2 --actuator-model xterra2026 --out $E/slope > $E/slope.log 2>&1
    OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $E/export/final.pt --workers 1 --actuator-model xterra2026 --out $E/audit > $E/audit.log 2>&1
    OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models $E/export/final.pt --scen cruise55 stopgo steer4 \
      --seeds 24 --seed0 200 --workers 2 --out $E/terrain72.json > $E/terrain.log 2>&1 ) &
done
wait
echo "$(date +%T) validation done"
