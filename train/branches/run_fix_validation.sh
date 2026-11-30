#!/bin/bash
# Validation of SLOPE_ROOT_CAUSE.md fixes (user go 2026-12-01 ~00:05): 400 it from S4 model_1500 (= S4S's start), two at
# a time; then for A, B and the no-fix control (S4S model_400, same iteration): the in-training replay probe
# (exposure / uphill achievement by angle), the slope battery, a 72-run broad screen.
#   A = F1 row_mix 0.5 + F3 slope_standing 0.176 (total standing ~30 % on slope columns)
#   B = A + F2 track_widen 2.0
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens; D=logs/him_rsl_rl/mjlab/e2e/dhav1w
A_SET="slope.row_mix=0.5 slope.slope_standing=0.176"
mkdir -p $L/branch_s4s_fixA $L/branch_s4s_fixB
$PY train/branches/launch_screen.py --stage S4S --run branch_s4s_fixA --iters 400 --set $A_SET > $L/branch_s4s_fixA/train.log 2>&1 &
sleep 60
$PY train/branches/launch_screen.py --stage S4S --run branch_s4s_fixB --iters 400 --set $A_SET slope.track_widen=2.0 > $L/branch_s4s_fixB/train.log 2>&1 &
wait
echo "$(date +%T) trained"
A=$(ls -d $D/*_branch_s4s_fixA | tail -1)/model_399.pt
B=$(ls -d $D/*_branch_s4s_fixB | tail -1)/model_399.pt
C=$(ls -d $D/*_e2e_S4S | tail -1)/model_400.pt
O=logs/branches/analysis; mkdir -p $O
for spec in "ctrl400 $C" "fixA $A" "fixB $B"; do set -- $spec
  OMP_NUM_THREADS=4 XT_E2E_CONFIG=$PWD/configs/pipeline.yaml XT_E2E_CAP=4.19 XT_E2E_CARRIED=$PWD/logs/pipeline/S4/carried_ranges.json \
    $PY train/eval/slope_train_probe.py --ckpt $2 --out $O/slope_train_$1.json > $O/slope_train_$1.log 2>&1
  echo "$(date +%T) replay probe $1 done"
done
for spec in "ctrl400 $C" "fixA $A" "fixB $B"; do set -- $spec
  E=$L/eval/val_$1; mkdir -p $E
  ( $PY scripts/export_deploy.py $2 --out $E/export --lat-acc 2.943 --vx-max 4.19 > $E/export.log 2>&1
    OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $E/export/final.pt --slopes --workers 3 --actuator-model xterra2026 --out $E/slope > $E/slope.log 2>&1
    OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models $E/export/final.pt --scen cruise55 stopgo steer4 \
      --seeds 24 --seed0 200 --workers 3 --out $E/terrain72.json > $E/terrain.log 2>&1 ) &
done
wait
echo "$(date +%T) validation done"
