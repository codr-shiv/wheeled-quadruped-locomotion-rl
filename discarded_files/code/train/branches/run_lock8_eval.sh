#!/bin/bash
# Wider wheel lock (user go 2026-12-01 ~07:30, SLOPE_ROOT_CAUSE.md 17): S4T m1000 exported with --lock-w-eps 8 vs the
# current 2; slope yaw/hold set, full audit, broad 72 (seeds 200-223). Pass: hold speed < 0.05 m/s in every direction
# on 0-25 deg; broad / audit / slope rows not worse than lock 2.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; O=logs/branches/screens/eval/lock8; mkdir -p $O
CK=logs/pipeline/S4T/selected/model_1000.pt
$PY scripts/export_deploy.py $CK --out $O/export --lat-acc 2.943 --vx-max 4.19 --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 > $O/export.log 2>&1
OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $O/export/final.pt --slope-yaw --workers 4 --actuator-model xterra2026 --out $O/slope_yaw > $O/slope_yaw.log 2>&1
OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $O/export/final.pt --slopes --only slope15 slope20 slope25 --workers 4 --actuator-model xterra2026 --out $O/slope > $O/slope.log 2>&1
OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $O/export/final.pt --workers 4 --actuator-model xterra2026 --out $O/audit > $O/audit.log 2>&1
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models $O/export/final.pt --scen cruise55 stopgo steer4 --seeds 24 --seed0 200 --workers 4 --out $O/terrain72.json > $O/terrain.log 2>&1
echo "$(date +%T) lock8 done"
