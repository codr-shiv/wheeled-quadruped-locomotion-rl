#!/bin/bash
# Yaw tracking + zero-command hold on slopes 0/15/20/25 deg (deploy_audit --slope-yaw; user 2026-12-01). Exports carry
# the pipeline's wheel lock. 2 workers (the S4T selection uses 8).
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; O=logs/branches/screens/eval/slope_yaw; mkdir -p $O
LOCK=$($PY train/run_pipeline.py export-flags)
declare -A CK=([S4]=logs/pipeline/S4/selected/model_1500.pt [S4S]=logs/pipeline/S4S/selected/model_1000.pt
               [S4T_g1000]=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_e2e_S4T | tail -1)/model_1000.pt)
for m in S4T_g1000 S4 S4S; do
  $PY scripts/export_deploy.py ${CK[$m]} --out $O/$m/export --lat-acc 2.943 --vx-max 4.19 $LOCK > $O/$m.export.log 2>&1
  OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $O/$m/export/final.pt --slope-yaw --workers 2 \
    --actuator-model xterra2026 --out $O/$m/audit > $O/$m.audit.log 2>&1
  echo "$(date +%T) $m done"
done
