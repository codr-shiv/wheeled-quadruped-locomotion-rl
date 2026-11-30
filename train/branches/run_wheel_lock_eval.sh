#!/bin/bash
# Wheel-lock evaluation (user decision 2026-12-01, SLOPE_ROOT_CAUSE.md 16): S4 m1500 and T30 (S4T validation) exported
# with and without --wheel-lock; full audit + slope battery (15/20/25) + broad 72 on the same seeds. Pass: zero-command
# drift < 0.05 with the lock, and every non-zero-command result identical / not worse than without it.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; O=logs/branches/screens/eval/wheel_lock
D=logs/him_rsl_rl/mjlab/e2e/dhav1w
declare -A CK=([S4]=logs/pipeline/S4/selected/model_1500.pt [T30]=$(ls -d $D/*_branch_s4t_T30 | tail -1)/model_399.pt)
for m in S4 T30; do for v in off on; do
  E=$O/${m}_$v; mkdir -p $E
  $PY scripts/export_deploy.py ${CK[$m]} --out $E/export --lat-acc 2.943 --vx-max 4.19 $([ $v = on ] && echo --wheel-lock) > $E/export.log 2>&1
done; done
echo "$(date +%T) exported"
for m in S4 T30; do for v in off on; do E=$O/${m}_$v
  OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models $E/export/final.pt --scen cruise55 stopgo steer4 \
    --seeds 24 --seed0 200 --workers 2 --out $E/terrain72.json > $E/terrain.log 2>&1 &
done; done
wait
echo "$(date +%T) broad done"
for m in S4 T30; do for v in off on; do E=$O/${m}_$v   # audits one at a time (scene-file race)
  OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $E/export/final.pt --workers 6 --actuator-model xterra2026 --out $E/audit > $E/audit.log 2>&1
  OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $E/export/final.pt --slopes --only slope15 slope20 slope25 --workers 6 --actuator-model xterra2026 --out $E/slope > $E/slope.log 2>&1
done; done
echo "$(date +%T) done"
