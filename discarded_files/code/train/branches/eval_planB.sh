#!/bin/bash
# Evaluate one speed-push branch checkpoint the same way for every branch (SPEED_PUSH_PLAN.md plan B):
#   1. export with the forward clamp at 4.44 (the branch's cap);
#   2. ww_probe in the S6 env at cap 4.44 (same as the like-for-like reference: S5 winner 17, S6_4.44 26 contacts);
#   3. broad screen, selection seeds 200-295 x cruise55 / stopgo / steer4 = 288 runs (S5 winner 9/288, S6_4.44 42/288);
#   4. speed probe at 4.44 / 5.0 / 5.5 m/s, 0 and 10 kg (flat top speed, knee use; S6_4.44: 4.57 / 4.54 m/s).
# usage: train/branches/eval_planB.sh <checkpoint.pt> <tag> [cpu_workers] [cap]   (cap default 4.44; the convergence
#        branch of final.pt's policy is judged at its own cap 4.19 against the S5 winner's 9/288)
set -e
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
CK=$1; TAG=$2; W=${3:-8}; CAP=${4:-4.44}
OUT=logs/branches/eval/$TAG; mkdir -p $OUT
$PY scripts/export_deploy.py "$CK" --out $OUT/export --lat-acc 2.943 --vx-max $CAP > $OUT/export.log 2>&1
XT_E2E_CONFIG=$PWD/configs/pipeline.yaml XT_E2E_CAP=$CAP XT_E2E_CARRIED=$PWD/logs/pipeline/S5/carried_ranges.json \
  OMP_NUM_THREADS=2 $PY train/eval/ww_probe.py --ckpt "$CK" --out $OUT/ww_probe.json > $OUT/ww_probe.log 2>&1
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models $OUT/export/final.pt \
  --seeds 96 --seed0 200 --scen cruise55 stopgo steer4 --workers $W --out $OUT/terrain288.json > $OUT/terrain288.log 2>&1
OMP_NUM_THREADS=1 $PY train/eval/speed_probe.py $OUT/export/final_unclamped.pt --cmds $CAP 5.0 5.5 --payloads 0 10 \
  --workers 3 --actuator-model xterra2026 --out $OUT/speedprobe.json > $OUT/speedprobe.log 2>&1
echo "$(date +%T) $TAG evaluated"
