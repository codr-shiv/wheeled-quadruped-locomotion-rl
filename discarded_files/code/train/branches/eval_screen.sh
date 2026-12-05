#!/bin/bash
# Evaluate one screen checkpoint (SLOPE_PLAN.md 7 / 10.4): export at the stage's cap, slope battery (deploy_audit
# --slopes), deployability audit, 72-run broad screen (seeds 200-223), flat speed probe. CPU only.
# usage: train/branches/eval_screen.sh <ckpt.pt> <tag> [workers 4] [vx_max 4.19] [speed cmds "4.19 5.0"]
set -e
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python
CK=$1; TAG=$2; W=${3:-4}; VX=${4:-4.19}; CMDS=${5:-"4.19 5.0"}
O=$R/logs/branches/screens/eval/$TAG; mkdir -p "$O"
LOCK=$("$PY" train/run_pipeline.py export-flags); SLOPES=$("$PY" train/run_pipeline.py export-flags slope)   # as the pipeline
echo "$(date +%T) $TAG: export $CK (vx-max $VX)"
"$PY" scripts/export_deploy.py "$CK" --out "$O/export" --lat-acc 2.943 --vx-max "$VX" $LOCK > "$O/export.log" 2>&1
echo "$(date +%T) $TAG: slope battery"
OMP_NUM_THREADS=1 "$PY" scripts/deploy_audit.py --policy "$O/export/final.pt" --slopes $SLOPES --workers "$W" --actuator-model xterra2026 --out "$O/slope" > "$O/slope.log" 2>&1
"$PY" train/eval/slope_summary.py "$TAG=$O/slope/audit.json" --json="$O/slope_summary.json" > "$O/slope_summary.txt"
echo "$(date +%T) $TAG: audit"
OMP_NUM_THREADS=1 "$PY" scripts/deploy_audit.py --policy "$O/export/final.pt" --workers "$W" --actuator-model xterra2026 --out "$O/audit" > "$O/audit.log" 2>&1
echo "$(date +%T) $TAG: broad screen 72"
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 "$PY" train/eval/terrain_broad.py --models "$O/export/final.pt" \
  --scen cruise55 stopgo steer4 --seeds 24 --seed0 200 --workers "$W" --out "$O/terrain72.json" > "$O/terrain.log" 2>&1
echo "$(date +%T) $TAG: speed probe"
OMP_NUM_THREADS=1 "$PY" train/eval/speed_probe.py "$O/export/final_unclamped.pt" --cmds $CMDS --payloads 0 10 --workers 2 \
  --actuator-model xterra2026 --out "$O/speedprobe.json" > "$O/speedprobe.log" 2>&1
echo "$(date +%T) $TAG done"
