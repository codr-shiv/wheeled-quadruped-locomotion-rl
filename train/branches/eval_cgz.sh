#!/bin/bash
# Evaluate one vertical-CG screen checkpoint (stage S4Z weight screen, user 2026-11-30): export (cap 4.19, lat-acc 2.943),
# COM-height probe in the S4Z env (GPU, 1024 envs), 72-run broad screen (seeds 200-223, 4 workers), flat speed probe.
# usage: train/branches/eval_cgz.sh <ckpt.pt> <tag> [workers 4] [seeds 24]
set -e
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python
CK=$1; TAG=$2; W=${3:-4}; SEEDS=${4:-24}
O=$R/logs/branches/cgz/eval/$TAG; mkdir -p "$O"
CAP=$("$PY" -c "import json;print(json.load(open('$R/logs/pipeline/state.json'))['stages']['S1']['cap'])")
echo "$(date +%T) $TAG: export $CK"
"$PY" scripts/export_deploy.py "$CK" --out "$O/export" --lat-acc 2.943 --vx-max "$CAP" > "$O/export.log" 2>&1
echo "$(date +%T) $TAG: COM-height probe"
OMP_NUM_THREADS=4 XT_E2E_CONFIG=$R/configs/pipeline.yaml XT_E2E_CAP=$CAP XT_E2E_CARRIED=$R/logs/pipeline/S4/carried_ranges.json \
  "$PY" train/eval/com_height_probe.py --ckpt "$CK" --out "$O/com_probe.json" --num-envs 1024 --steps 1500 > "$O/com_probe.log" 2>&1
echo "$(date +%T) $TAG: broad screen $((SEEDS * 3)) runs"
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 "$PY" train/eval/terrain_broad.py --models "$O/export/final.pt" \
  --scen cruise55 stopgo steer4 --seeds "$SEEDS" --seed0 200 --workers "$W" --out "$O/terrain$((SEEDS * 3)).json" > "$O/terrain.log" 2>&1
echo "$(date +%T) $TAG: speed probe"
OMP_NUM_THREADS=1 "$PY" train/eval/speed_probe.py "$O/export/final_unclamped.pt" --cmds 4.19 5.0 --payloads 0 10 --workers 2 \
  --actuator-model xterra2026 --out "$O/speedprobe.json" > "$O/speedprobe.log" 2>&1
echo "$(date +%T) $TAG done"
