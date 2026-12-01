#!/usr/bin/env bash
# Gate one checkpoint for the reward search (docs/FINE_TUNING_RUNBOOK.md, section 5).
#   export (clamp from the checkpoint = 5.5, lat-acc 2.943, governor hold 0.6)
#   -> deploy_audit (serial, no scene_flat race) -> speed_probe -> headless Terrain.py
# usage: scripts/rs/rs_gate.sh CHECKPOINT OUT_DIR SEEDS [dc|xt]
#   dc = training DC-motor law (default), xt = the organisers' official leg curve (test-only model)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${PY:?set PY to the python of the dhav environment, e.g. export PY=\$HOME/miniconda3/envs/dhav/bin/python}"
CK="$1"; OUT="$2"; SEEDS="$3"; LAW="${4:-dc}"
WORKERS="${WORKERS:-12}"
SCEN=(cruise55 stopgo steer4 low2)
case "$LAW" in
  dc) AM=auto ;;
  xt) AM=xterra2026 ;;
  *) echo "[gate] LAW must be dc or xt, got $LAW"; exit 2 ;;
esac
[[ -f "$CK" ]] || { echo "[gate] no checkpoint $CK"; exit 2; }
[[ -f "$HOME/xterra_ultimate_test/scripts/Terrain.py" ]] || { echo "[gate] ~/xterra_ultimate_test/scripts/Terrain.py missing"; exit 2; }
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
OUT_ABS="$(cd "$OUT" && pwd)"
t0=$(date +%s)

if [[ ! -f "$OUT/export/final.pt" ]]; then
  echo "[gate] export $CK"
  "$PY" scripts/export_deploy.py "$CK" --out "$OUT/export" --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5 \
    > "$OUT/export.log" 2>&1
fi
grep "forward clamp" "$OUT/export.log"
if ! grep -q "forward clamp 5.5 m/s (checkpoint curriculum cap: 5.5)" "$OUT/export.log"; then
  echo "[gate] STOP: the export clamp is not 5.5 m/s from the checkpoint's own curriculum state"
  exit 3
fi

echo "[gate] audit, law=$LAW"
"$PY" scripts/deploy_audit.py --policy "$OUT/export/final.pt" --workers 1 --out "$OUT/audit_$LAW" \
  --actuator-model "$AM" > "$OUT/audit_$LAW.log" 2>&1
tail -n 1 "$OUT/audit_$LAW.log"

echo "[gate] speed probe, law=$LAW"
"$PY" handover/tools/speed_probe.py "$OUT/export/final_nogov.pt" --cmds 4 5 5.5 --payloads 0 10 \
  --workers 6 --out "$OUT/speedprobe_$LAW.json" --actuator-model "$AM" > "$OUT/speedprobe_$LAW.log" 2>&1

echo "[gate] headless Terrain.py, law=$LAW, ${SEEDS} seeds x ${#SCEN[@]} schedules, $WORKERS workers"
XT_ACT_LAW="$AM" "$PY" handover/tools/terrain_headless.py --models "$OUT/export/final.pt" --scen "${SCEN[@]}" \
  --seeds "$SEEDS" --seed0 200 --workers "$WORKERS" --out "$OUT/terrain_$LAW.json" --save-logs "$OUT/logs_$LAW" \
  > "$OUT/terrain_$LAW.log" 2>&1
grep -A2 "^== " "$OUT/terrain_$LAW.log" || true

echo "[gate] done in $(( ($(date +%s) - t0) / 60 )) min"
echo "TERRAIN: cd ~/xterra_ultimate_test && $PY scripts/Terrain.py --model $OUT_ABS/export/final.pt --gamma 1.0"
