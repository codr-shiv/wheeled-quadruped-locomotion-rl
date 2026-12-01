#!/usr/bin/env bash
# Run the MUJICA branch's latest checkpoint locally in MuJoCo (CPU, viewer).
#
#   bash run_mujica_local.sh                 # stroke4 model_499, flat, vx 5.0
#   VX=7.0 bash run_mujica_local.sh
#   SCENE=stairs VX=1.0 bash run_mujica_local.sh
#   CKPT=models/<run>/model_N.pt bash run_mujica_local.sh
#
# The export goes to ../mujica_local/<run>/, never to submission/, so the
# repo's committed submission stays untouched.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/xterra_high_speed_challenge" && pwd)"
CKPT="${CKPT:-models/mujica_stroke4/model_499.pt}"
VX="${VX:-5.0}"
WZ="${WZ:-0.0}"
SCENE="${SCENE:-flat}"           # flat | uneven | stairs | stairs:0.10 | drop ...
DURATION="${DURATION:-20}"

cd "$REPO"
PY="${PY:-$(dirname "$(dirname "$REPO")")/archive/experimental/venv/bin/python}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
RUN="$(basename "$(dirname "$CKPT")")"
OUT_DIR="$(dirname "$REPO")/mujica_local/$RUN"
POLICY="$OUT_DIR/final.pt"

# 1. TorchScript export of the MUJICA actor (GRU estimator + MLP, skill 0).
if [[ ! -f "$POLICY" || "$CKPT" -nt "$POLICY" ]]; then
    "$PY" scripts/export_final.py "$CKPT" --out "$POLICY"
    "$PY" scripts/export_final.py --check "$POLICY"
fi

# 2. Scene XML (generated into the gitignored xmls/scene_* path).
SCENE_XML="$("$PY" -c "import sys; sys.path.insert(0, 'scripts'); \
from _scene_builder import resolve_scene; print(resolve_scene('$SCENE'))")"

# 3. Roll out with the interactive viewer.
"$PY" scripts/sim2sim_mujoco_dhav1w.py \
    --model "$SCENE_XML" \
    --policy "$POLICY" \
    --deploy-cfg "$OUT_DIR/deploy.yaml" \
    --cmd-vel "$VX" 0.0 "$WZ" \
    --duration "$DURATION" \
    --analyze --analyze-dir "$OUT_DIR/analysis_${SCENE//:/_}_vx${VX}" \
    --viewer
# --analyze is required: without it this branch's sim2sim never builds the
# contact probes and _rollout() raises a TypeError.
