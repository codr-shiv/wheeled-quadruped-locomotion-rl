#!/usr/bin/env bash
# Train DHAV-Hy with MUJICA (GRU estimator + P3O constraints + skill indicator).
#
# Stage S1 - low-level multi-skill policy (locomotion + fall recovery):
#   scripts/train_mujica_dhav1w.sh
#   FOREGROUND=1 NUM_ENVS=1024 MAX_ITER=30000 scripts/train_mujica_dhav1w.sh
#   scripts/train_mujica_dhav1w.sh --warm_start logs/.../model_N.pt   # staged
#
# Stage S2 - skill selector over the frozen S1 policy (optional):
#   STAGE=selector LOWLEVEL=logs/.../mujica/<run>/model_N.pt scripts/train_mujica_dhav1w.sh
#
# Export (fixed locomotion skill, or with the learned selector):
#   python scripts/export_final.py logs/.../model_N.pt            [--selector]
#   python scripts/export_final.py --check submission/final.pt
#   scripts/eval_hs_dhav1w.sh submission/final.pt
#
# Everything else (PY, DEVICE, RUN_NAME, FOREGROUND, extra args) is
# scripts/train_hs_dhav1w.sh, which this wraps.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="${STAGE:-s1}"
if [[ "$STAGE" == "selector" ]]; then
  [[ -n "${LOWLEVEL:-}" && -f "$LOWLEVEL" ]] || { echo "set LOWLEVEL=<S1 model_N.pt>" >&2; exit 2; }
  export XTERRA_MUJICA_LOWLEVEL="$(cd "$(dirname "$LOWLEVEL")" && pwd)/$(basename "$LOWLEVEL")"
  export TASK="${TASK:-xTerra-Mjlab-Velocity-Mujica-Selector-Dhav1w}"
  export MAX_ITER="${MAX_ITER:-10000}"
  export EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/mujica_selector}"
  export RUN_NAME="${RUN_NAME:-mujica_s2_$(date +%Y%m%d_%H%M%S)}"
else
  export TASK="${TASK:-xTerra-Mjlab-Velocity-Mujica-Dhav1w}"
  export MAX_ITER="${MAX_ITER:-30000}"
  export EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/mujica}"
  export RUN_NAME="${RUN_NAME:-mujica_s1_$(date +%Y%m%d_%H%M%S)}"
fi
# Self-collision contacts + 3 extra sensors cost memory: 1024 fits a 6 GB GPU.
export NUM_ENVS="${NUM_ENVS:-1024}"
exec "$REPO/scripts/train_hs_dhav1w.sh" "$@"
