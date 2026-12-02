#!/usr/bin/env bash
# Run any DHAV policy (.pt) on our gym-quadruped test terrains.
#   ./run_policy.sh <policy.pt> [scene ... | all] [-- extra dhav1w_policy.py flags]
#   ./run_policy.sh ~/final.pt all -- --vx 4 --duration 20 --gamma 0.5
#   ./run_policy.sh model_2999.pt flat myo_dense dash100 -- --deploy path/to/deploy.yaml --render
# Results print as a table and are written to results/<policy name>_<time>.json.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n '2,6p' "$0"; exit 1; }
POLICY=$(realpath "$1"); shift
SCENES=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do SCENES+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ ${#SCENES[@]} -gt 0 ] || SCENES=(all)
PY="${PY:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p results
OUT="results/$(basename "${POLICY%.*}")_$(date +%Y%m%d_%H%M%S).json"
"$PY" examples/dhav1w_policy.py --policy "$POLICY" --scenes "${SCENES[@]}" --json "$OUT" "$@"
