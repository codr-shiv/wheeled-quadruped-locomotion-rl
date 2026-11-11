#!/usr/bin/env bash
# One-time environment setup on the HPC node (needs internet once).
#   bash scripts/hpc/setup_env.sh                 # creates .venv-dhav in the repo
#   CUDA_TAG=cu126 bash scripts/hpc/setup_env.sh  # match the cluster's CUDA driver
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
VENV="${VENV:-$REPO/.venv-dhav}"
CUDA_TAG="${CUDA_TAG:-cu128}"            # cu126 / cu128 / cu130: pick <= driver's CUDA
PYBIN="${PYBIN:-$(command -v python3.12 || command -v python3)}"
"$PYBIN" -c 'import sys; assert sys.version_info[:2] >= (3, 11), sys.version' \
  || { echo "need Python >= 3.11 (try: module load python/3.12, or conda create -n dhav python=3.12)"; exit 2; }
"$PYBIN" -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip wheel
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
grep -v '^torch==' requirements.txt > /tmp/req_no_torch.$$ && pip install -r /tmp/req_no_torch.$$ && rm -f /tmp/req_no_torch.$$
pip install -e . pytest
python - <<'PY'
import torch, mjlab, mujoco, warp, xterra_loco.mjlab.tasks  # noqa: F401
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY
python -m pytest -q tests/test_mujica.py
echo "env ready: source $VENV/bin/activate"
