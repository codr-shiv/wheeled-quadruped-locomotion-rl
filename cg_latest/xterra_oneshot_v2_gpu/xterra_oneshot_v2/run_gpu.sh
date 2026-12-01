#!/usr/bin/env bash
# Resume the one-shot v2 run on a GPU server, CPU helpers off (no MuJoCo goal checks, no TensorBoard server).
#   bash run_gpu.sh                 # resume to iteration 20,000 on cuda:0
#   NUM_ENVS=8192 bash run_gpu.sh   # bigger GPU: more robots (keep 4096 to match the run exactly)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PY="${PY:-$(command -v python)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
GOAL=0 TB=0 LOAD_RUN=2026-11-25_01-59-40_oneshot_v2 LOAD_CKPT=model_2500.pt RUN_NAME=oneshot_v2 \
  NUM_ENVS="${NUM_ENVS:-4096}" DEVICE="${DEVICE:-cuda:0}" TARGET="${TARGET:-20000}" \
  bash scripts/train_oneshot.sh
echo "follow it with:  tail -f \$(ls -t logs/him_rsl_rl/mjlab/oneshot/highspeed/train_*.log | head -1)"
