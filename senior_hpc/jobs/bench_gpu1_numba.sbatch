#!/usr/bin/env bash
#SBATCH --partition=dgx
#SBATCH --nodelist=gpu1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=bench_gpu1_numba5
#SBATCH --output=/iitjhome/interiit_ps1/.gemini/antigravity/brain/8379404e-1357-4cec-9a43-65190253413a/scratch/bench_gpu1_numba_%j.out
#SBATCH --error=/iitjhome/interiit_ps1/.gemini/antigravity/brain/8379404e-1357-4cec-9a43-65190253413a/scratch/bench_gpu1_numba_%j.out

set -euo pipefail
cd /scratch/data/interiit_ps1/ws_cg2/xterra_high_speed_challenge
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/scratch/data/interiit_ps1/ws_cg2/xterra_high_speed_challenge
export XT_FAST=1
export XT_NUMBA=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "HOST=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} XT_FAST=$XT_FAST XT_NUMBA=$XT_NUMBA"
nvidia-smi --query-gpu=index,name,memory.total,utilization.gpu --format=csv,noheader

/iitjhome/interiit_ps1/miniconda3/envs/dhav_cu124/bin/python -u scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot \
  --distributed \
  --num_envs 2048 \
  --max_iterations 5 \
  --experiment_name mjlab/bench_tmp \
  --run_name gpu1_fast_numba_2gpu_5it \
  --logger tensorboard \
  --headless
