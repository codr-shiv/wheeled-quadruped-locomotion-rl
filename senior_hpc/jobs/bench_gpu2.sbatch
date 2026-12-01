#!/usr/bin/env bash
#SBATCH --partition=dgx
#SBATCH --nodelist=gpu2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=bench_gpu2_20it
#SBATCH --output=/iitjhome/interiit_ps1/.gemini/antigravity/brain/8379404e-1357-4cec-9a43-65190253413a/scratch/bench_gpu2_%j.out
#SBATCH --error=/iitjhome/interiit_ps1/.gemini/antigravity/brain/8379404e-1357-4cec-9a43-65190253413a/scratch/bench_gpu2_%j.out

set -euo pipefail
cd /scratch/data/interiit_ps1/ws_cg2/xterra_high_speed_challenge
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/scratch/data/interiit_ps1/ws_cg2/xterra_high_speed_challenge
export OMP_NUM_THREADS=2

echo "HOST=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,utilization.gpu --format=csv,noheader

/iitjhome/interiit_ps1/miniconda3/envs/dhav_cu124/bin/python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot \
  --num_envs 4096 \
  --device cuda:0 \
  --max_iterations 20 \
  --experiment_name mjlab/bench_tmp \
  --run_name gpu2_20it \
  --logger tensorboard \
  --headless
