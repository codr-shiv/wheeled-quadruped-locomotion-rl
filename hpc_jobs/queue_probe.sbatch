#!/bin/bash
# Queue probe: requests EXACTLY the training job's resources, prints what it got, and exits in ~1 min.
# Keep the #SBATCH lines identical to your training job (especially --time: the scheduler's backfill
# decision depends on it), otherwise the probe can start when the real job would not.
#SBATCH -J queue_probe
#SBATCH -p dgx_fat
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=16G
#SBATCH --time=12:00:00
#SBATCH -o logs/queue_probe_%j.log

echo "[probe] job $SLURM_JOB_ID started $(date) on $(hostname)"
echo "[probe] partition=$SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK gpus=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
sleep 30
echo "[probe] done $(date)"
