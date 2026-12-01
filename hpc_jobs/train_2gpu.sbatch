#!/usr/bin/env bash
# CG one-shot training on 2 A100s of one node (multi-GPU, torchrunx), 4,096 robots in total.
# Launch settings from the 2-GPU benchmark (job 601834: 4.88 s / iteration, 20,100 steps/s vs
# 17.4 s / 5,650 steps/s on 1 GPU with 2 CPUs): 2,048 robots per GPU, 8 CPU cores per GPU process.
#
# Submit from the workspace:
#   cd /scratch/data/interiit_ps1/ws_cg2
#   RUN_NAME=cg2gpu sbatch jobs/train_2gpu.sbatch                                   # fresh run
#   RUN_NAME=cg2gpu LOAD_RUN=<run folder> LOAD_CKPT=model_<N>.pt sbatch jobs/train_2gpu.sbatch   # resume
# Limits (dgx / fatqos): at most 2 GPUs and 160 CPUs per account at once.
#SBATCH -J cg_2gpu
#SBATCH -p dgx
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=3-00:00:00
#SBATCH -o logs/cg_2gpu_%j.log
WS=/scratch/data/interiit_ps1/ws_cg2
CONDA_ROOT=/iitjhome/interiit_ps1/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate dhav_cu124
export LD_LIBRARY_PATH=$CONDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
R=$WS/xterra_high_speed_challenge; cd $R
# pylib first: its numba-cuda + nvcc/NVVM match this env (the copy installed into dhav_cu124 itself
# fails with "nvJitLink ... may need newer version" and falls back to torch)
export PYTHONPATH=$R:$WS/pylib PYTHONUNBUFFERED=1 MUJOCO_GL=egl NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1 GIT_PYTHON_REFRESH=quiet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4      # per process; 2 processes x 4 threads within the 16 CPUs
export XT_FAST=1 XT_NUMBA=1
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot
RUN_NAME=${RUN_NAME:-cg2gpu}
TARGET=${TARGET:-20000}
ROOT=$R/logs/him_rsl_rl/mjlab/oneshot/highspeed
mkdir -p $ROOT/cg_band
export XTERRA_CG_BAND=$ROOT/cg_band/current.json XT_CAP_CEILING_FILE=$ROOT/cap_ceiling.txt
LOAD=(); ITERS=$TARGET
if [ -n "${LOAD_RUN:-}" ]; then
  CK=${LOAD_CKPT:-$(ls $ROOT/$LOAD_RUN | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1)}
  N=${CK//[^0-9]/}; ITERS=$(( TARGET - N ))
  LOAD=(--resume true --load_run $LOAD_RUN --checkpoint $CK)
  echo "[cg_2gpu] resuming $LOAD_RUN/$CK (+$ITERS iterations to $TARGET)"
fi
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
python -c "import numba; from numba import cuda; print('numba', numba.__version__, 'cuda', cuda.is_available())"
python -u scripts/mjlab/train.py --task $TASK --distributed --num_envs 2048 \
  --max_iterations $ITERS --experiment_name mjlab/oneshot --run_name $RUN_NAME --logger tensorboard --headless \
  ${LOAD[@]+"${LOAD[@]}"}
