#!/usr/bin/env bash
# H6 (constrained_test 221259d) Stage 2 "Deploy-HwDR" continued from the shipped model, one seed per job.
# Same settings as run s2_v1 (warm start + KL anchor beta 0.1, ADR defaults, corner lane 0.3), only the seed differs.
# Submit from the workspace, one job per seed:
#   cd /scratch/data/interiit_ps1/ws_h6 && sbatch --export=ALL,SEED=1 jobs/train_h6_seed.sbatch
#                                           sbatch --export=ALL,SEED=2 jobs/train_h6_seed.sbatch
#SBATCH -J h6_seed
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH -o logs/h6_seed_%j.log
SEED=${SEED:?set SEED, e.g. sbatch --export=ALL,SEED=1 ...}
WS=/scratch/data/interiit_ps1/ws_h6
CONDA_ROOT=/iitjhome/interiit_ps1/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate dhav_cu124
export LD_LIBRARY_PATH=$CONDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
R=$WS/xterra_high_speed_challenge
export PYTHONPATH=$R PYTHONUNBUFFERED=1 MUJOCO_GL=egl NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1 GIT_PYTHON_REFRESH=quiet
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# H6 Stage 2 settings (RUN_REPORT "Stage 2"): anchor to the warm-start policy, everything else at its defaults.
CKPT=$R/submission/final_weights.pt
export XT_ANCHOR_BETA=0.1 XT_ANCHOR_CKPT=$CKPT

echo "[h6] job $SLURM_JOB_ID seed $SEED on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import torch, mujoco, mujoco_warp, mjlab; print('torch', torch.__version__, '| mujoco', mujoco.__version__, '| mujoco_warp', getattr(mujoco_warp,'__version__','?'), '| mjlab', getattr(mjlab,'__version__','?'), '| cuda', torch.cuda.is_available())" \
  || { echo "[h6] ENV CHECK FAILED"; exit 1; }
[ -f "$CKPT" ] || { echo "[h6] missing $CKPT"; exit 1; }

cd $R && python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwDR \
  --num_envs 4096 --device cuda:0 --seed $SEED --max_iterations 6000 \
  --warm_start $CKPT --experiment_name mjlab/dhav1w/deploy --run_name h6_s2_seed$SEED \
  --logger tensorboard --headless
echo "[h6] exit $? $(date)"
