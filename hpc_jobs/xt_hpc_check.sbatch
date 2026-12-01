#!/usr/bin/env bash
# Pre-launch check for xterra_hpc on the IITJ HPC (compute never on the login node).
# Submit from the repo folder:  cd /scratch/data/interiit_ps1/ws_xthpc/xterra_high_speed_challenge && sbatch ../jobs/xt_hpc_check.sbatch
# Expect: an A100 line, package versions, "116 passed", then the pipeline plan.
#SBATCH -J xt_check
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH -o ../logs/xt_check_%j.log
export LD_LIBRARY_PATH="/iitjhome/interiit_ps1/miniconda3/lib:${LD_LIBRARY_PATH:-}"
source /iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh
conda activate dhav_cu124
export PYTHONPATH="$SLURM_SUBMIT_DIR" PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=1 NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1
export XT_ULTIMATE_TEST="$(realpath "$SLURM_SUBMIT_DIR/../xterra_ultimate_test")"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import torch, mujoco, mjlab, warp, rsl_rl, xterra_loco; print('torch', torch.__version__, torch.cuda.is_available(), '| mujoco', mujoco.__version__, '| warp', warp.__version__, '| xterra_loco from', xterra_loco.__file__)"
echo "== tests"; python -m pytest -q tests/ 2>&1 | tail -15
echo "== plan"; python train/run_pipeline.py plan 2>&1 | tail -40
echo "== done $(date)"
