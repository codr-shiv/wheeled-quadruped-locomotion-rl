#!/usr/bin/env bash
# XT_FAST + XT_NUMBA check-and-time job (cg_implementation, ws_cg2). Submit from the workspace:
#   cd /scratch/data/interiit_ps1/ws_cg2 && sbatch jobs/fast_test.sbatch
# 1) all tests on the GPU (stops before timing if any fails)
# 2) 20 training iterations each for 4 settings: base, numba, fast, numba+fast (4096 robots, thread cap 1)
# 3) base vs numba+fast again with the CG phase forced to finetune (PPO update on, as in a long run)
#SBATCH -J fast_test
#SBATCH -p dgx_fat
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=16G
#SBATCH --time=01:30:00
#SBATCH -o logs/fast_test_%j.log
WS=/scratch/data/interiit_ps1/ws_cg2
CONDA_ROOT=/iitjhome/interiit_ps1/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate dhav_cu124
export LD_LIBRARY_PATH=$CONDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
R=$WS/xterra_high_speed_challenge; LIB=$WS/pylib
export PYTHONPATH=$R:$LIB PYTHONUNBUFFERED=1 MUJOCO_GL=egl NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1 GIT_PYTHON_REFRESH=quiet
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $WS/logs
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
python -c "import torch, numba; print('torch', torch.__version__, 'numba', numba.__version__)"

echo "== 1. correctness on this GPU"
cd $R && python -m unittest tests.test_fast tests.test_numba_gaps -v 2>&1 | grep -vi "futurewarning\|warnings.warn"
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "TESTS FAILED - not timing"; exit 1; }

echo "== 2. timing: 20 iterations each"
for CFG in "0 0 -" "1 0 -" "0 1 -" "1 1 -" "0 0 finetune" "1 1 finetune"; do
  set -- $CFG; NB=$1; FA=$2; PH=$3; TAG=nb${NB}_fast${FA}; [ "$PH" = - ] || TAG=${TAG}_$PH
  L=$WS/logs/fast_run_${TAG}_$SLURM_JOB_ID.log
  if [ "$PH" = - ]; then unset XTERRA_CG_PHASE; else export XTERRA_CG_PHASE=$PH; fi
  XT_NUMBA=$NB XT_FAST=$FA python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot \
    --num_envs 4096 --device cuda:0 --max_iterations 20 --experiment_name mjlab/oneshot --run_name fast_$TAG \
    --logger tensorboard --headless > $L 2>&1
  python - "$L" "$TAG" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
it = [float(x) for x in re.findall(r"Iteration time\D*([\d.]+)s", t)]
cl = re.findall(r"Collection / learning time\D*([\d.]+)s / ([\d.]+)s", t)
co, le = [float(a) for a, _ in cl], [float(b) for _, b in cl]
m = lambda v: sum(v[5:]) / max(len(v[5:]), 1)  # skip 5 warm-up iterations (compile, caches)
print(f"{sys.argv[2]:>14}: {len(it)} its | iteration {m(it):.2f} s | collection {m(co):.2f} s | learning {m(le):.2f} s")
PY
  grep -E "^\[fast\]|^\[numba\]|Traceback|Error" $L | sort | uniq -c | head -8
done
echo "=== DONE ==="
