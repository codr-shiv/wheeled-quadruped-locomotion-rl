#!/usr/bin/env bash
# XT_FAST / XT_NUMBA check-and-time on a workstation. Everything lives in ~/xt_bench
# (repo, env, logs); ~/.bashrc, the system Python and existing conda envs are not modified.
# Run inside tmux:  tmux new -d -s xtfast 'bash ~/xt_bench/xt_fast_bench.sh'; tail -f ~/xt_bench/fast_bench.txt
# Remove afterwards: rm -rf ~/xt_bench
B=~/xt_bench
R=$B/xterra_high_speed_challenge
OUT=$B/fast_bench.txt
exec > >(tee -a $OUT) 2>&1
echo "######## $(date) on $(hostname)"
unset PYTHONPATH PYTHONHOME  # keep ROS / other site packages out of our env
[ -d $R ] || { echo "repo missing: rsync it to $R first"; exit 1; }

# ---- 0. GPU must be idle (other people's training would skew the timing and we'd be in their way)
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU util ${UTIL}% used ${USED} MiB"
[ "$UTIL" -lt 20 ] || { echo "GPU busy (${UTIL}%) - not running"; exit 1; }

# ---- 1. environment: a private conda prefix env in ~/xt_bench/env (created once)
CONDA=""
for c in ~/miniconda3/bin/conda ~/anaconda3/bin/conda $B/miniconda3/bin/conda; do [ -x $c ] && CONDA=$c && break; done
if [ -z "$CONDA" ]; then
  echo "== installing a private miniconda into $B/miniconda3"
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o $B/miniconda.sh || exit 1
  bash $B/miniconda.sh -b -p $B/miniconda3 || exit 1
  CONDA=$B/miniconda3/bin/conda
fi
PY=$B/env/bin/python
if [ ! -x $PY ]; then
  echo "== creating $B/env (python 3.12) with $CONDA"
  $CONDA create -y -p $B/env -c conda-forge --override-channels python=3.12 || exit 1
fi
if ! $PY -c "import torch, mjlab, numba; from numba import cuda; assert cuda.is_available()" 2>/dev/null; then
  echo "== installing packages into $B/env"
  $PY -m pip install -q --upgrade pip
  # torch build matching the driver: CUDA 13 (driver >= 580) from PyPI, else the cu128 / cu126 wheels
  DRV=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | grep -o "[0-9.]*$")
  case $DRV in
    1[3-9]*) TIDX="";                                          NCU=cu13 ;;
    12.[89]*) TIDX="--index-url https://download.pytorch.org/whl/cu128"; NCU=cu12 ;;
    *)        TIDX="--index-url https://download.pytorch.org/whl/cu126"; NCU=cu12 ;;
  esac
  echo "driver CUDA $DRV -> torch ${TIDX:-from PyPI (cu130)}, numba-cuda[$NCU]"
  $PY -c "import torch" 2>/dev/null || $PY -m pip install -q torch==2.13.0 $TIDX \
    || $PY -m pip install -q torch $TIDX || exit 1   # fall back to the newest torch on that index
  $PY -c "import mjlab" 2>/dev/null || (cd $R && grep -v "^torch" requirements.txt > $B/req_no_torch.txt \
    && $PY -m pip install -q -e . && $PY -m pip install -q -r $B/req_no_torch.txt) || exit 1   # keep the torch picked above
  $PY -m pip install -q numba "numba-cuda[$NCU]" || exit 1   # the extra brings libnvvm (torch's wheels lack it)
fi
export GIT_PYTHON_REFRESH=quiet NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1 MUJOCO_GL=egl PYTHONUNBUFFERED=1
$PY -c "import torch, numba; from numba import cuda; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), '| numba', numba.__version__, 'numba-cuda', cuda.is_available())" || exit 1

# ---- 2. correctness on this GPU (stop before timing on any failure)
cd $R
export PYTHONPATH=$R OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== tests"
$PY -m unittest tests.test_fast tests.test_numba_gaps -v > $B/fast_tests.log 2>&1
TS=$?
grep -E " \.\.\. |^Ran|^OK|^FAILED" $B/fast_tests.log
[ $TS -eq 0 ] || { echo "TESTS FAILED - not timing (see $B/fast_tests.log)"; exit 1; }

# ---- 3. timing: 20 iterations each, thread cap 1 (4096 robots; 2048 if 4096 does not fit in VRAM)
summ() {
  $PY - "$1" "$2" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
g = lambda k: [float(x) for x in re.findall(k + r":\s*([\d.]+)s", t)]
it = g("Iteration time")
cl = re.findall(r"Collection / learning time\D*([\d.]+)s / ([\d.]+)s", t)
co, le = [float(a) for a, _ in cl], [float(b) for _, b in cl]
m = lambda v: sum(v[5:]) / max(len(v[5:]), 1)  # skip 5 warm-up iterations
print(f"{sys.argv[2]:>22}: {len(it):2d} its | iteration {m(it):.2f} s | collection {m(co):.2f} s | learning {m(le):.2f} s")
PY
}
run() {  # $1 XT_NUMBA  $2 XT_FAST  $3 phase or -  $4 num_envs
  local TAG=nb$1_fast$2; [ "$3" = - ] || TAG=${TAG}_$3
  local L=$B/fast_run_${TAG}_$4.log
  if [ "$3" = - ]; then unset XTERRA_CG_PHASE; else export XTERRA_CG_PHASE=$3; fi
  XT_NUMBA=$1 XT_FAST=$2 $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot \
    --num_envs $4 --device cuda:0 --max_iterations 20 --experiment_name mjlab/oneshot --run_name fast_$TAG \
    --logger tensorboard --headless > $L 2>&1
  summ $L "$TAG ($4)"
  grep -E "^\[fast\]|^\[numba\]|Traceback|out of memory" $L | sort | uniq -c | head -6
  LAST=$L
}
N=4096
echo "== timing ($N robots)"
run 0 0 - $N
if grep -q "out of memory" $LAST; then N=2048; echo "== 4096 does not fit in VRAM: timing with $N"; run 0 0 - $N; fi
run 1 0 - $N
run 0 1 - $N
run 1 1 - $N
run 0 0 finetune $N
run 1 1 finetune $N
echo "=== DONE $(date) ==="
