# How the senior's runs reached about 5 s per iteration

Source: his 3 benchmark jobs on the IITJ HPC (scripts and logs copied to `senior_hpc/jobs/`), run
from `ws_cg2/xterra_high_speed_challenge`.

## 1. What he changed

**Code: one line.** In `scripts/mjlab/train.py`, the `--distributed` (multi-GPU) launcher copied only
`MUJOCO*` environment variables to its worker processes, so `XT_FAST` / `XT_NUMBA` / `XTERRA_*` were
silently ignored on multi-GPU runs. He added `"XTERRA*", "XT_*"`. (The `--procs_per_gpu` launcher
already had them.) The other difference in his copy (`predictor.py`) is a blank line.

**Environment:** he installed `numba 0.68.1`, `numba-cuda 0.30.4`, `llvmlite 0.50.0`, `cuda-core 1.3.1`
into the shared `dhav_cu124` env and upgraded `cuda-bindings` 13.4.4 -> 13.5.0.

**Launch settings (the actual speed-up):**

| Setting | Our 1-GPU job | His 2-GPU job |
|---|---|---|
| GPUs | 1 | **2** (`--gres=gpu:2`, `--distributed`) |
| CPUs | 2 (= 1 physical core + its hyperthread) | **16** (8 per GPU process) |
| robots | 4,096 on one GPU | **2,048 per GPU** = 4,096 in total |
| samples per PPO update | 98,304 | 98,304 (same) |
| `OMP_NUM_THREADS` | 1 | 4 |
| `PYTORCH_CUDA_ALLOC_CONF` | - | `expandable_segments:True` |
| memory | 32 GB | 128 GB (8 GB x 16) |

## 2. Results (his logs)

| Job | Setup | s / iteration | robot-steps / s |
|---|---|---|---|
| 601828 | 1 GPU, 2 CPUs, 4,096 robots | 17.4 | 5,650 |
| **601834** | **2 GPUs, 16 CPUs, 2,048 / GPU, `XT_FAST=1`** | **4.88** | **20,100** |
| 601853 | same + `XT_NUMBA=1` | 66 | 1,480 (broken, see 4) |

**3.6x faster for the same amount of data per update.**

## 3. Why it is so much faster

1. **CPU, not GPU, was the limit.** The nodes' EPYC 7742 runs at 2.25 GHz, and our training is one
   Python thread per GPU issuing many small GPU operations. With `--cpus-per-task=2`, Slurm gives
   one physical core shared with its hyperthread on a node with load 125-185. With 16 CPUs each
   process gets real cores to itself.
2. **Work is split in half per process.** Each GPU process steps 2,048 robots and runs its half of
   every minibatch; the two run in parallel, and only the gradients (a few MB) are averaged.
3. Together: collection 8.7 s -> 3.1 s, learning 8.7 s -> 1.8 s.

Same learning problem: the update still sees 98,304 samples. Each GPU computes gradients on its half
of each minibatch, and they are averaged (all-reduce), so this is equivalent to one large minibatch.
Our multi-GPU patches also average the P1 / P2 estimator gradients and statistics, and make GPU 0
decide the CG phase for both.

## 4. Why his Numba run was 13x slower (fixed)

Two independent problems:
1. **The kernels did not compile:** `nvJitLink ... may need newer version`. The numba-cuda installed
   into `dhav_cu124` uses a newer NVVM than that env's nvJitLink (CUDA 12.4), so all 3 kernels fell
   back to torch. **Fix:** put `ws_cg2/pylib` (our tested install: numba + numba-cuda + nvcc/NVVM for
   CUDA 12) first on `PYTHONPATH`. It passed 19/19 GPU tests in job 601581.
2. **~1,500 logging errors:** numba-cuda logs every driver call at DEBUG level with lazily formatted
   messages. torchrunx forwards *every* log record from the workers through a pickling socket handler,
   which cannot format those records; each one raised an error and printed a traceback. **Fix (code):**
   `_numba_gaps.quiet_numba_logging()` sets the `numba` / `numba.cuda` loggers to WARNING; all three
   Numba modules call it.

## 5. What is now in our code / jobs

| Change | Where |
|---|---|
| `--distributed` copies `XTERRA*`, `XT_*` (his fix) and also `OMP_*`, `MKL_*` to the workers (both launchers) | `scripts/mjlab/train.py` |
| numba / numba-cuda logging kept at WARNING | `mdp/_numba_gaps.py`, `mdp/_numba_geom.py`, `rl/_numba_layer_a.py` |
| production 2-GPU training job with his launch settings + Numba from `pylib` + resume | `hpc_jobs/train_2gpu.sbatch` |

## 6. Things to watch in a 2-GPU training run

* **Speed-stage curriculum:** each GPU process runs its own copy of the environment and decides its
  own speed stage from its own robots. The two should move together (same policy, similar
  statistics), but check both ranks print the same `[stage]` transitions. The CG phase is already
  forced to agree (GPU 0 decides).
* **Checkpoints and TensorBoard** come from GPU 0 only; the logged rewards are that GPU's 2,048 robots.
* **Account limit:** `dgx` allows 2 GPUs and 160 CPUs per account at once, so a 2-GPU run uses the whole
  GPU allowance (it blocks other jobs on the account).
* `XT_FAST` alone gave no gain in the 1-GPU tests (A100 and A4000); the 2-GPU job has it on, but the
  speed-up comes from the launch settings above.
