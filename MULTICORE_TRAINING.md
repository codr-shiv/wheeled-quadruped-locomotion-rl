# Multi-core training: several processes sharing one GPU

How we make one-GPU training of the CG policy (`cg_implementation`) use more than one CPU core,
why it works, what we changed, what we measured, and how to run it.

---

## 1. The problem: one CPU core at 100 %, the rest idle

Every training iteration has two phases:

| Phase | What happens | Where the time goes |
|---|---|---|
| **Collection** | 4,096 simulated robots take 24 steps; at every step the CG actor runs (Layer A physics, P2 CNN over 50 frames, Layer C, LSTM, MLP head) | hundreds of small GPU operations per step |
| **Learning** | PPO update, then the P1 and P2 estimators are trained (several epochs × minibatches), with the physics layer recomputed over the stored batch | more hundreds of small GPU operations |

Each of those operations is **launched by one Python thread on one CPU core**, one after another. The GPU
finishes each in microseconds and then waits for the next. So:

* one core sits at 100 % (it is the bottleneck), and the other cores do nothing;
* a bigger GPU barely helps, because the GPU is mostly waiting;
* more CPU cores also do not help a single process: one thread can only use one core.

This is why an A100 node (slow 2.25 GHz server cores) was slower than a desktop, and why a fast
single core (i9-14900K at 6 GHz) is so effective.

```
one process:
CPU core 0:  [prep op1]        [prep op2]        [prep op3]
GPU:                 [op1]             [op2]             [op3]
                          ^ idle ^          ^ idle ^
```

---

## 2. The idea: N processes, one per core, sharing the same GPU

Split the robots across N training processes. Each process runs on **its own CPU core**, simulates its
share of the robots on the **same GPU**, and they **average what they learn after every update**, so
together they are still **one policy**.

```
process A (core 0): 2,048 robots ──┐
                                   ├──► same GPU (fills the idle gaps of the other process)
process B (core 1): 2,048 robots ──┘
         └──── gradients averaged after every update → one shared policy ────┘
```

While process A's core prepares its next instruction, the GPU runs process B's, and vice versa. Each
process also has only half the robots, so its own chain of operations is shorter.

* **The total batch stays the same** (for example 2 × 2,048 = 4,096 robots × 24 steps), so PPO and the
  curriculum see the same amount of data per update as a single-process run.
* **Each process gets its own random seed** (`seed + rank`, from `mjlab.scripts.train.run_train`), so
  the processes simulate different robots, not copies.
* It is the same mechanism as multi-GPU data-parallel training, except all processes share one GPU.

---

## 3. What we changed in the code

Branch `cg_implementation`, local clone `cg_latest/xterra_high_speed_challenge` (not committed).

### 3.1 `scripts/mjlab/train.py`: the `--procs_per_gpu N` option
* New CLI flag `--procs_per_gpu N` (also `XT_PROCS_PER_GPU`); `--num_envs` becomes **per process**.
* `_launch` starts N workers with `torchrunx` (`workers_per_host=N`) on the one visible GPU.
* `_run_train_shared_gpu` (each worker):
  * sets `LOCAL_RANK=0`, so mjlab and rsl_rl put **every process on `cuda:0`**
    (they normally assume one process per GPU and use `cuda:<rank>`);
  * forces the process group to **`gloo`**: NCCL refuses two processes on the same GPU. Only a few MB
    of gradients and statistics are averaged per update, so `gloo` is fast enough.
* `--procs_per_gpu` and `--distributed` are mutually exclusive. With `--procs_per_gpu 1` (the default)
  nothing changes.

### 3.2 Keeping the processes one policy (also needed for multi-GPU)
rsl_rl's `PPO.update` already averages the actor and critic gradients across processes. The CG method
trains more than that, so these were added:

| File | Change | Why |
|---|---|---|
| `xterra_loco/mjlab/rl/predictor.py` | `_dist_mean_grads`, `_dist_mean_buffers`; P1 gradients averaged before each step, its running statistics averaged after each update | P1 has its own optimizer: otherwise each process would train a different predictor |
| `xterra_loco/mjlab/rl/cg_model.py` | P2 gradients and running statistics averaged; `_dist_sync_state`: process 0 decides the CG phase and P2 blend (`alpha`), every process adopts it | without it the processes could sit in different phases; one would skip `PPO.update` while another waits for its gradient exchange, and training would **hang** |
| `xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py` | only process 0 writes the shared CG band file (`$XTERRA_CG_BAND`) | avoids several processes writing the same file; the others read it, as before |

Tested: the averaging and phase broadcast were checked with 2 real processes (gloo, CPU): gradients
1 and 2 became 1.5 on both, statistics 0 and 10 became 5, and the second process adopted process 0's
phase. A full 2-GPU run and a 2-process-on-1-GPU run then trained without errors on the IITJ HPC.

---

## 4. What we measured

All runs: CG task (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot`), default physics (0.005 s × 4),
4,096 robots per iteration in total.

| Machine | Setup | Collection / learning | **Time per iteration** |
|---|---|---|---|
| IITJ A100 + EPYC 7742 | 1 process, no thread cap, 16 CPUs | 8.7 / 8.6 s | 17.3 s |
| IITJ A100 | **2 processes × 2,048**, thread cap 1, **2 CPU threads (one physical core)** | 7.7 / 3.6 s | 11.4 s |
| IITJ A100 | 1 process, **thread cap 1** (`OMP_NUM_THREADS=1`), 2 CPUs | 4.2 / 3.0 s | **7.0 s** |
| team8914: RTX 4090 + i9-14900K | 1 process, thread cap 1 | 1.6 / 2.4 s | **4.1 s** |

What this shows:

* **The biggest single fix was `OMP_NUM_THREADS=1`**: without a cap, each process starts many CPU
  threads that fight over the cores and slow the one thread that feeds the GPU.
* **Two processes beat the uncapped single process, but not the capped one, on the HPC.** That test had
  only two hyperthreads of one physical core, so the two processes were competing for the same core.
  The idea needs **one real core per process**, which the HPC's crowded GPU nodes rarely had free.
* **team8914 has 8 fast performance cores**, so it is the right machine to test the multi-process
  approach properly.

---

## 5. Expected gain on team8914 (estimates, to be measured)

i9-14900K: 8 performance cores (2 threads each) + 16 efficiency cores = 32 threads.
RTX 4090: 24 GB, of which 4,096 robots used 15.5 GB in one process.

| Setup (4,096 robots in total) | Time per iteration |
|---|---|
| 1 × 4,096 (measured) | 4.1 s |
| 2 × 2,048 | about 2.5–3.2 s (estimate) |
| 4 × 1,024 | about 2–3 s (estimate), if the GPU keeps up |

Limits that stop the gain:
* **The GPU saturates.** Once it is busy all the time, more processes only take turns on it.
* **GPU memory.** Each process has its own CUDA context and simulation buffers. 2 × 2,048 should fit
  in 24 GB; 4 × 1,024 probably fits; measure the peak.
* **Efficiency cores are slow.** Pin the processes to performance cores (below).
* **The `gloo` exchange** costs a little per update; it grows with the number of processes.

---

## 6. How to run it on team8914

### 6.1 Which CPUs are the fast cores
```bash
lscpu -e=CPU,CORE,MAXMHZ | head -40
```
Performance-core threads show the highest `MAXMHZ` (about 6000) and come in pairs on the same `CORE`;
on most i9-14900K systems these are CPUs 0-15. Use one thread per core, for example `0,2,4,6,8,10,12,14`.

### 6.2 Benchmark: 1, 2 and 4 processes (30 iterations each, about 10 minutes)
In tmux, from `~/xt_bench/xterra_high_speed_challenge`:
```bash
PY=~/xt_bench/env/bin/python; X=~/xt_bench
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD MUJOCO_GL=egl NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1
for cfg in "1 4096" "2 2048" "4 1024"; do
  set -- $cfg; N=$1; E=$2
  echo "=== $N process(es) x $E robots ==="
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $X/mem_p$N.txt & MON=$!
  taskset -c 0,2,4,6,8,10,12,14 $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot \
    --num_envs $E --device cuda:0 --procs_per_gpu $N --max_iterations 30 \
    --experiment_name mjlab/oneshot --run_name procs_${N}x$E --logger tensorboard --headless > $X/procs_$N.log 2>&1
  kill $MON
  grep -h "processes sharing" $X/procs_$N.log
  D=$(ls -d logs/him_rsl_rl/mjlab/oneshot/highspeed/*procs_${N}x$E*/torchrunx/*/ 2>/dev/null | tail -1)
  grep -h "Collection / learning\|Iteration time" $X/procs_$N.log ${D:+"$D"*.log} 2>/dev/null | tail -2
  grep -h "Traceback\|out of memory" $X/procs_$N.log ${D:+"$D"*.log} 2>/dev/null | head -3
  echo "peak GPU memory: $(sort -n $X/mem_p$N.txt | tail -1) MiB"
done
```
With more than one process the progress lines are in the worker logs (`<run>/torchrunx/<date>/localhost[0].log`);
the loop prints them. Use the setup with the lowest `Iteration time` that does not run out of memory.

### 6.3 Real training with N processes
```bash
taskset -c 0,2,4,6,8,10,12,14 ~/xt_bench/env/bin/python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot --num_envs 2048 --device cuda:0 --procs_per_gpu 2 \
  --max_iterations 20000 --experiment_name mjlab/oneshot --run_name cg_procs2 --logger tensorboard --headless
```
(with `OMP_NUM_THREADS=1` and the other exports above, inside tmux).
Resuming works as usual (`--resume true --load_run <folder> --checkpoint model_N.pt`); checkpoints are
saved by process 0 every 100 iterations.

---

## 7. Caveats

* **Same batch, but per-process curricula.** Each process's speed curriculum decides its caps from its
  own robots, so processes can sit at slightly different caps for a while. The policy, the CG estimators,
  the CG phase and the band file are shared.
* **Changing N mid-run changes the per-process robot count.** Keep N and `--num_envs` fixed within a run.
* **The code is not committed.** Review the diff in `cg_latest` (`train.py`, `cg_model.py`, `predictor.py`,
  `curriculums.py`) before relying on it; with `--procs_per_gpu 1` and one GPU it does nothing.
* **Always set `OMP_NUM_THREADS=1`**, with or without multiple processes; that alone took the HPC from
  17 s to 7 s per iteration.
