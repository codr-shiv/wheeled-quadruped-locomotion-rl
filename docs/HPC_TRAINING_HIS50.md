# Training the his50 ablation on an HPC cluster

Instructions for an agent asked to start the his50 ablation (`ablation/his50`) on an HPC cluster, then
watch it. Read the whole file before running anything.

## 1. What this run is

The same pipeline as `curriculum_till_speed` (S0 → S1 → S2 → S3 → S4 → S4S → S4T → S4V → `final`, one command,
`train/run_pipeline.py run`), with one change: **the actor sees 50 frames of history, 50 × 60 = 3000-d**, instead of
6 × 60 = 360-d. The privileged critic (414-d) is the same as `curriculum_till_speed`'s.

| Where | What |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py` | actor `history_length` defaults to 50 (`XT_ACTOR_HISTORY_LEN`) |
| `scripts/export_deploy.py` | `HISTORY = 50`; the command clamp covers all 150 command slots (3 × 50 frames) |
| `runners/policy.py`, `runners/run_policy.py` | 3000-d input (the loader infers the width from the checkpoint); the runner reads `history_size` from `deploy.yaml` |
| `scripts/export_final.py`, `scripts/sim2sim_mujoco_dhav1w.py` | 3000-d check / history fallback 50 |
| `tests/test_wheel_lock.py` | wheel-lock indices for 50 frames: newest command 147–149, newest wheel speeds 2037/2041/2045/2049 |
| `tests/test_ablation_his50.py` | checks the above (1 of its tests needs `tensordict`) |

Everything else (rewards, terrain, ADR, critic, stages, seeds, PPO settings) is identical to `curriculum_till_speed`.
Because the actor's input width differs (3000 instead of 360), **this run cannot warm-start from any checkpoint of the
main run**: it starts at S0, iteration 0, and only ever warm-starts from its own earlier stages.
`baselines/best_s2` (360-d) is still used as-is as the bar in `final`; it is never re-exported here.

## 2. Rules

- **Never run `git` yourself, and never ssh into a cluster yourself.** Give the user each command; they run it and
  paste the output. You only read and edit local files.
- **Never compute on a login node.** Training, tests, exports and evals run inside Slurm jobs (`sbatch` / `srun`).
  On the login node, only check and submit: `squeue`, `sinfo`, `scontrol`, `sbatch`, `tail`, `grep`, `ls`, reading
  small files, and `python train/run_pipeline.py plan`, which prints the plan without running anything.
- **Ask before** starting, stopping or restarting a run, and before stopping anyone's job, including the user's other runs.
- Do not change any config, reward or robot constant (`dhav1w_constants.py` is the single source of truth).
- Do not commit or push unless the user asks. No AI attribution (no "Co-Authored-By") in commits.
- Before a job runs on a machine with other users, ask the user whether it needs to be recorded or approved anywhere
  (e.g. eagle has a GPU tracker sheet and needs the admins' OK for runs over 24 h).

## 3. What the job needs

| Resource | Amount | Why |
|---|---|---|
| GPU | 1, about 10–14 GB used (the 3000-d rollout buffers add a few GB over the main run's ~9 GB) | 4096 parallel envs. The code is built for CUDA 12.4–12.6: **do not use RTX 50-series (Blackwell) GPUs** with a cu124/cu126 torch build. |
| CPUs | 16 | the trainer plus 8 gate workers (`gates.workers` in `configs/pipeline.yaml`) |
| RAM | about 64–96 GB | each gate worker can reach about 5 GB RSS; the launcher asks for 16 × 6 GB |
| Disk | about 20 GB | checkpoints every 100 iterations, gate exports, logs |
| Time | several days | about 32,500 training iterations at 4–7 s each, plus gates. The launcher chains a new job after each time limit and resumes. |

Speed is limited mainly by **single-thread CPU speed**, not the GPU: a desktop i9 with a 4090 ran about 4 s per
iteration, the IITJ DGX about 7 s, Sarang's A6000 about 4.2 s.

## 4. Python environment

The run requires the versions pinned in `requirements.txt` (Python 3.12, torch 2.13, mjlab 1.5.3, rsl-rl-lib 5.4.0,
mujoco 3.10.0, mujoco-warp 3.10.0.3, warp-lang 1.15.0). Environments that already work:

| Cluster | Env | Activate |
|---|---|---|
| IITJ HPC | `dhav_cu124` (shared, **read-only**: never install into it without asking) | `CONDA_SH=/iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh CONDA_ENV=dhav_cu124` |
| Sarang | `dhav` | `CONDA_ENV=dhav` (conda at `~/miniconda3`) |
| eagle | `dhav` | `CONDA_SH=/data1/bhivraj/xt/miniconda3/etc/profile.d/conda.sh CONDA_ENV=dhav` |

To build a new environment, do it **inside a job** on a GPU node (not on the login node):

```bash
conda create -y -n dhav -c conda-forge --override-channels python=3.12
conda activate dhav
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126   # match the node's driver (nvidia-smi)
pip install -e . && pip install -r requirements.txt pytest
python -c "import torch, mjlab, mujoco; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

A shared env may already have `xterra_loco` installed as a link to **another copy** of the repo. The launcher sets
`PYTHONPATH` to this repo and **aborts** if `xterra_loco` would still load from elsewhere.

## 5. Get the code onto the cluster

Clusters do not have the team GitHub key, and must not be given it. The user exports the branch on the laptop and
copies it over:

```bash
# laptop (user runs this)
cd ~/Desktop/code/xterra/latest_main_his50
git archive --format=tar.gz --prefix=xterra_his50/ ablation/his50 -o /tmp/xt_his50.tar.gz
scp /tmp/xt_his50.tar.gz <user>@<cluster>:<code dir>/

# cluster login node
cd <code dir> && tar xzf xt_his50.tar.gz && ls xterra_his50/train/slurm_pipeline.sh
```

Put **code** where the cluster wants code, and **logs** where it wants bulk data. On eagle, code goes in `$HOME` and
logs on `/data1`: link them with `ln -sfn /data1/<user>/logs_his50 <repo>/logs` **before** the first start (copy
the tracked `logs/pipeline/` and `logs/eval/` into the target first if you want them kept beside the run).

## 6. Pre-flight (login node, a few seconds, no compute)

```bash
cd <code dir>/xterra_his50
source <conda.sh> && conda activate <env>
export PYTHONPATH=$PWD XT_PIPE_DIR=logs/pipeline_his50 XT_RUN_PREFIX=his50
python -c "import xterra_loco; print(xterra_loco.__file__)"          # must be inside THIS folder
python train/run_pipeline.py plan 2>/dev/null | head -4               # first stage must be S0, no --warm_start
ls logs/pipeline_his50/state.json 2>/dev/null && echo "STATE EXISTS: this would resume, not start fresh"
```

- `plan` prints `--run_name e2e_S0`: that is only the preview's placeholder. The real run is named
  `his50_S0` (`train/run_pipeline.py`, `run_name = f"{RUN_PREFIX}_{tag}"`).
- `logs/pipeline/` holds the **tracked reference logs** of the `curriculum_till_speed` run, including a `state.json`
  in which every stage is done. Never point `XT_PIPE_DIR` at it and never delete it: the launcher uses
  `logs/pipeline_his50`.

Optional, recommended on a new environment: run the tests inside a short GPU job.

```bash
srun -p <gpu partition> --gres=gpu:1 -c 8 --mem-per-cpu=4G -t 1:00:00 --pty bash
# inside the job:
cd <code dir>/xterra_his50 && source <conda.sh> && conda activate <env>
export PYTHONPATH=$PWD MUJOCO_GL=egl OMP_NUM_THREADS=1 GIT_PYTHON_REFRESH=quiet
python -m pytest -q tests/test_ablation_his50.py      # all 8 must pass (none skipped with tensordict installed)
python -m pytest -q tests/test_wheel_lock.py         # 50-frame wheel-lock indices (needs mjlab)
exit
```

## 7. Check the cluster has room

```bash
squeue -u $USER                                   # our own jobs
sinfo -N -o "%N %t %C %G %m %e"                   # node state, CPUs alloc/idle/other/total, GPUs, memory
scontrol show node <gpu node> | grep -E "State|AllocTRES|CfgTRES"
```

A GPU job needs a free GPU **and** 16 free CPUs **on the same node**. On the IITJ HPC, also run
`bash /scratch/data/interiit_ps1/hpc_check.sh -g 1 -c 16 -m 6G -t 5-00:00:00`: it prints the earliest start per
partition and whether a request breaks the account's limits.

## 8. Submit

```bash
cd <code dir>/xterra_his50
CONDA_ENV=<env> [CONDA_SH=<conda.sh>] sbatch -p <gpu partition> train/slurm_pipeline.sh
```

| Cluster | Command |
|---|---|
| IITJ HPC | `CONDA_SH=/iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh CONDA_ENV=dhav_cu124 sbatch -p dgx --mem-per-cpu=3G train/slurm_pipeline.sh` (check the account's limits first: section 9) |
| Sarang | `CONDA_ENV=dhav sbatch -p gpu -t 14-00:00:00 train/slurm_pipeline.sh` (no time limit there; add `XT_NO_CHAIN=1` if you don't want a successor queued) |
| no Slurm (eagle) | `XT_NO_CHAIN=1 CONDA_SH=... CONDA_ENV=dhav nohup setsid bash train/slurm_pipeline.sh > ~/his50_console.log 2>&1 < /dev/null &` |

Submit **once**. With `nohup setsid ... &`, the shell prints `Done` immediately: that is normal (`setsid` detaches);
do not launch again. Check with `ps -o pid,etime,cmd -u $USER | grep -E "run_pipeline|train.py" | grep -v grep`.

## 9. Known problems and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: 'git'` in `record_provenance` | no git on the node | fixed on this branch (`train/run_pipeline.py` tolerates a missing git) |
| `ImportError: Failed to initialize: ...` from `git/__init__.py` | GitPython found a broken or fake `git` | `GIT_PYTHON_REFRESH=quiet` is set by the launcher; do **not** put a fake `git` on `PATH` (an empty one crashed GitPython on eagle; if one is unavoidable it must print `git version 2.39.0` for `git version`) |
| `[S0] training process died` within a minute | read `logs/pipeline_his50/S0/train.log` | usually an import or environment error; fix it, delete `logs/pipeline_his50/S0` and `state.json`, resubmit |
| out-of-memory kills (`dmesg`), RAM near full | gate workers (about 5 GB each) plus leftover processes | check `ps -eo pid,user,rss,cmd --sort=-rss | head`; kill leftovers of **our own** old runs only; on a small machine lower `gates.workers` in `configs/pipeline.yaml` before the start (ask the user first: it is a config change) |
| `sbatch` refused: "job submit limit, user's size and/or time limits" (IITJ) | the account allows limited pending jobs / per-CPU memory / wall time | lower `--mem-per-cpu` (medium allows 3G) or `-t`; a pending job of the main run may block a second submission: ask the user, never cancel it yourself |
| job pending, node shows free GPUs | the node has no free CPUs | wait; a GPU job needs both on the same node |
| `srun` / `sbatch` pending right after cancelling our own job | the cancelled job is still releasing resources | wait 1–3 minutes; check `scontrol show node <node>` until `AllocTRES` is empty |
| `squeue` shows nothing but the node is busy (Sarang) | Sarang hides other users' jobs | `scontrol show jobs` shows ours; `scontrol show node cn01` shows what is allocated |
| logs mixed with another run | `XT_PIPE_DIR` / `XT_RUN_PREFIX` not set | the launcher sets them; run names must be `his50_S*` |

## 10. Verify it is training (about 5 minutes after the start)

```bash
cd <code dir>/xterra_his50
tail -5 slurm-xt-his50-<jobid>.out                                  # or the nohup console log
grep "Learning iteration" logs/pipeline_his50/S0/train.log | tail -1
grep -m6 "Linear(in_features" logs/pipeline_his50/S0/train.log
grep -E "Iteration time|ETA" logs/pipeline_his50/S0/train.log | tail -2
ls logs/him_rsl_rl/mjlab/e2e/dhav1w/ | grep his50_S0
```

Expected:
- first launcher line: `[slurm] xterra_loco from <this folder>`;
- the iteration counter rising (`N/9000`);
- the actor's first layer with `in_features=3000` (the critic's stays 414). An actor with 360 means the ablation is
  not active: stop and report;
- the first iteration is slow (kernel compile, warm-up); the steady time per iteration appears after a few iterations;
- a folder `<date>_his50_S0`.

## 11. Watching the run

Every 20–30 minutes (the user decides the cadence):

```bash
squeue -u $USER
grep -h "start:\|gate\|end:\|SELECTED" logs/pipeline_his50/pipeline.log | tail -8
ls -t logs/him_rsl_rl/mjlab/e2e/dhav1w/*_his50_S*/model_*.pt | head -1
```

- A gate runs every 500 iterations: `falls N/72`, `cruise` speed, deployability `audit` passes, `IMPROVED` or
  `no gain`.
- A stage ends at its exit criterion, after 2 gates without improvement once its curriculum is done, or at its
  iteration cap; then the top 3 checkpoints are rescored on 96 seeds (`SELECTED ... falls on 96 seeds`).
- Report regressions first (falls rising, cruise speed dropping, `hard failure`, `training process died`), then
  progress.
- Clean stop: `touch logs/pipeline_his50/STOP` (after the next checkpoint), then cancel the queued successor.
  Resume: delete `STOP`, submit again; it resumes from `state.json`.

Quick check of a checkpoint (inside a CPU job, never on the login node): `hpc_jobs/quick_eval_ablation.sh` on the
laptop copies over and runs `bash quick_eval_ablation.sh <repo> his50`; it prints falls out of 27, speed per
command, and lateral / yaw tracking error.

## 12. What to compare against

The ablation question is whether a much longer observation window (1 s at 50 Hz instead of 0.12 s) helps: it can
let the policy infer slow quantities (payload, friction, motor strength, slope) that 6 frames cannot, at the cost of
a 3000-d input that is harder to learn from. Compare, at matched stages and iterations, with the main run
(`curriculum_till_speed`, reference logs in `logs/pipeline/`) and the no-history ablation (`ablation/nohist`):
gate falls, cruise speed, the speed cap each stage reaches, the 96-seed selection falls, and the quick-eval
tracking errors and drift at zero command.
