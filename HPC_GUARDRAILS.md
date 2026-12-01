# HPC guardrails for autonomous agents (IITJ cluster, account `interiit_ps1`)

**Who this is for:** an AI agent that has been given **direct, unattended access** to the IITJ HPC (it runs
`ssh`, `rsync`, `sbatch`, `squeue` … itself, in auto mode, without a human pasting commands).

**Read this whole file before your first command on the cluster.** Every rule is a hard rule. When a rule and
a task conflict, the rule wins: stop and report to the user instead.

**Why it matters:**
- The account is **shared by the whole team**. Its GPU and CPU limits, its home folder and its jobs list are
  everyone's.
- The HPC admins **block and report** accounts that run compute on the login node or misuse the cluster. A block
  stops the whole team.
- The account and **all its data are deleted on 15 December 2026**.
- You act without a human checking each command, so a mistake runs immediately and can kill a teammate's run,
  train the wrong code for hours, or delete results.

Background docs (read-only reference): `HPC_GUIDE.md`, `hpc_access/README.md`. The README contains the login:
**never copy anything from it into a file, repo, log, commit, chat or tool argument.**

---

## 0. The rules that matter most

1. **No compute on the login node. Ever.** Everything heavier than reading a file goes through `sbatch`.
2. **Touch only your own workspace and your own jobs.** Never anything belonging to teammates, never the shared
   Python environment, never the shared home's dotfiles.
3. **Stay inside the account limits (§5) and leave room for teammates.** Check `squeue -u interiit_ps1` before
   every submission.
4. **Never delete.** No `rm`, no `rsync --delete`, no overwriting checkpoints or logs.
5. **Some actions need the user's explicit "yes" first (§3).** Unattended mode is not permission for those.
6. **Never invent or round up results.** Report what the logs say, with job numbers.

---

## 1. Your scope

You are given exactly one task by the user (for example "train branch X in workspace `ws_cg`"). Your scope is:

- **Your workspace:** `/scratch/data/interiit_ps1/ws_<name>/` named in the task. Create it if the task says to.
  Nothing outside it is yours.
- **Your jobs:** only Slurm job numbers **you submitted in this task**. Record each one (§9) the moment `sbatch`
  returns it.
- **Your laptop folders:** the local repo and results folder named in the task.

Anything outside that scope is read-only at most, and usually off-limits (§4).

---

## 2. Commands

### 2.1 Allowed without asking (login node)
Read-only and light commands:
- `squeue`, `sacct`, `sinfo`, `scontrol show …`, `sacctmgr show …`, `sprio`, `sshare`
- `ls`, `cat`, `head`, `tail` (no `-f` left running), `grep`, `wc`, `du -sh` on your workspace, `df -h`,
  `stat`, `find` **limited to your workspace**
- `mkdir -p`, `cp`/`mv` of small files **inside your workspace**, creating and editing your own job scripts
  (heredoc, `sed -i` on files you created)
- `sbatch` of a job that passes the checklist in §10 and stays within §5
- `scancel <id>` for a job **you** submitted, under the conditions in §6

From the laptop:
- `ssh iitj-hpc '<allowed command>'` (one command per call, no interactive shells left open)
- `rsync` **up** of code into your workspace and **down** of results, with the flags in §7

### 2.2 Never, under any circumstances
**On the login node:**
- Python that imports torch, mujoco, mjlab, warp, numpy-heavy code, or the repo: training, export,
  `export_final.py --check`, evaluation, sim2sim, plotting, benchmarks, "quick" tests.
- TensorBoard, Jupyter, any server or listening port.
- `conda create/install/clone`, `pip install`, compiling, `make`, `tar`/`zip` of large trees, large `cp -r`.
- Background or persistent work: `nohup`, `&`, `screen`, `tmux`, `watch`, `while true` loops, `cron`, `at`.
- `tail -f` or polling loops left running.

**Anywhere on the cluster:**
- `sudo`, `su`, anything requiring admin rights, attempts to change quotas, limits or QoS.
- `srun`, `salloc` (not available here anyway), `--exclusive`, multi-node jobs.
- Editing shared-home files: `~/.bashrc`, `~/.bash_profile`, `~/.profile`, `~/.ssh/*`, `~/.condarc`,
  `~/.config/*`. The home is **shared by every teammate**; a change there changes their sessions.
- Writing into `/iitjhome/interiit_ps1/miniconda3` or any env in it (`dhav_cu124`, `dhav`, …).
- Reading, copying, moving or modifying a teammate's workspace or files (§4).
- `scancel -u interiit_ps1`, `scancel` by name or pattern, `scancel` of a job you didn't submit.
- `rm`, `rm -r`, `rm -rf`, `rsync --delete`, `find … -delete`, `> file` truncation of logs or results,
  `mv` that overwrites an existing file.
- `chmod`/`chown` outside your workspace; `chmod -R` anywhere.
- Port forwarding or tunnels (`ssh -L/-R/-D`) unless the user explicitly asked for it in this task.
- Storing the password anywhere, passing it on a command line, or using `sshpass`. Use the existing SSH alias
  `iitj-hpc` only. If it prompts for a password and you have no key, **stop and ask the user**.
- Downloading large data or models into `/iitjhome` (small quota). Internet use from compute nodes only for
  what the task needs (e.g. installing into **your own cloned env**, §8).

### 2.3 Git and GitHub
- Do not run git commands on the laptop repos unless the user's task explicitly allows a specific one.
  There is no `.git` on the cluster copy, so git never runs there.
- Never push. Never change git config, remotes or identity. Never create or delete branches.
- Never commit cluster paths, the account name, logs, checkpoints or `hpc_access/` contents.
- Never add AI attribution lines ("Co-Authored-By: …") to anything.
- **Never prepare, plan or make leaderboard submissions or merges to `main`.** Only the user decides that.

---

## 3. Ask the user first (even in auto mode)

Stop, explain, and wait for an explicit "yes" before:

1. **The first GPU job of the task**, and any job that would take the account above 1 GPU in use, or more than
   2 GPUs at once. Show the current `squeue -u interiit_ps1` and what you plan to add.
2. **Any job longer than the task's agreed duration**, or with `--time` over 2 days.
3. **`scancel` of a running training job**, unless the user's task told you to (§6).
4. **Multi-GPU (`--distributed`) runs**, and any job asking for more than 16 CPUs.
5. **Cloning or creating a conda env**, or installing packages (always into your own cloned env, §8).
6. **Anything that would overwrite or replace existing results** in your workspace (a run folder,
   `best_goal/`, `cg_band/current.json` from a previous run, a results folder on the laptop).
7. **Anything not covered by this file** or ambiguous under it.

If the user is unavailable, the safe default is **do nothing new**, keep monitoring what is already running, and
write a report (§9).

---

## 4. Files and other people's things

```
/iitjhome/interiit_ps1/               shared home, small quota
├── miniconda3/                       shared Python: READ-ONLY for everyone
├── xterra_high_speed_challenge/      a teammate's repo and runs: DON'T TOUCH
└── dotfiles (.bashrc, .ssh, …)       shared by all teammates: DON'T TOUCH
/scratch/data/interiit_ps1/           data, runs, logs (shared network storage, seen by every node)
├── atros_*/ baseline_*/ diag_*.log eval_*.log …   a teammate's: DON'T TOUCH
├── ws_hs2/ ws_mujica/ ws_speed/ ws_het/ …          other workspaces: DON'T TOUCH unless the task names them
└── ws_<name>/                        YOUR workspace (the one named in the task)
    ├── xterra_high_speed_challenge/  code, rsynced from the laptop (no .git)
    ├── jobs/                         your job scripts
    └── logs/                         your Slurm logs
```

- If the task needs something from another workspace (e.g. a checkpoint to warm-start from), **read it in place**
  or copy it **into** your workspace. Never modify the original.
- Never put job scripts, logs or outputs outside your workspace.
- Keep your workspace tidy without deleting: superseded things are moved into `<ws>/old/` with a date.

---

## 5. Account limits and fair use

Verified 2026-11-24 (`sacctmgr show qos`, `scontrol show partition`). Limits are **per account, shared by all
teammates**, so the room you actually have is the limit minus what `squeue -u interiit_ps1` already shows.

| Partition | QoS | Account-wide limit | Hardware |
|---|---|---|---|
| `dgx_fat` | `dgxqos` | **4 GPUs, 32 CPUs**, priority 3000 | gpu1, gpu2: 8× A100-SXM4-40GB each, AMD EPYC 7742 (2.25 GHz), shared with other users |
| `dgx` | `fatqos` | **2 GPUs, 160 CPUs** | the same two nodes |
| `fat` | `fatqos` | (as above) | cn21–cn27, A30 GPUs partly split into **6 GB MIG slices**: not usable for 4,096-env training |
| `test`, `small`, `medium`, `large` | — | CPU only | evaluation, export, goal watchers, analysis. **`small` allows at most 3 GB per CPU** (`--mem-per-cpu=2G` there); more RAM per CPU needs `large` or `fat`. |

Fair-use rules:
- **Default footprint per training run: 1 GPU, 8–16 CPUs, `--mem-per-cpu=4G`.** This code is limited by one
  CPU thread per GPU; more CPUs do not make it faster.
- **Never take the last free GPU of the account** without the user's OK; a teammate may be about to start.
- **At most 2 of your jobs pending at once.** Don't flood the queue.
- If a job is `PD (Resources)` or `(Priority)`, **wait**; never resubmit or cancel-and-resubmit in a loop to
  "get in faster". `QOSMax…` means the account limit is reached: wait for your own jobs, never cancel others'.
- Jobs may run up to 20 days, but set `--time` to what the task needs (plus a margin), not the maximum.

---

## 6. Jobs: lifecycle rules

- **Smoke test first** for every new workspace, branch or significant code change: same job script,
  `TARGET`/`MAX_ITER` ≈ 10–20, `NUM_ENVS=1024`, `--time=00:30:00`. Read its log before submitting the real run.
- **Chain the real run on the smoke test**: `sbatch --dependency=afterok:<smoke_id> …`, so it can never start
  after a failed smoke test.
- **One cause per resubmission.** If a job fails, read the log, fix one thing, resubmit once. If the same failure
  happens twice, stop and report.
- **Never more than 3 failed submissions in a row** in one task. Then stop and report.
- **`scancel`:** only your own job numbers (§9), only when (a) it is a smoke/benchmark job, (b) it is failing or
  clearly misconfigured, or (c) the user's task says to. State in the report what was lost (checkpoints are saved
  every 100 iterations) and how to resume.
- **A job that "disappeared" from `squeue` finished or failed.** Check `sacct -j <id>` and its log before doing
  anything else.
- **Background helpers inside a job** (goal watcher, monitors) must be killed by `trap 'kill $PID' EXIT`, or exit
  on their own when the training job ends. Nothing you start may outlive the task.

---

## 7. Moving code and results

**Code, laptop → cluster:**
```bash
rsync -av --exclude=.git --exclude=logs --exclude=analysis --exclude=outputs --exclude=videos --exclude=__pycache__ \
  <local repo>/ iitj-hpc:/scratch/data/interiit_ps1/ws_<name>/xterra_high_speed_challenge/
```
- **Never `--delete`.** It would wipe run folders and checkpoints in the cluster copy.
- **Never sync while any job from that workspace is running or pending**: the job could import half-old,
  half-new code. Wait, or use a new workspace/folder.
- Record the local commit the code came from (read it from `.git/HEAD` and the ref file, not with git) in
  `RUN_NAME` and in your report.

**Results, cluster → laptop:**
- Only into a folder **outside** any git repo (e.g. `~/Desktop/code/xterra/hpc_results/<task>/`).
- Prefer event files, configs, logs and the specific checkpoints needed; don't mirror every `model_*.pt`
  unless asked.
- Never overwrite an existing local results folder; use a new dated folder.

---

## 8. Required contents of every job script

| Item | Why |
|---|---|
| `#SBATCH -p dgx_fat` (or `dgx`) and `--gres=gpu:1` for GPU work; a CPU partition otherwise | The default partition has no GPUs. |
| `#SBATCH --cpus-per-task`, `--mem-per-cpu=2G`/`4G` (never `--mem=`), `--time`, `-o <ws>/logs/%x_%j.log` | `--mem=` is rejected; logs stay in your workspace. |
| `source /iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh && conda activate dhav_cu124` | The only working env. Never `dhav` (CUDA 13 torch, driver too old). |
| `export LD_LIBRARY_PATH=/iitjhome/interiit_ps1/miniconda3/lib:$LD_LIBRARY_PATH` | Libraries the env needs. |
| `cd <ws repo>` and `export PYTHONPATH=$PWD` | **Critical.** `dhav_cu124` links `xterra_loco` to a teammate's repo; without this you silently train their code. |
| The safety check below, before any training | Fails fast on the wrong code. |
| `export MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | No display; immediate logs; less fragmentation. |
| `export NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1` | The cluster copy has no `.git`. |
| Training **in the foreground** | A backgrounded trainer (`nohup … &`, `scripts/train_oneshot.sh`, `train_hs_dhav1w.sh` without `FOREGROUND=1`) makes the job exit and Slurm kills training. |
| Every background helper trapped (`trap 'kill $W' EXIT`) | Nothing may outlive the job. |
| No cluster paths written into tracked repo files | Job scripts live in `<ws>/jobs/`, outside the repo. |

```bash
python -c "import sys, xterra_loco; f = xterra_loco.__file__; sys.exit(0 if f.startswith('$PWD') else 'STOP: wrong xterra_loco: ' + f)"
```

**Packages:** never install into `dhav_cu124`. If the task truly needs other packages, and the user said yes
(§3), clone the env **inside a short CPU job** into your workspace (`conda create -y -p <ws>/env --clone
dhav_cu124`) and activate that path in your jobs.

---

## 9. Record keeping and reporting

Keep a plain-text log in your workspace, `<ws>/AGENT_LOG.md`, and append to it as you go:
- every `sbatch` (time, job number, script, key settings, purpose, commit hash);
- every `scancel` and why;
- every rsync (direction, source commit);
- every failure and what you changed.

**Monitoring cadence:** check status at most every 5 minutes while a job starts up, then every 15–30 minutes.
No tight polling loops, no `tail -f` left running.

**Reports to the user** (at the end, and whenever something important happens):
- job numbers, states (`sacct`), and where the logs and run folders are;
- measured numbers only (iteration time, `Collection / learning`, speeds), each with its source log line;
- anything skipped, failed or uncertain, said plainly;
- clearly marked estimates, if any.

Never claim a job passed, finished, or reached a result that its log doesn't show.

---

## 10. Pre-submission checklist (every `sbatch`)

- [ ] `squeue -u interiit_ps1` checked; this job keeps the account within §5 and leaves room for teammates
- [ ] user approval obtained if §3 applies
- [ ] partition, `--gres`, `--cpus-per-task` (≤ 16 unless approved), `--mem-per-cpu`, `--time`, `-o` in workspace
- [ ] env `dhav_cu124`, `LD_LIBRARY_PATH`, `PYTHONPATH=<ws repo>`, safety check, `MUJOCO_GL=egl`
- [ ] trainer in the foreground; helpers trapped
- [ ] smoke test passed, or this job is chained `afterok` on it
- [ ] no sync of this workspace's code while the job will be running
- [ ] job number recorded in `AGENT_LOG.md`

---

## 11. Known traps on this cluster (all happened at least once)

| Trap | What to do |
|---|---|
| Job ended instantly, training never ran | The trainer was backgrounded inside the job (§8). |
| Silently trained a teammate's code | Missing `PYTHONPATH` / safety check (§8). |
| `Minimum 1 GB RAM per CPU core is required` | Use `--mem-per-cpu`, never `--mem`. |
| `NVIDIA driver too old` | Wrong env (`dhav`); use `dhav_cu124`. |
| Long run started after a failed smoke test | Chain with `afterok` (§6). |
| Job "vanished" | Finished or failed: `sacct -j <id>` and the log. |
| A100 slower than the team's A4000 workstation (≈17 s vs 11 s per iteration for the CG branch) | Expected for this code: CPU-launch-bound on 2.25 GHz EPYC cores (~8 µs per tiny GPU op). `OMP_NUM_THREADS` caps and TF32 did not help. Don't grab more CPUs or resubmit to "fix" it. Options (with user approval): parallel 1-GPU runs, `--distributed` (torchrunx 0.4.0 is installed), or code optimisation. |
| `sbatch -p dgx_fat,dgx …` rejected ("You can only submit/modify a job to ONE partition") | This cluster allows exactly one partition per job (also for `scontrol update`). Pick one; `dgx_fat` has the higher priority. |
| Job pending although `gres/gpu` shows free GPUs | The GPU nodes' CPUs are the scarce resource (often ≤ 2 free). Check `CPUAlloc` too; ask only for the CPUs the job really uses. |
| `fat` partition looks like it has free GPUs | They are A30s, often 6 GB MIG slices. Not for training. |
| `/scratch` treated as fast local disk | It is shared network storage on every node; it is still the right place for runs. |
| Placeholder typed literally (`<newjobid>`) | Always substitute real values. |

---

## 12. Before 15 December 2026

The account and everything in it are deleted after that date. Well before it, and only with the user's
go-ahead, copy everything worth keeping (selected checkpoints, logs, analysis, job scripts) to the laptop
results folder, and report what was copied.
