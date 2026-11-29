# Running the LSTM pipeline (`lstm_exp`) on another GPU machine

This trains the stateful-LSTM + heading-hold policy from iteration 0 to `final.pt` on a separate machine. It uses
the seven-stage curriculum of `configs/pipeline_lstm.yaml`; the design is in `docs/LSTM_HEADING_HOLD.md`. One command
runs everything. The pipeline resumes by itself after a crash or reboot.

---

## 1. What the machine needs

| item | minimum | why |
|---|---|---|
| GPU | NVIDIA, ≥ 16 GB VRAM (RTX 4090: 24 GB, ~9 GB used by the MLP) | 4096 parallel robots (MuJoCo-Warp) |
| CPU | ≥ 16 cores | evaluation gates run 12 simulation workers next to training |
| RAM | ≥ 32 GB (64 GB recommended) | gates + training |
| disk | ≥ 100 GB free | ~75 GB of checkpoints over a full run |
| OS | Linux with systemd (or tmux / SLURM, §6) | |
| software | conda, git, CUDA driver for your torch build | |

---

## 2. Get the code onto the new machine

The branch is `lstm_exp`, commit `dd53d33` or later. Pick one way.

**A. Through GitHub** (needs `lstm_exp` pushed from the current PC first: `git push origin lstm_exp`):
```bash
git clone https://github.com/team-8914/xterra_high_speed_challenge.git
cd xterra_high_speed_challenge
git checkout lstm_exp
```

**B. Without GitHub**, using a git bundle. On the current PC:
```bash
cd /home/team8914/interiit/xterra_lstm_exp && git bundle create ~/lstm_exp.bundle lstm_exp
```
Copy `~/lstm_exp.bundle` to the new machine (scp / USB), then:
```bash
git clone -b lstm_exp ~/lstm_exp.bundle xterra_high_speed_challenge
cd xterra_high_speed_challenge
```

**The organisers' Terrain.py repo is also needed** (used by the evaluation gates; read-only, never modify it). Copy
`~/interiit/xterra_ultimate_test` from the current PC to the new machine, then point at it:
```bash
export XT_ULTIMATE_TEST=/path/to/xterra_ultimate_test
```
Put that line in `~/.bashrc` so the systemd unit also gets it (§4 passes it explicitly).

---

## 3. Set up the environment (once)

```bash
conda create -n dhav -c conda-forge python=3.12 -y && conda activate dhav
# torch first, from the PyTorch index matching your CUDA (the reference PC uses torch 2.13, CUDA 12.8):
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install -r requirements.txt     # mjlab 1.5.3, mujoco 3.10, mujoco-warp 3.10.0.3, rsl-rl-lib 5.4.0, ...
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok', torch.cuda.is_available())"
```

**Check:**
```bash
python -m pytest -q tests/                 # expect 126 passed
nvidia-smi                                  # the GPU is free
```

**Time 30 iterations** (≈ 2–3 min). This tells you how long the full run will take on this GPU:
```bash
export XT_E2E_CONFIG=$PWD/configs/pipeline_lstm.yaml
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S0 --num_envs 4096 --max_iterations 30 \
  --experiment_name mjlab/dhav1w/e2e_lstm_timing --run_name timing --logger tensorboard --headless --seed 42 \
  | grep "Iteration time"
```
The total is about `35000 × <iteration time>` of training, plus ~6 h of gates. The RTX 4090 MLP took ~2.0 s per iteration; expect the LSTM at ~1.3–2× that. `configs/pipeline_lstm.yaml` is set for the 96-thread L40S server: `gates.workers: 32`, `eval_workers: 16`, `gate_eval_workers: 8`. On a smaller machine, lower them so the total stays ≤ cores − 4 (the 32-thread dev PC uses 12 / 6 / 3). If two runs share the server, halve them.

Delete the timing run afterwards if you like: `logs/him_rsl_rl/mjlab/e2e_lstm/` (or wherever `timing` landed).

---

## 4. Launch: two parallel runs on the 2 x L40S server (recommended)

There are two **independent** LSTM runs, one per GPU. They are identical except for the seed, so you get two candidate
policies in the same ~26–32 h and keep the better one on fresh seeds (§7).

| | run A | run B |
|---|---|---|
| GPU | 0 | 1 |
| seed | 42 | 43 |
| config | `configs/pipeline_lstm_a.yaml` | `configs/pipeline_lstm_b.yaml` |
| CPU workers (gates / final eval / in-gate) | 16 / 8 / 4 | 16 / 8 / 4 |
| TensorBoard | :6006 | :6007 |
| systemd unit | `xt-lstm-a` | `xt-lstm-b` |

**Use two separate clones**, so each run has its own `logs/pipeline/`, `final.pt` and STOP file:
```bash
cd ~ && git clone -b lstm_exp https://github.com/team-8914/xterra_high_speed_challenge.git xt_lstm_A
cd ~ && git clone -b lstm_exp https://github.com/team-8914/xterra_high_speed_challenge.git xt_lstm_B
```
Set up the conda env once (§3, run `pip install -e .` in `xt_lstm_A`). Clone B does not need its own install: its
launcher puts clone B first on PYTHONPATH, so it always runs its own code.

**Start both** (once; they restart by themselves after a reboot):
```bash
conda activate dhav
loginctl enable-linger $USER
export XT_ULTIMATE_TEST=/path/to/xterra_ultimate_test
cd ~/xt_lstm_A && bash train/launch_lstm_server.sh A
cd ~/xt_lstm_B && bash train/launch_lstm_server.sh B
```
Each launcher installs and starts three persistent user services: the pipeline, TensorBoard sync and TensorBoard
(port 6006 for A, 6007 for B). Each one pins its GPU (`CUDA_VISIBLE_DEVICES`), sets its config, the Terrain.py path
and PYTHONPATH, auto-restarts on failure, and starts again at boot. Then you can log out and let them run.

**Check they started** (after ~2 min):
```bash
systemctl --user status xt-lstm-a xt-lstm-b --no-pager | grep -E "Active|xt-lstm"
nvidia-smi                       # one python process on each GPU
tail -3 ~/xt_lstm_A/logs/pipeline/pipeline.log ~/xt_lstm_B/logs/pipeline/pipeline.log
```

### 4b. A single run instead
```bash
cd ~/xt_lstm_A && bash train/launch_lstm_server.sh ONE      # GPU 0, configs/pipeline_lstm.yaml (32 / 16 / 8 workers)
```

**Rules for either setup:**
- **Never use `train/launch.sh` on this server.** It starts the MLP services (`xt-e2e`) with the MLP config.
- **Do not edit code or configs while a run is going.** Each stage re-reads them, so an edit makes the run unreproducible.

## 5. Watch, stop, resume

| what | command |
|---|---|
| progress | `tail -f ~/xt_lstm_A/logs/pipeline/pipeline.log` (or B), or in a clone: `XT_E2E_CONFIG=$PWD/configs/pipeline_lstm_a.yaml python train/run_pipeline.py status` |
| live training log | `tail -f logs/pipeline/S0/train.log` (current stage folder) |
| service log | `journalctl --user -u xt-lstm-a -f` (or `xt-lstm-b`, `xt-lstm`) |
| clean stop | `touch ~/xt_lstm_A/logs/pipeline/STOP` (per clone; stops after the current checkpoint) |
| resume | `rm <clone>/logs/pipeline/STOP`, then rerun `bash train/launch_lstm_server.sh A` (or B) in that clone |
| hard stop | `systemctl --user stop xt-lstm-a` (KillMode stops the trainer and gate workers too; it restarts at boot unless you also `systemctl --user disable xt-lstm-a`) |

**What to expect:**
- **S0** (≤ 9000 iterations) learns to stand, roll and hold heading, with no fall penalty.
- **S1** opens speed above 3.44 m/s, and falls start costing 250. A value-loss jump at its start is expected.
- **S2–S5** add the corner payload, motor/sensor randomisation, forces anywhere and latency up to 40 ms.
- **S6** optionally pushes the cap to 5.75 / 6.0 m/s.
- **The S0 pilot check at iteration 1000** pauses the pipeline if the robot is not learning to move.
- **A training collapse** ends the stage at the last good checkpoint.
- **Every decision** is logged in `logs/pipeline/pipeline.log`.

**Keep the code frozen during the run.** Each stage starts a fresh process that re-reads the code and config, so an edit would make the later stages different from the earlier ones (and unreproducible).

---

## 6. If the machine has no systemd (HPC / SLURM)

Use `tmux` or a job script; the pipeline itself is the same command.

**tmux:**
```bash
tmux new -s lstm
conda activate dhav && cd /path/to/xterra_high_speed_challenge
export XT_E2E_CONFIG=$PWD/configs/pipeline_lstm.yaml XT_ULTIMATE_TEST=/path/to/xterra_ultimate_test
python train/run_pipeline.py run 2>&1 | tee -a logs/pipeline_console.log
# detach: Ctrl-b d      reattach: tmux attach -t lstm
```

**SLURM** (resubmit the same script until it finishes; each job resumes where the last stopped):
```bash
#!/bin/bash
#SBATCH --job-name=xt-lstm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dhav
cd /path/to/xterra_high_speed_challenge
export XT_E2E_CONFIG=$PWD/configs/pipeline_lstm.yaml XT_ULTIMATE_TEST=/path/to/xterra_ultimate_test
python train/run_pipeline.py run
```
`touch logs/pipeline/STOP` before a planned job end stops cleanly at a checkpoint.

---

## 7. When it finishes

- **The final step** (`final`) picks the policy on fresh seeds against `baselines/best_s2` and writes:
  - `final.pt` + `deploy.yaml` (repo root): the **stateful** policy. Call `reset_state(1)` once at robot start, then once per 20 ms;
  - `submission/`: `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`;
  - `logs/eval/EVALUATION.md`: speed, CoT, push recovery, payload, latency, starter eval;
  - `logs/pipeline/`: every stage's configs, environment, console log, curves, selected checkpoint and decisions.
- **Check:**
  ```bash
  python runners/policy.py final.pt
  python -m pytest -q tests/test_lstm.py
  ```
- **Picking between run A and run B:** both `final` steps evaluate on the same fresh seeds (300–395 and 400–495). Compare the "Terrain.py ... fresh seeds" table in `~/xt_lstm_A/logs/eval/EVALUATION.md` and `~/xt_lstm_B/logs/eval/EVALUATION.md`. Choose fewer falls first (non-overlapping 95 % intervals), then speed, then the audit count. Submit that clone's `final.pt`, `deploy.yaml` and `submission/`.
- **Disk:** each run writes ~75 GB of raw checkpoints to `logs/him_rsl_rl/`. Two runs need ~150 GB of the 247 GB free; delete `logs/him_rsl_rl/` of the losing run afterwards.
- **Copy back** `final.pt`, `deploy.yaml`, `submission/` and `logs/pipeline/` + `logs/eval/` to compare with the MLP run. Leave `logs/him_rsl_rl/` (raw checkpoints, ~75 GB).
- **Before submitting an LSTM `final.pt`:** confirm with xTerra that their hidden evaluator accepts a stateful TorchScript policy.

---

## 8. Common problems

| symptom | cause / fix |
|---|---|
| it trains but the logs look like the MLP (no `heading_hold`, actor obs 360) | `XT_E2E_CONFIG` not set to `pipeline_lstm.yaml` |
| `ModuleNotFoundError: xterra_loco` | `pip install -e .` not run in this checkout, or the wrong conda env |
| `Terrain.py loaded ... instead of ...` / gates fail | `XT_ULTIMATE_TEST` not set or the path is wrong |
| PC freezes during gates | too many simulation workers: lower `gates.workers` (keep the total ≤ cores − 4) |
| CUDA out of memory | another job on the GPU, or a GPU < 16 GB: lower `num_envs` in `configs/pipeline_lstm.yaml` (e.g. 2048) and note it in the report |
| `batch size changed: call reset_state(batch)` from `final.pt` | the caller changed batch size mid-run; reset at start only |
