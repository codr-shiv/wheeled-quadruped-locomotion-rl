# Run guide: curriculum v2 (stateful LSTM, revised plan of 2026-12-01), branch `lstm_scratch`

This guide gives the exact commands to set up a machine, check it, and start the full training run. The whole run is
**one script**: `train/launch.sh`. It runs a preflight, then installs and starts the systemd service that runs
`train/run_pipeline.py run`. That service takes the run from iteration 0 to `final.pt` on its own.

- Plan and rationale: `docs/handover/e2e_live/CURRICULUM_V2_PLAN.md`.
- The only training config: `configs/pipeline.yaml`.

Nothing in this guide pushes or commits anything.

---

## 1. Set up the machine (once)

```bash
git clone https://github.com/team-8914/xterra_high_speed_challenge.git
cd xterra_high_speed_challenge
git checkout lstm_scratch
```

Python 3.12 conda env named `dhav`, with mjlab 1.5.3, rsl-rl-lib 5.4.0 and torch with CUDA:

```bash
conda create -y -n dhav python=3.12
conda activate dhav
pip install -r requirements.txt
pip install -e .
```

```bash
export PY=$(conda run -n dhav which python)
```

```bash
loginctl enable-linger $USER
```

`enable-linger` lets the training service survive logout and reboot.

**Scale to the PC.** Edit `configs/pipeline.yaml` before the first start:

- `gates.workers` must be at most cores − 4, and never above 10. A 32-core box crashed at 18 workers.
- `num_envs` stays 4096. Lower it only if the GPU cannot fit 4096; the LSTM run needs about 10–12 GB of GPU memory.

## 2. Check the machine (no training)

```bash
OMP_NUM_THREADS=1 $PY -m pytest -q tests/
```

All tests must pass. On the build PC: 278 passed, 1 skipped (~6 s).

```bash
train/launch.sh --check-only
```

The preflight checks:

- the python environment and that CUDA is available;
- free GPU memory;
- gate workers against CPU cores;
- that the vendored evaluator is present;
- that no `STOP` file is present;
- the whole test suite;
- `run_pipeline.py plan`;
- user lingering.

It starts nothing.

```bash
$PY train/run_pipeline.py plan
```

`plan` prints every stage's exact training command and environment.

### Benchmark (plan section 0, step 6)

```bash
OMP_NUM_THREADS=8 XTERRA_LOG_BUCKET=bench $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S0 --num_envs 4096 --device cuda:0 --max_iterations 50 --experiment_name mjlab/dhav1w/e2e --run_name bench_S0 --logger tensorboard --headless --seed 42
```

Read `Iteration time` in the output. Then delete the run: `rm -rf logs/him_rsl_rl/mjlab/e2e/bench`.

Reference: an RTX A4000 does about 12.8 s/it. Each iteration is 4096 envs × 64 steps = 262k transitions. That is
2.7× the samples of a run-1 iteration (24 steps). Budget = sum of the stage caps in `configs/pipeline.yaml`
(14 750 iterations since 2026-12-01: caps halved, S7 kept) × s/it, plus gates. On the A4000: ~16 s/it, ~2.5-3 days.

### Smoke run of the whole pipeline (optional, a few hours)

Every stage, gate, selection and `final` at a tiny scale: 512 envs, ~100 iterations per stage, 1 seed per screen.
The config is derived from `configs/pipeline.yaml` at run time.

```bash
$PY train/smoke_run.py --clean
```

It writes only under `logs/smoke_pipeline/` and `smoke_*` run dirs in `logs/him_rsl_rl/`. Run the same command
again with `--clean` to discard them.

## 3. Start the full run

```bash
train/launch.sh
```

`launch.sh` runs the preflight above (tests included). If anything fails it starts nothing. It then installs and
starts three systemd user services:

| unit | what |
|---|---|
| `xt-e2e` | `train/run_pipeline.py run`: S0 → S1 → S2 → S3 → S4 → S5 (latency steps) → S7 (std convergence) → `final` |
| `xt-e2e-tbsync` | merges all stages' TensorBoard curves into `logs/tensorboard/pipeline` |
| `xt-e2e-tb` | TensorBoard on port 6006 |

The run is reboot-safe: the service restarts itself and resumes from `logs/pipeline/state.json` and the last
checkpoint.

## 4. Watch it

```bash
tail -f logs/pipeline/pipeline.log
```

```bash
$PY train/run_pipeline.py status
```

```bash
journalctl --user -u xt-e2e -f
```

```bash
systemctl --user list-units --type=service --all 'xt-*'
```

TensorBoard: `http://<host>:6006`. Tags worth watching:

| tag | meaning |
|---|---|
| `Train/critic_warmup` | 1 while the actor is frozen after a new reward term |
| `Train/new_term_scale/*` | ramp of a new reward term |
| `Train/drift_unlocked` | heading / lateral drift terms switched on |
| `Train/rnn_zero_state_frac` | share of resets that start from zero memory (~0.07) |
| `Curriculum/terrain_levels/ramp_deg` | mean ramp angle the ramp robots train on (S0 up to 15°, S1+ up to 33°) |
| `Policy/mean_std` | must end below 0.3 after S7 |
| `Loss/value` | value loss |

Each gate (every 500 iterations) writes `logs/pipeline/<stage>/gates/<N>/`:

| file | what |
|---|---|
| `gate.json` | summary |
| `export/final.pt` | exported policy |
| `audit/` | deployability audit |
| `speedprobe.json` | flat speed 4 / 5.5 / 6 / 6.5 / 7 m/s at 0 / 10 kg |
| `slope/` | slope battery (`deploy_audit --slopes`: 15–33°, 0 / 10 kg, hold / up / down / traverse / sideways) |
| `runup.json` | real ramp with a run-up: 15 / 25 / 30° at 2 / 4 / 7 m/s |
| `slope_train.json` | in-training slope replay: exposure and uphill achievement by angle |
| `torque.json` | sustained thigh torque |
| `com_height.json` | COM-height probe |
| `terrain.json` | 72-run broad Terrain.py screen |

## 5. Stop, resume, change

Clean stop at the next poll:

```bash
touch logs/pipeline/STOP
```

Resume after a stop. The tests passed at the first start, so `--skip-tests` is fine here:

```bash
rm logs/pipeline/STOP
```

```bash
train/launch.sh --skip-tests
```

Hard stop (only for your own run):

```bash
systemctl --user stop xt-e2e
```

Code or config changes:

- Python loads the code at process start. A code change needs a restart **right after a checkpoint**
  (`save_interval` 100), never during a stage-end selection.
- Change training only at a stage boundary, through `configs/pipeline.yaml`.
- Log every change as a `[decision]` line (see `docs/handover/e2e_live/COMMANDS.md`).
- Never edit `train/launch.sh` while a unit runs it.

### Adaptive stage length (S0-S4)

`plateau` in `configs/pipeline.yaml`: a stage is promoted early when its gates and reward stop improving (after at
least half its cap), and its cap grows by 500 (up to +50 %) only while it is still improving strongly. Every stage's
end iteration, reason, final cap, selected checkpoint and each decision are written to `configs/stage_log.yaml`.

## 6. What the run produces

`final` compares the S5 winner with the S7 winner on fresh seeds 300–495: broad Terrain.py, the slope screen, 40 ms
latency, the speed probe and the mean action std.

- **S7 ships** if its std is below 0.3 and it is not significantly worse than S5 (Wilson intervals). Its forward
  clamp is the fastest of 5.5 / 6.0 / 6.5 / 7.0 that does not fall in the speed probe at that command and keeps the
  fresh-seed broad falls not significantly worse.
- **Otherwise the run stops** with `logs/pipeline/final/decision.json` and waits for a user decision. Nothing is
  exported in that case.

When S7 ships, `final` writes:

| path | what |
|---|---|
| `final.pt`, `deploy.yaml` (repo root) | stateful LSTM TorchScript (see `runners/README.md`) |
| `submission/` | same files + `final_weights.pt`, `agent.yaml`, `MODEL_CARD.md` |
| `logs/eval/EVALUATION.md` | audit, speed, latency sweep, starter eval, fresh-seed results |

Check the export:

```bash
$PY runners/policy.py final.pt
```

```bash
$PY scripts/export_final.py --check final.pt
```

Evaluate it by hand: 288 broad runs, then the slope screen:

```bash
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models final.pt --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 --workers 8 --out logs/eval/broad288.json
```

```bash
OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy final.pt --slopes --workers 8 --actuator-model xterra2026 --out logs/eval/slope
```

```bash
OMP_NUM_THREADS=1 $PY train/eval/ramp_runup_probe.py final.pt --angles 15 25 30 --cmds 2 4 cap --payloads 0 10 --workers 8 --out logs/eval/runup.json
```

Watch a policy on a ramp yourself (GUI, keyboard): `$PY train/eval/slope_view.py --policy final.pt --slope-deg 30`.

## 7. Rules (binding; full list in `CLAUDE.md`)

- At most 2 GPU trainings at once.
- At most ~10 CPU simulation workers in total.
- `OMP_NUM_THREADS=1` for simulation workers.
- Never stop someone else's job.
- Never modify `third_party/xterra_ultimate_test/`.
- No URDF/MJCF, PD gain, I/O, stance or posture changes.
- Constants come only from `dhav1w_constants.py`.
- Do not commit `logs/him_rsl_rl/` (raw checkpoints). Do commit `logs/pipeline/` (the curated record) when the user
  asks.
