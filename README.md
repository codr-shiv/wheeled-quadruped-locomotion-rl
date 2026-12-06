# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped, trained with PPO in MuJoCo
(mjlab + rsl_rl). It runs at 50 Hz:

- **input:** 360-d, a 6 x 60 history of the command, IMU and joint states, laid out as `deploy.yaml` describes;
- **output:** 16-d, 12 leg position targets + 4 wheel velocity targets.

**`final.pt`** = step 19, **C75** `model_1000`. C75 is the action-std convergence (method A) of FT1 `model_300`.
FT1 is the robustness fine-tune of S75, the last stage of the speed / wheel-limit curriculum. The mean action std is
**0.25** on every action dimension (organisers' guideline: < 0.3; FT1: 1.82).

`final.pt` is a TorchScript module. In order, it applies:

1. a zero-command wheel lock;
2. a heading hold (gain 2.0; yaw integrated from the gyro; active only while moving with a zero yaw command);
3. a command clamp to the trained range: vx -1.5..7.0 m/s, vy +-1.0 m/s, wz +-1.5 rad/s;
4. a lateral-acceleration envelope, |wz| <= 2.943 / |vx|;
5. the actor: an MLP 360-512-256-128-16 with ELU activations.

The heading hold is the only state. It resets on its own at an episode-start observation.

Model card: `submission/MODEL_CARD.md`. Stage names and log locations: [logs/README.md](logs/README.md).

## Repository layout

| path | contents |
|---|---|
| `final.pt`, `deploy.yaml` | the policy (TorchScript) and its observation / action contract |
| `runners/` | `policy.py` (architecture + loader, no other repo code needed), `run_policy.py` (`PolicyRunner`, the 50 Hz loop and observation builder) |
| `train/run_all.py` | **the one command for the whole curriculum**, iteration 0 -> `final.pt` |
| `train/run_pipeline.py` | stages S0-S4V only (step 1 of `run_all.py`) |
| `train/branches/` | `launch_speedlane.sh` (S5A-S75), `launch_finetune.sh` (FT1), `launch_convergence.sh` (C75), `eval_ft.py` (submission evaluation battery), `eval_speed6.py` (S4V gate), `tb_sync_final.py` (continuous TensorBoard run) |
| `train/eval/` | probes and headless stress tests (Terrain.py screens, speed probe, torque RMS, viewers) |
| `configs/` | `pipeline.yaml` (S0-S4V, every value), `branches/<STAGE>.yaml` (S5A onward) |
| `scripts/mjlab/train.py` | the PPO training entry point every stage launches |
| `scripts/` | `export_deploy.py` (checkpoint -> `final.pt` + `deploy.yaml`), `export_final.py --check`, `deploy_audit.py`, organiser starter evaluator (`eval_policy_dhav1w.py`, `eval_hs_dhav1w.sh`), `sim2sim_mujoco_dhav1w.py` |
| `xterra_loco/` | the environment, rewards, curriculum, domain randomisation, robot constants, PPO extensions (KL anchor, std schedule) |
| `logs/` | every training run on the path (TensorBoard, resolved params, console logs, the checkpoint each next stage started from), gates and evaluations |
| `submission/` | `final.pt`, `deploy.yaml` (copies of the root files), `final_weights.pt` (C75 `model_1000`, the training checkpoint), `agent.yaml`, `MODEL_CARD.md` |
| `docs/` | design notes the configs and code cite: `CURRICULUM_S0_S4V.md` (S0-S4V), `speed6/` (S5A-S75), `finetune/` (FT1 and the robustness search method it came from), `convergence/` (C75, action-std convergence methods A and B), `handover/` (training guide, slope / speed / self-collision / std-convergence notes) |
| `report/team8914_technical_report.pdf` | technical report: findings, experiments, ablations, training setup, timeline, sources and licences |
| `tests/` | CPU test suite |
| `third_party/xterra_ultimate_test/` | the team's Terrain.py stress test, vendored (commit 6f3d298, one recorded patch: the 35 rad/s wheels, see `PINNED_COMMIT`) |

## Setup

Tested on Linux with Python 3.12.13, CUDA 12.8 and one RTX 4090 (24 GB).

```bash
conda create -n dhav python=3.12
conda activate dhav
```

Install torch from the PyTorch index for your CUDA version first (https://pytorch.org/get-started/locally/). Then:

```bash
pip install -e .
pip install -r requirements.txt
```

`requirements.txt` pins the known-good set: mujoco 3.10.0, mujoco-warp 3.10.0.3, warp-lang 1.15.0, mjlab 1.5.3,
rsl-rl-lib 5.4.0, torch 2.13.0. If you hit an import error or a behaviour difference you cannot explain, pin to these
versions first. pytest is in the `dev` extra (`pip install -e ".[dev]"`) or install it with `pip install pytest`.

Check the install:

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/
```

```bash
python runners/policy.py final.pt
```

The first runs the CPU test suite. The second should print `[OK] final.pt: obs 360 -> action (1, 16)`.

**Run everything from the repository root, with the `dhav` env's Python.** Notes:

- Every script puts this repository first on `sys.path`. An editable `xterra_loco` install that points at another
  checkout cannot shadow this one; `tests/test_self_contained.py` checks this.
- The `train/branches/launch_*.sh` launchers run training with `$XT_PYTHON`, or with `python` on `PATH` if it is
  unset. `train/run_all.py` sets `XT_PYTHON` to its own interpreter, so running `run_all.py` with the `dhav` env's
  Python is enough. To run a launcher by hand, activate the env first.
- No file outside `logs/` names a path of one machine; `tests/test_self_contained.py` checks this, and that
  `final.pt` carries no TorchScript debug info (which would hold the exporting machine's source paths).

## Reproducing final.pt

### Is `train/run_pipeline.py` enough? No.

`python train/run_pipeline.py run` alone does **not** reproduce `final.pt`:

1. **It covers 8 of the 20 stages.** It trains S0 -> S4V only (`configs/pipeline.yaml`). It never runs S5A..S75,
   FT1 or C75, and `final.pt` is C75 `model_1000`.
2. **Its own `final` step targets an earlier submission.** After S4V, `run` calls `final`. That step compares S4V
   exports at forward clamps of 5.5 / 6.0 / 6.5 m/s against a `baselines/best_s2` policy, which is not in this
   repository. In the original run (`logs/pipeline/pipeline.log`) it picked `S4V@5.50`. That is not the submitted
   policy. If it runs, it may write that S4V export to `./final.pt` and `submission/`.
3. **It defaults to the wrong wheels for these stages.** S0..SX were trained on the earlier 40 rad/s wheel plant
   (`XT_WHEEL_ERA=w40`). Without that variable, the code defaults to the organisers' 35 rad/s wheels (`w35`).
   `run_all.py` sets `w40` for the pipeline; a bare `run_pipeline.py run`, or `train/launch.sh`, does not.

`train/run_all.py` drives the whole path. It calls `run_pipeline.py run` as its step 1 with `XT_WHEEL_ERA=w40`. It
then continues from S4V's selected checkpoint (`logs/pipeline/S4V/selected/model_3000.pt`). Its step 1 only checks
that this checkpoint exists, so the pipeline's own `final` step does not affect the result. `run_all.py --export`
writes the real `final.pt` at the end.

### The one command

```bash
python train/run_all.py --dry
```

```bash
python train/run_all.py --from-zero
```

```bash
python train/run_all.py --export
```

| command | what it does |
|---|---|
| `--dry` | prints the plan and which steps are already done (on this branch: all training done) |
| `--from-zero` | moves `logs/{pipeline,speed6,finetune,convergence,eval,tensorboard,him_rsl_rl}` to `logs/_previous_<timestamp>/`, then trains everything (~1.5 days on one GPU) |
| (no flag) | resumes: every step whose selected checkpoint exists is skipped |
| `--export` | also runs the evaluation battery of C75 and its start checkpoint FT1_300, writes `logs/eval/EVALUATION.md`, exports to `final.pt` / `deploy.yaml` (root and `submission/`), copies `final_weights.pt` + `agent.yaml`, and checks the result |

Every run of `run_all.py` also rebuilds the continuous TensorBoard run (`train/branches/tb_sync_final.py`) and appends
to `logs/run_all.log`.

The result is the same procedure, not a bit-identical `final.pt`: GPU training is nondeterministic. Nothing is picked
by hand. Every stage's settings and the checkpoint carried forward are fixed in `run_all.py` (`CHAIN`, `FT`, `CONV`)
and the configs.

### What the command runs

Each stage warm-starts from the previous stage's selected checkpoint: actor and critic, with the command and
domain-randomisation curriculum and terrain levels carried. The optimizer and iteration counter are reset. From S2 on,
each stage also has a KL anchor to an earlier checkpoint. Seeds: 42, except FT1 (3001).

| step | stages | script | config | output |
|---|---|---|---|---|
| 1 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (~26 500 it) | `train/run_pipeline.py run` | `configs/pipeline.yaml` | `logs/pipeline/<stage>/` |
| 2 | S5A -> S5P -> S6 -> S7 -> S8 -> SX -> SW1 -> SW2 -> S70 -> S75 | `train/branches/launch_speedlane.sh` | `configs/branches/<STAGE>.yaml` (S70 and S75 use `SW2.yaml`) | `logs/speed6/<NN>_<STAGE>/` |
| 3 | FT1 | `train/branches/launch_finetune.sh` | `configs/branches/FT1.yaml` | `logs/finetune/FT1/` |
| 4 | C75, then its S4V gate | `train/branches/launch_convergence.sh`, `train/branches/eval_speed6.py` | `configs/branches/FT1.yaml` | `logs/convergence/C75/` |
| 5 (`--export`) | evaluation battery + export | `train/branches/eval_ft.py`, `scripts/export_deploy.py` | | `logs/eval/`, `final.pt`, `submission/` |

| # | stage | iterations | checkpoint used next | what it adds |
|---|---|---|---|---|
| 0-7 | S0 .. S4V | ~26 500 | S0 6000, S1 500, S2 1500, S3 1500, S4 1500, S4S 1000, S4T 1500, S4V 3000 | foundation, speed to the wheel limit, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)) |
| 8 | S5A | 400 | 399 | dash episodes + speed lane (cap 6.5) |
| 9 | S5P | 400 | 399 | payload-aware critic (critic only) |
| 10 | S6 | 201 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | S7 | 400 | 399 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | S8 | 400 | 399 | sustained-torque / thigh-drive weights retuned |
| 13 | SX | 400 | 399 | tall boxes on all box columns, KL anchor 0.3 to S8 at every command |
| 14 | SW1 | 500 | 300 | the 35 rad/s wheels from here (per-robot top speed 35 -> U(33, 35) rad/s), reward / command gates at 2.924 m/s, KL anchor 0.2 to SX |
| 15 | SW2 | 400 | 300 | [33, 35] rad/s from step 0, speed / thermal polish, cap 6.5, KL anchor 0.25 to SW1 |
| 16 | S70 | 300 | 299 | the SW2 setup at cap 7.0 ([docs/speed6/REPRODUCE_SX_TO_S75.md](docs/speed6/REPRODUCE_SX_TO_S75.md)) |
| 17 | S75 | 500 | 300 | the S70 setup at cap 7.5, KL anchor 0.25 to S70 |
| 18 | FT1 | 501 | 300 | robustness fine-tune of S75_300: reward group G1 (attitude / CG) x1.4, force ranges frozen at S4V's, wheels weighted toward 35 rad/s, cap 7.0, KL anchor 0.15 to S75_300, seed 3001 ([docs/finetune/FT1.md](docs/finetune/FT1.md)) |
| 19 | C75 | 1200 | **1000 = final.pt** | action-std convergence of FT1_300, method A: std geometric to 0.25 over 1000 it (held to 1200), KL anchor beta 3.0 to FT1_300 scaled by the current std, the removed policy noise put back into the environment, entropy 0, FT1's environment, seed 42 (~50 min) ([docs/convergence/C75.md](docs/convergence/C75.md)) |

Stages 8-13: [docs/speed6/SPEED6_REBUILD.md](docs/speed6/SPEED6_REBUILD.md). S0..SX train on the 40 rad/s wheels and
SW1 onward on the organisers' 33-35 rad/s wheels; `run_all.py` sets `XT_WHEEL_ERA` per step.

### Running one stage by hand

`run_all.py` is the supported path, because it also copies each finished run into its `logs/` folder (`selected/`,
`runs/`, `train.log`), and the next stage reads from there. To rerun the last two stages alone on the committed
checkpoints, use the same arguments `run_all.py` passes.

FT1:

```bash
XT_WHEEL_ERA=w35 bash train/branches/launch_finetune.sh FT1 configs/branches/FT1.yaml \
  logs/speed6/17_S75/selected/model_300.pt 0.15 501 7 logs/speed6/17_S75/selected/model_300.pt 3001
```

C75:

```bash
bash train/branches/launch_convergence.sh C75 configs/branches/FT1.yaml logs/finetune/FT1/selected/model_300.pt \
  3 1200 7 42 0.25 1000 1 > logs/convergence/C75.train.log 2>&1
```

Arguments:

- `launch_finetune.sh <run> <config> <anchor ckpt> <beta> <iters> <cap> <warm ckpt> <seed>`
- `launch_convergence.sh <run> <config> <start ckpt> <beta> <iters> <cap> <seed> <std target> <anneal iters> <perturb>`
- `launch_speedlane.sh <run> <config> <anchor ckpt> <beta> <anchor cmd max> <iters> <cap> <warm ckpt> [seed]`

Raw runs land in `logs/him_rsl_rl/mjlab/e2e/dhav1w/<timestamp>_<run>/`, which is not tracked.

### Specific instructions

- **Hardware:** every stage trains 4096 robots on `cuda:0`. The gates and evaluations run headless MuJoCo on CPU.
  Simulation workers are capped at 12 (`gates.workers`), because 50 workers once froze the training PC.
- **Long runs:** the full curriculum takes about 1.5 days. Run it so that it survives the terminal closing (`tmux`,
  `nohup`, ...). `train/launch.sh` installs a systemd user service, but it runs only `train/run_pipeline.py run`
  (steps 0-7) and does not set `XT_WHEEL_ERA=w40`. Don't use it to reproduce the submission.
- **Stopping the pipeline (S0-S4V):** run `touch logs/pipeline/STOP` to end it cleanly after the current checkpoint.
  Delete the file before resuming. The pipeline resumes from `logs/pipeline/state.json` and retries a crashed trainer
  up to 5 times. `python train/run_pipeline.py status` shows where it is.
- **A crashed stage from S5A on:** the launchers refuse to start a run whose folder
  `logs/him_rsl_rl/mjlab/e2e/dhav1w/*_<RUN>` already exists. They exit 0, and `run_all.py` then stops with
  "no model_N.pt". Move the partial run folder aside before rerunning `run_all.py`.
- **`--from-zero` moves committed logs.** The moved folders include tracked files, so `git status` shows them as
  deleted until the new run writes them again.
- **Never change PD gains, efforts, armature, stance, action scales or the collision model.** The leg joints use the
  official XTerra curve from iteration 0. `tests/test_constants_consistency.py` and
  `tests/test_motor_law_everywhere.py` enforce this. All robot values are in
  `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`.
- **`XT_*` environment variables configure the stages.** The env configs read them at import time: `XT_E2E_CONFIG`,
  `XT_E2E_CAP`, `XT_E2E_CARRIED`, `XT_WHEEL_ERA`, `XT_ANCHOR_*`, `XT_STD_ANNEAL`, ... The launchers set them, and the
  FT / convergence launchers unset every other `XT_*` switch, so a stale shell cannot change those runs. Each run
  records its resolved values in `runs/<run>/params/` (and S0-S4V also in `stage_env.json`).

## Evaluation

### Quick checks of final.pt

```bash
python runners/policy.py final.pt
```

```bash
python scripts/export_final.py --check final.pt
```

Use the policy on the robot side (no simulator code):

```python
from runners.run_policy import PolicyRunner
r = PolicyRunner("final.pt", "deploy.yaml")
targets = r.step(cmd=(vx, vy, wz), gyro=..., gravity=..., q=..., dq=...)   # every 20 ms -> 16 joint targets
```

### Watch it

This uses the Terrain.py viewer on the official leg curve and needs a display:

```bash
XT_ACT_LAW=xterra2026 python train/eval/terrain_view_xt2026.py --model $PWD/final.pt --gamma 1.0
```

### The submission evaluation battery

The battery covers:

- the Terrain.py broad screen: 288 runs from seed 200 + 288 fresh runs from seed 300, 10 kg at a corner, random
  per-wheel friction;
- the same screen with every sensor reading 20 ms late;
- a flat speed probe at 0 / 10 kg;
- the deploy audit, with CoT and 250 N pushes;
- a slope battery at 15-25 deg;
- 24 s torque RMS;
- the organisers' starter evaluator.

`run_all.py --export` runs it on C75 and on its start checkpoint (same seeds, same export flags), then writes
`logs/eval/EVALUATION.md`. To run it by hand:

```bash
python train/branches/eval_ft.py C75 C75_m1000 logs/convergence/C75/selected/model_1000.pt --cap 7.0 --workers 12
```

```bash
python train/branches/eval_ft.py C75 FT1_300 logs/finetune/FT1/selected/model_300.pt --cap 7.0 --workers 12 --start
```

`--start` marks the comparison checkpoint (no speed probe or organiser evaluator). Results go to
`logs/convergence/C75/eval/<tag>/metrics.json`. Steps whose output exists are skipped.

Other tools:

| tool | use |
|---|---|
| `train/branches/eval_speed6.py <ckpt> <tag>` | the S4V gate (Terrain.py gate screen, speed probe, deploy audit, slopes) |
| `train/run_pipeline.py gate <stage> <ckpt>` | one pipeline gate by hand |
| `scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026` | deployability audit (~300 checks) |
| `train/eval/speed_probe.py` | flat-ground speed and joint speed / torque use at 0 / 10 kg |
| `scripts/eval_hs_dhav1w.sh <ckpt>` | organiser starter evaluator across the command range (`VIEWER=1` to watch, `TERRAIN=1` for the terrain pass) |
| `tensorboard --logdir logs/tensorboard` | run `curriculum`: one continuous run from S0 iteration 0 to C75 `model_1000`; `Pipeline/stage` marks the stages |

### Results (simulation)

`final.pt` = C75 `model_1000`; FT1_300 = the same battery on C75's start checkpoint, same seeds and export flags.
Full tables (speed, CoT, push recovery, lateral / yaw tracking, payload per corner): `logs/eval/EVALUATION.md`, with
its evidence files next to it and in `logs/convergence/C75/eval/`.

| measure | final.pt (C75) | FT1_300 |
|---|---|---|
| mean action std (organisers: < 0.3) | **0.25** | 1.82 |
| Terrain.py broad screen, 10 kg at a corner, random wheel friction (288 + 288 fresh runs) | 17 + 15 falls | 18 + 18 falls |
| the same screen with every sensor reading 20 ms late (288 runs) | 107 falls | 110 falls |
| deploy audit | 275 / 307 checks | 275 / 307 checks |
| slope battery 15-25 deg | 0 / 72 falls | 0 / 72 falls |
| worst 5 s thigh RMS torque | 27.9 N.m | 27.9 N.m |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 0 kg (speed probe) | 6.02 / 6.41 / 6.66 m/s | |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 10 kg | 5.69 / 5.91 / 5.67 m/s | |
| organiser starter evaluator, 0 kg @ 7.0 / 10 kg @ 6.5 m/s | 6.70 / 5.57 m/s | |

## Robot and motor model

- Leg joints follow the **official XTerra leg curve** from iteration 0:
  - tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), for 0 <= w <= 24.3 rad/s (hip / thigh);
  - knee: 2 x tau(2 w);
  - braking: the same curve flipped;
  - motor noise and effort scale randomised from S3.
- Wheels: DC law, 14 N.m, 38.85 rad/s no-load, 35 rad/s actual (3.01 m/s). Training samples 33-35 rad/s per robot
  from SW1.
- Sim-to-real measures:
  - per-wheel friction 0.15-1.6, re-sampled during episodes;
  - trunk mass / COM randomisation: up to ~13 kg added, plus a corner lane of 8-12 kg at a +-7 cm corner, 10-16 cm up;
  - motor / sensor / link-mass / damping ADR;
  - pushes, kicks and pulls anywhere on the body;
  - observation noise;
  - tilted-gravity slopes up to 25 deg.

## Novelty: the centre-of-gravity bound on the stroking gait

Above the wheels' rolling limit (3.01 m/s), the extra speed comes from leg strokes on driven wheels. Strokes need leg
freedom, and that freedom lets the body's mass swing off its support. Three reward terms bound the whole-robot COM
ground projection against the four-wheel axle rectangle:

- a quadratic penalty outside a 7 cm circle around the rectangle's centre;
- a linear penalty on the offset rate;
- a large penalty outside the rectangle.

Formulation: `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` (`cg_guard`) and the technical report
(`report/team8914_technical_report.pdf`).

## Sources and licences

Every public paper, codebase and model used is listed with its licence in `licenses/README.md` and in the technical
report. The provided URDF / MJCF and starter code are xTerra's and are not redistributed.
