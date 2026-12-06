# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped. It runs at 50 Hz: 360-d
input (6 x 60 history of joint states and IMU, the provided layout, `deploy.yaml`), 16-d output (12 leg position
targets, 4 wheel velocity targets). `final.pt` is trained end to end from iteration 0 by one command
(`python train/run_all.py`).

**final.pt** = step 19 **C75** model_1100 (mean action std 0.25, chosen automatically; `logs/eval/EVALUATION.md`, `submission/MODEL_CARD.md`), the action-std convergence of the model below. Its start: step 18 **FT1** model_300: the robustness fine-tune of S75_300 (GPU3 search, round 1, member m1:
reward group G1 attitude / CG x1.4, frozen forces, cap 7.0; [docs/finetune/FT1.md](docs/finetune/FT1.md)). Mean action
std 1.82; step 19 **C75** (action-std convergence of FT1_300 to std 0.25, method B; organisers' guideline < 0.3) is
wired into `train/run_all.py` and replaces it as final.pt once trained and selected
([docs/convergence/ACTION_STD_CONVERGENCE.md](docs/convergence/ACTION_STD_CONVERGENCE.md) section 9). TorchScript of: zero-command wheel lock,
heading hold (gain 2.0, yaw integrated from the gyro, only while moving with a zero yaw command), command clamp to the
trained range (vx -1.5..7.0 m/s, vy +-1.0 m/s, wz +-1.5 rad/s), lateral-acceleration envelope (|wz| <= 2.943 / |vx|)
and the actor (MLP 360-512-256-128-16, ELU). Card: `submission/MODEL_CARD.md`; logs and stage names: [logs/README.md](logs/README.md).

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | the policy (TorchScript), loadable by `runners/` |
| `runners/` | `policy.py` (architecture and loader), `run_policy.py` (50 Hz inference loop, observation builder from `deploy.yaml`) |
| `train/`, `configs/` | `train/run_all.py` (the whole curriculum, one command), `train/run_pipeline.py` (stages S0-S4V), `train/branches/launch_speedlane.sh` (stages S5A-S75), `train/branches/launch_finetune.sh` (FT1), `train/branches/launch_conv2.sh` (C75), `scripts/mjlab/train.py` (PPO); environment, reward, curriculum and domain-randomisation code in `xterra_loco/`; every value in `configs/pipeline.yaml` and `configs/branches/<STAGE>.yaml`; seeds in the configs and `train/run_all.py` (42; FT1 3001) |
| `logs/` | `pipeline/<S0..S4V>/`, `speed6/<08_S5A..17_S75>/`, `finetune/FT1/` and `convergence/C75/`: every training run of the path (TensorBoard events, resolved params, console log, the checkpoint the next stage started from), gates and evaluations; `tensorboard/curriculum/`: **one continuous TensorBoard run from S0 iteration 0 to FT1 model_300 (iteration 20 212)**; `eval/`: speed, CoT, push recovery, payload of `final.pt`; `run_all.log`; **`README.md`: old -> new stage names and where every log is**. Runs off the path: `discarded_logs/` (not tracked) |
| `submission/` | `final.pt`, `deploy.yaml` (copies of the root files), `final_weights.pt` (the training checkpoint), `agent.yaml`, `MODEL_CARD.md` |
| `report/`, `presentation/` | technical report (source) and novelty presentation |
| `docs/` | curriculum design notes for S0-S4V and S5A-S75, `docs/finetune/` for FT1, `docs/convergence/ACTION_STD_CONVERGENCE.md` (action-std convergence methods A and B, end to end); `docs/handover/`: the design notes the configs and code cite (slopes, speed, self-collision, std convergence, training guide) |
| `tests/` | `pytest tests/` (constants, motor law, environment, pipeline, export, runner) |
| `third_party/xterra_ultimate_test/` | the team's Terrain.py stress test, vendored (commit 6f3d298) with one recorded patch: the 35 rad/s wheels (`PINNED_COMMIT`) |

## Setup

```bash
conda create -n dhav python=3.12 && conda activate dhav
pip install -e . && pip install -r requirements.txt      # mjlab 1.5.3, rsl_rl, torch (CUDA)
OMP_NUM_THREADS=1 python -m pytest -q tests/              # CPU tests
```

## Training: one command (from iteration 0 to final.pt)

```bash
python train/run_all.py --dry          # the plan and which steps are already done
python train/run_all.py --from-zero    # move existing outputs aside, then train everything (~1.5 days, 1 GPU)
python train/run_all.py                # resume: finished steps are skipped
python train/run_all.py --export       # + logs/eval/EVALUATION.md and the export of C75 to final.pt / deploy.yaml / submission/
python train/run_all.py --export --export-stage FT1   # the same for FT1 (the current final.pt)
```

The curriculum. Each step warm-starts from the previous step's checkpoint (actor + critic; command and
domain-randomisation curriculum and terrain levels carried; optimizer and iteration counter reset); from S5A on each
stage also has a KL anchor to an earlier checkpoint. Stage names (old -> new) and log locations: `logs/README.md`.

| # | stage | iterations trained | checkpoint used next | what it adds |
|---|---|---|---|---|
| 0-7 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | ~26 500 | S0 6000, S1 500, S2 1500, S3 1500, S4 1500, S4S 1000, S4T 1500, S4V 3000 | foundation, speed to the wheel limit, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)) |
| 8 | S5A | 400 | 399 | dash episodes + speed lane (cap 6.5) |
| 9 | S5P | 400 | 399 | payload-aware critic (critic only) |
| 10 | S6 | 201 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | S7 | 400 | 399 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | S8 | 400 | 399 | sustained-torque / thigh-drive weights retuned |
| 13 | SX | 400 | 399 | tall boxes on all box columns, KL anchor 0.3 to S8 at every command |
| 14 | SW1 | 500 | 300 | 35 rad/s wheels from here: per-robot wheel top speed 35 -> U(33, 35) rad/s over 300 it, half the robots through wheel damping, half through the motor's no-load speed; reward / command gates moved from 3.01 to 2.924 m/s; KL anchor 0.2 to SX |
| 15 | SW2 | 400 | 300 | [33, 35] rad/s from step 0, speed / thermal polish, cap 6.5, KL anchor 0.25 to SW1 |
| 16 | S70 | 300 | 299 | the SW2 setup at cap 7.0 ([docs/speed6/REPRODUCE_SX_TO_S75.md](docs/speed6/REPRODUCE_SX_TO_S75.md)) |
| 17 | S75 | 500 | 300 | the S70 setup at cap 7.5, KL anchor 0.25 to S70 (same doc) |
| 18 | FT1 | 501 | 300 = final.pt | robustness fine-tune of S75_300 (GPU3 search round 1, member m1): reward group G1 (attitude / CG) x1.4, force ranges frozen at S4V's, wheels weighted toward 35 rad/s, cap 7.0, KL anchor 0.15 to S75_300 at every command, seed 3001 ([docs/finetune/FT1.md](docs/finetune/FT1.md)) |
| 19 | C75 | 1200 | chosen automatically among 1000 / 1100 / 1199 = final.pt | action-std convergence of FT1_300, method B: std geometric 1.82 -> 0.25 over 1000 it, frozen, held to 1199; KL anchor 0.3 to FT1_300 scaled by the current std; the removed policy noise put into the environment; entropy 0; FT1's environment, cap 7.0, seed 42; evaluation battery on the start + each candidate, vetoes against FT1_300 ([docs/convergence/ACTION_STD_CONVERGENCE.md](docs/convergence/ACTION_STD_CONVERGENCE.md)); model_1100 chosen |

Stages S0-SX train on the earlier 40 rad/s wheels (`XT_WHEEL_ERA=w40`, set by `run_all.py`), SW1 onwards on the
organisers' 33-35 rad/s wheels. Stages 8-13: [docs/speed6/SPEED6_REBUILD.md](docs/speed6/SPEED6_REBUILD.md).
TensorBoard of the whole path: `tensorboard --logdir logs/tensorboard` (run `curriculum`; `Pipeline/stage` marks the
stages; rebuilt by `python train/branches/tb_sync_final.py`). Reproducible = the same procedure from this one command,
not bit-identical (GPU nondeterminism).

## Robot and motor model (all values in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`)

- Leg joints follow the **official XTerra leg curve** from iteration 0: tau(w) = min(38.71, 53.34 - 0.9759 w -
  0.04997 w^2), 0 <= w <= 24.3 rad/s (hip / thigh); knee 2 x tau(2 w); braking = the same curve flipped; motor noise
  and effort scale randomised from S3. Wheels: DC law, 14 N.m, 38.85 rad/s no-load, 35 rad/s actual (3.01 m/s);
  training samples 33-35 rad/s per robot from SW1.
- PD gains, efforts, armature, stance, action scales and the collision model are never changed;
  `tests/test_constants_consistency.py` and `tests/test_motor_law_everywhere.py` enforce it.
- Sim-to-real measures: per-wheel friction 0.15-1.6 re-sampled during episodes; trunk mass / COM randomisation (up to
  ~13 kg added, plus a corner lane of 8-12 kg at a +-7 cm corner, 10-16 cm up); motor / sensor / link-mass / damping
  ADR; pushes, kicks and pulls anywhere on the body; observation noise; tilted-gravity slopes up to 25 deg.

## Evaluation

```bash
python runners/policy.py final.pt && python scripts/export_final.py --check final.pt      # loads, 360 -> 16
# the battery behind logs/eval/EVALUATION.md (Terrain.py screen + fresh seeds + +20 ms delayed screen, speed probe,
# deploy audit with CoT and pushes, slopes, 24 s torque RMS, organiser starter evaluator); writes logs/finetune/FT1/eval/<tag>/
python train/branches/eval_ft.py FT1 FT1_m300 logs/finetune/FT1/selected/model_300.pt --cap 7.0 --workers 12
python train/branches/eval_ft.py FT1 S75_300 logs/speed6/17_S75/selected/model_300.pt --cap 7.0 --workers 12
python train/run_all.py --export                                                        # runs both, writes EVALUATION.md + final.pt
XT_ACT_LAW=xterra2026 python train/eval/terrain_view_xt2026.py --model $PWD/final.pt --gamma 1.0   # watch it (MuJoCo GUI)
```

Results of `final.pt` (simulation; C75 model_1100, the submission battery `train/branches/eval_ft.py`, written by
`python train/run_all.py --export` to `logs/eval/EVALUATION.md`, which also has speed, CoT, push recovery, lateral / yaw
tracking and payload per corner; same seeds as its start FT1_300):

| measure | C75 model_1100 (final.pt) | FT1_300 |
|---|---|---|
| mean action std (organisers: < 0.3) | **0.25** | 1.82 |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 0 kg (speed probe) | 6.04 / 6.45 / 6.67 m/s | 6.04 / 6.41 / 6.67 m/s |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 10 kg | 5.71 / 5.91 / 5.67 m/s | 5.70 / 5.91 / 5.66 m/s |
| Terrain.py broad screen, 10 kg at a corner, random wheel friction (288 + 288 fresh runs) | 18 + 12 = 30 falls | 18 + 18 = 36 falls |
| the same screen, every sensor 20 ms late (288 runs) | 100 falls | 110 falls |
| slope battery 15-25 deg | 0 / 72 falls | 0 / 72 falls |
| deploy audit | 277 / 307 checks | 275 / 307 checks |

## Novelty: the centre-of-gravity bound on the stroking gait

Above the wheels' rolling limit (3.01 m/s) the extra speed comes from leg strokes on driven wheels. Strokes need leg
freedom, which lets the body's mass swing off its support. Three reward terms bound the whole-robot COM ground
projection against the four-wheel axle rectangle: quadratic outside a 7 cm circle around its centre, linear in the
offset rate, and a large penalty outside the rectangle. Formulation:
`xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` (`cg_guard`) and the technical report.

## Sources and licences

Every public paper, codebase and model used is listed with its licence in `licenses/README.md` and in the technical
report. The provided URDF / MJCF and starter code are xTerra's and are not redistributed.
