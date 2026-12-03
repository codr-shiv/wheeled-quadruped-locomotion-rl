# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped. It runs at 50 Hz: 360-d
input (6 x 60 history of joint states and IMU, the provided layout), 16-d output (12 leg position targets, 4 wheel
velocity targets). `final.pt` is trained end to end from iteration 0 by one command (`train/run_all.py --skip-std` for the current final.pt).

**Wheel hardware change (xTerra, 2026-12-03):** the wheels' actual top speed is now **33-35 rad/s** (was 40), i.e.
a rolling limit of 2.84-3.01 m/s instead of 3.44. The policy was adapted by fine-tuning X2 model_399 for 500 iterations
while lowering each simulated robot's wheel top speed a little every iteration, from 40 to U(32.5, 35.5) rad/s
(step 14 below).

**final.pt** = wheel34 model_400 (X2 model_399 adapted to 33-35 rad/s wheels; the action-std reduction for the new
wheels is the next step and is **not applied yet**: mean action std 1.60), wrapped with a zero-command wheel lock, a
**heading hold** (gain 2.0, yaw integrated from the gyro; active only while moving with a zero yaw command) and a
command clamp to the trained range (vx -1.5..7.0 m/s, vy ±1.0 m/s, wz ±1.5 rad/s). On 34 rad/s wheels: flat speed at
cmd 6.0 / 6.5 / 7.0 m/s 5.80 / 5.84 / 5.32 m/s (0 kg), 4.56 / 4.17 / 3.90 m/s (10 kg; 5.15 at cmd 5.5); Terrain.py broad
screen (10 kg at the four corners, random per-wheel friction) **1/288 falls** (X2 model_399 on the old 40 rad/s wheels:
5/288); slope battery 15-33° 0/120 falls; deploy audit 279/307 (X2: 276/307); 0 self-contacts. Full evaluation:
[logs/eval/EVALUATION.md](logs/eval/EVALUATION.md); card: [submission/MODEL_CARD.md](submission/MODEL_CARD.md).

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | the policy (TorchScript: zero-command wheel lock + heading hold (gain 2.0) + command clamp (vx -1.5..7.0, vy ±1.0, wz ±1.5 m/s, rad/s) + lateral-acceleration envelope + actor), loadable by `runners/` |
| `runners/` | `policy.py` (architecture MLP 360-512-256-128-16, ELU, loader), `run_policy.py` (50 Hz inference loop, observation builder from `deploy.yaml`) |
| `train/`, `configs/` | training: `train/run_all.py` (the whole curriculum), `train/run_pipeline.py` (stages S0-S4V), `train/branches/launch_speedlane.sh` / `launch_conv2.sh` (speed-6 stages, std reduction), `scripts/mjlab/train.py` (PPO); environment, reward, curriculum and domain-randomisation code in `xterra_loco/`; every value in `configs/pipeline.yaml` and `configs/branches/speed6_*.yaml`; seeds in the configs / `run_all.py` |
| `logs/` | `pipeline/<S0..S4V>/` and `speed6/<08..14>/` (14 = wheel34; its checkpoint selection in `speed6/eval_wheel34/`): every training run of the path (TensorBoard events, resolved params, console log, the checkpoint the next stage started from), gates and evaluations; `tensorboard/curriculum/`: **one continuous TensorBoard run from S0 iteration 0 to wheel34 model_400**; `eval/`: speed, CoT, push recovery, payload of `final.pt` |
| `report/` | technical report (`team8914_technical_report.pdf`; source in `report/`) |
| `presentation/` | novelty presentation (`team8914_novelty_presentation.pdf`) |
| `submission/` | `final.pt`, `deploy.yaml`, `agent.yaml`, `final_weights.pt`, `MODEL_CARD.md` (copies of the shipped policy) |
| `tests/` | `pytest tests/` (constants, motor law, environment, pipeline, export) |
| `third_party/xterra_ultimate_test/` | the team's Terrain.py stress test, vendored unmodified (commit 6f3d298) |
| `delete.md` | code files found unused (not deleted) |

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
python train/run_all.py --skip-std     # the current final.pt: up to wheel34 model_400, evaluation, export (no std step)
```

The curriculum (each step warm-starts from the previous step's selected checkpoint):

| # | stage | iterations | what it adds |
|---|---|---|---|
| 0-7 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | ~26 000 | foundation, speed to 3.44 m/s, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)); S4V selected model_3000 |
| 8 | A2 | 400 | dash episodes + speed lane (cap 6.5) |
| 9 | P | 400 | payload-aware critic |
| 10 | stage1 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | stage2 | 400 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | stage4 | 400 | sustained-torque / thigh-drive weights retuned |
| 13 | X2 | 400 | stage 5 (tall boxes on all box columns), KL anchor 0.3 to stage4 at every command |
| 14 | wheel34 | 500 | wheels 33-35 rad/s: per-robot wheel top speed lowered 40 -> U(32.5, 35.5) rad/s over 300 it, then held; half the robots through wheel damping, half through the motor's no-load speed (both exact at the sampled speed); every 3.44 m/s reward / command gate moved with it to 2.924 m/s; KL anchor 0.2 to X2 at every command. model_400 selected among 300 / 400 / 499 by a rule written before the results (fewest Terrain.py falls, then audit, then speed) ([docs/handover/e2e_live/WHEEL34.md](docs/handover/e2e_live/WHEEL34.md)) |
| 15 | std reduction | (next) | action std 1.60 -> < 0.3 on the new wheels (`train/run_all.py` without `--skip-std`); not run yet |

Stages 8-13: [docs/speed6/SPEED6_REBUILD.md](docs/speed6/SPEED6_REBUILD.md). TensorBoard of the whole path:
`tensorboard --logdir logs/tensorboard` (run `curriculum`; `Pipeline/stage` marks the stages; rebuilt by
`python train/branches/tb_sync_final.py`).

## Robot and motor model (all values in `dhav1w_constants.py`)

- Leg joints follow the **official XTerra leg curve** from iteration 0: tau(w) = min(38.71, 53.34 - 0.9759 w -
  0.04997 w^2), 0 <= w <= 24.3 rad/s (hip / thigh); knee 2 x tau(2 w); braking = the same curve flipped (Review Meet
  1); motor noise and effort scale randomised in S3. Wheels: DC law, 14 N.m, 45 rad/s no-load; actual top speed 33-35 rad/s
  (organisers, 2026-12-03), modelled in step 14 and in evaluation (`XT_WHEEL_W`, `scripts/_wheel_limit.py`).
- PD gains, efforts, armature, stance, action scales and the collision model (conaffinity 1, wheel condim 6,
  solimp width 0.001, as the evaluation MJCF) are never changed; `tests/test_constants_consistency.py` enforces it.

## Evaluation

```bash
python runners/policy.py final.pt && python scripts/export_final.py --check final.pt      # loads, 360 -> 16
# every command below runs on 34 rad/s wheels with XT_WHEEL_W=34 (XT_WHEEL_MODE=damping | vnl); unset = 40 rad/s
XT_WHEEL_W=34 python train/branches/eval_wheel34.py logs/speed6/14_wheel34/selected/model_400.pt final --seeds 96 --slopes
XT_WHEEL_W=34 XT_ACT_LAW=xterra2026 python train/eval/terrain_broad.py --models final.pt --scen cruise55 stopgo steer4 \
    --seeds 96 --seed0 200 --workers 8 --out broad.json                                     # 288 Terrain.py runs
XT_WHEEL_W=34 python scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --out audit/  # deployability audit
XT_WHEEL_W=34 python train/eval/terrain_view_xt2026.py --model $PWD/final.pt --gamma 1.0                  # watch it (MuJoCo GUI)
```

Results of `final.pt`: [logs/eval/EVALUATION.md](logs/eval/EVALUATION.md).

## Novelty: the centre-of-gravity bound on the stroking gait

Above the 3.44 m/s wheel limit the extra speed comes from leg strokes on driven wheels, which no published RL
controller does. Strokes need leg freedom, which lets the body's mass swing off its support. Three reward terms bound
the whole-robot COM ground projection against the four-wheel axle rectangle: quadratic outside a 7 cm circle around
its centre, linear in the offset rate, and a large penalty outside the rectangle. In the earlier lineage this cut the
COM offset at a 5 m/s command from 29.6 to 4.5 cm. Formulation and evidence:
`xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` (`cg_guard`) and the technical report.

## Sources and licences

Every public paper, codebase and model used is listed with its licence in `licenses/README.md` and in the technical
report. The provided URDF / MJCF and starter code are xTerra's and are not redistributed.
