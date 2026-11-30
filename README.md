# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped, trained end to end from
iteration 0 by a single scripted pipeline. It runs at 50 Hz: 360-d input (6 x 60 history of joint states and IMU),
16-d output (12 leg position targets, 4 wheel velocity targets). The organisers' starter README (submission contract,
robot notes, leaderboard) is kept at [docs/ORGANISERS_README.md](docs/ORGANISERS_README.md).

> **Status: final.** `final.pt` is the policy the pipeline selected (`train/run_pipeline.py run`, finished
> 2026-11-30 07:43): the network of stage S4's checkpoint 1500 (`logs/pipeline/S4/selected/model_1500.pt`; S5's
> latency steps and S6's speed step were both rejected by their gates, so S4's checkpoint is also the S5 winner),
> exported with a 4.19 m/s forward clamp chosen on fresh seeds. Re-exporting that checkpoint with
> `scripts/export_deploy.py ... --lat-acc 2.943 --vx-max 4.19` gives a policy identical to `final.pt` (max output
> difference 0.0 on 4096 random inputs) and an identical `deploy.yaml`.

## Results (simulation; `logs/eval/EVALUATION.md`, `logs/pipeline/final/decision.json`)

| measure | final.pt |
|---|---|
| falls, Terrain.py fresh seeds 300-495 (576 runs: cruise 5.5 / stop-go / steer, 10 kg corner payload) | **16 / 576** (1.7-4.5 %); best_s2 26 / 576 |
| falls, broad screen seeds 200-295 (288 runs, payload at all four corners, random per-wheel friction) | 9 / 288 |
| mean cruise speed on obstacles | 3.89 m/s (best_s2 3.51) |
| flat top speed, 0 kg / 10 kg | 4.25 / 4.31 m/s |
| deployability audit (22 scenarios: standing, 1-5 m/s, lateral, yaw, 250 N pushes moving and standing, 10 kg corner payload, rough 10 cm) | 281 / 307 checks, no fall in any scenario |
| CoT (mechanical) at 1 / 3 / 4 m/s | 0.22 / 0.35 / 0.36 |
| actuator latency 20 ms / 40 ms | 24 / 144 / 77 / 144 falls |

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | latest policy: TorchScript (command clamp + lateral-acceleration envelope + actor), stateless, no governor |
| `deploy.yaml` | the policy's contract (observation layout, action scales, gains, clips, actuator), read beside `final.pt` |
| `runners/` | `policy.py` = the architecture (MLP 360 -> 512 -> 256 -> 128 -> 16, ELU) and loader; `run_policy.py` = the 50 Hz inference loop and observation builder |
| `train/` | `run_pipeline.py` (the whole training, iteration 0 -> final.pt), `launch.sh` (systemd unit), `eval/` (gate and evaluation tools) |
| `configs/` | `pipeline.yaml`: every stage, curriculum, domain randomisation, ADR range, latency, force, reward parameter and seed |
| `xterra_loco/` | environment, reward, curriculum and DR code (the organisers' package, extended); robot constants in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` |
| `logs/` | `pipeline/<stage>/` (resolved params, stage environment, console log, tensorboard events, selected checkpoint, ADR ranges), `gates/`, `eval/` (speed, CoT, push recovery, payload, latency) |
| `report/team8914_technical_report.pdf` | technical report (draft outline in `report/`) |
| `presentation/team8914_novelty_presentation.pdf` | novelty presentation (outline in `presentation/`) |
| `submission/` | the organisers' documented copy: `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md` |
| `baselines/best_s2/` | the previous best policy and its evaluations, the bar the new run must meet |
| `docs/` | research log, handover, training guide of the earlier lineage |

## Setup

```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt          # torch from the PyTorch index for your CUDA version
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
python -m pytest -q tests/               # 150 CPU tests, all must pass
```

Evaluation with the team's Terrain.py (our own stress test, not an organiser script) needs nothing outside this repository: it is vendored unmodified at
`third_party/xterra_ultimate_test/` (commit `6f3d298`; see its README), and every tool defaults to it.

## Training: one command

```bash
python train/run_pipeline.py plan        # print every stage's resolved command and environment (no run)
train/launch.sh                          # run the whole pipeline as the systemd user unit xt-e2e
python train/run_pipeline.py status      # progress; full log in logs/pipeline/pipeline.log
touch logs/pipeline/STOP                 # clean stop after the current checkpoint; `train/launch.sh` resumes
```

Seed 42, 4096 environments, 24 steps per environment per iteration, PPO (lr 1e-3 adaptive KL 0.01, 5 epochs,
8 minibatches, gamma 0.99, lambda 0.95, entropy 0.01, clip 0.2), symmetry augmentation, privileged critic for training
only. About 33,000 iterations budgeted in seven stages; every stage warm-starts from the previous stage's selected checkpoint:

| stage | adds | iterations (cap / min) |
|---|---|---|
| S0 foundation | from scratch: official leg curve, obstacle grid with terrain curriculum, payload, pushes, per-wheel friction 0.3-1.6, commands widened up to the 3.44 m/s wheel limit; **no fall penalty** (learn to stand and roll first) | 9000 / 6000 |
| S1 speed | forward cap 3.44 -> 5.5 m/s (hysteresis; reached 4.19), friction 0.15-1.6; **fall penalty -250 per fall from here on**, when the legs start to stroke | 6000 / 5000 |
| S2 payload | 10 kg corner-payload lane (30 %), KL anchor to S1 | 3000 / 1500 |
| S3 motor / sensor DR | ADR: PD gains, effort, motor noise, link mass, damping, wheel spin / roll friction, sensor noise | 3500 / 1500 |
| S4 forces anywhere | ADR: pushes at any point of the trunk in any direction, leg / wheel kicks, sustained pulls | 3000 / 1500 |
| S5 latency | total sensor-to-actuation latency in fixed steps (ceiling 25 / 30 / 35 / 40 ms); the first step (25 ms) was rejected by its gate, so S4's checkpoint carried on | 500 per step |
| S6 speed polish | wide forward-tracking kernel, cap raised in +0.25 m/s steps, kept only if it passes the gates; the first step (4.44 m/s) was rejected (more falls and wheel contacts) | 500 per step |

S0 ends early once forward (3.44) and sideways (1.0) command ranges have held their targets for 1000 iterations, never
before 6000; from S1 on, vy and yaw are held at +-1 / +-1.5. Every stage (re)start records the exact config, git commit
and a code snapshot in `logs/pipeline/<stage>/provenance/`, so `train/run_pipeline.py run` reproduces the run.

Gates every 500 iterations (export, deployability audit, speed probe, headless Terrain.py on the official curve) run on
CPU while the GPU trains; each stage's checkpoint is chosen on 96 Terrain.py seeds; the final choice is made on fresh
seeds 300-395 and 400-495 against `baselines/best_s2`. Details: [train/README.md](train/README.md).

## Robot and motor model (all values in `dhav1w_constants.py`)

- Leg joints follow the **official XTerra leg curve** from iteration 0: tau(w) = min(38.71, 53.34 - 0.9759 w -
  0.04997 w^2), 0 <= w <= 24.3 rad/s (hip / thigh); knee 2 x tau(2 w); braking = the same curve flipped (Review Meet
  1); motor noise and effort scale randomised in S3. Wheels: DC law, 14 N.m, 45 rad/s (wheel curve not yet published).
- PD gains, efforts, armature, stance, action scales and the collision model (conaffinity 1, wheel condim 6,
  solimp width 0.001, as the evaluation MJCF) are never changed; `tests/test_constants_consistency.py` enforces it.

## Evaluation

```bash
python runners/policy.py final.pt                       # loads, 360 -> 16
python scripts/export_final.py --check final.pt
scripts/eval_hs_dhav1w.sh final.pt                      # organisers' starter evaluation
python scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --out analysis/audit/final
XT_ACT_LAW=xterra2026 python train/eval/terrain_headless.py --models $PWD/final.pt --scen cruise55 stopgo steer4 \
    --seeds 96 --seed0 300 --workers 12 --out analysis/terrain_final.json
```

`--actuator-model xterra2026` = the training law (flipped braking); `xterra2026_dcbrake` = the law best_s2 was
trained on; `auto` = the organisers' DC default.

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
