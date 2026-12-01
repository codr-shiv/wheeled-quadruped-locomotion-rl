# Branch `curriculum_till_speed` (`symcritic` ablation): train the whole curriculum from 0

> **Ablation (`symcritic`):** The critic receives the **exact same 360-d observation as the actor** (`obs_groups={"actor": ("actor",), "critic": ("actor",)}` in `rl_cfg.py`, `observations["critic"]` mirrored from `observations["actor"]` in `env_cfgs.py` / `phase1_env_cfg.py` / `e2e_env_cfg.py`, and `symmetry_dhav1w.py` mirroring both). No privileged critic terms (`base_lin_vel`, `height_scan`, `foot_terrain_history`, `foot_contact*`, or unbiased `joint_pos`). Actor, rewards, curriculum (`S0 -> ... -> S4V`), and `train/run_pipeline.py run` from iteration 0 are otherwise identical.

```bash
PY=/path/to/conda/envs/dhav/bin/python                    # mjlab 1.5.3 + rsl_rl (see docs/handover)
OMP_NUM_THREADS=1 $PY -m pytest -q tests/                  # all must pass
$PY train/run_pipeline.py plan                             # every stage's resolved command and environment
train/launch.sh                                            # S0 -> ... -> S4V as systemd unit xt-e2e (~17 h on one GPU + gates)
$PY train/run_pipeline.py status                           # progress; log: logs/pipeline/pipeline.log
```

- **Chain:** S0 foundation → S1 speed → S2 corner payload → S3 motor/sensor ADR → S4 forces → S4S pyramid slopes →
  S4T tilted-gravity slopes ≤ 25° + yaw + zero-command hold → S4V speed (cap 6.5) → stop.
- **Settings:** every value comes from `configs/pipeline.yaml`.
- **Reproducible:** the same procedure and seed give comparable results, not bit-identical ones (GPU nondeterminism).
- **Reference results:** the chain as it actually ran on 2026-11-29/12-01 is in `logs/pipeline/` (gates, selections,
  selected checkpoints, provenance).
- **Details:** `docs/handover/e2e_live/CURRICULUM_TILL_SPEED_PLAN.md`, `PLAN_AND_CURRICULUM.md` and
  `REPRODUCIBILITY.md`.

---

# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped, trained end to end from
iteration 0 by a single scripted pipeline. It runs at 50 Hz: 360-d input (6 x 60 history of joint states and IMU),
16-d output (12 leg position targets, 4 wheel velocity targets). The organisers' starter README (submission contract,
robot notes, leaderboard) is kept at [docs/ORGANISERS_README.md](docs/ORGANISERS_README.md).

> **Status (2026-12-01): pipeline run complete.** `final.pt` = the S4V stage winner (model_3000) with a 5.5 m/s
> forward clamp, chosen by `train/run_pipeline.py final` on fresh Terrain.py seeds: 13 / 576 falls vs 26 / 576 for
> best_s2 (clamps 5.5 / 6.0 / 6.5 tie; Terrain.py commands at most 5.5). What it is and what it cannot do:
> [submission/MODEL_CARD.md](submission/MODEL_CARD.md); evaluation (speed, CoT, push recovery, payload, latency):
> [logs/eval/EVALUATION.md](logs/eval/EVALUATION.md); every decision: `logs/pipeline/pipeline.log`.

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | latest policy: TorchScript (command clamp + lateral-acceleration envelope + zero-command wheel lock + actor), stateless, no governor |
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
OMP_NUM_THREADS=1 python -m pytest -q tests/   # 234 CPU tests (2 skip without the offline runs), all must pass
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
8 minibatches, gamma 0.99, lambda 0.95, entropy 0.01, clip 0.2), symmetry augmentation, symmetric critic (exact same 360-d
observation as actor; no privileged critic terms). Eight stages (32,500 iterations at most); every stage warm-starts from the previous stage's selected checkpoint
(curriculum and terrain levels carried) and, from S2 on, is KL-anchored to it:

| stage | adds | iterations (cap / min) |
|---|---|---|
| S0 foundation | from scratch: official leg curve, obstacle grid with terrain curriculum, payload, pushes, per-wheel friction 0.3-1.6, commands widened up to the 3.44 m/s wheel limit; **no fall penalty** | 9000 / 6000 |
| S1 speed | forward cap 3.44 -> 4.19 m/s, friction 0.15-1.6; **fall penalty -250 per fall from here on** | 6000 / 5000 |
| S2 payload | 10 kg corner-payload lane (30 %) | 3000 / 1500 |
| S3 motor / sensor DR | ADR: PD gains, effort, motor noise, link mass, damping, wheel spin / roll friction, sensor noise | 3500 / 1500 |
| S4 forces anywhere | ADR: pushes at any point of the trunk in any direction, leg / wheel kicks, sustained pulls | 3000 / 1500 |
| S4S slopes (pyramids) | sloped terrain columns, slope-gated posture relaxation, CG guard on wheel contact points projected along gravity | 2000 / 1000 |
| S4T slopes (tilted gravity) | 30 % of robots on a sustained incline U(0, 25 deg) in any direction (per-robot gravity), zero-command `stand_hold`, tighter yaw tracking | 2000 / 1000 |
| S4V speed | forward cap 6.5 m/s, adaptive command scheduling (+1 m/s over the robot's speed), wide tracking kernel; slopes, obstacles and forces still trained; runs until speed at cmd 6.0 and falls plateau | 4000 / 500 |

The values each stage uses were chosen by short offline screens (`train/branches/`), written into
`configs/pipeline.yaml` and logged as `[decision]` lines; `train/run_pipeline.py run` then reproduces every stage and
`final` from that one file. The full chain and every choice: `docs/handover/e2e_live/PLAN_AND_CURRICULUM.md`
("Chain as run, 2026-12-01"). Every stage (re)start records the exact config, git commit and a code snapshot in
`logs/pipeline/<stage>/provenance/`.

Gates every 500 iterations (export, deployability audit, speed probe, headless Terrain.py on the official curve) run on
CPU while the GPU trains; each stage's checkpoint is chosen on 96 Terrain.py seeds; the final choice is made on fresh
seeds 300-395 and 400-495 against `baselines/best_s2`, with the S4V winner exported at its 6.5 cap and at 5.5 / 6.0
(the fastest clamp that falls no more often than best_s2 ships). Details: [train/README.md](train/README.md).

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
    --seeds 96 --seed0 300 --workers 8 --out analysis/terrain_final.json
python scripts/deploy_audit.py --policy final.pt --slope-yaw --out analysis/audit/slope_yaw   # yaw + hold on 0-25 deg
python train/eval/terrain_ramps.py --model final.pt --gamma 1.0  # Terrain.py + a 10-25 deg ramp course (viewer)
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
