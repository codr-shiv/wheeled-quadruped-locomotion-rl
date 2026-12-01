# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped, trained end to end from
iteration 0 by a single scripted pipeline (curriculum v2, branch `lstm_scratch`). It is a **stateful LSTM** policy at
50 Hz: one 60-d observation frame per step (joint states, IMU, command, last action), 16-d output (12 leg position
targets, 4 wheel velocity targets). The organisers' starter README (submission contract, robot notes, leaderboard) is
kept at [docs/ORGANISERS_README.md](docs/ORGANISERS_README.md).

> **Status (2026-12-01): curriculum v2 (revised plan of 1 Dec) built; training on the team workstation.** The run starts from scratch; there is no
> `final.pt` until `train/run_pipeline.py final` writes it. How to run: [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | written by `final`: TorchScript stateful LSTM (command clamp + lateral-acceleration envelope + LSTM actor), no governor |
| `deploy.yaml` | the policy's contract (60-d observation, `history_size: 1`, action scales, gains, clips, actuator, `policy_state`) |
| `runners/` | `policy.py` = the architecture (`StatefulLSTMPolicy`: LSTM 60 -> 256 -> MLP 512 -> 256 -> 128 -> 16, ELU) and loader; `run_policy.py` = the 50 Hz inference loop (memory zero at power-on, 1 s stand-still) |
| `train/` | `launch.sh` (THE start script: preflight + systemd service), `run_pipeline.py` (the whole training, iteration 0 -> final.pt), `smoke_run.py`, `eval/` (gate and evaluation tools) |
| `configs/` | `pipeline.yaml`: the only training config (policy, stages, rewards, commands, slopes, DR / ADR, latency, forces, gates) |
| `xterra_loco/` | environment, reward, curriculum and DR code (the organisers' package, extended); robot constants in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` |
| `logs/` | `pipeline/<stage>/` (resolved params, stage environment, console log, tensorboard events, selected checkpoint, ADR ranges, gates), `eval/` (speed, CoT, push recovery, payload, latency) |
| `report/`, `presentation/` | technical report and novelty presentation |
| `submission/` | written by `final`: `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md` |
| `docs/` | `RUN_GUIDE.md` (exact commands), `handover/e2e_live/` (plan, state, research log) |

## Setup and training

Exact commands, step by step: [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md). In short:

```bash
pip install -r requirements.txt && pip install -e .     # conda env "dhav", Python 3.12
OMP_NUM_THREADS=1 python -m pytest -q tests/             # all must pass
train/launch.sh --check-only                             # preflight only
train/launch.sh                                          # preflight + start the whole run (systemd unit xt-e2e)
```

Seed 42, 4096 environments, 64 steps per environment per iteration (1.28 s, the LSTM's truncated-BPTT window), PPO
(lr 1e-3 adaptive KL 0.01, 5 epochs, 16 minibatches, gamma 0.99, lambda 0.95, entropy 0.01, clip 0.2), privileged
LSTM critic for training only. The memory is stateful: it is kept across episode ends (7 % of resets start from zero),
exactly as on the robot, where it is never cleared after power-on. Stages (each warm-starts from the previous stage's
selected checkpoint; a critic warm-up + weight ramp runs whenever a reward term is added or unlocked):

| stage | adds | iterations (cap / min) |
|---|---|---|
| S0 foundation | from scratch: official leg curve, obstacle grid on 20 x 10 m tiles + long straight ramps (25 % of robots, <= 15 deg, spawned on the incline, ramp curriculum), slope-gated posture relaxation / slope-normal vertical velocity / slope hold / friction floor, CG bound (horizontal on contact points projected along gravity; vertical height bound), lateral drift (unlocked once yaw is learned), payload, pushes, friction 0.3-1.6, commands widened to the 3.44 m/s wheel limit; no fall penalty | 9000 / 6000 |
| S1 speed | forward -1.5 .. 7.0 m/s from the start with adaptive command scheduling and a 20 % at-cap lane, thigh-led stroke reward, wide forward kernel, same-side clearance floor 4 cm, fall penalty -250, ramps <= 33 deg with a slope command mix, friction 0.15-1.6 | 6000 / 5000 |
| S2 payload | 10 kg corner-payload lane (30 %), KL anchor to S1 | 3000 / 1500 |
| S3 motor / sensor DR | ADR: PD gains, effort, motor noise, link mass, damping, wheel spin / roll friction, sensor noise | 3500 / 1500 |
| S4 forces anywhere | ADR: pushes at any point of the trunk in any direction, leg / wheel kicks, sustained pulls | 3000 / 1500 |
| S5 latency | total loop latency in fixed steps 25 / 30 / 35 / 40 ms; the first rejected step ends it | 2000 / 500 |
| S7 std convergence | mean action std annealed to 0.25 (organisers: < 0.3), entropy 0, anchor to S5; always LAST | 1500 / 1000 |

Gates every 500 iterations (export, deployability audit, flat speed probe to 7 m/s at 0 / 10 kg, slope battery 15-33
deg, real ramp with a run-up, in-training slope replay,
sustained torque, COM height, broad Terrain.py screen) run on CPU while the GPU trains. Selection: no self-contact,
falls not significantly worse (Wilson, 288 runs), then the speed target (>= 5.5 m/s delivered at 0 and 10 kg), slope
falls, top speed. `final` compares S7 with S5 on fresh seeds 300-495 and ships S7 only if its std < 0.3 and it is not
significantly worse. Every stage (re)start records the config, git commit and a code snapshot in
`logs/pipeline/<stage>/provenance/`.

## Robot and motor model (all values in `dhav1w_constants.py`)

- Leg joints follow the **official XTerra leg curve** from iteration 0: tau(w) = min(38.71, 53.34 - 0.9759 w -
  0.04997 w^2), 0 <= w <= 24.3 rad/s (hip / thigh); knee 2 x tau(2 w); braking = the same curve flipped (Review Meet
  1); motor noise and effort scale randomised in S3. Wheels: DC law, 14 N.m, 45 rad/s (wheel curve not yet published).
- PD gains, efforts, armature, stance, action scales and the collision model (conaffinity 1, wheel condim 6,
  solimp width 0.001, as the evaluation MJCF) are never changed; `tests/test_constants_consistency.py` enforces it.

## Evaluation

```bash
python runners/policy.py final.pt                       # loads, 60 -> 16, stateful (reset_state / batch change checked)
python scripts/export_final.py --check final.pt
scripts/eval_hs_dhav1w.sh final.pt                      # organisers' starter evaluation
python scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --out analysis/audit/final
XT_ACT_LAW=xterra2026 python train/eval/terrain_headless.py --models $PWD/final.pt --scen cruise55 stopgo steer4 \
    --seeds 96 --seed0 300 --workers 12 --out analysis/terrain_final.json
```

`--actuator-model xterra2026` = the training law (flipped braking); `auto` = the organisers' DC default.

`final.pt` keeps its LSTM state inside the module: zero when loaded, carried across calls, never reset by itself (the
policy was trained to run with a kept memory across episodes). An evaluator that calls it like a stateless `obs ->
action` module works at any batch size; `reset_state(B)` and `step(obs, h, c)` are there for callers that manage the
state (details: `runners/README.md`).

## Novelty: the centre-of-gravity bound on the stroking gait

Above the 3.44 m/s wheel limit the extra speed comes from leg strokes on driven wheels, which no published RL
controller does. Strokes need leg freedom, which lets the body's mass swing off its support. Three reward terms bound
the whole-robot COM ground projection against the four-wheel axle rectangle: quadratic outside a 7 cm circle around
its centre, linear in the offset rate, and a large penalty outside the rectangle. In the earlier lineage this cut the
COM offset at a 5 m/s command from 29.6 to 4.5 cm. Curriculum v2 adds the vertical bound (COM height above ground
kept in 25-48 cm; the rate term was dropped after it made the policy vertically stiff) from S0. Formulation and evidence:
`xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` (`cg_guard`, `com_height_guard`) and the technical report.

## Sources and licences

Every public paper, codebase and model used is listed with its licence in `licenses/README.md` and in the technical
report. The provided URDF / MJCF and starter code are xTerra's and are not redistributed.
