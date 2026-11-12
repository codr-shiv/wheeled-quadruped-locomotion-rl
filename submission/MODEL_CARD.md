# Model card — DHAV-Hy high-speed locomotion

A velocity-tracking skating policy for the DHAV-Hy wheeled quadruped: forward,
backward, sideways and turning commands on one network, trained under the
problem-statement randomisation. Iteration 10,100 of the run `skate_v14_contact`.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO via `XTerraOnPolicyRunner`. Actor: LSTM (128) over
  the 6-frame window, then an MLP head 512-256-128, ELU. The LSTM is reset every
  step. Critic: MLP. `final.pt` wraps the actor in a declared-state heading
  hold (see Interfaces); `final_weights.pt` is the bare actor.
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.
- **Physical model:** URDF/MJCF, masses, actuator limits, torque curves, PD gains,
  action scales and joint limits are as supplied; none was changed.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target.

**Critic observation — 414 dims**, privileged: not available at deploy time.

**Heading-hold wrapper (inside `final.pt`).** The actor has no heading
observation, so a constant yaw-rate command lets heading error integrate
(drift). `final.pt` therefore wraps the actor with the same loop mjlab's
`heading_command` used in training: while the incoming yaw-rate command is
inside a ±0.02 rad/s deadband, the command wz slots the actor sees are
rewritten with `clip(2.0 · wrap(yaw_target − yaw), ±0.5 rad/s)`, with yaw
integrated from the observation's own gyro term at the 0.02 s step. A
non-zero incoming yaw command passes through bit-exactly (verified) and
re-anchors the target, so commanded turns behave identically to the bare
actor. State resets on the backfilled first observation of each episode. The
state is declared in `deploy.yaml` under `stateful_wrapper`. Source:
`scripts/export_heading_hold.py`. Paired validation against the bare actor
(flat 25-command battery, terrain battery, 120 problem-statement-randomised
runs): speeds and falls unchanged (0 falls both), straight-run lateral drift
halved (1.39 → 0.72 m per 10 m; corner payload 1.75 → 0.69), 20 s straight
run lateral offset 1.69 → 0.15 m, forward-run yaw error reduced.

Trained command range (`deploy.yaml`): forward -2 to 7.2 m/s, sideways ±1 m/s,
turning ±0.5 rad/s. The authoritative machine-readable contract is `deploy.yaml`.

## Training

- **Command:** `scripts/train_hs_dhav1w.sh`, LSTM actor, 4096 environments
- **History:** one continuous line of resumed runs to iteration 10,100. Rewards
  were changed between resumes; the code of the last stage is commit `dd146c9`.
  `IMPLEMENTATION_GUIDE.md` documents every stage.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-3 adaptive-KL
  (`desired_kl` 0.01) · **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 ·
  **λ** 0.95 · **entropy** 0.0012 · **clip** 0.2
- **Randomisation at full level (rho = 1):** payload −1 to +12 kg, COM ±7 cm xy
  and up to +14 cm z, horizontal pushes up to 300 N for 0.1 s, friction range,
  mixed terrain with obstacles.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.16
- **Hardware:** 1× NVIDIA RTX A4000

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript actor + heading-hold wrapper, iteration 10,100 | `e3c1e2130bffc61786663feb093075ff451357b7fd972a2be63bc9bd879f15ed` |
| `final_weights.pt` | raw training checkpoint, iteration 10,100 | `3f6e3fa194e0ad7b6e687ff4ea760a27a4113ed9494147448decc43a64f741fc` |
| `deploy.yaml` | action/observation/gain contract (incl. `stateful_wrapper`) | `e99adf9d22bd15eda63f1e0d51a16616726afa46c2eb22624025a8b310224150` |
| `agent.yaml` | runner config, incl. the activation function | `2079d2dd35b87bcce366c440eb39b18fa754cda26931fbb8775c9b817b19b5d0` |

## Evaluation

xTerra's evaluator (`scripts/eval_policy_dhav1w.py`) with the settings of `scripts/eval_hs_dhav1w.sh`, `TERRAIN=1`, CPU MuJoCo. Flat: 8 s per command, 2.5 s transient discarded.

**Flat: 41 runs, 0 falls. Terrain: 51 runs, 2 falls, both on stairs.**

**Forward, flat (m/s)**

| Command | Reached | Fell |
|---|---|---|
| -2.0 | -1.96 | no |
| -1.0 | -0.93 | no |
| -0.5 | -0.46 | no |
| +0.0 | -0.00 | no |
| +0.5 | +0.44 | no |
| +1.0 | +0.88 | no |
| +1.5 | +1.48 | no |
| +2.0 | +1.93 | no |
| +2.5 | +2.36 | no |
| +3.0 | +2.85 | no |

**Forward above the official range** (same evaluator, flat, 8 s; not part of the script's default battery; 8 runs, 0 falls)

| Command | Reached |
|---|---|
| 3.5 | 3.45 |
| 4.0 | 3.90 |
| 4.5 | 4.29 |
| 5.0 | 4.69 |
| 5.5 | 5.15 |
| 6.0 | 5.60 |
| 6.5 | 5.77 |
| 7.0 | 5.78 |

**Sideways, flat (m/s)**

| Command | Reached |
|---|---|
| -1.5 | -1.16 |
| -1.0 | -0.96 |
| -0.5 | -0.51 |
| +0.0 | -0.00 |
| +0.5 | +0.45 |
| +1.0 | +0.94 |
| +1.5 | +1.51 |

**Turning, flat (rad/s)**

| Command | Reached |
|---|---|
| -2.0 | -0.84 |
| -1.5 | -1.02 |
| -1.0 | -0.78 |
| -0.5 | -0.31 |
| +0.0 | +0.00 |
| +0.5 | +0.25 |
| +1.0 | +0.76 |
| +1.5 | +0.95 |
| +2.0 | +1.26 |

**Terrain, up to 2 m/s**

| Terrain | Forward (command → reached, m/s) | Falls |
|---|---|---|
| flat | -1.5 → -1.45, -0.5 → -0.46, 0 → -0.00, 0.5 → 0.44, 1 → 0.90, 1.5 → 1.48, 2 → 1.93 | 0 of 17 |
| stairs | -1.5 → -0.01, -0.5 → -0.01, 0 → -0.00, 0.5 → 0.09, 1 → 0.06, 1.5 → 0.06, 2 → 0.19 | 2 of 17 |
| uneven | -1.5 → -1.43, -0.5 → -0.45, 0 → -0.00, 0.5 → 0.45, 1 → 0.88, 1.5 → 1.37, 2 → 1.88 | 0 of 17 |

Falls on stairs: forward at 2 m/s, and sideways at +1 m/s.

**Randomised stability at a 5.5 m/s command** (`scripts/sim2sim_mujoco_dhav1w.py`, 12 s, one world each): nominal; 12 kg payload, COM (+7, −7, +14) cm, friction 0.5, 250 N sideways push; 10 kg, COM (−7, +7, +5) cm, friction 1.0, 250 N sideways push; 12 kg, COM (−7, +7, +14) cm, friction 0.5, 250 N sideways push. No falls. Sideways displacement over the 12 s: 11.4 m, 18.6 m, 17.0 m and 18.2 m respectively.

## Known limitations

- **Top speed about 5.78 m/s**, against a 7 m/s command. Rolling alone stops at 3.44 m/s; the remainder comes from leg strokes.
- **Stairs are not climbed, and the policy can fall on them.** 2 of the stair runs fell (forward 2 m/s, sideways +1 m/s); a 2 m/s command reaches 0.19 m/s.
- **Turning is partial:** about 40–80 % of the command up to ±2 rad/s (the trained range is ±0.5 rad/s).
- **Forward accuracy:** 0.5 and 1 m/s commands run 12 % short; 2 to 4 m/s commands within about 6 %; 4.5 to 6 m/s commands 5–7 % short.
- **Sideways drift on straight runs** (the actor has no heading observation)
  is corrected by the heading-hold wrapper inside `final.pt` — see Interfaces.
  The bare actor (`final_weights.pt`) still drifts: 11–19 m sideways over 12 s
  at 5.5 m/s with payload in the tests above. If the bare weights are
  deployed, close the same loop in the command source: each control step set
  the yaw-rate command to `clip(2.0 · wrap(yaw_target − imu_yaw), ±0.5 rad/s)`.
- **The calf joints exceed their no-load speed** at top speed (about 108 %), and the wheels are at their torque-speed limit there. Expect these to be the first hardware limits met.
- **Not hardware-validated.** Simulation only. Randomised results are a small sample.

## Reproducing

```bash
TERRAIN=1 scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.
