# Model card — DHAV-Hy high-speed locomotion

A velocity-tracking skating policy for the DHAV-Hy wheeled quadruped: forward,
backward, sideways and turning commands on one network, trained under the
problem-statement randomisation. Iteration 9,900 of the run `skate_v13_stroke`.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO via `XTerraOnPolicyRunner`. Actor: LSTM (128) over
  the 6-frame window, then an MLP head 512-256-128, ELU. The LSTM is reset every
  step, so the policy keeps no state between calls. Critic: MLP.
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

Trained command range (`deploy.yaml`): forward −2 to 7 m/s, sideways ±1 m/s,
turning ±0.5 rad/s. The authoritative machine-readable contract is `deploy.yaml`.

## Training

- **Command:** `scripts/train_hs_dhav1w.sh`, LSTM actor, 4096 environments
- **History:** one continuous line of resumed runs to iteration 9,900. Rewards
  were changed between resumes; the code of the last stage is commit `7cfe862`.
  `IMPLEMENTATION_GUIDE.md` documents every stage.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-3 adaptive-KL
  (`desired_kl` 0.01) · **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 ·
  **λ** 0.95 · **entropy** 0.0025 · **clip** 0.2
- **Randomisation at full level (rho = 1):** payload −1 to +12 kg, COM ±7 cm xy
  and up to +14 cm z, horizontal pushes up to 300 N for 0.1 s, friction range,
  mixed terrain with obstacles.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.16
- **Hardware:** 1× NVIDIA RTX A4000

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript actor, iteration 9,900 | `6c2ab88b8cfc95298b48040a7c6eef6bd010187729913e6c1b03a0b060ef4a15` |
| `final_weights.pt` | raw training checkpoint, iteration 9,900 | `7a69e04aeb726126338b5cff09fc0f3f91c744baddf8b3445588415c39b13b71` |
| `deploy.yaml` | action/observation/gain contract | `f70793683b06439a78b5b40c147c9b52de1ceaa5587e4055c81e964069f70d0b` |
| `agent.yaml` | runner config, incl. the activation function | `869436cd27aa706b2f436311194bbda92b0e6b0d0fb170398d6a59b7489f5e51` |

## Evaluation

`scripts/eval_hs_dhav1w.sh submission/final.pt` with `TERRAIN=1`, CPU MuJoCo.
Flat: 8 s per command, 2.5 s transient discarded.

**92 runs, 0 falls** (flat and terrain passes).

**Forward, flat (m/s)**

| Command | Reached | Fell |
|---|---|---|
| -2.0 | -2.01 | no |
| -1.0 | -0.97 | no |
| -0.5 | -0.47 | no |
| +0.0 | -0.02 | no |
| +0.5 | +0.46 | no |
| +1.0 | +0.93 | no |
| +1.5 | +1.43 | no |
| +2.0 | +2.03 | no |
| +2.5 | +2.21 | no |
| +3.0 | +2.78 | no |

**Forward above the official range** (same evaluator, flat, 8 s; not part of the script's default battery; 8 runs, 0 falls)

| Command | Reached |
|---|---|
| 3.5 | 3.45 |
| 4.0 | 3.95 |
| 4.5 | 4.35 |
| 5.0 | 4.76 |
| 5.5 | 5.17 |
| 6.0 | 5.47 |
| 6.5 | 5.63 |
| 7.0 | 5.65 |

**Sideways, flat (m/s)**

| Command | Reached |
|---|---|
| -1.5 | -1.20 |
| -1.0 | -0.86 |
| -0.5 | -0.49 |
| +0.0 | +0.00 |
| +0.5 | +0.47 |
| +1.0 | +0.93 |
| +1.5 | +1.31 |

**Turning, flat (rad/s)**

| Command | Reached |
|---|---|
| -2.0 | -0.58 |
| -1.5 | -0.81 |
| -1.0 | -0.67 |
| -0.5 | -0.30 |
| +0.0 | +0.00 |
| +0.5 | +0.25 |
| +1.0 | +0.77 |
| +1.5 | +0.29 |
| +2.0 | +0.59 |

**Terrain, up to 2 m/s**

| Terrain | Forward (command → reached, m/s) | Falls |
|---|---|---|
| flat | -1.5 → -1.50, -0.5 → -0.47, 0 → -0.02, 0.5 → 0.47, 1 → 0.94, 1.5 → 1.43, 2 → 2.01 | 0 of 17 |
| stairs | -1.5 → -0.01, -0.5 → -0.09, 0 → -0.02, 0.5 → 0.08, 1 → 0.07, 1.5 → 0.48, 2 → 0.63 | 0 of 17 |
| uneven | -1.5 → -1.48, -0.5 → -0.47, 0 → -0.02, 0.5 → 0.48, 1 → 0.92, 1.5 → 1.39, 2 → 1.90 | 0 of 17 |

**Randomised stability at a 5.5 m/s command** (`scripts/sim2sim_mujoco_dhav1w.py`, 12 s, one world each): nominal; 12 kg payload, COM (+7, −7, +14) cm, friction 0.5, 250 N sideways push; 10 kg, COM (−7, +7, +5) cm, friction 1.0, 250 N sideways push. No falls. Sideways displacement over the 12 s: 3.5 m, 27.0 m and 7.6 m respectively.

## Known limitations

- **Top speed about 5.65 m/s**, against a 7 m/s command. Above about 4.5 m/s it undershoots, and it undershoots increasingly from 6 m/s. Rolling alone stops at 3.44 m/s; the remainder comes from leg strokes.
- **Turning is weak:** about 50–77 % of the command up to ±1 rad/s, and erratic above that (the trained range is ±0.5 rad/s).
- **Stairs are not climbed.** A 2 m/s command reaches 0.63 m/s and a 1 m/s command 0.07 m/s. Sideways motion on stairs is about zero.
- **Forward accuracy** is within about 7 % from 0.5 to 4 m/s, except 2.5 m/s (12 % short).
- **Sideways drift on straight runs** is significant with heavy offset payloads (27 m in 12 s in one randomised test). The actor has no heading observation, so it cannot correct accumulated heading.
- **Sideways above ±1 m/s** runs 13–20 % short; ±1 m/s is the trained range.
- **The calf joints exceed their no-load speed** at top speed (about 105 %), and the wheels are at their torque-speed limit there. Expect these to be the first hardware limits met.
- **Not hardware-validated.** Simulation only. Randomised results are a small sample.

## Reproducing

```bash
TERRAIN=1 scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.
