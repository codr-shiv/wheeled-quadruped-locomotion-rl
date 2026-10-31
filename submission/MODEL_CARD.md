# Model card — DHAV-Hy high-speed locomotion

> **This is a worked example, not a baseline.** It ships so you can see the
> shape of a filled-in card and so the submission folder has something the
> eval can load. The policy is deliberately undertrained and tracks only one
> axis — see **Known limitations**. Replace every section with your own.

A forward velocity-tracking policy for DHAV-Hy, trained as an end-to-end check
that the repository's train → evaluate loop works.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) via `XTerraOnPolicyRunner`;
  actor and critic MLP `[512, 256, 128]`, ELU, adaptive-KL LR schedule
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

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

Term-major matters. A step-major layout of the same numbers is a different
input and the policy will behave like noise with no error raised.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target.

**Critic observation — 414 dims**, privileged: proprioception plus true base
linear velocity and terrain features. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`.

## Training

- **Command:** `scripts/train_hs_dhav1w.sh` (task above), `--num_envs 1024`
- **Stages:** 40 iterations from scratch → warm-started → 200 → resumed to
  1000. Total ~1040 iterations, ~35 min wall clock.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-3 adaptive-KL
  (`desired_kl` 0.01) · **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 ·
  **λ** 0.95 · **entropy** 0.01 · **clip** 0.2
- **Curriculum:** terrain levels (distance-based) and a fleet-wide forward
  speed cap scaling 0.5 → 1.0 m/s with mean terrain level.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.1, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.13
- **Hardware:** 1× NVIDIA RTX 3060 Laptop (6 GB)

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | rsl_rl checkpoint, iteration 1000 | `886715d9b2f1590dd43fc55468d804b59e035efa65f05ecacd0ed3e629e35e58` |
| `deploy.yaml` | action/observation/gain contract (schema v2) | `53cf4105e144f4cbb8959f145f1252783ff446b2913465666a725a1803a83f54` |
| `agent.yaml` | runner config, incl. the activation function | `5d2e89e412d71712fba799bc6851690efc1abdd6924f81f6383e1c3a9b5f502b` |

## Evaluation

`scripts/eval_policy_dhav1w.py`, flat terrain, 8 s per command, 2.5 s
transient discarded. Nominal stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.912 (err 0.088) | 0.414 | no |
| vx −0.50 | vx −0.525 (err 0.028) | 0.406 | no |
| vx 0.00 | vx −0.013 (err 0.013) | 0.430 | no |
| vx +0.50 | vx +0.498 (err 0.006) | 0.398 | no |
| vx +1.00 | vx +0.976 (err 0.024) | 0.427 | no |
| vy −0.50 | vy −0.000 | 0.427 | no |
| vy +0.50 | vy +0.001 | 0.426 | no |
| ωz −0.50 | yaw err RMS 0.493 | 0.419 | no |
| ωz +0.50 | yaw err RMS 0.490 | 0.414 | no |

Aggregate over 9 runs: `vx_err_rms` 0.031 m/s, `track_lin_exp` 0.854,
CoT 0.259, `alive_frac` 1.00, no falls.

## Known limitations

- **Lateral and yaw are not tracked at all.** A ±0.5 m/s lateral command
  produces 0.000 m/s, and a ±0.5 rad/s yaw command yields a yaw error RMS of
  ~0.49 — the entire command. The policy learned forward and backward driving
  and nothing else. Controllability and yaw-at-speed are judged, so this alone
  would score poorly.
- **Undertrained.** ~1040 iterations is far short of convergence; the run was
  stopped deliberately once the loop was verified.
- **Top speed is 1.0 m/s**, the curriculum ceiling, not the plant's. Rolling
  alone reaches 3.44 m/s and the legs can take the robot beyond that.
- **Flat terrain only in the table above.** It trained on the mixed terrain but
  was not evaluated on it.
- **Not hardware-validated.** Simulation only.
- **Zero-command stance sits ~0.011 m below nominal** (0.430 vs 0.44049).
  Within tolerance, but see the stance note in the main README.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.
