# Model card: DHAV-Hy high-speed locomotion (CG-V2 fine-tune, iteration 35,400)

A velocity-tracking policy for the DHAV-Hy wheeled quadruped. It drives on the wheels and adds leg
strokes above the wheels' rolling limit (about 3.44 m/s). It handles forward, backward, sideways and
turning commands. Iteration 35,400 of the run `cg_v2ft`
(`logs/him_rsl_rl/mjlab/cgv2/highspeed/2026-11-23_21-37-42_cg_v2ft/model_35400.pt`). It is a
500-iteration fine-tune of the previous submission, iteration 34,900, with the CG-V2 terms
(`CG_V2_PLAN.md`): rear-thigh drive, a knee-trunk clearance barrier, the CG kept over the wheel
contacts, and an h/2 lower bound on CG height. The architecture and interfaces are unchanged from
34,900; the sections below them describe 34,900 unless marked 35,400.

**35,400 vs 34,900** (goal battery, MuJoCo, xTerra's sim2sim driver; 10 kg payloads at +14 cm):

| | 34,900 | **35,400** |
|---|---|---|
| Flat, top speed, no payload | 6.05 m/s | **6.12–6.22 m/s** |
| Flat, top speed, 10 kg | 5.01 m/s | **5.12–5.16 m/s** |
| Roll after a 250 N × 0.1 s side push | 2.1° | **1.6°** |
| Minimum self-clearance | 2.6 mm | **21–23 mm** |
| Self-collision steps / falls | 0 / 0 | 0 / 0 |
| Rear-thigh positive power at top speed | 62 W | 75 W |
| Strafe 0.5 m/s, no payload / 0.3 m/s, 10 kg | **1.04 / 0.93** (ratio) | 0.92 / 0.80 (ratio) |

Known regression: sideways tracking with 10 kg is worse than 34,900. On `Terrain.py` (rough ground,
low grip, corner payload) a yaw spin-out was seen at top speed.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, trained from iteration 0.
- **Robot:** DHAV-Hy, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) and 4 driven wheels.
  22.914 kg.
- **Algorithm:** `rsl_rl` PPO (`CgPPO`). The critic is an MLP with privileged inputs; the actor is
  blind.
- **Actor:**
  - **Layer A, physics wrapper (no learned parameters).** It computes from the observation history:
    - joint torques, from the PD law and the DC-motor torque–speed curve;
    - leg forward kinematics;
    - wheel contact forces, from contact-Jacobian statics;
    - centre of pressure, leg odometry, and CG height from a moment balance.
  - **Layer B, CG predictor P2 (1-D CNN over 50 frames).** It predicts residual velocity, CG height,
    wheel contact and friction μ. It is trained with a supervised loss; its gradients do not reach
    the policy.
  - **Layer C, derived quantities:** tip-over ratios, load transfer and the speed-dependent CG band.
  - **Recurrent part and head:** an LSTM over the newest 6 frames, then an MLP head
    (512-256-128, ELU).
- **Control:** 50 Hz. Leg joints take position targets and wheels take velocity targets. Action
  scales: hip 0.125 rad, thigh and calf 0.25 rad, wheel 5.0 rad/s. Hip targets are clipped to
  ±0.419 rad, as in training.
- **Physical model:** the URDF/MJCF, masses, inertias, actuator limits, torque curves, PD gains,
  action scales, joint limits and wheel speed limits are as supplied. None was changed.

## Interfaces

**Actor observation: 3,000 dims.** A 50-frame history, **term-major**: each term holds its own 50
frames contiguously, oldest first. On the first step every frame is filled with the current frame.
Each frame is 60 dims:

| Term | Dims |
|---|---|
| velocity command (vx, vy, wz) | 3 |
| base angular velocity (IMU) | 3 |
| projected gravity | 3 |
| joint position − default (wheel slots carry the heading error) | 16 |
| joint velocity | 16 |
| last action | 16 |
| pose command | 3 |

**Action: 16 dims**, interleaved per leg: `[FL_hip, FL_thigh, FL_calf, FL_wheel, FR_…, RL_…, RR_…]`.

**`final.pt`** (TorchScript, needs no code from this repository) wraps the actor in a stateful
command shaper and heading hold:

| Wrapper | Setting |
|---|---|
| Forward clamp | **−2.0 … +7.0 m/s** |
| Forward slew | rise ≤ 3 m/s², fall ≤ 6 m/s² |
| Lateral clamp | **±0.5 m/s** |
| Turn-rate clamp | `min(2.0, max(0.3, 3.0 / |vx|))` rad/s; the 2 rad/s cap keeps spot turns free of self-collision (see below) |
| Heading hold | integrated gyro vs integrated yaw command; the error (±0.5 rad) is written into the wheel slots of `joint_pos`, gain 2.0 |

The training command range reached was −2 … +6.65 m/s forward, ±0.5 m/s lateral and ±4 rad/s yaw;
`deploy.yaml` lists it under `twist_command`, and the clamps above under `stateful_wrapper`.
Commands outside the clamps are held at the clamp, so the robot does not fall. `deploy.yaml` must
sit next to `final.pt`. **`final_weights.pt`** is the raw checkpoint (actor, critic, P2),
byte-identical to the run's `model_35400.pt` export.

## Results (MuJoCo, xTerra's sim2sim driver, the `final.pt` in this folder)

10 kg payloads sit at +14 cm. "Speed" is the mean forward speed over the last 3 s.

| Scenario | Fell | Speed | Notes |
|---|---|---|---|
| Flat, 10 m/s command, no payload | no | **6.07 m/s** (peak 6.25) | clamped to 7 |
| Flat, 10 m/s command, 10 kg | no | 5.06 m/s | |
| Rough (dr_s2), 7 m/s, 10 kg | no | 2.84 m/s (peak 4.18) | 36.7 m in 12 s |
| PS gauntlet, 7 m/s, 10 kg | no | 3.77 m/s (peak 4.75) | 54.5 m in 15 s, pitch 21° |
| 10 cm step, 6 m/s, 10 kg | no | | stops at the step |
| 250 N × 0.1 s side push at a 7 m/s command, 10 kg | no | 5.03 m/s | |
| Spin on the spot, 4 rad/s command (0 and 10 kg) | no | | 2.00 rad/s (clamped), 0 self-collision |
| 3 m/s with 1 rad/s turn | no | 2.64 m/s | 1.01 rad/s |
| 10 m/s with 2 rad/s turn, 10 kg | no | 4.82 m/s | 0.43 rad/s (turn clamp 3 / |vx|) |
| Backward, −5 m/s command, 10 kg | no | −2.05 m/s | clamped to −2 |
| Lateral 2 m/s command, 10 kg | no | | clamped to 0.5; reaches **0.52 m/s** |

Self-collision: zero contact steps in every scenario above.

**Turn-rate cap:** spot turns without the cap gave self-collision with no payload at 2.5 rad/s
(0.2 % of steps), 3 rad/s (3.7 %) and 4 rad/s (1.4 %), and none at 2.0 rad/s. Hence the 2 rad/s cap.

**Compared with the previous submission, 11,000** (same 18-scenario battery, each with its own
wrapper; both 0 falls and 0 self-collision):

| | 11,000 | **34,900** |
|---|---|---|
| Flat, no payload | 5.43 m/s | **6.07 m/s** |
| Flat, 10 kg | 5.00 | 5.06 |
| Strafe 0.5 m/s (0 / 10 kg) | 0.26 / 0.40 | **0.52 / 0.52** |
| 6 m/s with 0.5 rad/s turn | 4.89 | **5.40** |
| Rough ground, 7 m/s, 10 kg | **3.58 / 3.62** | 2.84 / 2.81 |
| PS gauntlet, 7 m/s, 10 kg | **4.33** (58.7 m) | 3.77 (54.5 m) |

**Interactive tests** (`Terrain.py`):
- **Flat (gamma 0):** cruising at about 4.9 m/s with heading held to ±0.2°.
- **Gamma 1** (rough ground, 10 kg corner payload, uneven wheel friction, 0.87× motor effort):
  4.7–5.6 m/s, heading within ±1°, no falls through four 250 N shoves.

## Limitations

- **Top speed is about 6.1 m/s on flat ground** under the 7 m/s clamp; the goal is 6.8 m/s.
- **Rough ground with a payload:** slower than 11,000 (about 2.8 vs 3.6 m/s over the last 3 s on the
  rough scenes, and 4 m less in the 15 s gauntlet).
- **It does not climb a 10 cm full-width step.** It stops in front of it without falling.
- **Not yet tested here:** the 10 kg **corner**-payload (±7, ±7, +14 cm) curb and box-field test
  that selected 11,000.
- **Wheel contact differs between training and evaluation.** Training uses `condim` 3 with friction
  0.6, randomised; the evaluation MJCF uses `condim` 6 with 0.01 rolling friction.

## Provenance

- **35,400 run folder:** `logs/him_rsl_rl/mjlab/cgv2/highspeed/2026-11-23_21-37-42_cg_v2ft/`, task
  `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2-FT`, warm-started from `model_34900.pt`.
  `final.pt`, `final_weights.pt`, `deploy.yaml` and `agent.yaml` come from that run's goal-checker
  export `_goal/35400/export/` (same weights as `outputs/exports/cgv2ft_35400/`). Its `deploy.yaml`
  differs from 34,900's in the v2 pose height range (−0.15 m) and the wrapper's reverse clip and
  deceleration (vx −3 m/s, 3 m/s²).
- **34,900 run folder:** `logs/him_rsl_rl/mjlab/cg/highspeed/2026-11-18_11-15-33_cg_scratch/` on
  branch `privileged_predictor`, exported with
  `python scripts/export_cg.py <run>/model_34900.pt --out submission --vx-max 7 --vx-min -2 --vy-max 0.5 --wz-max 2`.
- **Previous submissions:** iteration 34,900 (commit 0da3e77), iteration 11,000 (commit 225cab1).
