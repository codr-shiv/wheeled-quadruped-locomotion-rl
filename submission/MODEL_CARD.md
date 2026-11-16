# Model card: DHAV-Hy high-speed locomotion (CG policy, iteration 11,000)

A velocity-tracking policy for the DHAV-Hy wheeled quadruped. It drives on the wheels and adds leg
strokes above the wheels' rolling limit (about 3.44 m/s). It handles forward, backward, sideways and
turning commands. Iteration 11,000 of the from-scratch run `cg_scratch`
(`2026-11-16_05-31-08_cg_scratch/model_11000.pt`), trained under the problem-statement randomisation.
Chosen for robustness: with a 10 kg corner payload on 10 cm curbs and dense box fields it never fell
(0 of 12 runs), while the fastest checkpoint, 4,400, fell in 3 of 6. Its flat top speed is within
0.1 m/s of 4,400's.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, trained from iteration 0.
- **Robot:** DHAV-Hy, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) and 4 driven wheels.
- **Algorithm:** `rsl_rl` PPO (`CgPPO`). The critic is an MLP with privileged inputs; those go to the
  critic only, because the actor is blind.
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
| Forward clamp | **[−3.0, +6.5] m/s** |
| Forward slew | rise ≤ 3 m/s², fall ≤ 3 m/s² (a stop from 6.5 m/s takes about 2.2 s) |
| Lateral clamp | **±0.5 m/s**, the trained range |
| Turn-rate clamp | `min(2.0, max(0.3, 3.0 / |vx|))` rad/s: 2.0 rad/s standing, 0.46 rad/s at 6.5 m/s (3 m/s² lateral) |
| Heading hold | integrated gyro vs integrated yaw command; the error (±0.5 rad) is written into the wheel slots of `joint_pos`, gain 2.0 |

The speed curriculum reached a 6.0 m/s cap and −2 m/s reverse. For commands up to the 6.5 m/s clamp
it holds its own top speed (about 5.0 m/s) and does not fall; reverse at the −3 m/s clamp was tested
(below). `deploy.yaml` must sit next to `final.pt`. Its
`twist_command` block lists the training range; `stateful_wrapper` lists the clamps above.
**`final_weights.pt`** is the raw checkpoint (actor, critic, P2).

## Results (MuJoCo, the `final.pt` in this folder, sensor noise as in training)

Live tester (`scripts/live_mujoco_dr.py`) with PS randomisation (motor gains, friction, delay, encoder
bias, sensor noise); 10 kg payloads at +14 cm, "corner" = (±7, ±7, +14) cm.

| Scenario | Fell | Result |
|---|---|---|
| Flat, 10 m/s command (clamped 6.5), no payload, 106 s | no | 4.69 m/s mean, 491 m |
| Flat, 10 m/s command, 10 kg centred | no | 5.41 m/s mean (other randomisation draw) |
| Hard stop from a 10 m/s command, 10 kg corner, 3 seeds | no | 0 falls |
| Full-width 10 cm curbs, 10 kg corner, 3 m/s | no | 2.24 m/s |
| Full-width 10 cm curbs, 10 kg corner, 6 m/s | no | 4.11 m/s |
| Dense box field up to 10 cm, 10 kg corner, 3 m/s | no | 2.39 m/s |
| Dense box field up to 10 cm, 10 kg corner, 6 m/s | no | 5.20 m/s |
| Backward, −5 m/s command, 10 kg (sim2sim) | no | −3.01 m/s (clamped to −3) |
| 10 m/s with 2 rad/s turn, 10 kg (sim2sim) | no | 0.47 rad/s at 4.7 m/s (turn clamp 3 / |vx|) |
| Spin on the spot, 4 rad/s command, 10 kg (sim2sim) | no | 2.00 rad/s (clamped to 2) |
| Lateral 1 m/s command, 10 kg (sim2sim) | no | clamped to 0.5; reaches 0.40 m/s |

Earlier obstacle comparison (10 kg corner, 10 cm curbs and box field, 3 and 6 m/s, 8 runs each):
11,000 0 falls, 9,600 1, 4,400 3 of 6 valid runs.

**Goal checks** (MuJoCo, 10 m/s command, flat, plain driver): 0 kg 4.97 m/s (peak 5.13), 10 kg
4.44 m/s, 0 falls, turning ratio 1.00 (spot 2 rad/s) and 1.00 (0.5 rad/s at 5 m/s), 250 N push
survived.

## Limitations

- **Top speed is about 5.0 m/s** despite the 6.5 m/s clamp; the goal is 6.8 m/s. Training continues.
- **Slightly slower with 10 kg** in the plain goal check (4.44 m/s) than iteration 4,400 (4.84).
- **Turn rate at speed** is limited by the clamp to 3 m/s² lateral acceleration (0.46 rad/s at 6.5 m/s).
- **A stop from full speed takes about 2.2 s** (3 m/s² command fall rate, chosen for safety).

## Provenance

- **Run folder:** `logs/him_rsl_rl/mjlab/cg/highspeed/2026-11-16_05-31-08_cg_scratch/` on branch
  `privileged_predictor`. `deploy.yaml` comes from `params/deploy_model_11000.yaml`.
- **Export:**

  ```
  python scripts/export_cg.py <run>/model_11000.pt --out submission --vx-min -3 --vx-max 6.5 --vy-max 0.5 \
      --wz-max 2.0 --ax 3.0 --ax-down 3.0
  ```
