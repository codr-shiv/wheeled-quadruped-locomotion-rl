# Model card: DHAV-Hy high-speed locomotion (CG policy, iteration 4,200)

A velocity-tracking policy for the DHAV-Hy wheeled quadruped. It drives on the wheels and adds leg
strokes above the wheels' rolling limit (about 3.44 m/s). It handles forward, backward, sideways and
turning commands. Iteration 4,200 of the from-scratch run `cg_scratch`
(`2026-11-15_17-50-11_cg_scratch/model_4200.pt`), trained under the problem-statement randomisation.
Of every checkpoint tested, it is the best on speed and robustness together.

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
| Forward clamp | **[−2.0, +7.0] m/s**: backward clipped at −2.0, forward at 7.0 |
| Forward slew | rise ≤ 3 m/s², fall ≤ 6 m/s² |
| Lateral clamp | **±0.5 m/s**, the trained range and the largest value that stayed fully stable (see Results) |
| Turn-rate clamp | `min(4.0, max(0.3, 3.0 / |vx|))` rad/s |
| Heading hold | integrated gyro vs integrated yaw command; the error (±0.5 rad) is written into the wheel slots of `joint_pos`, gain 2.0 |

The policy was trained up to 5.0 m/s forward. For commands between about 5 and 7 m/s it holds its
own top speed (about 5.0 m/s) and does not fall. `deploy.yaml` must sit next to `final.pt`. Its
`twist_command` block lists the training range; `stateful_wrapper` lists the clamps above.
**`final_weights.pt`** is the raw checkpoint (actor, critic, P2).

## Results (MuJoCo, xTerra's sim2sim driver, the `final.pt` in this folder)

| Scenario | Fell | Mean vx (last 3 s) | Peak vx | Notes |
|---|---|---|---|---|
| Flat, 7 m/s command, no payload | no | 4.97 m/s | 5.17 | yaw 1.2° at the end |
| Flat, 10 m/s command, no payload | no | 4.97 m/s | 5.17 | clamped to 7 |
| Flat, 7 m/s command, 10 kg at +14 cm | no | 4.70 m/s | 4.83 | |
| Rough (dr_s2), 7 m/s, 10 kg | no | 3.50 m/s | 4.07 | roll 7°, pitch 13° |
| Rough (dr_s4), 7 m/s, 10 kg | no | 3.55 m/s | 4.08 | |
| PS gauntlet, 7 m/s, 10 kg | no | 3.92 m/s | 4.59 | pitch 19.5° |
| 250 N × 0.1 s side push at a 7 m/s command, 10 kg | no | 4.70 m/s | | |
| Spin on the spot, 2 rad/s | no | | | 2.00 rad/s (1.00×) |
| 7 m/s command with 1.0 rad/s turn | no | 4.58 m/s | | 0.43 rad/s (turn clamp 3 / |vx|) |
| Backward, −5 m/s command | no | −2.03 m/s | | clamped to −2 |
| Lateral 2 m/s command, standing | no | | | clamped to 0.5 |
| 4 m/s + lateral 2 m/s, 10 kg | no | 3.28 m/s | | yaw 11.5° |
| 10 cm step at a 3 / 7 m/s command | no | | | **stops at the step** |

Self-collision: zero contact steps in every scenario.

**Lateral sweep, with the clamp opened**, 10 s each at 0 and 10 kg:
- **Falls:** none at any lateral command from 0.3 to 1.5 m/s.
- **At 0.5 m/s or less:** yaw drift ≤ 13.6° and roll ≤ 12°.
- **At 0.8 m/s with 3 m/s forward:** yaw drift 15–24° and roll 16–18°.

Hence the ±0.5 m/s clamp.

**MuJoCo goal checks** (10 m/s command, flat, unclamped export):

| Iteration | No payload | 10 kg | Falls | Turning (spot / 5 m/s) | Push |
|---|---|---|---|---|---|
| 4,000 | 4.58 | 3.60 | 0 | 1.00 / 1.00 | survived |
| **4,200** | **4.84** | **4.74** | 0 | 1.00 / 1.00 | survived |
| 4,800 | 4.62 | 4.51 | 0 | 1.00 / 1.00 | survived |
| 5,000 | 4.36 | 3.33 | 0 | 1.00 / 1.00 | survived |

## Limitations

- **Top speed is about 5.0 m/s** despite the 7 m/s clamp; the goal is 6.8 m/s.
- **Lateral tracking is weak:** the robot reaches only about 0.05–0.4 m/s of a lateral command.
- **It does not climb a 10 cm step.** It stops in front of it without falling.
- **Heading under a corner payload:** with a 7 cm xy offset and very uneven wheel friction, heading
  can drift 10–35°, and a shove in the middle of a turn at speed can spin it out.

## Provenance

- **Run folder:** `logs/him_rsl_rl/mjlab/cg/highspeed/2026-11-15_17-50-11_cg_scratch/` on branch
  `privileged_predictor`. `deploy.yaml` comes from `params/deploy_model_4200.yaml`.
- **Export:**

  ```
  python scripts/export_cg.py <run>/model_4200.pt --out submission --vx-max 7 --vx-min -2 --vy-max 0.5
  ```
