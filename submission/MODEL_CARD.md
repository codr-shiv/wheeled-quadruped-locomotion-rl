# Model card: DHAV-Hy high-speed locomotion (CG policy, iteration 4,400)

A velocity-tracking policy for the DHAV-Hy wheeled quadruped. It drives on the wheels and adds leg
strokes above the wheels' rolling limit (about 3.44 m/s). It handles forward, backward, sideways and
turning commands. Iteration 4,400 of the from-scratch run `cg_scratch`
(`2026-11-15_22-42-58_cg_scratch/model_4400.pt`), trained under the problem-statement randomisation.
It has the highest flat top speed of every checkpoint tested (MuJoCo goal checks up to 11,200).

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

The speed curriculum reached a 5.4 m/s cap and −2 m/s reverse. For commands up to the 6.5 m/s clamp
it holds its own top speed (about 5.1 m/s) and does not fall; reverse at the −3 m/s clamp was tested
(below). `deploy.yaml` must sit next to `final.pt`. Its
`twist_command` block lists the training range; `stateful_wrapper` lists the clamps above.
**`final_weights.pt`** is the raw checkpoint (actor, critic, P2).

## Results (MuJoCo, the `final.pt` in this folder, sensor noise as in training)

| Scenario | Fell | Result |
|---|---|---|
| Flat, 7 m/s command, no payload, 30 s | no | 5.08 m/s mean, 152 m, 1.4 m sideways drift |
| Flat, 7 m/s command, PS randomisation (gains, friction, delay, noise) | no | 5.21 m/s |
| Same, extreme randomisation | no | 5.26 m/s |
| Same, 10 kg payload | no | 4.90 m/s |
| Hard stop from a 10 m/s command (clamped 6.5), 10 kg at (+7, +7, +14) cm, 3 seeds | no | 0 falls (also 0 at 4 and 6 m/s² fall limits) |
| Backward, −5 m/s command, 10 kg | no | −3.02 m/s (clamped to −3) |
| 10 m/s with 2 rad/s turn, 10 kg | no | 0.49 rad/s at 4.3 m/s (turn clamp 3 / |vx|) |
| Spin on the spot, 4 rad/s command, 10 kg | no | 2.00 rad/s (clamped to 2) |
| Lateral 1 m/s command, 10 kg | no | clamped to 0.5; reaches only about 0.09 m/s |
| Dense 10 cm box field (20–40 m), 7 m/s, no payload | no | 4.4 m/s in the field, 5.2 m/s after it |
| Same field, 10 kg at (+7, +7, +14) cm | no | 4.1–4.9 m/s |

**Goal checks** (MuJoCo, 10 m/s command, flat): 0 kg 5.07 m/s, 10 kg 4.68–4.84 m/s, 0 falls, turning
ratio 1.00 (spot 2 rad/s and 0.5 rad/s at 5 m/s), 250 N push survived.

## Limitations

- **Top speed is about 5.1 m/s** despite the 6.5 m/s clamp; the goal is 6.8 m/s.
- **Obstacles with a heavy payload:** with 10 kg (up to the +7, ±7, +14 cm corner) on full-width 10 cm
  curbs or a dense box field, it fell in 3 of 6 valid runs (at 3 and 6 m/s commands). Later checkpoints of
  the same run (9,600: 1 of 8; 11,000: 0 of 8) are more robust here and only slightly slower (4.90 /
  4.97 m/s at 0 kg, 4.75 / 4.44 at 10 kg).
- **Lateral tracking is weak:** it reaches only about 0.1–0.4 m/s of a lateral command.
- **Turn rate at speed** is limited by the clamp to 3 m/s² lateral acceleration (0.46 rad/s at 6.5 m/s).

## Provenance

- **Run folder:** `logs/him_rsl_rl/mjlab/cg/highspeed/2026-11-15_22-42-58_cg_scratch/` on branch
  `privileged_predictor`. `deploy.yaml` comes from `params/deploy_model_4400.yaml`.
- **Export:**

  ```
  python scripts/export_cg.py <run>/model_4400.pt --out submission --vx-min -3 --vx-max 6.5 --vy-max 0.5 \
      --wz-max 2.0 --ax 3.0 --ax-down 3.0
  ```
