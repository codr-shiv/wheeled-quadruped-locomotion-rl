# Model card: DHAV-Hy high-speed rolling baseline

A blind, single-policy rolling controller for DHAV-Hy, trained for maximum sustained forward speed under the problem statement's robustness conditions.

## Overview
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF (12 leg joints and 4 driven wheels). Robot description and actuator limits unchanged.
- **Policy:** stock architecture, MLP 360 → 512 → 256 → 128 → 16, ELU (~351k parameters), trained with `rsl_rl` PPO.
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity targets.
- **Training code:** branch `approach/baseline` (task `xTerra-Mjlab-Velocity-Dhav1w-B0-B1`).

## Interfaces
- **Observation (360):** the stock contract. 6-frame history, term-major, oldest first. Per frame: velocity command 3, base angular velocity 3, projected gravity 3, joint positions 16, joint velocities 16, last action 16, base-pose command 3.
- **Action (16):** per leg (FL, FR, RL, RR): hip, thigh, calf position offsets and the wheel velocity target.
- **`deploy.yaml`:** `twist_command.lin_vel_x = [-0.5, 3.3]`.

## Training
- **Speed curriculum:** tracking-gated, with commands sampled near the current speed (ACS).
- **Disturbance curriculum:** performance-gated, for the push and COM offset.
- **Randomisation:** payload, COM offset, lateral force push, friction, uneven terrain and obstacles, actuator delay, sensor noise, encoder bias.
- **Terminations:** tilt, trunk contact, self-collision.
- **Mirror loss:** left-right.

## Evaluation (simulation, xTerra's evaluator)
| Test | Result |
|---|---|
| Sustained top speed (flat) | **3.25 m/s**, 0 falls up to 5 m/s commands |
| 100 m dash from standing | **31.3 s**, holds a straight line |
| 10 kg payload at all 8 COM corners (±7 cm, 0 / +14 cm) | 16/16 clean, 3.1–3.2 m/s |
| 250 N × 0.1 s push with 10 kg (standing, 2 m/s, full speed) | all survived |
| Friction 0.2–1.0 | full speed |
| Uneven ground up to 10 cm | no falls |
| Swinging payload / 85% motor torque | no falls |
| Yaw at full speed (±0.5 rad/s command) | ~0.4 rad/s |
| Zero command, 10 s | 5 mm drift |

## Known limitations
- No lateral motion; yaw in place is not tracked (yaw at speed is).
- Mid-speed commands overshoot (e.g. 2.0 → 2.4 m/s).
- Body-pose commands are ignored.
- Not hardware-validated.

## Export
`python scripts/export_final.py <model_N.pt> --lin-vel-x-max 3.3`, then `python scripts/export_final.py --check submission/final.pt`.
