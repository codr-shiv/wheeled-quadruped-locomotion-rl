# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m / 35 rad/s)

`final.pt` = `logs/speed6/18_C75/selected/model_1000.pt` (step 18 C75: action-std convergence of S75_300, method A, beta 3.0, model_1000), exported with the command clamp (vx -1.5..7.5, vy +-1.0, wz +-1.5), lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 and the zero-command wheel lock. Battery: `train/branches/eval_actionreduction.py`; files: `logs/speed6/18_C75/eval`; the S75_300 column is the same battery on the checkpoint before the std reduction (same seeds).

## Summary

| measure | final.pt | S75_300 |
|---|---|---|
| mean action std (organisers: < 0.3) | 0.250 | 1.874 |
| Terrain.py broad screen falls, 10 kg at a corner + random wheel friction (seeds 200-295 / 300-395) | 46/288 + 36/288 | 36/288 + 40/288 |
| deploy audit checks passed | 276/307 | 275/307 |
| slope battery falls (15 / 20 / 25 deg) | 0/72 | 0/72 |
| worst 5 s thigh RMS torque (N.m) | 28.32 | 28.38 |

## Speed (flat ground, m/s)

Speed probe: command ramped from rest, mean over 5-12 s. Organiser starter evaluator (`scripts/eval_policy_dhav1w.py`): step command from standstill, mean over 4-12 s.

| command | probe 0 kg | probe 10 kg | organiser 0 kg | organiser 10 kg |
|---|---|---|---|---|
| 3 | - | - | 3.25 | 3.11 |
| 4 | - | - | 4.65 | 4.52 |
| 5 | - | - | 5.58 | 5.41 |
| 5.5 | 5.93 | 5.68 | 5.94 | 5.62 |
| 6 | 6.27 | 5.81 | 6.30 | 5.76 |
| 6.5 | 6.54 | 5.94 | 6.55 | 5.80 |
| 7 | 6.72 | 5.85 | 6.72 | 5.65 |
| 7.5 | 6.85 | 4.79 | 6.80 | 4.62 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.74 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 4.69 m/s.

## Cost of transport (mechanical, deploy audit, flat)

| scenario | speed m/s | CoT |
|---|---|---|
| fwd_1mps | 0.99 | 0.217 |
| fwd_2mps | 1.99 | 0.286 |
| fwd_3mps | 3.10 | 0.324 |
| fwd_4mps | 4.52 | 0.347 |
| fwd_5mps | 5.39 | 0.386 |
| top_speed_0kg | 6.74 | 0.491 |
| top_speed_10kg | 4.69 | 0.356 |

## Push recovery (deploy audit: 250 N pushes / kicks, standing and moving)

| scenario | fell | max tilt (deg) |
|---|---|---|
| push_moving_1mps | no | 6.9 |
| push_moving_3mps | no | 6.7 |
| push_moving_5mps | no | 7.7 |
| stand_push_corner10kg | no | 7.9 |

## Lateral and yaw tracking (deploy audit)

| scenario | vx | vy | wz | fell |
|---|---|---|---|---|
| lat_+0.5mps | 0.01 | 0.37 | 0.00 | no |
| lat_+1mps | 0.05 | 0.81 | -0.00 | no |
| lat_-0.5mps | 0.01 | -0.38 | -0.00 | no |
| turn_3mps_0.8 | 2.83 | 0.02 | 0.63 | no |
| yaw_+1_mu0.4 | 0.06 | -0.00 | 1.02 | no |
| yaw_+1_mu1 | 0.04 | -0.04 | 0.99 | no |
| yaw_+1_mu1.6 | 0.05 | -0.02 | 0.98 | no |
| yaw_-1_mu1.6 | 0.05 | 0.03 | -0.97 | no |

## Payload (10 kg at the four corners, Terrain.py broad screen + fresh seeds, 576 runs)

| payload corner | falls / runs |
|---|---|
| front-left | 44/144 |
| front-right | 25/144 |
| rear-left | 5/144 |
| rear-right | 8/144 |

Audit `stand_10kg`: fell no; 10 kg flat speed at cmd 6.5: 5.94 m/s (probe).
