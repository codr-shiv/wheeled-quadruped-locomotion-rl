# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m / 35 rad/s)

`final.pt` = `logs/convergence/C75/selected/model_1000.pt` (C75, model_1000; docs/convergence/C75.md), exported with the command clamp (vx -1.5..7, vy +-1.0, wz +-1.5), lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 and the zero-command wheel lock. Battery: `train/branches/eval_ft.py`; files: `logs/convergence/C75/eval`; the FT1_300 column is the same battery on the checkpoint this stage started from (same seeds, same export flags).

## Summary

| measure | final.pt | FT1_300 |
|---|---|---|
| mean action std (organisers: < 0.3) | 0.250 | 1.815 |
| Terrain.py broad screen falls, 10 kg at a corner + random wheel friction (seeds 200-295 / 300-395) | 17/288 + 15/288 | 18/288 + 18/288 |
| the same screen with every sensor reading 20 ms late (seeds 200-295) | 107/288 | 110/288 |
| deploy audit checks passed | 275/307 | 275/307 |
| slope battery falls (15 / 20 / 25 deg) | 0/72 | 0/72 |
| worst 5 s thigh RMS torque (N.m) | 27.90 | 27.88 |

## Speed (flat ground, m/s)

Speed probe: command ramped from rest, mean over 5-12 s. Organiser starter evaluator (`scripts/eval_policy_dhav1w.py`): step command from standstill, mean over 4-12 s.

| command | probe 0 kg | probe 10 kg | organiser 0 kg | organiser 10 kg |
|---|---|---|---|---|
| 3 | - | - | 3.18 | 3.13 |
| 4 | - | - | 4.57 | 4.46 |
| 5 | - | - | 5.35 | 4.41 |
| 5.5 | 5.64 | 5.51 | 5.65 | 5.07 |
| 6 | 6.02 | 5.69 | 6.03 | 5.38 |
| 6.5 | 6.41 | 5.91 | 6.42 | 5.57 |
| 7 | 6.66 | 5.67 | 6.70 | 5.28 |
| 7.5 | 6.67 | 5.72 | 6.70 | 5.28 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.56 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 5.52 m/s.

## Cost of transport (mechanical, deploy audit, flat)

| scenario | speed m/s | CoT |
|---|---|---|
| fwd_1mps | 0.99 | 0.218 |
| fwd_2mps | 2.07 | 0.291 |
| fwd_3mps | 3.12 | 0.330 |
| fwd_4mps | 4.57 | 0.360 |
| fwd_5mps | 5.33 | 0.403 |
| top_speed_0kg | 6.56 | 0.480 |
| top_speed_10kg | 5.52 | 0.393 |

## Push recovery (deploy audit: 250 N pushes / kicks, standing and moving)

| scenario | fell | max tilt (deg) |
|---|---|---|
| push_moving_1mps | no | 8.1 |
| push_moving_3mps | no | 5.6 |
| push_moving_5mps | no | 7.8 |
| stand_push_corner10kg | no | 7.3 |

## Lateral and yaw tracking (deploy audit)

| scenario | vx | vy | wz | fell |
|---|---|---|---|---|
| lat_+0.5mps | 0.02 | 0.41 | 0.00 | no |
| lat_+1mps | 0.04 | 0.82 | 0.00 | no |
| lat_-0.5mps | 0.02 | -0.42 | -0.00 | no |
| turn_3mps_0.8 | 2.91 | 0.05 | 0.62 | no |
| yaw_+1_mu0.4 | 0.08 | 0.02 | 1.05 | no |
| yaw_+1_mu1 | 0.06 | -0.04 | 0.99 | no |
| yaw_+1_mu1.6 | 0.06 | -0.04 | 0.95 | no |
| yaw_-1_mu1.6 | 0.06 | 0.01 | -0.95 | no |

## Payload (10 kg at the four corners, Terrain.py broad screen + fresh seeds, 576 runs)

| payload corner | falls / runs |
|---|---|
| front-left | 18/144 |
| front-right | 12/144 |
| rear-left | 1/144 |
| rear-right | 1/144 |

Audit `stand_10kg`: fell no; 10 kg flat speed at cmd 6.5: 5.91 m/s (probe).
