# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m / 35 rad/s)

`final.pt` = `logs/speed6/19_C75/selected/model_1000.pt` (step 19 C75: action-std convergence of E75_399, method A, beta 3.0, model_1000), exported with the command clamp (vx -1.5..7.5, vy +-1.0, wz +-1.5), lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 and the zero-command wheel lock. Battery: `train/branches/eval_c75.py`; files: `logs/speed6/19_C75/eval`; the E75_399 column is the same battery on the checkpoint before the std reduction (same seeds).

## Summary

| measure | final.pt | E75_399 |
|---|---|---|
| mean action std (organisers: < 0.3) | 0.250 | 1.864 |
| Terrain.py broad screen falls, 10 kg at a corner + random wheel friction (seeds 200-295 / 300-395) | 35/288 + 25/288 | 39/288 + 29/288 |
| the same screen with every sensor reading 20 ms late (seeds 200-295) | 123/288 | 122/288 |
| deploy audit checks passed | 279/307 | 280/307 |
| slope battery falls (15 / 20 / 25 deg) | 0/72 | 0/72 |
| worst 5 s thigh RMS torque (N.m) | 29.04 | 29.14 |

## Speed (flat ground, m/s)

Speed probe: command ramped from rest, mean over 5-12 s. Organiser starter evaluator (`scripts/eval_policy_dhav1w.py`): step command from standstill, mean over 4-12 s.

| command | probe 0 kg | probe 10 kg | organiser 0 kg | organiser 10 kg |
|---|---|---|---|---|
| 3 | - | - | 3.25 | 3.13 |
| 4 | - | - | 4.82 | 4.17 |
| 5 | - | - | 5.71 | 3.35 |
| 5.5 | 6.17 | 5.79 | 6.21 | 4.55 |
| 6 | 6.54 | 5.99 | 6.55 | 5.25 |
| 6.5 | 6.80 | 6.10 | 6.79 | 5.52 |
| 7 | 6.94 | 5.98 | 6.94 | 5.46 |
| 7.5 | 7.03 | 5.04 | 6.96 | 4.69 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.93 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 4.98 m/s.

## Cost of transport (mechanical, deploy audit, flat)

| scenario | speed m/s | CoT |
|---|---|---|
| fwd_1mps | 0.98 | 0.221 |
| fwd_2mps | 1.96 | 0.286 |
| fwd_3mps | 3.12 | 0.319 |
| fwd_4mps | 4.67 | 0.350 |
| fwd_5mps | 5.47 | 0.390 |
| top_speed_0kg | 6.93 | 0.525 |
| top_speed_10kg | 4.98 | 0.373 |

## Push recovery (deploy audit: 250 N pushes / kicks, standing and moving)

| scenario | fell | max tilt (deg) |
|---|---|---|
| push_moving_1mps | no | 7.1 |
| push_moving_3mps | no | 6.5 |
| push_moving_5mps | no | 9.4 |
| stand_push_corner10kg | no | 8.4 |

## Lateral and yaw tracking (deploy audit)

| scenario | vx | vy | wz | fell |
|---|---|---|---|---|
| lat_+0.5mps | 0.02 | 0.34 | 0.01 | no |
| lat_+1mps | 0.06 | 0.77 | 0.00 | no |
| lat_-0.5mps | -0.01 | -0.30 | -0.00 | no |
| turn_3mps_0.8 | 2.80 | -0.02 | 0.62 | no |
| yaw_+1_mu0.4 | 0.05 | -0.01 | 1.03 | no |
| yaw_+1_mu1 | 0.05 | -0.04 | 0.97 | no |
| yaw_+1_mu1.6 | 0.05 | -0.04 | 0.94 | no |
| yaw_-1_mu1.6 | 0.05 | 0.05 | -0.93 | no |

## Payload (10 kg at the four corners, Terrain.py broad screen + fresh seeds, 576 runs)

| payload corner | falls / runs |
|---|---|
| front-left | 29/144 |
| front-right | 22/144 |
| rear-left | 5/144 |
| rear-right | 4/144 |

Audit `stand_10kg`: fell no; 10 kg flat speed at cmd 6.5: 6.10 m/s (probe).
