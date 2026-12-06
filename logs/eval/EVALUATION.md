# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m / 35 rad/s)

`final.pt` = `logs/convergence/C75/selected/model_1100.pt` (C75, model_1100; docs/convergence/ACTION_STD_CONVERGENCE.md), exported with the command clamp (vx -1.5..7, vy +-1.0, wz +-1.5), lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 and the zero-command wheel lock. Battery: `train/branches/eval_ft.py`; files: `logs/convergence/C75/eval`; the FT1_300 column is the same battery on the checkpoint the stage started from (same seeds, same export flags). Checkpoint chosen automatically among C75_m1000, C75_m1100, C75_m1199 (`train/branches/eval_actionreduction.py` vetoes and choice; `logs/convergence/C75/eval/selection.json`).

## Summary

| measure | final.pt | FT1_300 |
|---|---|---|
| mean action std (organisers: < 0.3) | 0.250 | 1.815 |
| Terrain.py broad screen falls, 10 kg at a corner + random wheel friction (seeds 200-295 / 300-395) | 18/288 + 12/288 | 18/288 + 18/288 |
| the same screen with every sensor reading 20 ms late (seeds 200-295) | 100/288 | 110/288 |
| deploy audit checks passed | 277/307 | 275/307 |
| slope battery falls (15 / 20 / 25 deg) | 0/72 | 0/72 |
| worst 5 s thigh RMS torque (N.m) | 27.83 | 27.88 |

## Speed (flat ground, m/s)

Speed probe: command ramped from rest, mean over 5-12 s. Organiser starter evaluator (`scripts/eval_policy_dhav1w.py`): step command from standstill, mean over 4-12 s.

| command | probe 0 kg | probe 10 kg | organiser 0 kg | organiser 10 kg |
|---|---|---|---|---|
| 3 | - | - | 3.20 | 3.15 |
| 4 | - | - | 4.58 | 4.48 |
| 5 | - | - | 5.37 | 4.48 |
| 5.5 | 5.66 | 5.51 | 5.66 | 5.06 |
| 6 | 6.04 | 5.71 | 6.06 | 5.40 |
| 6.5 | 6.45 | 5.91 | 6.44 | 5.54 |
| 7 | 6.67 | 5.67 | 6.68 | 5.31 |
| 7.5 | 6.69 | 5.74 | 6.68 | 5.31 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.56 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 5.60 m/s.

## Cost of transport (mechanical, deploy audit, flat)

| scenario | speed m/s | CoT |
|---|---|---|
| fwd_1mps | 0.99 | 0.218 |
| fwd_2mps | 2.06 | 0.291 |
| fwd_3mps | 3.14 | 0.333 |
| fwd_4mps | 4.59 | 0.360 |
| fwd_5mps | 5.34 | 0.400 |
| top_speed_0kg | 6.56 | 0.477 |
| top_speed_10kg | 5.60 | 0.393 |

## Push recovery (deploy audit: 250 N pushes / kicks, standing and moving)

| scenario | fell | max tilt (deg) |
|---|---|---|
| push_moving_1mps | no | 8.1 |
| push_moving_3mps | no | 5.7 |
| push_moving_5mps | no | 8.8 |
| stand_push_corner10kg | no | 7.2 |

## Lateral and yaw tracking (deploy audit)

| scenario | vx | vy | wz | fell |
|---|---|---|---|---|
| lat_+0.5mps | 0.01 | 0.41 | 0.00 | no |
| lat_+1mps | 0.04 | 0.81 | 0.00 | no |
| lat_-0.5mps | 0.01 | -0.41 | -0.00 | no |
| turn_3mps_0.8 | 2.90 | 0.04 | 0.64 | no |
| yaw_+1_mu0.4 | 0.07 | 0.01 | 1.04 | no |
| yaw_+1_mu1 | 0.06 | -0.05 | 0.99 | no |
| yaw_+1_mu1.6 | 0.05 | -0.02 | 0.95 | no |
| yaw_-1_mu1.6 | 0.05 | 0.04 | -0.93 | no |

## Payload (10 kg at the four corners, Terrain.py broad screen + fresh seeds, 576 runs)

| payload corner | falls / runs |
|---|---|
| front-left | 16/144 |
| front-right | 11/144 |
| rear-left | 1/144 |
| rear-right | 2/144 |

Audit `stand_10kg`: fell no; 10 kg flat speed at cmd 6.5: 5.91 m/s (probe).
