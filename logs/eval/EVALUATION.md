# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m)

`final.pt` = `logs/finetune/FT1/selected/model_300.pt` (FT1, `docs/finetune/FT1.md`), with the command clamp (vx -1.5..7.0, vy +-1.0, wz +-1.5), lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 and the zero-command wheel lock. Source: the fine-tune search's evaluation of the exported checkpoint, wheels capped at 34 rad/s (`logs/finetune/FT1/gpu3_r01_m1/eval`; deploy audit and slopes in `logs/finetune/FT1/gpu3_r01_m1/eval/S4V/gates/300`). Written by `train/branches/evaluation_from_search.py`; `python train/run_all.py --export` replaces it with the full submission battery (`train/branches/eval_ft.py`).

## Summary

| measure | final.pt |
|---|---|
| mean action std | 1.82 |
| Terrain.py broad screen falls, 10 kg at a corner + random per-wheel friction (seeds 200+ / fresh 800+) | 13/288 + 13/288 |
| deploy audit checks passed | 276/307 |
| slope battery falls (15 / 20 / 25 deg) | 0/72 |
| worst 5 s thigh RMS torque (N.m), 0 / 10 kg at 5.5-7.0 m/s | 27.34 |

## Speed (flat ground, m/s; command ramped from rest, mean over 5-12 s)

| command | 0 kg (34 rad/s) | 10 kg (34 rad/s) | 0 kg (33 rad/s) | 10 kg (33 rad/s) | 0 kg (35 rad/s) | 10 kg (35 rad/s) |
|---|---|---|---|---|---|---|
| 3 | 3.27 | 3.23 | - | - | - | - |
| 5.5 | 5.66 | 5.48 | - | - | - | - |
| 6 | 6.04 | 5.70 | 6.06 | 5.63 | 6.01 | 5.68 |
| 6.5 | 6.41 | 5.77 | 6.42 | 5.44 | 6.39 | 5.93 |
| 7 | 6.60 | 5.04 | 6.51 | 4.68 | 6.66 | 5.65 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.59 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 5.57 m/s.

## Cost of transport (mechanical, deploy audit, flat)

| scenario | speed m/s | CoT |
|---|---|---|
| fwd_1mps | 0.99 | 0.219 |
| fwd_2mps | 2.07 | 0.292 |
| fwd_3mps | 3.12 | 0.332 |
| fwd_4mps | 4.58 | 0.360 |
| fwd_5mps | 5.33 | 0.403 |
| top_speed_0kg | 6.59 | 0.474 |
| top_speed_10kg | 5.57 | 0.388 |

## Push recovery (deploy audit: 250 N pushes / kicks, standing with 10 kg and moving)

| scenario | fell | max tilt (deg) |
|---|---|---|
| push_moving_1mps | no | 8.0 |
| push_moving_3mps | no | 5.4 |
| push_moving_5mps | no | 6.9 |
| stand_push_corner10kg | no | 7.3 |

## Lateral and yaw tracking (deploy audit)

| scenario | vx | vy | wz | fell |
|---|---|---|---|---|
| lat_+0.5mps | 0.02 | 0.41 | 0.02 | no |
| lat_+1mps | 0.04 | 0.82 | 0.02 | no |
| lat_-0.5mps | 0.02 | -0.42 | -0.01 | no |
| turn_3mps_0.8 | 2.91 | 0.05 | 0.62 | no |
| yaw_+1_mu0.4 | 0.08 | 0.02 | 1.05 | no |
| yaw_+1_mu1 | 0.06 | -0.04 | 0.99 | no |
| yaw_+1_mu1.6 | 0.05 | -0.04 | 0.95 | no |
| yaw_-1_mu1.6 | 0.06 | 0.03 | -0.95 | no |

## Payload (10 kg at a corner: +-7 cm in x and y, +14 cm in z; Terrain.py screen + fresh seeds, 576 runs)

| payload corner | falls / runs |
|---|---|
| front-left | 11/144 |
| front-right | 11/144 |
| rear-left | 2/144 |
| rear-right | 2/144 |

Audit `stand_10kg`: fell no.
