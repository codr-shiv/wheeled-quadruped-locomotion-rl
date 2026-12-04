# Evaluation of final.pt (simulation, official leg curve `xterra2026`)

Checkpoint `logs/speed6/17_finetune/selected/model_300.pt` (17_finetune winner (r01_m1), no action-std reduction yet); wheels at the new top speed 34.0 rad/s (XT_EVAL_WHEEL_WMAX, damping law); final mean action std **1.852** (organisers' guideline < 0.3). Files: `logs/speed6/17_finetune/eval`.

## Speed (flat ground, speed probe, final.pt unclamped)

| command m/s | 0 kg | 10 kg |
|---|---|---|
| 5.5 | 5.65 | 5.57 |
| 6 | 5.99 | 5.66 |
| 6.5 | 6.30 | 5.73 |
| 7 | 6.57 | 5.33 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.52 m/s, peak 6.69 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 5.57 m/s, peak 6.17 m/s.

## Cost of transport (mechanical, deploy audit)

| scenario | CoT |
|---|---|
| fwd_4mps | 0.353 |
| fwd_5mps | 0.390 |
| top_speed_0kg | 0.489 |
| top_speed_10kg | 0.389 |

## Push recovery (250 N pushes / kicks, deploy audit)

| scenario | fell |
|---|---|
| push_moving_1mps | no |
| push_moving_3mps | no |
| push_moving_5mps | no |
| stand_push_corner10kg | no |

## Payload (10 kg at the four corners, Terrain.py broad screen, seeds 200-295, 288 runs)

Falls 10/288.

| payload corner | falls / runs |
|---|---|
| front-left | 5/72 |
| front-right | 3/72 |
| rear-left | 1/72 |
| rear-right | 1/72 |

Deploy audit: 270/307 checks pass.
