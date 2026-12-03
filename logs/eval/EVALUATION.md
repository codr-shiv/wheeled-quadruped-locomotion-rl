# Evaluation of final.pt (simulation, official leg curve `xterra2026`)

Checkpoint `logs/speed6/14_x2_std/selected/model_999.pt` (X2 + action-std reduction); final mean action std **0.250** (organisers' guideline < 0.3). Files: `logs/speed6/14_x2_std/eval`.

## Speed (flat ground, speed probe, final.pt unclamped)

| command m/s | 0 kg | 10 kg |
|---|---|---|
| 5.5 | 5.68 | 5.55 |
| 6 | 6.06 | 5.80 |
| 6.5 | 6.37 | 5.79 |
| 7 | 6.62 | 5.29 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.48 m/s, peak 6.75 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 5.16 m/s, peak 6.05 m/s.

## Cost of transport (mechanical, deploy audit)

| scenario | CoT |
|---|---|
| fwd_4mps | 0.353 |
| fwd_5mps | 0.394 |
| top_speed_0kg | 0.502 |
| top_speed_10kg | 0.402 |

## Push recovery (250 N pushes / kicks, deploy audit)

| scenario | fell |
|---|---|
| push_moving_1mps | no |
| push_moving_3mps | no |
| push_moving_5mps | no |
| stand_push_corner10kg | no |

## Payload (10 kg at the four corners, Terrain.py broad screen, seeds 200-295, 288 runs)

Falls 6/288.

| payload corner | falls / runs |
|---|---|
| front-left | 5/72 |
| front-right | 1/72 |
| rear-left | 0/72 |
| rear-right | 0/72 |

Deploy audit: 279/307 checks pass.

## Fresh seeds (864 never-used runs: seeds 600-695, 700-795, 1700-1795 x cruise / stop-go / steer)

| policy | falls / 864 | trips per min | unrecovered trips |
|---|---|---|---|
| X2 model_399 (before the std reduction) | 8/864 | 1.58 | 181 |
| **final.pt (X2 + std reduction)** | **22/864** | 1.61 | 168 |

The std reduction (mean action std 1.71 -> 0.25) kept the speed (speed objective 6.055 -> 6.017 m/s)
but raised the fall rate on these fresh seeds from 0.9 % to 2.5 %. Records: logs/speed6/14_x2_std/eval/result.json.
