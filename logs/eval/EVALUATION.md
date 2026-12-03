# Evaluation of final.pt (simulation, official leg curve `xterra2026`)

Checkpoint `logs/speed6/14_wheel34/selected/model_400.pt` (X2 -> wheel34; action-std reduction not yet applied); wheels at the new top speed 34 rad/s (XT_WHEEL_W, damping law); final mean action std **1.595** (organisers' guideline < 0.3). Files: `logs/speed6/eval_wheel34/wheel34_final`.

## Speed (flat ground, speed probe, final.pt unclamped)

| command m/s | 0 kg | 10 kg |
|---|---|---|
| 5.5 | 5.56 | 5.15 |
| 6 | 5.80 | 4.56 |
| 6.5 | 5.84 | 4.17 |
| 7 | 5.32 | 3.90 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 5.27 m/s, peak 5.41 m/s.

Audit `top_speed_10kg` (ramp to 8 m/s): mean 3.89 m/s, peak 3.94 m/s.

## Cost of transport (mechanical, deploy audit)

| scenario | CoT |
|---|---|
| fwd_4mps | 0.528 |
| fwd_5mps | 0.561 |
| top_speed_0kg | 0.672 |
| top_speed_10kg | 0.512 |

## Push recovery (250 N pushes / kicks, deploy audit)

| scenario | fell |
|---|---|
| push_moving_1mps | no |
| push_moving_3mps | no |
| push_moving_5mps | no |
| stand_push_corner10kg | no |

## Payload (10 kg at the four corners, Terrain.py broad screen, seeds 200-295, 288 runs)

Falls 1/288.

| payload corner | falls / runs |
|---|---|
| front-left | 0/72 |
| front-right | 1/72 |
| rear-left | 0/72 |
| rear-right | 0/72 |

Deploy audit: 279/307 checks pass.
