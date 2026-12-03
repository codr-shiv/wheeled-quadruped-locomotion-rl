# Evaluation of final.pt (simulation, official leg curve `xterra2026`)

`final.pt` = `logs/speed6/14_x2_std/selected/model_999.pt` (X2 + action-std reduction, mean action std **0.250**,
organisers' guideline < 0.3) + zero-command wheel lock + **heading hold** (gain 2.0) + command clamp to the trained
range (vx -1.5..7.0 m/s, vy ±1.0 m/s, wz ±1.5 rad/s) + lateral-acceleration envelope.
Re-evaluated on the shipped final.pt on 2026-12-03 (`logs/eval/hh/run.sh`; deploy audit and Terrain.py screen, 14
workers). The results before the heading hold are kept in `logs/eval/pre_heading_hold/`.

## Speed (flat ground, speed probe on the unclamped export; the heading hold does not change speed)

| command m/s | 0 kg | 10 kg |
|---|---|---|
| 5.5 | 5.68 | 5.55 |
| 6 | 6.06 | 5.80 |
| 6.5 | 6.37 | 5.79 |
| 7 | 6.62 | 5.29 |

Audit `top_speed_0kg` (ramp to 8 m/s): mean 6.47 m/s, peak 6.76 m/s (before: 6.48 / 6.75).

Audit `top_speed_10kg` (ramp to 8 m/s): mean 5.20 m/s, peak 6.13 m/s (before: 5.16 / 6.05).

## Cost of transport (mechanical, deploy audit)

| scenario | CoT | before |
|---|---|---|
| fwd_4mps | 0.353 | 0.353 |
| fwd_5mps | 0.395 | 0.394 |
| top_speed_0kg | 0.500 | 0.502 |
| top_speed_10kg | 0.404 | 0.402 |

## Push recovery (250 N pushes / kicks, deploy audit)

| scenario | fell |
|---|---|
| push_moving_1mps | no |
| push_moving_3mps | no |
| push_moving_5mps | no |
| stand_push_corner10kg | no |

## Payload (10 kg at the four corners, Terrain.py broad screen, seeds 200-295, 288 runs)

Falls 7/288 (before: 6/288). Terrain.py runs its own heading hold outside the policy, so the in-policy hold
changes little here; the falls are on different seeds (run-to-run noise).

| payload corner | falls / runs | before |
|---|---|---|
| front-left | 6/72 | 5/72 |
| front-right | 1/72 | 1/72 |
| rear-left | 0/72 | 0/72 |
| rear-right | 0/72 | 0/72 |

Deploy audit: 279/307 checks pass (before: 279/307). The failing checks are the same as before (lateral,
yaw-in-place and turning smoothness thresholds, onset wheel lift, height at 5 m/s, top-speed 10 kg self-clearance)
plus one borderline contact-force fraction on `turn_3mps_0.8` (0.035 vs 0.025); `lat_+1mps` hips now passes.
`fwd_3mps` was re-run alone (`logs/eval/hh/audit_fwd3/`) after a scene-file read race between parallel workers.

## Heading hold (flat, no turn commanded, 20 s, scripts/sim2sim_mujoco_dhav1w.py)

| command | sideways drift without | with heading hold | mean speed |
|---|---|---|---|
| 2 m/s | 1.02 m | 0.06 m | 2.00 m/s |
| 4 m/s | 0.77 m | 0.22 m | 4.19 m/s |
| 6 m/s | 0.68 m | 0.25 m | 5.58 m/s |

## Fresh seeds (measured before the heading hold; 864 never-used runs: seeds 600-695, 700-795, 1700-1795 x cruise / stop-go / steer)

| policy | falls / 864 | trips per min | unrecovered trips |
|---|---|---|---|
| X2 model_399 (before the std reduction) | 8/864 | 1.58 | 181 |
| **final.pt (X2 + std reduction)** | **22/864** | 1.61 | 168 |

The std reduction (mean action std 1.71 -> 0.25) kept the speed (speed objective 6.055 -> 6.017 m/s)
but raised the fall rate on these fresh seeds from 0.9 % to 2.5 %. Records: logs/speed6/14_x2_std/eval/result.json.
