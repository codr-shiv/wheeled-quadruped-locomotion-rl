# Evaluation of final.pt

Policy: `final.pt` = stage S5 (`model_1500.pt`), forward clamp 4.19 m/s (meets the bar), official leg curve with flipped braking unless stated.

## Terrain.py gamma 1, fresh seeds 300-395 and 400-495 (cruise 5.5 / stop-go / steer 4)

| policy | falls / runs | 95 % CI | mean cruise speed (m/s) |
|---|---|---|---|
| S5@3.44 | 6 / 576 | 0.005-0.023 | 3.39 |
| S5@3.80 | 20 / 576 | 0.023-0.053 | 3.70 |
| S5@4.19 | 16 / 576 | 0.017-0.045 | 3.89 |
| best_s2_gov | 24 / 576 | 0.028-0.061 | 3.53 |
| best_s2_nogov | 26 / 576 | 0.031-0.065 | 3.51 |

## Deployability audit: 281/307 checks (training law), 281/307 (organisers' DC default)

Per-scenario values (speed, CoT, push recovery, payload) are in `audit_xterra2026/audit.md`.

| scenario | fell | vx (m/s) | CoT (mech) |
|---|---|---|---|
| stand_10kg | False | 0.08 |  |
| stand_push_corner10kg | False | 0.09 |  |
| fwd_1mps | False | 1.10 | 0.22 |
| fwd_2mps | False | 2.10 | 0.29 |
| fwd_3mps | False | 3.05 | 0.35 |
| fwd_4mps | False | 4.11 | 0.36 |
| fwd_5mps | False | 4.32 | 0.37 |
| top_speed_0kg | False | 4.25 | 0.47 |
| top_speed_10kg | False | 4.31 | 0.36 |
| push_moving_1mps | False | 1.10 | 0.23 |
| push_moving_3mps | False | 3.06 | 0.35 |
| push_moving_5mps | False | 4.24 | 0.39 |

## Actuator latency (Terrain.py, 48 seeds x 3 schedules)

| delay | falls / runs | cruise (m/s) |
|---|---|---|
| 0 ms | 15 / 144 | 3.90 |
| 20 ms | 24 / 144 | 3.97 |
| 40 ms | 77 / 144 | 3.55 |
| 60 ms | 101 / 144 | 2.90 |

Files: `speed_probe.json` (flat speed and joint use, 0 / 10 kg), `starter_eval/` (organisers' starter evaluation), `latency_act*ms.json`, `terrain_fresh.json`.
