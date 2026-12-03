# Evaluation of final.pt

Policy: `final.pt` = stage S4V (`model_3000.pt`), forward clamp 5.5 m/s (meets the bar), official leg curve with flipped braking unless stated.

## Terrain.py gamma 1, fresh seeds 300-395 and 400-495 (cruise 5.5 / stop-go / steer 4)

| policy | falls / runs | 95 % CI | mean cruise speed (m/s) |
|---|---|---|---|
| S4V@5.50 | 13 / 576 | 0.013-0.038 | 3.29 |
| S4V@6.00 | 13 / 576 | 0.013-0.038 | 3.29 |
| S4V@6.50 | 13 / 576 | 0.013-0.038 | 3.29 |
| best_s2_gov | 24 / 576 | 0.028-0.061 | 3.53 |
| best_s2_nogov | 26 / 576 | 0.031-0.065 | 3.51 |

## Deployability audit: 277/307 checks (training law), 278/307 (organisers' DC default)

Per-scenario values (speed, CoT, push recovery, payload) are in `audit_xterra2026/audit.md`.

| scenario | fell | vx (m/s) | CoT (mech) |
|---|---|---|---|
| stand_10kg | False | 0.00 |  |
| stand_push_corner10kg | False | 0.00 |  |
| fwd_1mps | False | 1.06 | 0.22 |
| fwd_2mps | False | 2.04 | 0.29 |
| fwd_3mps | False | 3.05 | 0.36 |
| fwd_4mps | False | 4.04 | 0.35 |
| fwd_5mps | False | 4.91 | 0.42 |
| top_speed_0kg | False | 5.28 | 0.54 |
| top_speed_10kg | False | 4.94 | 0.41 |
| push_moving_1mps | False | 1.05 | 0.23 |
| push_moving_3mps | False | 3.05 | 0.36 |
| push_moving_5mps | False | 4.79 | 0.42 |

## Actuator latency (Terrain.py, 48 seeds x 3 schedules)

| delay | falls / runs | cruise (m/s) |
|---|---|---|
| 0 ms | 3 / 144 | 3.32 |
| 20 ms | 28 / 144 | 3.55 |
| 40 ms | 70 / 144 | 3.19 |
| 60 ms | 100 / 144 | 2.72 |

Files: `speed_probe.json` (flat speed and joint use, 0 / 10 kg), `starter_eval/` (organisers' starter evaluation), `latency_act*ms.json`, `terrain_fresh.json`.
