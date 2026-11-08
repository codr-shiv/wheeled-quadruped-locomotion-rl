# High-speed demo: 2026-11-08_05-03-06_stride_10k_model_9999

Recorded with xTerra's sim2sim driver (the official evaluator's MuJoCo path). Rim speed = mean wheel speed x 0.086 m; body minus rim is what the legs add (rolling alone tops out at 3.44 m/s).

| Scenario | Command | Body vx (mean) | Peak 1 s | Wheel rim | Legs add | Min height | Fell |
|---|---|---|---|---|---|---|---|
| Dash from standing: step command 5.0 m/s (side view) | 5.0 m/s | 3.72 | 3.73 | 2.43 | 1.29 | 0.32 m | no |
| Steady 4.0 m/s command (side view, close) | 4.0 m/s | 3.08 | 3.08 | 2.95 | 0.13 | 0.40 m | no |
| Steady 5.0 m/s command (three-quarter view) | 5.0 m/s | 3.72 | 3.73 | 2.43 | 1.30 | 0.32 m | no |
| Steady 5.5 m/s command (rear chase view) | 5.5 m/s | 4.34 | 4.37 | 2.84 | 1.51 | 0.32 m | no |
