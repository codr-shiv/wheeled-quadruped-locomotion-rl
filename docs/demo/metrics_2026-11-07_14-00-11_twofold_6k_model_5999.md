# Demo metrics: 2026-11-07_14-00-11_twofold_6k_model_5999

Recorded with xTerra's sim2sim driver (MuJoCo, same actuator model and deploy.yaml as the official evaluator). Means exclude each scenario's start-up settle window.

| Scenario | Command (vx, vy, wz) | Measured vx | vy | yaw rate | Min height | Max roll | CoT | Self-coll. | Fell |
|---|---|---|---|---|---|---|---|---|---|
| Stand still (zero command) | (0.0, 0.0, 0.0) | 0.00 | 0.00 | 0.00 | 0.45 m | 0.5 deg | 0.27 | 0.00 | no |
| Dash from standing: step command 5.0 m/s | (5.0, 0.0, 0.0) | 3.17 | -0.01 | 0.08 | 0.41 m | 7.8 deg | 0.45 | 0.00 | no |
| Forward 1.0 m/s | (1.0, 0.0, 0.0) | 0.76 | 0.00 | 0.01 | 0.43 m | 1.4 deg | 0.23 | 0.00 | no |
| Forward 2.0 m/s | (2.0, 0.0, 0.0) | 1.38 | -0.01 | -0.04 | 0.43 m | 0.2 deg | 0.30 | 0.00 | no |
| Backward 1.0 m/s | (-1.0, 0.0, 0.0) | -0.80 | 0.00 | -0.01 | 0.44 m | 1.7 deg | 0.22 | 0.00 | no |
| Turn in place 0.5 rad/s | (0.0, 0.0, 0.5) | 0.04 | -0.02 | 0.18 | 0.45 m | 3.2 deg | 1.57 | 0.00 | no |
| Drive 2.0 m/s while turning 0.5 rad/s | (2.0, 0.0, 0.5) | 1.64 | -0.02 | 0.50 | 0.44 m | 1.0 deg | 0.34 | 0.00 | no |
| Sideways 0.5 m/s | (0.0, 0.5, 0.0) | -0.10 | 0.00 | 0.00 | 0.45 m | 3.2 deg | 0.17 | 0.00 | no |
| 2.0 m/s + 250 N side push for 0.1 s at t=4 s | (2.0, 0.0, 0.0) | 1.38 | -0.03 | 0.01 | 0.43 m | 5.5 deg | 0.31 | 0.00 | no |
| 2.0 m/s carrying 10 kg (COM +0.14 m) | (2.0, 0.0, 0.0) | 1.41 | -0.01 | 0.02 | 0.40 m | 0.7 deg | 0.25 | 0.00 | no |
| Uneven ground (10 cm bumps) at 1.5 m/s | (1.5, 0.0, 0.0) | 1.01 | -0.03 | 0.05 | 0.43 m | 3.4 deg | 0.44 | 0.00 | no |

## Dash from standing (step command 5.0 m/s)

- peak speed sustained over 1 s: **3.17 m/s**
- time to reach 90% of that: 1.32 s
- distance covered in 10 s: 26.0 m
- max pitch 4.5 deg, fell: no
