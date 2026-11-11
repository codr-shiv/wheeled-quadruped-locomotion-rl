# World-frame run from 9,900 (`skate_world_from9900`)

**Status:** trained, **not evaluated for submission**. `submission/` is unchanged. Don't export from here into `submission/` until the drift check and the xTerra evaluator pass.

## What this run is
- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World`. This is the Skate task with world-frame velocity tracking (`WorldFrameCfg` in `twofold_curriculum_cfg.py`, `mdp/world_frame_rewards.py`):
  - one reward kernel on the 2-D error between the world-frame velocity and the command rotated to the reference heading;
  - a linear kernel on the same error;
  - yaw-rate rewards gated off when the robot is off its line.
- **Start:** resumed (`--resume`: optimizer, iteration and curriculum) from run 13 iteration 9,900. That's `submission/final_weights.pt` in commit `a2c3e59` (sha256 `7a69e04a…b71`), set up by `scripts/train_world_from_9900.sh`.
- **Code:** branch `test/heading_hold` at commit `243258c`.
- **Training:** 1,000 iterations (9,900 → 10,900), 4096 environments, LSTM actor (6-frame window). A100, 58 min, about 3.3 s per iteration.

## Files
| File | What |
|---|---|
| `model_10500.pt` | Runner's best checkpoint (`best/best_info.yaml`: cap_x 7.2 m/s, rho 1.0, top-speed falls 0.0) |
| `model_10900.pt` | Last checkpoint |
| `params/` | `agent.yaml`, `env.yaml`, and `deploy_model_N.yaml` for every saved checkpoint |
| `best/` | `best_info.yaml` and its params (the weights are `model_10500.pt`) |
| `results/train.log` | Full training log (cluster paths replaced by `<ws>`, `<home>` and `<node>`) |
| `results/drift/` | Quick drift checks (`scripts/drift_check.py --quick`: 7 m/s, dt 0.0005, network alone, no heading hold) |

## Training metrics (mean over iteration windows, from `results/train.log`)
| Metric | 9,900–10,000 | 10,400–10,600 | 10,800–10,900 |
|---|---|---|---|
| `track_lin_vel_world` (exp) | 1.225 | 1.270 | 1.257 |
| `track_lin_vel_world_lin` | 0.635 | 0.699 | 0.696 |
| `track_ang_vel_z` | 0.774 | 0.837 | 0.840 |
| Ladder top `cap_x` (m/s) | 7.10 | 7.20 | 7.20 |
| Top-speed falls `hi_falls` | 0.184 | 0.046 | 0.031 |
| Top-band error `hi_err` | 1.015 | 1.174 | 1.206 |

The world-frame rewards rose and falls at top speed dropped. `hi_err`, the top-band tracking error, rose; the speed at the 7.2 m/s command needs checking.

## Drift, network alone, 7 m/s (PASS = |heading| ≤ 5°, |sideways| ≤ 5 m per 100 m, no fall)
| Case | 9,900 heading / sideways | 10,100 heading / sideways |
|---|---|---|
| 0 kg | +9.5° / +11.5 m | +46.8° / +54.6 m |
| 10 kg | −49.9° / −46.7 m | +17.9° / +16.0 m |
| 12 kg, COM +14 cm | −65.3° / −62.4 m | +18.7° / +17.9 m |
| 10 kg, COM 7 cm left | +65.9° / +74.8 m | +161.8° (turned round) |
| 10 kg, COM 7 cm right | −157.1° (turned round) | −105.5° |

Both fail every case. 10,100 is only 200 iterations in. **Still to run:** 10,500 and 10,900 (queued), and the same checks with `export_final.py --heading-hold`.
