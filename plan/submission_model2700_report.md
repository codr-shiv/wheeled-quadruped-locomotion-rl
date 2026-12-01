# Submission report: rolling baseline, b1_gate4 model_2700

## 1. Identity
| | |
|---|---|
| File submitted | `submission/final.pt` (TorchScript, 1.4 MB), exported from `model_2700.pt`; `final_weights.pt` byte-identical to it |
| Run | `2026-11-07_17-27-26_b1_gate4_s1_73e88fe_1107_1727` |
| Branch / commit | `approach/baseline` @ `7bb8da2` (submission commit) |
| Task | `xTerra-Mjlab-Velocity-Dhav1w-B0-B1` |
| Declared top command (`deploy.yaml`) | `lin_vel_x = [-0.5, 3.3]` (the only change from the run's own `deploy.yaml`) |

**Training lineage** (4096 robots, 24 steps per robot per iteration, seed 1, one DGX GPU per stage):

| Stage | Iterations | Code | Started from | Push / COM during the stage |
|---|---|---|---|---|
| `b1_full` | 0 → 500 | `dbb77b7` | scratch | clock-ramped: push max 120 → ~180 N, COM ±2.5 → ~±4.2 cm |
| `b1_gate2` | 500 → 1500 | `766e304` | `b1_full` model_500 | fall gate (all terrain): push max ~180 → 120 N |
| `b1_gate4` | 1500 → **2700** | `73e88fe` | `b1_gate2` model_1500 | gate at 0 throughout: push max 120 N, COM ±2.5 / −3…+10 cm |

## 2. Network and control
- **Actor:** MLP 360 → 512 → 256 → 128 → 16, ELU (~351k weights). Critic: MLP 414 → 512 → 256 → 128 → 1.
- **Observation:** 6 frames × 60, term-major, oldest first: command 3, angular velocity 3 (× 0.25), gravity 3, joint positions 16, joint velocities 16 (× 0.05), last action 16, pose command 3.
- **Action:** 16 values. Leg position offsets (hip 0.125, thigh/calf 0.25 rad per unit), wheel velocity targets (5 rad/s per unit, clip ±45 rad/s). Policy 50 Hz; physics 5 ms × decimation 4 in training.

## 3. Training configuration
**PPO:**
- 5 epochs, 8 mini-batches, learning rate 1e-3 with an adaptive-KL schedule (target 0.01);
- γ 0.99, λ 0.95, clip 0.2;
- entropy 0.01 → 0.005 (scheduled), action std capped at legs 0.8 / wheels 1.0, max grad norm 1.0;
- left-right mirror loss 0.5.

**Rewards** (weights):
- **Tracking:** track_lin_vel_x 1.0 (× speed scale), track_lin_vel_x_lin 0.3, track_lin_vel_y 1.0, track_lin_vel_y_lin 0.3, track_avg_lin_vel_xy 0.5, track_ang_vel_z 1.0 (relative kernel, std clip(|cmd|, 0.1, 0.5)).
- **Progress:** directional_progress 1.0 (up to 6.5 m/s), off_direction −0.5.
- **Base stability:** lin_vel_z −2.0, ang_vel_xy −0.05, flat_orientation −2.5, base_height −5.0.
- **Smoothness:** action_rate −0.08, smoothness −0.04, wheel_action_rate −0.01, wheel_action_smoothness −0.005.
- **Wheel contact:** wheel_air_dwell −1.0, wheel_contact_cycles −0.005, soft_landing −0.002.
- **Posture:** joint_deviation_hip −0.1, joint_pos_penalty −0.5, stand_still −0.5, no_command_motion −0.005.
- **Effort and energy:** joint_torques −2e-5, ground_reaction_force_moving −2e-5, cot −0.15, leg_cot −1.0, long_slip −0.1.
- **Alive:** +0.5.

**Commands:**
- **Speed ladder:** 0.5 → 1 → 2 → 3 → 3.5 m/s, raised when flat-ground robots track the cap and ≥ 90% survive (windowed).
- **ACS:** ±1 m/s around the current speed.
- **Lateral and yaw:** ±1.0 at low speed, shrinking with speed (lateral → 0.3, yaw → 0.6 above 2 m/s), held between redraws (25% redraw).
- **Lanes:** 10% standing, 20% forward-only, 20% heading, 25% at the cap.
- **Pose:** height ±5 cm, pitch/roll ±0.1 rad on 20% of robots.
- **Rough-tile speed cap:** 3.0 m/s. **Episode:** 20 s.

**Randomisation:**
- **Payload:** trunk −1.1 to +12.7 kg.
- **COM, push:** see the lineage table; the push is lateral U(0.5, 1) × max for 0.1 s, plus fore-aft ±100 N, every 3–6 s.
- **Friction:** 0.3–1.2.
- **Terrain:** flat / rough ≤ 10 cm / obstacles 2–10 cm (terrain curriculum), 130 m border.
- **Leg actuator delay:** 1–4 physics steps.
- **Sensor noise:** angular velocity ±0.2, gravity ±0.05, joint position ±0.01, joint velocity ±0.5.
- **Encoder bias:** ±0.015 rad.
- **Start:** random position (±0.5 m) and heading.

**Terminations:** tilt > 60°, trunk contact, self-collision, bad state. In `b1_gate4` only, also hip/thigh/calf ground contact.

## 4. Results
### 4a. xTerra's own evaluator (`eval_hs_dhav1w.sh`, TERRAIN=1, 0.5 ms), also re-run on the exported `final.pt` with identical results
| Axis | Command → achieved | Fell |
|---|---|---|
| Forward (flat) | −2.0 → 0.00, −1.0 → −1.08, −0.5 → −0.51, 0 → 0.00, 0.5 → 0.56, 1.0 → 1.15, 1.5 → 1.79, 2.0 → 2.40, 2.5 → **3.25**, 3.0 → **3.25** | none |
| Lateral (flat) | ±0.5 / ±1.0 / ±1.5 → 0.00 | none |
| Yaw in place (flat) | ±0.5 … ±2.0 → −0.05 … +0.02 | none |
| Height command | −0.30 … +0.05 → 0.43 m (ignored) | none |
| Uneven, forward | −1.5 → −1.55, 0.5 → 0.55, 1.0 → 1.13, 1.5 → 1.76, 2.0 → 2.35 | none |
| Stairs | no progress | 0 falls in xTerra's run |

### 4b. Speed sweep (flat, forward, 10 s)
cmd 1.0 → 1.15 · 2.0 → 2.40 · 2.5 → 3.25 · 3.0–4.5 → 3.25 · 5.0 → 3.24 m/s. 0 falls.

### 4c. PS battery (`eval_battery.py`, 0.5 ms, vmax 3.2)
| Test | Result |
|---|---|
| Sweep 1 / 2 / 3 / 3.2 | 1.150 / 2.397 / 3.251 / 3.250 m/s; cost of transport 0.259 / 0.363 / 0.441 / 0.441 |
| 100 m dash from standing (cmd 3.2) | **t100 31.28 s**, mean 3.197 m/s, max lateral drift 7.3 m, path in 40 s 128.5 m |
| 10 kg at 8 COM corners (±7 x, ±7 y, 0 / +14 cm z) × cmd 3.0, 3.2 | **16/16 clean**, 3.133–3.224 m/s |
| 250 N push, 0 kg, cmd 0 | **fell** (+250 and −250) |
| 250 N push, 0 kg, cmd 2.0 | +250: no fall, **self-contact**; −250: clean |
| 250 N push, 0 kg, cmd 3.2 | +250: no fall, **self-contact**; −250: clean |
| 250 N push, 10 kg, cmd 0 / 2.0 / 3.2 | **all 6 clean** |
| Friction 0.3 / 0.6 / 1.0 (cmd 3.2) | 3.274 / 3.254 / 3.244 m/s |
| Uneven 6 cm, uneven 10 cm (cmd 1.5) | 1.788 / 1.788 m/s |
| Stairs 10 cm (cmd 1.5) | fell (not a task requirement) |
| Uneven at speed (cmd 3.0) | 3.250 m/s |
| Yaw at 3.2 m/s, cmd +0.5 / −0.5 | **+0.425 / −0.339** rad/s |
| Stance (cmd 0, 5 s) | max joint error 0.406 rad |
| Gates | 35/40 (fails: 2 standing unloaded pushes, 2 self-contact pushes, stairs) |
| Non-wheel ground contact | only in the falls (standing push, stairs) |

### 4d. Additional checks (5 ms; laptop quick battery and scans)
| Test | Result |
|---|---|
| Marble, friction 0.2 (cmd 3.2) | 3.259 m/s, no fall |
| Swaying 5 kg payload (24 N at 2 Hz), cmd 0 and 3.2 | no fall, no self-contact |
| Motor torque × 0.85, cmd 3.2 | 3.155 m/s, no fall |
| Motor torque × 0.85 + 250 N push at 2 m/s | no fall, **self-contact** |
| Zero command 10 s | base drift 0.005 m, heading change 0.001 rad |
| Speed tracking at cmd 3.0 | 3.246 (outside the ±0.15 band; at its ceiling) |
| Straight run 30 s at cmd 3.3 | vx 3.24, yaw rate +0.006 rad/s, lateral drift 3.3 m |
| Physics at top speed | wheel speed 38.2 rad/s, wheel torque 2.11 N·m, slip 0.10 m/s, base height 0.40–0.43 m |

## 5. Against the problem statement
| PS requirement | Status |
|---|---|
| Very fast forward velocity (main criterion) | **3.25 m/s sustained**; the wheels-only ceiling in this simulator is ~3.2–3.3 |
| Low cost of transport | 0.26–0.44 over 1–3.2 m/s |
| Low-speed lateral / yaw tracking | ❌ lateral 0; ❌ yaw in place ≈ 0 |
| Yaw comfortably at high speed | ✅ 0.34–0.43 rad/s for ±0.5 |
| No falls, handle minor disturbances | ✅ every test except the **unloaded 250 N push while standing** |
| No self-collisions | ⚠️ brief leg contact after an unloaded 250 N push while moving |
| 10 kg payload, COM ±7 / +14 cm | ✅ 16/16 |
| Unknown friction (incl. marble) | ✅ 0.2–1.0 |
| ~10 cm uneven terrain | ✅ |
| 100 m dash from standing | ✅ 31.3 s, straight |
| Single blind policy, 50 Hz, Pi-class | ✅ stock 351k-weight MLP |
