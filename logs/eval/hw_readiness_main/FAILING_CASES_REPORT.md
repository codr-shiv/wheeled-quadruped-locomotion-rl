# XTerra DHAV-1W Hardware-Readiness Failing Cases Report (`origin/main` Submission)

- **Overall Safety Verdict:** **`SAFETY_FAIL`** (`8 / 430` scenarios failed)
- **Evaluated Policy:** `submission/final.pt` on `origin/main` (`c48ebb5`, `speed-6 X2 model_399` — stage-5 tall boxes anchored to stage-4 `model_399`)
- **Policy SHA-256:** `a66c80d5d95ad631efb698fccc270f1a4ec9b86d40552c1d4081f8b8aef2474c`
- **Evaluation Suite:** `train/eval/hw_readiness_eval.py` (`feat/hw-readiness-eval-viewer` @ `18ccd2c`), thresholds `2.2.0-xterra-selfcol-refined`, collision mode `self_only`, actuator law `xterra2026`, `fast=False`, `430 / 430` scenarios (`562` MuJoCo rollouts, `1028.2 s`)
- **Stitched Video of All 8 Failing Cases:** [all_failing_cases.mp4](./all_failing_cases.mp4) (`640×480 @ 25 fps`, tracking camera + live telemetry HUD)

---

## 1. Executive Summary & Gate Status

- **Scenario Totals (`430 / 430` executed):** `PASS = 125`, `WARN = 294`, `FAIL = 8` (`4` P0, `4` P1), `ADVISORY = 2` (`STD_05`, `WRP_02`), `SKIPPED = 1` (`STA_09`, no `--baseline-report`).
- **Component Verdicts:**
  - **Self-Collision (`G_SELF_COLLISION`):** **FAIL** — `2 / 397` scenarios (`ADV_11`, `CMB_05`), `4` `CRITICAL` `PROHIBITED_SELF` contacts across `561` operational rollouts (`99.287%` collision-free).
  - **Fall / Stability (`G_FALL_STABILITY`):** **FAIL** — `1 / 397` scenarios (`ADV_11`), `11` warned (`CMB_05`, `REC_05`, `REC_06`, `TIP_03`, `TIP_04`, `TIP_05`, `TIP_07`, `TIP_09`, `TIP_12`, `WRP_06`, `WRP_10`). Overall rollout classifications across `562` runs: `NOMINAL = 547`, `RECOVERED = 13`, `FALL_CONFIRMED = 2` (`ADV_11` + deliberate knockover `REC_08`).
  - **Braking (`G_BRAKING`):** **FAIL** — `6 / 24` scenarios (`ACT_13`, `CMB_11`, `CMB_18`, `TRQ_12`, `TRQ_19`, `TRQ_20`), `2` warned (`LAT_13`, `SLP_13`). Threshold: warn `> 0.15 m/s`, fail `>= 0.45 m/s` after `5.0 s` zero-command hold.

| Gate | Tier | Status | Executed | Failed | Warned | Failing Scenarios |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 397 | 2 | 0 | `ADV_11`, `CMB_05` |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 397 | 1 | 11 | `ADV_11` |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 24 | 6 | 2 | `ACT_13`, `CMB_11`, `CMB_18`, `TRQ_12`, `TRQ_19`, `TRQ_20` |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 398 | 8 | 291 | All `8` failing scenarios |
| `G6_Actuators_Sustained` | SAFETY_GATE | **FAIL** | 14 | 1 | 9 | `ACT_13` |
| `G9_Robustness` | SAFETY_GATE | **FAIL** | 188 | 7 | 128 | `ADV_11`, `CMB_05`, `CMB_11`, `CMB_18`, `TRQ_12`, `TRQ_19`, `TRQ_20` |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **FAIL** | 18 | 3 | 13 | `CMB_05`, `CMB_11`, `CMB_18` |
| `G1_Integrity`, `G2_Timing_50Hz`, `G8_LateralSlope`, `G10_Reproducibility`, `G11_LinearDrift_lt_0.10` | SAFETY / DIAG | **PASS** | — | 0 | 0 | — |
| `G3_StdDiagnostic`, `G5_TrackingDiagnostic`, `G7_KnownRamp_TipControl`, `G12_HardGauntlet_XTerra` | SAFETY / DIAG | **WARN** | — | 0 | 3 / 32 / 3 / 17 | `G3`: training exploration `std = 1.6520 >= 0.3` (deterministic `final.pt` repeat diff `0.0`) |

---

## 2. All `8` Failing Scenarios Grouped by Root Failure Mode

| Clip Order | ID | Phase / Prio | Category | Failure Mode | Key Metrics |
|---:|---|---|---|---|---|
| 1 | `ADV_11` | `G / P1` | Adversarial edge stress | Fall + Trunk–Leg Self-Collision | `1/1` fall @ `5.38–5.86 s`, tilt `47.1°`, `trunk_front_left <-> FL_calf3` (`1574.91 N`) |
| 2 | `CMB_05` | `G / P0` | Combined stress gauntlet | Hip–Calf Self-Collision on `10 cm` Obstacles | `0/3` falls (recovered `20.07°`), `3/3` `FL_hip <-> FL_calf3` (`780.43 N` @ `3.5905 s`) |
| 3 | `ACT_13` | `E / P1` | Actuator realism | `25°` Downhill Braking Residual Velocity | `vx_end = 0.55 m/s`, `mean_0.5s = 0.69 m/s` (`0/1` falls) |
| 4 | `TRQ_12` | `G / P0` | Actuator torque stress | `25°` Downhill Braking + `75%` Torque Drop | `vx_end = 0.55 m/s`, `mean_0.5s = 0.69 m/s` (`0/1` falls) |
| 5 | `CMB_11` | `G / P0` | Combined stress gauntlet | `25°` Downhill Braking + Rear `80%` Derating | `3/3` seeds `vx_end = 0.57 m/s`, `mean_0.5s = 0.71 m/s` (`0/3` falls) |
| 6 | `CMB_18` | `G / P0` | Combined stress gauntlet | `25°` Downhill Braking + `10–35 ms` Jitter/Drops | `s0`: `0.35 / 0.51`, `s1`: `0.48 / 0.64 m/s`, `s2`: warn `0.22 / 0.18 m/s` (`0/3` falls) |
| 7 | `TRQ_19` | `E / P1` | Actuator torque stress | `25°` Downhill Braking (`100%` vs `70%` Brake Quad) | base `0.55 / 0.69`, mod `0.57 / 0.72 m/s` (`0/1` falls) |
| 8 | `TRQ_20` | `E / P1` | Actuator torque stress | `25°` Downhill Braking (`xterra2026` vs `dcbrake`) | base `0.55 / 0.69`, mod `0.55 / 0.69 m/s` (`0/1` falls) |

---

### Mode A — Fall + Trunk–Leg Self-Collision (`1` Scenario)

#### 1. `ADV_11` — Simultaneous 3-axis step flip (`vx, vy, wz`) [`G / P1`]
- **Condition:** Flat ground, `12.0 kg` corner payload at `(+0.07, +0.07, +0.14) m`, `10.0 s` rollout, step command flip at `t = 0.5 s -> (4.0 m/s, 0.8 m/s, 1.0 rad/s)` to `t = 4.5 s -> (-1.2 m/s, -0.8 m/s, -1.0 rad/s)`.
- **Outcome:** `1/1` fall (`FALL_CONFIRMED`), `CRITICAL` self-collision (`x1`), `pitch_pk = 14.4°`, `peak_tilt = 47.1°`, `min_h = 0.2672 m`, `vx_rmse = 2.4872 m/s`.
- **Timeline (seed `0`):**
  - `t = 5.38 s`: `FALL_CONFIRMED` (`trunk_critical_impact`), `t_fall = 5.86 s`
  - `t = 5.846 s`: `CRITICAL` `PROHIBITED_SELF` contact between `trunk_front_left_collision` (base) and `FL_calf_collision3` (`FL_calf_link`) for `29` physics steps (`0.0145 s`), peak normal force `1574.91 N`, impulse `17.2725 Ns`, `low_cross_leg_clear = -0.006 m`, `low_lr_wheel_sep = 0.256 m`.
- **Reproduce:**
  ```bash
  python train/eval/hw_readiness_eval.py --policy submission/final.pt --deploy submission/deploy.yaml --scenarios ADV_11 --actuator-model xterra2026
  ```

---

### Mode B — Obstacle-Triggered Same-Leg Hip–Calf Self-Collision (`1` Scenario)

#### 2. `CMB_05` — Repeated `10 cm` obstacles + `20 ms` observation delay [`G / P0`]
- **Condition:** `obs_seq:0.35:6:0.10` (`6` repeated `10 cm` obstacles), `12.0 kg` corner payload at `(+0.07, +0.07, +0.14) m`, `obs_delay_ms = 20.0`, ramp command up to `vx = 2.8 m/s`, `11.0 s`, `3` seeds (`0, 1, 2`).
- **Outcome:** `0/3` falls (`RECOVERED` on all 3 seeds from `peak_tilt = 20.07°`, `min_h = 0.3186 m`), `pitch_pk = 18.33°`, `vx_rmse = 0.4833 m/s`, `lin_drift = 0.0307 m/s`, **but `3/3` seeds fail `G_SELF_COLLISION` (`PROHIBITED_SELF`)**.
- **Timeline (identical across seeds `0, 1, 2`):**
  - `t = 3.50 s`: `TRANSIENT_INSTABILITY` (`ang_rate >= 3.0`) -> `RECOVERED`
  - `t = 3.5905 s`: `CRITICAL` `PROHIBITED_SELF` contact between `FL_hip_collision` (`FL_hip_link`) and `FL_calf_collision3` (`FL_calf_link`) for `54` steps (`0.027 s`), peak force `780.43 N`, impulse `3.3365 Ns`, `low_cross_leg_clear = -0.007 m`, `low_lr_wheel_sep = 0.271 m`.
- **Reproduce:**
  ```bash
  python train/eval/hw_readiness_eval.py --policy submission/final.pt --deploy submission/deploy.yaml --scenarios CMB_05 --actuator-model xterra2026
  ```

---

### Mode C — `25°` Downhill Braking Residual Velocity (`6` Scenarios, `0` Falls)

All `6` braking failures occur on the same `25°` downhill trajectory (`slope = (25.0, 180.0)`, `t = 0.5 s -> (4.0, 0, 0)`, `t = 5.0 s -> (0.0, 0, 0)` hold for `5.0 s`). Across every seed, the policy keeps the robot upright (`0` falls, `peak_tilt = 25.0°`, `min_h = 0.2873–0.3051 m`), **but fails to settle below the `0.45 m/s` braking threshold within `5.0 s`** while showing tight cross-leg clearance (`0.009–0.013 m`) and narrow left-right wheel separation (`0.157–0.180 m`). Notably, `TRQ_20` shows identical `0.55 / 0.69 m/s` behavior under both `xterra2026` (flipped curve) and `xterra2026_dcbrake`, indicating the residual creep comes from policy stance/wheel-hold response on `25°` downhill rather than braking-quadrant curve clipping alone.

#### 3. `ACT_13` — Ramp descent / braking saturation [`E / P1`]
- **Condition:** `25°` downhill, `10.0 kg` corner payload, nominal actuator (`100%`).
- **Outcome:** `0/1` falls, `vx_end = 0.55 m/s`, `mean_last_0.5s = 0.69 m/s`, `vx_rmse = 2.2117`, `lin_drift = 0.1155`, `low_cross_leg_clear = 0.013 m`, `low_lr_wheel_sep = 0.179 m`.

#### 4. `TRQ_12` — Sudden torque drop (`75%`) during `25°` downhill braking [`G / P0`]
- **Condition:** `25°` downhill, `10.0 kg` corner payload, sudden `75%` leg effort dip during braking.
- **Outcome:** `0/1` falls, `vx_end = 0.55 m/s`, `mean_last_0.5s = 0.69 m/s`, `vx_rmse = 2.2099`, `lin_drift = 0.1172`, `low_cross_leg_clear = 0.013 m`, `low_lr_wheel_sep = 0.176 m`.

#### 5. `CMB_11` — Rear-leg (`80%`) torque derating + `25°` downhill braking [`G / P0`]
- **Condition:** `25°` downhill, `10.0 kg` corner payload, rear legs scaled to `80%` effort, `3` seeds (`0, 1, 2`).
- **Outcome:** `0/3` falls; all `3/3` seeds fail with `vx_end = 0.57 m/s`, `mean_last_0.5s = 0.71 m/s`, `vx_rmse = 2.2264`, `lin_drift = 0.1155`, `low_cross_leg_clear = 0.013 m`, `low_lr_wheel_sep = 0.180 m`.

#### 6. `CMB_18` — `10–35 ms` jitter + frame drops + `25°` downhill braking [`G / P0`]
- **Condition:** `25°` downhill, `12.0 kg` corner payload, `10–35 ms` control jitter + frame drops (max obs age `61.0 ms`), `3` seeds (`0, 1, 2`), `pitch_pk = 22.01°`, `min_h = 0.2873–0.2897 m`.
- **Outcome:** `0/3` falls:
  - Seed `0`: **FAIL** — `vx_end = 0.35 m/s`, `mean_last_0.5s = 0.51 m/s`, `low_cross_leg_clear = 0.010 m`, `low_lr_wheel_sep = 0.175 m`
  - Seed `1`: **FAIL** — `vx_end = 0.48 m/s`, `mean_last_0.5s = 0.64 m/s`, `low_cross_leg_clear = 0.009 m`, `low_lr_wheel_sep = 0.157 m`
  - Seed `2`: **WARN** — `braking_slow_settling(vx_end = 0.22 m/s, mean_last_0.5s = 0.18 m/s)`, `low_cross_leg_clear = 0.019 m`, `low_lr_wheel_sep = 0.217 m`

#### 7. `TRQ_19` — Braking sensitivity: `100%` vs `70%` braking quadrant on `25°` downhill [`E / P1`]
- **Condition:** Paired (`n = 1`), `25°` downhill, `10.0 kg` corner payload.
- **Outcome:** `0/1` falls in both; base `vx_end = 0.55 m/s` (`mean 0.69 m/s`) vs `70%` mod `vx_end = 0.57 m/s` (`mean 0.72 m/s`, `min_h = 0.2964 m`, `low_cross_leg_clear = 0.010 m`).

#### 8. `TRQ_20` — Braking comparison: `xterra2026` flipped vs `dcbrake` on `25°` downhill [`E / P1`]
- **Condition:** Paired (`n = 1`), `25°` downhill, `10.0 kg` corner payload.
- **Outcome:** `0/1` falls in both; identical `vx_end = 0.55 m/s`, `mean_last_0.5s = 0.69 m/s`, `vx_rmse = 2.2117`, `pitch_pk = 19.58°`.

---

## 3. Recommended Follow-Up Fixes for Next Fine-Tuning / Convergence Pass
1. **Prevent `FL_hip <-> FL_calf3` & `trunk <-> FL_calf3` self-collisions (`CMB_05`, `ADV_11`):** Tighten hip/thigh flexion/abduction clearance or penalize proximal hip-to-calf & trunk-to-calf proximity during high-impulse obstacle retractions (`20 ms` delay) and simultaneous 3-axis command reversals.
2. **Eliminate `25°` downhill braking creep (`ACT_13`, `TRQ_12`, `TRQ_19`, `TRQ_20`, `CMB_11`, `CMB_18`):** Include `25°` downhill deceleration-to-zero-command hold episodes (`4 -> 0 m/s`) in training/fine-tuning so the policy actively wedges/holds wheels to `< 0.15 m/s` instead of drifting at `0.5–0.7 m/s`.
3. **Final `std < 0.3` convergence anneal (`G3_StdDiagnostic`):** Current `final_weights.pt` has exploration `std = 1.6520` (`min 0.8548`, `max 4.0018`); run the anchored convergence anneal to tighten robustness before final competition packaging.
