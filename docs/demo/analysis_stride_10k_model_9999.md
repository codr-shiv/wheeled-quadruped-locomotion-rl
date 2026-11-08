# Analysis: `stride_10k` / `model_9999`

**Run:** `logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-08_05-03-06_stride_10k/`
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-StrideRoll`
- 10,000 PPO iterations, 1536 envs, flat ground, nominal physics
- Policy at 50 Hz (sim_dt 0.005 s × decimation 4)

**Evaluator:** xTerra's official `scripts/eval_policy_dhav1w.py`, unmodified. It uses plain MuJoCo with the robot XML's own physics. Per command: 8–10 s, with the first 2.5–3 s discarded.

**Outputs:** `analysis/hs_dhav1w/stride_10k/model_9999/<battery>/runs.csv`

## Headline numbers

| Metric | Value | Notes |
|---|---|---|
| **Max CoT** (forward locomotion) | **0.744** | 10 kg payload at a 4 m/s command. Without payload: **0.681** (flat, 6 m/s command) |
| **Fall rate, all batteries** | **2 / 36 runs = 5.6%** | both falls on **8 cm stairs** (2 and 3 m/s); this terrain was never trained (training was flat only) |
| Fall rate, trained conditions (flat, uneven, payload) | **0 / 32 = 0%** | |
| Top sustained speed (evaluator, flat) | **4.79 m/s** at a 6 m/s command; 4.35 at 5.5 | 5–6 m/s commands are beyond the trained command range (4.57) |
| Training-time falls (final 1,000 iterations) | ≈ 0% | `Episode_Termination/fell_over` ≈ 0, `stride_ladder/above_falls` ≈ 0 |

CoT = mechanical power / (m·g·v), as computed by the evaluator. Two CoT values are excluded:
- **Turning in place**, where v ≈ 0 makes CoT meaningless (3.6–3.9);
- **The two stairs falls**, where it reads 9–10.

## 1. Flat, forward sweep

| Command (m/s) | vx | Wheel speed (rad/s) | CoT | Height (m) | Fell |
|---|---|---|---|---|---|
| 0.0 | 0.00 | 0.0 | – | 0.438 | no |
| 0.5 | **0.00** | 0.0 | – | 0.445 | no |
| 1.0 | **0.16** | 1.8 | 0.179 | 0.436 | no |
| 2.0 | 1.05 | 12.5 | 0.263 | 0.442 | no |
| 3.0 | 2.02 | 21.8 | 0.302 | 0.410 | no |
| 3.5 | 2.53 | 28.1 | 0.348 | 0.444 | no |
| 4.0 | 3.08 | 34.3 | 0.390 | 0.456 | no |
| 4.5 | 3.12 | 23.1 | 0.662 | 0.329 | no |
| 5.0 | 3.72 | 28.2 | 0.669 | 0.333 | no |
| 5.5 | 4.35 | 33.0 | 0.633 | 0.336 | no |
| 6.0 | **4.79** | 35.9 | 0.681 | 0.321 | no |

## 2. Flat, lateral and yaw (0 falls / 10)

| Command | Result |
|---|---|
| vy ±0.5 m/s | no lateral motion (0.00) |
| vy ±1.0 m/s | **drives backward at −0.67 m/s, no lateral motion** (wrong behavior) |
| wz ±0.5 rad/s | +0.20 / −0.06 rad/s (weak) |
| wz ±1.0 rad/s | +0.80 / −0.74 rad/s |
| wz ±1.5 rad/s | +1.32 / −1.20 rad/s |

## 3. Uneven ground, 10 cm bumps (0 falls / 6)

| Command (m/s) | 0.5 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 |
|---|---|---|---|---|---|---|
| vx | 0.00 | 0.15 | 1.00 | 1.96 | 2.65 | 3.50 |
| CoT | – | 0.203 | 0.400 | 0.397 | 0.671 | 0.707 |

## 4. Stairs, 8 cm steps (2 falls / 4)

| Command (m/s) | 0.5 | 1.0 | 2.0 | 3.0 |
|---|---|---|---|---|
| vx | 0.00 | 0.07 | −0.12 | 0.13 |
| Fell | no | no | **yes** (survived 45% of the run) | **yes** (47%) |

## 5. 10 kg payload, COM +14 cm (0 falls / 5)

| Command (m/s) | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 |
|---|---|---|---|---|---|
| vx | 0.23 | 1.33 | 1.82 | 2.29 | 3.31 |
| CoT | 0.175 | 0.240 | 0.609 | **0.744** | 0.735 |
| Height (m) | 0.402 | 0.331 | 0.228 | **0.182** | 0.195 |

The body crouches very low under the payload at speed: 0.18 m, against 0.44 m nominal.

## 6. Gait check (training simulator, no wheel cap; `work_stride_10k/gait_check.py`)

| Command | vx | Legs add | True contact-point slip | Diagonal alternation | Stride frequency |
|---|---|---|---|---|---|
| 4.0 | 2.94 | 1.28 m/s | 0.30 m/s | 0.59 | 4.0 Hz |
| 5.0 | 4.27 | 1.68 m/s | 0.30 m/s | 0.58 | 5.0 Hz |
| 6.0 | 3.39 | 0.82 m/s | 0.74 m/s | 0.01 | (gait breaks down) |

The stride-roll gait is genuine at 4–5 m/s commands: the legs add speed through backward sweeps with little skid.

## Problems to fix in the next run
1. **Low-speed dead zone:** 0.5 → 0, 1.0 → 0.16 m/s.
   - The reward audit shows tracking would pay +2.1/s more.
   - Cause: no gradient. The exp kernel is too narrow at low commands, and the progress reward is 0 while standing.
2. **Mid-speed under-tracking:** 2.0 → 1.05, 3.0 → 2.02.
3. **Lateral commands drive the robot backward** (±1.0 → −0.67 m/s); in-place yaw at 0.5 rad/s is weak.
4. **Untrained on stairs** (falls) and **deep crouch under payload.** These belong to the robustness stage that's still to come.
5. **The wheel-cap ladder stalled at step 5** (36 rad/s), so 5–6 m/s commands were never trained.
