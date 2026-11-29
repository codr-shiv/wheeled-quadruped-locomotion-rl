# Simulation evaluation: `submission/final.pt` (Stage 2, iteration 700)

> **Submission note.** The submitted `final.pt` is the ungoverned policy: command clamp + actor, the same weights. Sections 2–5 below were measured with the optional IMU slow-down governor wrapped around it. That governor is not in the submission. Removing it caused no significant change on the gamma-1 course (`sensitivity_sweep/REPORT.txt`, row `raw_nogov`: 1 / 48 falls vs 0 / 48). Section 1 was re-run on the submitted `final.pt`.

Every number below comes from the files in this folder. All tests except `starter_eval/` use the organisers'
official XTerra leg curve (`--actuator-model xterra2026` / `XT_ACT_LAW=xterra2026`). Falls carry Wilson 95 %
intervals where the sample allows.

## 1. Starter evaluation (`starter_eval/`)
- **What:** `scripts/eval_hs_dhav1w.sh submission/final.pt`, flat plane, 31 commands (vx −2..3, vy ±1.5, wz ±2, base-pose sweeps), starter DC law.
- **Results:**
  - 31 / 31 runs without a fall;
  - vx error RMS 0.079 m/s, yaw error RMS 0.066 rad/s, `track_lin_exp` 0.90;
  - mean CoT 1.26 (dominated by low-speed and pose-sweep runs);
  - pitch RMS 0.012 rad.
- **Figures:** tracking, stability, smoothness, torque, wheels, GRF, survival.

## 2. Speed and cost of transport (`speed_cot/`)
Flat, full rollout after a 2 s ramp, mean over 5–12 s. CoT = (leg + wheel positive mechanical power) / (m g v), with m = 22.91 kg (+10 kg).

| command | vx, 0 kg | power | CoT | vx, 10 kg corner | power | CoT |
|---|---|---|---|---|---|---|
| 4.0 m/s | 3.93 | 415 W | 0.47 | 3.97 | 467 W | 0.37 |
| 5.0 m/s | 4.89 | 530 W | 0.48 | 4.90 | 607 W | 0.38 |
| 5.5 m/s | 5.34 | 610 W | 0.51 | 5.23 | 689 W | 0.41 |

**Clamp sweep** (`clamp_sweep.json`), full throttle at each export clamp:
- 5.5 → 5.36 / 5.23 m/s;
- 5.75 → 5.61 / 5.34 m/s;
- 6.0 → 5.82 / 5.02 m/s, where the 10 kg case slows down. The shipped clamp is therefore 5.5.

## 3. Push recovery (`push_recovery/`)
**Deploy audit** (`deploy_audit.md`, 283 / 307 checks pass): 250 N lateral push while driving.

| speed | recovery time | fall |
|---|---|---|
| 1 m/s | 0.02 s | no |
| 3 m/s | 0.22 s | no |
| 5 m/s | 0.32 s | no |

**Force sweep** with the 10 kg corner payload (`force_sweep_x*.md`). Base forces ×k:
- 100 N lateral kicks on a front and a rear wheel at 3 and 5 m/s;
- 250 N off-centre yaw push at 3 m/s;
- 75 N lateral + 238 N downward corner push while standing;
- 100 N kicks on a calf and a thigh while standing.

| k | falls |
|---|---|
| 2 | none |
| 3–6 | the wheel-kick and yaw-push scenarios fall |

## 4. Payload, obstacles and robustness (`payload_and_robustness/`)
**Terrain.py at gamma 1** (10 kg payload at (+7, +7, +14) cm, ~10 cm obstacles, 250 N shoves every 6 s, per-wheel friction changes, rough heightfield). Schedules: cruise 5.5 m/s, steer at 4 m/s, stop-go 5.5 ↔ 1.5 m/s; 60 s each.

| seed set | runs | falls | 95 % CI | cruise / steer / stop-go (m/s) |
|---|---|---|---|---|
| 300–395 (fresh) | 288 | 3 (1.0 %) | 0.4–3.0 % | 3.66 / 3.80 / 2.44 |
| 400–495 (fresh, full throttle) | 288 | 4 (1.4 %) | 0.5–3.5 % | 3.70 / 3.80 / 2.44 |
| 200–247 (selection set, biased) | 144 | 1 | — | 3.76 / 3.81 / 2.47 |

**Sensitivity sweep** (`sensitivity_sweep/REPORT.txt`; 48 runs per condition vs baseline 0 / 48):
- **No significant change:**
  - encoder bias ±0.03 / ±0.05 rad;
  - sensor noise 1.0 / 1.5 / 2.5×;
  - IMU low-pass 20 / 50 / 100 ms;
  - effort 0.85 / 0.70×;
  - PD gains 0.75 / 1.25×;
  - contact solref / solimp;
  - no governor.
- **Sensitive:** loop latency of 60 ms (45 / 48 falls).

## 5. Actuator latency (`latency/`)
Joint targets delayed inside Terrain.py's 2 kHz physics loop (all 16 motors). Seeds 300–347 × 3 schedules = 144 runs per cell.

| actuator delay | falls | 95 % CI | cruise / steer / stop-go (m/s) |
|---|---|---|---|
| 0 ms | 3 (2.1 %) | 0.7–5.9 % | 3.69 / 3.81 / 2.47 |
| 20 ms | 4 (2.8 %) | 1.1–6.9 % | 3.57 / 3.79 / 2.49 |
| 40 ms | 22 (15.3 %) | 10.3–22.0 % | 3.13 / 3.46 / 2.39 |
| 60 ms | 123 (85 %) | 78.7–90.3 % | 2.68 / 2.78 / 2.29 |
