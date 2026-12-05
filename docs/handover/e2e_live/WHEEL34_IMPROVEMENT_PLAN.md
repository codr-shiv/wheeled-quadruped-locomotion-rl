# Wheel34: gait analysis and plan to regain speed on 33–35 rad/s wheels (updated 2026-12-03 23:2x, wheel34 m400)

Goal (user, 2026-12-03): **optimise the gait for higher speed now that the wheel limit is lower, keeping the
stability of the baseline sx m399 as it was on 40 rad/s wheels.** Every branch runs as a `train/run_all.py` chain
step (one reproducible run); training needs the user's word; results go to `WHEEL34.md`.

## 0. Where we stand

| policy (wheels) | flat 0 kg cmd 6.0 / 6.5 / 7.0 | flat 10 kg cmd 5.5 / 6.0 / 6.5 / 7.0 | Terrain.py falls | audit |
|---|---|---|---|---|
| **sx m399 (40 rad/s) — stability baseline** | 6.11 / 6.42 / 6.66 | 5.54 / 5.79 / 5.82 / 5.34 | **5/288** (cruise 3, steer 2) | **276/307** |
| sx m399 (34) | 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 | 1/72 | – |
| wheel34 m300 (34) | 5.72 / 5.91 / 5.68 | 5.21 / 5.13 / 4.43 / 3.94 | 3/72 | 0 falls / selfc |
| **wheel34 m400 (34) — selected, shipped as final.pt** | 5.80 / 5.84 / 5.32 | 5.15 / 4.56 / 4.17 / 3.90 | **0/72** (288 pending) | **279/307** |
| wheel34 m499 (34) | – | – | 3/72 | 0 falls / selfc |

m400 @ 33 / 35 rad/s: 0 kg cmd 6.5 5.54 / 5.97; 10 kg cmd 6.0 4.27 / 5.01. Gap probe (m400 @ 34): mean speed
retained at command gaps ≥ 1 m/s **0.82** (worst 0.75, 10 kg step to 7.0), 0 falls.

**Stability bar for every branch below:** Terrain.py ≤ 5/288 at 34 rad/s (sx's count at 40), audit ≥ 276/307, 0 audit
falls and self-contacts, slope battery 0 falls, at 34 rad/s and spot-checked at 33 / 35 and on the v_nl plant.
**Speed targets:** 0 kg ≥ 6.2 m/s and 10 kg ≥ 5.5 m/s at cmd 6.5 (34 rad/s); no drop at cmd 7.0 (no collapse).

## 1. Gait mechanics on slow wheels (measured; `train/eval/speed_probe.py`, flat, official leg curve)

### 1.1 Why the wheel limit costs more than 0.52 m/s
The wheels saturate at ~32.5 rad/s (2.80 m/s rim speed, 100 % torque-saturated) at every speed above ~3 m/s. A wheel
in ground contact while the body moves faster than its rim brakes the robot, unless the leg sweeps the hub backwards
relative to the body at **≥ v_body − W·R**. Required stance sweep speed at 6 m/s: 40 rad/s → 2.56 m/s; 34 rad/s →
**3.08 m/s (+20 %)**. Body speed is roughly W·R plus the sweep speed the legs can sustain. The legs are what has to
get faster, and they already run at their limits:

| m400 @ 34, 0 kg, cmd 6.5 (5.84 m/s) | front | rear |
|---|---|---|
| knee p95 / zero-torque speed | 0.94 | **1.15 (past the wall), 34 % torque-saturated** |
| thigh p95 / zero-torque speed | 0.48 | **0.32** |
| stride 3.74 Hz; thigh amp 0.43 rad; calf amp 0.40 rad; all wheels airborne 30 %; wheel contact 0.31 | | |

Leg stroke contribution (v − rim speed) is ~3.0 m/s on both wheel limits: sx @ 40 cmd 6.5 6.42 − 3.29 = 3.13, m400 @
34 5.84 − 2.80 = 3.04. **The stroke did not get any faster for the slower wheels.** The rear knee is at its wall,
the rear thigh has 3× headroom, and the stride frequency is pinned at 3.7–3.9 Hz.

### 1.2 Thigh vs knee sweep
Hub speed from a thigh rotation uses the whole leg as the lever (hip → wheel). A knee rotation only uses the shank.
For the same fraction of joint speed the thigh moves the hub further, and its zero-torque speed is 2× the knee's
(24.3 vs 12.15 rad/s). So a **rear stroke led by the thigh** is the main untapped source of sweep speed. It also takes
load off the rear knees, which are torque-saturated a third of the time, and it fits the sustained-torque budget.

### 1.3 The second loss: the stroke shuts down when the command is far ahead (10 kg)
10 kg is stroke-limited at a lower speed (5.15 m/s best). At cmd ≥ 6.0 the gap exceeds ~1 m/s and the stroke shuts
down: leg power 385 → 141–258 W, calf amplitude 0.28 → 0.07, 0 % torque saturation (a behaviour, not a limit; ACS
delta 1.0 never trains such gaps). m400 shuts down *earlier* than m300 (10 kg cmd 6.0: 4.56 vs 5.13): its extra
stability came partly from leaving the high-gap regime. Same pattern across 32 probe points of sx / m300 (earlier
analysis). Gap probe: 82 % retained.

### 1.4 What not to change
Wheel contact and duty factor are what made m400 0/72. More flight time would buy speed, but the duty-factor ↔
robustness result (Zhu 2026) and our own falls say no. Speed has to come from a faster sweep during contact, not
from longer flight. Stance height stays (never lowered).

## 2. Literature (abstract-level unless noted)

| work | transfer |
|---|---|
| KAIST Hound, [2312.17507](https://arxiv.org/abs/2312.17507): actuator envelope + gait reward that spreads torque so no motor saturates first; 6.5 m/s | spread load from the walled rear knee onto the rear thigh (B) |
| BP2, [2609.13289](https://arxiv.org/abs/2609.13289): refined actuator model, two-stage curriculum, ACS; 13.2 m/s | keep ACS, add gap exposure (A); stage-2 stability terms (E) |
| [2609.13290](https://arxiv.org/abs/2609.13290): inter-limb inertial coupling lowers peak joint torque; 10.74 m/s | phase-coupled diagonal sweep (C) |
| Zhu et al. [2609.22073](https://arxiv.org/abs/2609.22073): duty factor predicts robustness across controllers | keep contact time; gate any flight increase (1.4) |
| CaT [2403.18765](https://arxiv.org/abs/2403.18765): constraints as terminations | knee-wall / self-contact constraints without heavy penalties (E) |
| MUJICA [2605.13058](https://arxiv.org/abs/2605.13058), AWARE [2604.23761](https://arxiv.org/abs/2604.23761), ATRos [2510.09980](https://arxiv.org/abs/2510.09980) | wheeled-legged context; no speed numbers |

## 3. Branches (each 500 it from wheel34 m400, wheels U(32.5, 35.5) mixed plant held, KL anchor 0.2 to m400 at every command)

### A. Command-gap exposure — **training now** (`run_wheel34A.sh`, `speed6_wheel34A.yaml`)
25 % of command resamples skip ACS (instant steps up to 7 m/s); progress reward divided by a fixed 7.0. Target:
gap-probe retained ≥ 0.95, 10 kg cmd 6.5 ≥ 5.1. It recovers m400's own plateau but does not raise it. Risk: falls
from violent starts; judged against the stability bar.

### B. Rear-thigh-led sweep (the main speed lever, §1.1–1.2)
- Per-leg `thigh_drive` with rear weight ×2 (today: one leg-averaged term, weight 0.75, cap 0.45).
- Hound-style headroom balance: −Σ_joints relu(p95-like speed utilisation − 0.9), i.e. a penalty only on the walled
  knee, so the policy shifts sweep to the thigh instead of losing thrust (the 2026-11-30 knee *penalties* failed
  because they gave no alternative).
- **Sweep-match reward** (new, from §1.1): in stance, reward hub ground-relative speed ≈ W·R (the wheel rolls without
  braking): exp(−(v_hub,x − ω_wheel·R)² / σ²) on contacting wheels, gated on cmd > rolling limit. This states the
  physics directly instead of shaping joint angles.
- Target: 0 kg cmd 6.5 ≥ 6.2, rear knee p95 ≤ 1.0, thigh RMS within the 26.5 N·m budget.

### C. Diagonal phase coupling (exploratory)
Stride pinned at 3.74 Hz. A diagonal-pair phase-consistency term (2609.13290's coupling) only if B leaves the
frequency untouched and the knee wall is gone.

### D. Duty-factor guard on rough terrain
Penalise the all-airborne fraction only where the slope / obstacle gate is on, so B and C cannot buy speed with flight
on boxes. Run together with B if B's Terrain.py falls rise.

### E. Stability stage (BP2 stage 2) and constraints
After the best of A / B / C: 300 it with orientation / roll-pitch-rate weights ×1.5 at the reached speed; CaT for
self-contact / knee-wall if their counts rise. Then the action-std reduction (run_all step 15/16).

## 4. Order and judging
1. A (running) → `eval_wheel34.py` + `gap_probe.py` on A m300 / m400 / m499 vs m400.
2. B on top of A's winner (or m400 if A fails the bar), as B1 (per-leg thigh + headroom) and B2 (+ sweep-match), one
   at a time (one GPU). Screen 72 runs; finalists 288.
3. D only if B's falls exceed the bar; C only if B leaves speed on the table.
4. E, std reduction, 288-run final at 33 / 34 / 35 and both plants, export.
Selection rule (written before results): pass the stability bar, then fastest 10 kg at cmd 6.0 / 6.5, then 0 kg.

## 5. Not recommended
Command governors in the export (forbidden; blind speed estimate unreliable in flight); lowering the stance;
anchoring outside this repository; more flight time for speed; raising tracking weights alone (the gradient exists;
exposure and mechanics are missing).
