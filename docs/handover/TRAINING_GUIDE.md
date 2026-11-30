# DHAV-1W high-speed wheel-legged locomotion: implementation guide

This is the complete story of how the DHAV-1W policy was trained, from the first task to the latest speed work. It covers the robot, the training stack, every task, curriculum, reward and randomisation, what each stage achieved, what failed and why, and how to reproduce and evaluate it. It is written so a newcomer can learn the method, and so the team can lift sections straight into its documentation.

**This document is self-contained.**
- **Part I** (sections 1–15) is the guide: what was built, why, and how.
- **Part II** is the complete research and design log of Phase A (literature, every stage's design, measurements and results, up to the submitted policy and the hardware-curve roadmap).
- **Part III** is the handover state at the switch to the official curve (rules, submitted policy, failed runs, curve definition, plan).
- **Part IV** is the complete gate-by-gate record of Phase B (curve fit, randomisation, forces, speed, every diagnosis and fix).

Nothing outside this file is needed to understand the work. File paths are given only so the code can be found.

---

## Contents

1. [The task and the robot](#1-the-task-and-the-robot)
2. [Training stack](#2-training-stack)
3. [Evaluation: how a policy is judged](#3-evaluation-how-a-policy-is-judged)
4. [Phase A: from scratch to a deployable policy (DC motor law)](#4-phase-a-from-scratch-to-a-deployable-policy-dc-motor-law)
5. [Phase B: moving to the official hardware leg curve](#5-phase-b-moving-to-the-official-hardware-leg-curve)
6. [The final reward set, term by term](#6-the-final-reward-set-term-by-term)
7. [Curricula](#7-curricula)
8. [Domain randomisation and disturbances](#8-domain-randomisation-and-disturbances)
9. [Terminations](#9-terminations)
10. [Deployment-side components](#10-deployment-side-components)
11. [What did not work, and why](#11-what-did-not-work-and-why)
12. [Lessons learned](#12-lessons-learned)
13. [Reproducing: commands](#13-reproducing-commands)
14. [Formulas and algorithms in full](#14-formulas-and-algorithms-in-full)
15. [Glossary](#15-glossary)
16. Part II: Phase A research and design log (complete)
17. Part III: Handover at the switch to the official curve (complete)
18. Part IV: Phase B gate-by-gate record (complete)

---

## 1. The task and the robot

**Goal (problem statement + organisers' review):** a velocity-tracking controller for the DHAV-1W wheel-legged quadruped.
- It must first pass a **deployability gate** in simulation: stable posture, no self-collision, smooth motion, good command tracking, robustness to ~10 cm obstacles, payloads and pushes.
- Only then are top speed and cost of transport ranked.

**Robot** (from the MJCF; never modified, a team rule):

| item | value |
|---|---|
| mass | 22.9 kg (base 8.08 kg) |
| legs | 4 × (hip roll, thigh, calf) + a driven wheel = 16 actuated joints |
| link lengths | thigh 0.25 m, calf to wheel axle 0.221 m, wheel radius 0.086 m |
| footprint | track 0.40 m, wheelbase 0.45 m |
| nominal stance | front thigh 0.65 / calf −1.44 rad; rear thigh 0.87 / calf −1.375 rad; base height ≈ 0.44 m |
| wheel | 14 N·m, no-load 45 rad/s, so **pure rolling tops out at ≈ 3.44 m/s** |
| test payload | Terrain.py gamma 1: 10 kg at (+7, +7, +14) cm (a heavy, off-centre corner payload) |

**Key physical fact.** Above 3.44 m/s the wheels are at their limit. Extra speed must come from **leg strokes**: the leg sweeps backwards while its wheel is on the ground. No published RL controller does this on driven wheels, so this part of the behaviour had to be discovered by training.

**Motor laws.** Two were used over the project:
- **DC law** (the organisers' starter, used until 2026-11-27): linear torque–speed, hip / thigh 40·(1 − ω/19.03) N·m, knee 80·(1 − ω/9.52) N·m.
- **Official XTerra leg curve** (published 2026-11-27, used since): τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²) for hip and thigh, zero torque at 24.3 rad/s. The knee gets 2× the torque at ½ the speed (zero at 12.15 rad/s). The braking side stays on the DC law; wheels are unchanged.
- Shared table: `xterra_loco/actuator_curves.py`. Training actuator: `xt_curve_actuator.py`.

**Fixed contract (team rules).**
- Policy input 6 frames × 60 = **360**, output **16** joint targets; actor MLP 512-256-128 ELU.
- Never change the URDF / MJCF, PD gains, stance or posture.

---

## 2. Training stack

- **Simulator / framework:** mjlab (MuJoCo-Warp on GPU), 4096 parallel robots, 50 Hz policy (physics 200 Hz, decimation 4), 20 s episodes.
- **Algorithm:** PPO (rsl_rl, HIM "Hybrid Internal Model" variant). The history encoder estimates velocity and disturbances from proprioception only; the policy is **blind** (no height map).
  - γ 0.99, λ 0.95.
  - 24 steps per environment per iteration.
  - Wheel action std capped at 4.
- **Symmetry augmentation** (Mittal et al. 2024, arXiv 2403.04359): left/right mirrored actor observations. Mirror maps verified to 0.0 error against MuJoCo.
- **Anchored PPO** (`xterra_loco/mjlab/rl/anchored_ppo.py`): rsl_rl's PPO plus β·mean(((μ − μ_ref)/σ_ref)²), a KL-style penalty to a frozen reference policy. It lets the reward change behaviour where it pays, but makes drift away from a tested policy cost something. β 0.1 since Stage 1 of Phase B.
- **Runs** are `systemd-run --user` units with a watchdog that auto-resumes from the last checkpoint. A NaN guard resets an env with non-finite observations instead of killing the run. The curriculum state is persisted in the checkpoint.
- **Hardware:** one RTX 4090, ≈ 2 s per iteration, so 1000 iterations ≈ 32 min. CPU simulation load is capped at ~14 workers (50 froze the PC once).

---

## 3. Evaluation: how a policy is judged

The training reward is **never** used to pick a checkpoint. Three independent evaluators are:

1. **Deployability audit** (`scripts/deploy_audit.py`).
   - 22 MuJoCo scenarios through the organisers' sim2sim contract, about 300 sourced checks.
   - Scenarios: standing, command steps (nosedive / wheel lift), forward 1–5 m/s, top speed 0 / 10 kg, lateral, yaw at μ 0.4 / 1.0 / 1.6, turn while moving, pushes while moving, rough ground.
   - Thresholds come from the problem statement, papers (Lee, CaT, Kim, P3O) or are marked as derived: 2 cm self-clearance, m·g per-wheel force cap, ±5 cm height band.
2. **Terrain.py stress test** (`outputs/runc/terrain_headless.py`). Runs the organisers' real `Terrain.py` headless at gamma 1: rough ground, obstacles up to 10 cm, 10 kg corner payload, a 250 N lateral shove every 6 s, friction changes, motor delay, sensor noise. Scripted schedules:
   - `cruise55`: 5.5 m/s;
   - `stopgo`: 5.5 ↔ 1.5 m/s every 8 s;
   - `steer4`: 4 m/s with steering;
   - `full9`: full throttle, clamped by the export.
   - Metrics: falls, mean speed, trips per minute, recovery time.
3. **Speed probe / clamp sweep** (`speed_probe.py`, `clamp_sweep.sh`): flat, full throttle, 0 / 10 kg, per-joint speed and torque use. The highest clamp the policy holds without slowing down is the deployable top speed.

**Statistics protocol (learned the hard way, see section 12):**
- Judge falls on **fresh seeds** never used to select anything: 96 seeds × 3 schedules = 288 runs, with Wilson 95 % intervals.
- Confirm on a second independent seed set.
- Count real self-contacts in Terrain.py (`terrain_selfcol_video.py --norender`), since Terrain.py itself does not report them.

---

## 4. Phase A: from scratch to a deployable policy (DC motor law)

### 4.0 Starting point and the restructure (2026-11-24)

**The inherited task (CG-V2-FT)** had 66 reward terms. Several *paid* for leg strokes and relaxed stability terms at speed, which is exactly what the organisers' review rejects.

**Decision:** rebuild the reward from the literature with every value sourced. Tuning weights could not fix a reward that rewarded the wrong behaviour.

### 4.1 Stage 0: the audit

Built first, so every later stage has an objective gate. Calibration: the organisers' example policy scores FAIL (179/293, falls in 11/22 scenarios), so the gate separates bad from good.

### 4.2 Stage 1: `Deploy` (21 reward terms)

**Rewards** (robot_lab Go2-W / legged_gym / Lee et al. values):
- **Tracking:** xy velocity tracking exp(−e²/0.25) w 3.0; yaw w 1.5.
- **Posture and body motion:**
  - leg pose L2 to the stance (w −1, ×5 at zero command);
  - height deadband ±5 cm (w −100, Lee 2405.01792);
  - v_z² −2, ω_xy² −0.05, orientation −2.
- **Smoothness and effort:**
  - action rate −0.01, smoothness −0.01;
  - joint acceleration −2.5e-7 (legs) / −2.5e-9 (wheels);
  - torque² −2.5e-5, joint power −2e-5;
  - soft torque limit at 75 % of available torque (−5, P3O).
- **Contacts and safety:**
  - wheel force above m·g penalised; undesired contacts −1;
  - self-contact and knee / base contact **terminate** the episode (enabled `conaffinity=1` so self-collision exists in training, matching the evaluation MJCF).
- **Zero command:** stand still −2, 15 % zero commands with pushes.
- **Symmetry:** diagonal joint mirror −0.05.

**Commands:** start ±1 m/s and ±1 rad/s, widened when tracking error < 20 %.

**DR:** friction 0.3–1.6; payload −1…+12 kg with COM ±7 / +14 cm; 250 N × 0.1 s pushes every 4–8 s; 20 % unramped step commands.

**Terrain:** flat + rough up to 10 cm.

**Result:** model_6000, 279/307 audit. Stable driving, pushes and rough ground; weak in-place yaw at high friction and jerky sideways motion.

### 4.3 Stage 2: `Deploy-Step`: structured stepping for sideways and turning

**Evidence:** a friction model showed in-place yaw on μ 1.6 needs 79 % of wheel torque (above the 75 % derating), so wheels alone cannot turn; the legs must step.

**Changes:**
- per-axis tracking exp(−4e²): vx 2, vy 2, yaw 3 (arXiv 2601.10723);
- `feet_air_time` (0.33 s threshold = the paper's trot swing) only when |vx_cmd| < 1 and (|vy_cmd| ≥ 0.2 or |wz_cmd| ≥ 0.3);
- `feet_air_time_variance` −1 on diagonal pairs (robot_lab);
- left/right symmetry augmentation.

Outside the stepping gate nothing rewards lifting, so the legs stay quiet while rolling.

### 4.4 Terrain.py stress test exposes obstacles

**Finding:** every in-range fall happened within 0.26 s of a wheel hitting a 2.5–10 cm box, as a forward nosedive. Training terrain had no discrete edges.

**Physics check:** a passive, PD-held robot climbs those boxes at the same speeds. So the flips were **policy-induced**. Only 10 cm at 3 m/s is a physical limit; an edge above the 8.6 cm wheel radius cannot be rolled over.

### 4.5 Obstacle stage: `Deploy-Obstacle` (27 terms)

- **Terrain:** 50 % sharp random boxes 2.4–12 cm under the terrain curriculum, 30 % rough, 20 % flat.
- **New terms:**
  - `stumble_reflex`: a CTBC-style horizontal-force trigger, then a 0.3 s window exempting that leg from pose penalties plus a lift bonus;
  - `nose_down_rate` −0.4 (one-sided pitch-rate penalty, wheeled-ANYmal scale);
  - `self_clearance` −1 at a 2 cm margin;
  - positive-only stepping reward.
- **Deploy side:** a command clamp to the trained range.

### 4.6 Speed stage (v1 → v7, 2026-11-24/25)

**Goal:** ≥ 5 m/s using leg strokes above the wheel limit.

**Design:**
- forward cap widened by a curriculum;
- 20 % of robots pinned at the current cap (`rel_atcap_envs`);
- leg-pose penalty faded above 3.0–3.44 m/s, so legs are free only where needed;
- the professor's CG rule (COM ground projection within 7 cm of the wheel-rectangle centre, rate penalty, large penalty outside the rectangle);
- speed-scaled x tracking (Spot / Hound: weight × max(1, 1 + 0.5(|v_cmd| − 3.44)));
- `track_lin_vel_x_progress` = min(v, cmd)/cmd (Extreme Parkour form);
- `diagonal_pair_gait` (Hound, +1.2 above 3.44 m/s);
- `stroke_headroom` (pays the rearward sweep that keeps the grounded wheel in its torque region).

**Problems found and fixed along the way:**
- **Curriculum flaws** (three versions): promotion on fleet-average tracking let easy low-speed commands open the cap. Fixed by judging only the top band of commands, pooled across resets.
- **The crawl:** a low-speed local optimum. Fixed by the linear progress term.
- **Stall at obstacles under high commands:** fixed with a command ramp.
- **Give-up at the cap:** v7 reached a 6.0 cap but at a 6.0 command dropped to 3.3 m/s, because commands at the cap were unreachable. Fixed with **demotion with hysteresis** (promote below 0.20 band error, demote above 0.30, hold in between), and the export clamp = the checkpoint's trained cap.
- **IMU slow-down governor** (deploy side, section 10): at 5 m/s, falls went 10/20 → 0/20 on obstacles.

**Physical ceiling under the DC law:** about 5.2–5.5 m/s. The knee (calf) motor is the wall: 0.89–0.92 of its no-load speed, saturated 16–29 % of the time; the thigh was at only 0.39–0.45.

### 4.7 Runs A and B: the submitted policy (2026-11-25)

**Run A (`Deploy-ObstacleFast`):**
- 100 × 60 m grid with 70 % box columns, so fast robots actually drive on obstacles (in the old env 49 % were on the flat border);
- per-wheel friction 0.15–1.6 re-sampled every 2.5–4 s;
- command fixed at −1.5…5.5 m/s.
- **Result:** push-roll falls 6 → 0.

**Run B (`Deploy-Ride`):** run A + a **gated ride term**. It penalises base attitude-rate excess only in impact windows, as an "active suspension": the legs absorb the impact instead of letting the body rotate.

**Result (36 seeds × 4 schedules):**
- falls 9/144 (v7: 18);
- peak roll / pitch rate after an impact 1.65 → 1.20 rad/s;
- governor trips on 19 % of impacts (was 55 %).

**B 500 was submitted** (governor hold later re-tuned 1.0 → 0.6 s: falls 7 → 2 of 72).

**Rejected follow-ups** (see section 11): C / C2 (smoothness and power hinges), G (governor in the observation), S (cap free to 7.0).

---

## 5. Phase B: moving to the official hardware leg curve

**Roadmap:** curve → motor / sensor DR → forces → speed. One change per stage, each warm-started from the previous stage's accepted best.

**Mechanism for every new difficulty:** Automatic Domain Randomisation (Akkaya et al. 2019, arXiv 1910.07113):
- each randomised parameter has a range that starts at its calibrated nominal;
- 50 % of resets put one dimension at a range boundary (p_b 0.5);
- per-boundary buffers of 240 episodes;
- the range widens by Δ when boundary success ≥ t_H and narrows when ≤ t_L.

**Our relative scoring** (terrain-invariant): reference robots at nominal; boundary success divided by the reference success rate on the same terrain level; t_H 0.95, t_L 0.80.

### 5.1 Stage 1: fit the official leg curve (`Deploy-HwCurve`)

**Change:** a blend α between the DC law and the official curve on the motoring side, widened by ADR from 0 to 1 (an "anchor lane" of robots stays at α 0).

**Additions:**
- **Corner payload lane:** 30 % of payload draws are 8–12 kg at the ±7 / ±7 cm corner, 10–16 cm up. The uniform DR box hit Terrain.py's payload only ~1 % of the time, and an ablation showed that payload is the sole driver of Terrain.py falls.
- **Plant soft torque limit:** the 75 % limit is measured against the plant's actual curve.
- **Anchor** β 0.1 to B 500.

**Accepted:** v5a iteration 700 (96 seeds: falls 11 vs 16 of 288; obstacle speed +11 %; top speed 5.23 m/s).

### 5.2 Stage 2: motor and sensor randomisation (`Deploy-HwDR`)

ADR dimensions:
- Kp / Kd scale (0.75–1.25);
- effort scale (0.85–1.15);
- motor torque noise (0–8 %);
- link mass scale (0.92–1.08);
- joint damping scale (0.85–1.15);
- wheel spin / roll friction;
- observation-noise scale (1.0–1.5).

Wheel contact condim 6.

**Accepted: s2_v1 iteration 700 = "best_s2"** (falls 5/288; standstill yaw error 0.044 / 0.092 / 0.113; top speed 5.34 m/s). Its full ranges are saved in `outputs/runc/stage2_final_ranges.json`.

### 5.3 Stage 3: forces anywhere (`Deploy-HwForces`)

**Change:** an `omni_forces` event:
- base push with ADR on the application point (offset) and a vertical component;
- kicks on leg bodies;
- sustained pulls.

**Rejected:** turn-while-moving yaw got worse (0.376) and obstacle speed fell 16 %. best_s2 already survives 2–6× the training forces, so it **carries forward** (forces nominal).

### 5.4 Sim-to-real sensitivity sweep (no training)

48 Terrain.py runs per condition, Wilson intervals.
- **Only loop latency ≥ 60 ms is a cliff:** 45/48 falls.
- No significant change from: encoder bias ±0.05 rad, IMU low-pass 20–100 ms, noise 1–2.5×, effort 0.70–0.85, gains 0.75–1.25×.
- Stage 5 (latency 0–40 ms through ADR on an observation delay, `Deploy-HwLatency`) is built and verified but not yet run.

### 5.5 Stage 4: speed on the official curve (`Deploy-HwSpeed`)

**Diagnosis on best_s2** (measured, not assumed):
1. **The motors are not the limit.** A level 2.6 m/s sweep (what 6 m/s needs) uses ≤ 35 % of the thigh's and ≤ 38 % of the knee's speed range at full torque. The rear knees hit their wall because this gait uses them for the airborne recovery swing; the thighs are under-used.
2. **The reward had a valley.**
   - The narrow tracking kernel pays ~0 more than 0.7 m/s from the command, and normalised progress pays only 2/cmd per m/s.
   - Stroking costs 0.5–1.0 per m/s (soft torque limit, smoothness, …).
   - So whenever the command is out of reach (boxes, 10 kg, ≥ 6 m/s), **rolling at 3.4 m/s out-scores any speed between 3.4 and 4.3 m/s** (counterfactual test `reward_breakdown.py`: same command, the policy forced to stroke or to roll).
   - This explains give-up at high commands, and 60 % of obstacle-course time spent at the wheel limit.

**Fix 10** (kept): a second, wide x-tracking kernel exp(−e²/2²), weight 3, only for commands > 3.44 m/s.
- It is bounded and constant at the command, so behaviour at reachable commands is unchanged.
- Hound (arXiv 2312.17507) uses a wider kernel (σ 1) and raises tracking weights at speed for the same reason.
- **Validated offline:** re-scoring the measured behaviours (`rbd_rescore.py`) removes the valley in all 8 box / training cells and makes striding beat rolling in every flat case.

**Result (phase 1, cap 5.5, from best_s2), on fresh seeds:**

| checkpoint | falls | obstacle cruise | stop-go |
|---|---|---|---|
| best_s2 | 1.0 % | 3.66 m/s | 2.44 m/s |
| best_s2's run neighbours (600 / 800 / 900, no speed change) | 2.4–3.5 % | 3.39–3.44 m/s | 2.34–2.39 m/s |
| phase 1, iteration 300 | **0.3 %** | **4.03 m/s** | **2.74 m/s** |
| phase 1, iteration 500 | 4.5 % | 4.01 m/s | 2.68 m/s |
| phase 1, iteration 600 | 2.4 % | 4.05 m/s | 2.73 m/s |

**Reading:** the speed gain (+10–17 %) is systematic. Fall rates sit inside the same checkpoint-to-checkpoint band as best_s2's own run.

**Clamp sweep, phase 1 iteration 300:** at clamp 6.0 it holds **5.75 m/s with 0 kg and 5.56 m/s with 10 kg**; best_s2 slows to 5.02 with 10 kg.

Terrain.py self-contacts are equal: 3 of 24 runs for both.

**Current candidate:** phase 1 iteration 300 with export clamp 6.0. Validation on a second fresh seed set (400–495) is in `outputs/runc/exp/validate_c60`.

---

## 6. The final reward set, term by term

This is the `Deploy-HwSpeed` task with fix 10, i.e. run B's reward plus Phase B. Weights are per second (mjlab scales by dt).

| group | term | weight | purpose / source |
|---|---|---|---|
| Tracking | `track_lin_vel_x_exp` (speed-scaled above 3.44) | 2.0 | exp(−e²/0.25) × max(1, 1 + 0.5(v_cmd − 3.44)); Spot / Hound |
| | `track_lin_vel_x_wide` (fix 10) | 3.0 | exp(−e²/4) for v_cmd > 3.44; removes the give-up valley |
| | `track_lin_vel_x_progress` | 2.0 | min(v, cmd)/cmd for cmd > 1; Extreme Parkour |
| | `track_lin_vel_y_exp` | 2.0 | per-axis tracking; arXiv 2601.10723 |
| | `track_ang_vel_z_exp` | 3.0 | yaw tracking |
| Posture | `base_height` (deadband ±5 cm) | −100 | Lee 2405.01792 |
| | `flat_orientation_l2` / `upward` | −2 / +1 | robot_lab |
| | `joint_pos_penalty` (masked during stumble reflex, eased above 3.44) | −1 | stay near the stance |
| | `joint_deviation_hip` | −0.1 | hips near 0 (organisers) |
| | `joint_pos_limits` | −5 | |
| Body motion | `lin_vel_z_l2`, `ang_vel_xy_l2` | −2, −0.05 | |
| | `nose_down_rate` (one-sided) | −0.4 | anti-nosedive; wheeled ANYmal |
| | `ride_attitude_rate` (gated to impacts) | −2.46 | run B active suspension |
| | `cg_circle` / `cg_rate` / `cg_outside` | −1 / −1 / −10 | professor's CG rule |
| Smoothness / effort | `action_rate_l2`, `smoothness_legs` | −0.01 each | legged_gym / HIMLoco |
| | `joint_acc_l2` (legs / wheels) | −2.5e-7 / −2.5e-9 | |
| | `joint_torques_l2`, `joint_power` | −2.5e-5, −2e-5 | COT |
| | `soft_torque_limit` (plant curve, 75 %) | −5 | P3O derating |
| Contacts / safety | `self_clearance` (2 cm) | −1 | organisers' gap |
| | `undesired_contacts`, `contact_forces` (> m·g) | −1, −1.5e-4 | robot_lab / CaT |
| Gait | `diagonal_pair_gait` (> 3.44 m/s) | +1.2 | Hound |
| | `stroke_headroom` (> 3.44 m/s) | +0.7 | keeps the grounded wheel in its torque region |
| | `feet_air_time_step` / `feet_air_time_variance` (gated: low vx with vy / yaw) | +1 / −1 | structured stepping; 2601.10723 |
| | `stumble_reflex` | +2 | lift a blocked leg (CTBC) |
| Zero command | `stand_still` | −2 | |
| Symmetry | `joint_mirror` | −0.05 | |

**Opt-in terms that were built but rejected** (environment variables, off by default): `XT_WHEEL_GAP` (fix 11, front-wheel minimum gap) and `XT_TERM_PEN` (fixed termination penalty).

---

## 7. Curricula

| curriculum | mechanism | where |
|---|---|---|
| Terrain levels | legged_gym style: promote to a harder row when the robot travels more than half the tile, demote when it fails | all obstacle-era tasks |
| Command range (Phase A) | widen ±vx / vy / wz when tracking > 0.8 × weight. Above the wheel limit: top-band error, pooled across resets; promote 0.25 m/s below 0.20, demote above 0.30, hold between; floor 5.0 / 5.5 | `deploy_terms.command_levels_tracking` |
| Command range (Phase B speed) | fixed cap (`XT_SPEED_FIXED_CAP`), raised in gated steps (5.5 → 5.75 → 6.0) | `Deploy-HwSpeed` |
| Command lanes | 15 % standing, 20 % at the cap, 20 % forward-only, 20 % step commands (no ramp), 10 % turn lane, heading lane; 10 s resampling, 1 s ramp | `UniformVelocityCommandCfg` |
| ADR (Phase B) | Akkaya 2019 with relative scoring; per-dimension ranges, boundary buffers, Δ steps; state saved in the checkpoint | `mdp/adr.py` |

---

## 8. Domain randomisation and disturbances

| item | range | added in |
|---|---|---|
| Ground / wheel friction | 0.15–1.6 per wheel, re-sampled every 2.5–4 s | run A |
| Payload | −1…+12 kg, COM ±7 / ±7 / +14 cm; 30 % corner lane 8–12 kg at ±7 / ±7 cm, 10–16 cm up | Stage 1 / Phase B Stage 1 |
| Pushes | 50–300 N for 0.08–0.12 s every 4–8 s, 70 % lateral (covers Terrain.py's 250 N / 0.1 s shove) | Stage 1 |
| Encoder bias | ±0.015 rad | Phase A |
| Motor (Phase B Stage 2, ADR) | Kp / Kd 0.75–1.25; effort 0.85–1.15; torque noise 0–8 %; damping 0.85–1.15; link mass 0.92–1.08 | Phase B |
| Wheel rolling / spin friction | 0.001–0.025 / 0.003–0.05 | Phase B |
| Observation noise scale | 1.0–1.5 | Phase B |
| Actuation delay | 5–20 ms; observation delay 0–40 ms in Stage 5 (built) | Phase A / B |
| Leg curve | α 0 → 1 (DC → official) | Phase B Stage 1 |

---

## 9. Terminations

- `fell_over`: tilt > 70°.
- `base_contact`: trunk touches the ground.
- `self_collision`: any leg body touches another robot part. Training collision has `conaffinity=1` to match the evaluation MJCF.
- `bad_root_state`, `nonfinite_obs` (NaN guard: treated as a time-out).
- `off_grid`: a time-out at the grid edge, so fast robots stay on obstacle tiles.
- `time_out`: 20 s.

---

## 10. Deployment-side components

These are **not learned**. They live in the exported TorchScript and keep the 360 → 16 contract.

- **Command clamp** (`scripts/export_deploy.py --vx-max`): out-of-range commands are clipped to the trained range, which the organisers allow. The clamp is set to the highest value the clamp sweep shows the policy holding without slowing down, with 0 and 10 kg.
- **Lateral-acceleration envelope** (`--lat-acc 2.943`): limits vx·wz in turns.
- **IMU slow-down governor** (`--slowdown v_safe,hold,rate,thr`, current 3.0, 0.6, 1.5, 1.5):
  - when |roll rate| or |pitch rate| exceeds 1.5 rad/s, cap vx at 3 m/s;
  - hold 0.6 s, then release at 1.5 m/s²;
  - `final_nogov.pt` is the fallback without it.

---

## 11. What did not work, and why

| attempt | result | lesson |
|---|---|---|
| Inherited 66-term reward | paid for strokes and relaxed stability at speed | the reward must encode the gate; restructure, don't tune |
| Curriculum promotion on fleet-average tracking | easy commands opened the cap; give-up at the cap | judge the top band; demote with hysteresis |
| Run C (smoothness, power, heave hinges everywhere) | falls 15/32; 10 kg top speed 5.12 → 3.18 | penalties fought the knee motion needed for impacts |
| Run C2 (same, masked) | stalled | no visible benefit |
| Run G (governor inside the training observation) | top speed 5.23 → 3.34 | exploration noise kept the governor capped 70–99 % of the time |
| Run S (cap free to 7.0 under the DC law) | stalled; knee saturation 16 → 37 % | DC knee wall ≈ 5.2 m/s |
| Phase B Stage 3 (forces) | turn yaw and obstacle speed worse | best_s2 already force-robust |
| Speed v5 (commands to 8 m/s) / 6–8 m/s high-speed lane | robot gives up at high commands | unreachable commands make rolling reward-optimal |
| Plan B (Lagrangian price on fall rate, shared critic) | training collapse: value loss ×13, action std 1.58 → 2.24, reward 112 → 12 | a price set from past rates makes the reward non-stationary. Published PPO-Lagrangian uses a separate cost critic and a slow multiplier |
| Fix 11 (front-wheel minimum gap) | narrowing reduced, collisions not; training self-collisions rose | the front-hip "pinch" lasts ~0.1 s, so shaping acts too late. It was also mostly absent in Terrain.py |

---

## 12. Lessons learned

1. **Measure before changing.** Every successful change (obstacle terrain, corner payload lane, ride term, fix 10) came from a measured cause: a counterfactual, an ablation, a physics check. Changes made on reasoning alone (v5–v7, plan B, fix 11) failed.
2. **Use counterfactual reward tests.** Run the same command while forcing two behaviours through the policy's command input and compare the training reward. This shows directly whether the reward prefers the bad behaviour.
3. **Selection statistics matter as much as training.**
   - Checkpoints of one run vary from 1 % to 4.5 % falls on fresh seeds.
   - A reference chosen *because* it scored well on some seeds will beat everything on those seeds.
   - Always judge on fresh seeds with confidence intervals, and confirm on a second set.
4. **Proxies must match the evaluator.** The training sim counts leg-on-leg self-collision as failure; Terrain.py counts only falls. Report failure kinds separately and check the proxy's ranking against the real evaluator.
5. **Unreachable commands teach giving up.** Raise speed caps only to what the policy can reach, and put "never slow down" into the export clamp.
6. **Physics sets the ceiling, the gait sets the operating point.** On the official curve the thigh has 2.5× unused speed headroom. The remaining speed is a gait question, not a motor question.

---

## 13. Reproducing: commands

Python: `/home/team8914/miniconda3/envs/dhav/bin/python` (written `$PY` below). Repository: `/home/team8914/interiit/xterra_high_speed_challenge`.

Run the tests (about 90, all pass):

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && /home/team8914/miniconda3/envs/dhav/bin/python -m pytest -q tests/
```

**Train a stage** (example: Stage 4 phase 1, from best_s2). Use a systemd unit with a watchdog:

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && B=$PWD/outputs/runc/best_s2 && systemd-run --user --unit=xt-train -p KillMode=process -E TAG=s4_example -E TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwSpeed -E WARM=$B/model_700.pt -E XT_SOFT_LAW=plant -E XT_CORNER_LANE=0.3 -E XT_ANCHOR_BETA=0.1 -E XT_ANCHOR_CKPT=$B/model_700.pt -E XT_STAGE2_RANGES=$PWD/outputs/runc/stage2_final_ranges.json -E XT_STAGE3_RANGES=$PWD/outputs/runc/stage3_final_ranges.json -E XT_SPEED_FIXED_CAP=5.5 -E XT_SPEED_PREF=0.1 -E XT_WIDE_KX=2.0,3.0 -E MAX_ITER=1001 /bin/bash $PWD/outputs/runc/run_stage_watchdog.sh
```

Monitor with screens every 100 iterations and gates every 500:

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && systemd-run --user --unit=xt-train-mon -p CPUWeight=20 -p MemoryMax=10G -E TAG=s4_example -E W=8 -E BEST=outputs/runc/best_s2 -E "SCEN=cruise55 stopgo steer4" -E "CMDS=5.0 5.5 5.75 6.0" /bin/bash $PWD/outputs/runc/stage_monitor4.sh
```

Export with clamp and governor:

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && /home/team8914/miniconda3/envs/dhav/bin/python scripts/export_deploy.py <checkpoint.pt> --out <dir> --vx-max 6.0 --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5
```

Audit on the official curve:

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && /home/team8914/miniconda3/envs/dhav/bin/python scripts/deploy_audit.py --policy <dir>/final.pt --workers 6 --actuator-model xterra2026 --out <audit_dir>
```

Fresh-seed Terrain.py check (288 runs):

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && XT_ACT_LAW=xterra2026 OMP_NUM_THREADS=1 /home/team8914/miniconda3/envs/dhav/bin/python outputs/runc/terrain_headless.py --models <dir>/final.pt --scen cruise55 stopgo steer4 --seeds 96 --seed0 300 --workers 12 --out <out>.json
```

Clamp sweep (deployable top speed):

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && bash outputs/runc/clamp_sweep.sh <checkpoint.pt> <outdir>
```

Watch a policy in Terrain.py on the official curve:

```bash
cd /home/team8914/interiit/xterra_high_speed_challenge && ./watch.sh <dir>/final.pt 1.0
```

**Diagnostic tools** (all in `outputs/runc/`):

| tool | what it measures |
|---|---|
| `reward_breakdown.py`, `rbd_matrix.sh`, `rbd_rescore.py` | counterfactual reward tests and offline re-scoring of candidate rewards |
| `stroke_kinematics.py`, `stroke_phase.py` | the joint speeds a stroke needs vs what the gait uses |
| `shove_test.py` | controlled 250 N shove at speed, failures split by kind and by wheels on the ground |
| `selfcol_probe.py`, `wheel_gap_probe.py` | which bodies self-collide, the 0.3 s before it, front-wheel gap distribution |
| `terrain_selfcol_video.py` | real Terrain.py self-contact detection and video |
| `terrain_speed_budget.py`, `fall_analysis.py` | where obstacle-course speed goes; fall anatomy |

---

## 14. Formulas and algorithms in full

### 14.1 Motor laws

**DC law** (training until 2026-11-27): available motoring torque at joint speed ω is
τ_max = sat·(1 − ω/v_nl), clipped to [0, sat], with braking at full effort.

| joint | sat | v_nl |
|---|---|---|
| hip, thigh | 40 N·m | 19.03 rad/s |
| knee (calf) | 80 N·m | 9.52 rad/s |
| wheel | 14 N·m | 45 rad/s |

**Official XTerra curve** (motoring side, joint side):
- hip / thigh: τ(ω) = min(38.71, 53.34 − 0.9759·|ω| − 0.04997·ω²), 0 ≤ |ω| ≤ 24.3 rad/s (plateau 38.7 N·m up to ≈ 9.9 rad/s);
- knee: τ_k(ω) = 2·τ(2ω), so 77.4 N·m plateau and zero at 12.15 rad/s;
- braking side: DC law (not yet published by the organisers). Wheels: DC law.

| speed | hip / thigh DC → official | knee speed | knee DC → official |
|---|---|---|---|
| 0 | 40.0 → 38.7 | 0 | 80.0 → 77.4 |
| 4 | 31.6 → 38.7 | 2 | 63.2 → 77.4 |
| 8 | 23.2 → 38.7 | 4 | 46.4 → 77.4 |
| 12 | 14.8 → 34.4 | 6 | 29.6 → 68.9 |
| 16 | 6.4 → 24.9 | 8.5 | 8.5 → 44.6 |

**Blend used to move training onto the curve** (Phase B Stage 1): motoring limit = (1 − α)·DC + α·official (official scaled by force_limit / nominal), per robot, α ∈ [0, 1] grown by ADR.

**Motor noise** (Stage 2): applied torque × (1 + σ·N(0, 1)), re-clipped to the limits.

### 14.2 Reward formulas

| term | formula |
|---|---|
| exp tracking | r = exp(−(cmd − v)² / σ²), σ² = 0.25 |
| speed-scaled x tracking | r × max(1, 1 + 0.5·(\|v_cmd\| − 3.44)) |
| wide x kernel (fix 10) | exp(−(cmd − v)² / 2²) if v_cmd > 3.44 else 0 |
| progress | clamp(v, 0, cmd)/cmd if cmd > 1 else 0 |
| height deadband | relu(\|h − h₀\| − 0.05)², h₀ = 0.44 m |
| soft torque limit | Σ_joints relu(\|τ\| − 0.75·τ_avail(ω)) / sat, with τ_avail from the plant's own curve |
| nose-down rate | relu(nose-down pitch rate) |
| ride attitude rate | relu(\|ω_roll,pitch\| − threshold)², only inside impact windows |
| CG guard | quadratic outside a 7 cm circle around the wheel-rectangle centre (scale 7 cm); linear in the offset rate; −10 per 5 cm outside the rectangle |
| diagonal pair gait | 1 when exactly one diagonal pair (FL+RR or FR+RL) is grounded and the other is airborne, for v_cmd > 3.44 |
| stroke headroom | mean over grounded wheels of exp(−(e − e*)²/σ²), e = v_body − ω_wheel·r, e* = v_cmd − v_wheel_target |
| stumble reflex | trigger: horizontal wheel force > max(30 N, 2 × vertical) for 3 frames; for 0.3 s the leg is exempt from pose penalties and lifting pays +2 |
| feet air time (positive) | Σ min(last_air_time, 0.33 s) at touchdown, only when \|vx_cmd\| < 1 and (\|vy_cmd\| ≥ 0.2 or \|wz_cmd\| ≥ 0.3) |
| self clearance | Σ over near-contact pairs ((0.02 − d)/0.02)² |
| contact force | Σ_wheels relu(\|F\| − m·g) |

All rewards are multiplied by the step dt (0.02 s), so a weight is "reward per second".

### 14.3 Command curriculum with demotion (Phase A speed stage)

Every episode-length (1000 steps), with resets pooled since the last check:
1. Collect, over robots commanded in the top band (≥ 0.75 × cap), the relative error Σ|v − cmd| / Σ cmd.
2. Average the last k = 3 windows at the current cap level.
3. If the mean < 0.20, raise the cap by 0.25 m/s. If > 0.30, lower it by 0.25 (never below the floor). Otherwise hold.
4. Restart the window list after any change.

### 14.4 ADR (Phase B), as implemented in `mdp/adr.py`

For each randomised dimension d with nominal n, limits [L, H], step Δ, current range [lo, hi] (starts at [n, n]):
1. At each reset, with probability p_b = 0.5, pick one movable dimension and one of its sides. That robot gets the parameter exactly at that boundary; every other dimension is sampled uniformly in its current range. A fraction p_ref of robots (0.1–0.2) are reference robots with every parameter at nominal.
2. When an episode ends, a boundary robot's result goes into that side's buffer as the pair (success, reference success rate on the same terrain level), where success = no fall / self-collision and tracking ≥ per-axis minima.
3. When a buffer holds m = 240 episodes: p̄ = Σ success / Σ reference rate.
   - If p̄ ≥ t_H (0.95), widen that side by Δ (up to the limit).
   - If p̄ ≤ t_L (0.80), narrow it by Δ (not past nominal).
   - Clear the buffer.
4. The state (ranges, buffers) is saved in the checkpoint, so a resume continues it.

**Stage 2 final ranges:** Kp / Kd 0.75–1.25, effort 0.85–1.15, motor noise 0–0.08, link mass 0.92–1.08, damping 0.85–1.15, wheel spin friction 0.003–0.05, roll friction 0.001–0.025, observation noise ×1.0–1.5.

### 14.5 Anchored PPO

Loss = PPO loss + β·mean_{states in the batch}(Σ_actions ((μ(s) − μ_ref(s)) / σ_ref(s))²), with β = 0.1 and the reference policy frozen (best_s2 or the stage's warm start).

### 14.6 Counterfactual reward test

1. Fix the environment's command at C, which is what the training reward scores.
2. Overwrite the policy's command input with a different value:
   - min(C, clamp) makes the robot stroke;
   - a high value (6.5) makes it roll.
3. Compare the per-second training reward of the two behaviours, term by term, under identical conditions.

If rolling scores higher, the reward itself prefers giving up.

### 14.7 Selection statistics

- **Falls:** k of n runs; 95 % Wilson interval p̃ ± z·√(p(1 − p)/n + z²/4n²) / (1 + z²/n).
- **Two checkpoints differ** only if their intervals separate. Use n ≥ 288 runs on fresh seeds, then confirm on a second set.

### 14.8 IMU slow-down governor (exported)

Each control step:
- if max(|roll rate|, |pitch rate|) of the newest observation > thr (1.5 rad/s), set the cap to v_safe (3.0 m/s) and reset the hold timer (0.6 s);
- after the hold, raise the cap at 1.5 m/s² back to the clamp;
- the commanded vx is min(cmd, cap), and every history frame stores the command that was actually applied.

---

## 15. Glossary

| term | meaning |
|---|---|
| **ADR** | Automatic Domain Randomisation: randomisation ranges grow only while the policy copes at their edges |
| **Anchor** | a penalty on drifting from a frozen reference policy |
| **Band error** | relative velocity error of robots commanded in the top 25 % of the forward range |
| **Clamp** | the export-side maximum forward command |
| **Corner lane** | the share of payload draws that place a heavy payload at a corner |
| **Gate** | a full evaluation (audit + Terrain.py + speed probe) every 500 iterations |
| **Governor** | the export-side IMU slow-down |
| **Wheel limit** | 3.44 m/s, the fastest pure rolling speed |
| **Stroke** | a rearward leg sweep with the wheel grounded, giving speed above the wheel limit |
| **Valley** | a speed range where the training reward is lower than at the rolling speed, which makes slowing down reward-optimal |
| **best_s2** | the Stage 2 (Phase B) accepted policy, `outputs/runc/best_s2/model_700.pt` |

---

# Part II: Phase A research and design log (complete)

*Literature, the design of every Phase A stage with sources, every measurement, every run's result, up to the submitted B 500 and the Phase B roadmap. Written as the work happened (2026-11-24 → 2026-11-28).*

## Deployability research (2026-11-24)

Trigger: organisers' review PDF ("XTerra Robotics Review Meet"). A policy must pass a **deployability gate** in sim, meaning stable posture, no self-collision, smooth motion and good command tracking. Only then do top speed and COT rank it. This document collects the literature and turns it into a plan. Nothing is implemented yet.

### 1. Where we stand

The current task (CG-V2-FT) has **66 reward terms and 7 terminations**. Measured against the PDF:

| PDF item | Our setup | Status |
|---|---|---|
| Heavy leg use or large contact forces when not needed | `stance_leg_push`, `diagonal_stroke`, `coordinated_stroke` (+5), `rear_thigh_drive` (+5), `stride_air_time`, `speed_beyond_rolling` (+2) all *pay* for leg strokes | **against the gate** |
| Large height changes; nosedive | `base_height` speed-gated (relax 0.7); `lin_vel_z` relaxed 0.6 at 4–5.5 m/s | **relaxed at speed** |
| Jerky joints | `action_rate` and `smoothness` relaxed 0.6 at speed | **relaxed at speed** |
| Hips spreading, keep hip at 0 | `joint_deviation_hip` gated 2.5–3.4 m/s, relax 0.5 | **relaxed at speed** |
| Yaw tested at high friction | friction DR capped at 1.25 on purpose; ±3 rad/s skid deadzone; spin-out at top speed | **untested regime** |
| vy tracking | vy05 0.92 and vy03_10kg 0.80 (35,400), below 34,900 | weak |
| Self-collision with a gap | barrier, termination, knee-trunk barrier; 23 mm min clearance at 35,400 | good, keep |
| Stance and CG | CG band, h/2 lower bound, CG over contacts | good, keep |
| Pushes and payload | 50–300 N × 0.1 s every 4–8 s; COM band; −1 to +12 kg | good, check while moving fast |
| Zero-command drift | `stand_still`, `joint_pos_penalty` ×15, `no_command_motion` | present, unmeasured |

**Conclusion:** the stability terms were deliberately relaxed at speed, and the speed terms pay for exactly the behaviour the organisers reject. Tuning weights will not get us out of this. The reward needs restructuring.

### 2. Literature findings

#### 2.1 How wheeled-legged RL controllers move (consensus)
- **They drive with the legs held near the default pose at all speeds** and use the legs as suspension only. Sources:
  - ETH ANYmal-W (Lee et al., Sci. Robotics 2024, arXiv 2405.01792): 5 m/s on wheels only, mechanical COT about 0.01 when driving.
  - Unitree Go2-W / B2-W in robot_lab (github.com/fan-ziqi/robot_lab, `config/wheeled/unitree_go2w`): **the same action scales as ours** (hip 0.125, thigh/calf 0.25, wheel 5.0).
- robot_lab's key term is `joint_pos_penalty`: L2 distance of the legs from the default pose, **always on**, ×5 at zero command (weight −1.0).
- **vy comes from stepping** (lateral foot placement, trot-like). No published policy skates sideways. In arXiv 2601.10723 an end-to-end baseline *failed to learn vy*; a gait prior fixed it.
- **Yaw comes from skid steer plus stepping at high rates.** Skid steer saturates at high μ, because the long wheelbase scrubs. That explains our high-friction yaw risk (2601.10723, 2507.22345, 2010.06322).
- **No RL work uses leg strokes on driven wheels to exceed the rolling limit.** Our 6 m/s bound/skate is off the published path, and it is the behaviour the PDF flags.
- Height is held with a deadband (±5 cm, Lee), v_z² −1.25…−2, roll/pitch rate −0.05…−0.4, orientation −1…−2.

#### 2.2 Enforcing hard rules without weight tuning (constrained RL)

| Method | Mechanism | Evidence | Effort | Pitfalls |
|---|---|---|---|---|
| **CaT**, Constraints as Terminations (arXiv 2403.18765) | per step δ = maxᵢ pᵢᵐᵃˣ·clip(cᵢ⁺/cᵢᵐᵃˣ,0,1); rewards ×(1−δ), δ used as a soft done. Hard rules p=1; soft p 0.05→0.25 ramped to about 60% of training | Solo-12 sim2real; more than 60 constraints; 0.5% torque violation vs 8% for N-P3O | about 1 day. With our LSTM, keep real `dones` for hidden-state resets and add a separate float δ buffer in GAE | rewards must be **positive** (a negative penalty × (1−δ) rewards violation), so our negative terms would have to go; a constraint violated from the start blocks learning |
| **N-P3O** (arXiv 2309.15430, ETH, wheeled-legged ANYmal) | penalised PPO with cost critic(s) on indicator costs, normalised so κ≈1 | **the only wheeled-legged constrained-RL sim2real result**; joint-speed violations 533 → 0.49 per episode | about 2 days (cost critic, normalisation, κ schedule) | κ annealing details inconsistent in the paper |
| PID-Lagrangian (arXiv 2007.03964) | λ from PID on J_C − d | Safety Gym; on legged robots it needed 5 tuning rounds | about 1.5 days on top of cost critics | λ blow-up when ε = 0 |
| CBF / safety filter (arXiv 2510.14959) | projection during training only | humanoid sim2real | geometric constraints only | organisers run the raw policy, so transfer is partial |

Literature thresholds:
- joint speed and torque ≤ 75% of physical (P3O);
- |hip ab/ad| ≤ 0.2 rad (CaT);
- base roll/pitch ≤ 0.1 rad (CaT);
- action rate ≤ half the joint speed limit (P3O);
- foot force ≤ about 2× the static per-foot load (CaT; the scaling is inferred);
- probabilistic constraint limit 0.025 (Kim et al., arXiv 2308.12517).

#### 2.3 Smoothness and deployability techniques
- **First- and second-order action smoothness on leg targets.** legged_gym −0.01; walk-these-ways −0.1 each on scaled targets; Hound, a 6.5 m/s quadruped (arXiv 2312.17507), −2.5 / −0.8. Plus joint acceleration −2.5e-7.
- **Lipschitz gradient penalty (LCP)** (arXiv 2410.11825): λ·E‖∇ₛ log π‖² over the full history, λ = 0.002. It gives the best jitter/return trade-off in its Table I, better than low-pass filters or smoothness rewards alone. The L2C2-v2 follow-up on Go2 stays upright under abrupt command changes. The change is a few lines in the PPO loss and leaves the contract alone.
- **Zero command:** Spot/robot_lab pose penalty ×5 at zero command; wheel-velocity penalty at zero command; 10–15% exactly-zero commands, with pushes applied to them.
- **Command onset:** keep the ramp, but put about 20% of envs on unramped step commands so a joystick step doesn't jolt the robot. Penalise base acceleration.
- **Derating:** soft torque limit Σ clip(|τ| − 0.75 τ_lim, 0), or a CaT torque constraint. This is not an actuator change.
- **COT:** positive mechanical power plus an I²R (τ²) term, which tracks battery draw better than |τq̇| alone (arXiv 2509.06342), eased in over training.
- **Pushes while moving:** impulses at all speeds, plus a continuous random force of ±30–50 N (HIMLoco).
- **Symmetry augmentation** (Mittal et al., arXiv 2403.04359) beats a mirror loss and makes the policy more predictable. The LSTM needs whole mirrored sequences.
- **Size cap:** an MLP over short history (HIMLoco uses 6 frames) is the standard. Distil later if needed.

### 3. Proposed plan (for discussion)

**Stage 0: deployability audit (about half a day).** Turn every PDF item into a MuJoCo metric: height mean and deviation, height-rate RMS, hip |q|, wheel x vs hip and COM, roll during vy, pitch during acceleration and braking, minimum self-clearance, joint acceleration and jerk, action rate, leg contact force, leg power at each speed, zero-command drift (position and yaw over 10 s, with and without a push), yaw drift on pure vx, vx/vy/yaw tracking error at μ = 0.4 / 1.0 / 1.6, command-onset jolt (peak base acceleration in the first 0.5 s), and pushes while rolling at 1/2/3 m/s with 10 kg. Each metric gets a pass threshold and the results combine into one score. This becomes the checkpoint selector. Run it on 34,900 and 35,400 first.

**Stage 1: clean "Deploy" task (about 1 day to build, plus overnight training).**
- Start from Phase1 rather than the skate stack, so about 20 terms instead of 66.
- Base rewards:
  - robot_lab Go2-W style, legs held near the default pose at all speeds;
  - height deadband;
  - orientation and roll during vy;
  - first- and second-order smoothness and joint acceleration;
  - stand-still package;
  - contact force above a threshold;
  - soft torque limit at 0.75;
  - power plus τ².
- Keep from our work: the self-collision barrier and termination, the knee-trunk barrier, the CG band and h/2 bound, CG over contacts, payload, pushes and the NaN guard.
- Commands: vx up to the wheel ceiling (about 3.4 m/s) first, vy about 0.7 m/s with stepping allowed only when vy or yaw dominates, yaw about 1.5 rad/s.
- Friction DR 0.3–1.6, oversampling high μ on yaw commands.
- Pushes at all speeds; 20% unramped step commands.
- Optionally add the LCP gradient penalty.

**Stage 2: hard constraints.** If the audit still shows violations (self-contact, hip, height, torque), move those items to CaT, after converting the remaining penalties to positive form, or to N-P3O indicator costs.

**Stage 3: speed beyond the wheel ceiling, only after the gate passes.** Leg strokes only above about 3.4 m/s, and only where they actually reach the commanded speed (the PDF flags "5 m/s without reaching it"). The PDF tolerates slightly erratic motion at very high speed.

Open questions:
- Deadline.
- Whether a top speed of about 3.4 m/s with low COT is an acceptable first target.
- Scratch training vs a warm start. A warm start carries the bounding habit; robot_lab-style policies train from scratch in a few thousand iterations.
- Organisers' pending observation doc and policy-size cap: history length may change, and so may the actor architecture (MLP vs LSTM).

### 4. Stage 0 result: the deployability audit (built 2026-11-24)

`scripts/deploy_audit.py` (tests: `tests/test_deploy_audit.py`). It runs 22 MuJoCo scenarios through the organisers' sim2sim contract: `eval_policy_dhav1w.rollout`, the policy's own `deploy.yaml`, the DC-motor curve and the evaluation MJCF. It then applies about 290 gate checks and writes `audit.md` / `audit.json`. One policy takes about 2 min with 6 workers.

```bash
taskset -c 16-31 python scripts/deploy_audit.py --policy <final.pt or model_N.pt> --workers 6 --out analysis/audit/<name>
```

**Scenarios.** 10 kg payloads at +14 cm, corner payloads at (±7, ±7, +14) cm, pushes of 250 N for 0.1 s (PS):

| Group | Contents |
|---|---|
| Standing | 8 s at zero command; standing with a corner payload and two lateral pushes |
| Command step | unramped 0 → 2 → 0 m/s, measuring nosedive and wheel lift during acceleration and braking |
| Forward | 1, 2, 3, 4 and 5 m/s, ramped over 1 s (Hound) |
| Top speed | 0 kg and 10 kg |
| Lateral | vy = ±0.5 and +1.0 m/s |
| Yaw | wz = ±1 rad/s at wheel friction μ = 0.4, 1.0 and 1.6 (PDF: yaw is tested at high friction) |
| Turning | 3 m/s with 0.8 rad/s |
| Pushes while moving | at 1, 3 and 5 m/s, corner payload |
| Rough | 10 cm rough ground at 2 m/s (PS: obstacles up to ~10 cm) |

**Checks.** Every threshold carries its source in the `THRESH` table, printed in each report:
- **Problem statement:** 70° = fall; no self-contact.
- **Papers:**
  - Lee et al.: height deadband ±5 cm, 20 % tracking success, 0.05 zero-command threshold.
  - CaT: tilt 0.1 rad, hip 0.2 rad.
  - Kim et al.: orthogonal velocity 0.35, violation fraction 2.5 %.
  - P3O: 75 % of joint-speed and torque limits, target rate and joint acceleration at half the speed limit.
- **Derived** (marked as such): a 2 cm self-clearance gap; a per-wheel force cap of m·g, from CaT and legged_gym scaled to our robot; height std 1.8 cm, from the deadband; a 2 s push-settle time; a stance tolerance of 0.1 rad.
- **Rules that depend on speed** (from the PDF):
  - Up to the wheel limit (3.44 m/s), all style checks apply and wheels must stay grounded: the legs are quiet.
  - Above it, leg use passes only if the robot actually reaches the commanded speed.
  - Rough ground gets only the hard checks, as CaT does.

**Validation found a simulator pitfall.** MuJoCo 3.10's `mj_geomDistance` returns 0, or minus the true gap, for some box-box poses (trunk vs thigh). In a 734-case comparison against exact point-to-box ground truth, it was wrong by more than 2 mm in 45 cases. The audit re-evaluates non-positive results under 1e-4 rad perturbations and with the argument order swapped, and that gave 0 errors. A real penetration stays negative and is also counted through MuJoCo contacts.

**Geometry fact that matters for design.** At the calibrated stance, the front thigh is only **4.2 cm** from the trunk box, the closest pair on the robot. Any rearward swing of the front thigh eats into the 2 cm gate. This independently supports the literature's "legs near the default pose".

**Calibration.** The organisers' example `submission/final.pt` on `test/clean` (undertrained, forward only) scores **FAIL, 179/293**. It falls in 11 of 22 scenarios, and its hips, wheel placement, posture, torque use and yaw tracking all fail. So the gate separates bad from good as intended. 34,900 and 35,400 were not audited: they need their custom command wrapper, and we chose not to build on them.

### 5. Stage 1 design (draft, every value sourced)

Built fresh on `test/clean`'s Phase1 task: the organisers' scene, actuator and observation contract (6 × 60 → 16).

| Part | Choice | Source |
|---|---|---|
| Actor | MLP 512-256-128 ELU over 6 frames (stock) | HIMLoco 6-frame MLP; robot_lab; easy to distil under the size cap |
| Tracking | exp kernels on xy velocity (w 3.0) and yaw (w 1.5), σ 0.5 | robot_lab Go2-W |
| Posture | leg L2 to the default pose, always on, w −1.0, ×5 at zero command | robot_lab `joint_pos_penalty`, Spot |
| Height | penalty outside ±0.05 m of 0.44049 m | Lee 2405.01792 |
| Body motion | v_z² −2.0, ω_xy² −0.05, orientation g_xy² −2.0 | robot_lab, 2601.10723 |
| Smoothness | action rate −0.01, 2nd difference −0.01, leg joint acceleration −2.5e-7, wheel acceleration −2.5e-9 | legged_gym, HIMLoco, robot_lab |
| Effort / COT | torque² −2.5e-5, joint power −2e-5 | robot_lab |
| Derating | soft torque limit at 0.75·τ_avail | legged_gym `soft_torque_limit`, P3O |
| Contacts | wheel force above m·g penalised; undesired contacts −1 | robot_lab, CaT (scaled) |
| Zero command | stand_still −2.0, wheel velocity penalty, 15 % zero commands with pushes | robot_lab, Spot |
| Symmetry | diagonal `joint_mirror` −0.05 | robot_lab |
| Safety | self-contact and knee/base contact terminate the episode | PS, PDF, CaT hard constraints |
| Commands | start ±1 m/s and ±1 rad/s; widen when tracking error < 20 %; vy up to 1 m/s, stepping allowed | robot_lab, Lee, 2601.10723 |
| DR | friction 0.3–1.6; payload −1…+12 kg, COM ±7/+14 cm; 250 N × 0.1 s pushes every 4–8 s at all speeds; random force ±30 N; 20 % unramped step commands | PS, robot_lab, HIMLoco, research review |
| Terrain | flat plus rough up to 10 cm, no stairs | PS |
| Selection | the deployability audit, not training reward | Stage 0 |

**Speed.** Every published wheeled-legged RL controller propels itself with the wheels alone, with ETH reaching 5 m/s on larger wheels. **No published work uses leg strokes on driven wheels to go beyond the rolling limit.** Our rolling limit is 3.44 m/s, so the team's ≥ 5 m/s floor requires leg propulsion that research cannot specify. Proposal: Stage 1 passes the gate up to the wheel limit, using research only. Stage 3 then adds strokes above 3.44 m/s under the audit's rule that leg use is allowed only when the robot actually reaches the commanded speed.

### 6. Stage 1 as built (2026-11-24)

Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy`, defined in `config/dhav1w/deploy_env_cfg.py` with terms in `mdp/deploy_terms.py`. It is built on the organisers' Phase1 environment on `test/clean`, so the contract is unchanged: 6 × 60 = 360 actor inputs, 414 critic inputs, 16 interleaved actions, a 512-256-128 ELU MLP, and stock PPO with the wheel std capped at 4. It has **21 reward terms**; the old task had 66.

Every value comes from §5's table. The robot_lab weights were checked against the source file (`unitree_go2w/rough_env_cfg.py`), not just the summary. Two things differ from §5:
- **Self-collision physics.** The starter's collision config is `contype=1, conaffinity=0`, which means the training sim never generates contacts between two robot parts. The evaluation MJCF uses 1/1, so the Deploy task sets conaffinity to 1 to match it. A smoke test shows the leg-into-trunk and hips-inward poses now raise `self_contact` in 40–50 % of steps, and they terminate the episode.
- **Commands are step changes** (mjlab's default), not ramps. Training on steps covers the harder case the PDF flags (sudden commands); a ramp is a slowly varying step.

Checks: 20 CPU unit tests (`tests/test_deploy_terms.py`, `tests/test_deploy_audit.py`), and a GPU smoke run with 64 envs and 300 steps (no NaN; reward sizes are in robot_lab's proportions).

**Selection.** `scripts/deploy_audit.py` runs on exported checkpoints. The best checkpoint is the one with the most gate checks passed.

**Watch criteria.** Each check is 20–25 min apart:
- `Curriculum/command_levels/lin_vel_x_max` rises towards 3.44.
- Terrain level rises.
- Tracking reward is above 0.8 × its weight.
- `self_collision` and `fell_over` termination rates fall.
- Leg std falls.

**Stop rule.** If the curriculum or tracking stalls across two checks, stop, diagnose and revise the plan before resuming.

### 7. Stage 2 plan: structured stepping for sideways and turning (2026-11-24)

**Why this before curbs or speed** (agreed with the user, then checked against evidence). vx, vy and yaw tracking is part of the gate in every scenario. The PDF calls weak vy a stability risk after kicks, and yaw that works only on low friction a flat fail. Curbs and speed attempts will be tested while following commands too.

**Evidence that wheels alone are not enough:**
- **Physics.** A Coulomb-friction model of the stance geometry, with 33 kg (10 kg payload), was used to check an in-place yaw of 1 rad/s with all wheels grounded. It needs wheel surface speed 0.61 m/s, against 0.20 m/s for pure rolling, and 0.5 m/s of scrub slip per wheel. On μ 1.6 that takes **11.1 Nm of the 14 Nm wheel torque (79 %, above the 75 % derating limit)** and **259 W of scrubbing**. Skid-steer is feasible, but it fails the torque rule and is expensive in COT. This is why yaw tracking gets worse as friction rises.
- **Audits 2800 → 4000.**
  - Turning improves slowly: 0.47 → 0.63 rad/s on μ 1.6 for a 1 rad/s command.
  - It is asymmetric: −1 rad/s on μ 1.6 went from 0.62 to 0.48.
  - Turning at 3 m/s regressed: 0.56 → 0.41.
  - The policy already lifts wheels during yaw (17–23 % of steps) and sideways motion (64–88 %), but unstructured: 41–72 % of steps break the target-rate limit.
  - Sideways tracks within 10–22 % but is jerky.
  - So the policy is discovering stepping without structure, and with a left/right bias.

**Design**, every item sourced:
1. **Per-axis tracking**, as in arXiv 2601.10723 (wheeled Go1, omnidirectional): exp(−4e²) per axis with weights **vx 2, vy 2, yaw 3**. Our combined xy kernel lets the vx error mask vy, and yaw was weighted at only 1.5.
2. **Stepping only where the paper's gait library steps.** 2601.10723 drives for straight and stationary commands and trots for yaw and vy. Gate: |vx_cmd| < 1.0 m/s and (|vy_cmd| ≥ 0.2 or |wz_cmd| ≥ 0.3).
   - Inside the gate: legged_gym `feet_air_time` (weight 1.0), with the threshold at **0.33 s = the paper's trot swing time** (duty 0.4 at 1.2 Hz).
   - robot_lab Go2 `feet_air_time_variance` (−1.0) on the diagonal pairs, which pushes the steps towards a trot.
   - Outside the gate nothing rewards lifting, so the legs stay quiet.
3. **Left/right symmetry** (Mittal et al. 2403.04359, built into rsl_rl 5.4 `Symmetry`). It fixes the measured ±yaw asymmetry and should balance left and right sideways motion. Planned as a separate step 2b, because its observation and action mirror maps need their own tests. The actor-only mirror loss goes first, since it needs only the 360-d actor map.
4. **Warm start** from the best Stage 1 checkpoint; the contract is unchanged.

**Success test.** The audit's yaw cases at μ 0.4, 1.0 and 1.6 track within 20 % in both directions, torque stays within 75 %, sideways targets are smooth, there is no wheel lift on pure vx, and every Stage 1 pass is kept.

**Stage 2 as built (not yet trained).** Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Step` (`dhav1w_deploy_step_env_cfg`, runner `Dhav1wSymmetryRunner`):
- Per-axis tracking: vx 2, vy 2, yaw 3.
- Gated `feet_air_time_step` (1.0, 0.33 s) plus `feet_air_time_variance` (−1.0).
- The curriculum widens vy on its own tracking term.
- **Symmetry data augmentation** (Mittal et al.; the paper recommends augmentation and gives no fixed mirror-loss weight). Only the actor observation is mirrored. The mirror maps in `mdp/symmetry_dhav1w.py` were verified against MuJoCo (`outputs/diag/check_symmetry.py`): mirroring a random physical state reproduces the mirrored observation with error 0.0 over 200 states, and every leg geom lands at its reflected position and velocity, wheels included.

Checks:
- 16 CPU unit tests.
- A GPU smoke run (rewards and observations finite).
- A 4-iteration training smoke run: symmetry loss is logged, and the warm start from Stage 1 model_4000 transfers actor and critic (std 1.24 carried over).

**Stage 1 result and handover (12:37).**
- Audits: 2800 → 261, 4000 → 268, 6000 → 279, 8000 → 279, 10000 → 272.
- The run was stopped after two audits without improvement. Best checkpoint: **model_6000**, 279/307.
- At model_6000, all falls, self-contact, clearance and knee-touch checks pass in every scenario. Standing, forward 1–3 m/s, pushes and rough ground pass. Yaw drift on pure vx is within its limit.
- Still failing at model_6000:
  - in-place turning on μ ≥ 1.0 (26–41 % error);
  - jerky sideways leg targets (70–93 % of steps over the rate limit);
  - hips spreading during turns.

Stage 2 was launched from model_6000 at 12:37 (10,000 iterations).

### 8. Professor's CG proposal: evaluated against measurements (2026-11-24)

**Proposal.** Keep the COM ground projection within about 7 cm of the wheel-rectangle centre: a quadratic penalty outside 7 cm, a linear penalty on sudden changes, and a very large penalty outside the 4-wheel rectangle.

**Measured.** The audit now logs the COM projection against the 4-wheel rectangle every tick, as information only. Results for Stage 1 model_6000 (`analysis/audit/cg_check/s1_6000`):

| Regime | COM offset p95 / max | min margin to rectangle edge | offset rate p95 |
|---|---|---|---|
| standing, 1–3 m/s, turning, sideways (trained range) | 1.8–3.4 / ≤ 4.9 cm | ≥ 13 cm | 0.3–21 cm/s |
| 250 N pushes (standing, 1 and 3 m/s; corner 10 kg) | 5.0–5.6 / 6.8–7.7 cm | ≥ 11.8 cm | 7–10 cm/s |
| 10 cm rough ground | 6.2 / 7.8 cm | 14.7 cm | 22 cm/s |
| above the trained range (4–5 m/s, top speed) | 7.9–11.2 / 8.5–12.9 cm | ≥ 10.5 cm | 14–24 cm/s |

- **The COM never left the wheel rectangle** in any scenario. The closest it came was 10.5 cm from an edge, in a push at 5 m/s. So the very-large penalty would never fire.
- **Inside the trained range it already stays well inside 7 cm**, except for brief peaks of 7–8 cm during 250 N shoves and on rough ground.
- **Built-in offset.** At the calibrated stance the COM sits about 2 cm ahead of the rectangle centre (COM x −0.034 m, centre −0.055 m), and a 10 kg corner payload adds about 2 cm per axis. That leaves only about 2–3 cm of the 7 cm circle for dynamics.

**Decision: don't add it as a training penalty now. Monitor it in every audit instead.**
1. In the regime we train it is already satisfied, so the term would add nothing.
2. Where it would fire, it would fight behaviour we need. During shoves the COM *must* move relative to the wheels for the robot to recover. Re-centring a corner payload within 7 cm needs the legs to shift or abduct, which conflicts with the PDF's "hips at 0, near stance". Diagonal stepping (Stage 2) also moves the COM relative to the wheels on purpose.
3. **The regime where it is clearly violated is above 3.44 m/s (8–13 cm), with leg strokes. That is Stage 3**, so the proposal is most valuable there, as a stability constraint on stroking.

Planned use: take it up in Stage 3, and re-check whenever an audit shows the trained-range offset rising above 7 cm or the margin falling below about 10 cm.

### 9. Terrain.py stress test: deployability failures the audit missed (2026-11-24 15:45)

`outputs/diag/terrain_stress.py` is a headless replica of `xterra_ultimate_test/scripts/Terrain.py`. It uses the same scene, gamma DR, delay, shoves, heading hold and obstacle streaming, and the same fall test (70°, trunk contact, body < 0.14 m), with scripted commands. It ran 7 schedules × 5 seeds at gamma 1. Results are in `analysis/terrain_stress/*.json`.

| schedule (all commands in the trained range unless marked) | Stage 1 model_6000 falls | Stage 2 model_6000 falls |
|---|---|---|
| forward 1→3.4 m/s with heading changes | **5/5** | **5/5** |
| turn in place ±1–1.4 rad/s, heading steps ±90–135° | 0/5 | 0/5 |
| sideways ±0.5–1 m/s | 2/5 | 1/5 |
| mixed vx / vy / yaw | 4/5 | 0/5 |
| out of range: 5 m/s + steering, 6–9 m/s, 3 m/s sideways | 15/15 | 12/15 |

**Root causes:**
1. **Discrete obstacles.** Every in-range fall happened 0.00–0.26 s after a wheel hit one of Terrain.py's boxes (2.5–10 cm) or speed bumps, at 2–3.4 m/s. Our training terrain has only heightfield noise (no discrete edges), and the audit's rough case uses smooth spheres at 2 m/s, so neither trained nor tested this. The PS requires obstacles of about 10 cm.
2. **Self-collision on rough ground.** It happens in almost every moving run, even in range: Stage 1 front thigh against the trunk front blocks; Stage 2 front wheel against the rear calf or wheel on the same side. The flat-ground audit never triggers it.
3. **Out-of-range commands** always fail. The fix is a deploy-side command clamp (the PDF allows ignoring out-of-range commands).
4. **"Keeps moving while flipped"** is Terrain.py itself. It flags "BODY FELL" but never stops the simulation; the hardware safety cuts out at 70°. The policy is not expected to recover from falls (PS).

**Consequences:**
- Neither policy is deployable yet. Stability is good for driving, turning, sideways motion and pushes on flat or rough ground, but **not on discrete obstacles at speed**, and there is self-contact on rough ground.
- The gate must include this test, in-range schedules only.
- Discrete obstacles (boxes, curbs, bumps of 2.5–12 cm) must enter training next.

### 10. Obstacle stage: evidence and design (2026-11-24 16:20)

**Fall mode** (`analysis/terrain_stress/s2_6000_inrange_detail.json`). All 10 in-range falls are **forward nosedives**: pitch 70° with small roll, 1.1–2.7 m/s, on obstacles 2.5–9.5 cm tall, within 0.13 s of a wheel touching the obstacle. The PDF names this failure ("avoid nosedive… the front hits the ground").

**Physics vs policy** (`outputs/diag/passive_step.py`). Legs PD-held at stance (deploy gains), wheels at a constant speed target, 10 kg payload, a sharp box:

| box | 1 m/s | 2 m/s | 3 m/s |
|---|---|---|---|
| 2.5 cm | climbs | climbs | climbs |
| 5 cm | climbs | climbs | climbs |
| 7.5 cm | stalls | stalls | climbs |
| 10 cm | stalls | stalls | **flips** |

**The flips at 2.5–9.5 cm and 1–2.7 m/s are policy-induced.** A passive robot survives there. Only 10 cm at 3 m/s is a physical limit, matching the research estimate (tripped-tipover model, critical speed 3.1–3.3 m/s at 10 cm). An edge above the 8.6 cm wheel radius cannot be rolled over at any speed, so the robot must lift a leg or stop.

**Research summary** (agent report, sources inline):
- **Discrete-obstacle curriculum is necessary but probably not sufficient** (legged_gym 2109.11978, Isaac Lab rough boxes 5–20 cm, Lee et al. 2020 2010.11251).
- **Blind policies on steps succeed with an active leg response**, learned via privileged critics and memory (Lee 2020: history matters most on steps, 2 s TCN; a foot-trapping reflex emerged), or via stall/stumble-triggered leg lifting (CTBC 2509.02986: lift on more than about 30 N horizontal wheel force for 3 frames, clearance bonus; Chamorro 2402.06143: stall penalty, step reflexes by bumping, Ascento 15 cm).
- **Anti-nosedive shaping:** pitch rate −0.4·|ω_y| (wheeled ANYmal 2405.01792 scale). A one-sided version avoids suppressing leg-lift nose-up.
- **Posture:** crouching 5 cm or moving the front wheels 5 cm forward raises the 10 cm flip speed from about 3.2 to about 3.8–3.9 m/s. This conflicts with the PDF's "near stance", so it is not used.

**Design: obstacle stage v2.** Warm start from Stage 2 model_6000.
1. Terrain: 50 % sharp boxes 2.4→12 cm (`BoxRandomSpreadTerrainCfg`, random yaw, 0.15–2.5 m) under the terrain curriculum, plus 30 % rough and 20 % flat. *Built.*
2. Stumble-triggered leg response:
   - Detect when a wheel's horizontal contact force exceeds max(30 N, 1.5 × vertical) for 3 consecutive steps (CTBC trigger, legged_gym stumble ratio).
   - For the next 0.3 s, that leg is exempt from the leg-pose penalties and earns a clearance bonus (CTBC).
   - Without this, `joint_pos_penalty` (always on) punishes exactly the reflex needed.
3. One-sided nose-down pitch-rate penalty, −0.4·relu(nose-down pitch rate), at the wheeled ANYmal scale.
4. 2 cm self-clearance margin, validated analytic geometry, −1 per pair. *Built.*
5. Positive-only stepping reward for yaw and lateral commands (fixes the Stage 2 finding). *Built.*
6. Deploy-side command clamp to the trained range (the PDF allows ignoring out-of-range commands).
7. Gate: the Terrain.py stress test (in-range schedules) joins the audit.

**Decision for the user.** Memory. The actor sees 6 frames (0.12 s). That is enough to detect an impact, but not to remember the front impact until the rear wheels reach the obstacle (0.17 s at 3 m/s, 0.5 s at 1 m/s). Lee 2020 shows history matters most on steps. A longer history (25–50 frames) or an LSTM changes the actor input dimension (360 → 1500–3000), which the team rule fixes at 360. The README allows changing history length.

**Obstacle stage as built (not launched).** Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Obstacle`, 27 terms, symmetry runner, 6-frame actor (user decision). Items 1–7 above are implemented:
- **Stumble reflex** (`stumble_reflex`, CTBC trigger at horizontal > max(30 N, 2 × vertical) for 3 frames, 0.3 s window, lift bonus 2.0) plus `joint_pos_penalty_masked`. Smoke test with the Stage 2 policy: the reflex is active 0.2 % of the time on flat or rough ground and 0.5 % on boxes.
- `nose_down_rate` −0.4.
- `self_clearance` −1 at a 2 cm margin.
- Positive-only stepping.
- **Clamped export** (`scripts/export_deploy.py`). Stress test with 3 m/s sideways commands: 0/5 falls, against 2/5 unclamped. Forward commands still fall at the clamped 3.44 m/s, because those are the obstacle nosedives.
- The watchdog with `STRESS=1` exports each audited checkpoint and runs the in-range Terrain stress test (gate part 2).

Checks: 20 CPU unit tests; GPU smoke runs (env, reflex triggers, 5 warm-started training iterations).

**Open decision: contact stiffness.** The training wheel contact uses solimp width 0.023 m (`dhav1w_constants.FULL_COLLISION`). The organisers' evaluation MJCF uses 0.001 m, and Terrain.py is stiffer still (solref 0.002). Obstacle impacts are therefore gentler in training than in either evaluator. Both settings come from the organisers' starter, so this is not changed without the user.

### 11. Speed stage plan (prepared 2026-11-24 16:40; launched only via the gate procedure)

**Goal.** Reach at least 5 m/s without losing the stability the earlier stages earned. Warm-start from the best stable obstacle-stage checkpoint. Wheels top out at 3.44 m/s, so the legs must add propulsion above that. No published RL controller does this on driven wheels (section 2.1), so the stage is built to let the policy *discover* leg propulsion only where it is needed, with the professor's CG constraint as the stability guard.

| Item | Design | Source |
|---|---|---|
| Command range | widen vx up to 5.5 m/s with the same legged_gym curriculum (step 0.5, tracking > 0.8 × weight) | legged_gym; team floor 5 m/s |
| Speed practice | 20 % of moving envs pinned near the current forward cap (the organisers' `rel_atcap_envs` lane) | organisers' command class |
| Leg freedom above the wheel limit | leg-pose penalty scaled by s(vx_cmd) = 1 up to 3.0 m/s, falling linearly to 0.2 at 3.44 m/s and above; hips, smoothness and every safety term unchanged | wheeled-legged research review (section 2.1): legs at the default pose below the rolling limit, free only above it |
| Stability guard | the professor's CG rule on the COM ground projection against the 4-wheel rectangle: quadratic penalty outside a 7 cm circle around the centre, linear penalty on its rate, very high penalty outside the rectangle | professor (2026-11-24), section 8: at 4–5 m/s the COM moves 8–13 cm off centre; in range it stays at 7 cm or less |
| Everything else | obstacle stage unchanged: reflex, anti-nosedive, self-clearance, symmetry, eval-stiff contacts, NaN guard | sections 7–10 |
| Gate | audit, plus the Terrain stress test with the clamp raised to the new trained maximum, plus a new in-range high-speed schedule | section 9 |

**CG guard weights, calibrated on measured magnitudes** (section 8, model_6000 at 4–5 m/s: offset 8–13 cm, rate p95 15–24 cm/s):
- quadratic: −1 × (excess / 7 cm)², about 0.7 per step at a 13 cm offset, the same order as the leg-pose penalty;
- rate: −1 per m/s of offset rate, about 0.2 per step at the measured p95;
- outside the rectangle: −10 per 5 cm of violation. This was never seen in any audit, so it dominates when it does happen.

#### 11.1 Stroke physics on a driven wheel (2026-11-24 20:10)

With no-slip contact, a stance wheel's hub moves over the ground at the wheel surface speed, at most 3.44 m/s at 40 rad/s. So body speed = 3.44 m/s + the rearward hub sweep speed relative to the body.

| body speed | stance sweep needed | thigh speed (hub 0.354 m/s per rad/s) | thigh torque left |
|---|---|---|---|
| 4 m/s | 0.56 m/s | 1.6 rad/s (8 % of no-load) | 37 Nm |
| **5 m/s** | 1.56 m/s | 4.4 rad/s (23 %) | 31 Nm |
| 6 m/s | 2.56 m/s | 7.2 rad/s (38 %) | 25 Nm |

- **Motor limits are not the obstacle to 5 m/s.** The stroke must come from the **thighs**: the calf maxes out at about 9.5 × 0.156 ≈ 1.5 m/s of sweep.
- The **front thighs** have little rearward room (4.2 cm to the trunk at stance; the self-clearance margin polices it), so **rear-leg strokes** should dominate. This is a physical argument for the user's earlier rear-drive idea.
- At 5 m/s, a 0.25 m stroke gives about 0.16 s of stance and about 0.12 s of recovery in the air: duty about 0.57, stride about 3.6 Hz.
- The hard part is producing this gait stably (air phases, obstacles, pitch).

#### 11.2 Speed-stage refinements from the high-speed and skating research (2026-11-24 20:30)

**Findings:**
- **No published driven-wheel robot strokes beyond its rolling limit.** Every reported wheeled-legged top speed is below its own wheel limit (ETH 5.0 against 6.3 m/s, Go2-W, B2-W). Leg strokes on wheels exist only for passive wheels or skates at 2 m/s or less (Bjelonic IROS 2018, 0.34 m/s; inline-skating humanoid 2606.31807, 2 m/s; SKATER 2601.04948; quadruped skating 2603.18408).
- **Corrected stroke physics** (skating report, from our MJCF). At 3.44 m/s the wheel has zero net torque, so a stroke must *slow the wheel* into its torque region: hub ground speed 2.4–3.0 m/s (28–35 rad/s), thigh sweep 2.0–2.6 m/s (6–7 rad/s, 31–38 % of no-load), 30–48 N of wheel force. Any wheel left rolling at 5 m/s drags at about 25 N, so at speed every grounded wheel must stroke or be lifted. Same-side wheels limit excursion to about 0.28 m (±0.4 rad thigh); the self-clearance margin polices it.
- **Stable high-speed legged RL:**
  - Margolis 2205.02824: 3.9 m/s, grid curriculum that keeps unlocked cells, so low-speed skill is rehearsed.
  - Hound 2312.17507: 6.5 m/s, 9 out of 9 100 m runs without a fall. Diagonal-pair gait term +1.2 (hardware 6.0 → 6.5 m/s); tracking weights raised gradually or the robot gives up on high commands.
  - Spot 2504.17857: 5.2 m/s, tracking × max(1, 1 + 0.5(|v| − 1)).

**Added to the Deploy-Speed task**, all gated to vx_cmd > 3.44 m/s so the stable regime is untouched:
1. Forward tracking × max(1, 1 + 0.5(|vx_cmd| − 3.44)) (Spot / Hound).
2. Hound's diagonal-pair gait term, +1.2.
3. **Stroke headroom**, +0.7 (about 1/3 of tracking). For each grounded wheel, exp(−(e − e*)² / 0.5²), with e = v_body − ω·r (the sweep the leg supplies) and e* = vx_cmd − 3.0 m/s. This is the driven-wheel analogue of the inline-skating rolling reward, without which that robot shuffled instead of skating.
4. Speed curriculum step 0.25 m/s above 3.44 m/s (both reports), against 0.5 below it.

**Kept, not used:**
- AMP (no reference motions without a phase input, and synthesising stroke data would take days).
- KL or behaviour-cloning regularisation to the previous policy (2402.02868): held in reserve, used only if the gates show low-speed skills being forgotten.
- Clock-based gaits: no phase input is allowed.

Checks: 28 unit tests, GPU training smoke run (all terms live).

#### 11.3 Speed-stage gate 2000: result and curriculum fix (22:15)

**Result.** No falls anywhere: the audit, the four old in-range stress schedules, and the new 4–5 m/s `in_fast` run (4/4 falls at the start). Audit 279/307, up from 272. The COM offset at a 5 m/s command fell from 29.6 to 4.5 cm (CG guard). At a 4 m/s command it reaches 3.83 m/s, above the wheel limit, so leg propulsion is starting.

**Bug, with evidence.** The forward cap reached 5.5 m/s by iteration 1000 while the per-second forward tracking stayed at 1.1–1.2 of its weight 2.0, i.e. 55–60 %, below the 0.8 bar. The speed-scaled tracking term (section 11.2) multiplies the reward by up to ×2 at 5.5 m/s, and `command_levels_tracking` compares those inflated episode sums with 0.8 × weight. So the curriculum widened before speed was learned. Symptom: at a 5 m/s command the robot does 2.78 m/s, slower than at 4 m/s. This is the "give up on high commands" failure Hound warns about.

**Fix.** The speed-scaled term also accumulates its *unscaled* kernel per env and episode, and the curriculum reads that, so promotion follows real tracking. The reward stays scaled.

**Relaunch** from speed model_2000 (the best gate: 0 falls). Weights are kept; the curriculum restarts and re-climbs to 3.44 m/s quickly, then advances in 0.25 m/s steps only when real tracking is above 80 %.

#### 11.4 v2 interrupted at iteration 1588; second curriculum flaw fixed (23:30)

- **Interruption.** At 22:59:44 the desktop/X session ended ("X connection to :1 broken"), and the session teardown killed the trainer *and* its watchdog. User linger is off, so processes do not outlive the session. The last checkpoint is model_1500; no gate was reached after the relaunch.
- **Flaw, with evidence.** Even with unscaled tracking, the forward cap rose 3.0 → 5.25 m/s by iteration 1500, while v1 model_2000 tracked 5 m/s at only 2.78 m/s. The legged_gym rule promotes on *fleet-average* tracking, and most envs get easy sub-3.44 commands, so the average passes even when the top speeds are not tracked.
- **Fix.** Above the wheel limit, forward promotion uses the **top-band relative error**: the error of envs commanded at 0.75 × cap or more, from the organisers' `XTerraVelocityCommand` band metrics. Promote if it is below 20 % with at least 500 band samples. The 20 % is the Lee et al. 2405.01792 success criterion; Margolis 2205.02824 likewise promotes per command cell. Below 3.44 m/s the average rule is unchanged. The band error is logged as `Curriculum/command_levels/band_x_rel_err`.
- **Continue.** Warm start from v2 model_1500 (`deploy_speed_v3`, 8500 iterations). The curriculum restarts, climbs to 3.44 on the average rule, then opens only as the top band is tracked.

#### 11.5 v3 restarted from the best stable checkpoint (23:45)

- The v3 start gate (= v2 model_1500) showed **8 in-range Terrain falls**: fwd+steer 3/4, mixed 2/4, in_fast 3/4. v1 model_2000 had 0. The flawed curriculum (section 11.4) had pushed v2 into untracked 5–5.25 m/s commands and cost stability. By rule C, the stage restarts from the best stable checkpoint, **v1 model_2000**, as `deploy_speed_v4` with both curriculum fixes (unscaled tracking, top-band promotion).
- **Process isolation.** The 22:59 kill happened because training ran inside the Claude desktop app's cgroup scope (`app-com.anthropic.Claude-*.scope`), which systemd tears down when the app exits. Trainer, watchdog and TensorBoard now run as their own transient user units (`systemd-run --user`, `xt-*.service`), and user lingering is enabled (user approval), so they survive the app and the session ending.

#### 11.6 Stall at obstacles under high commands: command ramp (2026-11-25 00:00)

**Evidence.** The user saw it in Terrain.py, and the new stall timer in `terrain_stress.py` confirms it on v1 model_2000 (4 seeds). Stall means commanded above 0.5 m/s while moving below 0.3 m/s.
- Under 4–5 m/s commands the robot is stuck **6.2 s per 40 s run on average (max 17.8 s), 4.5 s of it right after an obstacle contact**.
- At commands up to 3.4 m/s: ≤ 1.1 s (≈ 0 at obstacles).
- It restarts when the command drops (the schedule switches to 3 m/s), so restarting from a standstill straight into a high command is the weak spot.

**Source.** KAIST Hound (2312.17507, 6.5 m/s): 75 % of episodes start from rest and the command ramps up over the first second; "without the ramp the robot learns to stand still".

**Fix.** `DeployRampVelocityCommand` (`mdp/commands.py`), used only by the speed stage:
- After every resample, vx and vy ramp linearly to the new value over 1 s. The ramp starts from 0 at an episode start and from the previous command otherwise.
- 20 % of envs per resample keep instantaneous steps, so sudden joystick changes stay trained (research review, section 2.3).
- Yaw, heading control, standing envs, the at-cap and probe lanes, rewards and the curriculum are unchanged. The lanes set the ramp target, and the band metrics see the ramped command.

**Verified:**
- unit test: reaches the target in exactly 1 s, no overshoot;
- GPU env check, 256 envs: ramping envs change at most 0.12 m/s per tick with no jumps, step envs still jump, standing envs stay at 0;
- play mode unchanged.

The gate now logs stall time per stress schedule.

**Restart.** `deploy_speed_v5` from v1 model_2000, the best stable checkpoint. It combines both curriculum fixes with the ramp.

#### 11.7 v5 gate 2000: the crawl, the fast-turn flip and the third curriculum flaw (2026-11-25 01:45)

**Evidence.** The user's Terrain.py session on v5 model_2000 showed long crawls at about 1 m/s under 4.5–5 m/s commands, and a flip at 5.5 m/s during a hard right turn. Both were reproduced headless (`terrain_stress.py`, new schedules `in_fast_long`, `in_fast_hardturn`, `in_fast_yaw`, `in_fast_wz`, 6–8 seeds; outputs in `analysis/audit/deploy_speed_v5/diag_terrain_0125/`).

1. **The gate missed the crawl.** The stall timer only counts motion below 0.3 m/s, so a 0.7 m/s crawl under a 5 m/s command counted as moving. New crawl metric: forward command above 1 m/s, held for at least 2 s, with forward body speed below half of it.
   - Crawl seconds, v5 2000 against v1 2000: in_fast 19.1 vs 17.5 per 40 s; in_fast_long 42.1 vs 29.3 per 75 s; in_fast_hardturn 15.9 vs 11.0. The ramp did not fix it.
2. **The crawl is a deliberate policy state, not a blockage.** Comparing samples with a command of at least 3.9 m/s, crawling against tracking:

   | | crawling | tracking |
   |---|---|---|
   | body speed | 0.70 m/s | 4.16 m/s |
   | wheel speed | 8 rad/s (≈ 0.7 m/s at the rim, so no slip) | 38 rad/s |
   | thigh speed | 0.7 rad/s (legs nearly still) | 2.5 rad/s |
   | height | 0.420 m (tall stance) | 0.391 m |
   | touching an obstacle within the last 0.1 s | 62 % of samples | 12–16 % |

   Terrain.py at gamma 1 places obstacle bands every 0.9 m, so once it crawls it keeps touching obstacles and keeps crawling. Training shows the same: `band_x_rel_err` is 0.89–0.97. Robots commanded above 3.44 m/s move at about 10 % of the command.
3. **Why the policy crawls: the reward has no slope back to speed.**
   - Forward tracking is `exp(-err^2 / 0.25)`: 0.018 at 1 m/s error, about 0 beyond. `stroke_headroom` (sigma 0.5) and `diagonal_pair_gait` are also about 0 in the crawl.
   - The obstacle, CG and smoothness penalties are all lower at low speed.
   - So once a disturbance (turn, shove, impact) drops the speed by more than about 1 m/s, nothing pays to re-accelerate: a local optimum.
4. **The flip: the commanded turn exceeds the robot's physical turn limit.**
   - Wheel half-track t = 0.198 m. CoM height h = 0.354 m (22.9 kg, default pose, computed in MuJoCo).
   - Static rollover at a lateral acceleration of g·t/h = **5.47 m/s^2** (static stability factor, NHTSA). With Terrain.py's 10 kg payload at +14 cm, about 4.9 m/s^2.
   - Friction circle: a_lat ≤ μg, which is 2.9 m/s^2 at the training floor μ = 0.3.
   - The user's flip: 5.5 m/s × 1.01 rad/s = 5.6 m/s^2, past both limits; no policy can follow that command.
   - Training samples vx up to 5.5 and wz up to ±1.5 independently, so it asks for such turns too (up to 8.25 m/s^2).
   - Reproduced at gamma 1: 1/8 falls in `in_fast_yaw` (hit an obstacle 0.09 s before, at 4.5 m/s), 0/8 with the governor below. Small sample: the crawl keeps the robot below the 4 m/s trigger most of the time.
5. **Third curriculum flaw.** The top-band check reads only `env_ids`, the handful of envs resetting on the check step. Every promotion (3.75 → 5.5) came from a check reading 0.005–0.18, while the fleet value is about 0.9.

**Fixes (only the speed stage; physics, MJCF and the obs/action contract unchanged):**
- **A. Capped linear forward progress.** Extreme Parkour (Cheng et al., arXiv 2309.14341, Eq. 2) tracks speed with `min(<v, d>, v_cmd)`, linear up to the command and capped, so moving faster always pays until the command is met.
  - Body-frame form, normalised to [0, 1]: `clamp(v_x, 0, vx_cmd) / vx_cmd`, paid when `vx_cmd > 1 m/s`. Weight 2.0, the forward exp term's weight.
  - Crawling at 0.7 of 5 m/s then earns 0.28 against 2.0 for tracking. The exp term keeps precision near the target.
- **B. Lateral-acceleration command envelope** (friction circle plus static stability), `|wz| ≤ a_lat_max / |vx|`, with a_lat_max = 2.94 m/s^2 = 0.3·g. That is the training friction floor, and about 0.6 of the worst-payload rollover limit.
  - It binds only above |vx| = 1.96 m/s, so turning in place and low-speed yaw are unchanged. At 3.44 / 4.5 / 5.5 m/s the yaw limit is 0.85 / 0.65 / 0.53 rad/s.
  - Applied to the training command after the ramp (every env, heading envs included).
  - Applied in the exported policy's command clamp, so an infeasible command from the deploy stack is reduced to the feasible turn instead of being attempted.
- **C. Curriculum: pool the top-band statistics** of every env reset since the last check, not just the envs resetting on the check step. Promotion needs the pooled relative error below 0.2 (Lee et al. criterion, unchanged).
- **D. Gate:** the stress test reports crawl seconds. The speed-stage gate adds `in_fast_long` and `in_fast_yaw`. Rule A now also needs crawl in in_fast / in_fast_long not to grow.

**Restart.** From v5 model_2000, the best checkpoint: 0 in-range falls and 4.54 m/s at a 5 m/s command on flat ground. The curriculum restarts with fix C.

**Verified before the restart:**
- 41/41 unit tests pass, 4 of them new. The progress values are linear and capped. The envelope clips only fast frames. The exported policy applies the envelope per history frame and leaves slow frames untouched. With pooling, a single lucky check (5 % error) no longer promotes against a 90 %-error window; the legacy rule would have promoted.
- GPU env, 256 envs: the largest |vx·wz| over 250 ticks is 2.943 m/s^2, exactly at the envelope. The progress reward is live and the observations are finite.

**Launched 01:30** as `deploy_speed_v6`, 6000 iterations, ≈ 2.75 h.
- Units: `xt-speed-v6` and `xt-watchdog-v6` (`outputs/diag/run_watchdog_v6.sh`: export with `--lat-acc 2.943`, stress adds `in_fast_long` and `in_fast_yaw`).
- v5 stopped at iteration ~2880. The gate-0 row of v6 is v5 model_2000 with the export envelope, so it isolates what the envelope alone does.

#### 11.8 Flip hunt inside the trained range, and the user's priorities (2026-11-25 02:00)

**User direction.**
- The 5.5 m/s hard-turn flip was a deliberate extreme; such commands will not be sent on hardware.
- Flip fixes must be minimal. Never lower the stance or height for stability: an earlier attempt did and the trunk touched the ground. Do not touch the robustness, speed or stability already achieved.
- **The priority is the stall/crawl**: around obstacles the robot must keep the commanded speed.

**Flip hunt.** New `in_random` schedule in `terrain_stress.py`: 60 s of random joystick-like commands inside the trained range at gamma 1. Every 1.5–5 s it picks forward, forward+yaw, lateral, turn-in-place, heading steps, stop or mixed; vx up to 5.5.
- v5 model_2000 with the export envelope: **0/36 falls**, max tilt 32.5°.
- The same without the envelope: **0/36 falls**, max tilt 18.7°.
- So inside the commands we will actually send, there is no flip to fix, and nothing posture-related changes. The export envelope is optional; the training-command envelope stays, because it only removes physically impossible samples.

**Crawl by commanded speed** (24 traced random runs, v5 model_2000; fraction of time below half the command, 2 s after a change):

| command | crawl |
|---|---|
| 1–2 m/s | 0.1 % |
| 2–3 m/s | 8.2 % |
| 3–3.44 m/s | 22.5 % |
| 3.44–4.5 m/s | 50.5 % |
| 4.5–5.5 m/s | 80.7 % |

The crawl grows with commanded speed and is already present at 3 m/s.

**v6 watch.** At iteration ~850, self-collision terminations run at about twice v5's rate at the same stage (1.1–1.6 against 0.4–0.8 per log window), and episodes are shorter (≈ 850 vs 950 steps). This is judged at gate 2000 (audit self-contact checks plus stress self-collision). If it persists there, rule C applies.

#### 11.9 Falls on obstacle sequences; the user's "slow down, then catch up" idea (2026-11-25 03:35)

**Fixed-speed straight runs.** 60 s at gamma 1, 8 seeds per speed (`in_speed_<v>` in `terrain_stress.py`; outputs in `analysis/audit/deploy_speed_v6/slowdown/`). Falls per 8 runs, with mean actual speed:

| command (m/s) | 2 | 3 | 3.44 | 4 | 4.5 | 5 | 5.5 |
|---|---|---|---|---|---|---|---|
| gate 0 (v5 2000, crawls) | 0 @1.80 | 1 @2.67 | 1 @3.04 | 2 @2.54 | 1 @1.24 | 0 @0.67 | |
| v6 2000 (no crawl) | 0 @1.77 | 1 @2.62 | 3 @2.95 | 1 @3.44 | 2 @3.80 | 1 @3.93 | 4 @3.41 |

- Long obstacle runs were already a weakness at 3–4 m/s before the stall fix: gate 0 had 4/24 falls at 3–4 m/s, v6 has 5/24.
- Falls follow bursts of contacts: 5–13 obstacle contacts in the 2 s before most falls.

**Test of the idea: command-level emulation on the same seeds, at 3.44 / 4 / 4.5 / 5 m/s (32 runs per row).**

| trigger | falls | mean actual speed (m/s) | triggers per min |
|---|---|---|---|
| none (v6 2000) | 7 | 2.95–3.93 | – |
| any obstacle contact (oracle), cap 2.0 m/s for 1 s, ramp back 1.5 m/s^2 | 1 | 1.83 (always slow: Terrain.py obstacles every ~0.9 m) | 14 |
| IMU pitch/roll rate > 2.0 rad/s, cap 3.0 for 1 s | 5 | 2.90–3.42 | 12 |
| IMU pitch/roll rate > 1.5 rad/s, cap 3.0 for 1 s | 1 | 2.84–3.07 | 26 |

- **IMU separability:** in normal fast driving the rate exceeds 1.5 rad/s only 5.6 % of the time, and 2.0 rad/s only 2.2 %. Every fall was preceded by a 1.5 rad/s jolt 0.36–1.42 s earlier.
- **Caveats:**
  - n = 8 per speed. 7/32 against 1/32 is p ≈ 0.05.
  - The 1.5 rad/s variant holds about 3 m/s most of the time, so it may be no better than simply commanding about 3 m/s.
  - A 20-seed confirmation is running: baseline vs the IMU slow-down at 4 and 5 m/s, against a fixed 3 m/s command.

**20-seed confirmation (03:36).** Seeds 0–7 reproduce the 8-seed runs exactly.

| condition | falls | mean actual speed (m/s) |
|---|---|---|
| baseline, 4 m/s command | 3/20 | 3.44 |
| baseline, 5 m/s command | **10/20** | 3.89 |
| IMU slow-down (pitch/roll rate > 1.5 rad/s → cap 3.0 m/s for 1 s, release 1.5 m/s^2), 4 m/s command | 2/20 | 2.99 |
| IMU slow-down, 5 m/s command | **0/20** | 3.08 |
| plain 3 m/s command | 2/20 | 2.62 |

- At 5 m/s, 10/20 against 0/20 (Fisher p < 0.001).
- Against the plain 3 m/s command, the slow-down is as safe or safer at 14–18 % more speed.
- **The user's idea is validated as a command-level governor on v6 model_2000.** It is not applied; that waits for the user's decision.

#### 11.10 v6 gate 4000: high-friction yaw regression; v6 stopped (2026-11-25 03:40)

- Audit 274 → 254. Lost: the turn-in-place at 1 rad/s checks on mu 1.0 and 1.6, the organisers' explicit high-friction yaw test. Torque over 75 % for 70–74 % of the time, tilt RMS 0.18, vx drift 0.33–0.38 m/s, self-clearance 1.0–1.2 cm, height changes.
- Gained: top speed 4.48 m/s, fwd 5 m/s 4.75. Crawl stays about 0.
- Rule C: stopped; best = v6 model_2000. The cause is to be found with evidence before any relaunch.

#### 11.11 v7 plan: IMU slow-down in the export, 6 m/s cap, turn-in-place lane (2026-11-25 05:50)

The user approved (2026-11-25 ~05:20): apply the slow-down, push the cap to 6 m/s without losing stability/robustness, and keep the 2000-iteration gate procedure running overnight.

**1. IMU slow-down governor, deploy side** (`scripts/export_deploy.py --slowdown 3.0,1.0,1.5,1.5`, class `GovernedPolicy`).
- Evidence: 11.9 emulation on v6 2000, 20 seeds. At 5 m/s, falls went 10/20 → 0/20 (Fisher p < 0.001), mean speed 3.89 → 3.08 m/s. A plain 3 m/s command gave 2/20 at 2.62 m/s.
- What it does: when the newest |roll rate| or |pitch rate| in the policy's own observation exceeds 1.5 rad/s, cap vx at 3.0 m/s. Hold for 1 s after the last trigger, then release at 1.5 m/s². The cap of each step is remembered, so every history frame carries the command applied at that time. Reverse, vy and wz are untouched.
- Contract: 360-d in, 16-d out is unchanged. `final_nogov.pt` is saved alongside as the fallback. `deploy.yaml` records `slowdown_governor`.
- Equivalence: same seeds as the emulation give identical trigger, hold and cap. Trajectories only drift apart 5–7 s in (float32 vs float64 rounding during the release ramp, 0.01 m/s).
- Tests: `TestSpeed3AndGovernor`, 44/44 pass.
- It addresses the CG sway at obstacles: the robot reaches the second and third obstacle of a sequence at ≤ 3 m/s.

**2. Gate 4000 regression evidence (v6).**

| μ 1.6 turn-in-place | v6 2000 | v6 4000 |
|---|---|---|
| hips near 0 | 0.34 | 0.84 rad |
| torque > 75 % fraction | 0 | 0.73 |
| height error | 2.8 cm | 7.5 cm |
| self-clearance | 3.2 cm | 1.0 cm |

- The command envelope was constant from iteration 1000 (x cap 5.5, wz 1.5, per TensorBoard), so this was not a curriculum change. It is forgetting of a rarely sampled skill.
- Turn-in-place with |wz| > 0.5 at μ > 1 is about 2 % of samples (|vx| < 0.25 is about 7 % of the uniform x range).

**3. Task `Deploy-Speed3`** (= Speed2 plus two changes).
- (a) Forward cap 6.0 m/s, through the same pooled top-band curriculum (a 0.25 m/s step opens only when pooled relative error < 0.2).
- (b) Turn-in-place rehearsal lane: 10 % of free envs per resample get vx = vy = 0 and |wz| ~ U[0.5, yaw cap]. This is rehearsal of the forgotten skill, the same idea as legged_gym's standing envs.
- No reward, physics, posture or observation change.

**4. Launch.**
- Warm start from v6 model_2000, 8000 iterations (≈ 3.7 h).
- Persistent user unit `xt-watchdog-v7` (`outputs/diag/run_watchdog_v7.sh`):
  - starts or resumes the trainer by run name, so it also recovers after a reboot;
  - at every 2000-multiple: audit, governed export, and stress (`in_` + `in_fast_long`, `in_fast_yaw`, `in_random`);
  - load capped at 6 + 8 workers, run in sequence. The 05:00 freeze came from about 50 simulation processes at once; that is now forbidden.
- Gate rules as before, plus a turn-in-place watch on μ 1.0/1.6: hips, torque and self-clearance must not fall below v6 2000.

##### 11.11a Exported-governor validation (v6 2000, 20 seeds, low load)

| 60 s fixed command | no governor | governor (export) | governor (emulation, 11.9) |
|---|---|---|---|
| 5 m/s: falls | 10/20 | 5/20 | 0/20 |
| 5 m/s: mean speed | 3.85 | 3.06 | 3.08 |
| 4 m/s: falls | 3/20 | 3/20 | 2/20 |
| 4 m/s: mean speed | 3.36 | 2.96 | 2.93 |

- The export and the emulation are the same logic (11.11 equivalence check). The 0/20 vs 5/20 difference is sampling luck, not a defect.
- Pooled over both: at 5 m/s, governed 5/40 vs 10/20 (Fisher p ≈ 0.003). At 4 m/s there is no benefit (5/40 vs 3/20).
- Claim, corrected: the governor cuts falls at 5 m/s commands by about 3×. It does not remove them, and it does not help at 4 m/s.
- Self-contact (robot-robot pairs only, see below), runs that did not fall: 6/27 runs (366 ticks) without the governor vs 1/32 runs (3 ticks) with it. A fixed 3 m/s command: 0/18. The governor also cuts obstacle-strike self-contact.
- In-range flip hunt with the governor: 2/24 (v6 2000 without it: 1/24). Within noise.
- **Metric bug fixed** in `outputs/diag/terrain_stress.py`: `self_collision_ticks` counted wheel contacts with the moving (mocap, body ≠ 0) obstacles as self-collision. Every run showed 300–800 "self-collision" ticks.
  - It now counts robot-robot pairs only, the same filter that `self_collision_pairs` already used.
  - Earlier gate "self-col n/4" columns are inflated. Use `self_collision_pairs` for them.

##### 11.11b Turn-in-place onset in v6 (turn-only audits on 2000/2500/3000/3500/4000; `analysis/audit/yaw_onset/`)

| μ 1.6, wz +1 | 2000 | 2500 | 3000 | 3500 | 4000 |
|---|---|---|---|---|---|
| hips (rad) | 0.34 | 0.84 | 0.55 | 0.47 | 0.84 |
| torque > 75 % fraction | 0 | 0.53 | 0.21 | 0.01 | 0.74 |
| wz error | 0.40 | 0.53 | 0.16 | 0.19 | 0.27 |
| self-clearance | 3.2 cm | 0.9 cm | 1.5 cm | 1.5 cm | 1.1 cm |

wz −1 at μ 1.6: 2500 is fine, 3000 is bad, 3500 is fine, 4000 is bad.

- **Not gradual forgetting.** The high-friction turn switches between two modes from checkpoint to checkpoint:
  - (i) wheel skid-steer, hips ≈ 0.34, slow (wz error 0.4, the v6 2000 behaviour);
  - (ii) leg-assisted turn, hips 0.5–0.84, high torque, clearance < 2 cm, usually faster (error 0.16–0.27).
- At μ 1.6 the wheels' scrub resistance limits a skid-steer turn, so the yaw-tracking reward pulls toward mode (ii). Better wz tracking generally comes with more hip use (2500 is the exception).
- **Consequence:** the 10 % turn-in-place lane (11.11, 3b) adds more high-friction yaw-tracking reward. By this evidence it would push toward mode (ii), not protect mode (i).
- The lane hypothesis ("rarely sampled → forgotten") is not supported. Decision depends on v7 500/1000 (same audit).

##### 11.11c Body sway in the first 1 s after an obstacle contact (v6 2000, 20 seeds, runs that did not fall)

| Command | no governor | governor |
|---|---|---|
| 5 m/s: pitch / roll RMS | 4.2° / 4.6° | 3.5° / 4.0° |
| 5 m/s: gyro p95 | 1.86 rad/s | 1.44 rad/s |
| 5 m/s: height std | 3.7 cm | 3.3 cm |
| 4 m/s: pitch / roll RMS | 3.7° / 4.7° | 3.4° / 4.1° |
| 4 m/s: gyro p95 | 1.58 rad/s | 1.43 rad/s |

- The governor reduces the sway by 10–22 %. Most of it remains: the sway is mostly roll from single-wheel strikes, which a speed cap does not remove.
- Training-side alternatives for later, not applied: train on Terrain.py-density obstacle bands at speed, or an orientation-rate penalty gated to obstacle contact.

##### 11.11d v7 gate 2000 and checkpoint swings (06:40)

Table: `analysis/audit/deploy_speed_v7/summary.md`, from `summary.py`. Stress here is the governed export, 4 seeds × 8 schedules, robot-robot self-contact only.

| ckpt | audit | stress falls | non-fall self-contact runs | top speed | stand drift | μ 1.6 hips | μ 1.6 wz err |
|---|---|---|---|---|---|---|---|
| v6 2000 | 274 | 2/32 | 1 | 3.90 | 0.0006 | 0.36 | 0.40 |
| v7 1500 | 270 | 2/32 | 0 | 4.02 | 0.066 | 0.30 | 0.28 |
| v7 2000 | 266 | 1/32 | 0 | 3.26 | 0.001 | 0.49 | 0.23 |

- **Verdict at gate 2000: B** (no gate better than the best yet). The stress results are equivalent. The audit is lower and the items it loses change from checkpoint to checkpoint: forward hips, stand drift, idle-axis drift, 4–5 m/s height.
- Same swing pattern as v6 (11.11b). Each checkpoint fixes some items and breaks others.
- **Candidate mechanism, not yet tested:** exploration noise on the legs is large. Leg action std is 0.95–1.45, about 0.24–0.36 rad at the 0.25 position scale. rl_cfg's own note says leg dims once sat at 0.42–0.85. It has not decreased in v6 or v7.
- With entropy_coef 0.01 and adaptive learning rate ~2e-4 (desired_kl 0.01), the deterministic mean is weakly constrained around posture details. Candidate fixes for a later decision:
  - (a) lower entropy_coef for fine-tuning;
  - (b) desired_kl 0.005 (smaller steps);
  - (c) select checkpoints at 500-iteration granularity (now running: `xt-watch500-v7`).
- Before any change, the swings will be compared against the std and KL per checkpoint.

##### 11.11e 12-seed confirmation and the speed curriculum ratchet (07:35)

12 seeds each on in_fast, in_fast_long, in_fast_yaw and in_random, governed exports (`analysis/audit/deploy_speed_v7/confirm/`):

| ckpt | falls / 48 | non-fall real self-contact runs | audit |
|---|---|---|---|
| v6 2000 | 9 | 2 | 274 |
| v7 3000 | 7 | 3 | 276 |
| v7 3500 | **15** | 2 | 279 |
| v7 4000 | 6 | 1 | 272 |

- v7 3000 and 4000 are not significantly different from v6 2000 (Fisher p > 0.4).
- v7 3500 is worse, despite having the best audit score. The audit alone cannot pick a checkpoint; stress at ≥ 12 seeds is needed.
- **No v7 checkpoint is a proven improvement yet. v6 2000 stays the reference best.** v7 turns better at high friction, but its top speed is lower: 3.4–3.6 vs 3.9 m/s.

**Speed curriculum ratchet (measured).**
- `lin_vel_x_max` reached 6.0 by iteration 2000. The pooled top-band relative error was then 0.27–0.29, above the 0.2 promotion bar.
- Mechanism:
  - each check pools about one episode length of resets, so its error is noisy around 0.2–0.29;
  - any check that lands below 0.2 promotes by 0.25 m/s;
  - there is no demotion.

  So noise ratchets the cap up to the maximum.
- Result: 20 % at-cap envs are commanded 5.4–6.0 m/s, while the policy reaches about 3.6–4.3 m/s. The same happened in v6 (5.5 by iteration 1000).
- Candidate fixes for the user's decision (not applied overnight):
  - demotion with hysteresis (promote below 0.2, demote above 0.3);
  - or a longer pooling window so a single noisy check cannot promote.
- With either, the cap would sit where the policy can actually track. That may also reduce the posture swings, since the policy would stop chasing unreachable commands.

##### 11.11f 36-seed decider: v6 2000 vs v7 5000 (08:45)

Governed exports, 36 seeds × in_fast, in_fast_long, in_fast_yaw, in_random (144 runs each):

| | v6 2000 | v7 5000 |
|---|---|---|
| falls | 15/144 (10.4 %) | 18/144 (12.5 %) |
| non-fall real self-contact | 6 | 4 |
| mean speed, in_fast_long | 3.35 | 3.27 |
| audit | 274 | 281 |
| top speed | 3.90 | 3.42 |
| μ 1.6 turn: hips | 0.36 | 0.35 |
| μ 1.6 turn: wz error | 0.40 | 0.28 |

- Fisher p = 0.71. **The robustness is equal.** The 12-seed advantage (4 vs 9 / 48) was sampling noise; 12 seeds is not enough to separate checkpoints whose fall rates are around 10 %.
- v7 5000 passes 7 more audit checks: zero-command and idle-axis drift, 5 m/s tracking, high-friction turn tracking. It is 0.5 m/s slower at top speed.
- Neither checkpoint dominates the other.
- Rule for picking: robustness first (equal), then the organisers' deployability gate (v7 5000), then speed (v6 2000).

##### 11.11g v7 finished (09:12): final table and conclusions

- The full per-checkpoint table is in `analysis/audit/deploy_speed_v7/summary.md`.
- Late checkpoints:

  | ckpt | audit | falls / 32 | top speed |
  |---|---|---|---|
  | 6500 | 250 | 3 | 3.64 |
  | 7000 | 260 | 2 | 3.89 |
  | 7500 | 268 | 2 | 3.71 |
  | 7999 | 273 | 4 | 4.03 |

- **The high-friction turn still flips into the leg-assisted mode in v7.** At 6500 and 7000 on μ 1.6:
  - hips 0.84 rad;
  - torque > 75 % for 66–88 % of the time;
  - self-clearance −0.1 / 0.6 cm (actual leg contact at 6500).

  So the turn-in-place lane does not prevent the flip. It is not a sampling problem. The cause is the yaw-tracking reward at high friction versus posture (11.11b).
- **Conclusions:**
  1. Best checkpoints: v6 2000 (faster) and v7 5000 (better deployability audit and turning). Robustness is equal (36 seeds). Backups: `outputs/exports/deploy_speed_v6_2000/` and `outputs/exports/deploy_speed_v7_5000/`. Both exports carry the IMU slow-down; `final_nogov.pt` is beside each.
  2. No speed gain from v7. The cap reached 6.0 by noise ratcheting (11.11e), while the policy stays at 3.4–4.0 m/s.
  3. Checkpoint quality swings within a few hundred iterations. Selection needs 500-iteration gates plus a ≥ 36-seed stress test.
  4. Proposed next steps, for the user to decide:
     - (a) curriculum demotion with hysteresis;
     - (b) the high-friction turn: bound the yaw-tracking target by what skid-steer can deliver at high μ, or add a posture-conditioned term;
     - (c) lower leg exploration noise or KL for fine-tuning.

#### 11.12 Speed ceiling and the curriculum fix (2026-11-25, after v7)

##### 11.12a Evidence: the "top speed" number was measuring the wrong thing

- The audit's `top_speed_0kg` ramps the command to **8 m/s** and runs the raw checkpoint, with no clamp. 8 m/s is outside every trained range, so the 3.4–4.0 m/s in the tables (11.11g) is out-of-distribution behaviour, not the deployed top speed.
- Speed-vs-command sweep, flat ground, no payload (`analysis/audit/speed_ceiling/sweep.json`; mean vx over 4–12 s / best 1 s average):

  | policy | cmd 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 8.0 |
  |---|---|---|---|---|---|---|
  | v6 2000 raw (cap 5.5) | 3.71 | 4.14 | 4.60 | 5.08 | 5.19 | 3.33 |
  | v6 2000 export (clamp 5.5) | 3.71 | 4.14 | 4.60 | 5.08 | 5.07 | **5.10** |
  | v7 5000 raw (cap 6.0) | 3.71 | 4.19 | 4.70 | 5.14 | **3.32** | 2.92 |
  | v7 5000 export (clamp 6.0) | 3.71 | 4.19 | 4.70 | 5.14 | **3.32** | **3.29** |
  | v7 7999 raw (cap 6.0) | 3.77 | 4.20 | 4.71 | 5.13 | 5.47 | 3.04 |

- Findings:
  1. **The deployed v6 2000 reaches 5.1 m/s** at full throttle, not 3.9.
  2. **v7 5000 gives up at its own cap.** Commanded exactly 6.0 (inside its trained range) it drops to 3.3 m/s. Its export clamps at 6.0, so full throttle makes it *slower* than v6 2000. v7 7999 tracks 6.0 → 5.47. The top of the range flips between checkpoints.
  3. **The physical ceiling is near 5.5 m/s.** Above 3.44 m/s (wheel limit 40 rad/s × 0.086 m) the extra speed comes from the legs. At 5.1–5.5 m/s a leg joint is above 75 % of its no-load speed 93–100 % of the time, and torque is above 75 % of its available limit 68–91 % of the time. 6 m/s is at or beyond what these actuators can deliver with any margin.
- Cause of finding 2: the curriculum has no demotion. The cap reached 6.0 while the pooled top-band error stayed at 0.25–0.33 (v7 5000's last window: 0.328). Commands at the cap were unreachable on training terrain, so the policy learned a low-effort "give up" mode there. The 20 % at-cap lane makes that region heavily trained, so the mode is real, not noise.

##### 11.12b Plan

1. **Curriculum demotion with hysteresis.** Above the wheel limit, judge each cap level on the mean pooled band error over at least `k = 3` check windows at that level (~125 iterations), not one window.
   - Promote one fine step (0.25) when the mean is below 0.20 (unchanged bar).
   - Demote one fine step when the mean is above 0.30.
   - Between 0.20 and 0.30, hold.
   - Floor 5.0 m/s (the team's top-speed floor), so demotion can never take away speed v6 already has.
   - After any level change the window list restarts.

   Sources: Margolis 2205.02824 (grid curriculum demotes failing cells); legged_gym promotes and demotes terrain levels symmetrically. The goal is that the cap tracks what the policy can actually do, so no unreachable "give up" region forms at the top.
2. **Export clamp = the checkpoint's own curriculum cap** (read from `xt_curriculum` in the checkpoint when `--vx-max` is not given), so the deployed clamp never exceeds what was trained.
3. **Measure the deployed top speed.** The gate audits the clamped export (`final_nogov.pt`: clamp, no governor, so the other 300 checks stay comparable). The gate also runs the speed sweep and flags any checkpoint where commanding more gives less speed.
4. **Immediate deploy fix, no training:** re-export v7 5000 with a 5.5 clamp, so full throttle gives 5.14 m/s instead of 3.3.

Expected result of a run with (1): a cap that settles where the band error stays below 0.30 (about 5.5–5.75), no give-up mode, and a deployed top speed of about 5.1–5.5 m/s. Expectation stated plainly: (1) will **not** reach 6 m/s. Per 11.12a(3), the actuators don't allow it with margin.

##### 11.12c Implemented and checked (2026-11-25 11:20)

- **Curriculum hysteresis.**
  - Added `band_level_decision` and the `x_band_demote_err`, `x_band_min_windows` and `x_band_floor` parameters of `command_levels_tracking`.
  - New task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed4` = Speed3 + (0.30, 3 windows, floor 5.0).
  - Unit tests:
    - one lucky window does not promote;
    - promotion on the 3-window mean;
    - demotion above 0.30, never below 5.0;
    - hold in 0.20–0.30;
    - a simulated v7 error trace does not sit at 6.0.

    50/50 tests pass.
  - A 330-iteration smoke run (256 envs) ran cleanly. The level windows are saved in the checkpoint's `xt_curriculum` state, so a resume keeps them.
- **Export clamp.** `export_deploy.py` now defaults `--vx-max` to the checkpoint's own curriculum cap and warns if a larger clamp is asked for.
- **v7 5000 re-exported with a 5.5 clamp** (`outputs/exports/deploy_speed_v7_5000_clamp55/export/`).
  - Sweep: 4.0 → 3.71, 5.0 → 4.70, 5.5 → 5.14, 6.0 → 5.15, 8.0 → **5.10 m/s** (was 3.29). No give-up.
  - 36-seed stress: identical to the 6.0-clamp export (18/144 falls), because the stress schedules command at most 5.5. Robustness is unchanged.
  - Also, the stress test never commanded the 6.0 corner, which is why it never saw the give-up mode.
- **v8 watchdog** (`outputs/diag/run_watchdog_v8.sh`, unit `xt-watchdog-v8`, written, not started). Every 500 iterations it runs:
  - export (clamp = checkpoint cap);
  - an audit of the clamped export;
  - the speed sweep, flagged when more command gives < 0.9× the speed;
  - a 4-seed stress test.

  Decision gates stay at 2000.

#### 11.13 Falls on obstacles at speed: evidence and plan (2026-11-25, proposed; nothing trained yet)

##### 11.13a How the robot falls (36-seed stress test, `analysis/audit/deploy_speed_v7/confirm/*_s36.json`)

| Mechanism | v7 5000 (18 falls) | v6 2000 (15 falls) | Signature |
|---|---|---|---|
| A. Front trip on an obstacle | 10 | 13 | Pitch reaches 70°. A front wheel (later the hip) is on an obstacle with its top at 5–10 cm, within 0.1 s before the fall. The command was 4.5–5 m/s, but speed had already dropped to 1–2 m/s. There were 1–9 impacts in the 2 s before. |
| B. Roll over an obstacle under a rear wheel | 2 | 0 | Roll reaches 70°; an RL/RR wheel was on an obstacle 0.01–0.09 s before. |
| C. Roll after a push, no obstacle nearby | 6 | 2 | Roll reaches 70°, 0.25–1.4 s after a 250 N push, at 1.4–3.6 m/s, often while turning. |

Physics of A: the obstacle tops (5–10 cm) are about the wheel radius (8.6 cm). A wheel can't roll up a step that high, so a wheel strike at speed acts like hitting a wall, and the body pitches forward over that wheel. The actor is blind (proprioception only), so it can react only after contact. At 5 m/s the rear wheels reach the same obstacle ~0.1 s (5 policy steps) after the front wheels.

##### 11.13b Why training doesn't teach this: three gaps between training and Terrain.py

1. **Exposure.**
   - Terrain.py streams obstacles ahead of the robot forever. At a 5 m/s command that is about 76 obstacle contacts per minute (70 s runs, 125–224 m driven).
   - Training uses static 8 × 8 m tiles: a 10 × 3 grid, 80 × 24 m, half of it boxes, with a 25 m flat border.
   - A 5 m/s episode covers ~100 m in 20 s, so after the first 1–2 s it is mostly on other tiles or on the flat border.
   - Training falls are rare (`fell_over` ≈ 0.04–0.09 per logging window).

   Estimate, not yet measured: most high-speed training time is spent off the obstacle tiles.
2. **Friction.**
   - Terrain.py (γ = 1) re-samples each wheel's friction every 2.5–4 s, in 0.15–1.25 with split μ across wheels.
   - Training samples 0.3–1.6 once per episode.

   Mechanism C (roll after a push at speed) is the case where one side slides.
3. **Obstacle height.** Box heights are scaled by terrain level. The mean level is ~6, so most boxes are ≤ 8 cm; Terrain.py has up to ~10 cm.

##### 11.13c Plan, one step at a time

0. **Measure the exposure** (no training, ~15 min). Instrument a play rollout of the training env and log obstacle contacts per minute, binned by commanded speed and by on-tile vs border. The rest of the plan depends on this number. If high-speed envs already see ~70 contacts per minute, gap 1 is wrong and I come back to you.
1. **An obstacle field that matches Terrain.py at speed** (the main change, targets A and B).
   - Grid large enough that a 5 m/s episode stays inside it.
   - Boxes on most tiles, heights up to 12 cm reaching the top rows.
   - Target exposure: ≥ 60 contacts per minute at ≥ 4 m/s.
   - The obstacles and rewards are unchanged; only how often the policy meets them at speed changes.

   Source: legged_gym and the wheeled ANYmal (2405.01792) learn obstacle negotiation purely from exposure under a terrain curriculum, with no obstacle reward. It failed here only because exposure collapses at speed.
2. **Per-wheel friction re-sampled every 2.5–4 s, 0.15–1.6** (interval event, targets C). This is plain domain randomization to cover the evaluation distribution.
3. **Training forward cap fixed at 5.5 m/s = the deployed clamp.** No speed curriculum, so the cap can't ratchet and confound the result.
4. **Warm start from the submitted v7 5000.** 4000 iterations (~1.75 h), gated every 500 iterations by the existing gate: audit, speed sweep, 4-seed stress. A 36-seed stress test confirms the best checkpoint.

Success criteria against v7 5000:
- long fast runs ≤ 4/36 falls (was 10/36);
- total ≤ 9/144 (was 18/144; Fisher test);
- audit ≥ 274 checks;
- deployed top speed ≥ 5.0 m/s;
- no posture change: stance height and hips stay where they are.

Expected result, stated plainly: fewer A and C falls at 4.5–5 m/s, but not zero. A blind policy can't avoid a wheel-radius-high obstacle; it can only learn to absorb the strike (front leg folds back under the impact, rear legs brace) instead of pitching over.

#### 11.14 The user's idea: legs as an active suspension to keep the CG steady (2026-11-25, analysis only)

**Idea (user).** Around obstacles the CG swings wildly, which also trips the slow-down. If the legs worked as a suspension, absorbing each impact without much change in speed or CG height, the body would stay steady and speed could be pushed higher.

##### 11.14a Measured (v7 5000 clamp 5.5, 8 traced long fast runs, 151 obstacle contacts; `analysis/audit/suspension/impact_response.py`)

| | No obstacle (1 s windows) | Within 1 s after a contact |
|---|---|---|
| Body height swing, speed ≤ 3.5 m/s | 2.1 cm | 5.3 cm |
| Body height swing, speed > 3.5 m/s | 2.1 cm | 4.7 cm |
| Peak roll/pitch rate, ≤ 3.5 m/s | 0.93 rad/s | 1.52 rad/s |
| Peak roll/pitch rate, > 3.5 m/s | 1.19 rad/s | 1.65 rad/s |
| Calf motion, ≤ 3.5 m/s | 0.09 rad | 0.41 rad |
| Calf motion, > 3.5 m/s | 0.55 rad | 0.64 rad |

- **The user's observation is right.** A contact raises the body's height swing about 2.5× and its attitude rate about 40–60 %.
  - 83 of 151 contacts push the attitude rate above 1.5 rad/s, so they trip the governor and cost speed.
  - The robot spends 56 % of the time within 0.5 s after a contact.
- **The legs already act as a partial suspension at rolling speed.** At ≤ 3.5 m/s the calves give 0.41 rad on impact, versus 0.09 rad on flat ground. But that doesn't keep the body steady.
- **Above 3.5 m/s the legs are the engine.** The calves move 0.55 rad even with no obstacle (the stroking gait), and at 5 m/s leg joints are above 75 % of their no-load speed 93–100 % of the time (11.12a). There is little spare leg motion left for suspension at top speed.

##### 11.14b Reasoning

- **Physically favourable.**
  - Per corner, the mass below the knee (calf + wheel) is 1.3 kg, against ~28 kg of body with the 10 kg payload: about 1:20. A typical car is about 1:10.
  - A compliant leg passes only a small share of a wheel strike to the body.
  - The legs are already springs: PD stiffness 40 N·m/rad with damping only 1 N·m·s/rad, a lightly damped spring. The missing part is the **damping and the setpoint motion**, which only the policy can supply. That is the active-suspension / "sky-hook" damper idea from vehicle dynamics (Karnopp et al., 1974): damp the body's motion against an inertial reference, not against the road.
- **What "stable CG" must mean.** Every fall is a rotation: pitch or roll reaches 70°. None is a height drop by itself. So the target is **body attitude (pitch/roll rate) together with height**, not height alone. The horizontal CG position is already rewarded (`cg_circle`, `cg_rate`).
- **Limits.**
  1. The tallest obstacles (8–10 cm) are about the wheel radius (8.6 cm). Such a strike is mostly *horizontal*, so a vertical-only suspension can't absorb it; the leg must yield backward and up (hip/knee).
  2. The policy is blind and runs at 50 Hz, so it reacts 1–2 ticks after contact: 0.1–0.2 m of travel at 5 m/s. The passive spring takes the first milliseconds.
  3. At ≥ 4.5 m/s, suspension motion competes with propulsion for the same joints.
- **Expected benefit.** Smaller attitude peaks at impacts mean:
  - fewer governor triggers, so speed is kept through obstacles;
  - less carried-over motion when the next contact arrives, so fewer type A and C falls (11.13a).

  This helps most up to ~4–4.5 m/s. By itself it cannot raise the actuator-limited top speed (~5.5 m/s).
- **How not to do it.** A hand-written suspension wrapper in the exported policy that edits leg targets after the actor would feed actions back into the actor's `last_action` input that it never saw in training. That is out of distribution, and unlike the governor it changes the action, not just the command. Rejected.

##### 11.14c How to implement it (learned)

1. **Prerequisite: exposure (11.13c step 1).** A reward can only shape the response to impacts the policy actually meets at speed.
2. **Ride-quality term, sky-hook style.**
   - Penalise squared body roll/pitch rate and vertical velocity relative to the ground under the robot.
   - Today `ang_vel_xy_l2` is −0.05, which is negligible, and `nose_down_rate` (−0.4) covers pitch-down only.
   - Proposed: a roll/pitch-rate penalty with its weight set so it is ~10–15 % of the tracking reward in impact windows (to be calibrated from the logs, not guessed).
   - Keep the base-height ±5 cm deadband: that 5 cm is the suspension travel.
   - Joint-pose penalties are already masked during stumble windows, so the legs are free to fold.
3. **No reward on leg motion itself.** It would invite flailing; the body-side objective is enough.
4. **Measure with the same tool.** Targets for impact windows:
   - median height swing ≤ 3.5 cm (from 5.0);
   - median peak attitude rate < 1.5 rad/s (from ~1.6), so the governor fires on far fewer than 83/151 contacts.

   Then the 36-seed falls, the audit, and the speed sweep.

**Order:** run 1 = exposure + friction (11.13c), measured with this tool. Run 2 = the ride term, warm-started from run 1's best, if impact peaks are still high. One change per run, so each effect can be attributed.

##### 11.14d Ride-term gating and calibration (measured before run B)

- **Ungated, the term mostly penalised exploration noise.**
  - Deterministic v7 5000 in the run-B env: −1.5 × mean excess = 3 % of the forward reward.
  - Training smoke run (stochastic leg actions): the term equalled the forward-tracking reward.
- **`stumble_reflex` windows are too rare to gate on.** They need 3 frames of horizontal > 2× vertical force and were open only 1.9 % of steps. At speed a strike lasts 1–2 frames. The reflex reward itself logged 0.0000.
- **Gate used instead: edge strike** (`dt.edge_strike`, new sensor `wheels_edge_contact`, `reduce=maxforce` with normals). A wheel's strongest terrain contact pushes > 30 N along a normal tilted > 45° from vertical. That marks a box edge, not traction, whose normal stays vertical.
  - Gate open fraction with v7 5000: flat tiles 2.7 %, rough heightfield 26.6 % (steep 10 cm bumps), box tiles 40.9 %. It discriminates.
  - The window is held 0.6 s, the measured settling time.
- **Weight**, calibrated at run-B launch on run A's selected checkpoint (`calibrate_ride.py`): weight = −0.12 × gate fraction × forward reward / gated excess, clipped to [−3, −0.2].
  - So inside impact windows the term costs ~12 % of the forward reward.
  - On v7 5000 this gives −3.0.
  - In a training smoke run at −3.0 the gated term was 19 % of the forward reward (stochastic actions), no longer dominant.

#### 11.15 Runs A and B (launched 2026-11-25 13:38, user-approved)

**Exposure check before launch** (`analysis/audit/suspension/exposure.py`, v7 5000 policy, 512 envs, 20 s; commands ≥ 4.5 m/s):

| | on obstacle tiles | other tiles | flat border |
|---|---|---|---|
| Speed3 env (v7's training) | 21.5 % | 29.7 % | 48.7 % |
| Run A env | **71.6 %** | 27.0 % | **1.3 %** |

**Run A** — `xTerra-Mjlab-Velocity-Dhav1w-Deploy-ObstacleFast`:
- 100 × 60 m grid, 4 of 6 columns boxes (same density and 2.5–12 cm heights), off-grid time-out reset;
- per-wheel friction 0.15–1.6 re-sampled every 2.5–4 s (was once at startup, shared by all wheels);
- command fixed at −1.5..5.5 m/s;
- warm start v7 5000, 2501 iterations at 1.89 s/iteration (≈ 79 min).

**Run B** — `…-Deploy-Ride`: run A + the gated ride term. Warm-started from run A's selected checkpoint, 2501 iterations.

**Chain** (`outputs/diag/run_chain_v9.sh`, unit `xt-chain-v9`, reboot-safe):
1. Run A with gates every 500 iterations.
2. `select_best.py`: rank by 4-seed falls, then audit, excluding give-up or top speed < 5.0. The top 3 get a 12-seed stress test; fewest falls wins.
3. Calibrate the ride weight.
4. Run B, then the same selection.
5. 36-seed stress on both winners, comparable with v7 5000's 18/144 and v6 2000's 15/144.

Outputs: `analysis/audit/obstacle_v9/`, `analysis/audit/ride_v10/`.

##### 11.15a Run A result (15:22)

- Training curves were flat from ~iteration 300. The 12-seed selection picked **iteration 500** (1/48; iterations 1000 and 1500: 6/48 and 5/48).
- **36 seeds: 10/144 falls**, against 18/144 for v7 5000 (p = 0.16) and 15/144 for v6 2000.
  - Paired on identical seeds: v7 fell and A survived 16 times; the reverse 8 times.
- **By mechanism** (11.13a):

  | Mechanism | v7 5000 | Run A (iteration 500) | Reading |
  |---|---|---|---|
  | C, push-roll | 6 | **0** | p = 0.03. The per-wheel friction change worked. |
  | A, front trips | 10 | 9 | Unchanged. Exposure alone did not teach the robot to absorb a wheel-radius strike. |
  | B, rear rolls | 2 | 1 | |

  The remaining trips are exactly what run B's ride term targets.
- Deployed top speed 5.37 m/s (v7 5000: 5.15). Audit 278/307 on the clamped export.
- Run B launched 15:13 from iteration 500, calibrated ride weight −2.46: gate open 35 % of steps (flat 3.9 %, rough 30 %, boxes 42 %).

##### 11.15b Run B result and the impact response (19:35)

- **Interruption.** The PC rebooted at 16:06. The chain resumed run B from checkpoint 1600 and it finished.
  - The reboot cleared `/tmp/claude-1000`, so the stress test's lock file failed: gates 1500–2500, B's selection and B's 36-seed run all failed.
  - Fixed: `terrain_stress.py` now creates the directory and imports `os` at module level. Re-run at 19:08–19:32.
  - Separately, one audit scenario at gate 2500 read `scene_flat.xml` while another worker was rewriting it (a pre-existing race); that is why it shows 261/284.
- **Selection:** iteration 500 (12 seeds: 2/48; 2500: 3/48; 1500: 4/48).
- **36 seeds**, same seeds for all:

  | | v6 2000 | v7 5000 | A 500 | **B 500** |
  |---|---|---|---|---|
  | Falls / 144 | 15 | 18 | 10 | **9** |
  | Trips | 5 | 8 | 9 | **6** |
  | Push rolls | 4 | 7 | 0 | 2 |
  | Rear rolls | 6 | 3 | 1 | 1 |
  | Flat top speed (m/s) | 5.10 | 5.15 | 5.37 | 5.23 |
  | Audit (clamped export) | — | — | 278 | 276 |

  - B vs A: p = 1.0 (9 vs 8 discordant seeds).
  - B vs v7: p = 0.10 (14 vs 5 discordant seeds).
- **Impact response** (8 traced long fast runs each; `impact_response.py`):

  | | v7 5000 | A 500 | **B 500** |
  |---|---|---|---|
  | Peak roll/pitch rate after an impact at > 3.5 m/s (median / p90) | 1.65 / 2.90 | 1.84 / 2.29 | **1.20 / 1.72** |
  | Impacts tripping the governor (> 1.5 rad/s) | 55 % | 52 % | **19 %** |
  | Time above 1.5 rad/s | 3.8 % | 2.6 % | **0.6 %** |
  | Peak rate with no obstacle | 1.19 | 1.17 | **0.75** |
  | Body height swing after an impact | 4.7 cm | 5.7 cm | 6.7 cm |
  | Mean / median speed through the course | 3.33 / 3.13 | 3.35 / 3.22 | **3.65 / 3.85** |

- **Reading.** The ride term did what the user's suspension idea predicted. The body's attitude is much steadier at impacts, and the policy lets the body ride up and down within the ±5 cm height deadband instead of rotating. That is a suspension trading attitude for travel. The governor fires on 19 % of impacts instead of 52–55 %, so the robot keeps ~0.3 m/s more mean speed (+0.6 m/s median) through the obstacle course.
- Falls are at A's level (9 vs 10; trips 6 vs 9), not yet lower than A in a statistically clear way. The overall gain over v7 5000 (18 → 9) is borderline (p = 0.10).
- **Best model now: B 500** (`analysis/audit/ride_v10/500/export/final.pt`).

#### 11.16 Smoothness, power, CG height and low-speed trips: analysis of the submitted B 500 (2026-11-25, proposal; nothing trained)

**User priorities.** The organisers ask for the least power and the least jerky motion in every case. Also: the CG-height swings, and low-speed trips in unstable states that trigger frequent slow-downs.

##### 11.16a Measurements (`analysis/audit/smoothness/jerk_source.py`, audit of the clamped export)

1. **Steady wheel rolling (≤ 3 m/s forward) is already smooth.**
   - Leg-target rate violations 0–4 %.
   - Height std 0.10–0.19 cm, against the 1.8 cm limit.
   - Leg power 3–8 W.
2. **Jerk appears wherever the legs do the work:**
   - sideways 0.5–1 m/s: 65–73 % violations;
   - turning at 3 m/s: 88 %;
   - turning in place: 27–36 %;
   - leg-driven speed 4–5 m/s: 85–100 %.
3. **It is not chatter.**
   - Only 4–15 % of the step-to-step target change reverses sign on the next step.
   - Only 1–6 % of the target power is above 8 Hz.
   - The dominant frequency is 2.5–3.8 Hz everywhere: the stepping or stroking rhythm itself.

   So action filters, Lipschitz-constrained policies (2410.11825) or CAPS temporal and spatial smoothness losses (Mysore et al., ICRA 2021) would remove at most that small share. They would also add lag to the impact reactions. Not chosen.
4. **The knee is the bottleneck.**
   - The calf motor's no-load speed is 9.5 rad/s, half the hip and thigh's 19 rad/s.
   - Mean calf target rate as a share of the P3O limit (0.5 × no-load speed):

     | Scenario | Calf rate / limit |
     |---|---|
     | Sideways | 91–140 % |
     | Turning at 3 m/s | 104–122 % |
     | 4–5 m/s | 136–222 % |

   - The hip and thigh stay well inside their limits.
   - Commanding the knee faster than its motor can follow saturates the PD loop: torque spikes, wasted power, jerk.
5. **Power has no real weight in training.** `joint_power` earns −0.004 per second, about 0.1 % of the forward reward. `action_rate_l2` (−0.8 per second) is dominated by exploration noise.
6. **CG height.** Steady driving is fine. After an obstacle impact the body swings 6.7 cm (v7: 4.7 cm). The ride term damped pitch and roll, and the policy moved the disturbance into heave.
7. **The leg-lift reflex never fired.** `stumble_reflex` (weight +2.0) earned 0.001–0.002 per second in v7 and v10. Its detector (3 frames of horizontal force > 2× vertical) almost never triggers (11.14d).
8. **The remaining "high-speed" trips are not high-speed impacts.**
   - In all 7 of B's obstacle falls the speed *at the fall* was 1.2–2.5 m/s, with 4–10 impacts in the previous 2 s (one at 1.45 m/s had none logged in that window).
   - The front wheel was against a 7–9.7 cm obstacle (≈ the 8.6 cm wheel radius) while the command was still 4.5–5.5 m/s.
   - So it is a low-speed trip in a disturbed state: the rear wheels keep driving into a blocked front wheel and the body pitches over it.
   - A single wheel-radius strike at 5 m/s is indeed beyond a blind policy's reaction. These are not that.

##### 11.16b Proposed changes (warm start from B 500; every term is zero in the regime that already works)

- **Run C — smoothness, power, heave:**
  1. **Joint-specific rate hinge** on leg targets: Σ relu(|Δtarget|/dt − 0.5 × v_nl,joint)² with per-joint v_nl (calf 9.52, hip/thigh 19.03). It is the audit's P3O constraint as a soft penalty: zero below the limit, so rolling is untouched, and it pushes knee work onto the thigh, which has 2× headroom. Same form for joint acceleration.
  2. **Leg mechanical power penalty** Σ relu(τ·q̇) over leg joints, calibrated to ~5 % of the forward reward. Wheels are excluded: they are the efficient propulsion path.
  3. **Heave added to the gated ride term:** relu(|v_z| − 0.15 m/s)² in the same impact window, to stop the attitude-for-heave trade.
- **Run D — trips:** re-trigger `stumble_reflex` with the validated edge-strike detector, so lifting a blocked front leg pays at 1–2.5 m/s. At 1.5 m/s a 0.1 s lift covers 15 cm of travel, which is feasible.

**Acceptance for each run** (12-seed run-off, then 36 seeds, against B 500):
- falls ≤ B;
- impact governor trips ≤ B;
- flat top speed ≥ 5.0 m/s;
- smoothness and power improved in the audit.

**Known tension.** At 4–5 m/s the knee strokes run 1.4–2.2× the limit. Full compliance there may cost top speed unless the policy moves propulsion to the thigh. The hinge is soft, the 5.0 m/s floor is enforced at selection, and the trade-off will be measured, not assumed.

### 12. Roadmap after B 500: hardware curve → motor/sensor DR → forces anywhere → speed (2026-11-28, proposal; nothing trained)

Four stages, in this order. Each stage:
- makes one change;
- warm-starts from the previous stage's accepted best;
- keeps every randomisation from earlier stages switched on;
- is gated every 500 iterations under the user's IMPROVED / STALLED / DEGRADED rule.

New difficulty is always introduced through one mechanism, described in 12.2, with an anchor lane of robots that never see it. Hardware: RTX 4090, run B took about 1.9 s per iteration with 4096 envs × 24 steps, so 1,000 iterations ≈ 32 min.

#### 12.1 What the official curve changes (measured from `handover/baselines/`, B 500 / candidate)

**The curves** (joint side, motoring; DC = training law):

| joint speed | hip/thigh DC → official | knee speed | knee DC → official |
|---|---|---|---|
| 0 rad/s | 40.0 → 38.7 N·m (−3 %) | 0 | 80.0 → 77.4 (−3 %) |
| 4 | 31.6 → 38.7 (1.2×) | 2 | 63.2 → 77.4 (1.2×) |
| 8 | 23.2 → 38.7 (1.7×) | 4 | 46.4 → 77.4 (1.7×) |
| 12 | 14.8 → 34.4 (2.3×) | 6 | 29.6 → 68.9 (2.3×) |
| 16 | 6.4 → 24.9 (3.9×) | 8.5 | 8.5 → 44.6 (5.2×) |
| 19.0 / 24.3 | 0 / 16.8, 0 | 9.5 / 12.15 | 0 / 33.5, 0 |

- The official curve is weaker only below 0.6 rad/s (hip/thigh) or 0.3 rad/s (knee), by at most 3 %.
- Peak mechanical power is 419 W vs 190 W per joint. **This is not a small perturbation at speed.**

**Where it matters:**
- **Audit:** every scenario at ≤ 3 m/s, lateral, yaw and turn gives the same value under both laws.
- **All 31 checks the candidate fails are in that low-speed regime**, so the curve neither causes nor fixes them.
- Only fwd_4/5, top speed and push_moving_5mps change.

**What changes at speed** (audit, candidate, DC → official):

| scenario | vx (m/s) | leg power (W) |
|---|---|---|
| fwd_5mps | 4.76 → 4.72 | 245 → 276 |
| top speed, 0 kg | 5.23 → 5.31 | 269 → 308 |
| top speed, 10 kg | 5.12 → 5.09 | 301 → 358 |
| push_moving_5mps | 4.31 → 4.66 | (better) |

Speed probe at 5.5 m/s (DC → official):
- calf speed p95: 0.89 → 1.04 of DC no-load at 0 kg, 0.92 → 1.12 at 10 kg;
- calf power: 192 → 234 W at 0 kg, 195 → 263 W at 10 kg;
- torque saturation: 16–29 % → 0–3 %.

**Diagnosis: B 500 over-drives its legs on the real motor.**
- It was trained on a motor that could not follow its knee targets, so it learned exaggerated targets.
- On the official curve the joints follow them: +13–34 % leg power for ±0.1 m/s.
- On hardware that means more violent leg motion (the PDF's "heavy leg use") and worse COT.
- **This, not speed, is the first reason to fit the curve.**

**The next wall:**
- On the official curve the calf at 5.5 m/s already runs at 9.9–10.7 rad/s, which is 0.81–0.88 of the official no-load speed (12.15).
- That is the same utilisation the DC calf had at about 5.0 m/s.
- With today's gait the knee wall moves to roughly 6 m/s, not beyond, which agrees with the handover's 5.8–6.3 m/s estimate.

**Terrain** (24 seeds × 3 schedules):
- falls 3/72 on DC (2 + 0 + 1) vs 5/72 on the official curve (3 + 0 + 2);
- mean full-throttle speed 3.51 vs 3.63 m/s;
- **the seeds that fall are entirely different under the two laws.**

At about 5 % fall probability, 72 runs cannot separate 3 from 5 (rough 95 % interval for 5/72 is 1–11). Fall gates therefore use 48 seeds per schedule, and continuous metrics lead (trips/min, time back to speed, minimum height).

**Code that assumes the DC law:**
1. `soft_torque_limit` reward (weight −5, 0.75 × available torque) uses hard-coded DC sat/v_nl (`mdp/deploy_terms.py:33`). Decision in 12.3.
2. `deploy_audit.py` joint-speed, target-rate and joint-acceleration thresholds scale with the DC v_nl. Keep them: on the official curve they are stricter than necessary, so passing them is conservative.
3. `deploy.yaml` actuator block (`mjlab_writer.py`): must still describe the DC law, so `Terrain.py`'s default stays unchanged. Phase 0 checks this.
4. `Terrain.py` in `xterra_ultimate_test` still has only the DC law (no xterra2026 option). The evaluation-side law is still the open question.

#### 12.2 One mechanism for every new difficulty: anchored, edge-tested ADR

The handover's Phase 1 compares a 100-iteration reference window (iterations 0–100) against later windows. That comparison is confounded:
- **Terrain ramp.** A warm start (and also `--resume`: terrain levels are not in `_xt_speed*`) restarts every robot at terrain level 0. Robots climb at most one row per 20 s episode (≈ 42 iterations), so reaching the 10th row takes ≥ 400 iterations. The reference window is measured on easy terrain, and later windows on harder terrain, at the same time as `a` rises.
- **Policy drift.** The policy keeps changing during fine-tuning independently of `a`.
- **Diluted edge.** A fleet average over U(0, a_max) dilutes the edge that ADR (Akkaya et al. 1910.07113) is meant to test.

**Fix: concurrent control instead of a historical reference.**
- **Anchor lane:** 20 % of robots, re-drawn at each reset, always get the stage's difficulty parameter at 0 (`a = 0`, DR severity 0, no extra forces). This also guarantees the old dynamics stay in every batch.
- **Edge bin:** robots with parameter in [p_max − 0.1, p_max].
- **Advance p_max by 0.1** when, over the last 100 iterations, the edge bin vs the anchor lane shows:
  - falls and self-collisions ≤ 1.3 × anchor + 0.02;
  - each tracking term ≥ 0.95 × anchor;
  - band error ≤ anchor + 0.03.

  Otherwise hold. Minimum 100 iterations per level (≈ 3 min). If a level is held 400 iterations: stop, report, and propose rolling back to that level's start checkpoint with 0.05 steps.
- **Persistence:** the state lives under `_xt_speed_*` so `--resume` keeps it. Logged per bin as `Curriculum/<stage>_pmax`, `.../edge_*`, `.../anchor_*`.
- **Episode statistics per bin** are read in the curriculum term from the reward manager's episode sums and the termination flags of the resetting envs. This is the same pattern as `command_levels_tracking`.

#### 12.3 Stage 1: fit the official leg curve (task `Deploy-HwShift`, warm start `submission/final_weights.pt`)

- **Actuator:** `XtBlendDcMotorActuator`, as specified in handover §6 Phase 0:
  - motoring-side limit (1 − a)·DC + a·official, with the official curve scaled by force_limit / nominal;
  - braking and wheels stay DC;
  - `xt_alpha` is a `param_name`, updated in place, so the fused hip+knee group (same delay config) sees it.
- **Sampling:** at every reset, a ~ U(0, a_max) for 80 % of robots and a = 0 for the anchor 20 %. 12.2 controls a_max. The forward cap stays fixed at 5.5. Rewards, terrain, DR, lanes and PPO are run B's (entropy 0.01; `XT_WARM_STD_SCALE` / `XT_ENTROPY_COEF` unset).
- **Decision needed: `soft_torque_limit` under the blend.**
  - **Option A, keep DC.** It is a strict "one change". But for an a = 1 robot at 8.5 rad/s it penalises everything above 6.4 N·m that the motor can legally give (44.6 N·m). It acts as a hidden power regulator that would also block Stage 4 speed.
  - **Option B, recommended:** the soft limit follows each robot's blended curve. The PDF's derating rule is about the real motor (75 % of what it can give). The power concern is handled explicitly instead: a gate criterion now, and a calibrated power term later if the gate shows power rising.
  - Phase 0 measures both on B 500 at a = 1: share of total reward, leg power.
- **Phase 0 (no training):**
  - unit tests: a = 0 is bit-identical to `dc_motor_clip`; a = 1 equals `scripts/_actuator.py` xterra2026 from one shared table; braking and wheels unchanged; in-place update reaches the fused tensor in a built env; `deploy.yaml` is identical to Ride's;
  - flattened cfg diff vs `Deploy-Ride`;
  - 1024-env sanity with B 500 at a_max = 0 and 1: falls, tracking, band error, per-joint torque-limit hit fraction, leg power;
  - copy the gate tools into `outputs/runc/` with this PC's paths.
- **Gates** (every 500 iterations and at a_max = 0.5 and 1.0): the handover gate under both laws, plus:
  - **leg power** at fwd_5mps / top speed 0 kg / top speed 10 kg under the official curve must not exceed the candidate's 276 / 308 / 358 W. Target: back toward the DC figures (245 / 269 / 301 W) at equal or better speed;
  - **calf speed p95** at 5.5 m/s under the official curve reported (over-drive indicator; 1.04 / 1.12 today).
- **Acceptance:**
  - **official curve:** falls ≤ candidate on the same 48 seeds; audit ≥ 276 with no lost check; flat top speed ≥ 5.33 m/s; trips/min not up; leg power as above;
  - **DC law:** falls ≤ candidate, audit ≥ 276, no lost check.
- **Length:** ~10 levels × 100–250 iterations + 300–500 consolidation ≈ 1,300–3,000 iterations ≈ 0.7–1.6 h.
- **End distribution:** U(0, 1) plus anchor until the organisers say which curve their simulation uses. If hardware only: U(0.7, 1) with a 10 % anchor.

#### 12.4 Stage 2: motor and sensor randomisation (task `Deploy-HwDR`, warm start Stage 1 best)

The gap between training and `Terrain.py`'s own DR (`xterra_ultimate_test/scripts/_ps_dr.py`, modes ps / extreme):

| parameter | training now | Terrain.py ps / extreme | proposal (range at severity s = 1) |
|---|---|---|---|
| leg kp, kd | none | ±20 % / ±25 % | × U(0.75, 1.25), per robot, kp and kd independent |
| effort (legs + wheels) | none | ±10 % / ±15 % | × U(0.85, 1.15); scales the blended curve too (force_limit / nominal) |
| motor torque noise ("motor noise") | none | none | per-step multiplicative N(0, σ), σ = 5 %, plus ±0.5 N·m bias per episode. **Assumption until the organisers' sweep scatter (P5–P95) is known.** |
| link mass / inertia | payload only | ±5 % / ±8 % | × U(0.92, 1.08) on robot links |
| joint damping (legs, wheels) | none | ±10 % / ±15 % | × U(0.85, 1.15) |
| wheel torsional / rolling friction | **none: training forces wheel condim 3** (`FULL_COLLISION`) | eval MJCF condim 6 (0.02 / 0.01); Terrain spin 0.003–0.05, roll 0.001–0.025 | condim 6 with Terrain's extreme ranges. Phase 0 first measures the cost per iteration and B's wheel top speed under it. |
| observation noise | 1× | 1× / 1.5× | scale × U(1, 1.5) |
| encoder bias | yes | 0.02 / 0.03 rad | widen to 0.03 if below |
| actuation delay | 1–4 physics steps (5–20 ms) | 0–2 ms, +20 ms on 25 % | already covered; unchanged |

- **One scalar severity s ∈ [0, 1]** scales every width above, the same idea as Terrain's gamma. It grows by 12.2 with a 20 % anchor at s = 0.
- **Gates:** the Stage 1 gates, plus `Terrain.py` at gamma 1 in its extreme DR mode (48 seeds), plus the audit under the extremes (kp/kd 0.75 and 1.25, effort 0.85).
- **Acceptance:** no regression vs Stage 1 at s = 0 (anchor bin, nominal audit); fewer falls than Stage 1 under the extreme DR.

#### 12.5 Stage 3: forces in any direction at any point, wheels included (task `Deploy-Forces`, warm start Stage 2 best)

- **Today:**
  - one event (`lateral_push_impulse`): base only, horizontal only, applied at the CoM (no torque);
  - 50–300 N × 0.08–0.12 s every 4–8 s; 70 % lateral.
  - `foot_impulse` (sphere-uniform direction on chosen bodies, CoM only) exists in `domain_randomization.py` but no deploy task uses it.
- **Proposal: a new event that keeps the current push and adds three more channels.**
  - **(a) Base, 3-D, off-CoM.** Direction uniform on the sphere (vertical included). Application point uniform on the trunk box; torque r × F is applied through `write_external_wrench_to_sim`, so roll, pitch and yaw kicks appear. Same 50–300 N × 0.08–0.12 s.
  - **(b) Legs and wheels.** A random body among thigh / calf / wheel, sphere-uniform direction, 0–F_leg N, 0.05–0.2 s, off-CoM point on the body. Wheel kicks while rolling included. F_leg up to 100 N at s = 1 (static wheel load ≈ 56 N). **The magnitude needs the user's or the organisers' target.**
  - **(c) Sustained base force:** 20–60 N for 1–3 s (drag or tether), any horizontal direction.
- **Introduction:** the 12.2 ADR on a force-severity scalar with a 20 % anchor (only the old push).
- **Interaction to watch:** the governor triggers on roll/pitch rate > 1.5 rad/s, and off-CoM pushes will trigger it more. Trips/min is gated.
- **Audit (test-only additions to `deploy_audit.py`):**
  - wheel kick sideways at 3 and 5 m/s;
  - downward push on a corner;
  - yaw-torque push;
  - leg kick while standing with 10 kg.

  Each scenario checks: no fall, no self-collision, back to command within N s.
- **Acceptance:** the new scenarios pass; nothing lost elsewhere; Terrain falls not up.

#### 12.6 Stage 4: speed without losing yaw, stability or robustness (task `Deploy-HwSpeed`, warm start Stage 3 best; discuss before starting)

- **Cap:** the Speed5 hysteresis cap curriculum, 5.5 → 7.0 m/s, promote < 0.20 over 3 windows, demote > 0.30, floor 5.5. Every Stage 1–3 randomisation stays on.
- **If the organisers say hardware only:** band error is computed only from robots with a ≥ 0.7.
- **Yaw protection:**
  - turn-in-place lane (10 %) and lateral-acceleration envelope kept;
  - **any lost audit check in yaw (μ 0.4 / 1 / 1.6), turn_3mps, sideways, push or stand is DEGRADED**, whatever the speed gain.
- **Expected:** about 6 m/s flat with the current gait (12.1, knee at 0.81–0.88 of official no-load at 5.5 m/s).
  - Going beyond means moving work from knee to thigh. The thigh is at 0.40–0.44 of DC no-load, about 0.33 of official.
  - That is a reward change; measure first, propose separately.
- **Speed probe** under the official curve, at 0 / 10 kg, at every gate.

#### 12.7 Open questions

1. Organisers: which leg curve does the simulation evaluation use? It decides the end distribution of `a` (12.3) and Stage 4's band statistics.
2. User: `soft_torque_limit` under the blend: A (DC) or B (blended, recommended)?
3. Organisers: scatter of the torque-sensor sweep (P5–P95), to size the motor noise (12.4). The braking-side curve is still unpublished.
4. User / organisers: target forces for legs and wheels (12.5b). The problem statement only specifies 250 N × 0.1 s on the base.

#### 12.8 Stage 1 Phase 0 results (2026-11-28 01:50; no training yet)

The approved plan (Akkaya ADR, official curve as the plant, handover §1 rules) replaces 12.2's anchor lane: ADR follows the paper's Algorithm 1 (`mdp/adr.py`, p_b 0.5, m 240, range starts as a point at the calibrated value, boundary episodes also train the policy).

**Built:**
- `xterra_loco/actuator_curves.py`: the single curve table, shared by the test tools and training.
- `assets/dhav1w/xt_curve_actuator.py`: blended motoring side, braking stays DC.
- `mdp/adr.py`.
- `soft_torque_limit(law="plant")`.
- task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwCurve`.
- `tests/test_xt_curve.py`. All 85 tests pass, including bit-identity with mjlab's DC law at α = 0 and equality with the xterra2026 test model at α = 1.

**Flattened cfg diff vs Deploy-Ride:** only the two leg actuator classes (every field equal), the ADR event and curriculum, and `soft_torque_limit` law = plant. `deploy.yaml` is identical to `submission/`'s, apart from the export-only governor and clamp blocks.

**B 500, 1024 envs × 60 s, this env** (`outputs/runc/sanity/`):

| | Ride | α = 0 | α = 1 | α = 1, sampled actions |
|---|---|---|---|---|
| falls / robot-min | 0.0098 | 0.0098 | 0.0068 | 0.0078 |
| self-collisions / robot-min | 0.059 | 0.055 | 0.058 | 0.082 |
| top-band rel. error | 0.150 | 0.155 | 0.153 | 0.202 |
| x / y / yaw tracking kernel | 0.84 / 0.93 / 0.90 | same | 0.85 / 0.93 / 0.90 | 0.79 / – / – |
| torque at limit (fraction) | 0.010 | 0.010 | 0.002 | – |
| soft_torque_limit reward / step | −0.063 | −0.062 | −0.026 (plant law); −0.115 with the DC law | – |

- α = 0 reproduces Ride (top-band error 0.150 vs 0.149 in the handover).
- At α = 1 torque beyond the DC limit appears (0.010 vs 0.002), so the official curve reaches the physics through mjlab's fused actuator group.
- **The DC-law soft limit would charge 4.5× more on the real motor**, for legal torque. This confirms `law = plant`.

**ADR calibration** (sampled actions, as in training):
- B 500 succeeds in 0.854 (α = 0) and 0.853 (α = 1) of episodes, with tracking minima x 0.24, y 0.81, yaw 0.66 (5th percentiles).
- Therefore t_H = 0.81 and t_L = 0.68.
- A first calibration on the mean policy (minima 0.35 / 0.85 / 0.75) gave only 0.57 with sampled actions and was discarded.

**Smoke runs:**
- About 1.93 s per iteration; no NaN-guard hits.
- ADR holds α at 0 for ~40 iterations: until the first full 20 s episodes end, only early failures report.
- It then widens 0.1 per buffer at boundary success 0.82–0.85 and reaches α = 1 by about iteration 90.
- The checkpoint carries `_xt_speed_adr`, and `--resume` restores it.

**So the shift itself is short.** B 500 already performs at the α = 1 boundary in training, and nearly the whole run is training on the official curve.

**Current best on the official curve, 48 seeds** (`outputs/runc/best/`; candidate B 500 + hold 0.6):

| measure | value |
|---|---|
| audit | 276/307 |
| top speed, 0 / 10 kg | 5.33 / 5.15 m/s |
| calf power at 5.5 m/s, 0 / 10 kg | 234 / 263 W |
| calf speed p95 at 5.5 m/s, 0 / 10 kg | 1.04 / 1.12 of DC no-load |

| Terrain schedule | falls | mean speed | trips / min | back to speed after a trip (median) |
|---|---|---|---|---|
| cruise55 | 4/48 | 3.55 m/s | 3.6 | 3.4 s |
| stopgo | 0/48 | 2.36 m/s | – | – |
| steer4 | 2/48 | 3.61 m/s | 0.6 | 1.8 s |

---

# Part III: Handover at the switch to the official curve (complete)

*State of the project when training moved to a new PC and the official leg curve was published: rules, the submitted policy and candidate, failed runs, the curve definition, the plan.*

## Handover: DHAV-1W training, 2026-11-28

For the agent continuing on another PC. Read all of it before touching anything.

### 1. Rules the user has set (non-negotiable)

- **Commit / push only when the user asks.** Do not commit `candidates/` (the user said so explicitly).
- **Training monitoring rule.** Gate every 500 iterations (export, audit, Terrain test).
  - **Improves:** keep training.
  - **Stalls at 2 consecutive gates:** stop, propose changes, discuss before restarting.
  - **Degrades overall:** stop, diagnose why, find a fix with strong reasoning, then restart.
- **Judge every gate against the current best on what the user sees driving.** That means falls, cruise and top speed, speed recovery, push recovery and turn tracking. The audit check count is supporting evidence only. Lead with regressions. Verdicts: IMPROVED / STALLED / DEGRADED.
- **End every gate report with the Terrain.py command** for that checkpoint (absolute path; Terrain.py silently falls back to its own `submission/final.pt` if the path does not resolve):
  `cd ~/xterra_ultimate_test && <python> scripts/Terrain.py --model <ABS>/export/final.pt --gamma 1.0`
- **Discuss changes before starting a training run**, and start only when the user says so.
- **Do not change the URDF/MJCF, PD gains, policy I/O (360 in / 16 out), stance or posture.**
- **CPU load ≤ ~14 simulation workers** (`OMP_NUM_THREADS=1`).
- **Never stop someone else's GPU job.** Queue behind it.
- **Run training as a `systemd-run --user` unit**, so it survives the app or terminal closing.

### 2. State of the code

- Branch `constrained_test`, HEAD `bc02cdb`. **All work since then is uncommitted.** It is in `handover/code_vs_bc02cdb.patch`. Apply it with `git apply handover/code_vs_bc02cdb.patch` on a clean `bc02cdb` checkout.
- Then run `python -m unittest tests/test_deploy_terms.py tests/test_deploy_audit.py`. Expect 70 tests, all OK.
- **Contents of the patch:**

| What | Where | Status |
|---|---|---|
| Run C / C2 terms (leg rate / acceleration / power hinges, gated heave, style mask) | `mdp/deploy_terms.py`, tasks `Deploy-Smooth`, `Deploy-Smooth2` | rejected runs, kept for reproducibility |
| Run G: deployed governor in the actor's command obs (`governed_commands`, `governor_step`) | task `Deploy-Gov`; `runner.py` `XT_WARM_STD_SCALE`; `rl_cfg.py` `XT_ENTROPY_COEF` | rejected run; env vars default to off |
| Run S: run B's env with the forward cap free to rise 5.5 → 7.0 (Speed4 hysteresis) | task `Deploy-Speed5` (`dhav1w_deploy_speed5_env_cfg`) | was training on the old PC (see 4) |
| Official XTerra leg curve as a **test-only** motor model | `scripts/_actuator.py`, `--actuator-model xterra2026` | unit-tested; training does not use it |

- **Tools** (git-ignored, copy them into `outputs/runc/` on the new PC): `handover/tools/`.
  - `terrain_headless.py` runs the real `~/xterra_ultimate_test/scripts/Terrain.py` headless, with scripted keys and a fake viewer.
    - Schedules: `cruise55`, `low2`, `stopgo`, `steer4`, `full9` (command 9, clamped by the policy to its own cap).
    - `--save-logs DIR` writes 50 Hz logs (t, x, y, z, vf, yaw, roll, pitch, wx, wy, wz, governor cap).
    - Env `XT_ACT_LAW=xterra2026` swaps in the official motor curve. It patches only this process; the `xterra_ultimate_test` repo is untouched.
    - It expects to live at `<repo>/outputs/runc/` (it imports `<repo>/scripts/_actuator.py`) and `~/xterra_ultimate_test` to exist.
  - `gov_analysis.py LOGDIR SCHED`: trips per minute, push vs pitch share, time capped, time back to speed, mean speed, speed while not capped.
    - Its fall column misses falls in the last 0.5 s, so the **`terrain_headless.py` summary fall counts are the authoritative ones.**
  - `speed_probe.py POLICY.pt --cmds ... --payloads 0 10 [--actuator-model xterra2026]`: per joint, speed as a fraction of no-load and torque saturation, plus wheel contact and stride frequency, on flat ground through the audit rollout.
  - `compare_audit.py`, `trend.py` (training-log term trends), `gate_watch_s.sh` (gate template), `run_s_watchdog.sh` (auto-resume template), `xt2026_compare.sh`.
  - Hard-coded paths: `/home/robotics/xterra_high_speed_challenge`, `/home/robotics/miniconda3/envs/dhav/bin/python`. Fix them for the new PC.
  - Each tool gives every worker its own scene file (`*_hl<pid>.xml`, `*_sp<pid>.xml`), because parallel workers rewriting `scene_flat.xml` / `scene_terrain_gamma.xml` corrupt each other. **Do not run two audits that share `scene_flat.xml` at the same time.** `deploy_audit.py` itself still has that race; give it its own time slot.
- **Baselines** (metrics only): `handover/baselines/`. The Terrain logs (83 MB) are not included: every run is deterministic per seed, so regenerate them with the same `--seed0 200 --seeds 24`.

### 3. The best policy and the candidate

- **Submitted:** `submission/` = run B iteration 500 ("B 500"). The governor in its export is `--slowdown 3.0,1.0,1.5,1.5`.
- **Current best (candidate, NOT submitted):** `candidates/b500_gov_hold06/`. Same weights (`final_weights.pt` is byte-identical to `submission/final_weights.pt`); only the governor hold changes from 1.0 to 0.6 s.
  - Rebuild: `python scripts/export_deploy.py submission/final_weights.pt --out <dir> --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5`
  - Copy the `candidates/` folder over as-is (13 MB, git-ignored by the user's choice).
  - Evidence (headless Terrain, gamma 1, seeds 200–223, 3 schedules × 24): falls 2/72 vs 7/72 with hold 1.0; back to speed after a trip 2.46 vs 2.96 s; audit 276/307, identical.

**Warm-start checkpoint for the next run: `submission/final_weights.pt`** (full checkpoint: actor, critic, optimizer, curriculum state).

**Candidate baselines, same seeds:**

| | DC law (training model) | Official curve (test model) |
|---|---|---|
| Audit (governed export) | 276/307 | 276/307, no check differs |
| Flat top speed, 0 / 10 kg (5.5 clamp) | 5.22 / 5.19 m/s | 5.33 / 5.15 m/s |
| Knee at top speed, p95 of DC no-load / time saturated | 0.89–0.92 / 16–29 % | 1.04–1.12 / 0–3 % |
| Terrain falls, cruise55 + stopgo + steer4 (/72) | 3 (2 + 0 + 1) | 5 (3 + 0 + 2) |
| Full-throttle mean speed on obstacles | 3.51 m/s | 3.63 m/s |
| Governor trips per minute at full throttle | 8.2 | 7.2 |

### 4. What was tried and why it failed (do not repeat)

| Run | Change | Result | Lesson |
|---|---|---|---|
| C | leg target-rate / acceleration / power hinges + heave penalty, everywhere | DEGRADED. Terrain falls 15/32 at C 500 (B 2/32); 10 kg top speed 5.12 → 3.18 m/s at C 1000. | The penalties fought the fast knee motion B needs to absorb impacts and stroke. The heave term undid run B's suspension (vertical travel instead of rotation, which is what cut governor trips 55 % → 19 %). |
| C2 | the same terms only at ≤ 3.44 m/s and outside impacts; heave sinking-only | STALLED and stopped by the user. Not better than B on anything visible. | Masking removed the damage but gave no visible benefit. |
| Governor hold re-tune | export-only, hold 1.0 → 0.6 s | **IMPROVED** (the candidate above). v_safe 3.5 rejected: more falls. | Recovery time after a trip is set by the governor (hold + ramp), not by the policy. |
| G | deployed governor in the actor's command obs during training | DEGRADED. Flat top speed 5.23 → 3.34; it would not drive at a 5.5 command. | Exploration noise shakes the body, so the governor was capped 70–99 % of the time in training vs ~40 % deployed. High commands were rarely seen uncapped, and the policy forgot them. **Always compare training-time vs deploy-time statistics of anything put in the loop.** |
| S | run B's env with the cap free to rise 5.5 → 7.0 under hysteresis (only change) | Gate 500: STALLED (#1). Cap 5.5 → 5.75 → back to 5.5. Knee saturation 16 → 37 %. | Under the DC law the knee is the wall at ~5.2 m/s. The policy pushed the knee harder instead of moving work to the thigh. |

**Key physical finding** (`speed_probe.py`, B 500 at 5.5 m/s, DC law):
- Calf at 0.89–0.92 of no-load speed, saturated 16–29 % of the time.
- Thigh at 0.39–0.45, never saturated.
- Wheels at 40 rad/s with no torque left, off the ground 55–68 % of the time.

The calf both lifts the wheel and strokes on every stride (0.34 rad at 3.6 Hz ≈ 81 % of no-load), so under the DC law it is the limit.

**Under the official curve that wall mostly disappears.** The knee has 44.6 Nm at 8.5 rad/s (DC: 8.5 Nm) and is never saturated at 5.5 m/s. The training simulator is therefore pessimistic at speed compared with the real hardware.

### 5. The official hardware curve (organisers, 2026-11-27)

- **Hip / thigh, motoring side** (joint side, o40 actuator, G = 10, torque-sensor P50 fit):
  `tau(w) = min(38.71, 53.34 − 0.9759·w − 0.04997·w²)` for `0 ≤ w ≤ 24.3 rad/s` (plateau 38.7 Nm to the 9.9 rad/s corner, zero at 24.3).
- **Knee:** 2× the torque at half the speed, i.e. `tau_k(w) = 2·tau(2w)` (plateau 77.4 Nm, zero at 12.15 rad/s).
- **Negative speed:** mirrored (backward motoring).
- **Braking side:** NOT measured yet. Keep the DC law's braking limit (full 40 / 80 Nm) until they publish it.
- **"Ignore the physics model"** means the dashed outline in their plot. Use only the fitted line.
- **Wheels:** not covered. Keep them as they are.
- **Our current law** (mjlab `DcMotorActuator`, `dhav1w_constants.py`): linear `40·(1 − w/19.03)` hip/thigh, `80·(1 − w/9.52)` knee, braking at full effort. Implemented test-only in `scripts/_actuator.py::xt2026_motoring`; the unit tests pin the curve points.

**Open question to ask the organisers:** which curve does the *simulation* evaluation use? This decides the end distribution in Phase 2 below.

### 6. THE PLAN: shift the best policy gradually onto the hardware curve

**Goal:** fine-tune B 500 so it is at least as stable and fast on the official curve as the candidate is on the DC law, without losing anything on the DC law (the organisers' sim may still use it). Then, and only then, chase speed.

#### Principle: grow a randomisation window, never jump

- Every robot gets its own blend factor `a`, re-sampled at each episode reset:
  `tau_max(w) = (1 − a)·DC(w) + a·OFFICIAL(w)` on the motoring side, per leg joint. Braking and wheels stay on the DC law.
- `a ~ U(0, a_max)`, and `a_max` starts at 0 and grows in steps of 0.1 only when the training metrics show the policy has absorbed the previous step.
- Why this shape:
  1. **The old dynamics (`a = 0`) stay in every batch**, so nothing B learned is ever trained away. No forgetting, and the policy stays valid on the DC sim.
  2. **Each step adds at most 10 % of the curve difference.** At B's working knee speed (8.5 rad/s) one step is about +3.6 Nm. At standstill the two curves differ by only 1.3 Nm (hip/thigh) and 2.6 Nm (knee), so standing, yaw and sideways barely notice.
  3. **This is Automatic Domain Randomization** (Akkaya et al., arXiv 1910.07113): a range widens only when performance at its edge passes a threshold. That is exactly a gradual, self-paced shift.
  4. **It is one change at a time.** Rewards, weights, terrain, DR, lanes and PPO settings stay run B's. The forward cap stays fixed at 5.5 during the shift (run S showed the cap and the knee interact).

#### Phase 0: implement and verify (no training yet; show the user, get a go)

1. **Training actuator.** Subclass mjlab `DcMotorActuator` into `XtBlendDcMotorActuator`, with its own `Cfg`.
   - Extra per-env × joint params, following the pattern of the existing `param_names`: `xt_alpha`, plus a static per-joint gear ratio (1 hip/thigh, 2 knee) and the nominal effort (40 / 80).
   - `control_law`:
     - `torque = pd_torque(...)`; compute the DC limits exactly as `dc_motor_clip` does;
     - `xt = clip(min(38.71, 53.34 − 0.9759·m − 0.04997·m²), 0) · ratio · (force_limit / nominal)` with `m = |vel|·ratio`;
     - for `vel ≥ 0`: `hi = (1 − a)·dc_hi + a·xt`, `lo = dc_lo`;
     - for `vel < 0`: `lo = (1 − a)·dc_lo − a·xt`, `hi = dc_hi`;
     - at `vel == 0` both sides blend; then clamp.
   - Use it for hip/thigh and knee in **both** the plain and the `*_DELAYED_CFG` variants (the env uses the delayed ones). Keep the delay fields. Wheels stay `DcMotorActuator`.
   - **mjlab fuses actuators of the same type into one group whose parameter tensors are slice views.** Update `xt_alpha` in place (`tensor.copy_` / indexed assignment), never by rebinding the attribute, or the fused group keeps the old values.
2. **Sampling and curriculum.**
   - A reset event sets `xt_alpha[env_ids] = U(0, a_max)`.
   - A curriculum term owns `a_max` and stores its state on the env under an `_xt_speed...` attribute name, so the runner saves it in `xt_curriculum` and `--resume` restores it. Same mechanism as `command_levels_tracking`.
   - Log `Curriculum/xt_alpha_max` and the advance decisions.
3. **Tests (must pass before any training):**
   - `a = 0` is bit-identical to `dc_motor_clip` on random (torque, vel, force_limit) inputs;
   - `a = 1` matches `scripts/_actuator.py::ActuatorModel` with `xterra2026` on the same inputs (one shared table, so training and test models cannot drift);
   - braking and wheels unchanged; in-place update propagates to the fused tensor (check in a built env);
   - a full config diff vs `Deploy-Ride` (the pattern used for Speed5: flatten all cfg fields) shows only the actuator class / params and the new event / curriculum.
4. **Sim sanity, B 500 mean policy, 1024 envs:**
   - at `a_max = 0` the new env must reproduce the Ride env (top-band error ≈ 0.149, falls and self-collisions per robot-minute ≈ 0.07);
   - at `a_max = 1` record the same numbers. That is the size of the gap the run must close.
   - Also log the fraction of steps where `|tau|` hits the limit, per joint, at a = 0 vs 1.

#### Phase 1: the shift (task e.g. `Deploy-HwShift`; warm start `submission/final_weights.pt`)

- **PPO and the rest:**
  - PPO settings are B's own: entropy 0.01, learned std; leave `XT_WARM_STD_SCALE` / `XT_ENTROPY_COEF` unset.
  - Forward cap fixed at 5.5 (ObstacleFast setting); everything else is run B's env.
- **Schedule:**
  - **Iterations 0–100 at `a_max = 0`: reference window.** Record ref = mean over 100 iterations of `fell_over`, `self_collision`, unscaled forward tracking (`_xt_trk_x_unscaled`-based, as the speed curriculum uses), `track_ang_vel_z_exp`, `track_lin_vel_y_exp`, and `band_x_rel_err`.
  - **Then levels `a_max = 0.1, 0.2, …, 1.0`.** At each level, after ≥ 150 iterations, compare the last 100 iterations against ref:
    - falls and self-collisions ≤ 1.3 × ref + 0.02;
    - each tracking term ≥ 0.95 × ref;
    - band error ≤ ref + 0.03.

    If all pass, advance 0.1. Otherwise hold. If a level is held 450 iterations, stop, report it to the user, and propose rolling back to that level's start checkpoint with 0.05 steps.
- **Expected length:** about 10 × 150–250 iterations ≈ 1,600–2,600 iterations, roughly 3–5 h at 5–7 s per iteration on an RTX A4000 (it throttles at 93 °C). Then another 300–500 iterations at `a_max = 1` to consolidate.

#### Gates (every 500 iterations AND when `a_max` reaches 0.5 and 1.0)

- **Export:** `python scripts/export_deploy.py model_N.pt --out <G>/export --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5` (the clamp follows the checkpoint's cap = 5.5).
- **Evaluate under BOTH motor models** against the candidate under the SAME model (baselines in section 3 and `handover/baselines/`):
  - audit: `deploy_audit.py --policy <G>/export/final.pt` and again with `--actuator-model xterra2026`. List LOST / GAIN checks vs the candidate, as `gate_watch_s.sh` does;
  - `speed_probe.py <G>/export/final_nogov.pt --cmds 4 5 5.5 9 --payloads 0 10` (both laws): knee and thigh utilisation, top speed;
  - `terrain_headless.py --scen cruise55 stopgo steer4 --seeds 24 --seed0 200`, plain and with `XT_ACT_LAW=xterra2026`, then `gov_analysis.py` per schedule.
- **Verdict:**
  - **IMPROVED:** under the official curve it is better than the candidate on falls / speed / trips, and under the DC law it is no worse.
  - **DEGRADED:** either model clearly worse (falls, an audit check lost in yaw / sideways / push / stand, speed down).
  - **STALLED:** anything else. Then apply the user's rule.

**Phase 1 acceptance:**
- **Under the official curve:** falls ≤ the candidate's 5/72 on the same seeds; audit ≥ 276 with no lost check; flat top speed ≥ 5.33 m/s; trips per minute not up.
- **Under the DC law:** falls ≤ 3/72; audit ≥ 276 with no lost check.

#### Phase 2: speed on the hardware curve (only after Phase 1 is accepted; discuss with the user first)

- Warm start Phase 1's best and add the Speed5 hysteresis cap curriculum (5.5 → 7.0, promote < 0.20 over 3 windows, demote > 0.30, floor 5.5).
- The end distribution of `a` depends on the organisers' answer:
  - **Hardware only matters:** `a ~ U(0.7, 1.0)`.
  - **Sim eval still on DC:** keep `U(0, 1)`. But then commands above ~5.5 are unreachable for low-`a` robots and pollute the band error, so the band error should be computed only from robots with `a ≥ 0.7`.
- Gates: the same as Phase 1 plus `full9`.
- Expectation (honest): with the real knee (zero torque at 12.15 rad/s vs 9.52, and 45 vs 9 Nm at B's operating point), 5.8–6.3 m/s flat is plausible. 6.5 is not guaranteed.

#### Things that will bite

- **Thermal throttling:** the GPU sits at 93–94 °C and iterations go 4.8 → 7 s. Gate tests running alongside training slow it further.
- **Exit code 144 from `pkill -f <pattern>`** means the pattern matched your own shell. Kill by PID found with `ps ... | grep "[d]hav/bin/python ...pattern"`.
- **Never warm-start with `XT_WARM_STD_SCALE` / `XT_ENTROPY_COEF` set** unless deliberately reproducing run G.
- **`export_deploy.py` reads the clamp from the checkpoint's `xt_curriculum`.** Check its `forward clamp` log line at every export.
- **Terrain.py prints are noisy.** The headless driver captures stdout and verifies which model Terrain.py actually loaded; it aborts if Terrain fell back to its own default.

### 7. Where the last run stands on the old PC

Run S (`Deploy-Speed5`, unit `xterra-runs`, log `outputs/runc/train_v15.log`, run dir `logs/him_rsl_rl/mjlab/deploy/dhav1w/2026-11-27_23-13-29_deploy_speed5_v15`):
- Gate 500 was STALLED #1.
- Gate 1000 was due around 00:50 on 2026-11-28.
- It runs on the DC law, so its result says nothing about the hardware curve. The plan above starts from B 500, not from run S.

---

# Part IV: Phase B gate-by-gate record (complete)

*Every Phase B stage, gate verdict, diagnosis, fix, test and decision in time order (2026-11-28).*

## Autonomous run report: official leg curve → DR → forces → speed

Started 2026-11-28 01:55. On that date the user authorised running the whole section-12 roadmap unattended:
- verify every checkpoint;
- when a run is off course, find the exact issue, plan a fix and execute it;
- move to the next stage when a stage meets its goals.

Every gate verdict, diagnosis, fix and stage change is logged here, newest at the bottom.

**Rules in force** (handover §1, except "discuss before a run", which the user waived for this roadmap):
- no commits;
- no URDF/MJCF, nominal PD gain, I/O (360/16), stance or posture change;
- ≤ 14 sim workers;
- systemd units;
- gates every 500 iterations, judged on the official curve against the current best on what the user sees driving, regressions first;
- 2 consecutive stalls → stop and fix;
- degradation → stop, diagnose, fix, restart.

**Where things are:**

| what | path |
|---|---|
| plan and evidence | `DEPLOYABILITY_RESEARCH.md` §12 |
| gate reports | `outputs/runc/gates/<run tag>/report_<N>.txt` |
| current best per stage | `outputs/runc/best*` |
| training logs | `outputs/runc/train_<tag>.log` |

### Stage 1: fit the official leg curve (`Deploy-HwCurve`, run tag `deploy_hwcurve_v1`)

- **Launched** 2026-11-28 01:48 (user's go).
  - Warm start: `submission/final_weights.pt` (B 500).
  - 4096 envs, about 1.96 s per iteration.
  - ADR on α (Akkaya et al. 2019): p_b 0.5, m 240, t_H 0.81, t_L 0.68.
- **Baseline to beat:** current best = candidate B 500 + governor hold 0.6, on the official curve:
  - audit 276/307;
  - Terrain falls (48 seeds): cruise55 4, stopgo 0, steer4 2;
  - top speed 5.33 / 5.15 m/s (0 / 10 kg);
  - calf power at 5.5 m/s 234 / 263 W.
- **Acceptance (§12.3):**
  - falls ≤ the best's;
  - audit ≥ 276 with no lost check;
  - flat top speed ≥ 5.33 m/s;
  - trips/min not up;
  - leg power at speed ≤ the best's, ideally lower.

#### Fix 1: ADR mistook terrain difficulty for curve difficulty (found 02:02, iteration ~420)

**Symptom.** ADR reached α = 1 at about iteration 90. It then narrowed α back to 0.7–0.8 by iteration ~300.

**Measurement.** Training log, sampled every 30 iterations:

| iterations | terrain level (mean) | α | boundary success |
|---|---|---|---|
| ~90 → ~270 | 2.4 → 6.3 | 1.0 (fixed) | 0.89 → 0.72 |
| ~300 → 420 | ~6 | 0.7–0.8 | 0.69–0.76 |

**Diagnosis.**
- The success drop happened while α stayed fixed at 1, and it followed the terrain level.
- At α = 0.7–0.8 success was no better than at α = 1 on the same terrain.
- So the official curve is not what limits performance; the terrain curriculum is. A warm start restarts every robot at row 0 and the rows climb over ~400 iterations.
- Algorithm 1 uses absolute thresholds (t_H 0.81 / t_L 0.68, calibrated on early, easy rows). With a second, independent source of difficulty in the env, those thresholds read harder terrain as failure at the boundary, and ADR wrongly narrowed α.
- This affects stages 2–4 the same way.

**Fix.**
1. **Stage 1.** ADR's job (pacing the switch) is done: B 500 performs on the official curve as on the DC curve, and α is not the limiting factor.
   - At gate 500, resume from `model_500.pt` with `XT_HW_ALPHA_PIN=1.0`: every robot on the official curve.
   - `adr.reconcile()` makes the restored ADR state follow the new cfg.
   - Nothing else changes.
2. **Stages 2–4: Algorithm 1 kept; only the performance measure becomes terrain-invariant.**
   - Kept: p_b 0.5, m 240, Δ, two buffers per dimension, widen / narrow rule.
   - 10 % of robots are reference robots: every dimension at nominal. Their success rate is kept per terrain level (exponentially weighted over ~100 episodes).
   - Each boundary episode is paired with the reference rate of its own terrain level. Buffer score: p̄ = Σ success / Σ reference, so 1.0 means "as good as the nominal plant on the same terrain".
   - Thresholds t_H 0.95 / t_L 0.80, the plan's original "0.95× / 0.80× nominal".

**Verification.** Unit tests for ratio scoring and for reconcile (pin, clip, no-op on an unchanged cfg); all 88 tests pass.

**Fix 1 applied 02:06.** `model_500.pt` was resumed with α pinned to 1 (unit `xt-hwcurve-pin`, run folder `2026-11-28_02-06-17_deploy_hwcurve_v1_pin`). Checked: iteration count continues at 501+, `xt_alpha` lo = hi = 1.0, the command curriculum was restored, `XT_HW_ALPHA_PIN=1.0` is in the process environment.

#### Incident: a duplicate run for ~2 min (02:05–02:07), my error, cleaned up

- **What happened.** I edited `outputs/runc/run_hw_watchdog.sh` while the first watchdog was still executing it. Bash reads a script as it runs, so when that watchdog's training was stopped it executed the edited file and started a second warm start from B 500 (old config) at 02:05:15, beside the pinned resume.
- **Cleanup.** I stopped the unit. Because it ran with `KillMode=process`, the child Python survived and had to be killed by PID. I deleted its run folder, so no gate can pick up its checkpoints.
- **Effect.** The pinned run shared the GPU for about 2 minutes. Its own state is unaffected.
- **Rule from now on:** never edit a script a live unit is running. Copy it to a new name and launch the copy.

#### Gate 500 (Stage 1): DEGRADED. Training paused at 02:12 (model_600) for diagnosis

Judged on the official curve against the current best; 48 seeds; report in `outputs/runc/gates/deploy_hwcurve_v1/report_500.txt`.

**Regressions:**
- **Yaw tracking error up in every yaw check:**

  | check | best | gate 500 |
  |---|---|---|
  | μ 0.4 | 0.14 | 0.20 |
  | μ 1 | 0.21 | 0.30 |
  | μ 1.6 (+1 / −1 rad/s) | 0.25 / 0.25 | 0.35 / 0.33 |
  | turn at 3 m/s | 0.15 | 0.20 (check lost) |

- **Leg power up 7–11 %:**

  | scenario | best | gate 500 |
  |---|---|---|
  | fwd 5 m/s | 276 W | 305 W |
  | top speed 0 kg | 308 W | 330 W |
  | top speed 10 kg | 358 W | 383 W |

  Calf speed p95 at 5.5 m/s: 1.04 → 1.20 (more over-drive, the opposite of the goal).
- **Falls and trips:** stop-go falls 0 → 3/48 (total 6 → 8 of 144); trips/min up; deeper height dips (minimum 0.24 → 0.16 m).
- **Lost audit checks:** fwd 3 m/s smoothness, fwd 3 m/s wheel lift.

**Better:**
- +0.1–0.2 m/s at every command;
- forward / sideways tracking much better (fwd 2 m/s error 0.071 → 0.006; vy 0.23 → 0.17);
- steering falls 2 → 1;
- audit 276 → 284.

**Diagnosis in progress.**

- **Early evidence:** the pinned run's model_600 (100 iterations on α = 1 only) has already reversed the power regression:

  | measure | best | model_600 |
  |---|---|---|
  | leg power, top speed 0 kg | 308 W | 293 W |
  | leg power, fwd 5 m/s | 276 W | 264 W |
  | calf speed p95 at 5.5 m/s | 1.04 | 0.97 |
  | yaw error, μ 1.6 | 0.25 | 0.23 |
  | yaw error, μ 0.4 / μ 1 | 0.14 / 0.21 | 0.17 / 0.26 (still worse) |

- **Hypothesis H1.** Over-drive comes from training on a MIX of motors (ADR α between 0 and 0.8): the policy learns to push hard enough for the weakest motor it might be driving, and on the full-strength curve that is over-drive. B 500 shows the same effect (trained on DC only). Training on the official curve alone recalibrates it.
- **Hypothesis H2.** The yaw loss is fine-tune drift in run B's env, not the curve. Standstill yaw uses the joints far below the speeds where the two curves differ, and B was picked at iteration 500 of 2500 because later checkpoints were worse.
- **Controlled runs** (each 500 iterations from B 500, 4096 robots, evaluated on the official curve):
  - E1: Ride env, DC law (tests H2);
  - E2a: official curve only, plant-law soft limit;
  - E2b: official curve only, DC-law soft limit (tests whether the soft-limit law drives power).

**Diagnosis results (02:55).** Each run is 500 iterations from B 500, evaluated on the official curve against the current best:

| | best (B 500 + hold 0.6) | E1: Ride env, DC law | E2a: official curve only | gate 500 (ADR α mix) |
|---|---|---|---|---|
| yaw error μ 0.4 / μ 1 / μ 1.6 | 0.14 / 0.21 / 0.25 | **0.20** (check lost) / 0.23 / 0.25 | **0.137** / 0.234 / 0.242 | 0.20 / 0.30 / 0.35 |
| turn at 3 m/s, yaw error | 0.15 | 0.16 | 0.21 | 0.20 |
| leg power, top speed 0 kg (audit) | 308 W | 307 W | **272 W** | 330 W |
| leg power at 5.5 m/s, 0 kg (probe) | 308 W | 307 W | **270 W** | 330 W |
| calf speed p95 at 5.5 m/s | 1.04 | 1.21 | 1.02 | 1.20 |
| flat vx at 5.5 command | 5.33 m/s | 5.45 m/s | 5.13 m/s | 5.29 m/s |
| audit | 276/307 | 264/287 (one scenario lost to the known `scene_flat.xml` race) | 280/307 | 284/307 |

**Conclusions.**
- **H2 confirmed: the yaw loss is fine-tune drift in run B's env, not the curve.** E1 never sees the new curve and still loses μ 0.4 yaw. E2a trains on the curve and keeps it (0.137).
- **H1 confirmed: the power and over-drive spike came from ADR's mixed-α phase.**
  - Trained on the official curve alone, the policy uses 12 % less leg power than the best, with calf over-drive back at the best's level.
  - The plant-law soft limit is therefore not what drove power. E2b (DC-law soft limit) was stopped as unnecessary.
- **Cost of E2a so far:** flat vx at the 5.5 command is 0.2 m/s lower (5.13 m/s), and turn-at-3 m/s yaw error is 0.21 (best 0.15). Both are watched at every gate.

**Fix 1b (03:00): the Stage 1 main line becomes E2a.**
- E2a = B 500 → official curve only (α pinned to 1 from iteration 0), plant-law soft limit, everything else run B's.
- It continues from E2a's model_500 (unit `xt-s1`, run tag `e2a_curve_plant`), with gates every 500 iterations through `xt-s1-gates`. The first gate is E2a model_500, with the full 48-seed Terrain.
- The original ADR-α run (`deploy_hwcurve_v1`) is retired: it carries the mixed-α over-drive.

#### Gate 500 of the E2a main line: DEGRADED on Terrain (03:05); diagnosis

**Gate result** (48 seeds, official curve):
- **Falls 6 → 22 of 144** (cruise 4 → 6, steer 2 → 5, stop-go 0 → 11).
- Trips/min 3.6 → 7.6; governor capped 64 % of the time.
- Better: faster through obstacles (cruise 3.55 → 3.81 m/s), less leg power.
- Lost checks: turn yaw at 3 m/s, joint smoothness in the yaw tests.

**Fall anatomy** (`outputs/runc/fall_analysis.py`):
- E2a: 16 of 22 are pitch-overs, mean speed 4.15 m/s 1.5 s before the fall (best: 3.75), all after a governor trip.
- 5 of the 11 stop-go falls come 0.5–1.7 s after the 5.5 → 1.5 command drop.

**Hypotheses tested:**
- **H3 "braking pitches it over": refuted.** On flat ground, braking from 5.5 m/s to 3 / 1.5 / 0 with 10 kg (`deploy_audit --brake`): E2a's peak nose-down is 0.03–0.06 rad vs the best's 0.06–0.10, with no falls and less wheel lift.
- **"The governor's command drop causes falls": refuted.** Without the governor E2a falls 39 / 144 (cruise 21, at 4.76 m/s mean). The governor prevents falls; E2a drives faster through obstacles than its obstacle skill supports.
- **Control: is it the curve at all?** E1 (500 more iterations of B's own training, DC law, no curve change), on the same 48 seeds and the official curve: **16 / 144 falls.** Re-training B 500 in its own env triples falls by itself. The ADR-mix run had 8.

**Leading explanation H4: the warm-start transient.**
- A warm start (and every `--resume`) puts all robots back on terrain row 0. Training log: mean row 1.1 at E2a's resume → ~6 after about 300 iterations.
- The optimizer also restarts.
- Obstacle skill erodes while the robots train on easy ground. B 500 itself was picked early (iteration 500) for the same reason.

**Test.** E2a gate 1000 (after ~200 iterations back on hard rows). If falls drop clearly, the dip is the transient: keep training and fix the curriculum reset for later stages. If not, the policy is trading safety for speed, and that needs a design fix.

#### Gate 1000 of the E2a line: DEGRADED (43 / 144 falls). Run stopped at 03:21; root cause found

**H4 (warm-start transient) refuted.** Falls rose from 22 at iteration 500 to 43 at 1000, after ~200 iterations back on hard rows.

**Checkpoint sweep** (E2a, 48 seeds, official curve):

| iteration | falls / 144 |
|---|---|
| 100 | 8 |
| 200 | 57 |
| 300 | 17 |
| 400 | 41 |
| 500 | 22 |
| 1000 | 43 |

Robustness in Terrain.py swings checkpoint to checkpoint ("lottery"). In our training simulator all of these fail equally rarely.

**Narrowing it down:**
- **H6 (missing motor / sensor DR): refuted.** With every Stage 2 DR dimension at its full limits in our sim, B 500 and E2a 1000 both fail ~1.7 % of episodes.
- **Physics gap: refuted.** Terrain.py switched to the training physics (5 ms, implicitfast, impratio 10) still gives E2a 200 41 falls vs the best's 8.
- **Terrain.py ablation** (E2a 200; remove one ingredient):

  | ingredient removed | falls (41 with everything) |
  |---|---|
  | **corner payload** | **0** |
  | per-wheel friction | 48 |
  | shoves | 48 |
  | motor DR | 34 |
  | delay | 40 |
  | sensor noise | 50 |

- **Payload components** (falls / 144):

  | variant | falls |
  |---|---|
  | full corner payload | 41 |
  | forward offset only | 34 |
  | lowered to +5 cm | 18 |
  | side offset only | 14 |
  | centred | 13 |
  | 5 kg | 10 |

  **The cause is the 10 kg forward-high corner payload** (Terrain.py at gamma 1 carries 10 kg at +7, +7, +14 cm in every run).
- **Contact replay** (`terrain_headless_contacts.py`): 36 of 43 falls start on boxes / plateaus, the same share as all contacts. Obstacle shapes are not the issue.
- **Reproduced in our simulator.** With every robot at a sustained 5.5 m/s on all terrain rows:

  | | episode fail rate | falls / robot-min | self-collisions / robot-min |
  |---|---|---|---|
  | B 500 | 6.6 % | 0.004 | 0.42 |
  | E2a 200 | 12.4 % | 0.035 | 0.85 |
  | B 500, corner payload | — | 0.029 | — |
  | E2a 200, corner payload | — | 0.047 | — |

  The weakness exists in training, but only in a regime that is a small slice of training: sustained top speed on hard rows, combined with a heavy forward-high payload.
- **Why it swings.** The training payload box (uniform α, COM ±4.5 cm in x / y, −3..+10 cm in z, 20 % zero) gives the problem statement's heavy corner payload to only **~1 % of robots**. The policy's behaviour there is barely trained, so it drifts freely between checkpoints.

**Fix 2: payload corner lane.** `domain_randomization.pseudo_inertia_corner_lane`, `XT_CORNER_LANE=0.3`.
- 30 % of payload draws become 8–12 kg at a random ±7 / ±7 cm corner, 10–16 cm up (Terrain.py's and the problem statement's case). The other draws and the 20 % zero-payload set are unchanged.
- Verified on the GPU: ~24 % of robots carry a corner payload at any time (was ~1 %).
- This is the only change. Stages 2–4 inherit it.

**Restart (04:30).** Stage 1 v3 (`xt-s1v3`, tag `s1_v3`):
- B 500 → official curve (α = 1) + corner lane;
- `stage_monitor.sh` screens every 100 iterations (24 seeds) and runs the full gate every 500 (48 seeds), with ≤ 12 sim workers;
- because of the checkpoint lottery, the Stage 1 result is chosen by the evaluation, not by the last iteration.

#### Fix 2 alone is not enough; fix 3 under test (05:00)

**Stage 1 v3 screens** (24 seeds; the best has 5 falls on the same seeds):

| iteration | falls / 72 |
|---|---|
| 100 | 7 |
| 200 | 11 |
| 300 | 41 |
| 400 | 17 |

Still swinging.

**v3 300 checks:**
- Terrain.py without the payload: 3 / 72 falls (39 with it). The payload is still the trigger.
- Our sim, every robot at 5.5 m/s on all rows with the corner payload: v3 300 fails **14.8 %** of episodes vs B 500's 7.2 %, despite now training on that exact case.

Exposure was not the missing piece.

**Root cause, one level deeper.** The reward has no cost on falling or self-colliding beyond the lost future reward. That is ≈ 21 units: ~10.5 reward/s at γ = 0.99 at 50 Hz ≈ 2 s.
- On the official curve the policy can stroke harder and earn more top-band tracking reward: +0.086 kernel × weight 4.06 ≈ +0.35 /s at 5.5 m/s, plus the progress term.
- The price is ≈ +0.0077 terminations / s in the hard regime (0.89 vs 0.43 per minute).
- So risk pays unless a termination costs about 45–90 units.
- B 500 was safer largely because the DC knee could not go that fast. Every fine-tune on the stronger motor therefore drifts toward the risky speed optimum, and where in that drift each checkpoint lands is the lottery.

**Fix 3 (candidate, controlled test):**
- `termination_penalty` = mjlab `is_terminated` (falls, self-collision, trunk contact; time-outs excluded), −60 units per event (dt-scaled weight −3000, `XT_TERM_PEN=60`).
- Run v4 = v3 + fix 3, from B 500, in parallel with v3 as the control (same seeds, same screens, `stage_monitor2.sh`).
- Adopt only if v4 is clearly and consistently below v3 and near the best on falls.

**05:17, v3 (corner lane only) rejected and stopped.** Screens: 100: 7, 200: 11, 300: 41, 400: 17 (/ 72); gate 500: **46 / 144**; then 600: 52, 700: 20, 800: 27 (/ 72). v4 (+ termination penalty) at 100 / 200 / 300: 4 / 22 / 7 (/ 72), mean 11 vs v3's 19.7 at the same iterations. Better on average, but still swinging, so v4 continues alone (full GPU) to its gate 500 before a decision. Also seen in v4: flat top speed up (5.32–5.49 m/s) and leg power up (320–374 W at 5.5 m/s vs the best's 308 W).

#### v4 (termination penalty) gate 500: DEGRADED, rejected (05:35)

- 19 / 144 falls (best 6).
- Yaw much worse: μ 0.4 error 0.14 → 0.24, turn 0.15 → 0.30.
- Leg power +20 %; 13 audit checks lost (hips near 0, idle-axis drift, contact forces).
- Top speed did rise (5.33 → 5.60 m/s).

The penalty moved the trade-off; it did not stop the drift.

**Pattern across every line:**
- At ~100 iterations every fine-tune is near the best on falls: E2a 8 / 144, v3 7 / 72, v4 4 / 72 (best 6 / 144, 5 / 72). Adapting to the curve is a small change.
- Beyond that, every line drifts into the risky regime of our training reward, whatever was changed.

#### Fix 4: reference-policy anchor (KL-to-reference PPO), under test

- `xterra_loco/mjlab/rl/anchored_ppo.py`: rsl_rl's own PPO update plus one term,
  β · mean(((μ − μ_ref) / σ_ref)²) on the visited states, with B 500 as the frozen reference.
  This is the KL-to-reference penalty used to fine-tune a pretrained policy without drift.
- The reward still changes behaviour where it pays enough (the new motor), but drift away from B 500's tested behaviour is no longer free.
- Two strengths in parallel, otherwise identical to v3 (official curve + corner lane), both from B 500, both screened every 100 iterations:
  - v5a: β = 0.1;
  - v5b: β = 1.0.
- In parallel, the three 100-iteration candidates (E2a 100, v3 100, v4 100) and the best are re-tested on **fresh seeds 248–295**, never used for selection.

**06:11, the anchor holds.** Screens, falls / 72 (24 seeds; the best has 5 on these seeds):

| | iteration 100 | 200 | 300 |
|---|---|---|---|
| v5a (β = 0.1) | 5 | 3 | **1** |
| v5b (β = 1.0) | 4 | 7 | 3 |

Unanchored lines at the same iterations swung between 4 and 41.

**v5a 300 vs the best:**

| | v5a 300 | best |
|---|---|---|
| yaw error μ 0.4 / 1 / 1.6 | 0.138 / 0.204 / 0.243 | 0.140 / 0.211 / 0.252 |
| turn at 3 m/s, yaw error | 0.167 | 0.153 |
| leg power at 5.5 m/s | 301 W | 308 W |
| cruise speed (Terrain) | 3.78 m/s | 3.55 m/s |
| flat top speed | 5.24 m/s | 5.33 m/s |

**Fresh seeds 248–295** (never used for selection), falls / 144: best 10, E2a 100: 13, v3 100: 15, v4 100: 10. The early checkpoints are confirmed to sit near the best; nothing was overfit to seeds 200–247.

Both anchored runs continue to their gate 500 (48 seeds), which decides the Stage 1 line.

#### Anchored gates 500 (06:33). v5a: IMPROVED, continues as the Stage 1 line. v5b: STALLED, stopped

| | best | v5a (β 0.1) | v5b (β 1.0) |
|---|---|---|---|
| falls / 144 | 6 | 7 (4 / 2 / 1) | 7 (1 / 4 / 2) |
| cruise speed through obstacles | 3.55 m/s | **3.95 m/s** | 3.52 m/s |
| flat top speed, 0 / 10 kg | 5.33 / 5.15 m/s | **5.39 / 5.25 m/s** | 5.24 m/s at 0 kg |
| audit | 276 | 280 | 279 |
| yaw error μ 0.4 / 1 / 1.6 / turn | 0.14 / 0.21 / 0.25 / 0.15 | 0.146 / 0.240 / 0.250 / 0.154 | 0.146 / 0.215 / 0.253 / 0.181 |
| leg power at 5.5 m/s, 0 / 10 kg | 308 / 352 W | 310 / 367 W | 302 W at 0 kg |

**v5a.**
- Falls level with the best (within noise; the best falls 10 / 144 on fresh seeds).
- Faster everywhere, and the first fine-tune to raise top speed above 5.33 m/s without losing stability.
- Regressions: μ 1 yaw error +0.03; trips / min 3.6 → 6.5 with faster recovery (stop-go back to speed 14.9 → 12.1 s); 10 kg power +4 %; one marginal lost check (yaw μ 1 front wheel 4.6 → 5.9 cm behind the hip).
- Not yet at full Stage 1 acceptance (falls ≤ best, no lost check, power not up). It keeps training under the rule; gates continue every 500 iterations.

**v5b.** Slower, with worse x / y / turn tracking and no gain anywhere. STALLED; stopped to give v5a the whole GPU.

#### v5a gate 1000 (07:05): STALLED #1 vs gate 500

- Falls 10 / 144 (3 / 4 / 3); best 6, gate 500 7.
- Yaw error μ 0.4 / 1 / 1.6 / turn: 0.151 / 0.245 / 0.285 / 0.193.
- Top speed 5.17 m/s (500: 5.39).
- Audit 285 (lost: fwd 3 m/s idle-axis yaw drift, turn self-clearance gap 1.9 cm).
- Power at 5.5 m/s 290 W (better).

Screens 600–900 were the best of any line: 3 / 1 / 3 / 3 falls out of 72 (the best has 5 on those seeds).

The line is stable but plateauing, and yaw error is creeping up slowly despite the anchor (β 0.1).

**Stage 1 selection:** the best, v5a 500, 600 and 700 on 96 seeds (200–295: the standard 48 plus the fresh 48), official curve, so the result is chosen on the evaluation. Training continues; a second consecutive stall at gate 1500 stops it.

#### Stage 1 ACCEPTED (07:55). Result: v5a iteration 700 (`outputs/runc/best_s1/`)

**Selection on 96 seeds** (200–295, 288 runs each, official curve):

| policy | falls / 288 | cruise / steer / stop-go speed (m/s) |
|---|---|---|
| best before (B 500 + hold 0.6) | 16 | 3.55 / 3.61 / 2.36 |
| v5a 500 | 20 | 3.99 / 3.72 / 2.70 |
| v5a 600 | 13 | 3.99 / 3.62 / 2.72 |
| **v5a 700** | **11** | **3.95 / 3.62 / 2.59** |

Gate 1500 (6 / 144, μ 0.4 yaw 0.115) was IMPROVED vs gate 1000, so the line never stalled twice. It was stopped because the selection had a clear winner and Stage 2 needs the GPU.

**v5a 700 vs the previous best, on the official curve:**
- Falls 11 vs 16 of 288 (−30 %).
- 11 % faster through obstacles.
- Standstill yaw error equal or better: 0.136 / 0.203 / 0.244 vs 0.140 / 0.211 / 0.252.
- Leg power 312 vs 308 W at 5.5 m/s.
- Audit 279 vs 276: one check lost, marginal (fwd 3 m/s hip p95 0.202 vs the 0.2 limit); four gained (onset wheel lift, lat 1 m/s drift, front wheel position in both μ 1.6 yaw tests).
- Costs: flat top speed 5.23 vs 5.33 m/s (Stage 4 is the speed stage); governor trips 6.9 vs 3.5 per minute at full throttle (it drives faster into obstacles yet falls less); turn yaw error 0.165 vs 0.153.

**The recipe that worked** (carried into every later stage):
- official curve only;
- corner payload lane (fix 2);
- anchor to the previous stage's result (fix 4, β 0.1);
- selection on the evaluation (96 seeds).

**Watch (official curve):**
`cd /home/team8914/interiit/xterra_high_speed_challenge && /home/team8914/miniconda3/envs/dhav/bin/python outputs/runc/terrain_view_xt2026.py --model /home/team8914/interiit/xterra_high_speed_challenge/outputs/runc/best_s1/export/final.pt --gamma 1.0`

**Terrain.py:**
`cd ~/interiit/xterra_ultimate_test && /home/team8914/miniconda3/envs/dhav/bin/python scripts/Terrain.py --model /home/team8914/interiit/xterra_high_speed_challenge/outputs/runc/best_s1/export/final.pt --gamma 1.0`

### Stage 2: DR on the official curve (`Deploy-HwDR`, tag `s2_v1`), launched 07:58

- Warm start and anchor reference: the Stage 1 result (β 0.1); corner lane 0.3; plant soft limit.
- ADR (Akkaya et al. 2019, Algorithm 1; p_b 0.5, m 240) over kp, kd, effort, motor noise, link mass, joint damping, wheel torsional / rolling friction and observation noise.
- Terrain-invariant scoring (fix 1): 10 % reference robots at nominal, t_H 0.95, t_L 0.80.
- Wheels on the evaluation contact model (condim 6).
- About 2.1 s per iteration.
- Monitor: screens every 100 iterations and gates every 500, judged against `best_s1`.

#### Stage 2 gate 500 (08:20): IMPROVED

Against the Stage 1 result, same 48 seeds:

| | Stage 1 result | Stage 2 at 500 |
|---|---|---|
| falls / 144 | 6 | 6 |
| yaw error μ 0.4 / 1 / 1.6 | 0.136 / 0.203 / 0.244 | **0.040 / 0.110 / 0.130** (three "tracks wz" checks gained) |
| flat top speed, 0 / 10 kg | 5.23 / 5.19 m/s | **5.44 / 5.36 m/s** |
| leg power at 5.5 m/s | 312 W | **288 W** |
| calf speed p95 at 5.5 m/s | 1.08 | 0.94 |
| cruise trips / min | 6.9 | **2.5** |
| stop-go back to speed after a trip | 11.1 s | **1.5 s** |
| vy tracking error | 0.22 | 0.15 |
| cruise speed through obstacles | 3.94 m/s | 3.31 m/s |
| turn at 3 m/s, yaw error | 0.165 | 0.26 |

Lost checks: idle-axis drift (fwd 2 m/s wz, lat 1 m/s vx), joint smoothness in the yaw tests, front wheel behind the hip in the 3 m/s turn.

**ADR state.** By iteration ~650 every dimension reached its full limit, at maximum ADR entropy:

| dimension | range reached |
|---|---|
| kp, kd | 0.75–1.25 |
| effort | 0.85–1.15 |
| motor noise | 0–8 % |
| link mass | ±8 % |
| joint damping | ±15 % |
| wheel torsional friction | 0.003–0.05 |
| wheel rolling friction | 0.001–0.025 |
| observation noise | 1–1.5× |

Boundary / reference success ratios stay at 0.89–1.02, above t_L 0.80, so the policy copes with the whole envelope.

**Extreme-DR evaluation.** Added `outputs/runc/extreme_eval_xt2026.py`: `xterra_ultimate_test`'s `eval_extreme_ps_200.py` (the problem statement's extreme DR: 10–14 kg corner payloads, gains / effort 0.75–1.25, flat / obstacle / uneven / step terrain, 0–7 m/s) run on the official curve. The patch goes into every spawned worker; `xterra_ultimate_test` is not modified. Stage 2 is judged on it in addition to the gates. Baselines are running for the old best, the Stage 1 result and Stage 2 500.

**Extreme-DR evaluation, official curve** (200 trials, seed 42, `outputs/runc/exp/extreme/`):

| policy | pass | falls | self-collisions | corner-load pass | vx error RMS | max mean vx | heading drift | COT |
|---|---|---|---|---|---|---|---|---|
| old best | 99.5 % | 0 % | 0.5 % | 98.3 % | 1.25 | 5.47 m/s | 10.4° | 0.87 |
| Stage 1 result | 100 % | 0 % | 0 % | 100 % | 1.17 | 5.48 m/s | 9.7° | 0.83 |
| Stage 2 at 500 | 100 % | 0 % | 0 % | 100 % | 1.34 | 5.27 m/s | 8.8° | **0.77** |

It barely separates the policies on survival.

#### Stage 2 gate 1000 (08:42): IMPROVED on stability, two regressions to watch

**Better:**
- **0 / 144 falls** (Stage 1 result 6). Screens at 700 and 900: 0 / 72.
- Yaw error μ 0.4 / 1 / 1.6 = 0.021 / 0.076 / 0.124.

**Worse:**
- Cruise speed through obstacles 3.16 m/s (Stage 1 result 3.94, old best 3.55): the policy is becoming cautious.
- Leg power at 5.5 m/s 328 W (+5 %).
- **Lost "no drift at zero command"** while standing with 10 kg (0.054 m/s), an explicit organiser requirement.
- Lost fwd 3 m/s "front wheels not behind hips", lat 1 m/s idle-axis drift, and turn-at-3 m/s yaw tracking (0.20).

**Plan.** If gate 1500 shows further obstacle-speed loss, or the standing drift persists, stop Stage 2 and select (96 seeds plus the standing-drift check) among the checkpoints that keep both.

#### Stage 2 gate 1500 (09:03): worse than gate 1000; Stage 2 stopped for selection

- Falls 6 / 144 (gate 1000: 0).
- Cruise speed 3.68 m/s (Stage 1 result 3.94).
- 9 checks lost vs the Stage 1 result: idle-axis drift at fwd 1 and 2 m/s and in the μ 0.4 yaw test; front wheel behind the hip, target smoothness and wheel lift at fwd 3 m/s; joint smoothness in both μ 1.6 yaw tests.
- Standing drift at zero command fails only at 1000 (0.054); it is 0.000–0.032 at every other checkpoint, so it is intermittent, not a trend.

Stage 2 peaked at 600–1100 (screens: 600: 2 / 72, 700: 0, 900: 0, 1100: 1). Training stopped.

**Selection:** iterations 600, 700, 900 and 1100 on 96 seeds (200–295, official curve). The Stage 1 result scored 11 / 288 on the same seeds.

#### Stage 2 ACCEPTED (09:36). Result: s2 iteration 700 (`outputs/runc/best_s2/`)

**Selection on 96 seeds** (200–295, 288 runs each, official curve):

| policy | falls / 288 | cruise / steer / stop-go (m/s) | cruise trips / min |
|---|---|---|---|
| Stage 1 result | 11 | 3.95 / 3.62 / 2.59 | 6.9 |
| s2 600 | 9 | 3.56 / 3.81 / 2.41 | 3.2 |
| **s2 700** | **5** | 3.78 / 3.80 / 2.48 | 5.3 |
| s2 900 | 5 | 3.49 / 3.82 / 2.38 | 3.3 |
| s2 1100 | 2 | 3.30 / 3.77 / 2.30 | 2.6 |

**s2 700 vs the Stage 1 result:**
- Falls 5 vs 11 / 288.
- Standstill yaw error 0.044 / 0.092 / 0.113 vs 0.136 / 0.203 / 0.244.
- Obstacle speed within 4 %; steer +5 %; flat top speed 5.34 / 5.23 m/s.
- Audit 283 vs 279. Gained 9: all three μ 1 / μ 1.6 "tracks wz", vy tracking both ways, onset / fwd 2 m/s smoothness, onset brake wheel lift, fwd 3 m/s hips.
- **Lost 5:** turn at 3 m/s "tracks wz" (0.165 → 0.243); onset 2 m/s **"no nosedive (accel)"** (0.044 → 0.113 rad) and accel wheel lift; lat 1 m/s hips; one yaw-test smoothness.
- The nosedive and turn-while-moving regressions are organiser items. Stage 4 must not make them worse.
- s2 1100 (2 falls) was not chosen: it is 16 % slower through obstacles.
- Standing drift at zero command passes (0.032).

**Watch:**
`cd /home/team8914/interiit/xterra_high_speed_challenge && /home/team8914/miniconda3/envs/dhav/bin/python outputs/runc/terrain_view_xt2026.py --model /home/team8914/interiit/xterra_high_speed_challenge/outputs/runc/best_s2/export/final.pt --gamma 1.0`

**Terrain.py:**
`cd ~/interiit/xterra_ultimate_test && /home/team8914/miniconda3/envs/dhav/bin/python scripts/Terrain.py --model /home/team8914/interiit/xterra_high_speed_challenge/outputs/runc/best_s2/export/final.pt --gamma 1.0`

### Stage 3: forces in any direction at any point (`Deploy-HwForces`, tag `s3_v1`), launched 09:44

- Warm start and anchor reference: s2 700.
- Stage 2's full DR ranges frozen (`outputs/runc/stage2_final_ranges.json`).
- Run B's base push replaced by `forces.omni_forces`, identical at nominal.
- ADR over push offset (0–1 × trunk box), push vertical (0–0.7), thigh / calf / wheel kicks (0–100 N) and sustained pulls (0–60 N).
- Bug fixed at launch: the event read every channel's cooldown from the cfg params, but only the push channel is set there. It now falls back to the documented defaults; re-verified on the GPU (kicks up to 97 N on leg bodies, finite).
- About 2.2 s per iteration.

#### Stage 3 gate 500 (10:06): regressions on Terrain; small force gain. Continued to gate 1000 as a deliberate test

**Against the Stage 2 result** (48 seeds):
- Falls 8 vs 1 / 144 (Stage 2's 96-seed rate is ~2.5 per 144).
- Turn-while-moving yaw error 0.355 vs 0.243.
- Cruise speed 3.43 vs 3.76 m/s; leg power +6–13 %; calf over-drive up.
- 8 checks lost: fwd 3 m/s wheel position / smoothness / wheel lift, vy tracking both ways, idle-axis drift (μ 0.4 yaw, turn), one yaw-test smoothness.
- Standstill yaw error better: 0.005 / 0.026 / 0.070.

**ADR:** all force dimensions at full limits by ~500, boundary / reference ratios 0.95–1.01.
- push offset 1.0 × trunk;
- push vertical 0.7;
- leg / wheel kicks 100 N;
- sustained pulls 60 N.

**Force benefit** (`force_sweep_hi.sh`: largest survived multiple of each force scenario, ×2–×6, official curve):

| scenario | Stage 2 result | s3 400 | s3 500 |
|---|---|---|---|
| wheel kick at 3 m/s | ×2 | ×3 | ×3 |
| wheel kick at 5 m/s | ×2 | ×3 | ×2 |
| yaw-torque push at 3 m/s | ×2 | fails at ×2 | ×2 |
| standing corner push | ×6 | ×6 | ×6 |
| downward corner push | ×5 | ×5 | ×5 |
| leg kick | ×6 | ×6 | ×6 |

The Stage 2 result was already robust to off-CoM, vertical and leg / wheel forces several times the problem statement's magnitudes, so Stage 3's gain is small (wheel kicks ×2 → ×3).

**Decision with reasoning.** Under the rule this gate is a regression. I let the run reach gate 1000 because ADR only reached the full force set at ~500. Stage 2 showed the same shape (mixed gate 500, best checkpoints 700–1000), and screen 400 had 0 / 72 falls.
- If gate 1000 has not recovered turn yaw and Terrain falls toward the Stage 2 result, Stage 3 is judged as costing more than it adds.
- In that case the Stage 2 result (which already survives these forces) goes into Stage 4, instead of accepting a worse policy.

#### Stage 3 gate 1000 (10:27): not recovered. Stage 3 REJECTED; the Stage 2 result is kept

- Turn-while-moving yaw error 0.376 (gate 500: 0.355; Stage 2 result: 0.243).
- Obstacle cruise speed 3.14 vs 3.76 m/s (−16 %).
- Falls 3 vs 1 / 144.
- x-tracking errors doubled (fwd 2 m/s 0.013 → 0.036).
- Lost: turn self-clearance 1.7 cm, turn idle-axis drift 0.152, fwd 3 m/s smoothness and wheel lift.
- Screen 800's speed probe returned a degenerate value (1 W at 3.07 m/s) and is excluded.

**Diagnosis.** Training against the forces made the policy defensive: slower, worse at tracking turns, more leg activity. The gain over the Stage 2 result is small: wheel kicks ×2 → ×3. The Stage 2 result already survives these forces without force training:

| force scenario | multiple of the problem-statement magnitude survived |
|---|---|
| standing corner push | ×6 (1500 N × 0.1 s) |
| downward corner push | ×5 |
| leg kick | ×6 |
| wheel kick | ×2 |
| yaw-torque push | ×2 |

Under the user's rules (no yaw loss; never accept a degraded policy), Stage 3's trade is not acceptable.

**Decision.**
- Stage 3 stopped.
- **The Stage 2 result remains the current best and is the Stage 4 starting point.**
- The extra force channels are frozen at nominal (`outputs/runc/stage3_final_ranges.json` = 0). Run B's base push remains.
- **Open question for the user:** if stronger force training is wanted, the levers are the force magnitudes (kicks 100 N and pulls 60 N were my assumption, beyond the problem statement's 250 N base push) and a yaw-tracking guard during Stage 3.

### Stage 4: speed on the official curve (`Deploy-HwSpeed`, tag `s4_v1`), launched 10:30

- Warm start and anchor reference: the Stage 2 result (β 0.1).
- Stage 2's DR frozen at full width; forces at nominal; corner lane 0.3; plant soft limit.
- Forward cap free to rise 5.5 → 7.0 m/s under run S's top-band rule: +0.25 m/s when the mean top-band error of 3 windows is < 0.20; demote above 0.30; floor 5.5.
- Yaw range ±1.5 rad/s, the 10 % turn lane and the lateral-acceleration envelope are unchanged.
- Monitor schedules: cruise55, stopgo, steer4 and **full9** (full throttle; each export clamps to its trained cap). Speed probe up to a 9 m/s command.
- **Guards at every gate:** losing any yaw / turn / push / stand check, or a worse nosedive, is DEGRADED, whatever the speed gain.

#### Stage 4 v1 gate 500 (10:57): the speed objective could not progress. Fix 5, restarted as v2 (11:10)

**Gate 500 vs the Stage 2 result:**
- Better:
  - turn-while-moving yaw back to 0.165 (from 0.243);
  - standstill yaw 0.009 / 0.035 / 0.020;
  - "no nosedive (accel)" passes again (0.083);
  - leg power −8 to −13 %;
  - trips / min down by two thirds.
- Worse: falls 11 vs 1 / 144; obstacle cruise 3.29 vs 3.76 m/s.
- **The cap never left 5.5 m/s.** Training top-band error was 0.52 against a 0.20 promote bar.

**Diagnosis.**
- Stage 2 env, best Stage 2 policy, 1024 robots, mean policy, top-band error:
  - all DR at nominal: **0.251**;
  - full DR: 0.304.
- Rolling-friction DR (up to 2 N·m drag per wheel) adds a little, but even at nominal the error is above 0.20.
- About 70 % of the grid is box-obstacle tiles; there the obstacles, not the cap, limit tracking. The Stage 2 policy deliberately drives obstacles more cautiously.
- So the fleet-wide promote rule can never fire, and Stage 4 was just more Stage-2 training with no speed objective.

**Fix 5.** `command_levels_tracking(x_band_terrain=...)`: the top-band statistic that promotes / demotes the cap is computed only over robots on flat and rough tiles, where the cap is the binding limit.
- Promote < 0.20, demote > 0.30, floor 5.5, ceiling 7.0 are unchanged.
- Obstacle-speed behaviour stays governed by the safety terms and the gates.
- Default behaviour of every other task is unchanged; 88 tests pass.

**Restart.** Stage 4 v2 (`s4_v2`) from the Stage 2 result (the best state), same guards; monitor with full9 and a 9 m/s probe.

#### Stage 4 v2 (11:25): cap still stuck. Fix 6, restarted as v3 (11:35)

- **Finding.** Even restricted to flat / rough tiles (fix 5), training's top-band error stayed 0.45–0.53. Every top-band robot also carries the full DR: heavy corner payloads, effort down to 0.85×, rolling-friction drag up to 2 N·m per wheel, and exploration noise. The statistic measured the DR, not whether the policy can go faster.
- **Fix 6.**
  - 20 % reference robots get **every** randomisation at nominal (`adr_sample(ref_all_nominal=True)`).
  - The cap's top-band statistic is computed on them only, on flat / rough tiles (`x_band_mask_attr="_xt_adr_ref"`).
  - Everyone else trains under full DR.
  - The question the cap curriculum answers is now "can the policy track a higher command under normal conditions".
- Restarted from the Stage 2 result as `s4_v3`. Speed probe extended to 6.0 / 6.5 / 9 m/s commands.

### Stage 5 (added at the user's request, 11:30): latency robustness 0–40 ms

**Motivation** (sensitivity sweep on the Stage 2 result; Terrain.py, official curve; 48 runs per condition):

| sensor-to-actuation delay | falls | 95 % CI | cruise speed |
|---|---|---|---|
| 0 ms | 0 / 48 | — | 3.82 m/s |
| 20 ms | 2 / 48 | — | — |
| 40 ms | 4 / 48 | — | 3.09 m/s |
| **60 ms** | **45 / 48** | 83–98 % | — |

Training modelled only 5–20 ms of **actuation** delay and no **sensor** delay.

**Built:**
- `adr.obs_delayed`: a per-robot ring buffer on the actor's gyro, gravity, joint-position and joint-velocity terms. History frames are built from the delayed values, as on hardware.
- ADR dimension `obs_delay_ticks`: 0 → 2 ticks (0–40 ms), Δ 0.5, relative scoring, reference robots at nominal.
- Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwLatency` = the Stage 4 env + delay.
- Verified on the GPU: with delay 2 the policy sees exactly the reading from 2 steps earlier; 88 tests pass.

**Plan.** Warm start from the Stage 4 result. Gates as before, plus the latency sweep (20 / 40 / 60 ms) on each candidate.

#### Flat speed above 5.5 m/s (11:45, user asked for at least 6 m/s)

Clamp lifted to 8 m/s; official curve; flat ground; no governor. Policies trained only up to 5.5:

| command (m/s) | Stage 2 result, 0 kg | Stage 2 result, 10 kg | Stage 1 result, 0 kg | Stage 1 result, 10 kg |
|---|---|---|---|---|
| 5.5 | 5.34 | 5.23 | 5.23 | 5.19 |
| 6.0 | **5.87** | 5.06 | 5.80 | 5.52 |
| 6.5 | 4.06 (gives up) | 3.74 | **6.01** | 5.49 |
| 7.0 | 3.70 | 3.40 | 4.25 | 3.94 |

- 6 m/s is physically reachable on the official curve with the current gait.
- Above the trained range the policy "gives up" (out-of-distribution).
- The calf runs at 1.21 × the DC no-load speed (≈ 11.5 rad/s) against the official curve's 12.15 rad/s zero-torque point: near the knee wall, as predicted (~6 m/s).

#### Fix 7: Stage 4 with a fixed 6.5 m/s cap (v4, 11:50)

- v3's promote rule (fix 6, reference robots) still read a top-band error of ~0.37. That statistic includes the acceleration ramp after every new command, so a 0.20 bar would hold the cap at 5.5 for a long time.
- Following run A / B practice (fixed cap = deployed clamp), Stage 4 now trains with the cap **fixed at 6.5 m/s** (`XT_SPEED_FIXED_CAP=6.5`).
- The promote rule existed to avoid commanding speeds the robot cannot reach (v7's give-up at 6.0 under the DC law). Under the official curve the reach is measured at 5.8–6.0 m/s for 6.0–6.5 commands.
- Unchanged: yaw ±1.5 rad/s, lateral-acceleration envelope, turn lane, Stage 2 DR, corner lane, anchor to the Stage 2 result.
- Gates probe 6.0 / 6.5 / 9 m/s commands and run full9 on Terrain.
- **Target: flat ≥ 6.0 m/s** with falls, yaw (incl. turn-while-moving) and nosedive no worse than the Stage 2 result.

#### Sim-to-real gap sensitivity sweep, complete (11:52)

Stage 2 result; Terrain.py gamma 1; official curve; 16 seeds × 3 schedules = 48 runs per condition; Wilson 95 % CI. `outputs/runc/sens_report.py outputs/runc/exp/sens/best_s2`.

| PDF gap | condition | falls / 48 | 95 % CI | cruise speed (m/s) | verdict |
|---|---|---|---|---|---|
| — | baseline | 0 | 0–7 % | 3.82 | — |
| D | loop latency 20 ms | 2 | 1–14 % | 3.55 | no significant change |
| D | loop latency 40 ms | 4 | 3–20 % | 3.09 | no significant change in falls (speed −19 %) |
| D | **loop latency 60 ms** | **45** | **83–98 %** | 2.56 | **SENSITIVE → Stage 5** |
| D | IMU low-pass τ 20 / 50 / 100 ms | 3 / 0 / 5 | — | 3.86 / 3.79 / 3.55 | no significant change |
| H | encoder bias ±0.03 / ±0.05 rad | 0 / 1 | — | 3.85 / 3.74 | no significant change; the ±0.015 training range is sufficient, **no training change** |
| H | sensor noise 1.0 / 1.5 / 2.5× | 1 / 2 / 0 | — | 3.70 / 3.71 / 3.53 | no significant change |
| A / F | effort on legs + wheels 0.85 / 0.70 | 0 / 2 | — | 3.65 / 3.43 | no significant change |
| B | PD gains 0.75× / 1.25× | 1 / 2 | — | 3.07 / 3.98 | no significant change in falls (0.75× gains: −20 % speed) |
| G | contact solref 0.005 / 0.02, soft solimp | 0 / 0 / 0 | — | 3.82 | identical to baseline to 2 decimals: **inconclusive**, the in-process patch probably did not reach the contacts |
| E | raw policy (no governor) | 1 | 0–11 % | 3.93 | no significant change (fewer trips, faster) |

Only loop latency has a cliff. Stage 5 trains 0–40 ms.

#### Stage 4 v4 (fixed 6.5 cap): screens 100–300 (11:53)

- Falls 4 / 0 / 1 of 72.
- Standstill yaw error 0.009–0.014 / 0.033–0.060 / 0.044–0.094.
- Flat speed at a 6.0 command (0 kg): 4.21 → **6.30** → 5.79 m/s.
- Still open: 10 kg at a 6.0 command gives up (3.6–3.9 m/s); a 6.5 command gives up at either load; turn-while-moving yaw swings 0.21–0.39.
- Judged at gate 500.

#### Stage 4 v4 → v5 (12:06): commands up to 8 m/s (user request)

**v4 probes** (flat, official curve):

| command (m/s) | iteration 400, 0 / 10 kg | iteration 500, 0 / 10 kg |
|---|---|---|
| 6.0 | 5.91 / 5.16 | 4.61 / 3.95 |
| 6.5 and 9.0 (clamped to 6.5) | 3.9 / 3.8 (gives up) | 3.9 / 3.6 (gives up) |

- The give-up above ~6.2 m/s command reproduces v7's failure at its own cap. Commands the policy cannot quite reach end in risky strokes in training, so it learns to fall back to safe rolling.
- The knee wall (calf ≈ 11.5 of 12.15 rad/s at 6 m/s) means flat speed physically tops out near 6–6.3 m/s with this gait.

**User request.** Train commands up to 8 m/s so the robot keeps giving its maximum instead of slowing down at high commands.

**v5:**
- Fixed cap 8.0 m/s.
- Warm start: v4 iteration 400 (best speed checkpoint: 5.91 / 5.16 m/s at a 6.0 command, 2 / 72 falls).
- Anchor: still the Stage 2 result.
- Unreachable commands keep a gradient: the progress reward is linear up to the command, and speed-scaled tracking weight grows with the command (6.6× at 8 m/s).
- Gates probe 5.5–9 m/s commands.

**Safety net at deployment.** The exported command clamp is set to the highest command at which the selected policy is measured not to slow down, so joystick commands above it never reach the policy as an unreachable target.

#### "Forward-backward jitter" in Terrain.py: investigated, no Terrain.py bug, it is the leg stroke (12:30)

**User's observation.** The robot appears to vibrate fore and aft in Terrain.py's viewer but not in `sim2sim_mujoco_dhav1w.py --viewer`.

**Measured** (best_s2 export, official curve unless noted):
- **Same physics in both programs.** Flat ground:

  | program | command | speed | body speed ripple | base height | pitch |
  |---|---|---|---|---|---|
  | sim2sim (`ultimate_test` copy, DC law) | 6.0 | 5.35 m/s | 0.029 m/s at 6.7 Hz | ±0.5 cm | ±0.4° |
  | Terrain.py | 5 m/s | 4.84 m/s | 0.037 m/s at 6.4 Hz | — | — |

  Anything above 3.44 m/s requires leg strokes, in both programs.
- **Leg swing** (2 kHz physics logs): thigh ±18°, calf ±20° at 3.2 Hz. Identical under the DC law and the official curve.
- **Not high-frequency chatter.** Above 25 Hz there is only ~10–20 % of the motion amplitude.
- **Not the camera target.** Terrain.py uses MuJoCo's `mjCAMERA_TRACKING` on the base, which follows the whole-robot COM. That target moves only 0.6 cm (flat) / 1.7 cm (gamma 1) peak-to-peak relative to the body.
- **Not frame pacing.** Terrain.py's own sync / sleep logic, measured with a stand-in viewer: real-time factor 1.00, frames 16.7 ± 0.7 ms apart in both wall and sim time. A trial "uniform sim-time" gating made it worse (33 ms frames) and was removed.

**Cause of the visual difference.** Viewpoint.
- Terrain.py: close camera (3.2 m) diagonally in front (azimuth 135°), where the fore-aft stroke is in full view.
- sim2sim on flat ground: its auto chase cam switches to a close chase from directly **behind**, where the same stroke is foreshortened along the line of sight.

Rendered from the same sim2sim run: `outputs/runc/videos/sim2sim_side.mp4` (side camera, stroke clearly visible) and `outputs/runc/videos/sim2sim_behind.mp4` (default camera, stroke hidden).

**Conclusion.** Nothing to fix in Terrain.py; `xterra_ultimate_test` was not modified. The stroke is the policy's gait above the wheel limit and will exist on hardware. If it must be reduced, it is a policy change (a smoother / lower-frequency stroke above 3.44 m/s, or a speed cap near 3.4 m/s), which trades speed.

#### Speed headroom per checkpoint (clamp sweep)

`outputs/runc/clamp_sweep.sh`: flat, full throttle, official curve, export clamp C.

| clamp | best_s2, 0 / 10 kg (m/s) | s4 v4 400, 0 / 10 kg (m/s) |
|---|---|---|
| 5.50 | 5.36 / 5.23 | 5.60 / 5.40 |
| 5.75 | 5.61 / 5.34 | **5.78 / 5.56** |
| 6.00 | 5.82 / **5.02** (10 kg slows down) | 5.72 / 5.23 |
| ≥ 6.25 | both slow down (≤ 5.0 / ≤ 4.0) | both slow down |

**Highest clamp without slowing down: 5.75 m/s** for both. Goal: raise this while keeping robustness.

#### Stage 5 (latency): built so a SHORTER real delay stays as robust as now (user requirement)

- The delay is randomised per robot per episode over 0–40 ms; it is never fixed at the maximum.
- About 40 % of robots see **zero delay** at any time (20 % reference robots at 0, plus the zero bin of U(0, max)).
- ADR widens the range only while robots at the widest delay match the zero-delay reference robots, and narrows it otherwise.
- **Acceptance is checked at 0, 20, 40 and 60 ms.** The 0 ms results (falls, speed, yaw, turn, nosedive) must be no worse than the Stage 4 result, while 40–60 ms improve.

#### Stage 4 v5 (commands up to 8 m/s): DEGRADED, stopped at ~550 (12:33). Fix 8: cap at the reachable speed + deployment clamp

**Flat speed, official curve** (m/s):

| iteration | 6 cmd, 0 / 10 kg | 8 cmd, 0 / 10 kg | cruise through obstacles |
|---|---|---|---|
| 100 | 5.89 / 5.47 | 3.37 / 3.26 | 3.74 |
| 200 | 4.55 / 3.69 | 3.03 / 2.95 | 3.16 |
| 300 | 3.99 / 3.44 | 2.78 / 1.43 | 3.07 |
| 400 | 5.73 / 3.68 | 2.92 / 2.80 | — |

Screen falls 1–4 / 72 (best 0). The give-up got stronger with unreachable commands.

**Diagnosis (reward).** At commands far above the reachable ~6 m/s:
- the exp tracking kernel (σ 0.5) is ≈ 0 even at 6 m/s;
- the stroke-headroom target (command − 3 m/s) is unreachable;
- only the progress term pays: +0.75 / s for going 3 → 6 m/s at an 8 cmd, which is smaller than the cost of stroking at speed (ride-attitude, soft-torque, power and contact-force penalties, plus termination risk).

Rolling at ~3 m/s is therefore the reward-optimal answer to an unreachable command. Training on more of them teaches more give-up (v7's failure).

**Fix 8.**
1. Train with the cap at the **reachable** speed, 6.0 m/s (v4 400 reaches 5.7–5.9 m/s at 6.0 with 0 kg), so every training command is achievable and the tracking reward pays. Run `s4_v6`, warm start v4 400, anchor = Stage 2 result.
2. "No slowdown at high commands" is delivered by the **export clamp**: set to the highest command the selected policy tracks without slowing (`clamp_sweep.sh`, 0 and 10 kg). Any higher joystick command (8, 9 m/s) is clamped to it, so the robot never receives a target it gives up on.

Selection maximises the clamp subject to robustness no worse than the Stage 2 result (96-seed falls, yaw incl. turns, nosedive, audit).

#### Fix 9 (user's idea, 12:40): a ~10 % high-speed lane, tested A/B against v6

- **User's observation.** Letting ~10 % of robots practise at high speed while the rest train at normal speeds stops the speed from dropping at high commands.
- **Implementation.** Generalises the existing probe lane (`commands.py`): `probe_axes=(0,)`, `probe_positive_x=True`.
  - `XT_HS_LANE` of eligible robots (standing / at-cap excluded) get a forward command U(cap, `XT_HS_MAX`).
  - They train normally and are excluded from the band statistics.
  - Verified in a built env: lane robots reach commands up to 8.00 m/s, ~6.5 % of the fleet at a 0.10 setting, so v7 uses 0.15 (~10 %).
- **A/B**, same warm start (v4 400), same anchor (Stage 2 result), cap 6.0, same monitor:
  - `s4_v6`: no lane (control);
  - `s4_v7`: 15 % lane at 6–8 m/s.
- **Judged on:** speed at 6.25–9 commands (no give-up), the highest non-slowing clamp, and robustness vs the Stage 2 result.

#### Stage 4 v6 gate 500: DEGRADED, stopped (13:25). v7 stopped on the user's instruction (~13:45)

- **v6 gate 500 vs the Stage 2 result:**
  - falls 7 vs 1 / 144;
  - top speed with 10 kg 3.69 vs 5.15 m/s (gives up);
  - turn yaw error 0.388 vs 0.243;
  - obstacle cruise 3.08 vs 3.76 m/s.
- **Both v6 and v7 show the 10 kg give-up at 6 m/s commands.** This happens even though 6 m/s is reachable with 0 kg, so fix 8's reasoning (reachable cap) was incomplete.
  - Leading hypothesis: the 30 % corner-payload robots cannot reach the cap. Not measured yet.
- **v7 (15 % lane at 6–8 m/s)** was stopped at ~1300 iterations (screens up to 700) on the user's instruction: do not chase 8 m/s; stability must not degrade; diagnose before any new run.
- No Stage 4 result is accepted. The best speed candidate (v4 400) is not yet validated on 96 seeds.
- Next: a diagnosis done the way the user specifies.

### Stage 4 diagnosis (user-directed, 14:00 onwards). No training until the user reviews it

**User's instructions.**
- Re-reason fix 5: tests include any terrain, so box obstacles must stay and their error must come down.
- Re-reason fix 6.
- Find the actual cause of the speed limit on the best checkpoint.
- Research solutions, with validation that the changes help.
- Raise speed slowly, with no degradation.

**Fix 5 / 6 facts.**
- Fix 5 never removed boxes from *training*: robots still train on 10 % flat, 20 % rough and 70 % box tiles. Fix 5 only changed which robots' error decides whether the cap rises.
- Since fix 7 the cap is fixed, so fixes 5 and 6 are inactive.

**Finding 1: flat-ground stroke limit** (clamp-sweep logs, official curve). At 5.75–6.0 m/s:
- The wheels are always at their torque limit (≈ 39 rad/s, ≈ 3.44 m/s). Everything above that speed is leg stroke.
- The rear calves run at 1.20–1.25 × the DC no-load speed (≈ 11.4–11.9 rad/s, against the official curve's zero-torque point of 12.15 rad/s), torque-saturated 13–21 % of the time. That is the knee wall.
- At commands ≥ 6.25 the policy **stops stroking**: thigh amplitude 0.4 → 0.2 rad, calf speed 1.2 → 0.7 × no-load, no saturation, speed 3.7–4.0 m/s. It is a choice (a mode switch), not a physical failure.

**Finding 2: the training reward pays for giving up** (`outputs/runc/reward_breakdown.py`, a counterfactual: the same env command, the policy sees a clamped command (stroke) or a high one (roll)).
- v4 400, command 6.5, 10 kg, nominal DR, flat: **stroke 5.12 m/s earns 9.17 / s; roll 3.50 m/s earns 9.78 / s.**
- Stroke gains +1.06 / s from speed terms (progress +0.50, x-tracking +0.56) but pays −1.67 / s in penalties.
  - soft_torque_limit −0.72 is the largest;
  - then joint_acc −0.15, action_rate −0.14, ang-vel-z tracking −0.16, cg_rate −0.10, smoothness −0.10, diagonal_pair −0.10, torques −0.07.
- Full matrix (both checkpoints, commands 5.5–6.5, 0 / 10 kg, plus training conditions): `outputs/runc/exp/rbd/matrix3`, table via `rbd_table.py`.

**Finding 3: on the Terrain.py obstacle course the policy, not the cap, limits speed** (best_s2, cruise55, 24 seeds; `outputs/runc/terrain_speed_budget.py`).

| condition | at speed | governor-capped | slow, governor open | mean speed |
|---|---|---|---|---|
| with governor | 30 % | 39 % | 31 % | 3.89 m/s |
| without governor | 40 % (at 4.9 m/s) | — | **60 % (at 3.47 m/s, the wheel-only speed)** | 4.00 m/s, 0 / 24 falls |

- Without the governor, long stretches stay at 2.5–3.4 m/s with no trip.
- v4 400 (faster on flat) is slower here: 52 % slow.
- **Speed on obstacles (3.9 vs a 5.5 command) is the biggest user-visible speed gap; flat top speed is near the stroke limit.**
- Box-tile counterfactual (is slowing on boxes reward-optimal?): `outputs/runc/exp/rbd/box`.

#### Diagnosis results (15:00)

**Stroke vs roll, flat** (`outputs/runc/exp/rbd/matrix3`, `rbd_table.py`). Training reward per second, stroke minus roll; mean policy, nominal DR.

| command | best_s2, 0 kg | best_s2, 10 kg | v4 400, 0 kg | v4 400, 10 kg |
|---|---|---|---|---|
| 5.5 | +4.41 | +3.19 | +3.61 | +2.92 |
| 6.0 | +3.44 | +0.76 | +2.70 | +0.34 |
| 6.25 | +1.60 | **−0.24** | +2.52 | **−0.22** |
| 6.5 | +0.29 | **−0.67** | +1.23 | **−0.65** |

- **Training conditions** (full DR, training payloads, training terrain): +0.07 / −0.41 (best_s2) and −0.00 / −0.13 (v4) at commands 6.0 / 6.5.
- The stroke's advantage shrinks to zero or below exactly where commands are out of reach (10 kg, ≥ 6 m/s, training terrain). That is where v4–v7 learned to give up.

**Box tiles, command 5.5** (`outputs/runc/exp/rbd/box`, forced speed via the policy's command input):

| | forced 3.4 m/s (roll) | forced 4.2–4.3 m/s | own choice |
|---|---|---|---|
| best_s2, 0 kg | 9.48 | **9.29** | 10.94 (4.71 m/s) |
| best_s2, 10 kg | 9.28 | **8.92** | 9.59 (3.86 m/s) |
| v4 400, 10 kg | 9.26 | **8.83** | 9.51 (3.74 m/s) |

**Root cause: the forward reward has a valley.** Going from the roll speed (~3.4 m/s) to ~4.3 m/s *lowers* the training reward on boxes and under training conditions.
- The x-tracking kernel exp(−e²/0.25) pays nothing until about 0.7 m/s from the command.
- The normalised progress term pays only 2 / cmd ≈ 0.36 per m/s.
- Stroking costs 0.5–1.0 per m/s: soft-torque-limit, joint-acceleration, action-rate, cg-rate and smoothness penalties.
- So whenever the command is out of reach (boxes, 10 kg, commands above ~6), the reward-optimal answer is to roll at the wheel limit.
- This explains all three findings:
  - give-up at high commands;
  - give-up with 10 kg at 6.0;
  - 60 % of Terrain.py obstacle time at 3.47 m/s.

**Failure cost of speed** (terminations per robot-minute, mostly self-collision, in the box / training cells):
- 0.00–0.18 at every speed, with no consistent rise with speed.
- Exception: best_s2 on boxes with 0 kg, 0.02 at 3.4–4.3 m/s → 0.18 at 4.7 m/s.
- A real but small risk that the gates must watch (self-collision on boxes).

**Candidate fixes, validated offline** (`outputs/runc/rbd_rescore.py`): the measured behaviours re-scored under each candidate. Requirements:
- (a) stroke ≥ roll in every flat cell;
- (b) reward rises with speed on boxes and under training conditions (no valley);
- (c) small and bounded, active only above the wheel limit.

| candidate | (a) | (b) | notes |
|---|---|---|---|
| current | fails at 6.25–6.5 / 10 kg | fails in all 8 box / training cells | — |
| progress weight ×2 | fails | fails 4 / 8 | — |
| progress weight ×3, or unnormalised progress 1.0 / (m/s) | pass | pass | Extreme Parkour form; adds +3 to +5.5 / s at **every** forward command (+40 % of the total reward): large shift of the reward balance at low speed too |
| wide x kernel exp(−e²/1.5²), weight 1 | fails | fails | — |
| wide x kernel σ 2.0, weight 2 | pass (min margin +0.13) | pass | thin margin |
| **wide x kernel σ 2.0, weight 3, only for commands > 3.44 m/s** | **pass (min +0.52)** | **pass** | bounded (≤ +3 / s); zero change below the wheel limit; at the command it adds a constant, so the optimum at reachable commands is unchanged |

**Proposed plan (not started; for the user's review).**
1. **Fix 10 (reward).** Add the gated wide kernel (σ 2.0, weight 3, commands > 3.44 m/s). This is the only change from the best_s2 setup. Rationale:
   - It gives a gradient across the valley;
   - it keeps the narrow kernel's precision at the command;
   - the speed-scaled tracking (Spot / Hound practice) and the progress term (Extreme Parkour) are unchanged.
2. **Fix 5 revised.**
   - Boxes stay 70 % of training (they always were).
   - The cap no longer rises on a flat / rough-only statistic: it rises only after a gate that includes the obstacle-course metrics. Obstacle-course speed, at-speed share, self-collisions on boxes and the box-tile reward test are required no worse than best_s2.
   - Per-terrain tracking error is logged in training, so the box error is visible every iteration.
3. **Fix 6 revised.**
   - The reference robots were only needed for a promotion statistic that no longer drives the cap.
   - Reference fraction back to Stage 2's 0.1, so the training distribution is exactly the one that produced best_s2.
   - The 10 kg cases are judged in the gates (speed probe, clamp sweep, Terrain gamma 1).
4. **Slow increase.** Warm start and anchor = best_s2 (β 0.1). Rules for every phase:
   - At least 500 iterations per phase, with a full gate.
   - DEGRADED → revert to the phase start; STALLED twice → stop.
   - Phases:
     - **phase 1:** cap 5.5 (best_s2's own), reward fix only. Target: obstacle-course speed up (best_s2 3.89 m/s, at-speed share 30 %), 10 kg flat speed at 5.5 no lower, robustness no worse.
     - **phase 2:** cap 5.75.
     - **phase 3:** cap 6.0.
   - Stop at the last phase that passes; deploy clamp = that cap.
5. **Governor.** Unchanged in training. Re-evaluate raw vs governed after phase 1: the governor caps 39 % of obstacle time, but the raw policy is slow there anyway.
6. **Limits of the offline validation.** It scores behaviours the current policies already produce. It cannot predict new behaviours training may find (e.g. speed bought with more self-collisions), so the gates remain the judge.

#### Stage 4 phase 1 launched (user approved, ~16:05): `s4_p1`

**Code:**
- `deploy_terms.wide_x_kernel_value` / `track_lin_vel_x_wide_gated` (fix 10). Enabled by `XT_WIDE_KX=2.0,3.0`.
- `terrain_tracking_log`, a curriculum-slot logger (fix 5 revised): per terrain group (flat / rough / boxes), forward shortfall and vx / cmd for robots commanded above 3.44 m/s. Enabled by `XT_TERRAIN_LOG=1`.
- Unit test added: 89 tests pass.
- Built-env sanity (`outputs/runc/check_fix10.py`): the term pays 0 at commands ≤ 3.44 m/s and ≤ 1 above; the logger returns finite values on every terrain group.

**Run settings:**
- Warm start and anchor: best_s2 (`model_700`, β 0.1).
- Cap fixed at **5.5** (unchanged from best_s2). Reference fraction 0.1 (as Stage 2).
- Corner lane 0.3; plant soft limit; no high-speed lane.
- Stage 2 DR frozen; forces nominal.
- MAX_ITER 1501.

**Monitor:** `stage_monitor4.sh`. Screens every 100 iterations, full gate at 500 / 1000 / 1500. Each screen adds the obstacle-course speed budget; best_s2 reference: mean 3.89 m/s, at speed 29.8 %.

**Phase 1 pass criteria vs best_s2.** Better: obstacle-course speed or at-speed share. Not worse:
- falls;
- yaw incl. turn-while-moving;
- nosedive;
- push;
- 10 kg flat speed at 5.5;
- self-collisions on boxes.

#### Phase 1 gate 500 (~16:55): speed up, falls up → DEGRADED, stopped at iteration ~700

**Better than best_s2:**
- obstacle cruise 3.76 → **4.02 m/s** (+7 %); at-speed share 30 → 34 %;
- steer 3.81 → 3.87 m/s; stop-go 2.47 → 2.67 m/s;
- 10 kg top speed 5.15 → 5.27 m/s;
- standstill yaw error 0.044 / 0.092 → 0.005 / 0.052;
- nosedive check passes again;
- vx tracking at 1 and 3 m/s better.

**Worse:**
- **falls 8 vs 1 / 144** (screens 100–400: 4 / 3 / 1 / 4 of 72, vs 0);
- leg power +5–7 %;
- yaw μ 1.6 (−1) 0.111 → 0.133; turn 0.243 → 0.254;
- lost: smooth targets at 2–3 m/s, "legs quiet" at 3 m/s.

Note: `full9` at a 5.5 clamp is an exact replay of `cruise55`, so one fall is counted twice: 7 unique falls / 120 unique runs.

**Fall anatomy** (`fall_analysis.py`).
- 6 of the 7 unique falls are sudden **rolls, all to the same side** (−1.2 to −1.4 rad, roll rate up to 7–11 rad/s), within ~0.4 s, while driving nearly straight at 3.4–5 m/s over obstacles. Terrain.py's 10 kg payload is fixed at the front-left corner.
- The control line without fix 10 (v1, same env) fell 11 / 144, mostly by nosedives.
- Conclusion: fix 10 did what it was designed to do (drive faster on obstacles). Rolling slowly at the wheel limit had been protecting the robot from the corner-payload rollover at speed.
- This is Stage 1's "risk pays" finding again: falling costs only ≈ 2 s of discounted reward (γ = 0.99).

**Next.**
- Fresh-seed check (seeds 300–395, never used for selection; 288 runs per model) of best_s2, p1 300, p1 500 and p1 600: `outputs/runc/exp/fresh96_p1`.
- Then propose a fix for review. No new training.

### Speed ≥ 6 m/s without losing stability: physics analysis, research, plan (user request, ~17:00)

#### Physics of the speed limit

**Robot** (MJCF): 22.9 kg (base 8.08 kg); thigh 0.25 m; calf to axle 0.221 m; wheel radius 0.086 m; track 0.40 m; wheelbase 0.45 m. Terrain.py gamma 1 adds 10 kg at (+7, +7, +14) cm.

1. **Wheels.** Saturated above ~39 rad/s (≈ 3.4 m/s). Above that, body speed = hub ground speed + rearward leg sweep. At 6 m/s the stance sweep must be ≥ 2.6 m/s relative to the body.
2. **The motors are not the limit; the gait is** (`outputs/runc/stroke_kinematics.py`). A *level* rearward sweep of 2.6–3.0 m/s at the nominal stance needs:
   - thigh 5–8.6 rad/s (21–35 % of the official curve's 24.3 rad/s, full 38.7 N·m plateau);
   - calf 0.3–4.7 rad/s (≤ 38 % of 12.15 rad/s).
   The thigh is the efficient stroke actuator: ~0.355 m of hub travel per rad, vs 0.16–0.19 for the calf.
3. **What the current gait actually does** (`outputs/runc/stroke_phase.py`; best_s2, flat, 5.82 m/s, 0 kg):
   - **Rear calves above 90 % of the zero-torque speed in 17–25 % of samples, both on the ground and lifted.** Front calves 0 %.
   - Rear calves put ~90 W per leg into the *lifted* recovery swing (thighs ~5 W).
   - Thighs peak at only 7–11.5 rad/s.
   - The ceiling (~5.8–5.9 m/s at 0 kg, ~5.0–5.3 at 10 kg) is set by how this gait uses the rear knee for recovery and touchdown, not by available torque. A thigh-driven, low-clearance stroke has the physical room for ≥ 6 m/s, including with payload.
4. **Ground contact collapses at speed** (`outputs/runc/shove_test.py`). The contact sensor reads the last substep, so absolute counts are low, but the comparison is clear:
   - rolling at 2 m/s on flat ground: 3–4 wheels down 59 % of the time;
   - stroking at 5.2 m/s: **0 % with 3–4 wheels down, 23 % with none.**
   - On box tiles, failure risk within 2 s while stroking depends on contact: **0 wheels down 23–24 %, 1 wheel 10–12 %, 2 wheels 8–11 %, 3 wheels 0–2 %.** Rolling shows no such dependence (~8 %).
   - The airborne phases of the stroke are when the robot is vulnerable.
5. **Terrain.py trigger.**
   - 5 of phase 1's 7 rollovers start 0.06–0.96 s after Terrain.py's periodic 250 N / 0.1 s lateral shove (every 6 s from t = 5 s). By chance about 1.2 of 7 would; p ≈ 0.002.
   - In our sim, the same shove on a flat plane caused **0 / 1024** failures at 5.2 m/s with 10 kg. On box tiles it did not change the failure rate.
   - So the rollover needs shove + payload + Terrain.py's rough ground and obstacles together. Ablation running: `outputs/runc/exp/ablate_push`.
   - Training already contains this shove: run B's 50–300 N, 0.08–0.12 s, 70 % lateral.
6. **Reward facts tied to the above:**
   - **(a) The speed valley** (fixed by fix 10).
   - **(b) `diagonal_pair_gait` (weight 1.2, above 3.44 m/s) pays only when exactly one diagonal pair touches and the other pair is airborne.** For a wheel-legged robot it directly rewards having two wheels in the air at speed. Hound designed it for feet, where an airborne pair is unavoidable.
   - **(c) Falls cost only ≈ 2 s of discounted reward** (γ 0.99 at 50 Hz; Stage 1 finding). Any reward for speed therefore buys risk unless the fall price rises with it.

#### Research (verified from the papers' text)

- **Hound, Shin et al. 2023, arXiv 2312.17507** (45 kg quadruped, 6.5 m/s):
  - The motor operating region is imposed by hard torque clipping. We already have this: the official-curve plant. Without it the robot fell at 5 m/s.
  - Tracking kernel exp(−‖e‖²), i.e. **σ = 1 m/s (ours: 0.5)**, weight 6. The weights are "gradually increased" at high speed because torque / speed penalties make the robot abandon tracking. This is the same failure as our valley.
  - Forward command widened U(−0.3, 1.5) → U(−1.4, 7.0) over training. 25 % of episodes start from the previous final state.
  - The gait reward exists because power was biased to one side, so one motor's saturation limited speed (6.0 → 6.5 m/s with it). Our analogue is the rear knees saturating while the front knees and thighs have headroom.
- **CaT, Chane-Sane et al. 2024, arXiv 2403.18765:**
  - Constraints as terminations: δ = max_i p_i^max · clip(c_i⁺ / c_i^max, 0, 1).
  - Hard constraints p^max = 1 (knee / base contact); soft constraints (torque, joint velocity, acceleration, action rate) p^max 0.05 → 0.25 over training.
  - Constraint adherence without reward-weight tuning.
- **Kim et al. 2023, arXiv 2308.12517** (IPO-based):
  - Probabilistic constraints Prob(event) ≤ D (joint position / velocity / torque, body contact, COM, gait) and average constraints.
  - Fewer reward terms; one reward coefficient to tune.
- **Lee et al. 2023, arXiv 2309.15430:** evaluation of constrained RL algorithms for legged locomotion (CMDP). Supports the constrained formulation in sim-to-real.
  - (Our code comment that cites this ID for "P3O" is wrong; noted.)
- **Margolis et al. 2022, arXiv 2205.02824:** adaptive velocity-command curriculum; commands expand only where they are tracked.
- **Long et al. 2023, arXiv 2312.11460 (HIM, our trainer):** proprioceptive only. The policy cannot see obstacles ahead; stability on boxes is purely reactive.

#### Plan for ≥ 6 m/s with stability intact (for review)

Each part answers one measured cause. Parts are added one at a time, each A/B-gated, never all at once.

| # | change | measured cause it answers | evidence / precedent | validation before / at the gate |
|---|---|---|---|---|
| A | **Keep fix 10** (gated wide x kernel) | speed valley → give-up | offline re-score passes every cell; Hound σ = 1 and higher weights at speed | phase 1: obstacle speed +7 %, 10 kg top speed +0.12 m/s |
| B | **Fall / self-collision rate as a constraint** (Lagrangian multiplier on the termination cost, target = best_s2's measured training termination rate), instead of a fixed penalty | falls priced at ~2 s of reward, so every speed gain buys risk; fixed penalty 60 (fix 3) was the wrong size and degraded yaw | Kim et al. probabilistic constraints; Lee et al. CMDP evaluation; CaT | multiplier and rate logged every iteration; gate: falls ≤ best on fresh seeds |
| C | **Contact-supporting gait term**: pay a diagonal pair *in contact* (others free), instead of exactly one pair in contact and the other airborne | at speed the gait has 0–2 wheels down; failure risk 23 % with 0 wheels, ≤ 2 % with 3 | Hound kept its diagonal term for load sharing (keep that); dropping the airborne requirement removes the reward for lost support | before training: re-score recorded rollouts; at the gate: contact histogram, box failure-vs-contact, speed probe |
| D | **Knee speed headroom as a soft constraint** (rear knee near 90 % of the zero-torque speed), only if A + C do not move the stroke onto the thigh | rear knees in the wall region 17–25 % of samples, thighs at ≤ 47 % of their speed | Hound (motor operating region; balanced load); CaT soft constraint on joint velocity | stroke_phase per gate: rear-knee wall share ↓, thigh share ↑, speed ↑ |
| E | **Cap in steps** 5.5 → 5.75 → 6.0 → 6.25, each only after a passing gate | unreachable commands teach give-up (v5–v7) | Margolis adaptive curriculum; Hound's gradual widening | per-phase gate vs the current best |

**Order.**
1. A + B first (phase 1b, cap 5.5). This is the fix for the phase 1 degradation, from best_s2.
2. Then C (A/B against 1b).
3. Then the cap steps (E).
4. D only if the stroke_phase gates show the knee still pinned.

**Every gate:**
- fresh-seed falls with Wilson CIs against best_s2;
- obstacle speed budget;
- yaw incl. turns;
- nosedive;
- shove test;
- stroke_phase.

#### Causal tests (17:00–17:20)

**Terrain.py without its periodic shove** (`XT_ABLATE=push`, same 48 gate seeds × 3 schedules; `outputs/runc/exp/ablate_push`):

| | with shove | without shove | cruise speed without shove |
|---|---|---|---|
| phase 1 (iteration 500) | 7 / 144 | **2 / 144** | **4.04 m/s** |
| best_s2 | 1 / 144 | 2 / 144 | 3.72 m/s |

**Phase 1's extra falls are entirely shove-at-speed falls.** Without shoves it falls as rarely as best_s2 and is 8.6 % faster on the obstacle course.

**Our sim reproduces the weakness** (`shove_test.py`, training rough tiles at every difficulty, command 5.5, 10 kg corner, failure within 2 s):

| | speed | failure | failure by wheels on the ground (0 / 1 / 2 / 3) | robots with no wheel down |
|---|---|---|---|---|
| best_s2 | 3.49 m/s | 24–27 % | 41–48 / 26–28 / 21–24 / 0–3 % | 105 / 1024 |
| phase 1 | 4.10 m/s | 42–43 % | 68–70 / 38–41 / 33–36 / 0 % | 208 / 1024 |

- Whether the robot is airborne is the strongest predictor of failure, for both policies.
- Caveat: contact count may partly be a symptom (bouncing after a bump) rather than only a cause. Plan C must be judged on outcomes, not on the contact histogram.

**Training signal** (episode-ending shares from the training logs):

| | fall share | self-collision share |
|---|---|---|
| best_s2's run (s2_v1) | 1.0–1.3 % | 19–21 % |
| phase 1 | **1.7–2.2 %** | **23–24 %** |
| v6 (no fix 10) | 1.0–1.3 % | 15–16 % |

The online statistic moves with the Terrain.py falls. It is a valid target for plan B: constraint target ≈ best_s2's 1.2 % fall share and 20 % self-collision share.

**Validation protocol for plans B / C before any long run** (no Terrain.py needed): rough-tile failure rate at command 5.5 with 10 kg must be ≤ best_s2's ~25 %, at a speed above 3.5 m/s. Then the Terrain.py gates as usual.

#### Fresh-seed check (seeds 300–395, 288 runs per model, never used for selection)

| model | falls | 95 % CI | cruise | steer | stop-go |
|---|---|---|---|---|---|
| best_s2 | 3 / 288 (1.0 %) | 0.4–3.0 % | 3.66 | 3.80 | 2.44 m/s |
| phase 1 (iteration 500) | **13 / 288 (4.5 %)** | 2.7–7.6 % | **4.01** | 3.87 | 2.68 m/s |

Phase 1's degradation is confirmed on fresh seeds (+9.6 % cruise). Phase 1 iterations 300 / 600: pending.

#### Phase 1b launched (user approved, ~17:45): `s4_p1b` = phase 1 + plan B

- **Plan B** (`deploy_terms.lagrangian_termination_cost` + `lagrange_log`; `XT_LAGRANGE=0.0144,0.20,1.0,100,0.01`):
  - Falls (fell_over / base_contact / bad_root_state) and self-collisions are constraints: events per 4096-robot step ≤ target.
  - Each event costs λ reward units; λ takes a dual-ascent step every 24 steps on an EMA of the measured rate.
  - Targets come from best_s2's own run s2_v1 (iterations 300–1000): falls 0.0125 / step with a 1.15 × allowance (its own window-to-window spread 0.0103–0.0130), giving 0.0144; self-collisions 0.20.
- **Settings chosen by Monte Carlo** of the update under Poisson count noise (~0.3 falls per update):
  - α 0.05 / η 2 / no allowance ratchets λ to ~43 even at exactly best_s2's rate;
  - α 0.01 / η 1 / 1.15 allowance keeps λ ≈ 1 at best's rate and prices ≥ 1.3 × (phase 1 was ~1.6 ×).
- **Built-env check** (`outputs/runc/check_planb.py`, best_s2, stochastic, 4096 robots, 1200 steps): real terminations counted, λ_fall 1.4, λ_sc 0; the logger works.
- **Tests:** 90 pass, including the dual-ascent update.
- **Everything else as phase 1:** warm start + anchor best_s2, cap 5.5, fix 10, reference 0.1, per-terrain log.
- **Monitor:** `stage_monitor4.sh` via `mon_after_fresh.sh` (starts when the fresh-seed unit ends). `full9` dropped: at the 5.5 clamp it duplicates `cruise55`.
- **Early training:** iteration 59, λ_fall 0.35, fall rate 0.0149 / step (target 0.0144), self-collisions 0.151 (target 0.20).
- **Gate 500 pass criteria vs best_s2:**
  - fresh-seed falls not significantly worse;
  - obstacle speed above 3.66 m/s;
  - yaw, turn and nosedive no worse;
  - rough-tile shove test ≤ best_s2's ~25 %.

#### Fresh seeds, phase 1 iterations 300 / 600, and what the sim test really measures (~18:15)

| model | fresh-seed falls (288) | 95 % CI | cruise | stop-go |
|---|---|---|---|---|
| best_s2 | 3 (1.0 %) | 0.4–3.0 % | 3.66 | 2.44 m/s |
| phase 1, iteration 300 | **1 (0.3 %)** | 0.1–1.9 % | **4.03** | **2.74 m/s** |
| phase 1, iteration 500 | 13 (4.5 %) | 2.7–7.6 % | 4.01 | 2.68 m/s |
| phase 1, iteration 600 | 7 (2.4 %) | 1.2–4.9 % | 4.05 | 2.73 m/s |

**Rough-tile shove test split by failure type** (command 5.5, 10 kg corner, 250 N shove, failure within 2 s; `shove_test.py`, now records the failure kind):

| | speed | fell over | self-collision | bad root state |
|---|---|---|---|---|
| best_s2 | 3.48 m/s | 17 % | 1.9 % | 6.5 % |
| phase 1, iteration 300 | 4.41 m/s | **12 %** | **29.5 %** | 2.4 % |
| phase 1, iteration 500 | 4.10 m/s | 22 % | 19 % | 0.6 % |

- **The sim's fell-over rate ranks the three exactly as Terrain.py's falls do** (12 < 17 < 22 % ↔ 0.3 < 1.0 < 4.5 %). The pooled "failure" rate proposed earlier is NOT a valid proxy: it mixes in self-collisions, which Terrain.py does not detect. Corrected protocol: fell-over and self-collision reported separately.
- **New finding: fix 10's faster striding multiplies leg-to-leg self-collisions on rough ground** (1.9 % → 19–30 %).
  - Audit agreement: phase 1 iteration 300 fails one self-clearance check (turn at 3 m/s, gap 0.017 < 0.02 m); best_s2 passes 22 / 22.
  - The organiser gate requires no self-collision, so **phase 1 iteration 300 is not accepted** despite its falls and speed.
- **Training-level self-collision rates** stayed near best's own run (0.20–0.24 vs 0.19–0.21 per step). The fleet-wide statistic hides the rough-row increase, so phase 1b's self-collision constraint (target 0.20) may be too coarse to stop it. Phase 1b gates will run the split rough-tile test. If self-collisions rise there, the next fix targets them specifically, e.g. a constraint per terrain level or a clearance constraint at speed.

#### Phase 1b: DEGRADED (training collapse), stopped at ~iteration 750 (~18:50)

**Gate 500 vs best_s2.**
- Better: cruise 3.97 vs 3.76 m/s; stop-go 2.60 vs 2.47 m/s.
- Same: falls 3 vs 1 / 144 (screens 2 / 2 / 4 / 2 of 72).
- Worse:
  - lost self-clearance at the 3 m/s turn (0.019 < 0.02 m, same as phase 1 iteration 300);
  - rear-calf speed p95 up (1.12–1.15 × DC no-load);
  - leg power +5–7 %;
  - trips / min up; min height down.

**The training run itself collapsed:**

| iterations | λ_fall | falls / step | self-collisions / step | value loss | action std | mean reward |
|---|---|---|---|---|---|---|
| 0–99 | 0.3 | 0.012 | 0.11 | 0.38 | 1.47 | 99 |
| 200–299 | 9 | 0.016 | 0.27 | 0.56 | 1.58 | 112 |
| 400–499 | 70 | 0.028 | 0.32 | 3.9 | 1.92 | 74 |
| 600–699 | **100 (cap)** | **0.043** | **0.39** | **6.9** | **2.24** | **12** |

Phase 1 (no plan B), same iterations: value loss 0.50–0.55, std 1.55–1.61, reward ~106, falls ~0.02, self-collisions ~0.23.

**Mechanism: a positive feedback between the constraint and PPO's exploration noise.**
- Large, rare event costs (up to 100 per event) put heavy-tailed noise into the single reward critic (value loss ×13).
- With noisy advantages, PPO's entropy term wins and the policy's action std grows (1.58 → 2.24).
- More noise in the stochastic training rollouts means more falls and self-collisions there, so λ rises further. The constraint measures the noisy rollouts it is itself inflating.
- The fixed termination penalty of fix 3 (Stage 1) also degraded. Two independent results now say: **pricing terminations through the shared reward critic is unstable in this setup.**
- The mean (deterministic) policy at 500 was still near best_s2 on Terrain.py; the trend was the problem.

**What a correct version needs (research):**
- PPO-Lagrangian proper (Ray et al. 2019, Safety Gym) and Kim et al. 2023 use a **separate cost critic**. Reward and cost advantages are estimated and normalised separately, so rare costs cannot corrupt the reward value function.
- The constraint should not be allowed to feed back into exploration: action std held at the warm start's (~1.47) during the fine-tune, or the rate measured on the mean policy.
- This is a substantial change to the PPO update (`anchored_ppo.py`). It needs its own offline checks before any run.

**State.** Nothing running. The best remains best_s2. Phase 1 iteration 300 (0.3 % fresh-seed falls, +10 % cruise) is rejected for self-collisions.

### Re-evaluation of every Stage 4 change (user request, ~19:30)

**The user's critique of plan B, and where it was wrong in its application.**
- Each event's cost did fall on the robot that failed, at that step.
- But the *size* of that cost (λ) was set from the fleet's failure rates in earlier iterations: 0.3 → 100 within 600 iterations. The same fall was priced differently over time, so the reward the single critic had to learn kept moving, and the value loss rose 13×.
- PPO-Lagrangian as published keeps a separate cost critic and a slow multiplier. I took the idea and left out the part that makes it stable. That is an application error, not a hardware limit.
- **Plan B is removed** (code, config, test).

| change | verdict | evidence |
|---|---|---|
| Stage 4 env (Stage 2 DR frozen, forces nominal, corner lane 0.3, plant soft limit, anchor β 0.1) | keep | inherited from accepted stages |
| Fix 5 (cap statistic on flat / rough only) | inert (fixed cap); not used | — |
| Fix 6 (reference robots) | 0.1 as Stage 2; not used for the cap | — |
| Fix 7 / v4 (fixed cap 6.5), v5 (8 m/s) | wrong, not used | unreachable commands teach give-up (measured) |
| Fix 9 (6–8 m/s lane) | **removed** | same give-up mechanism; never validated |
| Fix 10 (gated wide x kernel) | **keep: the one change that measurably worked** | offline re-score; phase 1 iteration 300: fresh-seed falls 0.3 % (best 1.0 %), cruise +10 %, stop-go +12 % |
| Plan B (Lagrangian termination price) | **removed** | training collapse (see above) |
| Terrain / per-terrain logger | keep (logging only) | — |
| New **fix 11**: minimum front-wheel gap | candidate | below |

**The only blocker left on phase 1 iteration 300 is self-collision** (`outputs/runc/selfcol_probe.py`, `wheel_gap_probe.py`; command 5.5, 10 kg corner payload).
- 6.4× more self-collision terminations than best_s2 (807 vs 128 on rough; 929 vs 178 on flat), so not a rough-ground effect.
- They are mostly **front-wheel against front-wheel crossover steps.** At contact the front wheels sit at y = +0.044 / −0.048 m in the body frame (nominal ±0.198), the front legs nearly straight (knee −1.24 vs −1.76) and turned inward ~0.2 rad, rear hips spread ±0.4 rad: a sideways catch step.
- best_s2's few events are mostly a front thigh against the trunk.

Front-wheel gap distribution (flat, 5.5 m/s command, training pushes on):

| | gap < 0.30 m | gap < 0.25 m | gap < 0.15 m |
|---|---|---|---|
| best_s2 | 1.9 % | 0.8 % | 0.07 % |
| phase 1, iteration 300 | 3.8 % | 2.1 % | 0.37 % |

**Fix 11** (`deploy_terms.front_wheel_gap`, `XT_WHEEL_GAP="0.30,10"`):
- cost = relu(0.30 − gap) / 0.30, weight −10.
- Precedent: Humanoid-Gym's feet-distance term (Gu et al. 2024, arXiv 2404.05695).
- Acts from 0.30 m, 13 cm before contact; the existing self_clearance term only acts within 2 cm.
- Offline cost on the measured behaviour: best_s2 0.02–0.035 / s (≈ 0.2 % of its reward, i.e. it leaves accepted behaviour alone); phase 1 0.05–0.09 / s on average and 1.5–2.3 / s while the wheels close in, comparable to the largest stroke penalties.
- **Risk:** the crossover is a balance reaction. Forbidding it may move the failure to a fall. That cannot be checked offline; it is judged on fresh-seed falls at the gate.

**Is the speed limit the hardware?** No, not at 6 m/s on flat ground:
- best_s2 already reaches 5.82–5.87 m/s at a 6.0 clamp with 0 kg; v4 reached 5.91 and Stage 1's policy 6.01. With 10 kg it reaches 5.0–5.5.
- Kinematics leave thigh headroom (≤ 47 % of its speed range used).
- What has limited every attempt is training-side: the reward valley (fixed by fix 10), then stability side effects of going faster (shove-at-speed falls, crossover self-collisions).

**What 6 m/s can honestly mean:**
- **Flat top speed of 6.0 m/s with no payload (export clamp 6.0)** is within reach.
- **About 5.5 m/s with Terrain.py's 10 kg corner payload.**
- **A Terrain.py gamma-1 obstacle-course average** (blind, 10 cm obstacles, 250 N shoves, 10 kg) is ~3.7–4.0 m/s today. A realistic gain is +10 %, not 6.

**Plan.**
1. **Phase 1c:** fix 10 + fix 11, from best_s2, cap 5.5, anchor 0.1, nothing else. Gates at 300 and 500:
   - fresh-seed falls (288 runs, CI);
   - self-collision probe and front-gap histogram;
   - audit (self-clearance); yaw / turn / nosedive;
   - obstacle speed.
2. If it passes: cap 5.75, then 6.0 (each from the previous pass, same gates plus the 0 / 10 kg clamp sweep). Final clamp = the highest cap that passes.

#### Phase 1c launched (user approved, ~19:45): `s4_p1c` = fix 10 + fix 11

- **Settings:** best_s2 warm start + anchor 0.1; cap 5.5; `XT_WIDE_KX=2.0,3.0`; `XT_WHEEL_GAP=0.30,10`; reference 0.1; corner lane 0.3; MAX_ITER 1001.
- **Monitor:** `stage_monitor4.sh` (24-seed screens every 100 iterations, gate 500 / 1000).
- **Sim probes at 300 / 500** (`p1c_probes.sh` → `outputs/runc/exp/p1c`): self-collision by body, front-wheel gap.
- **At the gates:** fresh-seed falls (288 runs) for the candidate checkpoint.

#### Phase 1c at iteration 300 (~20:15): fix 11 reduces mild narrowing but not the collisions

**Screens** (24 seeds, best 0): 100: 3 / 72, 200: 4 / 72, 300: 1 / 72 falls. Cruise 3.86–3.98 m/s; turn yaw 0.126 at 300 (best 0.243).

**Sim probes at 300** (command 5.5, 10 kg corner):

| | gap < 0.30 m | gap < 0.25 m | gap < 0.15 m | self-collision events, flat / rough |
|---|---|---|---|---|
| best_s2 | 1.9 % | 0.86 % | 0.07 % | 178 / 128 |
| phase 1, iteration 300 | 3.8 % | 2.1 % | 0.37 % | 929 / 807 |
| **phase 1c, iteration 300** | **1.65 %** | 1.1 % | **0.37 %** | **1079 / 733** |

Front wheel against front wheel is still the top contact (584 of 1079 on flat).

**Time course before the 893 wheel-against-wheel events** (`selfcol_probe.py`, 15-step history, flat):
- Until 0.12 s before contact the gap is normal (0.38 m), with small sideways velocity (≈ 0.06 m/s) and small yaw rate.
- From −0.12 s **both front hips swing inward together at ≈ 5 rad/s** (FL −5.4, FR +5.3). The gap collapses 0.33 → 0.09 m in 0.08 s.
- Body speed is 5.5 → 5.9 m/s (top speed, flat, no pushes). The pinch follows a roll-rate burst (|roll rate| 1.8–2.5 rad/s, mean toward the payload side).
- **Not a sideways catch step:** a fast, symmetric front-hip adduction at the edge of the speed range.
- The gap term acts only in the last 4–5 control steps, too late to change it.

Phase 1c continues to gate 500 as planned; it is judged there.

#### Phase 1c stopped at ~iteration 550 (~20:30): self-collisions rising

Training self-collisions per 4096-robot step:

| iterations | phase 1c | phase 1 |
|---|---|---|
| 300–399 | 0.255 | 0.24 |
| 400–499 | 0.276 | 0.21 |
| 500–599 | 0.333 | 0.25 |

best_s2's own run: ~0.20. Falls in phase 1c were lower than phase 1 (0.011–0.016 vs 0.015–0.023).

**Why fix 11 cannot work:**
- The front-hip pinch lasts ~0.1 s; the gap cost acts in its last 4–5 steps and integrates to < 1 reward unit per event.
- Every collision already ends the episode, at a much larger implicit cost, and the policy still does it.
- So a small shaping cost cannot remove it.

**Verdict: DEGRADED** (self-collision trend). Checkpoints are kept (`*_s4_p1c/model_{100..500}.pt`).

### Root-cause of "every speed change costs stability": the evaluation, not the reward fix (~21:30)

Measurement only, no training (`outputs/runc/final_analysis.sh` → `outputs/runc/exp/final_analysis`).

**1. Checkpoint-to-checkpoint noise in best_s2's own run.** Fresh seeds 300–395, 288 runs each, same env, no speed change:

| checkpoint | falls | 95 % CI | cruise | stop-go |
|---|---|---|---|---|
| s2_v1 600 | 10 (3.5 %) | 1.9–6.3 % | 3.44 | 2.39 m/s |
| **s2_v1 700 = best_s2** | **3 (1.0 %)** | 0.4–3.0 % | 3.66 | 2.44 m/s |
| s2_v1 800 | 8 (2.8 %) | 1.4–5.4 % | 3.39 | 2.34 m/s |
| s2_v1 900 | 7 (2.4 %) | 1.2–4.9 % | 3.44 | 2.34 m/s |
| phase 1 (fix 10) 300 | 1 (0.3 %) | 0.1–1.9 % | **4.03** | **2.74 m/s** |
| phase 1 (fix 10) 500 | 13 (4.5 %) | 2.7–7.6 % | 4.01 | 2.68 m/s |
| phase 1 (fix 10) 600 | 7 (2.4 %) | 1.2–4.9 % | 4.05 | 2.73 m/s |

- **best_s2 is the low end of its own run's noise band** (its neighbours: 2.4–3.5 %). It was selected because it showed 0 falls on seeds 200–247.
- Every Stage 4 gate compared new checkpoints with best_s2 *on those same seeds*: a comparison biased toward best_s2.
- **Fix 10's checkpoints fall in the same band** (0.3–4.5 % vs 1.0–3.5 %), while being **+10–17 % faster on obstacles and +12–17 % in stop-go, at every checkpoint.**
- The speed gain is systematic; the fall rate is the checkpoint lottery that already existed in Stage 2.

**2. Real Terrain.py self-contacts** (24 one-minute cruise55 runs each, any robot-on-robot contact):
- best_s2: 3 / 24 runs, 0 falls. p1 300: 3 / 24 runs, 2 falls.
- Both are mostly hip against calf of the same leg, at 1–4 m/s.
- **Equal rates.** The front-wheel pinch seen in the training sim (flat, top speed) did not occur in Terrain.py.
- Note: p1 300's 2 falls in these runs (cruise only) vs best_s2's 0. Pooled over all p1 300 Terrain runs: 3 / 312 vs best_s2's 3 / 312.

**3. Top speed of p1 300 at each export clamp** (flat, full throttle, official curve; `exp/clamp/p1_300`):

| clamp | p1 300, 0 / 10 kg | best_s2, 0 / 10 kg |
|---|---|---|
| 5.5 | 5.34 / 5.22 | 5.36 / 5.23 |
| 5.75 | 5.61 / 5.39 | 5.61 / 5.34 |
| **6.0** | **5.75 / 5.56 (holds)** | 5.82 / **5.02 (slows down)** |
| 6.25 | 5.65 / 5.46 | slows |
| 6.5 | 5.28 / 4.80 | slows |

**p1 300 holds a 6.0 m/s command with 10 kg; best_s2 does not.** This is fix 10 doing what it was designed for (no give-up at high commands).

**Consequences.**
- Fix 10 is a real speed gain with no measurable stability cost. The phase 1 / 1b / 1c "degradations" were mostly the same noise judged against a lucky, seed-matched reference.
- Fixes 11 (gap) and plan B (removed) were answers to problems my method exaggerated.
- **Selection protocol from now on:** fresh seeds only (≥ 288 runs), Wilson CIs, a second independent seed set to confirm, real Terrain.py self-contacts, audit. Never compare on the seeds a reference was selected on.

**Validation running** (`validate_c60.sh`, second fresh set 400–495, never used): p1 300 with clamp 6.0 vs best_s2 at clamp 6.0 and at its deployed 5.5, at full throttle (6.0 m/s), stop-go and steer. Also the audit at clamp 6.0 and Terrain.py self-contacts at 6.0.
