# DHAV-Hy High-Speed Locomotion — Implementation Plan and Results

**Team 8914 · branch `kachua` · 13 November 2026**

This document describes the SprintV3 policy for the DHAV-Hy wheeled-legged quadruped: the approach, the training environment, the curriculum, the command generator, the full reward function with every weight, the gait that emerged, the heading-hold controller, every training run in the logs, and every evaluation result, including xTerra's own evaluator. Every number below was read from a training log, an evaluation log, or the code in this branch; where something is an estimate or unconfirmed, it says so.

---

## 0. Summary

**Final policy:** SprintV3-D2, checkpoint `model_7999`, trained from scratch for 8,000 PPO iterations (about 11.5 h on one 8 GB laptop GPU), 4,096 parallel robots in mjlab, policy at 100 Hz.

| Result | Value | Source |
|---|---|---|
| xTerra's evaluator, all passes (flat, terrain, forward sweep to 7 m/s) | **0 falls in 137 runs** | `analysis/official/.../model_7999/` |
| xTerra's evaluator, mean forward speed at a 7 m/s command (instant launch) | **5.77 m/s** | same, forward sweep |
| xTerra's evaluator, forward tracking error (README pass, flat) | 0.081 m/s rms | same |
| mjlab, flat, no payload, 7 m/s command | **7.20 m/s**, 0 falls in 128 | `analysis/v3_stats/.../model_7999_nopayload/` |
| mjlab, flat, 10 kg payload, 7 m/s command | 6.73 m/s (no heading hold) / 6.67 m/s (with), 0 falls | `.../model_7200/`, `.../model_7500/` |
| mjlab, rough, 10 kg, 7 m/s command | 5.37 m/s, 3.1 % tilt falls | `.../model_7200/rough_plain.log` |
| mjlab, flat, 10 kg with the robot's COM 7 cm off-centre, heading hold | 5.81 m/s at 7 m/s, 0 falls | `.../model_7500/left7_flat_hh.log` |
| Drift, flat, no payload, heading hold | 0.02–0.09 m per 10 m | `.../model_7999_nopayload/flat_hh.log` |
| Gait | rolls below ~3 m/s; trot at 4–5 m/s; faster mixed gait above (emerged, not scripted) | gait tables, §8 |

**Compared with our previous policy (v2, `model_9999`):** v3 survives instant launches to 7 m/s (v2 fell at 5 and 7 m/s in MuJoCo), turns at speed (v3's yaw curriculum reached 1.5 rad/s; v2's never left 0.5), carries the full ±7 cm / +14 cm payload offset in training (v2 only ±2.5 cm), and is faster on flat ground with 10 kg (6.73 against 6.09 m/s at a 7 m/s command, mjlab). On rough ground with 10 kg the two are similar: top speed 5.37 against 5.42 m/s, and total terminations at 4.5–7 m/s 15–34 % against 20–38 % (v3's include 3–12 % tilt falls; the rest of both are `bad_root_state` terminations whose cause is not verified).

**Open items:** 100 Hz vs the 50 Hz in the problem statement; self-collision is not reported by the public evaluator; xTerra's hidden scenarios are unknown; whether a stateful `final.pt` (heading-hold wrapper) is allowed is unconfirmed; rough-ground falls above 3.5 m/s remain.

---

## 1. The challenge and the constraints we kept

### 1.1 What is asked (problem statement, `xTerra Robotics.pdf`)

- Train an RL policy for **high-speed blind locomotion** of DHAV-Hy on flat and uneven ground with **~10 cm obstacles**, using **joint states and IMU only** (a history is allowed).
- Judged on: (1) top forward speed (main criterion); (2) low **cost of transport** CoT = E / (m·g·d); (3) low-speed tracking of lateral and yaw commands; (4) no falls, handles minor disturbances; (5) **no self-collisions**; (6) controllability, including yawing at high forward speed; (7) **payload ≥ 10 kg**; (8) sim-to-real measures.
- Technical: policy at **50 Hz**, 16 outputs (legs position-controlled, wheels velocity-controlled), single policy, no mode switching, onboard compute about a Raspberry Pi.
- Operating conditions: surface friction unknown; payload on top, **the robot's COM "could easily vary with at least ±7 cm in x & y and +14 cm in z"**; lateral push 250 N for 0.1 s; push recovery only.
- Safety: a hardware trigger at **70° pitch or roll** counts as a fall and ends the run.
- Evaluation: 100 m dash from standing on open ground, driven by a team driver; hidden simulation evaluation plus a real-robot test. Scoring: hidden sim 25 %, real test 60 %, novelty presentation 5 %, technical report 10 %.

### 1.2 Rules we held ourselves to

- **Hardware model unchanged:** robot model, masses, inertias, motor limits and torque–speed curves, PD gains, action scales, joint limits, wheel limits and the 360-in / 16-out contract are exactly xTerra's.
- **The final evaluation is exactly xTerra's:** we run their evaluator files byte-identical to their starter commit `b9a62dc` (checked by `scripts/official_eval.sh` before every run). Our own analysis tools live in `scripts/dev/` and `scripts/mjlab/`.
- **Deliberate, documented deviations:**

| Item | What we did | Why |
|---|---|---|
| Control rate | This run is 100 Hz (decimation 2) | User-chosen experiment. The PS says 50 Hz, xTerra's README says "We use 2" (100 Hz). Must be settled before submission (§13). |
| Self-collision in training | Robot geoms `conaffinity` 0 → 1 | xTerra's training config disables robot-robot contacts; their evaluator model (`dhav1w.xml`) has them on. We train with what we are judged on. |
| COM range | Whole-robot ±7 cm / +14 cm, i.e. trunk-COM ±12.8 cm / +25.5 cm with 10 kg | The PS states the whole robot's COM. |
| Friction | 0.2–1.25 (was 0.04–1.5) | Very slippery worlds cost speed; very grippy ones teach edge-gripping that does not transfer (team finding). |

---

## 2. The robot: facts that shape everything

| Quantity | Value |
|---|---|
| Joints | 16: per leg (FL, FR, RL, RR) hip (abduction), thigh, calf (pitch), wheel. **Wheels cannot steer.** |
| Hip / thigh motor | 40 N·m, no-load 19.03 rad/s |
| Calf motor | 80 N·m (2:1), no-load 9.52 rad/s |
| Wheel motor | 14 N·m, no-load 45 rad/s, max self-driven 40 rad/s |
| Wheel radius | 0.086 m → **rolling ceiling 3.44 m/s** (40 rad/s × 0.086 m) |
| Mass | 22.914 kg total, trunk 8.079 kg |
| Standing pose | front thigh 0.65, calf −1.44; rear thigh 0.87, calf −1.375; base height 0.44 m; wheel track 0.395 m; front–rear wheel gap 0.52 m |
| Policy actions | leg position offsets × 0.125 (hip) / 0.25 (thigh, calf); wheel velocity × 5.0; raw clip ±100 |

**The key physical fact:** above 3.44 m/s the wheels cannot spin fast enough, and above ~3.9 m/s a wheel on the ground can only brake (torque 14·(1 − ω/45) < 0). Every m/s above that has to come from the **legs sweeping the wheel hub backward while it is on the ground** (body speed ≈ wheel rolling speed + hub sweep). That is why the reward function pays for coordinated backward strokes past rolling speed and why a gait emerges at high speed (§8, §9).

---

## 3. Approach

### 3.1 Pipeline

1. **Train in mjlab** (MuJoCo-Warp on the GPU, 4,096 robots) with PPO from `rsl_rl`, with domain randomization, a two-fold speed/yaw curriculum, a robustness ramp and a terrain curriculum.
2. **Measure in mjlab** per commanded speed (`scripts/mjlab/eval_drift.py`, 128 robots): speed, drift, gait, falls, on flat and rough ground, with and without payload and heading hold.
3. **Check in MuJoCo** (the evaluator's physics) with our dev driver (`scripts/dev/sim2sim_mujoco_dhav1w.py`): staged commands, payload offsets, pushes, IMU noise and bias, fullscreen viewer and captioned videos.
4. **Score with xTerra's evaluator**, unmodified (`scripts/official_eval.sh`).

### 3.2 Design principles we followed

- **Train what is tested.** The official evaluator commands full speed from the first step, so 20 % of training episodes launch instantly at their target and 40 % of commands are dead-straight with zero yaw, exactly the dash.
- **Incentives rather than penalties at low speed** (user's requirement): the anti-lifting penalties are relaxed from 0.5 → 1.5 m/s commands, and a positive stride reward exists from 1–1.5 m/s, so the policy is never taught to fear stepping.
- **One difficulty ramp at a time:** the speed cap and the robustness level never rise in the same cooldown window.
- **Measure, don't trust reward:** every checkpoint judgement in this document is from a per-speed evaluation, not training reward.

---

## 4. Policy architecture and observations

### 4.1 Observation (actor): 360 values

6 policy steps × 60 values, grouped term by term (each term's 6 steps together, oldest first); the first frame is back-filled at episode start.

| Term | Per step | Positions | Scale | Noise in training | Notes |
|---|---|---|---|---|---|
| Velocity command (vx, vy, wz) | 3 | 0–17 | 1 | none | newest wz at index 17 |
| Gyro (body angular velocity) | 3 | 18–35 | 0.25 | ±0.2 rad/s uniform + **±0.01 rad/s per-episode bias** | `biased_gyro`, new in v3 |
| Gravity direction in body frame | 3 | 36–53 | 1 | ±0.05 | gives roll and pitch |
| Joint positions − default (wheels zeroed) | 16 | 54–149 | 1 | ±0.01 + encoder bias ±0.015 rad | |
| Joint velocities | 16 | 150–245 | 0.05 | ±0.5 rad/s | |
| Last action | 16 | 246–341 | 1 | none | |
| Base-pose command (height, pitch, roll) | 3 | 342–359 | 1 | none | |

**Critic (training only), 414 values:** the actor terms plus base linear velocity, a height scan, foot air time, foot contact, contact forces and foot-terrain history.

### 4.2 Network

| Part | Size | Input → output |
|---|---|---|
| Velocity estimator | MLP 256-128, ELU | 360 → 3 (body linear velocity estimate), trained with its own Adam (lr 1e-3, MSE) against the true velocity |
| Actor | MLP 512-256-128, ELU | 360 + 3 = 363 → 16 action means; Gaussian with a scalar std capped at 2.0 |
| Critic | MLP 512-256-128, ELU | 414 → 1 |

`final.pt` (TorchScript) folds the estimator in: **360 in → 16 out**, checked with `scripts/export_final.py --check` ("obs 360 -> action (1, 16)").

### 4.3 PPO (rsl_rl 5.4, `EstimatorPPO`)

| Setting | 100 Hz (this run) | 50 Hz variant |
|---|---|---|
| Steps per env per iteration | 48 | 24 |
| γ / λ | 0.995 / 0.975 | 0.99 / 0.95 |
| Mini-batches × epochs | 8 × 5 | 4 × 5 |
| Learning rate | 1e-3, adaptive (target KL 0.01) | same |
| Clip / value coef / grad norm | 0.2 / 1.0 / 1.0 | same |
| Entropy coefficient | 0.0025 | same |
| Mirror data augmentation | on (`symmetry.py: lr_mirror_augment`), no mirror loss | same |
| Checkpoint interval | 100 iterations; checkpoints now carry the curriculum state (§7.5) | same |

### 4.4 Actions

16 values, per leg in order FL, FR, RL, RR: hip, thigh, calf position targets (offset from the standing pose × 0.125 / 0.25 / 0.25 rad) and a wheel velocity target (× 5.0 rad/s). Leg actuator delay 1–4 physics steps in training.

---

## 5. Training environment

### 5.1 Simulation and episodes

| Setting | Value |
|---|---|
| Physics step | 5 ms; policy every 2 steps (100 Hz) |
| Episode | 20 s, with 10 s command segments (the 100 m dash takes ~18–20 s) |
| Robots | 4,096 (largest that fits 8 GB; ~7.1 GB used) |
| Self-collision | on (robot geoms collide with each other, as in the evaluator's model) |

### 5.2 Terrain

Terrain generator: 20 rows (difficulty levels) × 10 columns, 24 m × 24 m tiles, **150 m border** (robots at 7 m/s used to drive off a 50 m border inside one episode, which looked like falls).

| Sub-terrain | Share | Parameters |
|---|---|---|
| Flat | 35 % | — |
| Random rough | 45 % | bumps 0.5–10 cm (step 0.5 cm), height grows with level |
| Discrete obstacles | 20 % | 40 boxes, 0.3–1.2 m wide, height 2 → 10 cm with level, 2 m flat spawn platform |

The terrain level of each robot moves up when it walks far enough and down when it does not (`terrain_levels_vel`). The final run sits at a mean level of about 12.5 of 19.

### 5.3 Terminations

| Termination | Rule |
|---|---|
| `bad_orientation` | tilt beyond **70°** (the PS's fall definition) — new in v3 |
| `base_contact` | trunk touches the ground (> 1 N) |
| `bad_root_state` | base speed > 12 m/s or spin > 20 rad/s (solver escapes) |
| `nan_state` | NaN in the state |
| `time_out` | end of episode (not a failure) |

### 5.4 Domain randomization

| Randomization | Range | When |
|---|---|---|
| Payload mass on the trunk | **0–12 kg** (pseudo-inertia α 0–0.455 on the real 8.079 kg trunk); 25 % of robots always unloaded | every 4–6 s |
| Payload COM offset (trunk frame) | starts ±2.5 cm in x/y, −3 to +10 cm in z; widens with the robustness ramp to **±12.8 cm and +25.5 cm** (= whole-robot ±7 / +14 cm at 10 kg) | every 4–6 s |
| Pushes (velocity kick) | x/y ±0.6 m/s → ±1.0 m/s with the ramp (250 N × 0.1 s ≈ 0.76 m/s on 33 kg); z ±0.4, roll/pitch ±0.52, yaw ±1.0 rad/s | every 1–3 s |
| Friction | 0.2–1.25 | at start |
| Encoder bias | ±0.015 rad per joint | at start |
| Gyro bias | ±0.01 rad/s per axis | every episode |
| Observation noise | see §4.1 | every step |
| Actuator delay | 1–4 physics steps | — |
| Spawn | ±0.5 m, random yaw | every episode |

**Not randomized:** motor strength / PD gains, grass drag, battery sag.

---

## 6. Command generator (`SprintV3Command`)

Commands are **ramped** like a real radio stick (acceleration 1.5–4 m/s², deceleration 2–5 m/s², yaw acceleration 2–6 rad/s², yaw delay 0.5–2 s). Lateral and yaw targets shrink with speed (full up to 3 m/s, × 0.3 at ≥ 6 m/s). Base-pose commands (height, pitch, roll) are part of the 6-D command.

| Lane / delivery | Share | What it trains |
|---|---|---|
| Standing | 15 % | stand still, no creep |
| Heading-controlled (mjlab's controller on the true heading, gain 0.5) | 40 % (half of them hold their current heading) | following yaw corrections — what makes a heading-hold wrapper work |
| At the speed cap (top 10 % of the cap) | 35 % | the fastest speeds currently allowed |
| Low speed (0.15–0.5 m/s) | 15 % | precise slow tracking |
| **Turn lane**: pure yaw or pure lateral at 30–100 % of its cap | 10 % | turning and sideways authority |
| **Straight lane**: forward, zero yaw, no heading correction | 40 % | the evaluator's dash; hold the line alone |
| **Skate practice**: straight 3.6–4.5 m/s from iteration 1 | 10 % | leg strokes past rolling speed early (excluded from curriculum gates) |
| **Stop lane**: a moving robot's target goes to 0 | 8 % | stick release, braking |
| **Instant launch**: a new episode starts at its target | 20 % | full stick from standing (the evaluator) |
| **Instant jump**: a mid-episode change jumps to the target | 15 % | sudden stick changes |

`heading_ref` is a world heading reset at episode start and moved only by the commanded yaw, so any unasked-for turn is an error the drift rewards can see.

---

## 7. Curriculum

Three curricula run together. The figure shows the final run (iterations 0–1000 from the first segment, 1000–8000 after the resume) against v2.

![Curriculum progress: speed and yaw caps (left), robustness level and fall rate (right)](docs/implementation_plan_figures/curriculum.png)

### 7.1 Speed and yaw caps (`sprint_two_fold`, after S-Cheetah)

| Parameter | Value |
|---|---|
| Forward cap | 1.0 → 8.0 m/s in steps of 0.25 |
| Yaw cap | 0.5 → 1.5 rad/s in steps of 0.1 |
| Raise the forward cap when | pooled relative error over the top 25 % of the band < **0.20** (tracking ≥ 80 %), fall EMA < **0.08**, ≥ 4,000 samples in the band, no raise in the last 4,800 env steps, and no robustness step in the last 4,800 env steps |
| Raise the yaw cap when | relative yaw error < **0.40** (≥ 60 %), fall EMA < 0.08, same counters |
| Fall gate | measured only on robots on flat ground or terrain level ≤ 6, so harder terrain doesn't freeze the speed cap; practice lanes never count |

Reverse speed stays at most 1 m/s. Each raise also widens the speed-scaled reward kernels and the progress-reward cap.

### 7.2 Robustness ramp (`payload_disturbance_ramp`)

A level ρ from 0 to 1 widens the payload COM band (x/y ±2.5 → ±12.8 cm on the trunk; z top 10 → 25.5 cm) and the push (±0.6 → ±1.0 m/s). ρ rises by 0.05 when the fall EMA < 0.08 **and** the speed cap has been idle for 4,800 env steps; it backs off by 0.05 when the fall EMA > 0.20. It stamps the time of each step so the speed cap waits too: **one ramp at a time**.

### 7.3 Terrain levels

Standard `terrain_levels_vel`: up a level when a robot covers enough distance, down when it doesn't.

### 7.4 What actually happened (final run, from the training log)

| Iteration | Speed cap (m/s) | Yaw cap (rad/s) | ρ | Fall EMA | Terrain level | Mean reward | Action std |
|---|---|---|---|---|---|---|---|
| 0 | 1.0 | 0.5 | 0.05 | 0.66 | 0 | −1.3 | 1.00 |
| 500 | 1.25 | 0.6 | 0.0 | 0.043 | 1.4 | 147 | 0.61 |
| 1000 | 2.0 | 1.1 | 0.10 | 0.042 | 5.0 | 169 | 0.60 |
| 1500 | 2.5 | 1.5 | 0.25 | 0.019 | 10.3 | 155 | 0.60 |
| 2000 | 3.75 | 1.5 | 0.25 | 0.096 | 12.9 | 175 | 0.62 |
| 2500 | 4.5 | 1.5 | 0.25 | 0.112 | 12.3 | 166 | 0.64 |
| 3000 | 5.75 | 1.5 | 0.25 | 0.046 | 12.6 | 176 | 0.65 |
| 3500 | 6.75 | 1.5 | 0.15 | 0.123 | 12.4 | 153 | 0.69 |
| 4000 | 7.25 | 1.5 | 0.20 | 0.044 | 12.6 | 159 | 0.68 |
| 4500 | 7.25 | 1.5 | 0.45 | 0.055 | 12.5 | 164 | 0.67 |
| 5000 | 7.5 | 1.5 | 0.65 | 0.064 | 12.4 | 171 | 0.68 |
| 5500 | 7.75 | 1.5 | 0.75 | 0.084 | 12.5 | 145 | 0.71 |
| 6000 | 7.75 | 1.5 | **1.00** | 0.066 | 12.6 | 139 | 0.71 |
| 7000 | 7.75 | 1.5 | 1.00 | 0.060 | 12.5 | 159 | 0.71 |
| 7999 | 7.75 | 1.5 | 1.00 | 0.059 | 12.5 | 138 | 0.70 |

The speed cap crossed the 3.44 m/s rolling ceiling before iteration 2000 and reached 7.75 m/s by 5,500; the robustness level reached the full PS range (ρ = 1) at iteration 6,000 and held it. The cap is the highest command trained on, not a measured speed (§11).

### 7.5 Curriculum state across a resume (fixed in this branch)

The run was stopped at iteration 1011 for a laptop restart. Checkpoints did not store the curriculum, so a plain resume would have restarted at a 1 m/s cap. We fixed it: `sprint_two_fold`, `payload_disturbance_ramp` and the terrain levels now publish their state as `_xt_speed_*` env attributes, which `XTerraOnPolicyRunner` saves in every checkpoint and restores on `--resume`. `model_1000` (saved before the fix) was patched with the values from the training log (caps 2.0 / 1.1, ρ 0.1; per-robot terrain levels drawn uniformly from 0–10 to match the logged mean of 5.0; sample counters restarted). The original is kept as `backup_before_curriculum_patch_model_1000.pt`. A 3-iteration resume test confirmed the restored caps before the real launch.

---

## 8. Gait

**Nothing in training scripts a gait.** There is no gait clock, no phase reference and no reward for a specific foot pattern. The gait emerges from: the rolling ceiling (physics), the rewards that pay for speed beyond rolling and for backward hub strokes, the stride-air-time incentive, and the energy penalty (which favours rolling where rolling is enough).

**Measured gait by speed** (final checkpoint, mjlab, flat, no payload; labels from wheel-contact statistics: *roll* = all four wheels down > 90 % of the time; *trot* / *bound* / *pace* = diagonal / front-rear / left-right pairs move together; *+fly* = all four wheels off the ground > 5 % of the time):

| Command (m/s) | Gait | Wheels all down | Duty per wheel | Steps/s |
|---|---|---|---|---|
| 0.5 | roll | 95 % | ~1.0 | 1.0 |
| 1.0–2.0 | roll with rear-pair lifts (labelled bound) | 85–88 % | front 1.0, rear 0.87–0.91 | 1.3–2.3 |
| 2.5 | roll | 95 % | ~1.0 | 0.6 |
| 3.0 | transition | 60 % | 0.86–0.91 | 3.6 |
| 3.5–4.5 | strokes: diagonal and front-rear coordination (labelled mixed) | 0 % | 0.43–0.74 | 3.2–3.7 |
| 5.0–6.5 | mixed fast gait | 0 % | 0.25–0.41 | 3.8 |
| 7.0 | mixed with flight | 0 % | 0.22–0.24 | 3.7 |

With a 10 kg payload the pattern at 4–5 m/s is a cleaner **trot** (diagonal sync 0.38–0.65, 3–3.6 steps/s on flat). On rough ground stepping starts earlier (wheels knocked off bumps) and short flight phases appear from 3.5 m/s.

**Rewards behind the gait** (details in §9): `coordinated_stroke` (+3) pays each grounded wheel's backward hub speed relative to the body once the body is past 3.2–3.8 m/s and the command past 3.4–4.0 m/s; `speed_beyond_rolling` (+2) pays linearly for every m/s past 3.2 m/s; `com_forward_progress` (+4) pays whole-body COM speed along the command; `stride_air_time` (+0.5) pays 0.1–0.4 s of useful air time per landing from 1–1.5 m/s commands; anti-lifting penalties are relaxed 50–90 % from 0.5 → 1.5 m/s commands.

---

## 9. Reward function (43 terms, all weights)

Weights are those of the 100 Hz run (`sprint_v3_env_cfg(decimation=2)`); the four smoothness terms are doubled relative to the 50 Hz configuration. Terms are summed each policy step and multiplied by the step time inside mjlab.

### 9.1 Speed and progress

| Term | Weight | What it measures |
|---|---|---|
| `com_forward_progress` | **+4.0** | Whole-robot COM velocity (all bodies plus payload) along the command, ÷ max(\|cmd\|, 0.5), capped at 1.1 × command. Linear: every m/s counts the same at 1 or 6 m/s; lunging earns nothing. |
| `low_speed_linear` | +3.0 | 1 − \|cmd_x − v_x\| / max(min_width, k·\|cmd_x\|) on forward commands: every 0.1 m/s of shortfall costs the same. |
| `speed_beyond_rolling` | +2.0 | clamp((v_x − 3.2) / (cmd − 3.2), 0, 1) for commands > 3.4 m/s: linear credit for speed past rolling. |
| `track_lin_vel_x` | +1.0 | per-command exponential kernel, std 0.1–0.4 scaled with the cap (k 0.4) |
| `track_lin_vel_x_lin` | +0.3 | linear forward tracking (scale 5) |
| `directional_progress` | +1.0 | progress along the command direction, capped at the cap rate, 0.1 slack for the ramp |
| `track_avg_lin_vel_xy` | +0.5 | 1 s average velocity tracking (std 0.1–0.27) |

### 9.2 Gait and coordination

| Term | Weight | What it measures |
|---|---|---|
| `coordinated_stroke` | **+3.0** | Each grounded wheel's backward hub speed relative to the body (all leg joints together), ÷ 3.5 m/s, × exp(−(v_z/0.8)²) against bobbing, mean over 4 legs; gated body 3.2 → 3.8 m/s and command 3.4 → 4.0 m/s. The thrust the wheel ceiling cannot give. |
| `stride_air_time` | +0.5 | Per landing, clamp(air time − 0.1, 0, 0.3) s ÷ step time, from commands 1.0 → 1.5 m/s. Positive stride incentive. |
| `stance_width` | −4.0 | Metres outside 0.30–0.55 m of the front-pair and rear-pair wheel spacing (standing 0.395 m). |
| `wheel_clearance` | −4.0 | Metres by which same-side front/rear wheel centres come closer than 0.25 m (standing 0.52 m). |
| `self_collision` | −4.0 | Metres inside 0.20 m of the closest distance between lower-leg segments (knee → wheel centre) of all 6 leg pairs; a gradient before contact. |
| `self_contact` | −1.0 | Actual leg-leg contacts above 1 N (contact sensor). |

### 9.3 Anti-lifting penalties, relaxed with speed (`speed_relaxed`, gate 0.5 → 1.5 m/s command)

| Term | Weight | Relaxed by | Inner penalty |
|---|---|---|---|
| `wheel_air_dwell` | −1.0 | 90 % | time a wheel stays in the air (grace 0.01 s) |
| `wheel_contact_cycles` | −0.005 | 90 % | wheel touchdown rate |
| `joint_pos_penalty` | −0.5 | 80 % | leg joints away from the standing pose (×3 when standing) |
| `joint_deviation_hip` | −0.1 | 50 % | hip abduction deviation (L1) |
| `ground_reaction_force_moving` | −2e-5 | 50 % | ground force above 100 N while moving |

### 9.4 Turning and sideways

| Term | Weight | What it measures |
|---|---|---|
| `track_ang_vel_z_lin` | **+3.0** | clamp(1 − \|cmd_wz − wz\|, 0, 1): slope everywhere, so a robot that doesn't turn still learns which way is better |
| `track_ang_vel_z` | +1.5 | yaw-rate exp kernel, std 0.3–0.8 |
| `track_lin_vel_y` | +1.5 | lateral exp kernel, std 0.3–0.5 |
| `track_lin_vel_y_lin` | +1.2 | linear lateral tracking (scale 2.5) |

### 9.5 Drift

| Term | Weight | What it measures |
|---|---|---|
| `heading_hold` | −2.0 | \|heading_ref − heading\| in radians (world frame), fully proportional, capped at π, once moving. A deviation stays charged until the robot turns back. |
| `straight_line_bias` | +2.5 | exp(−(wz_filtered/0.05)²), yaw rate low-passed over 1 s, on straight commands, only while v ≥ 85 % of the command |
| `com_off_direction` | −1.0 | \|whole-body COM velocity perpendicular to the command\| (m/s) |
| `off_direction` | −0.5 | velocity off the command direction (dead zone 0.1, cap 1.5) |

### 9.6 Hardware limits

| Term | Weight | What it measures |
|---|---|---|
| `joint_stop_proximity` | −5.0 | radians inside the last 0.1 rad before a hard stop, 12 leg joints |
| `calf_overspeed` | −2.0 | \|q̇\| above 90 % of the calf's 9.52 rad/s no-load speed |
| `hip_thigh_overspeed` | −2.0 | \|q̇\| above 90 % of 19.03 rad/s |
| `joint_torques` | −2e-5 | L2 leg torque |

### 9.7 Energy

| Term | Weight | What it measures |
|---|---|---|
| `cost_of_transport` | −0.4 | Σ\|τ·q̇\| / (m_total·g·max(v, 0.5)), capped at 3; eased to 0.3 × between 3.5 and 4.5 m/s commands so leg strokes are not over-taxed |

### 9.8 Stability and posture

| Term | Weight | What it measures |
|---|---|---|
| `base_height` | −5.0 | height error to the commanded base height |
| `flat_orientation` | −2.5 | orientation error to the commanded pitch/roll (terrain-relative, slopes ≤ 40°) |
| `lin_vel_z` | −2.0 | vertical base velocity² |
| `ang_vel_xy` | −0.05 | roll/pitch rate² |
| `soft_landing` | −0.002 | wheel landing impacts while moving |

### 9.9 Smoothness

| Term | Weight (100 Hz) | Weight (50 Hz) |
|---|---|---|
| `action_rate` (legs) | −0.16 | −0.08 |
| `smoothness` (legs) | −0.08 | −0.04 |
| `wheel_action_rate` | −0.02 | −0.01 |
| `wheel_action_smoothness` | −0.01 | −0.005 |

### 9.10 Standing and stopping

| Term | Weight | What it measures |
|---|---|---|
| `stand_still` | −0.5 | leg motion while commanded to stand |
| `stopping_speed` | −1.0 | planar speed left while the command is ~0 |
| `no_command_motion` | −0.005 | base motion with no command |

---

## 10. Heading hold and drift

### 10.1 Four different things called "heading hold"

| # | What | Where | When it acts |
|---|---|---|---|
| 1 | mjlab's heading command: some robots get yaw commands from their true heading error | xTerra's training config (`heading_control_stiffness = 0.5`) | training only (40 % of robots in v3, 80 % in v2) |
| 2 | `heading_hold` reward | ours, `sprint_v3.py` | training only |
| 3 | **Heading-hold wrapper** in `final.pt` | ours, `scripts/export_final.py --heading-hold KP KI` | **while running** (sim and real) |
| 4 | Driver flag `--heading-hold` (true heading) | ours, `scripts/dev/` | our MuJoCo tests only |

**xTerra's evaluator has none of #2–#4**: it holds a fixed command from step 0. The policy alone never sees its world heading (body-frame inputs only), so it cannot remove a slow heading creep by itself; #3 is the full fix.

### 10.2 The wrapper (#3)

`_HeadingHold` in `scripts/export_final.py` integrates the newest gyro yaw rate (obs[35] / 0.25) into a heading; while no turn is commanded it adds a PI yaw-rate correction (kp 0.5, ki 0.5, ±1 rad/s, anti-windup) to the command the policy sees, and rebuilds the 6-frame command history from the corrected commands. It resets at run start (history frames back-filled), on a turn command (\|wz\| > 0.05) or at ~zero speed command, and declares its state in `deploy.yaml` (`policy_state:`). Scripted and eager versions agree over stateful calls. **Whether xTerra accepts a stateful `final.pt` is unconfirmed** (their exporter docstring allows hidden state "if deploy.yaml says so").

### 10.3 Measured effect on v3 (mjlab, 128 robots, lateral drift in m per 10 m)

| Case | No heading hold | Heading hold (wrapper loop on true heading) |
|---|---|---|
| Flat, no payload, 4–7 m/s | 0.17–0.25 | **0.03–0.09** |
| Rough, no payload, 4–7 m/s | 0.43–0.66 | 0.12–0.19 |
| Flat, 10 kg, 5–7 m/s | 0.30–0.43 (`model_7200`) | 0.04–0.19 (`model_7500`) |
| Flat, 10 kg, COM 7 cm left, 6–7 m/s | — | 0.70–1.15 (`model_7500`) |

Video check (mjlab, 7 m/s, flat, no payload, 20 s): 6.92 m sideways without, **0.44 m with** the wrapper's gyro loop.

### 10.4 Gyro noise and bias (v2 `model_9999`, MuJoCo, 10 kg, 20 s)

The wrapper integrates the gyro, so a constant gyro bias becomes heading error. Measured (one noise seed):

| Gyro | 3 m/s centred | 7 m/s centred |
|---|---|---|
| clean | 0.00 m / 10 m | 0.01 |
| noise ±0.2 rad/s | 0.31 | 0.27 |
| noise + bias ±0.005 rad/s | 0.20–0.83 | 0.28–0.85 |
| noise + bias ±0.01 rad/s | 0.68–1.29 | 0.76–1.35 |

At 7 m/s that is 2–8 m (±0.005) and 7–13 m (±0.01) over ~93 m. Without the wrapper v2 drifted 15–20 m in the same runs. **Fixes:** v3 trains with ±0.01 rad/s gyro bias; standstill bias calibration in the wrapper is proposed (not built).

---

## 11. Training runs (from the logs)

| Run | Dates | Iterations | Time | s / it | Outcome |
|---|---|---|---|---|---|
| v1 Sprint (`sprint_20261111_235727`) | 11–12 Nov | 0–1,040 | 0:33 | 1.8 | NaN crash at 1,040 (fixed with `nan_state` termination); speed cap stuck at 1.0 |
| v1 Sprint resume (`sprint_resume_20261112_004138`) | 12 Nov | 1,000–5,692 | 1:44 | 1.1 | cap frozen at 1.75 m/s for ~2,500 its while terrain level rose; fall EMA 0.15–0.31; stopped. Led to the terrain-decoupled fall gate. |
| v1 Sym (`sym_20261112_013312`) | 12 Nov | 0–8 | — | 3.0 | mirror-augmentation smoke test |
| v2 SprintV2 (`v2_scratch_20261112_033536`) | 12 Nov | 0–9,999 | 8:01 | 2.7 | **completed**; cap 5.0 m/s, yaw cap stuck 0.5, action std rose to 0.86. Our previous best (`model_9999`). |
| v3 D2 attempt 1 (`v3d2_scratch_20261112_223900`) | 12 Nov | 0–317 | 0:29 | 5.2 | stopped by user at ~300; fall EMA 0.31, cap 1.0 |
| v3 D2 attempt 2 (`v3d2_scratch_20261112_234136`) | 12 Nov | 0–99 | 0:13 | 7.4 (battery) | stopped for laptop restart; slowed by evaluation jobs and battery power cap |
| **v3 D2 final, part 1** (`v3d2_scratch_20261113_000220`) | 13 Nov | 0–1,011 | 1:35 | 5.3 | stopped for laptop restart at 1,011 |
| **v3 D2 final, part 2** (`v3d2_resume_20261113_023831`) | 13 Nov | 1,000–7,999 | 9:54 | 4.9 | **completed**; cap 7.75 m/s, yaw 1.5 rad/s, ρ 1.0 → `model_7999` |

Measured throughput: 5.1–5.3 s per iteration at 4,096 × 48 steps on AC power (25 W GPU cap on battery gave 7.5–8.5 s; parallel evaluation jobs gave 10–12.6 s). Self-collision costs ~12 % (4.7 → 5.25 s/it).

### 11.1 Version history (what changed and why)

| Version | Key changes | Reason (measured) |
|---|---|---|
| v1 Sprint | two-fold speed/yaw curriculum (S-Cheetah), sprint command | first high-speed attempt |
| v2 SprintV2 | mirror symmetry augmentation, velocity estimator, terrain-decoupled fall gate, NaN hardening | v1 circling drift, cap frozen by terrain falls, NaN crash |
| v3 SprintV3 | 20 s episodes, 150 m border, instant launches/jumps, turn/straight/skate/stop lanes, box obstacles, 70° fall rule, self-collision on, payload 0–12 kg on the real trunk, robustness ramp to the PS COM range, 18 new reward terms, gyro bias, curriculum persistence | v2: falls on instant 5 and 7 m/s launches, 0.03 rad/s yaw at 3 m/s, 21–39 % rough falls at 4.5–7 m/s with 10 kg, hardware FAIL at 6 m/s, drift with offset payload |

---

## 12. Results

### 12.1 xTerra's evaluator (unmodified) — `model_7999`

Run with `scripts/official_eval.sh` (export → `--check` → `scripts/eval_hs_dhav1w.sh final.pt` in a clean worktree of xTerra's starter commit `b9a62dc`; evaluator files verified byte-identical). The forward sweep to 7 m/s uses the evaluator's documented `--vx` override. Flat ground, no payload, every command applied **instantly from standing**, 8 s per run with the first 2.5 s discarded.

| pass | terrain | runs | falls | vx err rms (m/s) | yaw err rms (rad/s) | CoT | progress (m) | alive fraction |
|---|---|---|---|---|---|---|---|---|
| README pass (flat) | flat | 41 | 0 | 0.081 | 0.102 | 1.27 | 10.10 | 1.00 |
| terrain pass | flat | 17 | 0 | 0.078 | 0.108 | 1.06 | 6.18 | 1.00 |
| terrain pass | uneven | 17 | 0 | 0.077 | 0.124 | 1.11 | 6.11 | 1.00 |
| terrain pass | stairs | 17 | 0 | 0.474 | 0.210 | 3.86 | 1.16 | 1.00 |
| forward sweep to 7 m/s (flat) | flat | 45 | 0 | 0.119 | 0.110 | 1.19 | 15.55 | 1.00 |


**Total: 137 runs, 0 falls.** Self-collision is not reported by the public evaluator.

![xTerra evaluator: commanded vs achieved forward speed](docs/implementation_plan_figures/official_forward.png)

**Forward, lateral and yaw runs (forward sweep pass, flat):**

| pass | axis | cmd | achieved | tracking error (rms) | height (m) | CoT | fell |
|---|---|---|---|---|---|---|---|
| flat, forward sweep to 7 m/s | forward | -2.0 m/s | -2.24 | 0.242 | 0.444 | 0.32 | False |
| flat, forward sweep to 7 m/s | forward | -1.0 m/s | -1.13 | 0.131 | 0.442 | 0.24 | False |
| flat, forward sweep to 7 m/s | forward | -0.5 m/s | -0.58 | 0.078 | 0.446 | 0.20 | False |
| flat, forward sweep to 7 m/s | forward | +0.0 m/s | -0.03 | 0.032 | 0.453 | - | False |
| flat, forward sweep to 7 m/s | forward | +0.5 m/s | +0.57 | 0.111 | 0.494 | 0.32 | False |
| flat, forward sweep to 7 m/s | forward | +1.0 m/s | +1.07 | 0.068 | 0.509 | 0.26 | False |
| flat, forward sweep to 7 m/s | forward | +1.5 m/s | +1.47 | 0.039 | 0.511 | 0.32 | False |
| flat, forward sweep to 7 m/s | forward | +2.0 m/s | +1.84 | 0.163 | 0.510 | 0.47 | False |
| flat, forward sweep to 7 m/s | forward | +2.5 m/s | +2.23 | 0.274 | 0.510 | 0.42 | False |
| flat, forward sweep to 7 m/s | forward | +3.0 m/s | +2.61 | 0.391 | 0.509 | 0.42 | False |
| flat, forward sweep to 7 m/s | forward | +4.0 m/s | +3.86 | 0.142 | 0.511 | 0.53 | False |
| flat, forward sweep to 7 m/s | forward | +5.0 m/s | +4.76 | 0.251 | 0.512 | 0.64 | False |
| flat, forward sweep to 7 m/s | forward | +6.0 m/s | +5.61 | 0.410 | 0.500 | 0.79 | False |
| flat, forward sweep to 7 m/s | forward | +7.0 m/s | +5.77 | 1.244 | 0.504 | 0.82 | False |
| flat, forward sweep to 7 m/s | lateral | -1.5 m/s | -1.43 | 0.075 | 0.493 | 0.95 | False |
| flat, forward sweep to 7 m/s | lateral | -1.0 m/s | -1.12 | 0.131 | 0.487 | 0.86 | False |
| flat, forward sweep to 7 m/s | lateral | -0.5 m/s | -0.61 | 0.115 | 0.479 | 0.65 | False |
| flat, forward sweep to 7 m/s | lateral | +0.0 m/s | +0.00 | 0.000 | 0.453 | - | False |
| flat, forward sweep to 7 m/s | lateral | +0.5 m/s | +0.63 | 0.130 | 0.479 | 0.66 | False |
| flat, forward sweep to 7 m/s | lateral | +1.0 m/s | +1.14 | 0.148 | 0.487 | 0.87 | False |
| flat, forward sweep to 7 m/s | lateral | +1.5 m/s | +1.45 | 0.056 | 0.493 | 0.95 | False |
| flat, forward sweep to 7 m/s | yaw | -2.0 rad/s | -1.45 | 0.588 | 0.447 | 2.60 | False |
| flat, forward sweep to 7 m/s | yaw | -1.5 rad/s | -1.06 | 0.474 | 0.450 | 3.26 | False |
| flat, forward sweep to 7 m/s | yaw | -1.0 rad/s | -0.71 | 0.312 | 0.455 | 3.82 | False |
| flat, forward sweep to 7 m/s | yaw | -0.5 rad/s | -0.30 | 0.211 | 0.462 | 1.68 | False |
| flat, forward sweep to 7 m/s | yaw | +0.0 rad/s | -0.00 | 0.000 | 0.453 | - | False |
| flat, forward sweep to 7 m/s | yaw | +0.5 rad/s | +0.31 | 0.204 | 0.461 | 1.58 | False |
| flat, forward sweep to 7 m/s | yaw | +1.0 rad/s | +0.68 | 0.335 | 0.453 | 3.64 | False |
| flat, forward sweep to 7 m/s | yaw | +1.5 rad/s | +1.03 | 0.497 | 0.450 | 3.49 | False |
| flat, forward sweep to 7 m/s | yaw | +2.0 rad/s | +1.45 | 0.588 | 0.449 | 2.35 | False |


**Terrain pass (flat, uneven, stairs):**

| terrain | axis | cmd | achieved | fell |
|---|---|---|---|---|
| flat | forward | -1.5 | -1.69 | False |
| flat | forward | -0.5 | -0.58 | False |
| flat | forward | +0.0 | -0.03 | False |
| flat | forward | +0.5 | +0.56 | False |
| flat | forward | +1.0 | +1.07 | False |
| flat | forward | +1.5 | +1.47 | False |
| flat | forward | +2.0 | +1.84 | False |
| flat | lateral | -1.0 | -1.13 | False |
| flat | lateral | -0.5 | -0.61 | False |
| flat | lateral | +0.0 | +0.00 | False |
| flat | lateral | +0.5 | +0.63 | False |
| flat | lateral | +1.0 | +1.14 | False |
| flat | yaw | -1.5 | -1.08 | False |
| flat | yaw | -0.5 | -0.30 | False |
| flat | yaw | +0.0 | -0.00 | False |
| flat | yaw | +0.5 | +0.31 | False |
| flat | yaw | +1.5 | +1.04 | False |
| uneven | forward | -1.5 | -1.66 | False |
| uneven | forward | -0.5 | -0.57 | False |
| uneven | forward | +0.0 | -0.03 | False |
| uneven | forward | +0.5 | +0.56 | False |
| uneven | forward | +1.0 | +1.05 | False |
| uneven | forward | +1.5 | +1.47 | False |
| uneven | forward | +2.0 | +1.85 | False |
| uneven | lateral | -1.0 | -1.12 | False |
| uneven | lateral | -0.5 | -0.58 | False |
| uneven | lateral | +0.0 | +0.00 | False |
| uneven | lateral | +0.5 | +0.55 | False |
| uneven | lateral | +1.0 | +1.12 | False |
| uneven | yaw | -1.5 | -1.08 | False |
| uneven | yaw | -0.5 | -0.30 | False |
| uneven | yaw | +0.0 | -0.00 | False |
| uneven | yaw | +0.5 | +0.31 | False |
| uneven | yaw | +1.5 | +1.04 | False |
| stairs | forward | -1.5 | -0.00 | False |
| stairs | forward | -0.5 | -0.01 | False |
| stairs | forward | +0.0 | -0.03 | False |
| stairs | forward | +0.5 | +0.08 | False |
| stairs | forward | +1.0 | +0.04 | False |
| stairs | forward | +1.5 | +0.04 | False |
| stairs | forward | +2.0 | +0.15 | False |
| stairs | lateral | -1.0 | -0.05 | False |
| stairs | lateral | -0.5 | -0.02 | False |
| stairs | lateral | +0.0 | +0.00 | False |
| stairs | lateral | +0.5 | +0.02 | False |
| stairs | lateral | +1.0 | -0.02 | False |
| stairs | yaw | -1.5 | -1.08 | False |
| stairs | yaw | -0.5 | -0.30 | False |
| stairs | yaw | +0.0 | -0.00 | False |
| stairs | yaw | +0.5 | +0.31 | False |
| stairs | yaw | +1.5 | +1.04 | False |


On stairs the policy does not climb (≤ 0.15 m/s forward at commands up to 2 m/s) but does not fall.

**Base-pose commands (forward sweep pass):** the errors equal the commanded offsets, i.e. **the policy ignores pose commands** (it holds its trained posture). This costs the pose-tracking metrics.

| cmd height | cmd pitch | cmd roll | height err rms | pitch err rms | roll err rms | fell |
|---|---|---|---|---|---|---|
| -0.30 | +0.00 | +0.00 | 0.309 | 0.045 | 0.002 | False |
| -0.15 | +0.00 | +0.00 | 0.161 | 0.047 | 0.002 | False |
| +0.00 | +0.00 | +0.00 | 0.012 | 0.049 | 0.001 | False |
| +0.03 | +0.00 | +0.00 | 0.012 | 0.049 | 0.001 | False |
| +0.05 | +0.00 | +0.00 | 0.037 | 0.049 | 0.001 | False |
| +0.00 | -0.30 | +0.00 | 0.012 | 0.249 | 0.000 | False |
| +0.00 | -0.15 | +0.00 | 0.012 | 0.099 | 0.001 | False |
| +0.00 | +0.00 | +0.00 | 0.012 | 0.049 | 0.001 | False |
| +0.00 | +0.15 | +0.00 | 0.013 | 0.196 | 0.002 | False |
| +0.00 | +0.30 | +0.00 | 0.014 | 0.344 | 0.002 | False |
| +0.00 | +0.00 | -0.20 | 0.013 | 0.048 | 0.180 | False |
| +0.00 | +0.00 | -0.10 | 0.013 | 0.048 | 0.089 | False |
| +0.00 | +0.00 | +0.00 | 0.012 | 0.049 | 0.001 | False |
| +0.00 | +0.00 | +0.10 | 0.013 | 0.049 | 0.092 | False |
| +0.00 | +0.00 | +0.20 | 0.013 | 0.049 | 0.183 | False |


**Leaderboard context** (xTerra README, updated 13 Nov): ranked teams (no fall and no self-collision in any scenario) reach up to 8.43 m/s "max vx", with most between 5.0 and 6.4 m/s; xTerra's baseline is 5.54 m/s. Team 8914's current entry (a teammate's run-14 policy, 50 Hz, LSTM) shows 6.01 m/s but is **not ranked because it fell**. If "max vx" is the same measurement as our forward sweep (unconfirmed), v3's 5.77 m/s with no falls would sit between 6.01 and 5.73.

### 12.2 mjlab per-speed results — final checkpoint, no payload

128 robots, 8 s per speed, launched from standing through the trained ramp. "Other terminations" are `bad_root_state` (speed > 12 m/s or spin > 20 rad/s) and `base_contact`. On rough ground these start at 4 m/s and happen late (6.4–7.6 s); the rough evaluation area is only 120 m wide plus a 10 m border, so robots driving off its edge is a likely cause, **not verified**. They never happen on the flat plane.

![v3 final checkpoint, no payload: speed and drift](docs/implementation_plan_figures/v3_final_nopayload.png)

**Flat, no payload, no heading hold (`model_7999`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.58 | 1.15 | 0.003 | 0.8 | 0.09 | roll | 0.95 | 0.00 | 0.96 | 0 | 0 |
| 1.0 | 1.11 | 1.11 | 0.007 | 1.2 | 0.11 | bound | 0.88 | 0.00 | 2.28 | 0 | 0 |
| 1.5 | 1.51 | 1.00 | 0.008 | 1.4 | 0.13 | bound | 0.85 | 0.00 | 2.28 | 0 | 0 |
| 2.0 | 1.90 | 0.95 | 0.009 | 1.6 | 0.13 | bound | 0.86 | 0.00 | 1.27 | 0 | 0 |
| 2.5 | 2.32 | 0.93 | 0.011 | 1.6 | 0.18 | roll | 0.95 | 0.00 | 0.61 | 0 | 0 |
| 3.0 | 2.83 | 0.94 | 0.048 | 2.0 | 0.20 | mixed | 0.60 | 0.00 | 3.57 | 0 | 0 |
| 3.5 | 3.48 | 0.99 | 0.062 | 2.4 | 0.21 | mixed | 0.00 | 0.00 | 3.22 | 0 | 0 |
| 4.0 | 4.03 | 1.01 | 0.051 | 2.2 | 0.19 | mixed | 0.00 | 0.00 | 3.58 | 0 | 0 |
| 4.5 | 4.58 | 1.02 | 0.062 | 3.0 | 0.25 | mixed | 0.00 | 0.00 | 3.67 | 0 | 0 |
| 5.0 | 5.02 | 1.00 | 0.069 | 2.9 | 0.23 | mixed | 0.00 | 0.00 | 3.76 | 0 | 0 |
| 5.5 | 5.47 | 0.99 | 0.078 | 2.5 | 0.21 | mixed | 0.00 | 0.00 | 3.80 | 0 | 0 |
| 6.0 | 5.97 | 0.99 | 0.087 | 2.4 | 0.19 | mixed | 0.00 | 0.01 | 3.80 | 0 | 0 |
| 6.5 | 6.54 | 1.01 | 0.107 | 2.2 | 0.19 | mixed | 0.00 | 0.05 | 3.77 | 0 | 0 |
| 7.0 | 7.20 | 1.03 | 0.121 | 2.1 | 0.17 | mixed+fly | 0.00 | 0.14 | 3.69 | 0 | 0 |


**Flat, no payload, heading hold (`model_7999`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.58 | 1.16 | 0.004 | 0.2 | 0.04 | roll | 0.94 | 0.00 | 1.11 | 0 | 0 |
| 1.0 | 1.11 | 1.11 | 0.008 | 0.2 | 0.04 | mixed | 0.86 | 0.00 | 2.20 | 0 | 0 |
| 1.5 | 1.51 | 1.01 | 0.011 | 0.2 | 0.04 | mixed | 0.83 | 0.00 | 2.18 | 0 | 0 |
| 2.0 | 1.90 | 0.95 | 0.010 | 0.2 | 0.03 | bound | 0.86 | 0.00 | 1.32 | 0 | 0 |
| 2.5 | 2.33 | 0.93 | 0.015 | 0.3 | 0.03 | roll | 0.92 | 0.00 | 0.85 | 0 | 0 |
| 3.0 | 2.82 | 0.94 | 0.045 | 0.9 | 0.05 | mixed | 0.66 | 0.00 | 3.11 | 0 | 0 |
| 3.5 | 3.48 | 0.99 | 0.062 | 0.2 | 0.02 | mixed | 0.00 | 0.00 | 3.21 | 0 | 0 |
| 4.0 | 4.03 | 1.01 | 0.051 | 0.2 | 0.03 | mixed | 0.00 | 0.00 | 3.58 | 0 | 0 |
| 4.5 | 4.58 | 1.02 | 0.062 | 0.2 | 0.04 | mixed | 0.00 | 0.00 | 3.68 | 0 | 0 |
| 5.0 | 5.02 | 1.00 | 0.070 | 0.2 | 0.04 | mixed | 0.00 | 0.00 | 3.75 | 0 | 0 |
| 5.5 | 5.47 | 0.99 | 0.078 | 0.2 | 0.05 | mixed | 0.00 | 0.00 | 3.79 | 0 | 0 |
| 6.0 | 5.96 | 0.99 | 0.088 | 0.2 | 0.05 | mixed | 0.00 | 0.01 | 3.80 | 0 | 0 |
| 6.5 | 6.54 | 1.01 | 0.108 | 0.3 | 0.06 | mixed | 0.00 | 0.05 | 3.77 | 0 | 0 |
| 7.0 | 7.20 | 1.03 | 0.122 | 0.4 | 0.09 | mixed+fly | 0.00 | 0.14 | 3.69 | 0 | 0 |


**Rough, no payload, no heading hold (`model_7999`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.57 | 1.13 | 0.020 | 2.1 | 0.29 | roll | 0.95 | 0.00 | 1.09 | 0 | 0 |
| 1.0 | 1.09 | 1.09 | 0.036 | 2.9 | 0.29 | mixed | 0.74 | 0.00 | 2.96 | 0 | 0 |
| 1.5 | 1.52 | 1.01 | 0.051 | 2.8 | 0.28 | mixed | 0.57 | 0.01 | 4.09 | 0 | 0 |
| 2.0 | 1.94 | 0.97 | 0.049 | 2.8 | 0.30 | mixed | 0.57 | 0.02 | 3.93 | 1/128 (0.8 %) | 0 |
| 2.5 | 2.36 | 0.94 | 0.053 | 3.3 | 0.36 | mixed | 0.52 | 0.03 | 4.55 | 0 | 0 |
| 3.0 | 2.85 | 0.95 | 0.072 | 3.9 | 0.37 | mixed | 0.36 | 0.03 | 6.04 | 0 | 0 |
| 3.5 | 3.51 | 0.98 | 0.102 | 5.1 | 0.39 | mixed+fly | 0.00 | 0.07 | 5.33 | 1/128 (0.8 %) | 0 |
| 4.0 | 4.01 | 0.99 | 0.107 | 5.0 | 0.43 | mixed+fly | 0.00 | 0.09 | 5.27 | 4/128 (3.1 %) | 12 bad_root_state |
| 4.5 | 4.47 | 0.99 | 0.117 | 6.3 | 0.63 | mixed+fly | 0.00 | 0.12 | 5.09 | 3/128 (2.3 %) | 24 bad_root_state |
| 5.0 | 4.94 | 0.98 | 0.119 | 5.6 | 0.50 | mixed+fly | 0.00 | 0.12 | 5.03 | 4/128 (3.1 %) | 19 bad_root_state |
| 5.5 | 5.23 | 0.94 | 0.143 | 6.8 | 0.66 | mixed+fly | 0.00 | 0.17 | 5.07 | 6/128 (4.7 %) | 1 base_contact, 40 bad_root_state |
| 6.0 | 5.65 | 0.93 | 0.149 | 6.0 | 0.61 | mixed+fly | 0.00 | 0.19 | 4.94 | 2/128 (1.6 %) | 33 bad_root_state |
| 6.5 | 5.90 | 0.90 | 0.165 | 6.3 | 0.63 | mixed+fly | 0.00 | 0.21 | 4.74 | 7/128 (5.5 %) | 32 bad_root_state |
| 7.0 | 6.01 | 0.85 | 0.172 | 5.3 | 0.54 | mixed+fly | 0.00 | 0.25 | 4.73 | 0 | 37 bad_root_state |


**Rough, no payload, heading hold (`model_7999`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.57 | 1.14 | 0.024 | 0.5 | 0.04 | roll | 0.94 | 0.00 | 1.19 | 0 | 0 |
| 1.0 | 1.09 | 1.09 | 0.045 | 0.7 | 0.05 | mixed | 0.69 | 0.00 | 3.29 | 0 | 0 |
| 1.5 | 1.52 | 1.02 | 0.052 | 0.6 | 0.06 | mixed | 0.57 | 0.01 | 3.85 | 0 | 0 |
| 2.0 | 1.94 | 0.97 | 0.049 | 0.8 | 0.06 | mixed | 0.58 | 0.02 | 3.96 | 0 | 0 |
| 2.5 | 2.38 | 0.95 | 0.049 | 0.7 | 0.06 | mixed | 0.57 | 0.02 | 4.24 | 2/128 (1.6 %) | 0 |
| 3.0 | 2.85 | 0.95 | 0.080 | 1.3 | 0.12 | mixed | 0.33 | 0.05 | 6.00 | 1/128 (0.8 %) | 0 |
| 3.5 | 3.50 | 0.99 | 0.107 | 2.6 | 0.09 | mixed+fly | 0.00 | 0.08 | 5.40 | 2/128 (1.6 %) | 0 |
| 4.0 | 4.00 | 0.99 | 0.113 | 2.3 | 0.12 | mixed+fly | 0.00 | 0.09 | 5.32 | 3/128 (2.3 %) | 16 bad_root_state |
| 4.5 | 4.44 | 0.98 | 0.126 | 2.4 | 0.14 | mixed+fly | 0.00 | 0.12 | 5.27 | 4/128 (3.1 %) | 18 bad_root_state |
| 5.0 | 4.90 | 0.98 | 0.130 | 2.2 | 0.14 | mixed+fly | 0.00 | 0.14 | 5.26 | 2/128 (1.6 %) | 27 bad_root_state |
| 5.5 | 5.23 | 0.95 | 0.157 | 3.7 | 0.19 | mixed+fly | 0.00 | 0.16 | 5.00 | 1/128 (0.8 %) | 34 bad_root_state |
| 6.0 | 5.61 | 0.93 | 0.154 | 2.7 | 0.12 | mixed+fly | 0.00 | 0.19 | 4.89 | 3/128 (2.3 %) | 39 bad_root_state |
| 6.5 | 5.85 | 0.90 | 0.167 | 2.4 | 0.16 | mixed+fly | 0.00 | 0.21 | 4.77 | 3/128 (2.3 %) | 36 bad_root_state |
| 7.0 | 6.03 | 0.86 | 0.183 | 3.8 | 0.16 | mixed+fly | 0.00 | 0.25 | 4.70 | 5/128 (3.9 %) | 40 bad_root_state |


### 12.3 mjlab per-speed results — 10 kg payload

Payload COM offset random within ±2.5 cm (x, y) and −3 to +10 cm (z) unless stated.

**Flat, 10 kg, no heading hold (`model_7200`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.66 | 1.32 | 0.003 | 1.7 | 0.18 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 1.0 | 1.16 | 1.16 | 0.016 | 6.0 | 0.53 | roll | 0.98 | 0.00 | 0.46 | 0 | 0 |
| 1.5 | 1.50 | 0.98 | 0.048 | 16.0 | 1.12 | mixed | 0.88 | 0.00 | 2.76 | 0 | 0 |
| 2.0 | 1.95 | 0.97 | 0.025 | 7.0 | 0.51 | roll | 0.95 | 0.00 | 1.02 | 0 | 0 |
| 2.5 | 2.37 | 0.94 | 0.017 | 5.4 | 0.40 | roll | 1.00 | 0.00 | 0.07 | 0 | 0 |
| 3.0 | 2.88 | 0.95 | 0.038 | 7.5 | 0.55 | mixed | 0.64 | 0.00 | 2.98 | 0 | 0 |
| 3.5 | 3.57 | 1.02 | 0.096 | 3.7 | 0.28 | mixed | 0.17 | 0.00 | 3.23 | 0 | 0 |
| 4.0 | 4.05 | 1.01 | 0.088 | 2.8 | 0.26 | trot | 0.02 | 0.00 | 2.76 | 0 | 0 |
| 4.5 | 4.51 | 1.00 | 0.105 | 3.4 | 0.26 | trot | 0.00 | 0.00 | 3.01 | 0 | 0 |
| 5.0 | 4.96 | 0.99 | 0.133 | 3.5 | 0.30 | trot | 0.00 | 0.00 | 3.28 | 0 | 0 |
| 5.5 | 5.52 | 1.00 | 0.128 | 4.4 | 0.36 | mixed | 0.00 | 0.00 | 3.42 | 0 | 0 |
| 6.0 | 6.07 | 1.01 | 0.109 | 4.9 | 0.41 | mixed | 0.00 | 0.00 | 3.41 | 0 | 0 |
| 6.5 | 6.54 | 1.00 | 0.121 | 5.0 | 0.43 | mixed | 0.00 | 0.00 | 3.38 | 0 | 0 |
| 7.0 | 6.73 | 0.96 | 0.134 | 4.8 | 0.43 | mixed | 0.00 | 0.00 | 3.43 | 0 | 0 |


**Rough, 10 kg, no heading hold (`model_7200`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.60 | 1.21 | 0.023 | 3.3 | 0.32 | roll | 0.98 | 0.00 | 0.36 | 0 | 0 |
| 1.0 | 1.14 | 1.14 | 0.028 | 2.5 | 0.25 | roll | 0.93 | 0.00 | 1.27 | 0 | 0 |
| 1.5 | 1.54 | 1.03 | 0.038 | 5.0 | 0.40 | mixed | 0.80 | 0.00 | 2.49 | 0 | 0 |
| 2.0 | 2.00 | 0.99 | 0.052 | 8.5 | 0.72 | mixed | 0.68 | 0.00 | 3.98 | 1/128 (0.8 %) | 0 |
| 2.5 | 2.43 | 0.96 | 0.062 | 9.9 | 0.81 | mixed | 0.59 | 0.01 | 4.58 | 0 | 1 base_contact |
| 3.0 | 2.94 | 0.97 | 0.090 | 9.4 | 0.80 | mixed | 0.30 | 0.01 | 6.13 | 0 | 0 |
| 3.5 | 3.60 | 1.00 | 0.166 | 6.5 | 0.53 | trot | 0.09 | 0.04 | 5.44 | 5/128 (3.9 %) | 0 |
| 4.0 | 4.06 | 1.01 | 0.149 | 5.3 | 0.53 | trot | 0.01 | 0.04 | 5.16 | 15/128 (11.7 %) | 7 bad_root_state |
| 4.5 | 4.47 | 0.99 | 0.169 | 5.5 | 0.48 | trot | 0.00 | 0.05 | 5.11 | 10/128 (7.8 %) | 9 bad_root_state |
| 5.0 | 4.77 | 0.95 | 0.188 | 7.5 | 0.68 | trot+fly | 0.00 | 0.05 | 5.18 | 9/128 (7.0 %) | 22 bad_root_state |
| 5.5 | 5.12 | 0.92 | 0.186 | 7.4 | 0.67 | mixed+fly | 0.00 | 0.06 | 5.41 | 7/128 (5.5 %) | 28 bad_root_state |
| 6.0 | 5.25 | 0.86 | 0.192 | 9.3 | 0.72 | mixed+fly | 0.00 | 0.08 | 5.65 | 7/128 (5.5 %) | 31 bad_root_state |
| 6.5 | 5.46 | 0.83 | 0.187 | 7.7 | 0.70 | mixed+fly | 0.00 | 0.07 | 5.31 | 4/128 (3.1 %) | 37 bad_root_state |
| 7.0 | 5.37 | 0.76 | 0.191 | 7.6 | 0.72 | mixed+fly | 0.00 | 0.07 | 5.53 | 4/128 (3.1 %) | 39 bad_root_state |


**Flat, 10 kg, heading hold (`model_7500`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.67 | 1.35 | 0.005 | 0.5 | 0.06 | roll | 0.97 | 0.00 | 0.65 | 0 | 0 |
| 1.0 | 1.17 | 1.17 | 0.024 | 0.8 | 0.08 | mixed | 0.90 | 0.00 | 1.95 | 0 | 0 |
| 1.5 | 1.55 | 1.03 | 0.024 | 0.8 | 0.09 | roll | 0.96 | 0.00 | 0.68 | 0 | 0 |
| 2.0 | 1.95 | 0.97 | 0.018 | 0.7 | 0.07 | roll | 0.99 | 0.00 | 0.23 | 0 | 0 |
| 2.5 | 2.40 | 0.96 | 0.011 | 0.5 | 0.05 | roll | 0.99 | 0.00 | 0.13 | 0 | 0 |
| 3.0 | 2.88 | 0.96 | 0.026 | 0.9 | 0.07 | mixed | 0.78 | 0.00 | 3.81 | 0 | 0 |
| 3.5 | 3.45 | 0.99 | 0.074 | 0.3 | 0.03 | trot | 0.35 | 0.00 | 3.32 | 0 | 0 |
| 4.0 | 3.99 | 1.00 | 0.161 | 0.4 | 0.03 | trot | 0.04 | 0.00 | 3.34 | 0 | 0 |
| 4.5 | 4.57 | 1.02 | 0.152 | 0.6 | 0.04 | trot | 0.00 | 0.00 | 3.58 | 0 | 0 |
| 5.0 | 5.07 | 1.01 | 0.157 | 0.5 | 0.04 | trot | 0.00 | 0.00 | 3.63 | 0 | 0 |
| 5.5 | 5.55 | 1.01 | 0.147 | 0.4 | 0.04 | mixed | 0.00 | 0.00 | 3.74 | 0 | 0 |
| 6.0 | 6.01 | 1.00 | 0.135 | 0.4 | 0.05 | mixed | 0.00 | 0.00 | 3.58 | 0 | 0 |
| 6.5 | 6.44 | 0.99 | 0.134 | 0.5 | 0.10 | mixed | 0.00 | 0.00 | 3.76 | 0 | 0 |
| 7.0 | 6.67 | 0.95 | 0.142 | 0.5 | 0.19 | mixed | 0.00 | 0.00 | 3.86 | 0 | 0 |


**Rough, 10 kg, heading hold (`model_7500`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.65 | 1.31 | 0.034 | 0.7 | 0.07 | roll | 0.93 | 0.00 | 1.21 | 0 | 0 |
| 1.0 | 1.15 | 1.15 | 0.041 | 0.8 | 0.06 | mixed | 0.82 | 0.00 | 2.94 | 0 | 0 |
| 1.5 | 1.54 | 1.02 | 0.040 | 0.8 | 0.08 | mixed | 0.82 | 0.00 | 2.26 | 0 | 0 |
| 2.0 | 1.98 | 0.99 | 0.044 | 0.7 | 0.07 | mixed | 0.72 | 0.00 | 2.97 | 0 | 0 |
| 2.5 | 2.44 | 0.97 | 0.053 | 1.3 | 0.11 | mixed | 0.67 | 0.01 | 3.55 | 1/128 (0.8 %) | 0 |
| 3.0 | 2.90 | 0.97 | 0.066 | 1.5 | 0.13 | mixed | 0.45 | 0.01 | 6.15 | 1/128 (0.8 %) | 0 |
| 3.5 | 3.47 | 0.98 | 0.119 | 2.0 | 0.10 | trot | 0.16 | 0.03 | 5.94 | 9/128 (7.0 %) | 0 |
| 4.0 | 3.98 | 0.99 | 0.167 | 2.1 | 0.10 | trot | 0.02 | 0.03 | 5.13 | 3/128 (2.3 %) | 15 bad_root_state |
| 4.5 | 4.41 | 0.97 | 0.195 | 3.2 | 0.15 | trot+fly | 0.00 | 0.05 | 5.40 | 8/128 (6.2 %) | 1 base_contact, 15 bad_root_state |
| 5.0 | 4.69 | 0.93 | 0.208 | 3.2 | 0.20 | mixed+fly | 0.00 | 0.06 | 5.72 | 12/128 (9.4 %) | 2 base_contact, 30 bad_root_state |
| 5.5 | 5.10 | 0.93 | 0.197 | 3.9 | 0.14 | mixed+fly | 0.00 | 0.06 | 5.53 | 4/128 (3.1 %) | 33 bad_root_state |
| 6.0 | 5.23 | 0.87 | 0.198 | 3.3 | 0.16 | mixed+fly | 0.00 | 0.07 | 5.66 | 8/128 (6.2 %) | 2 base_contact, 30 bad_root_state |
| 6.5 | 5.34 | 0.82 | 0.186 | 1.8 | 0.15 | mixed+fly | 0.00 | 0.07 | 5.82 | 3/128 (2.3 %) | 41 bad_root_state |
| 7.0 | 5.31 | 0.76 | 0.191 | 1.9 | 0.19 | mixed+fly | 0.00 | 0.07 | 5.88 | 9/128 (7.0 %) | 32 bad_root_state |


### 12.4 mjlab per-speed results — 10 kg with the robot's COM 7 cm to the left (PS worst case sideways)

**Flat, 10 kg, COM 7 cm left, heading hold (`model_7500`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.62 | 1.25 | 0.006 | 0.6 | 0.11 | roll | 0.96 | 0.00 | 0.63 | 0 | 0 |
| 1.0 | 1.16 | 1.16 | 0.001 | 0.5 | 0.08 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 1.5 | 1.49 | 0.99 | 0.004 | 0.7 | 0.23 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 2.0 | 1.94 | 0.97 | 0.009 | 0.4 | 0.20 | mixed | 0.82 | 0.00 | 3.81 | 0 | 0 |
| 2.5 | 2.44 | 0.98 | 0.014 | 1.2 | 0.30 | mixed | 0.32 | 0.00 | 7.29 | 0 | 0 |
| 3.0 | 2.95 | 0.98 | 0.025 | 1.4 | 0.09 | mixed | 0.21 | 0.00 | 5.13 | 0 | 0 |
| 3.5 | 3.53 | 1.01 | 0.138 | 0.4 | 0.04 | trot | 0.02 | 0.00 | 3.62 | 0 | 0 |
| 4.0 | 4.01 | 1.00 | 0.161 | 1.4 | 0.19 | trot | 0.00 | 0.00 | 4.84 | 0 | 0 |
| 4.5 | 4.46 | 0.99 | 0.212 | 2.1 | 0.16 | trot | 0.00 | 0.00 | 3.79 | 0 | 0 |
| 5.0 | 4.92 | 0.98 | 0.234 | 1.5 | 0.16 | trot | 0.00 | 0.00 | 3.69 | 0 | 0 |
| 5.5 | 5.32 | 0.97 | 0.213 | 2.5 | 0.28 | mixed+fly | 0.00 | 0.05 | 3.57 | 0 | 0 |
| 6.0 | 5.63 | 0.94 | 0.222 | 2.5 | 0.70 | mixed+fly | 0.00 | 0.10 | 3.46 | 0 | 0 |
| 6.5 | 5.75 | 0.88 | 0.237 | 1.0 | 0.94 | mixed+fly | 0.00 | 0.11 | 3.37 | 0 | 0 |
| 7.0 | 5.81 | 0.82 | 0.240 | 1.9 | 1.15 | mixed+fly | 0.00 | 0.11 | 3.29 | 0 | 0 |


**Rough, 10 kg, COM 7 cm left, heading hold (`model_7500`)**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.61 | 1.21 | 0.033 | 1.1 | 0.14 | roll | 0.92 | 0.00 | 1.04 | 0 | 0 |
| 1.0 | 1.12 | 1.12 | 0.039 | 1.1 | 0.11 | mixed | 0.84 | 0.00 | 1.48 | 0 | 0 |
| 1.5 | 1.52 | 1.01 | 0.042 | 1.1 | 0.15 | mixed | 0.76 | 0.00 | 2.09 | 0 | 0 |
| 2.0 | 2.01 | 1.00 | 0.055 | 1.8 | 0.17 | mixed | 0.52 | 0.00 | 5.65 | 0 | 0 |
| 2.5 | 2.48 | 0.99 | 0.060 | 1.7 | 0.22 | mixed | 0.29 | 0.01 | 7.52 | 1/128 (0.8 %) | 0 |
| 3.0 | 2.94 | 0.98 | 0.089 | 3.0 | 0.22 | mixed | 0.19 | 0.01 | 7.00 | 1/128 (0.8 %) | 0 |
| 3.5 | 3.49 | 0.99 | 0.166 | 2.5 | 0.16 | mixed | 0.02 | 0.04 | 5.58 | 14/128 (10.9 %) | 0 |
| 4.0 | 3.90 | 0.97 | 0.200 | 2.8 | 0.23 | trot | 0.00 | 0.04 | 5.83 | 10/128 (7.8 %) | 12 bad_root_state |
| 4.5 | 4.30 | 0.95 | 0.238 | 3.9 | 0.24 | trot+fly | 0.00 | 0.06 | 5.28 | 10/128 (7.8 %) | 17 bad_root_state |
| 5.0 | 4.62 | 0.92 | 0.246 | 4.2 | 0.24 | mixed+fly | 0.00 | 0.07 | 5.25 | 9/128 (7.0 %) | 15 bad_root_state |
| 5.5 | 4.83 | 0.88 | 0.244 | 3.5 | 0.47 | mixed+fly | 0.00 | 0.09 | 5.02 | 16/128 (12.5 %) | 15 bad_root_state |
| 6.0 | 4.97 | 0.82 | 0.248 | 2.7 | 0.63 | mixed+fly | 0.00 | 0.12 | 5.01 | 17/128 (13.3 %) | 1 base_contact, 12 bad_root_state |
| 6.5 | 4.90 | 0.75 | 0.254 | 2.9 | 0.68 | mixed+fly | 0.00 | 0.12 | 5.23 | 22/128 (17.2 %) | 28 bad_root_state |
| 7.0 | 4.88 | 0.69 | 0.259 | 3.2 | 0.72 | mixed+fly | 0.00 | 0.11 | 5.19 | 18/128 (14.1 %) | 21 bad_root_state |


With the payload on the left the front-right wheel is unloaded and lifts 70–80 % of the time at 2.5–3 m/s (three-wheel rolling).

### 12.5 v2 against v3 (same test: mjlab, 10 kg, no heading hold)

![v2 model_9999 vs v3 model_7200: achieved speed and terminations](docs/implementation_plan_figures/speed_v2_vs_v3.png)

v2 had no 70° termination, so its failures appear as `bad_root_state` / `base_contact`; the figure therefore compares all terminations.

**v2 `model_9999`, flat, 10 kg**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.48 | 0.97 | 0.000 | 0.3 | 0.05 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 1.0 | 0.86 | 0.86 | 0.001 | 0.2 | 0.04 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 1.5 | 1.31 | 0.87 | 0.003 | 0.4 | 0.03 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 2.0 | 1.80 | 0.90 | 0.004 | 0.5 | 0.03 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 2.5 | 2.36 | 0.94 | 0.007 | 0.8 | 0.05 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 3.0 | 2.84 | 0.95 | 0.011 | 1.4 | 0.06 | roll | 1.00 | 0.00 | 0.04 | 0 | 0 |
| 3.5 | 3.25 | 0.93 | 0.004 | 0.5 | 0.05 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 4.0 | 3.61 | 0.90 | 0.096 | 6.5 | 0.38 | mixed | 0.54 | 0.00 | 1.68 | 0 | 0 |
| 4.5 | 4.24 | 0.94 | 0.231 | 5.9 | 0.53 | trot | 0.21 | 0.00 | 2.69 | 0 | 0 |
| 5.0 | 4.96 | 0.99 | 0.145 | 6.4 | 0.55 | trot | 0.00 | 0.00 | 2.59 | 0 | 0 |
| 5.5 | 5.57 | 1.00 | 0.100 | 10.7 | 0.85 | mixed | 0.00 | 0.00 | 3.04 | 0 | 0 |
| 6.0 | 5.87 | 0.96 | 0.100 | 15.0 | 1.20 | mixed | 0.00 | 0.00 | 3.39 | 0 | 0 |
| 6.5 | 6.02 | 0.89 | 0.106 | 18.7 | 1.53 | mixed | 0.00 | 0.01 | 3.48 | 0 | 0 |
| 7.0 | 6.09 | 0.83 | 0.111 | 21.6 | 1.78 | mixed | 0.00 | 0.03 | 3.52 | 0 | 0 |


**v2 `model_9999`, rough, 10 kg**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.51 | 1.03 | 0.036 | 2.3 | 0.26 | roll | 0.99 | 0.00 | 0.17 | 0 | 0 |
| 1.0 | 0.91 | 0.91 | 0.050 | 2.3 | 0.23 | roll | 0.95 | 0.00 | 0.53 | 0 | 0 |
| 1.5 | 1.37 | 0.91 | 0.054 | 1.8 | 0.21 | mixed | 0.89 | 0.00 | 1.27 | 0 | 0 |
| 2.0 | 1.87 | 0.93 | 0.065 | 3.8 | 0.34 | mixed | 0.74 | 0.00 | 2.63 | 0 | 0 |
| 2.5 | 2.36 | 0.94 | 0.060 | 5.3 | 0.43 | mixed | 0.67 | 0.00 | 3.18 | 0 | 0 |
| 3.0 | 2.85 | 0.94 | 0.054 | 5.2 | 0.44 | mixed | 0.64 | 0.01 | 3.44 | 0 | 1 base_contact |
| 3.5 | 3.26 | 0.92 | 0.067 | 10.7 | 0.46 | mixed | 0.58 | 0.02 | 3.19 | 0 | 1 base_contact |
| 4.0 | 3.67 | 0.89 | 0.188 | 31.2 | 0.47 | trot+fly | 0.32 | 0.05 | 3.74 | 0 | 5 bad_root_state |
| 4.5 | 4.24 | 0.93 | 0.242 | 15.8 | 0.59 | trot | 0.12 | 0.04 | 4.05 | 0 | 6 base_contact, 20 bad_root_state |
| 5.0 | 4.76 | 0.94 | 0.197 | 14.0 | 0.82 | mixed | 0.00 | 0.04 | 3.88 | 0 | 1 base_contact, 33 bad_root_state |
| 5.5 | 5.14 | 0.92 | 0.175 | 11.1 | 0.95 | mixed | 0.00 | 0.05 | 4.12 | 0 | 2 base_contact, 41 bad_root_state |
| 6.0 | 5.36 | 0.87 | 0.179 | 15.4 | 1.23 | mixed+fly | 0.00 | 0.06 | 4.09 | 0 | 3 base_contact, 42 bad_root_state |
| 6.5 | 5.42 | 0.81 | 0.198 | 17.0 | 1.43 | mixed+fly | 0.00 | 0.07 | 4.18 | 0 | 3 base_contact, 46 bad_root_state |
| 7.0 | 5.42 | 0.75 | 0.208 | 18.6 | 1.50 | mixed+fly | 0.00 | 0.08 | 4.08 | 0 | 1 base_contact, 39 bad_root_state |


### 12.6 MuJoCo runs and videos (evaluator physics, our dev driver)

All single-robot runs; numbers from the driver logs. Videos are in `videos/` (git-ignored, kept locally).

| Policy | Scene | Payload | Heading hold | Commands | Result |
|---|---|---|---|---|---|
| v3 `model_7999` | 10 cm rough strip (bumps + kerbs) | none | on | 0.5 → 7 m/s, 3 s steps | no fall, 127.6 m, 0.97 m sideways, top ≈ 4.6 m/s |
| v3 `model_7999` | very rough (bumps and boxes to 15 cm, platforms) | none | on | 0.5 → 7 m/s | no fall, 103 m, top ≈ 4.4 m/s; knocked to 96° heading at 6.5–7 m/s |
| v3 `model_7500` | flat | 10 kg, COM 7 cm left | on | 0.5 → 7 m/s | no fall, 137 m, 1.04 m sideways, top ≈ 5.0 m/s |
| v3 `model_7500` | 10 cm rough strip | 10 kg, COM 7 cm left | on | 0.5 → 7 m/s | no fall, 114 m, 1.25 m sideways, top ≈ 3.8 m/s |
| v3 `model_7500` | very rough (15 cm) | 10 kg, COM 7 cm left | on | 0.5 → 7 m/s | wedged on a 15 cm platform edge at ~13 s, toppled at ~40 s |
| v3 `model_1200` | very rough (15 cm) | 10 kg centred | off | 0.5 → 3.5 m/s | no fall; hard hit at 3 m/s spun it 60°, ended 128° off course (no heading hold) |
| v3 `model_1100` | 10 cm box field | 10 kg centred | on (true heading) | 1 → 3.5 m/s | no fall in 41 s, 116 m, 0.98 m sideways, 3.1 m/s at 3.5 |
| v2 `model_9999` | 10 cm box field | none | wrapper | 1 → 6 m/s | no fall, 106.5 m in 29 s, 0.62 m sideways, 4.9–5.3 m/s |
| v2 `model_9999` | 10 cm box field | 10 kg centred | on (true heading) | 1 → 6 m/s | fell at ~36 s after ~140 m (deterministic; same on repeat) |
| v3 `model_7999` (mjlab) | flat | none | off / wrapper loop | 7 m/s | 7.19 m/s average; 6.92 m vs **0.44 m** sideways in 20 s |

**Why it fails on 15 cm terrain:** 15 cm is above the 10 cm trained maximum and above the 8.6 cm wheel radius, the policy is blind (no height map), and it never learned to back off: once wedged it keeps pushing forward.

### 12.7 v2 `model_9999` MuJoCo suite and hardware report (for reference)

| Check (10 kg) | Result |
|---|---|
| Instant launch 3 / 5 / 7 m/s | ok 2.77 m/s / **fell** / **fell** |
| Turn 0.5 rad/s standing / at 3 m/s | 0.10 / 0.03 rad/s |
| Sideways 0.5 m/s | 0.49 m/s |
| 7 m/s dash, no heading hold | 5.14 m/s, 1.49 m per 10 m |
| 250 N push at 5 m/s | survived |
| Hardware report at 6 m/s | **FAIL**: RL calf 103 % of no-load speed and 38 mrad past its stop; wheels 100 % on the torque–speed bound; FL/RL wheels touched 59 times; CoT 0.557 |

The same hardware report has not yet been run on v3 (§14).

---

## 13. Known issues and open questions

1. **Control rate:** v3 is 100 Hz. The PS says 50 Hz; xTerra's README says they use decimation 2 (100 Hz). Confirm with xTerra or retrain at 50 Hz (task `xTerra-Mjlab-Velocity-SprintV3-Dhav1w`, never smoke-tested in its final form).
2. **Self-collision** is penalized and simulated in training but not reported by the public evaluator; run our hardware report on v3.
3. **Sim gap:** MuJoCo (5.77 m/s at 7) is slower than mjlab (7.20). v2 showed the same gap. Cause not isolated.
4. **Rough-ground falls above 3.5 m/s:** 0–5.5 % tilt falls without payload, 3–12 % with 10 kg, 7–17 % with the 7 cm offset (mjlab).
5. **Pose commands are not tracked** (official pose runs).
6. **Stairs:** no climbing.
7. **Obstacles > 10 cm:** can wedge (out of scope of the PS, but a real street risk).
8. **Heading-hold wrapper:** stateful `final.pt` not confirmed allowed; gyro bias 0.005–0.01 rad/s gives 5–10 m per 100 m; standstill calibration not built.
9. **"Other terminations" on rough ground:** likely robots leaving the evaluation area, not verified.
10. Not randomized: motor strength, PD gains, grass drag, battery sag.

---

## 14. Next steps

1. Send xTerra the open questions (stateful `final.pt`, 50 vs 100 Hz, self-collision definition, hidden-eval drift, IMU spec / fused yaw).
2. Run the MuJoCo hardware report (joint speed, joint stops, self-contacts, CoT) on `model_7999` at 6–7 m/s.
3. Decide the submission: v3 `model_7999` (+ wrapper if allowed) against the team's current entry; export with `scripts/export_final.py`, fill `MODEL_CARD.md`.
4. If 50 Hz is required: a 50 Hz run of the same configuration (resume-capable launcher).
5. Wrapper: standstill gyro-bias calibration; train with the wrapper's exact logic in the heading-controlled lane.
6. Rough-ground falls: verify the "other terminations" cause, then target the 3.5–5 m/s tilt falls.

---

## 15. How to reproduce

All commands from the repo root with the project's Python environment.

```bash
# train the final configuration from scratch (tmux session dhav3, 4096 envs, 8000 its)
scripts/tmux_train_v3.sh

# resume a stopped run (restores weights, optimizer, iteration, caps, rho, terrain levels)
RESUME_RUN=<run folder name> RESUME_CKPT=model_1000.pt MAX_ITER=7000 scripts/tmux_train_v3.sh

# per-speed table (rough; add --flat, --payload-kg 10, --payload-com X Y Z, --heading-hold 0.5 --heading-ki 0.5)
python scripts/mjlab/eval_drift.py xTerra-Mjlab-Velocity-SprintV3-D2-Dhav1w <ckpt> \
  --speeds 0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0 --num-envs 128 --steps 800

# xTerra's exact evaluation (+ TOP=1 forward sweep to 7 m/s, TERRAIN=1 terrain pass)
TOP=1 TERRAIN=1 scripts/official_eval.sh <ckpt>

# export final.pt (360 -> 16), optionally with the heading-hold wrapper
python scripts/export_final.py <ckpt> --out submission/final.pt [--heading-hold 0.5 0.5]
python scripts/export_final.py --check submission/final.pt

# MuJoCo staged run, fullscreen with captions (or --video-out x.mp4 --video-caption --duration N)
python scripts/dev/sim2sim_mujoco_dhav1w.py -m xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  -p <ckpt or final.pt> --cmd-stages 0.5:3 1.0:3 2.0:3 3.0:3 4.0:3 5.0:3 6.0:3 7.0:3 --cmd-accel 2.5 \
  --heading-hold 0.5 --heading-ki 0.5 --payload-kg 10 --payload-com-xy 0 0.23 --fullscreen

# rough test scenes for MuJoCo (written into the assets folder, git-ignored)
python scripts/dev/make_rough_scene.py --out scene_rough_wide_dev.xml --seed 1 --length 230 --half-width 6

# mjlab video of one robot with captions
python scripts/dev/mjlab_record.py xTerra-Mjlab-Velocity-SprintV3-D2-Dhav1w <ckpt> --speed 7 --seconds 20 --flat \
  [--heading-hold 0.5 0.5] --out videos/x.mp4
```

### 15.1 Where things are

| Path | Contents |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/sprint_v3_env_cfg.py` | v3 environment (terrain, terminations, payload, self-collision, lanes, reward weights) |
| `xterra_loco/mjlab/tasks/velocity/mdp/sprint_v3.py` | v3 command, rewards, robustness ramp, gyro bias |
| `xterra_loco/mjlab/tasks/velocity/mdp/sprint.py` | ramped command, `sprint_two_fold` curriculum |
| `xterra_loco/mjlab/tasks/velocity/mdp/symmetry.py` | left-right mirror augmentation |
| `xterra_loco/mjlab/rl/estimator.py` | velocity estimator, `EstimatorPPO`, export model |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` | PPO settings; runner with curriculum persistence |
| `scripts/export_final.py` | TorchScript export, estimator fold-in, heading-hold wrapper |
| `scripts/official_eval.sh` | xTerra's exact evaluation in a clean worktree |
| `scripts/mjlab/eval_drift.py`, `eval_ckpts_to_tb.py` | per-speed tables; TensorBoard per-speed tags |
| `scripts/dev/` | MuJoCo dev driver, fullscreen viewer, scene generator, IMU test matrix, recorders |
| `scripts/tmux_train_v3.sh` | training launcher (tmux + systemd scope, resume, optional eval windows) |
| `docs/HANDOFF_CONTEXT.md` | detailed working notes from the previous session |

---

## Appendix A. Earlier checkpoint: `model_800` (speed cap 1.75 m/s at the time)

**Flat, 10 kg, no heading hold**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.67 | 1.31 | 0.068 | 17.0 | 1.01 | roll | 0.94 | 0.00 | 0.71 | 0 | 0 |
| 1.0 | 1.18 | 1.17 | 0.022 | 5.8 | 0.50 | roll | 0.99 | 0.00 | 0.10 | 0 | 0 |
| 1.5 | 1.56 | 1.04 | 0.007 | 1.6 | 0.21 | roll | 1.00 | 0.00 | 0.06 | 0 | 0 |
| 2.0 | 1.90 | 0.95 | 0.010 | 1.1 | 0.08 | roll | 1.00 | 0.00 | 0.00 | 0 | 0 |
| 2.5 | 2.50 | 1.00 | 0.009 | 2.0 | 0.09 | roll | 1.00 | 0.00 | 0.01 | 0 | 0 |
| 3.0 | 2.80 | 0.93 | 0.013 | 2.8 | 0.25 | roll | 1.00 | 0.00 | 0.06 | 0 | 0 |
| 3.5 | 2.94 | 0.84 | 0.025 | 3.2 | 0.13 | roll | 0.97 | 0.00 | 0.76 | 0 | 0 |
| 4.0 | 2.89 | 0.72 | 0.060 | 6.9 | 0.10 | mixed | 0.88 | 0.00 | 1.93 | 0 | 0 |
| 4.5 | 2.79 | 0.62 | 0.095 | 14.8 | 0.16 | mixed | 0.83 | 0.00 | 2.84 | 0 | 0 |
| 5.0 | 2.86 | 0.57 | 0.097 | 15.7 | 0.19 | mixed | 0.84 | 0.00 | 3.39 | 1/128 (0.8 %) | 0 |
| 5.5 | 2.89 | 0.52 | 0.108 | 18.4 | 0.23 | mixed | 0.84 | 0.00 | 3.79 | 5/128 (3.9 %) | 0 |
| 6.0 | 2.89 | 0.48 | 0.110 | 19.1 | 0.26 | mixed | 0.83 | 0.00 | 4.14 | 13/128 (10.2 %) | 0 |
| 6.5 | 2.90 | 0.44 | 0.110 | 18.5 | 0.27 | mixed | 0.84 | 0.00 | 4.20 | 27/128 (21.1 %) | 0 |
| 7.0 | 2.88 | 0.41 | 0.127 | 20.1 | 0.36 | mixed | 0.81 | 0.00 | 5.07 | 38/128 (29.7 %) | 0 |


**Rough, 10 kg, no heading hold**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.68 | 1.34 | 0.068 | 10.7 | 0.73 | mixed | 0.89 | 0.00 | 1.28 | 0 | 0 |
| 1.0 | 1.17 | 1.16 | 0.047 | 6.5 | 0.55 | mixed | 0.82 | 0.00 | 1.83 | 0 | 0 |
| 1.5 | 1.55 | 1.03 | 0.043 | 3.7 | 0.37 | mixed | 0.88 | 0.00 | 1.71 | 0 | 0 |
| 2.0 | 1.88 | 0.94 | 0.046 | 3.2 | 0.28 | mixed | 0.85 | 0.00 | 2.48 | 0 | 0 |
| 2.5 | 2.28 | 0.91 | 0.050 | 4.2 | 0.32 | mixed | 0.78 | 0.00 | 3.81 | 0 | 0 |
| 3.0 | 2.52 | 0.84 | 0.070 | 6.7 | 0.42 | mixed | 0.70 | 0.00 | 5.19 | 2/128 (1.6 %) | 0 |
| 3.5 | 2.56 | 0.73 | 0.093 | 9.7 | 0.51 | mixed | 0.62 | 0.00 | 6.72 | 2/128 (1.6 %) | 0 |
| 4.0 | 2.52 | 0.62 | 0.108 | 12.0 | 0.64 | mixed | 0.53 | 0.00 | 7.37 | 0 | 0 |
| 4.5 | 2.53 | 0.55 | 0.135 | 19.6 | 0.67 | mixed | 0.50 | 0.00 | 7.50 | 1/128 (0.8 %) | 0 |
| 5.0 | 2.64 | 0.52 | 0.130 | 20.1 | 0.80 | mixed | 0.56 | 0.00 | 7.69 | 6/128 (4.7 %) | 0 |
| 5.5 | 2.71 | 0.48 | 0.126 | 18.3 | 0.70 | mixed | 0.53 | 0.00 | 8.43 | 5/128 (3.9 %) | 0 |
| 6.0 | 2.75 | 0.45 | 0.130 | 19.4 | 0.77 | mixed | 0.51 | 0.00 | 8.74 | 9/128 (7.0 %) | 0 |
| 6.5 | 2.73 | 0.41 | 0.127 | 18.5 | 0.67 | mixed | 0.56 | 0.00 | 8.75 | 10/128 (7.8 %) | 0 |
| 7.0 | 2.76 | 0.39 | 0.130 | 17.3 | 0.76 | mixed | 0.53 | 0.00 | 9.17 | 16/128 (12.5 %) | 0 |


**Rough, 10 kg, heading hold**

| cmd vx (m/s) | achieved vx | ratio | \|yaw rate\| (rad/s) | \|heading change\| (°) | lateral (m / 10 m) | gait | all 4 down | airborne | steps/s | tilt falls (70°) | other terminations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.68 | 1.36 | 0.057 | 2.2 | 0.28 | roll | 0.90 | 0.00 | 1.08 | 0 | 0 |
| 1.0 | 1.18 | 1.18 | 0.041 | 0.9 | 0.11 | mixed | 0.83 | 0.00 | 1.74 | 0 | 0 |
| 1.5 | 1.55 | 1.03 | 0.040 | 0.9 | 0.08 | mixed | 0.86 | 0.00 | 1.78 | 1/128 (0.8 %) | 0 |
| 2.0 | 1.90 | 0.95 | 0.046 | 1.3 | 0.08 | mixed | 0.82 | 0.00 | 2.82 | 0 | 0 |
| 2.5 | 2.31 | 0.92 | 0.048 | 1.3 | 0.08 | mixed | 0.79 | 0.00 | 3.64 | 0 | 0 |
| 3.0 | 2.50 | 0.83 | 0.067 | 3.0 | 0.11 | mixed | 0.72 | 0.00 | 5.06 | 0 | 0 |
| 3.5 | 2.64 | 0.76 | 0.076 | 3.7 | 0.12 | mixed | 0.69 | 0.00 | 5.60 | 3/128 (2.3 %) | 0 |
| 4.0 | 2.46 | 0.61 | 0.111 | 7.3 | 0.15 | mixed | 0.58 | 0.00 | 6.88 | 0 | 0 |
| 4.5 | 2.59 | 0.58 | 0.106 | 9.0 | 0.17 | mixed | 0.57 | 0.00 | 7.12 | 2/128 (1.6 %) | 0 |
| 5.0 | 2.64 | 0.53 | 0.121 | 12.2 | 0.24 | mixed | 0.57 | 0.00 | 7.39 | 5/128 (3.9 %) | 0 |
| 5.5 | 2.72 | 0.49 | 0.118 | 13.1 | 0.28 | mixed | 0.57 | 0.00 | 8.02 | 2/128 (1.6 %) | 0 |
| 6.0 | 2.72 | 0.45 | 0.116 | 11.7 | 0.29 | mixed | 0.56 | 0.00 | 8.34 | 9/128 (7.0 %) | 0 |
| 6.5 | 2.77 | 0.42 | 0.121 | 11.9 | 0.27 | mixed | 0.55 | 0.00 | 8.64 | 11/128 (8.6 %) | 0 |
| 7.0 | 2.77 | 0.39 | 0.133 | 16.1 | 0.38 | mixed | 0.60 | 0.00 | 8.43 | 19/128 (14.8 %) | 0 |


## Appendix B. Glossary

| Term | Meaning |
|---|---|
| mjlab | the GPU training simulator (MuJoCo-Warp) |
| MuJoCo / sim2sim | the CPU simulator used by xTerra's evaluator |
| D2 | decimation 2: policy at 100 Hz |
| Speed cap | highest forward command currently trained on |
| ρ (rho) | robustness level of the payload-COM and push ramp |
| Fall EMA | exponential moving average of the fraction of robots terminating |
| Ratio | achieved / commanded forward speed |
| Lateral (m / 10 m) | sideways displacement per 10 m travelled |
| Tilt fall | tilt beyond 70°, the PS's fall |
| CoT | cost of transport, E / (m·g·d) |
