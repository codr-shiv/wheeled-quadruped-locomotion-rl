# Foundation plan: a PS-complete rolling baseline, then a gait above the wheel limit

> **Superseded by [../MASTER_PLAN.md](../MASTER_PLAN.md)** (2026-11-06). Kept for the detailed reasoning.

*Written 2026-11-06, after R1 and R1b. This plan replaces `single_run.md` as the working plan. `plan_6mps.md` and `execution_plan.md` remain background.*

**Goal (in your words):** one policy that rolls, with the lowest possible cost of transport, up to the wheels' limit. Beyond that limit, when the command asks for more, the same policy uses rolling plus leg joints in a gait to maximise **sustained** forward speed. That's to be a PS-complete baseline we can then tune.

**Correction to "rolling up to 3.44":**
- 3.44 m/s is the **free-spin** speed of a wheel in the air (40 rad/s × 0.086 m). The constants are built so that available torque exactly equals the joint losses at 40 rad/s ([dhav1w_constants.py:52-63](../xterra_high_speed_challenge/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py#L52-L63)).
- On the ground, the measured sustained rolling maximum is **3.08–3.21 m/s**:
  - the teammate's scripted test: 3.08
  - R1b `model_800` in the evaluator: 3.21
  - ATRos: 3.40 (teammate's report; measurement method unknown)
- So the handover from rolling to gait sits at about **3.1–3.2 m/s**, not 3.44. Commands between about 3.2 and 3.44 can't be met by rolling either.

---

## Part 1. Non-negotiables

### 1A. From the problem statement (`xTerra Robotics.pdf`) and the repo README
| # | Requirement | Source | Status in our current training (E2 / R1b) |
|---|---|---|---|
| N1 | **One policy**; the driver can't switch policies. No fall recovery needed. | PS, Technical criteria | ✅ |
| N2 | **Blind:** actor input is joint states + IMU only, as a history. Privileged information goes to the critic only. | PS; README §8 | ✅ 360-d actor (60 × 6) |
| N3 | **50 Hz** policy; legs position-controlled, wheels velocity-controlled; 16 outputs | PS | ✅ decimation 4 × 5 ms |
| N4 | **Observation layout:** term-major, oldest first. History *length* may change; ordering may not. | README §8 | ✅ |
| N5 | **Hardware characterisation is fixed:** PD gains, action scales, torque and speed limits, masses. "Ask us" before touching any of it. | README §5 | ✅ never touched |
| N6 | **Forward speed is the main criterion,** judged on **sustained** speed in a **100 m dash from a standing pose**, timed | PS | ⚠️ evaluated, but **not trained:** episodes last 14 s, a dash at 3.2 m/s lasts about 32 s |
| N7 | **Doesn't fall:** the hardware cut-off is at **70° pitch or roll**, and there's no re-run after a policy-caused fall | PS | ❌ **No tilt termination in training.** `fell_over` is popped ([phase1_env_cfg.py:472](../xterra_high_speed_challenge/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L472)); only trunk contact ends an episode. A gait could learn to pass through >70° and recover. That's a fall on hardware. |
| N8 | **Payload ≥ 10 kg on top; COM ±7 cm in x/y, +14 cm in z** | PS; README | ❌ We train COM **±2.5 cm** x/y and **−3/+10 cm** z, and the payload is **re-drawn globally every 4–6 s mid-episode** (unphysical: 10 kg appearing at 5 m/s, the whole fleet at the same instant) |
| N9 | **Lateral push of 250 N for 0.1 s** | PS | ❌ That's Δv = 25 N·s / m: **1.09 m/s** unloaded (22.9 kg), 0.76 m/s with 10 kg. We train velocity pushes of **±0.6 m/s** in x/y. |
| N10 | **Uneven terrain and obstacles up to ~10 cm,** flat ground in the dash. The hidden sim eval is "more rigorous". | PS | ❌ **E2, R1 and R1b train on flat ground only.** |
| N11 | **Surface friction is unknown.** The final is "an open ground (like a football field)", i.e. grass. | PS | ⚠️ μ ∈ **[0.04, 1.5]**, fixed per robot at startup, so about 18% of the fleet trains on near-ice for the whole run (μ < 0.3) and can't accelerate. Wide randomisation makes policies slow (HACL; README §6). |
| N12 | **No self-collisions** (a leaderboard column) | PS; leaderboard | ❌ **Nothing in training penalises it.** Collision geoms are live (contype 1), and a gait swinging rear wheels toward front wheels can collide. |
| N13 | **Yaw control at high speed;** lateral and yaw tracking at low speed | PS | ⚠️ Trained, but R1b turns heading commands over every 1–2 s across ±π, even at 5 m/s. Evaluation found heading drift at high commands (`model_1200`: 3.15 m/s body speed but only 1.56 m/s along the track). |
| N14 | **Low cost of transport** (energy / (m·g·d)) | PS | ❌ **No power or energy term** in the reward. Leg torque is only weakly penalised (−2e-5). |
| N15 | **Standing start at the calibrated stance** (`default_joint_pos`, base 0.4405 m) | README §5 | ✅ `stand_still` and `joint_pos_penalty` |
| N16 | **Raspberry-Pi-class compute** | PS | ✅ the MLP is small |
| N17 | **`deploy.yaml` must describe what was trained,** including the **velocity limits** | README §1 | ❌ It's written at training start, so it records `lin_vel_x` ±0.5. That's likely why so many leaderboard teams sit at **0.51 m/s**. **Must be fixed at export.** |
| N18 | **Physics step:** xTerra uses **decimation 2**; we train with 4 × 5 ms | README §6 | ⚠️ The hidden eval's timestep is unknown. Our CPU evaluator runs at 0.5 ms. **Every gate must pass at 0.5 ms, 5 ms and 10 ms.** |
| N19 | **Reproducible from the repo:** `final.pt` (TorchScript) and the matching architecture in the same commit | README §1 | ✅ when exporting |
| N20 | **Score weights:** real test 60%, hidden sim 25%, report 10%, novelty 5%. One fall = zero for that run. | PS | → **reliability beats peak speed** |

### 1B. Literature: the points that hold across papers
1. **The command curriculum is the first lever.** Speed widens gradually, gated on performance (Rudin; Hound; BlackPanther2 ACS; HACL; Ji). Commands should follow the robot (ACS ±1 m/s). **Fixed acceleration schedules collapsed** (BlackPanther2).
2. **Estimating own velocity matters most** among auxiliary inputs (Ji 2022, MUJICA, ATRos: 3.40 m/s with PRPN).
3. **Model motor limits honestly** (Hound: 4.5 → 6.5 m/s once the limits were modelled; MUJICA: 90% of torques infeasible without it). Already in our simulator; never remove it.
4. **Too much randomisation makes policies slow** (HACL; README §6). Randomise to the PS envelope, not beyond.
5. **Wheeled-legged robots roll at about 79–90% of no-load speed** (Lee 2024: 5.0 of 6.3 m/s, with legs nearly passive and leg cost of transport about 0.01). **No published RL wheeled-legged result goes faster than its rolling limit by using its legs.** The only proof that it can be done is xTerra's own 5.54 m/s sustained, in their simulator.
6. **Gaits emerge only when the reward lets them.** Penalties on pose, height, pitch and action rate suppress them (Fu 2021: gaits from energy plus speed; the MoE wheel-legged paper had to *force* leg lifting with +20). Clock-free gait shaping exists: contact-phase rewards (S-Cheetah), diagonal-pair symmetry (2403.10723 R_mor), reward machines over contacts (DeFazio).
7. **Constraints as terminations** keep reward positive and are simple (CaT, Chane-Sane 2024).
8. **Teacher with privileged inputs, then a student** is the standard way to learn hard skills blind (Lee 2020, RMA, Ji).
9. **Spread the load across motors** (Hound gait reward, HWS power variance, Go2-W leg-effort std). High-speed gaits overload the hips (BlackPanther2).
10. **Legged gaits on wheel-legged robots aren't automatically faster.** The McGill PAW robot bounded at 0.8–1.3 m/s but rolled at 2.0; bounding with driven wheels was slower than with locked wheels. **A stance wheel must grip, not slip.**

---

## Part 2. What went wrong, and what it teaches (R1, R1b, the teammate's runs)

| # | Observation | Data | Lesson |
|---|---|---|---|
| L1 | **Mirror augmentation plus an asymmetric warm-start donor collapsed R1** (84% falls) | R1 log | rsl_rl's augmentation reuses old log-probs and assumes a near-symmetric policy. Only use symmetry on a symmetric policy, and prefer the mirror *loss*. |
| L2 | **"Falling pays" at low caps:** return per 1000 steps was **−3.9 at caps ≤ 1.0**, against +8 to +11 above | `analyze_log.py` | Every per-step reward must be positive in expectation, or falling must cost something. **Gate every reward set on this before launch.** |
| L3 | **The biggest penalties come from noise, not from air time:** `smoothness` −0.75, `action_rate` −0.66, `joint_pos_penalty` −0.37 at cap 4; `wheel_air_dwell` only −0.07 | log, iteration 1240 | Penalties that grow with σ² swamp the reward whenever exploration rises. |
| L4 | **The reward is anti-gait** beyond the air terms: `joint_pos_penalty` (−0.5, L2 distance from the default pose, applied whenever moving), `base_height` (−5), `flat_orientation` (−2.5), `lin_vel_z` (−2), `ang_vel_xy`, `action_rate`, `smoothness`, `ground_reaction_force_moving` | reward table | **R1b gated 3 anti-gait terms and left about 8 others at full strength.** A stroke needs pose deviation, vertical motion, pitch and fast leg motion. Everything that taxes them must be gated by the speed band. |
| L5 | **Lift without speed:** `air_hi` went 0.10 → 0.17 while sustained speed stayed at 3.21 m/s, pure rolling | evaluator | Permission isn't a gradient. The gait needs a *direct* incentive tied to the physics. |
| L6 | **The ladder swings:** 4 collapses from 4.5–6.0 back to 0.5. The survival EMA (α 0.1, fleet-wide, including ice-friction envs) keeps demoting after the fleet has recovered. | log | Floor the ladder at the solved level, use per-band metrics, and exclude impossible envs. |
| L7 | **Noise follows difficulty:** wheel σ 1.1 → 1.6 (× 5 rad/s), leg σ 0.40 → 0.77 | checkpoints | Bound σ, and schedule the entropy bonus down. |
| L8 | **Forgetting:** a checkpoint taken after a collapse crouches and stops when asked to go fast (`model_1800`: 0.09 m/s at a 5 m/s command) | evaluator | Keep high commands in every batch (an at-cap lane that never empties), and select checkpoints by evaluation, not by "latest". |
| L9 | **Command noise at speed:** 1–2 s resampling also redraws heading (±π), vy (±1) and the pose command (height −0.30 to +0.05, pitch ±0.3) | env.yaml | High-speed commands must look like a radio driver: forward-dominant, small smooth yaw, vy ≈ 0, pose at default. |
| L10 | **Rolling is easy and robust:** about 3 m/s within 200 iterations every time, 0 falls in the evaluator | log, evaluator | The rolling regime is solved. The work is robustness to the PS envelope, plus the gait. |
| L11 | **The ATRos estimator reached 3.40 m/s vs 3.2 without it** (teammate) | audit | Velocity estimation is worth including. |
| L12 | **We tested ideas with 6–8 h runs** | — | **Probe first:** 500 iterations, about 30 min, with pass/fail criteria written down in advance. |

---

## Part 3. Shortcomings of the current implementation, ranked

**Blocks solving the PS:**
1. No 70° tilt termination (N7)
2. COM and push ranges below the PS (N8, N9)
3. Flat ground only (N10)
4. No self-collision term (N12)
5. `deploy.yaml` velocity limits (N17)
6. Payload re-drawn mid-episode, globally (N8)

**Blocks the gait:**

7. Anti-gait penalties left on in the high band (L4)
8. No direct propulsion incentive (L5)
9. Falling pays (L2)
10. Unbounded σ (L7)
11. A swinging ladder (L6)
12. Command noise at speed (L9)

**Costs speed or score:**

13. No energy term (N14)
14. Friction range down to ice (N11)
15. 14 s episodes vs a 32 s dash (N6)
16. 6-frame history (0.12 s) is short for inferring gait phase
17. No velocity estimator (L11)
18. Physics timestep untested (N18)

---

## Part 4. Approaches considered

| # | Idea | Literature | Allowed by our rules? | Assessment |
|---|---|---|---|---|
| A1 | **Speed-band reward schedule:** two regimes in one reward. ≤ 3.0 m/s: rolling regime (power penalty, air penalties, posture, smoothness). ≥ 3.3 m/s: gait regime (those terms faded out; gait terms on). A smooth blend between. | Generalises R1b's gate; Fu 2021 | ✅ training only | **Core.** Fixes L4 directly. |
| A2 | **Penalise grounded-wheel slip** (contact-point velocity of a wheel touching the ground) | Physics; PAW: "a stance wheel must grip" | ✅ | **Core gait driver (novel, cheap).** Above rim speed, a grounded wheel *must* slip unless its hub sweeps backward relative to the body, or the wheel lifts. So once tracking demands body speed > rim speed, the only slip-free answer is the stroke: rolling stance + backward sweep + aerial return. It also improves cost of transport and traction on grass. |
| A3 | **Diagonal-pair synchrony** at high speed: FL≈RR and FR≈RL joint angles (a trot-skate), pairs alternating | 2403.10723 R_mor; S-Cheetah | ✅ joint positions only | **Core coordination prior.** A diagonal gait keeps roll and pitch small, which matters with a 70° cut-off and 10 kg on top. Bounding would pitch. |
| A4 | **Constraints as terminations:** tilt > 60°, self-collision, joint limits | CaT | ✅ | **Core safety.** Keeps reward positive. |
| A5 | **Positive-only per-step reward**, or a termination penalty | legged_gym `only_positive_rewards`; L2 | ✅ | **Core** (fixes L2) |
| A6 | **Teacher with a gait clock, then a student without one:** the teacher gets a phase clock and gait rewards (2403.10723 style); the student (60-d frames, longer history) is distilled by DAgger | Lee 2020, RMA, Ji, 2403.10723 | ✅ student only | **Fallback B,** if A1–A3 don't produce a stroke. Gait phase can be read from joint configuration, so a 15–20 frame history should be enough. |
| A7 | **Generate a reference stroke offline** (a CPG-parameter search with the teacher) and use it as an AMP-style reward at high commands | AMP; CPG | ✅ | **Fallback C.** Answers "AMP needs reference motions we don't have": we make them. |
| A8 | **Two value heads by command band** (rolling vs gait) | multi-critic RL | ✅ the critic is training-only | Cheap interference reduction; try if the regimes fight (the MoE paper's symptom). |
| A9 | **Soft-gated MoE actor** (2 experts, one network) | frobt 2026 | ✅ single network | Fallback D, only if the regimes interfere in the actor. |
| A10 | **Longer history (10–15 frames) plus a velocity estimator inside `final.pt`** | Ji; MUJICA; ATRos | ✅ (an architecture change, so from scratch) | Do it in the baseline: one architecture for the whole plan, so every later stage can warm-start. |
| A11 | **Sprint lane:** 15% of robots get "maximum" commands with a reward for sustained progress, not exact tracking | Wheely (emergent bounding); BlackPanther2 | ✅ | Useful exposure for the gait band without imposing a target the policy can't reach |
| A12 | **Mirror loss** once the policy is symmetric | Mittal 2024 | ✅ | Later, for drift (N13). Never augmentation on an asymmetric start (L1). |
| ✗ | Gait clock or mode flag as an actor input; separately trained policies switched by speed | — | ❌ N1/N2 | Rejected |
| ✗ | Changing wheel limits, gains or masses to "help" | — | ❌ N5 | Rejected |

---

## Part 5. The plan

**Rules for every run:**
- **One change against a control.**
- **Probe first.**
- **Pass/fail criteria written down before submitting.**
- **`analyze_log.py` reads every log** before anything is decided.
- **Checkpoints are chosen by evaluation.**
- **One GPU job at a time.**

### Phase 0: fix the foundation in code (local, no GPU)
New task **`…-Dhav1w-B0`**, built from E2. Every item maps to a row above.

| Item | Change | Fixes |
|---|---|---|
| 0.1 | Tilt termination at **60°** (a 10° margin under the hardware's 70°) | N7 |
| 0.2 | Payload **−1 to +12 kg**, COM **±8 cm x/y, −3 to +15 cm z**, sampled **per episode** (at reset). Keep the 20% nominal-mass group. | N8 |
| 0.3 | Lateral pushes as **force impulses**, 200–300 N for 0.1 s, in random directions every 3–6 s, plus the existing small velocity pushes | N9 |
| 0.4 | **Terrain:** 60% flat, 30% `random_rough` up to 0.10 m, 10% low steps or discrete obstacles up to 0.10 m. No 2 m drop and no 25° slopes; neither is in the PS. | N10 |
| 0.5 | **Self-collision:** a robot-vs-robot contact sensor; terminate on contact, plus a clearance penalty | N12 |
| 0.6 | **Friction 0.3–1.2,** re-drawn at every reset | N11 |
| 0.7 | **Commands like a radio driver:** vy and yaw scale down with forward speed (\|vy\| ≤ 0.3 and \|wz\| ≤ 0.6 above 2 m/s), smooth ramps, heading resampled ≥ 5 s, pose command = default for 80% of robots and small otherwise | N13, L9 |
| 0.8 | **Mechanical-power penalty** Σ\|τ·ω\| on the legs, in the rolling band | N14 |
| 0.9 | **Positive-only per-step reward** (clip the total at ≥ 0) | L2 |
| 0.10 | **Bound σ:** clamp each joint's std at 0.6 (legs) and 1.2 (wheels), and decay the entropy bonus 0.01 → 0.003 | L7 |
| 0.11 | **Ladder:** a floor at the highest rung held for 200 iterations; survival measured per band, excluding standing and pushed robots; promotion only on the band it's testing | L6 |
| 0.12 | **Episodes of 20 s,** with a continued-state option (Hound) so the policy sees 40+ s horizons | N6 |
| 0.13 | **History of 10 frames** (600 + estimator), PRPN velocity estimator in the actor graph | A10, L11 |
| 0.14 | **Export fix:** `deploy.yaml` `lin_vel_x` = the trained range; `export_final.py --check` | N17 |
| 0.15 | **The speed-band reward schedule** (A1), slip penalty (A2) and diagonal synchrony (A3), **implemented but switched off** in B0. They're ready for Phase 2 under the same task, so the warm start stays exact. | — |

**Tests before any GPU time** (all local):
- a unit test for each new reward term on synthetic states, checking the sign and the gating;
- the mirror self-test;
- the **reward-sign audit:** with R1b's measured per-term magnitudes, per-step reward is ≥ 0 at every cap and at σ up to the clamp;
- `export_final.py --check` on a dummy checkpoint;
- a 50-iteration smoke run, 512 robots, on the `small` partition or a short GPU slot.

**Evaluation upgrade:** `eval_speed.sbatch` becomes the **PS battery**. Every gate is checked at physics steps of 0.5, 5 and 10 ms.

| Test | Pass |
|---|---|
| Flat forward sweep up to 6 m/s | sustained speed reported for every command |
| 100 m dash from standing (40 s) | time, mean speed |
| Uneven 6 cm and 10 cm; 10 cm step | no falls |
| 10 kg payload at the 8 COM corners (±7 cm, +14 cm) | no falls |
| 250 N lateral push at 0, 2 m/s and top speed | no falls |
| Yaw ±0.5 rad/s at top speed | yaw error recorded |
| Friction 0.3 / 0.6 / 1.0 | no falls |
| Self-collision count, cost of transport, zero-command stance error | 0 self-collisions |

### Phase 1: B1, the PS-complete rolling baseline (from scratch)
- **Run:** task B0 with the gait terms off; command ladder up to 3.5 m/s.
- **Probe:** 500 iterations, 4096 robots, about 30 min.
- **Probe passes if:** `analyze_log.py` shows **no** FALLING PAYS, LADDER SWING or NOISE GROWTH; survival ≥ 0.85; the cap reaches 3.0.
- **Then** the full run: 8192 robots, about 2,000–3,000 iterations (3–5 h). Stop when the curriculum and reward are flat.
- **B1 passes if:**
  - sustained flat speed **≥ 3.1 m/s**;
  - **0 falls and 0 self-collisions across the whole battery**;
  - stance error at zero command < 0.02 rad;
  - cost of transport at 3 m/s ≤ R1b `model_800` (0.44).
- **Outcome:** **this is our first submittable baseline.** It solves the PS on everything except going beyond the wheel limit.

### Phase 2: gait probes (warm start from B1, same task, same architecture)
Each probe turns on **one** gait mechanism for commands above 3.3 m/s and runs **500–800 iterations** (30–45 min).

| Probe | Adds | Prediction if the theory is right |
|---|---|---|
| **G0** | Ladder to 6 m/s only (control: B1's reward unchanged) | Plateaus at about 3.2 m/s; `air_hi` stays low |
| **G1** | **+ speed-band schedule (A1):** anti-gait terms faded out above 3.3 | Some leg motion; speed +0 to 0.2 |
| **G2** | G1 **+ slip penalty (A2)** | **The stroke appears:** grounded hubs sweep backward, wheels lift on the return, sustained speed > 3.4 |
| **G3** | G2 **+ diagonal synchrony (A3)** | The same speed with lower roll and pitch variance, fewer falls |

- **Each probe passes if:**
  - `vx_hi` 90th percentile **> 3.4 m/s** in training;
  - the evaluator measures **sustained ≥ 3.5 m/s at some command, with 0 falls**;
  - rolling-band performance and cost of transport unchanged vs B1 (no forgetting).
- **Fails if:** LIFT WITHOUT SPEED, or any collapse flag.
- **Run order:** G0 → G1 → G2 → G3. Stop at the first that passes and give it the full run (about 4 h). Then the battery, with the same pass criteria as B1 plus the higher speed.

### Phase 3: if no G-probe passes (fallback B, then C)
- **T1 (teacher):** B0 plus a phase clock in the actor (teacher only), plus 2403.10723-style gait rewards (diagonal trot timing, swing clearance, stance no-slip), at 3.3–5 m/s.
  - **Purpose:** first, prove that a stroke gait reaching sustained > 3.5 m/s *exists* in our simulator and actuator model.
  - **Passes if:** sustained ≥ 3.8 m/s.
- **S1 (student):** DAgger distillation into the B0 architecture (10-frame history plus estimator). Then a short PPO fine-tune.
  - **Passes if:** within 10% of the teacher's speed, with 0 falls.
- **If T1 can't exceed 3.5 m/s either:** the limit is physical, not a learning problem. Revisit with xTerra; their 5.54 baseline says this shouldn't happen.
- **Fallback C** (generated reference plus an AMP-style reward) only if T1 works but distillation fails.

### Phase 4: polish (after a gait passes)
- **Mirror loss** for heading drift (A12).
- **Load balancing** if hip torque saturates (Hound / HWS).
- **Cost-of-transport tuning:** the power-penalty weight.
- **Export and checks:** export, `deploy.yaml` check, a clean-checkout check with `eval_hs_dhav1w.sh`, then the full battery at 3 physics steps. **Only then** is it a candidate. Submission stays your decision.

---

## Part 6. Budget and order
| Step | GPU | Wall time |
|---|---|---|
| Phase 0 code + local tests | 0 | 1–2 sittings (mine) |
| B1 probe + full | about 5 h | half a day |
| G0–G3 probes | about 3 h | half a day |
| Winning G full run + battery | about 4 h + CPU | half a day |
| Phase 3, if needed | about 8 h | 1–2 days |

## Part 7. Risks and how each one is caught
| Risk | Caught by | Response |
|---|---|---|
| B0's wider envelope (COM ±8 cm, pushes, rough ground) makes rolling slow | B1 gate: sustained ≥ 3.1 | Back off the terrain share first, then the friction floor |
| Positive-only reward hides falls' cost | termination at 60° plus a survival gate | Swap to an explicit termination penalty |
| The slip penalty makes the robot slow down instead of striding | G2 prediction vs G0 | The tracking weight in the gait band goes up; the slip weight is capped below it |
| A gait passes the training gate but falls in the battery at another physics step | 3-timestep gate | Train with a randomised physics step (5/10 ms) |
| Rolling regresses during the gait stages | forgetting check vs B1 | Rolling band ≥ 40% of commands at all times; two value heads (A8) |
| Architecture change late on | fixed in Phase 0 (A10) | — |
