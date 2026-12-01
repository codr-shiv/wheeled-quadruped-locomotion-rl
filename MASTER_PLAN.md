# DHAV-Hy high-speed locomotion: master plan (v10)

*Consolidated 2026-11-06 from the PS (`xterra_high_speed_challenge/xTerra Robotics.pdf`), the repo README, 41 papers (`takeaways/`), the teammate's audits, and our runs R1 and R1b (`plan/results.md`). It supersedes all files in `plan/`, which stay as background.*

**v10 (2026-11-08): the baseline is done and submitted; the next stage is B+G2 (Phase 2, rewritten below).**
- **v10.2 (re-verified the same day, §10b):**
  - a simulator scan confirmed the wheel cap;
  - a blocking stroke-gate bug is fixed;
  - the terrain rule is fixed (B0's rough tiles aren't level-scaled; this corrects §5.1);
  - leg PD randomisation and a stance-wheel torque log are added.
- **Where we are:**
  - **Phase 1 is done.** `b1_gate4` model_2700 is on `main` as the submission: 3.25 m/s sustained, 100 m in 31.3 s, 10 kg at all 8 COM corners, 250 N with 10 kg. It was verified with xTerra's evaluator on a fresh clone of `main` (`61fd61e`).
  - **gate5 and gate6 were not submitted.** gate5 (model_4000 / 4498) veers left at speed and never finishes the dash (56–67 m drift). gate6 (5499) is straight and survives the unloaded standing push, but it's at 3.07 m/s.
  - **The stride-roll Phase 0 test (Taksh's doc) failed:** the best scripted stroke reached 2.95 m/s, against a 3.6 pass mark. By that doc's rules, its two training lines don't run as written.
  - **G2 alone is built and tested, but has never been run.** The teacher (Phase 3) is built and tested, but has never been launched.
- **The new main line, B+G2:** Taksh's training-only **wheel-speed cap curriculum** ("Server 1", the B in "B+G2"), combined with **G2's gait rewards**. Taksh's leg-speed contribution is the cap's promotion signal. Details are in Phase 2 below; the independent review is §10b.
  - **Why it's needed:** G2 alone only *invites* the legs to help above 3.1 m/s, and R1b showed an invitation isn't enough (E2). The cap *forces* it: above the cap, the only way to track the command is leg pushing. The cap starts low, so the robot learns the push first at 1–2 m/s, where it's cheap and safe.
- **Warm start for every next stage: model_2700 with `XT_MIRROR_COEF=1.0`.** That's the straightest and fastest checkpoint. The mirror setting is gate6's drift fix (56 → 6.5 m). Not `XT_ROLL_SLIP`, the likely cause of gate6's speed loss. Not gate5, whose left veer would be inherited.
- **GPU budget:** the account has 2 GPUs, and a teammate is using one, so we run **one job at a time**. B+G2 has priority over the teacher.

**v9: Walk These Ways (Margolis & Agrawal 2022, arXiv 2212.03238) analysed (`takeaways/2212.03238_walk_these_ways.md`).**
- **Its gait rewards can't go in the deployed policy.** Swing/stance phase tracking, footswing height and the Raibert footswing are all built on a commanded contact schedule C_foot(θ_cmd, t), and the policy receives the gait clock `sin(2π t_foot)` and gait parameters as inputs. Our 60-input contract forbids both. **They become the Phase 3 teacher's reward**, where a clock is allowed.
- **Added to G2's gait regime** (G2 only, so B1 is unchanged; tested):
  - **thigh/calf ground-collision penalty** (`leg_ground`, −0.5);
  - **joint-limit penalty** (`joint_limits`, −2.0).
- **Not adopted:** the `r_task·exp(0.02·r_aux)` composition (Ji 2022). We already prevent penalty dominance with the regime fade and alive bonus, and switching composition between B1 and G2 would break the rolling-band comparison.

**v8: B1 probe 2 (job 581349) was healthy, then crashed on NaN at iteration 321. Fixed and tested.**
- **Probe 2 until the crash (vs probe 1):**
  - survival rose 0.81 → 0.905 (probe 1 slid to 0.77);
  - tilt endings fell 0.67 → 0.25 (probe 1: 1.0–2.1);
  - wheel std held at its 1.0 cap;
  - the cap was promoted to 3.5 at iteration 320;
  - returns positive in every band; no warnings.

  **The v7 fixes worked.**
- **The crash:** `ValueError: observation group 'actor' contains NaN` from rsl_rl's NaN check. B0 was built from `phase1_highspeed`, which lacks the `nan_policy="sanitize"` that E2 (and so R1b) set "to protect against contact solver spikes". mjlab's rewards are already sanitised per term.
- **Fixes:**
  - **actor and critic observations sanitised** (E2's proven combination with the `bad_root_state` termination);
  - **NaN-safe ladder error totals.** One NaN would have frozen the ladder's EMA silently.
- **New test** injects a NaN velocity into one robot: observations and rewards stay finite, the robot resets to a finite state, and the ladder EMA stays finite.
- **Timing:** probe 2 ran at **3.2 s/iteration on gpu1** (probe 1: 7.0 s on gpu2), so the node matters. The full-run sizing (4096 robots × 3000 iterations ≤ 6 h) holds on either.

**v7: B1 probe 1 (job 581319, 500 it) failed its criteria; three fixes, all tested.**

| | Probe 1 evidence | Fix |
|---|---|---|
| **Survival 0.86 → 0.77** at cap 3.0 while the ramps rose; tilt endings 1.0 → 2.1 per log; episode length 924 → 767; the cap never reached 3.5. All non-time-out endings were **tilt** (trunk, self-contact and bad state all 0). | The velocity push gave every robot the same kick. 250 N × 0.1 s is an *impulse* (25 N·s), so Δv = 25/m: 1.09 m/s unloaded, 0.76 m/s with 10 kg. The uniform 1.2 m/s hit loaded, high-COM robots about 50% beyond the PS. | **The push is now a force** (`b0.push_impulse`): lateral U(0.5, 1) × F_max for 0.1 s on the base, F_max ramping 120 → 300 N |
| **Wheel std rose to exactly its 1.3 cap;** `air_lo` 0.024 → 0.063 | Near top speed the wheel target saturates at its clip, so noise costs no reward and entropy grows it (documented in `rl_cfg.py`). ±6.5 rad/s of independent wheel noise at 3 m/s means random yaw and roll kicks. | **Wheel std cap 1.3 → 1.0** (R1b's calm level) |
| The decline started as the push and COM ramps passed about 50% | the ramp was too fast for the new envelope | **Ramps over 1500 iterations** (was 1000) |

Probe 1 also measured **7.0 s/iteration at 4096 robots** (6.5 s simulation). Full runs therefore use 4096 robots (RUNBOOK Step 3).

**v6: re-checked against the PS and the literature (2026-11-07). Two robustness changes, both tested:**

| Change | Why | Evidence |
|---|---|---|
| **COM band ramps** from R1b's ±2.5 cm / −3..+10 cm to the PS envelope ±7.5 / −3..+15 cm over B1's first 1000 iterations (`com_ramp`, the same mechanism as the push ramp). G2 starts at the full band. | The COM range is 3× R1b's, and it was applied in full from iteration 0 while only the pushes were ramped. That was the largest remaining risk to B1's early learning. | R1b learned rolling in about 200 iterations on the narrow band; CaT 2403.18765: a curriculum on hard constraints helped; Rudin: pushes are ramped too |
| **B1 rough-tile speed cap 2.5 → 3.0 m/s,** plus a new battery gate: **6 cm uneven ground at min(3.0, vmax)** | The PS judges "as fast as possible while being stable (flat + uneven terrain)"; a 2.5 m/s cap and a 1.5 m/s-only test didn't cover that. The terrain curriculum still keeps the hardest rows for robots that earn them. | `model_800` already does 3.17 m/s on 6 cm uneven ground without falling, so 3.0 is reachable by rolling |

**Already in place, re-confirmed:**
- leg actuator delay 1–4 physics steps (5–20 ms);
- observation noise (angular velocity ±0.2, gravity ±0.05, joint position ±0.01, joint velocity ±0.5);
- encoder bias ±0.015 rad.

**Considered and rejected:**
- **Training at a 10 ms physics step:** the hidden timestep is unknown; we test at all three instead.
- **Motor-strength randomisation:** it changes the characterisation, which the README says not to touch; ERFI covers this in Phase 4.
- **A velocity estimator now:** it's an architecture change on the critical path, so Phase 4.

**v5: implementation re-judged from the start (2026-11-07). Each change has a verdict.**

| Change | Verdict | Evidence |
|---|---|---|
| World border 50 → **130 m** | **Better, decisively** | mjlab's generator has no ground plane and the border is a 1 m ring of boxes (`terrain_generator._add_terrain_border`). Robots spawn facing any direction, 62 m from the edge, and run up to 120 m per episode. The same geometry fits R1b: 62 m is what 14 s at 4.5 m/s covers, exactly where its falls rose (E12). |
| Forward-only lane keeps vy = yaw = 0 | **Better** (a bug fix) | mjlab zeroes y/yaw for that lane; my hold re-inserted them. Test added. |
| Battery point payload at +14 cm (was +24) | **Better** (a bug fix) | the PS says +14 cm |
| G2 rough-tile cap 3.2 → **3.1** | **Neutral to better** | rough ground stays at g = 0, so the gait isn't learned there by accident |
| Survival over certifying robots | **Introduced a regression, now fixed** | about 1 certifying reset per step at 8192 robots made a per-step EMA ±0.09 noisy at the 0.90 bar, worse than fleet-wide. Now counted over each evaluation window (≥ 150 events, about ±0.025). Unit-tested: estimate 0.908 for a true 0.90; healthy fleet climbs; failing fleet stops at the floor. |
| Mirror weight 0.1 → **0.5**, now `XT_MIRROR_COEF` | **Unverified, a judgement call** | Mittal: the mirror-loss weight needs tuning. R1b (no symmetry term) drifted 64 m in a 40 s dash. My earlier loss-value comparison was loose, so it's now overridable per job, and the probe watches `mean symmetry loss`. |
| Stance gate 0.02 → **0.05 rad** | **Better** (a realistic bar) | training adds ±0.015 rad encoder bias; 0.02 would mostly measure noise |

After the fixes, the R1b `model_800` rollout gives a negative-step fraction of 1.9% (was 4.3%) and tilt terminations 1 (was 3). That fits the edge fix, though with 16 robots it could also be run-to-run variation.

**v4 fixes (full re-review):**
1. **The alive bonus is now constant, not speed-scaled.** Fu's speed-scaled bonus only works alongside his *linear* tracking penalty, which cancels it exactly when standing still. With our positive exp-kernel tracking, a speed-scaled bonus would pay a robot for standing still at high commands.
2. **The stroke sweep is measured relative to the body as a rigid body,** so body yaw and pitch rates can't create fake sweep.
3. **Wheel spin-axis signs are unit-tested per wheel,** since left and right wheels can have mirrored axes.
4. **Speed certification only uses robots on flat tiles,** and rough tiles get a lower speed cap. Rough ground no longer stalls the ladder, and robots aren't asked for 6 m/s over 10 cm obstacles.
5. **Self-contact is calibrated** on the stance and on R1b rollouts before it's allowed to end episodes (wheel-vs-thigh contacts aren't excluded by MuJoCo).
6. **G2 starts with a critic-only warm-up,** so the new rewards don't drive destructive policy updates through a stale critic (part of R1's failure).
7. **Real-run strategy:** best of 2 counts, so attempt 1 is the safe rolling speed and attempt 2 the validated gait speed (§6, Phase 5).
8. **Teacher network surgery is specified** (Phase 3).
9. **Inconsistencies fixed:** mirror-loss timing, section order, R13.

**v3 additions:** an alive bonus (Fu; made constant in v4) replaces clip-at-zero as the main fix for falling-pays; a CoT term in both regimes; impact and torque-margin guards; a mirror loss from scratch; 2 seeds for G2; a gait-guardrail table (§5.5); ERFI; a rating (§10).

**v2 review corrections, compared with v1:**
1. **The grounded-wheel slip penalty is a *shaper*, not a *driver*.** Rolling at the 3.21 m/s plateau is already almost slip-free (eval slip 0.09), so the penalty gives no gradient away from it. G2 now pairs it with an explicit **stroke reward** (§5.3).
2. **Only *longitudinal* slip is penalised.** DHAV yaws by skid-steering, so a lateral-slip penalty would break yaw control (R12).
3. **Continued-state episodes, the sprint lane, CaT torque constraints, hip balancing and the swing-in-air reward are dropped from the critical path.** Each added a moving part without evidence that it's needed here.
4. **The architecture stays the stock MLP (6-frame history) until the recipe is proven.** The estimator moves to Phase 4. Rudin's policies trot with no history at all, and `export_final.py` only supports the stock MLP.
5. **Payload COM, push magnitude and the ladder floor were re-derived** (§5.1, §5.4).

---

## 0. Goal
**One blind policy:**
- It **rolls, at minimum cost of transport**, up to the wheels' sustained ground limit (**about 3.2 m/s**). 3.44 m/s is free-spin in the air, which isn't reachable on the ground.
- Above that, the **same network** adds a **rolling-plus-leg stroke gait** to maximise **sustained** forward speed.
- **Always:** no falls, no self-collisions, 10 kg anywhere in the PS COM envelope, 250 N pushes, ground up to 10 cm, yaw on command at speed.

**Order:** (1) a **PS-complete rolling baseline B1**, which is submittable; (2) **one gait run, G2**, on top of it. Every stage passes measured gates first.

---

## 1. Requirements and physics

### 1.1 PS and README requirements
| # | Requirement | Number | Design response (§) |
|---|---|---|---|
| R1 | One policy; the driver can't switch | — | one network, no mode input |
| R2 | Blind: joint states + IMU, as a history | 60-d frame × H, term-major, oldest first | privileged information goes to the critic only (5.4) |
| R3 | 50 Hz; 16 outputs; legs position, wheels velocity | 20 ms | fixed |
| R4 | Hardware characterisation fixed ("ask us") | gains, scales, limits, masses | randomise only *around* them (5.1) |
| R5 | **Main criterion: sustained forward speed;** timed **100 m dash from a standing pose**, on a field (grass) | about 32 s at 3.2 m/s | standing starts in training; sustained metrics (6.0) |
| R6 | **No falls;** hardware trips at **70° pitch or roll;** no re-run | 1 fall = 0 for the run; best of 2 | train with a **60°** termination (5.1) |
| R7 | **Payload ≥ 10 kg on top; COM ±7 cm x/y, +14 cm z** | — | trunk-body COM ±7.5 / −3..+15 cm, payload −1..+12 kg (5.1) |
| R8 | **Lateral push 250 N × 0.1 s** | Δv = 25 N·s / m = **1.09 m/s** unloaded, 0.76 m/s with 10 kg | lateral velocity push up to ±1.2 m/s (5.1) |
| R9 | Uneven ground, obstacles to **~10 cm;** the hidden sim eval is "more rigorous" | — | rough ground and low steps to 10 cm (5.1) |
| R10 | Unknown friction; grass field | rubber on grass ≈ 0.35–0.8 | μ 0.3–1.2 per episode (5.1) |
| R11 | **No self-collisions** (a leaderboard column) | — | self-contact ends the episode (5.1) |
| R12 | **Yaw control at speed;** lateral and yaw tracking at low speed | — | commands shaped like a driver; yaw weighted at speed (5.2–5.3) |
| R13 | **Low cost of transport** | E/(m·g·d) | a per-command CoT term in both regimes, plus extra leg power in the rolling regime (5.3) |
| R14 | Push recovery yes, fall recovery no | — | — |
| R15 | Raspberry-Pi compute | — | stock MLP; measure inference time (6.0) |
| R16 | Stand in the calibrated stance at zero command | base 0.4405 m | standing terms (5.3) |
| R17 | **`deploy.yaml` must state the trained velocity limits** | ~10 teams sit at 0.51 m/s, consistent with being commanded at a stale ±0.5 limit | export writes the **highest validated** speed (5.6) |
| R18 | xTerra simulates with decimation 2; ours is 4 × 5 ms; the hidden timestep is unknown | — | every gate passes at **0.5, 5 and 10 ms** (6.0) |
| R19 | TorchScript `final.pt` plus its architecture in the same commit | — | stock exporter (5.6) |
| R20 | **Weights:** real run 60%, hidden sim 25%, report 10%, novelty 5% | — | reliability first; ablations kept for the report (9) |

### 1.2 Physics (from `dhav1w_constants.py` and measurements)
- **Wheel:** r = 0.086 m; available torque 14·(1 − ω/45) N·m; losses 0.2 + 0.0339·ω. The losses equal the available torque at **40 rad/s = 3.44 m/s in free spin**.
  - **On the ground, sustained rolling is 3.08–3.21 m/s:** the teammate's scripted test gives 3.08 (38.4 rad/s, 6.8% slip); R1b `model_800` in the evaluator gives 3.21.
  - **Above 45 rad/s (3.87 m/s) a grounded wheel brakes:** from 5 m/s it decelerates to 3.08 m/s in 0.8 s.
- **Legs:** hip and thigh 40 N·m with no-load speed 19.0 rad/s; knee 80 N·m at 9.5 rad/s. The hip-to-axle distance at stance is about 0.35 m (stance height 0.44 m minus the 0.086 m wheel radius).
- **The stroke (how legs add speed):**
  - A grounded wheel doesn't slip if **v_body = v_rim + v_sweep**, where v_sweep is the hub's backward speed relative to the body. The leg then returns forward **in the air**. A forward return on the ground would need v_rim > v_body and the wheel would brake.
  - **At 4.5 m/s:** rim 3.1 m/s (36 rad/s; net torque 2.8 − 1.4 ≈ 1.4 N·m), sweep 1.4 m/s. That's a thigh rate of about 4 rad/s, about 30 N·m still available.
  - **At 6 m/s:** sweep 2.9 m/s, about 8.3 rad/s, about 22 N·m available.
  - So **6 m/s fits the actuator envelope.**
- **Proof that it can be done:** xTerra's baseline **sustains 5.54 m/s** in their simulator.
- **Preferred pattern:** diagonal pairs (a trot-skate). Two wheels are always in stance, so roll and pitch stay small, which matters with 10 kg high up and a 70° cut-off. PAW's bound was slower than its rolling (Smith 2006).

---

## 2. Literature, condensed
★ = drives a decision in this plan (the decision is in brackets).

1. ★ **Performance-gated command curriculum** (Rudin 2109.11978; HACL 2505.18429: 6.7 m/s in sim; Ji 2202.05481) [tracking-gated ladder, 5.4]
2. ★ **Commands near the current speed (ACS ±1 m/s): +1.4 m/s; fixed acceleration schedules collapsed** (BlackPanther2 2609.13289) [ACS, 5.2]
3. ★ **Standing-start command ramp** (Hound 2312.17507: 75% start at rest, 1 s ramp) [standing starts plus an at-cap lane started from rest, 5.2]
4. ★ **Honest motor limits** (Hound: 4.5 → 6.5 m/s; MUJICA 2605.13058: 90% infeasible torques without them) [never touched; already in sim]
5. ★ **Velocity estimation is the most valuable auxiliary** (Ji; MUJICA; ATRos/PRPN 3.40 vs 3.2) [Phase 4, once the recipe is fixed]
6. ★ **Randomise to the envelope, not beyond:** HACL slows down with wider randomisation, and xTerra's README says the same [PS-envelope DR, 5.1]
7. ★ **Rudin: no gait terms, no clock, no history, plus a feet-air-time reward → the policy *always converged to a trot*** [a clock-free MLP can produce a periodic gait; a direct reward for the right motion is enough, 5.3]
8. ★ **Keep per-step reward positive so early termination never pays.** Fu 2111.01674 uses an alive bonus (c = 20·v_target, cancelled at standstill by his linear tracking penalty); legged_gym's `only_positive_rewards` clips negative totals to zero "to avoid early termination problems" [a *constant* alive bonus first, because our tracking term is a positive kernel; clipping as backstop, 5.3]
9. ★ **Constraints as terminations** keep rewards positive and are simple (CaT 2403.18765) [60° tilt and self-contact terminations, 5.1]
10. ★ **Wheeled-legged robots roll at 79–90% of no-load speed with almost passive legs** (Lee 2405.01792: 5.0 of 6.3 m/s, leg cost of transport about 0.01). **No published RL wheeled-legged result goes faster than its rolling limit by using its legs.** [rolling regime = CoT-optimal; the gait is our novelty]
11. ★ **Gaits need the reward to permit *and* drive them** (Fu 2111.01674; the MoE wheel-legged paper forced lifting with +20; R1b: permission alone gave nothing) [both permit and drive in G2, 5.3]
12. ★ **A stance wheel must grip** (PAW, Smith 2006: driven-wheel bounding slower than locked) [longitudinal slip penalty, 5.3]
13. ★ **Mirror augmentation needs a symmetric policy** (Mittal 2403.04359; our R1 collapse) [mirror *loss* only, from scratch in B1, 5.4]
14. **Teacher → student for hard blind skills** (Lee 2010.11251; RMA 2107.04034) [fallback, Phase 3]
15. **Load balancing** (Hound gait reward; HWS s10846; Go2-W 2606.21387) [only if hips saturate, Phase 4]
16. **Not compatible with the PS:**
    - switching between policies (Wheely MoE);
    - clock or gait-reference actor inputs (2403.10723 full method; NMI 2025);
    - spine (S-Cheetah);
    - perception.

## 3. Our own evidence (R1, R1b; details in `plan/results.md`)
| # | Finding | Used for |
|---|---|---|
| E1 | **Rolling is solved easily:** about 3 m/s within 200 iterations; **3.21 m/s sustained, 0 falls** (`model_800`) | B1 is low-risk |
| E2 | **Permission ≠ propulsion:** `air_hi` 0.10 → 0.17, speed unchanged | G2 needs a driver |
| E3 | **About 8 anti-gait terms stayed active above 3.6 m/s** (`joint_pos_penalty` −0.5, `base_height` −5, `flat_orientation` −2.5, `lin_vel_z` −2, `action_rate`, `smoothness`, `ang_vel_xy`, `GRF_moving`) | gait regime (5.3) |
| E4 | **Falling paid:** −3.9 return per 1000 steps at caps ≤ 1.0 → 4 collapses | constant alive bonus (5.3) |
| E5 | **σ grows with difficulty** (wheel 1.1 → 1.6, leg 0.40 → 0.77) and σ²-penalties swamp the reward | σ caps plus entropy decay (5.4) |
| E6 | **Ladder swings:** a lagging fleet-wide survival EMA demotes from 6.0 to 0.5 | certification on the at-cap lane, floor (5.4) |
| E7 | **Forgetting:** a post-collapse checkpoint stops at high commands | at-cap lane always on; select checkpoints by evaluation |
| E8 | **Command noise at speed** (heading ±π, vy ±1, crouch −0.30 m every 1–2 s) → heading drift | driver-shaped commands (5.2) |
| E9 | **No physics blow-ups** (value loss ≤ 0.49) | — |
| E10 | **Mirror augmentation + asymmetric donor → collapse** (R1) | mirror loss later, only once symmetric |
| E11 | **6–8 h runs used as experiments wasted days** | 30-min probes + `analyze_log.py` |
| E12 | **Likely: robots drove off the world** (E2/R1b: spawn at row 0, random yaw, 50 m border = 62 m to the edge, about 63–70 m per episode at 4.5–5 m/s) | 130 m border |

---

## 4. Gaps in the current code (E2 / R1b), each mapped to a fix
| Gap | Fix |
|---|---|
| No tilt termination (the 70° fell_over term is popped) | 60° termination |
| COM ±2.5 cm, payload re-drawn globally every 4–6 s | trunk-body COM ±7.5 / −3..+15 cm, drawn at reset |
| Pushes ±0.6 m/s | lateral pushes up to ±1.2 m/s, ramped |
| Flat ground only | 60/30/10 flat / rough / step mix |
| No self-collision term | self-contact termination |
| Friction 0.04–1.5 fixed per robot (~18% near-ice) | 0.3–1.2 at reset |
| No energy term | leg power in the rolling regime |
| Reward forbids a gait; falling pays; unbounded σ; ladder swings; noisy commands | §5.2–5.4 |
| `deploy.yaml` records ±0.5 | export fix |
| Physics timestep never tested | 3-timestep battery |

---

## 5. Design: task **B0** (one config, with switches for B1 and G2)

### 5.1 Environment
| Component | Setting | Reasoning |
|---|---|---|
| Terrain | 60% flat; 30% `random_rough` up to 0.10 m; 10% steps or discrete obstacles up to 0.10 m. Terrain-level curriculum, independent of speed. No 2 m drop, no 25° slopes. **Forward commands on rough and step tiles are capped at min(cap, 2.5 m/s) in B1 and min(cap, 3.2 m/s) in G2.** | R9 without extras. Speed is measured on flat. The level curriculum keeps the hardest rough ground for robots that have earned it. The rough-tile cap keeps robots from being asked for 6 m/s over 10 cm obstacles; a gait on rough ground is Phase 4. |
| Episode | 20 s | Covers acceleration plus about 15 s at speed. Time-out bootstrapping covers longer horizons. The 40 s dash is checked in evaluation. |
| Terminations | tilt > **60°**; trunk contact; **self-contact > 1 N** (robot-vs-robot contact sensor); `bad_root_state`; time-out | R6 with a 10° margin; R11; CaT [2.9]. **Calibrated first:** zero self-contacts at the stance, over a full joint-range sweep inside the stance envelope, and over R1b `model_800` rollouts. MuJoCo excludes only parent-child pairs, so wheel-vs-thigh contact is possible. |
| Payload | trunk mass −1.1 to about +12.7 kg (log-alpha; the MJCF trunk is about 7.7–8.1 kg, not the 7.312 kg in an old comment); **trunk-body COM offset x/y ±7.5 cm, z −3 to +15 cm**; drawn **at reset**; 20% nominal group kept | The PS wording maps onto the code's own parametrisation (COM of the combined trunk + payload body). That's stricter than placing a point payload at ±7 cm. Evaluation tests both readings (6.0). |
| Pushes | lateral and longitudinal velocity pushes every 3–6 s. Lateral magnitude **ramps from 0.5 to 1.2 m/s** over the first 1000 iterations (B1) | Equals the 250 N × 0.1 s impulse with margin. A ramp avoids a hard start; the standard push model from Rudin. |
| Friction | 0.3–1.2, drawn at reset | R10; HACL [2.6] |
| Realism | keep the actuator delay, encoder bias ±0.015, observation noise | R4 sim-to-real; already proven in the stack |
| Physics | 5 ms × 4 for training; evaluation at 0.5 / 5 / 10 ms | R18 |

### 5.2 Commands (shaped like a radio driver)
- **Forward:** tracking-gated ladder (5.4) with **ACS ±1 m/s** around the current speed, resampled every 1–2 s.
  - The **at-cap lane** (25%) gets the cap **from rest at reset**. It practises the dash, keeps high commands in every batch (against E7), and is the certification set.
  - The **standing lane** (10%) gets a zero command.
- **Lateral and yaw shrink with forward speed:**
  - vy: \|vy\| ≤ 1.0 below 1 m/s, scaling down to ≤ 0.3 above 2 m/s.
  - yaw: \|wz\| ≤ 1.0 below 2 m/s, ≤ 0.6 at the cap.
  - Resampled every 5–8 s. Heading mode only below 2 m/s. [E8, R12]
- **Pose command** (a contract term): default for 80% of robots; small ranges otherwise (height ±0.05 m, pitch and roll ±0.1).
- **Implemented as:** vy/yaw are re-drawn on only about 1 in 4 of the 1–2 s resamples (so held about 6 s); heading-mode robots are 20% of the fleet.

### 5.3 Reward: two regimes, one reward set, an alive bonus that scales with speed, energy everywhere
**Regime weight:** **g = clip((v_cmd,x − 3.1) / 0.3, 0, 1)**. It's 0 at or below 3.1 m/s and 1 at or above 3.4 m/s.

**Total:** r = **c_alive** + common + (1 − g)·rolling + g·gait

- **A constant alive bonus keeps per-step reward positive, so falling never pays (E4).** A fall still costs most at high speed, because the speed-scaled tracking reward (× (1 + cmd/7)) is the future reward a fall throws away.
- **Why not Fu's speed-scaled bonus** (c = 20·v_target): it works only because Fu's *linear* tracking penalty, −20·\|v − v_t\|, cancels it exactly at standstill. With our positive exp-kernel tracking, it would pay a robot for standing still at high commands.
- **c_alive is sized by the Phase 0 audit:** just enough that the expected per-step total stays > 0 at every band, at every σ up to its cap. It's re-checked from the B1 probe's own log. Anything larger dilutes the tracking signal.
- **Clip-at-zero (legged_gym) is only a backstop,** used if the logged negative-step fraction goes above 5%.

The weight is keyed to the *command*, which the policy sees, never to body speed, which could be gamed.

| Group | Terms | Notes |
|---|---|---|
| **Common** | forward tracking (exp, std = 0.4·\|cmd\|, × (1 + cmd/7)); vy tracking; **yaw tracking × 1.5 above 2 m/s**; directional progress (cap + 0.5); **cost-of-transport term** −w_E·P_mech / (m·g·max(v_cmd, 0.5)), where P_mech = Σ over all 16 joints of \|τ·q̇\| | **The CoT term is the PS metric itself, normalised per commanded speed,** so the energy-vs-speed trade-off is the same at every command (Fu: energy plus speed picks the right gait per speed). w_E is set so it's about 10% of tracking at 3 m/s, so it can never outweigh speed. |
| **Rolling (weight 1 − g)** | all current stock terms at their weights (`wheel_air_dwell`, `contact_cycles`, `soft_landing`, `joint_pos_penalty`, `base_height`, `flat_orientation`, `lin_vel_z`, `ang_vel_xy`, `action_rate`, `smoothness`, wheel rate terms, `GRF_moving`, `joint_deviation_hip`, `off_direction`) **+ extra leg power** −w_P·Σ_legs\|τ·q̇\| | Stock behaviour (it gave 3.21 m/s, 0 falls). The extra leg-power term keeps the legs passive while rolling (Lee 2024: leg CoT about 0.01). w_P is about 5% of tracking at 3 m/s. |
| **Gait (weight g), B1 setting** | identical to the rolling group. **The gait terms are off.** | B1 is a pure rolling baseline |
| **Gait (weight g), G2 setting** | **(a) Permit:** `action_rate` and `smoothness` × 0.25; orientation only beyond 25°; height only outside ±8 cm; `joint_pos_penalty`, `lin_vel_z`, `ang_vel_xy`, `GRF_moving`, air-time terms → 0. **(b) Drive: stroke reward** r_s = w_s·Σ_i c_i·clip(−v^rel_hub,i,x, −v_max, v_max)·𝟙[\|ω_i\| ≥ 34 rad/s]. **(c) Shape: longitudinal slip penalty** −w_l·Σ_i c_i·\|v_hub,i,x − ω_i·r\|. **(d) Hardware guards:** impact penalty on each wheel's contact force above 1.5× nominal body weight; **torque-envelope margin** penalty when a leg joint uses more than 90% of its speed-dependent available torque | (a)–(c): see "stroke terms" below. (d) keeps the gait inside the part of the motor curve that's actually trustworthy (README §5: "the curve between the endpoints is an approximation"), and stops landings that would damage hardware. |
| **Standing (cmd ≈ 0)** | `stand_still`, `no_command_motion`, stance pose × 3 (as now) | R16 |

**The stroke terms, and why they can't be gamed:**
- **Definitions:**
  - c_i is the grounded flag of wheel i;
  - v^rel_hub,i,x is the **leg-driven** hub velocity along the body x-axis: v_hub − (v_base + ω_base × r_hub), expressed in the body frame. This removes rigid-body yaw and pitch motion, so turning or pitching can't create fake sweep. (Equivalently: the leg Jacobian times the leg joint velocities.)
  - v_hub,i,x is the hub's ground velocity along the wheel's rolling direction;
  - ω_i is the wheel speed, **sign-normalised per wheel** so that forward rolling is positive. Left and right wheels may have mirrored joint axes; this is unit-tested.
- **The stroke reward is signed.** A backward hub sweep while grounded is paid. A **forward** hub motion while grounded is charged, because that wheel would over-speed and brake. An airborne return is neutral. So over a cycle **only "push in stance, return in air" earns net reward.** That's exactly the stroke, and its value equals the legs' contribution to body speed (v_body = v_rim + v_sweep).
- **Exploit 1, "slow the rim and sweep instead":** blocked by the gate \|ω\| ≥ 34 rad/s (rim ≥ 2.9 m/s). Sweep only counts on top of a near-maximum rim.
- **Exploit 2, "sweep while the contact slides backward":** blocked by the longitudinal slip penalty. Sweep without slip ⇒ real propulsion.
- **The slip term is longitudinal only,** because yaw needs lateral skid (R12).
- **Neither term rewards a locked-wheel legged run.** That gait stays allowed through tracking, but it isn't shaped (PAW: slower).
- **Starting weights,** set in Phase 0 against R1b's measured term magnitudes:
  - w_s so that a 1.5 m/s sweep on 2 wheels ≈ 30% of the tracking reward;
  - w_l so that a 1 m/s slip on one wheel ≈ the reward from a 1 m/s sweep;
  - v_max = 3 m/s.

### 5.4 Training
- **Network:** stock MLP actor [512, 256, 128], ELU, 360-d input (6 frames). The critic is the existing privileged 414-d one. [2.7: Rudin trots with no history; the exporter supports it; E1]
- **PPO:** 8192 robots × 24 steps; adaptive learning rate (KL 0.01); clip 0.2. Additions:
  - **entropy bonus 0.01 → 0.005**, linear over 1500 iterations;
  - **σ caps per joint:** legs ≤ 0.8, wheels ≤ 1.3. These sit just above R1b's runaway peaks (0.77, 1.6), so they only stop runaway, not exploration.
  - **How:** a `torch.optim` step post-hook clamps `std_param` and updates the entropy coefficient. It needs no change to rsl_rl.
  - **Warm start for G2:** leg σ is reset to 0.6 after loading (the existing `XTERRA_WARM_START_LEG_STD` hook), so the gait gets exploration noise. Then a **critic-only warm-up for the first 50 iterations** (actor gradients zeroed by the same optimizer hook), so the critic learns the new reward before it steers the policy.
- **Ladder** (`tracking_gated_speed_levels`, fixed):
  - Promotion and demotion use **both error and survival from at-cap-lane robots on flat tiles only.** No fleet-wide survival; rough ground doesn't count.
  - EMA α 0.1, cooldown ≥ 300 steps, promote after 2 consecutive passes, demote after 4.
  - **Floor:** B1 1.0 m/s, G2 **3.0 m/s** (rolling is proven, so never re-learn it).
  - **Rungs:**
    - B1: 0.5, 1, 2, 3, 3.5 (bar 0.25). Rolling 3.21 passes 3.5 at error 0.08.
    - G2: + 4.0, 4.5, 5.0, 5.5, 6.0 (bar 0.35 from 4.0; demote at 0.50). Rolling clears 4.0 (0.20) and 4.5 (0.29). **Getting past 4.5 requires a gait.**
- **Logged:** **negative-step fraction.** The clip-at-zero backstop sits in the `VecEnv` wrapper, off by default.
- **Symmetry:** a **mirror loss** (Mittal 2403.04359; rsl_rl `symmetry_cfg`, `use_mirror_loss`, small weight) **from scratch in B1,** using our tested mirror maps (`mdp/r1.py`).
  - **Never** augmentation on a warm start (E10).
  - Why: it fixes heading drift (E8, R12) and gives the gait a symmetric base, so a diagonal stroke isn't lopsided.
  - **Weight 0.5,** overridable per job with `XT_MIRROR_COEF` without code changes.
  - If the B1 probe fails, the first diagnostic is the same probe with `XT_MIRROR_COEF=0.1`.
- **Seeds:** emergent gaits are seed-sensitive (frobt 2026: single-network PPO varied widely across seeds), so **G2's probe runs 2 seeds.** The better one, by *evaluation*, continues.

### 5.5 Guardrails that steer the gait toward the best gait for each command
RL guarantees no global optimum. Each guardrail below either **closes off a known wrong optimum** or **detects it within one probe**.

| Wrong optimum | Guardrail | Source |
|---|---|---|
| Stay rolling at 3.2 m/s and give up on higher commands | the stroke reward pays the exact thing that adds speed; tracking grows with the command (× (1 + cmd/7)); ACS keeps every command within +1 m/s of current speed, so each small speed gain is rewarded | §5.3; BlackPanther2; Hound |
| Lift the wheels or flail without speed (R1b) | the signed stroke reward (an airborne or forward motion earns nothing), the energy term (flailing costs power), and the slip penalty | E2; Fu |
| Slow the wheels and sweep the legs (sweep with no gain) | the \|ω\| ≥ 34 rad/s gate | §5.3 |
| Drag the wheels (contact sliding) | longitudinal slip penalty | PAW |
| Use legs below the wheel limit (wastes CoT) | the rolling regime keeps all stock posture terms plus leg power below 3.1 m/s; **gate:** leg power at 1–3 m/s within 10% of B1 | Lee 2024 |
| A gait that only works with nominal mass or COM | full payload/COM/push/friction randomisation **during** gait discovery (inherited from B1), not added later. A gait found without the load may not exist with it. | PS R7–R10 |
| Hard landings or saturated motors (sim-to-real gap) | impact and torque-margin guards; the 3-timestep battery; actuator delay, encoder bias and observation noise kept; **ERFI-50** torque perturbations in the Phase 4 fine-tune | README §5; S-Cheetah sim-to-sim drop; campanaro24 |
| A lopsided gait that drifts | mirror loss from B1 | Mittal |
| A seed that settles somewhere bad | 2 seeds; select by evaluation | frobt 2026 |
| Reward farmed, speed flat | G2 kill rule: sweep must rise *with* `vx_hi` | §6 |
| Jumps in the gait between commands | a smooth g-blend, never a hard switch; **gate:** sustained speed is non-decreasing as the command rises, and so is the CoT curve | Fu (gait per speed band) |

**Gait-quality metrics** (evaluator, per command): stride frequency, duty factor, contact pattern, roll/pitch RMS, peak GRF ÷ body weight, fraction of time over 90% of the torque envelope, left-right symmetry index, CoT.

### 5.6 Export
- `export_final.py` writes `lin_vel_x` max = the **highest command at which the full battery passes**, not the ladder cap. The leaderboard likely commands at this value.
- `--check` the TorchScript; run `eval_hs_dhav1w.sh` in a clean checkout; the MODEL_CARD lists the trained and validated ranges.

---

## 6. Execution
### 6.0 Workflow and evaluation (applies everywhere)
**Rules:**
- **One change against a control.**
- **Probe:** 4096 robots, 500–800 iterations, 30–45 min.
- **Pass and kill criteria written down before you submit.**
- **`analyze_log.py`** must show no FALLING PAYS, LADDER SWING, NOISE GROWTH or SURVIVAL SLIDE.
- **Checkpoints are chosen by evaluation.**
- **One GPU job at a time.** You run every HPC and git command.

**New training diagnostics:** negative-step fraction; per-band survival; σ per joint group; sweep and slip per band; `vx_hi`; `air_hi`/`air_lo`; `brake_frac`.

**PS battery:** a CPU sbatch, **every test at 3 physics timesteps (0.5 / 5 / 10 ms)**.

| Test | Pass |
|---|---|
| Flat forward sweep to 6 m/s | sustained speed reported for every command (mean after the transient; best 5 s window) |
| **100 m dash from standing**, full command from t = 0, 40 s | time, mean speed, heading deviation |
| Rough 6 and 10 cm; a 10 cm step | 0 falls |
| **10 kg** at 8 COM corners, both readings: trunk-COM shift, and a point payload at (±7, ±7, +14) cm | 0 falls |
| 250 N × 0.1 s lateral **force** pulse at 0, 2 m/s and top speed | 0 falls |
| Yaw ±0.5 rad/s at top speed | yaw error |
| μ 0.3 / 0.6 / 1.0 | 0 falls |
| Self-collision count | 0 |
| Cost of transport at 1 and 3 m/s and at max; stance error at zero command; TorchScript inference time | recorded |

### Phase 0: build B0 (local code, no GPU)
1. Implement §5 with switches `stage=B1|G2`.
2. **Unit tests** on synthetic states:
   - **stroke reward:** sign; gate; zero for an airborne wheel; negative for a grounded forward swing;
   - **slip:** longitudinal only, zero for pure rolling;
   - **g-blend** values;
   - **alive bonus and backstop clip;**
   - **self-contact sensor** on a forced pose;
   - **payload/COM sampler** stays within its ranges;
   - **push magnitude** from the ramp;
   - **σ clamp, entropy and critic warm-up hook;**
   - **per-wheel spin-sign check:** forward rolling → positive ω on all four wheels;
   - **sweep is zero** under pure body yaw or pitch with frozen legs;
   - **self-contact calibration** (see Terminations).
3. **Reward audit,** from R1b's measured per-term magnitudes:
   - the expected per-step total is > 0 at every band, at the noisiest σ (sets c_alive);
   - the w_P, w_s and w_l ratios match their targets.
4. **Export fix + `--check` round trip.**
5. **Battery evaluator** (needs a dash mode, COM x/y payload offsets, force pulses, and a physics-timestep flag).
6. **`analyze_log.py` updated** for the new diagnostic names (negative-step fraction, sweep/slip per band, flat-tile certification).
7. **Smoke test:** 50 iterations, 512 robots.

### Phase 1: B1, the rolling baseline (from scratch)
**Probe:** 500 iterations.
- **Passes if:** no analyser flags; at-cap survival ≥ 0.85; cap ≥ 3.0; negative-step fraction < 5%.
- **Kill if:** any collapse flag, or the cap never reaches 3.0 by iteration 500.

**Full run:** 2–3k iterations (3–5 h). Stop when the curriculum and reward are flat.

**Gate B1:**
- sustained flat speed **≥ 3.1 m/s**;
- **100 m dash with no fall;**
- **0 falls and 0 self-collisions across the whole battery at all 3 timesteps;**
- stance error < 0.05 rad (training adds ±0.015 rad encoder bias);
- cost of transport at 3 m/s ≤ 0.44 (R1b `model_800`, nominal payload).

**→ First submittable baseline** (your decision).

### Phase 2 (v10.3): B+G2, wheel-cap curriculum plus G2's gait rewards
**The idea in one line:** in training only, cap how fast the wheels may spin. Then command the robot faster than the capped wheels allow. The only way to keep up is to push with the legs. Each time it copes, raise the cap. At the end, remove the cap. What's left is rolling to ~3.2 m/s with the legs adding speed on top.

**Why this should transfer to full speed** (v10.1: two arguments, both from the physics):
1. **The leg motion is the same at every cap.** A grounded wheel doesn't slip if v_body = v_rim + v_sweep (§1.2). The legs' job is to supply v_sweep: sweep the hub backward in stance, return it in the air. That's a body-frame motion that depends only on how much speed the legs add (Δ), not on the rim speed. So the stroke that adds +0.5 m/s at cap 12 is the stroke that adds +0.5 m/s at full speed.
2. **The capped wheel behaves like the real wheel at its limit (measured 2026-11-08).** The wheel is a velocity servo, τ = 0.5·(ω_target − ω), inside the DC curve (`mjlab/actuator/dc_actuator.py`, `dhav1w_constants.py`). Clamping its *target* at c gives a soft limit: torque fades out near c, as the real curve fades out near 38–40 rad/s.
   - **The scan below confirms it.** The capped wheel's torque gain per rad/s of slow-down is 0.5 N·m, against 0.31 for the real curve near its limit: 1.6×, inside the 2× criterion.
   - **So the target clamp stays.** The scaled-motor-curve fallback isn't needed.
   - **The policy reads the same signal at every cap** in its 60 inputs: "the wheel settles below what my target asks".

What does change with speed: body kinetic energy, pitch dynamics, and impacts and terrain hit at speed. That's what raising the cap step by step trains.

**Design** (all training-only; `final.pt`, `deploy.yaml` and xTerra's evaluator never see the cap):

| Piece | Setting | Why |
|---|---|---|
| **Wheel cap c** | Clamp the wheel velocity target to \|ω\| ≤ c in the training-only actuator copy (where the wheel delay lives). Steps: 12 → 16 → 20 → 24 → 28 → 32 → 36 → **off**. | At 40+ rad/s the real motor curve is the limit, so "off" is the last step |
| **Wheels-only ceiling v_w(c)** | **Measured** (pre-flight scan, model_2700, flat, cmd 3.3, 5 ms):<br>c 12 / 16 / 20 / 24 / 28 / 32 / 36 / 40 / off →<br>vx **0.83 / 1.15 / 1.46 / 1.78 / 2.09 / 2.41 / 2.72 / 3.05 / 3.24** m/s;<br>settled wheel speed ω_s(c) = 9.75 / 13.5 / 17.2 / 21.0 / 24.7 / 28.5 / 32.3 / 35.9 / 38.2 rad/s.<br>The fit is v_w ≈ 0.079·c − 0.12.<br>**v10.4: the TRAINING simulator is 0.07–0.11 m/s faster at every cap** (0.90 / 1.22 / 1.56 / 1.88 / 2.19 / 2.51 / 2.82 / off 3.35). The code (`mdp/bg2.py` `V_W`) uses those values, because the gate and the promotion run there (§11). | Both earlier estimates were too high: v10's 0.085·c by ~20%, v10.1's servo formula by ~8%. The wheel settles ~2.25 rad/s below its cap because it also carries **~0.6 N·m of contact rolling resistance per wheel** (≈ 7 N, constant with speed), which the joint-loss formula left out. |
| **Commands** | Forward cap = v_w(c) + 1.0 m/s, with **ACS ±1 m/s around the robot's current speed**. No second ladder inside a cap step. When the cap is off: G2's tracking-gated rungs to 6 m/s. | v10 had a Δ ladder nested inside the cap curriculum: two curricula that can deadlock each other. ACS already keeps every command just above what the robot does (BlackPanther2 2609.13289: +1.4 m/s, where fixed schedules collapsed). |
| **Cap promotion** | Flat-tile at-cap robots show **stance sweep ≥ 0.4 m/s**, with longitudinal slip < 0.1 m/s, mean vx − v_w(c) ≥ 0.2 m/s, and survival ≥ max(0.65, rolling-keep-lane survival − 0.05) (v10.4; see §11). Then c goes up one step.<br>Stance sweep = vx minus the stance hubs' ground speed. | It measures the legs directly, so it doesn't depend on payload or on a calibrated v_w.<br>v10.2: v10.1 used vx minus the *rim* speed, which equals sweep + slip, so a skidding wheel inflated it. The hub-based sweep is zero for a skid by construction. It still counts a locked-wheel legged run as leg contribution, which is correct. |
| **Regime weight g** | g = clip((v_cmd − (v_w(c) − 0.1)) / 0.3, 0, 1). With the cap off, v_w = 3.2, so it's G2's original 3.1 → 3.4. | With G2's fixed 3.1, every command at cap 12 would be in the *rolling* regime, where posture and leg-power penalties forbid a stroke |
| **Stroke gate (v10.3: on the outcome, not on wheel speed)** | Pay the stroke only when **vx ≥ v_w(c)**, i.e. the body is actually faster than the wheels alone can go, and only in the gait regime (× g). **No wheel-speed gate.** | **G2's wheel-speed gate (34 rad/s, kept in v10.1/v10.2 as 0.85·c and ω_s − 4) points the gait at the worst operating point.**<br>The pre-flight scan shows that near its maximum speed a wheel has almost no torque left to propel with. The leg test (pre-flight 2) shows the legs can sweep a hub at 2–2.8 m/s. **The fastest split runs the wheels at ~29–33 rad/s, where each stance wheel still has ~1–3 N·m spare after rolling resistance, and lets the legs add 1.5–2.3 m/s: about 4–5 m/s.**<br>"Slow the rim and sweep instead" was listed as an exploit (v4, §5.3). It isn't one: it's the physics. The outcome gate still blocks the real exploit, a slower rim plus more sweep at the *same* body speed, because below v_w(c) nothing is paid. |
| **Rolling-keep lane** | 20% of robots uncapped, with commands in B1's range (0–3.5 m/s) | Protects the 3.25 m/s rolling while the rest learn to push at low caps (E7, forgetting) |
| **Terrain (v10.2)** | **A new `field` column:** `HfRandomUniformTerrainCfg`, noise 0.5–3 cm, 10% of robots, taken from flat (flat 0.50 / field 0.10 / rough 0.30 / obstacles 0.10). Field tiles get the full command range, so the gait is trained there. Rough and obstacle tiles stay capped at v_w(c) − 0.1 (rolling regime), as in G2. Flat stays column 0, so flat-tile certification is unchanged. | The 60% real run is on a football field: grass, small bumps. A gait trained only on flat tiles has never seen that.<br>**Why a new column:** B0's `random_rough` has `scale_with_difficulty=False` (mjlab default), so **every rough tile is the full 0.5–10 cm at every terrain level**. There is no field-grade level to key on. (The terrain levels only scale the obstacles, 2 → 10 cm.) |
| **Rewards** | **Exactly G2's:** (a) permit, (b) stroke, (c) longitudinal slip, (d) impact + torque margin, plus `leg_ground` and `joint_limits`. | Keeps B+G2 against G2 a one-change comparison: the cap is the only difference |
| **Taksh's terms (v10.2)** | `leg_speed_contribution`: **the promotion signal and a log, not a reward**, measured hub-based as the stance sweep (see Cap promotion). `touchdown_speed_match`: built behind a switch, **off**; it's turned on only if the probe shows touchdown slip or impact spikes. | As a reward, `leg_speed_contribution` pays the same quantity as the stroke reward twice, and a skidding wheel inflates it. Touchdown slip is already charged by the slip penalty on the landing steps; the extra term is an emphasis knob, not a new signal. |
| **Diagonal sync** | Off, switch kept (G3 rule: accept only if it costs < 5% speed) | One change against a control |
| **Gait-regime smoothness tax (v10.3)** | `action_rate` and `smoothness` in the gait regime go from × 0.25 to **× 0.1**. The final value comes from the reward audit at the measured 3 Hz stroke. | At × 0.25, a 3 Hz stroke (thigh actions ±5 units) costs about −0.3 to −0.4 per step in `action_rate` alone, about what the stroke reward pays for it (+0.4 for 2 wheels at 2 m/s). The first, still-clumsy sweeps would cost more than they earn. |
| **Robustness** | Everything from B0/gate5: payload, COM, force push + sway via the fall gate, friction 0.2–1.2, motor strength, leg and wheel delays, noise, encoder bias, terrain, dash lane.<br>**v10.2 adds leg PD-gain randomisation, kp and kd × U(0.9, 1.1) per episode** (training-only, `envs_mdp.dr.pd_gains` as in the teacher). It's **restricted to the 12 leg joints**: the wheel's kd is the servo gain that sets v_w(c), and randomising it would move the cap's ceiling by ±~4%. | "A gait found without the load may not exist with it" (§5.5).<br>Rolling barely uses leg tracking, but a stroke lives on it: Phase 0's legs reached only half their commanded sweep at kp 40. A gait tuned to exact gains is the most likely sim-to-real break, and the hardware has unit-to-unit variation (PS). ±10% is half the teacher's ±15%, so discovery isn't made harder. |
| **Warm start** | model_2700, `XT_MIRROR_COEF=1.0`, leg σ reset to 0.6, 50-iteration critic-only warm-up (existing G2 hooks). Push gate starts where model_2700 trained (f = 0) and climbs through the fall gate. | v10 header. model_2700 hasn't seen gate5's additions, so it learns them here, as gate5 did. |

**Pre-flight (laptop, CPU, before any GPU time):**
1. **Calibration scan: DONE 2026-11-08, PASS.**
   - **What ran:** `cap_scan.py`, kept in the session scratchpad; it goes into `scripts/` with the build. It runs model_2700 through xTerra's CPU evaluator with the wheel target clamped to ±c.
   - **Results:** the table above, 0 falls at every cap. 0.5 ms and 5 ms agree to 0.01 m/s (c 12 / 24 / off: 0.835 / 1.780 / 3.249 at 0.5 ms).
   - **Faithfulness:** torque gain near the limit is 0.5 vs 0.31 N·m per rad/s, 1.6× < 2×. The target clamp stays.
   - **Physics finding:** the ground resistance is ~0.6 N·m per wheel (≈ 28 N in total), the same at every speed. The legs can't supply that force: a backward sweep changes v_body = v_rim + v_sweep, but the propulsive force still has to come through stance-wheel torque. With 2 of 4 wheels in stance, each stance wheel carries about twice its rolling share. At full speed that is ~1.2 N·m ground torque, against ~1.4 N·m net available at 36 rad/s. **The real limit of a stride-roll is wheel torque in stance, not leg torque.** Logged as `stance_wheel_torque_margin`.
2. **Leg-authority test: DONE 2026-11-08** (`leg_authority.py`, scratchpad).
   - **Setup:** zero gravity, robot floating. The thighs are driven bang-bang with the target led past the goal by 0.6 / 1.2 rad, diagonal pairs in antiphase. It uses the evaluator's PD law and DC-motor clip.

     | Stride | Thigh amplitude | Peak thigh rate | Mean hub fore-aft speed |
     |---|---|---|---|
     | 3 Hz | ±0.66–0.68 rad (range-limited) | 13–14 rad/s | **2.7–2.8 m/s** |
     | 4 Hz | ±0.32–0.41 rad | 8–10 rad/s | **2.1–2.3 m/s** |
     | 5 Hz | ±0.23–0.29 rad | 7–9.5 rad/s | **1.5–1.8 m/s** |
   - **Conclusions:**
     - **The legs have the authority to add ~2 m/s.** That matches xTerra's README §5: "Leg limits rarely bind. The wheel is what constrains you."
     - **Phase 0's failure was the script:** it tracked targets at kp 40 and got about half its sweep. The physics wasn't the limit.
     - **Authority peaks at about 3 Hz and falls off above 4 Hz.**
   - **Caveat:** unloaded. In stance the thigh also carries body weight, so expect less.
3. **Unit tests:**
   - the cap clamps in training and is absent at evaluation and export;
   - cap promotion advances, resets and stays finite on synthetic states, like the ladder tests;
   - g and the stroke gate follow c;
   - the leg-contribution signal is zero for pure rolling and is rejected when slip exceeds 0.15;
   - the rolling-keep lane really is uncapped;
   - field-grade tiles get the full command range;
   - a short local training smoke run.

**New logs:** cap c; stance sweep and slip at the cap; vx_hi against v_w(c); rolling-keep lane top speed; `dist_f`; `leg_ground` rate; `stance_wheel_torque_margin` (available minus used wheel torque on grounded wheels).

**Probe:** 800 iterations.
- **Passes if:**
  - c ≥ 20, and stance sweep ≥ 0.4 m/s at the cap;
  - capped survival ≥ the promotion bar (rolling-keep-lane survival − 0.05, floor 0.65). v10.4: not an absolute 0.85, because the push gate holds flat survival at 0.65–0.80 by design;
  - the rolling-keep lane's training speed is within 0.1 m/s of its iteration-50–150 baseline. The absolute ≥ 3.15 m/s is checked deterministic and uncapped in xTerra's evaluator on the last checkpoint, because training speeds carry exploration noise and the full randomisation;
  - `dist_f` flat or rising over the last 300 iterations. It starts at 0, where model_2700 trained, so "not backing off" is the meaningful test;
  - a 30 s straight run at the probe's last checkpoint drifts ≤ 15 m (the gate5 veer check).
- **Kill if:**
  - c stuck at 12 after 600 iterations with stance sweep < 0.2 m/s. The legs can't push even at 1 m/s: a reward or physics problem, so stop and diagnose before more GPU time;
  - stroke reward or stance sweep rising while vx stays flat (farmed);
  - the rolling-keep lane drops more than 0.1 m/s below its early baseline (rolling regressing);
  - the `leg_ground` rate climbing (knees down: Phase 0's main disqualifier);
  - any `analyze_log.py` collapse flag.

**Full run:** until the cap is off and the ladder is flat, about 3000–5000 iterations (3–10 h, depending on the node). One seed: we only have one GPU.

**Replaces the submission only if** (v10.1: CoT, the push gate and the field added):
- sustained speed **≥ 3.41 m/s** (+5% over model_2700) with 0 falls;
- the 100 m dash is straight (drift ≤ 10 m) and faster than 31.3 s;
- every battery gate model_2700 passes, at 3 timesteps: 10 kg at all 8 corners, 250 N, μ 0.2, sway, weak motors;
- **plus the doubt session's payloads:** 0 / 2 / 5 kg, asymmetric and swinging;
- the push gate `dist_f` back at full by the end of training;
- non-wheel ground contact only during falls;
- **CoT at the deploy max reported against model_2700's 0.44.** If CoT goes up by more than 50%, the speed gain must be ≥ 10%. The doubt session says scoring weighs peak speed *and* CoT; this threshold is our judgement, because the formula isn't public.

**Where the cap stalls is itself the answer.** If c stops at some step, the leg contribution it certified is the most the legs can add in this simulator. Then we know the physical limit, not just that one reward failed.

The known risks, in the order I'd expect them to bite:
1. **Stance-wheel torque at the top caps** (pre-flight finding). Two stance wheels must carry the rolling resistance on ~1.4 N·m of net torque.
2. **Knee speed for the swing lift.** The knee's no-load speed is 9.5 rad/s.
3. **Thigh speed:**
   - for +2 m/s, about 5.7 rad/s in stance;
   - in the return swing, 5.7 rad/s at a 50% duty factor, rising to ~11 rad/s at 67% (hip/thigh no-load 19);
   - Phase 0's scripted thighs hit 90–98% of their torque.

### Phase 2 (v9, kept as the control): G2 alone, one gait run
*Built and tested, never run. Now it's the control for B+G2: same rewards, no cap. It only runs if B+G2 needs a diagnosis, or on a free second GPU.*
- **Warm start** from B1's chosen checkpoint, leg σ reset to 0.6, stage = G2 (rungs to 6 m/s, gait regime on).
- **Probe:** 800 iterations.
- **Passes if:**
  - training: `vx_hi` 90th percentile **> 3.4 m/s**, and sweep reward rising together with `vx_hi`;
  - evaluator: **sustained ≥ 3.5 m/s at some command with 0 falls;**
  - the rolling band unchanged vs B1 (sustained speed at 1–3 m/s within 5%, cost of transport within 10%, leg power within 10%);
  - sustained speed non-decreasing with command;
  - time over 90% of the torque envelope < 5%;
  - peak GRF < 4× body weight;
  - 0 falls with 10 kg at the COM corners.
- **Kill if:**
  - LIFT WITHOUT SPEED;
  - sweep rising while `vx_hi` stays flat (the reward is being farmed);
  - any collapse flag;
  - rolling band regresses.
- **If it passes:** a full run (about 4 h), then the battery; deploy max = the highest command passing the battery.
- **G0 and G1** (ablations) run only to diagnose a G2 failure. **G3** (diagonal synchrony) only if G2's gait is messy or falls.
  - **G3 safeguards:** deviations from each leg's default; small weight with a dead-band; off when \|wz\| is large.
  - **Accept G3 only if** it costs less than 5% of G2's sustained speed and lowers falls or roll/pitch.

### Phase 3: fallback, if G2 fails
*v10: built as experiment D in `xterra_teacher/` (`plan/teacher_student_plan.md`), never launched. It runs after B+G2 or alongside it on a free GPU. Its `DONOR` changes to model_2700, for the same reason as above. Its mirror loss stays off, because the teacher's extra inputs have no mirror map.*

*v10.3, two changes from the leg-authority test:*
- *the teacher's clock frequency goes from 3.5–5 Hz to **2.5–4 Hz**, because leg sweep authority peaks at ~3 Hz and is down ~40% at 5 Hz;*
- *its stroke-related rewards take the same outcome gate as B+G2.*
1. **Teacher T1:** a phase clock in the actor (teacher only), with the **Walk These Ways reward recipe** at 3.4–5 m/s: swing-phase force tracking, stance-phase velocity tracking (for DHAV, wheel *slip* in stance, not foot velocity), footswing height, and a diagonal phase offset. The 2403.10723 diagonal timing is the alternative.
   - **Network surgery:** append the clock inputs (sin/cos per leg) to B1's actor input, and copy B1's weights with **zero-initialised weights for the new inputs**. The teacher starts as exactly B1.
   - **Purpose:** prove a stroke sustaining ≥ 3.8 m/s exists in our simulator.
   - **If even T1 fails:** take it to xTerra; their 5.54 m/s says it shouldn't.
2. **Student S1:** DAgger into the stock architecture, then a short PPO fine-tune.
   - **Passes if:** within 10% of the teacher, with 0 falls.

### Phase 4: harden
- **ERFI-50 fine-tune** (random joint-torque injection, scaled to DHAV's motors) for sim-to-real.
- **Lean-into-turn** term (2606.26313).
- **Hip-load balancing** if hip torque saturates.
- **Velocity estimator:** one from-scratch retrain of the final recipe with PRPN + an exporter update. **Accept only if** it beats the plain-MLP champion on the battery.

### Phase 5: real-run strategy (60% of the score)
- **Two attempts, the best one counts,** and a fall gives no re-run.
- **Attempt 1:** stick at B1's validated rolling speed (about 3.1 m/s). That banks a clean run.
- **Attempt 2:** the gait policy's validated speed, only if it passed the full battery.
- **Same `final.pt` for both;** the driver only changes how far the stick goes. The deploy max is the validated speed, so full stick is never beyond what was validated.
- Rehearse both stick profiles in the battery's dash mode (a ramp to 3.1 m/s, and to the deploy max).

---

## 7. Budget
| Phase | GPU | Wall time |
|---|---|---|
| 0 | 0 | 1–2 sittings |
| 1 | about 5 h | half a day |
| 2 | about 0.75 h probe + 4 h | 1 day |
| 3, if needed | about 8 h | 1–2 days |
| 4 | about 6 h | 1–2 days |

## 8. What can go wrong, and how each is caught
| # | Failure | Detected by | Response |
|---|---|---|---|
| F1 | A bug in a new term (sign, gating, units) | Phase 0 unit tests | fix before any GPU time |
| F2 | The B0 envelope makes rolling slow or unstable (high COM + 1.2 m/s pushes + rough ground) | B1 probe / gate | The push and COM ramps already exist. If still failing: lower the rough share first, then lengthen the ramp. **Never narrow below the PS.** |
| F3 | Per-step reward still goes negative somewhere (alive bonus too small) | logged negative-step fraction | Raise c_alive; turn on the clip-at-zero backstop |
| F3b | The CoT term slows the robot (energy beats speed) | the B1 gate's sustained speed and G2's `vx_hi` | Halve w_E; it must stay ≤ 10% of tracking |
| F3c | The mirror loss destabilises B1 | B1 probe | Re-probe with it off |
| F4 | The σ caps stop the gait from exploring | G2 σ at the cap plus no sweep growth | Raise the leg cap to 1.0 for G2 only |
| F5 | The stroke reward is farmed (sweep up, speed flat) | G2 kill rule | Lower w_s; raise w_l; check the ω gate |
| F6 | Rolling regresses during G2 | rolling-band regression check | The floor keeps rolling commands in the batch. Next: two value heads split by regime (critic only). |
| F7 | Passes at 5 ms, fails at 0.5 or 10 ms | 3-timestep battery | Retrain with randomised dt (2.5 / 5 ms), or decimation 2 at 10 ms if that's the failing one |
| F8 | Heading drift in the 100 m dash | dash heading deviation | The mirror loss is already on from B1. Next: raise its weight, then the yaw-tracking weight. |
| F9 | `deploy.yaml` or export mismatch | `--check` + clean-checkout eval | fix before any push |
| F10 | Gait unstable with 10 kg / high COM | battery payload corners | G3 with safeguards; lower the gait-band cap |
| F11 | The leaderboard commands above our validated speed | deploy max = validated speed | the at-cap lane trains stability above the trackable speed |
| F12 | The teammate shares the 2 GPUs | `squeue` | one job at a time, agreed split |
| F14 | Ladder decisions driven by noise (few certifying resets) | windowed survival, ≥ 150 events, unit-tested | raise `min_survival_events` |
| F15 | Robots leave the world at high speed | 130 m border; test checks it | — |
| F13 | **Kill rule for the whole gait track:** G2 fails and T1 can't exceed 3.5 m/s | Phase 3 | ship B1, which solves the PS at rolling speed, and take the physics question to xTerra |

## 9. Report and novelty (15% of the score)
**Novelty:** one clock-free policy with a **command-blended two-regime reward** and a **physics-derived stroke reward**: grounded backward hub sweep, gated on near-maximum wheel speed, paired with a longitudinal grip penalty. Its value *equals* the legs' contribution to speed beyond the wheel limit, and it can't be collected without real propulsion. As far as we found, no published RL result on a wheeled-legged robot goes faster than its rolling limit with its legs.

**Report material:**
- the requirement table (§1.1) and the physics (§1.2);
- the R1/R1b failure analysis (§3);
- ablations: B1 → G2, plus G0, G1 and G3 if run;
- gait diagrams above 3.4 m/s;
- sustained speed and 100 m time per stage.

## 10. Independent rating of this plan against the PS (v4)
Scores are 1–10: how well the plan covers each requirement, and how confident I am the outcome will meet it.

| Requirement | Coverage | Confidence | Main residual risk |
|---|---|---|---|
| Single blind policy, contract, export | 10 | 9 | none of note |
| Sustained speed up to about 3.2 m/s (rolling) | 9 | 9 | the wider randomisation envelope may cost about 0.1 m/s |
| **Sustained speed above 3.2 m/s (gait)** | 9 | **5.5** | the stroke reward is untested; the teacher fallback exists |
| No falls / 70° | 9 | 8 | gait plus high COM plus push at speed |
| 10 kg + COM | 9 | 7 | at the gait speeds |
| 250 N push | 8 | 7 | trained as a velocity push, tested as a force push |
| Uneven ground to 10 cm | 8 | 7.5 (rolling) / 5 (gait) | the gait isn't trained on rough ground (capped at 3.2 there) |
| Unknown friction (grass) | 8 | 7 | μ < 0.3 isn't trained |
| No self-collision | 9 | 9 | — |
| Yaw at speed | 7 | 6 | skid-steer at > 3 m/s with a gait |
| Low CoT | 9 | 7 | trade-off weight |
| Sim-to-real | 7 | 6 | the motor curve and grass contact are approximations |
| Report + novelty | 9 | 8 | — |
| **Real run (60%)** | 9 | 8 | the two-attempt strategy banks a rolling run first (Phase 5) |

**Overall:**
- **PS-complete rolling baseline (B1): about 8.5 / 10.** It's built on mechanisms that already worked (E1) plus the PS envelope.
- **Gait above the wheel limit: about 5 / 10 that G2 works first time, about 7 / 10 including Phase 3.**
- That uncertainty is inherent: no published result has done this. The plan's value is that it **finds out within about 1.5 GPU hours per attempt** and **always keeps a submittable B1**.

## 10b. Independent review of B+G2 (2026-11-08)
Judged against the PS and the doubt session, the 41 papers in `takeaways/`, our own runs, and the physics in `dhav1w_constants.py`.

**Scores** (1–10; v10 = the first B+G2 draft, v10.1 = after the fixes in Phase 2):

| Dimension | v10 | v10.1 | Main reason |
|---|---|---|---|
| Fit to the PS (speed, dash, robustness) | 7 | 8.5 | v10 judged only speed. CoT ("scoring weighs peak speed and CoT"), the 0/2/5 kg swinging payloads and the push gate are now in the replace rule. |
| Fit to the real run (60%) | 5 | 7 | v10 kept the gait off all rough ground, but the dash is on a football field. Field-grade ground (≤ 3 cm) now trains the gait. It's still the same final.pt with rolling at a lower stick (Phase 5). |
| Physics soundness | 6.5 | 8 | v10's "scaled copy" was an assertion. Now it's two checked arguments: the stroke kinematics are cap-independent, and the kd 0.5 servo makes the target clamp fade like the real motor curve. The pre-flight scan measures it, with a fallback. v_w(c) is measured, not 0.085·c. |
| Consistency with our evidence | 8 | 8.5 | It forces propulsion (R1b: permission ≠ propulsion). Leg actions are unclipped, which beats Phase 0's half-sweep. Mirror 1.0 targets the gate5 veer, with a drift check in the probe. Still a risk: Phase 0's torque saturation and low knees. |
| Literature support | 5 | 5 | ACS (BlackPanther2), gated curricula (Rudin, HACL) and full randomisation during discovery (§5.5) all support it. **No paper uses a wheel-speed cap**, and none shows a wheeled-legged RL policy beating its rolling limit with its legs (Lee 2024). The idea is first-principles plus Taksh's doc. That's fine for novelty (5%), but it's unproven. |
| Simplicity / failure modes | 5.5 | 7.5 | Removed the nested Δ ladder, which could deadlock against the cap. Removed a double-counted, skid-gameable reward. B+G2 vs G2 is now a one-change comparison. |
| Measurability | 7 | 8.5 | Probe and kill rules now cover drift, `dist_f`, `leg_ground` and skid-proof promotion |
| **Overall plan quality** | **6.3** | **7.9** | |

**Re-verification (v10.2, same day).** Every claim was checked against the code, the paper notes, our logs and a new simulator scan.

| Claim in v10.1 | Verdict | Evidence |
|---|---|---|
| The target clamp is a faithful scaled copy | ✅ **confirmed** | cap scan: torque gain 0.5 vs 0.31 N·m per rad/s; 0 falls at every cap; 0.5 ms = 5 ms |
| v_w(12) ≈ 0.9, v_w(24) ≈ 1.9 m/s | ❌ ~8% high | measured 0.83 / 1.78. The formula missed ~0.6 N·m of contact rolling resistance per wheel. |
| Stroke gate 0.85·c | ❌ **blocking bug** | model_2700 settles at 0.81·c at cap 12, so the drive term would never pay at low caps. Fixed: ω_s(c) − 4; superseded in v10.3 by the outcome gate (no wheel-speed gate at all). |
| Promotion on vx − rim speed is skid-proof with slip < 0.15 | ⚠️ partly | vx − rim = sweep + slip. Fixed: hub-based sweep, which is zero for a skid by construction. |
| Field-grade rough tiles can be keyed by terrain level | ❌ false | `random_rough` isn't difficulty-scaled in B0: every rough tile is the full 0.5–10 cm. Fixed: a new `field` column. This also corrects §5.1's "the level curriculum keeps the hardest rough ground for robots that earn it": that's true only for the obstacles. |
| `dist_f` ≥ 0.5 of its start | ❌ meaningless | It starts at 0. Fixed: flat or rising over the last 300 iterations. |
| Return stroke needs ~11 rad/s | ⚠️ duty-dependent | 5.7 rad/s at 50% duty, ~11 at 67% |
| Leg actions are unclipped | ✅ | `clip_actions` 100; leg targets have no deploy clip |
| Wheel servo kd 0.5 | ✅ | `dhav1w_constants.py`; mjlab `pd_torque` + `dc_motor_clip` |
| BlackPanther2 ACS: +1.4 m/s; fixed schedules collapsed | ✅ | `takeaways/2609.13289` |
| Doubt session: peak speed **and** CoT; 0/2/5 kg, swinging | ✅ | `ps-verbatim` |
| model_2700 trained with the push gate at 0, before gate5's additions | ✅ | submission report, lineage table |
| No paper uses a wheel-speed cap | ✅ within our 41 papers | grep of `takeaways/` |
| "Emergent gaits are seed-sensitive (frobt 2026)" | ⚠️ **not supported by our note** | The frobt note says its seed spread is only in a supplement we don't have. Kept as general RL experience, without the citation. |
| Lee 2024 "rolls at 79–90% of no-load" (§2.10) | ⚠️ only 79% is in the note | 5.0 of 6.3 m/s. The 90% end is unsourced. |
| gate6's mirror 1.0 fixed the drift | ⚠️ confounded, as stated | three switches were changed together |

**v10.2 improvements beyond the bug fixes:**
- leg-only PD-gain randomisation ±10%;
- the stance-wheel torque margin as a logged diagnostic, because the pre-flight scan showed it is the real ceiling of a stride-roll.

**Scores after re-verification:**
- **v10.1 really scored ~6.8, not the 7.9 I gave it.** Its stroke-gate bug would have silenced the main drive term at the low caps, and its field-terrain rule couldn't have been implemented as written.
- **v10.2: 8.2.** Physics soundness goes to 9: the key transfer argument is now measured, not argued. Measurability goes to 9.

**v10.3 (same day): two more measurements changed the gait target.**
- **The legs can sweep 2–2.8 m/s** (pre-flight 2).
- **The wheels have no torque left near their top speed** (pre-flight 1).

So the fast gait is "**wheels at ~75–85% speed + a big leg sweep**", not G2's "wheels at maximum + a small sweep". G2's own wheel-speed gate, inherited by every draft until now, steered the gait away from it. That gate is gone; the stroke reward is now gated on the outcome. The gait-regime smoothness tax is cut to × 0.1, and the teacher's clock moves to 2.5–4 Hz.

**Mechanisms considered and rejected:**

| Mechanism | Why it's rejected |
|---|---|
| **Lateral "skating"** | The wheels can't steer. Pushing sideways needs the whole body to yaw against the direction of travel, which fights straight-line control. And the speed still has to come from a backward sweep. |
| **Locked-wheel running** | At 5.5 m/s the thighs would need ~15 rad/s in stance, near their 19 rad/s no-load speed, where they have almost no torque. |
| **Bounding** | PAW was slower bounding than rolling, and Taksh's motor-speed point applies. |

**Outcome odds** (my estimate, not a measurement):
- the probe certifies real leg contribution (c ≥ 20): **~60–65%** (was 55%);
- the full run beats model_2700 on every replace criterion: **~35–40%** (was 30–35%).

The leg authority is now measured, and the gait target matches the leaderboard's 5.15–5.54.

The gap is Phase 0's evidence: the legs are near their torque limits, and the rear knees sit low. That's why the plan is built to fail fast (kill at 600 iterations) and to measure the limit even when it fails.

**What I'd still watch:**
1. **The first cap step is the hardest discovery.** A rolling policy has to find "sweep in stance, return in air" by exploration. The stroke reward pays every backward sweep immediately, which makes this likely, but it isn't guaranteed.
2. **One seed.** Emergent gaits commonly vary by seed (general RL experience; our frobt note doesn't show the spread). A second seed is the first use of any free GPU.
3. **The gate6 switches were changed together,** so taking mirror 1.0 alone is an informed bet, not a measured fix.

## 11. Implementation (Phase 0 done, 2026-11-07)
**v10.4 status (2026-11-08): B+G2 is BUILT and tested locally** as task `xTerra-Mjlab-Velocity-Dhav1w-B0-BG2` (`STAGE=BG2`). B1 and G2 are unchanged; the tests confirm it. The teacher is built in `xterra_teacher/` and not launched.

**What was built** (new module `mdp/bg2.py`, plus hooks):
- **The cap:** `CappedJointVelocityAction` clamps the wheel velocity *target* to the env's cap in `apply_actions`. It's training only: the play/export cfg keeps the stock action terms, and `deploy.yaml` is identical to the submission's apart from the forward command range, which the exporter overwrites.
- **Cap state** on the env (prefix `_xt_cap`, saved in every checkpoint and restored on `--resume`): cap step, the fixed 20% rolling-keep lane, and per-env cap, v_w, regime edge and command ceiling.
- **Commands:** `XTerraBG2VelocityCommand`:
  - capped robots ≤ v_w(c) + 1 (ACS, at-cap lane, dash);
  - rough/obstacle tiles ≤ v_w(c) − 0.1, so they stay rolling-only;
  - the field column (1) gets the full range;
  - global range 3.5 while the cap is on (the rolling-keep lane = B1's band).
- **Regime g:** `b0.regime_g` reads the per-env edge `_xt_cap_glo` when present, otherwise G2's 3.1.
- **Stroke:** `bg2.stroke_outcome`, paid only when vx ≥ v_w(c), with no wheel-speed gate.
- **Cap promotion:** `bg2.wheel_cap_levels`. Flat-column capped robots commanded ≥ v_w + 0.5 are sampled over 25-iteration windows. Two passing windows in a row, at least 50 iterations after the last change, raise the cap one step. The cap never goes back down.
- **G2's ladder** is frozen while the cap is on (`ladder_after_cap`) and starts at 3.5 once it's off.
- **Terrain:** flat 0.50 / field 0.10 (0.5–3 cm) / rough 0.30 / obstacles 0.10.
- **Leg-only PD gains** × U(0.9, 1.1): `bg2.leg_pd_gains`. mjlab's `pd_gains` can't be scoped by joint name (it indexes actuator groups), so the wrapper picks the groups with no wheel joint.
- **Gait-regime action_rate/smoothness × 0.1.**
- **`touchdown_slip`** behind `XT_TOUCHDOWN_MATCH=1`, off by default.
- **Logs:** `wheel_cap/*` and `bg2_diag/*`: rolling-lane top speed, vx − v_w, stance sweep/slip at the cap, leg-ground rate, wheel torque margin. `scripts/analyze_log.py` prints a BG2 table, the kill warnings and the probe verdict.
- **Scripts:** `scripts/cap_scan.py` and `scripts/leg_authority.py` (the two pre-flight tests).
- **Job script:** `train_b0.sbatch` accepts `STAGE=BG2` (same warm-start guards as G2).

**Build decisions not in the v10.3 text:**
1. **Promotion also needs mean vx − v_w(c) ≥ 0.2 m/s.** Sweep and slip alone would promote "slower rim + more sweep at the same body speed", the exploit the outcome gate blocks in the reward. 0.2 is half the 0.4 sweep bar, so payload robots (a few % lower v_w) aren't locked out.
2. **Promotion survival is RELATIVE: capped survival ≥ max(0.65, rolling-keep-lane survival − 0.05)** (v10.4 validation fix). An absolute 0.90 would deadlock the cap.
   - `disturbance_gate` raises the pushes and COM band until about 20% of flat episodes fall, and holds them while falls stay under 35%, so flat survival sits at 0.65–0.80 by design.
   - B1's flat at-cap survival was only 0.91–0.93, and that was with pushes still at 120 N.
   - The lane sees the same disturbances uncapped, so the bar charges the stroke only for the falls it adds.
   - The floor 0.65 is the gate's retreat line. With fewer than 50 lane endings in a window, the bar falls back to 0.90.
   - Survival counts every capped flat-column ending, about 10× the at-cap lane's events.
5. **v_w table re-measured in the TRAINING simulator (v10.4 validation fix).**
   - Values: 0.90 / 1.22 / 1.56 / 1.88 / 2.19 / 2.51 / 2.82 / 3.35 m/s.
   - How: model_2700 deterministic, all robots capped, cmd v_w + 1 straight, full randomisation, flat-column robots, 4–6 s.
   - The gate, the regime edge, the command ceiling and the promotion gain all run in the training simulator.
   - That simulator is 0.07–0.11 m/s faster than xTerra's evaluator at every cap (different contact settings: impratio, cone). With the evaluator table, pure rolling sat 0.07–0.11 above the stroke gate (partly reopening the slower-rim exploit) and covered half the 0.2 promotion gain without any legs.
   - Pure rolling there gives stance sweep 0.00 ± 0.01 and slip 0.02–0.09 at every cap, so it can never pass the 0.4 sweep bar.
   - The evaluator table is kept as `V_W_EVAL`, for reference.
6. **The rolling-keep lane has its own 3.5 m/s ceiling; the cap-phase global range is v_w(36) + 1 = 3.82** (v10.4 validation fix). The global 3.5 had been cutting the capped ceilings at 32 and 36 rad/s to 3.5, so cap 36 asked for only v_w + 0.6. Verified by a real-simulator walk through all 8 cap steps: targets, ceilings, lane, rough-tile rolling regime, and the ladder unfreezing at OFF.
7. **Considered and rejected: shrinking capped robots' yaw/lateral commands to "top-speed" ranges.** model_2700 plus training noise falls about 3× more when capped (17 vs 5 per 64 robots in 8 s, all tilt, fallers commanded ~0.5 rad/s yaw). Scaling the ranges to the cap's ceiling did not reduce it (21 falls), and it would cut turning practice for 80% of the fleet during the cap phase, while our declared yaw range is ±1.0 and turning is where self-collision appears. The extra early falls are the donor meeting an unseen state (wheels saturated below their target); the relative survival bar holds the cap until the policy has learned it.
8. **Physics for the BG2 run: 10 ms step × decimation 2** (seniors' instruction; the policy stays at 50 Hz as the PS requires; about 2× faster training). Passed through `train_b0.sbatch` as `SIM_DT=0.01 DECIMATION=2 MAX_DELAY=2`: actuator delays become 0–2 physics steps = 0–20 ms for legs (was 5–20 ms) and wheels (was 0–10 ms). Two risks:
   - **The v_w table was measured at 5 ms.** At 10 ms rolling may settle slightly differently (the starter policy lost ~3% at 10 ms). Check `bg2_diag/vx_minus_vw` during the 50-iteration critic warm-up, when the policy is still pure rolling. If it sits above +0.05, the stroke gate is too loose; re-measure v_w at 10 ms.
   - **Training at 10 ms, judged at 0.5 ms** (xTerra's evaluator). Every candidate checkpoint must be evaluated at 0.5 ms before it counts.
9. **bg2_probe (job 581965, 2026-11-08) collapsed at the actor release, not because of BG2.** During the 50-iteration critic warm-up the donor rolled normally (rolling lane 3.17 m/s, vx − v_w ≈ 0 at 10 ms physics). The actor was then released at the config's learning rate 1e-3, while model_2700 had converged at 7.6e-5. Within 2 iterations the value loss went 0.52 → 6.81 and the symmetry loss 0.024 → 0.28. The adaptive schedule then pinned the rate at its 1e-5 floor, and the policy never recovered: rolling lane 0.03–0.34 m/s, legs on the ground 31–47% of the time, per-step reward −0.11, with joint-position, stand-still and wheel-air penalties up 20–40×. G2 has the same warm-start hooks and would have hit this too. **Fix:** `XT_POST_WARMUP_LR` (7.5e-5, the donor's rate) for the first actor step and `XT_POST_WARMUP_LR_MAX` (3e-4) as a ceiling for 150 iterations, both set by `train_b0.sbatch` for G2/BG2 warm starts. The analyser now warns `RELEASE SHOCK` (value loss > 5× right after the release, or the rate pinned at its floor), and the rolling-lane kill compares against the warm-up window. The same signature was visible in the 40-iteration CPU check and was wrongly put down to the small batch.
4. **Analyser calibration (v10.4 validation fix):** the rolling-lane kill compares the lane with its own iteration-50–150 baseline (−0.1 m/s), not the evaluator's 3.15. The verdict fails on any KILL or FALLING PAYS line. FALLING PAYS is checked per cap step, because the ladder is frozen while the cap is on.
3. **The stroke gate is hard (vx ≥ v_w),** as specified. Any real gain above the wheels-only speed is paid at once, because v_w(c) is where a capped rolling robot already sits.

**Reward audit (2026-11-08, model_2700 + training noise σ_leg 0.6, 64 robots × 400 steps):**
- **net per-step reward:** BG2 +0.009, G2 +0.018. Both are positive, so falling doesn't pay. BG2's is lower because its progress pay is capped at slower commands (0.62 vs 1.37).
- **largest costs in both:** smoothness, action_rate, joint_pos_penalty, leg_cot. That is the warm-start leg-noise tax, which shrinks as σ falls. Watch `neg` and FALLING PAYS in the probe.

| File | What |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/b0.py` | regime blend, alive, CoT, stroke, slip, impact, torque margin, tilt and height bands, self-contact termination, flat-tile mask, B0 command class, push ramp, diagnostics |
| `xterra_loco/mjlab/tasks/velocity/mdp/bg2.py` | BG2: wheel cap (action term), cap state, cap-keyed command, outcome-gated stroke, cap promotion, frozen ladder, leg-only PD gains, touchdown slip, BG2 logs |
| `config/dhav1w/b0_env_cfg.py` | tasks `xTerra-Mjlab-Velocity-Dhav1w-B0-B1` / `-G2` / `-BG2`, `B0Runner` (σ caps, entropy schedule, critic warm-up, clip backstop), runner cfg with mirror loss |
| `mdp/curriculums.py` | ladder `floor_cap`, `start_cap`, `survival_from_certifying` (off by default for old tasks) |
| `scripts/export_final.py` | `--lin-vel-x-max` writes the validated forward speed into `deploy.yaml` |
| `scripts/test_b0.py` | Phase 0 unit and simulator tests (all pass locally on the matching mjlab 1.5.3 / rsl-rl-lib 5.4.0) |
| `scripts/eval_battery.py` | the §6.0 PS battery |
| `scripts/analyze_log.py` | log verdicts, incl. B0 diagnostics |
| `scripts/hpc/{test_b0,train_b0,eval_battery}.sbatch` | the jobs; see `RUNBOOK.md` |

**Implementation review (2026-11-07), fixes applied and tested:**
1. **The world edge:** robots spawn facing any direction and can run 120 m in 20 s, but the old 50 m border put the near edge 62 m from row 0. Blind robots would have driven off the world. The border is now 130 m.
2. **The forward-only command lane** was getting old lateral and yaw commands re-inserted by the hold logic. Fixed, with a test.
3. **The battery's point payload** sat at +24 cm instead of +14 cm. Fixed.
4. **The G2 rough-tile speed cap** is now 3.1 m/s (= G_LO), so rough ground stays fully in the rolling regime.
5. **The mirror-loss weight** went from 0.1 to 0.5. At 0.1 the term was about 0.002 against a surrogate loss of about 0.01, too weak to correct the drift that fails R1b's dash.

**Local verification:**
- All 29 unit checks (25 reward-term + 4 ladder) and all simulator checks pass, incl. the new forward-lane, flat-tile-mask and 130 m border checks.
- Self-contact calibration: 0 contacts over 8000 policy steps.
- 3-iteration B1 and 4-iteration G2 training smoke runs: hooks, mirror loss and warm start all confirmed; the actor is bit-identical during the critic warm-up.
- The battery on R1b `model_800` (5 ms): sweep 3.19 m/s, but **the dash fails** (64 m lateral drift), self-contact appears at one payload corner, and stance error is 0.21 rad. So the gates bite.

## 12. File map
- `plan/results.md`: every run and its post-mortem
- `takeaways/`: one file per paper, ranked
- `xterra_high_speed_challenge/scripts/analyze_log.py`: log verdicts
- `xterra_high_speed_challenge/scripts/hpc/*.sbatch`: jobs you submit
- `hpc_results/`: runs and evaluations copied down from the HPC
