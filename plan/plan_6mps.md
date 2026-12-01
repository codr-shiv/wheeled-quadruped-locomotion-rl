# Plan: DHAV-Hy to 6 m/s on the leaderboard

**Goal:** beat the current leaderboard top (team 7882 at 5.15 m/s, xTerra's own baseline at 5.54) and reach **6.0 m/s, without falling**, in xTerra's scoring.

**Rules that never bend:**
- hardware constants untouched
- the evaluator's 57/60-input observation
- a TorchScript `final.pt` + `deploy.yaml` from the same commit
- 50 Hz control on Pi-class hardware

**Method:** every step comes from a paper in `takeaways/` and is adapted to a wheeled robot where the paper was legged. Runs change one thing at a time, against a control.

---

## 1. The physics: why 6 m/s needs the legs, and how they can deliver it

Facts from the repo:
- **Wheel:** radius 0.086 m; free-spin limit 40 rad/s, so **3.44 m/s rolling**; zero torque at 45 rad/s (3.87 m/s); stall torque 14 N·m; command clip ±45 rad/s.
- **Legs:** hip and thigh 40 N·m at 19.03 rad/s no-load; knee 80 N·m at 9.52 rad/s; stance height 0.44 m.

What follows from them:
1. **Rolling alone tops out around 3.0-3.4 m/s.** The torque left at speed falls to zero at 40 rad/s. The best published wheeled-legged RL result reached 79% of its no-load rolling limit (Lee 2024: 5.0 of 6.3 m/s). For DHAV that's about 3.0-3.4 m/s.
2. **Above about 3.9 m/s, a wheel touching the ground acts as a brake.** It would have to spin faster than its zero-torque speed. So **at 6 m/s the wheels can't simply roll along the ground.**
3. **The legs add speed during stance.** A wheel in contact doesn't slip when body speed = wheel rim speed + backward sweep speed of the wheel hub relative to the body. With the wheel at 30-35 rad/s (2.6-3.0 m/s rim, where it still has torque: about 2-3 N·m minus losses) and the leg sweeping the hub back at about 3 m/s, the body moves at about 6 m/s.
   - The swing phase returns the leg forward through the air.
   - **This is a "stroke" or skating gait:** rolling stance + leg sweep + aerial return. Pure legged running is the special case with the wheel locked (wheel target 0 makes the wheel a foot).
   - The thigh's no-load speed of 19 rad/s on a leg of about 0.4 m gives up to about 7 m/s of hub sweep with no load, roughly 3-4 m/s under useful torque. So 6 m/s is **within the actuator envelope**, and xTerra's 5.54 m/s baseline is an existence proof in their own simulator.
4. **The stock reward forbids this gait.** `wheel_air_dwell` (weight **−1.0**) penalises any wheel in the air for longer than 10 ms. It is relaxed only for sideways and turning commands, **never for forward speed**. `wheel_contact_cycles` and `soft_landing` also tax lift-offs. A policy trained on the stock reward can't discover the stroke. **This is the single most important change in this plan**, and it isn't a hardware change.

> Points 3 and 4 are my physical reasoning built on the papers, not a published result for wheeled-legged sprinting; no paper covers that, according to the team compendium. Phase 0.4 tests the reasoning before we commit GPU time.

---

### 1.1 What the teammate's scripted tests (audit/E3_*) do and don't show
**Confirmed, and we use it:**
- Pure rolling settles at **3.08 m/s** (38.4 rad/s, 6.8% slip) in plain MuJoCo.
- A wheel in contact above about 3.9 m/s **brakes hard:** from 5.0 m/s it decelerates to 3.08 m/s in 0.8 s (Mode D).
- This matches section 1, points 1-2.
- They also report an earlier ATRos policy at **3.40 m/s**, so our Phase 1 target is already reached on the team.

**Not shown:** "stride-augmented gaits cannot exceed 3.44 m/s". Four reasons:
1. **The leaderboard contradicts it, in xTerra's own evaluator:** xTerra baseline 5.54 m/s, team 7882 at 5.15, team 4389 at 3.70, all without falling or self-collision. xTerra's README also says the legs can take the robot past the wheel limit.
2. **The braking argument assumes the wheel hub moves at body speed.** In a stroke, the hub sweeps backward relative to the body during stance, so the wheel only needs ω = (v_body − v_sweep)/R, below 40 rad/s. None of the scripts tested that: Mode B kept the wheels on the ground during the leg's *forward* return, which over-speeds the wheel and brakes. The return has to be in the air.
3. **The scripted robots fell over:**
   - Mode B: roll 47-106°, base height 0.15-0.23 m.
   - Mode C: pitch −48 ± 12°.

   Those numbers describe failed open-loop scripts, not the physical limit. RL routinely finds gaits that hand-written scripts don't.
4. **The settings don't match the repo:** MuJoCo 3.3.0 (the repo pins 3.10), leg Kp 80/120 and Kd 2.5/3.5 (the repo uses 40/40 and 1.0), wheel Kd 2.0 (the repo uses 0.5). The traction comparison also caps forward traction at μmg while leaving the drag force uncapped, though both are friction-limited.

**One point in their favour:** policies commanded to 4-5 m/s "pitched or rolled over". That's expected while `wheel_air_dwell` penalises the only way out (an airborne return) and the tracking kernel saturates. Phase 3a addresses exactly that.

### 1.2 Starting point: the teammate's code (snapshot in `teammate_snapshot/`, 2026-11-06)
- **Base version:** `b206469`, 2 commits behind `origin/main`. It's missing `b4336ec` (TorchScript `final.pt` + `scripts/export_final.py`). The work is uncommitted. Hardware constants and the MJCF are **unchanged** ✓.
- **Reusable as-is:**
  - `tracking_gated_speed_levels`: a speed ladder decoupled from terrain, with error- and survival-based promotion, hysteresis and state that survives checkpoints. **This is Phase 1a, already built.**
  - `e2_env_cfg`: flat corridor; tracking std_max 2.0 and progress cap 5.5 scaled to a 5 m/s ladder; a 25% "at-cap" command lane; NaN sanitising.
  - PRPN estimator (`prpn.py`, `atros_ppo.py`): newest-frame indices and the velocity target (critic `[60:63]/2.0`) both verified correct; exportable via `as_jit()`.
  - Evaluation extras: velocity-estimate error, a 100 m sprint from rest, a falls/out-of-bounds breakdown.
- **Gaps:**
  - All 26 stock rewards are kept, including `wheel_air_dwell` −1.0, so leg propulsion is penalised. That explains the plateau at exactly the wheel limit (wheels at 40.0 rad/s, legs idle).
  - Commands are sampled uniformly (no ACS or ramp).
  - The `deploy.yaml` snapshot issue still applies.
  - `atros_terrain_levels_vel` and `atros_e2_env_cfg` aren't registered (dead code).
  - The saturation-logging limits are wrong (35/45 hip/thigh instead of 40/40; logging only).
  - The z latent has no loss of its own (PPO gradients only), so it isn't HIM's contrastive latent.
- **Their results** (their own evaluator, not xTerra's):
  - ATRos `model_2098`: 3.40 m/s sustained at a 5 m/s command, but **every** environment went out of bounds at 3.0-4.0 m/s commands. 100 m from rest: 66 falls, 124 out of bounds out of 128. Not submittable.
  - Baseline E2 `model_1798` (**stock MLP**, so the stock exporter works as-is): stable up to a 3.0 m/s command (2.78 achieved, 99% completion), saturating at 3.2-3.4.
- **Decision:**
  - Start from their E2 environment + tracking-gated curriculum.
  - **Warm-start from Baseline E2 `model_1798`** (same input and output widths, stable); ATRos is a Phase 2 estimator candidate.
  - **Phase 1 shrinks to:** export fix, merge `b4336ec`, ACS + ramp (1b-1c), then gate G1 with `model_1798` fine-tuned.

## 2. A leaderboard finding to fix first (Phase 0.1)

**Finding:** `params/deploy.yaml` is written **once, when training starts** (`xterra_loco/mjlab/rl/runner.py:78`, `dump_deploy_descriptor`). At that point the speed curriculum's range is still the starting box (`lin_vel_x = (−0.5, 0.5)` in `phase1_highspeed_env_cfg.py:231`). The curriculum widens it later (`mdp/curriculums.py:40`), but `deploy.yaml` never sees that.

**Evidence that it matters:**
- The example policy's `deploy.yaml` says `lin_vel_x: [-1.0, 0.5]`.
- Its leaderboard score is **0.51**, while our sweep showed it can reach **1.71 m/s** without falling.
- About ten teams sit at exactly 0.51.

So the leaderboard very likely commands the policy at its declared `lin_vel_x` maximum. **A 6 m/s policy exported the stock way would probably score 0.5.**

**Fix:** at export, write the **final trained command range** into `deploy.yaml`'s `twist_command`, reading the curriculum's final cap from the checkpoint or training log. This is honest: it's the range the policy was trained against, which is what xTerra's README asks for.

**Check:**
- Evaluate with the command set to that maximum.
- Submit the first improved policy and confirm its leaderboard number matches our estimate. That tells us whether the hypothesis holds.

---

## 3. Phases, gates and experiments

**Every run reports the same scorecard:**
- **Leaderboard estimate:** speed at the `lin_vel_x` maximum, flat ground, standing start, no fall.
- **Headroom:** the sweep's max vx.
- **100 m time from standstill.**
- **Falls:** with 0 and 10 kg payload and at the centre-of-mass corners; after a 250 N, 0.1 s push at 0, 2 m/s and max speed.
- **Training health:** action noise σ (README: low σ means smooth); per-motor peak torque share; wheel air time.
- **Physical-consistency check:** the joint torque-speed points must stay inside the actuator envelope. The model clips them, but watch for exploitation of contact chatter.

**Decision rule:** keep a change if it gains at least 0.2 m/s on the leaderboard estimate, or cuts falls with no speed loss, **on 2 seeds**. Otherwise drop it and log why. Two A100s means two runs at a time, always queued (README §6).

### Phase 0: ground truth and tooling (days 1-2)
| ID | What | Source |
|---|---|---|
| 0.1 | Export fix for `deploy.yaml` `lin_vel_x` (section 2) | repo finding |
| 0.2 | Evaluation upgrade: `eval.sbatch` gains a **dash mode** (standing start, command at the maximum, accelerate, hold, record 100 m time and max vx) and a **leaderboard-estimate** line | BlackPanther2's accelerate-hold-decelerate protocol; compendium §12.3 |
| 0.3 | **E0 control:** stock task, 4096 environments, about 3000 iterations, 2 seeds. Measures A100 steps/s, our baseline numbers, and the 1e-5 learning-rate behaviour (adaptive KL with initial σ = 1.0) | Rudin 2021 (defaults) |
| 0.4 | **Targeted stroke check** (the rolling test is already done; see 1.1). Run in mjlab with the repo's own gains. Start the robot at 4 m/s, sweep one leg pair's hubs backward at a constant speed s while their wheels touch the ground, and keep the other pair airborne. Measure the wheel speed and the forward contact force on the stroking wheels. **The prediction from section 1:** ω ≈ (4 − s)/R < 40 rad/s and the contact force is forward (driving). If instead the force is braking, drop Phase 3's stroke route and go to a wheels-locked legged gait (3b iv). This test isolates the one mechanism the scripts didn't test. | section 1; 1.1 |
| 0.5 | **Coordinate with the teammate:** share the `deploy.yaml` finding (their 3.40 m/s policy probably scored about 0.5 for the same reason). Ask whether their 3.40 m/s checkpoint can serve as the Phase 1 warm start; it needs a matching architecture, or distillation. | 1.1 |

**Gate G0:** the export fix works, the evaluator agrees with the example policy (0.5 at its maximum), the E0 numbers are logged, and the stroke adds speed in the scripted test.

### Phase 1: own the wheel regime, up to about 3.3 m/s (days 2-5)
The stock speed cap rises only with **terrain level**, and promotion needs 12 m of travel (Rudin's curriculum). That is the 0.5-1.0 m/s trap. These changes are stacked in order, each kept only if it passes the decision rule:

| ID | Change | Source | Adapted for DHAV |
|---|---|---|---|
| 1a | **Decouple the speed cap from terrain level.** The cap grows +0.1 m/s when forward tracking is above 80% (yaw separately above 60%); start at 10% of the target | S-Cheetah 2605.27909; Margolis grid curriculum (via HACL) | Every time the cap changes, also update the tracking std_max (0.4·cap, 0.27·cap) and the `directional_progress` cap. The repo's own comment insists: "KEEP THIS TIED TO x_max" |
| 1b | **ACS:** new commands drawn from [v_now − 1, v_now + 1] m/s | BlackPanther2 2609.13289 (+1.4 m/s in their ablation) | Applied to forward commands; yaw stays uniform within the curriculum |
| 1c | **Standing-start ramp:** 75% of episodes start from rest with the command ramped over 1 s; 25% continue from the previous episode's state with Δcommand ≤ 2 m/s | Hound 2312.17507 | This is exactly the dash's standing start |
| 1d | **Speed-run terrain:** flat + mild rough only (drop the `drop2m` column and the 25° slopes for this phase) | HACL (too much randomisation slows the policy); xTerra README §6 | Terrain robustness comes back in Phase 5 |
| 1e | Tracking weights that **grow with commanded speed** | Hound 2312.17507; Go2-W 2606.21387 (tracking doubled on flat) | Stops the policy giving up on high commands |

**Gate G1:** leaderboard estimate ≥ 3.0 m/s with no falls on flat ground and with 10 kg. **Submit to `main`.** That alone would be about 5th on today's board.

### Phase 2: stability and estimation at the wheel limit (days 5-8)
| ID | Change | Source |
|---|---|---|
| 2a | **Wheel-placement penalty:** p_hip + 0.5·v_cmd | HWS s10846 ("critical for high-speed stability") |
| 2b | **Motor power-variance** penalty, or leg-effort std (pick one) | HWS; Go2-W 2606.21387; Hound's gait reward was worth +0.5 m/s on the real robot |
| 2c | **Left-right mirror augmentation** in rsl_rl | Mittal 2403.04359 |
| 2d | **Velocity estimator** (MLP 256/128 on the 6-frame history, supervised by simulator velocity) inside `final.pt` | Ji 2202.05481 (strongest ablation); HIM 2312.11460 |
| 2e | **Velocity projection bonus** v_cmd·v | Lee 2024, via the compendium |
| 2f | **Orientation penalty that tightens with speed**, plus training termination at 45° | BlackPanther2 (orientation −5 → −100); compendium |

**Gate G2:** stable at 3.3-3.4 m/s; σ falling; no motor carrying a dominant share of torque.

### Phase 3: break the wheel ceiling (days 8-14). This is the crux.
Warm-start from G2 (README: "warm-starting helps a lot") and raise the command ceiling in Stage II style: 3.4 → 4.5 → 5.5 → **7.0 m/s**. Hound trained to 7 m/s to run 6.5. ACS keeps every command reachable.

| ID | Change | Source | Notes |
|---|---|---|---|
| 3a | **Gate the air-time penalties by speed:** scale `wheel_air_dwell`, `wheel_contact_cycles` and `soft_landing` by a factor going 1 → 0 as the command rises from 3.0 to 3.6 m/s | section 1 (my analysis); Bjelonic 2010.06322 (step only when needed) | **Without this, the stroke gait is penalised every step.** Below 3 m/s the robot still rolls, as Lee 2024 recommends. |
| 3b | **Leg-propulsion shaping**, one per arm, compared against 3a alone: (i) clock-free gallop or bound pair reward, gated above 3.4 m/s (S-Cheetah); (ii) Hound's trot contact reward, gated; (iii) morphological symmetry, bound pairing (2403.10723); (iv) none: let the gait emerge, as Fu 2021 and Lee 2024 report | as listed | 4 arms × 2 seeds = 4 queue slots of 2 GPUs. Pick the winner by leaderboard estimate. |
| 3c | **PPO for the bigger change:** 48 steps per update (196k batch); check entropy and σ | Rudin 2109.11978; xTerra README ("tune PPO when you make big changes") | Only if training stalls |
| 3d | **Contact-velocity penalty** just before wheel touchdown (−6‖v_z‖²) | Hound | Softens landings once lift-offs are allowed, replacing the blanket `soft_landing` |

**Gate G3:** leaderboard estimate ≥ 4.5 m/s with no falls. **Submit.** That beats xTerra's README figure for rolling and sits close to the top of today's board.

### Phase 4: 4.5 to 6 m/s (days 14-20)
- Warm-start in steps of about 0.5 m/s, each stage running until reward and curriculum flatten (README: stop once converged; about 2 h shows whether an idea works).
- Stage II regularisers as speed rises: joint acceleration, roll and pitch rate (BlackPanther2, with their weights scaled down for a 22 kg robot).
- If speed stalls between 5 and 5.5 m/s, diagnose with the scorecard before adding anything:
  - **Wheel braking:** rim speed above 3.9 m/s while in contact. Fix: shape for a lower wheel speed during stance.
  - **Joint saturation:** hip or knee at the envelope edge. Fix: power balance (2b).
  - **Pitch instability:** fix with 2f.
- **Gate G4:** leaderboard estimate **≥ 6.0 m/s**, 0 falls over 100 seeds on flat ground with 0 and 10 kg. **Submit.**

### Phase 5: make it scoreable and robust (runs alongside Phase 4)
| ID | Change | Source |
|---|---|---|
| 5a | Bring back the full terrain mix and payload corners as a short **fine-tuning stage**; the hidden simulation test is "more rigorous" (compendium) | BlackPanther2 Stage II; Rudin |
| 5b | **CaT hard constraints:** base/thigh/calf contact, orientation beyond 45° | 2403.18765 |
| 5c | Pushes at every payload, at 0, 2 and max speed | compendium §8 |
| 5d | Export check: estimator inside `final.pt`, final `lin_vel_x` in `deploy.yaml`, clean-checkout `eval_hs_dhav1w.sh submission/final.pt`, ARM inference time against the 20 ms budget | xTerra README §1; 2604.19275 |

---

## 4. Running it on the HPC
- **Throughput:** two runs at a time (account limit 2 GPUs, shared with a teammate). Agree on the split in advance.
- **Each run:** about 3-6 h on an A100. Measure in E0 and adjust.
- **Per phase:** about 6-12 runs including 2 seeds at each decision.
- **Total:** about 50-70 runs over roughly 3 weeks.
- **Naming:** `p<phase>_<id>_<seed>`, for example `p3_3b-i_s1`. Each run's log lines record the git commit hash, hypothesis, change and source paper.
- **Results log:** a single table (one row per run, scorecard columns), updated after every evaluation. It becomes the report's ablation section, which is 10% of the score.
- **Leaderboard cadence:** scored from `main` every 4 days (last 2026-11-04, so roughly 11-08, 11-12, 11-16 and so on). Merge the best gated policy before each date.

## 5. Risks and mitigations
| Risk | Mitigation |
|---|---|
| The leaderboard doesn't command at the `deploy.yaml` maximum | Gate G1's submission confirms or refutes it at almost no cost |
| The stroke gait is infeasible or exploits the simulator | 0.4 scripted test; actuator-envelope checks on every run; MuJoCo replay in xTerra's evaluator |
| Gating air-time penalties makes the policy hop at low speed | Gate starts at 3.0 m/s; zero-command and low-speed scorecard rows |
| The real robot (60% of the score) differs from simulation at 6 m/s | Hardware constants untouched; Phase 5; keep the G3 policy as a safer fallback for the real run |
| Duplicate work with the teammate | Read their `audit/` first; split the GPUs; they cover ATRos/HIM, we cover curriculum, speed and gait |

## 6. First actions
1. Read the teammate's `audit/E3_*` reports (login node, `cat`).
2. Implement 0.1 (export fix) and 0.2 (dash evaluation) on an `approach/...` branch.
3. Queue E0 × 2 seeds.
4. While E0 trains: implement 1a-1c and 3a behind config flags, so later phases are config changes, not code changes.
