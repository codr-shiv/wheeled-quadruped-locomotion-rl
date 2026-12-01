# FINAL AUDIT: rewards and curricula across all branches (2026-11-26)

Merged from `docs/_audit_parts/A.md`–`E.md` and `docs/REWARD_AUDIT.md`. Read-only synthesis; no code was changed. Weights are per second (mjlab multiplies by dt = 0.02). Where the part files disagree, the row says so.

**Robot and rule context.** dhav1w is a wheeled-legged quadruped. A diagonal gait is required; galloping, bounding and flight are banned (organiser deployability gate, 2026-11-23 review). The wheel free-spin limit is 40 rad/s × 0.086 m = **3.44 m/s**, so any speed above that has to come from the legs.

**Today's finding (2026-11-26).** The evaluation model (`dhav1w.xml`) has wheel **rolling friction 0.01**. Adding it to training causes immediate galloping: flight at speed went from **0.05 to 0.19** and the diagonal-gait reward from **0.62 to 0.18**. Torsional friction 0.02 had a mild effect; grip had none. With rolling friction 0.01, the pure-rolling top speed falls from 3.44 to about 3.24–3.30 m/s (REWARD_AUDIT §4), so the legs-only gap to the 4.25 m/s cap gets bigger. A gated rolling-friction curriculum has been implemented. It is off by default; turn it on with `XT_WHEEL_ROLL=1` or the file `highspeed/WHEEL_ROLL`. Because of this, **any reward term that pays for airborne wheels, or relaxes an anti-air penalty, matters more now than in any earlier run.**

## 1. Executive summary

1. **Biggest gallop drivers in the history:**
   - air-time pay: `stride_air_time` (raised 0.4 → **1.0** on pp/main and kept on gallop01 to get "longer flight = longer stroke"); `leg_utility_swing`; `swing_clearance` (live run);
   - anti-air penalties relaxed at speed: `wheel_air_dwell` relaxed 90 % above 3.4 m/s or × (1 − leg_need); `lin_vel_z` relaxed 60 %; `cg_vertical` ×0.5 with any wheel up (live);
   - leg-stroke-speed pay: `coordinated_stroke` +5, `rear_thigh_drive` +5, `stance_leg_push`.
2. **Documented flight outcomes.** Skater run 14 (submission lineage) had no wheel down for **53 %** of the time at 7 m/s (51 % at 10,500). gait_worthy (speed-only) had no wheel down 96 % at launch. kachua was "mixed with flight" with 0 % all-wheels-down above 3.5 m/s. pp/main 34,900 and gallop01 35,400 are a **rear-drive bound/gallop** at about 6.1 m/s.
3. **Best terms worth keeping (flight-proof or anti-gallop):**
   - `gait_pattern` (live, −7.5/s in flight), `neighbor_swing`, `air_time_variance`/`feet_air_time_variance`, `joint_mirror` (diagonal prior);
   - `coordinated_stroke` (grounded-only form; the live run's only flight-proof speed term);
   - `diagonal_gait` (live; the only linear yaw-progress signal) and `diagonal_pair_gait` (constrained_test; pays exactly the required pattern);
   - unrelaxed `lin_vel_z`, and the hard guards (self-collision, joint stops, CG zone).
4. **Key faults:**
   - `diagonal_sync` scores all-four-airborne as 1 (bug, stride-roll);
   - `load_transfer` switches off below 3 grounded wheels; `cg_over_contacts` has no rule in flight;
   - `ground_rolling_drag` (sub1) applies to grounded wheels only, so contact is costly and flight is free;
   - `directional_progress` was uncapped to the command (grid, rolling model_2700, baseline);
   - the live run's yaw kernels have a fixed width and give no gradient in big turns (F1); `heading_hold` saturates in turns (F2).
5. **Curricula that worked:** two-fold Fold 1 caps with fall gates; robust-first rho lock; `terrain_levels_tracking` with the row-5 lock and the row-10 ceiling; MuJoCo cap ceiling; command lanes (dash, skate, spot-turn). The speed-scheduled reward relaxations "worked" for speed but produced the flight.
6. **For the current run (oneshot_v2):** before the rolling-friction curriculum is switched on, make `swing_clearance`, `cg_vertical`'s step-ease, `stride_air_time` and `speed_beyond_rolling` flight-proof (require n_air ≤ 2), and lower the cap margin from 1.0 to 0.5. Fix the yaw kernels mid-run (§6).

## 2. Branch index

| Branch | Date (last commit) | Task trained | Best documented result | Gallop outcome documented | Part |
|---|---|---|---|---|---|
| test/grid_curriculum | 2026-11-07 | HighSpeed-Phase1 + HACL grid curriculum | 2.91 m/s at 10.1 % falls (`best_fast`) | none (pure rolling; no air pay) | A |
| approach/rolling | 2026-11-08 | B0-B1 (model_2700) | 3.25 m/s sustained, 0 falls, 10 kg ok | pure rolling; G2 / E2-R1 configs (untrained) remove all anti-air terms | A |
| test/2_fold_curriculum | 2026-11-08 | TwoFold (twofold_6k, 5999) | 3.17 m/s at a 5 cmd, 0 falls; DR hedging about 25–30 % under the command | rolling only; legs never stepped | A |
| approach/stride-roll | 2026-11-08 | StrideRoll (stride_10k, 9999) | 4.79 m/s at a 6 cmd; 2/36 falls | diagonal alternation 0.58 at 4–5 m/s, **0.01 at 6 m/s ("gait breaks down")** | A |
| test/2_fold/skater | 2026-11-09 | TwoFold-Skate runs 1–17 | run 14 it 10,100: 5.78 m/s (evaluator), 2 stair falls; submitted on main `ad9784b` | **53 % no-wheel-down at 7 m/s** (run 14); 51 % (10,500) | A |
| test/knee_method | 2026-11-09 | Skate run 18 | failed target: 5.92 → 5.86 m/s; falls 4.4 → 9.2 % | same skate flight terms | B |
| test/gait_worthy | 2026-11-09 | TwoFold-SpeedOnly run 19 | 6.04 m/s peak; best usable 10,400 (6.03 / 5.61 at 10 kg) | all anti-flight terms removed; **no wheel down 96 % at launch** from 11,100 | B |
| test/sub1_robust | 2026-11-10 | Skate runs 20–22 + ablations | each run lost 0.3–0.4 m/s; leaderboard 2026-11-10: fell, 2.59 m/s | `ground_rolling_drag` (grounded only) = gallop trigger; −0.26 m/s | B |
| test/world_execution | 2026-11-10 | organiser Phase1 baseline (no team run) | xTerra baseline 5.54 m/s ranked | baseline penalises flight at all speeds | B |
| test/heading_hold | 2026-11-11 | deploy PI heading wrapper on 10,100; Skate-World retrain | 137/138 gates; about 5.78 m/s; world retrain did not fix drift | inherits skate flight terms | B |
| test/clean | 2026-11-13 | organiser baseline | leaderboard 2026-11-13: 8914 6.01 m/s, **fell**, not ranked | none (code = baseline) | C |
| speed | 2026-11-16 | none (plan only, "didn't work") | — | plan lists gallop as a candidate gait | C |
| MUJICA | 2026-11-13 | Mujica-Dhav1w (P3O + GRU) | stroke4 model_499: 5.77 m/s, 0 falls flat; stairs stall | `lr_symmetry` "makes the stroke a bound" | C |
| kachua | 2026-11-13 | SprintV3-D2 (8000 its) | 5.77 m/s evaluator, 0 falls; stairs not climbed | **"mixed with flight" at 7 m/s; 0 % all-wheels-down above 3.5 m/s** | C |
| test/2_fold/gait | 2026-11-13 | TwoFold-Gait (gait_v2…v2h) | gait_v2 it 1200: 5.04 m/s; 45/84 turn runs self-collided | `wheel_air_dwell` removed; flight-paying terms kept | C |
| upcomming_leaderboard (local / origin) | 2026-11-16 / 2026-11-15 | TwoFold-CG fine-tune of 11,400 (stages A–C2) | C1 at 21,000: 0 falls / 0 stalls on obstacles, flat 5.60–5.68 | run-14 lineage: 53 % no-wheel-down | D |
| privileged_predictor = main | 2026-11-22 | TwoFold-CG-Scratch (cg_scratch) | 34,900: 6.07 m/s (0 kg), 5.06 (10 kg), 0 falls; **leaderboard 2026-11-21 ranked, 5.41 m/s** | stride_air_time raised to 1.0 for longer flight; Guide §20.8 calls the gait "galloping" | D |
| ultimate_test | 2026-11-23 | none (evaluation tooling) | carries the 34,900 card | Terrain.py is where the galloping was observed | D |
| gallop_experiment | 2026-11-23 | CG-Scratch + gallop_terms, warm start from 34,900 | 37,000: 5.0 / 4.9 m/s, 0 falls; placement did not move | built on the 34,900 bound/gallop | E |
| gallop01 | 2026-11-24 | CG-V2-FT (500-it fine-tune of 34,900) | **submission 35,400**: 6.12–6.22 m/s, 0 falls / 0 self-collision | **rear-drive bound/gallop submission** | E |
| constrained_test | 2026-11-25 | Deploy lineage → Deploy-Ride (run B, it 500) | B500: 5.22 m/s; 9/144 obstacle-stress falls; starter eval 31/31 | no flight measurement; no flight penalty; legs mandatory above 3.44 | E |
| cg_implementation (live, oneshot_v2) | 2026-11-25 tip; run 2026-11-26 | OneShot (44 terms) | caps x 4.25, yaw 1.81; about 3.44 m/s; flight 4.4 %, diagonal share 0.70, falls 18 % | lift and flight incentives with no flight check (F3); rolling friction tests: flight 0.05 → 0.19 | E, REWARD_AUDIT |

Note: origin/cg_implementation (a6109ce) and local d3118a0 have identical trees; only the authorship was rewritten (E §0).

## 3. Master reward catalogue

Notation:
- `ramp(lo,hi)` = clamp((|cmd_x| − lo)/(hi − lo), 0, 1);
- `gate(lo,hi,r)` = 1 − r·ramp;
- `agil(r)` = 1 − r·clamp(|cmd_y|/0.4 + |cmd_wz|/2, 0, 1);
- `leg_need` (live run) = 1 for v_x ≥ 3.4, |wz| ≥ 1 or |vy| ≥ 0.3;
- "live" = cg_implementation / oneshot_v2 (REWARD_AUDIT).

Branch abbreviations:
- P1 = base `_phase1_rewards` (grid, rolling, 2fold, stride, skater, KM, gw, sub1, world_exec, hh, clean, speed);
- 2F = 2_fold_curriculum; SR = stride-roll; SK = skater; KM = knee_method; GW = gait_worthy; S1R = sub1_robust; HH = heading_hold; G = 2_fold/gait; MJ = MUJICA; KA = kachua;
- UL = upcomming_leaderboard; PP = privileged_predictor/main; GE = gallop_experiment; G01 = gallop01; CT = constrained_test; LIVE = cg_implementation.

"Best" marks the weight used in the best-documented run of that lineage, or one the docs say was tuned.

### 3.1 Tracking

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| com_off_direction | \|v_COM,⊥\| | KA −1.0; UL/PP/GE −0.5 | COM drift | — | no | KA, UL, PP, GE, G01 |
| cross_track | min(\|y_cross\|, 2) | MJ −0.5 | line hold | — | no | MJ |
| heading_drift | clamp(heading_err, ±1)² (PID state) | MJ −2.0 | heading | — | no | MJ |
| heading_hold | min(\|wrap(ψ−ψ_ref)\|, 0.5) × speed ramp. Variants: ramp(cmd; 2,3) (SK/KM); ramp(0.3,0.6) with ψ_ref kept across straight segments (S1R); `heading_hold_all` gate on max(\|cx\|,\|cy\|,0.5\|wz\|) (UL/PP/GE/LIVE); live ref = segment heading + ∫cmd_wz | SK/KM −2.5; S1R −5 (runs 20–21), −3 (run 22); KA −2.0; UL −2.5; PP/GE −5.0; LIVE −5.0 | drift | not observable to the actor (KM); **LIVE F2: saturates at 0.5 rad within about 0.5 s in under-tracked turns, then a constant −2.5/s with no gradient; wraps periodically** | no | SK, KM, S1R, HH, KA, UL, PP, GE, G01, LIVE |
| hip_sidestep | sideways cmd: lifted legs' hip rate toward cmd, planted legs' away, × body progress | LIVE +1.0 | sidestep | — | no | LIVE |
| lateral_vel_error | \|cmd_vy − v_y\| | MJ −0.5 | side-slip L1 | — | no | MJ |
| low_speed_precision | exp(−(‖e_xy‖/0.15)²) for 0.1 < ‖cmd‖ ≤ 3 | +0.5 (SK, KM, G, UL, GE) | slow accuracy | earns about 0 (GE guide) | no | SK, KM, S1R, HH, G, UL, PP, GE, G01 |
| off_direction | clamp(relu(−along−0.1) + 0.5·relu(perp−0.1), ≤ 1.5) | −0.5 everywhere | wrong-way motion | returns 0 until directional_progress has set the direction (order-dependent, UL) | no | all P1-derived |
| position_progress | clamp((‖e‖_prev − ‖e‖)/dt, ±2) | +0.5 | potential shaping | — | no (GE: maybe, speed by any gait) | SK, KM, UL, PP, GE |
| position_stall | 1[‖v‖ < 0.1 ∧ ‖cmd‖ > 0.3 ∧ ‖e‖ > 0.5] | −1.0 | anti-stall | — | no | SK, KM, G, UL, PP, GE |
| segment_position_goal | [t_left ≤ 2]/(2(1 + ‖e‖²)), e = ∫(R(ψ_ref)cmd − v)dt clipped at 5 m | +2.0 | Chamorro position goal | earns little (GE guide: drop) | no (GE: maybe) | SK, KM, G, UL, PP, GE |
| straight_line_bias | exp(−(wz_f/0.1)² − (vy_f/0.2)²)·[straight]·ramp(2.5,3.5). S1R/KA variant: σ_wz 0.05, τ 1 s, ramp(0.3,0.6), × clamp(v_x/(0.85·cmd)) | SK/KM/UL +1.5; S1R/KA +2.5; PP/GE +4.0 | drift | KM version can be earned by going slower (fixed in S1R by the speed gate) | no | SK, KM, S1R, KA, UL, PP, GE |
| straight_yaw_rate | exp(−(LPF₁ₛ(wz − target)/0.05)²)·straight·ramp·min(v_x/(0.5·cmd), 1) | G +2.5 | drift | — | no | G |
| track_ang_vel_z | exp(−(cmd_wz − wz)²/σ²). σ = clip(0.4\|cmd\|, 0.1, 0.25) in P1; 0.3–0.8 in SK/KM/UL/GE; clip(…, 0.1, **0.4**) LIVE; B0 variant ×(1 + 0.5·clip(cmd_x − 2, 0, 1)); MJ fixed σ 0.5; G/HH yaw_gate | P1 +1.0; SK/KM/UL/G/GE +1.5; MJ +1.5; LIVE +3.0 | yaw | σ ≤ 0.25 gives no gradient (B1 "ignored yaw"); **LIVE F1: σ_max 0.4 binds for \|cmd\| ≥ 1, so at 2 rad/s and ratio 0.45 it pays 0.001**; `_xt_speed_stdk_yaw` is never set (F8) | no | all |
| track_ang_vel_z_exp | exp(−(cmd_wz − wz)²/0.25) | CT +3.0 | yaw | fixed σ 0.5; high-μ turn flip | no | CT |
| track_ang_vel_z_lin | clamp(1 − \|e_wz\|/1.0, 0, 1); LIVE width **0.4**; G/HH yaw_gate | 2F +1.0; SK/KM/KA/G/UL/GE +3.0; LIVE +3.0 | yaw gradient | **LIVE F1: zero gradient for errors > 0.4 rad/s; mostly an alive bonus on straights** | no | 2F, SK, KM, KA, G, UL, PP, GE, LIVE |
| track_avg_lin_vel_xy | exp(−‖cmd − EMA₁ₛ(v_xy)‖²/σ²); P1 EMA resets on every cmd change; `cfr` segmented version resets per segment | +0.5 everywhere | averaged speed | P1 EMA never averages under ramps (fixed by the segmented version) | no (D: maybe, tolerates in-stride speed loss; E: maybe) | P1-derived, G, UL, PP, GE |
| track_lin_vel_world | exp(−‖v_w − R(ψ_ref)cmd‖²/σ²), σ = clip(0.25\|cmd\|, 0.3, 1.875) | HH/G +2.5 | world-frame tracking | — | no | HH, G |
| track_lin_vel_world_lin | clamp(1 − ‖e‖/max(\|cmd\|, 1), 0, 1) | HH/G +1.0 | — | — | no | HH, G |
| track_lin_vel_x | exp(−(cmd_x − v_x)²/σ²), σ = clip(k\|cmd_x\|, 0.1, std_max). k = 0.4 (P1/2F/rolling), **0.25** (SK/KM/UL/GE/LIVE); std_max 0.25 (P1), 0.4 (baseline), 1.4 (grid), 2.4 (2F, rolling), 1.875 (SK), 2.5 (UL/LIVE). Rolling: × (1 + cmd_x/7). SK: × (1 + ramp(5.0,6.5)). LIVE: CG-gated | P1 +1.0; UL C1 1.5; LIVE +2.0 | forward tracking | dead above about 1 m/s at std_max 0.25; flat in speed under the 75 % leash (KM) | no (E: maybe, cmd cap 10 m/s > 3.44; SK boost maybe) | all except G/HH (replaced by world) |
| track_lin_vel_x_exp | exp(−(cmd − v_x)²/0.25) × max(1, 1 + 0.5(\|cmd\| − 3.44)) | CT +2.0 | forward tracking (×2.03 at 5.5) | fixed σ 0.5: about 0 beyond 1 m/s error | maybe (cmd 5.5 > 3.44, gait-agnostic) | CT |
| track_lin_vel_x_filtered | exp(−((cmd − v_f)/max(0.4\|cmd\|, 0.2))²), v_f = 0.9·v_f + 0.1·v | +0.5 | tolerate stroke ripple | — | **parts disagree**: A/B/C no; D maybe; E yes ("built so stroke/flight oscillation is not punished") | SK, KM, G, UL, PP, GE |
| track_lin_vel_x_lin | P1: clamp(1 − \|e_x\|/scale, 0, 1), scale 5 / 3.5 / 6.5; cfr: clamp(1 − \|e_x\|/max(1, \|cmd_x\| + 1), 0, 1) | +0.3 everywhere | linear pull | scale 5 ≫ cap 1 in the baseline (flat) | no (E: maybe) | all P1-derived |
| track_lin_vel_x_progress | cmd > 1: min(max(v_x, 0), cmd)/cmd | CT +2.0 | anti-crawl | gait-agnostic up to 5.5 | maybe | CT |
| track_lin_vel_xy | exp(−‖cmd − v‖²/σ²), σ = clip(0.25‖cmd‖, 0.5, 1.5) | MJ +2.0 | R_cmdv | — | no | MJ |
| track_lin_vel_y | exp(−e_y²/σ²); σ clip(0.4\|cmd_y\|, 0.1, 0.25) P1; 0.3–0.5 SK/KA/UL; MJ fixed 0.3; **LIVE clip(…, 0.08, 0.15)** | P1 +1.0; SK/KA/UL/GE +1.5; MJ +0.5; LIVE +3.0 | lateral | P1 no gradient beyond 0.5 m/s error; **LIVE F5 (unverified): σ 0.08 at cmd_y = 0 may charge turn sideslip** | no | all except G/HH |
| track_lin_vel_y_exp | exp(−(cmd_y − v_y)²/0.25) | CT +2.0 | lateral | — | no | CT |
| track_lin_vel_y_lin | clamp(1 − \|e_y\|/2.5, 0, 1) | P1 +0.3; SK/KA/G/UL/GE +1.2 | lateral pull | 2.5 m/s scale makes drift cheap | no | P1-derived |
| world_heading_drift | huber01(heading; knee 0.02, max 0.5) | G −2.5 | drift | uses `hh_active` (may be 0 when heading_hold is off) | no | G |
| world_pos_drift | min(\|cross\|/2, 1) | G −1.5 | drift | — | no | G |
| world_vel_drift | huber01(cross velocity; 0.03, 0.25, 1.5) | G −2.0 | drift | — | no | G |
| yaw_rate_error | \|cmd_w − wz\| | MJ −1.0 (raised from −0.5) | L1 yaw | — | no | MJ |

### 3.2 Speed / progress

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| com_forward_progress | min(v_COM·d̂, 1.1\|cmd\|)/max(\|cmd\|, 0.5) | KA **+4.0** (largest positive); UL +1.0; PP/GE +2.0 | true COM speed | redundant with directional_progress (GE) | no (E: maybe) | KA, UL, PP, GE, G01 |
| directional_progress | high-water-mark ground along the commanded direction / dt, clamp ≤ max_rate. Variants: P1 uncapped to cmd (max 2.0; grid 3.5; baseline 3.0; rolling 6.5); B0 capped min(rate, ‖cmd‖ + 0.1); cfr segmented min(rate, ‖cmd‖); KA ≤ min(cap, 1.1\|cmd\|) | +1.0 everywhere | progress | **uncapped to cmd on grid, baseline/clean, and rolling model_2700 (trained before the cap existed) → overspeed (2.0 → 2.40, 2.5 → 3.25 m/s)** | maybe where uncapped; no where capped | all P1-derived |
| excess_speed | min(relu(v_x − 3.0), relu(cmd_x − 3.0)) | MJ +1.5 | speed past rolling | — | maybe | MJ |
| forward_progress | min(v·ĉ, \|cmd\|)/max(\|cmd\|, 1), \|cmd\| > 0.2 | MJ +1.0 | linear speed pull | — | no | MJ |
| low_speed_linear | clamp(1 − ‖e_xy‖/max(1, 0.3‖cmd‖), 0, 1), ‖cmd‖ ≤ 7.5 (SK) / 8 (KA) / 10 (UL/LIVE); KM: target blend above 4.5–5.5; LIVE CG-gated | SK/KM/G/UL/GE +4.0; KA +3.0; LIVE +4.0 (largest live term, 11.8 %) | accuracy at every speed | KM target blend not a function of the observation; **LIVE: 1.0 m/s floor makes standing still at cmd 0.3 earn 70 %; not yaw-gated** | maybe (gait-agnostic speed pay; B, E) | SK, KM, GW, S1R, HH, KA, G, UL, PP, GE, G01, LIVE |
| speed_beyond_rolling | [cmd > 3.4]·clamp((v_x − 3.2)/(cmd − 3.2), 0, 1); LIVE CG- and yaw-gated | SK 2.0 → **5.0** (run 17); KM 2.0; GW 5.0; KA 2.0; G 2.0; UL CG 4.0; PP/GE 2.0; LIVE +2.0 | dense pay above the wheel ceiling | gait-agnostic by design ("rolling, striding or skating all earn it"); LIVE raw 0.05 (rarely earns) | **maybe** (A, B, C, D); **yes** (E). Above 3.44 only legs can earn it, flight included | SK, KM, GW, S1R, HH, KA, G, UL, PP, GE, G01, LIVE |
| speed_linear | [cmd_x > 0.1]·clamp(min(v_x, cmd_x)/cmd_x, −1, 1) | SR (roll 0, stride +1.5) | go as fast as commanded | — | maybe | SR |
| stopping_speed | ‖v_xy‖·[\|cmd\| < 0.1] | S1R/KA/G −1.0 | stop | ablation +0.05 m/s (S1R) | no | S1R, KA, G |

### 3.3 Gait and contact timing

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| air_time_variance (CT name: feet_air_time_variance) | Var of air/contact times within diagonal pairs, clip 0.4–0.5, moving | G −0.8; CT −1.0 | sync diagonal pairs | all-four flight has zero variance (not penalised) | no (anti-gallop) | G, CT |
| diagonal_alternation | +1 if exactly one diagonal pair is down, −1 if all airborne, 0 otherwise | SR (0, +0.5) | trot | four-wheel rolling scores 0, so it pays lifting wheels | **YES** | SR |
| diagonal_gait | at each alternate diagonal-pair lift-off (≥ 0.2 s apart): 1 × leg_need × progress (linear in v or wz ratio) | LIVE +1.0 (0.62 → 0.18 with rolling friction) | diagonal stepping | — | maybe (E lists it as maybe; pays the allowed pattern) | LIVE |
| diagonal_pair_gait | 1 if (FL, RR down ∧ FR, RL up) or the reverse, × [cmd_x > 3.44] | CT +1.2 | Hound diagonal trot | reads contacts in sensor order without the reorder (unverified) | maybe (pays the required pattern only; cannot be earned in flight) | CT |
| diagonal_stroke | [exactly one diagonal pair airborne]·ramp(3.0,3.6); G adds alternation and ≤ 0.35 s | SK/KM/UL/G +0.2; PP/GE **+0.4** | pay the trot pair | excludes all-four flight correctly | **parts disagree**: A/D YES (pays air); B/C/E maybe (diagonal-only) | SK, KM, S1R, HH, G, UL, PP, GE, G01 |
| diagonal_sync | 0.5·([FL == RR] + [FR == RL]) | SR (0, +0.5) | trot | **bug: all four airborne scores 1.0, so it pays pronk/flight** | **YES** | SR |
| feet_air_time_step | Σ first_contact·min(t_air, 0.333) × [\|vx_cmd\| < 1 ∧ (\|vy\| ≥ 0.2 ∨ \|wz\| ≥ 0.3)] | CT +1.0 | trot steps for vy/yaw | no flight check | YES (low risk: low-speed gate) | CT |
| gait_lr_balance | duty and push imbalance L/R + 0.5·\|duty_diagA − duty_diagB\| (EMA 0.8 s) | G −2.0 | even legs | — | no | G |
| gait_pattern | neighbour pairs airborne (n < 4) + [3 up] + 5·[4 up] | LIVE −1.5 (−7.5/s in flight) | main anti-gallop | offset by lift-paying terms (F3); saturates at −1.5 in the friction ablation | no (anti-gallop) | LIVE |
| landing_window | Σ first_contact[air ≥ 0.04]·{front relu(x − 0.15); rear relu(0.05 − x)}/dt·ramp(4.5,5.5) | KM −2.0; S1R off (−1 on in run 21) | landings near hips | hip x hard-coded ±0.224; run 21 landings got worse | no | KM, S1R |
| leg_utility_swing | mean_i: airborne → clamp((0.25 − u)/0.25, −1, 1); grounded → −clamp(−u, 0, 1); u = 1 − ‖(Δx/0.2, Δy/0.1)‖; negatives × agil(0.8) | +0.5 everywhere | Bjelonic step when out of reach | **not speed-gated; airborne leg up to +1 vs grounded ≤ 0; no limit on legs up** | **YES** | SK, KM, S1R, HH, G, UL, PP, GE, G01 |
| low_speed_step | Σ min(t_air, 0.15)/0.15 at touchdown·[‖cmd‖ < 3]·stepping_needed | MJ +1.0 | step at curbs, stalls, lateral | stepping_needed includes any lateral cmd > 0.1 and any stall | maybe | MJ |
| lr_symmetry | Σ(q_L ± q_R)² for FL/FR and RL/RR on straight commands | MJ −1.0 | anti-drift | **doc: "at speed this makes the stroke a bound"**; contradicts a diagonal gait | **YES** (drives a bound) | MJ |
| neighbor_swing | Σ over adjacent pairs of air_a·air_b (0–4); G01 also has a gated version (tried, reverted) | −0.5 everywhere; SK × (1 − 0.8·ramp(4.5,5.5)) | forbid non-diagonal pairs | weak: full flight only −2/s vs +5 stroke; gated fade cut speed 6.22 → 5.97 and was reverted | no (anti-gallop) — except SK speed relax: **YES** | SK, KM, S1R, HH, G, UL, PP, GE, G01 |
| soft_landing | Σ first_contact·max_hist\|F\| (moving); clamp 500 N from 2F on | −2e-3; GE −0.006 | impact | unclamped in P1 (up to 2777 N); SK × (1 − 0.7·ramp(4.5,5.5)) | no (anti-flight); SK relax YES; G2/R1 gated off YES | all P1-derived |
| stance_balance | (\|d_FL − d_FR\| + \|d_RL − d_RR\|)·straight·ramp(4.5,5.5), d = 1 s duty EMA | KM −2.0; S1R off (−3 if on) | L/R duty | indifferent to absolute duty (zero duty both sides = 0) | maybe | KM, S1R |
| stance_contact_when_still | still·mean clamp((t_air − 0.15)/0.15) | G −0.5 | zero-cmd anti-lift | the only anti-lift left on G, zero cmd only | no | G |
| stride_air_time | Σ_i first_contact·clamp(t_air − 0.10, 0, 0.30)/dt·ramp(cmd). Ramps: (3.0,3.6) SK/UL/PP/GE; (1.0,1.5) KA; (2.2,3.0) G; G01 cap 0.40 s over 4.5–5.0; MJ Σ min(t_air, 0.08)/0.08 for cmd > 3.2; LIVE clamp(t_air − 0.1, 0, 0.3) × leg_need | SK 0.5 → 0.25 (run 14 submission); KA/MJ +0.5; G +0.25; UL 0.25; **PP 0.4 → 1.0 at 11,000 (34,900, ranked 5.41 m/s)**; GE/G01 +1.0; LIVE +1.0 | stride incentive | **no flight check: all four touchdowns after a flight pay; /dt makes one touchdown pay up to 15**; the run-15 fade was reverted | **YES** (every part) | SK, KM, S1R, HH, KA, MJ, G, UL, PP, GE, G01, LIVE |
| swing_clearance | per airborne wheel clamp(clearance/0.06, 0, 1) × max(leg_need, step ≥ 7 cm under it while moving) | LIVE +2.0 | kerb stepping | **pays any airborne wheel at speed or in turns, unlimited count: 4 up = +8/s, offsetting gait_pattern's −7.5** | **YES** | LIVE |
| swing_time_band | Σ first_contact·[0.06 ≤ t_air ≤ 0.14] | SR (0, +0.3) | 4–5 Hz strides | — | **YES** | SR |
| touchdown_impact | (min(relu(v_down − 0.3), 3))² at first contact | GE −0.5 | compliant landing | — | no | GE |
| touchdown_slip | Σ first_contact[air ≥ 0.05]·min(\|v_axle,x − ωr\|, 3)/dt·ramp(2,3); G turns it off above cmd 2–3 | −0.02 | land with the wheel spun up | per-landing cost favours fewer, longer strides (B); off at speed on G | no / maybe (B, C) | SK, KM, S1R, HH, G, UL, PP, GE, G01 |
| touchdown_speed_match | Σ first·\|ωr − u_x\| | SR (0, −0.2) | wheel spin at landing | — | no | SR |
| wheel_air_dwell | mean_i clamp((t_air − 0.01)/0.04, 0, 1) × (1 − 0.5·clamp(\|vy\|/0.7 + \|wz\|/2)) in P1. Variants: × gate(2.5,3.4,0.9) (2F/SK/KM/UL/PP/GE); × agil(0.8); × 0.15 when stalled (UL ×0.15 twice = 0.0225); KA gate(**0.5,1.5**,0.9); SR blended to 0 in stride; G **removed**; GW removed; LIVE × (1 − leg_need) | −1.0 everywhere | keep 4 wheels down (the only air-time penalty) | **relaxed to 10 % at ≥ 3.4 m/s on all skate/CG lineages; KA from 1.5 m/s; LIVE off exactly where flight appears** | P1 maybe (lateral/yaw relax); **YES** on every relaxed/removed variant | all |
| wheel_air_low_speed | #airborne·[‖cmd‖ < 3.0]·(1 − stepping_needed) | MJ −0.5 | no lifts when rolling suffices | **off above 3 m/s** | **YES** | MJ |
| wheel_contact_cycles | Σ first_contact/dt; variants × gate(2.5,3.4,0.9) × agil(0.8); KA gate(0.5,1.5) | −0.005 everywhere | anti micro-hop | tiny per-event cost; each touchdown is charged, so fewer, longer flights are cheaper | P1 no; relaxed variants YES (A, C, E) / maybe (B, D) | P1-derived (removed on G, GW) |

### 3.4 Leg stroke / propulsion

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| coordinated_stroke | mean over 4 legs of clamp(−v_rel,x, 0, 3.5)/3.5·exp(−(v_rel,z/0.8)²)·grounded·ramp(cmd; 3.4,4.0)·ramp(v_x; 3.2,3.8). G: gates (1.8,2.8)/(1.5,2.3) and lr_balance; G01 `_thigh` variant × (0.6 + 0.8·thigh_share), rear ×1.3; LIVE CG- and yaw-gated | SK +5.0 (7.0 runs 15–16); KM/UL/PP/GE/G01 +5.0; KA +3.0; G +5.0; LIVE +5.0 (raw 0.004, nearly dead) | thrust past rolling | grounded-only since run 14, but pays stroke speed; fast sweep forces fast airborne recovery; "the stroke that became the bound" (GE) | **parts disagree**: A/C/E YES; B/D maybe; REWARD_AUDIT: the only flight-proof speed term (live form). G01 thigh variant: YES (bound-shaped) | SK, KM, S1R, HH, KA, G, UL, PP, GE, G01, LIVE |
| front_thigh_economy | relu(front share of thigh power − 0.45)/0.15 × ramp(cmd; 3.6,4.4) | G01 −1.0 | "hind legs push, forelegs vault" | designed around a bound | **YES** | G01 |
| leg_cot | cost_of_transport on legs only (regime_mix) | rolling B1 −1.0 | keep legs passive | — | no (anti-stroke) | rolling |
| leg_speed_contribution | clip(v_x − mean_stance(ωr), 0, 3)/3; 0 if no wheel is down | SR (0, +1.0) | speed added by legs | also earned by braking or skidding stance wheels | **YES** | SR |
| leg_sweep (J1, plan only) | Σ w_i·clamp(−v_rel,x, 0, 5)/5·gates | speed plan +3 | — | not implemented | YES | speed (plan) |
| long_slip | Σ grounded·\|v_hub,fwd − ωr\| | rolling B1 −0.02 effective; G2 −0.1 | grip | airborne wheels free | maybe | rolling |
| rear_thigh_drive | mean rear legs grounded·clamp(τq̇/300, 0, 1)·ramp(cmd; 3.6,4.4) | G01 **+5.0** | rear-thigh propulsive work | "+0.91 corr. with speed"; shapes the rear-drive bound | **YES** | G01 |
| stance_leg_push | mean_i grounded·clamp(−v_rel,x, 0, v_max)/v_max·clamp((\|ω\| − 34)/6, 0, 1)·[cmd_x > 1]; v_max 2 (G01: 4) | SK/KM/UL +0.3; PP/GE +0.6; G01 +0.6 (v_max 4) | stroke at the wheel limit | — | maybe (B, D); yes/maybe (A); YES (E) | SK, KM, S1R, HH, UL, PP, GE, G01 |
| stance_slip | clamp(Σ c_i·‖p_contact,xy‖², max 4) | SR (−0.1, −1.0) | honest stroke | contact-only, so contact is costly | maybe/YES | SR |
| stance_sweep | SR: Σ c_i·clamp(−u_rel,x, 0, 3.5)/(3.5·n_stance). MJ: 0.5·Σ[−v_rel,x·c_i + 1.0·v_rel,x·(1 − c_i)], gates cmd_x > 3.2 & v_x > 2 | SR (0, +0.5); MJ +1.5 | backward sweep / skating stroke | MJ swing_weight 1 pays airborne forward swing | **YES** | SR, MJ |
| stroke (G2) | g·Σ grounded·clip(−v_leg,x, −3, 3)·[ω ≥ 34] | rolling G2 +0.1 (untrained) | leg stroke | — | **YES** | rolling (G2) |
| stroke_headroom | mean over grounded wheels exp(−((v_b − ωr) − (cmd − 3.0))²/0.25)·[cmd > 3.44] | CT +0.7 | driven-wheel stroke | denominator ≥ 1: one grounded wheel earns full value, so lifting the other three costs nothing | **YES** | CT |
| thigh_stroke | thigh-only hub sweep | disabled (SK/KM) | — | — | YES if re-enabled | SK, KM |
| wheel_nominal_velocity | exp(−(mean_grounded\|a_w·s − ω_nom\|/5)²)·fade(cmd 3.0→3.8)·(1 − \|vy\|/0.4) | G +0.8 | wheels match vehicle kinematics | returns 0 with no grounded wheel | no | G |

### 3.5 Posture / height / CG

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| bank_error | min(((roll − θ*)/0.05)², 4) for 0.1 ≤ \|wz_cmd\| ≤ 2 | LIVE −0.2 | bank accuracy | on in spot turns (θ* = 0, charges wobble); saturates at 0.1 rad | no | LIVE |
| bank_into_turn | exp(−((roll − θ*)/0.12)²)·clamp(\|vx_cmd·wz_cmd\|, 0, 1), θ* from the commanded turn | LIVE +1.5 | lean into turns | pays leaning without turning (F6) | no | LIVE |
| base_height | (z − (0.44049 + h_cmd))²·tilt factor; max_error 0.3 from 2F; UL/PP/GE × (1 − 0.7·ramp(1,3)); SK × (1 − 0.6·ramp(4.5,5.5)); SR blended (−10 → −2) | P1 −5; 2F/SK/KM/G/UL/GE −15; MJ −5 | stance height | **world z, wrong on slopes/drops/stairs**; unclamped in P1 | no (relaxed variants maybe) | all except GW, CT, LIVE |
| base_height_deadband | relu(\|h − 0.4405\| − 0.05)², h above mean terrain-scan hit | CT −100 | ±5 cm stance | ground = mean ray hits, jumps on box edges | no | CT |
| base_height_standing | min(((0.44 − h)/0.03)², 4), below only, standing | GE −0.5 | standing height | — | no | GE |
| cg_band_inside | σ((h − h_lo)/0.01)·σ((h_safe(v) − h)/0.01)·moving | +0.5 | CG in band | h uses contacts in touch | no | UL, PP, GE, G01 |
| cg_band_violation | clamp((h_lo − h)/0.05, 0, 2)²·low_scale + clamp((h − h_safe)/…)² ; low_scale 4 → 1 above 3.6–4.4 (PP); G01 ×1 when < 2 wheels down | UL −0.5; PP/GE/G01 −1.0 | CG height | crouch cost cut 4× at speed; G01 weaker in flight | maybe | UL, PP, GE, G01 |
| cg_circle / cg_rate / cg_outside | ((\|COM_xy − wheel centroid\| − 0.07)₊/0.07)²; \|Δoffset\|/dt; relu(−margin to wheel rectangle)/0.05 | CT −1 / −1 / −10 | CG near centre | axle sites, not contacts | no | CT |
| cg_height_limits | floor/ceiling around stance CG h0 (−5/+4 cm) + h0/2 absolute + upper band | LIVE −10 | CG height guard | — | no | LIVE |
| cg_over_contacts | ≥ 3 down: polygon margin −0.04; 2 down: line distance > 0.30 (×0.5); **flight: no rule** | G01 −2.0 | CG over support | explicitly free in flight (to fit "34,900's gallop") | maybe | G01 |
| cg_vertical | clamp(dh/dt, ±1)² + min(((h − EMA₁ₛ(h))/0.02)², 9), **×0.5 while any wheel is airborne and leg_need > 0** | LIVE −4.0 (largest penalty, 9.3 %) | CG bob | **F3: any lifted wheel halves the whole penalty; F4: ground reference steps on kerb landings (unverified magnitude)** | **YES** | LIVE |
| cg_zone_penalty | CG 5–8 cm linear, > 8 cm quadratic, outside the contact quad +10(1 + (e/2 cm)²), cap 60 | LIVE −3.0 | CG guard | — | no | LIVE |
| cg_zone_reward | 1 if CG projection ≤ 5 cm from trunk centre | LIVE +2.0 | CG centring | 94 % occupancy, effectively an alive bonus | no | LIVE |
| flat_orientation (incl. flat_orientation_l2, orientation) | (g_x − sin p_cmd)² + (g_y + sin r_cmd·cos p_cmd)²; UL/PP/GE/LIVE lean target from measured vx·wz (k 0.6 → 0.9, max 0.30; LIVE k 0.9, max 0.20); MJ/CT g_x² + g_y² | P1/SK/UL/GE/LIVE −2.5; MJ/CT −2.0 | attitude | `sensor_names=()` → gravity-referenced, not terrain-relative (KA docs claim otherwise); LIVE lean target disagrees with the bank terms (F6) | no (SR blended: maybe) | all |
| gravity_alignment / stand_pose | exp(−tilt²/0.5²); exp(−‖q − q0‖²/0.6²)·[tilt < 0.5] | MJ +1.5 / +1.5 (recovery skill) | recovery | — | no | MJ |
| height_band | relu(\|z − z0 − 0.44\| − 0.08) | rolling G2 −5.0 | height | ±8 cm bob free | maybe | rolling (G2) |
| hip_excess | Σ min(((\|q_hip\| − 0.419)/0.1)², 4) | PP/GE −2.0 | hip limit | — | no | PP, GE, G01 |
| hip_limit | per hip beyond 24°: 5(1 + (x/2°)²), cap 50 | LIVE −1.0 | hard hip rule | does not bind (p99 19.8°) | no | LIVE |
| hip_posture | per hip 0 → 3 linear from 10° to 24°, × (1 − hip_need) | LIVE −1.0 | hip posture | off for \|wz_cmd\| ≥ 0.1 | no | LIVE |
| hip_range | Σ relu(\|q_hip − q0\| − 0.45) | G −5.0 | self-collision | — | no | G |
| joint_deviation_hip | Σ\|q_hip − q0\|; variants × gate(2.5,3.4,0.5)·agil(0.8) | P1 −0.10; 2F/SK/KM/UL/GE −0.4; G −0.2; KA/MJ/CT −0.1 | hip posture | weak in CT (hips reach 0.84 rad) | no (B: maybe, relaxed 50 %) | all except LIVE |
| joint_mirror | mean over diagonal pairs (FR↔RL, FL↔RR) of Σ(q_a − q_b)², upright | CT −0.05 | diagonal symmetry (trot prior) | — | no (anti-gallop) | CT |
| joint_pos_penalty | ‖q_leg − q0‖ (×3 standing; ×15 S1R/GE; ×5 CT)·upright; variants × gate(2.5,3.4,0.8)·agil(0.7); SK × (1 − 0.7·ramp(4.5,5.5)); G ×0.25 moving; UL/GE hips only; CT × (1 → 0.2 over 3.0–3.44) | −0.5 (CT −1.0) | leg posture | relaxed 80 % at speed in most lineages | maybe (relaxed variants); no (P1) | all except GW, LIVE |
| knee_clearance | Σ(clamp(r − c, 0, r)/r)², r 0.08 (UL) / 0.12 (PP, GE) | UL −5.0 (origin −3.0); PP/GE −3.0 | knees off ground | — | no | UL, PP, GE, G01 |
| knee_height | Σ knees clamp((floor − h_knee)/0.02, 0, 2)², floors 0.21/0.25 → 0.19/0.23 at speed, −4 cm in turns | LIVE −8.0 | knees up | — | no | LIVE |
| front_thigh_above_parallel | front knee above hip-pitch joint, quadratic | LIVE −2.0 | guard | never fires | no | LIVE |
| load_lr_balance | relu(\|L − R\|/(L + R + 1) − 0.02) | G −1.5 | side load | — | no | G |
| load_transfer | clamp((\|LTR\| − 0.6)/0.4, 0, 1)·[n_contact ≥ 3 ∨ \|wz\| > 0.3] | UL −0.5 (halved); PP/GE −1.0 | side unload | **gated off with < 3 wheels down (diagonal or full flight)** | **YES** (D); maybe (E) | UL, PP, GE, G01 |
| rolling_stance | Σ(q − q0)²·[‖cmd‖ < 3]·(1 − stepping_needed) | MJ −0.5 | rolling posture | off above 3 m/s | maybe | MJ |
| stance_hold | standing or first 0.4 s: Σ min(((q − q0)/0.08)², 4); hips × (1 − hip_need) | LIVE −0.5 | standing stance | — | no | LIVE |
| stance_width | per pair clamp((w_lo − w)/s, 0, 1) + clamp((w − 0.55)/s, 0, 1); w_lo 0.30 (SK, KA relu form, G) / 0.22 (UL/GE); LIVE band [0.34, 0.46], relaxed 70 % in turns | −1.0; KA −4.0 | anti-rollover / no leg crossing | — | no | SK, KM, KA, G, UL, PP, GE, LIVE |
| stand_still | Σ\|q − q0\| when cmd and v are small and upright | −0.5; CT −2.0 | idle pose | — | no | all P1-derived, CT |
| thigh_calf_hold | Σ min(((q − q0)/0.08)², 4) thigh/calf, standing, × gallop ramp | GE −0.5 | standing stance | — | no | GE |
| tilt_beyond | relu(tilt − 25°) | rolling G2 −2.5 | tilt | ±25° free | maybe | rolling (G2) |
| upward | (1 − g_z)², = 4 when upright | CT +1.0 | uprightness | effectively a +4/s alive bonus | no | CT |
| wheel_fore_aft_range | Σ min((out-of-band/0.05)², 4); front [−0.06, 0.15], rear [−0.20, 0.04]; LIVE relaxed 70 % in turns | GE −0.6 (−1.0 cut speed 6.03 → 4.3); LIVE −1.0 | wheel placement | placement did not move at −0.25 (GE) | no | GE, LIVE |
| wheelbase_min | ((0.43 − d)/0.05)² per side | GE −0.6 | wheelbase | code default width 0.03 vs cfg 0.05 | no | GE |
| zero_command_stance | Σ(q_leg − q0)² at zero cmd | MJ −1.0 | README stance | earlier wheel-angle bug fixed | no | MJ |

### 3.6 Stability / smoothness

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| action_rate (incl. action_rate_l2) | Σ(a_t − a_{t−1})² over legs; SK/KM/G/UL/GE/LIVE × (1 − 0.6·ramp(4.0,5.5)); CT over all 16 | P1 −0.08; SK/KM/UL −0.06; MJ −0.01; CT −0.01; **LIVE −0.3** (raised for spot-turn jitter) | smoothness | relaxed 60 % at speed (cheap fast strokes); LIVE not relaxed in turns | maybe (relaxed variants) | all |
| ang_vel_xy | Σω_xy²; SK/KM/UL/GE/LIVE × (1 + 2·ramp(2,5)); MJ × 0.25 for cmd_x > 3.2 | −0.05 | wobble | unclamped (worst −3.0) | no; **MJ relax_at_speed: YES** | all |
| base_acceleration | \|EMA dv_b/dt\|² + 0.02\|dω_xy/dt\|², clamped | LIVE −0.02 | smoothness | base-frame dv/dt, omits ω×v (F9) | no | LIVE |
| joint_acc_legs (CT: joint_acc_l2, joint_acc_wheel_l2) | Σ clamp(q̈, ±500)² legs; CT wheels separate | LIVE −2.5e-7; CT −2.5e-7 / −2.5e-9 | smoothness | — | no | CT, LIVE |
| lin_vel_z | v_z² (P1, CT unclamped); min(v_z², 1) from 2F; PP/GE × (1 − 0.6·ramp(4.0,5.5)); MJ × 0.25 for cmd_x > 3.2 | −2.0 everywhere | anti-bounce | clamp at 1 m/s weakens it for big bounces; **PP/GE/G01 relaxed "because a longer flight stride moves the body up and down"** | no (P1, UL, CT); **YES** (PP/GE/G01 relaxed, MJ relaxed, G2 faded to 0) | all except GW, LIVE |
| no_command_motion | [‖cmd‖ < 0.1](‖v_xy‖² + wz² + Σω_wheel²); clamps 3/2/45 from 2F | −5e-3; LIVE −0.05 | zero-command creep | unclamped wheel term in P1 (−70 to −139/step) | no | all |
| nose_down_rate | relu(ω_y) | CT −0.4 | anti-nosedive | one-sided | no | CT |
| ride_attitude_rate | 0.6 s after an edge strike: Σ relu(\|ω_roll,pitch\| − 0.8)² | CT −2.462; LIVE −2.5 | suspension ride | moved the disturbance into heave (6.7 cm, CT) | no | CT, LIVE |
| smoothness (incl. smoothness_legs) | Σ(a_t − 2a_{t−1} + a_{t−2})² legs; same 60 % relax | P1 −0.04; SK/UL −0.03; MJ −0.005; CT −0.01 | jerk | — | maybe (relaxed variants) | all except LIVE |
| tip_margin_lateral | clamp((r_lat − 0.5)/0.5, 0, 2)², r_lat = \|v_x·wz\|h/(g·d_out) | UL −2.25 (origin −1.5); PP/GE −3.0; LIVE −3.0 | rollover in turns | support from geometry, not contacts | no | UL, PP, GE, G01, LIVE |
| tip_margin_longitudinal | same with a_x | −1.5 | pitch tipping | a_x finite difference; bouncy strides inflate it (anti-gallop side effect) | no | UL, PP, GE, G01, LIVE |
| wheel_action_rate | Σ(Δa_wheel)² (LIVE clamp 3) | P1 −0.01; SK/UL/GE −0.0075; MJ −0.001; LIVE −0.01 | wheel smoothness | — | no | all except CT |
| wheel_action_saturation | Σ min(relu(\|a\| − limit/scale), 6)² | G −0.02 | — | — | no | G |
| wheel_action_smoothness | Σ wheel jerk² | P1 −0.005; SK/UL/GE −0.00375 | — | — | no | P1-derived |

### 3.7 Energy / CoT

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| actuator_saturation | Σ legs clamp((τ/τ_avail(q̇) − 0.8)/0.2, 0, 1) | LIVE −0.3 | guard | — | no | LIVE |
| cost_of_transport (rolling name: cot) | Σ_all\|τq̇\|/(m·g·max(v, 0.5)), clip 3. Variants: rolling ÷ commanded speed; 2F/SK ÷ actual speed; SK/KA/G/UL × (1 − 0.7·ramp(3.5,4.5)); GE phase dip ×0.3 at cap 3.0–3.4 and in the skate lane; LIVE adds 0.02τ², true mass, no dip | rolling −0.15; 2F/SK/KM/KA/G/UL/GE/LIVE −0.4; SR blended (−0.4, −0.1) | judged CoT | includes wheel power (rolling losses taxed; an airborne wheel is near-free); eased 70 % at speed; LIVE F7 charges spot turns at the 0.5 m/s floor | maybe (A–D); **YES** (GE, cheaper legs/flight). **REWARD_AUDIT: do not raise it during the friction ramp (favours flight)** | rolling, 2F, SR, SK, KM, S1R, HH, KA, G, UL, PP, GE, G01, LIVE |
| joint_power (CT) / power (MJ) | Σ\|q̇τ\| (CT legs; MJ all joints) | CT −2e-5; MJ −1e-4 | power | CT about 0.1 % of the forward reward (ineffective); MJ includes wheels against rolling-friction DR 0.002–0.02 | no (CT); maybe (MJ) | CT, MJ |
| joint_torques | Σ_leg τ² | −2e-5 (CT −2.5e-5) | effort | — | no | all P1-derived, MJ, CT |
| soft_torque_limit | Σ relu(\|τ\| − 0.75·τ_avail(q̇))/τ_sat | CT −5.0 | derated motors | — | no | CT |
| thigh_torque_reserve | Σ_thigh ((u − 0.9)₊/0.1)² | HH −1.0 | torque margin | DOF-order assumption unverified | no | HH |
| torque_margin | Σ clip((\|τ\|/τ_avail − 0.9)/0.1, 0, 1) | rolling G2 −0.2 | margin | — | no | rolling (G2) |

### 3.8 Safety / limits / collision

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| alive | 1 | +0.5 | survival | — | no | rolling, SK, KM, G, UL, PP, GE |
| body_contact / leg_ground / undesired_contacts / self_contact | count of non-wheel geoms on terrain (> 1 N) | G −2.0; rolling G2 −0.5; CT −1.0; KA −1.0 | contact guard | — | no | G, rolling G2, CT, KA |
| fall (MJ: termination) | is_terminated (time-outs excluded) | −250 (= −5 per fall); MJ −20 | falls | — | no | 2F onward, MJ, LIVE |
| ground_reaction_force_moving | [moving]·Σ clamp(\|F\| − 100, 0, 150)²; × gate(2.5,3.4,0.5); G ref 170 N | −2e-5 (SR blended −1e-5) | overload | not payload-invariant; airborne wheel = 0 cost | no/low (P1); maybe (relaxed variants) | all P1-derived |
| ground_reaction_force_stalled | [cmd < 0.05]·Σ min(\|F_i − mean\|, 120)² | G −1e-5 | load share standing | — | no | G |
| hip_thigh_overspeed / calf_overspeed | Σ relu(\|q̇\|/v_noload − 0.9) (19.03 / 9.516) | −2.0 each | motor limits | limits stroke cadence | no | SK, KM, KA, G, UL, PP, GE |
| joint_pos_limits (G2: joint_limits) | Σ relu beyond soft limit | CT −5.0; G2 −2.0 | limits | — | no | CT, rolling G2 |
| joint_stop_proximity | Σ relu(0.1 − distance to the hard stop) | −5.0 | joint stops | — | no | SK, KM, GW, KA, G, UL, PP, GE, LIVE |
| knee_trunk_clearance | barrier on upper-calf/trunk gap (margin 0.04) | G01 −18 | calf vs trunk | — | no | G01 |
| self_clearance | Σ(relu(0.02 − gap)/0.02)² | CT −1.0 | 2 cm gap | conservative analytic gaps | no | CT |
| self_collision | count of leg bodies touching the base subtree (KA: Σ relu(0.20 − d_seg); LIVE capsule barrier 5 cm + 1 per overlap) | 2F/SK/UL −1.0; G −10; KA −4.0; MJ −2.0; G01 −5 + termination; LIVE −2.0 | judged gate | — | no | 2F onward, MJ, KA, LIVE |
| self_collision_barrier | Σ clamp((d_min − d)/0.03, 0, 2)², d 0.19 / 0.10 | −2.0 | leg-leg barrier | — | no | UL, PP, GE |
| self_collision_skin | Σ min(((gap0 − gap)/0.04)², 3) | G01 −6.0 | clearance | — | no | G01 |
| trunk_clearance | 0 above 10 cm, ×4 steep below 4 cm | G01 −5.0 | trunk off ground | — | no | G01 |
| virtual_self_collision | pairs with gap < 1.5 cm | G01 −20 | near-contact | — | no | G01 |
| wheel_clearance | relu(0.25 − d_same-side) | KA −4.0 | anti self-collision | — | no | KA |
| wheel_impact | Σ relu(\|F\| − 1.5mg)/mg | rolling G2 −0.5 | impact | — | no | rolling (G2) |
| contact_forces | Σ_w relu(\|F\| − 150 N) | CT −1.5e-4 | anti-stomp | — | no | CT |
| friction_use | Σ_contact clamp((\|F_t\|/(μF_n + 1) − 0.8)/0.2, 0, 1) | −0.5 | traction margin | grounded only (airborne free) | maybe | UL, PP, GE, G01 |
| wheel_min_distance | Σ pairs clamp((0.26 − d)/0.04, 0, 2)² | LIVE −2.0 | guard | — | no | LIVE |

### 3.9 Terrain / obstacle

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| kerb_lift | after an edge strike (normal > 45°, > 30 N): best axle rise/0.12 m, ≤ 1 per wheel per strike, rear ×0.5, cmd_x ≥ 0.3 | LIVE +2.0 | kerb stepping | bounded, no farming | maybe (E) | LIVE |
| obstacle_flow | clamp(v_par/\|cmd\|, 0, 1)² while any wheel patch relief > 4 cm (held 0.6 s) | UL +1.0 (C0) | keep speed over obstacles | — | no | UL |
| step_over_stalled | Σ clamp((h_axle − 0.10)/0.12, 0, 1)·stall_active | UL +0.5 (C0) | lift over obstacles when stuck | pays lift (low speed) | maybe | UL |
| stumble_reflex | Σ legs in a 0.3 s window min(axle lift/0.12, 1) after horizontal-force detection | CT +2.0 | lift reflex | **never fires** (0.001/s) | maybe (dead) | CT |

### 3.10 Other (events, planned-only terms, multipliers)

| Term | Mathematical form | Weights seen | Purpose | Faults/bugs | Gallop risk | Branches |
|---|---|---|---|---|---|---|
| ground_rolling_drag (event, not a reward) | F = −c_rr·‖F_contact‖·v̂_wheel per **grounded** wheel, c_rr 0.02–0.06, 60 % of episodes | S1R | grass/soft-ground drag | N uses the full contact-force norm; direction is hub velocity; zero when airborne | **YES** (contact costly, flight free; −0.26 m/s) | S1R |
| wheel_roll_friction (event + curriculum, today) | eval-model rolling 0.01 / torsion 0.02 ramped in | LIVE (off by default) | match dhav1w.xml | adding 0.01 at once: flight 0.05 → 0.19 | the trigger, not a reward | LIVE (uncommitted) |
| SPEED_PLAN J2 / J6 / C1 / C3 (plan only) | grounded overspin tax; swing tuck ≥ 3 cm; pair XOR sync; landing_impact replacing the flight cap | — | — | not implemented | J2 maybe; J6 yes; C1 maybe; C3 yes | speed (plan) |
| P3O costs (MJ) | DC-motor, body collision, self, tilt > 40°, joint limits (constraints) | metrics | safety | — | no | MJ |
| regime_mix / blended / speed_gated (multipliers) | B0 `gait_scale`, SR `(1 − g)w_roll + g·w_stride`, R1 `speed_gated` (→ 0 over cmd 3.0–3.6) | — | regime switching | SR gate uses \|cmd_x\| (reverse commands get stride weights) | **YES** (removes anti-air at high commands) | rolling, SR |

## 4. Gallop-risk shortlist (YES terms) and actions for the current run

"Live?" = present in oneshot_v2 (REWARD_AUDIT).

| Term | Mechanism | Live? | Recommended action |
|---|---|---|---|
| swing_clearance | pays +2/s per airborne wheel via leg_need, any count (+8/s with 4 up) | yes (+2.0) | **Gate**: pay only edge-triggered (kerb), or × [n_air ≤ 2] (REWARD_AUDIT #2) |
| cg_vertical step-ease | any airborne wheel halves the largest penalty | yes (−4.0) | **Gate**: ease only when exactly one diagonal pair is airborne |
| stride_air_time | pays air time per touchdown, no flight check | yes (+1.0 × leg_need) | **Gate** to ≥ 2 wheels grounded before touchdown (n_air ≤ 2); do not raise |
| wheel_air_dwell (relaxed variants) | the only air-time penalty is × (1 − leg_need) = 0 at speed and in turns | yes (−1.0) | **Keep it on at speed** for flight: apply the (1 − leg_need) relax only when ≤ 2 wheels are up (fresh decision; not in REWARD_AUDIT's list) |
| speed_beyond_rolling | gait-agnostic pay above 3.44 (YES in E, maybe elsewhere) | yes (+2.0) | **Gate** × [n_air ≤ 2]; with friction: v_roll 3.0 (REWARD_AUDIT #4) |
| leg_utility_swing | airborne legs earn up to +1, ungated | no | **keep off** |
| diagonal_stroke | pays a diagonal pair airborne (parts disagree) | no | keep off (diagonal_gait covers it) |
| diagonal_sync | bug: all-air = 1 | no | keep off |
| diagonal_alternation / swing_time_band / leg_speed_contribution / stance_sweep / stroke | pay lifts or stroke speed | no | keep off |
| stance_slip / ground_rolling_drag | contact-only cost makes flight free | no (the friction curriculum is the analogous physics) | keep off; pair rolling friction with the gates above |
| neighbor_swing speed relax (SK) | anti-flight weakened at speed | no (gait_pattern instead) | keep gait_pattern unrelaxed |
| soft_landing speed relax (SK), G2/R1 gating | landing penalty weakened at speed | no | keep off |
| lin_vel_z speed relax (PP/GE/G01, MJ) | bounce penalty eased 60–75 % | no (cg_vertical instead) | keep off |
| load_transfer (< 3 wheels down gate) | penalty off in flight | no | keep off, or gate the other way |
| wheel_air_low_speed (MJ) | anti-lift off above 3 m/s | no | keep off |
| lr_symmetry (MJ) | forces lateral-pair sync = bound | no | **remove / keep off** |
| coordinated_stroke (G01 thigh variant), rear_thigh_drive, front_thigh_economy | shape the rear-drive bound | no (live uses the grounded stock form) | keep off; keep the live grounded form; adjust its body ramp to (3.0, 3.6) under friction |
| stance_leg_push (E: YES) | stroke speed | no | keep off |
| stroke_headroom | one grounded wheel earns the full value | no | keep off |
| feet_air_time_step | air-time pay (low-speed gated) | no | keep off |
| cost_of_transport (GE dip) | cheaper legs/flight at speed | live has no dip | **cap**: keep −0.4 with no dip; do not raise during the friction ramp |
| wheel_contact_cycles (relaxed) | anti-step weakened at speed | no | keep off |

## 5. Curriculum catalogue

| Name | What it adjusts | Promotion / demotion rule + thresholds | Branches | Did it work (doc evidence) | Notes / faults |
|---|---|---|---|---|---|
| Band calibration (CG band) | h_lo / h_safe(v) / h_lim table | UL: re-read `$XTERRA_CG_BAND` every 500 steps; GE: rewritten by `cg_band_watch.py`, h_lo ≥ 0.28; LIVE: `cg_band_calibration` | UL, PP, GE, G01, LIVE | no outcome stated | — |
| Best-policy tracker (grid) | saves best (falls ≤ 0.10) and best_fast (≤ 0.20) by frontier speed | improvement ≥ 0.02 m/s over 512 episodes | grid | yes (2.91 m/s best_fast) | — |
| Cap ceiling from MuJoCo | cap_x clipped to MuJoCo goal top speed + margin (`XT_CAP_CEILING_FILE`, `cg_goal_probe.py`) | blocks growth only | G (MuJoCo +0.25), PP/GE (+0.5), LIVE (margin 1.0: cap 4.25 vs MuJoCo 3.17) | G: the cap ran 0.7–1.0 m/s above measured speed before it existed | REWARD_AUDIT #5: cut the margin to 0.5 while friction ramps |
| CgPPO phases / staged CG gate | predictor warm-up → critic warm-up → fine-tune; new CG terms off in phase 0; caps move only in phase ≥ 2 | phase 0 ends at ≥ 300 its with a 50-it gate streak or 1500 its; phase 1 = 150 its | UL, PP, GE, G01 | ran (UL to about 21,200) | — |
| Command lanes (Fold 2 generator) | ramps 1–4 m/s², leash 75 % (≤ v + 1), dash 20 %, at-cap 35 %, low 15 %, probe 5 %, standing 15 %, turn 10 %; yaw ≤ max(0.3, 3/\|v_x\|) | fixed shares, 7 s segments | 2F, SR, SK, KM, S1R, HH, G, UL, PP, GE, G01, LIVE (similar: MJ, KA, CT) | leash helps launches but flattens the speed reward (0.55 vs 3.35 per m/s); a 90 % leash was worse; removing dash lost the standing launch (GW) | — |
| Skate / full-stick lanes | skate lane 3.6–4.5 (SK, GE), 3.0–4.8 (G), 5–7 (UL stage B+), 4.5–6.5 (PP); full-stick 10–15 % (instant 10 m/s) | ungraded, from iteration 0 | SK, KM, G, KA, UL, PP, GE | skate lane "deliberately trains leg strokes beyond the wheel limit" (GE) | **gallop-promoting**: trains above 3.44 m/s regardless of gait |
| Spot-turn / agility / turn-in-place lanes | spot turn or sidestep beyond caps; G01 agility 6 %; CT turn-in-place 10 %; LIVE turn_frac 0.30, spot_turn_frac 0.33 | excluded from gates | G01, CT, LIVE (uncommitted) | G01 added it because cap_yaw was stuck at 0.5; CT's lane did not prevent the μ 1.6 flip | LIVE: yaw kernels give no gradient in big turns (F1) |
| Dist gate (rolling) + push/COM ramps | f ∈ [0,1] driving push 120 → 300 N, sway 0.3 → 1.0, COM ±2.5 → ±7.5 cm | fall-share EMA (flat column): advance if < 0.20, retreat if > 0.35; rate ≤ 1/(1500·24) | rolling | a fixed-clock ramp raised falls 16 → 49 %; the gated version reached f = 0.67 | resets on resume |
| Fall guard | (uncommitted, LIVE `fall_guard` in curriculums.py) | details not in the inputs | LIVE | no data | — |
| Fold 1 (two-fold caps) | cap_x 1 → 6 / 7.5 / 10 (step 0.2), cap_y 0.5 → 1.0, cap_yaw 0.5 → 2.0 / 4.0 | every 350 steps; x: 2 passes (G: 3; LIVE `fast_passes_to_expand` 1) with err ≤ max(up_rel·tgt, 0.15), up_rel 0.20 (2F, PP) / 0.14 (SK, UL); falls ≤ 0.15 (≤ 0.08 once cap ≥ 3.4); slow err ≤ 0.25; stand ≤ 0.25. Retreat on err > max(0.35·tgt, 0.30) or falls > 0.30. y/yaw: up_rel 0.30, no retreat; UL yaw also needs r_lat p95 < 0.7 | 2F, SK, KM, S1R, HH, G, UL, PP, GE, G01, LIVE | yes: 6 m/s by run 4, 7.5 later; GE cap about 6.65. Lateral and yaw caps often stuck at 0.5 (2F; 10,100 deploy) | PP "cap_x frozen at 5.45" fixed with flat-only gates (`gate_track_terrains=('flat',)`), rows ≤ 10 |
| Fold 3 rho (robustness) | COM xy 0.025 → 0.07, z 0.10 → 0.14, push (50–120) → (150–300) N, friction (0.3–1.2) → (0.15–1.5 / 0.25–1.25) | 2F: +0.05 on healthy decisions, ceiling (cap_x − 2)/1.4, −0.05 if falls > 0.25. SK onward: ±0.025, falls ≤ 0.12, robust-first lock (cap_x ≤ 2.0 until rho ≥ 0.8 or 60 decisions). G: rho ≤ (cap_x − 1.5)/4 | 2F, SK, KM, S1R, HH, G, UL, PP, GE, G01, LIVE | 2F: heavy DR **hurt** speed (hedging to about 75 %); SK: robust-first stopped run 1's collapse | S1R ablation: grass drag + soft ground was the main cost |
| Friction / push / payload DR (non-curricular) | payload −1 / 0 … +12 kg, per-wheel μ (C2, PP 50 %, CT 0.15–1.6 every 2.5–4 s) | fixed ranges | all | CT: per-wheel μ removed push-rolls (6 → 0) | payload mix "free" (S1R ablation) |
| Gallop ramp / v2 term ramp / self-contact termination arming | new penalties 0.4 → 1 over 3,000 its (GE); v2 terms 0 → 1 over 500 its (G01); arm −250 termination once self-contact EMA < 2e-5 for 100 its | linear / EMA | GE, G01 | GE partly (placement did not move); G01 yes (0 self-collision) | — |
| Grid curriculum (HACL) | 20 × 10 × 20 command bins and range edges; x_limit 3.5 | per edge on ≥ 256 episodes: score exp(−(e/σ)²) ≥ 0.5 to expand; x_hi also needs ratio ≥ 0.92 and falls ≤ 0.15; retreat if score < 0.3 or falls > 0.30; GRU bin weights; frontier lane 30 % | grid | partly: a runaway fixed (x_hi 1 → 4 at 0.84 m/s actual); the speed/fall gates were added after falls reached 28 % | — |
| Hysteresis (CT Speed4) | demote > 0.30 over ≥ 3 windows, floor 5.0 | — | CT | not on the trained lineage | — |
| One-shot S1–S5 stages | S1 stand (cap 1.0, rho ≤ 0.5, row ≤ 2) → S2 roll (row ≤ 5; exit at cap 3.2, rho 0.8, yaw rel ≤ 0.70, deployability gate) → S3 trot-stroke (row ≤ 10; cap 3.6, diagonal share ≥ 0.8, kerb ≥ 0.8) → S4 speed "flight banned" (plateau 80 decisions) → S5 | S1 exit: stand falls ≤ 5 %, falls ≤ 5 %, stance err ≤ 0.05 rad, 2 passes | LIVE | in progress: caps x 4.25 / yaw 1.81; diagonal share 0.70; falls 18 % | S5 settings are not detailed in the inputs |
| Regime fades / blends of rewards with speed | anti-air, posture, CoT and smoothness relaxed over 2.5–3.4 / 4–5.5 / 3.5–4.5 m/s; stroke/air pay ramped in over 3.0–4.0; SR `blended` g = clip((\|cmd_x\| − v_lo)/(v_hi − v_lo)); B0 gait_scale; R1 speed_gated; MJ relax_at_speed; LIVE leg_need | per env by command (or measured speed for LIVE leg_need) | rolling G2/R1, 2F, SR, SK, KM, S1R, HH, KA, MJ, G, UL, PP, GE, G01, LIVE | produced skating past 3.44 (run 3) **and** 51–53 % no-wheel-down flight at 7 m/s | the main structural gallop driver; SR gate on \|cmd_x\| also hits reverse commands |
| Rolling-friction curriculum (new, today) | wheel rolling (→ 0.01) and torsional (→ 0.02) friction ramp (`WheelRollCfg` / `wheel_roll_curriculum`) | holds when flight at speed > 0.07 or one-wheel-up > 0.25; retreats when flight > 0.12 | LIVE (uncommitted; `XT_WHEEL_ROLL=1` or file `highspeed/WHEEL_ROLL`) | not yet run; switching friction on at once gave flight 0.05 → 0.19, diagonal 0.62 → 0.18 | needs the §4 gates first; REWARD_AUDIT also asks to ramp torsion (spot turns) |
| Speed-from-terrain (baseline speed_levels) | fleet cap = 0.5 + 0.5·mean_level/(max − 1) (x_max 1.0) | follows terrain_levels_vel | world_execution, clean, speed | no team docs; promotion only reachable by overspeeding | `terrain_levels_vel` promoted a perfect tracker in 0.2 % of episodes |
| Speed-by-terrain cap (SK run 17) | top command falls linearly from cap at row 6 to 4.0 m/s at row 15 | — | SK | no outcome | — |
| speed_cap_from_tracking (MJ) | cap 1.5 → 7.0 | ≥ 20k band steps; +0.2 if rel err < 0.20, −0.2 if > 0.45; ≤ 1 change per 1200 steps | MJ | worked after a fix (1.5 → 3.5 by it 200; envelope 6.0) | — |
| sprint_two_fold + robust (KA) | x cap 1 → 8 (+0.25), yaw 0.5 → 1.5; rho COM ±12.8 cm, push 0.6 → 1.0 m/s | EMA rel err < 0.20, fall EMA < 0.08, ≥ 4000 samples, cooldown 4800; rho ±0.05 | KA | x 7.75 and yaw 1.5 by it 5500; rho 1 by 6000 | — |
| stride_ladder (wheel-cap ladder) | training wheel ω cap 16 → 40 rad/s → none; command = cap_speed + margin | pass if mean v_x ≥ cap_speed + 0.25 and falls ≤ 0.05; 6 passes → next; no demotion | SR | **stalled at step 5 (36 rad/s)** | — |
| tracking_gated_speed_levels (rolling) | cap ladder 0.5, 1, 2, 3, 3.5 | promote if EMA rel err ≤ 0.25 and survival ≥ 0.90 on 2 cycles; demote after 4 cycles at err ≥ 0.40 or survival ≤ 0.70 | rolling | reached 3.5; 3.25 m/s sustained | — |
| command_levels (CT, legged_gym) | vx/vy/wz ranges | widen if tracking > 0.8 × weight; above 3.44 pooled top-band rel err < 0.2 (≥ 500 samples) | CT | yes after 3 fixes; v7 ratcheted to 6.0 on noise; **inert in ObstacleFast/Ride** (ranges set to max) | — |
| Terrain levels (mjlab terrain_levels_vel) | terrain row | up if distance > tile/2 (12 m; CT 5 m); down if < 0.5·‖cmd‖·T | grid, rolling, clean, MJ, KA, CT, LIVE | promotes robots onto rows they fail (rolling b1_gate2); CT run A 72 % of fast time on obstacles (with off-grid reset) | 12 m in 14 s is easy at speed |
| terrain_levels_tracking | terrain row | promote if not fallen and rel err < 0.2 (expected ≥ 2 m); demote on fall or rel > 0.5; row < 5 until speed unlocks; row ceiling 10 (PP) | 2F, SK, KM, S1R, HH, G, UL, PP, GE, G01 | yes: 2F reached level 13; the row-5 lock fixed run 1; the row-10 ceiling because hard rows cost flat speed | G bug: `speed_unlocked` stayed false with rho_first=False (fixed) |
| Off-grid reset / command ramp / lateral-acc envelope (CT) | time-out off the tile grid; 1 s ramp, 20 % instant; \|wz\| ≤ 0.3g/\|vx\| | — | CT | yes (21 → 72 % on obstacles; fast-turn flip fixed) | — |
| Obstacle height / per-wheel friction (UL stages B, C2) | obstacles 8–11 cm at 25 %; per-wheel μ every 2.5–4 s | by row / interval | UL | C1: 0 falls, 0 stalls on obstacle courses; C2 no result | — |

## 6. Recommendations for the current run (oneshot_v2)

These follow REWARD_AUDIT §5. "Safe mid-run" means the change can be applied at a normal resume. "Needs fresh decision" means the user decides, because the change affects the gait or a gate.

1. **Relative yaw kernels** (F1): `track_ang_vel_z` std_max 0.4 → 0.8; `track_ang_vel_z_lin` width max(0.3, 0.6·\|cmd_wz\|). **Safe mid-run.**
2. **Flight-proof the lift terms before enabling `XT_WHEEL_ROLL`:**
   - `swing_clearance`: edge-only, or × [n_air ≤ 2];
   - `cg_vertical` step-ease: only for one diagonal pair;
   - `stride_air_time`: only if n_air ≤ 2 before touchdown.

   This is the direct counter to today's flight 0.05 → 0.19. **Needs fresh decision** (code change), but it must come before the rolling-friction curriculum.
3. **`heading_hold`**: gate by \|cmd_wz\| < 0.1, or use a leaky reference with τ = 1 s (F2). **Safe mid-run.**
4. **Flight-proof speed pay**: `speed_beyond_rolling` × [n_air ≤ 2]. With friction on, set v_roll to 3.0 and the `coordinated_stroke` body ramp to (3.0, 3.6). **Needs fresh decision.**
5. **Cap margin 1.0 → 0.5** while friction ramps (curriculum). This removes the about 1 m/s legs-only demand that drives bounding. **Needs fresh decision.**
6. **Ramp torsion with rolling friction** in the new curriculum (REWARD_AUDIT §3.4.6). Keep its hold and retreat gates (flight > 0.07 hold, > 0.12 retreat). The curriculum is already off by default; enabling it **needs fresh decision** and should come after items 2 and 4.
7. **Bank-term alignment and `low_speed_linear` floor**:
   - `flat_orientation` lean k 1.0, max 0.25;
   - `bank_into_turn` × `_yaw_gate(0.25)`;
   - `bank_error` only when \|cmd_vx\| ≥ 0.5;
   - `low_speed_linear` scale 1.0 → 0.5.

   **Safe mid-run.**
8. **Do not raise `cost_of_transport` or `gait_pattern` yet.** A higher CoT favours flight under rolling friction. `gait_pattern` is being offset by lift pay, not under-weighted. Make CoT yaw-aware (speed = max(‖v‖, 0.25·\|wz\|, 0.5)): **safe mid-run**. Raise the weight to −0.8 only after the friction ramp: **needs fresh decision.**

Also: measure v_y in a 2 rad/s MuJoCo spot turn before relaxing `track_lin_vel_y` (F5), and compare `cg_vertical` on kerb vs flat tiles before touching cg_state (F4).

**Inputs disagree on several points:**
- `wheel_air_dwell` at speed: §4 above suggests keeping it on for flight. REWARD_AUDIT lists it as "T" but has no concrete change for it in §5.
- Gallop rating of `diagonal_stroke`, `coordinated_stroke`, `speed_beyond_rolling` and `track_lin_vel_x_filtered`: see the rows in §3.
- Term counts: A says P1 has 25 terms (docstring 26); C counts 26. gallop01 has 67 terms by E's count, 66 by its doc.

## 7. Appendix: sources

- `docs/_audit_parts/A.md`: grid_curriculum, approach/rolling, 2_fold_curriculum, approach/stride-roll, 2_fold/skater; P1 base table.
- `docs/_audit_parts/B.md`: knee_method (Skate master table), gait_worthy, sub1_robust, world_execution, heading_hold.
- `docs/_audit_parts/C.md`: test/clean (baseline), speed (plan), MUJICA, kachua, 2_fold/gait.
- `docs/_audit_parts/D.md`: upcomming_leaderboard (local and origin), privileged_predictor = main, ultimate_test.
- `docs/_audit_parts/E.md`: cg_implementation (remote vs local), gallop_experiment, gallop01, constrained_test; cross-branch gallop comparison.
- `docs/REWARD_AUDIT.md`: live run oneshot_v2 (44 terms, findings F1–F9, prioritised changes).
