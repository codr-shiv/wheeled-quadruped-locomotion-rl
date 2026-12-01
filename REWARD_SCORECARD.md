# Reward scorecard: every reward and penalty we have used, scored and judged

*v3.1, 2026-11-26. v3.1 adds the completeness check (section 4), the branch digest (section 5), the reward budget and implementation checks (3.9, 3.10). Built from the team's own records plus the professor's points, xTerra's review PDF and the CG/geometry summary (section 3). No new training was run; every verdict rests on evidence already in the repo folders (cited per row) or on an explicit requirement (marked REQUIRED).*

## 1. What this is and how to read it

**Scope.** 147 reward entries (terms, or small groups of near-identical terms) from every implementation we built: the starter/P1 baseline, rolling B0/B1/BG2, TwoFold, stride-roll, Skater runs 1-22 (SK, KM, GW, S1R, HH), MUJICA (MJ), kachua (KA), 2_fold/gait (G), upcomming_leaderboard (UL), privileged_predictor (PP), gallop_experiment (GE), gallop01 (G01), constrained_test (CT) and the live one-shot v2 run (LIVE). Planned-but-never-implemented terms (SPEED_PLAN J1-J9, C1-C3) are excluded.

**What "helping" means here.** Each term is judged against the objective we must hit *now*, not the one it was written for:

1. pass the organisers' deployability gate (Nov 23 review): stance height, wheels under the hips, no hip spreading, no self-collision, smooth motion, track vx / vy / yaw, no drift at zero command;
2. a wheeled gait that rolls when rolling suffices and steps with **diagonal pairs** only when legs are needed; **no flight, bound or gallop**;
3. then maximum forward speed, low CoT, 10 kg payload, 250 N pushes, 10 cm kerbs.

**Scoring rubric** (score = R + E + C + G, range -6 to +8):

| Axis | Range | Meaning |
|---|---|---|
| R, relevance | 0 to 3 | 3 = a scored item or a gate item; 2 = strong enabler; 1 = indirect; 0 = not needed by the PS |
| E, evidence | -2 to +3 | +3 measured before/after improvement; +2 measured share plus a documented problem it fixed, or a guard rail that holds; +1 plausible, weak or bundled evidence; 0 inert or untested; -1 measured side effect; -2 measured harm |
| C, correctness | -2 to +1 | 0 = no known fault; -1 known fixable fault; -2 bug that pays the wrong behaviour |
| G, gait safety | -2 to +1 | +1 actively anti-flight; 0 neutral; -1 may pay flight; -2 pays flight/bound |

Evidence tags: **[M]** measured before/after in a run or ablation, **[S]** measured reward share or occupancy only, **[A]** audit or code analysis, **[N]** none.

**Decision rules** (applied mechanically by the script that built this file):

| Verdict | Rule |
|---|---|
| DROP | post-fix score <= 1 (unless REQUIRED), or measured harm (E = -2), or still pays flight after any fix (G = -2); harm is checked first |
| MERGE | not dropped, but another term does the same job better; keep that one (named in the row) |
| KEEP | score >= 4 and no fault |
| KEEP-FIX | score >= 4 only after the stated fix; the fix is required, not optional |
| REQUIRED | score below 4 only because there is no evidence yet, but it implements an explicit professor / xTerra requirement (section 3); kept, and must be checked in the first run |
| OPTIONAL | score 2-3: harmless or weakly useful; include only if a specific symptom appears |

Shares quoted come from three measured snapshots: **6K** = TwoFold run `2026-11-07_14-00-11_twofold_6k`, last 10 % of 6,000 iterations (`all_scalars_summary.csv`); **37,100** = gallop_experiment iteration 37,100 (`docs/REWARD_TERMS.md`); **live** = one-shot v2 (`FINAL_AUDIT.md`, `ONE_SHOT_V2_LOG.md`).

## 2. Result at a glance

| Verdict | Count |
|---|---|
| KEEP | 22 |
| KEEP-FIX | 19 |
| REQUIRED | 3 |
| REQUIRED-FIX | 1 |
| OPTIONAL | 14 |
| OPTIONAL-FIX | 1 |
| MERGE | 40 |
| DROP | 47 |
| **Total** | **147** |

**Recommended core set** (KEEP, KEEP-FIX and REQUIRED: 45 entries):

- **Tracking:** `track_lin_vel_x`, `low_speed_linear (fix)`, `speed_beyond_rolling (fix)`, `heading_hold (fix)`, `straight_yaw_bias (was straight_yaw_rate) (fix)`, `track_lin_vel_y`, `track_ang_vel_z (fix)`, `track_ang_vel_z_lin (fix)`, `stopping_speed`, `hip_sidestep`
- **Gait and contact timing:** `wheel_air_dwell (fix)`, `gait_pattern`, `diagonal_gait`, `soft_landing`
- **Leg stroke / propulsion:** `coordinated_stroke (grounded form) (fix)`
- **Posture / height / CG:** `flat_orientation (with lean target) (fix)`, `cg_height_band (was cg_height_limits) (fix)`, `cg_vertical (fix)`, `cg_xy_zone_penalty (was cg_zone_penalty) (fix)`, `cg_xy_zone_reward (was cg_zone_reward) (fix) (required)`, `hip_posture (fix)`, `hip_limit`, `knee_height`, `front_thigh_above_parallel (required)`, `stance_hold`, `wheel_placement (was wheel_fore_aft_range) (fix)`, `front_trunk_height_floor (required)`, `front_knee_limit (required)`
- **Stability / smoothness:** `action_rate (legs)`, `smoothness (legs)`, `ang_vel_xy`, `no_command_motion`, `tip_margin_lateral`, `tip_margin_longitudinal (fix)`, `wheel_action_rate`, `leg_motion_when_rolling`
- **Energy / actuator:** `cost_of_transport (fix)`, `actuator_saturation`
- **Safety / limits / collision:** `fall (termination penalty)`, `self_collision (inflated geometry) (fix)`, `wheel_min_distance (fix)`, `joint_stop_proximity`
- **Terrain / obstacle:** `kerb_lift`
- **Reward multipliers and events (not terms, but they change term values):** `leg_need gate (live) (fix)`, `wheel_roll_friction curriculum (event)`

### The live one-shot v2 run, term by term

44 live reward terms identified from FINAL_AUDIT and the v2 log (FINAL_AUDIT counts 44), plus 2 live gates/events that change term values.

| Live term | Score now -> after fix | Verdict | Action on the live run |
|---|---|---|---|
| `bank_error` | 1 -> 1 | DROP | remove; its useful part is covered by `flat_orientation` |
| `bank_into_turn` | 1 -> 1 | DROP | remove; its useful part is covered by `flat_orientation` |
| `stride_air_time` | -4 -> -1 | DROP | remove (even with the fix it scores -1) |
| `swing_clearance` | -1 -> 1 | DROP | remove (even with the fix it scores 1); its useful part is covered by `kerb_lift` |
| `stance_width` | 6 -> 6 | MERGE | remove; covered by `wheel_min_distance + hip_posture` |
| `cg_height_band (was cg_height_limits)` | 4 -> 5 | KEEP-FIX | upper = min(h_safe(v) from the measured, live-updated table, h0 + 4 cm); penalty 0 at h_safe, 1 at h_limit, quadratic beyond; lower = h0 - delta, delta calibrated in [3, 8] cm; hard floor max(0.24 m, h0 - 8 cm) -> termination; turns harder than 3 m/s^2 left to tip_margin_lateral; inside reward constant vs proportional A/B |
| `cg_vertical` | 1 -> 4 | KEEP-FIX | ease only when exactly one diagonal pair is airborne |
| `cg_xy_zone_penalty (was cg_zone_penalty)` | 3 -> 4 | KEEP-FIX | zones: 7 cm circle, then projected trunk box (linear), then wheel quadrilateral (quadratic), outside quad (quadratic x10) |
| `coordinated_stroke (grounded form)` | 5 -> 5 | KEEP-FIX | pay front legs only while the front wheel is inside its placement window; rear legs unchanged; body ramp (3.0, 3.6) under rolling friction |
| `cost_of_transport` | 2 -> 4 | KEEP-FIX | speed term = max(abs(v), 0.25 abs(wz), 0.5); no dip; do not raise until the friction ramp is done |
| `flat_orientation (with lean target)` | 4 -> 5 | KEEP-FIX | bank target atan(0.9 v_x w_z / g), max 0.25 rad, from measured v_x w_z only (zero for pure sideways); the only bank term |
| `heading_hold` | 4 -> 5 | KEEP-FIX | active only for abs(cmd_wz) < 0.1, or leaky reference tau = 1 s |
| `hip_posture` | 3 -> 4 | KEEP-FIX | free 0-6 deg, linear to -3 /s at 24 deg; x (1 - hip_need), hip_need = max(vy command, push window, CG zone need: 0 in circle, ramps across trunk band, 1 outside trunk) |
| `leg_need gate (live)` | 2 -> 4 | KEEP-FIX | multiply every leg_need-gated pay by [n_air <= 2] |
| `low_speed_linear` | 5 -> 6 | KEEP-FIX | width floor 1.0 -> 0.5 m/s; gate off during spot turns |
| `self_collision (inflated geometry)` | 3 -> 4 | KEEP-FIX | inflate every collision geom by r = 4 cm in a training-only distance check; all non-adjacent body pairs (trunk, calves, wheels); penalty sum min(((r - gap)/r)^2, 4) |
| `speed_beyond_rolling` | 4 -> 5 | KEEP-FIX | pay only when n_air <= 2; v_roll 3.0 once rolling friction is on |
| `tip_margin_longitudinal` | 3 -> 4 | KEEP-FIX | a_x from a 0.1 s EMA; whole-system CG (robot + legs + payload) |
| `track_ang_vel_z` | 4 -> 5 | KEEP-FIX | relative sigma: std_max 0.4 -> 0.8 |
| `track_ang_vel_z_lin` | 5 -> 6 | KEEP-FIX | width max(0.3, 0.6 abs(cmd_wz)) |
| `wheel_air_dwell` | 4 -> 6 | KEEP-FIX | apply the (1-leg_need) relaxation only while <= 2 wheels are up |
| `wheel_min_distance` | 3 -> 4 | KEEP-FIX | per-pair minimum centre distance: left-right 0.30 m, front-rear 0.40 m, diagonal 0.45 m; never relaxed (not for sidesteps, pushes or zones) |
| `wheel_placement (was wheel_fore_aft_range)` | 3 -> 4 | KEEP-FIX | front contact x >= hip x - 2 cm (soft, quadratic) and >= trunk front edge (hard, x10); front upper bound hip + 15 cm; rear window unchanged; ramp the weight over 1,000 its |
| `cg_xy_zone_reward (was cg_zone_reward)` | 2 -> 3 | REQUIRED-FIX | run the constant and proportional forms as an A/B (prof point 6); weight +1, not +2 |
| `front_thigh_above_parallel` | 3 -> 3 | REQUIRED | keep (required; verify in the first run) |
| `base_acceleration` | 2 -> 3 | OPTIONAL-FIX | add the w x v term |
| `joint_acc_legs` | 2 -> 2 | OPTIONAL | leave as is (harmless); candidate to remove at the next fresh start |
| `ride_attitude_rate` | 2 -> 2 | OPTIONAL | leave as is (harmless); candidate to remove at the next fresh start |
| `action_rate (legs)` | 6 -> 6 | KEEP | keep as is |
| `actuator_saturation` | 4 -> 4 | KEEP | keep as is |
| `ang_vel_xy` | 4 -> 4 | KEEP | keep as is |
| `diagonal_gait` | 4 -> 4 | KEEP | keep as is |
| `fall (termination penalty)` | 6 -> 6 | KEEP | keep as is |
| `gait_pattern` | 6 -> 6 | KEEP | keep as is |
| `hip_limit` | 4 -> 4 | KEEP | keep as is |
| `hip_sidestep` | 6 -> 6 | KEEP | keep as is |
| `joint_stop_proximity` | 6 -> 6 | KEEP | keep as is |
| `kerb_lift` | 4 -> 4 | KEEP | keep as is |
| `knee_height` | 6 -> 6 | KEEP | keep as is |
| `no_command_motion` | 4 -> 4 | KEEP | keep as is |
| `stance_hold` | 5 -> 5 | KEEP | keep as is |
| `tip_margin_lateral` | 4 -> 4 | KEEP | keep as is |
| `track_lin_vel_x` | 5 -> 5 | KEEP | keep as is |
| `track_lin_vel_y` | 6 -> 6 | KEEP | keep as is |
| `wheel_action_rate` | 4 -> 4 | KEEP | keep as is |
| `wheel_roll_friction curriculum (event)` | 4 -> 4 | KEEP | keep as is |

**Net change for the live run:**

- **Remove (5):** `stride_air_time`, `swing_clearance`, `bank_into_turn`, `bank_error`, `stance_width`.
- **Fix (20):** `low_speed_linear`, `speed_beyond_rolling`, `heading_hold`, `track_ang_vel_z`, `track_ang_vel_z_lin`, `wheel_air_dwell`, `coordinated_stroke (grounded form)`, `flat_orientation (with lean target)`, `cg_height_band (was cg_height_limits)`, `cg_vertical`, `cg_xy_zone_penalty (was cg_zone_penalty)`, `cg_xy_zone_reward (was cg_zone_reward)`, `hip_posture`, `wheel_placement (was wheel_fore_aft_range)`, `base_acceleration`, `tip_margin_longitudinal`, `cost_of_transport`, `self_collision (inflated geometry)`, `wheel_min_distance`, `leg_need gate (live)`.
- **Add (7, in the core set but absent from the live run):** `straight_yaw_bias (was straight_yaw_rate)`, `stopping_speed`, `soft_landing`, `smoothness (legs)`, `front_trunk_height_floor`, `front_knee_limit`, `leg_motion_when_rolling`.

Order of changes (one change group per resume; lesson 'one difficulty ramp at a time'). The v3 geometry terms change the gait's shape, so groups 3-4 are better done as a fresh start of one-shot v3 than as a resume of v2:

1. **Flight-proofing** (before `XT_WHEEL_ROLL`): remove `stride_air_time` and `swing_clearance`; apply the `n_air <= 2` gate to `leg_need`, `speed_beyond_rolling`, `wheel_air_dwell` and the `cg_vertical` ease. FINAL_AUDIT links these to the flight jump 0.05 -> 0.19.
2. **Kernel and gate fixes** (safe mid-run per FINAL_AUDIT): yaw kernels, `heading_hold` gating, `low_speed_linear` floor, one bank mechanism in `flat_orientation` (remove `bank_into_turn`, `bank_error`), yaw-aware `cost_of_transport`.
3. **CG geometry (v3)**: `cg_xy_zone_reward` / `_penalty` with the new zones, `cg_height_band`, `hip_posture` relaxation by zone, inflated `self_collision`, per-pair `wheel_min_distance`, drop `stance_width`. Start with the proportional zone reward (it has a gradient) and run the constant form as the A/B.
4. **Front-leg rules (v3)**: `wheel_placement` (weight ramped 0.3 -> 1.0 over 1,000 iterations), `front_knee_limit`, `front_trunk_height_floor`, `leg_motion_when_rolling`, front-limited `coordinated_stroke`. Watch top speed: front legs no longer stroke.
5. **Additions**: `soft_landing` (unrelaxed), `smoothness` (legs).
6. **Then** the rolling-friction curriculum; then the `wheel_slip_low_mu` experiment.

`cg_xy_zone_reward` is kept (C4, U4) but at +1 instead of +2. In its constant form it is in effect a survival bonus (94 % occupancy in v2); the proportional form pays more for a well-centred CG, so it shapes posture as well as survival.

## 3. v3 design: the professor's points, xTerra's review and your summary

This section turns the requirement lists into reward terms. Every requirement has an ID (A1-A12, B1-B4, C1-C7, D1-D4 = professor's four lists in the order given; U1-U9 = your summary; X1-X19 = xTerra review PDF). Section 3.8 maps each ID to the term or mechanism that handles it.

### 3.1 How the points were interpreted, and where they conflict

| # | Issue | Decision |
|---|---|---|
| 1 | "Hip and knee are free angles" (A10) vs "leg sideways movement must be very small" (A9) | In DHAV's joint names, *hip* = abduction (sideways), *thigh* = hip pitch, *calf* = knee. A10 is read as hip **pitch** and knee: no posture penalty on thigh or calf while moving. Abduction stays clipped at +-24 deg and penalised outside 6 deg unless needed (A9, C3). |
| 2 | Rewards from the **predictor's** CG estimate (U4) | Rewards and penalties use the **true** simulator CG. The actor gets the predictor's estimate (P2, 50 frames) and the zone/band features computed from it inside `final.pt`. If the reward used the estimate, the policy would be paid for fooling its own estimator (moving into states where the estimate is wrong in its favour). This is the same rule as CG_IMPLEMENTATION_PLAN §0.3. |
| 3 | "Learnable" CG bounds (A8, U2) | PPO cannot learn the bounds by gradient: the bounds define the reward, so the policy would simply widen them. Instead the bounds are **calibrated** from rollout statistics every 250 iterations, inside hard limits, and frozen into `final.pt` at export (3.5). That is learnable in the sense of being set by data, not by us. |
| 4 | "Legs coming close is good" (A12) vs xTerra "wheels tucked inward" (X5) and "wheels must not come too close" (U6) | `stance_width`'s lower bound (0.34 m) is removed as a posture rule. Closeness is limited only by `wheel_min_distance` (left-right centre distance >= 0.30 m, never relaxed) and the inflated self-collision check. xTerra is the judge, so 0.30 m is a floor, not a target. |
| 5 | Front wheel "below or ahead of the front hip" vs "ahead of the trunk's projected front edge" (U8) | Both are used. At the default stance the front wheel contact is at x = +0.229 m, the front hip pitch joint at +0.224 m and the trunk front edge at +0.178 m. Soft limit: wheel no more than 2 cm behind the hip. Hard limit (x10): never behind the trunk edge. |
| 6 | Front wheel placement vs the leg stroke (B2, U8 vs `coordinated_stroke`) | A front-leg stroke sweeps the front wheel backwards past the hip, which the new placement rule forbids. So front legs become support legs; thrust above the rolling limit comes from the rear legs. This matches B2 (minimise front-leg use) but may cost top speed. Measure it. |
| 7 | CG band with payload (U2, U3) | A 10 kg payload 14 cm up raises the stance CG from 0.354 to 0.440 m (3.4). An absolute ceiling such as 0.394 m would charge every loaded robot all the time. The posture limits are therefore **relative to this robot's loaded stance CG h0**; the safety ceiling is the measured h_safe(v). |
| 8 | Upper bound "recalculated based on speed" (U2): speed only, or speed and turn rate? | Speed only, as you wrote. The team measured this on 14 November: a band in speed and yaw rate over-constrained the robot, and the measured speed curve already contains the worst turn the deploy wrapper allows. Harder turns go to `tip_margin_lateral`. |
| 9 | Contact quadrilateral during diagonal steps (B4, U4) | With one diagonal pair lifted, the grounded support is a line, so a grounded-only polygon would charge every step. The quadrilateral is built from **all four wheel contact points** (projected), whether grounded or not. |
| 10 | "Not COM, need CG" (A7) | Every stability term (zones, band, tip margins, `cg_vertical`) uses the whole-system CG: trunk + legs in their current pose + payload (`subtree_com` of the root). Trunk/base position is not used for any stability term; `base_height` stays merged away. |
| 11 | "Minimise the use of forward legs" (B2) | Done through placement, the front-weighted `leg_motion_when_rolling`, and front-limited stroke pay. Not done with a front power-share penalty: gallop01's `front_thigh_economy` ("hind legs push, forelegs vault") is what shaped the banned rear-drive bound. |

### 3.2 Geometry used (MuJoCo FK on `dhav1w.xml`, default stance, base frame)

| Quantity | Value |
|---|---|
| Trunk collision box (projection) | x +-0.178 m, y +-0.100 m, centred on the base origin |
| Whole-robot CG (no payload) | x -0.031, y 0, 0.354 m above ground; 3.1 cm from the trunk centre |
| Wheel contact points | front x +0.229, rear x -0.308, y +-0.198 m (track 0.395, wheelbase 0.537) |
| Front hip pitch joint / front knee | x +0.224 / +0.072 (knee 10.6 cm behind the trunk front edge) |
| Trunk front-bottom edge height | 0.384 m (h/2 floor = 0.192 m) |
| Nesting | 7 cm circle < trunk (10 cm sideways, 17.8 cm fore-aft) < wheel quadrilateral (19.8 cm sideways, 22.9 cm forward, 30.8 cm back) |

### 3.3 New and changed terms: exact definitions

All weights are per second (the reward manager multiplies by dt = 0.02). All CG values are **true**, whole-system, gravity-projected, in the trunk's yaw frame.

**`cg_xy_zone_reward` + `cg_xy_zone_penalty`** (U4, C4, D1, D2, B4). d = distance from the projected trunk centre to the projected CG.

```
zone 1  d <= 7 cm                         reward  +1.0            (constant)   or  +1.5 (1 - d/0.07)  (proportional)  <- A/B, prof point 6
zone 2  outside circle, inside trunk box   penalty -3 u,  u = (d - 0.07)/(r_box(dir) - 0.07)   (linear, 0 at circle, -3 at trunk edge)
zone 3  outside trunk box, inside quad     penalty -3 (1 + (e_box/0.02)^2)                       (quadratic; e_box = distance outside the box)
zone 4  outside the 4-wheel quad           penalty zone-3 value - 30 (1 + (e_quad/0.02)^2), cap -180
```

r_box(dir) is the distance from the centre to the trunk-box edge along the CG's direction (10 cm sideways, 17.8 cm fore-aft), so zone 2 is a thin 3 cm band sideways and an 11 cm band fore-aft.

**`cg_height_band`** (A3, A6, A8, U2, U3, X1, X2). h = true CG height above the mean wheel-contact plane; h0 = this robot's stance CG height with its payload; v = forward speed. This is the professor's "two curves", built from the team's own measured fall data (3.4), not from a formula.

```
h_safe(v), h_limit(v)  measured 10 % and 50 % fall heights (table in 3.4), re-measured live during training (3.5)
h_hi    = min(h_safe(v), h0 + 0.04)            speed-dependent upper bound; h0 + 4 cm is xTerra's 'not too high'
h_lo    = h0 - delta_lo,  delta_lo in [0.03, 0.08] calibrated (3.5), start 0.05   learnable lower bound
h_floor = max(0.24, h0 - 0.08)                 hard floor: terminate after 3 steps below (not within 0.3 s of a push)
inside  [h_lo, h_hi]: +0.5 (constant)  or  +0.75 min(h - h_lo, h_hi - h)/((h_hi - h_lo)/2)  (proportional)  <- A/B
above   : -w_hi * ((h - h_hi)/(h_limit(v) - h_safe(v)))^2, capped at 9 (0 at the upper bound, 1 one band-width above it)
below   : -10 min(((h_lo - h)/0.02)^2, 9)
w_hi = 10
```

The band depends on speed only. A band in speed and yaw rate was tried on 14 November and over-constrained the robot; the measured curve already includes the worst turn the deploy wrapper allows (lateral acceleration 3 m/s^2). Harder turns are handled by `tip_margin_lateral`, which uses the true centrifugal acceleration. The actor sees h_lo, h_hi and its estimated h (Layer C, from P2's CG and payload estimates).

**`hip_posture`** (A9, C3, D1, D2, U5). Per hip, a = |abduction angle|:

```
penalty = -(1 - hip_need) * clamp((a - 6 deg)/(24 deg - 6 deg), 0, 1) * 3      (free below 6 deg)
hip_need = max( clamp(|vy_cmd|/0.05, 0, 1),            sideways command
                push window (from push start to 1 s after it),
                zone_need )                           0 in zone 1, u across zone 2, 1 in zones 3-4
hip_limit (beyond 24 deg) and the +-24 deg action clip stay always on.
```

**`wheel_placement`** (B2, U8, X5, X15). x = contact-point x of each front wheel in the trunk yaw frame.

```
e1 = relu((x_hip - 0.02) - x)          soft: not more than 2 cm behind the front hip pitch joint (x_hip = +0.224)
e2 = relu(x_trunk_front - x)           hard: never behind the trunk front edge (x_trunk_front = +0.178)
e3 = relu(x - (x_hip + 0.15))          not over-reaching
penalty = -w [ min((e1/0.03)^2, 4) + 10 min((e2/0.02)^2, 4) + min((e3/0.05)^2, 4) ] + rear window [-0.20, +0.04] as before
w ramps 0.3 -> 1.0 over 1,000 iterations   (-1.0 applied at once cut speed 6.03 -> 4.3 m/s on gallop_experiment)
```

**`front_knee_limit`** (U8): `-5 min((relu(x_knee - (0.178 - 0.02))/0.02)^2, 9)` per front knee. **`front_thigh_above_parallel`** (B3): kept as live, -2 (front knee joint above the hip pitch joint in the trunk frame).

**`front_trunk_height_floor`** (B1, X14): h_f = height of the trunk's front-bottom edge above the terrain under it. `-5 min(((0.222 - h_f)/0.03)^2, 9)` when h_f < 0.222; terminate below 0.192 (= h/2). Anti-nosedive.

**`leg_motion_when_rolling`** (B2, X9): `-0.01 g sum_legs w_leg sum_{thigh,calf} min(qdot^2, 25)`, with g = (1 - leg_need)(1 - hip_need)[moving][outside a push window], w_front = 2, w_rear = 1. Slow knee adjustments for the CG band cost almost nothing; fast leg motion while rolling does.

**`wheel_min_distance`** (A12, U6, X7): per pair, `-2 clamp((d_min - d)/0.04, 0, 2)^2` on wheel-centre distance; d_min = 0.30 left-right, 0.40 front-rear, 0.45 diagonal. Never relaxed.

**`self_collision` (inflated)** (U7, X16): every collision geom is inflated by r = 4 cm in a training-only distance check (the physics geometry is unchanged). For every non-adjacent body pair (trunk-calf, trunk-wheel, calf-calf, wheel-wheel, wheel-other calf): `-2 sum min(((r - gap)/r)^2, 4)`, plus -1 per actual contact. xTerra: "self-collision counts only on actual touch for now, but a distance margin may be added".

**`wheel_slip_low_mu`** (C7, experiment): `-0.1 [mu_true < 0.35] sum_grounded min(|v_hub,x - w r|, 3)` in a low-friction lane (mu 0.1-0.35). On slippery ground the cheapest answer is to stop spinning the wheels (lock) and step. Optional: run it as an A/B after the core set is stable.

**Kept and already matching the spec:** `diagonal_gait` + `gait_pattern` (C1, U9: alternating diagonal pairs, no flight), `cg_vertical` with its fix (C2: no unnecessary up-down), `tip_margin_lateral` on the whole-system CG with true centrifugal acceleration v_x w_z (A1, A2), `knee_height` (A5, X1), `flat_orientation` with a bank target from the measured v_x w_z (A4: lean into the arc; zero for pure sideways motion, X4).

### 3.4 The measured CG curves, and what payload does to them

From `test/latest/CG_IMPLEMENTATION_PLAN.md` §5 (branch `upcomming_leaderboard`, policy 11,400): 92,160 turning simulations (lateral demand 0.5-8 m/s^2, instant and ramped turns) and 566,386 crossings of 10 cm bars; a logistic fit of P(fall | CG height) per 0.5 m/s speed bin; the minimum of the turning and obstacle curves; forced non-increasing in speed.

| v (m/s) | 0.75 | 1.25 | 1.75-2.75 | 3.25-6.75 |
|---|---|---|---|---|
| h_safe (10 % fall), m | 0.512 | 0.486 | 0.486 | 0.479 |
| h_limit (50 % fall), m | 0.579 | 0.554 | 0.540-0.524 | 0.521 |

Fit: `h_safe(v) = max(0.475, 0.494 - 0.0032 max(0, v - 0.5))`. Turning falls were all roll-overs and depended on v x w_z far more than on v. Obstacle falls (1.6 % of crossings) barely depended on CG height: a skill limit, not a CG limit.

| Payload | Stance CG h0 | Upper bound min(h_safe, h0 + 4 cm) at 5 m/s | Hard floor max(0.24, h0 - 8 cm) |
|---|---|---|---|
| 0 kg | 0.354 | 0.394 | 0.274 |
| 10 kg on the trunk | 0.398 | 0.438 | 0.318 |
| 10 kg at +14 cm | 0.440 | 0.480 | 0.360 |
| 12 kg at +14 cm | 0.451 | 0.480 | 0.371 |

Reading it: unloaded, xTerra's 'not too high' rule (h0 + 4 cm = 0.394 m) is the binding upper bound. With 10-12 kg high on the trunk the stance CG (0.440-0.451 m) is already close to the measured safe ceiling (0.480 m), so the band leaves 3-4 cm above stance and the robot must not stand taller. The earlier v3 draft derived the upper bound from a tipping formula with a turn term; it would have forced a 6 cm crouch in hard turns with a high payload, which the measured data shows is not needed, so it was replaced.

### 3.5 Making the bounds "learnable": live re-measurement and calibration

1. **Upper bound (already built, `scripts/cg_band_watch.py` on upcomming_leaderboard / privileged_predictor):** every 500 iterations, re-run the turning and obstacle sweeps on the newest checkpoint (about 10 min, 2,304 envs each), refit h_safe / h_limit per speed bin, then `table = 0.5 old + 0.5 measured`, at most +-1.5 cm per update, speed bins with too little data keep their old value; skip checkpoints that fell in the probe battery; refuse an update that lowers h_safe by more than 3 cm over two updates and flag it.
2. **Lower bound (new):** every 250 iterations count floor events (knee_height violations, front-trunk floor hits, CG-floor terminations). Above 1 %: raise h_lo (delta_lo -= 0.005). Below 0.2 % with kerb success under 80 %: lower it (delta_lo += 0.005). Always inside [0.03, 0.08] and never below the hard floor.
3. Both live in the checkpoint; export writes the current table and delta_lo into Layer C of `final.pt` and into `deploy.yaml` (`cg_band`), so deploy matches training. Log `Band/h_safe_2ms`, `_4ms`, `_6ms`, `Band/version`, `CG/delta_lo`.

If the deploy turn clamp is ever raised above 3 m/s^2, the curve must be re-measured before it is used (it is defined at that cap).

### 3.6 Check of the zone math (reference implementation `cg_zones_reference.py`)

| CG position (x, y) m | Case | Zone | Reward /s | hip_need from zone |
|---|---|---|---|---|
| (-0.0306, +0.0000) | default stance | 1 | +1.00 | 0.00 |
| (-0.0426, +0.0213) | 10 kg payload at (-7, +7) cm | 1 | +1.00 | 0.00 |
| (-0.0441, -0.0241) | 12 kg payload at (-7, -7) cm | 1 | +1.00 | 0.00 |
| (+0.0040, +0.0241) | 12 kg payload at (+7, +7) cm | 1 | +1.00 | 0.00 |
| (+0.0000, +0.0699) | circle edge, inside | 1 | +1.00 | 0.00 |
| (+0.0000, +0.0701) | circle edge, outside | 2 | -0.01 | 0.00 |
| (-0.1200, +0.0500) | mid zone 2 | 2 | -1.46 | 0.49 |
| (+0.0000, +0.1001) | just outside trunk side | 3 | -3.00 | 1.00 |
| (+0.0000, +0.1979) | at the wheel line, inside | 3 | -74.88 | 1.00 |
| (+0.0000, +0.1981) | just outside the quad | 4 | -105.18 | 1.00 |
| (+0.2291, +0.0000) | ahead of the front wheels | 4 | -52.51 | 1.00 |

Results: the default CG (3.1 cm off-centre) and every PS payload corner up to 12 kg (worst 5.0 cm) stay in zone 1, so a payload alone never triggers a penalty or hip relaxation. The constant form drops by 1.0 at the circle edge (+1.00 -> -0.01); the proportional form is continuous there. The penalty is continuous at the trunk edge (-2.99 -> -3.00) and jumps by 30 at the quad edge, as specified ("increase the weight outside the quadrilateral").

### 3.7 Changes from the previous scorecard

| Term | Before | Now | Why |
|---|---|---|---|
| `cg_height_band (was cg_height_limits)` | KEEP | KEEP-FIX | measured two curves h_safe(v) / h_limit(v), speed only; live re-measurement; payload-relative lower bound and hard floor |
| `cg_xy_zone_penalty (was cg_zone_penalty)` | KEEP | KEEP-FIX | zones redefined: 7 cm circle / trunk box / wheel quad |
| `cg_xy_zone_reward (was cg_zone_reward)` | DROP | REQUIRED-FIX | required (C4, U4); proportional mode answers the alive-bonus objection |
| `hip_posture` | KEEP | KEEP-FIX | relaxation keyed to the new CG zones; free band 10 -> 6 deg |
| `front_thigh_above_parallel` | DROP | REQUIRED | required (B3); a guard that never fires is doing its job |
| `wheel_placement (was wheel_fore_aft_range)` | KEEP | KEEP-FIX | front wheel never behind the hip / trunk edge |
| `stance_width` | KEEP | MERGE | prof: legs close is good; floor moved to wheel_min_distance |
| `wheel_min_distance` | KEEP | KEEP-FIX | per-pair limits, never relaxed |
| `self_collision (inflated geometry)` | KEEP | KEEP-FIX | 4 cm inflation over the whole model |
| `tip_margin_longitudinal` | OPTIONAL | KEEP-FIX | xTerra: nosedive at high acceleration |
| `coordinated_stroke (grounded form)` | KEEP | KEEP-FIX | front-leg stroke limited by the placement window |
| `flat_orientation (with lean target)` | KEEP-FIX | KEEP-FIX | bank from measured v_x w_z only; none for sideways |
| `front_trunk_height_floor` | - | REQUIRED | new (B1) |
| `front_knee_limit` | - | REQUIRED | new (U8) |
| `leg_motion_when_rolling` | - | KEEP | new (B2, X9) |
| `wheel_slip_low_mu (experiment)` | - | OPTIONAL | new (C7) |
| `stopping_speed` | MERGE | KEEP | v3.1: only setting that stopped cleanly; 95 % of head-on falls happen at a stop |
| `straight_yaw_bias (was straight_yaw_rate)` | MERGE | KEEP-FIX | v3.1: drift is a yaw-rate bias the wide kernel tolerates (playbook 6.1) |
| `track_lin_vel_world / _world_lin` | DROP | OPTIONAL | v3.1: earlier evidence predates heading observability |
| `hip_mirror penalty / mirror loss on a warm-started policy` | - | DROP | v3.1: no drift gain; warm-start mirror collapsed |

### 3.8 Traceability: every requirement and where it is handled

| ID | Requirement | Handled by |
|---|---|---|
| A1 | Contact forces and centrifugal force (IK of joints and wheels, acceleration) | P2 predictor + Layer A (contact forces from Jacobian statics) and Layer C (F_c); reward side: `tip_margin_lateral` with true a_c |
| A2 | Radius of curvature from acceleration | Layer C curvature kappa = w_z/max(\|v\|, 0.3); used by `flat_orientation` bank target and `tip_margin_lateral` |
| A3 | CG range for turns and straight line | `cg_height_band`: measured h_safe(v) (built at the deploy turn cap) and h0 + 4 cm; harder turns via `tip_margin_lateral` |
| A4 | Natural banking on arcs | `flat_orientation` bank target atan(0.9 v_x w_z/g), max 0.25 rad |
| A5 | Knees adjust to CG changes | no knee posture penalty while moving; `cg_height_band` + `knee_height` drive the knees |
| A6 | Proportional and constant CG reward | A/B switch in `cg_xy_zone_reward` and `cg_height_band` |
| A7 | CG, not COM | whole-system CG in every stability term (3.1) |
| A8 | Range set by us, then learnable | 3.5: live re-measured h_safe/h_limit table (upper) and calibrated delta_lo (lower) |
| A9 | Sideways leg movement very small, clipped | +-24 deg action clip, `hip_limit`, `hip_posture` free only to 6 deg |
| A10 | Hip (pitch) and knee free | no posture penalty on thigh/calf while moving |
| A12 | Legs coming close is good | `stance_width` lower bound removed; only `wheel_min_distance` and inflated collision |
| B1 | Lower bound h/2 for the front of the trunk | `front_trunk_height_floor` (0.192 m, termination) |
| B2 | Minimise use of the front legs | `wheel_placement`, front-weighted `leg_motion_when_rolling`, front stroke limited |
| B3 | Front thigh never above the trunk line | `front_thigh_above_parallel` |
| B4 | CG bounded by the contact points | `cg_xy_zone_penalty` zone 4 |
| C1 | Diagonal walking | `diagonal_gait`, `gait_pattern`, `leg_need` gate with n_air <= 2 |
| C2 | No sudden CG change / unnecessary up-down | `cg_vertical` (fixed ease) |
| C3 | Hips only for vy or pushes; relax by CG zone | `hip_posture` with hip_need |
| C4 | 7 cm CG circle, proportional then quadratic | `cg_xy_zone_reward` / `_penalty` |
| C5 | Robustness evidence in the presentation | not a reward: the MuJoCo goal checks + bb_eval battery produce it; keep their outputs |
| C6 | Pebbles, mud (random reaction forces), elasticity band, slippery + mud | not a reward: terrain/DR. Add per-tile contact softness (solref band), per-wheel friction, pebble height fields. Only after the n_air gates: `ground_rolling_drag` on grounded wheels made flight free (-0.26 m/s) |
| C7 | Conditional wheel locking on low friction | `wheel_slip_low_mu` experiment; P2's mu estimate is already an actor input |
| D1 | Outside trunk projection: quadratic, hip penalty removed | zones 3-4 + hip_need = 1 |
| D2 | Between trunk and circle: proportional, hip penalty reduced | zone 2 + hip_need ramp |
| D3 | Observe moment of inertia at obstacle impacts | monitor, not a reward: log body angular momentum and roll/pitch rate in the 0.6 s after a kerb strike (the window `ride_attitude_rate` already uses) |
| D4 / U1 | Keep the 50-frame (his50) predictor | P2 stays; it supplies CG, payload, contacts, mu and velocity to the actor |
| U2 | Dynamic CG bound in the actor | Layer C computes h_lo / h_hi from predicted v, w_z, payload and the calibrated parameters |
| U3 | Vertical CG penalised outside the bounds | `cg_height_band` |
| U4 | XY zones circle / trunk / quad | `cg_xy_zone_reward` / `_penalty` |
| U5 | Knees and hips used for stability | A5, A10, C3 |
| U6 | Wheels never too close | `wheel_min_distance` |
| U7 | Inflation radius over the whole model | `self_collision` (inflated) |
| U8 | Front wheels ahead of the front hip / trunk edge; knees never ahead | `wheel_placement`, `front_knee_limit` |
| U9 | Alternating legs, not galloping | C1, plus removing `stride_air_time` and `swing_clearance` |
| X1 | Base too low | `cg_height_band` floor, `knee_height`, `front_trunk_height_floor` |
| X2 | Base too high | ceiling h0 + 4 cm |
| X3 | Large height changes | `cg_vertical` |
| X4 | Leaning in sideways motion | bank target zero for pure vy |
| X5 | Wheels tucked in / behind hips; front wheels under the CG | `wheel_placement`, `wheel_min_distance`, `hip_posture` |
| X6 | Hips widening | `hip_posture`, `hip_limit` |
| X7 | Wheels or legs about to touch | inflated `self_collision`, `wheel_min_distance` |
| X8 | Sudden motion at command onset | `action_rate`, `smoothness`, deploy command slew (3 m/s^2) |
| X9 | Heavy leg use / large contact forces when not needed | `leg_motion_when_rolling`, `soft_landing` |
| X10 | Smooth joint motion | `action_rate`, `smoothness`, `joint_acc_legs` |
| X11 | Track vx, vy and yaw | tracking terms + `hip_sidestep` |
| X12 | Drift at zero velocity | `no_command_motion`, `stance_hold` |
| X13 | Yaw that only works at low friction | not a reward: evaluate yaw at mu >= 1.0; keep friction DR up to 1.25 |
| X14 | Nosedive at high acceleration | `tip_margin_longitudinal`, `front_trunk_height_floor` |
| X15 | Wheels under the front of the body | `wheel_placement` |
| X16 | Leave a safe self-collision gap | 4 cm inflation |
| X17 | Motors derated; don't rely on peak torque | `actuator_saturation`; DR: motor strength x0.85-1.0 |
| X18 | Cut unnecessary power at speed | `cost_of_transport` (yaw-aware, no dip) |
| X19 | No flight / gallop (team reading of the review) | `gait_pattern`, n_air <= 2 gates, flight-paying terms removed |

A11 does not exist (the list skips from 10 to 12).

### 3.9 Reward budget: the rule the v3 terms must obey

Why: the CG-Scratch run stalled near 5 m/s while its forward-speed rewards summed to about +1.5 per episode against about +7 for turning, sideways and low-speed tracking, and the penalties that grow with stride length summed to about -1.8 (Guide §20.3). On gallop_experiment a single penalty (`wheel_fore_aft_range` at -1.0) outweighed every speed reward and top speed fell from 6.0 to 4.3 m/s. v3 adds about a dozen CG and geometry terms, so this is the main risk of v3.

Rules, checked from `Episode_Reward/*` after the first 100 iterations of each change group and at every 500 iterations:

1. The forward-speed group (`track_lin_vel_x`, `low_speed_linear`, `speed_beyond_rolling`, `coordinated_stroke`) is the largest positive group in the at-cap lane.
2. All v3 CG/geometry terms together (zones, band, `hip_posture`, `wheel_placement`, `front_knee_limit`, `front_trunk_height_floor`, `leg_motion_when_rolling`, `wheel_min_distance`, inflated `self_collision`) stay at **10-20 % of the absolute reward per episode** (the rule the team set for the CG terms on 14 November). Above 25 %: halve the largest of them, one weight at a time.
3. No single penalty's mean exceeds half of the forward-speed group's mean.
4. The capped regions (zone 4, the band's above-limit part, the front-trunk floor) are near-termination states: their occupancy should be under 1 % of moving robots. If it is higher, the policy is living there and the weights are wrong, not the robot.
5. Mean reward per episode must stay positive (an alive term of +0.5 if needed), so falling never pays (MASTER_PLAN E4).

### 3.10 Implementation checks (every one of these bit us before)

| Check | Why |
|---|---|
| Scripted 'hack' policies per new term: stand still under a forward command; stamp in place; hop all four wheels; crouch to the floor; lean without turning; spread the hips; tuck the wheels in. Each must score worse than honest driving. | v2 run 1: `diagonal_gait` with a stall in `leg_need` paid 7.5/episode for stepping in place and the robot stopped driving; v2: stamping in place earned full sidestep pay; live F6: `bank_into_turn` pays leaning without turning. |
| Unit-test every term's joint selection (legs vs wheels) against the expected indices. | MUJICA: a `SceneEntityCfg` left as a Python default argument stayed unresolved, so `zero_command_stance` penalised all 16 joints including the wheels and the robot stood still for 3,400 iterations. |
| Self-collision must be a geometric distance check (numba gap kernel, extended to all pairs), validated against MuJoCo geometry at the default stance and a few extreme poses. | MUJICA found the stock training model has `conaffinity=0`, which hides robot-robot contacts from training; SPEED_PLAN X14: distance proxies were never validated against the true geometry. |
| Sign and frame tests: bank target sign, contact-force frame (mjlab `netforce` is global), CG label = `subtree_com` of the root, not the base `ipos`. | Skate10 pinned the roll sign with a test; CG plan §10 items 9-10. |
| Passive check: every posture term about 0 at the default stance, with every payload corner (3.6 does the zone part). | v2 plan §7.2. |
| Self-collision sweep across 2.5-3.5 m/s commands. | Run 14 touched the base with the right thigh at exactly 3.0 m/s, the rolling-to-stride switch. |
| One change group per resume, a 400-iteration one-change test against a control; differences under 0.05 m/s are noise; gait decisions need >= 3 seeds and >= 1,500 iterations. | ABLATION_REPORT method; SPEED_PLAN X29. |

## 4. Completeness check: your points and everything we learned

This section answers "have we considered everything?". Every one of your points (professor's lists A-D, your summary U1-U9) and every xTerra item (X1-X19) is mapped in 3.8. Below are the lessons from earlier runs and branches, checked one by one against v3. **Rows marked 'was missing' changed this version (v3.1).**

| # | Lesson (source) | Status before this check | What v3.1 does |
|---|---|---|---|
| 1 | The team measured the CG fall curves on 14 Nov: safe CG ~0.48 m at every speed under the 3 m/s^2 turn cap; a band in speed and yaw over-constrained the robot (upcomming_leaderboard CG plan §5) | was missing: v3 used a tipping formula with a turn term | band now uses the measured h_safe(v) / h_limit(v), speed only; harder turns via `tip_margin_lateral` (3.3, 3.4) |
| 2 | The professor's 'two curves': penalty 0 at h_safe, 1 at h_limit, quadratic beyond (CG plan §5.4) | was missing | used as the band's upper penalty |
| 3 | The band is re-measured during training and moved gradually (`cg_band_watch.py`, +-1.5 cm per update) | was missing: v3 proposed a new rule | that mechanism is now the learnable upper bound (3.5) |
| 4 | Forward-speed rewards were swamped (+1.5 vs +7) at the 5 m/s plateau; CG terms should be 10-20 % of the reward (Guide §20.3, CG plan §6.4) | partly (one caution line) | explicit budget rules (3.9) |
| 5 | Stopping: the stop lane + `stopping_speed` was the only setting that stopped cleanly at 0 and 10 kg; 95 % of head-on falls happen at a stop; 3 m/s^2 deploy deceleration gives ~0 falls (ABLATION_REPORT, CG plan §5.6) | was missing: `stopping_speed` merged away | `stopping_speed` KEEP (KEEP); keep the stick-release lane; deploy `ax_down` 3 m/s^2 |
| 6 | Drift is a yaw-rate bias the wide yaw kernel tolerates (0.04 rad/s costs ~2 %); a narrow straight-line yaw term near the commanded speed is prescribed (RETRAINING_PLAYBOOK 6.1, 6.4) | was missing: `straight_yaw_rate` merged away | `straight_yaw_bias` KEEP-FIX |
| 7 | `heading_hold` as a reward failed while heading was unobservable; the heading error is now fed through the wheel slots (Skate10) | partly | evidence updated; term kept with its fix |
| 8 | World-frame velocity tracking was judged on a run where heading was unobservable (world_from9900) | dropped on outdated evidence | now OPTIONAL |
| 9 | Mirror loss / hip-mirror penalty gave no drift gain; mirror augmentation on a warm-started lopsided policy collapsed; symmetry from scratch is safe (playbook 6.2, 6.4) | was missing | DROP row for the reward versions; symmetry augmentation from scratch listed as a training method (4.1) |
| 10 | Side COM causes the largest drift (6.6 deg/s): randomise lateral COM from the start (playbook 6.4) | not a reward | 4.1 |
| 11 | The 10 Nov leaderboard fall was stairs and sideways-into-step at low speed, never trained (ABLATION_REPORT) | was missing | 4.1: stairs column 5-10 % at low commands, excluded from speed gates; `hip_sidestep` + `kerb_lift` must be tested sideways into 8-10 cm steps |
| 12 | Self-collision at the 3.0 m/s rolling-to-stride switch; stock model hides self-contacts; a term-selector bug penalised wheels; three reward hacks in v2 (playbook, MUJICA doc, v2 log) | was missing | implementation checks (3.10) |
| 13 | Speed follows the rear-thigh stroke amplitude (r = 0.77); front thighs torque-limited 72-74 % of stance; `actuator_saturation` moves work to the rear thighs (Guide §19.1, §20.3) | partly | supports B2: front legs support, rear legs stroke; keep `actuator_saturation`; `coordinated_stroke` front pay limited (3.3) |
| 14 | Leg gait roughly doubles CoT (stride-roll: 0.39 rolling -> 0.66 striding) (analysis_stride_10k) | partly | supports `leg_need` gating and `leg_motion_when_rolling` |
| 15 | Heavy randomisation on a blind policy makes it hedge 25-30 % under the command (twofold_6k, stride_roll.md) | not a reward | 4.1: one robustness ramp at a time, after speed |
| 16 | Grass drag costs -0.26 m/s; add late, Crr <= 0.03, 70-80 % hard-ground episodes; soft ground alone is free (ABLATION_REPORT, playbook 7) | partly | values added to C6 handling (4.1) |
| 17 | Scoring speed against the real target peaked at 6.03 then fell back (ABLATION_REPORT) | missing from the ledger | added to 6.1 |
| 18 | Penalties say what to avoid, not how to go faster; more thrust/contact rewards did not add speed at steady state (playbook 8.7-8.8) | consistent | budget rules (3.9) |
| 19 | Payload-aware standing pose: `stand_still` x15 did not help; `thigh_calf_hold` did (playbook 7, REWARD_TERMS) | yes | `stance_hold` |
| 20 | Knees: ray-cast knee clearance plus thigh/calf ground contact = fall (Skate10) | yes | `knee_height` + termination |
| 21 | 10 cm kerbs exceed the 8.6 cm wheel radius, so the front leg must lift >= 12 cm (grid plan §1.2) | yes | `kerb_lift`; `wheel_placement` must not block the lift (it only limits x) |
| 22 | Physics time step changes drift 1 m -> 12 m; realistic gyro noise is +-0.05; motor strength 0.85-1.0 (battery sag -0.33 m/s per 5 %) (playbook 7) | not a reward | 4.1 |

### 4.1 Things that matter for the rewards but are not reward terms

| Item | Setting | Source |
|---|---|---|
| Left-right symmetry | mirror augmentation from iteration 0 (not on a warm-started policy) | playbook 6.4, R1 collapse |
| Lateral payload COM | +-7 cm from the start (margin +-10 cm later) | playbook 6.4 |
| Stairs / step edges | 3-12 cm steps, 5-10 % of robots, forward -1..1.5 m/s and sideways +-0.5 m/s, excluded from speed gates | playbook 7; leaderboard fall |
| Stops | 8 % stick-release lane at speed; deploy deceleration 3 m/s^2 | ABLATION_REPORT; CG plan 5.6 |
| Grass / mud / pebbles (C6) | soft ground (contact time constant 0.02-0.08 s) any time; rolling drag Crr <= 0.03 on 20-30 % of episodes, added late and only after the n_air gates; pebble height fields as a terrain column | ABLATION_REPORT; playbook 7 |
| Friction | 0.25-1.25 per episode, per-wheel variation (constrained_test: removed push-rolls); evaluate yaw at mu >= 1.0 (X13) | playbook 7; FINAL_AUDIT |
| Robustness order | one ramp at a time, after speed is secure; heavy randomisation from iteration 0 made the policy hedge | Guide lesson 1; twofold_6k |
| Sensors and motors | gyro noise +-0.05 rad/s; motor strength 0.85-1.0; PD +-10 %; delay 0-1 step; physics step checks at 0.0005 / 0.005 / 0.01 s | playbook 7 |
| Moment of inertia at impacts (D3) | log body angular momentum and roll/pitch rate in the 0.6 s after each kerb strike | your point D3 |

## 5. Branch-by-branch digest

How it was read: 12 branches straight from git (`het-implementation`'s object store: every commit and markdown on them up to Nov 11); 5 from the checked-out worktrees on disk; the rest from `FINAL_AUDIT.md`, which was built from those branches' own docs. The full clone's 252 MB pack could not be copied from your computer (transfer time limit), so **kachua, gallop01, constrained_test, ultimate_test and world_execution were not read directly**.

| Branch | When | What was done | Docs read | Reward lessons | Read from |
|---|---|---|---|---|---|
| `early repo: approach/baseline, b0_baseline, hs_speed, teacher_student` | Nov 3-8 | Teammate E2/ATRos baselines; R1 (collapsed: mirror augmentation on a warm start) and R1b (3.21 m/s rolling); B0/B1 rolling baseline model_2700 (3.25 m/s, first submission); BG2 wheel-cap curriculum (sc2499, 5.33 m/s, front-leg stroke); privileged teacher built, never launched | MASTER_PLAN v10, plan/*.md, teacher_student_plan, ultimate-teacher-student, submission_model2700_report, sc2499 MODEL_CARD | falling paid until an alive bonus/fall cost existed (E4); sigma growth under sigma^2 penalties (E5); 'permission is not propulsion' (E2): relaxing anti-lift terms alone gave no gait | worktrees `xterra_old`, `xterra_teacher`, `teammate_snapshot`, `plan/` |
| `main` | Nov 1-24 | Organisers' starter; rolling baseline (Nov 8); run 14 10,100 (Nov 8); later CG 34,900 and gallop01 35,400 merged in (origin/main = gallop01 at the last fetch) | README, CLAUDE.md, IMPLEMENTATION_GUIDE (172 KB), reward_functions.md, MODEL_CARD | the 50-term run-14 reward set (reward_functions.md) | git (to Nov 10) + refs |
| `test/clean` | Nov 10 | Organisers' latest starter with the 'ranked = no fall and no self-collision in any scenario' README | README | baseline penalises flight at all speeds | git |
| `test/grid_curriculum` | Nov 7 | HACL command grid; grid runaway fix; best-policy tracker; skating plan | HIGH_SPEED_LOCOMOTION_IMPLEMENTATION_PLAN, reward_functions (43 KB) | 2.91 m/s at 10 % falls; uncapped `directional_progress` overspeeds; 10 cm jamming: legs must lift >= 12 cm | git |
| `approach/rolling` | Nov 8 | B0/B1 rolling baseline, robustness additions, evaluation tools | MODEL_CARD | 3.25 m/s sustained, 10 kg ok; `leg_cot` keeps legs passive | git |
| `test/2_fold_curriculum` | Nov 8 | Two-fold curriculum (caps + robustness rho), twofold_6k run | docs/twofold_curriculum.md, metrics | 3.17 m/s, legs never stepped: unrelaxed `wheel_air_dwell` + touchdown/GRF/hip penalties made a stride a net loss; heavy DR -> 25-30 % hedging | git |
| `approach/stride-roll` | Nov 8 | Wheel-cap ladder + regime-blended stride rewards | docs/stride_roll.md, analysis_stride_10k | 4.79 m/s at a 6 cmd but gait broke at 6; ladder stalled at 36 rad/s; `diagonal_sync` bug pays flight; no lateral motion; CoT 0.39 -> 0.66 with legs | git |
| `test/2_fold/skater` | Nov 8-9 | Skate runs 1-17; run 14 10,100 submitted (5.78 m/s) | IMPLEMENTATION_GUIDE, reward_functions, MODEL_CARD | kernel widening, `low_speed_linear`, joint-stop/overspeed, `coordinated_stroke`, `heading_hold`: all measured gains; but 53 % no-wheel-down at 7 m/s; stairs halve throughput (run 15); hip mirror no gain (run 16) | git |
| `test/knee_method` | Nov 9 | Run 18: landing window, left-right balance, speed against target | IMPLEMENTATION_GUIDE | 5.92 -> 5.86 m/s, falls 4.4 -> 9.2 %: penalties changed the gait, not the speed | git |
| `test/gait_worthy` | Nov 9 | Run 19 speed-only limit test | IMPLEMENTATION_GUIDE | 6.04 peak; 96 % no-wheel-down at launch; launches broke without the instant-start lane | git |
| `test/sub1_robust` | Nov 10 | Runs 20-22 robustness; one-change tests; playbook | ABLATION_REPORT, RETRAINING_PLAYBOOK | grass -0.26, heading -0.08, stops/commands +0.05 (only clean stops), payload mix/noise/stand free; leaderboard fall = stairs | git |
| `test/heading_hold` | Nov 10-11 | Deploy heading hold (56 -> 2.7 deg at 10 kg); world-frame task from 9,900; drift_check | RETRAINING_PLAYBOOK (46 KB), potential_cause, world_from9900 README | drift is a tolerated yaw bias; heading reward useless while heading is unobservable | git |
| `test/2_fold/gait` | Nov 11-13 | Clean starter + hand-over docs; TwoFold-Gait runs (gait_v2) | CONTEXT, RETRAINING_PLAYBOOK, ABLATION_REPORT | gait_v2 5.04 m/s; 45/84 turn runs self-collided | git (to Nov 11) + FINAL_AUDIT |
| `test/world_execution` | Nov 10 | Organisers' Phase1 baseline, no team run | - | xTerra baseline 5.54 m/s | FINAL_AUDIT only |
| `MUJICA` | Nov 12-13 | P3O + GRU multi-skill policy | docs/MUJICA.md, eval/check.txt | 5.77 m/s, 0 falls flat, stairs stall; `lr_symmetry` makes a bound; stock model hides self-contacts; selector bug | worktree `het-mujika` |
| `kachua` | Nov 13 | SprintV3: COM progress (+4), wheel clearance, mirror augmentation | - | 5.77 m/s, 0 falls; flight-mixed above 3.5 m/s | FINAL_AUDIT only |
| `speed` | Nov 14-16 | SPEED_PLAN rev 5 (27 decisions), never trained ('didn't work') | SPEED_PLAN.md | audit of implementations A and B (keep/avoid lists) | worktree `speed-run` |
| `upcomming_leaderboard` | Nov 13-16 | Skate10 / Skate10P fine-tunes (11,400); 50-frame predictor; measured CG band; CG plan | CG_IMPLEMENTATION_PLAN (63 KB), IMPLEMENTATION_GUIDE, heading_hold_explained | measured CG curves; heading error in wheel slots; knee rules; command clamp fixed the instant-launch fall | worktree `test/latest` |
| `privileged_predictor` | Nov 15-22 | CG-Scratch from 0 to 34,900 (6.07 m/s; ranked 5.41 on Nov 21) | Guide §20 (in cg_implementation) | stride fix (air time 0.4 -> 1.0, lin_vel_z eased) produced the gallop; evaluator noise bug in our own tools | guide + FINAL_AUDIT |
| `ultimate_test` | Nov 16-23 | Evaluation tooling (Terrain.py) | Guide §20.8 | Terrain.py ignores --model; endless obstacles | guide + FINAL_AUDIT |
| `gallop_experiment` | Nov 23 | Gallop terms on 34,900 | REWARDS.md, REWARD_TERMS.md, Guide §21 | wheel window -1.0 cut speed 6.03 -> 4.3; placement did not move at -0.25 | worktree docs |
| `gallop01` | Nov 24 | 500-iteration fine-tune -> 35,400 (6.12-6.22 m/s), rear-drive bound | - | bound-shaped terms (`rear_thigh_drive`, `front_thigh_economy`) | FINAL_AUDIT only |
| `constrained_test` | Nov 25 | Hound-style deploy/ride task | - | B500 5.22 m/s; per-wheel mu removed push-rolls; `stumble_reflex` never fired | FINAL_AUDIT only |
| `cg_implementation` | Nov 23-26 | Clean baseline (25 terms); one-shot v1 -> v2 (live): diagonal gait, CG zones, hip rule | CLEAN_REPO_GUIDE, REWARD_FUNCTION_CATALOG, ONE_SHOT_V2_PLAN/LOG, REWARDS, REWARD_TERMS | v2 hacks (stall, stamping), knee floor fix, jitter fix, sidestep via hips | worktrees `cg_latest`, `fresh`, `xterra_oneshot_v2_gpu` |

## 6. Verification: what the evidence actually is

### 6.1 Measured interventions (the closest thing we have to ablations)

| Change | Before -> after | Source |
|---|---|---|
| `track_ang_vel_z_lin` added (linear yaw kernel) | turning 0 -> +-0.98 rad/s at +-1 command | REWARD_TERMS |
| yaw / sideways kernels widened (run 5) | turning at 0.5 cmd 0.11 -> ~0.30 rad/s; sideways stayed 0 | Guide §9 run 5 |
| hip/leg penalties relaxed under sideways cmds (run 6) | sideways 0.00 -> 0.39-0.46 m/s | Guide §9 run 6 |
| `low_speed_linear` 1 -> 4, `track_std_k` 0.4 -> 0.25 (runs 8-11) | 1-5 m/s cmds reached 0.85/1.74/2.20/3.59/4.24 -> 0.89/1.85/2.73/3.78/4.60; top 5.12 -> 5.23 | Guide §9 run 11 |
| `joint_stop_proximity`, overspeed terms (run 8) | calf time near stop 12-20 % -> 3 % | Guide §9, REWARD_TERMS |
| `heading_hold` + reference-heading goal (runs 8, 12) | 6 m/s drift 9-22 m -> 2.2-4.8 m | Guide §9 run 12 |
| `thigh_stroke` (run 9) | top speed flat 5.03 -> 4.99, paid knee/thigh antagonism | Guide §9 run 9 |
| `coordinated_stroke` replaces it (run 10) | 5.03 -> 5.12 m/s | Guide §9 run 10 |
| `coordinated_stroke` gated on body speed (run 12) | stroke share 0.01 -> 0.13; 5.32 m/s | Guide §9 run 12 |
| `stance_width` added (run 4) | legs closing in until rollover -> fixed | Guide §9 runs 3-4 |
| `stride_air_time` 0.4 -> 1.0 (PP at 11,000) | 34,900: 6.07 m/s, gait called 'galloping' | FINAL_AUDIT, Guide §20.8 |
| speed-relaxed anti-air terms (Skater lineage) | 53 % of time with no wheel down at 7 m/s | Guide §9 run 14 |
| `neighbor_swing` speed-gated fade (G01) | 6.22 -> 5.97 m/s, reverted | FINAL_AUDIT |
| `wheel_fore_aft_range` -1.0 | speed 6.03 -> ~4.3 m/s, falls x8 | REWARDS.md 7.2 |
| `landing_window` (run 21) | landing 19.6 -> 23.1 cm worse, more kerb falls | SPEED_PLAN X6 |
| `ground_rolling_drag` event (S1R) | -0.26 m/s, contact made costly, flight free | FINAL_AUDIT |
| `knee_height` -2 -> -8 (v2) | front knee p01 16.9 -> 19.0 cm | ONE_SHOT_V2_LOG |
| `action_rate` -0.06 -> -0.3 (v2) | spot-turn leg jitter 6.7 -> 4.6 deg RMS | ONE_SHOT_V2_LOG |
| `track_lin_vel_y` tighter + weight 3, `hip_sidestep` (v2) | MuJoCo sideways ratio 0.09 -> 0.78; 0.4 cmd -> 0.36 m/s | ONE_SHOT_V2_LOG |
| `diagonal_gait` with stall in `leg_need` (v2 run 1) | robot stopped driving; stepping in place paid 7.5/ep | ONE_SHOT_V2_LOG |
| wheel rolling friction 0.01 switched on (live) | flight 0.05 -> 0.19; diagonal 0.62 -> 0.18 | FINAL_AUDIT |
| one-change tests at 400 its (S1R): grass drag / heading / stops+commands / payload mix / sensor noise / stand | -0.26 / -0.08 / +0.05 (only clean stops) / ~0 / ~0 / ~0 m/s | ABLATION_REPORT |
| speed scored against the real target (run 22) | peaked 6.03 m/s, then fell back | ABLATION_REPORT |
| `stand_still` x15 for payload standing | no improvement; `thigh_calf_hold` fixed it | RETRAINING_PLAYBOOK 7 |
| hip-mirror penalty + mirror loss 0.02 (run 16) | no measurable drift gain | RETRAINING_PLAYBOOK 6.2 |
| mirror augmentation on a warm-started policy (R1) | collapsed, 84 % falls | MASTER_PLAN |
| CG band in speed and yaw (Skate10P) | over-constrained; replaced by a speed-only band | CG plan §5 |
| forward-speed rewards vs others at the 5 m/s plateau (CG-Scratch) | +1.5 vs +7 per episode; stride penalties -1.8 | Guide §20.3 |
| leg gait vs rolling (stride-roll) | cost of transport 0.39 -> 0.66 | analysis_stride_10k |

### 6.2 Measured reward shares, TwoFold 6K run (last 10 %)

Positive total 4.45, negative total -2.76 per episode. Share = |term| / sum of |all terms|.

| Term | Per episode | Share |
|---|---|---|
| `directional_progress` | +1.314 | 18.2 % |
| `track_ang_vel_z_lin` | +0.822 | 11.4 % |
| `track_lin_vel_x` | +0.669 | 9.3 % |
| `track_lin_vel_y` | +0.494 | 6.9 % |
| `smoothness` | -0.448 | 6.2 % |
| `base_height` | -0.407 | 5.6 % |
| `action_rate` | -0.381 | 5.3 % |
| `track_ang_vel_z` | +0.372 | 5.2 % |
| `track_lin_vel_y_lin` | +0.280 | 3.9 % |
| `cost_of_transport` | -0.273 | 3.8 % |
| `track_lin_vel_x_lin` | +0.254 | 3.5 % |
| `track_avg_lin_vel_xy` | +0.244 | 3.4 % |
| `joint_pos_penalty` | -0.238 | 3.3 % |
| `joint_deviation_hip` | -0.176 | 2.4 % |
| `wheel_action_smoothness` | -0.129 | 1.8 % |
| `soft_landing` | -0.128 | 1.8 % |
| `wheel_action_rate` | -0.104 | 1.4 % |
| `wheel_contact_cycles` | -0.085 | 1.2 % |
| `lin_vel_z` | -0.074 | 1.0 % |
| `off_direction` | -0.057 | 0.8 % |
| `flat_orientation` | -0.051 | 0.7 % |
| `wheel_air_dwell` | -0.046 | 0.6 % |
| `no_command_motion` | -0.044 | 0.6 % |
| `ground_reaction_force_moving` | -0.041 | 0.6 % |
| `ang_vel_xy` | -0.039 | 0.5 % |
| `joint_torques` | -0.017 | 0.2 % |
| `fall` | -0.011 | 0.2 % |
| `stand_still` | -0.011 | 0.2 % |
| `self_collision` | -0.004 | 0.1 % |

Reading it: a near-zero **positive** term is not shaping anything (e.g. `low_speed_precision`, `diagonal_stroke`, `leg_utility_swing` at 37,100). A near-zero **penalty** can be a working guard rail (`self_collision`, `fall`): those were not marked down for being small.

### 6.3 Limits of this verification

- No per-term ablation runs exist. Most [M] rows are before/after comparisons inside resumed runs, often with several changes bundled; those got E = +1, not +3.
- Per-term time series (to correlate each term with speed or falls) are only on the HPC / workstation TensorBoard files, not in the local folder; only the 6K summary was usable here.
- Branches `kachua`, `gallop01`, `constrained_test`, `ultimate_test`, `world_execution` were not read from git (the full pack could not be transferred); they are covered through FINAL_AUDIT and the cg_implementation guide. `test/2_fold/gait` and `main` were read to Nov 11 / Nov 10 plus their later docs.
- The live run's `reward_weights.py` could not be read directly (folder nesting limit); live weights come from FINAL_AUDIT (2026-11-26).
- Scores are judgement applied to evidence, not measurements. Two disagreements with FINAL_AUDIT are deliberate: `stride_air_time` and `swing_clearance` are **dropped** here rather than gated, because their documented effect is paying for flight and `diagonal_gait` / `kerb_lift` already pay the stepping we want.
- The v3 terms (section 3) are designs, not results. REQUIRED and new terms have no evidence yet. In the first v3 run, check: zone-1 occupancy (target >= 90 % of moving robots), hip abduction p99 (< 10 deg outside sideways commands), front-wheel contact x distribution (>= hip - 2 cm), flight share at speed (< 2 %), top speed against v2's 4.21 m/s, and kerb success.
- Zone weights (3, 30, cap 180) are carried over from v2, where they held 99.3 % of robots inside 8 cm; the geometry is from `dhav1w.xml` (teammate copy, byte-identical size to the other repo copies).
- To actually verify the core set: run 3 seeds x >= 1,500 iterations of the v2 task with and without each KEEP-FIX change (SPEED_PLAN X29 rule), judged in MuJoCo on top speed, flight share, diagonal share and the deployability gate.

## 7. Full scorecard

Columns: R / E / C / G as in section 1; **Now** = score as implemented; **Fix** = score after the stated fix.

### Tracking

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `track_lin_vel_x` | all | +1 ... +2 (live +2) | yes | X11 | 3 | +2 | +0 | +0 | 5 | - | **KEEP** | [M] run 11: std_k 0.4->0.25 tightened accuracy, no speed loss; [S] 9.3 % of \|reward\| (6K), +0.52/ep (37,100); [A] dead above 1 m/s at std_max 0.25 (P1, fixed later) | keep |
| `track_lin_vel_x_lin` | all P1-derived | +0.3 |  |  | 3 | +0 | -1 | +0 | 2 | - | **MERGE** | [S] +0.24/ep; [A] scale 5 makes it flat in the baseline; duplicate of low_speed_linear | use `low_speed_linear` |
| `track_lin_vel_x_filtered` | SK KM G UL PP GE | +0.5 |  |  | 2 | +1 | +0 | -1 | 2 | - | **OPTIONAL** | [S] +0.33/ep; [A] built so stroke/flight oscillation is not punished (parts disagree on gallop risk) | only if a symptom calls for it |
| `track_avg_lin_vel_xy` | P1-derived G UL PP GE | +0.5 |  |  | 2 | +1 | -1 | +0 | 2 | - | **MERGE** | [S] 3.4 % (6K); [A] P1 EMA resets on every command change | use `track_lin_vel_x_filtered` |
| `low_speed_linear` | SK KM GW S1R HH KA G UL PP GE LIVE | +1 -> +4 (live +4) | yes |  | 3 | +3 | -1 | +0 | 5 | 6 | **KEEP-FIX** | [M] run 8/9/11: commands 1-5 m/s reached 0.85/1.74/2.20/3.59/4.24 -> 0.89/1.85/2.73/3.78/4.60, top speed 5.12 -> 5.23; [A] live: 1 m/s floor pays 70 % for standing at cmd 0.3, not yaw-gated | width floor 1.0 -> 0.5 m/s; gate off during spot turns |
| `low_speed_precision` | SK KM G UL GE | +0.5 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [S] +0.04-0.06/ep: too narrow to earn | use `low_speed_linear` |
| `speed_beyond_rolling` | SK KM GW KA G UL PP GE LIVE | +1 -> +5 (live +2) | yes |  | 3 | +2 | +0 | -1 | 4 | 5 | **KEEP-FIX** | [M] run 4/6 added and raised: top speed 4.80 -> 4.97 -> 4.92 (bundled); [S] +0.44/ep (37,100), live raw 0.05; [A] above 3.44 m/s only legs can earn it, flight included | pay only when n_air <= 2; v_roll 3.0 once rolling friction is on |
| `com_forward_progress` | KA UL PP GE G01 | +1 ... +4 |  |  | 2 | +1 | +0 | +0 | 3 | - | **OPTIONAL** | [S] +1.26/ep (37,100); [A] COM-based, cannot be inflated by trunk surge; no isolated test | only if a symptom calls for it |
| `com_off_direction` | KA UL PP GE G01 | -0.5 ... -1 |  |  | 2 | +1 | +0 | +0 | 3 | - | **OPTIONAL** | [S] -0.07/ep; partner of com_forward_progress | only if a symptom calls for it |
| `directional_progress` | all P1-derived | +1 |  |  | 2 | +1 | -1 | +0 | 2 | - | **MERGE** | [S] largest term in 6K (18 %); [M] uncapped versions overspeed (2.0 -> 2.40, 2.5 -> 3.25 m/s) | use `com_forward_progress` |
| `off_direction` | all P1-derived | -0.5 |  |  | 2 | +1 | -1 | +0 | 2 | - | **MERGE** | [S] -0.06/ep; [A] returns 0 until directional_progress sets the direction (order bug) | use `com_off_direction` |
| `heading_hold` | SK KM S1R HH KA UL PP GE G01 LIVE | -1 -> -5 (live -5) | yes |  | 3 | +2 | -1 | +0 | 4 | 5 | **KEEP-FIX** | [M] run 8/12: 6 m/s drift 9-22 m -> 2.2-4.8 m; [A] live F2: saturates at 0.5 rad in under-tracked turns, then no gradient; [M] as a reward alone (runs 8-22, -1 to -5) it fixed low-speed drift but not high-speed payload drift while heading was unobservable; since Skate10 the heading error is fed to the actor through the wheel slots | active only for abs(cmd_wz) < 0.1, or leaky reference tau = 1 s |
| `straight_line_bias` | SK KM S1R KA UL PP GE | +1.5 ... +4 |  |  | 2 | +1 | +0 | +0 | 3 | - | **MERGE** | [M] run 14 (bundled with 3 changes); [A] KM version earned by going slower (fixed by speed gate); same job as the narrow yaw-bias term | use `straight_yaw_bias (was straight_yaw_rate)` |
| `straight_yaw_bias (was straight_yaw_rate)` | G | +2.5 |  | X11 U9 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [M] drift cause measured on 10,100: the yaw kernel (0.3-0.8 rad/s wide) charges a 0.04 rad/s bias only ~2 %, so training never removed it; 10 kg -> 2.5 deg/s at 7 m/s, side COM -> 6.6 deg/s (RETRAINING_PLAYBOOK 6.1); playbook 6.4 item 2 prescribes exactly this term; [A] G version pays from half the commanded speed, so slowing down can earn it | narrow (~0.05 rad/s) kernel on yaw rate filtered over 1 s, only when cmd_wz = 0, paid in full only within 15 % of the commanded speed |
| `segment_position_goal` | SK KM G UL PP GE | +2 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [S] +0.08/ep, earns nothing | remove |
| `position_progress` | SK KM UL PP GE | +0.5 |  |  | 1 | -1 | +0 | +0 | 0 | - | **DROP** | [S] -0.17/ep: robot falls behind, term is a net cost | remove |
| `position_stall` | SK KM G UL PP GE | -1 |  |  | 1 | +1 | +0 | +0 | 2 | - | **OPTIONAL** | [S] ~0/ep (guard rail); [A] cheap anti-stall for from-scratch training | only if a symptom calls for it |
| `track_lin_vel_y` | all (not G/HH) | +1 -> +3 (live +3) | yes | X11 | 3 | +3 | +0 | +0 | 6 | - | **KEEP** | [M] run 5: widening alone left sideways at 0; v2: tolerance 0.3 -> 0.08-0.15 + weight 3 ended 'stand still earns 37 %'; sideways ratio 0.09 -> 0.78 with hip_sidestep. [A] F5 (unverified): tight sigma may charge turn sideslip - measure | keep |
| `track_lin_vel_y_lin` | P1-derived | +0.3 ... +1.2 |  |  | 3 | +1 | -1 | +0 | 3 | - | **MERGE** | [S] +0.28 (6K) / +1.04 (37,100); [A] 2.5 m/s scale makes drift cheap | use `track_lin_vel_y` |
| `track_ang_vel_z` | all | +1 ... +3 (live +3) | yes | X11 | 3 | +2 | -1 | +0 | 4 | 5 | **KEEP-FIX** | [M] run 4->5: sigma <= 0.25 gave turning 0-0.2 rad/s; widening -> 0.11 -> 0.30; [A] live F1: sigma_max 0.4 pays 0.001 at 2 rad/s, ratio 0.45 | relative sigma: std_max 0.4 -> 0.8 |
| `track_ang_vel_z_lin` | 2F SK KM KA G UL PP GE LIVE | +1 -> +3 (live +3) | yes | X11 | 3 | +3 | -1 | +0 | 5 | 6 | **KEEP-FIX** | [M] alone took turning 0 -> +-0.98 at +-1 rad/s; [S] largest reward +2.13/ep (37,100); [A] live F1: width 0.4 -> zero gradient beyond 0.4 rad/s error | width max(0.3, 0.6 abs(cmd_wz)) |
| `track_ang_vel_z_exp / track_lin_vel_*_exp / _progress (CT)` | CT | +2 ... +3 |  |  | 3 | +0 | -1 | +0 | 2 | - | **MERGE** | [A] fixed sigma 0.5: no gradient beyond ~1 m/s error; gait-agnostic up to 5.5 | use `track_lin_vel_x / track_lin_vel_y / track_ang_vel_z` |
| `track_lin_vel_world / _world_lin` | HH G | +1 / +2.5 |  |  | 2 | +0 | +0 | +0 | 2 | - | **OPTIONAL** | [M] world_from9900 (1,000 its): top-speed falls 0.18 -> 0.03 but network-alone drift still 9.5-50 deg, because heading was not observable then; [A] it now is (heading error in the wheel slots since Skate10), so world-frame tracking is consistent again; never evaluated long | only if a symptom calls for it |
| `world_heading_drift / world_pos_drift / world_vel_drift` | G | -1.5 ... -2.5 |  |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [A] uses hh_active, may be 0 when heading_hold is off | remove (job covered by `heading_hold`) |
| `MUJICA tracking set (cross_track, heading_drift, lateral_vel_error, yaw_rate_error, track_lin_vel_xy, forward_progress)` | MJ | various |  |  | 2 | +1 | +0 | +0 | 3 | - | **MERGE** | [M] MUJICA stroke4: 5.77 m/s, 0 falls flat, yaw ~1.1 at 1 rad/s; terms never isolated | use `kept tracking terms` |
| `excess_speed` | MJ | +1.5 |  |  | 3 | +0 | +0 | -1 | 2 | - | **MERGE** | [A] pays speed past 3 m/s, gait-agnostic | use `speed_beyond_rolling` |
| `speed_linear` | SR | 0 -> +1.5 |  |  | 3 | +0 | +0 | -1 | 2 | - | **MERGE** | [M] stride-roll: 4.79 m/s at 6 cmd, gait broke down at 6 m/s | use `low_speed_linear` |
| `stopping_speed` | S1R KA G | -1 |  | X12 Q1 | 3 | +2 | +0 | +0 | 5 | - | **KEEP** | [M] one-change test from 10,100 (ABLATION_REPORT, sub1_robust): stick releases + stopping reward + sudden commands = +0.05 m/s and the ONLY setting that stopped cleanly from 7 m/s at 0 and 10 kg (3.0 / 2.0 m); every other test fell in at least one stop-from-speed check. Doubt session: the driver stops the robot manually; 95 % of head-on falls in the CG sweep happened at a stop | keep |
| `hip_sidestep` | LIVE | +1 | yes | X11 | 3 | +3 | +0 | +0 | 6 | - | **KEEP** | [M] v2: per-episode 0.22 -> 0.41; MuJoCo sideways ratio 0.09 (it 1800) -> 0.78 (it 2400); 0.4 m/s cmd -> 0.36 m/s | keep |
| `sideways_swing` | v2 (replaced) | +1 |  |  | 3 | +0 | +0 | +0 | 3 | - | **MERGE** | [S] +0.06/ep, replaced after ~200 its | use `hip_sidestep` |

### Gait and contact timing

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `wheel_air_dwell` | all (relaxed in most) | -1 (live -1) | yes |  | 3 | +2 | +0 | -1 | 4 | 6 | **KEEP-FIX** | [M] unrelaxed: every early run plateaued at the wheel limit with idle legs (E2); relaxed at speed: 51-53 % no-wheel-down at 7 m/s (run 14); [A] live x(1-leg_need) = 0 exactly where flight appears | apply the (1-leg_need) relaxation only while <= 2 wheels are up |
| `wheel_contact_cycles` | P1-derived | -0.005 |  |  | 2 | +1 | +0 | -1 | 2 | - | **OPTIONAL** | [S] 1.2 % (6K); [A] closes the micro-hop loophole, but per-touchdown cost makes fewer, longer flights cheaper | only if a symptom calls for it |
| `gait_pattern` | LIVE | -1.5 | yes | C1 U9 X19 | 3 | +2 | +0 | +1 | 6 | - | **KEEP** | [S] main anti-gallop term; live flight 4.4 %; [A] saturates at -1.5 in the friction test because lift-paying terms offset it | keep |
| `diagonal_gait` | LIVE | +1 | yes | C1 U9 | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [M] v2 run 1 hack (stall -> stepping in place, 7.5/ep) and stamping-in-place hack, both fixed; diagonal share 42 % -> 60 %; friction test 0.62 -> 0.18 | keep |
| `diagonal_pair_gait` | CT | +1.2 |  |  | 3 | +0 | -1 | +0 | 2 | - | **MERGE** | [A] reads contacts in sensor order without reorder (unverified) | use `diagonal_gait` |
| `diagonal_stroke` | SK KM S1R HH G UL PP GE G01 | +0.2 / +0.4 |  |  | 2 | +0 | +0 | -1 | 1 | - | **DROP** | [S] +0.014/ep, never earned | remove |
| `diagonal_alternation` | SR | 0 / +0.5 |  |  | 2 | -1 | -1 | -2 | -2 | - | **DROP** | [A] four-wheel rolling scores 0, so it pays lifting wheels | remove |
| `diagonal_sync` | SR | 0 / +0.5 |  |  | 2 | -1 | -2 | -2 | -3 | - | **DROP** | [A] bug: all four airborne scores 1.0 (pays pronk/flight) | remove |
| `air_time_variance / feet_air_time_variance` | G CT | -0.8 / -1 |  |  | 2 | +0 | -1 | +1 | 2 | - | **MERGE** | [A] all-four flight has zero variance (not penalised) | use `gait_pattern` |
| `feet_air_time_step` | CT | +1 |  |  | 2 | +0 | -1 | -1 | 0 | - | **DROP** | [A] no flight check (low-speed gated) | remove |
| `gait_lr_balance` | G | -2 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [N] | remove |
| `landing_window` | KM S1R | -1 / -2 |  |  | 1 | -2 | -1 | +0 | -2 | - | **DROP** | [M] run 21: landing position worse 19.6 -> 23.1 cm, kerb falls up | remove |
| `leg_utility_swing` | SK KM S1R HH G UL PP GE G01 | +0.5 |  |  | 1 | +0 | -1 | -2 | -2 | - | **DROP** | [S] +0.04/ep (inert); [A] airborne leg up to +1, no limit on legs up | remove |
| `low_speed_step` | MJ | +1 |  |  | 2 | +0 | -1 | -1 | 0 | - | **DROP** | [A] stepping_needed includes any lateral cmd and any stall (same pattern as the v2 stall hack) | remove (job covered by `hip_sidestep / kerb_lift`) |
| `lr_symmetry` | MJ | -1 |  |  | 1 | -2 | +0 | -2 | -3 | - | **DROP** | [M] MUJICA doc: 'at speed this makes the stroke a bound' | remove |
| `neighbor_swing` | SK KM S1R HH G UL PP GE G01 | -0.5 |  |  | 2 | +1 | -1 | +1 | 3 | - | **MERGE** | [S] -0.40/ep (active); [M] gated fade cut speed 6.22 -> 5.97; [A] full flight costs only -2/s vs +5 stroke | use `gait_pattern` |
| `soft_landing` | all P1-derived | -0.002 ... -0.006 |  | X9 | 2 | +1 | +0 | +1 | 4 | - | **KEEP** | [S] -0.68/ep (37,100), 1.8 % (6K); [M] 500 N clamp removed 2,777 N spikes; [A] anti-flight; speed-relaxed variant (SK) must not be used | keep |
| `touchdown_impact` | GE | -0.5 |  |  | 2 | +0 | +0 | +1 | 3 | - | **MERGE** | [S] -0.03/ep | use `soft_landing` |
| `stance_balance` | KM S1R | -2 |  |  | 1 | -1 | -1 | -1 | -2 | - | **DROP** | [A] indifferent to absolute duty; turned off in S1R | remove |
| `stance_contact_when_still` | G | -0.5 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [N] | use `stance_hold` |
| `stride_air_time` | SK KM S1R HH KA MJ G UL PP GE G01 LIVE | +0.25 -> +1 (live +1) | yes |  | 2 | -2 | -2 | -2 | -4 | -1 | **DROP** | [M] PP raised 0.4 -> 1.0 -> 34,900 'galloping' (Guide 20.8); run 14 lowered it to get more ground time; [A] no flight check, /dt pays up to 15 per touchdown | remove |
| `swing_clearance` | LIVE | +0.3 -> +2 | yes |  | 2 | +0 | -1 | -2 | -1 | 1 | **DROP** | [A] pays every airborne wheel at speed or in turns: 4 up = +8/s, cancels gait_pattern's -7.5/s; kerb success 54 -> 60 % not attributable | remove (job covered by `kerb_lift`) |
| `swing_time_band` | SR | 0 / +0.3 |  |  | 2 | +0 | +0 | -2 | 0 | - | **DROP** | [A] pays 4-5 Hz strides regardless of flight | remove |
| `touchdown_slip` | SK KM S1R HH G UL PP GE G01 | -0.02 |  |  | 1 | -1 | +0 | -1 | -1 | - | **DROP** | [M] run 1: grew fastest (-0.10 -> -0.32), punished terrain bounces and lifts; [A] per-landing cost favours fewer, longer strides | remove |
| `touchdown_speed_match` | SR | 0 / -0.2 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [N] | remove |
| `wheel_air_low_speed` | MJ | -0.5 |  |  | 2 | +0 | +0 | -2 | 0 | - | **DROP** | [A] anti-lift switched off above 3 m/s | remove (job covered by `wheel_air_dwell`) |

### Leg stroke / propulsion

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `coordinated_stroke (grounded form)` | SK KM S1R HH KA G UL PP GE LIVE | +0.6 -> +5 (live +5) | yes | B2 | 3 | +2 | +0 | +0 | 5 | 5 | **KEEP-FIX** | [M] run 10: 5.03 -> 5.12 m/s; run 12 body-speed gate: share 0.01 -> 0.13, 5.32 m/s; run 14 (bundled) 5.78; [A] live raw 0.004 (nearly dead); a front-leg stroke sweeps the front wheel behind the hip, which wheel_placement now forbids | pay front legs only while the front wheel is inside its placement window; rear legs unchanged; body ramp (3.0, 3.6) under rolling friction |
| `coordinated_stroke_thigh / rear_thigh_drive / front_thigh_economy` | G01 | +5 / +5 / -1 |  |  | 2 | -2 | +0 | -2 | -2 | - | **DROP** | [M] shaped the 35,400 rear-drive bound (6.12-6.22 m/s, banned gait) | remove |
| `leg_cot` | rolling B1 | -1 |  |  | 2 | +0 | +0 | +1 | 3 | - | **MERGE** | [M] B1 rolled at 3.25 m/s with passive legs (not isolated) | use `cost_of_transport` |
| `leg_speed_contribution` | SR | 0 / +1 |  |  | 2 | +0 | -1 | -2 | -1 | - | **DROP** | [A] also earned by braking or skidding stance wheels | remove |
| `long_slip` | rolling | -0.02 / -0.1 |  |  | 2 | +1 | +0 | -1 | 2 | - | **OPTIONAL** | [M] R1b/B1: rolling at 3.21 m/s nearly slip-free (shaper, not driver); [A] airborne wheels free | only if a symptom calls for it |
| `stance_leg_push` | SK KM UL PP GE G01 | +0.3 / +0.6 |  |  | 3 | +0 | -1 | -1 | 1 | - | **DROP** | [S] +0.019/ep; [A] wheel-speed gate wrong (34-40 rad/s) | remove (job covered by `coordinated_stroke`) |
| `stance_slip` | SR | -0.1 / -1 |  |  | 2 | +0 | -1 | -1 | 0 | - | **DROP** | [A] contact-only cost: flight is free | remove |
| `stance_sweep` | SR MJ | +0.5 / +1.5 |  |  | 2 | +0 | -1 | -2 | -1 | - | **DROP** | [A] MJ swing weight pays airborne forward swing | remove |
| `stroke (G2)` | rolling G2 | +0.1 |  |  | 2 | +0 | +0 | -2 | 0 | - | **DROP** | [N] never trained | remove |
| `stroke_headroom` | CT | +0.7 |  |  | 2 | +0 | -1 | -2 | -1 | - | **DROP** | [A] one grounded wheel earns full value: lifting the other three is free | remove |
| `thigh_stroke` | SK KM (disabled) | +0.5 |  |  | 3 | -1 | -1 | +0 | 1 | - | **DROP** | [M] run 9: paid thigh/knee antagonism, top speed flat 5.03 -> 4.99 | remove |
| `wheel_nominal_velocity` | G | +0.8 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [N] | remove |

### Posture / height / CG

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `flat_orientation (with lean target)` | all | -2 / -2.5 (live -2.5) | yes | A2 A4 X4 | 3 | +2 | -1 | +0 | 4 | 5 | **KEEP-FIX** | [A] lean target is the main anti-rollover lever (0.25 rad bank raises the 0 kg limit 5.5 -> 9.3 m/s^2); live F6: lean target disagrees with the bank terms; xTerra: no leaning in sideways motion | bank target atan(0.9 v_x w_z / g), max 0.25 rad, from measured v_x w_z only (zero for pure sideways); the only bank term |
| `bank_into_turn` | LIVE | +1.5 | yes |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [A] F6: pays leaning without turning | remove (job covered by `flat_orientation`) |
| `bank_error` | LIVE | -0.2 | yes |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [A] on in spot turns (target 0, charges wobble); saturates at 0.1 rad | remove (job covered by `flat_orientation`) |
| `base_height` | all except GW CT LIVE | -5 / -15 |  |  | 2 | +1 | -1 | +0 | 2 | - | **MERGE** | [S] 5.6 % (6K); [A] world z, wrong on slopes/drops/stairs | use `cg_height_band` |
| `base_height_deadband` | CT | -100 |  |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [A] ground = mean ray hits, jumps at box edges | remove (job covered by `cg_height_band`) |
| `base_height_standing` | GE | -0.5 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [S] -0.009/ep | use `stance_hold` |
| `height_band / tilt_beyond` | rolling G2 | -5 / -2.5 |  |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [N] untrained; +-8 cm and +-25 deg free | remove (job covered by `cg_height_band / flat_orientation`) |
| `cg_band_inside` | UL PP GE G01 | +0.5 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [S] inside the band 98 % of the time: a second alive bonus | remove |
| `cg_band_violation` | UL PP GE G01 | -0.5 / -1 |  |  | 3 | +1 | -1 | +0 | 3 | - | **MERGE** | [M] crouch to 0.26 m at speed under it, fixed by raising the floor; [A] crouch cost cut 4x at speed | use `cg_height_band` |
| `cg_height_band (was cg_height_limits)` | LIVE | two curves: 0 at h_safe(v) -> -1 at h_limit(v), quadratic beyond; +0.5 inside (A/B) | yes | A3 A6 A7 A8 U2 U3 X1 X2 | 3 | +2 | -1 | +0 | 4 | 5 | **KEEP-FIX** | [M] 11,400 sweep (upcomming_leaderboard, 14 Nov): 92,160 turning sims + 566,386 10 cm bar crossings; with the 3 m/s^2 deploy turn cap the 10 %-fall CG is ~0.48 m at every speed 1-6.5 m/s (0.51 crawling); no fall ever came from a low CG (0.21 m survived); a band in v AND yaw rate over-constrained the robot, so the band is a function of v only. [A] v2's fixed ceiling around h0 ignores payload (10 kg at +14 cm: stance CG 0.354 -> 0.440 m) | upper = min(h_safe(v) from the measured, live-updated table, h0 + 4 cm); penalty 0 at h_safe, 1 at h_limit, quadratic beyond; lower = h0 - delta, delta calibrated in [3, 8] cm; hard floor max(0.24 m, h0 - 8 cm) -> termination; turns harder than 3 m/s^2 left to tip_margin_lateral; inside reward constant vs proportional A/B |
| `cg_circle / cg_rate / cg_outside` | CT | -1 / -1 / -10 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [N] | use `cg_xy_zone_penalty` |
| `cg_over_contacts` | G01 | -2 |  |  | 2 | +0 | -1 | -1 | 0 | - | **DROP** | [A] no rule in flight (made to fit the 34,900 gallop) | remove |
| `cg_vertical` | LIVE | -4 | yes | C2 X3 | 3 | +1 | -1 | -2 | 1 | 4 | **KEEP-FIX** | [S] largest live penalty (9.3 %); [A] F3: any airborne wheel halves the whole penalty; F4 kerb reference step (unverified) | ease only when exactly one diagonal pair is airborne |
| `cg_xy_zone_penalty (was cg_zone_penalty)` | LIVE | zone 2 linear to -3; zone 3 -3(1+(e/2cm)^2); zone 4 +30(1+(e/2cm)^2), cap -180 | yes | B4 C4 D1 D2 U4 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [S] v2: >= 99.3 % of moving robots inside 8 cm; [A] zones are 5/8 cm circles, not the specified 7 cm circle -> trunk projection -> contact quadrilateral | zones: 7 cm circle, then projected trunk box (linear), then wheel quadrilateral (quadratic), outside quad (quadratic x10) |
| `cg_xy_zone_reward (was cg_zone_reward)` | LIVE | +1 constant, or +1.5(1 - d/7 cm) proportional | yes | A6 C4 U4 | 3 | +0 | -1 | +0 | 2 | 3 | **REQUIRED-FIX** | [S] 94 % occupancy: the constant form is effectively an alive bonus with a 1.0 step at the circle edge; [A] the proportional form has a gradient inside the circle and is continuous at 7 cm | run the constant and proportional forms as an A/B (prof point 6); weight +1, not +2 |
| `hip_posture` | LIVE | -1 (0 -> -3 /s per hip) | yes | A9 A10 C3 D1 D2 U5 X6 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [M] v2: hips p99 0.14-0.25 rad; relaxing for sideways commands preceded sidestepping (bundled); [A] relaxation keyed to the old 5-8 cm CG band, not the specified zones | free 0-6 deg, linear to -3 /s at 24 deg; x (1 - hip_need), hip_need = max(vy command, push window, CG zone need: 0 in circle, ramps across trunk band, 1 outside trunk) |
| `hip_limit` | LIVE | -1 | yes | A9 X6 | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [S] does not bind (p99 19.8 deg < 24 deg): guard rail | keep |
| `hip_excess` | PP GE G01 | -2 |  |  | 3 | +2 | +0 | +0 | 5 | - | **MERGE** | [M] hip forced to 0.73 rad despite the action clip -> added; [S] -0.11/ep | use `hip_limit` |
| `hip_range` | G | -5 |  |  | 3 | +0 | +0 | +0 | 3 | - | **MERGE** | [N] | use `hip_limit` |
| `joint_deviation_hip` | all except LIVE | -0.1 ... -0.4 |  |  | 3 | +1 | +0 | +0 | 4 | - | **MERGE** | [S] 2.4 % (6K); [M] relaxed only by forward speed it blocked sidestepping (run 5) | use `hip_posture` |
| `joint_pos_penalty` | all except GW LIVE | -0.5 / -1 |  |  | 2 | +1 | +0 | -1 | 2 | - | **MERGE** | [S] 3.3 % (6K); [A] relaxed 80 % at speed in most lineages | use `stance_hold / hip_posture` |
| `joint_mirror` | CT | -0.05 |  |  | 2 | +0 | +0 | +1 | 3 | - | **OPTIONAL** | [N] diagonal-symmetry prior; could also restrict gait | only if a symptom calls for it |
| `knee_height` | LIVE | -2 -> -8 | yes | A5 X1 | 3 | +3 | +0 | +0 | 6 | - | **KEEP** | [M] v2: weight -2 -> -8, front knee p01 16.9 -> 19.0 cm | keep |
| `knee_clearance` | UL PP GE G01 | -3 / -5 |  |  | 3 | +1 | +0 | +0 | 4 | - | **MERGE** | [S] -0.005/ep (guard) | use `knee_height` |
| `front_thigh_above_parallel` | LIVE | -2 | yes | B3 | 3 | +0 | +0 | +0 | 3 | - | **REQUIRED** | [S] never fires: a guard rail on a hard rule the professor asked for (front thigh never above the trunk line) | keep (required; untested) |
| `load_transfer / load_lr_balance` | UL PP GE G01 / G | -0.5 ... -1.5 |  |  | 2 | +1 | -1 | -1 | 1 | - | **DROP** | [S] -0.14/ep; [A] gated off with < 3 wheels down | remove (job covered by `tip_margin_lateral`) |
| `stance_hold` | LIVE | -0.5 | yes | X12 | 3 | +2 | +0 | +0 | 5 | - | **KEEP** | [M] predecessor thigh_calf_hold fixed the 10 kg sag (knee 0.198 -> 0.24-0.30 m); v2 stands still in MuJoCo | keep |
| `thigh_calf_hold` | GE | -0.5 |  |  | 3 | +2 | +0 | +0 | 5 | - | **MERGE** | [M] see stance_hold; [S] largest penalty -1.26/ep at 37,100 | use `stance_hold` |
| `stand_still / rolling_stance / zero_command_stance` | P1-derived CT / MJ | -0.5 ... -2 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [S] -0.004/ep | use `stance_hold` |
| `stance_width` | SK KM KA G UL PP GE LIVE | -1 (KA -4) | yes | A12 | 3 | +3 | +0 | +0 | 6 | - | **MERGE** | [M] run 3: legs closed in until rollover; run 4 added it -> fixed. Prof: legs close together is good; only touching is bad | use `wheel_min_distance + hip_posture` |
| `upward` | CT | +1 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [A] = +4/s alive bonus | remove |
| `wheel_placement (was wheel_fore_aft_range)` | GE LIVE | -0.3 ramp to -1 | yes | B2 U8 X5 X15 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [M] -1.0 at once cut speed 6.03 -> 4.3 and falls x8; -0.25 did not move placement; [A] front window allowed the wheel 6 cm behind the hip; spec: never behind the front hip, never behind the trunk's front edge | front contact x >= hip x - 2 cm (soft, quadratic) and >= trunk front edge (hard, x10); front upper bound hip + 15 cm; rear window unchanged; ramp the weight over 1,000 its |
| `wheelbase_min` | GE | -0.6 |  |  | 3 | +1 | +0 | +0 | 4 | - | **MERGE** | [S] -0.41/ep; duplicates fore-aft window | use `wheel_placement` |
| `gravity_alignment / stand_pose` | MJ | +1.5 |  |  | 0 | +0 | +0 | +0 | 0 | - | **DROP** | [A] fall-recovery skill: not required by the PS | remove |
| `hip_mirror penalty / mirror loss on a warm-started policy` | SK (run 16), R1 | - |  |  | 1 | -1 | +0 | +0 | 0 | - | **DROP** | [M] run 16: hip-mirror penalty and mirror loss 0.02 gave no measurable drift gain; R1: full mirror augmentation on a warm-started lopsided policy collapsed (84 % falls). Symmetry from scratch (augmentation, kachua / Skate10) is the recommended route, as a training method, not a reward | remove |
| `front_trunk_height_floor` | new | -5 (+ termination) |  | B1 X1 X14 | 3 | +0 | +0 | +0 | 3 | - | **REQUIRED** | [N] new (prof: lower bound h/2 for the front of the trunk). Default front-bottom trunk edge 0.384 m above ground -> floor 0.192 m | keep (required; untested) |
| `front_knee_limit` | new | -5 |  | U8 | 3 | +0 | +0 | +0 | 3 | - | **REQUIRED** | [N] new (user: knees never ahead of the trunk's front edge). Default front knee x = +0.072 m vs trunk front +0.178 m (10.6 cm margin) | keep (required; untested) |

### Stability / smoothness

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `action_rate (legs)` | all | -0.01 ... -0.3 (live -0.3) | yes | X8 X10 | 3 | +3 | +0 | +0 | 6 | - | **KEEP** | [M] v2: -0.06 -> -0.3 cut spot-turn leg jitter 6.7 -> 4.6 deg RMS; run 1/2: halving smoothness let action noise run away | keep |
| `smoothness (legs)` | all except LIVE | -0.005 ... -0.04 |  | X8 X10 | 2 | +2 | +0 | +0 | 4 | - | **KEEP** | [M] added because action_rate alone missed buzzing; run 2: halving it let action noise rise 0.55 -> 0.78; v2 (no smoothness term) showed 8-16 Hz leg reversals in sidesteps | keep |
| `ang_vel_xy` | all | -0.05 (live -0.05) | yes |  | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [S] -0.20/ep; [A] MJ relax-at-speed variant pays bounce - don't use | keep |
| `base_acceleration` | LIVE | -0.02 | yes |  | 2 | +1 | -1 | +0 | 2 | 3 | **OPTIONAL-FIX** | [M] re-added in the v2 jitter fix (bundled); [A] F9: base-frame dv/dt omits w x v | add the w x v term |
| `joint_acc_legs` | CT LIVE | -2.5e-7 | yes |  | 2 | +0 | +0 | +0 | 2 | - | **OPTIONAL** | [N] tiny weight | only if a symptom calls for it |
| `lin_vel_z` | all except GW LIVE | -2 |  |  | 3 | +1 | +0 | -1 | 3 | - | **MERGE** | [S] -0.16/ep; [A] PP/GE/G01 eased it 60 % 'because a longer flight stride moves the body' | use `cg_vertical` |
| `no_command_motion` | all | -0.005 / -0.05 | yes | X12 | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [A] only term pinning the wheels at zero command (organiser: zero-command drift = fail); P1 wheel term unclamped (fixed) | keep |
| `nose_down_rate` | CT | -0.4 |  |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [A] one-sided | remove (job covered by `ang_vel_xy / tip_margin_longitudinal`) |
| `ride_attitude_rate` | CT LIVE | -2.5 | yes |  | 2 | +0 | +0 | +0 | 2 | - | **OPTIONAL** | [M] CT: moved the kerb disturbance into heave (6.7 cm) | only if a symptom calls for it |
| `tip_margin_lateral` | UL PP GE G01 LIVE | -1.5 ... -3 | yes | A1 A2 A3 | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [S] -0.09/ep; [A] rollover physics; no isolated test; turning at speed still weak | keep |
| `tip_margin_longitudinal` | UL PP GE G01 LIVE | -1.5 | yes | X14 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [A] xTerra: avoid nosedive at high acceleration; finite-difference a_x is noisy | a_x from a 0.1 s EMA; whole-system CG (robot + legs + payload) |
| `wheel_action_rate` | all except CT | -0.0075 ... -0.01 | yes |  | 2 | +2 | +0 | +0 | 4 | - | **KEEP** | [M] without a wheel term, wheel noise ran away (std 0.9 -> 1.38); v2 re-added it in the jitter fix | keep |
| `wheel_action_smoothness` | P1-derived | -0.004 / -0.005 |  |  | 2 | +1 | +0 | +0 | 3 | - | **OPTIONAL** | [S] -0.10/ep | only if a symptom calls for it |
| `wheel_action_saturation` | G | -0.02 |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [N] | remove |
| `leg_motion_when_rolling` | new | -0.01 |  | B2 X9 | 3 | +0 | +0 | +1 | 4 | - | **KEEP** | [N] new (xTerra: heavy leg use when not needed; prof: minimise use of the front legs). Penalises fast thigh/knee motion only while legs are not needed | keep |

### Energy / actuator

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `cost_of_transport` | rolling 2F SR SK KM S1R HH KA G UL PP GE G01 LIVE | -0.15 ... -0.4 | yes | X18 | 3 | +1 | -1 | -1 | 2 | 4 | **KEEP-FIX** | [M] run 5/6: full price at speed taxed strokes, easing helped; [S] ~4 % (6K); [A] F7 charges spot turns at the 0.5 m/s floor; airborne wheel near-free -> favours flight during friction ramp | speed term = max(abs(v), 0.25 abs(wz), 0.5); no dip; do not raise until the friction ramp is done |
| `actuator_saturation` | LIVE | -0.3 | yes | X17 | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [A] organiser: motors derated, don't rely on peak torque; covers calf overspeed via the torque-speed line | keep |
| `calf_overspeed / hip_thigh_overspeed` | SK KM KA G UL PP GE | -2 / -2 |  |  | 3 | +2 | +0 | +0 | 5 | - | **MERGE** | [M] run 8: calf 127 % of no-load -> later ~108 %; hip/thigh share exactly 0 | use `actuator_saturation` |
| `joint_torques / joint_power / power` | P1-derived MJ CT | -2e-5 ... -1e-4 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [S] 0.2 % (6K): ineffective | use `cost_of_transport` |
| `soft_torque_limit / thigh_torque_reserve / torque_margin` | CT / HH / G2 | -0.2 ... -5 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [N] | use `actuator_saturation` |

### Safety / limits / collision

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fall (termination penalty)` | 2F onward, MJ, LIVE | -250 | yes |  | 3 | +3 | +0 | +0 | 6 | - | **KEEP** | [M] early runs: 'falling paid' -> collapses until a fall cost/alive existed (MASTER_PLAN E4) | keep |
| `alive` | rolling SK KM G UL PP GE | +0.5 |  |  | 1 | +2 | +0 | +0 | 3 | - | **OPTIONAL** | [M] run 2->3 A/B (bundled): better on 7/9 measures; keeps per-step reward positive | only if a symptom calls for it |
| `self_collision (inflated geometry)` | 2F onward, MJ KA LIVE | -2 barrier, -1 per contact | yes | U7 X7 X16 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [M] 2_fold/gait: 45/84 turn runs self-collided without a barrier; 34,900 (barrier + 2 rad/s cap): 0 self-contact; [A] live capsule barrier covers leg segments only | inflate every collision geom by r = 4 cm in a training-only distance check; all non-adjacent body pairs (trunk, calves, wheels); penalty sum min(((r - gap)/r)^2, 4) |
| `self_collision_barrier / self_clearance / knee_trunk_clearance / self_collision_skin / virtual_self_collision / trunk_clearance` | UL PP GE / CT / G01 | -1 ... -20 |  |  | 3 | +1 | +0 | +0 | 4 | - | **MERGE** | [M] G01 reached 0 self-collision (with termination arming) | use `self_collision (inflated)` |
| `wheel_min_distance` | LIVE | -2 | yes | A12 U6 X5 X7 | 3 | +1 | -1 | +0 | 3 | 4 | **KEEP-FIX** | [S] v2 self-contact 0 outside kerb tumbles; [A] one 0.26 m threshold for every pair (SPEED_PLAN X11) | per-pair minimum centre distance: left-right 0.30 m, front-rear 0.40 m, diagonal 0.45 m; never relaxed (not for sidesteps, pushes or zones) |
| `wheel_clearance` | KA | -4 |  |  | 3 | +0 | +0 | +0 | 3 | - | **MERGE** | [N] | use `wheel_min_distance` |
| `joint_stop_proximity` | SK KM GW KA G UL PP GE LIVE | -5 | yes |  | 3 | +3 | +0 | +0 | 6 | - | **KEEP** | [M] run 8->11: calf time near its stop 12-20 % -> 3 % | keep |
| `joint_pos_limits` | CT G2 | -2 / -5 |  |  | 3 | +0 | +0 | +0 | 3 | - | **MERGE** | [N] | use `joint_stop_proximity` |
| `body_contact / leg_ground / undesired_contacts` | G G2 CT KA | -0.5 ... -2 |  |  | 3 | +0 | +0 | +0 | 3 | - | **MERGE** | [A] live uses a non-wheel-contact termination instead | use `fall (termination)` |
| `ground_reaction_force_moving / _stalled` | P1-derived / G | -1e-5 / -2e-5 |  |  | 2 | +1 | -1 | -1 | 1 | - | **DROP** | [S] 0.6 % (6K); [A] airborne wheel costs 0; not payload-invariant | remove (job covered by `soft_landing`) |
| `contact_forces / wheel_impact` | CT / G2 | -1.5e-4 / -0.5 |  |  | 2 | +0 | +0 | +0 | 2 | - | **MERGE** | [N] | use `soft_landing` |
| `friction_use` | UL PP GE G01 | -0.5 |  |  | 2 | +1 | -1 | -1 | 1 | - | **DROP** | [S] -0.22/ep; [A] grounded-only (airborne free); v2 keeps it as a monitor only | remove |
| `wheel_slip_low_mu (experiment)` | new | -0.1 |  | C7 | 2 | +0 | +0 | +0 | 2 | - | **OPTIONAL** | [N] new (prof: conditional wheel locking in low friction). Grounded-wheel slip charged only on low-friction ground, so the policy learns to stop spinning (lock) and step instead | only if a symptom calls for it |

### Terrain / obstacle

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `kerb_lift` | LIVE | +2 | yes |  | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [M] v1 without a lift incentive fell at every 10 cm kerb (never lifted a front leg); [A] bounded: <= 1 per wheel per strike; kerbs still fail at it 2500 | keep |
| `obstacle_flow` | UL | +1 |  |  | 2 | +1 | +0 | +0 | 3 | - | **OPTIONAL** | [M] UL C1: 0 falls / 0 stalls on obstacle courses (bundled) | only if a symptom calls for it |
| `step_over_stalled` | UL | +0.5 |  |  | 2 | +0 | +0 | -1 | 1 | - | **DROP** | [A] pays lift when stalled | remove (job covered by `kerb_lift`) |
| `stumble_reflex` | CT | +2 |  |  | 2 | +0 | -1 | +0 | 1 | - | **DROP** | [S] never fires (0.001/s) | remove |

### Inert in v1 (removed in the v2 plan; no other record)

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `command_change_smoothness / front_rear_load_share / support_count / support_margin / front_support` | one-shot v1 | - |  |  | 1 | +0 | +0 | +0 | 1 | - | **DROP** | [A] v2 plan: 'redundant or inert in v1' | remove (job covered by `cg_xy_zone_penalty / gait_pattern`) |

### Reward multipliers and events (not terms, but they change term values)

| Term | Used in | Weights | Live | Req. | R | E | C | G | Now | Fix | Verdict | Evidence | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `speed-scheduled relaxations (regime_mix, blended, speed_gated, gate(2.5,3.4), relax_at_speed)` | rolling SR SK KM S1R KA MJ G UL PP GE G01 | - |  |  | 2 | -2 | +0 | -2 | -2 | - | **DROP** | [M] produced skating past 3.44 m/s AND 51-53 % no-wheel-down flight at 7 m/s; the main structural gallop driver | remove |
| `leg_need gate (live)` | LIVE | - | yes | C1 U9 X19 | 3 | +1 | -1 | -1 | 2 | 4 | **KEEP-FIX** | [M] v2 stall hack (stall unlocked stepping) fixed by kerb-edge + 2 s limit; [A] turns all lift pay on at v >= 3.4 regardless of how many wheels are up | multiply every leg_need-gated pay by [n_air <= 2] |
| `ground_rolling_drag (event)` | S1R | - |  |  | 2 | -2 | -1 | -2 | -3 | - | **DROP** | [M] S1R: -0.26 m/s; grounded-only drag made contact costly and flight free | remove |
| `wheel_roll_friction curriculum (event)` | LIVE (off) | - | yes |  | 3 | +1 | +0 | +0 | 4 | - | **KEEP** | [M] eval MJCF has rolling friction 0.01; switching it on at once: flight 0.05 -> 0.19. Needed for sim2sim match, only after the n_air gates | keep |

## 8. Sources

- `FINAL_AUDIT.md` (reward catalogue, gallop risk, live findings F1-F9)
- `cg_latest/xterra_high_speed_challenge/docs/REWARD_TERMS.md` and `REWARDS.md` (verdicts, shares at 37,100, weight history)
- `cg_latest/xterra_high_speed_challenge/docs/IMPLEMENTATION_GUIDE.md` §9, §10, §20 (run-by-run changes and results)
- `cg_latest/xterra_oneshot_v2_gpu/xterra_oneshot_v2/docs/ONE_SHOT_V2_LOG.md` and `ONE_SHOT_V2_PLAN.md` (live run)
- `speed-run/xterra_high_speed_challenge/SPEED_PLAN.md` §2 (audit of implementations A and B)
- `MASTER_PLAN.md` §3 (early evidence E1-E12)
- `2026-11-07_14-00-11_twofold_6k/all_scalars_summary.csv` (6K shares)
- `cg_latest/xterra_high_speed_challenge/docs/XTerra Robotics Review Meet.pdf` (organiser gate)
- `CG_IMPLEMENTATION_PLAN.md` (predictor P2, Layers A-C, CG band)
- `teammate_snapshot/.../xmls/dhav1w.xml` (geometry, via MuJoCo FK) and `cg_zones_reference.py` (reference zone implementation, saved next to this file)
