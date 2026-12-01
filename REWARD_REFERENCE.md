# xTerra reward reference (v3.1)

2026-11-26 · Taksh

## How to read this

The final reward set has 60 terms: 45 to use (KEEP, KEEP-FIX, REQUIRED) and 15 OPTIONAL ones to add only if a symptom calls for them. They are grouped below by the behaviour they produce together. Each term's score, evidence and history are in `REWARD_SCORECARD.md` (v3.1) in the repo folder; the CG zone maths is in `cg_zones_reference.py`.

**Conventions**

- Weights are per second. The reward manager multiplies by dt = 0.02 s (50 Hz).
- Positive weight = reward, negative = penalty. "Live" = in the one-shot v2 run now.
- Every CG value used in a reward is the **true** whole-system CG (robot + legs + payload), gravity-projected, in the trunk's yaw frame. The actor only sees the P2 predictor's estimate (Layer C).
- Status: **KEEP** use as is · **KEEP-FIX** use with the stated fix · **REQUIRED** asked for by the professor, xTerra or you; no evidence yet, must be checked in the first run · **OPTIONAL** only if a symptom calls for it.
- Requirement IDs (A1-A12, B1-B4, C1-C7, D1-D4 = professor; U1-U9 = your summary; X1-X19 = xTerra review) are traced in scorecard section 3.8.

**Three gates used throughout**

| Gate | Value | Meaning |
| --- | --- | --- |
| `leg_need` | 0 to 1 | legs are needed: commanded speed above the wheel ceiling (~3.4 m/s), a kerb edge ahead, or a stall (at most 2 s) |
| `hip_need` | 0 to 1 | max(sideways command, push window from push start to 1 s after, CG zone need: 0 in the 7 cm circle, rising across the trunk band, 1 outside the trunk) |
| `n_air` | 0 to 4 | wheels off the ground. Every term paid through `leg_need` is multiplied by [n_air <= 2], so flight never earns anything |

Robot numbers used below: wheel radius 0.086 m; free-spin ceiling 40 rad/s = 3.44 m/s; front hip pitch joint x = +0.224 m; trunk front edge x = +0.178 m; trunk half-size 0.178 x 0.10 m; trunk front-bottom edge 0.384 m above ground at stance.

## 1. High speed and forward tracking

These terms make the robot hit the commanded forward speed at every speed, and push past the 3.44 m/s wheel ceiling with a grounded leg stroke rather than flight. The forward-speed group must stay the largest positive group per episode in the at-cap lane (section 12).

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `track_lin_vel_x` | +2 | Gaussian kernel on forward-speed error, std_k 0.25 | KEEP (X11) | run 11: tightening std_k 0.4 to 0.25 improved accuracy with no speed loss |
| `low_speed_linear` | +4 | linear kernel that keeps a gradient when the Gaussian is flat | KEEP-FIX | runs 8-11: 1-5 m/s commands reached 0.89 / 1.85 / 2.73 / 3.78 / 4.60 m/s (from 0.85 / 1.74 / 2.20 / 3.59 / 4.24). **Fix:** width floor 1.0 to 0.5 m/s (it paid 70 % for standing at a 0.3 m/s command); off during spot turns |
| `speed_beyond_rolling` | +2 | pays speed above v_roll; above 3.44 m/s only legs can earn it | KEEP-FIX | runs 4-6: top speed 4.80 to 4.97 m/s. **Fix:** pay only when n_air <= 2; v_roll = 3.0 once rolling friction is on |
| `coordinated_stroke` (grounded form) | +5 | pays a thigh stroke that pushes the trunk forward while that leg's wheel is on the ground, ramped in by body speed | KEEP-FIX (B2) | run 10: 5.03 to 5.12 m/s; run 12 body-speed gate: 5.32 m/s. **Fix:** front legs paid only while the front wheel is inside its placement window (section 7); rear legs unchanged; body ramp (3.0, 3.6) m/s under rolling friction |
| `leg_need` gate (multiplier) | - | turns stroke and lift pay on only when legs are needed | KEEP-FIX (C1, U9, X19) | v2 stall hack fixed by kerb edge + 2 s limit. **Fix:** multiply every `leg_need`-paid term by [n_air <= 2] |

Optional:

| Term | Weight | When to add |
| --- | --- | --- |
| `track_lin_vel_x_filtered` | +0.5 | if the stroke makes the instantaneous speed oscillate and tracking is punished for it |
| `com_forward_progress` + `com_off_direction` | +1 to +4 / -0.5 to -1 | if trunk surging inflates speed rewards; COM-based, cannot be gamed by the trunk |
| `position_stall` | -1 | from-scratch runs that stall early |

Speed lessons behind this set: speed followed the rear-thigh stroke amplitude (r = 0.77) while the front thighs were torque-limited 72-74 % of stance, so the rear legs drive and the front legs mostly support. Every lineage that beat ~5 m/s did it by relaxing anti-air penalties and paid for it with flight, which xTerra rejects.

## 2. Sideways, turning and holding a straight line

These terms make the robot follow vy and yaw commands accurately and stop it drifting when driving straight. Drift turned out to be a small yaw-rate bias the wide yaw kernel tolerates, so a narrow straight-line term is now part of the set.

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `track_lin_vel_y` | +3 | Gaussian on sideways-speed error, tolerance 0.08-0.15 m/s | KEEP (X11) | v2: with `hip_sidestep`, sideways ratio 0.09 to 0.78. Check that the tight sigma does not charge sideslip in turns |
| `hip_sidestep` | +1 | pays hip-driven side stepping under a vy command | KEEP (X11) | v2: 0.4 m/s command reached 0.36 m/s |
| `track_ang_vel_z` | +3 | Gaussian on yaw-rate error | KEEP-FIX (X11) | sigma <= 0.25 gave turning of only 0-0.2 rad/s. **Fix:** relative sigma, std_max 0.4 to 0.8 (0.4 paid 0.001 at 2 rad/s) |
| `track_ang_vel_z_lin` | +3 | linear kernel on yaw-rate error | KEEP-FIX (X11) | alone took turning from 0 to +-0.98 rad/s at a +-1 command. **Fix:** width max(0.3, 0.6 abs(cmd_wz)) |
| `heading_hold` | -5 | penalises heading error against a reference heading | KEEP-FIX | runs 8 and 12: 6 m/s drift 9-22 m to 2.2-4.8 m. **Fix:** active only for abs(cmd_wz) < 0.1, or a leaky reference with tau = 1 s (it saturates at 0.5 rad in under-tracked turns) |
| `straight_yaw_bias` | +2.5 | narrow (~0.05 rad/s) kernel on the 1 s filtered yaw rate, only when cmd_wz = 0, full pay only within 15 % of the commanded speed | KEEP-FIX (X11, U9) | on 10,100 a 0.04 rad/s bias cost only ~2 % of the yaw reward, so training never removed it; 10 kg gave 2.5 deg/s at 7 m/s, side COM 6.6 deg/s. The speed condition stops it paying for slowing down |

Optional: `track_lin_vel_world` (+1 / +2.5), world-frame velocity tracking. Its earlier test ran before the heading error was observable (it is now fed through the wheel slots), so it has never had a fair trial.

Not rewards, but needed for straight driving: lateral payload COM randomised +-7 cm from the start, and left-right mirror augmentation from iteration 0 only (on a warm-started policy it collapsed to 84 % falls).

## 3. Stopping and standing still

These terms make the robot stop cleanly from speed and hold still, wheels pinned, at zero command with any payload. xTerra fails a robot that drifts at zero command (X12).

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `stopping_speed` | -1 | penalises remaining speed after the stick is released | KEEP (X12) | the stop lane + this term was the only tested setting that stopped cleanly from 7 m/s at 0 and 10 kg (3.0 / 2.0 m); 95 % of head-on falls in the CG sweep happened at a stop |
| `stance_hold` | -0.5 | holds thighs and calves at the payload-aware standing pose at zero command | KEEP (X12) | its predecessor `thigh_calf_hold` fixed the 10 kg sag (knee 0.198 to 0.24-0.30 m); `stand_still` at x15 had not |
| `no_command_motion` | -0.005 / -0.05 | penalises wheel and body motion at zero command | KEEP (X12) | the only term pinning the wheels at zero command |

Not rewards, but part of the same behaviour: an 8 % stick-release lane at speed in training, and a 3 m/s^2 deceleration limit in the deploy wrapper (about 0 falls at that limit in the CG sweep).

## 4. CG bounds, vertical

These terms keep the CG height inside a speed-dependent band: below the measured safe ceiling, not crouched below the robot's own stance, and steady instead of bobbing. Knees adjust the height inside the band; the band's upper curve is the team's own measured fall data, not a formula.

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `cg_height_band` | two curves + floor | band [h_lo, h_hi] on true CG height (formula below) | KEEP-FIX (A3, A6-A8, U2, U3, X1, X2) | 11,400 sweep (14 Nov): 92,160 turns + 566,386 bar crossings; with the 3 m/s^2 turn cap the 10 %-fall CG is ~0.48 m at every speed; no fall came from a low CG; a band in speed AND yaw over-constrained the robot |
| `cg_vertical` | -4 | penalises vertical CG velocity (bobbing) | KEEP-FIX (C2, X3) | largest live penalty (9.3 %). **Fix:** ease it only when exactly one diagonal pair is airborne (now any airborne wheel halves it, which rewards flight) |
| `knee_height` | -8 | ray-cast knee clearance above the ground | KEEP (A5, X1) | v2: -2 to -8 raised front knee p01 from 16.9 to 19.0 cm. Thigh or calf ground contact terminates |
| `front_trunk_height_floor` | -5 + termination | trunk front-bottom edge height h_f: -5 min(((0.222 - h_f)/0.03)^2, 9) below 0.222 m; terminate below 0.192 m (= h/2) | REQUIRED (B1, X14) | professor: lower bound h/2 for the front of the trunk; anti-nosedive |

**`cg_height_band` definition** (h = true CG height above the mean wheel-contact plane; h0 = stance CG height with the current payload; v = forward speed)

```
h_hi    = min(h_safe(v), h0 + 0.04)          upper bound (h0 + 4 cm = xTerra's 'not too high')
h_lo    = h0 - delta_lo,  delta_lo in [0.03, 0.08], start 0.05
h_floor = max(0.24, h0 - 0.08)               terminate after 3 steps below (not within 0.3 s of a push)
inside  : +0.5 constant  or  +0.75 min(h - h_lo, h_hi - h) / ((h_hi - h_lo)/2) proportional   <- A/B
above   : -10 ((h - h_hi) / (h_limit(v) - h_safe(v)))^2, capped at 9   (0 at h_safe, 1 at h_limit)
below   : -10 min(((h_lo - h)/0.02)^2, 9)
```

Measured curves (fit: h_safe(v) = max(0.475, 0.494 - 0.0032 max(0, v - 0.5))):

| v (m/s) | 0.75 | 1.25 | 1.75-2.75 | 3.25-6.75 |
| --- | --- | --- | --- | --- |
| h_safe, 10 % fall (m) | 0.512 | 0.486 | 0.486 | 0.479 |
| h_limit, 50 % fall (m) | 0.579 | 0.554 | 0.540-0.524 | 0.521 |

What payload does to the band at 5 m/s:

| Payload | Stance CG h0 (m) | Upper bound (m) | Hard floor (m) |
| --- | --- | --- | --- |
| 0 kg | 0.354 | 0.394 | 0.274 |
| 10 kg on the trunk | 0.398 | 0.438 | 0.318 |
| 10 kg at +14 cm | 0.440 | 0.480 | 0.360 |
| 12 kg at +14 cm | 0.451 | 0.480 | 0.371 |

Unloaded, the h0 + 4 cm rule binds; with a high 10-12 kg payload the measured ceiling binds and leaves only 3-4 cm above stance.

**Learnable bounds.** Upper: every 500 iterations `cg_band_watch.py` re-runs the sweeps on the newest checkpoint and blends the table 0.5 old + 0.5 measured, at most +-1.5 cm per update. Lower: every 250 iterations, more than 1 % floor events raises h_lo by 0.5 cm; under 0.2 % with kerb success below 80 % lowers it by 0.5 cm. Both are exported into Layer C and `deploy.yaml`. The curve is only valid at the 3 m/s^2 deploy turn cap; raise the cap and it must be re-measured. Harder turns are handled by `tip_margin_lateral` (section 8).

## 5. CG bounds, horizontal

These terms keep the ground projection of the CG near the trunk centre, with a cost that grows steeply as it nears and leaves the wheel-contact quadrilateral. Inside the 7 cm circle the robot is paid; outside it, hips are progressively allowed to help (section 7).

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `cg_xy_zone_reward` | +1 | pays CG inside the 7 cm circle | REQUIRED-FIX (A6, C4, U4) | v2: 94 % occupancy, so the constant form is in effect an alive bonus. **Fix:** A/B the constant and proportional forms (professor point 6); weight +1, not +2 |
| `cg_xy_zone_penalty` | zones 2-4 below | charges CG outside the circle, by zone | KEEP-FIX (B4, C4, D1, D2, U4) | v2 held >= 99.3 % of moving robots inside 8 cm with these weights. **Fix:** zones redefined from 5 / 8 cm circles to circle / trunk box / wheel quad / outside |

Zones (d = distance from the projected trunk centre to the projected CG):

| Zone | Region | Reward or penalty per second | Shape |
| --- | --- | --- | --- |
| 1 | d <= 7 cm | +1.0 constant, or +1.5 (1 - d/0.07) proportional | A/B |
| 2 | outside circle, inside the projected trunk box | -3u, u = (d - 0.07)/(r_box(dir) - 0.07) | linear, 0 at the circle, -3 at the trunk edge |
| 3 | outside trunk box, inside the 4-wheel quad | -3 (1 + (e_box/0.02)^2) | quadratic in distance outside the box |
| 4 | outside the 4-wheel contact quad | zone-3 value - 30 (1 + (e_quad/0.02)^2), cap -180 | quadratic, 10x heavier |

r_box(dir) is the distance from the centre to the trunk edge along the CG's direction: 10 cm sideways, 17.8 cm fore-aft. Zone 2 is therefore a thin 3 cm band sideways and an 11 cm band fore-aft. The quad uses all four wheel contact points (the support polygon on wheels).

Passive check: the default CG is 3.1 cm off-centre and every PS payload corner up to 12 kg is at most 5.0 cm, so payload alone never leaves zone 1. The penalty is continuous at the trunk edge and steps by 30 at the quad edge by design. Rewards use the true CG; the actor sees the predictor's estimate.

## 6. Gait: diagonal steps only when legs are needed, never flight

These terms make the robot roll on four wheels by default and, when legs are needed, step in alternating diagonal pairs with at least two wheels always down. xTerra rejects gallop, bound and flight, and unnecessary leg use (C1, U9, X9, X19).

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `diagonal_gait` | +1 | pays alternating diagonal-pair lifts, gated by `leg_need` and n_air <= 2 | KEEP (C1, U9) | v2: diagonal share 42 % to 60 %; two hacks (stall unlocking steps, stamping in place) found and fixed |
| `gait_pattern` | -1.5 | penalises non-diagonal patterns and flight | KEEP (C1, U9, X19) | main anti-gallop term; live flight 4.4 %. It saturates when lift-paying terms offset it, which the n_air gates now prevent |
| `wheel_air_dwell` | -1 | penalises time a wheel spends in the air | KEEP-FIX | unrelaxed, early runs idled their legs; relaxed at speed, 51-53 % of time had no wheel down at 7 m/s. **Fix:** the (1 - leg_need) relaxation applies only while <= 2 wheels are up |
| `soft_landing` | -0.002 to -0.006 | penalises wheel touchdown force above a clamp | KEEP (X9) | 500 N clamp removed 2,777 N spikes. Never use the speed-relaxed variant |
| `leg_motion_when_rolling` | -0.01 | -0.01 g sum_legs w_leg sum min(qdot^2, 25) over thigh and calf, g = (1 - leg_need)(1 - hip_need)[moving][no push]; front legs x2 | KEEP (B2, X9) | new: penalises fast leg motion while rolling; slow knee moves for the CG band cost almost nothing |

Optional: `wheel_contact_cycles` (-0.005) if micro-hops appear; note it makes fewer, longer flights cheaper.

Dropped because they paid for flight: `stride_air_time` (raised 0.4 to 1.0, it produced the 34,900 gallop), `swing_clearance` (4 wheels up = +8/s, cancelling `gait_pattern`), `diagonal_sync` (all four airborne scored 1.0), and every speed-scheduled relaxation of the anti-air terms.

## 7. Leg geometry: front legs, knees and hips

These terms hold the posture xTerra and the professor asked for: front wheels below and ahead of the front hips and the trunk's front edge, front knees never ahead of the trunk, front thighs never above parallel, and hips near zero unless sideways motion, a push or the CG zone needs them.

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `wheel_placement` | -0.3 ramped to -1 over 1,000 its | front wheel contact x: soft >= hip - 2 cm, hard >= trunk front edge (x10), <= hip + 15 cm; rear window [-0.20, +0.04] | KEEP-FIX (B2, U8, X5, X15) | the old window let the front wheel sit 6 cm behind the hip. -1.0 applied at once cut speed 6.03 to 4.3 m/s with falls x8, hence the ramp |
| `front_knee_limit` | -5 | -5 min((relu(x_knee - 0.158)/0.02)^2, 9) per front knee | REQUIRED (U8) | new: knees never ahead of the trunk front edge (0.178 m, 2 cm margin); default knee x = +0.072 m |
| `front_thigh_above_parallel` | -2 | front knee joint above the hip pitch joint in the trunk frame | REQUIRED (B3) | never fires in v2: a guard rail on a hard rule |
| `hip_posture` | -1 | -(1 - hip_need) clamp((a - 6 deg)/18 deg, 0, 1) x 3 per hip, a = abs(abduction) | KEEP-FIX (A9, A10, C3, D1, D2, U5, X6) | v2 hips p99 0.14-0.25 rad. **Fix:** free band 10 to 6 deg; relaxation keyed to the CG zones (section 5) instead of the old 5-8 cm band |
| `hip_limit` | -1 | penalty beyond 24 deg; with the +-24 deg action clip, always on | KEEP (A9, X6) | p99 19.8 deg: a guard rail that does not bind |

`wheel_placement` definition (x = front wheel contact x in the trunk yaw frame, hip x = +0.224 m, trunk front = +0.178 m):

```
e1 = relu((0.224 - 0.02) - x)    soft: not > 2 cm behind the front hip
e2 = relu(0.178 - x)             hard: never behind the trunk front edge
e3 = relu(x - (0.224 + 0.15))    not over-reaching
penalty = -w [ min((e1/0.03)^2, 4) + 10 min((e2/0.02)^2, 4) + min((e3/0.05)^2, 4) ]
```

Optional: `joint_mirror` (-0.05), a diagonal-symmetry prior with no evidence; it could also restrict the gait.

## 8. Body stability and smoothness

These terms keep the trunk level (leaning only into real turns), keep a tipping margin in turns and under hard acceleration, and remove jitter from legs and wheels. xTerra rejects erratic or violent motion (X8, X10) and nosediving (X14).

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `flat_orientation` (with lean target) | -2.5 | penalises roll/pitch error against a bank target | KEEP-FIX (A2, A4, X4) | a 0.25 rad bank raises the 0 kg lateral limit from 5.5 to 9.3 m/s^2. **Fix:** target atan(0.9 v_x w_z / g), max 0.25 rad, from measured v_x w_z only (zero for pure sideways); the only bank term |
| `tip_margin_lateral` | -1.5 to -3 | rollover margin from the whole-system CG and the true centrifugal acceleration v_x w_z | KEEP (A1-A3) | rollover physics; handles turns harder than the CG band's 3 m/s^2 |
| `tip_margin_longitudinal` | -1.5 | pitch-over margin under forward acceleration | KEEP-FIX (X14) | xTerra: nosedive at high acceleration. **Fix:** a_x from a 0.1 s EMA; whole-system CG |
| `ang_vel_xy` | -0.05 | roll and pitch rate | KEEP | never use the relax-at-speed variant (it pays bounce) |
| `action_rate` (legs) | -0.3 | change in leg actions between steps | KEEP (X8, X10) | v2: -0.06 to -0.3 cut spot-turn leg jitter 6.7 to 4.6 deg RMS |
| `smoothness` (legs) | -0.005 to -0.04 | second difference of leg actions | KEEP (X8, X10) | v2 without it showed 8-16 Hz leg reversals in sidesteps |
| `wheel_action_rate` | -0.0075 to -0.01 | change in wheel actions | KEEP | without it wheel action noise rose from 0.9 to 1.38 |

Optional:

| Term | Weight | When to add |
| --- | --- | --- |
| `base_acceleration` | -0.02 | live already; add the missing w x v term before relying on it |
| `joint_acc_legs` | -2.5e-7 | weight too small to matter; leave unless leg acceleration spikes |
| `ride_attitude_rate` | -2.5 | if kerb strikes pitch the trunk; it moved the disturbance into a 6.7 cm heave |
| `wheel_action_smoothness` | -0.004 / -0.005 | if wheel commands buzz |

The professor's point on moment of inertia at impacts (D3) is a measurement, not a term: log body angular momentum and roll/pitch rate in the 0.6 s after each kerb strike.

## 9. Safety, limits and self-collision

These terms make falling and self-contact never worth it: no part of the robot comes within 4 cm of another, the wheels never come close to each other, and joints stay off their stops. A ranked run needs no fall and no self-collision in any scenario.

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `fall` (termination penalty) | -250 | one-off cost when an episode terminates on a fall | KEEP | early runs learned that falling paid until a fall cost existed |
| `self_collision` (inflated geometry) | -2 barrier, -1 per contact | every collision geom inflated by r = 4 cm in a training-only distance check, all non-adjacent body pairs: -2 sum min(((r - gap)/r)^2, 4) | KEEP-FIX (U7, X7, X16) | without a barrier 45 of 84 turn runs self-collided; 34,900 with a barrier: 0. The live barrier only covers leg segments |
| `wheel_min_distance` | -2 | per pair, -2 clamp((d_min - d)/0.04, 0, 2)^2 on wheel-centre distance; d_min = 0.30 m left-right, 0.40 m front-rear, 0.45 m diagonal | KEEP-FIX (A12, U6, X5, X7) | the old single 0.26 m threshold did not fit every pair. Never relaxed (not for sidesteps, pushes or zones) |
| `joint_stop_proximity` | -5 | time spent near a joint stop | KEEP | calf time near its stop 12-20 % to 3 % |

Optional: `alive` (+0.5), only if mean reward per episode goes negative (then falling early would pay).

Self-collision must be a geometric distance check: the stock training model has `conaffinity=0`, which hides robot-to-robot contacts. Legs close together are fine; only near-touching is penalised, so `stance_width` was dropped.

## 10. Energy and actuators

These terms keep the cost of transport low (it is scored, X18) and keep the motors away from peak torque, because the hardware motors are derated (X17).

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `cost_of_transport` | -0.15 to -0.4 | summed mechanical power / (m g v) | KEEP-FIX (X18) | full price at speed taxed strokes; easing helped. **Fix:** speed term = max(abs(v), 0.25 abs(wz), 0.5) so spot turns are not over-charged; do not raise it until the rolling-friction ramp is done (an airborne wheel is nearly free, which favours flight) |
| `actuator_saturation` | -0.3 | penalises torque near the torque-speed limit | KEEP (X17) | also covers calf overspeed; moves stroke work from the torque-limited front thighs to the rear thighs |

Optional: `long_slip` (-0.02 / -0.1), longitudinal wheel slip. Rolling at 3.21 m/s was already nearly slip-free; airborne wheels escape it.

For reference, a leg gait costs roughly twice rolling: cost of transport 0.39 rolling against 0.66 striding (stride-roll analysis). That is why legs are paid only when `leg_need` says so.

## 11. Terrain and kerbs

These terms get the robot over 10 cm kerbs and onto low-friction ground. A 10 cm kerb is taller than the 8.6 cm wheel radius, so the front leg must lift at least 12 cm; wheels alone jam.

| Term | Weight | What it does | Status | Why |
| --- | --- | --- | --- | --- |
| `kerb_lift` | +2 | pays a front-wheel lift at a detected kerb edge, at most 1 per wheel per strike | KEEP | v1 without a lift incentive fell at every 10 cm kerb; v2 still fails kerbs at iteration 2,500 |

Optional:

| Term | Weight | When to add |
| --- | --- | --- |
| `obstacle_flow` | +1 | if the robot stalls at obstacles (UL C1 had 0 falls / 0 stalls on obstacle courses, bundled with other changes) |
| `wheel_slip_low_mu` (experiment) | -0.1 | professor C7, conditional wheel locking: -0.1 [mu < 0.35] sum over grounded wheels of min(abs(v_hub,x - w r), 3), in a mu 0.1-0.35 lane; run as an A/B once the core set is stable |

`wheel_placement` must not block the kerb lift: it only limits the front wheel's x, never its height. `kerb_lift` and `hip_sidestep` must also be tested sideways into 8-10 cm steps, the case that caused the 10 Nov leaderboard fall.

Terrain settings that matter for these rewards: stairs and step edges (3-12 cm) on 5-10 % of robots at low commands, excluded from speed gates; friction 0.25-1.25 with per-wheel variation; grass rolling drag (Crr <= 0.03) only late and after the n_air gates, because it cost -0.26 m/s and made flight free when added early.

## 12. Terminations, multipliers, budget and checks

The set only works if the CG and geometry terms stay a minority of the reward and every new term is tested against cheating before a long run.

**Terminations:** fall (body or thigh/calf ground contact), CG below the hard floor max(0.24, h0 - 0.08) for 3 steps, trunk front-bottom edge below 0.192 m.

**Multipliers and events:** the `leg_need` gate x [n_air <= 2] (see How to read this); the wheel rolling-friction curriculum (eval model has rolling friction 0.01; switching it on at once raised flight 0.05 to 0.19, so ramp it only after the n_air gates are in).

**Reward budget** (check `Episode_Reward/*` after the first 100 iterations of each change and every 500):

1. The forward-speed group (`track_lin_vel_x`, `low_speed_linear`, `speed_beyond_rolling`, `coordinated_stroke`) is the largest positive group in the at-cap lane. At CG-Scratch's 5 m/s plateau it was +1.5 per episode against +7 for everything else.
2. All CG and geometry terms together stay at 10-20 % of the absolute reward. Above 25 %, halve the largest, one at a time.
3. No single penalty's mean exceeds half the forward-speed group's mean.
4. Zone 4, the band's above-limit part and the front-trunk floor are near-termination states: under 1 % occupancy.
5. Mean reward per episode stays positive.

**Order of introduction** (one group per resume): flight-proofing gates; CG geometry (zones, band, hip rule, inflated collision, wheel distances); front-leg rules with `wheel_placement` ramped; `soft_landing` and leg `smoothness`; then rolling friction; then `wheel_slip_low_mu`.

**Checks before a long run**

- [ ] Scripted cheat policies score worse than honest driving: stand still under a forward command, stamp in place, hop, crouch, lean without turning, spread hips, tuck wheels
- [ ] Unit test of each term's joint selection (MUJICA's bug penalised the wheels)
- [ ] Sign and frame tests: bank sign, contact-force frame, CG label = root `subtree_com`
- [ ] Every posture term about 0 at the default stance with every payload corner
- [ ] Self-collision sweep at 2.5-3.5 m/s commands
- [ ] A/B decisions: 400-iteration one-change tests against a control; gait decisions need >= 3 seeds and >= 1,500 iterations

**First-run targets:** zone-1 occupancy >= 90 % of moving robots; hip abduction p99 < 10 deg outside sideways commands; front wheel contact x >= hip - 2 cm; flight share at speed < 2 %; top speed against v2's 4.21 m/s; kerb success.

## 13. Dropped terms: do not bring these back

47 terms were dropped and 40 merged into a kept term. These are the ones most likely to be re-proposed, with the measured reason they hurt.

| Term | What went wrong | Covered by |
| --- | --- | --- |
| `stride_air_time` | raised 0.4 to 1.0, it produced the 34,900 gallop; no flight check | `diagonal_gait` |
| `swing_clearance` | pays every airborne wheel: 4 up = +8/s, cancelling `gait_pattern` | `kerb_lift` |
| speed-scheduled relaxations (regime_mix, relax_at_speed, gates at 2.5-3.4 m/s) | skating past 3.44 m/s and 51-53 % no-wheel-down at 7 m/s; the main gallop driver | n_air-gated `leg_need` |
| `rear_thigh_drive`, `coordinated_stroke_thigh`, `front_thigh_economy` | shaped the 35,400 rear-drive bound (6.12-6.22 m/s, banned gait) | grounded `coordinated_stroke` |
| `diagonal_sync` | all four wheels airborne scored 1.0 | `diagonal_gait` |
| `lr_symmetry` | at speed it turned the stroke into a bound | mirror augmentation from scratch |
| `landing_window` | landing position got worse (19.6 to 23.1 cm), more kerb falls | `wheel_placement` |
| `thigh_stroke` | paid thigh/knee antagonism; top speed 5.03 to 4.99 | `coordinated_stroke` |
| `bank_into_turn`, `bank_error` | paid leaning without turning; charged wobble in spot turns | `flat_orientation` lean target |
| `base_height` (world z), `base_height_deadband` | wrong on slopes, drops and stairs | `cg_height_band` |
| `stance_width` | the professor: legs close together is good, only touching is bad | `wheel_min_distance` + `hip_posture` |
| `wheel_fore_aft_range` | -1.0 at once cut speed 6.03 to 4.3 m/s | `wheel_placement` (ramped) |
| `cg_over_contacts` | no rule in flight; fitted to the 34,900 gallop | `cg_xy_zone_penalty` |
| `cg_band_inside`, `upward` | inside the band 98 % of the time: an alive bonus | `cg_height_band` A/B |
| `ground_rolling_drag` (event) | -0.26 m/s; contact costly, flight free | late Crr <= 0.03 drag |
| hip-mirror penalty, mirror loss on a warm start | no drift gain; warm-start mirror augmentation collapsed (84 % falls) | `straight_yaw_bias` |
| `touchdown_slip`, `stance_slip`, `friction_use` | contact-only costs: flight was free | `soft_landing` |

The full list with scores is in scorecard section 7.
