# constrained_test reward set: reference and audit

Source: `constrained_test` branch, commit `bc02cdb` (local clone of 2026-11-27; no source file edited since).
Task that produced `submission/final.pt`: **`xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride`** (run B, iteration 500),
built in `xterra_loco/mjlab/tasks/velocity/config/dhav1w/deploy_env_cfg.py` as a chain of stages:

```
Deploy -> Step -> Obstacle -> Speed -> Speed2 -> Speed3 -> ObstacleFast (run A) -> Ride (run B)
```

Each stage adds or replaces terms; the table in section 2 is the **final** set (34 terms) after the whole chain.
It was derived by reading the code (mjlab is not installed locally, so the config could not be instantiated).

Audit baseline: `REWARD_REFERENCE.md` v3.1 (Taksh, 2026-11-26). `ULTIMATE_REWARD_REFERENCE.md` v2.0 is not used here.

## 1. Conventions

- Weights are per second; the reward manager multiplies by dt = 0.02 s (50 Hz). Negative weight = penalty.
- `cmd` = (vx, vy, wz) twist command; `v_b`, `w_b` = trunk linear / angular velocity in the body frame;
  `g_b` = gravity projected into the body frame (g_z = -1 upright); `q0` = default stance pose.
- `up(g)` = clamp(-g_z, 0, 0.7) / 0.7, the uprightness gate (1 when roughly upright, 0 when fallen).
- "legs" = the 12 hip/thigh/calf joints; "wheels" = the 4 wheel joints.
- v_roll = 3.44 m/s (40 rad/s x 0.086 m), the wheel free-spin ceiling.

**Requirements (from the PS and the doubt session)**

| ID | Requirement |
|---|---|
| R1 | Maximum forward speed (100 m dash), sustained |
| R2 | Track vx / vy / yaw commands (RC pilot, 30 s controllability check) |
| R3 | Never fall (> 70 deg), including 250 N x 0.1 s pushes |
| R4 | No self-collision |
| R5 | Payload 0-10 kg, off-centre or moving |
| R6 | 10 cm obstacles, rough ground, grass, low friction (marble if it rains) |
| R7 | Low cost of transport (summed power / 100 m) |
| R8 | No erratic motion (no jumping in place, no flight/gallop), smooth, hardware-safe torques |
| R9 | No drift at zero command; hold a straight line |
| CG | Professor's CG rules (CG height band, CG xy zones, hips only when needed, front-leg geometry) |

## 2. Final reward set (Ride task)

### 2.1 Task: velocity tracking and speed

| # | Term | Weight | Formula | Stage | Req |
|---|---|---|---|---|---|
| 1 | `track_lin_vel_x_exp` | +2.0 | exp(-(vx_cmd - v_b,x)^2 / 0.25) x max(1, 1 + 0.5(abs(vx_cmd) - 3.44)). Scale 1 up to 3.44 m/s, 2.03 at 5.5 m/s. The curriculum uses the unscaled kernel | Step, scaled in Speed | R1 R2 |
| 2 | `track_lin_vel_x_progress` | +2.0 | for vx_cmd > 1 m/s: clamp(v_b,x, 0, vx_cmd) / vx_cmd, else 0. Linear, capped at the command | Speed2 | R1 |
| 3 | `track_lin_vel_y_exp` | +2.0 | exp(-(vy_cmd - v_b,y)^2 / 0.25) | Step | R2 |
| 4 | `track_ang_vel_z_exp` | +3.0 | exp(-(wz_cmd - w_b,z)^2 / 0.25) | Step | R2 R9 |
| 5 | `stroke_headroom` | +0.7 | for vx_cmd > 3.44: mean over grounded wheels of exp(-(e - e*)^2 / 0.25), e = v_b,x - w_wheel r, e* = max(vx_cmd - 3.0, 0). Pays the leg sweep that keeps the wheel hub at about 3 m/s | Speed | R1 |
| 6 | `diagonal_pair_gait` | +1.2 | for vx_cmd > 3.44: 1 if exactly one diagonal pair (FL+RR or FR+RL) is in contact and the other is airborne | Speed | R1 R8 |

### 2.2 Body attitude and height

| # | Term | Weight | Formula | Stage | Req |
|---|---|---|---|---|---|
| 7 | `upward` | +1.0 | (1 - g_z)^2: **4 when upright**, so a constant +4/s while standing | Deploy | R3 |
| 8 | `flat_orientation_l2` | -2.0 | g_b,x^2 + g_b,y^2 (no lean target) | Deploy | R3 R8 |
| 9 | `lin_vel_z_l2` | -2.0 | v_b,z^2 (unclamped) | Deploy | R8 |
| 10 | `ang_vel_xy_l2` | -0.05 | w_b,x^2 + w_b,y^2 (unclamped) | Deploy | R8 |
| 11 | `base_height` | -100 | relu(abs(h - 0.44049) - 0.05)^2, h = trunk-root z minus the mean of the `terrain_scan` hits | Deploy | R8 CG |
| 12 | `nose_down_rate` | -0.4 | relu(w_b,y), nose-down pitch rate only | Obstacle | R3 |
| 13 | `ride_attitude_rate` | -2.462 | sum over roll and pitch of relu(abs(w) - 0.8)^2, only within 0.6 s after a wheel edge strike (contact > 30 N along a normal > 45 deg from vertical) | Ride | R3 R6 R8 |

### 2.3 CG (professor's rule)

All three use the whole-robot `subtree_com` ground projection against the four axle sites.

| # | Term | Weight | Formula | Stage | Req |
|---|---|---|---|---|---|
| 14 | `cg_circle` | -1.0 | ((relu(d - 0.07)) / 0.07)^2, d = distance of the CG from the **wheel-rectangle centre** | Speed | CG R5 |
| 15 | `cg_rate` | -1.0 | abs(d_t - d_{t-1}) / dt | Speed | CG R5 |
| 16 | `cg_outside` | -10 | (distance of the CG outside the wheel quadrilateral) / 0.05, linear | Speed | CG R3 |

### 2.4 Leg posture

| # | Term | Weight | Formula | Stage | Req |
|---|---|---|---|---|---|
| 17 | `joint_pos_penalty` | -1.0 | L2 norm of (q - q0) over legs, x5 when standing (cmd < 0.1 and body speed < 0.5), x up(g). Legs in a stumble window are removed. Scaled 1 -> 0.2 between vx_cmd 3.0 and 3.44 m/s | Deploy, masked in Obstacle, speed-scaled in Speed | R8 R9 |
| 18 | `stand_still` | -2.0 | L1 sum of abs(q - q0) over legs when abs(cmd) < 0.1, x up(g) | Deploy | R9 |
| 19 | `joint_deviation_hip` | -0.1 | sum of abs(q_hip) over the 4 hips | Deploy | CG R8 |
| 20 | `joint_mirror` | -0.05 | mean over the pairs (FR, RL), (FL, RR) of the sum of squared joint differences, x up(g) | Deploy | R8 |

### 2.5 Smoothness, effort and limits

| # | Term | Weight | Formula | Stage | Req |
|---|---|---|---|---|---|
| 21 | `action_rate_l2` | -0.01 | sum of (a_t - a_{t-1})^2 over all 16 actions | Deploy | R8 |
| 22 | `smoothness_legs` | -0.01 | sum of (a_t - 2a_{t-1} + a_{t-2})^2 over the leg actions | Deploy | R8 |
| 23 | `joint_acc_l2` | -2.5e-7 | sum of qdd^2 over legs | Deploy | R8 |
| 24 | `joint_acc_wheel_l2` | -2.5e-9 | sum of qdd^2 over wheels | Deploy | R8 |
| 25 | `joint_torques_l2` | -2.5e-5 | sum of tau^2 over legs | Deploy | R7 R8 |
| 26 | `joint_power` | -2e-5 | sum of abs(qd tau) over **legs only** | Deploy | R7 |
| 27 | `soft_torque_limit` | -5.0 | sum over legs of relu(abs(tau) - 0.75 tau_avail(qd)) / tau_stall. DC-curve available torque, 40 / 80 Nm | Deploy | R8 |
| 28 | `joint_pos_limits` | -5.0 | sum over legs of the violation of the soft limits shrunk by 5 % | Deploy | R8 |

### 2.6 Contacts, gait, obstacles and self-collision

| # | Term | Weight | Formula | Stage | Req |
|---|---|---|---|---|---|
| 29 | `undesired_contacts` | -1.0 | number of thigh/calf geoms touching the terrain (> 1 N over the last 4 substeps) | Deploy | R3 R6 |
| 30 | `contact_forces` | -1.5e-4 | sum over wheels of relu(peak force over the substeps - 150 N) | Deploy | R8 |
| 31 | `feet_air_time_step` | +1.0 | at touchdown, sum of min(air time, 0.333 s); only when abs(vx_cmd) < 1 and (abs(vy_cmd) >= 0.2 or abs(wz_cmd) >= 0.3) | Step, positive-only in Obstacle | R2 |
| 32 | `feet_air_time_variance` | -1.0 | variance of the air times and contact times within each diagonal pair (clipped at 0.5 s), when abs(cmd) > 0.1 | Step | R8 |
| 33 | `stumble_reflex` | +2.0 | a wheel with horizontal force > max(30 N, 2 x vertical) for 3 steps opens a 0.3 s window; pays min(axle lift / 0.12 m, 1) per leg in a window | Obstacle | R6 |
| 34 | `self_clearance` | -1.0 | sum over pairs of min(((0.02 - gap) / 0.02)^2, 1); analytic gaps (capsules, disks, boxes) for the pairs seen touching in the stress test: thigh vs trunk, calf vs own hip, same-side front/rear leg, cross-body wheels | Obstacle | R4 |

### 2.7 Not rewards, but part of the same contract

- **Terminations:** time-out; trunk-ground contact > 1 N; tilt > 70 deg; **any self-contact** (leg bodies vs the base subtree,
  real MuJoCo contacts, because the Deploy stage sets the robot's collision geoms to `conaffinity=1`, as in `dhav1w.xml`);
  root state blow-up (|w| > 20, |v| > 10); non-finite observations (time-out); leaving the terrain grid (time-out).
  **No termination penalty** (no reward is lost on a fall except future reward).
- **Commands:** vx -1.5..5.5, vy +-1, wz +-1.5; 15 % standing envs, 10 % turn-in-place lane, 1 s command ramp
  (20 % instant steps), lateral-acceleration envelope abs(wz) <= 0.3 g / abs(vx).
- **DR:** per-wheel friction 0.15-1.6 re-drawn every 2.5-4 s; payload -1..+12 kg, COM +-4.5 cm xy, -3..+10 cm z;
  50-300 N x 0.08-0.12 s pushes every 4-8 s (70 % lateral).
- **Terrain:** 10 % flat, 20 % random rough to 10 cm, 70 % sharp-edged boxes 2.5-12 cm.
- **Contact:** wheel solimp width 0.001 (the evaluation MJCF value) instead of 0.023, from the Obstacle stage on.
- **Symmetry:** PPO with left-right mirror data augmentation.

## 3. Audit against REWARD_REFERENCE.md v3.1

Verdicts: **MATCH** (same term, similar weight); **EQUIV** (different form, same intent); **WEAKER / DIFFERENT**
(present, but weaker or different from the reference); **MISSING** (a reference KEEP / KEEP-FIX / REQUIRED term with no counterpart);
**CONFLICT** (the code uses something the reference drops).

### 3.1 Reference section by section

| Ref section | Reference term (status, weight) | constrained_test | Verdict |
|---|---|---|---|
| 1 Speed | `track_lin_vel_x` (KEEP, +2, std_k 0.25) | #1, +2, exp(-e^2/0.25), i.e. std 0.5 m/s | MATCH if std_k means std^2; otherwise a 2x wider kernel. Check which the reference means |
| | `low_speed_linear` (KEEP-FIX, +4) | #2 progress term, +2 | EQUIV, half the weight |
| | `speed_beyond_rolling` (KEEP-FIX, +2, n_air <= 2) | #1's speed scale above 3.44 | EQUIV, **no n_air gate** |
| | `coordinated_stroke` grounded (KEEP-FIX, +5) | #5 `stroke_headroom` +0.7 (grounded wheels only) | EQUIV in intent, 7x smaller; no front-leg placement window |
| | `leg_need` x [n_air <= 2] gate | speed gates at vx_cmd > 3.44 only | DIFFERENT: no kerb/stall leg need, no n_air gate |
| 2 Lateral / yaw | `track_lin_vel_y` (KEEP, +3, tight sigma) | #3, +2, std 0.5 | WEAKER |
| | `hip_sidestep` (KEEP, +1) | none (#31 pays steps at low vx) | MISSING (partly covered by #31) |
| | `track_ang_vel_z` (KEEP-FIX, +3) | #4, +3 | MATCH (fixed std, not relative) |
| | `track_ang_vel_z_lin` (KEEP-FIX, +3) | none | MISSING |
| | `heading_hold` (KEEP-FIX, -5) | none (the deploy governor may hold heading; not a reward) | MISSING |
| | `straight_yaw_bias` (KEEP-FIX, +2.5) | none | MISSING |
| 3 Stopping | `stopping_speed` (KEEP, -1) | none (1 s command ramp, no stop lane) | MISSING |
| | `stance_hold` (KEEP, -0.5) | #18 `stand_still` -2 (default pose, not payload-aware) | EQUIV |
| | `no_command_motion` (KEEP, wheels + body) | none: at zero command nothing penalises **wheel** or body motion | MISSING (R9) |
| 4 CG vertical | `cg_height_band` (KEEP-FIX) | #11 `base_height` trunk height +-5 cm deadband | CONFLICT: the reference drops `base_height_deadband` |
| | `cg_vertical` (KEEP-FIX, -4) | #9 `lin_vel_z_l2` -2 (trunk, not CG) | EQUIV, weaker |
| | `knee_height` (KEEP, -8) | #29 `undesired_contacts` (contact only, no clearance) | WEAKER |
| | `front_trunk_height_floor` (REQUIRED) | #12 `nose_down_rate` (rate, not height); no termination | MISSING (partly covered) |
| 5 CG horizontal | `cg_xy_zone_reward` (REQUIRED, +1 inside 7 cm) | none (a penalty-only circle) | MISSING |
| | `cg_xy_zone_penalty` (zones 2-4, -3 / -30 quad, cap -180) | #14-16: circle around the **wheel-rectangle centre** (not the trunk centre), no trunk-box zone, -10 linear per 5 cm outside the quadrilateral | DIFFERENT, much softer at the support-polygon edge |
| 6 Gait | `diagonal_gait` (KEEP, +1, alternating, leg_need, n_air <= 2) | #6 `diagonal_pair_gait` +1.2 | DIFFERENT: pays **holding** one diagonal pair up, no alternation requirement |
| | `gait_pattern` (KEEP, -1.5, anti-gallop / flight) | none | MISSING (R8) |
| | `wheel_air_dwell` (KEEP-FIX, -1) | none | MISSING |
| | `soft_landing` (KEEP) | #30 `contact_forces` (150 N threshold, all contact) | EQUIV |
| | `leg_motion_when_rolling` (KEEP, -0.01) | #17 pose penalty, #21-23 | WEAKER (no leg-speed term) |
| 7 Leg geometry | `wheel_placement` (KEEP-FIX) | none | MISSING |
| | `front_knee_limit` (REQUIRED, -5) | none | MISSING |
| | `front_thigh_above_parallel` (REQUIRED, -2) | none | MISSING |
| | `hip_posture` (KEEP-FIX, -1, 6 deg free band, hip_need) | #19 `joint_deviation_hip` -0.1 L1, no free band, no relaxation | WEAKER (10x) |
| | `hip_limit` (KEEP, -1) | #28 `joint_pos_limits` | EQUIV |
| | `joint_mirror` (OPTIONAL) | #20, -0.05 | present; the reference lists it as optional with no evidence |
| 8 Stability | `flat_orientation` with lean target (KEEP-FIX, -2.5) | #8, -2, no lean target | WEAKER (penalises banking in fast turns) |
| | `tip_margin_lateral` (KEEP), `tip_margin_longitudinal` (KEEP-FIX) | none (the lateral-acceleration command envelope partly covers turns) | MISSING |
| | `ang_vel_xy` (KEEP, -0.05) | #10, -0.05 | MATCH |
| | `action_rate` legs (KEEP, -0.3) | #21, -0.01 on all 16 actions | WEAKER (30x on legs) |
| | `smoothness` legs (KEEP, -0.005 to -0.04) | #22, -0.01 | MATCH |
| | `wheel_action_rate` (KEEP, -0.0075 to -0.01) | inside #21 (-0.01) | MATCH |
| | `ride_attitude_rate` (OPTIONAL, -2.5) | #13, -2.462, gated to edge strikes | MATCH (used) |
| 9 Safety | `fall` termination penalty (KEEP, -250) | none | MISSING; `upward` (+4/s) acts as an alive bonus instead |
| | `self_collision` inflated 4 cm, all non-adjacent pairs (KEEP-FIX, -2) | #34: 2 cm margin, -1, a fixed subset of pairs; **plus** a real-contact termination (conaffinity 1) | WEAKER barrier, stronger hard rule |
| | `wheel_min_distance` (KEEP-FIX, -2) | covered only by the wheel-wheel pairs in #34 (2 cm) | WEAKER |
| | `joint_stop_proximity` (KEEP, -5) | #28, -5 | EQUIV |
| 10 Energy | `cost_of_transport` (KEEP-FIX, -0.15 to -0.4, power / (m g v)) | #26 leg power only, -2e-5; #25 leg torque^2 | MISSING for wheels (R7: CoT is scored on all motors) |
| | `actuator_saturation` (KEEP, -0.3) | #27 `soft_torque_limit` -5 (legs; wheels not included) | EQUIV, stronger |
| 11 Terrain | `kerb_lift` (KEEP, +2) | #33 `stumble_reflex` +2 | EQUIV |

### 3.2 Terms the reference drops but constrained_test uses

| Code term | Reference section 13 says | Assessment |
|---|---|---|
| #11 `base_height` (deadband) | dropped: "wrong on slopes, drops and stairs" | Lower risk here: height is measured above the scanned terrain and training has no slopes or stairs. Still not the CG and not payload-aware |
| #7 `upward` | dropped: "an alive bonus" | Correct reading: a constant +4/s. At +4/s it is larger than the forward-tracking term's maximum below 3.44 m/s (+2/s), and it stands in for the missing fall penalty |
| #17 speed-scaled pose penalty (1 -> 0.2 above 3 m/s) | dropped: "speed-scheduled relaxations ... gates at 2.5-3.4 m/s ... the main gallop driver" | **Conflict.** Same mechanism: leg pose freed above about 3 m/s, while no `gait_pattern`, `wheel_air_dwell` or n_air gate stops flight |
| #31 `feet_air_time_step` | `stride_air_time` dropped (produced a gallop) | Low risk: capped at 0.33 s, positive-only, and gated to low vx with vy/yaw commands |

### 3.3 Terms in constrained_test with no reference counterpart

`joint_torques_l2`, `joint_acc_wheel_l2`, `undesired_contacts`, `joint_pos_penalty`, `nose_down_rate`, `cg_rate`,
`feet_air_time_variance`, `track_lin_vel_x_progress` (closest to `low_speed_linear`). None of them conflicts with the reference.

## 4. Independent findings (code-level)

Ordered by likely impact on the PS. "Check" means a measurement on `final.pt` would settle it.

1. **Nothing penalises flight at high speed (R8).** Above 3.44 m/s the pose penalty drops to 0.2x, and
   `diagonal_pair_gait` pays +1.2/s for two wheels in the air. There is no `gait_pattern`, `wheel_air_dwell`,
   n_air gate or other penalty on 3-4 wheels airborne; only `lin_vel_z_l2` and the height deadband push back.
   The reference names this exact combination as the gallop driver. Check: the share of time with >= 3 wheels airborne at vx >= 4.5 m/s.
2. **`diagonal_pair_gait` pays a static two-wheel stance.** The term is 1 whenever one diagonal pair is down and the other up.
   It does not require alternation, so balancing on one diagonal earns the full +1.2/s. Check: the diagonal-phase switching rate at 5 m/s.
3. **No wheel energy term (R7).** `joint_power` and `joint_torques_l2` cover the legs only; wheel power is free.
   The scored CoT sums the power of every motor, and the wheels do most of the work while rolling.
4. **No zero-command wheel or drift term (R9).** `stand_still` and the x5 pose penalty hold the legs, but at
   zero command nothing penalises wheel spin or body creep. The PS counts "drifting at zero velocity" as a stability failure.
   Check: body speed over 10 s at zero command with 0 / 10 kg payload and an off-centre COM.
5. **`stumble_reflex` can be farmed.** Up to +2/s per leg for 0.3 s after each edge strike (up to 2.4 per strike
   with all four legs), and the leg-pose penalty is switched off in the window. On a 70 % obstacle grid, steering into
   box edges is paid. Check: edge strikes per 100 m against a policy that avoids them.
6. **No fall penalty.** A fall only loses the future reward, worth about +4/s from `upward` plus tracking.
   This is fine while the mean reward stays positive; the reference's -250 makes it explicit.
7. **CG terms use the wheel-rectangle centre, not the trunk centre.** `cg_circle` measures from the mean of the four
   axle sites, so the robot can lower the penalty by moving its wheels under the CG instead of keeping the CG under the trunk.
   That differs from the professor's rule (zone 1 = 7 cm around the projected trunk centre). The edge penalty is linear,
   -10 per 5 cm, against the reference's quadratic -30 with cap -180.
8. **`joint_mirror` is not zero at the default stance.** The pairs are diagonal (FR-RL, FL-RR), but the front and rear default
   poses differ (thigh 0.65 vs 0.87, calf -1.44 vs -1.375). At the default pose the term costs about 0.0026/s, a small
   constant pull towards a front = rear pose that fights `joint_pos_penalty`. This fails the reference check "every posture term about 0 at the default stance".
9. **`base_height` mixes missed rays in as ground height 0.** NaN ray hits become 0 before the mean, so a partial
   miss biases the ground estimate towards z = 0. It matters little on this terrain (<= 12 cm); it would matter on raised platforms.
10. **`lin_vel_z_l2` and `ang_vel_xy_l2` are unclamped.** Their own docstrings record worst-case spikes of 70-90x the mean.
    The `max_vel` / `max_rate` options exist but are not set. Impacts at 5 m/s are where the spikes come from.
11. **Self-collision is handled well.** Training uses real contacts (conaffinity 1, matching the evaluation MJCF),
    terminates on any self-contact, and adds a 2 cm analytic clearance barrier. That covers R4 better than the reference's
    barrier-only plan, but the barrier covers only the listed pairs, at half the reference margin.
12. **Kernel width.** All exp kernels use `std = sqrt(0.25)`, i.e. exp(-4 e^2), a 0.5 m/s (rad/s) standard deviation.
    If the reference's "std_k 0.25" means std = 0.25, the code's kernels are twice as wide.

## 5. Summary

- 34 terms. Against the reference: 6 MATCH, 10 EQUIV, 11 WEAKER / DIFFERENT, 3 CONFLICT (section 3.2).
- **Missing from the reference set (KEEP or REQUIRED):** `gait_pattern`, `wheel_air_dwell`, `heading_hold`, `straight_yaw_bias`,
  `track_ang_vel_z_lin`, `hip_sidestep`, `stopping_speed`, `no_command_motion`, `cost_of_transport` (wheels),
  `tip_margin_lateral` / `_longitudinal`, `wheel_placement`, `front_knee_limit`, `front_thigh_above_parallel`,
  `front_trunk_height_floor`, `cg_xy_zone_reward`, `fall`.
- **Uses what the reference drops:** speed-scheduled leg-pose relaxation, `upward`, `base_height` deadband.
- **Ahead of the reference:** real self-contact physics and termination, evaluation wheel stiffness in training, gated ride term.
- The biggest PS risks from the reward side are flight at speed (findings 1-2), zero-command drift (4), and CoT (3).
  Each can be measured on `final.pt` before anything is changed.
