# One-shot v2: training from scratch (plan, 2026-11-24)

Purpose at every step: **maximum forward speed, no falls (xTerra's stability gate first), minimum CoT.**
v2 = the one-shot pipeline that ran to iteration 3,536 (`2026-11-24_10-57-42_oneshot`), plus the
professor's four changes, a pruned reward set, and the turning fix the v1 run showed it needs.
Decimation stays 4 (5 ms physics, 50 Hz policy; user decision, see 5).

## 1. What v1 taught us (checkpoints 1,600-3,500, MuJoCo goal checks + videos)

| Works | Fails |
|---|---|
| Holds the stance at rest, survives 150 N standing and 250 N moving pushes | Falls at every 10 cm kerb (wheel radius 8.6 cm: it must step, it never lifts a front leg) |
| Rolls smoothly to ~3.1 m/s from rest, 0 / 10 kg, 6 cm bumps | Never turns on the spot (yaw ratio 0.01) and turns 0.23-0.29 at 5 m/s |
| No self-contact, front wheels ahead of the CG, posture near stance | Ignores sideways commands (0.0 m/s at 0.4) |
| | Never goes past rolling speed: no leg strokes yet |

Cause of the turning failure (measured): the wheel speed loop is weak (torque = 0.5 x speed error, so
10 rad/s of error gives 5 N.m). A skid turn needs wheel targets of 20-40 rad/s in opposite directions;
the policy's exploration is about +-2 rad/s, it never sees a turn start, and it learned to cancel any
wheel difference to hold its heading. Turning, sideways motion and kerbs all need the legs, and v1's
rewards made using them expensive.

## 2. The professor's changes

### 2.1 Diagonal walking, whenever the legs are needed (user decision)
Roll on all four wheels when rolling is enough (cheapest CoT). Step with diagonal pairs (FL+RR, then
FR+RL) when the legs are needed:
* above the rolling limit (measured speed > ~3.2 m/s), for thrust;
* for sideways commands and turns (the wheels cannot steer);
* at obstacles (a stall in front of a kerb: commanded speed but no progress).

Rewards (one gate `leg_need` in [0, 1] = max of the three conditions above):
* `diagonal_gait` (+1.0): at each lift-off of a full diagonal pair, 1/dt if it is the opposite pair
  from the previous lift-off, x `leg_need` (phase-free; no clock in the observation);
* `gait_pattern` (-1.5): non-diagonal pairs in the air (front pair, rear pair, same side), three
  wheels up, or flight (all four up), at any time;
* `swing_clearance` (+0.3, x `leg_need`): airborne wheel bottom >= 6 cm above the ground under it;
* `stride_air_time` (+1.0, x `leg_need`): feet air time 0.1-0.3 s per touchdown;
* `wheel_air_dwell` (-1.0, x (1 - `leg_need`)): keeps all wheels down when rolling is enough.

### 2.2 CG should not go up and down unnecessarily
`cg_vertical` (-4.0): with h the true CG height (payload included):
`f = clamp(dh/dt, +-1)^2 + (h - h_avg)^2 / 0.02^2`, h_avg = 1 s moving average of h. The first part
charges fast vertical motion, the second any slow bobbing. Eased to x0.5 while a diagonal step is
in the air (a stride lifts the body a little). Replaces `lin_vel_z`.

### 2.3 The hip rule (user, 2026-11-24)
Per hip, a = |hip angle| (0 = legs straight under the body); theta/2 = half the +-48 deg joint range = 24 deg.

| Hip angle | Hips NOT needed (forward, turning, standing) | Hips NEEDED (sideways command, push) |
|---|---|---|
| 0-5 deg | low: 0 -> -0.25 /s, linear | free |
| 5-24 deg | heavy: -0.25 -> -3.0 /s, linear | free |
| beyond 24 deg | -5 (1 + (excess / 2 deg)^2) /s per hip, cap -50: **always on** | the same, never relaxed |

`hip_posture` (-1.0) holds the 0-24 deg bands, x (1 - `hip_need`); `hip_limit` (-1.0) the bound beyond
24 deg, always on. `hip_need` in [0, 1] = max of: |vy_cmd| / 0.3; a push from its start until 1 s after
it ends; the CG in the 5-8 cm band (ramp, fully needed from 8 cm). Turns do not relax the hips (turning
is the wheels' job, 3). The hip action clip is back to +-24 deg (0.419 rad).

### 2.4 CG zones around the trunk centre
d = horizontal distance from the CG's ground projection to the trunk centre's (the default stance has
d = 3.1 cm, CG behind the centre).

| Zone | Where | Per second |
|---|---|---|
| 1 | d <= 5 cm | `cg_zone_reward` +1.0, constant |
| 2 | 5-8 cm | `cg_zone_penalty` 0 -> -3.0, linear |
| 3 | beyond 8 cm, inside the contact quadrilateral | -3 (1 + ((d - 8 cm) / 2 cm)^2): -6 at 10 cm, -15 at 12 cm |
| 4 | outside the contact quadrilateral by e | zone 3 value - 30 (1 + (e / 2 cm)^2), total cap -180 |

Replaces `cg_circle`, `support_margin` and `front_support`. The critic also gets d. S2 and S3 need at
least 95 % of moving robots inside 8 cm (added to the deployability gate).

## 3. Turning and sideways fix (from v1's diagnosis)
* **Command-to-wheel path in the actor**: a learnable 3 x 16 matrix maps the command (vx, vy, wz)
  to an added action, initialised so wz = 0.5 rad/s asks for +-20 rad/s (left wheels back, right
  forward) and zero elsewhere. Inside the network, so `final.pt` computes it from its own input and
  the 3000 -> 16 contract is unchanged. PPO tunes it (it can shrink or reverse it).
* `friction_use` relaxed under turn commands (a skid turn uses the full grip by definition).
* Turn lane 20 %, yaw cap starts at 0.3 rad/s; spot turns trained from S1 (they are a stance skill).

## 4. Reward set: 37 terms (58 in v1)

| Group | Term (weight) | Why kept |
|---|---|---|
| Tracking | `track_lin_vel_x` (+1.0), `low_speed_linear` (+4.0), `speed_beyond_rolling` (+2.0) | speed is the main score; linear pull at every speed; credit past rolling |
| | `track_lin_vel_y` (+1.5), `track_ang_vel_z_lin` (+3.0), `track_ang_vel_z` (+1.5) | sideways and yaw tracking (xTerra: a robot that cannot turn gets stuck) |
| | `heading_hold` (-5.0) | straight 100 m run, no FPV |
| Upright | `fall` (-250), `flat_orientation` (-2.5, lean in turns <= 0.20 rad), `ang_vel_xy` (-0.05) | |
| CG | `cg_vertical` (-4.0, new 2.2), `cg_zone_reward` (+1.0) and `cg_zone_penalty` (-3.0) (new 2.4), `cg_height_limits` (-10.0), `tip_margin_lateral` (-3.0), `tip_margin_longitudinal` (-1.5) | `cg_height_limits` merges v1's cg_below_band, cg_below_half_stance, cg_above_stance, cg_band_violation (floor = max(h_lo(v), h0 - 5 cm), hard h0 / 2, ceiling h0 + 4 cm) |
| Posture | `hip_posture` (-1.0) and `hip_limit` (-1.0) (new 2.3), `stance_hold` (-0.5, standing), `knee_height` (-2.0), `front_thigh_above_parallel` (-2.0) | |
| Placement | `wheel_fore_aft_range` (-1.0), `stance_width` (-1.0) | xTerra: wheels not behind the hips, not tucked in |
| Gait | `diagonal_gait` (+1.0), `gait_pattern` (-1.5), `swing_clearance` (+0.3), `stride_air_time` (+1.0), `wheel_air_dwell` (-1.0), `coordinated_stroke` (+5.0) | 2.1; thrust past rolling |
| Safety | `self_collision` (-2.0: inflation barrier + 1 per overlap), `wheel_min_distance` (-2.0), `joint_stop_proximity` (-5.0) | |
| Energy / smooth | `cost_of_transport` (-0.4, battery power), `action_rate` (-0.06), `joint_acc_legs` (-2.5e-7), `actuator_saturation` (-0.3), `no_command_motion` (-0.05) | judged CoT; xTerra: smooth, no unnecessary power |

Dropped (redundant or inert in v1): `track_lin_vel_x_filtered`, `com_forward_progress`,
`com_off_direction`, `lin_vel_z`, `base_height`, `joint_deviation_hip` (-> `hip_posture`),
`thigh_calf_hold` (-> `stance_hold`), `smoothness`, `wheel_action_rate`, `wheel_action_smoothness`,
`wheel_contact_cycles`, `soft_landing`, `ground_reaction_force_moving`, `command_change_smoothness`,
`base_acceleration`, `knee_clearance` (knee_height + the ground-contact termination cover it),
`calf_overspeed` (the measured curve + `actuator_saturation` cover it), `front_rear_load_share`,
`support_margin` / `front_support` (-> CG zones), `support_count` / `neighbor_swing` /
`diagonal_alternation` (-> `gait_pattern` / `diagonal_gait`), `friction_use` (kept only as a monitor
metric), `self_collision_barrier` (merged).

Terminations unchanged: tilt > 70 deg, any non-wheel body on the ground, blown-up state, NaN.

## 5. Decimation (decided: 4, 50 Hz)

Decimation = policy period / physics step. Today: physics 5 ms x 4 = 20 ms (50 Hz).

| Option | Physics step | Policy rate | Consequence |
|---|---|---|---|
| A. 5 ms x 2 | 5 ms | **100 Hz** | Same physics accuracy, twice the control rate. The robot must run the policy at 100 Hz (deploy.yaml dt 0.01). Training ~1.6x slower per simulated second (twice the policy calls). |
| B. 10 ms x 2 | 10 ms | 50 Hz (unchanged) | What "decimation 2 at 50 Hz" means: the physics step doubles. ~1.8x faster training, but contacts at 3-6 m/s get coarser (a wheel moves 6 cm per step at 6 m/s), and the 10 cm kerb impacts become less faithful. xTerra's evaluator simulates at its own 5 ms step, so the sim2sim gap grows. |

So: decimation 2 **with** 50 Hz is possible only by doubling the physics step (option B), and I do not
recommend it for a high-speed, contact-heavy task. Option A keeps physics fidelity but needs xTerra to
confirm their controller runs the policy at 100 Hz.

Everything tied to steps is rescaled for option A: history 100 frames (1 s), 6000 inputs; PPO
`num_steps_per_env` 48, gamma 0.995, lambda 0.975; curriculum decision interval 700 steps; EMA filters,
action-rate weights (x0.5, per-step differences halve), heading integrators and the band-calibration
window in seconds, not steps.

## 6. Curriculum (one launch, gated stages, as v1)

* **S1 stand and balance** (<= 1,500 it): standing lane 40 %, omni pushes at rest, spot turns
  (0.3 rad/s) and small sideways steps (0.2 m/s) from the start.
* **S2 roll and track** (<= 3,000 it): forward cap grows to 3.2 m/s at rho >= 0.8; yaw cap to
  1.0 rad/s, vy to 0.5 m/s; terrain to row 5 (6 cm obstacles).
* **S3 diagonal stepping** (<= 3,000 it): `diagonal_gait`, `stride_air_time`, `swing_clearance` on;
  kerb lane: 10 % of moving envs on a flat strip with 8-12 cm kerbs every 4 m, so stepping over
  obstacles is practised early instead of waiting for high terrain rows.
* **S4 speed**: cap to the MuJoCo ceiling; **S5 polish**.
Exit gates as v1 (deployability gate on S2 and S3) plus: S2 needs training yaw error < 40 % at the
yaw cap; S3 needs a kerb success rate >= 80 % in the kerb lane.

## 7. Verification before launching

1. Unit tests: CG zones at d = 0, 3.1, 5, 6.5, 8, 10 cm and 2 cm outside the wheels; the hip rule at 3, 15,
   27 deg, needed and not needed; `hip_need` during and after a push; `cg_vertical`
   on a constant vs bobbing height; the command-to-wheel path at init (0.5 rad/s -> +-20 rad/s
   wheel targets) and in `final.pt`.
2. Passive checks (zero policy): every posture term 0 at the default stance.
3. Open-loop check: the initial command-to-wheel path alone turns the robot at >= 0.3 rad/s.
4. Smoke run, 64 envs x 3 iterations at decimation 4; export and a MuJoCo run.
5. Full launch with the goal probe (now also: sideways 0.4 m/s, kerbs at 2 m/s), TensorBoard, videos
   every 1,000 iterations (`scripts/record_videos.py`).
