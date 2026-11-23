# Reward function catalog

Every reward function that was defined in the starter repo (`a1e4d1b`), with its mathematical form and what it
is for, and what the 2026-11-23 cleanup kept or removed.

## Cleanup status (2026-11-23, branch `cg_implementation`)

Reward code now lives in exactly two files:

| File | Holds |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` | **Every reward function** (33: the 23 the task uses and the 10 helpers they call) |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/reward_weights.py` | **Every active term**: function, weight and parameters (`build_rewards()`, 25 terms) |

Before the cleanup the functions were split over `mdp/rewards.py` (50) and `mdp/go2_parity_rewards.py` (52), the
weights were in `phase1_env_cfg.py` and three parameters were overridden in `phase1_highspeed_env_cfg.py`.
The environment itself is now built in one file, `config/dhav1w/env_cfg.py` (it replaced `env_cfgs.py`,
`phase1_env_cfg.py` and `phase1_highspeed_env_cfg.py`).

- **Kept (33):** every function marked ACTIVE or HELPER below. Those from `go2_parity_rewards.py` (`gpr`) moved
  into `rewards.py` unchanged.
- **Removed (69):** every function marked REMOVED below, listed in the "Removed functions" section at the end.
  Nothing called them. `go2_parity_rewards.py` was deleted.
- **Restoring one:** `git show a1e4d1b:xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (or
  `.../go2_parity_rewards.py`) and copy the function into `rewards.py`.
- **Also removed:** the redirect stubs `xterra_loco/rl/__init__.py` and `xterra_loco/tasks/__init__.py`, the
  star-import of mjlab's own `mdp` into ours (`mdp/__init__.py`), and the unused `_MIRROR_JOINTS` constant.

The `file:line` references below (`xr:N`, `gpr:N`) point into the **pre-cleanup** files at `a1e4d1b`.

## How to read this

- **Status:** **ACTIVE** = used by the task (with its term name and weight); **HELPER** = not a reward itself, called
  by an active function; **REMOVED** = nothing called it, deleted in the cleanup.
- **The reward each step** is `Σ weight × f × dt`, `dt = 0.02 s`. Formulas below give `f`, the value the function
  returns. Penalties return a positive number and get a negative weight.
- **Sensors in this scene:** `wheels_ground_contact`, `terrain_scan`, `foot_terrain_patch`, `trunk_ground_touch`.
  A function that defaults to another sensor name (`feet_ground_contact`, `front_limb_touch`, `climb_scan`,
  `base_height_scan`) cannot run here without that sensor being added or a different name passed in.

### Notation

| Symbol | Meaning |
|---|---|
| `c_x, c_y, c_wz` | Commanded forward speed, sideways speed (m/s), yaw rate (rad/s) |
| `c_xy`, `‖c‖` | `(c_x, c_y)` and its length |
| `v_x, v_y, v_z` | Base linear velocity, body frame. `v_w` = world frame |
| `w_x, w_y, w_z` | Base angular velocity, body frame |
| `g` | Gravity direction in the body frame (`g_z ≈ −1` upright) |
| `q, q̇, q̈, q₀` | Joint position, velocity, acceleration, default position |
| `τ` | Joint-space actuator torque (`qfrc_actuator`) |
| `a_t` | Action at step t |
| `F_i` | Contact force on body/wheel i; `first_i` = 1 on the step it touches down |
| `t_air`, `t_air,last` | Current / last completed airborne time of a foot or wheel |
| `upright` | `clamp(−g_z, 0, 0.7) / 0.7`: 1 when upright, 0 when on its side |
| `[cond]` | 1 if the condition holds, else 0 |

---

## Summary table

| # | Function | File:line | Status | Use in one line |
|---|---|---|---|---|
| 1 | `energy_consumption` | xr:22 | REMOVED | Energy use `Σ\|τ q̇\|` |
| 2 | `joint_displacement_l1` | xr:41 | REMOVED | Pose deviation, all joints, L1 |
| 3 | `stand_still_penalty` | xr:50 | REMOVED | Pose deviation at zero command |
| 4 | `no_command_base_velocity` | xr:68 | ACTIVE `no_command_motion` | Stop creeping at zero command |
| 5 | `feet_air_time_variance` | xr:124 | REMOVED | Even swing durations across feet |
| 6 | `orientation_command` | xr:155 | REMOVED | Body tilt vs commanded pitch/roll |
| 7 | `_band_std_k_lin` | xr:194 | HELPER | Curriculum-adaptive kernel width (2-D) |
| 8 | `_axis_band_k` | xr:216 | HELPER | Curriculum-adaptive kernel width (one axis) |
| 9 | `_percmd_err2` | xr:232 | HELPER | Normalised xy tracking error |
| 10 | `track_lin_vel_xy_percmd_exp` | xr:285 | REMOVED | xy speed tracking, command-scaled width |
| 11 | `track_avg_lin_vel_xy_percmd_exp` | xr:314 | ACTIVE `track_avg_lin_vel_xy` | 1 s-averaged xy speed tracking |
| 12 | `track_ang_vel_z_percmd_exp` | xr:351 | ACTIVE `track_ang_vel_z` | Yaw-rate tracking |
| 13 | `_percmd_axis_err2` | xr:377 | HELPER | Normalised single-axis tracking error |
| 14 | `track_lin_vel_x_percmd_exp` | xr:402 | ACTIVE `track_lin_vel_x` | Forward speed tracking |
| 15 | `track_lin_vel_y_percmd_exp` | xr:430 | ACTIVE `track_lin_vel_y` | Sideways speed tracking |
| 16 | `mechanical_power_pos` | xr:467 | REMOVED | Positive mechanical work only |
| 17 | `_reserve_bounds` | xr:477 | REMOVED (helper) | Motor speed/torque limits per joint |
| 18 | `torque_reserve` | xr:499 | REMOVED | Stay below the motor's torque-speed curve |
| 19 | `joint_velocity_reserve` | xr:533 | REMOVED | Stay below each motor's no-load speed |
| 20 | `_stand_scale` | xr:583 | HELPER | Scale a posture penalty up when standing |
| 21 | `base_height_command` | xr:605 | ACTIVE `base_height` | Ride height vs commanded height |
| 22 | `track_lin_vel_x_exp` | xr:671 | REMOVED | Forward tracking, fixed width |
| 23 | `track_lin_vel_x_lin` | xr:690 | ACTIVE `track_lin_vel_x_lin` | Forward tracking, linear |
| 24 | `track_lin_vel_y_exp` | xr:717 | REMOVED | Sideways tracking, fixed width |
| 25 | `track_lin_vel_y_lin` | xr:733 | ACTIVE `track_lin_vel_y_lin` | Sideways tracking, linear |
| 26 | `joint_mirror` | xr:756 | REMOVED | Left/right joint symmetry |
| 27 | `orientation_command_terrain_relative` | xr:801 | ACTIVE `flat_orientation` | Body tilt vs command, relative to the slope |
| 28 | `orientation_command_slope_gated` | xr:889 | REMOVED | Body tilt vs command, relaxed on slopes |
| 29 | `pitch_up_when_stalled_at_step` | xr:923 | REMOVED | Nose up when a foot is jammed on a step |
| 30 | `pitch_up_on_limb_contact` | xr:996 | REMOVED | Nose up when a hip hits a step |
| 31 | `feet_nominal_position` (class) | xr:1091 | REMOVED | Feet near their default stance position |
| 32 | `feet_distance_from_hips` (class) | xr:1207 | REMOVED | Name says feet-to-hip distance; code is joint deviation |
| 33 | `_action_term_cols` | xr:1230 | HELPER | Which action columns belong to which term |
| 34 | `action_rate_l2_term` | xr:1270 | ACTIVE `action_rate`, `wheel_action_rate` | Action change per step |
| 35 | `smoothness_term` | xr:1294 | ACTIVE `smoothness`, `wheel_action_smoothness` | Action jerk |
| 36 | `action_saturation_l2_term` | xr:1321 | REMOVED | Actions beyond their useful range |
| 37 | `joint_pos_penalty` | xr:1364 | ACTIVE `joint_pos_penalty` | Pose deviation, stronger when standing |
| 38 | `wheel_air_dwell` | xr:1399 | ACTIVE `wheel_air_dwell` | Wheels kept off the ground |
| 39 | `wheel_touchdown_rate` | xr:1476 | ACTIVE `wheel_contact_cycles` | Wheel touchdowns per second |
| 40 | `_wheel_contact_force_mag` | xr:1492 | HELPER | Per-wheel contact force magnitude |
| 41 | `ground_reaction_force_when_moving` | xr:1508 | ACTIVE `ground_reaction_force_moving` | Wheel overload while moving |
| 42 | `ground_reaction_force_when_stalled` | xr:1559 | REMOVED | Uneven wheel load while parked |
| 43 | `foot_trapped_under_step` | xr:1602 | REMOVED | Free a foot hooked under a step |
| 44 | `stance_contact_when_still` | xr:1667 | REMOVED | Feet down while commanded to stand |
| 45 | `track_lin_vel_axis_exp` | xr:1708 | REMOVED | Per-axis tracking with cross-axis width |
| 46 | `track_avg_lin_vel_axis_exp` | xr:1752 | REMOVED | Same, on the 1 s average |
| 47 | `support_polygon_margin` | xr:1808 | REMOVED (helper) | Distance of a point to the support polygon |
| 48 | `_whole_body_com_state` | xr:1896 | REMOVED (helper) | Whole-robot COM position and velocity |
| 49 | `com_outside_support_polygon` | xr:1924 | REMOVED | COM leaving the support polygon |
| 50 | `terminated_after_iters` | xr:2031 | REMOVED | Fall penalty that switches on late |
| 51 | `track_lin_vel_xy_exp` | gpr:41 | REMOVED | xy tracking, fixed width |
| 52 | `track_avg_lin_vel_xy_exp` | gpr:56 | REMOVED | 1 s-averaged xy tracking, fixed width |
| 53 | `track_ang_vel_z_exp` | gpr:96 | REMOVED | Yaw tracking, fixed width |
| 54 | `lin_vel_z_l2` | gpr:112 | ACTIVE `lin_vel_z` | Vertical bounce |
| 55 | `ang_vel_xy_l2` | gpr:131 | ACTIVE `ang_vel_xy` | Roll and pitch rate |
| 56 | `flat_orientation_l2` | gpr:149 | REMOVED | Body not level |
| 57 | `joint_torques_l2` | gpr:157 | ACTIVE `joint_torques` | Torque effort |
| 58 | `action_rate_l2` | gpr:163 | REMOVED | Action change, all 16 actions |
| 59 | `feet_air_time` | gpr:182 | REMOVED | Longer steps |
| 60 | `undesired_contacts` | gpr:204 | REMOVED | Bodies touching the ground that shouldn't |
| 61 | `undesired_load_bearing_contacts` | gpr:222 | REMOVED | Same, only weight-bearing contacts |
| 62 | `joint_mirror` | gpr:264 | REMOVED | Left/right symmetry (older copy of #26) |
| 63 | `is_terminated` | gpr:302 | REMOVED | Fall indicator (copy of mjlab's) |
| 64 | `_cmd_norm` | gpr:311 | HELPER | `‖c_xy‖ + \|c_wz\|` |
| 65 | `joint_acc_l2_clamped` | gpr:316 | REMOVED | Joint acceleration, bounded |
| 66 | `joint_torque_rate_l2` | gpr:350 | REMOVED | Torque slew rate |
| 67 | `joint_acc_l2` | gpr:398 | REMOVED | Joint acceleration |
| 68 | `energy` | gpr:403 | REMOVED | Energy use (same as #1) |
| 69 | `smoothness` | gpr:411 | REMOVED | Action jerk, all 16 actions |
| 70 | `pitch_orientation_l2` | gpr:426 | REMOVED | Body pitch |
| 71 | `air_time_variance_penalty` | gpr:431 | REMOVED | Even timing within diagonal foot pairs |
| 72 | `raibert_foothold_reward` | gpr:457 | REMOVED | Foot placement by the Raibert heuristic |
| 73 | `joint_deviation_l1` | gpr:515 | ACTIVE `joint_deviation_hip` | Hip deviation, L1 |
| 74 | `base_height` | gpr:521 | REMOVED | Ride height vs a fixed target |
| 75 | `_ground_normal` | gpr:544 | HELPER | Local terrain normal from the height scan |
| 76 | `slope_aligned_orientation` | gpr:553 | REMOVED | Body parallel to the slope |
| 77 | `flat_orientation_slope_gated` | gpr:586 | REMOVED | Body level, relaxed on slopes |
| 78 | `joint_pos_limits` | gpr:610 | REMOVED | Joints near their soft limits |
| 79 | `joint_vel_limits` | gpr:623 | REMOVED | Joints above a speed limit |
| 80 | `stand_still` | gpr:641 | ACTIVE `stand_still` | Default pose when still |
| 81 | `joint_pos_penalty` | gpr:669 | REMOVED | Duplicate of #37 |
| 82 | `ipsilateral_foot_distance` | gpr:695 | REMOVED | Same-side feet too close |
| 83 | `feet_slide` | gpr:715 | REMOVED | Feet sliding while in contact |
| 84 | `soft_landing` | gpr:733 | ACTIVE `soft_landing` | Peak force at touchdown |
| 85 | `soft_landing_impulse_rate` | gpr:755 | REMOVED | Force rise rate at touchdown |
| 86 | `foot_descent_penalty` | gpr:774 | REMOVED | Downward foot speed at touchdown |
| 87 | `foot_clearance_reward` | gpr:842 | REMOVED | Swing feet high enough |
| 88 | `_dirw_from` | gpr:909 | HELPER | World direction of the command |
| 89 | `directional_progress` | gpr:920 | ACTIVE `directional_progress` | New ground covered along the command |
| 90 | `_terrain_h_ahead` | gpr:1025 | REMOVED (helper) | Terrain height ahead |
| 91 | `directional_pull` | gpr:1050 | REMOVED | Signed velocity along the command, incl. climbing |
| 92 | `terrain_height_gain` | gpr:1114 | REMOVED | Gaining terrain height |
| 93 | `off_direction_penalty` | gpr:1188 | ACTIVE `off_direction` | Moving backward or sideways to the command |
| 94 | `body_lift_when_stalled` | gpr:1229 | REMOVED | Raise the body when stuck |
| 95 | `stall_gate` | gpr:1253 | REMOVED (helper) | "Commanded but not moving" test |
| 96 | `feet_clearance_when_stalled` | gpr:1291 | REMOVED | Lift feet when stuck |
| 97 | `lift_limb_on_face_contact` | gpr:1322 | REMOVED | Lift a limb pushing on a step face |
| 98 | `flipped_over_penalty` | gpr:1359 | REMOVED | Body turning upside down |
| 99 | `_gait_freq_duty` | gpr:1368 | REMOVED (helper) | Gait frequency and duty factor from speed |
| 100 | `_gait_ref_gate` | gpr:1375 | REMOVED (helper) | When gait rewards apply |
| 101 | `gait_cadence_reward` | gpr:1393 | REMOVED | Step timing matching a trot cadence |
| 102 | `GaitReward` (class) | gpr:1425 | REMOVED | Diagonal feet in sync (trot) |

---

## Part 1 — `mdp/rewards.py`

### Velocity tracking

#### `track_lin_vel_x_percmd_exp` (xr:402) — ACTIVE `track_lin_vel_x`, weight +1.0
```
σ = clip(k_eff · |c_x|, std_min, std_max)        task: k = 0.4, std_min 0.1, std_max 0.4
f = exp( −(c_x − v_x)² / σ² )
```
`k_eff` is `k`, or the curriculum's adaptive value when one is published (`_axis_band_k`).
**Use:** the main forward tracking reward. The width grows with the command so a fast command still has a gradient.

#### `track_lin_vel_y_percmd_exp` (xr:430) — ACTIVE `track_lin_vel_y`, weight +1.0
Same as above on the y axis: `f = exp(−(c_y − v_y)² / σ²)`, `σ = clip(k|c_y|, std_min, std_max)` (task: 0.4, 0.1,
0.25). **Use:** sideways tracking, kept tight so drift during a straight run costs.

#### `track_ang_vel_z_percmd_exp` (xr:351) — ACTIVE `track_ang_vel_z`, weight +1.0
`f = exp(−(c_wz − w_z)² / σ²)`, `σ = clip(k|c_wz|, std_min, std_max)` (task: 0.4, 0.1, 0.25), its own width in rad/s.
**Use:** yaw-rate tracking.

#### `track_avg_lin_vel_xy_percmd_exp` (xr:314) — ACTIVE `track_avg_lin_vel_xy`, weight +0.5
```
ē ← (1 − α)·ē + α·v_xy,   α = dt / window_s (1 s)       reset when the command changes or at episode start
σ = clip(k_eff · ‖c_xy‖, std_min, std_max)             task: 0.4, 0.1, 0.27
f = exp( −‖c_xy − ē‖² / σ² )
```
**Use:** tracks the 1 s average velocity, so a robot that surges and slides back scores low even when its
instantaneous speed briefly matches. Shares its average with the other `avg` terms (`env._xt_avgvel_ema`).

#### `track_lin_vel_xy_percmd_exp` (xr:285) — REMOVED
`f = exp(−‖c_xy − v_xy‖² / σ²)`, `σ = clip(k‖c_xy‖, std_min, std_max)`. With `anisotropic=True`:
`f = exp(−(e_x/σ_x)² − (e_y/σ_y)²)`, each σ from its own axis. **Use:** combined xy tracking; replaced by the
split x and y terms.

#### `track_lin_vel_x_lin` (xr:690) — ACTIVE `track_lin_vel_x_lin`, weight +0.3
`f = clamp(1 − |c_x − v_x| / scale, 0, 1)` (task: scale 5.0). **Use:** a constant slope at any error; the exp kernel
gives zero gradient far from the target.

#### `track_lin_vel_y_lin` (xr:733) — ACTIVE `track_lin_vel_y_lin`, weight +0.3
`f = clamp(1 − |c_y − v_y| / scale, 0, 1)` (task: scale 2.5). **Use:** linear sideways tracking.

#### `track_lin_vel_x_exp` (xr:671), `track_lin_vel_y_exp` (xr:717) — REMOVED
`f = exp(−(c_x − v_x)² / std²)` and the y version, with a **fixed** `std`. **Use:** the older per-axis kernels,
replaced by the `_percmd_` versions (a fixed width goes flat at high speed).

#### `track_lin_vel_axis_exp` (xr:1708) — REMOVED
```
σ = min( k·|c_on| + k_cross·|c_off| + std_base, std_max )      k 0.4, k_cross 0.11, std_base 0.09
f = exp( −(c_axis − v_axis)² / σ² )
```
**Use:** per-axis tracking whose width also grows with the *other* axis's command, so a fast forward command doesn't
make sideways tracking impossibly tight.

#### `track_avg_lin_vel_axis_exp` (xr:1752) — REMOVED
The same per-axis kernel on the 1 s average velocity `ē`. **Use:** per-axis version of the averaged tracking term.

### Tracking helpers

#### `_percmd_axis_err2` (xr:377) — HELPER
`((c_a − v_a) / σ_a)²`, `σ_a = clip(k_a|c_a|, min, max)`. The error used by the x and y `_percmd_` terms.

#### `_percmd_err2` (xr:232) — HELPER
Isotropic: `‖c − v‖² / σ²`, `σ = clip(k‖c‖, min, max)`; anisotropic: `(e_x/σ_x)² + (e_y/σ_y)²`. Used by
`track_avg_lin_vel_xy_percmd_exp`.

#### `_axis_band_k` (xr:216) — HELPER
```
u = clamp( (|c| − c_lo) / (c_hi − c_lo), 0, 1 )
k = (1 − u)·k_lo + u·k_hi
```
`k_lo, k_hi, c_lo, c_hi` are published by the speed curriculum on the env (defaults 0.4, 0.4, 0.35, 1.0). **Use:**
lets the curriculum widen or tighten the tracking kernel per speed band, continuously.

#### `_band_std_k_lin` (xr:194) — HELPER
`k = (|c_x|·k_x + |c_y|·k_y) / (|c_x| + |c_y|)`: blends the x and y coefficients by how much of the command is on each
axis. Used by the isotropic 2-D kernel.

### Posture and orientation

#### `orientation_command_terrain_relative` (xr:801) — ACTIVE `flat_orientation`, weight −2.5
```
n̂      = local terrain normal from the height scan, tilt clamped to max_slope_deg (40°)
g_rel  = body-frame view of −n̂           (just g when no scan is given; the task passes none)
target = ( sin p, −sin r · cos p )       p, r = commanded pitch, roll (base_pose command)
f      = (g_rel,x − target_x)² + (g_rel,y − target_y)²   × _stand_scale
```
**Use:** keeps the body at the commanded tilt relative to the ground under it. The task passes `sensor_names=()`, so
here it measures tilt against gravity, exactly like `orientation_command`.

#### `orientation_command` (xr:155) — REMOVED
`f = (g_x − sin p)² + (g_y + sin r · cos p)²`. Equal to `flat_orientation_l2` when the command is level. **Use:** tilt
vs commanded pitch/roll against gravity.

#### `orientation_command_slope_gated` (xr:889) — REMOVED
`f = orientation_command × clamp((35° − slope) / (35° − 15°), 0.2, 1)`. **Use:** relaxes the tilt penalty on steep
ground so the robot can follow the slope.

#### `base_height_command` (xr:605) — ACTIVE `base_height`, weight −5.0
```
target = default_height (0.44049 m) + commanded height offset
e      = clamp(h − target, ±max_error)                 h = base z (or a height-scan mean)
f      = ( e² + over_height_gain · max(e, 0) ) · upright · _stand_scale
```
**Use:** ride-height control. `max_error` bounds the spike when the robot is in a pit; `over_height_gain` makes
riding too high cost from the first centimetre (both off in the task).

#### `_stand_scale` (xr:583) — HELPER
`scale` when `‖c‖ ≤ threshold`, else 1. **Use:** makes a posture penalty stronger at zero command (off in the task:
scale 1).

#### `joint_pos_penalty` (xr:1364) — ACTIVE `joint_pos_penalty`, weight −0.5
```
n = ‖q − q₀‖₂                                     over the selected joints
f = n · (1 if ‖c‖ > 0.1 or ‖v_xy‖ > 0.1 else stand_still_scale) · upright      task: stand_still_scale 3
```
**Use:** pulls the legs to the default pose, three times harder when standing still.

#### `joint_displacement_l1` (xr:41) — REMOVED
`f = Σ_j |q_j − q₀,j|` over all joints. **Use:** plain pose deviation.

#### `stand_still_penalty` (xr:50) — REMOVED
`f = [‖(c_x, c_y, c_wz)‖ < 0.1] · Σ_j |q_j − q₀,j|`. **Use:** pose deviation only at zero command (superseded by
`stand_still`).

#### `joint_mirror` (xr:756) — REMOVED
```
f = (1/P) Σ_pairs ‖x_left − x_right‖² · upright,    x = q, or q − q₀ when relative_to_default
```
**Use:** left/right symmetry of paired joints. The `relative_to_default` option matters here because front and rear
default poses differ.

#### `feet_nominal_position` (class, xr:1091) — REMOVED
```
p₀  = foot site positions at the default pose, in the base frame (computed once by forward kinematics)
d_i = max( ‖p_i − p₀,i‖_xy − deadband, 0 )          deadband 0.05 m (z included if use_z)
f   = mean_i exp( −d_i² / std² )                   std 0.10
```
**Use:** rewards keeping the feet near where they sit in the default stance.

#### `feet_distance_from_hips` (class, xr:1207) — REMOVED
`f = Σ_j |q_j − q₀,j|` over all joints. **Note:** despite its name and docstring, the code measures joint
deviation, not foot-to-hip distance; it is a copy of `joint_displacement_l1`.

### Smoothness and actions

#### `action_rate_l2_term` (xr:1270) — ACTIVE `action_rate` (−0.08, legs) and `wheel_action_rate` (−0.01, wheels)
`f = Σ_{j ∈ terms} clamp(a_t,j − a_{t−1},j, ±max_delta)²`. **Use:** penalises jumpy actions, on a chosen slice of the
action vector, so legs and wheels get different weights.

#### `smoothness_term` (xr:1294) — ACTIVE `smoothness` (−0.04, legs) and `wheel_action_smoothness` (−0.005, wheels)
`f = Σ_{j ∈ terms} clamp(a_t,j − 2a_{t−1},j + a_{t−2},j, ±max_delta)²`. **Use:** penalises jerk (buzzing), which
`action_rate` misses because buzzing has a small average change. `local_index` can restrict it to one joint per leg.

#### `action_saturation_l2_term` (xr:1321) — REMOVED
`f = Σ_j min( max(|a_j| − threshold, 0), max_excess )²`. **Use:** stops actions growing past the point where they are
clipped anyway (for example wheel actions beyond the velocity limit), where they have no effect but keep the action
noise growing.

#### `_action_term_cols` (xr:1230) — HELPER
Returns the column indices of named action terms in the 16-d action vector. **Use:** lets the two terms above act
on legs only or wheels only.

### Energy and motor limits

#### `energy_consumption` (xr:22) — REMOVED
`f = Σ_j |τ_j · q̇_j|`. **Use:** mechanical power drawn.

#### `mechanical_power_pos` (xr:467) — REMOVED
`f = Σ_j max(τ_j · q̇_j, 0)`. **Use:** positive work only; braking (negative work) is free.

#### `torque_reserve` (xr:499) — REMOVED
```
bound_j = min( τ_sat · (1 − |q̇_j| / q̇_nl), τ_max )  when driving (τ, q̇ same sign);  τ_max when braking
u_j     = clamp( |τ_j| / bound_j, 0, 1 )
f       = Σ_j ( max(u_j − 0.9, 0) / 0.1 )²
```
**Use:** zero until a joint uses 90 % of the torque its motor can give at its current speed, then rising to 1 at
saturation. Keeps a torque margin.

#### `joint_velocity_reserve` (xr:533) — REMOVED
`u_j = |q̇_j| / q̇_nl,j`; `f = Σ_j min( max((u_j − 0.85)/0.15, 0), max_excess )²`. **Use:** zero below 85 % of each
motor's own no-load speed, 1 at it. Per joint, because calf, hip/thigh and wheel limits differ by up to 6.5×.

#### `_reserve_bounds` (xr:477) — REMOVED (helper)
Reads each joint's no-load speed and torque limit from its actuator config, cached. Used only by the two terms above.

### Wheels and ground contact

#### `wheel_air_dwell` (xr:1399) — ACTIVE `wheel_air_dwell`, weight −1.0
```
f = mean_wheels clamp( (t_air − grace) / ramp, 0, 1 )                   task: grace 0.01 s, ramp 0.04 s
  × (1 − relax_max · min(|c_y|/vy_ref + |c_wz|/wz_ref, 1))              task: relax_max 0.5, vy_ref 0.7, wz_ref 2
  × (1 − stall_relax)  while stalled                                     off in the task
```
**Use:** keeps the wheels on the ground (a wheeled robot should drive, not hop). Eased for sideways and turn commands,
where wheels may unload.

#### `wheel_touchdown_rate` (xr:1476) — ACTIVE `wheel_contact_cycles`, weight −0.005
`f = Σ_wheels first_i / dt`. **Use:** charges each touchdown, closing the loophole where tiny hops stay under
`wheel_air_dwell`'s grace window.

#### `_wheel_contact_force_mag` (xr:1492) — HELPER
`‖F_i‖` per wheel from `wheels_ground_contact`.

#### `ground_reaction_force_when_moving` (xr:1508) — ACTIVE `ground_reaction_force_moving`, weight −2e-5
`f = [‖(c_x, c_y, c_wz)‖ > 0.1] · Σ_wheels min( max(‖F_i‖ − F_ref, 0), max_excess )²` (task: F_ref 100 N, max 150).
**Use:** prices wheel overload (stomping), not normal load.

#### `ground_reaction_force_when_stalled` (xr:1559) — REMOVED
`f = [‖c‖ < 0.1] · Σ_wheels min(|‖F_i‖ − mean_j ‖F_j‖|, max_deviation)²`. **Use:** at standstill, penalises uneven
load across the wheels, which pushes the robot to centre itself under an off-centre payload.

#### `no_command_base_velocity` (xr:68) — ACTIVE `no_command_motion`, weight −0.005
`f = [‖(c_x, c_y, c_wz)‖ < 0.1] · ( ‖v_xy‖² + w_z² + Σ_wheels ω² )`, each component optionally clamped (task: wheels
included, no clamps). **Use:** stops a slow creep at zero command, which the exp kernels still pay almost fully.

#### `stance_contact_when_still` (xr:1667) — REMOVED
`f = [‖c‖ < 0.05] · mean_feet clamp((t_air − 0.15) / 0.15, 0, 1)`. **Use:** feet down while standing (the legged
version of `wheel_air_dwell`, gated so walking isn't charged). Defaults to no sensor name, needs a foot contact sensor.

#### `feet_air_time_variance` (xr:124) — REMOVED
`f = Var_feet( min(t_air, 0.4) )`. **Use:** equal swing durations (gait symmetry). Sensor `feet_ground_contact`.

### Balance

#### `support_polygon_margin` (xr:1808) — REMOVED (helper)
Signed distance from a point to the convex hull of the active contact points: positive outside, negative inside.
Computed exactly over all point pairs without building a hull. Used by `com_outside_support_polygon`.

#### `_whole_body_com_state` (xr:1896) — REMOVED (helper)
`p_COM` = MuJoCo `subtree_com` of the root; `v_COM = Σ m_b v_b / Σ m_b` over the robot's bodies. **Use:** the true
whole-robot centre of mass, payload included. Needed later by `com_forward_progress` (see REWARDS.md on
`gallop_experiment`).

#### `com_outside_support_polygon` (xr:1924) — REMOVED
```
x = p_COM,xy + α · v_COM,xy                    look-ahead, α = 0.1 s
f = min( max(margin(x, hull) + safety, 0), max_distance )²     if ≥ 3 contacts, else 0
```
**Use:** penalises the (look-ahead) COM leaving the polygon of load-bearing contacts, i.e. about to tip.

### Stairs and stalls

#### `pitch_up_when_stalled_at_step` (xr:923) — REMOVED
```
gate = stalled · [a front foot has a horizontal-dominant contact force > 10 N] · [g_z < −0.5]
f    = gate · exp( −(g_x − sin(−30°))² / 0.5² )
```
**Use:** when stuck against a step with a foot on the riser, reward pitching the nose up about 30°. Sensor
`front_limb_touch`.

#### `pitch_up_on_limb_contact` (xr:996) — REMOVED
`f = [hip contact > 5 N] · [‖c_xy‖ > 0.1] · [upright] · exp(−(g_x − sin(−45°))² / 0.7²)`. **Use:** the same idea,
triggered by a hip hitting the step.

#### `foot_trapped_under_step` (xr:1602) — REMOVED
`f = Σ_feet [foot pushes upward on something, F_z > 1 N] · stalled · clamp(v_z,foot − v_z,base, 0, 0.5)`.
**Use:** a foot hooked under a stair nose can only push upward; reward pulling it free.

#### `terminated_after_iters` (xr:2031) — REMOVED
`f = [episode ended by a non-timeout termination] · [iteration ≥ start_iter]`. **Use:** a fall penalty that starts
only after some iterations, so early training doesn't learn "stand still to survive".

---

## Part 2 — `mdp/go2_parity_rewards.py`

Ported from a Go2 (legged quadruped) reference reward set. Many terms assume feet and steps.

### Velocity tracking

#### `track_lin_vel_xy_exp` (gpr:41) — REMOVED
`f = exp(−‖c_xy − v_xy‖² / std²)`, fixed std. **Use:** classic xy tracking (no z penalty, unlike mjlab's).

#### `track_avg_lin_vel_xy_exp` (gpr:56) — REMOVED
`f = exp(−‖c_xy − ē‖² / std²)` with the 1 s average `ē`. **Use:** fixed-width version of the averaged term.

#### `track_ang_vel_z_exp` (gpr:96) — REMOVED
`f = exp(−(c_wz − w_z)² / std²)`. **Use:** classic yaw tracking.

#### `directional_progress` (gpr:920) — ACTIVE `directional_progress`, weight +1.0
```
d̂     = world direction of the command (heading at segment start, advanced by ∫c_wz dt)
cum   += Δp_xy,w · d̂;     new = max(cum − hwm, 0);     hwm = max(hwm, cum)
f     = [‖c_xy‖ > 0.1] · clamp(new / dt, 0, max_progress_rate)        task: max 3.0
```
The ledger restarts when the command changes or at episode start. **Use:** pays only for ground beyond the furthest
point reached so far, so oscillating back and forth can't earn the same metre twice.

#### `off_direction_penalty` (gpr:1188) — ACTIVE `off_direction`, weight −0.5
```
along = v_xy,w · d̂;   perp = ‖v_xy,w − along · d̂‖
f = [‖c_xy‖ > 0.1] · min( max(−along − 0.1, 0) + 0.5 · max(perp − 0.1, 0), 1.5 )
```
**Use:** `directional_progress` never punishes going backwards; this does (with a 0.1 m/s dead zone).

#### `_dirw_from` (gpr:909) — HELPER
`d̂ = R(ψ) · c_xy / ‖·‖`: the command direction in the world at heading ψ.

#### `directional_pull` (gpr:1050) — REMOVED
```
slope_up = clamp( (h_ahead − h_under) / 0.05, 0, 1 )
f = [‖c_xy‖ > 0.1] · clamp( (v_w · d̂ + α · v_z · slope_up) / ‖c_xy‖, −1, 1 )
```
**Use:** a signed, always-on pull along the command, counting climbing speed when there is a step ahead. Sensors
`climb_scan`, `base_height_scan`.

#### `terrain_height_gain` (gpr:1114) — REMOVED
`f = clamp((Δh_ahead/dt − 0.02)/(0.15 − 0.02), 0, 1) · clamp(new_ground/dt / 0.15, 0, 1)`. **Use:** pays for gaining
terrain height while making new ground (climbing stairs). Sensor `climb_scan`.

#### `_terrain_h_ahead` (gpr:1025) — REMOVED (helper)
World height of the terrain one ring-radius ahead in the command direction, from a ring of rays weighted by
`max(cos(ray − command angle), 0)²`.

### Body motion and orientation

#### `lin_vel_z_l2` (gpr:112) — ACTIVE `lin_vel_z`, weight −2.0
`f = clamp(v_z, ±max_vel)²` (no clamp in the task). **Use:** stops bouncing.

#### `ang_vel_xy_l2` (gpr:131) — ACTIVE `ang_vel_xy`, weight −0.05
`f = clamp(w_x, ±r)² + clamp(w_y, ±r)²` (no clamp in the task). **Use:** stops roll and pitch wobble.

#### `flat_orientation_l2` (gpr:149) — REMOVED
`f = g_x² + g_y²`. **Use:** keeps the body level.

#### `pitch_orientation_l2` (gpr:426) — REMOVED
`f = g_x²`. **Use:** pitch only.

#### `slope_aligned_orientation` (gpr:553) — REMOVED
`f = exp( −(1 − ẑ_body · n̂)² / 0.4² )`, n̂ = terrain normal (tilt clamped to 40°). **Use:** rewards the body being
parallel to the slope.

#### `flat_orientation_slope_gated` (gpr:586) — REMOVED
`f = (g_x² + g_y²) · clamp((40° − slope) / (40° − 20°), 0, 1)`. **Use:** keep level on flat ground, free on steep
ground.

#### `flipped_over_penalty` (gpr:1359) — REMOVED
`f = max(g_z + 0.3, 0)`. **Use:** grows as the robot turns over.

#### `base_height` (gpr:521) — REMOVED
`f = (h − target)² · upright`, h = base z or a height-scan mean. **Use:** ride height against a fixed target
(the commanded version, `base_height_command`, replaced it).

#### `_ground_normal` (gpr:544) — HELPER
Local terrain normal from the listed height-scan sensors via mjlab's `terrain_normal_from_sensors`; `None` if
unavailable. Used by `orientation_command_terrain_relative`.

### Joints, torque, effort

#### `joint_torques_l2` (gpr:157) — ACTIVE `joint_torques`, weight −2e-5
`f = Σ_j τ_j²`. **Use:** effort regulariser.

#### `joint_deviation_l1` (gpr:515) — ACTIVE `joint_deviation_hip`, weight −0.1
`f = Σ_{j ∈ selected} |q_j − q₀,j|` (task: the 4 hips). **Use:** keeps the hips near zero, legs under the body.

#### `stand_still` (gpr:641) — ACTIVE `stand_still`, weight −0.5
`f = Σ_j |q_j − q₀,j| · [‖c_xy‖ + |c_wz| < 0.1] · [‖v_xy,w‖ + |w_z| < 0.1] · [g_z < −0.94]`. **Use:** default pose
when told to stand, actually still and upright.

#### `joint_pos_penalty` (gpr:669) — REMOVED
Same formula as `rewards.py`'s `joint_pos_penalty` (#37), a duplicate. The task uses the `rewards.py` copy.

#### `joint_mirror` (gpr:264) — REMOVED
`f = (1/P) Σ_pairs ‖q_left − q_right‖² · upright`. Older copy of #26 without the relative-to-default option.

#### `joint_pos_limits` (gpr:610) — REMOVED
`m = 0.05 (q_hi − q_lo)`; `f = Σ_j [ max(q_lo + m − q, 0) + max(q − q_hi + m, 0) ]` on the soft limits. **Use:** stay
off the joint stops.

#### `joint_vel_limits` (gpr:623) — REMOVED
`f = Σ_j min( max(|q̇_j| − 0.9 · 30, 0), 5 )²`. **Use:** joint speed above a single 27 rad/s limit (a Go2 value;
wrong for this robot's mixed motors, see `joint_velocity_reserve`).

#### `joint_acc_l2` (gpr:398) — REMOVED
`f = Σ_j q̈_j²`. **Use:** joint acceleration.

#### `joint_acc_l2_clamped` (gpr:316) — REMOVED
`f = Σ_j min(|q̈_j|, 80)²`. **Use:** the same, bounded so rare spikes don't destabilise the value function.

#### `joint_torque_rate_l2` (gpr:350) — REMOVED
`f = Σ_j ((τ_j(t) − τ_j(t−1)) / dt)²`. **Use:** torque slew; catches torque spikes that action rate, velocity and
acceleration penalties can each miss.

#### `energy` (gpr:403) — REMOVED
`f = Σ_j |q̇_j| · |τ_j|`. Same as `energy_consumption`.

#### `action_rate_l2` (gpr:163) — REMOVED
`f = Σ_{all 16} clamp(a_t − a_{t−1}, ±max_delta)²`. **Use:** action rate on the whole vector (the `_term` version
replaced it so wheels can be weighted separately).

#### `smoothness` (gpr:411) — REMOVED
`f = Σ_{all 16} clamp(a_t − 2a_{t−1} + a_{t−2}, ±max_delta)²`. Whole-vector version of `smoothness_term`.

### Contacts and landing

#### `soft_landing` (gpr:733) — ACTIVE `soft_landing`, weight −0.002
`f = [‖c_xy‖ + |c_wz| > 0.12] · Σ_i first_i · min( max over substeps ‖F_i‖, max_force )` (no cap in the task).
**Use:** penalises hard touchdowns.

#### `soft_landing_impulse_rate` (gpr:755) — REMOVED
`f = [moving] · Σ_i first_i · min( |‖F_i‖_t − ‖F_i‖_{t−1}| / dt, 10⁴ )`. **Use:** how fast the force rises at
touchdown.

#### `foot_descent_penalty` (gpr:774) — REMOVED
`f = [moving] · Σ_feet first_i · ( clamp(−v_z,i(t−1), 0, 1.5) / 1.5 )²`. **Use:** penalises the foot's downward speed
just before landing, the cause rather than the resulting force.

#### `undesired_contacts` (gpr:204) — REMOVED
`f = Σ_bodies [ max over history ‖F‖ > threshold ]`. **Use:** count of bodies (knees, trunk) touching the ground.

#### `undesired_load_bearing_contacts` (gpr:222) — REMOVED
Same count, but only contacts where `|F_z| ≥ ‖F_xy‖` (carrying weight), or any contact above a second threshold.
**Use:** charge a shin resting on a step, not one brushing a riser.

#### `feet_slide` (gpr:715) — REMOVED
`f = Σ_feet [in contact] · ‖v_xy,foot‖`. **Use:** feet slipping while planted (for legs; wheels are meant to roll).

### Gait (legged robots)

#### `feet_air_time` (gpr:182) — REMOVED
`f = [‖c_xy‖ > 0.1] · Σ_feet first_i · (t_air,last − threshold)`. **Use:** rewards steps longer than `threshold`
(the legged_gym classic). Can be negative for short steps.

#### `air_time_variance_penalty` (gpr:431) — REMOVED
`f = [moving] · Σ_{diagonal pairs (FL,RR), (FR,RL)} [ Var(t_air,last) + Var(t_contact,last) ]`, times clipped at 0.5 s.
**Use:** equal timing within each trot pair.

#### `ipsilateral_foot_distance` (gpr:695) — REMOVED
`f = [moving] · Σ_{sides} max(d_min − ‖p_front − p_rear‖_xy, 0)²`. **Use:** same-side front and rear feet must not
come too close.

#### `foot_clearance_reward` (gpr:842) — REMOVED
```
deficit = clamp(target − clearance, 0, 0.25);   excess = clamp(clearance − target, 0, 0.25)
f = [moving] · Σ_feet [in swing] · ( s(deficit) + w_over · s(excess) ),   s = square, or Huber with huber_knee
```
**Use:** swing feet lifted to a target height above the local terrain. Needs a per-foot height sensor.

#### `raibert_foothold_reward` (gpr:457) — REMOVED
```
dp_i = ½ T_stance · v_ref,i + k_raibert (v − c) + k_cent · ½√(h/g) · c_wz · (v_ref,y, −v_ref,x)
f    = gate · Σ_feet first_i · exp( −(‖p_foot,i − p_hip,i − dp_i‖ / 0.12)² )
```
**Use:** rewards placing each foot where the Raibert heuristic says it should land for the commanded speed.

#### `gait_cadence_reward` (gpr:1393) — REMOVED
```
f(v), duty(v) from _gait_freq_duty;  T_swing = (1 − duty)/f,  T_stance = duty/f
f = gate · Σ_feet [ first_contact · exp(−((t_air − T_swing)/σ)²) + first_air · exp(−((t_contact − T_stance)/σ)²) ]
```
**Use:** step and stance durations matching a trot cadence that speeds up with velocity.

#### `GaitReward` (class, gpr:1425) — REMOVED
```
sync(a,b)  = exp( −( min((t_air,a − t_air,b)², e²) + min((t_con,a − t_con,b)², e²) ) / std )
async(a,b) = exp( −( min((t_air,a − t_con,b)², e²) + min((t_con,a − t_air,b)², e²) ) / std )
f = [active] · sync(FL,RR) · sync(FR,RL) · async(FL,FR) · async(RR,RL) · async(FL,RL) · async(FR,RR)
```
**Use:** diagonal feet in phase and the other pairs out of phase, i.e. a trot. Pairs are hard-coded to (0,3), (1,2).

#### `_gait_freq_duty` (gpr:1368), `_gait_ref_gate` (gpr:1375) — REMOVED (helpers)
`f = clamp(1.2 + 0.5 v_ref, 1.2, 3.0)` Hz; duty falls 0.5 → 0.3 between 1 and 2 m/s. The gate is
`motion ramp × exp(−excess tilt²) × exp(−excess roll/pitch rate²) × exp(−excess tracking error²)`, so gait rewards
only apply while moving and stable.

### Stall recovery

#### `stall_gate` (gpr:1253) — REMOVED (helper)
`stalled = [‖c_xy‖ > threshold] · [v_xy · ĉ < bar]`, `bar` fixed or `clip(frac · ‖c_xy‖, min, max)`. **Use:** the
shared "commanded to move but not moving" test.

#### `body_lift_when_stalled` (gpr:1229) — REMOVED
`f = [‖c_xy‖ > 0.1 and v_xy · ĉ < 0.3] · clamp(v_z,w, 0, 0.5)`. **Use:** raise the body when stuck.

#### `feet_clearance_when_stalled` (gpr:1291) — REMOVED
`f = stalled · Σ_feet clamp(clearance − 0.08, 0, 0.22)`. **Use:** lift the feet high when stuck.

#### `lift_limb_on_face_contact` (gpr:1322) — REMOVED
`f = Σ_feet [horizontal-dominant contact > 10 N] · stalled · clamp(v_z,foot − v_z,base, 0, 0.5)`. **Use:** lift a foot
that is pushing against a riser face.

### Misc

#### `is_terminated` (gpr:302) — REMOVED
`f = [terminated, not timed out]`. A copy of mjlab's `is_terminated` (the fall penalty).

#### `_cmd_norm` (gpr:311) — HELPER
`‖c_xy‖ + |c_wz|`. The "is a command active" measure used by `soft_landing` and others.

---

## Appendix A — mjlab's own reward functions (in the installed package, not this repo)

Before the cleanup `mdp/__init__.py` star-imported these into our `mdp` package; it no longer does. Seven names
also existed in `go2_parity_rewards.py` with different code (marked ⚠); of those, `joint_torques_l2` and
`soft_landing` were kept in our `rewards.py`, so `xterra mdp.soft_landing` is ours and mjlab's is separate.

| Function | Location | Form |
|---|---|---|
| `is_alive` | `mjlab/envs/mdp/rewards.py:22` | 1 while not terminated |
| `is_terminated` ⚠ | `mjlab/envs/mdp/rewards.py:27` | 1 on a non-timeout termination |
| `joint_torques_l2` ⚠ | `mjlab/envs/mdp/rewards.py:32` | `Σ τ²` |
| `joint_vel_l2` | `mjlab/envs/mdp/rewards.py:42` | `Σ q̇²` |
| `joint_acc_l2` ⚠ | `mjlab/envs/mdp/rewards.py:50` | `Σ q̈²` |
| `action_rate_l2` ⚠ | `mjlab/envs/mdp/rewards.py:58` | `Σ (a_t − a_{t−1})²` |
| `action_acc_l2` | `mjlab/envs/mdp/rewards.py:68` | `Σ (a_t − 2a_{t−1} + a_{t−2})²` |
| `joint_pos_limits` ⚠ | `mjlab/envs/mdp/rewards.py:81` | Distance past the soft joint limits |
| `flat_orientation_l2` ⚠ | `mjlab/envs/mdp/rewards.py:153` | `g_x² + g_y²` |
| `track_linear_velocity` | `mjlab/tasks/velocity/mdp/rewards.py:27` | exp kernel on xy speed, with a z penalty |
| `track_angular_velocity` | `mjlab/tasks/velocity/mdp/rewards.py:47` | exp kernel on yaw rate, with a roll/pitch penalty |
| `self_collision_cost` | `mjlab/tasks/velocity/mdp/rewards.py:162` | Self-contact count |
| `body_angular_velocity_penalty` | `mjlab/tasks/velocity/mdp/rewards.py:184` | Body angular velocity |
| `angular_momentum_penalty` | `mjlab/tasks/velocity/mdp/rewards.py:196` | Whole-body angular momentum |
| `feet_air_time` ⚠ | `mjlab/tasks/velocity/mdp/rewards.py:209` | Step length reward |
| `feet_clearance` | `mjlab/tasks/velocity/mdp/rewards.py:241` | Swing foot height |
| `feet_slip` | `mjlab/tasks/velocity/mdp/rewards.py:326` | Foot sliding in contact |
| `soft_landing` ⚠ | `mjlab/tasks/velocity/mdp/rewards.py:356` | Touchdown impact |

## Appendix B — the 25 active terms at a glance

Weights and parameters are set in `config/dhav1w/reward_weights.py` (`build_rewards()`). All functions are in
`mdp/rewards.py`; the `xr.`/`gpr.` prefixes below show which old file each came from.

| Term | Weight | Function |
|---|---|---|
| `track_lin_vel_x` | +1.0 | `xr.track_lin_vel_x_percmd_exp` |
| `track_lin_vel_x_lin` | +0.3 | `xr.track_lin_vel_x_lin` |
| `track_lin_vel_y` | +1.0 | `xr.track_lin_vel_y_percmd_exp` |
| `track_lin_vel_y_lin` | +0.3 | `xr.track_lin_vel_y_lin` |
| `track_avg_lin_vel_xy` | +0.5 | `xr.track_avg_lin_vel_xy_percmd_exp` |
| `track_ang_vel_z` | +1.0 | `xr.track_ang_vel_z_percmd_exp` |
| `directional_progress` | +1.0 | `gpr.directional_progress` |
| `off_direction` | −0.5 | `gpr.off_direction_penalty` |
| `lin_vel_z` | −2.0 | `gpr.lin_vel_z_l2` |
| `ang_vel_xy` | −0.05 | `gpr.ang_vel_xy_l2` |
| `flat_orientation` | −2.5 | `xr.orientation_command_terrain_relative` |
| `base_height` | −5.0 | `xr.base_height_command` |
| `joint_pos_penalty` | −0.5 | `xr.joint_pos_penalty` |
| `joint_deviation_hip` | −0.1 | `gpr.joint_deviation_l1` |
| `stand_still` | −0.5 | `gpr.stand_still` |
| `no_command_motion` | −0.005 | `xr.no_command_base_velocity` |
| `joint_torques` | −2e-5 | `gpr.joint_torques_l2` |
| `action_rate` | −0.08 | `xr.action_rate_l2_term` (legs) |
| `smoothness` | −0.04 | `xr.smoothness_term` (legs) |
| `wheel_action_rate` | −0.01 | `xr.action_rate_l2_term` (wheels) |
| `wheel_action_smoothness` | −0.005 | `xr.smoothness_term` (wheels) |
| `wheel_air_dwell` | −1.0 | `xr.wheel_air_dwell` |
| `wheel_contact_cycles` | −0.005 | `xr.wheel_touchdown_rate` |
| `soft_landing` | −0.002 | `gpr.soft_landing` |
| `ground_reaction_force_moving` | −2e-5 | `xr.ground_reaction_force_when_moving` |

## Removed functions (69)

Deleted in the 2026-11-23 cleanup because nothing called them. Formulas are in the entries above; the code is at
`a1e4d1b`.

| # | Function | Was in | What it was for |
|---|---|---|---|
| 1 | `energy_consumption` | `mdp/rewards.py:22` | Energy use `Σ\|τ q̇\|` |
| 2 | `joint_displacement_l1` | `mdp/rewards.py:41` | Pose deviation, all joints, L1 |
| 3 | `stand_still_penalty` | `mdp/rewards.py:50` | Pose deviation at zero command |
| 5 | `feet_air_time_variance` | `mdp/rewards.py:124` | Even swing durations across feet |
| 6 | `orientation_command` | `mdp/rewards.py:155` | Body tilt vs commanded pitch/roll |
| 10 | `track_lin_vel_xy_percmd_exp` | `mdp/rewards.py:285` | xy speed tracking, command-scaled width |
| 16 | `mechanical_power_pos` | `mdp/rewards.py:467` | Positive mechanical work only |
| 17 | `_reserve_bounds` | `mdp/rewards.py:477` | Motor speed/torque limits per joint |
| 18 | `torque_reserve` | `mdp/rewards.py:499` | Stay below the motor's torque-speed curve |
| 19 | `joint_velocity_reserve` | `mdp/rewards.py:533` | Stay below each motor's no-load speed |
| 22 | `track_lin_vel_x_exp` | `mdp/rewards.py:671` | Forward tracking, fixed width |
| 24 | `track_lin_vel_y_exp` | `mdp/rewards.py:717` | Sideways tracking, fixed width |
| 26 | `joint_mirror` | `mdp/rewards.py:756` | Left/right joint symmetry |
| 28 | `orientation_command_slope_gated` | `mdp/rewards.py:889` | Body tilt vs command, relaxed on slopes |
| 29 | `pitch_up_when_stalled_at_step` | `mdp/rewards.py:923` | Nose up when a foot is jammed on a step |
| 30 | `pitch_up_on_limb_contact` | `mdp/rewards.py:996` | Nose up when a hip hits a step |
| 31 | `feet_nominal_position` | `mdp/rewards.py:1091` | Feet near their default stance position |
| 32 | `feet_distance_from_hips` | `mdp/rewards.py:1207` | Name says feet-to-hip distance; code is joint deviation |
| 36 | `action_saturation_l2_term` | `mdp/rewards.py:1321` | Actions beyond their useful range |
| 42 | `ground_reaction_force_when_stalled` | `mdp/rewards.py:1559` | Uneven wheel load while parked |
| 43 | `foot_trapped_under_step` | `mdp/rewards.py:1602` | Free a foot hooked under a step |
| 44 | `stance_contact_when_still` | `mdp/rewards.py:1667` | Feet down while commanded to stand |
| 45 | `track_lin_vel_axis_exp` | `mdp/rewards.py:1708` | Per-axis tracking with cross-axis width |
| 46 | `track_avg_lin_vel_axis_exp` | `mdp/rewards.py:1752` | Same, on the 1 s average |
| 47 | `support_polygon_margin` | `mdp/rewards.py:1808` | Distance of a point to the support polygon |
| 48 | `_whole_body_com_state` | `mdp/rewards.py:1896` | Whole-robot COM position and velocity |
| 49 | `com_outside_support_polygon` | `mdp/rewards.py:1924` | COM leaving the support polygon |
| 50 | `terminated_after_iters` | `mdp/rewards.py:2031` | Fall penalty that switches on late |
| 51 | `track_lin_vel_xy_exp` | `mdp/go2_parity_rewards.py:41` | xy tracking, fixed width |
| 52 | `track_avg_lin_vel_xy_exp` | `mdp/go2_parity_rewards.py:56` | 1 s-averaged xy tracking, fixed width |
| 53 | `track_ang_vel_z_exp` | `mdp/go2_parity_rewards.py:96` | Yaw tracking, fixed width |
| 56 | `flat_orientation_l2` | `mdp/go2_parity_rewards.py:149` | Body not level |
| 58 | `action_rate_l2` | `mdp/go2_parity_rewards.py:163` | Action change, all 16 actions |
| 59 | `feet_air_time` | `mdp/go2_parity_rewards.py:182` | Longer steps |
| 60 | `undesired_contacts` | `mdp/go2_parity_rewards.py:204` | Bodies touching the ground that shouldn't |
| 61 | `undesired_load_bearing_contacts` | `mdp/go2_parity_rewards.py:222` | Same, only weight-bearing contacts |
| 62 | `joint_mirror` | `mdp/go2_parity_rewards.py:264` | Left/right symmetry (older copy of #26) |
| 63 | `is_terminated` | `mdp/go2_parity_rewards.py:302` | Fall indicator (copy of mjlab's) |
| 65 | `joint_acc_l2_clamped` | `mdp/go2_parity_rewards.py:316` | Joint acceleration, bounded |
| 66 | `joint_torque_rate_l2` | `mdp/go2_parity_rewards.py:350` | Torque slew rate |
| 67 | `joint_acc_l2` | `mdp/go2_parity_rewards.py:398` | Joint acceleration |
| 68 | `energy` | `mdp/go2_parity_rewards.py:403` | Energy use (same as #1) |
| 69 | `smoothness` | `mdp/go2_parity_rewards.py:411` | Action jerk, all 16 actions |
| 70 | `pitch_orientation_l2` | `mdp/go2_parity_rewards.py:426` | Body pitch |
| 71 | `air_time_variance_penalty` | `mdp/go2_parity_rewards.py:431` | Even timing within diagonal foot pairs |
| 72 | `raibert_foothold_reward` | `mdp/go2_parity_rewards.py:457` | Foot placement by the Raibert heuristic |
| 74 | `base_height` | `mdp/go2_parity_rewards.py:521` | Ride height vs a fixed target |
| 76 | `slope_aligned_orientation` | `mdp/go2_parity_rewards.py:553` | Body parallel to the slope |
| 77 | `flat_orientation_slope_gated` | `mdp/go2_parity_rewards.py:586` | Body level, relaxed on slopes |
| 78 | `joint_pos_limits` | `mdp/go2_parity_rewards.py:610` | Joints near their soft limits |
| 79 | `joint_vel_limits` | `mdp/go2_parity_rewards.py:623` | Joints above a speed limit |
| 81 | `joint_pos_penalty` | `mdp/go2_parity_rewards.py:669` | Duplicate of #37 |
| 82 | `ipsilateral_foot_distance` | `mdp/go2_parity_rewards.py:695` | Same-side feet too close |
| 83 | `feet_slide` | `mdp/go2_parity_rewards.py:715` | Feet sliding while in contact |
| 85 | `soft_landing_impulse_rate` | `mdp/go2_parity_rewards.py:755` | Force rise rate at touchdown |
| 86 | `foot_descent_penalty` | `mdp/go2_parity_rewards.py:774` | Downward foot speed at touchdown |
| 87 | `foot_clearance_reward` | `mdp/go2_parity_rewards.py:842` | Swing feet high enough |
| 90 | `_terrain_h_ahead` | `mdp/go2_parity_rewards.py:1025` | Terrain height ahead |
| 91 | `directional_pull` | `mdp/go2_parity_rewards.py:1050` | Signed velocity along the command, incl. climbing |
| 92 | `terrain_height_gain` | `mdp/go2_parity_rewards.py:1114` | Gaining terrain height |
| 94 | `body_lift_when_stalled` | `mdp/go2_parity_rewards.py:1229` | Raise the body when stuck |
| 95 | `stall_gate` | `mdp/go2_parity_rewards.py:1253` | "Commanded but not moving" test |
| 96 | `feet_clearance_when_stalled` | `mdp/go2_parity_rewards.py:1291` | Lift feet when stuck |
| 97 | `lift_limb_on_face_contact` | `mdp/go2_parity_rewards.py:1322` | Lift a limb pushing on a step face |
| 98 | `flipped_over_penalty` | `mdp/go2_parity_rewards.py:1359` | Body turning upside down |
| 99 | `_gait_freq_duty` | `mdp/go2_parity_rewards.py:1368` | Gait frequency and duty factor from speed |
| 100 | `_gait_ref_gate` | `mdp/go2_parity_rewards.py:1375` | When gait rewards apply |
| 101 | `gait_cadence_reward` | `mdp/go2_parity_rewards.py:1393` | Step timing matching a trot cadence |
| 102 | `GaitReward` | `mdp/go2_parity_rewards.py:1425` | Diagonal feet in sync (trot) |
