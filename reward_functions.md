# DHAV1W Phase 1 Reward & Penalty Reference Guide

This document provides a comprehensive mathematical, code-level, and control-engineering reference for the reward and penalty functions used in **Phase 1** of the DHAV1W wheeled-quadruped policy training (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` and `xTerra-Mjlab-Velocity-Flat-HInf-Dhav1w-Phase1`).

---

## 1. System Overview & Conventions

### Actuator & Action Space (16 DoF)
* **Leg Joints (12 DoF):** Position targets $q_{\text{target}}$ relative to nominal default angles.
  * Controlled via `POS_ACTION_TERMS = ("Pos_FL", "Pos_FR", "Pos_RL", "Pos_RR")`.
  * Joint order per leg: Hip Abduction/Adduction (`.*_hip_joint`), Thigh Pitch (`.*_thigh_joint`), Calf Pitch (`.*_calf_joint`).
* **Wheel Joints (4 DoF):** Direct continuous wheel angular velocity targets $\dot{q}_{\text{wheel}}$.
  * Controlled via `VEL_ACTION_TERMS = ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")`.
  * Joint pattern: `.*_wheel_joint`. Wheel nominal radius $r = 0.086\,\text{m}$.

### Command Space (6-D)
* **Twist Command ($3\text{D}$):** $[v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}]$ in the robot **base link frame**.
* **Base Pose Command ($3\text{D}$):** $[h^{\text{cmd}}, \theta_{\text{pitch}}^{\text{cmd}}, \phi_{\text{roll}}^{\text{cmd}}]$ defining clearance and chassis attitude relative to the ground.

### Coordinate Frames
* **Base Frame ($\mathcal{B}$):** $+X$ forward, $+Y$ left, $+Z$ up. Velocities $v_{x, b}, v_{y, b}, v_{z, b}$ and angular rates $\omega_{x, b}, \omega_{y, b}, \omega_{z, b}$.
* **World Frame ($\mathcal{W}$):** Inertial navigation frame. Used for global path anchors and directional progress.

---

## 2. Quick Reference Table

| Category | Term Name | Weight | Function Reference | Primary Purpose |
| :--- | :--- | :---: | :--- | :--- |
| **Tracking** | `track_lin_vel_x` | `+1.0` | `xr.track_lin_vel_x_percmd_exp` | Exponential forward speed tracking with adaptive kernel width $\sigma_x$ |
| | `track_lin_vel_x_lin` | `+0.3` | `xr.track_lin_vel_x_lin` | Linear forward speed tracking (prevents vanishing gradients) |
| | `track_lin_vel_y` | `+1.0` | `xr.track_lin_vel_y_percmd_exp` | Exponential lateral speed tracking with tight $\sigma_y$ |
| | `track_lin_vel_y_lin` | `+0.3` | `xr.track_lin_vel_y_lin` | Linear lateral speed tracking |
| | `track_avg_lin_vel_xy` | `+0.5` | `xr.track_avg_lin_vel_xy_percmd_exp` | 1-second EMA horizontal speed tracking (filters gait jitter) |
| | `track_ang_vel_z` | `+1.0` | `xr.track_ang_vel_z_percmd_exp` | Exponential yaw rate tracking ($\omega_z$) |
| | `directional_progress` | `+1.0` | `gpr.directional_progress` | High-water-mark displacement along commanded world heading |
| **Stability** | `lin_vel_z` | `-2.0` | `gpr.lin_vel_z_l2` | Penalizes vertical bouncing and porpoising ($v_z^2$) |
| | `ang_vel_xy` | `-0.05` | `gpr.ang_vel_xy_l2` | Penalizes roll and pitch wobbling ($\omega_x^2 + \omega_y^2$) |
| | `flat_orientation` | `-2.5` | `xr.orientation_command_terrain_relative` | Aligns chassis attitude with commanded roll/pitch & terrain slope |
| | `base_height` | `-5.0` | `xr.base_height_command` | Enforces commanded chassis clearance $(h - h^{\text{cmd}})^2$ |
| **Actuation** | `joint_torques` | `-2.0e-5` | `gpr.joint_torques_l2` | Minimizes leg motor torque squared $\sum \tau_{\text{leg}}^2$ ($I^2R$ heat) |
| | `action_rate` | `-0.08` | `xr.action_rate_l2_term` | First difference on leg position targets $(a_t - a_{t-1})^2$ |
| | `smoothness` | `-0.04` | `xr.smoothness_term` | Second difference (jerk) on leg position targets |
| | `wheel_action_rate` | `-0.01` | `xr.action_rate_l2_term` | Rate penalty on wheel velocity commands (lightly weighted) |
| | `wheel_action_smoothness` | `-0.005` | `xr.smoothness_term` | Second difference (jerk) on wheel velocity commands |
| **Wheel Contacts** | `wheel_air_dwell` | `-1.0` | `xr.wheel_air_dwell` | Penalizes prolonged airborne time per wheel (anti-3-wheeling) |
| | `wheel_contact_cycles` | `-0.005` | `xr.wheel_touchdown_rate` | Touchdowns per second (prevents micro-hopping exploit) |
| | `soft_landing` | `-2.0e-3` | `gpr.soft_landing` | Penalizes peak impact force on initial wheel touchdown |
| | `ground_reaction_force_moving` | `-2.0e-5` | `xr.ground_reaction_force_when_moving` | Penalizes excess normal contact force over $100\,\text{N}$ per wheel |
| **Posture & Idle** | `joint_deviation_hip` | `-0.10` | `gpr.joint_deviation_l1` | L1 deviation of hip abduction joints (prevents splaying legs) |
| | `joint_pos_penalty` | `-0.50` | `xr.joint_pos_penalty` | L2 leg joint deviation from nominal ($3\times$ heavier when idle) |
| | `stand_still` | `-0.5` | `gpr.stand_still` | Penalizes leg position error when commanded and measured stopped |
| | `no_command_motion` | `-5.0e-3` | `xr.no_command_base_velocity` | Penalizes base velocities and wheel spin during zero-command |
| | `off_direction` | `-0.5` | `gpr.off_direction_penalty` | Penalizes backwards or excessive lateral drift in world frame |

---

## 3. Command Tracking & Directional Rewards (Positive)

### 3.1 `track_lin_vel_x`
* **Weight:** `1.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_lin_vel_x_percmd_exp`
* **Parameters:** `{"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.25}` *(in High-Speed: `std_max = 0.4`)*
* **Mathematical Formula:**
  $$R = \exp\left( - \frac{(v_{x, b}^{\text{cmd}} - v_{x, b})^2}{\sigma_x^2} \right)$$
  $$\sigma_x = \text{clip}\left( k \cdot |v_{x, b}^{\text{cmd}}|, \sigma_{\min}, \sigma_{\max} \right)$$
* **Syntax & Mechanics:**
  Calculates error between the forward velocity component of `env.command_manager.get_command("twist")[:, 0]` and `asset.data.root_link_lin_vel_b[:, 0]`.
* **Physics & Intuition:**
  A Gaussian-shaped tracking kernel. Crucially, the bandwidth $\sigma_x$ scales with the commanded speed ($k = 0.4$). At standing ($v_x^{\text{cmd}} = 0$), $\sigma_x = 0.1\,\text{m/s}$, enforcing tight zero-drift tracking. At high speed, $\sigma_x$ widens up to $\sigma_{\max}$ so that reasonable tracking errors retain sufficient gradient.
* **Debugging Note:** If $\sigma_{\max}$ is left too small when commanding high velocities (e.g. $3.0\,\text{m/s}$), an error of $1.0\,\text{m/s}$ causes the exponential term to underflow ($\exp(-16) \approx 10^{-7}$), killing policy gradient and causing the robot to stop moving.

---

### 3.2 `track_lin_vel_x_lin`
* **Weight:** `0.3`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_lin_vel_x_lin`
* **Parameters:** `{"command_name": "twist", "scale": 5.0}`
* **Mathematical Formula:**
  $$R = \text{clamp}\left( 1.0 - \frac{|v_{x, b}^{\text{cmd}} - v_{x, b}|}{\text{scale}}, 0.0, 1.0 \right)$$
* **Syntax & Mechanics:**
  Evaluates absolute velocity difference divided by `scale = 5.0`, subtracted from 1.0 and clamped to $[0, 1]$.
* **Physics & Intuition:**
  Linear alternative that remedies the vanishing tail of exponential kernels. Across the entire $[-2, 5]\,\text{m/s}$ velocity range, it exerts a constant non-vanishing gradient of $1 / \text{scale} = 0.2$. It guides the policy toward the command even from huge initial speed errors.

---

### 3.3 `track_lin_vel_y`
* **Weight:** `1.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_lin_vel_y_percmd_exp`
* **Parameters:** `{"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.25}`
* **Mathematical Formula:**
  $$R = \exp\left( - \frac{(v_{y, b}^{\text{cmd}} - v_{y, b})^2}{\sigma_y^2} \right), \quad \sigma_y = \text{clip}\left( k \cdot |v_{y, b}^{\text{cmd}}|, \sigma_{\min}, \sigma_{\max} \right)$$
* **Syntax & Mechanics:**
  Evaluates lateral velocity $v_{y, b}$ error against command index `1`.
* **Physics & Intuition:**
  Wheeled robots are primarily non-holonomic or skid-steered. A tight $\sigma_{\max} = 0.25\,\text{m/s}$ ensures the policy is strictly penalized for lateral sliding, sideways drift, and uncontrolled scrub during forward locomotion.

---

### 3.4 `track_lin_vel_y_lin`
* **Weight:** `0.3`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_lin_vel_y_lin`
* **Parameters:** `{"command_name": "twist", "scale": 2.5}`
* **Mathematical Formula:**
  $$R = \text{clamp}\left( 1.0 - \frac{|v_{y, b}^{\text{cmd}} - v_{y, b}|}{2.5}, 0.0, 1.0 \right)$$
* **Physics & Intuition:**
  Linear support kernel on lateral velocity that pulls any extreme sideways skid back toward zero with constant slope.

---

### 3.5 `track_avg_lin_vel_xy`
* **Weight:** `0.5`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_avg_lin_vel_xy_percmd_exp`
* **Parameters:** `{"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.3, "window_s": 1.0}` *(in High-Speed: `std_max = 0.27`)*
* **Mathematical Formula:**
  $$\bar{\mathbf{v}}_{xy, t} = (1 - \alpha) \bar{\mathbf{v}}_{xy, t-1} + \alpha \mathbf{v}_{xy, t}, \quad \alpha = \frac{\Delta t}{\text{window\_s}}$$
  $$R = \exp\left( - \left[ \frac{(v_x^{\text{cmd}} - \bar{v}_x)^2}{\sigma_x^2} + \frac{(v_y^{\text{cmd}} - \bar{v}_y)^2}{\sigma_y^2} \right] \right)$$
* **Syntax & Mechanics:**
  Maintains an internal EMA buffer `env._xt_avgvel_ema` updated every control step.
* **Physics & Intuition:**
  Rewards mean steady-state speed rather than instantaneous velocity spikes. It filters out stride-frequency accelerations/decelerations and prevents burst-and-coast gait churn.

---

### 3.6 `track_ang_vel_z`
* **Weight:** `1.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_ang_vel_z_percmd_exp`
* **Parameters:** `{"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.25}`
* **Mathematical Formula:**
  $$R = \exp\left( - \frac{(\omega_{z, b}^{\text{cmd}} - \omega_{z, b})^2}{\sigma_{\omega}^2} \right), \quad \sigma_{\omega} = \text{clip}(k \cdot |\omega_{z, b}^{\text{cmd}}|, 0.1, 0.25)$$
* **Physics & Intuition:**
  Direct yaw rate tracking for heading adjustments and skid-steering turns. Operating in $\text{rad/s}$, it evaluates whether the differential wheel speeds and leg positions yield the exact desired rotation rate.

---

### 3.7 `directional_progress`
* **Weight:** `1.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.directional_progress`
* **Parameters:** `{"command_name": "twist", "command_threshold": 0.1, "max_progress_rate": 2.0}` *(in High-Speed: `max_progress_rate = 3.0`)*
* **Mathematical Formula:**
  Let $\mathbf{d}_{\mathcal{W}}$ be the commanded unit heading vector in world coordinates, evolved by integrating $\omega_z^{\text{cmd}}$.
  $$\text{proj}_t = (\mathbf{x}_{\text{base}, t} - \mathbf{x}_{\text{anchor}}) \cdot \mathbf{d}_{\mathcal{W}}$$
  $$\Delta \text{progress} = \max\left(0, \; \text{proj}_t - \text{high\_water\_mark}_{t-1}\right)$$
  $$R = \min\left(\frac{\Delta \text{progress}}{\Delta t}, \; \text{max\_progress\_rate}\right)$$
* **Syntax & Mechanics:**
  Tracks cumulative projection along the active heading line. The high water mark only updates when forward progress exceeds previous maximums in the current leg.
* **Physics & Intuition:**
  **Anti-Exploit Design:** Standard progress rewards ($\mathbf{v} \cdot \mathbf{d}$) reward oscillating back and forth against a wall. A high-water-mark structure guarantees that oscillating or retrying earns **zero** reward until the robot crosses its prior frontier, forcing true forward displacement.

---

## 4. Base & Body Stability Penalties

### 4.1 `lin_vel_z`
* **Weight:** `-2.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.lin_vel_z_l2`
* **Mathematical Formula:**
  $$P = v_{z, b}^2$$
* **Syntax & Mechanics:**
  `torch.square(asset.data.root_link_lin_vel_b[:, 2])`.
* **Physics & Intuition:**
  Penalizes vertical chassis motion. Suppresses bouncing, wheel hopping, porpoising, and uncontrolled suspension resonance.

---

### 4.2 `ang_vel_xy`
* **Weight:** `-0.05`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.ang_vel_xy_l2`
* **Mathematical Formula:**
  $$P = \omega_{x, b}^2 + \omega_{y, b}^2$$
* **Syntax & Mechanics:**
  `torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)`.
* **Physics & Intuition:**
  Penalizes base roll and pitch angular rates. Keeps the chassis flat and prevents lateral rocking or nose-diving during sudden acceleration/braking.

---

### 4.3 `flat_orientation`
* **Weight:** `-2.5`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.orientation_command_terrain_relative`
* **Parameters:** `{"command_name": "base_pose", "sensor_names": (), "max_slope_deg": 40.0}`
* **Mathematical Formula:**
  Computes projected gravity $\mathbf{g}_b = \mathbf{R}_b^T \hat{\mathbf{n}}_{\text{terrain}}$, where $\hat{\mathbf{n}}$ is the terrain surface normal (or $[0, 0, -1]^T$ on flat ground).
  $$P = \| \mathbf{g}_{b, xy} - \mathbf{g}_{b, xy}^{\text{cmd}} \|^2$$
* **Physics & Intuition:**
  Penalizes chassis tilt relative to the local terrain plane. On flat ground, it forces the torso to remain horizontal ($g_{x, b} \approx 0, g_{y, b} \approx 0$). On slopes, it expects the torso to match the terrain angle.

---

### 4.4 `base_height`
* **Weight:** `-5.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.base_height_command`
* **Parameters:** `{"command_name": "base_pose", "height_sensor_name": None}`
* **Mathematical Formula:**
  $$P = (z_{\text{base}} - h^{\text{cmd}})^2$$
* **Physics & Intuition:**
  Strong penalty for deviating from the commanded stance clearance $h^{\text{cmd}}$. Prevents the chassis from dragging on the floor or hyperextending into stiff, non-compliant leg configurations.

---

## 5. Actuator Effort & Action Smoothness Penalties

### 5.1 `joint_torques`
* **Weight:** `-2.0e-5`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.joint_torques_l2`
* **Parameters:** `SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)`
* **Mathematical Formula:**
  $$P = \sum_{i \in \text{legs}} \tau_i^2$$
* **Syntax & Mechanics:**
  Extracts actuator force `asset.data.qfrc_actuator[:, leg_joint_ids]` and sums squared magnitudes across all 12 leg joints.
* **Physics & Intuition:**
  Directly penalizes electric motor resistive heating ($I^2 R \propto \tau^2$) on hip, thigh, and calf motors.

---

### 5.2 `action_rate` (Leg Position Targets)
* **Weight:** `-0.08`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.action_rate_l2_term`
* **Parameters:** `{"action_term_names": POS_ACTION_TERMS}`
* **Mathematical Formula:**
  $$P = \sum_{j \in \text{leg actions}} (a_{j, t} - a_{j, t-1})^2$$
* **Physics & Intuition:**
  First-difference rate of change on leg position targets. Encourages continuous, low-bandwidth joint trajectory commands and protects gearboxes from shock.

---

### 5.3 `smoothness` (Leg Position Jerk)
* **Weight:** `-0.04`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.smoothness_term`
* **Parameters:** `{"action_term_names": POS_ACTION_TERMS}`
* **Mathematical Formula:**
  $$P = \sum_{j \in \text{leg actions}} (a_{j, t} - 2a_{j, t-1} + a_{j, t-2})^2$$
* **Physics & Intuition:**
  Second-difference (jerk) penalty. While a constant velocity ramp pays `action_rate` but has zero jerk, high-frequency back-and-forth chatter has large second differences. This term targets and eliminates actuator buzzing.

---

### 5.4 `wheel_action_rate` (Wheel Velocity Targets)
* **Weight:** `-0.01`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.action_rate_l2_term`
* **Parameters:** `{"action_term_names": VEL_ACTION_TERMS}`
* **Mathematical Formula:**
  $$P = \sum_{w \in \text{wheels}} (a_{w, t} - a_{w, t-1})^2$$
* **Physics & Intuition:**
  **Decoupled Action Penalty:** The wheel action rate penalty is intentionally $8\times$ smaller than leg `action_rate`. Wheels must accelerate rapidly to track speeds and overcome terrain resistance; a heavy penalty on wheel actions causes sluggish speed tracking and standing-still failure.

---

### 5.5 `wheel_action_smoothness` (Wheel Velocity Jerk)
* **Weight:** `-0.005`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.smoothness_term`
* **Parameters:** `{"action_term_names": VEL_ACTION_TERMS}`
* **Mathematical Formula:**
  $$P = \sum_{w \in \text{wheels}} (a_{w, t} - 2a_{w, t-1} + a_{w, t-2})^2$$
* **Physics & Intuition:**
  Suppresses high-frequency chatter in wheel angular velocity commands.

---

## 6. Wheel Contact Dynamics & Ground Reaction Penalties

### 6.1 `wheel_air_dwell`
* **Weight:** `-1.0`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.wheel_air_dwell`
* **Parameters:** `{"sensor_name": "wheels_ground_contact", "grace": 0.01, "ramp": 0.04, "command_name": "twist", "relax_max": 0.5, "vy_ref": 0.7, "wz_ref": 2.0}`
* **Mathematical Formula:**
  For each wheel $i \in \{1, 2, 3, 4\}$ with continuous airborne time $t_{\text{air}, i}$:
  $$\text{dwell}_i = \text{clamp}\left( \frac{t_{\text{air}, i} - t_{\text{grace}}}{t_{\text{ramp}}}, 0.0, 1.0 \right)$$
  $$P = \frac{1}{4} \sum_{i=1}^4 \text{dwell}_i \cdot (1.0 - \text{relaxation})$$
  $$\text{relaxation} = \text{relax\_max} \cdot \text{clamp}\left( \frac{|v_y^{\text{cmd}}|}{v_{y, \text{ref}}} + \frac{|\omega_z^{\text{cmd}}|}{\omega_{z, \text{ref}}}, 0.0, 1.0 \right)$$
* **Syntax & Mechanics:**
  Reads contact sensor duration. $t_{\text{grace}} = 0.01\,\text{s}$ (10 ms), $t_{\text{ramp}} = 0.04\,\text{s}$ (40 ms).
* **Physics & Intuition:**
  **Anti-Three-Wheeling / Anti-Tripod Term:** A wheeled-quadruped easily falls into a local minimum where it lifts one leg permanently and drives on three wheels. This term begins penalizing any wheel after 10 ms in the air, saturating at full penalty after 50 ms. When the user commands aggressive yaw turning or lateral maneuvers, `relaxation` scales down the penalty by up to 50% because dynamic turns legitimately unload outside/inside wheels.

---

### 6.2 `wheel_contact_cycles`
* **Weight:** `-0.005`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.wheel_touchdown_rate`
* **Parameters:** `{"sensor_name": "wheels_ground_contact"}`
* **Mathematical Formula:**
  $$P = \frac{\sum_{i=1}^4 \mathbb{I}_{\text{first\_contact}, i}}{\Delta t}$$
* **Physics & Intuition:**
  **Anti-Exploit Companion to `wheel_air_dwell`:** Without this term, an RL policy can game `wheel_air_dwell` by tapping the wheel to the ground for 1 ms every 9 ms, resetting the $t_{\text{air}}$ clock before the grace window expires. By pricing every touchdown event per second, contact cycling and micro-hopping are directly penalized.

---

### 6.3 `soft_landing`
* **Weight:** `-2.0e-3`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.soft_landing`
* **Parameters:** `{"sensor_name": "wheels_ground_contact", "command_name": "twist", "command_threshold": 0.12}`
* **Mathematical Formula:**
  $$P = \sum_{i=1}^4 \left( \mathbb{I}_{\text{first\_contact}, i} \cdot \max_{t \in \text{history}} \|\mathbf{F}_{\text{contact}, i}(t)\| \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| > 0.12}$$
* **Physics & Intuition:**
  Penalizes the peak ground impact force at the exact instant a wheel touches the ground while moving. Forces the suspension to extend compliantly rather than slamming downward.

---

### 6.4 `ground_reaction_force_moving`
* **Weight:** `-2.0e-5`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.ground_reaction_force_when_moving`
* **Parameters:** `{"sensor_name": "wheels_ground_contact", "command_name": "twist", "command_threshold": 0.1, "reference_force": 100.0, "max_excess": 150.0}`
* **Mathematical Formula:**
  $$\text{excess}_i = \text{clamp}\left( \|\mathbf{F}_i\| - F_{\text{ref}}, \; 0.0, \; \text{max\_excess} \right)$$
  $$P = \left( \sum_{i=1}^4 \text{excess}_i^2 \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| > 0.1}$$
* **Physics & Intuition:**
  **Excess Force vs Raw Force:** Four wheels must support the robot mass $mg \approx 220\,\text{N}$ ($+10\,\text{kg}$ payload $\approx 330\,\text{N}$). Penalizing raw $\sum \|\mathbf{F}_i\|^2$ heavily penalizes the robot merely for standing up and supporting payload. By setting $F_{\text{ref}} = 100\,\text{N}$ per wheel, normal rolling support is completely free ($0$ penalty). Only violent overloading, wedging against obstacles, or severe landing spikes register.

---

## 7. Stance Posture & Stand-Still Constraints

### 7.1 `joint_deviation_hip`
* **Weight:** `-0.10`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.joint_deviation_l1`
* **Parameters:** `SceneEntityCfg("robot", joint_names=(".*_hip_joint",))`
* **Mathematical Formula:**
  $$P = \sum_{j \in \text{hip joints}} |q_j - q_j^{\text{nominal}}|$$
* **Physics & Intuition:**
  Penalizes hip abduction/adduction. Keeps the wheels directly aligned under the shoulder and hip joints in the sagittal plane, preventing the robot from splaying its legs outward ("doing the splits").

---

### 7.2 `joint_pos_penalty`
* **Weight:** `-0.50`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.joint_pos_penalty`
* **Parameters:** `{"command_name": "twist", "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES), "stand_still_scale": 3.0, "velocity_threshold": 0.1, "command_threshold": 0.1}`
* **Mathematical Formula:**
  $$P_{\text{base}} = \| \mathbf{q}_{\text{legs}} - \mathbf{q}_{\text{legs}}^{\text{nominal}} \|_2$$
  $$P = \begin{cases} 
  P_{\text{base}} & \text{if } \|\mathbf{v}^{\text{cmd}}\| > 0.1 \text{ or } \|\mathbf{v}_{\text{meas}}\| > 0.1 \\
  3.0 \cdot P_{\text{base}} & \text{if standing still}
  \end{cases}$$
  $$P \leftarrow P \cdot \frac{\text{clamp}(-g_{z, b}, 0.0, 0.7)}{0.7}$$
* **Physics & Intuition:**
  Enforces a clean default posture. When stationary, the penalty triples ($3\times$), pulling idle joints tightly to nominal. It is scaled by uprightness so a fallen robot is not penalized for its pose.

---

### 7.3 `stand_still`
* **Weight:** `-0.5`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.stand_still`
* **Parameters:** `{"command_name": "twist", "command_threshold": 0.1, "velocity_threshold": 0.1, "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}`
* **Mathematical Formula:**
  $$P = \left( \sum_{j \in \text{legs}} |q_j - q_j^{\text{nominal}}| \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| < 0.1} \cdot \mathbb{I}_{\|\mathbf{v}_{\text{meas}}\| < 0.1} \cdot \mathbb{I}_{\text{upright}}$$
* **Physics & Intuition:**
  Additional L1 pose gate ensuring all leg actuators settle into their exact nominal angles when stopped.

---

### 7.4 `no_command_motion`
* **Weight:** `-5.0e-3`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.rewards.no_command_base_velocity`
* **Parameters:** `{"command_name": "twist", "command_threshold": 0.1, "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)}`
* **Mathematical Formula:**
  $$P = \left( \|v_{xy, b}\|^2 + \omega_{z, b}^2 + \sum_{w=1}^4 \dot{q}_{\text{wheel}, w}^2 \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| < 0.1}$$
* **Physics & Intuition:**
  **Anti-Creep Term:** On wheeled platforms, exponential velocity tracking gives nearly full reward at low creep velocities ($\approx 0.05\,\text{m/s}$), leaving no gradient to brake the wheels completely. This term adds an explicit quadratic penalty on base linear/angular velocity AND wheel spin rate during zero-command periods, bringing the robot to a dead halt.

---

### 7.5 `off_direction`
* **Weight:** `-0.5`
* **Function:** `xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.off_direction_penalty`
* **Parameters:** `{"command_name": "twist", "lateral_scale": 0.5, "dead_zone": 0.1, "max_rate": 1.5, "command_threshold": 0.1}`
* **Mathematical Formula:**
  Let $\mathbf{d}_{\mathcal{W}}$ be the active heading unit vector in world coordinates, and $\mathbf{v}_{xy, \mathcal{W}}$ be horizontal world velocity:
  $$v_{\parallel} = \mathbf{v}_{xy, \mathcal{W}} \cdot \mathbf{d}_{\mathcal{W}}, \quad v_{\perp} = \| \mathbf{v}_{xy, \mathcal{W}} - v_{\parallel} \mathbf{d}_{\mathcal{W}} \|$$
  $$\text{back} = \text{clamp}(-v_{\parallel} - \text{dead\_zone}, \; 0, \infty)$$
  $$\text{side} = \text{clamp}(v_{\perp} - \text{dead\_zone}, \; 0, \infty)$$
  $$P = \text{clamp}(\text{back} + 0.5 \cdot \text{side}, \; 0, \; 1.5) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| > 0.1}$$
* **Physics & Intuition:**
  `directional_progress` only clamps at zero (does not punish retreat). This term actively penalizes going backwards or drifting off-course relative to the commanded path, while preserving a small $0.1\,\text{m/s}$ dead zone so slight steering adjustments are not penalized.

---

## 8. High-Speed Phase 1 Tuning Overrides

When moving from nominal flat Phase 1 (`phase1_env_cfg.py`) to the registered challenge task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (`phase1_highspeed_env_cfg.py`), forward velocity ramps up to **$3.0\,\text{m/s}$**. The following overrides are applied:

1. **`track_lin_vel_x`:**
   * `std_max`: Raised from `0.25` to `0.40`.
   * *Reason:* $k = 0.4 \times 1.0\,\text{m/s} = 0.4$. If capped at $0.25$, an error of $1.0\,\text{m/s}$ at $3.0\,\text{m/s}$ command results in vanishing gradients.
2. **`track_avg_lin_vel_xy`:**
   * `std_max`: Adjusted to `0.27`.
3. **`directional_progress`:**
   * `max_progress_rate`: Raised from `2.0` to `3.0`.
   * *Reason:* Avoids capping and truncating rewards in the upper third of the command envelope ($2.0 \rightarrow 3.0\,\text{m/s}$).

---

## 9. Troubleshooting & Failure Mode Diagnostics

| Observed Symptom | Probable Cause | Corrective Tuning |
| :--- | :--- | :--- |
| **Robot stands still or refuses to accelerate at high commands ($>2.5\,\text{m/s}$)** | `track_lin_vel_x` kernel saturation / vanishing gradient. | Increase `std_max` in `track_lin_vel_x` or increase `track_lin_vel_x_lin` weight. |
| **Robot creeps or rolls slowly when stopped** | Exponential tracking kernel saturation at zero speed. | Increase weight of `no_command_motion` (e.g. $-5\text{e-}3 \rightarrow -1\text{e-}2$). |
| **Three-wheeling (drives with one leg lifted in the air)** | Asymmetric local minimum where 3 wheels provide sufficient traction. | Increase `wheel_air_dwell` weight or reduce `grace` window from $0.01\,\text{s}$ to $0.005\,\text{s}$. |
| **Micro-hopping / rapid tapping of wheels** | Policy exploiting `wheel_air_dwell` grace window. | Increase weight of `wheel_contact_cycles` (e.g. $-0.005 \rightarrow -0.01$). |
| **Legs splay outward ("splits") under heavy payload** | Insufficient lateral hip stiffness incentive. | Increase `joint_deviation_hip` weight (e.g. $-0.10 \rightarrow -0.25$). |
| **Violent vertical bouncing / porpoising at speed** | Suspension resonance or aggressive leg pumping. | Increase `lin_vel_z` penalty weight or increase `joint_torques`. |
| **Severe actuator buzzing / high-frequency jitter** | High second-order derivative on actions. | Increase `smoothness` (leg position jerk) and `wheel_action_smoothness`. |
| **Sluggish acceleration / unable to reach command** | Wheel actions over-constrained by rate limits. | Verify `wheel_action_rate` weight remains $\le -0.01$ (do not increase to leg weight). |
