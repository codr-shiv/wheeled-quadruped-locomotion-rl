# DHAV1W Phase 1 Reward & Penalty Reference Guide

This document provides a comprehensive mathematical, code-level, and control-engineering reference for all 25 reward and penalty functions used in **Phase 1** of the DHAV1W wheeled-quadruped policy training ([`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L1-L30) and [`xTerra-Mjlab-Velocity-Flat-HInf-Dhav1w-Phase1`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L349-L355)), updated with the **HACL (History-Aware Curriculum Learning) Grid Architecture** ([`grid_curriculum_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py)).

---

## 1. System Overview & Conventions

```mermaid
flowchart TD
    subgraph CurriculumEngine ["HACL Grid Curriculum Engine (arXiv:2505.18429)"]
        GridConfig["grid_curriculum_cfg.py\nx_limit = [-2.0, 5.0] m/s\nx_step = 0.25 m/s, gate = 0.50"]
        Lanes["4 Command Sampling Lanes:\n1. Frontier Lane (30%)\n2. Standing Lane (15%)\n3. Uniform Lane (10%)\n4. GRU Utility Lane (45%)"]
        GridConfig --> Lanes
    end

    subgraph Actuation ["16 DoF Action Space"]
        LegActions["12 Leg Position Offsets\n(hip, thigh, calf x 4)\nKp=40.0, Kd=1.0"]
        WheelActions["4 Wheel Velocity Targets\n(rad/s, continuous)\nKp=0.0, Kd=0.5, r=0.086m\nMax roll speed = 3.44 m/s"]
    end

    subgraph DynamicRewards ["Reward Groups with Dynamic Grid Bounds"]
        Track["1. Velocity & Progress (+4.1)\nForward, lateral, yaw, EMA speed, progress\nstd_max and progress rate scale with grid x_limit!"]
        Stab["2. Chassis Stability (-9.55)\nz-velocity, roll/pitch rates, orientation, height"]
        Act["3. Actuation Effort & Jerk (-0.135)\nTorques, action rate, jerk (smoothness)"]
        Contact["4. Wheel Ground Contact (-1.012)\nAir dwell, contact cycles, soft landing, GRF"]
        Idle["5. Posture & Idle Suppression (-1.605)\nHip deviation, nominal pose, zero-command brake"]
    end

    Lanes --> Track
    Actuation --> Act
    Actuation --> Contact
    Actuation --> Idle
    Track & Stab & Act & Contact & Idle --> TotalReward["Total Scalar Reward R_t\n(Calculated at 50 Hz)"]
```

### Actuator & Action Space (16 DoF)
* **Leg Joints (12 DoF):** Position targets $q_{\text{target}}$ relative to nominal default angles.
  * Defined in [`env_cfgs.POS_ACTION_TERMS`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L80): `("Pos_FL", "Pos_FR", "Pos_RL", "Pos_RR")`.
  * Joint grouping: [`env_cfgs.LEG_JOINT_NAMES`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L69).
  * Joint order per leg: Hip Abduction/Adduction (`.*_hip_joint`), Thigh Pitch (`.*_thigh_joint`), Calf Pitch (`.*_calf_joint`).
  * Action scales: `hip=0.125`, `thigh=0.25`, `calf=0.25` in [`dhav1w_constants.DHAV1W_ACTION_SCALE`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py#L181-L185).
* **Wheel Joints (4 DoF):** Direct continuous wheel angular velocity targets $\dot{q}_{\text{wheel}}$.
  * Defined in [`env_cfgs.VEL_ACTION_TERMS`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L81): `("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")`.
  * Joint grouping: [`env_cfgs.WHEEL_JOINT_NAMES`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L70).
  * Scale: `5.0` in [`dhav1w_constants.DHAV1W_WHEEL_ACTION_SCALE`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py#L187). Nominal wheel radius $r = 0.086\,\text{m}$. Max rolling speed $= 3.44\,\text{m/s}$.

### Command Space & Grid Sampling (6-D)
* **Command Generator:** [`XTerraGridVelocityCommandCfg`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/commands.py) driven by [`GRID_CURRICULUM`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py#L148).
* **Twist Command ($3\text{D}$):** $[v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}]$ in base frame ($\mathcal{B}$). Spanned across $20 \times 10 \times 20 = 4000$ discrete bins from $[-2.0, 5.0]\,\text{m/s}$ forward.
* **Base Pose Command ($3\text{D}$):** $[h^{\text{cmd}}, \theta_{\text{pitch}}^{\text{cmd}}, \phi_{\text{roll}}^{\text{cmd}}]$ defining clearance ($h_0 = 0.44049\,\text{m}$) and chassis attitude.

---

## 2. Master Quick-Reference Table (25 Terms)

Configured in [`phase1_env_cfg._phase1_rewards()`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L154-L346) and dynamically scaled by [`grid_curriculum_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py) in [`phase1_highspeed_env_cfg.py#L174-L193`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L174-L193).

| Category | Term Name | Weight | Code Link | Active Parameters (High-Speed Grid) | Primary Physical Purpose |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Tracking** | `track_lin_vel_x` | `+1.0` | [`xr.track_lin_vel_x_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L402-L428) | $k=0.4, \sigma_{\min}=0.1, \mathbf{\sigma_{\max}=2.0}$ | Adaptive exponential forward tracking (scales with $5.0\,\text{m/s}$ limit) |
| | `track_lin_vel_x_lin` | `+0.3` | [`xr.track_lin_vel_x_lin`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L690-L715) | $\mathbf{\text{scale}=5.0}$ | Non-vanishing linear gradient across the entire $5\,\text{m/s}$ envelope |
| | `track_lin_vel_y` | `+1.0` | [`xr.track_lin_vel_y_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L430-L465) | $k=0.4, \sigma_{\min}=0.1, \sigma_{\max}=0.25$ | Exponential lateral tracking with tight corridor to suppress slide |
| | `track_lin_vel_y_lin` | `+0.3` | [`xr.track_lin_vel_y_lin`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L733-L754) | $\text{scale}=2.5$ | Linear lateral speed gradient (pulls severe sideways skid to zero) |
| | `track_avg_lin_vel_xy` | `+0.5` | [`xr.track_avg_lin_vel_xy_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L314-L349) | $k=0.4, \sigma_{\min}=0.1, \mathbf{\sigma_{\max}=1.35}$ | 1-second EMA horizontal speed tracking (filters stride oscillation) |
| | `track_ang_vel_z` | `+1.0` | [`xr.track_ang_vel_z_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L351-L375) | $k=0.4, \sigma_{\min}=0.1, \sigma_{\max}=0.25$ | Exponential yaw rate tracking ($\omega_z$) for heading & skid-steering |
| | `directional_progress` | `+1.0` | [`gpr.directional_progress`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L920-L1023) | $\mathbf{\text{max\_rate}=5.0}$ | High-water-mark displacement along commanded world heading |
| **Stability** | `lin_vel_z` | `-2.0` | [`gpr.lin_vel_z_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L112-L129) | — | Suppresses vertical bouncing, porpoising, and wheel hopping ($v_z^2$) |
| | `ang_vel_xy` | `-0.05` | [`gpr.ang_vel_xy_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L131-L147) | — | Suppresses roll and pitch wobbling ($\omega_x^2 + \omega_y^2$) |
| | `flat_orientation` | `-2.5` | [`xr.orientation_command_terrain_relative`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L801-L887) | $\text{max\_slope\_deg}=40.0$ | Aligns chassis attitude with commanded roll/pitch & terrain slope |
| | `base_height` | `-5.0` | [`xr.base_height_command`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L605-L669) | $h^{\text{cmd}}=0.44049\,\text{m}$ | Enforces commanded ground clearance $(z_{\text{base}} - h^{\text{cmd}})^2$ |
| **Actuation** | `joint_torques` | `-2.0e-5` | [`gpr.joint_torques_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L157-L161) | `LEG_JOINT_NAMES` | Minimizes leg motor torque squared $\sum \tau_{\text{leg}}^2$ ($I^2R$ motor heat) |
| | `action_rate` | `-0.08` | [`xr.action_rate_l2_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1270-L1292) | `POS_ACTION_TERMS` | First difference on leg position targets $(a_t - a_{t-1})^2$ |
| | `smoothness` | `-0.04` | [`xr.smoothness_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1294-L1319) | `POS_ACTION_TERMS` | Second difference (jerk) on leg position targets $(a_t - 2a_{t-1} + a_{t-2})^2$ |
| | `wheel_action_rate` | `-0.01` | [`xr.action_rate_l2_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1270-L1292) | `VEL_ACTION_TERMS` | Rate penalty on wheel velocity commands (decoupled: $8\times$ lower than legs) |
| | `wheel_action_smoothness` | `-0.005` | [`xr.smoothness_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1294-L1319) | `VEL_ACTION_TERMS` | Second difference (jerk) on wheel velocity commands |
| **Contacts** | `wheel_air_dwell` | `-1.0` | [`xr.wheel_air_dwell`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1399-L1474) | $\text{grace}=10\,\text{ms}, \text{ramp}=40\,\text{ms}$ | Penalizes continuous air time $>10\,\text{ms}$ per wheel (anti-3-wheeling) |
| | `wheel_contact_cycles` | `-0.005` | [`xr.wheel_touchdown_rate`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1476-L1490) | — | Touchdowns per second (prevents micro-hopping exploit of air dwell) |
| | `soft_landing` | `-2.0e-3` | [`gpr.soft_landing`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L733-L753) | $\text{cmd\_thresh}=0.12$ | Penalizes peak impact force at the instant of touchdown |
| | `ground_reaction_force_moving` | `-2.0e-5` | [`xr.ground_reaction_force_when_moving`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1508-L1557) | $F_{\text{ref}}=100\,\text{N}, \text{excess}=150\,\text{N}$ | Penalizes excess normal force $>100\,\text{N}$ per wheel while moving |
| **Posture & Idle** | `joint_deviation_hip` | `-0.10` | [`gpr.joint_deviation_l1`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L515-L519) | `.*_hip_joint` | L1 deviation of hip abduction (prevents leg splay in roll plane) |
| | `joint_pos_penalty` | `-0.50` | [`xr.joint_pos_penalty`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1364-L1397) | $3\times$ stand scale | L2 leg joint deviation from nominal ($3\times$ heavier when stationary) |
| | `stand_still` | `-0.5` | [`gpr.stand_still`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L641-L667) | — | Leg position error when commanded and measured stopped |
| | `no_command_motion` | `-5.0e-3` | [`xr.no_command_base_velocity`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L68-L122) | `WHEEL_JOINT_NAMES` | Quadratic penalty on base velocities and wheel spin during zero-command |
| | `off_direction` | `-0.5` | [`gpr.off_direction_penalty`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L1188-L1227) | $\text{lateral\_scale}=0.5, \text{dead\_zone}=0.1$ | Penalizes backwards motion or excessive lateral drift in world frame |

---

## 3. Command Tracking & Directional Rewards (Positive)

```mermaid
flowchart LR
    subgraph SpeedTracking ["Forward Speed Tracking Architecture"]
        Cmd["Forward Command: vx_cmd\n(from HACL Grid)"]
        Actual["Actual Base Speed: vx_b"]
        Err["Error e = (vx_cmd - vx_b)"]
        
        Cmd & Actual --> Err
        Err --> ExpKernel["track_lin_vel_x (w = +1.0)\nR = exp(-e^2 / sigma^2)\nsigma = clip(0.4*|cmd|, 0.1, std_max_x)\nstd_max_x dynamically set to 2.0!"]
        Err --> LinKernel["track_lin_vel_x_lin (w = +0.3)\nR = clamp(1 - |e|/scale, 0, 1)\nscale dynamically set to 5.0!"]
        
        ExpKernel --> Precision["Tight Precision Near Target"]
        LinKernel --> LongRange["Non-Vanishing Gradient at 5 m/s"]
    end
```

### 3.1 `track_lin_vel_x`
* **Weight:** `1.0` (in [`phase1_env_cfg.py#L162-L167`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L162-L167))
* **Function:** [`xr.track_lin_vel_x_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L402-L428)
* **Dynamic Grid Overrides:**
  In [`phase1_highspeed_env_cfg.py#L174-L179`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L174-L179), parameters derive directly from [`grid_curriculum_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py#L134-L136):
  ```python
  "k": grid.track_std_k,          # 0.4
  "std_max": grid.track_std_max_x # 0.4 * 5.0 = 2.0 m/s
  ```
* **Mathematical Formula:**
  $$R = \exp\left( - \frac{(v_{x, b}^{\text{cmd}} - v_{x, b})^2}{\sigma_x^2} \right)$$
  $$\sigma_x = \text{clip}\left( k \cdot |v_{x, b}^{\text{cmd}}|, \sigma_{\min}, \sigma_{\max} \right)$$
* **Syntax & Mechanics:**
  Calls [`_percmd_axis_err2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L377-L400) comparing `env.command_manager.get_command("twist")[:, 0]` against `asset.data.root_link_lin_vel_b[:, 0]`.
* **Physics & Intuition:**
  Gaussian tracking kernel with adaptive bandwidth $\sigma_x$. When stopped ($v_x^{\text{cmd}} = 0$), $\sigma_x = 0.1\,\text{m/s}$ (tight zero-speed hold). With HACL opening to $5.0\,\text{m/s}$, $\sigma_x$ expands to $2.0\,\text{m/s}$. A $1.5\,\text{m/s}$ transient error at sprint command gives $\exp(-(1.5/2.0)^2) = \exp(-0.56) \approx 0.57$ (retains healthy gradient, never vanishes).

---

### 3.2 `track_lin_vel_x_lin`
* **Weight:** `0.3` (in [`phase1_env_cfg.py#L168-L172`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L168-L172))
* **Function:** [`xr.track_lin_vel_x_lin`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L690-L715)
* **Dynamic Grid Overrides:**
  In [`phase1_highspeed_env_cfg.py#L191-L193`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L191-L193):
  ```python
  "scale": grid.max_forward_speed # 5.0 m/s
  ```
* **Mathematical Formula:**
  $$R = \text{clamp}\left( 1.0 - \frac{|v_{x, b}^{\text{cmd}} - v_{x, b}|}{\text{scale}}, 0.0, 1.0 \right)$$
* **Physics & Intuition:**
  Linear ramp with constant gradient $\frac{\partial R}{\partial v_x} = \frac{1}{5.0} = 0.2$. Provides continuous pulling force even if the robot starts from complete rest ($0\,\text{m/s}$) with a $5.0\,\text{m/s}$ command.

---

### 3.3 `track_lin_vel_y` & `track_lin_vel_y_lin`
* **Weights:** `track_lin_vel_y = 1.0`, `track_lin_vel_y_lin = 0.3` (in [`phase1_env_cfg.py#L173-L183`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L173-L183))
* **Functions:** [`xr.track_lin_vel_y_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L430-L465) & [`xr.track_lin_vel_y_lin`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L733-L754)
* **Parameters:** Exp: `k=0.4, std_min=0.1, std_max=0.25`; Lin: `scale=2.5`.
* **Physics & Intuition:**
  Wheeled robots steer by differential wheel rates (skid steering), not lateral wheel crab-walk. The tight $\sigma_{\max} = 0.25\,\text{m/s}$ and linear clamp at $2.5\,\text{m/s}$ strictly punish sideways drift and centrifugal slide during high-speed forward dashes.

---

### 3.4 `track_avg_lin_vel_xy`
* **Weight:** `0.5` (in [`phase1_env_cfg.py#L185-L190`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L185-L190))
* **Function:** [`xr.track_avg_lin_vel_xy_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L314-L349)
* **Dynamic Grid Overrides:**
  In [`phase1_highspeed_env_cfg.py#L174-L179`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L174-L179):
  ```python
  "k": grid.track_std_k,          # 0.4
  "std_max": grid.track_avg_std_max # 2.0 * 0.675 = 1.35 m/s
  ```
* **Mathematical Formula:**
  $$\bar{\mathbf{v}}_{xy, t} = (1 - \alpha) \bar{\mathbf{v}}_{xy, t-1} + \alpha \mathbf{v}_{xy, t}, \quad \alpha = \frac{\Delta t_{\text{policy}}}{\text{window\_s}} = \frac{0.02}{1.0} = 0.02$$
  $$R = \exp\left( - \left[ \frac{(v_x^{\text{cmd}} - \bar{v}_x)^2}{\sigma_x^2} + \frac{(v_y^{\text{cmd}} - \bar{v}_y)^2}{\sigma_y^2} \right] \right)$$
* **Physics & Intuition:**
  Tracks the **1-second exponential moving average (EMA)** of horizontal velocity. Instantaneous wheel contact causes velocity fluctuations; this term rewards sustained cruising speed and penalizes burst-and-coast gait jitter.

---

### 3.5 `track_ang_vel_z`
* **Weight:** `1.0` (in [`phase1_env_cfg.py#L192-L197`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L192-L197))
* **Function:** [`xr.track_ang_vel_z_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L351-L375)
* **Parameters:** `{"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.25}`
* **Mathematical Formula:**
  $$R = \exp\left( - \frac{(\omega_{z, b}^{\text{cmd}} - \omega_{z, b})^2}{\sigma_{\omega}^2} \right), \quad \sigma_{\omega} = \text{clip}(k \cdot |\omega_{z, b}^{\text{cmd}}|, 0.1, 0.25)$$
* **Physics & Intuition:**
  Yaw rate tracking in $\text{rad/s}$. Evaluates whether differential wheel speeds produce the commanded turning rate without spinning out or rolling over.

---

### 3.6 `directional_progress`
* **Weight:** `1.0` (in [`phase1_env_cfg.py#L315-L323`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L315-L323))
* **Function:** [`gpr.directional_progress`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L920-L1023)
* **Dynamic Grid Overrides:**
  In [`phase1_highspeed_env_cfg.py#L185-L190`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L185-L190):
  ```python
  "max_progress_rate": grid.max_forward_speed # 5.0 m/s
  ```
* **Mathematical Formula:**
  Let $\mathbf{d}_{\mathcal{W}}$ be the active commanded world heading vector (integrated from $\omega_z^{\text{cmd}}$):
  $$\text{proj}_t = (\mathbf{x}_{\text{base}, t} - \mathbf{x}_{\text{anchor}}) \cdot \mathbf{d}_{\mathcal{W}}$$
  $$\Delta \text{progress} = \max\left(0, \; \text{proj}_t - \text{high\_water\_mark}_{t-1}\right)$$
  $$R = \min\left(\frac{\Delta \text{progress}}{\Delta t}, \; \text{max\_progress\_rate}\right)$$
* **Physics & Intuition:**
  **Anti-Oscillation High-Water-Mark:** Normal progress rewards ($\mathbf{v} \cdot \mathbf{d}$) can be exploited by rocking back and forth against a wall. The high-water-mark guarantees that the policy earns **zero reward** when retreating or oscillating over already-covered terrain, forcing genuine forward ground coverage up to the full $5.0\,\text{m/s}$ speed limit.

---

## 4. Chassis & Body Stability Penalties

```mermaid
flowchart TD
    subgraph StabilityPenalties ["Chassis Stability Guards"]
        vz["lin_vel_z (w = -2.0)\nP = vz^2\nPenalizes bouncing"]
        wxy["ang_vel_xy (w = -0.05)\nP = wx^2 + wy^2\nPenalizes pitch/roll rock"]
        ori["flat_orientation (w = -2.5)\nP = ||g_xy - g_xy_cmd||^2\nKeeps torso parallel to terrain"]
        h["base_height (w = -5.0)\nP = (z_base - h_cmd)^2\nForces 0.44m clearance"]
    end
```

### 4.1 `lin_vel_z`
* **Weight:** `-2.0` (in [`phase1_env_cfg.py#L199`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L199))
* **Function:** [`gpr.lin_vel_z_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L112-L129)
* **Mathematical Formula:**
  $$P = v_{z, b}^2$$
* **Physics & Intuition:**
  Penalizes vertical chassis oscillation. Suppresses wheel hopping, pogo-stick bouncing, and porpoising at speed.

---

### 4.2 `ang_vel_xy`
* **Weight:** `-0.05` (in [`phase1_env_cfg.py#L200`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L200))
* **Function:** [`gpr.ang_vel_xy_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L131-L147)
* **Mathematical Formula:**
  $$P = \omega_{x, b}^2 + \omega_{y, b}^2$$
* **Physics & Intuition:**
  Penalizes roll rate $\omega_x$ and pitch rate $\omega_y$. Keeps the body level and prevents nose-diving during aggressive acceleration.

---

### 4.3 `flat_orientation`
* **Weight:** `-2.5` (in [`phase1_env_cfg.py#L201-L209`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L201-L209))
* **Function:** [`xr.orientation_command_terrain_relative`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L801-L887)
* **Parameters:** `{"command_name": "base_pose", "sensor_names": (), "max_slope_deg": 40.0}`
* **Mathematical Formula:**
  Let $\mathbf{g}_b = \mathbf{R}_b^T \hat{\mathbf{n}}_{\text{terrain}}$ be projected gravity relative to the terrain plane:
  $$P = \| \mathbf{g}_{b, xy} - \mathbf{g}_{b, xy}^{\text{cmd}} \|^2$$
* **Physics & Intuition:**
  On flat ground ($\hat{\mathbf{n}} = [0,0,-1]^T$), forces the chassis to remain horizontal ($g_{x,b} \approx 0, g_{y,b} \approx 0$). On slopes up to $40^\circ$, it commands the robot to align its pitch with the terrain slope rather than remaining level with world gravity.

---

### 4.4 `base_height`
* **Weight:** `-5.0` (in [`phase1_env_cfg.py#L210-L217`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L210-L217))
* **Function:** [`xr.base_height_command`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L605-L669)
* **Parameters:** `{"command_name": "base_pose", "height_sensor_name": None}`
* **Mathematical Formula:**
  $$P = (z_{\text{base}} - h^{\text{cmd}})^2, \quad h^{\text{cmd}} = 0.44049\,\text{m}$$
* **Physics & Intuition:**
  Heavily weighted quadratic penalty ($w = -5.0$). Enforces nominal standing clearance ($0.44\,\text{m}$). Prevents the chassis from dragging on the floor or bottoming out under payload.

---

## 5. Actuation Effort & Action Smoothness Penalties

```mermaid
flowchart LR
    subgraph SmoothnessDecoupling ["Leg vs Wheel Penalty Decoupling"]
        direction TB
        LegAction["Leg Position Actions (Pos_FL..RR)\nRate Weight: -0.08\nJerk Weight: -0.04\nHeavy penalty suppresses leg chatter"]
        WheelAction["Wheel Velocity Actions (Vel_FL..RR)\nRate Weight: -0.01  (8x lighter!)\nJerk Weight: -0.005 (8x lighter!)\nLight penalty allows rapid acceleration to 5 m/s"]
    end
```

### 5.1 `joint_torques`
* **Weight:** `-2.0e-5` (in [`phase1_env_cfg.py#L219-L223`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L219-L223))
* **Function:** [`gpr.joint_torques_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L157-L161)
* **Mathematical Formula:**
  $$P = \sum_{i \in \text{legs}} \tau_i^2$$
* **Physics & Intuition:**
  Applies strictly to the 12 position-controlled leg joints. Minimizes motor $I^2R$ resistive heating and reduces Cost of Transport (COT).

---

### 5.2 `action_rate` & `smoothness` (Leg Position Targets)
* **Weights:** `action_rate = -0.08`, `smoothness = -0.04` (in [`phase1_env_cfg.py#L225-L234`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L225-L234))
* **Functions:** [`xr.action_rate_l2_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1270-L1292) & [`xr.smoothness_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1294-L1319)
* **Mathematical Formulas:**
  $$P_{\text{rate}} = \sum_{j \in \text{legs}} (a_{j, t} - a_{j, t-1})^2$$
  $$P_{\text{smooth}} = \sum_{j \in \text{legs}} (a_{j, t} - 2a_{j, t-1} + a_{j, t-2})^2$$
* **Physics & Intuition:**
  First difference ($P_{\text{rate}}$) bounds command velocity. Second difference ($P_{\text{smooth}}$) bounds **jerk**. High jerk creates mechanical resonance and destroys physical gear teeth.

---

### 5.3 `wheel_action_rate` & `wheel_action_smoothness` (Wheel Velocity Targets)
* **Weights:** `wheel_action_rate = -0.01`, `wheel_action_smoothness = -0.005` (in [`phase1_env_cfg.py#L235-L244`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L235-L244))
* **Functions:** [`xr.action_rate_l2_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1270-L1292) & [`xr.smoothness_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1294-L1319)
* **Physics & Intuition:**
  **Critical Decoupling:** Notice that wheel action rate is **$8\times$ lower** than leg rate. Wheels are direct velocity-controlled actuators that must ramp from $0 \to 40\,\text{rad/s}$ rapidly to accelerate. Penalizing wheel action rate heavily cripples forward sprint capability.

---

## 6. Wheel Contact Dynamics & Ground Reaction Penalties

```mermaid
sequenceDiagram
    autonumber
    participant Wheel as Wheel Kinematics
    participant AirDwell as wheel_air_dwell (-1.0)
    participant Touchdown as wheel_contact_cycles (-0.005)
    participant SoftLanding as soft_landing (-2e-3)
    
    Wheel->>Wheel: Wheel lifts off ground
    Note over AirDwell: 0 - 10ms: Grace window (No Penalty)
    Note over AirDwell: 10 - 50ms: Penalty ramps 0 -> 1.0
    Wheel->>Wheel: Wheel touches down
    Touchdown->>Touchdown: Penalty charged on touchdown event
    SoftLanding->>SoftLanding: Penalty charged on peak impact force F_contact
```

### 6.1 `wheel_air_dwell`
* **Weight:** `-1.0` (in [`phase1_env_cfg.py#L245-L257`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L245-L257))
* **Function:** [`xr.wheel_air_dwell`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1399-L1474)
* **Parameters:** `grace=0.01, ramp=0.04, relax_max=0.5, vy_ref=0.7, wz_ref=2.0`
* **Mathematical Formula:**
  For each wheel $i$ with continuous airborne time $t_{\text{air}, i}$:
  $$\text{dwell}_i = \text{clamp}\left( \frac{t_{\text{air}, i} - t_{\text{grace}}}{t_{\text{ramp}}}, 0.0, 1.0 \right)$$
  $$P = \frac{1}{4} \sum_{i=1}^4 \text{dwell}_i \cdot (1.0 - \text{relaxation})$$
  $$\text{relaxation} = \text{relax\_max} \cdot \text{clamp}\left( \frac{|v_y^{\text{cmd}}|}{v_{y, \text{ref}}} + \frac{|\omega_z^{\text{cmd}}|}{\omega_{z, \text{ref}}}, 0.0, 1.0 \right)$$
* **Physics & Intuition:**
  **Anti-Three-Wheeling Guarantee:** Wheeled quadrupeds often find an asymmetrical local optimum where they lift one leg into the air and drive on three wheels. This term begins charging after $10\,\text{ms}$ in the air and reaches full penalty at $50\,\text{ms}$. When cornering or turning, `relaxation` halves the penalty to permit legitimate inside/outside wheel unloading.
* **Stalling near 3.44 m/s Note:** If the policy stalls near the $3.44\,\text{m/s}$ rolling ceiling, it needs to gallop or stride with its legs. If `wheel_air_dwell` penalty is too heavy, it prevents the robot from lifting its wheels for active leg bounds! Tuning this balance is key to breaking $5.0\,\text{m/s}$.

---

### 6.2 `wheel_contact_cycles`
* **Weight:** `-0.005` (in [`phase1_env_cfg.py#L258-L262`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L258-L262))
* **Function:** [`xr.wheel_touchdown_rate`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1476-L1490)
* **Mathematical Formula:**
  $$P = \frac{\sum_{i=1}^4 \mathbb{I}_{\text{first\_contact}, i}}{\Delta t_{\text{policy}}}$$
* **Physics & Intuition:**
  **Anti-Microhopping Exploit:** Policies can bypass `wheel_air_dwell` by tapping the wheel to the ground for 1 ms every 9 ms (before the 10 ms grace timer expires). By penalizing touchdown events per second, this term makes micro-hopping and high-frequency leg chatter economically unprofitable.

---

### 6.3 `soft_landing`
* **Weight:** `-2.0e-3` (in [`phase1_env_cfg.py#L264-L272`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L264-L272))
* **Function:** [`gpr.soft_landing`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L733-L753)
* **Mathematical Formula:**
  $$P = \sum_{i=1}^4 \left( \mathbb{I}_{\text{first\_contact}, i} \cdot \|\mathbf{F}_{\text{contact}, i}\| \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| > 0.12}$$
* **Physics & Intuition:**
  Penalizes peak impact force at the exact step of ground contact. Encourages compliant leg retraction and soft wheel placement.

---

### 6.4 `ground_reaction_force_moving`
* **Weight:** `-2.0e-5` (in [`phase1_env_cfg.py#L335-L345`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L335-L345))
* **Function:** [`xr.ground_reaction_force_when_moving`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1508-L1557)
* **Parameters:** `reference_force = 100.0, max_excess = 150.0`
* **Mathematical Formula:**
  $$\text{excess}_i = \text{clamp}\left( \|\mathbf{F}_i\| - F_{\text{ref}}, \; 0.0, \; \text{max\_excess} \right)$$
  $$P = \left( \sum_{i=1}^4 \text{excess}_i^2 \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| > 0.1}$$
* **Physics & Intuition:**
  **Excess Force vs Raw Force:** Four wheels supporting robot mass $mg \approx 225\,\text{N}$ ($+10\,\text{kg}$ payload $\approx 330\,\text{N}$) each carry $\approx 80\,\text{N}$. Penalizing raw contact force penalizes the robot merely for standing up. Setting $F_{\text{ref}} = 100\,\text{N}$ gives **zero penalty** for normal weight support, penalizing only violent curb impacts or suspension bottoming.

---

## 7. Stance Posture & Idle Motion Suppression

```mermaid
stateDiagram-v2
    [*] --> MovingState: ||cmd|| > 0.1 m/s
    MovingState --> MovingState: Normal locomotion\n(joint_pos_penalty weight = 1.0x)
    
    MovingState --> IdleState: ||cmd|| <= 0.1 m/s
    state IdleState {
        [*] --> Braking
        Braking --> DeadStop: no_command_motion (-5e-3) forces base & wheel spin to 0
        DeadStop --> LockedPose: stand_still (-0.5) & joint_pos_penalty (3.0x weight) lock nominal stand
    }
    IdleState --> MovingState: ||cmd|| > 0.1 m/s
```

### 7.1 `joint_deviation_hip`
* **Weight:** `-0.10` (in [`phase1_env_cfg.py#L274-L278`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L274-L278))
* **Function:** [`gpr.joint_deviation_l1`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L515-L519)
* **Mathematical Formula:**
  $$P = \sum_{j \in \text{hip joints}} |q_j - 0.0|$$
* **Physics & Intuition:**
  Nominal hip abduction is $0.0\,\text{rad}$. Penalizes legs splaying outward into the "splits" under payload.

---

### 7.2 `joint_pos_penalty`
* **Weight:** `-0.50` (in [`phase1_env_cfg.py#L280-L290`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L280-L290))
* **Function:** [`xr.joint_pos_penalty`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1364-L1397)
* **Parameters:** `stand_still_scale = 3.0, velocity_threshold = 0.1, command_threshold = 0.1`
* **Mathematical Formula:**
  $$P_{\text{base}} = \| \mathbf{q}_{\text{legs}} - \mathbf{q}_{\text{legs}}^{\text{nominal}} \|_2$$
  $$P = \begin{cases} P_{\text{base}} & \text{if moving} \\ 3.0 \cdot P_{\text{base}} & \text{if stopped} \end{cases} \quad \times \quad \frac{\text{clamp}(-g_{z, b}, 0.0, 0.7)}{0.7}$$
* **Physics & Intuition:**
  Scales by $3\times$ when stationary, pulling the idle joints tightly into the nominal stand stance ($h = 0.44\,\text{m}$). The $-g_{z,b}$ gate zeroes the penalty if the robot flips over, so an overturned robot is not penalized for its posture.

---

### 7.3 `stand_still`
* **Weight:** `-0.5` (in [`phase1_env_cfg.py#L292-L301`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L292-L301))
* **Function:** [`gpr.stand_still`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L641-L667)
* **Mathematical Formula:**
  $$P = \left( \sum_{j \in \text{legs}} |q_j - q_j^{\text{nominal}}| \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| < 0.1} \cdot \mathbb{I}_{\|\mathbf{v}_{\text{meas}}\| < 0.1}$$
* **Physics & Intuition:**
  Active only when both commanded and actual speed are near zero. Enforces exact zero-error joint positioning at rest.

---

### 7.4 `no_command_motion`
* **Weight:** `-5.0e-3` (in [`phase1_env_cfg.py#L303-L313`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L303-L313))
* **Function:** [`xr.no_command_base_velocity`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L68-L122)
* **Mathematical Formula:**
  $$P = \left( \|v_{xy, b}\|^2 + \omega_{z, b}^2 + \sum_{w=1}^4 \dot{q}_{\text{wheel}, w}^2 \right) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| < 0.1}$$
* **Physics & Intuition:**
  **Anti-Creep Brake:** On wheels, exponential velocity tracking gives nearly full reward at low creeping speeds ($\approx 0.05\,\text{m/s}$), providing zero braking gradient. This term directly penalizes base velocity AND wheel rotation when commanded to stop, bringing the robot to a complete halt.

---

### 7.5 `off_direction`
* **Weight:** `-0.5` (in [`phase1_env_cfg.py#L324-L334`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L324-L334))
* **Function:** [`gpr.off_direction_penalty`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L1188-L1227)
* **Parameters:** `lateral_scale = 0.5, dead_zone = 0.1, max_rate = 1.5`
* **Mathematical Formula:**
  Let $v_{\parallel} = \mathbf{v}_{xy, \mathcal{W}} \cdot \mathbf{d}_{\mathcal{W}}$ and $v_{\perp} = \| \mathbf{v}_{xy, \mathcal{W}} - v_{\parallel} \mathbf{d}_{\mathcal{W}} \|$:
  $$\text{back} = \text{clamp}(-v_{\parallel} - \text{dead\_zone}, \; 0, \infty), \quad \text{side} = \text{clamp}(v_{\perp} - \text{dead\_zone}, \; 0, \infty)$$
  $$P = \text{clamp}(\text{back} + 0.5 \cdot \text{side}, \; 0, \; 1.5) \cdot \mathbb{I}_{\|\mathbf{v}^{\text{cmd}}\| > 0.1}$$
* **Physics & Intuition:**
  Actively penalizes reversing or veering off the commanded trajectory in world frame, while granting a $0.1\,\text{m/s}$ dead-zone for steering adjustments.

---

## 8. HACL Grid Curriculum & Dynamic Reward Tuning

```mermaid
flowchart TD
    subgraph HACL_Loop ["HACL Grid Curriculum & Reward Gating Loop"]
        GridConfig["grid_curriculum_cfg.py\nx_limit = [-2.0, 5.0] m/s\nx_step = 0.25 m/s"]
        
        EvalGate{"Gate Check on x_hi:\ngate_x_hi >= gate_threshold (0.50)\ngate_n_x_hi >= 64 episodes"}
        
        Expand["Expand Forward Frontier:\nx_hi <- x_hi + 0.25 m/s"]
        Hold["Hold Current Speed Ceiling:\nContinue collecting episodes"]
        
        EvalGate -- Yes --> Expand
        EvalGate -- No --> Hold
        
        Expand --> DynRewards["Dynamic Reward Adaptation:\n1. track_std_max_x = 0.4 * x_max = 2.0 m/s\n2. track_avg_std_max = 1.35 m/s\n3. max_progress_rate = 5.0 m/s\n4. lin_vel_x scale = 5.0 m/s"]
    end
```

The high-speed environment derives its parameters and curriculum directly from [`grid_curriculum_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py). **This is the single tuning file for all curriculum and velocity range parameters.**

### Key Dynamic Properties
1. **`track_std_max_x`:**
   $$\sigma_{\max, x} = k \cdot x_{\max} = 0.4 \times 5.0 = 2.0\,\text{m/s}$$
   *Guarantees that at $5.0\,\text{m/s}$, the tracking kernel bandwidth scales proportionally and does not underflow.*
2. **`track_avg_std_max`:**
   $$\sigma_{\max, \text{avg}} = 2.0 \times 0.675 = 1.35\,\text{m/s}$$
3. **`max_forward_speed`:**
   $$\text{max\_progress\_rate} = \text{scale}_{\text{lin}} = 5.0\,\text{m/s}$$
   *Ensures the progress reward and linear tracking gradient do not saturate before reaching the $5.0\,\text{m/s}$ target.*

---

## 9. Failure Mode Diagnostics & Decision Tree

```mermaid
flowchart TD
    Issue{Observed Failure in TensorBoard / Video}

    Issue --> A["Robot stays stopped or refuses to accelerate >2.5 m/s"]
    A --> S1["Cause: Exponential tracking kernel underflow\nFix: In grid_curriculum_cfg.py, verify track_std_k=0.4\nand ensure x_limit[1] >= 5.0"]

    Issue --> B["Robot rolls or creeps slowly when commanded stop"]
    B --> S2["Cause: Zero-speed gradient deadzone\nFix: Increase no_command_motion from -5e-3 to -1e-2\nor increase standing_frac in grid_curriculum_cfg.py"]

    Issue --> C["Robot drives on 3 wheels (lifts one leg permanently)"]
    C --> S3["Cause: Asymmetric traction optimum\nFix: Increase wheel_air_dwell weight (-1.0 -> -2.0)\nOr reduce grace window (0.01 -> 0.005s)"]

    Issue --> D["Micro-hopping / rapid wheel tapping"]
    D --> S4["Cause: Exploiting air_dwell grace timer\nFix: Increase wheel_contact_cycles weight (-0.005 -> -0.01)"]

    Issue --> E["Legs do the splits / splay outward under payload"]
    E --> S5["Cause: Low hip adduction resistance\nFix: Increase joint_deviation_hip (-0.10 -> -0.25)"]

    Issue --> F["Actuator buzzing / high-frequency action jitter"]
    F --> S6["Cause: High action jerk (will overheat real motors!)\nFix: Increase leg smoothness (-0.04 -> -0.08)\nand wheel_action_smoothness (-0.005 -> -0.01)"]

    Issue --> G["x_hi curriculum stalls near 3.44 m/s"]
    G --> S7["Cause: Wheel rolling ceiling reached; policy must use legs to bound\nFix: Slightly relax wheel_air_dwell or check gate_threshold in grid_curriculum_cfg.py"]
```

---

## 10. Summary of Critical File References

* **Grid Curriculum Configuration (The Main Tuning File):**
  * [`grid_curriculum_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py)
* **Grid Curriculum Implementation & Sampling Engine:**
  * [`grid_curriculum.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/grid_curriculum.py)
  * [`commands.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/commands.py)
* **Reward Implementations:**
  * [`rewards.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)
  * [`go2_parity_rewards.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py)
* **Environment Configurations:**
  * High-Speed Phase 1: [`phase1_highspeed_env_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L174-L193)
  * Base Phase 1 Rewards: [`phase1_env_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L154-L346)
  * Action and Joint Groups: [`env_cfgs.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L69-L81)
* **Physical Constants & Motor Limits:**
  * [`dhav1w_constants.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py#L181-L193)
