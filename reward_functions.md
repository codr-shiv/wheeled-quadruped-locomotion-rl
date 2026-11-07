# DHAV1W TwoFold-Skate Reward & Penalty Reference Guide

This document provides a comprehensive mathematical, code-level, and control-engineering reference for all active reward and penalty functions used in the **TwoFold-Skate** high-speed task ([`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py#L394-L425)).

Updated with the latest team additions:
- **Diagonal Trotting Stroke Reward** (`diagonal_stroke`, commit [`79afcb6`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L165-L184))
- **Skate-Practice Lane** (10% moving envs leashed to 3.6–4.5 m/s from Iter 0, commit [`79afcb6`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/twofold_commands.py#L127-L140))
- **Automated Best Policy Checkpointing** (`<run>/best/` runner hook, commit [`79afcb6`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/rl/runner.py#L254-L295))
- **Anti-Stall Speed Unlock** (latched rho >= 0.8 / 60-decision timeout, commit [`61c1a0d`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/twofold_curriculum.py#L104-L135))
- **Recurrent Actor Architecture** (`ACTOR_ARCH=lstm`, commit [`5fafe9b`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/scripts/train_hs_dhav1w.sh#L23))
- **TensorBoard Key Layout Dashboard** (`scripts/tb_dashboard.py`, commit [`ed5ffee`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/scripts/tb_dashboard.py))

---

## 1. System Architecture & Control Flow

```mermaid
flowchart TD
    subgraph CurriculumEngine ["2-Fold+ Curriculum Engine with Skate Lane & Anti-Stall"]
        Fold1["Fold 1: Banded Velocity Range (twofold_curriculum.py)
- Cap x: 1.0 -> 6.0 m/s (20% relative, 0.15 m/s floor)
- Rollover Yaw Cap: w_max(v) <= 3.0 / max(|v|, 0.3)
- Anti-Stall Unlock: speed past 2.0 m/s unlocks at rho >= 0.8
  OR after 60 held decisions (~875 iter), latches open!"]
        Fold2["Fold 2: Command Generator (twofold_commands.py)
- Accel Ramp: U[1.0, 4.0] m/s²
- ACS Leash (75%): v_cmd in v_meas ± 1.0 m/s
- Standing Dash (20%): target in [0.7, 1.0]*cap
- Skate-Practice Lane (10%): target 3.6-4.5 m/s from Iter 0!
  Leashed, CoT eased (dip=0.3), isolated from gates"]
        Fold3["Fold 3: Robustness Level rho (disturbances.py)
- Payload COM: ±7 cm xy, +14 cm z (mass -1..+12 kg)
- Lateral Push Burst: 250 N x 0.1 s
- Robust-First: holds cap_x = 2.0 m/s until unlock!"]
        Fold1 --> Fold2
        Fold2 --> Fold3
    end

    subgraph PolicyNetwork ["Actor Architecture (Default: ACTOR_ARCH=lstm)"]
        Obs["60-d Obs x 6-frame window = 360-d input"]
        Recurrent["Recurrent Encoder (LSTM / GRU / MLP)
- LSTM (default): processes 6-frame temporal sequence
- Sim2sim evaluator automatically reconstructs rnn.* weights"]
        Heads["16-d Action Output (12 leg pos offsets + 4 wheel vel targets)"]
        Obs --> Recurrent --> Heads
    end

    subgraph SkateRewardsPipeline ["Skate v2 Reward Pipeline (highspeed_twofold_env_cfg.py)"]
        R_Track["1. Velocity & Position Tracking
- Exponential forward tracking (std_max=2.4m/s)
- Segmented progress (capped to cmd)
- Chamorro position goal & potential-based progress (+0.5)"]
        R_Skate["2. Bjelonic & Stance Propulsion
- leg_utility_swing (+0.5, u_bar=0.25)
- neighbor_swing (-0.5, pair gating)
- diagonal_stroke (+0.2, trotting pair FL+RR / FR+RL at 3.0->3.6 m/s)
- stance_leg_push (+0.3, wheel 34->40 rad/s)"]
        R_Contact["3. Contact, Landings & Slip
- wheel_air_dwell_speed_gated (relax=0.9)
- touchdown_slip (-0.05, wheel pre-spin ground match)
- stall_relax=0.85 on 10cm obstacles"]
        R_Energy["4. Phased Cost of Transport (DeepSkate)
- CoT = P_mech / (m g v)
- Phased dip to 0.3 at 3.4 m/s (always 0.3 for skate lane)"]
        R_Stab["5. Chassis Stability & Safety
- ang_vel_xy scaled 1x -> 3x at high speed
- 70° bad orientation cutoff + -5.0 fall penalty
- Self-collision contact sensor (-1.0)"]
    end

    subgraph BestSaver ["Runner Automated Best-Policy Saver (runner.py)"]
        Monitor["Evaluates every checkpoint:
rho >= 0.8 AND hi_falls <= 0.08
Maximizes cap_x (ties broken by fewer falls)"]
        BestOut["Saves to <run>/best/:
- model_best.pt
- deploy.yaml & agent.yaml
- best_info.yaml"]
        Monitor --> BestOut
    end

    Fold3 --> SkateRewardsPipeline
    Heads --> SkateRewardsPipeline
    SkateRewardsPipeline --> TotalReward["Total Scalar Reward R_t
(Evaluated at 50 Hz, dt = 0.02s)"]
    TotalReward --> Monitor
```

---

## 2. Master Quick-Reference Table (All 32 Active Terms)

Configured in [`highspeed_twofold_env_cfg.py`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py) via `apply_common_fixes()` and `apply_skate()`.

| Category | Term Name | Weight | Source File / Function | Active Parameters (Skate v2) | Primary Physical Purpose |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Tracking** | `track_lin_vel_x_exp` | `+2.50` | [`xr.track_lin_vel_x_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L29) | `k=0.4`, `std_max=2.4` | Primary speed tracking. Kernel width stays alive up to 6.0 m/s hard limit. |
| **Tracking** | `directional_progress` | `+1.50` | [`cfr.directional_progress_segmented`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L98) | `cap_to_cmd=True`, `max_rate=6.0` | Segment-aware linear displacement along heading; cannot be gamed by overspeeding. |
| **Tracking** | `track_lin_vel_x_lin` | `+0.50` | [`cfr.track_lin_vel_x_lin_percmd`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L173) | `scale=max(1, |cmd|+1)` | Strong low-speed pull; prevents slow commands from stalling out. |
| **Tracking** | `track_lin_vel_y_exp` | `+0.50` | [`xr.track_lin_vel_y_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L42) | `std_max=0.25` | Tight lateral velocity tracking; suppresses lateral chassis drift. |
| **Tracking** | `track_ang_vel_z_exp` | `+0.50` | [`xr.track_ang_vel_z_percmd_exp`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L55) | `std_max=0.25` | Exponential yaw velocity tracking near nominal heading. |
| **Tracking** | `track_ang_vel_z_lin` | `+1.00` | [`cfr.track_ang_vel_z_lin`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L162) | `scale=1.0` | Linear yaw gradient beyond 0.5 rad/s where exp kernel vanishes. |
| **Tracking** | `track_avg_lin_vel_xy`| `+0.75` | [`cfr.track_avg_lin_vel_xy_percmd_exp_segmented`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L141) | `std_max=1.62` | 1-second rolling EMA speed tracking, reset per resample leg. |
| **Skate v2** | `leg_utility_swing` | `+0.50` | [`skr.leg_utility_swing`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L106) | `lam_par=0.20`, `u_bar=0.25` | **Bjelonic Stride:** Rewards leg liftoff when reach $u_i < 0.25$; penalizes over-reach ground dragging. |
| **Skate v2** | `neighbor_swing` | `-0.50` | [`skr.neighbor_swing`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L187) | Pairs: front, rear, left, right | **Bjelonic Gait Rule:** Penalizes adjacent pairs swinging simultaneously (forbids lateral pacing & gallop). |
| **Skate v2** | `diagonal_stroke` | `+0.20` | [`skr.diagonal_stroke`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L165) | `gate=(3.0, 3.6)` | **Trotting Pair Stroke:** Rewards simultaneous flight of diagonal wheel pair (FL+RR or FR+RL) above 3.0 m/s; partners with neighbor_swing. |
| **Skate v2** | `stance_leg_push` | `+0.30` | [`skr.stance_leg_push`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L195) | `w_lo=34.0`, `w_hi=40.0 rad/s` | **Stance Stroke:** Rewards backward hub sweep when wheel motor nears saturation ($34 \to 40\text{ rad/s}$). |
| **Skate v2** | `segment_position_goal`| `+2.00` | [`skr.segment_position_goal`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L250) | `t_r=2.0s`, `sigma=1.0m` | **Chamorro Goal:** Evaluates final position target in the last 2s of a segment; allows slowing down for bumps. |
| **Skate v2** | `position_progress` | `+0.50` | [`skr.position_progress`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L275) | `clip=2.0 m/s` | Potential-based shaping: $(\|e\|_{t-1} - \|e\|_t)/\Delta t$ provides dense catch-up gradient without shifting optimum. |
| **Skate v2** | `position_stall` | `-1.00` | [`skr.position_stall`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L289) | `speed_thr=0.1`, `dist_thr=0.5` | **Chamorro Stall:** Penalizes remaining stationary while falling more than 0.5m behind goal. |
| **Energy** | `cost_of_transport` | `-0.40` | [`skr.cost_of_transport_phased`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L325) | `caps=(3.0, 3.4, 5.0)`, `dip=0.3` | **DeepSkate Phased CoT:** $P_{\text{mech}} / (m g v)$ dips to 0.3 at 3.4 m/s (always 0.3 for skate lane) to allow push exploration. |
| **Energy** | `joint_torques_l2` | `-2.0e-5` | [`mjlab_mdp.joint_torques_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L232) | Default asset cfg | Baseline torque regularization; keeps effort reasonable across all 16 joints. |
| **Energy** | `action_rate_l2` | `-0.02` | [`mjlab_mdp.action_rate_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L236) | Default asset cfg | Penalizes first-order action derivative $(a_t - a_{t-1})^2$; suppresses high-frequency motor chatter. |
| **Energy** | `wheel_action_smoothness`| `-0.005`| [`xr.smoothness_term`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L427) | `action_term_names=VEL_ACTION_TERMS` | Penalizes second-order wheel acceleration $(a_t - 2a_{t-1} + a_{t-2})^2$; prevents gear wear. |
| **Contact** | `wheel_air_dwell` | `-1.00` | [`cfr.wheel_air_dwell_speed_gated`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L37) | `gate=(2.5, 3.4)`, `relax=0.9` | Speed-gated airborne dwell penalty. Relaxes by 90% at speed and by 85% when stalled at obstacles. |
| **Contact** | `wheel_contact_cycles` | `-0.005`| [`cfr.wheel_touchdown_rate_speed_gated`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L48) | `relax=0.9` | Penalizes rapid wheel chattering on/off ground. Relaxed at speed to permit push-glide touchdowns. |
| **Contact** | `touchdown_slip` | `-0.05` | [`skr.touchdown_slip`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L354) | `r=0.086m`, `clip=3.0` | **Landing Slip:** Penalizes $\|\omega r - v_{\text{axle}, x}\|$; forces wheel to pre-spin to ground speed before touchdown! |
| **Contact** | `ground_reaction_force_moving` | `-0.001` | [`cfr.grf_when_moving_speed_gated`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L59) | `relax=0.5` | Limits ground impact peaks $> 180\text{ N}$ while traveling. |
| **Contact** | `soft_landing` | `-2.0e-3` | [`gpr.soft_landing`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L1126) | `max_force=500.0N` | Penalizes extreme touchdown shock loads on the wheel hubs upon landing. |
| **Stability** | `ang_vel_xy` | `-0.05` | [`skr.ang_vel_xy_speed_scaled`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L380) | `ramp=(2.0, 5.0)`, `k=3.0` | Roll and pitch angular velocity penalty; scales $\times 1 \to \times 3$ at high speed to eliminate wobbles. |
| **Stability** | `flat_orientation_l2` | `-0.50` | [`gpr.flat_orientation_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L427) | Default asset cfg | Penalizes chassis pitch and roll deviations relative to gravity vector. |
| **Stability** | `base_height` | `-15.0` | [`gpr.base_height_target`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L442) | `target=0.44049m`, `max_error=0.3m` | Maintains nominal 0.44m standing clearance; prevents sagging under heavy payloads. |
| **Stability** | `lin_vel_z_l2` | `-1.00` | [`gpr.lin_vel_z_l2`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L412) | `max_vel=1.0 m/s` | Suppresses vertical chassis bounce $\dot{z}^2$; stabilizes camera and rolling dynamics. |
| **Safety** | `fall` | `-250.0` | [`envs_mdp.is_terminated`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py#L151) | $70^{\circ}$ pitch/roll cutoff | Hard termination at $70^{\circ}$ orientation. Penalty $-250 \times 0.02 = -5.0$ per fall. |
| **Safety** | `self_collision` | `-1.00` | [`cfr.self_collision_count`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L301) | `sensor_name=self_contact` | Penalizes leg-vs-leg and wheel-vs-trunk internal collisions. |
| **Posture** | `joint_deviation_hip` | `-0.40` | [`skr.joint_deviation_speed_gated`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L307) | `relax=0.9`, `gate=(2.5, 3.4)` | **SKATER Swizzle Unlocked:** Rigid -0.4 at standing; relaxes to -0.04 at speed to allow hip swizzles. |
| **Posture** | `joint_pos_penalty` | `-1.00` | [`cfr.joint_pos_penalty_speed_gated`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L70) | `relax=0.8` on moving branch | Keeps standing stance rigid ($\times 3$); relaxes moving branch at speed to permit deep leg extensions. |
| **Idle** | `no_command_motion` | `-0.10` | [`xr.no_command_motion`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L380) | `max_v=3.0`, `max_w=2.0`, `max_wheel=45` | Clamped zero-command brake; prevents backward crawling when commanded to stand. |

---

## 3. Deep Dive: Skate v2 Mechanics

### 3.1 Bjelonic Kinematic Utility & Asynchronous Swings
Implemented in [`skate_rewards.py#L106-L162`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L106-L162).

The reach envelope is an ellipse around each wheel's reference axle position in the base frame (derived via forward kinematics from nominal stance):
$$u_i = 1 - \sqrt{\left(\frac{e_{x, i}}{\lambda_{\parallel}}\right)^2 + \left(\frac{e_{y, i}}{\lambda_{\perp}}\right)^2}$$
Where $\lambda_{\parallel} = 0.20\,\text{m}$ (longitudinal) and $\lambda_{\perp} = 0.10\,\text{m}$ (lateral).

* **Airborne Leg:** Earns $R_{\text{swing}} = \frac{u_{\text{bar}} - u_i}{u_{\text{bar}}}$. When $u < u_{\text{bar}}$ ($0.25$), this pays positive reward to swing forward. If lifted while still in a good propulsion position ($u > u_{\text{bar}}$), it is penalized.
* **Grounded Leg:** If $u < 0$ (pulled past the reach boundary while still on ground), it is penalized as an anchor drag.
* **Neighbor Rule (`neighbor_swing`):** Evaluates adjacent pairs `((FL, FR), (RL, RR), (FL, RL), (FR, RR))`. Penalizes having both front, both rear, or both lateral legs airborne simultaneously, forbidding unstable lateral pacing or gallops.

---

### 3.2 Diagonal Trotting Stroke (`diagonal_stroke`)
Implemented in [`skate_rewards.py#L165-L184`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L165-L184).

While `neighbor_swing` forbids unstable adjacent pairs, `diagonal_stroke` acts as its active, positive counterpart:
$$\text{diag} = (FL_{\text{air}} \land RR_{\text{air}} \land \neg FR_{\text{air}} \land \neg RL_{\text{air}}) \lor (FR_{\text{air}} \land RL_{\text{air}} \land \neg FL_{\text{air}} \land \neg RR_{\text{air}})$$

$$R_{\text{diag}} = \text{diag} \cdot \left(1.0 - \text{speed\_gate}(v_{\text{cmd}}, 3.0, 3.6)\right)$$

* **Gated Activation ($3.0 \to 3.6\text{ m/s}$):** Zero below $3.0\text{ m/s}$ so the robot never takes unneeded stepping motions at pure rolling speeds.
* **Speed-Coordinated Trot:** Above $3.6\text{ m/s}$, pays $+0.20$ whenever exactly one diagonal pair is airborne while the other pair propels on the ground. This guides the RL policy to quickly discover the stable, alternating push/recover stride cycle without trial-and-error falling.

---

### 3.3 Stance Leg Sweep Past 3.44 m/s (`stance_leg_push`)
Implemented in [`skate_rewards.py#L195-L245`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L195-L245).

At pure rolling, wheel speed saturates at $\omega_{\max} = 40.0\,\text{rad/s}$ ($3.44\,\text{m/s}$). To add body speed, the hip and thigh motors sweep the axle backwards relative to the body at velocity $v_{\text{axle}, x}^{\mathcal{B}} < 0$:
$$v_{\text{body}} = r \cdot \omega_{\text{wheel}} + |v_{\text{axle}, x}^{\mathcal{B}}|$$

The reward selectively gates on each individual wheel:
$$\text{scale}_i = \text{clamp}\left(\frac{\omega_i - 34.0\,\text{rad/s}}{40.0 - 34.0}, \; 0.0, \; 1.0\right)$$
Only when a grounded wheel is spinning near its torque limit ($\omega > 34\,\text{rad/s}$) does sweeping the leg backwards earn reward:
$$R_{\text{push}} = \sum_{i \in \text{grounded}} \text{scale}_i \cdot \min\left(|v_{\text{axle}, x, i}^{\mathcal{B}}|, \; 2.0\,\text{m/s}\right)$$

---

### 3.4 Touchdown Pre-Spin Slip Matching (`touchdown_slip`)
Implemented in [`skate_rewards.py#L354-L377`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L354-L377).

Above $3.87\,\text{m/s}$ rolling ($45\,\text{rad/s}$), wheel motors cannot provide forward driving torque. If an airborne wheel touches down at zero speed, it acts like a locked brake pad, causing severe shock loads and chassis pitching.

`touchdown_slip` detects first contact and penalizes the discrepancy between wheel rotational surface velocity and ground relative speed:
$$\text{Slip}_i = |\omega_i \cdot r - v_{\text{axle}, x, i}|$$
$$R_{\text{slip}} = - w_{\text{slip}} \cdot \sum_{i} \mathbb{I}_{\text{first\_contact}, i} \cdot \frac{\min(\text{Slip}_i, \; 3.0\,\text{m/s})}{\Delta t}$$
This teaches the policy to **spin the wheel up to match ground speed while still in the air before landing**.

---

### 3.5 Phased Cost of Transport (`cost_of_transport_phased`)
Implemented in [`skate_rewards.py#L325-L351`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L325-L351).

Cost of Transport measures energy efficiency per meter:
$$\text{CoT} = \frac{\sum_j |\tau_j \cdot \dot{q}_j|}{m \cdot g \cdot \max(\|v_{xy}\|, 0.5)}$$

* **Curriculum Phasing:** The penalty weight dips from $1.0\times$ down to $0.3\times$ between $3.0\text{--}3.4\text{ m/s}$ so energetic leg pushes are not penalized, and ramps back up to $1.0\times$ by $5.0\text{ m/s}$ to force crouched, low-power glides.
* **Skate-Practice Lane Exemption:** For environments designated in the skate lane (`is_skate_env = True`), `cost_of_transport_phased` automatically clamps the scale to `dip = 0.3` starting at iteration 0, regardless of the main curriculum `cap_x`.

---

### 3.6 Chamorro Position-Based Obstacle Goal (`segment_position_goal` & `position_progress`)
Implemented in [`skate_rewards.py#L250-L287`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L250-L287).

Blind robots traversing $10\,\text{cm}$ obstacles must be allowed to decelerate upon curb contact and catch up afterward without getting hammered by an instantaneous velocity tracking penalty.

* **Target Goal**: The commanded velocity is integrated over the 7-second segment to form a dynamic world-frame position target $p_{\text{target}}$.
* **Potential-Based Shaping (`position_progress`)**:
  $$\Phi_t = - \|p_{\text{target}, t} - p_{\text{robot}, t}\|$$
  $$R_{\text{progress}} = \frac{\Phi_t - \Phi_{t-1}}{\Delta t} = \frac{\|e\|_{t-1} - \|e\|_t}{\Delta t}$$
  Because this is a pure potential difference, it adds dense guidance on every single step without shifting the optimal policy (Ng et al., 1999).
* **Position Stall (`position_stall`)**: Evaluates $\mathbb{I}_{\|v\| < 0.1} \land \mathbb{I}_{\|v_{\text{cmd}}\| > 0.3} \land \mathbb{I}_{\|e\| > 0.5\,\text{m}}$. Penalizes remaining stationary while trapped behind a step.

---

## 4. Curriculum Engine & Runner Automation

### 4.1 Anti-Stall Speed Unlock (Commit `61c1a0d`)
Implemented in [`twofold_curriculum.py#L104-L135`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/twofold_curriculum.py#L104-L135).

Under the standard `robust_first` protocol, `cap_x` is locked at $2.0\,\text{m/s}$ until $\rho = 1.0$. The **Anti-Stall Unlock** prevents unattended overnight runs from stalling if friction or push disturbances cause $\rho$ to stall near $0.85$:
$$\text{Speed Unlocked} \iff (\rho \ge \rho_{\text{unlock\_at}}) \;\lor\; (\text{locked\_decisions} \ge \text{lock\_max\_decisions}) \;\lor\; \text{latched}$$

* $\rho_{\text{unlock\_at}} = 0.80$: Speed past $2.0\,\text{m/s}$ unlocks once $\rho \ge 0.80$.
* $\text{lock\_max\_decisions} = 60$: If held at the lock for 60 consecutive decisions ($\approx 875$ iterations with 4096 envs $\times$ 24 steps), speed automatically unlocks regardless of $\rho$.
* **Latched State**: Once opened, `speed_unlocked = True` permanently latches.

### 4.2 Skate-Practice Lane (Commit `79afcb6`)
Implemented in [`twofold_commands.py#L127-L140`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/tasks/velocity/mdp/twofold_commands.py#L127-L140).

* **10% Population Share (`skate_frac = 0.10`):** 10% of moving environments receive a straight-line velocity target in $3.6\text{--}4.5\,\text{m/s}$ starting right from **iteration 0**.
* **ACS Leashed:** The commanded target is leashed so that it leads the robot's actual measured forward velocity by at most $1.0\,\text{m/s}$ ($v_{\text{cmd}} \in [v_{\text{meas}}, v_{\text{meas}} + 1.0]$), preventing command blowout.
* **Curriculum Isolation:** Marked as probe environments (`is_probe_env = True`). Falls or tracking errors in this lane are **excluded from all curriculum promotion gates**, so early exploratory falls never penalize $\rho$ or hold back `cap_x`.
* **Telemetry:** The actual forward speed achieved in this lane is tracked and logged directly as `Curriculum/twofold/skate_vx`.

### 4.3 Automated Best Policy Checkpointing (Commit `79afcb6`)
Implemented in [`xterra_loco/mjlab/rl/runner.py#L254-L295`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/xterra_loco/mjlab/rl/runner.py#L254-L295).

Unattended training runs no longer require manually searching through thousands of checkpoints. On every save, the runner checks:
$$\text{Qualifies} \iff (\rho \ge 0.80) \;\land\; (\text{hi\_falls} \le 0.08)$$

* **Selection Metric:** Checkpoints are ranked by highest forward speed capability `cap_x`, with ties broken by lowest top-speed fall rate (`-hi_falls`).
* **Artifact Directory (`<run_dir>/best/`):** Automatically copies and updates:
  - `model_best.pt`: Actor-critic model weights.
  - `deploy.yaml` & `agent.yaml`: Simulation and deployment configs.
  - `best_info.yaml`: Checkpoint iteration, `cap_x`, `rho`, `hi_falls`, and tracking error.

### 4.4 Recurrent Actor Architecture (`ACTOR_ARCH=lstm`)
Implemented in [`scripts/train_hs_dhav1w.sh#L23`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/scripts/train_hs_dhav1w.sh#L23) and [`scripts/sim2sim_mujoco_dhav1w.py#L180-L195`](file:///mnt/Windows_SSD/Users/sheet/Desktop/AKSHAT/INTER_IIT/scripts/sim2sim_mujoco_dhav1w.py#L180-L195).

* **Default Architecture**: 1-layer LSTM cell (hidden dimension 128) over a 6-frame observation history ($360\text{-d}$ flattened input).
* **Evaluator Compatibility**: `sim2sim_mujoco_dhav1w.py` dynamically checks checkpoint keys for `actor.rnn.*` and automatically constructs the matching recurrent encoder for zero-code-change evaluation.

---

## 5. Telemetry & TensorBoard Key Mapping

Monitor your run in TensorBoard (`tensorboard --logdir logs/him_rsl_rl/mjlab/dhav1w/highspeed`) or launch the layout script:
```bash
python scripts/tb_dashboard.py --logdir logs/him_rsl_rl/mjlab/dhav1w/highspeed/<RUN_NAME>
```

| TensorBoard Tag | Expected Healthy Evolution | Failure Indicator |
| :--- | :--- | :--- |
| **`Curriculum/twofold/cap_x`** | Steps up: $1.0 \to 2.0$ (holds until unlock) $\to 3.4 \to 6.0\,\text{m/s}$. | Flatlining below $3.4\,\text{m/s}$ after unlock. |
| **`Curriculum/twofold/rho`** | Climbs $0.0 \to 1.0$ while `cap_x = 2.0 m/s`. | Stalling below 0.80 (check standing drift and low-speed fall rate). |
| **`Curriculum/twofold/speed_unlocked`** | Switches from $0.0 \to 1.0$ when $\rho \ge 0.80$ or at 60 decisions. | Remains 0.0 past iteration 1000. |
| **`Curriculum/twofold/skate_vx`** | Rises from $1.5 \to 3.44 \to 4.5\,\text{m/s}$ as leg strokes develop. | Stalling at $3.44\,\text{m/s}$ (wheels saturated without leg sweep). |
| **`Episode_Reward/diagonal_stroke`** | Rises steadily above $3.0\,\text{m/s}$ as trotting flight rhythm forms. | Remaining zero at speeds $> 3.6\,\text{m/s}$. |
| **`Episode_Reward/leg_utility_swing`** | Transitions from negative $\to$ positive as legs take purposeful strides. | Remaining deeply negative (indicates premature hopping). |
| **`Episode_Reward/stance_leg_push`** | Zero below $3.2\,\text{m/s}$; rises steadily above $3.4\,\text{m/s}$. | Zero at $4.0\,\text{m/s}$ (legs not pushing during stance). |
| **`Episode_Reward/touchdown_slip`** | Starts negative ($-0.5$), trends towards zero (pre-spinning). | Remaining negative (landing wheels slipping on contact). |
| **`Episode_Reward/cost_of_transport`** | Dips around $3.4\,\text{m/s}$, stabilizes below $0.45$ at $5.0\,\text{m/s}$. | Spiking above $1.0$ at top speed. |
| **`Curriculum/twofold/hi_falls`** | Stays strictly $< 0.08$ ($8\%$ fall rate limit at high speed). | Exceeding $0.15$ (blocks promotion) or $0.30$ (triggers cap shrink). |

---

## 6. Official Verification & Submission Export

Before making a submission commit, verify policy compliance and export:

```bash
# 1. Run unit test suite (47 tests covering twofold curriculum and skate rewards)
pytest tests/test_skate_rewards.py tests/test_twofold_curriculum.py

# 2. Export TorchScript model to submission/final.pt directly from automated best run:
python scripts/export_final.py \
    --checkpoint logs/him_rsl_rl/mjlab/dhav1w/highspeed/<RUN_NAME>/best/model_best.pt \
    --check submission/final.pt
```
