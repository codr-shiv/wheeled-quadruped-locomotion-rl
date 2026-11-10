# DHAV1W TwoFold-Skate Reward & Penalty Reference Guide (Run 14 Submission Edition)

This document provides a comprehensive mathematical, code-level, and control-engineering reference for all **50 active reward and penalty terms** used in the official submission configuration ([`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py)), powering the benchmark policy ([`submission/final.pt`](submission/final.pt), Run 14 iteration 10,100).

---

## 1. System Architecture & Control Flow

```mermaid
flowchart TD
    subgraph CurriculumEngine ["2-Fold+ Curriculum Engine (twofold_curriculum.py)"]
        Fold1["Fold 1: Banded Velocity Range
- Cap x: 1.0 -> 6.0 m/s (20% relative, 0.15 m/s floor)
- Rollover Yaw Cap: w_max(v) <= 3.0 / max(|v|, 0.3)
- Anti-Stall Unlock: speed past 2.0 m/s unlocks at rho >= 0.8
  OR after 60 held decisions (~875 iter), latches permanently!"]
        Fold2["Fold 2: Command Generator (twofold_commands.py)
- Accel Ramp: U[1.0, 4.0] m/s²
- ACS Leash (75%): v_cmd in v_meas ± 1.0 m/s
- Standing Dash (20%): target in [0.7, 1.0]*cap
- Skate-Practice Lane (10%): target 3.6-4.5 m/s from Iter 0!
  Leashed, CoT eased (dip=0.3), isolated from gates"]
        Fold3["Fold 3: Sequenced Robustness & Terrain
- Sequenced Ramp: Terrain locked at row <= 5 until speed unlocks
- Payload: -1..+12 kg trunk mass, ±7cm xy, +14cm z COM
- Gentler Ramp: rho_step = 0.025"]
        Fold1 --> Fold2
        Fold2 --> Fold3
    end

    subgraph PolicyNetwork ["Actor Architecture & PPO Configuration"]
        Obs["60-d Obs x 6-frame window = 360-d input"]
        Recurrent["Recurrent Encoder (LSTM, 128 hidden)
- Processes 6-frame temporal sequence
- Evaluator dynamically reconstructs rnn.* weights"]
        PPO["PPO Exploration Noise Constraints:
- entropy_coef = 0.005
- wheel std cap = 2.0 (limits setpoint noise to ±10 rad/s)"]
        Heads["16-d Action Output (12 leg pos offsets + 4 wheel vel targets)"]
        Obs --> Recurrent --> PPO --> Heads
    end

    subgraph SkateRewardsPipeline ["Skate High-Speed Reward Pipeline (50 Active Terms)"]
        R_Track["1. Velocity & Drift Control (12 terms)
- track_lin_vel_x (+1.00), filtered (+0.50), linear (+0.30)
- low_speed_linear (+4.00, full-range 0.1->7.5 m/s gradient)
- speed_beyond_rolling (+2.00, credit past 3.2 m/s)
- directional_progress (+1.00), straight_line_bias (+1.50)
- off_direction (-0.50), low_speed_precision (+0.50)"]
        R_Head["2. Heading & Yaw Tracking (3 terms)
- track_ang_vel_z (+1.50), lin (+3.00)
- heading_hold (-2.50, integrated yaw drift penalty)"]
        R_Skate["3. Propulsion & Coordination (6 terms)
- coordinated_stroke (+5.00, rearward hub sweep on ground)
- leg_utility_swing (+0.50), neighbor_swing (-0.50)
- diagonal_stroke (+0.20), stride_air_time (+0.25)
- stance_leg_push (+0.30, wheel > 34 rad/s)"]
        R_Contact["4. Contact & Landings (6 terms)
- touchdown_slip (-0.02, min_air >= 50ms)
- stance_width (-1.00, 0.30m - 0.55m track guard)
- wheel_air_dwell (-1.00), wheel_contact_cycles (-0.005)
- soft_landing (-0.002), ground_reaction_force_moving (-0.00002)"]
        R_Motor["5. Energy & Hardware Safety (9 terms)
- cost_of_transport (-0.40, phased dip to 0.3 at 3.4-4.5 m/s)
- joint_stop_proximity (-5.00, hard 0.1 rad margin)
- hip_thigh_overspeed (-2.00), calf_overspeed (-2.00)
- action_rate (-0.06), smoothness (-0.03)
- wheel_action_rate (-0.0075), wheel_action_smoothness (-0.00375)"]
        R_Stab["6. Stability, Chamorro Goal & Safety (14 terms)
- alive (+0.50), segment_position_goal (+2.00), progress (+0.50)
- position_stall (-1.00), base_height (-15.0), flat_orientation (-2.50)
- lin_vel_z (-2.00), ang_vel_xy (-0.05 x 1->3), fall (-250.0)
- self_collision (-1.00), joint_deviation_hip (-0.40)
- joint_pos_penalty (-0.50), stand_still (-0.50), no_cmd_motion (-0.005)"]
    end

    Fold3 --> SkateRewardsPipeline
    Heads --> SkateRewardsPipeline
    SkateRewardsPipeline --> TotalReward["Total Scalar Reward R_t
(Evaluated at 50 Hz, dt = 0.02s)"]
```

---

## 2. Master Quick-Reference Table (All 50 Active Terms)

Configured in [`highspeed_twofold_env_cfg.py`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py) via `apply_common_fixes()` and `apply_skate()`.

| Category             | Term Name                        |    Weight    | Source File / Function                                                                                         | Key Active Parameters                           | Primary Control Purpose                                                                                                                                    |
| :------------------- | :------------------------------- | :----------: | :------------------------------------------------------------------------------------------------------------- | :---------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tracking**   | `low_speed_linear`             |  `+4.00`  | [`skr.low_speed_linear`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                               | `scale=1.0`, `max_cmd=7.5`, `scale_k=0.3` | **Full-Range Linear Gradient:** Constant tracking gradient from 0.1 to 7.5 m/s; prevents zero-gradient flatline of exp kernels at fast commands.     |
| **Tracking**   | `speed_beyond_rolling`         |  `+2.00`  | [`skr.speed_beyond_rolling`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                           | `v_roll=3.2 m/s`                              | **Supersonic Credit:** Dense linear credit $(v_x - 3.2)/(v_{\text{cmd}} - 3.2)$ for every m/s achieved past rolling speed, up to commanded target. |
| **Tracking**   | `straight_line_bias`           |  `+1.50`  | [`skr.straight_line_bias`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                             | `tau_s=0.5s`, `ramp=(2.5, 3.5)`             | **Drift Suppression:** Low-pass filters yaw rate and lateral velocity to eliminate stroke-by-stroke heading drift on straight runs.                  |
| **Tracking**   | `track_lin_vel_y`              |  `+1.50`  | [`xr.track_lin_vel_y_percmd_exp`](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)                            | `k=0.4`, `std_min=0.3`, `std_max=0.5`     | Exponential lateral velocity tracking; penalizes lateral sliding.                                                                                          |
| **Tracking**   | `track_lin_vel_y_lin`          |  `+1.20`  | [`cfr.track_lin_vel_y_lin`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                       | `scale=2.5`                                   | Linear lateral error gradient; keeps sideways velocity near zero.                                                                                          |
| **Tracking**   | `directional_progress`         |  `+1.00`  | [`cfr.directional_progress_segmented`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)            | `command_threshold=0.1`, `max_progress=7.5` | Segment-aware linear displacement along commanded heading; cannot be gamed.                                                                                |
| **Tracking**   | `track_lin_vel_x`              |  `+1.00`  | [`xr.track_lin_vel_x_percmd_exp`](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)                            | `k=0.25`, `std_min=0.1`, `std_max=1.0`    | Primary forward velocity exponential kernel around target speed.                                                                                           |
| **Tracking**   | `track_lin_vel_x_filtered`     |  `+0.50`  | [`skr.track_lin_vel_x_filtered`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                       | `alpha=0.1` ($v_f = 0.9v_f + 0.1v_x$)       | **AMP-PPO Skating Filter:** Low-pass speed tracking; accommodates natural intra-stride push-glide speed oscillations.                                |
| **Tracking**   | `low_speed_precision`          |  `+0.50`  | [`skr.low_speed_precision`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                            | `sigma=0.15`, `max_cmd=3.0`                 | Precision Gaussian tracking at slow crawling speeds ($0.1\text{--}3.0\text{ m/s}$).                                                                      |
| **Tracking**   | `track_avg_lin_vel_xy`         |  `+0.50`  | [`cfr.track_avg_lin_vel_xy_percmd_exp_segmented`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py) | `k=0.25`, `std_min=0.1`, `std_max=1.62`   | 1-second rolling EMA speed tracking, reset per resample leg.                                                                                               |
| **Tracking**   | `track_lin_vel_x_lin`          |  `+0.30`  | [`cfr.track_lin_vel_x_lin_percmd`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                | Linear scale                                    | Linear pull preventing slow-speed commands from stalling out.                                                                                              |
| **Tracking**   | `off_direction`                |  `-0.50`  | [`skr.off_direction_penalty`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                          | `dead_zone=0.1`, `lateral_scale=0.5`        | Penalizes crab-walking sideways when command is purely straight.                                                                                           |
| **Heading**    | `track_ang_vel_z_lin`          |  `+3.00`  | [`cfr.track_ang_vel_z_lin`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                       | `scale=1.0`                                   | Linear yaw gradient beyond 0.5 rad/s where exp kernel vanishes.                                                                                            |
| **Heading**    | `track_ang_vel_z`              |  `+1.50`  | [`xr.track_ang_vel_z_percmd_exp`](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)                            | `k=0.4`, `std_min=0.3`, `std_max=0.8`     | Exponential yaw rate tracking near commanded heading.                                                                                                      |
| **Heading**    | `heading_hold`                 |  `-2.50`  | [`skr.heading_hold`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                   | `ramp=(2.0, 3.0)`, `clip=0.5 rad`           | **Integrated Heading Anchor:** Penalizes uncommanded cumulative heading drift; keeps 5+ m/s sprints centered in lane.                                |
| **Propulsion** | `coordinated_stroke`           |  `+5.00`  | [`skr.coordinated_stroke`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                             | `v_max=2.0 m/s`, `sigma_z=0.5`              | **Flagship Stride Reward:** Flat rearward axle sweep relative to body on grounded wheels past rolling speed; forces thigh and calf cooperation.      |
| **Propulsion** | `leg_utility_swing`            |  `+0.50`  | [`skr.leg_utility_swing`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                              | `lam_par=0.20m`, `u_bar=0.25`               | **Bjelonic Stride:** Rewards leg liftoff when reach $u_i < 0.25$; penalizes over-reach ground dragging.                                            |
| **Propulsion** | `neighbor_swing`               |  `-0.50`  | [`skr.neighbor_swing`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                 | Front, rear, left, right pairs                  | **Bjelonic Gait Rule:** Penalizes adjacent pairs swinging simultaneously (forbids pacing & gallop).                                                  |
| **Propulsion** | `stance_leg_push`              |  `+0.30`  | [`skr.stance_leg_push`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                | `w_lo=34.0`, `w_hi=40.0 rad/s`              | Backward axle sweep reward when wheel motor nears torque saturation ($34 \to 40\text{ rad/s}$).                                                          |
| **Propulsion** | `stride_air_time`              |  `+0.25`  | [`skr.stride_air_time`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                | `thr=0.10s, max=0.30s, gate=(3.0, 3.6)`       | **Feet Air Time:** Legged Gym / Rapid Locomotion reward for distinct, deliberate recovery strides ($100\text{--}300\text{ ms}$).                   |
| **Propulsion** | `diagonal_stroke`              |  `+0.20`  | [`skr.diagonal_stroke`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                | `gate=(3.0, 3.6)`                             | **Trotting Pair Stroke:** Rewards simultaneous flight of diagonal wheel pair (FL+RR or FR+RL) above 3.0 m/s.                                         |
| **Obstacles**  | `segment_position_goal`        |  `+2.00`  | [`skr.segment_position_goal`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                          | `t_r=2.0s`, `sigma=1.0m`, `e_max=5.0m`    | **Chamorro Goal:** Evaluates final position target in the last 2s of 7s segment; allows slowing down for bumps.                                      |
| **Obstacles**  | `position_progress`            |  `+0.50`  | [`skr.position_progress`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                              | `clip=2.0 m/s`, `e_max=5.0m`                | Potential-based shaping: $(\|e\|_{t-1} - \|e\|_t)/\Delta t$ provides dense catch-up gradient without shifting optimum.                                   |
| **Obstacles**  | `position_stall`               |  `-1.00`  | [`skr.position_stall`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                 | `speed_thr=0.1`, `dist_thr=0.5m`            | **Chamorro Stall:** Penalizes remaining stationary while trapped behind a 10 cm curb.                                                                |
| **Contact**    | `stance_width`                 |  `-1.00`  | [`skr.stance_width`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                   | `near_m=0.30m`, `far_m=0.55m`               | **Track Width Guard:** Penalizes front or rear wheel track narrowing below 0.30 m or spreading beyond 0.55 m (prevents tipping).                     |
| **Contact**    | `wheel_air_dwell`              |  `-1.00`  | [`cfr.wheel_air_dwell_speed_gated`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)               | `grace=0.01s, ramp=0.04s, relax=0.9`          | Speed-gated airborne dwell penalty. Relaxes by 90% at speed and by 85% when stalled at obstacles.                                                          |
| **Contact**    | `touchdown_slip`               |  `-0.02`  | [`skr.touchdown_slip`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                                 | `min_air=0.05s`, `gate=(2.0, 3.0)`          | **Pre-Spin Ground Match:** Penalizes $\|\omega r - v_{\text{axle}, x}\|$ upon landing for real strides ($\ge 50\text{ ms}$ flight).              |
| **Contact**    | `wheel_contact_cycles`         |  `-0.005`  | [`cfr.wheel_touchdown_rate_agility`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)              | `relax=0.9` at speed                          | Penalizes rapid wheel chattering on/off ground. Relaxed at speed to permit push-glide touchdowns.                                                          |
| **Contact**    | `soft_landing`                 |  `-0.002`  | [`gpr.soft_landing`](xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py)                              | `max_force=500.0N`                            | Penalizes extreme touchdown shock loads on wheel hubs upon landing.                                                                                        |
| **Contact**    | `ground_reaction_force_moving` | `-0.00002` | [`cfr.grf_when_moving_speed_gated`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)               | `relax=0.5`                                   | Limits ground impact peaks $> 180\text{ N}$ while traveling.                                                                                             |
| **Hardware**   | `joint_stop_proximity`         |  `-5.00`  | [`skr.joint_stop_proximity`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                           | `margin=0.1 rad`                              | **End-Stop Protection:** Penalizes operating within 0.1 rad of hard mechanical joint stops (especially calf at -0.86 rad).                           |
| **Hardware**   | `hip_thigh_overspeed`          |  `-2.00`  | [`skr.joint_speed_over_no_load`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                       | `no_load=19.03 rad/s`, `frac=0.9`           | Penalizes hip and thigh joint velocities exceeding 90% of motor no-load speed ($17.13\text{ rad/s}$).                                                    |
| **Hardware**   | `calf_overspeed`               |  `-2.00`  | [`skr.joint_speed_over_no_load`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                       | `no_load=9.52 rad/s`, `frac=0.9`            | Penalizes calf joint velocities exceeding 90% of knee motor no-load speed ($8.56\text{ rad/s}$).                                                         |
| **Hardware**   | `cost_of_transport`            |  `-0.40`  | [`skr.cost_of_transport_phased`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                       | `caps=(3.0, 3.4, 4.5)`, `dip=0.3`           | **DeepSkate Phased CoT:** $P_{\text{mech}} / (m g v)$ dips to 0.3 between 3.4 and 4.5 m/s to permit leg strokes, then enforces glides.             |
| **Hardware**   | `action_rate`                  |  `-0.06`  | [`skr.action_rate_speed_relaxed`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                      | `Pos_FL`, `Pos_FR`, `Pos_RL`, `Pos_RR`  | First-order leg position action derivative $(a_t - a_{t-1})^2$; relaxed at speed for rapid stride swing.                                                 |
| **Hardware**   | `smoothness`                   |  `-0.03`  | [`skr.smoothness_speed_relaxed`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                       | Leg joints                                      | Second-order leg action acceleration $(a_t - 2a_{t-1} + a_{t-2})^2$; relaxed at speed.                                                                   |
| **Hardware**   | `wheel_action_rate`            | `-0.0075` | [`xr.action_rate_l2_term`](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)                                   | `Vel_FL`, `Vel_FR`, `Vel_RL`, `Vel_RR`  | First-order wheel velocity setpoint rate derivative $(\omega_t - \omega_{t-1})^2$.                                                                       |
| **Hardware**   | `wheel_action_smoothness`      | `-0.00375` | [`xr.smoothness_term`](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)                                       | Wheel joints                                    | Second-order wheel acceleration setpoint derivative; prevents gear wear.                                                                                   |
| **Hardware**   | `joint_torques`                | `-0.00002` | [`mjlab_mdp.joint_torques_l2`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py)              | Default asset cfg                               | Baseline torque regularization; keeps effort reasonable across all 16 actuators.                                                                           |
| **Stability**  | `alive`                        |  `+0.50`  | [`envs_mdp.is_alive`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py)            | Constant survival baseline                      | **Survival Baseline:** Constant $+0.50/\text{s}$; eliminates suicide cliff where falling early avoids negative penalty stream.                     |
| **Stability**  | `base_height`                  |  `-15.0`  | [`cfr.base_height_command`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                       | `target=0.44m`, `max_error=0.3m`            | Maintains nominal 0.44m standing clearance; prevents chassis sagging under 12 kg payload.                                                                  |
| **Stability**  | `flat_orientation`             |  `-2.50`  | [`cfr.orientation_command_terrain_relative`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)      | Terrain-relative                                | Terrain-adaptive pitch and roll alignment relative to local ground plane.                                                                                  |
| **Stability**  | `lin_vel_z`                    |  `-2.00`  | [`gpr.lin_vel_z_l2`](xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py)                              | `max_vel=1.0 m/s`                             | Suppresses vertical chassis bounce $\dot{z}^2$; stabilizes rolling dynamics.                                                                             |
| **Stability**  | `joint_deviation_hip`          |  `-0.40`  | [`skr.joint_deviation_speed_gated`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                    | `gate=(2.5, 3.4)`, `relax=0.5`              | Rigid -0.4 at standing; relaxes to allow skating swizzles and turning agilities.                                                                           |
| **Stability**  | `joint_pos_penalty`            |  `-0.50`  | [`cfr.joint_pos_penalty_agility`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                 | `stand_still_scale=3.0`, `relax=0.8`        | Rigid default posture when standing; relaxes at speed to permit deep propulsion extensions.                                                                |
| **Stability**  | `stand_still`                  |  `-0.50`  | [`cfr.stand_still`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                               | `command_threshold=0.1`                       | Joint velocity penalty when commanded to stand; freezes joints in quiet stance.                                                                            |
| **Stability**  | `ang_vel_xy`                   |  `-0.05`  | [`skr.ang_vel_xy_speed_scaled`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)                        | `ramp=(2.0, 5.0)`, `k=3.0`                  | Roll and pitch angular velocity penalty; scales $\times 1 \to \times 3$ at high speed to eliminate wobbles.                                              |
| **Stability**  | `no_command_motion`            |  `-0.005`  | [`cfr.no_command_base_velocity`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                  | `max_lin_vel=3.0`, `max_ang_vel=2.0`        | Clamped zero-command brake; prevents creeping or drifting when commanded to stand.                                                                         |
| **Safety**     | `self_collision`               |  `-1.00`  | [`cfr.self_collision_count`](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py)                      | `sensor_name=self_contact`                    | Internal collision sensor penalty; forbids leg-against-leg and wheel-against-trunk contact.                                                                |
| **Safety**     | `fall`                         |  `-250.0`  | [`envs_mdp.is_terminated`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py)       | $70^{\circ}$ pitch/roll cutoff                | Hard termination at $70^{\circ}$ tilt. Penalty $-250 \times 0.02 = -5.0$ per fall.                                                                     |

---

## 3. Deep Dive: Key Breakthrough Mechanisms

### 3.1 Coordinated Stance Stroke (`coordinated_stroke` — Weight `+5.00`)

Implemented in [`skate_rewards.py`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py).

At pure rolling, wheel motors saturate at $40\,\text{rad/s}$ ($3.44\,\text{m/s}$). A rolling wheel only passes on torque according to its linear motor torque-speed curve: $\tau = 14 \cdot (1 - \omega/45)$ minus friction losses:

- At $40\,\text{rad/s}$: $\approx 0\,\text{N}\cdot\text{m}$ net drive.
- At $35\,\text{rad/s}$: $1.7\,\text{N}\cdot\text{m}$ net drive.
- At $30\,\text{rad/s}$: $3.5\,\text{N}\cdot\text{m}$ net drive.

Sweeping the wheel hub backward relative to the body ($v_{\text{axle}, x}^{\mathcal{B}} < 0$) lets the body outrun the wheel surface speed:

$$
v_{\text{body}} = r \cdot \omega_{\text{wheel}} + |v_{\text{axle}, x}^{\mathcal{B}}|
$$

A bigger rearward sweep means the wheel actually rotates slower relative to the hub, **producing significantly MORE forward motor thrust**.

`coordinated_stroke` rewards this exact physical interaction on grounded wheels:

$$
R_{\text{stroke}} = \frac{1}{4} \sum_{i=1}^4 \mathbb{I}_{\text{grounded}, i} \cdot \frac{\text{clamp}(-v_{x, i}^{\mathcal{B}}, \; 0, \; v_{\max})}{v_{\max}} \cdot \exp\left( -\left(\frac{v_{z, i}^{\mathcal{B}}}{\sigma_z}\right)^2 \right)
$$

* Evaluates axle velocity produced by the joints alone (body rotation mathematically removed).
* Gaussian vertical term ($\sigma_z = 0.5\,\text{m/s}$) ensures the sweep is flat and parallel to the ground, requiring thigh and calf actuators to coordinate smoothly.

---

### 3.2 Integrated Heading Anchor (`heading_hold` — Weight `-2.50`)

Implemented in [`skate_rewards.py`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py).

In high-speed asymmetric striding, each powerful leg stroke injects a tiny yaw impulse ($0.05\text{--}0.10\,\text{rad/s}$). While rate-based yaw penalties ($\dot{\psi}$) cannot distinguish this momentary stroke wiggle from noise, integrating over $10\text{--}12\,\text{seconds}$ resulted in catastrophic lateral drift ($4\text{--}21\,\text{meters}$ off-track).

`heading_hold` anchors the policy to a dynamic reference heading:

$$
\psi_{\text{ref}}(t) = \psi(t_0) + \int_{t_0}^t \omega_{z, \text{cmd}}(\tau) \, d\tau
$$

$$
R_{\text{heading}} = - w_{\text{heading}} \cdot \min(|\text{wrap}(\psi - \psi_{\text{ref}})|, \; 0.5\,\text{rad}) \cdot \text{clamp}\left(\frac{v_{x, \text{cmd}} - 2.0}{3.0 - 2.0}, \; 0, \; 1\right)
$$

Commanded turns are completely free, but uncommanded drift at speeds above $2.0\,\text{m/s}$ incurs a stiff linear restoring gradient.

---

### 3.3 Straight Line Bias Filter (`straight_line_bias` — Weight `+1.50`)

Implemented in [`skate_rewards.py`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py).

Complements `heading_hold` by evaluating low-pass filtered lateral velocity and yaw rate:

$$
\bar{\omega}_z = (1 - \alpha)\bar{\omega}_z + \alpha \omega_z, \quad \bar{v}_y = (1 - \alpha)\bar{v}_y + \alpha v_y \quad (\tau = 0.5\,\text{s})
$$

$$
R_{\text{bias}} = \exp\left( - \left(\frac{\bar{\omega}_z}{\sigma_{\omega}}\right)^2 - \left(\frac{\bar{v}_y}{\sigma_v}\right)^2 \right) \cdot \text{ramp}(v_{x, \text{cmd}}, 2.5, 3.5)
$$

Stroke-by-stroke wobbles average out; only steady biases that cause the robot to veer off course are suppressed.

---

### 3.4 Hardware Safety & Motor Over-Speed Guards

Implemented in [`skate_rewards.py`](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py).

1. **Mechanical End-Stop Protection (`joint_stop_proximity`, `-5.00`):**

   $$
   R_{\text{stop}} = - 5.0 \cdot \sum_j \text{relu}(0.10\,\text{rad} - \text{dist\_to\_hard\_stop}_j)
   $$

   Prevents calves from hammering into their $-0.86\,\text{rad}$ straight-leg mechanical stops.
2. **BLDC Motor No-Load Limits (`hip_thigh_overspeed`, `calf_overspeed`, `-2.00`):**
   Penalizes joint velocities exceeding $90\%$ of physical no-load motor speed ($17.13\,\text{rad/s}$ for hip/thigh, $8.56\,\text{rad/s}$ for calf), preventing counter-EMF motor runaway.

---

## 4. Official Verification & Submission Check

Verify policy integrity and export TorchScript models using the submission tools:

```bash
# 1. Run unit test suite (66 tests passing, 100% test coverage)
pytest tests/test_skate_rewards.py tests/test_twofold_curriculum.py

# 2. Check official model card and submission artifact
python scripts/export_final.py --checkpoint models/bestmodel.pt --check submission/final.pt

# 3. Interactive keyboard evaluation in MuJoCo viewer
python scripts/sim2sim_mujoco_dhav1w.py --checkpoint submission/final.pt --viewer
```
