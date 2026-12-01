# Implementation #02: Official Starter Repo, URDF Fixes & Upstream Leaderboard Syncs

- **Chronological Order:** `#02`
- **Date Range:** `2026-11-01` to `2026-11-10`
- **Folders Covered:**
  - [`teammate_snapshot/`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot) (git `HEAD` at upstream [`b206469`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/.git), plus uncommitted/untracked E1–E3 teammate experiments and `audit/` reports dated Nov 5–6, 2026)
  - [`xterra_main_clean/`](file:///home/shiv/Desktop/code/xterra/xterra_main_clean) (`main` branch at [`ee7d65f`](file:///home/shiv/Desktop/code/xterra/xterra_main_clean/.git), containing all upstream commits through [`0184237`](file:///home/shiv/Desktop/code/xterra/xterra_main_clean/README.md) merged via `215f6f2` and `ee7d65f`, alongside team-8914 branches)
- **Key Upstream & Sync Commits:**
  - `9cd85f1` (`2026-11-01 00:04 +0530`, Mehul Anand): Initial commit (`LICENSE`).
  - `b9a62dc` (`2026-11-01 00:11 +0530`, Mehul0x): Official starter repository (`94` files, `16,797` insertions).
  - `11f52d9`..`136dd1e` (`2026-11-01 00:23–00:32 +0530`): Five `README.md` edits tightening guidance and dropping the derived torque table.
  - `8d386e6` (`2026-11-02 18:41 +0530`): `Updated robot model` — synced URDF masses/inertials to MJCF and updated wheel inertia.
  - `b206469` (`2026-11-02 19:00 +0530`): `Fix the wheel visual offset in the URDF` (`teammate_snapshot` `HEAD`).
  - `b4336ec` (`2026-11-04 22:33 +0530`): `Require TorchScript for final.pt, add the exporter` (`scripts/export_final.py`, `final_weights.pt`).
  - `346c1db` (`2026-11-05 00:59 +0530`): `README: add the leaderboard` (2026-11-04 19:06 UTC evaluation).
  - `1ca76fd` (`2026-11-10 10:58 +0530`, merged `215f6f2`): `README: update the leaderboard (2026-11-10 run)` (2026-11-10 05:14 UTC evaluation).
  - `0184237` (`2026-11-10 11:49 +0530`, merged `ee7d65f`): `README: leaderboard counts falls and self-collisions in every scenario`.

---

## 1. Goal & Motivation

Implementation `#02` captures the authoritative xTerra Robotics starter stack for the **DHAV-Hy** wheeled-legged quadruped (`Inter IIT Tech Meet 15.0`), the immediate robot-model/URDF corrections pushed on Nov 2, the transition to a self-contained **TorchScript** submission contract on Nov 4, the Nov 5–10 upstream leaderboard syncs, and the teammate diagnostic/baseline-vs-ATRos campaign preserved in `teammate_snapshot/`.

Specifically, this stage aimed to solve four concrete problems:
1. **Replace pre-release assumptions with an executable `mjlab` + `rsl_rl` loop:** Prior to Nov 1, team planning ([`dhav_hy_research_compendium.md`](file:///home/shiv/Desktop/code/xterra/takeaways/dhav_hy_research_compendium.md)) assumed Isaac Lab / `robot_lab`, ONNX export, ~5 m/s pure-wheel rolling, and unknown actuator droop. The starter repo standardized the stack on **MuJoCo-Warp (`mjlab` 1.5.3)** + **`rsl_rl` 5.4.0**, documented the exact BLDC torque-speed droop (`3.44 m/s` pure-rolling ceiling), and removed an earlier legacy HIM estimator in favor of a plain MLP actor over a fixed `360-d` term-major history.
2. **Eliminate silent deployment/replay mismatches:** Both [`README.md`](file:///home/shiv/Desktop/code/xterra/xterra_main_clean/README.md) and [`mjlab_writer.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/deploy/mjlab_writer.py) enforce `deploy.yaml` (schema v2) and startup joint/action assertions so that joint order, PD gains, action scales, velocity clips, and observation layout match identically between training and evaluation. Commit `b4336ec` further required TorchScript `submission/final.pt` via [`export_final.py`](file:///home/shiv/Desktop/code/xterra/xterra_main_clean/scripts/export_final.py) so custom actor architectures load without importing team repository code.
3. **Fix CAD/physics model inconsistencies:** Commits `8d386e6` and `b206469` synchronized [`dhav1w_rl.urdf`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/assets/dhav1w/urdf/dhav1w_rl.urdf) inertials to [`dhav1w.xml`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml) and fixed a `50.76426 mm` lateral wheel STL visual offset in the URDF.
4. **Diagnose curriculum lock and evaluate blind state-estimation (in `teammate_snapshot/`):** Team audits ([`AUDIT.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/AUDIT.md), [`E3_WHEEL_LEG_PHYSICS_ANALYSIS.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/E3_WHEEL_LEG_PHYSICS_ANALYSIS.md)) uncovered why the starter `speed_from_terrain_level` curriculum stalled at `0.5 m/s`, tested an ATRos-inspired `PRPNActor` + `ATRosPPO` against the stock MLP under a decoupled tracking-gated curriculum (`E2`), and diagnosed high-speed wheel saturation and yaw drift (`E3`).

---

## 2. Architecture, Observation/Action Space & Training Setup

### 2.1 Task Hierarchy & Submission Contract

The registered starter task is `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` ([`__init__.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py)), built as [`dhav1w_phase1_highspeed_env_cfg`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L152-L249) $\leftarrow$ [`dhav1w_phase1_env_cfg`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L349-L542) $\leftarrow$ [`dhav1w_flat_env_cfg`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L374-L405) $\leftarrow$ [`dhav1w_rough_env_cfg`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L103-L371).

Between `b206469` and `0184237`, the only upstream repository code changes outside `README.md` were in [`export_final.py`](file:///home/shiv/Desktop/code/xterra/xterra_main_clean/scripts/export_final.py) (`b4336ec`), which scripts the actor (`torch.jit.script`), asserts max eager-vs-TorchScript difference $\le 10^{-6}$, writes `submission/final.pt` + `submission/final_weights.pt`, copies `deploy.yaml`/`agent.yaml`, and updates `twist_command.lin_vel_x` via `--lin-vel-x-max`.

### 2.2 Observation & Action Spaces

- **Actor Observation (`360-d` = `6` frames $\times$ `60-d`, `term_major_oldest_first`):**
  Each term stores its 6 frames contiguously from oldest ($t-5$) to newest ($t$), backfilled with the first live frame on reset (`history_backfill_first_frame: true`), with uniform corruption enabled (`enable_corruption=True`) and per-term clipping to `[-100.0, 100.0]` ([`env_cfgs.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L203-L241), [`phase1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L416-L451), [`deploy.yaml`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/submission/deploy.yaml#L246-L316)):

| Order | Term (`deploy.yaml` name) | Dims / Frame | Slice in `360-d` | Scale | Training Uniform Noise | Notes |
|---:|---|---:|---|---|---|---:|
| 1 | `command` (`velocity_commands`) | 3 | `0:18` | 1.0 | None | `[vx, vy, wz]` from `twist` |
| 2 | `base_ang_vel` | 3 | `18:36` | 0.25 | `[-0.2, 0.2]` | `robot/imu_ang_vel` |
| 3 | `projected_gravity` | 3 | `36:54` | 1.0 | `[-0.05, 0.05]` | Base frame gravity |
| 4 | `joint_pos` (`joint_pos_rel`) | 16 | `54:150` | 1.0 | `[-0.01, 0.01]` | [`joint_pos_rel_without_wheel`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/mdp/observations.py#L74-L120), `biased=True`, wheel cols zeroed before noise |
| 5 | `joint_vel` (`joint_vel_rel`) | 16 | `150:246` | 0.05 | `[-0.5, 0.5]` | Reduced from $\pm 1.5$ to stop zero-cmd wheel oscillation |
| 6 | `actions` (`last_action`) | 16 | `246:342` | 1.0 | None | Previous clipped raw policy action |
| 7 | `pose_commands` | 3 | `342:360` | 1.0 | None | `[height_dev, pitch, roll]` appended last |

- **Critic Observation (`414-d`, privileged, `enable_corruption=False`):**
  Constructed in [`phase1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L421-L466) and preserved even on flat environments to prevent critic shape mismatch during warm starts:
  - `[0:60]`: noise-free newest actor frame (`joint_pos` unbiased)
  - `[60:63]`: `base_lin_vel` (`robot/imu_lin_vel`) scaled by `2.0`
  - `[63:250]`: `height_scan` (`187` rays from `terrain_scan` attached to `base`)
  - `[250:270]`: `foot_air_time` (`4`) + `foot_contact` (`4`) + `foot_contact_forces` (`12`) on `wheels_ground_contact`
  - `[270:414]`: [`foot_terrain_height_history`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/mdp/observations.py#L123-L214) (`4` frames $\times$ `4` wheels $\times$ `3×3` patch = `144` dims, `stride=2`, `ElevatedPatternCfg(origin_height=2.0)` + `IjGridPatternCfg` at `0.10 m` spacing, `include_geom_groups=(0,)`).

- **Action Space (`16-d`, interleaved per-leg SDK order):**
  `[FL_hip, FL_thigh, FL_calf, FL_wheel, FR_*, RL_*, RR_*]`, asserted at startup by `_assert_dhav1w_deploy_contract` ([`rl_cfg.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py#L36-L58)):
  - Leg joints (`Pos_FL..Pos_RR`, `use_default_offset=True`): position targets with scales `0.125` (hip), `0.25` (thigh, calf); `kp = 40.0`, `kd = 1.0`.
  - Wheels (`Vel_FL..Vel_RR`, `use_default_offset=True`): velocity targets with `stiffness = 0.0`, `damping = 0.5`, scale `5.0`, and per-joint target clip `[-45.0, 45.0]` rad/s. Raw policy actions are clipped at `clip_actions = 100.0` before `env.step`.

### 2.3 Network, PPO Hyperparameters & Warm-Start Pipeline

- **Starter Stock Architecture (`rl_cfg.py` / `runner.py`):**
  - Actor & Critic: `MLPModel` `(512, 256, 128)` with `elu` activation, `obs_normalization=False`.
  - Action distribution: `GaussianDistribution(init_std=1.0, std_type="scalar", std_range=(1e-6, 4.0))`. The `4.0` std cap was explicitly added to block the wheel free-entropy channel above the `[-45, 45]` velocity saturation threshold.
  - PPO (`_PPO_CFG` + `dhav1w_phase1_ppo_runner_cfg`): `num_steps_per_env=24` (`100` in base `dhav1w_ppo_runner_cfg`), `num_learning_epochs=5`, `num_mini_batches=8`, `learning_rate=1.0e-3`, `schedule="adaptive"`, `desired_kl=0.01`, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.01`, `clip_param=0.2`, `value_loss_coef=1.0`, `use_clipped_value_loss=True`, `max_grad_norm=1.0`.
  - Default launcher ([`train_hs_dhav1w.sh`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/scripts/train_hs_dhav1w.sh)): `NUM_ENVS=1536`, `MAX_ITER=20000` (`4096` default in `train.py`).
  - **Warm-start & Resume ([`XTerraOnPolicyRunner`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/rl/runner.py#L57-L239)):** `--warm_start` loads `actor` and `critic` weights strictly (`optimizer=False, iteration=False, rnd=False`) and resets both `current_learning_iteration` and `common_step_counter` to `0`, whereas `--resume` restores optimizer, iteration, and `_xt_speed*` curriculum attributes.

- **Teammate ATRos Adaptation in `teammate_snapshot/` ([`prpn.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/rl/networks/prpn.py), [`atros_ppo.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/rl/algorithms/atros_ppo.py), [`atros_rl_cfg.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/atros_rl_cfg.py)):**
  - `PRPNActor` subclasses `MLPModel`: `PRPNEncoder` (`360 -> 256 -> 128` ELU, `125,312` params) splits into `vel_head` (`128 -> 3`, `387` params) and `latent_head` (`128 -> 16`, `2,064` params), concatenated with newest frame `o_t` (`60-d` sliced via `NEWEST_FRAME_IDX`) into a `79-d` vector feeding the `79 -> 512 -> 256 -> 128 -> 16` actor MLP (`207,248` params; `335,027` total including `16` std params).
  - `v_hat` is detached before entering the actor MLP; `z` is **not** detached so PPO gradients flow back into `PRPNEncoder`.
  - `ATRosPPO` adds supervised velocity MSE loss `alpha_vel * mean((v_hat - v_gt)^2)` with `alpha_vel = 2.0` against `v_gt = critic_obs[:, 60:63] / 2.0`, using `num_mini_batches = 4` (vs `8` in stock starter; matched at `8` in Baseline E2 vs `4` in ATRos E2 in `teammate_snapshot/`).

### 2.4 Physics, BLDC Motor Model & Nov 2 URDF/MJCF Fixes

- **Actuators & Hardware Limits ([`dhav1w_constants.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py)):**
  - `DcMotorActuatorCfg` enforces linear torque-speed droop from `saturation_effort` at rest to `0` at `velocity_limit`:
    - Hip / Thigh: stall `40.0 N·m`, no-load `19.0315 rad/s`, `armature = 0.013841`.
    - Knee (Calf, `2:1` reduction): stall `80.0 N·m`, no-load `9.51575 rad/s`, `armature = 0.013841`.
    - Wheel (`r = 0.086 m`): stall `14.0 N·m`, no-load `45.0 rad/s`, `armature = 0.01`, `WHEEL_MAX_SPEED = 40.0 rad/s`, `WHEEL_JOINT_FRICTIONLOSS = 0.2 N·m`, derived `WHEEL_JOINT_DAMPING = (14*(1 - 40/45) - 0.2)/40 = 0.03388889 N·m·s/rad`. Thus net steady rolling torque drops to zero at `40.0 rad/s × 0.086 m = 3.44 m/s`.
    - Leg actuators in training (`delayed=True`) apply `delay_min_lag=1`, `delay_max_lag=4`, `delay_update_period=0` (`20–80 ms` latency per [`AUDIT.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/AUDIT.md#L409)).
  - `INIT_STATE`: `pos=(0, 0, 0.45)`, `hip=0.0`, `thigh=0.65 (F) / 0.87 (R)`, `calf=-1.44 (F) / -1.37528 (R)` $\rightarrow$ `0.44049 m` standing height.
- **Nov 2 Model & URDF Fixes (`8d386e6`, `b206469`):**
  - `8d386e6` updated wheel inertia in `dhav1w.xml` (`[0.00120080, 0.00220646, 0.00120080]` $\rightarrow$ `[0.0007, 0.0012, 0.0007]`) and synchronized `dhav1w_rl.urdf` link masses/inertials to the MJCF (base `7.87906075 -> 8.07906075 kg`, hip `0.81144848 -> 0.954 kg`, thigh `1.38185132 -> 1.456 kg`, calf `0.65370687 -> 0.73669 kg`, wheel `0.36977 -> 0.562 kg`; total compiled mass `22.9138 kg`).
  - `b206469` fixed the wheel visual mesh offset in `dhav1w_rl.urdf` by setting `<origin xyz="0 0.05076426 0" rpy="0 0 0"/>` on all four wheel `<visual>` tags (`FL/FR/RL/RR_wheel`), matching the MJCF's `refpos="0 -0.05076426 0"` compensation for the wheel STL being authored `50.76 mm` off-origin along `y` (collision cylinders were already centered at `0 0 0`).

---

## 3. Reward, Curriculum & Sim-to-Real Design

### 3.1 Starter Reward Set (`_phase1_rewards`, 26 Terms)

Defined in [`phase1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L154-L346) with `phase1_highspeed_env_cfg.py` overrides (`track_lin_vel_x.std_max: 0.25 -> 0.4`, `track_avg_lin_vel_xy.std_max: 0.3 -> 0.27`, `directional_progress.max_progress_rate: 2.0 -> 3.0`):

- **Velocity tracking (6 terms):**
  - `track_lin_vel_x` (`+1.0`), `track_lin_vel_y` (`+1.0`), `track_avg_lin_vel_xy` (`+0.5`, 1.0 s EMA), `track_ang_vel_z` (`+1.0`) using per-command exponential kernels $\exp(-e^2 / \sigma^2)$ where $\sigma = \operatorname{clip}(0.4\,|\text{cmd}|, \sigma_{\min}, \sigma_{\max})$ ([`rewards.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L232-L450)) so gradients do not vanish as command range widens.
  - `track_lin_vel_x_lin` (`+0.3`, `scale=5.0`) and `track_lin_vel_y_lin` (`+0.3`, `scale=2.5`) providing non-saturating linear velocity gradients.
- **Progress & direction (2 terms):**
  - `directional_progress` (`+1.0`, `max_progress_rate=3.0`): high-water-mark cumulative displacement along the commanded-yaw-integrated world direction ([`go2_parity_rewards.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L920-L1020)), preventing back-and-forth oscillation or turn-around farming.
  - `off_direction` (`-0.5`, `lateral_scale=0.5`, `dead_zone=0.1`, `max_rate=1.5`).
- **Base stability & pose (4 terms):** `lin_vel_z` (`-2.0`), `ang_vel_xy` (`-0.05`), `flat_orientation` (`-2.5`, `orientation_command_terrain_relative`, `max_slope_deg=40.0`), `base_height` (`-5.0`, target `0.44049 + cmd_h`).
- **Wheel-scoped actuation & smoothness (5 terms):** `joint_torques` (`-2e-5`, legs only — wheels excluded), `action_rate` (`-0.08`, legs), `smoothness` (`-0.04`, legs), `wheel_action_rate` (`-0.01`, wheels), `wheel_action_smoothness` (`-0.005`, wheels).
- **Wheel contact & impact control (4 terms):** `wheel_air_dwell` (`-1.0`, `grace=0.01 s`, `ramp=0.04 s`, relaxed up to `50%` on lateral/yaw agility), `wheel_contact_cycles` (`-0.005`, `wheel_touchdown_rate`), `soft_landing` (`-2e-3`), `ground_reaction_force_moving` (`-2e-5`, quadratic excess above `reference_force=100.0 N`, capped `max_excess=150.0 N`).
- **Posture & zero-command holding (4 terms):** `joint_deviation_hip` (`-0.10`), `joint_pos_penalty` (`-0.50`, legs only, `stand_still_scale=3.0`), `stand_still` (`-0.5`, legs only), `no_command_motion` (`-5e-3`, includes wheel velocities under `cmd < 0.1`).

### 3.2 Terminations, Terrain & Curricula

- **Terminations:** `time_out` (`14.0 s`), `base_contact` (`trunk_ground_touch > 1.0 N`), `bad_root_state` (`max_ang_vel=20.0`, `max_lin_vel=12.0` in highspeed; also checks `max_joint_vel=300.0` and non-finite `qvel`/joints in [`terminations.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/mdp/terminations.py#L18-L72)), and `out_of_terrain_bounds`. `fell_over` and `illegal_contact` are explicitly popped.
- **High-speed terrain (`_HIGHSPEED_TERRAIN_CFG`):** `20 × 5` grid of `24.0 × 24.0 m` tiles (`480 × 120 m`, `50.0 m` border, `horizontal_scale=0.2`): `flat` (`0.20`), `random_rough` (`0.005–0.10 m`, `0.30`), `hf_pyramid_slope` (`0–25°`, `0.15`), `hf_pyramid_slope_inv` (`0–25°`, `0.15`), and `drop2m` (`HfDropPlatformTerrainCfg`, `0.2–2.0 m`, `0.20`).
- **Starter Curriculum (`speed_from_terrain_level`):** Coupled `twist.ranges.lin_vel_x = (-cap, cap)` linearly to `mean(terrain_levels) / 19` over `[0.5, 1.0] m/s`, while `terrain_levels_vel` promoted per-env only when `distance > 12.0 m` (`size[0] / 2`).
- **Teammate E2 Modifications (`e2_env_cfg.py`, `curriculums.py`):** Isolated 1-column flat corridor (`480 m`), `nan_policy="sanitize"` on both actor and critic, raised `directional_progress` cap to `5.5 m/s`, `track_lin_vel_x` `std_max=2.0`, `track_lin_vel_x_lin` `scale=6.0`, `atcap_band_frac=0.15`, and replaced the coupled curriculum with `tracking_gated_speed_levels` over ladder `(0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0) m/s` (EMA $\alpha=0.1$, promote on `rel_err <= 0.25` and `surv >= 0.90` for 2 cycles of 16 high-speed samples; demote on `rel_err >= 0.40` or `surv <= 0.70` for 4 cycles; 100-step cooldown).

### 3.3 Domain Randomization

Applied in full from step 0 ([`domain_randomization.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py), [`env_cfgs.py`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py)):
- **Payload & COM (`pseudo_inertia_with_zero_frac`):** `alpha in (-0.0735, 0.4309)` (`-1.1` to `+10.8 kg` on trunk, total mass `21.6–33.5 kg`), COM shift `±0.025 m` x/y and `-0.03/+0.10 m` z, redrawn every `4.0–6.0 s` on a global timer (`fixed_zero=True` pins `20%` of envs at nominal).
- **Friction:** `foot_friction` `U(0.04, 1.5)` on `*_wheel_collision` at startup.
- **Pushes:** `push_robot` every `1.0–3.0 s` (`±0.6 m/s` xy, `±0.4 m/s` z, `±0.52 rad/s` roll/pitch, `±1.0 rad/s` yaw).
- **Latency & Encoder Bias:** Leg PD delay `1–4` steps; `joint_pos_rel_without_wheel(..., biased=True)` on actor only.

---

## 4. Relation to Research Papers

| Literature Source | Ideas Adopted | Ideas Modified or Rejected |
|---|---|---|
| **Rudin et al. 2021** ([`2109.11978_rudin_massively_parallel_rl.md`](file:///home/shiv/Desktop/code/xterra/takeaways/2109.11978_rudin_massively_parallel_rl.md)) | `rsl_rl` GPU-parallel PPO, `num_steps_per_env = 24` (`0.48 s`, right at Rudin's ~25-step minimum), timeout bootstrapping, large minibatches, and `terrain_levels_vel` tile-crossing promotion. | Starter used `1–3 s` velocity pushes (far harsher than Rudin's `10 s`). In `teammate_snapshot/`, Rudin's distance-based `terrain_levels_vel` (`> 12 m`) was diagnosed as the structural root cause of the `0.5 m/s` speed-cap lock and replaced in E2 by `tracking_gated_speed_levels`. |
| **Long et al. 2024 — HIM** ([`2312.11460_him_hybrid_internal_model.md`](file:///home/shiv/Desktop/code/xterra/takeaways/2312.11460_him_hybrid_internal_model.md)) | The 414-d critic layout (`[60:63]` true `base_lin_vel`, `[270:414]` `foot_terrain_history`), 6-frame history (`360-d`), and `logs/him_rsl_rl/` structure were inherited directly from xTerra's HIM pipeline. | **Rejected in shipped starter (`b9a62dc`):** xTerra deleted the HIM estimator and SwAV contrastive/terrain heads (`sim2sim_mujoco_dhav1w.py:38`, `train.py:22-24`), switching from `step_major_newest_first` to `term_major_oldest_first` with a plain MLP. **Partially re-adopted in `teammate_snapshot/`:** velocity regression + 16-d latent (without SwAV contrastive loss), detaching $\hat{v}$ before the actor. |
| **Sun et al. 2025 — ATRos** ([`2510.09980_atros_wheeled_legged_energy.md`](file:///home/shiv/Desktop/code/xterra/takeaways/2510.09980_atros_wheeled_legged_energy.md)) | Adopted directly in `teammate_snapshot/` (`prpn.py`, `atros_ppo.py`): `PRPNActor` (`360 -> 256 -> 128 -> (v_hat[3], z[16])`, concatenated with `o_t` into `79-d` actor) and `ATRosPPO` (`alpha_vel = 2.0`). | Adapted from 57-d to 60-d frames (`pose_commands` included), kept `num_steps_per_env = 24` (vs paper's `100`), sliced newest frame from term-major buffers (`NEWEST_FRAME_IDX`), and kept starter's 26 rewards rather than ATRos's unspecified energy terms. |
| **Bjelonic et al. 2021** ([`2010.06322_whole_body_mpc_gait_generation.md`](file:///home/shiv/Desktop/code/xterra/takeaways/2010.06322_whole_body_mpc_gait_generation.md), cited in `docs/wheel_legged_rl_research.md`) | Canonical leg-position + wheel-velocity hybrid action split; pure driving energy efficiency benchmark (~`0.1` CoT at `2 m/s`, matched by ATRos E2's `0.09–0.13` CoT at `0.5–1.0 m/s`). | Whole-body MPC and explicit kinematic leg-utility gait scheduler rejected in favor of model-free PPO. |
| **Bibliography in `docs/wheel_legged_rl_research.md` & `dhav_hy_research_compendium.md`** | Chamorro et al. 2024 (`arXiv:2402.06143`: no-command/stall penalties), Liu et al. 2025 (`FLORES`, `arXiv:2507.22345`: history + hip-anchor posture + MuJoCo sim2sim check), Wang et al. 2025 (`arXiv:2506.05516`: scoping `action_rate` and `joint_torques` away from wheels), Lee 2024 (`arXiv:2405.01792`: `directional_progress`). | Compendium assumptions (`~5 m/s` wheel speed, Isaac Lab/ONNX, missing BLDC model, `0–12 kg` unpinned DR) were superseded by the starter repo's `3.44 m/s` BLDC curve, `mjlab`/TorchScript pipeline, and `fixed_zero=True` payload DR. |

---

## 5. Experiments, Results & Failure Modes

### 5.1 Official Starter Example Policy (`teammate_snapshot/submission/MODEL_CARD.md`)

- **Setup:** `1024` envs on `1× RTX 3060 Laptop (6 GB)`, `40` iters from scratch $\rightarrow$ warm-started $\rightarrow$ `200` $\rightarrow$ resumed to `1000` (~`1040` total iters, ~`35 min`).
- **Results (flat terrain, 8 s/cmd, 2.5 s transient discarded):**
  - Forward tracking: `vx = -1.00 -> -0.912`, `-0.50 -> -0.525`, `0.00 -> -0.013`, `+0.50 -> +0.498`, `+1.00 -> +0.976 m/s`; aggregate `vx_err_rms = 0.031 m/s`, `track_lin_exp = 0.854`, `CoT = 0.259`, `alive_frac = 1.00`, 0 falls.
- **Failure Modes:**
  - **Zero lateral/yaw tracking:** `vy ±0.50 m/s` yielded `0.000 / 0.001 m/s`; `ωz ±0.50 rad/s` yielded `yaw err RMS 0.490–0.493 rad/s`.
  - **Ceiling capped at `1.0 m/s`** (curriculum ceiling) and standing height settled `0.011 m` low (`0.430 m` vs `0.44049 m`).

### 5.2 Upstream Leaderboard Syncs (Nov 5 – Nov 10, `xterra_main_clean/README.md`)

| Sync Commit | Eval Timestamp | Scope / Rule | `xTerra baseline` | Team `8914` | Top Entrant(s) & Key Failure Shifts |
|---|---|---|---:|---:|---|
| `346c1db` (Nov 5) | `2026-11-04 19:06 UTC` | 22 teams, 18 evaluated; ranked if `Fell=no` | `5.54 m/s` | `0.51 m/s` (no/no) | `7882` led entrants at `5.15 m/s`; `8914` and 6 other teams clustered at `0.51–0.54 m/s` (starter `0.5 m/s` curriculum lock). |
| `1ca76fd` (Nov 10 10:58) | `2026-11-10 05:14 UTC` | 22 teams, 19 evaluated; ranked if `Fell=no` | `5.54 m/s` | `2.59 m/s` (no/no) | 8 teams surpassed `5.54 m/s` (`IIT_8511` `6.87`, `1960` `6.21`, `2152` `6.03`, `7669` `5.96`, `6522` `5.88`, `7882` `5.72`, `6621` `5.63`, `5624` `5.61`). |
| `0184237` (Nov 10 11:49) | Updated `2026-11-10` | **Strict multi-scenario rule:** ranked only if `Fell=no` AND `Self-collision=no` in **every** scenario | `5.54 m/s` | `2.59 m/s` (**Not ranked:** `Fell=yes`, `Self-collision=no`) | **Only 5 entrants stayed Ranked:** `1960` (`6.21 m/s`) alone above baseline, plus `4389` (`0.54`), `9786` (`0.52`), `IIT_2477` (`0.51`), `3962` (`0.47`). `IIT_8511` (`6.87`, self-collision) and 13 others moved to **Not ranked**. |

### 5.3 Teammate E1–E3 Audits & Experiments (`teammate_snapshot/audit/`)

1. **E1 Curriculum Lock ([`AUDIT.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/AUDIT.md), [`FOLLOWUP_AUDIT.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/FOLLOWUP_AUDIT.md)):**
   - Over `2,500` iterations (`1,024` envs), `Curriculum/terrain_levels/mean` and `max` stayed `0.0000` and `speed_cap_x` stayed `0.5000 m/s` (`val vel_loss -> 0.00477`, `RMSE = 0.069 m/s` train / `0.0366 m/s` flat eval). With `0.5 m/s × 14 s = 7.0 m` (physical upper bound `~8.64 m` even with `+0.5 m` spawn jitter and `6` forward pushes), `distance > 12.0 m` was unattainable.
2. **E2 Paired Pilot & +500 Resumed Evaluation ([`E2_PILOT_COMPARISON_REPORT.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/E2_PILOT_COMPARISON_REPORT.md), [`POST_500_ITERATION_CONVERGENCE_REPORT.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/POST_500_ITERATION_CONVERGENCE_REPORT.md), [`eval_corrected_atros_2098.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/eval_corrected_atros_2098.md), [`eval_corrected_baseline_1798.md`](file:///home/shiv/Desktop/code/xterra/teammate_snapshot/audit/eval_corrected_baseline_1798.md)):**
   - **NaN incident:** Under `nan_policy="disabled"`, solver spikes caused NaN crashes in critic obs at iter `398` (Baseline) and `664` (ATRos); resolved via `nan_policy="sanitize"`.
   - **Pilot divergence (500–665 iters, Seed 42):** ATRos promoted to Level 3 (`3.0 m/s`) by iter `646–647` (`relerr_ema_x = 0.2431`, `surv_ema = 0.9504`), while Baseline was held at Level 0 (`relerr_ema_x = 0.2652`).
   - **Converged evaluation (`model_1798.pt` Baseline vs `model_2098.pt` ATRos, 128 envs, 3.0 m half-width corridor):**
     - **Efficiency:** At `0.5` and `1.0 m/s`, ATRos achieved `CoT = 0.09` and `0.13` (`10.8 W` and `30.8 W`) vs Baseline `0.31` and `0.38` (`37.7 W` and `92.5 W`).
     - **Top speed & saturation (`5.0 m/s` cmd):** ATRos reached `3.374 m/s` mean (`3.404 m/s` 5s sustained, `0.00%` actuator saturation, `85.2%` corridor completion), whereas Baseline reached `3.185 m/s` (`3.269 m/s` 5s sustained, `85.06%` calf torque saturation in survivor-conditioned eval / `91.10%` in all-env eval, `22.7%` corridor completion).
     - **Failure Mode — Steering Authority Loss & Rollover (`E3_STEERING_DIAGNOSIS.md`, `E3_CRITICAL_EVALUATION_REVIEW.md`):** At `3.0`, `3.5`, and `4.0 m/s` commands, ATRos had `0.0%` corridor completion (breaching `|y| > 3.0 m` in `3.67–3.97 s`, `-38.3°` to `-45.2°` heading, `12.89–16.47 m` drift). Root cause: launch wheel asymmetry (`19.5` vs `10.9 rad/s` at `t=0.1 s`) + passive legs permitting `-6.7°` to `-7.3°` roll (`67.0 N` right vs `45.4 N` left load) combined with wheel saturation at `40.0 rad/s` (`1.56 N·m` motor torque = `1.56 N·m` passive losses $\rightarrow$ `0.00 N·m` differential steering headroom). In 100 m sprints (`5.0 m/s` cmd), ATRos fell in `66/128` envs (`51.6%`) vs Baseline `14/128` (`10.9%`).
3. **Physics & Modeling Audits (`E3_WHEEL_LEG_PHYSICS_ANALYSIS.md`, `AUDIT.md`):**
   - **Back-EMF drag & scripted gait falsification:** Grounded leg-pushing above `3.44 m/s` fails because wheel back-EMF drag at `5.0 m/s` (`291.2 N`) exceeds maximum flat traction ($\mu mg = 134.9 N$). Scripted CPU MuJoCo tests retracted an earlier erroneous `4.50 m/s` claim: open-loop rolling hit `3.076 m/s`, grounded trotting stalled at `-0.160` to `+0.044 m/s`, and dynamic bounding peaked at `1.719 m/s` (`0.629 m/s` steady).
   - **Sim-to-real & audit discrepancies:** `dhav1w_constants.py` overrides `dhav1w.xml` `condim="6"` (`friction="0.8 0.02 0.01"`) down to `condim=3, friction=(0.6,)` (eliminating rolling/torsional friction); active $k_d$ and XML passive damping sum in sim (`1.1` leg, `0.53389` wheel); training `sim_dt = 0.005 s` vs `eval_policy_dhav1w.py` `0.0005 s` (`10×` gap); IMU site offset `(0.07623, 0.00875, 0.00705) m` injects $\boldsymbol{\omega} \times \mathbf{r}$ bias (`+0.076 m/s` on $v_y$ at $\omega_z = 1.0 rad/s$) into `critic[:, 60:63]`.

---

## 6. Key Takeaways & Transition to Next Stage

- **Carried Forward:**
  1. The `360-d` term-major observation contract, `16-d` interleaved action order, `414-d` critic layout, `deploy.yaml` schema v2, and TorchScript `final.pt` + `final_weights.pt` export contract (`export_final.py`).
  2. Authoritative `dhav1w_constants.py` BLDC torque-speed droop (`3.44 m/s` pure-rolling limit) and Nov 2 URDF/MJCF inertial + `0.05076426 m` visual-offset fixes.
  3. `XTerraOnPolicyRunner` `--warm_start` vs `--resume` state handling, `nan_policy="sanitize"`, and decoupled tracking-gated speed curriculum (`tracking_gated_speed_levels` replacing `speed_from_terrain_level`).
  4. The Nov 10 leaderboard constraint: **zero falls and zero self-collisions across every evaluation scenario** is mandatory to rank, regardless of peak $v_x$.
- **Rejected or Superseded:**
  1. `speed_from_terrain_level` coupled to 24 m tile distance (structurally locks `speed_cap_x` at `0.5 m/s`).
  2. Treating DHAV-Hy above `3.44 m/s` as a pure-rolling or grounded-leg-pushing problem: passive rolling saturates steering authority at `40 rad/s`, while exceeding `3.44 m/s` requires dynamic leg propulsion with wheel unloading (skating / bounding / flight phases) rather than wheels pinning at `40 rad/s` on the ground.
  3. Evaluating on `100 m` or fixed-speed flat runs alone without multi-scenario fall/self-collision gating and heading regulation.
