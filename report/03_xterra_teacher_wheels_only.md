# Implementation #03: Phase 0 / B0–B1 Wheels-Only Teacher & TwoFold 6k Analysis

- **Chronological ID:** `#03`
- **Dates:** 2026-11-06 – 2026-11-07 (Phase 0 / B0–B1 / Teacher commits & smoke runs on 2026-11-07 08:32–22:53 IST; `twofold_6k` analysis generated 2026-11-07 17:45; `phase0_videos` generated 2026-11-07 14:36 & 15:11)
- **Branch & Commits (`xterra_teacher`):** `approach/b0_baseline` at `15069db` (parent `approach/hs_speed` at `d7d2084`, `origin/main` at `346c1db`), plus uncommitted working-tree additions for `xTerra-Mjlab-Velocity-Dhav1w-Teacher` (`teacher_env_cfg.py`, `mdp/teacher.py`, `rl/teacher_model.py`, `scripts/test_teacher.py`, `scripts/hpc/train_teacher.sbatch`, and edits to `rl/runner.py` and `config/dhav1w/__init__.py`)
- **Folders Covered:**
  - [`xterra_teacher/`](file:///home/shiv/Desktop/code/xterra/xterra_teacher)
  - [`2026-11-07_14-00-11_twofold_6k/`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k)
  - [`phase0_videos/`](file:///home/shiv/Desktop/code/xterra/phase0_videos)

---

## 1. Goal & Motivation

Implementation `#03` spans three tightly coupled threads from 2026-11-07: (1) stabilizing and hardening the wheeled-legged baseline (`B0`: stages `B1` rolling and `G2` gait) under the full Problem Statement (PS) / doubt-session robustness envelope; (2) verifying in MuJoCo (`Phase 0` stride probe and `phase0_videos`) whether hand-coded leg striding can surpass pure rolling without violating the wheels-only ground-contact constraint; and (3) building a privileged, clock-conditioned `Teacher` (`xTerra-Mjlab-Velocity-Dhav1w-Teacher`) to resolve the coordination bottleneck observed when blind policies attempt speeds above the wheels' `3.44 m/s` physical ceiling—contextualized alongside the 6,000-iteration blind `twofold_6k` run report and plots.

Code comments, log analyzers, and commit messages in [`xterra_teacher`](file:///home/shiv/Desktop/code/xterra/xterra_teacher) document the specific failure modes from earlier runs (`Phase1`, `E2`, `R1`, `R1b`) that motivated this architecture:

1. **Speed ceiling & terrain-coupled curriculum (`Phase1`):** In [`phase1_highspeed_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py#L240-L247), the forward speed cap scaled with `terrain_level_mean` (`0.5 -> 1.0 m/s`), pinning the robot below rolling speed (`40 rad/s * 0.086 m = 3.44 m/s`).
2. **R1/R1b failure modes documented in [`analyze_log.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/scripts/analyze_log.py#L11-L20), [`b0.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/mdp/b0.py#L113-L116), and [`r1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/r1_env_cfg.py#L98-L102):**
   - **Falling pays:** Without an alive bonus, per-step returns went negative (`-3.9` per 1000 steps at caps `<= 1.0 m/s` in `R1b`), causing 4 curriculum collapses back to `<= 1.0 m/s`.
   - **Lift without speed:** High-command airborne fraction rose (`air_hi` `0.10 -> 0.17`), while `vx_hi` stalled around `~2.8 m/s`—blind policies lifted wheels without generating net propulsive leg strokes.
   - **Wheel std runaway (`rl_cfg.py`):** Wheel actions saturate at `|action| > 12` (`scale 5.0` into `±60` / `±45 rad/s` clip), leaving zero reward gradient so PPO's entropy bonus drove wheel `std` from `1.18` to `84.0` while leg `std` sat at `0.68`.
   - **Mirror-augmentation collapse & lateral drift:** `R1`'s `use_data_augmentation=True` reused old log-probs for mirrored copies on an asymmetric `E2` donor and collapsed (`84%` falls within 800 iterations); removing it in `R1b` stopped the collapse (`3.21 m/s`, `0` falls) but left `64 m` sideways drift in a `40 s` dash.
   - **World-edge falls & mass-independent kicks:** `50 m` terrain aprons let fast `20 s` runs (`120 m`) drive off the world edge, and `push_by_setting_velocity` gave `10 kg`-loaded robots `~50%` larger impulses than the PS `250 N * 0.1 s` force spec.
3. **Wheels-only ground-contact rule & doubt-session disturbances:** On 2026-11-07, a hard constraint was enforced—only the four wheels may touch the ground—alongside doubt-session conditions: `mu = 0.2` (marble) friction, `±7 cm` x/y and `+14 cm` z COM shift with `>= 10 kg` payload, actively swaying payload (`0–5 kg`, up to `~24 N` at `0.5–2 Hz`), `0.85x` motor strength (7S battery sag), wheel command latency (`0–2` physics steps), and standing-start dash behavior.

---

## 2. Architecture, Observation/Action Space & Training Setup

### 2.1 Robot & Physics / Motor Model (`dhav1w_constants.py` & `deploy.yaml`)

- **Kinematics & Mass:** DHAV-1W (DHAV-Hy) wheeled quadruped, 16 DoF in interleaved leg order `FL, FR, RL, RR × (hip, thigh, calf, wheel)`. Nominal total mass `22.914 kg` (`NOMINAL_MASS = 22.91 kg` in [`b0.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/mdp/b0.py#L39)); wheel radius `0.086 m`; nominal FK standing height `0.44049 m` (`INIT_STATE`: hip `0.0`, thigh `0.65` front / `0.87` rear, calf `-1.44` front / `-1.37528` rear).
- **Actuator Model ([`dhav1w_constants.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py#L24-L116)):** `DcMotorActuatorCfg` with linear BLDC torque-speed droop (`tau_avail = saturation_effort * (1 - |qdot| / velocity_limit)`):
  - **Hip & Thigh:** `stiffness=40.0`, `damping=1.0`, `effort_limit=40.0 N·m`, `saturation_effort=40.0 N·m`, `velocity_limit=19.0315 rad/s`, `armature=0.013841`, `delay_min_lag=1`, `delay_max_lag=4` physics steps.
  - **Knee (Calf, 2:1 reduction):** `stiffness=40.0`, `damping=1.0`, `effort_limit=80.0 N·m`, `saturation_effort=80.0 N·m`, `velocity_limit=9.51575 rad/s`, `armature=0.013841`, `delay_min_lag=1`, `delay_max_lag=4` physics steps.
  - **Wheel:** `stiffness=0.0`, `damping=0.5`, `effort_limit=14.0 N·m`, `saturation_effort=14.0 N·m`, `velocity_limit=45.0 rad/s` (no-load intercept), `WHEEL_MAX_SPEED=40.0 rad/s` (`40 * 0.086 = 3.44 m/s` rolling limit), `WHEEL_JOINT_FRICTIONLOSS=0.2`, `WHEEL_JOINT_DAMPING=0.0339`, `armature=0.01`. In `B0` (`not play`), [`b0_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/b0_env_cfg.py#L120-L130) injects wheel actuator latency `delay_min_lag=0, delay_max_lag=2` (`0–10 ms`).
- **Simulation Timing:** In [`env.yaml`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/logs/him_rsl_rl/mjlab/teacher/dhav1w/2026-11-07_22-52-47_local_teacher_smoke3/params/env.yaml#L1) and [`deploy.yaml`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/logs/him_rsl_rl/mjlab/teacher/dhav1w/2026-11-07_22-52-47_local_teacher_smoke3/params/deploy.yaml#L308-L310), `sim_dt=0.005 s`, `decimation=4`, `policy_dt=0.02 s` (`50 Hz`). Episode length is `20.0 s` in `B0`/`Teacher` (vs `14.0 s` / `700` steps in `phase1_highspeed_env_cfg.py` and `twofold_6k`).

### 2.2 Observation & Action Spaces

- **Action Space (16-dim, interleaved):** `[Pos_FL(3), Vel_FL(1), Pos_FR(3), Vel_FR(1), Pos_RL(3), Vel_RL(1), Pos_RR(3), Vel_RR(1)]`. `Pos_*` are joint-position targets relative to `default_joint_pos` with scales `[0.125, 0.25, 0.25]` (hip, thigh, calf). `Vel_*` are wheel velocity targets with scale `5.0` and per-joint clip `[-45.0, 45.0] rad/s`. `clip_actions=100.0` wraps the vecenv.
- **Student / `B0` Actor Observation (360-dim):** 6-frame history (`history_layout: term_major_oldest_first`, `history_backfill_first_frame: true`) of a 60-dim frame ([`env_cfgs.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L198-L241), [`deploy.yaml`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/logs/him_rsl_rl/mjlab/teacher/dhav1w/2026-11-07_22-52-47_local_teacher_smoke3/params/deploy.yaml#L246-L316)):
  - `command` (`3`): twist `[vx, vy, wz]`
  - `base_ang_vel` (`3`): IMU gyro, `scale=0.25`, uniform noise `[-0.2, 0.2]`
  - `projected_gravity` (`3`): uniform noise `[-0.05, 0.05]`
  - `joint_pos` (`16`): `joint_pos_rel_without_wheel` (wheel slots zeroed, `biased=True` encoder-calibration DR), noise `[-0.01, 0.01]`
  - `joint_vel` (`16`): `scale=0.05`, noise `[-0.5, 0.5]`
  - `actions` (`16`): `last_action`
  - `pose_commands` (`3`): `[height_dev, pitch, roll]`
  - Both `actor` and `critic` use `nan_policy="sanitize"` and term clipping `(-100.0, 100.0)`.
- **Student / `B0` Critic Observation (414-dim, single-frame, noise-free):** 60-dim noise-free actor frame + `base_lin_vel` (`3`, `scale=2.0`) + `height_scan` (`187` rays from `terrain_scan`) + `foot_air_time` (`4`) + `foot_contact` (`4`) + `foot_contact_forces` (`12`) + `foot_terrain_history` (`4 wheels × 9 rays × 4 frames = 144`) = `414` dims.
- **Teacher Observation Group (`teacher`, 66-dim, [`teacher.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/mdp/teacher.py#L124-L176) & [`teacher_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/teacher_env_cfg.py#L101-L130)):**
  - `gait_clock` (`10`): `sin(2π·leg_phase)` (`4`) + `cos(2π·leg_phase)` (`4`) + `gait_frequency / 5.0` (`1`, `3.5–5.0 Hz` over `3.0–5.0 m/s`) + `regime_g` (`1`).
  - `privileged` (`20`, uniform noise `[-0.05, 0.05]`): true `root_link_lin_vel_b` (`3`), wheel contact flags (`4`), `current_air_time` clamped to `1.0 s` (`4`), mean wheel friction (`1`), `(trunk_mass - nominal) / 10.0` (`1`), trunk COM offset `× 10.0` (`3`), mean actuator `force_limit / default_force_limit` (`1`), `body_external_wrench[:, 0, :3] / 100.0` (`3`).
  - `height_scan` (`36`, `scale=1.0`, uniform noise `[-0.02, 0.02]`): `teacher_scan` `RayCastSensorCfg` with `3 × 3` yaw-aligned grid (`0.2 × 0.2 m`, resolution `0.1 m`, `max_distance=1.0 m`) centered on each of the 4 non-spinning `*_axle` sites.
  - Note: An initial smoke prototype (`local_teacher_smoke`) used a 217-dim `teacher` group (`577` actor / `631` critic inputs) with a standard `MLPModel`; `smoke2` and `smoke3` switched to the 66-dim group (`386` actor latent / `480` critic inputs) with `TeacherModel`. (A stale docstring line in `teacher_env_cfg.py` line 16 still reads `217`, whereas line 13, `test_teacher.py`, and `smoke3/model_1.pt` verify `66`.)

### 2.3 Network Architecture, PPO Setup & Warm-Start Mechanics

- **Networks:**
  - **`B0` (`B1`/`G2`):** Stock `MLPModel` actor (`360 -> 512 -> 256 -> 128 -> 16`, ELU) and critic (`414 -> 512 -> 256 -> 128 -> 1`, ELU). `GaussianDistribution` with `init_std=1.0`, `std_type="scalar"`, `std_range=(1e-6, 4.0)`.
  - **`TeacherModel` ([`teacher_model.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/rl/teacher_model.py#L42-L73)):** Splits concatenated `actor + teacher` (`360 + 66 = 426` dims) into `[proprio 360 | clock 10 | priv 56]`. `priv` (`56` = privileged state `20` + wheel scan `36`) passes through `priv_encoder` (`56 -> 128 -> 64 -> 16`, ELU) to produce latent `z ∈ ℝ¹⁶`. Proprio + clock bypass the bottleneck: `[360 | 10 | 16] = 386` feeds the policy MLP (`386 -> 512 -> 256 -> 128 -> 16`, ELU). Critic (`MLPModel`) takes `critic + teacher` (`414 + 66 = 480 -> 512 -> 256 -> 128 -> 1`). `as_jit()` raises `NotImplementedError` because the teacher is training-only.
- **PPO & `B0Runner` Training Guards ([`b0_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/b0_env_cfg.py#L382-L496), [`rl_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py#L73-L185)):**
  - `num_steps_per_env=24`, `num_learning_epochs=5`, `num_mini_batches=8`, `learning_rate=1e-3` (`schedule="adaptive"`, `desired_kl=0.01`), `gamma=0.99`, `lam=0.95`, `clip_param=0.2`, `value_loss_coef=1.0`, `max_grad_norm=1.0`. Default cluster batch size `8192 × 24` (`B0`) or `4096 × 24` (`Teacher`, `max_iterations=6000`).
  - **Optimizer Hooks (`B0Runner`):** Clamps `std_param` per group (`XT_STD_CAP_LEG=0.8`, `XT_STD_CAP_WHEEL=1.0`), linearly anneals `entropy_coef` from `0.01` to `0.005` over `1500` iterations (keyed to `current_learning_iteration` for resume safety), and supports critic-only warm-up (`XT_CRITIC_WARMUP=50` iters for `G2` and `Teacher`: zeroes actor gradients and pins LR).
  - **Symmetry:** `B0` enables `use_mirror_loss=True` (`use_data_augmentation=False`, `mirror_loss_coeff=0.5`, using `lr_mirror_augmentation`). `Teacher` turns `symmetry_cfg=None` off because the `teacher` group lacks a mirror map.
  - **Partial Warm-Start ([`runner.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/rl/runner.py#L147-L225)):** `XT_WARM_PARTIAL=1` copies a rolling `B1` donor's weights into the wider `TeacherModel` / critic first layers by copying the first `n_old` input columns and zero-initializing the extra `n_new - n_old` columns (keeping `priv_encoder` fresh), while `XTERRA_WARM_START_LEG_STD=0.6` floors the 12 leg action stds without touching the 4 wheel stds.
- **Phase 0 `StrideCPG` ([`stride_cpg_policy.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/scripts/stride_probe/stride_cpg_policy.py#L51-L108)):** Hand-coded `nn.Module` over the 360-d contract: rolls up to `v_roll=3.0 m/s` over `t_roll` (`2.0 s` initially, raised to `6.0 s` in `766e304`), fades stride amplitude in over `1.0 s`, runs a trot cycle (`FL+RR` vs `FR+RL` `+0.5` phase) with linear stance thigh sweep `θ0 + a(2s - 1)`, half-cosine swing return `θ0 + a·cos(πs)` with calf lift `-knee_lift·sin(πs)`, wheel pre-spin `omega_stance`, yaw gyro differential wheel feedback (`k_yaw=4.0`), and gravity-projected roll feedback to hip abduction (`k_roll=0.5`).

---

## 3. Reward, Curriculum & Sim-to-Real Design

### 3.1 Rewards (`B1`, `G2`, `Teacher`)

| Stage | Term | Weight / Formula | Purpose |
|---|---|---|---|
| Base + B1 | Stock 26 terms | Same weights as [`phase1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L154-L346) | Tracking, posture, action smoothing, wheel dwell |
| B1+ | `track_lin_vel_x` | `speed_scaled`: `× (1 + max(cmd_x, 0)/7.0)`, `std_max=2.4` (`0.4 * 6.0`) | Prevents high-speed penalty dominance |
| B1+ | `track_ang_vel_z` | `yaw_speed_scaled`: `× (1 + 0.5·clip(cmd_x - 2, 0, 1))`, `k=1.0`, `std ∈ [0.1, 0.5]` | Relative yaw kernel; 1.5× weight at `>= 3 m/s` |
| B1+ | `directional_progress` | `max_progress_rate=6.5`, `progress_capped_at_command` (`cap = ||cmd_xy|| + 0.1`) | Stops overshooting mid-range commands |
| B1+ | `alive` | `+0.5` (`1.0` per step) | Keeps per-step return positive (`falling pays` fix) |
| B1+ | `cot` / `leg_cot` | `-0.15` (all) / `-1.0` (legs, `gait_scale=0.0` in `G2`) | Mechanical power `∑|τ·q̇| / (NOMINAL_MASS·g·max(|cmd_x|, 0.5))` |
| B1+ | `long_slip` | `-0.1`, `roll_scale=0.2` (`1.0` in Teacher), `gait_scale=1.0` in `G2` | `∑ c_i |v_hub_fwd - ω_i r|`; lateral skid stays free for yaw |
| G2+ | `regime_mix` (`g`) | `g = clip((cmd_x - 3.1)/(3.4 - 3.1), 0, 1)` | Keyed on command; fades `action_rate`/`smoothness` (`0.25`) and zeroes 9 posture/dwell terms (`0.0`) in gait regime |
| G2+ | `stroke` | `+0.1 * g * ∑ c_i·clip(-v_leg_x, -3, 3)·1[ω_i >= 34]` | Rewards backward hub sweep only in grounded high-rim-speed stance |
| G2+ | `wheel_impact`, `torque_margin`, `tilt_beyond`, `height_band`, `leg_ground`, `joint_limits` | `-0.5`, `-0.2`, `-2.5` (`>25°`), `-5.0` (`±8 cm`), `-0.5`, `-2.0` (all gait-only) | Impact (`>1.5 BW`), DC-curve margin (`>90%`), attitude/bob headroom, WTW thigh/calf & limit guards |
| Teacher | `contact_schedule` | `+1.0 * g * mean(C·c + (1-C)(1-c))` | WTW smoothed trot schedule (`duty=0.5`, `κ=0.07`, `3.5–5.0 Hz`) |
| Teacher | `leg_speed_contribution` | `+1.0 * g * clip(v_x - mean_stance(ω r), 0, 3) / 3` | Pays strictly for speed above rolling rim speed |
| Teacher | `track_lin_vel_x` | `k=0.25` (tightened from `0.4`) | Safeguard against `b1_gate5` slip/speed regression (`3.24 -> 3.11 m/s`) |

### 3.2 Terminations, Curricula & Domain Randomization

- **Terminations ([`b0_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/config/dhav1w/b0_env_cfg.py#L176-L190)):** `tilt` (`60°` via `bad_orientation`), `self_contact` (`self_collision` sensor `> 5.0 N`), `bad_root_state` (`max_lin_vel=12.0`), `base_contact` (`trunk_ground_touch`), and `time_out`. `leg_ground_touch` (hip/thigh/calf vs terrain) was tested as a training termination (`e219352`, `73e88fe`) and then disabled by default in training (`XT_LEG_GROUND_TERM=0` in `455f208`) in favor of evaluation-time gating in `eval_battery.py`.
- **Speed & Command Curriculum ([`b0.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/mdp/b0.py#L289-L385), [`curriculums.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py#L121-L385)):**
  - `tracking_gated_speed_levels`: `B1_LADDER = (0.5, 1.0, 2.0, 3.0, 3.5)`, `G2_LADDER = (0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)`. `G2`/`Teacher` sets `floor_cap=3.0`, `start_cap=3.0`; `B1` sets `floor_cap=1.0`. Uses `survival_from_certifying=True` (counts `is_atcap_env & on_flat` resets over `>= 150` events, `survival_rate_threshold=0.90`, `rel_err_threshold=0.25` below `4.0 m/s` and `0.35` at/above `4.0 m/s`, `cooldown_steps=300`).
  - `XTerraB0VelocityCommand`: ACS (`acs_delta=1.0`, `resampling_time_range=(1.0, 2.0)`), holds `y/yaw` across `75%` of resamples (`yz_redraw_prob=0.25`), shrinks `y` (`±1.0 -> ±0.3`) and `yaw` (`±1.0 -> ±0.6`) between `1.0` and `2.0 m/s`, caps non-flat `cmd_x` at `3.0` (`B1`) / `3.1` (`G2`), and adds `dash_frac=0.10` (standing start straight to `cap_x` with zero `y/yaw`).
- **Terrain & Fall-Gated Disturbances:** `B0` uses `24 × 24 m` tiles (`60%` flat, `30%` `random_rough` `0.005–0.10 m`, `10%` `obstacles` `0.02–0.10 m`) with `130.0 m` borders. `disturbance_gate` tracks flat-tile fall EMA (`alpha=0.002`) and advances `f ∈ [0, 1]` over `1500` iterations (`36,000` steps) while `fall < 0.20` (holds `[0.20, 0.35]`, retreats `> 0.35`, max `10` steps/call so `--resume` cannot jump `f`).
- **Sim-to-Real Envelopes:**
  - `B0`: friction `0.2–1.2`, trunk mass `alpha ∈ (-0.0735, 0.4856)` (`-1.1..+12.7 kg`, `zero_frac=0.2`), COM `(±0.025 -> ±0.075 m)` x/y and `(-0.03..+0.10 -> -0.03..+0.15 m)` z (gated), lateral force push `120 -> 300 N × 0.1 s` + swaying payload `sway_scale 0.3 -> 1.0` (`0–5 kg`, `3 cm`, `0.5–2 Hz`, up to `~24 N`) (gated), motor strength `0.85–1.0`, wheel delay `0–2` steps.
  - `Teacher` (`_widen_for_teacher`): widens ranges beyond PS—friction `0.15–1.5`, trunk mass `alpha` up to `0.54` (`+15 kg`), motor strength `0.75–1.05`, leg+wheel `pd_gains` `0.85–1.15`, gated push up to `350 N`, sway up to `1.6×`, COM to `±0.10 m` x/y and `+0.18 m` z, plus `PRIV_DROPOUT = 0.1` per episode.

---

## 4. Relation to Research Papers

Every core design choice in `xterra_teacher` maps directly to the local [`takeaways/`](file:///home/shiv/Desktop/code/xterra/takeaways) summaries, [`wheel_legged_rl_research.md`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/docs/wheel_legged_rl_research.md), and code docstrings:

| Literature Source | Adopted / Modified / Rejected in `#03` | Exact Mechanism in `xterra_teacher` |
|---|---|---|
| **Lee et al. (2024)**, *Sci. Robotics*, [`2405.01792`](file:///home/shiv/Desktop/code/xterra/takeaways/2405.01792_lee24_wheeled_legged_navigation_locomotion.md) | **Adopted benchmark & passive-leg rolling prior.** Driving distributes load with leg CoT `~0.01`, and `79%` of no-load speed (`0.79 * 3.87 ≈ 3.06 m/s`) bounds pure rolling; teacher-student distillation used in `Teacher`. | `leg_cot` (`weight=-1.0`) enforces passive legs while rolling (`g=0`) and turns off in `G2`'s gait band (`gait_scale=0.0`); `Teacher -> Student` structure adopted for speeds `> 3.44 m/s`. |
| **Fu et al. (2021)**, *CoRL*, [`2111.01674`](file:///home/shiv/Desktop/code/xterra/takeaways/2111.01674_energy_minimization_emergent_gaits.md) | **Adopted energy + alive-bonus principle.** Mechanical work (`τᵀq̇`) selects speed-appropriate gaits; alive bonus keeps falling expensive. | `cost_of_transport` (`-0.15`) normalizes `∑|τ·q̇|` by `NOMINAL_MASS·g·max(|cmd_x|, 0.5)` so energy/speed trade-off stays scale-invariant across speeds; `alive (+0.5)` prevents negative-return collapses. |
| **Shin et al. (2023/2024)**, *KAIST Hound*, [`2312.17507`](file:///home/shiv/Desktop/code/xterra/takeaways/2312.17507_actuator_constrained_rl_hound.md) | **MOR clipping kept; speed-scaled tracking & curriculum adopted; gait-trot reward deferred to `Teacher`.** Hound proved removing MOR drops `6.5 -> 4.5 m/s` and speed-dependent penalties cause high-command give-up. | `DcMotorActuatorCfg` linear droop preserved untouched; `speed_scaled` (`1 + cmd_x/7.0`) scales `track_lin_vel_x`; `dash_frac=0.10` addresses standing-start acceleration; fixed trot contact schedule (`contact_schedule`) restricted to `Teacher` rather than blind rolling. |
| **Margolis & Agrawal (2022)**, *Walk These Ways*, [`2212.03238`](file:///home/shiv/Desktop/code/xterra/takeaways/2212.03238_walk_these_ways.md) | **Modified & split across `G2` and `Teacher`.** Clock-conditioned terms cannot enter the 60-d blind contract; fixed auxiliaries enter `G2`, clock enters `Teacher`. `r_task·exp(c·r_aux)` composition rejected in `B0` to keep `B1`/`G2` rolling comparison identical. | `leg_ground` (`-0.5`, thigh/calf contact) and `joint_limits` (`-2.0`) added to `G2`; smoothed Von Mises/erf `desired_contact` (`κ=0.07`, `duty=0.5`) and `gait_clock_obs` (`10` dims) drive `Teacher`'s `contact_schedule`. |
| **Mittal et al. (2024)**, *Symmetry*, [`2403.04359`](file:///home/shiv/Desktop/code/xterra/takeaways/2403.04359_symmetry_considerations_task_symmetric_policies.md) | **Data augmentation rejected; mirror loss adopted.** Augmentation collapsed `R1` when warm-started from an asymmetric donor. | `B0` uses `use_mirror_loss=True` (`mirror_loss_coeff=0.5`, `use_data_augmentation=False`) via `lr_mirror_augmentation`. Disabled in `Teacher` (`symmetry_cfg=None`). |
| **Chane-Sane et al. (2024)**, *CaT*, [`2403.18765`](file:///home/shiv/Desktop/code/xterra/takeaways/2403.18765_cat_constraints_as_terminations.md) | **Hard terminations adopted; probabilistic CaT wrapper not needed.** | `self_contact` (`> 5.0 N`) and `tilt` (`60°`) hard-terminate episodes (`b0.py`); `leg_ground` tested as hard termination then moved to eval-only because it blocked push gating. |
| **Tao et al. (2026)**, *BlackPanther2*, [`2609.13289`](file:///home/shiv/Desktop/code/xterra/takeaways/2609.13289_speed_limit_actuator_acs.md) | **ACS adopted; actuator model untouched.** | `XTerraAcsVelocityCommand` (`acs_delta=1.0`, `1–2 s` resample) keeps commands within `±1 m/s` of current body speed. |
| **Kumar et al. (2021)**, *RMA*, [`2107.04034`](file:///home/shiv/Desktop/code/xterra/takeaways/2107.04034_rma_rapid_motor_adaptation.md) & **Lee et al. (2020)**, [`2010.11251`](file:///home/shiv/Desktop/code/xterra/takeaways/2010.11251_lee20_challenging_terrain.md) | **Adopted for `Teacher` bottleneck & local foot scan; look-ahead map rejected.** | `TeacherModel` encodes 56-d privileged+terrain inputs into a 16-d latent `z` (`56->128->64->16`) over widened DR ranges (`_widen_for_teacher`), using noisy `3×3` local `teacher_scan` patches under each wheel (`teacher_env_cfg.py` cites RMA, Lee 2020, ROA `2210.10044`, DreamWaQ `2301.10602`, CTS `2405.10830`, and Kamienny `2005.09220` for `PRIV_DROPOUT=0.1`). |
| **Rudin et al. (2021)**, [`2109.11978`](file:///home/shiv/Desktop/code/xterra/takeaways/2109.11978_rudin_massively_parallel_rl.md) | **Infrastructure baseline + yaw sigma insight.** | `24` steps/env, timeout bootstrapping, and decoupling `speed_levels` from `terrain_levels`. `track_ang_vel_z` `std_max=0.5` references Rudin's fixed `0.5` sigma. |
| **Additional refs in [`wheel_legged_rl_research.md`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/docs/wheel_legged_rl_research.md)** | **Contextual bibliography.** | Cites Bjelonic et al. (`2010.06322`), Chamorro et al. (`2402.06143`), Liu et al. *FLORES* (`2507.22345`), and Wang et al. (`2506.05516`) for wheel-leg action splitting, stall/progress terms, and anti-oscillation wheel scaling. |

---

## 5. Experiments, Results & Failure Modes

### 5.1 Quantitative Analysis of `2026-11-07_14-00-11_twofold_6k`

The [`2026-11-07_14-00-11_twofold_6k`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/report.md) artifacts capture a 6,000-iteration blind `TwoFold` training run (`3.55 h` wall time, `2.09 s/iter` median, `35,935 env steps/s` median throughput, `114` TensorBoard tags). *(Note: [`report.md`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/report.md#L3) header states `about 12544 iterations` and [`11_all_metrics_heatmap.png`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/11_all_metrics_heatmap.png) extends its x-axis to `12544` with flat values past `6000`, whereas [`all_scalars_summary.csv`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/all_scalars_summary.csv) and plots `01`–`10` span `n = 6000` iterations.)*

- **Convergence & Trajectory ([`phases.csv`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/phases.csv), [`milestones.csv`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/milestones.csv)):**
  - `5/5` convergence signals flat at end (`return`, `27/29` reward terms, `episode length`, `action std`, `curriculum levels`).
  - Early / middle / late thirds: `return` `16.87 -> 21.44 -> 22.21` (last `23.98`, peak `28.15`); `episode length` `663.9 -> 686.6 -> 688.7` (last `695.7` of `700` max); `fall share` `0.1002 -> 0.0467 -> 0.0385`.
  - Milestones: `return` hit `50%` gain at iter `302`, `90%` at iter `416`; `episode length` hit `90%` at iter `168`; `cap_x` crossed `1.4 / 2.0 / 3.0 / 3.44 / 4.0 m/s` at iters `262 / 321 / 467 / 554 / 613`.
- **Curriculum Stall & Top-Band Bottleneck ([`03_curriculum.png`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/03_curriculum.png), [`10_tracking.png`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/10_tracking.png)):**
  - `cap_x` climbed from `1.00` to `4.20 m/s` (never reaching `5.0`), experiencing `38` retreats and holding `100%` over the final `20%` of the run. `cap_y` (`0.50`) and `cap_yaw` (`0.50`) never moved. Robustness `rho` rose `0.0 -> 0.6` alongside `cap_x` and stepped to `0.7` near iter `3400–3600`.
  - In the top band (`hi_tgt = 3.85 m/s` last-10% mean), tracking error remained `hi_err = 0.98 m/s` (`26%` relative error), confirming the blind policy could not close the gap above the `3.44 m/s` rolling limit. Meanwhile `lo_err` improved `0.385 -> 0.179`, `yaw_err` `0.557 -> 0.204`, and `y_err` stayed flat (`0.442 -> 0.404`).
  - Terrain levels reached `mean = 12.86`: `random_rough` `12.4`, `flat` `12.6`, `obstacles` `12.7`, `drop` `12.8`, `hf_pyramid_slope` `13.0`, `hf_pyramid_slope_inv` `14.9` (last-10% means).
- **Diagnostics, Terminations & Failure Modes ([`04_reward_terms.png`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/04_reward_terms.png), [`07_terminations.png`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/07_terminations.png), [`08_ppo_diagnostics.png`](file:///home/shiv/Desktop/code/xterra/2026-11-07_14-00-11_twofold_6k/08_ppo_diagnostics.png)):**
  - **Sudden return dip:** A `-2.16` block-mean return drop occurred near iter `600` (`fall share` surged to `~0.18` / `fell_over` `~0.88` around iters `700–1000` as `cap_x` hit `4.0` and `rho` hit `0.6`).
  - **Leg vs. wheel std split:** Leg action `std` (`dim_00/01/02`, etc.) converged to `0.410–0.540` while the 4 wheel `std`s (`dim_03/07/11/15`) rose to `1.229–1.269` (`Policy/std_spread = 3.10`, `mean_std = 0.660`).
  - **Dominant reward terms (last-10% per-episode mean):** Rewards: `directional_progress +1.314`, `track_ang_vel_z_lin +0.822`, `track_lin_vel_x +0.669`, `track_lin_vel_y +0.494`, `track_ang_vel_z +0.372`; Penalties: `smoothness -0.448`, `base_height -0.407`, `action_rate -0.381`, `cost_of_transport -0.273`, `joint_pos_penalty -0.238`, `joint_deviation_hip -0.176` (`base_pose/error_height` climbed `0.10 -> 0.31 m`).
  - **Stability & Drift:** `nonfinite_obs = 0/6000`; `bad_root_state` nonzero in `22/6000` iters (max `0.0435`); actor/critic weight change per 100 iters decayed (`0.1826 -> 0.0404` actor, `0.2662 -> 0.0216` critic; late cosine `-0.02`). No `sweep` CSV or `eval_hs_dhav1w.sh` runs were attached to `twofold_6k`.

### 5.2 Phase 0 Stride Probe & `phase0_videos/`

- **Artifacts inspected ([`phase0_videos/`](file:///home/shiv/Desktop/code/xterra/phase0_videos)):** Two sets of `960×544`, `25 fps` MuJoCo chase-camera videos:
  - Root (`2026-11-07 14:36`): `rolling_realtime.mp4` (`12.0 s`, `300` frames), `stride_realtime.mp4` (`12.0 s`, `300` frames), `stride_slowmo.mp4` (`8.0 s`, `200` frames, `4×` slow-mo).
  - [`wheels_only/`](file:///home/shiv/Desktop/code/xterra/phase0_videos/wheels_only) (`2026-11-07 15:11`): `rolling_realtime.mp4` (`16.0 s`, `400` frames), `stride_realtime.mp4` (`16.0 s`, `400` frames), `stride_slowmo.mp4` (`7.96 s`, `199` frames).
- **Observed Physics Failures & Parameter Findings ([`sweep.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/scripts/stride_probe/sweep.py#L40-L66), [`video.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/scripts/stride_probe/video.py#L7-L33), [`eval_battery.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/scripts/eval_battery.py#L60-L90)):**
  - **Rear-calf pitch-back touch:** The initial `2.0 s` roll-up (`12 s` root videos) pitched the body backward under wheel torque, touching both rear calves to the ground at `t = 1.7–2.3 s` (`~1 mm`) even with legs fixed (`3 s` and `4 s` still touched). Lengthening `T_ROLL` to `6.0 s` (`0.5 m/s²`, `16 s` `wheels_only` videos) eliminated the touch.
  - **PD & wheel-loop lag:** With `kp=40`, legs required `~0.5 rad` of tracking error to push (a commanded `±0.4` swing achieved only `-0.32..+0.11 rad`), and the wheel velocity loop lagged its target by `~5 rad/s` (target `32 -> 27.6 rad/s`), requiring `GRID` expansion up to `amp=0.9`, `omega_stance=45.0`.
  - **Best Phase 0 setting:** [`video.py`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/scripts/stride_probe/video.py#L7-L32) records Phase 0's best no-fall setting at **`3.03 m/s`** (`freq=3.5, amp=0.7, omega_stance=45.0, duty=0.5, knee_lift=0.6`), short of the `> 3.6 m/s` `PASS` bar—confirming open-loop CPG striding could not beat pure rolling without learned whole-body coordination.
  - **Scene-file race fix:** `resolve_scene` truncated shared scene XMLs across parallel workers (`ParseXML: empty file`, killing the first stride-probe job at `360/390`); fixed with process-private atomic copies (`_private_scene`).

### 5.3 `B0` / `B1` Probe Issues & `Teacher` Verification

- **Documented `B0`/`B1` cluster probe failures (`b0_env_cfg.py`, `b0.py`, `teacher_env_cfg.py`, `train_b0.sbatch`):**
  - `b1_probe` / `b1_probe2` (job `581349`): wheel `std` hit the `1.3` cap (reduced to `1.0`), and contact-solver NaNs killed job `581349` at iter `321` before `nan_policy="sanitize"` was ported from `E2`.
  - `b1_full` (job `581379`): fixed-clock `1500`-iter push/COM ramp drove falls from `~16%` to `~49%` (tilt) by iter `570` (`f ~ 0.38`), motivating `disturbance_gate`.
  - `b1_gate` (job `581409`): empty `.commit` caused stale code execution (fixed with commit hash guard).
  - `b1_gate2` (job `581428`): `--resume` jumped `common_step_counter` so `dist_gate` started at `f = 0.33`, and counting rough/obstacle falls (`~70%` all-tile tilt vs `0.92` flat survival) pinned pushes at `120 N` for `1000` iters (fixed with flat-only fall EMA and `dstep <= 10`).
  - `b1_gate4`: `leg_ground` as a training termination ended `~4` episodes/log line for `1000` iters without declining and froze the push gate at `120 N`, while `model_2700` overshot mid-speed commands (`2.0 -> 2.40`, `2.5 -> 3.25 m/s`) under uncapped `directional_progress` (fixed in `455f208` and `15069db`).
  - `b1_gate5`: lost `3.24 -> 3.11 m/s` under `k=0.4` forward tracking (addressed in `Teacher` with `XT_TRACK_K=0.25` and `XT_ROLL_SLIP=1.0`).
  - `b1_model_500`: ignored yaw (`±0.01 rad/s` up to `±2` cmd) under the tight `std_max=0.25` kernel and fell to standing `250 N` pushes.
- **Local Teacher Smoke Runs ([`logs/him_rsl_rl/mjlab/teacher/dhav1w/`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/logs/him_rsl_rl/mjlab/teacher/dhav1w)):** Three 2-iteration smoke runs (`local_teacher_smoke`, `smoke2`, `smoke3`) verified environment instantiation (`sim_dt=0.005`, `decimation=4`), `TeacherModel` checkpoint shapes (`actor mlp.0.weight: (512, 386)`, `priv_encoder: 56->128->64->16`, `critic mlp.0.weight: (512, 480)`), and `start_cap=3.0` persistence (`_xt_speed_max_x=3.0`). No full 6,000-iter GPU `Teacher` training log or `eval_battery.py` CSV is present inside `xterra_teacher/`. (Note: [`submission/`](file:///home/shiv/Desktop/code/xterra/xterra_teacher/submission/MODEL_CARD.md) contains only the 2026-11-06 starter `Phase1` worked example at iter `1000`.)

---

## 6. Key Takeaways & Transition to Next Stage

- **What Carried Forward:**
  - **PS-complete `B0` harness:** `B0Runner` std caps (`0.8` leg / `1.0` wheel), entropy decay (`0.01 -> 0.005`), `alive (+0.5)` + `cot`/`leg_cot`, `progress_capped_at_command`, relative yaw kernel (`std ∈ [0.1, 0.5]`), `dash_frac=0.10`, force-based `push_impulse` + swaying payload, flat-certified `disturbance_gate`, `nan_policy="sanitize"`, `130 m` terrain borders, and `eval_battery.py` across multiple `dt`s.
  - **Evaluation-only wheels-only enforcement:** Leg-ground contact belongs in evaluation gates (`eval_battery.py`) rather than hard training terminations that stall curriculum gates under disturbances.
  - **Privileged clock-conditioned Teacher (`TeacherModel`):** Replacing blind/open-loop CPG discovery (`3.03 m/s` Phase 0 ceiling; `4.20 m/s` stalled `twofold_6k` with `0.98 m/s` error) with a `TeacherModel` bottleneck (`56 -> 16`), local `3×3` wheel height scans, episode-level `PRIV_DROPOUT=0.1`, WTW `contact_schedule`, `leg_speed_contribution`, and `XT_WARM_PARTIAL=1` zero-column warm-start from `B1`.
- **What Got Rejected:**
  - Open-loop `StrideCPG` as a direct speed solution (`3.03 m/s` max valid speed; `2 s` roll-up caused rear-calf strikes).
  - Uncapped `directional_progress`, fixed-clock disturbance ramps, rough-tile-coupled fall gates, and `use_data_augmentation=True` symmetry on asymmetric warm-start donors.
- **Immediate Transition:** Launch full 6,000-iter `Teacher` training (`scripts/hpc/train_teacher.sbatch`) warm-started from a converged `B1` rolling donor, followed by Stage 2 privileged-teacher-to-blind-student distillation (360-d contract) for speeds above `3.44 m/s`.
