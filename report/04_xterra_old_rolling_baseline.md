# Implementation #04: Rolling Baseline (`approach/rolling`) & Early HPC Gate Benchmarks

- **Chronological Order:** `#04`
- **Dates:** `2026-11-07` to `2026-11-08`
- **Repository / Branch / Commits:**
  - Repo: [xterra_old](file:///home/shiv/Desktop/code/xterra/xterra_old) (`team-8914`)
  - Branch: `approach/rolling` (`origin/approach/rolling` at `24b60ef`, merged into `main` at `61fd61e`; local `approach/rolling` later advanced to `5bc41b5` for BG2)
  - Rolling baseline commits: `597da3a` (submission `model_2700`), `a4783ff` (model card per README template), `a0882f2` (training code of submitted checkpoint; corresponds to HPC commit `73e88fe` on `b1_gate4`), `dcd6893` (robustness additions & eval tools; corresponds to HPC commits `15069db` on `b1_gate5` and `dbf4457` on `b1_gate6`), `24b60ef` (model card branch pointer)
- **Folders Covered:**
  - [xterra_old](file:///home/shiv/Desktop/code/xterra/xterra_old) (task `xTerra-Mjlab-Velocity-Dhav1w-B0-B1`, `submission/`, `scripts/`)
  - [hpc_results](file:///home/shiv/Desktop/code/xterra/hpc_results) (`b1_gate4/`, `b1_gate5/`, `b1_gate6/`, `bb_eval/`, `stride_probe_wheels_only/`, `train_logs/`, `compare_bb_m2700.*`)
  - [training_curves](file:///home/shiv/Desktop/code/xterra/training_curves) (`plot_curves.py`, `training_curves.csv`, `training_curves.png` / `.pdf`)

---

## 1. Goal & Motivation

Implementation #04 (`xTerra-Mjlab-Velocity-Dhav1w-B0-B1`) was built to establish a **problem-statement-complete (PS-complete) sustained rolling baseline** on DHAV-Hy before attempting leg-assisted gaits (`> 3.44 m/s`), while fixing specific failure modes observed in earlier runs (`phase1_highspeed` and `R1`/`R1b`, documented in [b0.py](file:///home/shiv/Desktop/code/xterra/xterra_old/xterra_loco/mjlab/tasks/velocity/mdp/b0.py), `b0_env_cfg.py`, `curriculums.py`, and [analyze_log.py](file:///home/shiv/Desktop/code/xterra/xterra_old/scripts/analyze_log.py)):

1. **Eliminating "falling pays" and speed-ladder collapse (`R1b` post-mortem):** In `R1b`, negative per-step returns (`-3.9` per 1,000 steps at caps `<= 1.0 m/s`) made early episode termination preferable to surviving, driving four collapses and four full ladder swings (`6.0 -> 0.5 m/s`).
2. **Closing the wheel free-entropy channel:** Near the wheel action clip (`±45 rad/s` at scale `5.0`, i.e., `|action| > 9`—and previously `±60` / `|action| > 12`), reward gradients with respect to wheel actions vanish, so an unconstrained entropy bonus pushes wheel `std` upward (`1.1 -> 1.6` in `R1b`, and up to `84.0` in earlier 10.6k-iter runs, or `1.3` in the first `B1` probe).
3. **Fixing left-right drift without collapsing an asymmetric donor:** `R1b` (without symmetry) drifted `64 m` sideways in a `40 s` dash, whereas `R1` collapsed when mirror *data augmentation* was applied to an asymmetric donor. `B0-B1` switches to a **mirror loss** (`use_mirror_loss=True`, `use_data_augmentation=False`) so left-right symmetry is regularized without corrupting on-policy importance ratios from an asymmetric checkpoint.
4. **Fixing PS-envelope mismatches:**
   - Replaced `mjlab`'s mass-independent velocity kick (`push_by_setting_velocity`) with a physical lateral force wrench (`push_impulse`, `250 N × 0.1 s` target), because velocity kicks pushed loaded, high-COM robots ~50% beyond the PS impulse.
   - Replaced fixed-clock disturbance ramps (which drove tilt-fall share from `~16%` to `~49%` by iteration `570` in `B1 full`, job `581379`) with a performance-gated ramp (`disturbance_gate`).
   - Widened `border_width` from `50.0 m` to `130.0 m` so `20 s` high-speed runs (`up to 120 m`) cannot drive off the terrain apron.
   - Widened `track_ang_vel_z` tolerance from `clip(0.4|cmd|, 0.1, 0.25)` (which gave `exp(-16)` at `1.0 rad/s` and caused `B1 model_500` to ignore yaw at `±0.01 rad/s`) to `clip(|cmd|, 0.1, 0.5)` with `yaw_speed_scaled`.
   - Added `nan_policy = "sanitize"` on actor/critic observation groups (fixing an iteration-321 NaN crash in `B1 probe 2`, job `581349`).
5. **Benchmarking evaluation bounds and hand-coded stride feasibility in parallel:**
   - [bb_eval](file:///home/shiv/Desktop/code/xterra/hpc_results/bb_eval) ran xTerra's starter policy (`346c1db`) across a 432-run diagnostic battery to infer hidden leaderboard pass/fail rules and disturbance ceilings.
   - [stride_probe_wheels_only](file:///home/shiv/Desktop/code/xterra/hpc_results/stride_probe_wheels_only) tested whether a non-learned `StrideCPG` controller could beat pure rolling while obeying the hard rule that only wheels touch the ground.

---

## 2. Architecture, Observation/Action Space & Training Setup

### Network & Observation/Action Contract
Verified directly from [submission/MODEL_CARD.md](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/MODEL_CARD.md), [submission/deploy.yaml](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/deploy.yaml), [b1_gate4 params](file:///home/shiv/Desktop/code/xterra/hpc_results/b1_gate4/2026-11-07_17-27-26_b1_gate4_s1_73e88fe_1107_1727/params/deploy.yaml), and weight inspection of [final.pt](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/final.pt) / [final_weights.pt](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/final_weights.pt):

- **Policy Architecture:** Stock `rsl_rl` `MLPModel` actor (`360 → 512 → 256 → 128 → 16`, ELU, `obs_normalization=False`, `351,120` parameters including `16` linear-space `GaussianDistribution` `std_param` values) and asymmetric `MLPModel` critic (`414 → 512 → 256 → 128 → 1`, ELU). No recurrent layers, no state estimator, and no PRPN.
- **Actor Observation (`360` dims):** `6`-frame history (`history_size: 6`, `history_length: 5`, `history_backfill_first_frame: true`), **term-major, oldest-first**, `60` dims per frame, all terms clipped to `[-100.0, 100.0]` with `nan_policy: sanitize`:
  1. `command` (`3`): `[vx_cmd, vy_cmd, wz_cmd]`
  2. `base_ang_vel` (`3`): IMU angular velocity, scale `0.25`, uniform noise `[-0.2, 0.2]`
  3. `projected_gravity` (`3`): gravity in body frame, uniform noise `[-0.05, 0.05]`
  4. `joint_pos` (`16`): `joint_pos_rel_without_wheel` (relative to `default_joint_pos`, wheels zeroed, `biased: true`), uniform noise `[-0.01, 0.01]`
  5. `joint_vel` (`16`): `joint_vel_rel`, scale `0.05`, uniform noise `[-0.5, 0.5]`
  6. `actions` (`16`): `last_action`
  7. `pose_commands` (`3`): `[height_dev, pitch, roll]`
- **Critic Observation (`414` dims, noise-free, single frame):** `60` (noise-free actor frame) + `3` `base_lin_vel` (`scale: 2.0`) + `187` `height_scan` + `4` `foot_air_time` + `4` `foot_contact` + `12` `foot_contact_forces` + `144` `foot_terrain_history` (`4` frames × `3×3` patch per wheel).
- **Action Space (`16` dims, 50 Hz):** Interleaved per leg `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)`. `Pos_*` position targets (`use_default_offset: true`, scales `0.125, 0.25, 0.25`, `kp=40.0, kd=1.0`); `Vel_*` wheel velocity targets (`use_default_offset: true`, scale `5.0`, `kd=0.5`, clipped to `[-45.0, 45.0] rad/s`). Global `clip_actions=100.0`.
- **`deploy.yaml` Export Override:** Training `b1_gate4` initialized `deploy.yaml` with `twist_command.lin_vel_x: [-0.5, 0.5]` (the curriculum's starting box). Exporting `model_2700.pt` via `export_final.py --lin-vel-x-max 3.3` set `twist_command.lin_vel_x: [-0.5, 3.3]` in [submission/deploy.yaml](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/deploy.yaml) (`lin_vel_y: [-1.0, 1.0]`, `ang_vel_z: [-1.0, 1.0]`).

### Physics, Motor Model & Training Hyperparameters
- **Simulator (`env.yaml` across `b1_gate4..6`):** MuJoCo (`mjlab 1.5.3`, `mujoco-warp 3.10.0.3`, `warp-lang 1.15.0`, `rsl-rl-lib 5.4.0`), `sim.mujoco.timestep = 0.005 s`, `decimation = 4` (`policy_dt = 0.02 s`, `50 Hz`), `episode_length_s = 20.0 s`, `integrator = implicitfast`, `solver = newton`, `cone = elliptic`, `impratio = 10`, `ccd_iterations = 50`, `contact_sensor_maxmatch = 64`.
- **BLDC Actuator Model (`DcMotorActuatorCfg` in `dhav1w_constants.py`):**
  - Hip & thigh: `40.0 N·m` stall/effort, `19.0315 rad/s` no-load speed, `delay_min_lag=1, delay_max_lag=4`.
  - Calf (knee, 2:1 reduction): `80.0 N·m` stall/effort, `9.51575 rad/s` no-load speed, `delay_min_lag=1, delay_max_lag=4`.
  - Wheels (`r = 0.086 m`): `14.0 N·m` stall/effort, `45.0 rad/s` no-load intercept, `WHEEL_MAX_SPEED = 40.0 rad/s` (`3.44 m/s` theoretical wheel ceiling, `WHEEL_JOINT_FRICTIONLOSS = 0.2`, derived `WHEEL_JOINT_DAMPING = 0.0339`, actuator damping `0.5`). Wheel command delay was `0` in `b1_gate4` (`a0882f2`) and `0–2` physics steps (`0–10 ms`) in `b1_gate5`/`b1_gate6` (`dcd6893`).
- **PPO & `B0Runner` Settings ([submission/agent.yaml](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/agent.yaml), [b1_gate5 agent.yaml](file:///home/shiv/Desktop/code/xterra/hpc_results/b1_gate5/2026-11-07_20-49-54_b1_gate5_s1_15069db_1107_2049/params/agent.yaml), [b1_gate6 agent.yaml](file:///home/shiv/Desktop/code/xterra/hpc_results/b1_gate6/2026-11-07_23-23-23_b1_gate6_s1_dbf4457_1107_2322/params/agent.yaml)):**
  - `4096` envs × `24` steps/env = `98,304` transitions/iter (`seed = 1`), `num_learning_epochs = 5`, `num_mini_batches = 8`, `gamma = 0.99`, `lam = 0.95`, `clip_param = 0.2`, `value_loss_coef = 1.0`, `use_clipped_value_loss = true`, `max_grad_norm = 1.0`, Adam.
  - **Adaptive KL LR:** `learning_rate = 1.0e-3`, `schedule = adaptive`, `desired_kl = 0.01`.
  - **Entropy schedule (via `B0Runner` optimizer post-hook):** Linearly decays `entropy_coef` from `0.01` to `0.005` over `1500` iterations (`XT_ENT_START/END/ITERS`).
  - **Per-joint std caps:** `std_range = (1e-6, 4.0)` in distribution config, further clamped per step by `B0Runner` to `XT_STD_CAP_LEG = 0.8` (legs) and `XT_STD_CAP_WHEEL = 1.0` (wheels).
  - **Left-right mirror loss:** `symmetry_cfg` with `data_augmentation_func = xterra_loco.mjlab.tasks.velocity.mdp.r1:lr_mirror_augmentation`, `use_data_augmentation = false`, `use_mirror_loss = true`, `mirror_loss_coeff = 0.5` in `b1_gate4`/`b1_gate5`, raised to `1.0` in `b1_gate6`.
- **Stage / Resume Chain (NOT fresh warm-starts):**
  - `b1_gate2` (`model_1500.pt`) `--resume`→ `b1_gate4` (`1500–2999`, `73e88fe`; **`model_2700.pt` submitted**) `--resume`→ `b1_gate5` (`3000–4498`, `15069db`) `--resume`→ `b1_gate6` (resumed from `b1_gate5` `model_4000.pt`, `4000–5499`, `dbf4457`).
  - `--resume` preserves optimizer state, iteration counter, and `_xt_speed*` curriculum state (`_CURRICULUM_PREFIXES = ("_xt_speed",)` in `runner.py`).

---

## 3. Reward, Curriculum & Sim-to-Real Design

### Reward Function
In `stage="B1"`, `b0_env_cfg.py` starts from `_phase1_rewards()` (26 terms), rescales velocity-tracking/progress ceilings for `TOP_SPEED = 6.0 m/s` (so `B1` and `G2` share identical rolling-band scoring), and adds 4 B0 terms:

| Term | Weight | Key Parameters / Formulation (`b1_gate4` / `a0882f2`, deltas in `b1_gate5..6`) |
|---|---:|---|
| `track_lin_vel_x` | `1.0` | `speed_scaled(track_lin_vel_x_percmd_exp)`: `× (1 + max(cmd_x, 0) / 7.0)`, `std = clip(k*|cmd|, 0.1, 2.4)`. `k=0.4` in `b1_gate4..5`; `k=0.25` in `b1_gate6`. |
| `track_lin_vel_y` | `1.0` | `k=0.4, std_min=0.1, std_max=0.25` |
| `track_avg_lin_vel_xy` | `0.5` | `k=0.4, std_min=0.1, std_max=1.62` (`0.27 * 6.0`), `window_s=1.0` |
| `track_ang_vel_z` | `1.0` | `yaw_speed_scaled`: `× (1 + 0.5*clip(cmd_x - 2, 0, 1))`, `k=1.0, std_min=0.1, std_max=0.5` |
| `track_lin_vel_x_lin` / `_y_lin` | `0.3` / `0.3` | `scale = 6.5` (x), `2.5` (y) |
| `directional_progress` | `1.0` | `max_progress_rate = 6.5`. `b1_gate5+` wraps with `progress_capped_at_command(margin=0.1)`. |
| `off_direction` | `-0.5` | `lateral_scale=0.5, dead_zone=0.1, max_rate=1.5` |
| `alive` | `+0.5` | Constant `1.0` per step to keep per-step total reward positive |
| `cot` | `-0.15` | `sum|tau*qd| / (22.91 * 9.81 * max(|cmd_x|, 0.5))` over all 16 joints |
| `leg_cot` | `-1.0` | Same normalized mechanical power over the 12 leg joints (`roll_scale=1.0, gait_scale=1.0` in B1) |
| `long_slip` | `-0.1` | `sum_i c_i * |v_hub_fwd,i - omega_i * 0.086|`, `roll_scale=0.2` in `b1_gate4..5`, raised to `1.0` in `b1_gate6` |
| `lin_vel_z` / `ang_vel_xy` | `-2.0` / `-0.05` | L2 vertical linear and roll/pitch angular velocity |
| `flat_orientation` / `base_height` | `-2.5` / `-5.0` | Terrain-relative orientation (`max_slope_deg=40`) and height vs `0.44049 m` |
| `joint_torques` / `joint_deviation_hip` | `-2e-5` / `-0.10` | Leg torque L2 and hip abduction deviation L1 |
| `action_rate` / `smoothness` | `-0.08` / `-0.04` | 1st- and 2nd-order action differences on `Pos_*` |
| `wheel_action_rate` / `_smoothness` | `-0.01` / `-0.005` | 1st- and 2nd-order action differences on `Vel_*` |
| `wheel_air_dwell` / `wheel_contact_cycles` | `-1.0` / `-0.005` | Grace `0.01 s`, ramp `0.04 s` (`relax_max=0.5`); touchdown rate |
| `soft_landing` / `ground_reaction_force_moving` | `-2e-3` / `-2e-5` | Impact force at touchdown / moving GRF excess above `100 N` |
| `joint_pos_penalty` / `stand_still` / `no_command_motion` | `-0.50` / `-0.5` / `-5e-3` | Leg deviation (`stand_still_scale=3.0`), resting pose, wheel spin at zero cmd |

*(Note: `b0_env_cfg.py` also defines `stage="G2"` with `G2_LADDER` up to `6.0 m/s` and `regime_mix` fading over `3.1..3.4 m/s`, which was inactive in `B1`.)*

### Curriculum & Command Sampling
1. **Speed Ladder (`tracking_gated_speed_levels`):** `B1_LADDER = (0.5, 1.0, 2.0, 3.0, 3.5)`, `floor_cap = 1.0`, `rel_err_threshold = 0.25`, `demote_rel_err = 0.40`, `survival_rate_threshold = 0.90`, `demote_survival_rate = 0.70`, `promote_consecutive = 2`, `demote_consecutive = 4`, `cooldown_steps = 300`. Certification uses **flat-column (`col == 0`) at-cap-lane environments** (`survival_from_certifying=True`, `min_survival_events=150`), and reverse range is capped at `-min(cap, 0.5)`.
2. **Driver-Shaped ACS Commands (`XTerraB0VelocityCommand`):**
   - `acs_delta = 1.0 m/s` around current `v_x` (`0` at reset), `resampling_time_range = (1.0, 2.0) s`.
   - Lanes: `10%` standing (`rel_standing_envs=0.10`), `20%` heading (`rel_heading_envs=0.20`), `25%` at-cap (`rel_atcap_envs=0.25`, `atcap_band_frac=0.15`, sampling `[0.85*cap, cap]`), plus `10%` standing-start dash lane (`dash_frac=0.10`, added in `b1_gate5`).
   - Lateral/yaw `y, z` re-drawn with `yz_redraw_prob = 0.25` and linearly shrunk from `±1.0` (`cmd_x <= 1.0`) to `y: ±0.3`, `yaw: ±0.6` (`cmd_x >= 2.0`). Off the flat column (`col != 0`), `cmd_x` is capped at `rough_cap_x = 3.0 m/s`.
3. **Terrain Curriculum (`terrain_levels_vel`):** `24 × 24 m` tiles (`20 × 10` generator with `curriculum=True`, `border_width=130.0 m`): `60%` `flat`, `30%` `random_rough` (`0.005–0.10 m`), `10%` `obstacles` (`0.02–0.10 m`, `40` obstacles/tile).
4. **Performance-Gated Disturbance Ramp (`disturbance_gate` + `event_param_ramp`):** Tracks flat-column non-timeout fall EMA (`alpha=0.002`), advancing `f ∈ [0, 1]` over `36,000` env steps (`1,500` iters × `24` steps) when `fall_share < 0.20`, holding in `[0.20, 0.35]`, and retreating when `fall_share > 0.35`. Scales `push_impulse` `force_y_max` `120 -> 300 N` (`sway_scale` `0.3 -> 1.0` in `b1_gate5`) and `base_inertia` COM offsets `(-0.025, 0.025) -> (-0.075, 0.075) m` (x/y) and `(-0.03, 0.10) -> (-0.03, 0.15) m` (z).

### Sim-to-Real & Terminations
- **Domain Randomization:** `base_inertia` (`alpha ∈ [-0.0735, 0.4856]` = `-1.1..+12.7 kg` on the `7.71 kg` trunk, `zero_frac=0.2`, `fixed_zero=False` on reset), `foot_friction` `(0.3, 1.2)` in `b1_gate4` → `(0.2, 1.2)` in `b1_gate5+`, encoder bias (`joint_pos` `biased: true`) + uniform sensor noise, `push_impulse` (`duration_s=0.1`, `cooldown=(3.0, 6.0) s`, `force_x_max=100 N`), plus in `b1_gate5+`: `motor_strength` `effort_limits` scaled `(0.85, 1.0)`, wheel delay `0–2` steps, and sinusoidal swaying-payload reaction (`m_p ~ U(0, 5) kg`, `a_p = 3 cm`, `f ~ U(0.5, 2) Hz`, up to `~24 N`).
- **Terminations:** `tilt` (`60°`), `self_contact` (`force_threshold = 5.0 N`), `base_contact` (`trunk_ground_touch`), `bad_root_state` (`max_lin_vel=12.0, max_ang_vel=20.0`), and in `b1_gate4` `leg_ground` (`leg_ground_touch` on hip/thigh/calf geoms — disabled by default in `dcd6893` / `b1_gate5` and moved to evaluation).

---

## 4. Relation to Research Papers

### Explicitly Listed Literature (`takeaways/`)
| Paper | Ideas Adopted | Ideas Modified or Rejected |
|---|---|---|
| **Lee et al. (2024)**, *Science Robotics*, `arXiv:2405.01792` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2405.01792_lee24_wheeled_legged_navigation_locomotion.md)) | **Benchmarking & passive-leg rolling:** Cited directly in `b0_env_cfg.py` (`leg_cot` comment) and `b0.py` (`cost_of_transport` docstring) for the finding that leg CoT while driving is `~0.01`. `B1` enforces this with `leg_cot` (`weight=-1.0`) and sets expectations against the `~79%` no-load ceiling (`0.79 × 3.87 = 3.06 m/s`; `B1` sustained `3.25 m/s` vs `40 rad/s × 0.086 = 3.44 m/s`). | **Teacher-student distillation rejected for `B1`:** Trained directly with asymmetric actor-critic (`360`-d proprioceptive actor, `414`-d privileged critic) rather than privileged teacher → student distillation. |
| **Shin et al. (2023/2024)**, *KAIST Hound*, `arXiv:2312.17507` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2312.17507_actuator_constrained_rl_hound.md)) | **MOR torque-speed clipping & speed-scaled tracking:** `dhav1w_constants.py` enforces linear BLDC torque-speed droop (`DcMotorActuatorCfg`), and `r1.py:speed_scaled` (used on `track_lin_vel_x` in `b0_env_cfg.py`) scales tracking reward by `1 + max(cmd_x, 0)/7.0` so speed-dependent penalties do not dominate at the top. | **Trot gait reward, 100+ Hz, & 25% continued episodes rejected:** Control rate is fixed at `50 Hz`; trot contact reward is unsuitable for rolling; `B1` uses `ACS` from standing rather than 25% episode-state continuation or 1 s fixed command ramps. |
| **Mittal et al. (2024)**, *Symmetry Considerations*, `arXiv:2403.04359` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2403.04359_symmetry_considerations_task_symmetric_policies.md)) | **Left-right mirror loss in `rsl_rl`:** `lr_mirror_augmentation` in `r1.py` implements the exact 6-frame term-major permutation/sign map (`FL↔FR`, `RL↔RR`, flipping `vy, wz, wx, gy`, hip joints, roll cmd), integrated via `symmetry_cfg` (`use_mirror_loss=True`, `mirror_loss_coeff=0.5` in `b1_gate4..5`, `1.0` in `b1_gate6`). | **Data augmentation rejected:** Even though Mittal et al. found augmentation outperformed mirror loss, `use_data_augmentation=False` was chosen because augmentation collapsed `R1` on an asymmetric donor (`b0_env_cfg.py` line 441). Front-back reflection is excluded (asymmetric front/rear leg geometry). |

### Additional Papers Cited in Code & Docs
- **Tao et al. (2026)**, *BlackPanther2*, `arXiv:2609.13289` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2609.13289_speed_limit_actuator_acs.md); cited in `r1.py` line 69): `XTerraAcsVelocityCommand` implements Eq. 8 **Adaptive Command Scheduling (ACS)** (`cmd_x = clip(v_now + U(-1, +1))`), plus the staged curriculum (`Stage I` rolling `B1` up to `3.5 m/s` before `Stage II` gait). Refined dq-voltage actuator modeling and VAE estimator were not adopted.
- **Fu et al. (2021)**, *Minimizing Energy Consumption*, `arXiv:2111.01674` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2111.01674_energy_minimization_emergent_gaits.md); cited in `b0.py` line 112): Inspired `cost_of_transport` normalized by commanded speed (`sum|τ·q̇| / (m g max(|cmd_x|, 0.5))`) and the `alive` bonus so energy/speed trade-off stays uniform across commands.
- **Chane-Sane et al. (2024)**, *CaT: Constraints as Terminations*, `arXiv:2403.18765` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2403.18765_cat_constraints_as_terminations.md); cited in `b0.py` line 241): Inspired `self_contact` hard termination (`force > 5 N`) and `leg_ground_termination` in `b1_gate4` (though probabilistic soft constraints were not used, and `leg_ground` as a hard training termination proved overly restrictive).
- **Rudin et al. (2021)**, *Massively Parallel RL*, `arXiv:2109.11978` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2109.11978_rudin_massively_parallel_rl.md); cited in `b0_env_cfg.py` line 216): Provides the `4096 × 24` PPO stack, `terrain_levels_vel`, and the yaw-tracking kernel insight (`std_max=0.5`).
- **Margolis & Agrawal (2022)**, *Walk These Ways*, `arXiv:2212.03238` ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2212.03238_walk_these_ways.md)): Cited in `b0_env_cfg.py` line 245 for `G2`'s `leg_ground` and `joint_limits` auxiliaries (not active in `B1`); its `r_task * exp(c * r_aux)` multiplicative composition was rejected to preserve `B1`/`G2` comparability.
- **Docs reading list ([wheel_legged_rl_research.md](file:///home/shiv/Desktop/code/xterra/xterra_old/docs/wheel_legged_rl_research.md)):** Also references Bjelonic et al. (`2010.06322`, leg-position + wheel-velocity action split), Chamorro et al. (`2402.06143`), Liu et al. (`2507.22345`), and Wang et al. (`2506.05516`).

---

## 5. Experiments, Results & Failure Modes

### A. Training Progression (`b1_gate4` → `b1_gate5` → `b1_gate6`)
1. **`b1_gate4` (`2026-11-07 17:27`, commit `73e88fe` / `a0882f2`, iters `1500–2999`, [b1_gate4_581450.log](file:///home/shiv/Desktop/code/xterra/hpc_results/train_logs/b1_gate4_581450.log), [training_curves.csv](file:///home/shiv/Desktop/code/xterra/training_curves/training_curves.csv)):**
   - Resumed from `b1_gate2` `model_1500.pt`. Speed ladder held at `speed_cap_x = 3.5 m/s` (`level_idx = 4`) across virtually the entire run (`1487/1500` iters).
   - At the submitted checkpoint **`model_2700.pt`** (`total steps = 118,063,104`, `13,551 steps/s`): `mean_reward = 38.75`, `mean_episode_length = 722.28` (`14.45 s`), `speed_levels/fwd_vel_mean = 2.1934 m/s`, `wheel_vel_mean = 27.3414 rad/s`, `relerr_ema_x = 0.1170` (`0.1298` saved in ckpt `xt_curriculum`), `surv_ema = 0.9275`, `mean_symmetry_loss = 0.0123`, `learning_rate = 7.59e-05`, `terrain_levels/mean = 12.54` (`max = 19.0`), `action std min/med/max = 0.44 / 0.52 / 1.00` (mean `0.62`; wheels clamped at `0.994–0.999`, legs `0.437–0.546`).
   - **Failure mode — `leg_ground` termination froze `dist_gate`:** `leg_ground` terminated `3.4583` episodes/iter at it `2700` (vs `0.0833` `tilt`, `0.0` `self_contact`), holding `dist_gate/fall_share = 0.6300` (`> 0.35` retreat threshold) and pinning `dist_gate/f = 0.0000`, `push_ramp/force_y_max = 120.0 N`, and `com_ramp` at `±2.5 cm` / `-3..+10 cm` for all 1,500 iterations.
2. **Submission Evaluation (`model_2700.pt` via `eval_battery.py` / `eval_hs_dhav1w.sh`, [MODEL_CARD.md](file:///home/shiv/Desktop/code/xterra/xterra_old/submission/MODEL_CARD.md)):**
   - **Sustained flat speed:** **`3.25 m/s`** (`0` falls up to `5 m/s` commands; declared `lin_vel_x = [-0.5, 3.3]`).
   - **100 m dash (standing start):** **`31.3 s`**, holds a straight line.
   - **PS Robustness:** `16/16` clean on `10 kg` at all 8 COM corners (`±7 cm`, `0 / +14 cm`, `3.1–3.2 m/s`); all `250 N × 0.1 s` pushes with `10 kg` survived (standing, `2 m/s`, full speed); friction `0.2–1.0` full speed; uneven terrain up to `10 cm` (`0` falls); swinging payload & `85%` motor torque (`0` falls); yaw at full speed (`±0.5 rad/s` cmd → `~0.4 rad/s`); zero command (`10 s` → `5 mm` drift).
   - **Known limitations:** Unloaded `250 N` push while standing **falls** (unloaded pushes while moving survive with brief leg-on-leg contact); lateral commands & yaw-in-place not tracked; mid-speed commands overshoot (`2.0 → 2.40 m/s`, `2.5 → 3.25 m/s` due to uncapped `directional_progress`); reverse `< -1 m/s` not tracked; base-pose commands ignored.
3. **`b1_gate5` (`2026-11-07 20:49`, `15069db`, iters `3000–4498`) & `b1_gate6` (`2026-11-07 23:23`, `dbf4457`, iters `4000–5499`):**
   - `b1_gate5` removed `leg_ground` termination (`XT_LEG_GROUND_TERM=0`), added `progress_capped_at_command`, `dash_frac=0.10`, `motor_strength (0.85, 1.0)`, `friction (0.2, 1.2)`, wheel delay `0–2` steps, and `sway_scale (0.3, 1.0)`. Removing `leg_ground` unblocked `dist_gate/f`, which reached `0.67` (`b0.py` line 540).
   - **Failure mode in `b1_gate5` (`model_4498.pt`):** As documented in `b0_env_cfg.py` (`dcd6893`), `k = 0.4` on `track_lin_vel_x` forgave `0.13 m/s` at top speed (`3.24 -> 3.11 m/s` traded for stability at `~1–2%` reward), and `long_slip` at `roll_scale = 0.2` let longitudinal slip rise from `0.10` to `0.18 m/s`.
   - `b1_gate6` resumed from `b1_gate5` `model_4000.pt` with `XT_TRACK_K = 0.25`, `XT_ROLL_SLIP = 1.0`, `mirror_loss_coeff = 1.0`, `hi_cmd = 3.3` (`relerr_ema_x = 0.1343`, `surv_ema = 0.9101` at `model_5499.pt`), though `model_2700.pt` remained the `3.25 m/s` rolling baseline submission.

### B. Barebones 432-Run Limit Battery ([bb_eval](file:///home/shiv/Desktop/code/xterra/hpc_results/bb_eval))
- Evaluated xTerra's starter policy (`346c1db`, declared `lin_vel_x = [-1.0, 0.5]`, `lin_vel_y = [-0.5, 0.5]`, `ang_vel_z = [-0.5, 0.5]`) across `432` runs ([REPORT.md](file:///home/shiv/Desktop/code/xterra/hpc_results/bb_eval/REPORT.md), [barebones_insights.html](file:///home/shiv/Desktop/code/xterra/hpc_results/bb_eval/barebones_insights.html)): `365/432` passed (`62` fell, `5` self-collision only).
- **Key findings for hidden evaluation:** Starter scored `0.51 m/s` on the leaderboard despite holding `0.974 m/s` at `cmd 1.0` and `1.878 m/s` at `cmd 2.25` (falling at `2.5+`), proving hidden eval only commands up to `deploy.yaml`'s declared max (`0.5`) and grades steady speed (`vx` after `2.5 s` was `0.498 m/s`, not `0.661` peak). It survived up to `300 N` standing / `400 N` moving lateral pushes (`0.1 s`), `30 kg` payloads, `μ = 0.05`, `20 cm` uneven terrain, and `0.5 m` drops (`0.5 m/s`), while failing `yaw+` self-collision at `+1.75 rad/s` (front-left thigh vs trunk).
- *(Note: [compare_bb_m2700.md](file:///home/shiv/Desktop/code/xterra/hpc_results/compare_bb_m2700.md) shows `0/432` with `432 missing` for `model_2700` because `hpc_results/bb_eval_m2700` was not populated in this workspace.)*

### C. Hand-Coded Stride Probe ([stride_probe_wheels_only](file:///home/shiv/Desktop/code/xterra/hpc_results/stride_probe_wheels_only))
- Ran `StrideCPG` across `684` rollouts (`336` unique grid settings + `6` rolling-only controls × `2` timesteps `dt ∈ {0.0005, 0.005}`, [sweep.csv](file:///home/shiv/Desktop/code/xterra/hpc_results/stride_probe_wheels_only/sweep.csv), [best.json](file:///home/shiv/Desktop/code/xterra/hpc_results/stride_probe_wheels_only/best.json)).
- **Verdict: `FAIL`** (pass threshold `> 3.6 m/s` over 5 s with `0` falls, `0` self-collisions, and `leg_ground == 0` at every `dt`).
- **Exact numbers:** Best valid stride reached **`2.952 m/s`** at `dt = 0.005` (`2.993 m/s` at `dt = 0.0005`) with `freq=3.0, amp=0.5, omega_stance=45.0, duty=0.5, knee_lift=0.3` (`wheel_speed_mean ≈ 36.5 rad/s`, `thigh_tau_peak_frac ≈ 0.75`), vs **`2.679–2.684 m/s`** for rolling-only at `omega=45.0`. Across the `672` non-control rollouts, **`471`** had non-wheel ground contacts (`leg_ground > 0`), **`95`** self-collided, and **`38`** fell—confirming that naive open-loop trot CPGs lose wheel speed or scrape calves without exceeding `B1`'s `3.25 m/s` learned rolling speed.

---

## 6. Key Takeaways & Transition to Next Stage

- **What carried forward directly to Stage 2 (`BG2`, `bg2_full` → `bg2_sc`):**
  - `b1_gate4` **`model_2700.pt`** served as the Stage 1 warm-start donor for `bg2_full` (`plot_curves.py`, `sub_sc2499/MODEL_CARD.md`).
  - `b1_gate5..6` fixes carried forward: `XT_MIRROR_COEF=1.0`, `XT_TRACK_K=0.25`, `progress_capped_at_command`, `dash_frac`, `leg_ground` checked in evaluation rather than as a training termination, `motor_strength`, `delay_max_lag=2`, and `disturbance_gate` / `push_impulse`.
- **What changed or was rejected next:**
  - Pure rolling (`B0-B1`) hits a hard physical wall at `3.25 m/s` (`~94.5%` of `40 × 0.086 = 3.44 m/s`) under full PS disturbances; unloaded standing `250 N` push survival still needed improvement.
  - Because `stride_probe_wheels_only` failed (`2.95 m/s`) and `B0-G2` lacked an incentive to push past `3.44 m/s` without first restricting wheel speed during training, the next stage (`BG2` on `approach/rolling`) introduced a **training-only wheel-cap curriculum** (`wheel_cap/cap_rad_s` → `45`), one-time fall penalty, and `sim_dt=0.01` / `decimation=2` (`50 Hz`) settings.
