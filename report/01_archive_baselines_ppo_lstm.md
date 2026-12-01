# #01 — Archive Baselines: PPO MLP vs LSTM vs Symmetric Critic & First Curriculum Breakthrough

- **Chronological Order:** `#01`
- **Date Window:** `2026-11-01` to `2026-11-05` (observed file/run timestamps in `archive/` span `2026-11-03` to `2026-11-05`)
- **Git Branch / Commits:** Workspace `/home/shiv/Desktop/code/xterra` is not a git repository (`git log --all` exited with status 128: `not a git repository`). No branch or commit hashes exist in the archive; code evolution between the unmodified baseline and the modified (`XT_V2=1`) runs is preserved in [archive/modified-runs/code_changes/](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes) and [archive/experimental/v2/dhav-baselines-task_v1_original.zip](file:///home/shiv/Desktop/code/xterra/archive/experimental/v2/dhav-baselines-task_v1_original.zip).
- **Target Folders Covered:**
  - [archive/dhav-baselines-task](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task) — Starter xTerra task (`xterra_loco/`), evaluator (`scripts/`), and `baselines/` framework (PPO, LSTM, MLP history, `curriculum_v2.py`, `env.py`, `normalizer.py`, `export.py`).
  - [archive/Shivansh](file:///home/shiv/Desktop/code/xterra/archive/Shivansh) — Unmodified Phase-1 baseline runs (`ppo_mlp_h6_priv_s0_1103-0959`, `ppo_lstm_h1_priv_s0_1103-1135`, `ppo_mlp_h6_sym_s0_1103-1504`), `run4_extra/run4.log`, `checks/*.json`, `results.csv`, and `report.md` / `report.pdf`.
  - [archive/run3](file:///home/shiv/Desktop/code/xterra/archive/run3) — Full checkpoint/eval artifacts for unmodified Run 3 (`ppo_mlp_h6_sym_s0_1103-1504`) plus aborted Run 4 stub (`ppo_mlp_h1_priv_s0_1103-1611`, 5 iterations).
  - [archive/run4](file:///home/shiv/Desktop/code/xterra/archive/run4) — Training log and `results.csv` for unmodified Run 4 (`ppo_mlp_h1_priv_s0_1103-1616`, 1500 iterations).
  - [archive/v2_lstm](file:///home/shiv/Desktop/code/xterra/archive/v2_lstm) — First intermediate `XT_V2=1` Kaggle run (`v2_lstm`, `2026-11-03`), its `notebook58b1f06a4c.log`, `metrics.csv`, and evaluations.
  - [archive/v3_run1_mlp_h6](file:///home/shiv/Desktop/code/xterra/archive/v3_run1_mlp_h6), [archive/v3_run2_lstm](file:///home/shiv/Desktop/code/xterra/archive/v3_run2_lstm), [archive/v3_run3_mlp_sym](file:///home/shiv/Desktop/code/xterra/archive/v3_run3_mlp_sym) — Refined `XT_V2=1` runs (`2026-11-04`, 4096 envs × 2000 iterations) with checkpoints, `metrics.csv`, `eval/`, `eval_fast/`, and `deploy.yaml`.
  - [archive/modified-runs](file:///home/shiv/Desktop/code/xterra/archive/modified-runs) — Consolidated `v3` report (`report.md`, `report.pdf`, `summary.md`), `results.csv`, `code_changes/` diffs, `checks/`, figures, and 18 evaluator videos.
  - [archive/experimental](file:///home/shiv/Desktop/code/xterra/archive/experimental) — `STUDY_NOTES.md`, `checks.log`, `tests/` (20 PPO/LSTM tests + 9 `curriculum_v2` tests), and `v2/` diagnostic scripts (`physics_check.py`, `reward_compare.py`, `overspeed_compare.py`, `stuck_check.py`, `policy_reward.py`).
  - [archive/task_study](file:///home/shiv/Desktop/code/xterra/archive/task_study) — Codebase study notes (`01_big_picture.md`–`09_glossary.md`, `README.md`) documenting the Colab runbook, architecture, and unmodified Run 1–4 diagnostics.
  - [archive/videos](file:///home/shiv/Desktop/code/xterra/archive/videos) — 10 MP4 demo clips comparing unmodified Run 1 / Run 2 LSTM against early `v2` (`demo_v2_*`) behavior.

---

## 1. Goal & Motivation

The initial goal of implementation `#01` was to build and verify a clean PPO baseline and a stateful LSTM memory encoder inside the [baselines](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines) plugin framework on xTerra's wheeled-quadruped task (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`), and compare four required/requested configurations on Tesla T4 GPUs (Google Colab / Kaggle):

1. **Run 1 (Anchor):** PPO + stateless MLP over 6-frame history (`--encoder mlp`), privileged critic.
2. **Run 2 (Memory):** PPO + stateful LSTM over 1-frame input (`--encoder lstm`), privileged critic.
3. **Run 3 (Critic Information):** PPO + stateless MLP over 6-frame history with symmetric critic (`--encoder mlp --symmetric-critic`).
4. **Run 4 (Instantaneous Input):** PPO + stateless MLP over 1-frame input (`--encoder mlp --history 1`), privileged critic, testing instantaneous vs. time-series proprioception.

Although all four unmodified runs converged on their training objective in 1500 iterations (`36.86M` steps), evaluation and TensorBoard inspection ([08_findings_and_report.md](file:///home/shiv/Desktop/code/xterra/archive/task_study/08_findings_and_report.md), [modified-runs/report.md](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/report.md)) uncovered two severe structural failures in the unmodified task:

1. **The `0.5 m/s` Rudin Terrain-Level Speed Deadlock:** In [curriculums.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py#L13-L45), `speed_from_terrain_level` computes the fleet-wide forward speed cap as `0.5 + (x_max - 0.5) * mean_level / 19`. However, `terrain_levels_vel` only promotes an environment when it covers more than half the tile length (`> 12.0 m` on `24.0 m` tiles). At the starting cap of `0.5 m/s`, a full `14.0 s` episode covers at most `7.0 m` in a straight line (and twist commands resample every `7.0 s`). Consequently, `terrain_levels/mean` remained `0.0` and `speed_cap_x` stayed pinned at `0.5 m/s` for all 1500 iterations in all four unmodified runs.
2. **Untrained Lateral and Yaw Axes:** All four unmodified runs ignored lateral (`vy`) and yaw (`wz`) commands, yielding `eval_vy_err = 0.857 m/s` and `eval_yaw_err = 1.109–1.111 rad/s` (error/command ratio `≈ 1.0`). Diagnostic scripts in [archive/experimental/v2/](file:///home/shiv/Desktop/code/xterra/archive/experimental/v2) established that the wheels *can* physically turn the robot (`physics_check.py`), but two reward issues prevented learning (`reward_compare.py`):
   - `track_ang_vel_z` used `k=0.4`, `std_min=0.1`, `std_max=0.25`, paying `exp(-(1.0/0.25)^2) = exp(-16) ≈ 1.1e-7` at `1 rad/s` for not turning (effectively zero gradient).
   - At `weight=1.0`, standing still out-earned turning because `wheel_contact_cycles` and `soft_landing` charged heavy touchdown/bounce penalties during turning maneuvers.

An intermediate modified Kaggle run, [archive/v2_lstm](file:///home/shiv/Desktop/code/xterra/archive/v2_lstm) (`2000` iterations, `4096` envs, `2026-11-03`), then exposed three additional failure modes in the first v2 prototype ([curriculum_v2.py](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/curriculum_v2.py), [env.py.diff](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/env.py.diff)):
- **Un-gated terrain promotion:** Promoting environments purely on survival/tracking drove mean terrain level from `3` to `7` (`6.98` in iterations `201–400`), spiking falls from `~7%` to `>40%` (`0.54` in iterations `401–600`) and stalling `speed_cap_x` at `1.20 m/s`.
- **Zeroed lateral command range (`ObsNormalizer` division blow-up):** Setting `lin_vel_y` range to zero gave zero training variance on that input channel; `ObsNormalizer` divided test-time sideways commands by `sqrt(1e-8) = 1e-4` and clamped to `+10`, causing `v2_lstm` to sprint forward at `3.18 m/s` whenever given a positive `vy` command (`+0.5`, `+1.0`, `+1.5 m/s`).
- **Uncapped `directional_progress` overspeed:** Paying uncapped progress taught `v2_lstm` to drive at `3.15–3.20 m/s` even when commanded `0.5 m/s` (`cmd 0.5 -> vx 3.152 m/s`).

Refining these fixes into `XT_V2=1` (`v3`) enabled the second batch of runs (`v3_run1_mlp_h6`, `v3_run2_lstm`, `v3_run3_mlp_sym`), unlocking `2.92–3.11 m/s` in the official evaluator (`3.17 m/s` in extended sweeps) and responsive yaw control (`1.82 rad/s`).

---

## 2. Architecture, Observation/Action Space & Training Setup

### Observation Space
Defined in [env_cfgs.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L203-L284), [phase1_env_cfg.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L416-L452), and [baselines/env.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/env.py#L103-L146):

- **One-step actor frame (`60` dims):**
  1. `velocity_commands` (`3` dims): `[vx, vy, wz]`
  2. `base_ang_vel` (`3` dims): IMU angular velocity, `scale=0.25`, noise `U(-0.2, 0.2)`
  3. `projected_gravity` (`3` dims): IMU gravity vector, noise `U(-0.05, 0.05)`
  4. `joint_pos` (`16` dims): `joint_pos_rel_without_wheel` (relative to `default_joint_pos`, wheel columns zeroed, encoder calibration `biased=True`), noise `U(-0.01, 0.01)`
  5. `joint_vel` (`16` dims): relative joint velocities, `scale=0.05`, noise `U(-0.5, 0.5)`
  6. `actions` (`16` dims): previous bounded action
  7. `pose_commands` (`3` dims): `[height_dev, pitch, roll]`
- **Actor stacking:** Term-major, oldest-first (`[term1 x H][term2 x H]...`), clipped per-term to `[-100, 100]`.
  - `H = 6` (`mlp` anchor and `mlp --symmetric-critic`): `360` dims (`0.12 s` window at `50 Hz`).
  - `H = 1` (`lstm` and `mlp --history 1`): `60` dims.
- **Privileged critic observation (`414` dims, noise-free, unbiased):**
  - `[0:60]` newest actor frame (noise-free, unbiased `joint_pos`), `[60:63]` `base_lin_vel * 2.0`, `[63:250]` `height_scan` (`187` rays), `[250:270]` wheel air time (`4`) + contact flag (`4`) + contact forces (`12`), `[270:414]` `foot_terrain_history` (`3×3` patch per wheel × `4` frames).
  - Under `--symmetric-critic`, `PPO.critic_obs_key = "actor"`, feeding the `360`-dim noisy/biased actor observation to the critic.
- **Observation normalization:** `ObsNormalizer` ([normalizer.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/normalizer.py)) tracks running mean/variance (`clip=10.0`, `eps=1e-8`, initial `count=1e-4`). It stays frozen during rollout collection and PPO updates, absorbs the rollout afterwards (keeping `ratio = 1.0` at update start), and is baked into the TorchScript export ([export.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/export.py)).

### Action Space & Network Architecture
- **Action vector (`16` dims):** Interleaved per leg in hardware/deploy order `FL, FR, RL, RR` × `[hip, thigh, calf, wheel]` (`_assert_dhav1w_deploy_contract` in [rl_cfg.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py#L29-L60)):
  - Legs (`12` dims): `JointPositionActionCfg` with `use_default_offset=True`, scales `0.125` (hip), `0.25` (thigh, calf).
  - Wheels (`4` dims): `JointVelocityActionCfg` with `scale=5.0`, clipped in velocity target space to `±45.0 rad/s`.
  - Raw policy output clipped by `RslRlVecEnvWrapper` to `±100.0`.
- **Policy & Critic Networks** ([ppo.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/algos/ppo.py#L72-L88), [mlp_history.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/encoders/mlp_history.py), [lstm.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/encoders/lstm.py), [nets.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/nets.py)):
  - **MLP Actor (`H=6` or `H=1`):** `obs -> ObsNormalizer -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> μ (16)` (`MLPHistory` provides `512 -> 256` with ELU; `PPO.head` provides `128 -> 16`). Final layer initialized with `orthogonal_(gain=0.01)` and zero bias to start near nominal stance.
  - **LSTM Actor (`H=1`):** `obs (60) -> ObsNormalizer -> 256 (ELU) -> LSTMCell(256, 256) -> 256 (ELU) -> 128 (ELU) -> μ (16)`. Forget-gate bias (`bias_ih[256:512]`) initialized to `1.0`, remaining biases `0.0`. Hidden state `(h, c)` packed as `(B, 512)`.
  - **Critic (feed-forward in all runs, not exported):** `obs (414 or 360) -> ObsNormalizer -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> V (1)`.
  - **Gaussian Exploration:** `N(μ, σ²)` with 16 linear-space `nn.Parameter` `std` entries (`init_std=1.0`), projected post-step into `[1e-6, 4.0]` (`self.std.data.clamp_(1e-6, 4.0)`). Unlike an in-graph distribution clamp, post-step projection allows `σ` to recover downward if it hits `4.0` (which corresponds to `3σ = 12`, the wheel action saturation point).

### RL / PPO Settings & Compute Budget
Implemented in [ppo.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/algos/ppo.py) matching [rl_cfg.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py#L73-L86):

| Parameter | Unmodified (Runs 1–4) | Modified (`v2_lstm`, `v3_run1..3`) |
|---|---|---|
| Hardware | Tesla T4 (Colab) | Tesla T4 (Kaggle / Colab) |
| Envs × Steps / iter | `1024 × 24 = 24,576` | `4096 × 24 = 98,304` |
| Iterations / Total steps | `1500` / `36,864,000` | `2000` / `196,608,000` (`5.33×`) |
| Seed / Warm-start | `0` / None | `0` / None |
| Epochs / Minibatches | `5` / `8` | `5` / `8` |
| `γ` / `λ` / `clip` | `0.99` / `0.95` / `0.2` | `0.99` / `0.95` / `0.2` |
| `value_coef` / `entropy_coef` | `1.0` / `0.01` | `1.0` / `0.01` |
| LR schedule | `1e-3`, adaptive KL (`0.01`, `×/÷1.5`, `[1e-5, 1e-2]`) | Same |
| Grad clip | Separate `max_grad_norm=1.0` on actor & critic | Same |
| Time-outs | Bootstrap `rew += γ * V(s) * time_outs` | Same |
| LSTM BPTT | Whole-env `24`-step sequences, `hidden *= (1 - done)` | Same |
| Non-finite guard | Raises `RuntimeError` before normalizer update | Same |

### Physics & Actuator Model
From [dhav1w_constants.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py) and [deploy.yaml](file:///home/shiv/Desktop/code/xterra/archive/v3_run3_mlp_sym/params/deploy.yaml) (`dhav1w_constants.py` is unchanged across unmodified and modified runs):
- **Robot:** DHAV-1W (`22.914 kg` nominal mass, `0.086 m` wheel radius, nominal stance height `0.44049 m`, `INIT_STATE` hip `0.0`, thigh `0.65`/`0.87`, calf `-1.44`/`-1.37528` rad).
- **Simulation:** `sim_dt = 0.005 s`, `decimation = 4`, control `50 Hz` (`policy_dt = 0.02 s`), episode length `14.0 s` (`700` steps), twist command resample `(7.0, 7.0) s`.
- **Actuators (`DcMotorActuatorCfg` linear BLDC droop):**
  - Hip & thigh: `stiffness=40.0`, `damping=1.0`, `effort_limit=saturation_effort=40.0 N·m`, `velocity_limit=19.0315 rad/s`, `armature=0.013841`.
  - Knee (`calf`): `stiffness=40.0`, `damping=1.0`, `effort_limit=saturation_effort=80.0 N·m`, `velocity_limit=9.51575 rad/s`, `armature=0.013841`.
  - Leg actuation delay (`delayed=True` in training): `1–4` physics steps (`5–20 ms`), `delay_update_period=0`.
  - Wheels: `stiffness=0.0`, `damping=0.5`, `effort_limit=saturation_effort=14.0 N·m`, `velocity_limit=45.0 rad/s` (no-load intercept), `armature=0.01`. Passive wheel `frictionloss=0.2` and derived `WHEEL_JOINT_DAMPING ≈ 0.0339` cap steady free-spin wheel speed at `WHEEL_MAX_SPEED = 40.0 rad/s`, setting the pure rolling ceiling at `40.0 × 0.086 = 3.44 m/s`.

---

## 3. Reward, Curriculum & Sim-to-Real Design

### Reward Structure (26 Official Terms → 24 Modified Terms)
The official Phase-1 reward table ([phase1_env_cfg.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L154-L346)) uses `26` terms, with tracking kernels `exp(-e² / std²)` where `std = clip(k * |cmd|, std_min, std_max)` ([rewards.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L232-L428)). Modified runs (`XT_V2=1`, [env.py.diff](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/env.py.diff)) kept `24` terms and changed the following:

| Term / Setting | Unmodified (`v1`) | Modified (`v3`, `XT_V2=1`) | Rationale |
|---|---|---|---|
| `lin_vel_x` command cap (`x_max`) | `3.4 m/s` (locked at `0.5` by terrain) | `5.0 m/s` (reverse stays `-2.0 m/s`) | Allow curriculum past `3.44 m/s` wheel ceiling |
| `track_lin_vel_x` (`w=1.0`, `k=0.4`) | `std_max = 0.4 × 3.4 = 1.36` | `std_max = 0.4 × 5.0 = 2.0` | Keep exponential gradient alive at high speed |
| `track_avg_lin_vel_xy` (`w=0.5`, `k=0.4`) | `std_max = 0.27 × 3.4 = 0.918` | `std_max = 0.27 × 5.0 = 1.35` | Keep 1 s EMA velocity tracking scaled to cap |
| `track_ang_vel_z` | `w=1.0`, `k=0.4`, `std ∈ [0.1, 0.25]` | `w=2.5`, `k=1.0`, `std ∈ [0.25, 1.0]` | Fix `1e-7` gradient at `1 rad/s`; out-earn standing |
| `wheel_contact_cycles` (`w=-0.005`) | Active | **Removed** | Largest penalty against turning in scripted check |
| `soft_landing` (`w=-0.002`) | Active | **Removed** | Absent in Go2W/FLORES; penalized turning |
| `directional_progress` (`w=1.0`) | `max_progress_rate = 3.4` (uncapped vs cmd) | `command_capped_progress`: `min(rate, 1.1 * ||cmd_xy||)` | Prevent `v2_lstm` overspeed exploit (`3.2` on `0.5` cmd) |
| `lin_vel_y` command range | `(-1.0, 1.0) m/s` | `(-0.5, 0.5) m/s` | Keep reachable; avoid `v2_lstm` zero-range normalizer blow-up |

Smoothness and posture penalties (`action_rate` `-0.08`, `smoothness` `-0.04`, `wheel_action_rate` `-0.01`, `wheel_action_smoothness` `-0.005`, `joint_torques` `-2e-5` legs only, `flat_orientation` `-2.5`, `base_height` `-5.0`, `joint_deviation_hip` `-0.10`, `joint_pos_penalty` `-0.50`, `stand_still` `-0.5`, `no_command_motion` `-5e-3`, `off_direction` `-0.5`, `wheel_air_dwell` `-1.0`, `ground_reaction_force_moving` `-2e-5`) remained unchanged.

### Curriculum Redesign ([curriculum_v2.py](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/curriculum_v2.py))
- **Unmodified:** `terrain_levels_vel` (promote on `distance > 12 m`) coupled to `speed_from_terrain_level` (`cap = 0.5 + 2.9 * mean_level / 19`). Deadlocked at `level = 0.0`, `cap = 0.5 m/s`.
- **Modified (`XT_V2=1`):** Decoupled two-ladder curriculum:
  1. `tracked_terrain_levels`: Promotes an env if it survives to time-out (`time_outs`) and satisfies `err < 0.5 * mag` across `band_x` + `lo_x` (`MAX_PROMOTE_ERR = 0.5`); demotes on fall (`terminated`). Fleet promotion pauses whenever the rolling fall-rate EMA exceeds `PROMOTE_MAX_FALLS = 0.12` (`FALL_EMA_RATE = 1.0`), preventing the `v2_lstm` level `3→7` fall explosion (`>40%`).
  2. `tracked_speed_cap`: Starts at `0.5 m/s` (`[-0.5, 0.5]`) and raises `cap` monotonically by `+0.1 m/s` per `1 × num_envs` finished episodes (`WINDOW_FLEETS = 1`) when high-band x error `< 0.25` (`SPEED_MAX_ERR`), low-band x error `<= 0.35` (`SPEED_MAX_ERR_LOW`), and window fall rate `< 0.20` (`SPEED_MAX_FALLS`). Reverse command bound saturates at `X_REVERSE_MAX = 2.0 m/s`.

### Sim-to-Real & Evaluation Fixes
- **Domain Randomization & Terrain** ([baselines/env.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/baselines/env.py#L50-L102)): Moderate wheel friction `U(0.3, 1.2)` (startup), official payload `alpha ∈ (-0.0735, 0.4309)` (`6.80–18.65 kg` trunk, `-1.1` to `+10.8 kg`, `20%` pinned nominal, COM z `-0.03/+0.10 m`, global `4–6 s` resample), `1–4` step leg delay, encoder bias `±0.015 rad`, terrain mix (`flat` `0.20`, `random_rough` `0.30` up to `0.10 m`, `25°` ascending/descending pyramid slopes `0.15` each) with `drop2m` removed. Push velocity impulses (`±0.6 m/s` x/y, `±0.4` z, `±0.52 rad/s` roll/pitch, `±1.0 rad/s` yaw) kept identical magnitude, with interval relaxed from `(1.0, 3.0) s` to `(3.0, 6.0) s` in `v3`.
- **Stateful Export & Evaluator Reset Fix** ([export.py.diff](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/export.py.diff), [eval_policy_dhav1w.py.diff](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/eval_policy_dhav1w.py.diff)): Added `h2.detach()` when storing `self.hidden` in `DeterministicPolicy` and called `rt.policy.reset()` at the start of every rollout in `eval_policy_dhav1w.py` to stop LSTM hidden state from leaking across evaluation commands.

---

## 4. Relation to Research Papers

| Literature Source | Ideas Adopted / Mapped | Ideas Modified or Rejected & Why |
|---|---|---|
| **Rudin et al. (2021)**, *Learning to Walk in Minutes* (`2109.11978`, [takeaway](file:///home/shiv/Desktop/code/xterra/takeaways/2109.11978_rudin_massively_parallel_rl.md)) | `24`-step rollouts (`0.48 s`), `4096` envs (`98,304` batch in v2/v3), `5` epochs / `8` minibatches, KL-adaptive LR (`desired_kl=0.01`, `×/÷1.5`), separate actor/critic gradient clipping, time-out value bootstrapping (`rew += γV(s)` on `time_outs`), loop-back above top terrain level (`level 20`). | **Rejected distance-based terrain promotion + speed coupling:** Rudin's `distance > tile/2` rule caused the `0.5 m/s` deadlock on `24 m` tiles; replaced by survival+tracking promotion in `curriculum_v2.py`. **Modified push interval:** Rudin pushes every `10 s`; xTerra's `1–3 s` was relaxed to `3–6 s` in `v3`. |
| **Lee et al. (2020)**, *Learning Quadrupedal Locomotion over Challenging Terrain* (`2010.11251`, [takeaway](file:///home/shiv/Desktop/code/xterra/takeaways/2010.11251_lee20_challenging_terrain.md)) | Blind proprioceptive locomotion requiring temporal history to infer contact/slip; justifies `H=6` (`0.12 s`) MLP window and stateful LSTM (`H=1`). Explains why end-to-end RL of a proprioceptive memory policy learns slower than a short-window MLP (confirmed in Run 2 vs Run 1/4). | **Replaced two-stage teacher-student + TCN:** Privileged terrain/velocity/contact info (`414` dims) goes directly to an asymmetric PPO critic (one-stage), avoiding Stage-2 distillation and matching the baseline task constraint (`H=1` LSTM vs `H=6` MLP). |
| **Mittal et al. (2024)**, *Symmetry Considerations for Learning Task Symmetric Robot Policies* (`2403.04359`, [takeaway](file:///home/shiv/Desktop/code/xterra/takeaways/2403.04359_symmetry_considerations_task_symmetric_policies.md)) | Diagnostic explanation for the left/right turning imbalance observed across baselines (e.g., `v3_run3_mlp_sym` tracks `+2.0 rad/s` at `+1.820` vs `-2.0 rad/s` at `-1.007`; `v3_run2_lstm` `+2.0` at `+1.294` vs `-2.0` falling at `+0.104`). | **Not yet implemented in `#01`:** Neither symmetry data augmentation nor mirror loss was included in `baselines/algos/ppo.py`, flagging it as an immediate follow-up lever. |
| **Lee et al. (2024)**, *Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots* (`2405.01792`, [takeaway](file:///home/shiv/Desktop/code/xterra/takeaways/2405.01792_lee24_wheeled_legged_navigation_locomotion.md)) | Primary wheeled-legged speed benchmark (`5.0 m/s` peak on flat = `79%` of `6.3 m/s` no-load limit; low leg effort while driving) and emergent gait without CPG/gait clocks. | **Benchmarks DHAV-1W rolling ceiling:** `0.79 × 3.87 ≈ 3.06 m/s` (`3.11–3.17 m/s` reached in `v3_run2`/`v3_run3`, `90–92%` of the `3.44 m/s` `WHEEL_MAX_SPEED` limit). Exceeding `3.44 m/s` requires leg-assisted propulsion beyond `#01`'s wheel-driven behavior. |
| **Bjelonic et al. (2019, 2021)** (`1809.03557`, `2010.06322`) | Leg-position + wheel-velocity hybrid action split and driving CoT benchmark (cited in [Shivansh/report.md](file:///home/shiv/Desktop/code/xterra/archive/Shivansh/report.md), [wheel_legged_rl_research.md](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/docs/wheel_legged_rl_research.md)). | Pure MPC/trajectory optimization not used; policy learns wheel-dominant rolling (`CoT 0.338–0.345` at `1.5 m/s` in `v3_run2/3`) via model-free PPO. |
| **Fu et al. (2021)** (`2111.01674`), **Ji et al. (2022)** (`2202.05481`), **FLORES** (`2507.22345`), **Wang et al. (2025)** (`2506.05516`), **unitree_rl_lab** | Cited in [STUDY_NOTES.md](file:///home/shiv/Desktop/code/xterra/archive/experimental/STUDY_NOTES.md), [env.py.diff](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/code_changes/env.py.diff), and [wheel_legged_rl_research.md](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/docs/wheel_legged_rl_research.md). Guided removal of `wheel_contact_cycles` and `soft_landing` (absent in Go2W/FLORES), explained `36.9M–196.6M` budget vs `800M` (Ji 2022), and motivated caution on LSTM vs short-history MLP. | Explicit velocity estimator (Ji 2022 / HIM) and energy-only gait shaping (Fu 2021) were deferred to later stages to preserve the baseline framework contract. |

---

## 5. Experiments, Results & Failure Modes

### Verification & Unit Tests
- **`check.py` (7/7 checks):** Passed for `ppo_mlp_h6_priv`, `ppo_lstm_h1_priv`, `ppo_mlp_h6_sym`, and `ppo_mlp_h1_priv` ([checks.log](file:///home/shiv/Desktop/code/xterra/archive/experimental/checks.log), [Shivansh/checks/](file:///home/shiv/Desktop/code/xterra/archive/Shivansh/checks), [modified-runs/checks/](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/checks)), verifying shape/contract (`T1`), determinism (`T2`), finite losses (`T3`), state-dict resume (`T4`), TorchScript parity within `≤ 1.2e-7` (`T5`), hidden-state carry (`T6`), and evaluator compatibility (`T7`).
- **Unit tests (`29/29`):** `20` tests in [test_ppo_lstm.py](file:///home/shiv/Desktop/code/xterra/archive/experimental/tests/test_ppo_lstm.py) (GAE, timeout bootstrap, sequence replay, BPTT masking, separate grad clipping, std projection, NaN guard, synthetic memory task where LSTM achieves `-0.13`/step vs MLP `-0.94`) and `9` tests in [test_curriculum_v2.py](file:///home/shiv/Desktop/code/xterra/archive/experimental/tests/test_curriculum_v2.py).

### Master Comparison Table (All Runs, Seed 0, Tesla T4)
Metrics aggregated from [Shivansh/results.csv](file:///home/shiv/Desktop/code/xterra/archive/Shivansh/results.csv), [modified-runs/results.csv](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/results.csv), `convergence.json`, `metrics.csv` (last 20% means), and `eval/` `summary.csv` (`41` flat runs, `51` terrain runs across `17` flat / `17` uneven / `17` stairs):

| Run | Regime | Envs / Iters (Steps) | Wall (min) | Cap (`m/s`) | Return (last 20%) | Train Falls | Conv. Verdict | Eval Top `vx` (`m/s`) | `vx` err `≥2 m/s` | `vy` err (`m/s`) | Yaw err (`rad/s`) | Falls Flat (`41`) | Falls Terr (`51`) | CoT `@1.5` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ppo_mlp_h6_priv` (Run 1) | Unmod | `1024` / `1500` (`36.9M`) | `54.8` | `0.50` | **14.09** | `0.0092` | `converged` | `1.88` | `1.90` | `0.857` | `1.109` | `2` | `4` | `0.302` |
| `ppo_lstm_h1_priv` (Run 2) | Unmod | `1024` / `1500` (`36.9M`) | `83.5` | `0.50` | `13.43` | **0.0086** | `converged` | `1.48` | `1.98` | `0.857` | `1.110` | `2` | **0** | `0.295` |
| `ppo_mlp_h6_sym` (Run 3) | Unmod | `1024` / `1500` (`36.9M`) | `52.1` | `0.50` | `12.56` | `0.0513` | `converged` | `1.41` | `2.21` | `0.857` | `1.111` | `3` | `4` | `0.311` |
| `ppo_mlp_h1_priv` (Run 4) | Unmod | `1024` / `1500` (`36.9M`) | `54.9` | `0.50` | `13.18` | `0.0151` | `converged` | `2.33` | `0.51` | `0.857` | `1.111` | **0** | `2` | **0.292** |
| `v2_lstm` (Intermediate) | `v2`-alpha | `4096` / `2000` (`196.6M`) | `189.9` | `1.20` | `14.33` | `0.0835` | `degrading` | `3.20`* | `0.69`* | `0.84` | `0.21` | `0` | `0` | `0.447` |
| `v3_run1_mlp_h6` | `v3` (`XT_V2`) | `4096` / `2000` (`196.6M`) | `176.1` | `1.40` | `-1.23` | `0.2268` | `degrading` | `1.99` | `1.59` | **0.592** | `0.522` | `23` | `20` | `0.396` |
| `v3_run2_lstm` | `v3` (`XT_V2`) | `4096` / `2000` (`196.6M`) | `208.6` | `1.40` | `-8.07` | `0.1498` | `degrading` | `2.92` | `0.056` | `0.742` | `0.779` | `4` | `6` | `0.345` |
| `v3_run3_mlp_sym` | `v3` (`XT_V2`) | `4096` / `2000` (`196.6M`) | `171.6` | **1.70** | `-2.88` | `0.2878` | `degrading` | **3.11** | **0.044** | `0.675` | **0.450** | `1` | `4` | `0.338` |

*\*Note on `v2_lstm`: `v2_lstm` oversped to `3.15–3.20 m/s` on all positive forward commands (`0.5–3.0 m/s`) and `3.18 m/s` on positive lateral commands due to uncapped `directional_progress` and zeroed `vy` normalizer range.*

### Additional Evaluator & Extended Sweep Metrics (`v3`)
- **Smoothness & Torque Rate** (`eval/flat/summary.csv`, `41` runs): `v3_run3_mlp_sym` achieved the lowest torque rates and slip (`leg_tau_rate_mean = 17.91`, `wheel_tau_rate_mean = 8.99`, `wheel_slip_mean = 0.135`, `alive_frac = 0.981`), ahead of `v3_run2_lstm` (`28.91`, `16.17`, `0.269`, `0.944`) and `v3_run1_mlp_h6` (`37.82`, `17.12`, `0.729`, `0.647`). End-of-training action noise (`loss/action_std` last 20%): `0.462–0.483` in unmodified runs vs. `1.038–1.080` (`leg ~0.70–0.73`, `wheel ~2.05–2.16`) in `v3` runs still climbing terrain difficulty.
- **Extended Forward Sweep (`0.5–4.6 m/s`, `eval_fast/flat/runs.csv`):**
  - `v3_run3_mlp_sym`: Tracks `0.5 → 3.0 m/s` closely (`vx = 0.445, 0.963, 1.490, 2.007, 2.509, 3.115`), holds upright at `3.4` (`vx = 3.162 m/s`, `CoT = 0.451`) and `3.8 m/s` (`vx = 3.120 m/s`, `CoT = 0.466`), and falls at `4.2` and `4.6 m/s`.
  - `v3_run2_lstm`: Tracks `0.5 → 3.0 m/s` (`vx = 0.486, 1.065, 1.579, 2.047, 2.538, 2.924`), peaks at `3.175 m/s` at `3.8 m/s` command (`CoT = 0.447`, wheel speed `38.32 rad/s`), and falls at `4.2` and `4.6 m/s`.
- **Payload Tests (Flat, 8 s, no falls, [modified-runs/report.md](file:///home/shiv/Desktop/code/xterra/archive/modified-runs/report.md)):** Under rigid top payloads on the `22.91 kg` robot, `v3_run3_mlp_sym` tracked `3.09 m/s` (`+2 kg @ 3.0 m/s`), `1.93 m/s` (`+5 kg @ 2.0 m/s`), and `3.04 m/s` (`+5 kg @ 3.0 m/s`); `v3_run2_lstm` tracked `1.99 m/s` (`+5 kg @ 2.0 m/s`).
- **Uneven & Pose:** On `uneven` terrain (`eval/terrain/runs.csv`), `v3_run2_lstm` and `v3_run3_mlp_sym` achieved `0/17` (`v3_run3`) and `1/17` (`v3_run2`) falls (`2.0 m/s` cmd → `1.95 m/s` and `2.005 m/s`), and both completed all `15/15` height/pitch/roll commands on flat ground with `0` falls.

### Observed Failure Modes
1. **Unmodified `v1` Deadlock & Dead Axes:** `speed_cap_x = 0.5 m/s` across 1500 iterations; `eval_vy_err = 0.857`, `eval_yaw_err = 1.11`, zero lateral/yaw response.
2. **`v3_run1_mlp_h6` Instability:** Under `XT_V2=1`, the 6-frame MLP with privileged critic suffered `23/41` flat falls (including `0.0`, `±0.5`, `2.5`, `3.0 m/s` forward and `14/15` pose commands) and `20/51` terrain falls, while `v3_run3_mlp_sym` (symmetric critic) and `v3_run2_lstm` remained stable (`1/41` and `4/41` flat falls).
3. **`v3` Curriculum Oscillation & `cap` Stall at `1.4–1.7 m/s`:** As `tracked_terrain_levels` cycled terrain difficulty (`level` rising to `5.7–6.5` then crashing to `1.8–2.6` when falls spiked to `0.41–0.48`), return correlated negatively with mean terrain level (`-0.67`, `-0.64`, `-0.72`), triggering `degrading` convergence verdicts. Slow-band forward error (`lo_x_err / lo_x_mag`) rose to `0.40–0.64` (`> SPEED_MAX_ERR_LOW = 0.35`) during terrain crashes, gating `speed_cap_x` at `1.4–1.7 m/s`—though policies still generalized to `2.92–3.17 m/s`.
4. **Left/Right Yaw Asymmetry:** In `eval/flat/runs.csv`, `v3_run3_mlp_sym` reached `+1.820 rad/s` on `+2.0` vs `-1.007 rad/s` on `-2.0`; `v3_run2_lstm` reached `+1.294` on `+2.0` while falling at `-1.5` and `-2.0 rad/s` (`+0.159`, `+0.104`); `v3_run1_mlp_h6` favored negative yaw (`-1.526` vs `+1.058`).
5. **Stairs Failure:** All runs failed to climb stairs (`≤ 0.30 m/s` in `v1`; `v3` runs recorded `4–8/17` falls on stairs and near-zero forward progress `0.01–0.28 m/s`).
6. **`v3_run4_mlp_h1` Omission:** Listed in [run_all_v2.py](file:///home/shiv/Desktop/code/xterra/archive/dhav-baselines-task/scripts/baselines/run_all_v2.py#L18-L21) with `2.8 h` estimate against an `11.5 h` Kaggle session budget, and skipped once `v3_run1..3` + evals consumed the budget.

---

## 6. Key Takeaways & Transition to Next Stage

- **What Carried Forward:**
  1. **Decoupled tracking- and fall-gated curricula:** Replacing Rudin's distance-based terrain coupling (`speed_from_terrain_level`) with separate tracking/fall-gated terrain and speed progression (`tracked_terrain_levels` + `tracked_speed_cap`) broke the `0.5 m/s` deadlock immediately.
  2. **Reward shaping hygiene:** Capping `directional_progress` (`1.1 × ||cmd_xy||`), removing `wheel_contact_cycles` and `soft_landing`, widening `track_ang_vel_z` (`k=1.0`, `std_max=1.0`, `weight=2.5`), and keeping non-zero `lin_vel_y` training spread (so `ObsNormalizer` does not explode) are essential prerequisites for multi-axis control.
  3. **Compute & evaluation hygiene:** Scaling to `4096 × 24` (`98,304` batch), resetting stateful policies between evaluator rollouts (`rt.policy.reset()`), and logging per-group (`leg` vs `wheel`) `action_std` prevented silent bugs and variance runaway.
- **What Got Rejected or Flagged for Next Stage:**
  1. **Distance-coupled Rudin terrain curriculum** and **un-gated terrain promotion** (from `v2_lstm`) were both rejected.
  2. **Lateral drift & yaw asymmetry:** Sideways tracking remains weak (`vy_err = 0.59–0.74 m/s`) and yaw shows clear left/right bias, pointing directly to left-right symmetry augmentation (Mittal et al., 2024) and anisotropic tracking kernels.
  3. **Breaking the `3.44 m/s` wheel-only barrier:** Pure wheel rolling plateaued at `3.11–3.17 m/s` (`90–92%` of `WHEEL_MAX_SPEED × 0.086`), matching Lee et al. (2024)'s wheeled efficiency envelope. Reaching higher target speeds (`>3.5–5.0 m/s`) and stabilizing training at high curriculum levels (`action_std ~ 0.3–0.5` rather than `1.04`) requires moving beyond fixed-curriculum baseline PPO toward adaptive command/curriculum scheduling, gait/leg-propulsion incentives, and longer/staged training.
