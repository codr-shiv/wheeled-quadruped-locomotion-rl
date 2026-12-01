# Implementation #06: Heading Hold, World-Frame Velocity & Drift Fixes

- **Chronological Index:** `#06`
- **Dates:** 2026-11-10 to 2026-11-11
- **Branch & Commits:** `test/heading_hold` across [`heading_hold/`](file:///home/shiv/Desktop/code/xterra/heading_hold) (HEAD `8c9c692`) and [`het-implementation/`](file:///home/shiv/Desktop/code/xterra/het-implementation) (HEAD `407ba13`, plus uncommitted `WorldLoop` working-tree additions on `2026-11-11` afternoon):
  - `7273a67` (`2026-11-10 21:44:31 +0530`) — `HeadingHold` deploy-time PI wrapper on the yaw-rate command
  - `be953e5` (`2026-11-10 21:54:54 +0530`) — Submission update: Run 14 iteration `10,100` wrapped with `HeadingHold`
  - `df7f8b7` (`2026-11-10 23:26:50 +0530`) — [`RETRAINING_PLAYBOOK.md`](file:///home/shiv/Desktop/code/xterra/heading_hold/RETRAINING_PLAYBOOK.md)
  - `0afd20a` & `c0092e0` (`2026-11-11 00:44`–`00:55 +0530`) — [`scripts/drift_check.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/scripts/drift_check.py) (2/4/7 m/s straight-line drift harness under payload, side COM, and two physics timesteps)
  - `243258c` (`2026-11-11 01:11:23 +0530`) — `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World` (world-frame vector velocity error, gated yaw reward, resumed from Run 13 iter `9,900`)
  - `8c9c692` (`2026-11-11 12:25:06 +0530`) — `models/world_from9900` (`1,000` training iterations `9,900 -> 10,900`, checkpoints `10,500` and `10,900`)
  - `407ba13` (`2026-11-11 15:30:04 +0530`, in `het-implementation/`) — [`potential_cause.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/potential_cause.md), recipe additions (`ground_shift`, `gate_max_terrain_row=14`, `thigh_torque_reserve`, `com_corner_frac=0.2`, `symmetry_cfg`), and evaluation/playbook updates
  - Uncommitted in `het-implementation/` (`2026-11-11 16:01`–`16:16`) — `WorldLoop` ([`docs/worldloop_heading_and_falls.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/docs/worldloop_heading_and_falls.md), [`heading_loop.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/tasks/velocity/mdp/heading_loop.py), [`train_worldloop.sh`](file:///home/shiv/Desktop/code/xterra/het-implementation/scripts/train_worldloop.sh), optimizer-preserving warm-start in [`runner.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/rl/runner.py), scheduled lateral/yaw floors, and stairs)
- **Folders Covered:**
  - [`/home/shiv/Desktop/code/xterra/heading_hold`](file:///home/shiv/Desktop/code/xterra/heading_hold)
  - [`/home/shiv/Desktop/code/xterra/het-implementation`](file:///home/shiv/Desktop/code/xterra/het-implementation)
  - [`/home/shiv/Desktop/code/xterra/bb_eval`](file:///home/shiv/Desktop/code/xterra/bb_eval)

---

## 1. Goal & Motivation

On `2026-11-10`, two leaderboard updates revealed a stark gap between local flat-ground checks and the organisers' hidden evaluation of Team `8914`'s Run 14 iteration `10,100` submission ([`submission/final.pt`](file:///home/shiv/Desktop/code/xterra/heading_hold/submission/final.pt) at commit `ad9784b`, SHA256 `6b3b8e3a...`):

1. **Leaderboard Update 1 (`1ca76fd`, `05:14:59 UTC`):** `8914` was ranked `12` of `16` with `Fell: no`, `Self-collision: no`, and `Max vx = 2.59 m/s` — despite reaching `5.78–5.84 m/s` steady state (`6.26–6.28 m/s` peak) on unloaded flat ground in local [`eval_policy_dhav1w.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/scripts/eval_policy_dhav1w.py) runs.
2. **Leaderboard Update 2 (`0184237`, `~12:54 IST`):** The ranking bar tightened to *"No fall and no self-collision in any evaluation scenario."* Only `6` policies stayed `Ranked` (`1960` at `6.21 m/s`, `xTerra baseline` at `5.54 m/s`, plus four `~0.5 m/s` policies). `8914` moved to `Not ranked` with `Fell: yes`, `Self-collision: no`, `Max vx = 2.59 m/s` ([`README.md`](file:///home/shiv/Desktop/code/xterra/heading_hold/README.md#L15-L62), [`potential_cause.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/potential_cause.md#L8-L19)).

Diagnostic MuJoCo ablations documented in [`potential_cause.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/potential_cause.md#L41-L90) and [`RETRAINING_PLAYBOOK.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/RETRAINING_PLAYBOOK.md#L44-L110) isolated three root causes:

- **Uncommanded heading curl under payload & off-center COM:** The actor sees only `6` frames (`0.12 s`) of proprioception and is reset every step, so it has no heading memory. Its gait is asymmetric (`FL/FR` stance `91/60 ms`, `RL/RR` `40/106 ms`), and the yaw-rate kernel (`std = 0.3–0.8 rad/s`) tolerates a steady `~0.04 rad/s` bias at only ~`2%` reward cost. Under a `10 kg` payload at `cmd_vx = 7.2 m/s`, a `7 cm` lateral shift (`cy = -0.07 m, cz = +0.14 m`) causes `-91.7°` to `-97.3°` heading rotation over `12 s`: body-frame speed stays `5.11–5.22 m/s`, **but world `+X` velocity collapses to `2.41–2.59 m/s`**, reproducing the leaderboard `2.59 m/s` reading.
- **Zero-self-collision falls in untrained command/terrain combinations:** The curriculum kept `y_limit = 1.0 m/s`, stalled `ang_vel_z` at `±0.5 rad/s` (because the tracking gate never opened), and omitted stairs. In CPU MuJoCo (`dt = 0.005 s`), `ad9784b` fell with `self_n = 0` on flat `10 kg` at `vy = +1.5 m/s`, `uneven:0.10` with `10 kg` corner at `vy = +1.5 m/s`, and `stairs:0.08` at `vy = +1.0 m/s` and `vx = 2.0 m/s` (while showing a strong `+vy` vs `-vy` asymmetry).
- **Hidden-eval visibility & harness gap:** Local pre-submission checks stopped the default sweep at `3 m/s` and did not enforce world-frame straight-line drift gates. This motivated (i) the deploy-time `HeadingHold` loop (`7273a67`), (ii) [`scripts/drift_check.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/scripts/drift_check.py) (`0afd20a`), (iii) world-frame training in `Skate-World` (`243258c`), (iv) [`bb_eval/`](file:///home/shiv/Desktop/code/xterra/bb_eval) to bound the hidden evaluator using the barebones `346c1db` starter policy, and (v) the `407ba13` recipe additions + `WorldLoop` in-loop heading/fall-prevention design.

---

## 2. Architecture, Observation/Action Space & Training Setup

### Actor, Critic, and Deploy Wrapper (`360 -> 16` Contract Preserved)

The physical robot model (`dhav1w.xml`), observation/action contract, and gains are unchanged throughout ([`submission/MODEL_CARD.md`](file:///home/shiv/Desktop/code/xterra/heading_hold/submission/MODEL_CARD.md#L17-L43), [`deploy.yaml`](file:///home/shiv/Desktop/code/xterra/het-implementation/submission/deploy.yaml)):

- **Actor observation (`360` dims):** `6` frames × `60` dims, **term-major, oldest first**, with `history_backfill_first_frame: true` (`±100` clip on every term):
  - `velocity_commands`: `3` (`vx, vy, wz`)
  - `base_ang_vel`: `3` (`robot/imu_ang_vel`, scale `0.25`, uniform noise `±0.2` raw)
  - `projected_gravity`: `3` (uniform noise `±0.05`)
  - `joint_pos_rel`: `16` (relative to `default_joint_pos`, wheels zeroed, uniform noise `±0.01`, `biased: true`)
  - `joint_vel_rel`: `16` (scale `0.05`, uniform noise `±0.5` raw)
  - `last_action`: `16`
  - `pose_commands`: `3` (`height, pitch, roll` around nominal `0.44049 m`)
- **Critic observation (`414` dims, privileged, uncorrupted):** Defined in [`env_cfgs.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py#L243-L284) and [`phase1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py#L421-L445) (single-frame actor-aligned terms plus `pose_commands`, `base_lin_vel` scaled `2.0`, `height_scan`, `foot_air_time`, `foot_contact`, `foot_contact_forces`, and `foot_terrain_history`).
- **Action space (`16` dims):** Interleaved per leg `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)`. Position targets for legs (`Kp = 40.0`, `Kd = 1.0`, action scales `0.125` hip, `0.25` thigh/calf); velocity targets for wheels (`Kp = 0.0`, `Kd = 0.5`, scale `5.0`, clipped to `±45.0 rad/s`). `clip_actions = 100.0` at the vecenv wrapper.
- **Actor & Critic Networks ([`window_rnn.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/rl/window_rnn.py), [`agent.yaml`](file:///home/shiv/Desktop/code/xterra/het-implementation/submission/agent.yaml)):**
  - Actor (`WindowRNNModel`, `is_recurrent = False`): Unpacks `(B, 360)` to `(B, 6, 60)`, runs a 1-layer `LSTM(60, 128)` over the 6 frames, concatenates `[out[:, -1], seq[:, -1]]` (`188`-d latent), and passes through an MLP `512 -> 256 -> 128 -> 16` (`ELU`, `obs_normalization: false`). Total `360,336` actor parameters (`0.65 ms`/step single-threaded CPU, per [`RETRAINING_PLAYBOOK.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/RETRAINING_PLAYBOOK.md#L140)). No recurrent hidden state is carried between control calls.
  - Critic (`MLPModel`): `414 -> 512 -> 256 -> 128 -> 1` (`ELU`, `obs_normalization: false`).
- **Deploy-time `HeadingHold` Wrapper ([`heading_hold.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/rl/heading_hold.py)):**
  - Wraps the deterministic `TorchWindowRNNActor` inside `final.pt` via `export_final.py --heading-hold` or `WindowRNNModel.as_jit()` when `actor.heading_hold` is set in `agent.yaml` (verified by [`tests/test_heading_hold.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/tests/test_heading_hold.py)).
  - Reads only the newest gyro (`x[:, 3*6:6*6]`, unscaled by `1/0.25`) and normalized projected gravity (`g`) from the `360`-d input; computes exact ZYX Euler heading rate:
    $$\dot{\psi} = \frac{\omega_y (-g_y / \cos\theta) + \omega_z (-g_z / \cos\theta)}{\cos\theta}, \quad \sin\theta = \mathrm{clip}(g_x, -0.99, 0.99), \quad \cos\theta = \sqrt{1 - \sin^2\theta}$$
  - Active gate: `|wz_cmd| < 0.05 rad/s` and `||cmd_xy|| > 0.3 m/s`. Integrates $\psi \mathrel{+}= \dot{\psi}\,\Delta t$ (`dt = 0.02 s`), `integ = clip(integ + psi * dt, -1, 1)`, and outputs PI yaw-rate correction `corr = clip(-2.0 * psi - 0.5 * integ, -0.3, 0.3)` added across the 6-frame rolling `wz_hist` command buffer.
  - Resets `psi`, `integ`, and `wz_hist` on any driver turn, stop, `reset()`, or freshly back-filled episode-start history.

### Physics, Motor Model & RL Setup

- **Physics & Motors ([`dhav1w_constants.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py), [`deploy.yaml`](file:///home/shiv/Desktop/code/xterra/het-implementation/submission/deploy.yaml)):** `policy_dt = 0.02 s` (`50 Hz`), `sim_dt = 0.005 s`, `decimation = 4`. Nominal mass `22.914 kg` (`7.312 kg` trunk). `DcMotorActuatorCfg` on all 16 joints: hip/thigh (`effort_limit = 40.0 N·m`, `velocity_limit = 19.0315 rad/s`), calf (`2:1` reduction: `80.0 N·m`, `9.51575 rad/s`), wheels (`14.0 N·m`, `velocity_limit = 45.0 rad/s`, `damping = 0.5`, `frictionloss = 0.2`, actual free-spin balance `WHEEL_MAX_SPEED = 40.0 rad/s` = `3.44 m/s` at `r = 0.086 m`). Self-collision enabled via `conaffinity = 1` on `FULL_COLLISION` (`highspeed_twofold_env_cfg.py`).
- **PPO Settings ([`rl_cfg.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py), [`models/world_from9900/params/agent.yaml`](file:///home/shiv/Desktop/code/xterra/heading_hold/models/world_from9900/params/agent.yaml)):** `seed = 42`, `num_envs = 4096`, `num_steps_per_env = 24` (`98,304` steps/iter), `num_learning_epochs = 5`, `num_mini_batches = 8`, `learning_rate = 1e-3` (`schedule = "adaptive"`, `desired_kl = 0.01`), `gamma = 0.99`, `lam = 0.95`, `entropy_coef = 0.0012`, `clip_param = 0.2`, `value_loss_coef = 1.0`, `max_grad_norm = 1.0`, `GaussianDistribution` with `std_type = "scalar"`, `std_range = (1e-6, 2.0)` in `dhav1w_skate_ppo_runner_cfg`.
- **Warm-Start / Resume Lineage:**
  - `Skate-World` ([`train_world_from_9900.sh`](file:///home/shiv/Desktop/code/xterra/heading_hold/scripts/train_world_from_9900.sh)): `--resume true` from Run 13 iteration `9,900` (`2026-11-08_19-03-59_skate_v13_stroke/best/model_best.pt`, SHA256 `7a69e04aeb726126338b5cff09fc0f3f91c744baddf8b3445588415c39b13b71`), preserving optimizer state, iteration counter, and `_xt_speed*` curriculum state for `1,000` iterations (`9,900 -> 10,900`, `55–58 min` on an A100-SXM4-40GB, `~3.34 s/iter`).
  - `runner.py` fix (`het-implementation` working tree): Changed `_WARM_START_LOAD_CFG["optimizer"]` from `False` to `True` and carried over `alg.learning_rate` after observing a fresh Adam optimizer kick drop a converged stride policy from `4.79` to `0.96 m/s` on a single update.
  - `WorldLoop` ([`train_worldloop.sh`](file:///home/shiv/Desktop/code/xterra/het-implementation/scripts/train_worldloop.sh)): Configured to `--resume` from `models/world_from9900/model_10500.pt` for `4,000` iterations (`10,500 -> 14,499`).

---

## 3. Reward, Curriculum & Sim-to-Real Design

### 3.1 World-Frame Velocity & Gated Yaw (`243258c`, `Skate-World`)

Implemented in [`world_frame_rewards.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/tasks/velocity/mdp/world_frame_rewards.py) and wired via `apply_world_frame` ([`highspeed_twofold_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py#L570-L617), [`WorldFrameCfg`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py#L543-L571)):

- **Vector world velocity error:** Replaces body-frame `track_lin_vel_x` (weight `1.0`) and `track_lin_vel_y` (weight `1.5`) with:
  - `cmd_w = R(psi_ref) @ (cmd_x, cmd_y)` where `psi_ref` (`skate_rewards._heading_ref`) integrates `cmd_wz * dt` from segment start.
  - `e = root_link_lin_vel_w[:, :2] - cmd_w` (computed once per step and cached).
  - `track_lin_vel_world` (`weight = 2.5`): `exp(-|e|^2 / std^2)` with `std = clip(0.25 * |cmd_w|, 0.3, 1.875)`.
  - `track_lin_vel_world_lin` (`weight = 1.0`): `clamp(1 - |e| / max(|cmd_w|, 1.0), 0, 1)`.
  A heading error $\theta$ at speed $v$ now adds $\approx v\theta$ to $|e|$ (`~0.37 m/s` at $3^\circ, 7\text{ m/s}$).
- **Speed-scaled Yaw Gate (`yaw_gate`):** Multiplies `track_ang_vel_z` and `track_ang_vel_z_lin` by $k \in [0, 1]$, linearly decaying from `1` at `lo = 0.3 + 0.25 |cmd_w|` to `0` at `hi = 0.6 + 0.5 |cmd_w|` (`lo = 2.05 m/s`, `hi = 4.1 m/s` at `7 m/s`, preserving `k = 1` under the normal `~1 m/s` top-speed cruise shortfall while letting the robot turn back onto its line after large perturbations).

### 3.2 `407ba13` Recipe Additions (`het-implementation/`)

Committed in `407ba13` on top of `8c9c692`:
- **Corner-COM stress lane (`com_corner_frac = 0.2`):** [`domain_randomization.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py#L40-L128) pins `20%` of non-zero-payload envs (split across the 4 `(±x, ±y)` signs at the current `rho`-scaled `t1/t2` magnitude and `t3` upper bound, up to `(±0.07, ±0.07, +0.14) m`), rather than relying solely on uniform box sampling.
- **Thigh torque reserve (`thigh_torque_reserve = True`, `w = -1.0`, `u0 = 0.90`):** Uses [`xr.torque_reserve`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L499-L530) scoped solely to `.*_thigh_joint`: zero below `90%` of the directional `DcMotor` torque-speed bound, quadratic up to `1.0` per joint at saturation.
- **Contiguous `ground_shift` terrain & raised gate:** Re-activates `HfDropTerrainCfg` (`0.02–0.10 m`, `plateau_frac = 0.5`, proportion `0.10`, taking `0.05` from `flat` -> `0.20` and `0.05` from `obstacles` -> `0.10`); raises `gate_max_terrain_row` from `9` to `14` while excluding `("drop", "obstacles", "ground_shift")` from gate evidence.
- **Mirror augmentation config (`rl_cfg.py`):** Sets `cfg.algorithm.symmetry_cfg` to `r1:lr_mirror_augmentation` (`use_mirror_loss = False`). Note: [`docs/worldloop_heading_and_falls.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/docs/worldloop_heading_and_falls.md#L55) documents that `mjlab 1.5.3`'s `RslRlPpoAlgorithmCfg` has no `symmetry_cfg` field, so this attribute is dropped before reaching `rsl_rl` (verified absent from every `agent.yaml`).

### 3.3 `WorldLoop` In-Loop Heading & Fall-Prevention Design (Uncommitted in `het-implementation/`)

Designed after `Skate-World` failed drift checks ([`heading_loop.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/tasks/velocity/mdp/heading_loop.py), [`WorldLoopCfg`](file:///home/shiv/Desktop/code/xterra/het-implementation/xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py#L604-L641)):
- **In-loop PI observation & aligned rewards:** Runs the exact `HeadingHold` PI law (`kp = 2.0, ki = 0.5, limit = 0.3, wz_deadband = 0.05, min_speed = 0.3`) inside training (`twist_command_with_heading_loop` on both `actor` and `critic` `command` obs). Updates `track_ang_vel_z_exp_loop` / `_lin_loop` to track `wz + corr`, `heading_hold_loop` and `track_lin_vel_world` (`heading_ref="loop"`) to use the loop's reference, and `straight_line_bias_loop` to penalize `w_z - corr` so the reward no longer fights the loop's correction. Unit-tested in [`tests/test_heading_loop.py`](file:///home/shiv/Desktop/code/xterra/het-implementation/tests/test_heading_loop.py) (`< 1e-4 rad/s` parity with `HeadingHold`).
- **Scheduled lateral/yaw floors & stairs:** Raises `y_limit` `1.0 -> 1.5`, schedules `cap_y -> 1.5 m/s` and `cap_yaw -> 2.0 rad/s` over `floor_ramp_decisions = 60` (`~900` iters) via `scheduled_floor`, shifts `turn_lane_frac` `0.10 -> 0.15` (`atcap_frac` `0.35 -> 0.30`), and adds `stairs_up` / `stairs_down` (`0.05` each, `0.02–0.10 m` step height, `0.25 m` tread, excluded from gate evidence).

### 3.4 Evaluation Harnesses (`drift_check.py` & `bb_eval/`)

- **[`scripts/drift_check.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/scripts/drift_check.py):** Runs `30` straight-line rollouts (`3` speeds `[2, 4, 7] m/s` × `5` payload/COM cases `0kg, 10kg, 12kg_z14, 10kg_yL7, 10kg_yR7` × `2` timesteps `dt = [0.0005, 0.01] s`, up to `100 m` or `40 s`), computing heading from the base quaternion (unwrapped) rather than integrating the gyro. Pass bar: `|heading| <= 5.0°`, `|side100| <= 5.0 m`, and `not fell` (`tilt <= 64°`, `Z >= 0.15 m`). `--quick` runs `7 m/s`, `dt = 0.0005 s` (`5` runs).
- **[`bb_eval/`](file:///home/shiv/Desktop/code/xterra/bb_eval):** Standalone CPU MuJoCo limit-finding suite built around xTerra's clean `346c1db` starter (`0.51 m/s` leaderboard score, `no fall, no self-collision`) to bound what the hidden evaluator actually tests:
  - [`bb_harness.py`](file:///home/shiv/Desktop/code/xterra/bb_eval/bb_harness.py) & [`bb_report.py`](file:///home/shiv/Desktop/code/xterra/bb_eval/bb_report.py): `432` evaluation runs (+ `4` smoke runs) across `speed`, `turn`, `push`, `payload`, `terrain`, and `misc` (evaluating `57°/0.2s` fall, `64°`/`70°` tilt, self-collision fraction, CoT, and 9 `vx` summary stats against `0.51`).
  - [`bb_sim2sim.py`](file:///home/shiv/Desktop/code/xterra/bb_eval/bb_sim2sim.py): In-memory monkey-patch around `sim2sim_mujoco_dhav1w.py` injecting `BB_PAYLOAD_XY` and `BB_FRICTION` without editing the clean checkout.
  - [`bb_extra.py`](file:///home/shiv/Desktop/code/xterra/bb_eval/bb_extra.py): Probes the `2.6–3.3 m/s` transition band, `5.5–7.2 m/s` top speed, `25 s` dash, `10 kg` payload, `250 N` pushes, and `hidden(7.2)` conditions (`dt`, `payload`, `ideal_motor`, `uneven`) that could produce `~2.6 m/s`.
  - [`tm_probe.py`](file:///home/shiv/Desktop/code/xterra/bb_eval/tm_probe.py): Replays `final.pt` through `eval_policy_dhav1w.rollout` with 5 probe sets: sensor noise/delay/encoder bias/pose/term-zeroing (`cases`, `cases2`), multi-axis commands (`cases3`), and wheel velocity target clamps (`cases4`, `cases5` splitting physics clip vs fed-back `last_action` clip).

---

## 4. Relation to Research Papers

| Paper / Source | Core Idea | Status in Implementation #06 |
|---|---|---|
| **Mittal et al. (ICRA 2024, `arXiv:2403.04359`)** ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2403.04359_symmetry_considerations_task_symmetric_policies.md)) | Left-right symmetry via on-policy data augmentation or mirror loss `‖π(g(s)) - g(π(s))‖²` in `rsl_rl` | **Wired but inactive / rejected for warm resumes:** `lr_mirror_augmentation` (`r1.py`) permutes/negates the term-major `360`-d obs (`FL<->FR`, `RL<->RR`, flips hip, `vy`, `wz`, `wx`, `gy`, roll) and `16`-d actions, and was wired into `rl_cfg.py` (`407ba13`). However, `mjlab 1.5.3` drops `symmetry_cfg`, and prior tests (`b0_env_cfg.py`, `RETRAINING_PLAYBOOK.md` §6.2) showed augmentation causes `84%` falls when applied to an already-asymmetric donor checkpoint; deferred to from-scratch training (§6.4, alongside `arXiv:2403.17320`). |
| **`arXiv:2606.21387` (Go2-W Navigation, 2026)** ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2606.21387_go2w_long_distance_navigation.md)) | `leg effort std` torque-balance penalty, action curvature `Σ|ä|`, extra EMA inputs, thermal limits on long wheel runs | **Partially adopted / adapted:** Action curvature (`smoothness`, `wheel_action_smoothness`) was already present; `171`-d EMA inputs were **rejected** to preserve the `360`-d contract (6-frame LSTM covers `0.12 s`). Instead of `leg effort std`, `407ba13` added `thigh_torque_reserve` (`u0=0.90`, `w=-1.0`) to protect thigh motor headroom without penalizing normal strokes. Hip overheating (`arXiv:2603.01631`, ~`7 min`) was assessed in `RETRAINING_PLAYBOOK.md` as non-critical for a `~20 s` 100 m dash. |
| **Hou et al. (`DOI:10.1007/s10846-026-02423-8`, HWS)** ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/s10846_heavy_wheeled_legged_hws.md)) | Asymmetric actor-critic + bounded history window; Raibert wheel-placement heuristic (`k=0.5`) and motor power-variance penalty | **Architectural alignment; heuristic terms deferred:** DHAV-Hy shares the asymmetric critic (`414`-d) + bounded proprioceptive history (`6` frames) pattern. While `s10846` combats wheel drift via a shoulder-relative foot-placement penalty and motor power variance, #06 prioritized world-frame velocity tracking + closed-loop heading feedback (`HeadingHold` / `WorldLoop`) and `thigh_torque_reserve` (`407ba13`) to directly resolve the `10 kg` yaw curl and thigh saturation. |
| **Wang et al. (`arXiv:2603.18408`, World Frame Command)** (cited in [`worldloop_heading_and_falls.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/docs/worldloop_heading_and_falls.md#L5-L36), [`world_frame_rewards.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/tasks/velocity/mdp/world_frame_rewards.py#L19)) | Rotate world velocity command into body frame in obs (`eq. 4`); vector world velocity error + velocity-error-gated yaw reward (`eq. 7a–7c`) | **Adopted & modified:** `Skate-World` adopted the world-frame vector error `e` and `yaw_gate` (`eq. 7a–7c`) with custom speed-scaled thresholds, but omitted `eq. 4` (leaving the actor blind to heading error, so drift persisted). `WorldLoop` fixes this by feeding heading error via the `wz + corr` yaw channel instead of rotating `(vx, vy)`, avoiding untrained `0.6 m/s` sidestep commands at `7 m/s` for a `5°` error. |
| **Rudin et al. (CoRL 2021, `arXiv:2109.11978`)** ([summary](file:///home/shiv/Desktop/code/xterra/takeaways/2109.11978_rudin_massively_parallel_rl.md)) | Massively parallel PPO (`4096 × 24`); converting a heading target into a yaw-rate command (`legged_gym`) | **Adopted:** Directly cited in [`heading_hold.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/xterra_loco/mjlab/rl/heading_hold.py#L10-L11) and `RETRAINING_PLAYBOOK.md` as the basis for closing a PI heading loop onto the `wz` command channel (`HeadingHold` and `heading_loop.py`), on top of the `4096 × 24` PPO stack. |
| **`arXiv:2601.10723` (Residual RL & Energy-Aware Gait Selection)** (cited in [`worldloop_heading_and_falls.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/docs/worldloop_heading_and_falls.md#L57-L64)) | Residual RL over a hand-built CPG/IK/PID gait controller (`≤1 m/s`); yaw feedforward `(v_x ∓ d ω)/R` | **Residual RL rejected:** Infeasible when resuming a converged `7 m/s` end-to-end 16-d skating policy (changes action semantics, and no nominal `7 m/s` skate-stroke base model exists). Wheel-speed yaw feedforward noted for future from-scratch runs. |

---

## 5. Experiments, Results & Failure Modes

### 5.1 Deploy-Time `HeadingHold` on Run 14 Iteration `10,100` (`be953e5`)

Wrapping the unchanged `10,100` LSTM+MLP actor in `HeadingHold` produced [`submission/final.pt`](file:///home/shiv/Desktop/code/xterra/heading_hold/submission/final.pt) (SHA256 `1bb272ede6b390c34fd50014912dc9693036d25053f614f92a6ed907f08b9f56`). Results from [`submission/MODEL_CARD.md`](file:///home/shiv/Desktop/code/xterra/heading_hold/submission/MODEL_CARD.md#L69-L176):

- **Official Flat & Terrain Sweep (`eval_policy_dhav1w.py`):**
  - Flat: `41/41` runs, `0` falls; `5.78 m/s` at `7.0 m/s` cmd (`5.77` at `6.5`, `5.60` at `6.0`, `5.15` at `5.5`). Turning partial (`40–80%` up to `±2 rad/s`: `-2.0 -> -0.84`, `+2.0 -> +1.26`).
  - Terrain (`TERRAIN=1`, up to `2 m/s`): `0/17` falls on flat and uneven (`1.88 m/s` at `2.0` uneven); `stairs` fails (`2/17` falls without HH; with HH, `1` fall at `vy = +1 m/s`, `2.0 m/s` forward achieves `0.24 m/s`).
- **7 m/s Straight-Line Drift (`dt = 0.0005 s` unless noted):**

| Condition | Network Alone (10,100) | With `HeadingHold` (`final.pt`) |
|---|---|---|
| Unloaded (`0 kg`) | `3.4°` off, `1.3 m` sideways at `100 m` | `0.8°`, `1.0 m`, `18.1 s` to `100 m` |
| `10 kg` centered | `56°` off, `100 m` not reached in `22 s` | `2.7°`, `1.1 m`, `19.8 s` |
| `12 kg`, COM `+14 cm` | `66°`, not reached | `1.3°`, `1.6 m`, `20.2 s` |
| `10 kg`, COM `7 cm` sideways | `150°` (turns round), not reached | `3.7°`, `3.3 m`, `20.4 s` |
| `10 kg`, COM `(+7, -7, +14) cm` | `150°`, not reached | `4.8°`, `3.9 m`, `20.5 s` |
| `10 kg`, `dt = 0.01 s` | `50°`, not reached | `3.3°`, `2.8 m`, `19.8 s` |
| `2 & 4 m/s` (`10 kg`) | `33–62°` | `< 2°`, `< 0.5 m` |

- **PS Battery (`scripts/eval_battery.py`, `dt = 0.0005 / 0.005 / 0.01 s`):** Improved from `130/138` to **`137/138`** gates passed. The `3 m/s` self-collision disappeared, `40 s` dash drift dropped to `1.0–1.2 m` (`10.6 m` at `dt = 0.01 s`), and `250 N × 0.1 s` pushes at `0, 2, 7 m/s` (unloaded and `10 kg`) caused `0` falls. Only `10 cm stairs` still failed.
- **Residual flaw:** Heading is held externally via a stateful TorchScript wrapper; without it, the network still turns `~2.5°/s` under `10 kg`. Moreover, post-hoc `HeadingHold` feeds yaw corrections to a network trained without them, while `straight_line_bias` during training penalized non-zero yaw rate.

### 5.2 `Skate-World` Training Run (`models/world_from9900`, `8c9c692`)

Resumed Run 13 iter `9,900` for `1,000` iterations (`9,900 -> 10,900`, `4096` envs, A100). From [`models/world_from9900/results/train.log`](file:///home/shiv/Desktop/code/xterra/heading_hold/models/world_from9900/results/train.log) and [`best_info.yaml`](file:///home/shiv/Desktop/code/xterra/heading_hold/models/world_from9900/best/best_info.yaml):

| Metric (Window Mean) | `9,900–10,000` | `10,400–10,600` | `10,800–10,900` |
|---|---|---|---|
| `mean reward` | `120.78` | `129.69` | `130.06` |
| `mean episode length` | `585.1` | `671.8` | `671.9` |
| `mean action std` | `0.534` | `0.458` | `0.432` |
| `track_lin_vel_world` | `1.227` | `1.270` | `1.257` |
| `track_lin_vel_world_lin` | `0.636` | `0.700` | `0.696` |
| `track_ang_vel_z` | `0.776` | `0.837` | `0.840` |
| `twofold/cap_x` (m/s) | `7.104` | `7.200` | `7.200` |
| `twofold/hi_falls` | `0.183` | `0.046` | `0.031` |
| `twofold/hi_err` | `1.015` | `1.172` | `1.206` |

- Runner best checkpoint [`model_10500.pt`](file:///home/shiv/Desktop/code/xterra/heading_hold/models/world_from9900/model_10500.pt): `cap_x = 7.20`, `rho = 1.0`, `hi_falls = 0.000`, `hi_err = 1.0594`. (`cap_y = 1.0`, `cap_yaw = 0.5` throughout.)
- **Quick Drift Checks (`drift_check.py --quick`, `7.0 m/s`, `dt = 0.0005 s`, network alone without `HeadingHold`):**

| Case | `9,900` (`head / side / vx`) | `10,100` (`head / side / vx`) | `10,500` (`head / side / vx`) | `10,900` (`head / side / vx`) |
|---|---|---|---|---|
| `0kg` | `+9.48° / +11.52 m / 5.73` | `+46.79° / +54.62 m / 5.80` | `+26.58° / +18.10 m / 5.66` | `+35.82° / +27.48 m / 5.46` |
| `10kg` | `-49.93° / -46.74 m / 5.26` | `+17.85° / +16.02 m / 5.32` | `+30.57° / +23.71 m / 5.09` | `+24.60° / +18.58 m / 5.04` |
| `12kg_z14` | `-65.27° / -62.43 m / 5.13` | `+18.66° / +17.89 m / 5.20` | `+37.95° / +32.14 m / 4.98` | `+38.40° / +31.66 m / 4.92` |
| `10kg_yL7` | `+65.86° / +74.79 m / 5.22` | `+161.79° / +1911.33 m* / 5.26` | `+185.67° / +6772.51 m* / 4.77` | `+151.83° / +370.13 m* / 4.85` |
| `10kg_yR7` | `-157.05° / -718.06 m* / 5.22` | `-105.49° / -150.56 m* / 5.29` | `-105.51° / -163.07 m* / 5.23` | `-76.30° / -92.35 m* / 5.10` |

*\*Scaled to 100 m when forward progress stopped short (`along_m < 100 m`: e.g. `-1.6 m` at `10,500` `10kg_yL7`, `21.9 m` at `10,900` `10kg_yL7`).*

**Failure Mode:** Every checkpoint (`9,900`, `10,100`, `10,500`, `10,900`) failed all `5/5` network-alone drift cases, and top-band tracking error `hi_err` rose (`1.015 -> 1.206`) while unloaded cruise `vx` declined (`5.73 -> 5.46 m/s`). World-frame reward without world-frame error observability (`arXiv:2603.18408` Eq. 4) gave noisy credit that the blind `0.12 s` actor could not act on, directly prompting `WorldLoop` (`heading_loop.py`).

### 5.3 `bb_eval` & `WorldLoop` Status

- [`bb_eval/`](file:///home/shiv/Desktop/code/xterra/bb_eval) provides the complete harness code (`bb_harness.py`, `bb_report.py`, `bb_extra.py`, `tm_probe.py`, `bb_sim2sim.py`, `bb_eval.sbatch`), though no executed `results/` artifacts are stored in that directory.
- `WorldLoop` (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-WorldLoop`) and the `407ba13` recipe additions have passing CPU unit tests documented (`tests/test_world_frame.py`, `tests/test_heading_hold.py`, `tests/test_heading_loop.py`, `tests/test_recipe_additions.py`), while the `4,000`-iteration `WorldLoop` GPU run (`train_worldloop.sh` from `model_10500.pt`) remained queued/to-be-executed at the end of this stage.

---

## 6. Key Takeaways & Transition to Next Stage

- **Carry Forward:**
  1. **Closed-loop IMU heading control (`HeadingHold` / `heading_loop.py`):** Exact Euler heading-rate integration + PI loop on `wz_cmd` reduced `7 m/s` drift from `56°` (`10 kg`) and `150°` (`10 kg` side COM) down to `2.7°` and `3.7–4.8°`, passing `137/138` battery gates. Training with the exact same loop in the observation (`WorldLoop`) resolves the mismatch where the frozen actor previously fought external `wz` corrections.
  2. **Mandatory multi-condition drift & terrain gating:** [`drift_check.py`](file:///home/shiv/Desktop/code/xterra/heading_hold/scripts/drift_check.py) (`2/4/7 m/s`, payload/COM corners, `dt = 0.0005 / 0.01 s`, quaternion heading) and full-command terrain/stairs batteries (`eval_battery.py`, `eval_policy_dhav1w.py --terrain all`) must gate every checkpoint.
  3. **Scheduled lateral/yaw floors & stairs (`WorldLoopCfg`) + corner COM & thigh reserve (`407ba13`):** Forcing `cap_y -> 1.5 m/s` and `cap_yaw -> 2.0 rad/s` on a fixed schedule, adding `stairs_up`/`stairs_down` and `ground_shift`, pinning `20%` of payload envs to COM corners (`com_corner_frac=0.2`), and protecting thigh torque headroom (`thigh_torque_reserve`) directly target the `8914` leaderboard fall scenarios.
  4. **Optimizer-preserving warm starts (`runner.py`):** Carrying Adam moments and `alg.learning_rate` prevents catastrophic first-step policy destruction (`4.79 -> 0.96 m/s`).
- **Rejected / Do Not Repeat:**
  1. **World-frame rewards without heading observability (`Skate-World` alone):** Penalizing world drift on a blind `0.12 s` actor degrades cruise speed (`5.73 -> 5.46 m/s`) without curing drift (`10–186°`).
  2. **Late mirror augmentation on asymmetric checkpoints:** Dropped by `mjlab 1.5.3` anyway and collapses already-lopsided policies (`84%` falls); symmetry must be built in from iteration `0` ([`RETRAINING_PLAYBOOK.md`](file:///home/shiv/Desktop/code/xterra/het-implementation/RETRAINING_PLAYBOOK.md#L225)).
  3. **Residual RL over a hand-built low-speed controller (`2601.10723`):** Incompatible with resuming a converged `7 m/s` end-to-end skating policy.
- **Transition to Next Stage:** Launch the `4,000`-iteration `WorldLoop` run ([`scripts/train_worldloop.sh`](file:///home/shiv/Desktop/code/xterra/het-implementation/scripts/train_worldloop.sh) resuming `model_10500.pt` to `14,499`), verify `WorldLoop` exports with `--heading-hold` pass both `drift_check.py` (`≤ 5°`, `≤ 5 m`) and the full `TERRAIN=1` / `eval_battery.py` suite (`0` falls, `0` self-collisions), and clarify with competition organisers whether stateful TorchScript modules (`HeadingHold`) are permitted vs rebuilding from `agent.yaml`.
