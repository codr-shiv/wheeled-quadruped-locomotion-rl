# Implementation #05: TwoFold-Skate v14 (`skate_v14_contact`, LSTM+MLP Skating Gait, 6.01 m/s Unranked)

- **Chronological ID:** `#05`
- **Dates:** `2026-11-08` to `2026-11-09` (skater line Runs 1–14 spanning `2026-11-07 19:20` to `2026-11-08 23:53` UTC+5:30; subsequent follow-up tuning Runs 15–17 on `origin/test/2_fold/skater` on `2026-11-09`)
- **Repository / Branch / Commits:**
  - [`test/test/`](file:///home/shiv/Desktop/code/xterra/test/test) (`main` at `HEAD` [`ad9784b`](file:///home/shiv/Desktop/code/xterra/test/test))
  - Key commits covered:
    - `a637232` → `48aa607` → `c31519d` → `61c1a0d` → `79afcb6` → `c3c603a` → `887aa15`: Initial `TwoFold-Skate` plan review, `WindowRNNModel`, `SkateCfg` v1–v6 (Runs 1–3)
    - `e5792fe` → `eda6139` → `9cccb5a` → `8e1417d` → `303da17` → `88cbd02` → `559fd0c` → `0fd6fa4`: Runs 6–12 (sidestepping unlock, lane rebalance, joint-stop/overspeed limits, `heading_hold`, `thigh_stroke` → `coordinated_stroke`, accuracy-first weights)
    - `7cfe862` / `540c13f` / `0fe41e7` / `c5252f1` / `6ff4704`: **Run 13 (`skate_v13_stroke`, iteration `9,900`)** merged to `main`
    - `dd146c9` / `ad9784b`: **Run 14 (`skate_v14_contact`, iteration `10,100`)** — final `main` submission in `test/test` (`submission/final.pt`, `models/bestmodel.pt`)
    - Upstream leaderboard snapshot recording Team `8914` at `6.01 m/s` (Fell, Not ranked): [`test/latest/README.md`](file:///home/shiv/Desktop/code/xterra/test/latest/README.md#L41-L55) (`2026-11-13`)
- **Folders Covered:**
  - [`test/test/`](file:///home/shiv/Desktop/code/xterra/test/test) (`xterra_loco/mjlab/`, `scripts/`, `submission/`, `models/`, `tests/`, `IMPLEMENTATION_GUIDE.md`, `reward_functions.md`, `README.md`)

---

## 1. Goal & Motivation

Implementation `#05` (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`) sought to break DHAV-Hy's **3.44 m/s pure-rolling hardware ceiling** and achieve competitive top speed (>5.5–6.0 m/s) while satisfying all Inter IIT Tech Meet 15.0 problem-statement (PS) robustness and controllability criteria on one blind policy:

1. **Overcoming the Back-EMF Rolling Wall:** In [`dhav1w_constants.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py#L40-L63) and [`IMPLEMENTATION_GUIDE.md`](file:///home/shiv/Desktop/code/xterra/test/test/IMPLEMENTATION_GUIDE.md#L120-L148), each wheel BLDC motor drops linearly from `14.0 N·m` stall torque to `0 N·m` at `45.0 rad/s` no-load speed. Accounting for `WHEEL_JOINT_FRICTIONLOSS = 0.2` and `WHEEL_JOINT_DAMPING = 0.0339`, free-spin equilibrium occurs at `40.0 rad/s × 0.086 m = 3.44 m/s`. Earlier rolling baseline `B0-B1` (`#04`) reached `3.25 m/s` sustained, and stock curriculum `Phase1` coupled forward speed to terrain levels, trapping policies below `1–3 m/s`. Past `3.44 m/s`, grounded wheels spin into regenerative braking (>45 rad/s) unless the stance legs sweep wheel hubs backward relative to the chassis (`v_body = r·ω_wheel + |v_axle,x^B|`) and swing forward to recover — a **push-glide skating / hybrid trotting gait**.
2. **Replacing Rigid Terrain-Coupled Curricula (`Phase1`) and Pure Rolling (`B0-B1`):** The team built the **TwoFold** curriculum ([`highspeed_twofold_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py), [`twofold_curriculum.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/twofold_curriculum.py), [`twofold_commands.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/twofold_commands.py)) and layered **Skate** propulsion, Bjelonic leg-utility, Chamorro obstacle-goal, and hardware-protection rewards ([`skate_rewards.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py)) on top of a **stateless-reset LSTM(128) + MLP actor** ([`window_rnn.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/rl/window_rnn.py)).
3. **Fixing Late-Stage Bottlenecks (Runs 8–14):** Once skating emerged in Run 3 (`4.86 m/s`), Runs 4–14 successively targeted five concrete problems documented in [`IMPLEMENTATION_GUIDE.md`](file:///home/shiv/Desktop/code/xterra/test/test/IMPLEMENTATION_GUIDE.md#L535-L780):
   - **Lateral leg collapse** (Run 4: `stance_width` and tighter hip relaxation);
   - **Dead sideways/turning gradients** (Runs 5–7: widened kernels, turn lane, `agility_scale` penalty relaxations);
   - **Calf motor saturation / end-stop slamming at ~4.9 m/s** (Runs 8–13: `joint_stop_proximity`, `hip_thigh_overspeed`, `calf_overspeed`, `coordinated_stroke`, eased leg action-rate/smoothness);
   - **High-speed heading drift** (Runs 8, 12, 14: `heading_hold`, heading-referenced position goal, `straight_line_bias`);
   - **Excessive airtime at 7 m/s** (Run 14: 53% zero-wheel-contact time in Run 13 → `coordinated_stroke` averaged over all 4 legs at weight `5.0`, `stride_air_time` halved `0.5 -> 0.25`, `entropy_coef` halved `0.0025 -> 0.0012`).

---

## 2. Architecture, Observation/Action Space & Training Setup

### 2.1 Actor & Critic Networks
Defined in [`window_rnn.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/rl/window_rnn.py), [`rl_cfg.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py), and [`submission/agent.yaml`](file:///home/shiv/Desktop/code/xterra/test/test/submission/agent.yaml):

- **Actor (`WindowRNNModel`, `ACTOR_ARCH=lstm`):**
  - Unpacks the fixed `360`-dim **term-major, oldest-first** observation vector into `(B, 6, 60)` via `term_major_to_frames(x, (3, 3, 3, 16, 16, 16, 3), 6)`.
  - Runs a 1-layer `nn.LSTM(input_size=60, hidden_size=128, batch_first=True)` over the 6 frames (`0.12 s` history at `50 Hz`).
  - **Stateless between control steps (`is_recurrent = False`):** Hidden/cell states are reset to zero at every inference call; only intra-window sequence encoding is performed.
  - Concatenates the final LSTM output `out[:, -1]` (`128`-dim) with the newest frame `seq[:, -1]` (`60`-dim) into a **`188`-dim** latent vector, feeding an MLP head `188 -> 512 -> 256 -> 128 -> 16` with `ELU` activations (`obs_normalization: false`).
  - **Footprint & Speed:** `360,336` parameters (~`1.4 MB`, TorchScript file `submission/final.pt` is `1,463,917` bytes), ~`0.84 M` multiply-adds per step (`0.13 ms` measured on workstation CPU, estimated `0.5–1.5 ms` on Raspberry Pi 5 within the `20 ms` control period).
  - **TorchScript Export:** [`TorchWindowRNNActor`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/rl/window_rnn.py#L108-L138) scripted via `scripts/export_final.py` (`torch.jit.script`, matching eager inference within `< 1e-6`), preserving the exact `(B, 360) -> (B, 16)` deterministic mean contract.
- **300-Iteration Architecture Ablation (`train_hs_dhav1w.sh`, `IMPLEMENTATION_GUIDE.md`):** Starting from the same checkpoint (`4096` envs, seed `1`), `MLP / GRU / LSTM` ended at reward `13.4 / 13.9 / 14.7`, tracking error `0.47 / 0.47 / 0.44 m/s`, and falls `16% / 17% / 15%`. Although MLP was `1.5×` faster per iteration, LSTM was selected as default (`ACTOR_ARCH=lstm`) because training time was not limiting.
- **Action Distribution:** Diagonal `GaussianDistribution` (`std_type: scalar`, `init_std: 1.0`, `std_range: (1e-6, 2.0)`). The tight upper cap `2.0` (lowered from `4.0` in `Phase1`) limits wheel setpoint exploration noise to `2.0 × 5.0 = ±10 rad/s` and zeroes per-dim entropy gradient above `2.0` ([`rl_cfg.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py#L173-L191)).
- **Critic (`MLPModel`):** Asymmetric privileged critic `414 -> 512 -> 256 -> 128 -> 1` with `ELU` activations (`obs_normalization: false`).

### 2.2 Observation & Action Contracts
From [`submission/deploy.yaml`](file:///home/shiv/Desktop/code/xterra/test/test/submission/deploy.yaml), [`submission/MODEL_CARD.md`](file:///home/shiv/Desktop/code/xterra/test/test/submission/MODEL_CARD.md), and [`phase1_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py):

- **Actor Observation (`360` dims = `6 × 60` term-major, clipped `[-100, 100]`, wrapped by `nan_guard.py`):**
  1. `velocity_commands` (`3`): `[vx, vy, wz]`
  2. `base_ang_vel` (`3`): IMU angular velocity, `scale=0.25`, uniform noise `[-0.2, 0.2]`
  3. `projected_gravity` (`3`): uniform noise `[-0.05, 0.05]`
  4. `joint_pos_rel` (`16`): relative to `default_joint_pos` with wheel positions zeroed (`joint_pos_rel_without_wheel`), `biased=True`, uniform noise `[-0.01, 0.01]`
  5. `joint_vel_rel` (`16`): `scale=0.05`, uniform noise `[-0.5, 0.5]`
  6. `last_action` (`16`): previous raw action (`clip_actions=100.0`)
  7. `pose_commands` (`3`): `[height_dev, pitch, roll]` (nominal height `0.44049 m`, pinned to `0.0` when `|cmd_x| > 2.5` or `|target_x| > 2.5 m/s`)
- **Critic Observation (`414` dims, noise-free):** Newest `60`-dim actor frame + `base_lin_vel * 2.0` (`3`) + `height_scan` (`187` rays) + `foot_air_time` (`4`), `foot_contact` (`4`), `foot_contact_forces` (`12`) + `foot_terrain_history` (`3×3` patch × `4` frames = `144`).
- **Action Space (`16` dims, 50 Hz):** Interleaved per-leg order `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)`.
  - `Pos_{FL,FR,RL,RR}`: `JointPositionActionCfg`, `use_default_offset=True`, scales `0.125` (hip), `0.25` (thigh/calf).
  - `Vel_{FL,FR,RL,RR}`: `JointVelocityActionCfg`, `scale=5.0`, `use_default_offset=True`, per-joint clip `[-45.0, 45.0] rad/s`.
- **Default Stance (`INIT_STATE`, `init_pos_z = 0.45 m`):** `hip = 0.0`, `thigh = 0.65 (front) / 0.87 (rear)`, `calf = -1.44 (front) / -1.37528 (rear)` → grounded base height `0.44049 m`, left-right track width `0.395 m`.

### 2.3 Physics, Actuator Model & PPO / Resume Chain
- **Physics Stack:** `mjlab 1.5.3`, `MuJoCo 3.10.0`, `MuJoCo-Warp 3.10.0.3`, `Warp 1.15.0`, `rsl-rl-lib 5.4.0`, `PyTorch 2.13.0`, `Python 3.12.16` on `1× NVIDIA RTX A4000` (~`6.2 s/iter` thermally throttled at ~`95 °C` vs ~`4.4 s/iter` unthrottled). `sim_dt = 0.005 s`, `decimation = 4`, `policy_dt = 0.02 s` (`50 Hz`), `episode_length_s = 14.0 s` (`700` policy steps, two `7.0 s` command segments).
- **Actuators (`DcMotorActuatorCfg`, linear BLDC torque-speed droop, hardware constants untouched):**
  - Hip & Thigh: `kp=40.0`, `kd=1.0`, `effort=40.0 N·m`, `no_load=19.0315 rad/s`, `armature=0.013841`, action lag `1–4` physics steps (`5–20 ms`).
  - Calf (2:1 gearbox): `kp=40.0`, `kd=1.0`, `effort=80.0 N·m`, `no_load=9.51575 rad/s`, `armature=0.013841`, action lag `1–4` physics steps.
  - Wheel (`r = 0.086 m`): `kp=0.0`, `kd=0.5`, `effort=14.0 N·m`, `no_load=45.0 rad/s`, `WHEEL_MAX_SPEED=40.0 rad/s` (`3.44 m/s`), `WHEEL_JOINT_FRICTIONLOSS=0.2`, `WHEEL_JOINT_DAMPING=0.0339`, `armature=0.01`.
- **PPO Settings ([`submission/agent.yaml`](file:///home/shiv/Desktop/code/xterra/test/test/submission/agent.yaml)):**
  - `num_envs = 4096` × `num_steps_per_env = 24` = `98,304` transitions/iter (`seed = 42`).
  - `learning_rate = 1e-3`, `schedule = adaptive` (`desired_kl = 0.01`), `num_learning_epochs = 5`, `num_mini_batches = 8`, `gamma = 0.99`, `lam = 0.95`, `clip_param = 0.2`, `value_loss_coef = 1.0`, `use_clipped_value_loss = true`, `max_grad_norm = 1.0`, `optimizer = adam`.
  - `entropy_coef`: `0.01` (Runs 1–2) → `0.005` (Runs 3–4) → `0.0025` (Runs 5–13) → **`0.0012`** (Run 14, `dd146c9`).
- **Training Continuity:** Run 2 warm-started (`--warm_start`) from Run 1's `model_200.pt`; Run 3 started from the same `model_200.pt`; **Runs 4 through 14 formed one continuous `--resume` chain** (preserving optimizer state, iteration count, and `_xt_speed_twofold` curriculum state via [`runner.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/rl/runner.py#L201-L345)). Run 14 (`skate_v14_contact`) resumed from `2026-11-08_19-03-59_skate_v13_stroke/model_9900.pt` to iteration `10,100` (with `deploy.yaml` reporting `twist_command.lin_vel_x = [-2.0, 7.2]`, vs `[-2.0, 7.0]` at Run 13 iter `9,900`).

---

## 3. Reward, Curriculum & Sim-to-Real Design

### 3.1 Three-Layer Task Composition & Active Reward Table (50 Terms in Run 14)
`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate` is built in three layers inside [`highspeed_twofold_env_cfg.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py) and [`twofold_curriculum_cfg.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py):
1. `dhav1w_phase1_highspeed_env_cfg()` (25 starter terms, `max_lin_vel=12.0` divergence guard)
2. `apply_common_fixes()` (speed-gated anti-lift wrappers, segment-aware progress/EMA, CoT, 70° fall termination + `-250` penalty, `self_collision`, `nan_guard`, PS push/friction/terrain)
3. `apply_skate()` (Bjelonic, Chamorro, SKATER/AMP-PPO, and Run 8–14 thrust/motor/heading terms)

Exact active terms and weights at Run 14 (`ad9784b`, `dt = 0.02 s`):

| Group | Term | Weight | Key Mechanism / Run Change |
|---|---|---|---|
| **Tracking (11)** | `track_lin_vel_x` | `+1.0` | `exp(-e²/σ²)`, `σ = clip(0.25·|cmd|, 0.1, 1.875)` (Run 11: `k` `0.4 -> 0.25`) |
| | `track_lin_vel_x_lin` | `+0.3` | `clamp(1 - |e| / max(1, |cmd_x|+1), 0, 1)` |
| | `track_lin_vel_x_filtered` | `+0.5` | EMA `v_f = 0.9 v_f + 0.1 v`, `k=0.4` (Run 3 / Cheng 2026) |
| | `track_avg_lin_vel_xy` | `+0.5` | 1 s segmented EMA, `k=0.25, std_max=1.2656` |
| | `low_speed_linear` | **`+4.0`** | `clamp(1 - |e_xy| / max(1.0, 0.3|cmd|), 0, 1)` for `0.1 < |cmd| ≤ 7.5` (Run 8→9→11) |
| | `low_speed_precision` | `+0.5` | `exp(-(|e_xy|/0.15)²)` for `0.1 < |cmd| ≤ 3.0` (Run 5) |
| | `speed_beyond_rolling` | **`+2.0`** | `clamp((vx - 3.2)/(cmd - 3.2), 0, 1)` for `cmd > 3.4` (Run 4→6) |
| | `directional_progress` | `+1.0` | Segmented HWM progress capped at `|cmd|`, `max_rate=7.5` |
| | `track_lin_vel_y` / `_lin` | `+1.5` / `+1.2` | `std=(0.3, 0.5)` / linear `scale=2.5` (Run 5→11) |
| | `track_ang_vel_z` / `_lin` | `+1.5` / **`+3.0`** | `std=(0.3, 0.8)` / linear `scale=1.0` (Run 5→11) |
| | `off_direction` | `-0.5` | Penalizes uncommanded lateral motion (`dead_zone=0.1`) |
| **Skate & Gait (7)** | `coordinated_stroke` | **`+5.0`** | Grounded rearward axle sweep `-v_x^B/3.5 · exp(-(v_z/0.8)²)` averaged over **all 4 legs**, ramped on `cmd (3.4→4.0)` and `vx (3.2→3.8)` (Run 10→12→13→14; replaced `thigh_stroke`) |
| | `leg_utility_swing` | `+0.5` | Bjelonic ellipse `(λ_par=0.20, λ_perp=0.10, u_bar=0.25)`; negative branch relaxed up to 80% by `agility_scale` (Run 6) |
| | `neighbor_swing` | `-0.5` | Penalizes simultaneous airborne adjacent pairs `(FL,FR), (RL,RR), (FL,RL), (FR,RR)` |
| | `diagonal_stroke` | `+0.2` | Rewards `(FL&RR)` or `(FR&RL)` airborne, ramped `3.0→3.6 m/s` |
| | `stance_leg_push` | `+0.3` | Grounded rearward axle sweep gated per-wheel on `|ω| ∈ [34, 40] rad/s`, `cmd > 1.0` |
| | `stride_air_time` | **`+0.25`** | `clamp(t_air - 0.10, 0, 0.30)/dt` at landing, ramped `3.0→3.6 m/s` (Run 14: `0.5 -> 0.25`) |
| | `touchdown_slip` | `-0.02` | `|v_axle,x - ω·r|` at landing after `≥ 0.05 s` air, ramped `2.0→3.0 m/s` |
| **Chamorro Goal (3)** | `segment_position_goal` | `+2.0` | `(1/2)/(1 + |e|²)` in last `2.0 s` of 7 s segment along `_heading_ref` (Run 12) |
| | `position_progress` | `+0.5` | `(|e|_{t-1} - |e|_t)/dt` clipped `[-2, 2]` |
| | `position_stall` | `-1.0` | `|v| < 0.1`, `|cmd| > 0.3`, `|e| > 0.5 m` |
| **Drift & Motor Limits (5)** | `straight_line_bias` | **`+1.5`** | `exp(-(wz_f/0.10)² - (vy_f/0.20)²)` (`τ=0.5 s` LPF) on straight cmds `2.5→3.5 m/s` (**New Run 14**) |
| | `heading_hold` | **`-2.5`** | `min(|wrap(yaw - heading_ref)|, 0.5)`, ramped `2.0→3.0 m/s` (Run 8→12) |
| | `joint_stop_proximity` | `-5.0` | `relu(0.1 - dist_to_hard_stop)` over all 12 leg joints (Run 8) |
| | `hip_thigh_overspeed` | `-2.0` | `relu(|dq|/19.0315 - 0.9)` (Run 8) |
| | `calf_overspeed` | `-2.0` | `relu(|dq|/9.51575 - 0.9)` (Run 8) |
| **Posture, Contacts, Energy, Safety (24)** | `alive` | `+0.5` | Constant per-step survival bonus (Run 3) |
| | `stance_width` | `-1.0` | Keeps FL-FR and RL-RR axle `y` spacing in `[0.30, 0.55] m` (Run 4) |
| | `fall` / `self_collision` | `-250` / `-1.0` | `bad_orientation > 70°` (`-5.0` per fall); `self_contact` sensor count |
| | `base_height` / `flat_orientation` / `lin_vel_z` / `ang_vel_xy` | `-15` / `-2.5` / `-2.0` / `-0.05×(1→3)` | `ang_vel_xy` triples from `2→5 m/s` |
| | `joint_deviation_hip` / `joint_pos_penalty` | `-0.4` / `-0.5` | Speed-gated (`2.5→3.4 m/s`, relax `0.5`/`0.8`) + `agility_scale` (`0.8`/`0.7`) |
| | `stand_still` / `no_command_motion` | `-0.5` / `-0.005` | Quiet calibrated stance at zero command |
| | `wheel_air_dwell` / `wheel_contact_cycles` / `soft_landing` / `grf` | `-1.0` / `-0.005` / `-0.002` / `-2e-5` | Speed-gated (`0.9`/`0.9`/`-`/`0.5`) + `agility_scale` (`0.8`/`0.8`) + `stall_relax=0.85` |
| | `action_rate` / `smoothness` / `wheel_*` / `joint_torques` | `-0.06` / `-0.03` / `-0.0075` / `-0.00375` / `-2e-5` | `smoothness_scale=0.75`; leg terms eased by `60%` (`action_relax=0.6`) over `4.0→5.5 m/s` (Run 13) |
| | `cost_of_transport` | `-0.4` | `|τ·q̇| / (22.914·9.81·max(|v|,0.5))`, eased `1.0 → 0.3` per-env over `|cmd_x| ∈ [3.5, 4.5]` (Run 6) |

### 3.2 Two-Fold + Robustness Curriculum & Sim-to-Real Design
1. **Fold 1 (Banded Range Gates, [`twofold_curriculum.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/twofold_curriculum.py)):**
   - Independent caps: `cap_x` (`1.0 → 7.5 m/s`, step `0.2`, reverse `≤ 2.0`), `cap_y` (`0.5 → 1.0 m/s`, step `0.1`), `cap_yaw` (`0.5 → 2.0 rad/s`, step `0.1`).
   - Evaluated every `350` steps (~`14.6` iterations) using **settled** steps on easier ground (`row ≤ 9`, excluding `"drop"` and `"obstacles"`).
   - Expand requires **2 consecutive passes**: `mean|err| ≤ max(0.14·mean_tgt, 0.15)` (Run 10b tightened `0.20 -> 0.12`; Run 12 set `0.14`), top-band falls `≤ 15%` (`≤ 8%` once `cap_x ≥ 3.4`), plus regression guards `lo_err ≤ 0.25 m/s` (on `0.15–0.5 m/s`) and `stand_speed ≤ 0.25 m/s`. Shrinks on `> 35%` error or `> 30%` falls.
2. **Fold 2 (Command Shaping & Lanes, [`twofold_commands.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/twofold_commands.py)):**
   - **Acceleration Ramps:** `accel_x ∈ [1.0, 4.0] m/s²`, `accel_y = 2.0 m/s²`, `accel_yaw ∈ [1.0, 4.0] rad/s²`.
   - **ACS Leash (`75%` of segments):** Forward command leads `v_x` by at most `leash_dv = 1.0 m/s` while accelerating (unleashed during braking).
   - **Delayed Yaw (`50%`):** `1.0–3.0 s` delay; **Rollover Yaw Cap:** `|ω_z| ≤ max(0.3, 3.0 / |cmd_x|)` (computed from quasi-static rollover with `+14 cm` payload: `g · 0.198 / 0.55 ≈ 3.5 m/s²`).
   - **Population Lanes:** Standing (`15%`), Low-speed (`15%`), At-cap (`35%` from Run 7, up from `25%`), Probe (`5%`, ungraded), Dash (`20%` of episode starts: step to `0.7–1.0 × cap_x`), Skate-practice (`10%`, `3.6–4.5 m/s` leashed from iter 0, ungraded), Turn (`10%` from Run 7, down from `20%` in Runs 5–6).
3. **Fold 3 (`rho` Robustness-First) & Terrain:**
   - `rho` steps by `0.025` when healthy (`falls ≤ 12%`) and retreats if `falls > 25%`, scaling COM (`±2.5 cm → ±7 cm xy`, `+10 cm → +14 cm z`), lateral pushes (`50–120 N → 150–300 N` for `0.08–0.12 s` every `4–8 s` at `+0.1 m` trunk offset via [`disturbances.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/disturbances.py)), and wheel friction (`0.3–1.2 → 0.15–1.25`).
   - **Speed Lock & Anti-Stall:** `cap_x` locked at `2.0 m/s` and terrain held at `row ≤ 5` until `rho ≥ 0.8` or `60` locked decisions (~`875` iters), latching permanently open.
   - **Payload Mass:** Full PS band (`-1` to `+12 kg` on `7.312 kg` trunk, `10%` unloaded) resampled globally every `4–6 s` from iteration 0.
   - **Terrain (`border_width = 110 m`, `20` rows):** `flat` (`25%`), `random_rough` (`0.5–10 cm`, `30%`), `hf_pyramid_slope` / `_inv` (`20°`, `10%` each), `obstacles` (`2–10 cm`, `15%`), `drop` (`0.1–0.3 m`, `10%`). **Notably, no stairs column was included** in Runs 1–14. `terrain_levels_tracking` promotes on `<20%` displacement error and demotes on falls or `>50%` error.

---

## 4. Relation to Research Papers

| Source Paper | Core Concepts in Literature | Adopted / Modified / Rejected in `TwoFold-Skate` |
|---|---|---|
| **Li et al. (2026), *MUJICA*** ([`2605.13058`](file:///home/shiv/Desktop/code/xterra/takeaways/2605.13058_mujica_wheeled_legged_multiskill.md)) | 16-DoF Go2-W (12 leg pos + 4 wheel vel); GRU over 6-frame history estimating velocity, wheel-ground distance, collisions + SwAV latent; P3O constraint critic for DC-motor limits and thigh/calf collisions; terrain curriculum + DR. | **Adopted/Adapted:** Same 16-DoF action split and 6-frame blind observation window (`360`-d), encoded via `WindowRNNModel` (`LSTM(128)`) inside `final.pt`. **Already satisfied:** BLDC torque-speed limits enforced by `DcMotorActuatorCfg`. **Rejected:** Explicit estimator heads/SwAV auxiliary loss and P3O constraint critic were omitted (handled instead via PPO rewards + `joint_stop_proximity` / `joint_speed_over_no_load`), and skill indicator $\zeta$ was omitted as single-task velocity tracking needs no skill selector. |
| **Shin et al. (2023/2024), *KAIST Hound*** ([`2312.17507`](file:///home/shiv/Desktop/code/xterra/takeaways/2312.17507_actuator_constrained_rl_hound.md)) | BLDC torque-speed Motor Operating Region (MOR) clipping (`4.5 → 6.5 m/s` ablation); command ramp over 1 s from standstill; widening curriculum beyond target (`7.0 m/s` for `6.5`); speed-scaled tracking weights; trot gait reward; pre-touchdown contact velocity; smoothness terms. | **Adopted/Adapted:** Preserved `DcMotorActuatorCfg` linear BLDC droop untouched; widened `x_limit` to `7.5 m/s` (`>6 m/s` target); used `low_speed_linear` (`width = max(1.0, 0.3|cmd|)`) and `speed_beyond_rolling` so high-speed tracking gradients do not vanish against penalties; adopted `diagonal_stroke` (gated `3.0–3.6 m/s` only, avoiding forcing leg lifts in rolling regime). **Modified:** Used `1–4 m/s²` randomized ramps + `20%` standing-start dash lane instead of fixed 1 s ramp and 25% continued-state resets; kept `50 Hz` fixed control rate (`100–1000 Hz` inapplicable). |
| **Tao et al. (2026), *BlackPanther2 ACS*** ([`2609.13289`](file:///home/shiv/Desktop/code/xterra/takeaways/2609.13289_speed_limit_actuator_acs.md)) | **Adaptive Command Scheduling (ACS)** (`v_cmd ∈ [v_curr - Δv, v_curr + Δv]`, `Δv = 1.0 m/s`); two-stage curriculum; Stage II regularisers (`ang_vel_xy` up-weighted); asymmetric critic; accelerate-hold-decelerate protocol. | **Adopted:** ACS directly implemented as Fold 2's `75%` forward `leash_frac` with `leash_dv = 1.0 m/s` (active during acceleration, released for braking) and on the `10%` skate-practice lane; `ang_vel_xy_speed_scaled` (`×1 → ×3` over `2–5 m/s`) mirrors Stage II roll/pitch damping; asymmetric critic (`414` vs `360`). **Rejected:** Refined dq-axis / magnetic-saturation motor model (hardware constants fixed by PS) and explicit VAE estimator. |
| **Bjelonic et al. (2021), *Wheeled ANYmal MPC*** ([`2010.06322`](file:///home/shiv/Desktop/code/xterra/takeaways/2010.06322_whole_body_mpc_gait_generation.md)) | Kinematic leg utility ellipse `u_i` triggering swing when reach depletes, plus neighboring-legs support rule. | **Adopted as RL Rewards:** Translated into stateless FK ellipse `leg_utility_swing` (`λ_par=0.20, λ_perp=0.10, u_bar=0.25`) + `neighbor_swing` (`-0.5`), combined with custom `stance_leg_push` / `coordinated_stroke` to induce push-recover skating above `3.44 m/s`. |
| **Chamorro et al. (2024)** (`arXiv:2402.06143`, cited in [`skate_rewards.py`](file:///home/shiv/Desktop/code/xterra/test/test/xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L20-L30) & plan) | Position-based goal in last `T_r = 2 s`, stall penalty, asymmetric critic, friction ceiling (`≤1.25`) to prevent unrealistic step-edge grip climbing. | **Adopted/Adapted:** `segment_position_goal` (`T_r=2 s`, integrated along `_heading_ref`), `position_stall`, `position_progress` (potential-based shaping per **Ng et al. 1999**), and `friction_hi_range=(1.2, 1.25)`. Rejected boolean stair-mode obs (breaks `360`-d contract) and hand-coded lift rewards. |
| **Li & Bai (2026), *S-Cheetah*** ([`2605.27909`](file:///home/shiv/Desktop/code/xterra/takeaways/2605.27909_s_cheetah_active_spine_gallop.md), "Paper 4" in `twofold_curriculum_cfg.py`) | Independent per-axis range curricula, `a_max`-limited command ramp, delayed yaw start. | **Adopted:** Directly inspired Fold 1 independent `x/y/yaw` gates and Fold 2 `accel_*` ramps + `1–3 s` `delayed_yaw_frac=0.5`. |
| **Gu et al. (2026), *SKATER*** (`2601.04948`) & **Cheng et al. (2026), *AMP Roller-Skating*** (`2607.10815`) (cited in [`IMPLEMENTATION_GUIDE.md`](file:///home/shiv/Desktop/code/xterra/test/test/IMPLEMENTATION_GUIDE.md#L414-L520) & plan v6) | `alive` survival bonus (`0.15` / `0.5`); `feet_too_near / too_far` width bounds; low-pass filtered `track_lin_vel_x_filtered` (`v_f = 0.9 v_f + 0.1 v`) to tolerate intra-stroke speed ripple. | **Adopted:** `alive` (`+0.5`), `stance_width` (`[0.30, 0.55] m`), `track_lin_vel_x_filtered` (`alpha=0.1`). **Rejected:** SKATER's axial (lateral) wheel-slip penalty (non-steerable DHAV wheels must scrub laterally during yaw). |
| **Rudin et al. (2021)** ([`2109.11978`](file:///home/shiv/Desktop/code/xterra/takeaways/2109.11978_rudin_massively_parallel_rl.md)), **Margolis et al. (2022)**, **Fu et al. (2021)** ([`2111.01674`](file:///home/shiv/Desktop/code/xterra/takeaways/2111.01674_energy_minimization_emergent_gaits.md)) | 4096×24 GPU PPO, timeout bootstrapping, `feet_air_time`, lightweight action-rate, mechanical-power CoT `\|τ·q̇\|/(mgv)`. | **Adopted:** `rsl_rl` 4096×24 PPO stack, `nan_guard` timeout truncation, `stride_air_time`, `smoothness_scale=0.75`, and `cost_of_transport_phased`. |

---

## 5. Experiments, Results & Failure Modes

### 5.1 Progression Across Runs 1–14
Documented in [`IMPLEMENTATION_GUIDE.md`](file:///home/shiv/Desktop/code/xterra/test/test/IMPLEMENTATION_GUIDE.md#L498-L789) and [`origin/test/2_fold/skater`](file:///home/shiv/Desktop/code/xterra/test/test):

| Run | Line / Setup | Key Changes | Outcome (MuJoCo Deterministic / Evaluator) |
|---|---|---|---|
| **Runs 1–2** (`skate_overnight`, `skate_v2_ws200`) | Scratch → warm-start from iter 200 | Tested `rho_first` + `Bjelonic/Chamorro` terms; Run 2 halved smoothness and delayed terrain | Run 1 reward collapsed `19.9 → 0.1` (0–990) as `rho` (`0→0.8`) and terrain (`0.9→8.2`) ramped together; Run 2 std blew up `0.55 → 0.78` (`wheel std 1.38`). |
| **Run 3** (`skate_v3_ws200`) | Warm-start from Run 1 iter 200 (`887aa15`) | `entropy_coef 0.01→0.005`, `std_max 4→2`, `alive +0.5`, `track_lin_vel_x_filtered +0.5` | Noise stabilized (`0.49`); `rho=1.0` at iter 1,000; **skating emerged** (`4.23` at 2k, `4.72` at 4k, `4.86 m/s` at 5k); stopped at `5,829` due to legs closing inward and rolling over. |
| **Run 4** (`skate_v4_resume`) | Resume from 5,800 | `stance_width -1.0`, `relax_hip 0.9→0.5`, `speed_beyond_rolling +1.0` | Iter `5,900` reached **`5.01 m/s`** (0 falls), but `sideways ≈ 0 m/s`, `turning ≈ 0–0.2 rad/s`, forward `14%` short at `1–3 m/s`, noise crept `0.578→0.60`. |
| **Runs 5–7** (`skate_v5_turns` → Run 7) | Resume from 5,900 → 6,400 → 6,900 | Widened `y`/`yaw` kernels, `turn_lane` (`20% → 10%`), `entropy 0.0025`, `agility_scale` relaxations, per-env CoT, `atcap 35%` | Turning rose (`0.11→0.37 rad/s`); **sidestepping unlocked at iter 6,800** (`0.39`, peaking `0.50 m/s` at 7,100); Run 7 held `4.90 m/s` max, `3.8%` top falls, but drifted `4–21 m` sideways in 10–12 s. |
| **Runs 8–10b** | Resume 7,100 → 7,200 → 7,300 | `low_speed_linear`, `joint_stop_proximity`, `overspeed`, `heading_hold`, `x_limit=7.5`, `thigh_stroke` → `coordinated_stroke`, `x_up_rel 20%→12%` | Run 8 reached `4.99 m/s`; Run 9 stalled at `5.03 m/s` (front knees fought thighs 57–74% of stance); Run 10 reached `5.12 m/s` (`5.17` motor probe); Run 10b reset cap `6.6→5.8`. |
| **Runs 11–12** | Resume 7,300 → 7,600 | `low_speed_linear ×4`, `track_std_k 0.25`, `yaw_lin ×3`, `coordinated_stroke` body-gated (`3.2–3.8 m/s`) + `sigma_z=0.8`, `heading_hold -2.5` | Run 11 (`7,600`): `5.23 m/s`, `1–5 m/s` reached `0.89/1.85/2.73/3.78/4.60`. Run 12 (`7,900–8,000`): **`5.32 m/s`** (`5.28` at 8k), drift cut from `9–22 m` to `2.2–11.7 m`. |
| **Run 13** (`skate_v13_stroke`) | Resume from 8,000 (`7cfe862`) | `coordinated_stroke 1.5→2.5`, `action_relax=0.6` (`4.0→5.5 m/s`) | Iter `9,500` reached `5.59 m/s` probe; **iter `9,900`** reached `5.57 m/s` probe / **`5.65 m/s`** evaluator (**92/92 runs, 0 falls**), sideways `+0.47/-0.49` at `±0.5`, turning `+0.25/-0.30`. |
| **Run 14** (`skate_v14_contact`) | Resume from 9,900 (`dd146c9`, `ad9784b`) | `coordinated_stroke` mean over all 4 legs (`weight 5.0`), `stride_air_time 0.5→0.25`, `straight_line_bias +1.5`, `entropy 0.0012` | **Iter `10,100` (`submission/final.pt`):** **`5.78 m/s`** in local evaluator (`0/41` flat falls, **`2/51` terrain falls on stairs**); later iter `10,500` hit `5.83 m/s`; **`6.01 m/s` on official leaderboard (Fell, Not ranked)**. |

### 5.2 Exact Benchmark Comparison: Run 13 (Iter 9,900) vs Run 14 (Iter 10,100)
From [`submission/MODEL_CARD.md`](file:///home/shiv/Desktop/code/xterra/test/test/submission/MODEL_CARD.md#L69-L150) (`TERRAIN=1 scripts/eval_hs_dhav1w.sh submission/final.pt`, CPU MuJoCo, 8 s/command, 2.5 s transient discarded) and commit [`c5252f1`](file:///home/shiv/Desktop/code/xterra/test/test) (Run 13 `MODEL_CARD.md`):

| Evaluation Slice | Run 13 (`skate_v13_stroke` @ 9,900) | Run 14 (`skate_v14_contact` @ 10,100) |
|---|---|---|
| **Overall Pass / Falls** | **92 runs, 0 falls** (flat + terrain + high-speed) | **41/41 flat (0 falls); 49/51 terrain (2 falls, both on stairs)** |
| **Forward (official `-2..3 m/s`)** | `-2.01`, `-0.97`, `-0.47`, `-0.02`, `0.46`, `0.93`, `1.43`, `2.03`, `2.21`, `2.78` | `-1.96`, `-0.93`, `-0.46`, `-0.00`, `0.44`, `0.88`, `1.48`, `1.93`, `2.36`, `2.85` |
| **Forward (`3.5..7.0 m/s`, 8 runs)** | `3.45`, `3.95`, `4.35`, `4.76`, `5.17`, `5.47`, `5.63`, **`5.65`** | `3.45`, `3.90`, `4.29`, `4.69`, `5.15`, `5.60`, `5.77`, **`5.78`** |
| **Sideways (`-1.5..+1.5 m/s`)** | `-1.20`, `-0.86`, `-0.49`, `0.00`, `0.47`, `0.93`, `1.31` | `-1.16`, `-0.96`, `-0.51`, `-0.00`, `0.45`, `0.94`, `1.51` |
| **Turning (`-2.0..+2.0 rad/s`)** | `-0.58`, `-0.81`, `-0.67`, `-0.30`, `0.00`, `0.25`, `0.77`, `0.29`, `0.59` | `-0.84`, `-1.02`, `-0.78`, `-0.31`, `0.00`, `0.25`, `0.76`, `0.95`, `1.26` |
| **Uneven Terrain (`-1.5..2.0 m/s`)** | `0/17` falls (`-1.48 .. 1.90 m/s`) | `0/17` falls (`-1.43 .. 1.88 m/s`) |
| **Stairs (`-1.5..2.0 m/s`)** | `0/17` falls (reached `0.63 m/s` at `2.0 cmd`) | **`2/17` falls** (forward `2.0 m/s`, sideways `+1.0 m/s`; `0.19 m/s` at `2.0 cmd`) |
| **Randomised `5.5 m/s` (12 s, `sim2sim`)** | 3/3 no falls; drift `3.5 m` (nom), `27.0 m` (12 kg, μ=0.5, 250 N), `7.6 m` (10 kg, μ=1.0, 250 N) | 4/4 no falls; drift `11.4 m` (nom), `18.6 m`, `17.0 m`, `18.2 m` |
| **Official Leaderboard (`2026-11-13`)** | — | **`6.01 m/s`**, `Fell = yes`, `Self-collision = no` (**Not ranked**) |

### 5.3 Diagnosed Failure Modes
1. **Stair Fall & Zero Stair Climbing:** Because the training terrain generator (`_terrain`) had no stairs column (`flat`, `random_rough`, `20°` pyramid slopes, `2–10 cm` discrete obstacles, `0.1–0.3 m` drops), Run 14's `10,100` policy achieved only `0.19 m/s` at `2 m/s` on stairs and fell twice (`2 m/s` forward, `+1 m/s` sideways), disqualifying the `6.01 m/s` leaderboard run.
2. **Knee Saturation & Asymmetric Gait at `~5.8–6.0 m/s`:** Detailed physics probing of Run 14 iter `10,100` documented in `origin/test/sub1_robust:IMPLEMENTATION_GUIDE.md` showed `5.92 m/s` cruise (no payload, 6 s transient discarded; `5.66 / 5.36 / 5.23 m/s` at `5 / 10 / 12 kg`), driven by `~3.3 m/s` wheel roll + `~2.6 m/s` leg sweep at `~3.2 Hz`. Front thighs sat on their torque-speed limit `72–74%` of stance, rear calves sat on their limit `41–54%` of stance (`60–89%` at `12 kg`), return-swing calves hit `104–108%` of no-load speed, and diagonal duty factors were asymmetric (`91 ms` FL / `106 ms` RR vs `60 ms` FR / `40 ms` RL).
3. **Blind Heading Drift (`11.4–18.6 m` over `12 s` at `5.5 m/s`):** Because the 360-d actor has no global heading input, asymmetric strokes and offset payloads accumulate yaw errors into multi-meter lateral displacement.
4. **ACS Leash Gradient Flattening at High Targets:** With `leash_frac = 0.75` and `leash_dv = 1.0 m/s`, once the target exceeds measured speed by `>1 m/s`, the shown command tracks only `1 m/s` ahead of `v_meas`, flattening tracking reward slope (`0.55` vs `3.35` reward per `m/s` between `5.5` and `6.2 m/s`).

---

## 6. Key Takeaways & Transition to Next Stage

1. **Carried Forward:**
   - **Stateless `WindowRNNModel` (`LSTM(128)`) + `MLP 512-256-128`** kept the `360 -> 16` deploy contract intact while cleanly extracting temporal contact/velocity cues from the 6-frame window.
   - **Two-Fold+ Curriculum + `rho_first` + Anti-Stall (`60` decisions):** Decoupling speed caps from terrain rows, gating on settled top/low/standing bands, and isolating a `10%` leashed `skate_frac` lane from iteration 0 reliably unlocked skating without destabilizing robustness.
   - **Physics-First Reward Engineering:** Aligning rewards with BLDC motor curves (`coordinated_stroke`, `joint_stop_proximity`, `joint_speed_over_no_load`, `cost_of_transport_phased`), `agility_scale` relaxations, and `entropy_coef` / `std_range` noise capping enabled simultaneous high-speed skating, backward rolling, and sidestepping in a single policy.
2. **Rejected / Reverted in Immediate Follow-Ups (`origin/test/2_fold/skater` Runs 15–17):**
   - **Run 15** added ascending stairs (`3–12 cm`), mirror loss (`0.02`), and `coordinated_stroke` weight `7.0` (`1.5×` rear); stairs halved simulation throughput (`15,800 → 6,650 steps/s`, `15.2/16 GB` VRAM) and was removed after 200 iterations.
   - **Runs 16–17** (hip mirror, `leash_frac = 0.90`, terrain-coupled speed caps, Stage-II penalty easing) never beat Run 14's `5.83 m/s` evaluator mark (iter `10,500`) and degraded kerb survival (`5/9` → `9/21` falls) and low-speed accuracy (`0.32–0.93` at `1 m/s`).
3. **Transition to Next Stage (`test/knee_method` Run 18 → `test/gait_worthy` → `test/sub1_robust`):**
   - The team reverted to **Run 14 iteration `10,100`** as the base donor for subsequent branches, shifting from brute-force stroke weighting to: (a) fixing asymmetric diagonal work and front-thigh / rear-calf overload (`landing_window`, `stance_balance`), (b) scoring high-speed tracking against the true target rather than the leashed command (`low_speed_linear` / `speed_beyond_rolling` un-leashed above `4.5–5.5 m/s`), and (c) explicit stair/kerb/grass robustness audits so `6+ m/s` speed would rank without falling.
