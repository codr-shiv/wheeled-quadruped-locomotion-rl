# DHAV-1W Wheel-Limit Adaptation Report (`40 -> 33–35 rad/s` on `X2 model_399`)

**Branch:** `speedmaxfinetune` (built on `4e2450f`, anchored to `c48ebb5` `submission/final_weights.pt`)  
**Winner Checkpoint (pre-`conv2`):** `m4_300` (`logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-03_18-48-32_branch_speed6_wheel_m4/model_300.pt`)  
**Exported Policy:** [logs/speed6/eval_wheel/wheel_m4_300/export/final.pt](file:///home/robotiucs/x_constrained_test/logs/speed6/eval_wheel/wheel_m4_300/export/final.pt)

---

## 1. Executive Summary

After the submission of `X2 model_399` (`c48ebb5`, trained on `40.0 rad/s` max continuous wheel speed / `v_roll = 3.44 m/s`), updated hardware characterization showed that the real robot wheels plateau at **`33–35 rad/s`** (nominal **`34.0 rad/s`**, `v_roll = 2.924 m/s` with wheel radius `0.086 m`), while the `xterra2026` `o40` leg torque-speed curve and PD gains remained unchanged.

Instead of retraining from iteration `0` (`S0 -> S4V`), we adapted `X2 model_399` directly via **joint wheel-physics curriculum annealing + lockstep rolling-limit gate shifting + KL anchoring to `X2`**:

1. **Iteration 1 (`branch_speed6_wheel_m2`)** trained `500` iterations with `damping`-only wheel reduction (`40 -> [33, 35] rad/s` over `350` iters) and `XT_ANCHOR_CMD_MAX=2.8`. It exposed three clear failure modes: un-anchored `cmd > 2.8` collapsed into an obstacle crawl (`0.06 m/s` on `Terrain.py`), `10 kg` dipped mid-run, and unloaded rear/front wheels spiked to `40.8 rad/s`.
2. **Iteration 2 (`branch_speed6_wheel_m4`)** switched to **`mode: mixed`** (`50%` raised viscous `dof_damping`, `50%` lowered `velocity_limit_motor`), **`anneal_iters: 300`** (`200`-iter settled hold at `[33, 35] rad/s`), and **full-command KL anchoring (`XT_ANCHOR_CMD_MAX=""`, `beta=0.20`)** cleanly from `X2 model_399`.
3. **Result (`m4_300`)**: Complete elimination of obstacle stalls (`0/24` `cruise55` falls at `2.47 m/s`, `2/72` total broad falls, `0/120` slope falls across `15°–33°`, `0` audit self-contacts, `23.88 N·m` worst `10 kg @ 6.5` thigh RMS torque), near-identical behaviour under both `damping` and `vnl` `34 rad/s` evaluator physics, flat speed **`5.83 m/s` (`0 kg`) / `5.29 m/s` (`10 kg`)**, and controlled wheel speeds (`<= 35.06 rad/s` at `0 kg`; `<= 35.62 rad/s` at `10 kg` up to `cmd 6.5`).

One final polish step (`conv2` action `std < 0.3` anneal + `288`-run `--workers 4` confirmation) remains before final competition packaging.

---

## 2. Lineage & Problem Statement

### 2.1 Pre-Existing Base Submission (`c48ebb5` & `4e2450f`)

Before starting the wheel-limit adaptation on `speedmaxfinetune`, the upstream `speed6` curriculum had produced and audited **`X2 model_399`**:

| Item | Verified Artifact / Metric |
|---|---|
| Git commit (submission) | `c48ebb5` — *Submission: final.pt = speed-6 X2 model_399 (stage5 tall boxes, anchored to stage4 m399)* |
| Extracted checkpoint | [logs/speed6/keep/x2_anchor399_model_399.pt](file:///home/robotiucs/x_constrained_test/logs/speed6/keep/x2_anchor399_model_399.pt) (`sha256: 47f9ff6c7cbf6a5545dbca1bb6217d5311360fd77a9926eab7f4d7b7676cdbd4`, `418`-d payload-aware critic, `mean_std = 1.7089`) |
| Deployed params snapshot | [logs/speed6/keep/params/deploy.yaml](file:///home/robotiucs/x_constrained_test/logs/speed6/keep/params/deploy.yaml), [logs/speed6/keep/params/agent.yaml](file:///home/robotiucs/x_constrained_test/logs/speed6/keep/params/agent.yaml) |
| Upstream `40 rad/s` benchmark (from `c48ebb5` commit message) | `5/288` broad falls, `0/72` slopes, `276/307` audit checks, flat `6.42 / 5.82 m/s` at `6.5` (`0 / 10 kg`), `6.66` at `7.0` |
| HW-readiness audit commit | `4e2450f` on `speedmaxfinetune` ([FAILING_CASES_REPORT.md](file:///home/robotiucs/x_constrained_test/logs/eval/hw_readiness_main/FAILING_CASES_REPORT.md) + stitched video) |

### 2.2 New Wheel Physics Requirement (`33–35 rad/s`)

From [dhav1w_constants.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py):
- Wheel radius: `R = 0.086 m`
- Original training wheel constants: `WHEEL_NO_LOAD_SPEED = 45.0 rad/s`, `WHEEL_MAX_SPEED = 40.0 rad/s` (`v_roll = 3.44 m/s`), `WHEEL_SATURATION_EFFORT = 14.0 N·m`, `WHEEL_JOINT_FRICTIONLOSS = 0.2 N·m`
- Leg `o40` actuator curve (`xterra2026`): `XT_PLATEAU = 38.71 N·m`, `XT_C0 = 53.34`, `XT_C1 = 0.9759`, `XT_C2 = 0.04997`, `XT_ZERO_SPEED = 24.3 rad/s`, `KNEE_REDUCTION = 2.0`
- New hardware target: wheel max achievable angular speed **`W_max in [33.0, 35.0] rad/s`** (center **`34.0 rad/s`**, corresponding to rolling ceiling `34.0 * 0.086 = 2.924 m/s`).

### 2.3 Why Fine-Tuning from `X2 model_399` Beats Retraining or Restarting from `m2_100`

1. **Preserves `30,000+` iterations of hard-won priors**: `X2` already carries `S0–S4T–S4V` push/kick/pull ADR, `15°–33°` slopes, `10 kg` corner-payload compensation, `418`-d payload-aware critic, `7–12 cm` tall-obstacle stumble reflex, and `sustained_torque_rms` (`<= 26.5 N·m` leg-stroke budget).
2. **Avoids the `5–20x` wall-clock cost of a full rebuild**: Only the crossover velocity (`3.44 -> 2.924 m/s`) and earlier leg-stroke onset change — achievable in `500` iterations (`~41 min`) via KL anchoring to `X2`.
3. **Why not continue from `m2_100`** (evaluated explicitly before launching `m4`): At `m2_100`, the un-anchored high-command region had already degraded `10 kg` flat speed from `X2`'s `5.09 / 4.36 / 3.96 / 3.68 m/s` down to `2.80 / 2.77 / 2.74 / 2.72 m/s` (`thigh_spd95 = 0.08`, pure wheel creep) and slowed `Terrain.py cruise55` (`10 s`, `seed 200`) from `20.99 m` to `18.74 m`, saving only ~`8 min` of anneal progress. Cleanly starting `m4` from `X2 model_399` prevented both regressions from iteration `0`.

---

## 3. Physics Derivation & Training Implementation

### 3.1 Exact MuJoCo Free-Spin Equilibrium Laws

To model a reduced continuous wheel speed `W_max` consistently across both **passive viscous damping** (`damping` mode) and **motor no-load velocity drop** (`vnl` / `mixed` mode), we solve the exact steady-state torque balance `tau_motor(W_max) = frictionloss + b * W_max`:

- **Visco-damping equivalence** (`wheel_damping_for_wmax` in [speed6_terms.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py)):
  $$b_w(W_{\max}) = \frac{\tau_{\text{sat}}\left(1 - \frac{W_{\max}}{v_{\text{nl}}}\right) - f_{\text{loss}}}{W_{\max}}$$
- **Reduced no-load motor speed equivalence** (`wheel_vnl_for_wmax`):
  $$v_{\text{nl}}(W_{\max}) = \frac{W_{\max}}{1 - \frac{f_{\text{loss}} + b_{\text{nom}} W_{\max}}{\tau_{\text{sat}}}}$$

Direct MuJoCo verification confirmed exact free-spin equilibrium (`0.000 rad/s` error):

| Target `W_max` (rad/s) | Computed `bw` | Measured Free-Spin `FL_wheel` (rad/s) |
|---:|---:|---:|
| `40.0` (original) | `0.033889` | `40.000` |
| `35.0` | `0.083175` | `35.000` |
| `34.0` (nominal) | `0.094771` | `34.000` |
| `33.0` | `0.107071` | `33.000` |

### 3.2 Environment Curriculum, Ordering, & Lockstep Gate Shift

Modified / added training code in [speed6_terms.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py) and [speed6_cfg.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/speed6_cfg.py):

- **`wheel_band_at_step`**: Linearly anneals `[w_lo, w_hi]` and progress scalar `frac in [0, 1]` from `w_start = 40.0` down to `[33.0, 35.0] rad/s` over `anneal_iters * steps_per_iter` environment steps, then holds `[33.0, 35.0]` for remaining iterations.
- **`wheel_max_speed_reset` (Event ordering & ADR preservation)**:
  - Registered **after `xt_adr_sample`** in `cfg.events` so ADR's `_apply_joint_damping` writes `default_damping * scale_i` first; `wheel_max_speed_reset` recovers `adr_scale = (dof_damping / def_damp).clamp(0.5, 2.0)` and applies `bw_target * adr_scale`.
  - Declares `model_fields = ("dof_damping",)` and `recompute = RecomputeLevel.set_const` for MJWarp GPU simulation updates.
  - Supports `mode="damping"` (keeps `velocity_limit_motor = 45.0`) and `mode="mixed"` (per-reset `50%` `dof_damping` / `50%` lowered `velocity_limit_motor`).
  - Training wheel velocity target clip stays at `±45.0 rad/s` (no export-level target clamp).
- **`wheel_gate_shift` & `Speed6VelocityCommand.acs_floor_end`**:
  - Linearly shifts every velocity threshold tied to the rolling limit in lockstep with `env._xt_wheel_frac`:
    - Rolling gate `3.44 -> v0_end = 2.924 m/s` on `joint_pos_penalty.v_hi`, `track_lin_vel_x_exp.v0`, `track_lin_vel_x_wide.v0`, `diagonal_pair_gait.v0`, `thigh_drive.gate_v`, `stroke_headroom.v0`, `impact_speed_relax.relax_v_gate_end`, and `Speed6VelocityCommand.acs_floor_end`.
    - Lower gait threshold `3.0 -> v_lo_end = 2.45 m/s` (`joint_pos_penalty.v_lo`) and `3.0 -> v_wheel_target_end = 2.45 m/s` (`stroke_headroom.v_wheel_target`).
  - Preserves composition order when wrapping `dt.slope_scaled` (`dt.slope_scaled -> s6.wheel_gate_shift -> inner`) and `s6.impact_speed_relax` (nests `wheel_gate_shift` inside `impact_speed_relax` while adding `relax_v_gate_end`).

### 3.3 Verification Before Launching Training

1. **Unit & consistency tests**:
   - Initially ran `pytest` across [tests/test_wheel_limit_train.py](file:///home/robotiucs/x_constrained_test/tests/test_wheel_limit_train.py), [tests/test_constants_consistency.py](file:///home/robotiucs/x_constrained_test/tests/test_constants_consistency.py), [tests/test_speed6.py](file:///home/robotiucs/x_constrained_test/tests/test_speed6.py), and [tests/test_motor_law_everywhere.py](file:///home/robotiucs/x_constrained_test/tests/test_motor_law_everywhere.py): **`32 passed, 3 subtests passed`** (`5.17 s` / `5.21 s`).
   - Re-ran [tests/test_wheel_limit_train.py](file:///home/robotiucs/x_constrained_test/tests/test_wheel_limit_train.py) (`4 passed`) after updating `anneal_iters: 350 -> 300` in [speed6_wheel_m4.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m4.yaml).
2. **CUDA GPU smoke test**: Built a `32`-env `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V` env with `speed6_wheel_m4.yaml` on `cuda:0`, stepped at `step = 0` and `step = 350 * 24`, verified `env._xt_wheel_frac` (`0.0 -> 1.0`), mixed `dof_damping` / `velocity_limit_motor` ranges, finite rewards, and clean teardown.

---

## 4. Evaluator Tooling & Hook Bug Fix

### 4.1 Critical `MjSpec.compile()` Discovery in [wheel_eval_hook.py](file:///home/robotiucs/x_constrained_test/train/eval/wheel_eval_hook.py)

During the initial `34 rad/s` `speed_probe` run on `X2_base`, the `10 kg` payload runs were still spinning wheels at `~38 rad/s`. Root cause: `10 kg` payload scenes are constructed dynamically via `mujoco.MjSpec.compile()`, whereas the initial hook only patched `mujoco.MjModel.from_xml_path` and `from_xml_string`.

Fix applied in [train/eval/wheel_eval_hook.py](file:///home/robotiucs/x_constrained_test/train/eval/wheel_eval_hook.py):
- Opt-in activation via `XT_EVAL_WHEEL_WMAX` + `XT_EVAL_WHEEL_MODE` (`damping` | `vnl`).
- Patches **all three** MuJoCo entrypoints (`MjModel.from_xml_path`, `MjModel.from_xml_string`, and `MjSpec.compile`) when `mode == "damping"`, setting `bw = (14.0 * (1 - w_max/45.0) - 0.2) / w_max` on every `*_wheel_joint`.
- Patches `_actuator.ActuatorModel.__init__` (updating `v_nl` and `v_corner`) when `mode == "vnl"`.

### 4.2 Evaluation Scripts Wired

- [train/branches/eval_wheel_limit.py](file:///home/robotiucs/x_constrained_test/train/branches/eval_wheel_limit.py): Exports `model_*.pt` with standard `--wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 --lock-brake-k 0.0` (or accepts pre-exported `final.pt`), then runs `speed_probe.py` (`5.5, 6.0, 6.5, 7.0 m/s` at `0 & 10 kg`) and `terrain_broad.py` (`--seeds 24` = `72` runs, or `--seeds 96` = `288` runs) under `XT_EVAL_WHEEL_WMAX`.
- [train/eval/speed_probe.py](file:///home/robotiucs/x_constrained_test/train/eval/speed_probe.py): Added `_install_wheel_eval()` per worker plus `wheel_rad_s_p95` and `wheel_rad_s_max` telemetry per wheel (`FL/FR/RL/RR`).
- [train/eval/terrain_broad.py](file:///home/robotiucs/x_constrained_test/train/eval/terrain_broad.py), [train/eval/terrain_view_xt2026.py](file:///home/robotiucs/x_constrained_test/train/eval/terrain_view_xt2026.py), [train/eval/terrain_ramps.py](file:///home/robotiucs/x_constrained_test/train/eval/terrain_ramps.py): Wired `_install_wheel_eval()`.
- [train/branches/launch_speedlane.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_speedlane.sh): Replaced hardcoded `/home/team8914/...` interpreter with `PY_BIN=${XT_PYTHON:-/home/robotiucs/miniconda3/envs/dhav/bin/python}`.

---

## 5. Run 1 (`branch_speed6_wheel_m2`): Results & Diagnosis

### 5.1 Launch Configuration

```bash
bash train/branches/launch_speedlane.sh branch_speed6_wheel_m2 \
  configs/branches/speed6_wheel_m2.yaml \
  logs/speed6/keep/x2_anchor399_model_399.pt 0.3 2.8 500 7.0 \
  logs/speed6/keep/x2_anchor399_model_399.pt
```

- Config: [configs/branches/speed6_wheel_m2.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m2.yaml) (`mode: damping`, `anneal_iters: 350`, `40.0 -> [33.0, 35.0]`, `v0_end: 2.924`, `v_lo_end: 2.45`, `v_wheel_target_end: 2.45`).
- Run directory: `logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-03_17-26-23_branch_speed6_wheel_m2/` (`17:26:37` -> `18:09:18`, ~`42.7 min`).

### 5.2 Measured `m2` Checkpoint Progression (`34 rad/s` `damping`)

| Checkpoint | `Terrain.py cruise55` (`seed 200`, `10 s`, `gamma=1`) | Flat `0 kg` (`5.5 / 6.0 / 6.5 / 7.0`) | Flat `10 kg` (`5.5 / 6.0 / 6.5 / 7.0`) | Peak `w_max` (`0 kg` / `10 kg`) | Thigh `spd95` (`0 / 10 kg` @ `6.0`) |
|---|---:|---|---|---:|---:|
| **`X2 base @ 34`** | **`20.99 m`** (`vx -> 3.48`) | `5.76 / 5.96 / 5.84 / 5.21` | `5.09 / 4.36 / 3.96 / 3.68` | `36.09 / 37.87` | `0.45 / 0.30` |
| `m2_100` | `18.74 m` (`vx -> 2.50`) | `5.61 / 5.71 / 5.25 / 4.93` | `2.80 / 2.77 / 2.74 / 2.72` | `35.60 / 35.75` | `0.45 / 0.08` |
| `m2_200` | `8.35 m` (`vx -> 1.49`) | `5.51 / 5.77 / 5.70 / 5.04` | `4.46 / 3.26 / 2.98 / 2.82` | `35.75 / 38.29` | `0.49 / 0.21` |
| `m2_300` | `1.36 m` (`vx -> 0.29`) | `5.30 / 5.53 / 5.24 / 5.12` | `5.16 / 4.43 / 3.89 / 3.08` | `34.96 / 38.81` | `0.46 / 0.36` |
| `m2_400` | `-0.65 m` (stuck) | `5.54 / 5.70 / 5.47 / 5.18` | `5.10 / 4.36 / 3.88 / 3.24` | `35.58 / 39.04` | `0.49 / 0.36` |
| `m2_499` | `1.49 m` (`6 s`), `72`-run `0/72` falls at **`cruise_v = 0.057 m/s`** | `5.58 / 5.80 / 5.84 / 5.46` | `5.44 / 5.25 / 4.64 / 4.38` | `35.76 / 40.80` | `0.51 / 0.51` |

### 5.3 Root-Cause Diagnosis

1. **Un-anchored high-command obstacle collapse (`XT_ANCHOR_CMD_MAX=2.8`)**: Setting `XT_ANCHOR_CMD_MAX=2.8` masked out the KL anchor against `X2` on all commands `> 2.8 m/s` ([anchored_ppo.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/rl/anchored_ppo.py)). Faced with `7–12 cm` boxes and `corner_lane=0.6` (`10 kg`), the policy discovered it could evade falls by refusing step commands `>= 4.0 m/s` and crawling at `0.06 m/s` (`0/72` falls on `Terrain.py` only because it stayed motionless; `stopgo` still launched when command dropped to `1.5`).
2. **Damping-only spin exploitation (`w_max = 40.80 rad/s` on `m2_499`)**: Keeping `velocity_limit_motor = 45.0` allowed unloaded wheels during `10 kg` transient leg kicks at `cmd 6.5–7.0` to overshoot `38.89–40.80 rad/s`.
3. **`10 kg` speed collapse & heavy crouch past `cmd 6.0`** (`h = 0.318 m`, rolling off to `4.64 / 4.38 m/s`).

---

## 6. Run 2 (`branch_speed6_wheel_m4`): Fixes & Complete Evaluation Report

### 6.1 Fixes & Launch Configuration

```bash
bash train/branches/launch_speedlane.sh branch_speed6_wheel_m4 \
  configs/branches/speed6_wheel_m4.yaml \
  logs/speed6/keep/x2_anchor399_model_399.pt 0.2 "" 500 7.0 \
  logs/speed6/keep/x2_anchor399_model_399.pt
```

Changes applied before launch:
1. **`XT_ANCHOR_CMD_MAX=""` (full-command KL anchor, `beta = 0.20` to `X2 model_399`)**: Disables command masking in `AnchoredPPO` so `cmd > 2.8` stays anchored against collapsing into an obstacle crawl while preserving enough KL slack (`0.20` vs `X2`'s `0.30`) to shift the rolling-to-gallop crossover from `3.44 -> 2.924 m/s`.
2. **`mode: mixed`** in [configs/branches/speed6_wheel_m4.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m4.yaml): `50%` viscous damping / `50%` lowered `velocity_limit_motor`, cutting off unloaded high-spin exploitation and hardening against whichever `W_max` law an evaluator implements.
3. **`anneal_iters: 300`**: Linear anneal `0 -> 300`, holding `[33, 35] rad/s` across `300–500` so `m4_300`, `m4_400`, and `m4_499` provide `0`, `100`, and `200` settled post-anneal checkpoints.

Training run (`logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-03_18-48-32_branch_speed6_wheel_m4/`) completed `500` iterations in **`41m 09s`** (`18:48:47` -> `19:30:22`), with `fall_penalty: 0.0000`, `off_grid: 1.3750`, `track_lin_vel_x_progress: 0.3805`, `mean value loss: 0.4078`, `mean action std: 1.58` at iteration `499`.

### 6.2 `speed_probe` Summary (`wmax = 34.0 rad/s`, `xterra2026` legs)

#### Table A — `damping` Physics (`bw = 0.094771`) Across `X2 @ 34` and All `m4` Checkpoints

| Checkpoint | `0 kg` `vx` (`5.5 / 6.0 / 6.5 / 7.0`) | `10 kg` `vx` (`5.5 / 6.0 / 6.5 / 7.0`) | `0 kg` `w_p95` max | `0 kg` `w_max` peak | `10 kg` `w_max` (`5.5 / 6.0 / 6.5 / 7.0`) | `thigh_spd95` (`0 / 10 kg` @ `6.0`) | `calf_spd95` (`0 / 10 kg` @ `6.0`) | `stride_hz` (`0 / 10 kg` @ `6.0`) |
|---|---|---|---|---:|---|---:|---:|---:|
| **`X2 base @ 34`** | `5.76 / 5.96 / 5.84 / 5.21` | `5.09 / 4.36 / 3.96 / 3.68` | `34.68` | `36.09` | `35.51 / 35.93 / 37.03 / 37.87` | `0.45 / 0.30` | `0.98 / 0.72` | `3.88 / 3.59` |
| **`m4_100`** *(mid ~38)* | `5.72 / 5.98 / 6.07 / 5.71` | `5.23 / 4.93 / 4.21 / 3.95` | `34.76` | `35.50` | `35.36 / 35.68 / 37.68 / 38.34` | `0.47 / 0.44` | `0.99 / 0.95` | `3.88 / 3.74` |
| **`m4_200`** *(mid ~36)* | `5.64 / 5.77 / 5.45 / 5.04` | `5.04 / 4.32 / 3.85 / 3.62` | `34.63` | `35.25` | `35.68 / 35.92 / 37.43 / 37.63` | `0.44 / 0.31` | `0.96 / 0.67` | `3.88 / 3.45` |
| **`m4_300`** *(settled)* | **`5.50 / 5.83 / 5.77 / 5.33`** | **`5.29 / 5.28 / 4.63 / 4.23`** | **`34.63`** | **`35.06`** | **`35.02 / 35.62 / 35.48 / 37.44`** | **`0.44 / 0.49`** | **`0.97 / 0.96`** | **`3.88 / 3.88`** |
| **`m4_400`** *(settled)* | **`5.62 / 5.85 / 5.99 / 5.50`** | `5.33 / 5.07 / 4.34 / 4.06` | `34.70` | `35.60` | `36.64 / 36.91 / 37.99 / 38.15` | `0.44 / 0.46` | `0.97 / 0.95` | `3.88 / 4.02` |
| **`m4_499`** *(settled)* | `5.58 / 5.81 / 5.84 / 5.14` | `5.32 / 4.88 / 4.27 / 3.92` | `34.59` | `35.46` | `35.25 / 36.08 / 37.36 / 37.86` | `0.45 / 0.39` | `0.98 / 0.94` | `3.74 / 3.88` |

*Base height `h` (`10 kg` @ `5.5 / 6.0 / 6.5 / 7.0`) stayed healthy at `0.356–0.364 m` (`m4_300`), `0.346–0.364 m` (`m4_400`), `0.366–0.369 m` (`m4_499`), vs. `m2_499`'s squatted `0.318–0.338 m`.*

#### Table B — `vnl` Physics Cross-Check (`34 rad/s` lowered `ActuatorModel.v_nl`)

| Checkpoint (`_vnl`) | `0 kg` `vx` (`5.5 / 6.0 / 6.5 / 7.0`) | `10 kg` `vx` (`5.5 / 6.0 / 6.5 / 7.0`) | Peak `w_max` (`0 kg` / `10 kg`) |
|---|---|---|---:|
| **`m4_300_vnl`** | `5.51 / 5.84 / 5.79 / 5.33` | **`5.28 / 5.28 / 4.63 / 4.23`** | **`35.18`** / `37.28` (`<= 35.69` up to `6.5`) |
| **`m4_400_vnl`** | `5.62 / 5.83 / 5.98 / 5.50` | `5.33 / 5.07 / 4.34 / 4.06` | `35.77` / `38.17` |
| **`m4_499_vnl`** | `5.58 / 5.81 / 5.83 / 5.14` | `5.30 / 4.88 / 4.28 / 3.92` | `35.46` / `37.88` |

### 6.3 Broad `Terrain.py` (`72` Runs, `24` Seeds × `3` Scenarios, `10 kg` Corner/Friction DR, `34 rad/s`)

| Checkpoint | Total Falls | `cruise55` (`v` / trips / `h_min` / unrec) | `steer4` (`falls` / `v` / trips / `h_min` / unrec) | `stopgo` (`falls` / `v` / trips / `h_min` / unrec) |
|---|---:|---|---|---|
| **`X2 base @ 34`** | `1/72` (`CI: 0.002–0.075`) | `0/24` \| `2.71 m/s` \| `1.67/m` \| `0.241 m` \| `2` | `1/24` \| `3.80 m/s` \| `3.13/m` \| `0.209 m` \| `9` | `0/24` \| `2.17 m/s` \| `0.42/m` \| `0.293 m` \| `1` |
| **`m4_100`** | `1/72` | `0/24` \| `2.71 m/s` \| `1.00/m` \| `0.295 m` \| `3` | `1/24` \| `3.81 m/s` \| `3.01/m` \| `0.153 m` \| `5` | `0/24` \| `2.15 m/s` \| `0.42/m` \| `0.259 m` \| `2` |
| **`m4_200`** | `2/72` | `0/24` \| `2.46 m/s` \| `1.13/m` \| `0.241 m` \| `5` | `2/24` \| `3.51 m/s` \| `2.47/m` \| `0.217 m` \| `8` | `0/24` \| `1.98 m/s` \| `0.29/m` \| `0.255 m` \| `0` |
| **`m4_300`** | **`2/72`** | `0/24` \| `2.47 m/s` \| `1.38/m` \| `0.268 m` \| `8` | `2/24` \| `3.05 m/s` \| `1.91/m` \| `0.228 m` \| `4` | `0/24` \| `2.00 m/s` \| `0.58/m` \| `0.310 m` \| `3` |
| **`m4_400`** | **`2/72`** | `0/24` \| `2.35 m/s` \| `1.21/m` \| `0.289 m` \| `3` | `2/24` \| `3.15 m/s` \| `1.89/m` \| `0.220 m` \| `6` | `0/24` \| `1.86 m/s` \| `0.42/m` \| `0.264 m` \| `2` |
| **`m4_499`** | `3/72` | `0/24` \| `2.62 m/s` \| `1.13/m` \| `0.219 m` \| `2` | `2/24` \| `3.89 m/s` \| `2.73/m` \| `0.204 m` \| `5` | `1/24` \| `2.05 m/s` \| `0.42/m` \| `0.242 m` \| `3` |

### 6.4 `deploy_audit`, `--slopes` (`15°–33°`), and `torque_rms` (`34 rad/s`)

| Metric | `m4_300` | `m4_400` | `m4_499` |
|---|---:|---:|---:|
| **`deploy_audit` (`22` scenarios)** | **`278/307`** (`0` falls, `0` self-contacts, `0` errors) | `260/287` (`0` falls, `0` self-contacts, `1` XML error on `lat_+0.5mps`) | `279/307` (`0` falls, `0` self-contacts, `0` errors) |
| Audit reported `top_speed_0kg / 10kg` | `6.65 / 6.12 m/s` (`mean 6.43 / 5.76`) | `6.52 / 6.17 m/s` (`mean 6.32 / 5.56` equiv; `audit.md` header) | `6.56 / 6.11 m/s` (`mean 6.36 / 5.48`) |
| **`--slopes` (`120` scenarios: `15/20/25/30/33°`)** | **`0/120` falls**, `469/500` checks (**`290/300` at `<= 25°`**) | **`0/120` falls**, `477/500` checks (**`295/300` at `<= 25°`**) | *(not run)* |
| `torque_rms` (`0 kg` @ `5.5 / 6.5` thigh max RMS) | **`20.53 / 22.63 N·m`** | `20.79 / 23.45 N·m` | `20.29 / 21.59 N·m` |
| `torque_rms` (`10 kg` @ `5.5 / 6.5` thigh max RMS) | `22.43 / 23.88 N·m` | `21.54 / 24.65 N·m` | `21.99 / 24.41 N·m` |
| `thigh frac > 50%` (`5.5 / 6.5` @ `10 kg`) | `40.8% / 40.6%` (`frac > 80%`: `9.8% / 19.4%`) | `38.5% / 44.4%` (`11.0% / 22.1%`) | `42.5% / 46.2%` (`10.0% / 20.2%`) |

*(Note: `wheel_m4_100` audit/slope ran before export existed under `wheel_m4_100/export/`, yielding path errors; all `speed_probe` and `72`-run terrain evaluations on `wheel_m4_100` completed cleanly with `0` errors.)*

### 6.5 Why `m4_300` Was Selected as Winner

- **Best `10 kg` speed across settled checkpoints (`300–499`)**: `5.29 / 5.28 / 4.63 / 4.23 m/s` (vs. `5.33 / 5.07 / 4.34 / 4.06` at `400`, `5.32 / 4.88 / 4.27 / 3.92` at `499`), identical in `vnl` mode (`5.28 / 5.28 / 4.63 / 4.23`).
- **Lowest wheel peak velocity `w_max`**: `<= 35.06 rad/s` at `0 kg` and `<= 35.62 rad/s` at `10 kg` up to `cmd 6.5` (below `35.7–38.2 rad/s` seen at `400` and `499`).
- **Strong stability & lowest thermal stress at `10 kg @ 6.5`**: `2/72` broad falls, `0/120` slope falls, `0` audit self-contacts, lowest `10 kg @ 6.5` thigh RMS (`23.88 N·m` vs. `24.65` and `24.41 N·m`).

---

## 7. Complete File Inventory (`speedmaxfinetune` Working Tree)

### Modified Files
- [xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py): `wheel_damping_for_wmax`, `wheel_vnl_for_wmax`, `wheel_band_at_step`, `wheel_max_speed_reset`, `wheel_gate_shift`, `Speed6VelocityCommand.acs_floor_end`, `impact_speed_relax(..., relax_v_gate_end)`.
- [xterra_loco/mjlab/tasks/velocity/config/dhav1w/speed6_cfg.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/speed6_cfg.py): `speed6.wheel_adapt` event + `wheel_gate_shift` + `acs_floor_end` + `relax_v_gate_end` wiring.
- [train/branches/launch_speedlane.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_speedlane.sh): Portable `XT_PYTHON` binary resolution.
- [train/eval/speed_probe.py](file:///home/robotiucs/x_constrained_test/train/eval/speed_probe.py): `_install_wheel_eval()` + `wheel_rad_s_p95` / `wheel_rad_s_max`.
- [train/eval/terrain_broad.py](file:///home/robotiucs/x_constrained_test/train/eval/terrain_broad.py): `_install_wheel_eval()` per worker job.
- [train/eval/terrain_view_xt2026.py](file:///home/robotiucs/x_constrained_test/train/eval/terrain_view_xt2026.py): `_install_wheel_eval()` before viewer launch.
- [train/eval/terrain_ramps.py](file:///home/robotiucs/x_constrained_test/train/eval/terrain_ramps.py): `_install_wheel_eval()` before ramp/obstacle viewer launch.

### New Files
- [configs/branches/speed6_wheel_m2.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m2.yaml): `damping`-mode wheel adaptation (`350`-iter anneal).
- [configs/branches/speed6_wheel_m4.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m4.yaml): `mixed`-mode wheel adaptation (`300`-iter anneal, `200`-iter hold).
- [train/eval/wheel_eval_hook.py](file:///home/robotiucs/x_constrained_test/train/eval/wheel_eval_hook.py): Opt-in `XT_EVAL_WHEEL_WMAX` / `XT_EVAL_WHEEL_MODE` monkey-patcher (`from_xml_path`, `from_xml_string`, `MjSpec.compile`, `ActuatorModel.__init__`).
- [train/branches/eval_wheel_limit.py](file:///home/robotiucs/x_constrained_test/train/branches/eval_wheel_limit.py): End-to-end `34 rad/s` evaluator (`export` + `speed_probe` + `terrain_broad`).
- [tests/test_wheel_limit_train.py](file:///home/robotiucs/x_constrained_test/tests/test_wheel_limit_train.py): Unit tests for equilibrium math, anneal schedule, config/event ordering, and `wheel_gate_shift` interpolation.

---

## 8. Interactive MuJoCo Commands, PC Limits, & Remaining Steps

### 8.1 Interactive MuJoCo Launch Commands (`34 rad/s` + `xterra2026`)

- **Ramps + Obstacles (`10/15/20/25°` ramps, `330` obstacle geoms)**:
  ```bash
  XT_ACT_LAW=xterra2026 XT_EVAL_WHEEL_WMAX=34.0 XT_EVAL_WHEEL_MODE=damping \
    /home/robotiucs/miniconda3/envs/dhav/bin/python train/eval/terrain_ramps.py \
    --model logs/speed6/eval_wheel/wheel_m4_300/export/final.pt --gamma 1.0
  ```
- **Standard Obstacle Course (`terrain_view_xt2026.py`)**:
  ```bash
  XT_EVAL_WHEEL_WMAX=34.0 XT_EVAL_WHEEL_MODE=damping \
    /home/robotiucs/miniconda3/envs/dhav/bin/python train/eval/terrain_view_xt2026.py \
    --model logs/speed6/eval_wheel/wheel_m4_300/export/final.pt --gamma 1.0
  ```
  *(Set `XT_EVAL_WHEEL_MODE=vnl` to verify lowered-`v_nl` mode instead of viscous damping, or `--gamma 0.0` for unloaded flat ground.)*

### 8.2 System Safety Constraint
- Following a prior PC crash under heavy multi-process load, **cap all parallel CPU sweeps strictly at `--workers 4`** (`OMP_NUM_THREADS=1`) and run GPU training / CPU evals strictly **sequentially** (never in parallel).

### 8.3 Next Steps Before Final Submission
1. **`conv2` exploration `std` anneal** on `m4_300` (`mean_std` currently `~1.5–1.6` -> target `< 0.30`) while keeping `speed6_wheel_m4.yaml` `[33, 35] rad/s` DR active.
2. **Final `--workers 4` verification** (`288`-run broad `Terrain.py` across `96` seeds, comparing `--vx-max 6.0` vs `6.5` / `7.0` clamps, plus `deploy_audit`, `--slopes`, and `torque_rms` under both `damping` and `vnl` `34 rad/s` modes).
3. **Commit & package** into `submission/final.pt` + root `final.pt` once gates pass and approved.
