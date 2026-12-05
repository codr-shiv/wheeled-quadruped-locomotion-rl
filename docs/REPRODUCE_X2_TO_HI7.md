# Agent Reproduction Curriculum: `X2 model_399` → `hi7` → `hi75` → `hi75_edge_v2` → `conv2`

> **Naming Note:** User shorthand `hi17` refers to **`hi7`** (`branch_speed6_wheel_m5_hi7`, `model_299.pt`); **`hi75`** refers to `branch_speed6_wheel_m5_hi75` (`cap = 7.5 m/s`, selected checkpoint **`hi75_300`** = `model_300.pt`).
> Note on historical vs. sequential lineage: in the repo's actual run log, `m4`, `m5`, and `hi7` trained prior to commit `0913daa` (`40.0 / 45.0 / 3.44` wheel constants with `eval_wheel_limit.py` / `wheel_eval_hook.py`), and `conv2_m1199` forked from `m5_300` at `cap = 6.5 m/s` (`logs/speed6/eval_w35/post_conv2/export_backup/`). Commit `0913daa` then baked the `35.0 rad/s` wheel constants directly into `dhav1w_constants.py` and `dhav1w.xml`, and Stage 4 (`hi75`) trained directly on top of `hi7_299` under those native `35.0 rad/s` constants. Both the sequential `X2 -> m4 -> m5 -> hi7 -> hi75 -> conv2` flow and the exact `hi7 -> hi75` transition diff are documented below.

---

## 1. End-to-End Lineage Map

```text
X2 model_399  (anchor checkpoint, cap 7.0 m/s, mean_std = 1.7089, xterra2026 legs)
  │   [Apply 35.0 rad/s constants (0913daa): 35.0 / 38.85 no-load / 3.01 m/s / 0.0339 damping]
  ├── [SKIP] m2   (500 iters, mode: damping, anchor <= 2.8) ──► Failed (0.057 m/s crawl)
  └── Stage 1: m4 (500 iters, mode: mixed w_start=35.0->[33,35], full anchor beta=0.20, cap 7.0)
        └── Select winner: model_300.pt (m4_300)
              └── Stage 2: m5 (400 iters, mode: mixed [33,35] from step 0, beta=0.25, cap 6.5, speed+torque polish)
                    └── Select winner: model_300.pt (m5_300)
                          ├── Stage 3: hi7 (300 iters, same as m5 except cap 7.0, beta=0.25) ──► hi7_299
                          │     └── Stage 4: hi75 (500 iters, native 35.0 rad/s [0913daa], speed6_wheel_m5.yaml, cap 7.5, beta=0.25) ──► hi75_300 (CURRENT SUBMISSION)
                          │           ├── [REJECTED] hi8 (500 iters from hi75_300, cap 8.0) ──► Eliminated (hi8_300: 15/288 falls, cruise 1.89 m/s, +0.05 peak only)
                          │           └── Stage 4B: hi75_edge_v2 (400 iters from hi75_300, speed6_wheel_m5_edge_v2.yaml, exact 20 ms obs delay + 3D slopes <=25 deg + extra self-clearance + fast multi-dir 10 cm boxes, cap 7.5, beta=0.35) ──► model_{100..399}.pt [EVAL IN PROGRESS]
                          │                 └── Stage 5: conv2 on selected hi75_edge_v2 winner (1200 iters, cap 7.5, std -> 0.25) ──► model_1199.pt [NEXT]
                          └── [Reference conv2_m1199 path]: m5_300 ─► conv2 (cap 6.5, 1200 iters, std 1.76->0.25) ─► conv2_m1199
```

---

## 2. Required Starting State (`X2` + `35.0 rad/s` Constants)

An agent reproducing this from `X2` must have the `X2`-era pipeline/checkpoint **plus** the **`35.0 rad/s`** wheel constants (`0913daa`, with zero `40.0 / 45.0 / 3.44` fallbacks):

1. **Task & Leg Actuators:**
   - Task: `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V` (`num_envs = 4096`, `num_steps_per_env = 24`, `seed = 42`, `AnchoredPPO`).
   - Leg actuators: official `xterra2026` `o40` curve (`XT_PLATEAU = 38.71 N·m`, `XT_C0 = 53.34`, `XT_C1 = 0.9759`, `XT_C2 = 0.04997`, `XT_ZERO_SPEED = 24.3 rad/s` hip/thigh, `KNEE_NO_LOAD_SPEED = 12.15 rad/s` calf, `KNEE_REDUCTION = 2.0`, flipped braking). **Do not alter leg constants or `DHAV1W_WHEEL_VEL_LIMIT = 45.0` action clip (`actions.Vel_*.clip = [-45.0, 45.0]`).**
2. **Wheel Constants (`35.0 rad/s` limit across `dhav1w_constants.py` & `dhav1w.xml`):**
   - `WHEEL_MAX_SPEED = 35.0`
   - `WHEEL_NO_LOAD_SPEED = 38.85` (from `14.0 * (1 - 35.0 / 38.85) = 0.2 + 0.0339 * 35.0`)
   - `WHEEL_SATURATION_EFFORT = 14.0`
   - `WHEEL_JOINT_FRICTIONLOSS = 0.2`
   - `WHEEL_JOINT_DAMPING = 0.0339` (`0.033925` computed; matches `damping="0.0339"` in [dhav1w.xml](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml))
   - `DHAV1W_WHEEL_RADIUS = 0.086`
   - `WHEEL_ROLL_LIMIT = 3.01` (`35.0 * 0.086`)
3. **Base Checkpoint (`X2 model_399`)**:
   - Stored at [x2_anchor399_model_399.pt](file:///home/robotiucs/x_constrained_test/logs/speed6/keep/x2_anchor399_model_399.pt) (`418`-d payload-privileged critic, `360 -> 512 -> 256 -> 128 -> 16` ELU actor, `mean_std = 1.7089`). *(Note: historically `m4`/`m5`/`hi7` started training before commit `0913daa` switched `dhav1w_constants.py` from `40.0/45.0` to `35.0/38.85`, while `conv2_m1199` ran after `0913daa`; under this updated plan, all `35.0 / 38.85 / 3.01 / 0.0339` constants apply everywhere from Stage 1 onward.)*
4. **Carried ADR Ranges & Stale-Constant Note**:
   - File [carried_ranges.json](file:///home/robotiucs/x_constrained_test/logs/pipeline/S4V/carried_ranges.json) must exist (`XT_CARRY_CURRICULUM=1`) with:
     ```json
     {
       "kp_scale": [0.75, 1.05],
       "kd_scale": [0.75, 1.25],
       "effort_scale": [0.85, 1.15],
       "motor_noise": [0.0, 0.08],
       "link_mass_scale": [0.92, 1.08],
       "joint_damping_scale": [0.85, 1.15],
       "wheel_mu_spin": [0.003, 0.05],
       "wheel_mu_roll": [0.001, 0.025],
       "obs_noise_scale": [1.0, 1.5],
       "push_offset": [0.0, 0.2],
       "push_vertical": [0.0, 0.0],
       "kick_force": [0.0, 20.0],
       "pull_force": [0.0, 12.0]
     }
     ```
5. **Launcher script**: [launch_speedlane.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_speedlane.sh) invoking `scripts/mjlab/train.py` with `XT_E2E_CONFIG`, `XT_CARRY_CURRICULUM=1`, `XT_E2E_CAP`, `XT_E2E_CARRIED`, `XT_ANCHOR_BETA`, `XT_ANCHOR_CKPT`, `XT_ANCHOR_CMD_MAX`, and `--warm_start`.

> [!NOTE]
> All unit/consistency checks (`test_constants_consistency.py`, `test_wheel_limit_train.py`, `test_deploy_terms.py`) assert `WHEEL_MAX_SPEED = 35.0`, `WHEEL_NO_LOAD_SPEED = 38.85`, `WHEEL_ROLL_LIMIT = 3.01`, `WHEEL_JOINT_DAMPING = 0.0339`, and `deploy.yaml` = `38.85` (wheel) / `24.3` (hip/thigh) / `12.15` (calf).

---

## 3. Code Changes Required on Top of `X2`

If starting from a repo snapshot that only has `X2`, implement (or cherry-pick from commits `a3e6a35` and `46c4d61`) the following exact mechanisms in [speed6_terms.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py) and [speed6_cfg.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/tasks/velocity/config/dhav1w/speed6_cfg.py):

### 3.1 Exact Wheel-Limit Equilibrium Math (`speed6_terms.py`)
Steady-state free spin satisfies `tau_sat * (1 - W_max / v_nl) = frictionloss + b * W_max`:
- **Visco-damping mode** (`wheel_damping_for_wmax`):
  $$b_w(W_{\max}) = \frac{\tau_{\text{sat}}\left(1 - \frac{W_{\max}}{v_{\text{nl}}}\right) - f_{\text{loss}}}{W_{\max}}$$
- **Reduced no-load mode** (`wheel_vnl_for_wmax`):
  $$v_{\text{nl}}(W_{\max}) = \frac{W_{\max}}{1 - \frac{f_{\text{loss}} + b_{\text{nom}} W_{\max}}{\tau_{\text{sat}}}}$$

Under the `35.0 rad/s` wheel constants (`sat=14.0`, `v_nl=38.85`, `f_loss=0.2`, `b_nom=0.033925`):
- `35.0 rad/s` → `bw = 0.033925`, `vnl = 38.8500`, `v_roll = 3.010 m/s`
- `34.0 rad/s` → `bw = 0.045522`, `vnl = 37.6388`, `v_roll = 2.924 m/s`
- `33.0 rad/s` → `bw = 0.057821`, `vnl = 36.4340`, `v_roll = 2.838 m/s`

### 3.2 Wheel Curriculum Event & ADR Ordering (`speed6_terms.py`, `speed6_cfg.py`)
- **`wheel_band_at_step(step, steps_per_iter, anneal_iters, w_start, w_lo_end, w_hi_end)`**:
  - `w_cap = WHEEL_MAX_SPEED` (`35.0`), clamping `w_start`, `w_lo_end`, and `w_hi_end` to `<= 35.0` (never `> 35.0`, never `40.0`).
  - `frac = 1.0 if anneal_iters * steps_per_iter <= 0 else clamp(step / (anneal_iters * steps_per_iter), 0, 1)`.
  - Linearly interpolates `[w_lo, w_hi]` from `35.0` (`w_start`) to `[33.0, 35.0]`.
- **`wheel_max_speed_reset`** (with `model_fields = ("dof_damping",)` and `recompute = RecomputeLevel.set_const` for MJWarp):
  - Must be registered **after `xt_adr_sample`** in `cfg.events`!
  - Reads explicit `env._xt_adr_joint_damping_scale` (clamped `[0.5, 2.0]`) and falls back to tracking its own last written damping so repeated resets **never** compound `dof_damping`.
  - **`mode = "mixed"`**: On each reset env independently (`p = 0.5`):
    - Half use **viscous damping**: `dof_damping = wheel_damping_for_wmax(w_max) * adr_scale`, `velocity_limit_motor = WHEEL_NO_LOAD_SPEED` (`38.85`).
    - Half use **reduced no-load speed**: `dof_damping = WHEEL_JOINT_DAMPING * adr_scale` (`0.033925`), `velocity_limit_motor = wheel_vnl_for_wmax(w_max)`.
  - Stores `env._xt_wheel_frac = frac` globally so reward gates shift in lockstep.

### 3.3 Lockstep Gate Shifting (`wheel_gate_shift` & `Speed6VelocityCommand`)
When `wheel_adapt.shift_gates: true`:
1. **`Speed6VelocityCommandCfg.acs_floor_end = v0_end`**: Linearly interpolates `acs_floor` from `WHEEL_ROLL_LIMIT` (`3.01`) -> `2.924 m/s` using `env._xt_wheel_frac`.
2. **`wheel_gate_shift` wrapper** linearly shifts threshold params `[start -> end]` with `env._xt_wheel_frac`:
   - `joint_pos_penalty`: `v_lo: (3.0, v_lo_end)`, `v_hi: (WHEEL_ROLL_LIMIT, v0_end)` (`3.01 -> 2.924`)
   - `track_lin_vel_x_exp`: `v0: (WHEEL_ROLL_LIMIT, v0_end)` (`3.01 -> 2.924`)
   - `track_lin_vel_x_wide`: `v0: (WHEEL_ROLL_LIMIT, v0_end)` (`3.01 -> 2.924`)
   - `diagonal_pair_gait`: `v0: (WHEEL_ROLL_LIMIT, v0_end)` (`3.01 -> 2.924`)
   - `thigh_drive`: `gate_v: (WHEEL_ROLL_LIMIT, v0_end)` (`3.01 -> 2.924`)
   - `stroke_headroom`: `v0: (WHEEL_ROLL_LIMIT, v0_end)` (`3.01 -> 2.924`), `v_wheel_target: (3.0, v_wheel_target_end)`
   - `impact_speed_relax`: `relax_v_gate = WHEEL_ROLL_LIMIT` (`3.01`) -> `relax_v_gate_end = v0_end` (`2.924`).
   *(And for `play=True`, `scripts/mjlab/play.py` also uses `WHEEL_MAX_SPEED = 35.0` / `WHEEL_NO_LOAD_SPEED = 38.85` / `WHEEL_ROLL_LIMIT = 3.01` directly via `dhav1w_constants.py`.)*
3. **Composition rule (`speed6_cfg.py`)**: If a term uses `dt.slope_scaled`, keep `dt.slope_scaled` outer and set `inner=s6.wheel_gate_shift, shift_inner=old_inner`; apply `s6.impact_speed_relax` *outside* that wrapper so all impact-relaxed terms obey the shifted gate. Maintain `assert list(R)[0] == "stumble_reflex"`.

### 3.4 Additional `m5` / `hi7` Reward & Obstacle Hooks (`speed6_cfg.py`)
Required for Stage 2 (`m5`) and Stage 3 (`hi7`) over `m4`:
- `apply_speed6` support for scalar overrides inside `speed6`:
  - `progress_weight`: overrides `R["track_lin_vel_x_progress"].weight`
  - `stroke_weight`: overrides `R["stroke_headroom"].weight`
  - `joint_pos_s_min`: overrides `R["joint_pos_penalty"].params["s_min"]`
  - `x_track_k`: overrides `R["track_lin_vel_x_exp"].params["k"]`
  - `drag_scale`: multiplies `R["action_rate_l2"].weight` and `R["smoothness_legs"].weight` by `drag_scale`
- `sustained_torque_rms` (`speed6_terms.py`): `5 s` EMA RMS of motor-side leg torques (`calf` divided by `KNEE_REDUCTION = 2.0`), penalizing `relu(sqrt(ema) - frac * XT_PLATEAU) / XT_PLATEAU`.

### 3.5 Evaluator Hook (`train/eval/wheel_eval_hook.py`)
If evaluating checkpoints under reduced wheel speed without permanently modifying XML/constants, patch **all three** MuJoCo model builders when `XT_EVAL_WHEEL_WMAX` is set:
- `mujoco.MjModel.from_xml_path`
- `mujoco.MjModel.from_xml_string`
- **`mujoco.MjSpec.compile`** *(critical: `10 kg` payload scenes build via `MjSpec.compile()`, otherwise payload evals ignore the reduced wheel limit!)*
- Plus `_actuator.ActuatorModel.__init__` when `XT_EVAL_WHEEL_MODE=vnl`.

---

## 4. Guardrails & Anti-Patterns (Mandatory)

1. **NEVER repeat `m2` settings:**
   - Do **not** set `XT_ANCHOR_CMD_MAX=2.8` (leaving high commands un-anchored makes the policy evade `7–12 cm` box falls by crawling at `0.057 m/s`).
   - Do **not** train `mode: damping` alone (lets `velocity_limit_motor = 45.0` get exploited during `10 kg` kicks up to `40.8 rad/s`).
   - Always keep `XT_ANCHOR_CMD_MAX=""` (full-command anchor) and `mode: mixed`.
2. **NEVER train GPU and heavy CPU evals concurrently**, and set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1` during CPU evals (`--workers 4`–`8`, never `12+`).
3. **Training run naming**: `launch_speedlane.sh` skips any `--run_name` whose directory already exists under `logs/him_rsl_rl/mjlab/e2e/dhav1w/*_<RUN>`. Pick unique `RUN` names if re-running.

---

## 5. Step-by-Step Training Curriculum (`X2 → m4 → m5 → hi7 → hi75`)

### Stage 1 (`m4`): Mixed Wheel-Limit Adaptation (`X2 model_399` → `m4_300`)

**Goal:** Adapt `X2` from its old higher-speed prior to the **`[33.0, 35.0] rad/s` (`35.0 rad/s` max, `3.01 -> 2.924 m/s` gate)** wheel regime under `mode: mixed`, preserving obstacle clearance, slopes, and `10 kg` stability.

**Config ([speed6_wheel_m4.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m4.yaml)):** Built from `configs/branches/speed6_stage4.yaml` with `reward.wide_x_kernel: {std: 2.0, weight: 3.0}` and this `speed6` block (`w_start: 35.0` per `0913daa`):

```yaml
speed6:
  enabled: true
  dash: {p: 0.8, lo: 5.5, back: 3.0, yaw: 0.1, column: flat}
  lane: {share: 0.35, lo: 4.0}
  dash_lane_lo: 5.5
  payload_critic: true
  corner_lane: 0.6
  obstacle_mix: {enabled: true, heights: [0.07, 0.12],
                 height_cols: [boxes_a, boxes_b, boxes_c, boxes_d],
                 row_mix: 0.75, row_lo: 7,
                 mix_cols: [boxes_a, boxes_b, boxes_c, boxes_d]}
  stumble: {frames: 1, rear_anticipation: true, weight: 2.0}
  impact_relax: {hold_s: 1.5, scale: 0.0,
                 terms: [track_lin_vel_x_wide, track_lin_vel_x_progress,
                         track_lin_vel_x_exp, diagonal_pair_gait,
                         stroke_headroom, thigh_drive]}
  thigh_drive: {weight: 0.75, cap: 0.45}
  sustained_torque: {weight: -3.0, frac: 0.48, window_s: 5.0}
  wheel_adapt: {enabled: true, mode: mixed, steps_per_iter: 24, anneal_iters: 300,
                w_start: 35.0, w_lo_end: 33.0, w_hi_end: 35.0, shift_gates: true,
                v0_end: 2.924, v_lo_end: 2.45, v_wheel_target_end: 2.45}
```

**Launch command** (`beta = 0.20`, full-command anchor `""`, `500` iters, `cap = 7.0`, `seed = 42`, wall time `~41 min`):
```bash
bash train/branches/launch_speedlane.sh branch_speed6_wheel_m4 \
  configs/branches/speed6_wheel_m4.yaml \
  logs/speed6/keep/x2_anchor399_model_399.pt 0.2 "" 500 7.0 \
  logs/speed6/keep/x2_anchor399_model_399.pt 42
```

**Checkpoint Selection (`m4_300`):**
- Evaluate checkpoints at the end of/after anneal: `model_300.pt`, `model_400.pt`, `model_499.pt` via `eval_wheel_limit.py --wmax 34.0 --mode damping` and `--mode vnl` (remember to kill/finish GPU training first!).
- **Pick `model_300.pt` (`m4_300`)**: Best `10 kg` speed (`5.29 / 5.28 / 4.63 / 4.23 m/s` at `5.5–7.0`, matching in `vnl`), lowest wheel peak (`<= 35.06` `0 kg`, `<= 35.62 rad/s` `10 kg` up to `6.5`), `2/72` broad falls (`8/288`), `0/120` slope falls, `278/307` audit pass, `23.88 N·m` worst `10 kg @ 6.5` thigh RMS.

---

### Stage 2 (`m5`): Speed & Thermal-Headroom Polish at `cap = 6.5` (`m4_300` → `m5_300`)

**Goal:** Recover speed lost above `5.5 m/s` under the tighter wheel limit by holding `[33, 35] rad/s` from step `0`, increasing high-speed lane/wide-kernel/progress/thigh-drive rewards, reducing leg drag (`0.8x`), and relaxing `sustained_torque` fraction slightly (`0.48 -> 0.56` of `38.71 N·m = 21.68 N·m`).

**Config ([speed6_wheel_m5.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m5.yaml)):** Exact delta relative to `speed6_wheel_m4.yaml`:
- `reward.wide_x_kernel`: `{std: 2.5, weight: 5.0}` *(was `std: 2.0, weight: 3.0`)*
- `speed6` block changes:
  ```yaml
  speed6:
    # unchanged: enabled, dash, dash_lane_lo, payload_critic, corner_lane, obstacle_mix, stumble
    lane: {share: 0.45, lo: 4.5}                                  # was 0.35 / 4.0
    impact_relax: {hold_s: 1.1, scale: 0.0,                        # hold_s was 1.5
                   terms: [track_lin_vel_x_wide, track_lin_vel_x_progress,
                           track_lin_vel_x_exp, diagonal_pair_gait,
                           stroke_headroom, thigh_drive]}
    thigh_drive: {weight: 2.0, cap: 0.55}                          # was 0.75 / 0.45
    sustained_torque: {weight: -3.0, frac: 0.56, window_s: 5.0}    # frac was 0.48
    progress_weight: 3.0                                           # new
    stroke_weight: 1.5                                             # new
    joint_pos_s_min: 0.1                                           # new
    x_track_k: 0.8                                                 # new
    drag_scale: 0.8                                                # new
    wheel_adapt: {enabled: true, mode: mixed, steps_per_iter: 24, anneal_iters: 0,
                  w_start: 35.0, w_lo_end: 33.0, w_hi_end: 35.0, shift_gates: true,
                  v0_end: 2.924, v_lo_end: 2.45, v_wheel_target_end: 2.20}
  ```
  *(With `anneal_iters: 0`, `wheel_band_at_step` returns `frac = 1.0` from step `0`, so `w_start` is ignored at runtime — `[33.0, 35.0] rad/s` and shifted gates apply immediately.)*

**Launch command** (`beta = 0.25`, full-command anchor `""`, `400` iters, **`cap = 6.5`**, `seed = 42`, wall time `~35 min`):
```bash
M4=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-03_18-48-32_branch_speed6_wheel_m4/model_300.pt
bash train/branches/launch_speedlane.sh branch_speed6_wheel_m5 \
  configs/branches/speed6_wheel_m5.yaml \
  "$M4" 0.25 "" 400 6.5 "$M4" 42
```

**Checkpoint Selection (`m5_300`):**
- Evaluate `model_100.pt`, `model_200.pt`, `model_300.pt`, `model_399.pt` at `wmax = 34.0` (`damping` + `vnl`) and run `torque_rms_probe.py`.
- **Pick `model_300.pt` (`m5_300`)**: `1/72` broad falls, `0 / 10 kg` speed `5.55/5.36`, `5.90/5.49`, `6.13/5.46` (`5.5/6.0/6.5 m/s`), worst `10 kg @ 6.5` thigh torque `23.54 N·m` full-run / `26.00 N·m` 5 s window (`<= 26.5 N·m`).

---

### Stage 3 (`hi7` / `"hi17"`): `7.0 m/s` Cap Extension (`m5_300` → `hi7_299`)

**Goal:** Raise top-end speed beyond `m5_300`'s `6.5 m/s` cap by running the **exact same `speed6_wheel_m5.yaml` setup** with `XT_E2E_CAP` raised from `6.5` to `7.0` (`lin_vel_x: [-1.5, 7.0]`, `x_band_floor: 7.0`, `dash` and `lane` commands sampling up to `7.0 m/s`) for `300` iterations.

Verified diffs between `branch_speed6_wheel_m5` and `branch_speed6_wheel_m5_hi7` in logged `params/env.yaml` and `params/agent.yaml`:
- `env.yaml`: only `lin_vel_x` upper bound & `x_band_floor` changed (`6.5 -> 7.0`).
- `agent.yaml`: only `max_iterations` (`400 -> 300`) and `run_name` changed; everything else (`seed: 42`, `num_steps_per_env: 24`, `AnchoredPPO`, `entropy_coef: 0.01`, rewards, events) is **byte-identical**.

**Launch command** (`beta = 0.25`, full-command anchor `""`, **`300` iters**, **`cap = 7.0`**, `seed = 42`, wall time `~27 min`):
```bash
M5=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_01-13-41_branch_speed6_wheel_m5/model_300.pt
bash train/branches/launch_speedlane.sh branch_speed6_wheel_m5_hi7 \
  configs/branches/speed6_wheel_m5.yaml \
  "$M5" 0.25 "" 300 7.0 "$M5" 42
```

**Output checkpoint:** `logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_02-17-42_branch_speed6_wheel_m5_hi7/model_299.pt` (`hi7_299`, ~27 min).

---

### Stage 4 (`hi75`): `7.5 m/s` Cap Extension (`hi7_299` → `hi75_300`)

**Goal:** Push top forward speed past `7.0 m/s` directly on top of `hi7_299` under the native `35.0 rad/s` wheel physics (`0913daa`: `35.0 rad/s` max, `38.85 rad/s` no-load, `3.01 m/s` roll limit, `0.0339` damping) by raising `XT_E2E_CAP` from `7.0` to `7.5` (`lin_vel_x: [-1.5, 7.5]`, `x_band_floor: 7.5`) for `500` iterations while preserving `speed6_wheel_m5.yaml` (`mode: mixed [33, 35]`, full-command anchor `beta = 0.25`).

#### 4.1 What Is Required to Recreate `hi75` Over `hi7`
If reproducing directly on top of an existing `hi7` setup (before commit `0913daa`) or starting fresh from `hi7_299`, verify **every** prerequisite below:

1. **Native `35.0 rad/s` constants & XML (`0913daa`) must already be applied:**
   - [dhav1w_constants.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py) and [dhav1w.xml](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml):
     - `WHEEL_MAX_SPEED = 35.0`, `WHEEL_NO_LOAD_SPEED = 38.85` (wheel `velocity_limit: 38.85` instead of `45.0`), `WHEEL_ROLL_LIMIT = 3.01`, `WHEEL_JOINT_DAMPING = 0.0339` (`damping="0.0339"`).
     - Verify with `PYTHONPATH="" OMP_NUM_THREADS=1 python -m pytest -q tests/test_constants_consistency.py tests/test_wheel_limit_train.py` before launching.
   - `configs/branches/speed6_wheel_m5.yaml` (`sha256`: `dad4e20f325e3eb37a27d982532b0dd17474ea0690a1d9ed1327059b9bbdad70`) has `w_start: 35.0`, `anneal_iters: 0` (so `[33.0, 35.0] rad/s` and `v0_end = 2.924 m/s` gates apply from step `0`), `dash_lane_lo: 5.5`, `lane.lo: 4.5`. *(Do not modify any reward weights or ADR ranges between `hi7` and `hi75`.)*
2. **Inputs & Carried ADR:**
   - Parent checkpoint (used for **both** `--warm_start` and `XT_ANCHOR_CKPT`):
     `logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_02-17-42_branch_speed6_wheel_m5_hi7/model_299.pt` (`hi7_299`).
   - Carried ADR ranges: [carried_ranges.json](file:///home/robotiucs/x_constrained_test/logs/pipeline/S4V/carried_ranges.json) (`XT_CARRY_CURRICULUM=1`).
3. **Exact `hi7 -> hi75` Parameter Diff (`params/env.yaml` and `params/agent.yaml`):**
   - `env.yaml`:
     - Wheel `velocity_limit`: `45.0 -> 38.85`
     - `wheel_adapt.w_start`: `40.0 -> 35.0`
     - Lockstep gate starts (`v_hi`, `v0`, `gate_v`, `relax_v_gate`, `acs_floor`, `x_band_from`): `3.44 -> 3.01`
     - `commands.twist.ranges.lin_vel_x` & `x_band_floor`: `[-1.5, 7.0] / 7.0 -> [-1.5, 7.5] / 7.5` (`XT_E2E_CAP=7.5`)
   - `agent.yaml`:
     - `max_iterations`: `300 -> 500` (`save_interval: 100` saves `model_0`, `100`, `200`, `300`, `400`, `499.pt`)
     - `run_name`: `branch_speed6_wheel_m5_hi7 -> branch_speed6_wheel_m5_hi75`
     - Everything else (`seed: 42`, `num_steps_per_env: 24`, `AnchoredPPO`, `entropy_coef: 0.01`, rewards, events) is identical.
4. **Compute & naming guards:** Ensure GPU is idle (`nvidia-smi`), no heavy CPU evals are running concurrently, and use a new unique `RUN` name if `logs/him_rsl_rl/mjlab/e2e/dhav1w/*_branch_speed6_wheel_m5_hi75` already exists (`launch_speedlane.sh` exits early on existing run names).

#### 4.2 Launch Command (`beta = 0.25`, `cmd_max = ""`, `500` iters, `cap = 7.5`, `seed = 42`, wall time `~44 min`)
```bash
HI7=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_02-17-42_branch_speed6_wheel_m5_hi7/model_299.pt
bash train/branches/launch_speedlane.sh branch_speed6_wheel_m5_hi75 \
  configs/branches/speed6_wheel_m5.yaml \
  "$HI7" 0.25 "" 500 7.5 "$HI7" 42
```

#### 4.3 Multi-Checkpoint Evaluation & Selection (`hi75_100..499` → `hi75_300`)
After training finishes (`model_499.pt`), evaluate **all five** saved checkpoints (`100`, `200`, `300`, `400`, `499`) sequentially under native `35.0 rad/s` physics (`--actuator-model xterra2026` / `XT_ACT_LAW=xterra2026`, `OMP_NUM_THREADS=1`):

```bash
PY=/home/robotiucs/miniconda3/envs/dhav/bin/python
RUN=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_16-19-43_branch_speed6_wheel_m5_hi75

for IT in 100 200 300 400 499; do
  OUT="logs/speed6/eval_w35/hi75_${IT}"
  $PY scripts/export_deploy.py "$RUN/model_${IT}.pt" --out "$OUT/export" \
    --vx-max 7.5 --lat-acc 2.943 \
    --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 --lock-brake-k 0.0

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 \
    $PY train/eval/speed_probe.py "$OUT/export/final.pt" \
      --cmds 5.5 6.0 6.5 7.0 7.5 --payloads 0 10 --workers 4 \
      --actuator-model xterra2026 --out "$OUT/speedprobe.json"

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 \
    $PY train/eval/torque_rms_probe.py "hi75_${IT}=$OUT/export/final.pt" \
      --cmds 6.5 7.0 7.5 --secs 24 --workers 4 \
      --actuator-model xterra2026 --out "$OUT/torque_rms.json"

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 \
    XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py \
      --models "$OUT/export/final.pt" \
      --scen cruise55 stopgo steer4 --seeds 24 --seed0 200 \
      --workers 8 --out "$OUT/terrain72.json"

  OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy "$OUT/export/final.pt" \
    --actuator-model xterra2026 --workers 4 --out "$OUT/audit"

  OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy "$OUT/export/final.pt" \
    --slopes --only slope15 slope20 slope25 --actuator-model xterra2026 \
    --workers 4 --out "$OUT/slope"
done

# GPU ADR self-collision sweep across all 5 checkpoints:
XT_E2E_CONFIG=configs/branches/speed6_wheel_m5.yaml XT_E2E_CAP=7.5 \
  XT_E2E_CARRIED=logs/pipeline/S4V/carried_ranges.json \
  $PY train/eval/selfcol_probe.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V \
    --ckpt "$RUN"/model_{100,200,300,400,499}.pt --out logs/speed6/eval_w35/hi75_selfcol.json
```

**Observed Evaluation Sweep (`35.0 rad/s` native physics, vs. `hi7_299`):**

| Checkpoint | `Terrain.py` Falls (cruise / steer / stopgo m/s) | `speed_probe` `0 kg` (`5.5..7.5` m/s) | `speed_probe` `10 kg` (`5.5..7.5` m/s) | `deploy_audit` (pass, top0 mean/peak, top10 mean/peak, falls, SC) | Slopes `15–25°` (pass, falls) | GPU `selfcol` (`486,400` steps) |
|---|---|---|---|---|---|---|
| `hi7_299` (`cap 7.0`) | `4/288` (`1.74 / 2.86 / 1.49`) | `5.72 / 6.17 / 6.55 / 6.75` (`7.0` max) | `5.49 / 5.70 / 5.85 / 5.68` | `280/307`, `6.62 / 6.97`, `5.52 / 6.31`, `0` falls, `0` SC | `286/296`, `0` falls | — |
| `hi75_100` | `4/72` (`3.17 / 4.22 / 2.18`) | `5.81 / 6.22 / 6.56 / 6.69 / 6.67` | `5.75 / 5.82 / 5.96 / 6.04 / 5.57` | `274/307`, `6.58 / 6.85`, `5.44 / 6.06`, `0` falls, `0` SC | `291/300`, `0` falls | `82` SC (`17` fell `<1s`, `21` falls) |
| `hi75_200` | `4/72` (`1.85 / 3.31 / 1.53`) | `5.74 / 6.09 / 6.40 / 6.51 / 6.49` | `5.55 / 5.68 / 5.74 / 5.62 / 5.13` | `270/307`, `6.37 / 6.71`, `5.11 / 5.40`, `0` falls, `0` SC | `290/300`, `0` falls | `29` SC (`8` fell `<1s`, `10` falls) |
| **`hi75_300` (Selected)** | **`3/72` (`3.04 / 3.91 / 2.17`)** | **`5.81 / 6.29 / 6.65 / 6.86 / 6.89`** | `5.59 / 5.70 / 5.77 / 5.76 / 5.22` | `273/307`, **`6.74 / 7.12`**, `5.16 / 5.59`, `0` falls, `0` SC | `289/300`, `0` falls | `40` SC (`8` fell `<1s`, `11` falls) |
| `hi75_400` | `3/72` (`1.46 / 2.71 / 1.36`) | `5.69 / 6.21 / 6.54 / 6.60 / 6.61` | `5.50 / 5.72 / 5.90 / 5.71 / 4.96` | `277/307`, `6.52 / 6.79`, `4.92 / 5.05`, `0` falls, `0` SC | `293/300`, `0` falls | `39` SC (`6` fell `<1s`, `6` falls) |
| `hi75_499` | `5/72` (`1.55 / 2.95 / 1.48`) | `5.76 / 6.16 / 6.44 / 6.51 / 6.34` | `5.63 / 5.74 / 5.89 / 5.38 / 4.97` | `269/307`, `6.30 / 6.68`, `4.91 / 5.06`, `0` falls, `0` SC | `295/300`, `0` falls | `33` SC (`7` fell `<1s`, `11` falls) |

**Selection rationale for `hi75_300` (`model_300.pt`):**
- Highest unloaded speed across **all three** flat checks: **`6.89 m/s`** (`speed_probe` @ `7.5`), **`6.95 m/s`** sustained `24 s` (`torque_rms_probe` @ `7.5`, `17.1 s` 100 m time; thigh RMS / 5 s max `27.5/29.9 N·m`, `25.6/27.6` at `6.5`), and **`7.12 m/s` peak / `6.74 m/s` mean** (`deploy_audit` `top_speed_0kg`).
- Lowest terrain fall rate (`3/72 = 4.17%`, Wilson CI `[1.43%, 11.55%]`; corners `-x-y 0/18`, `-x+y 0/18`, `+x-y 0/18`, `+x+y 3/18`) while keeping high `cruise55 = 3.04 m/s`, `steer4 = 3.91 m/s`, `stopgo = 2.17 m/s` (whereas `hi75_200/400/499` slow sharply on obstacles to `1.46–1.85 m/s` cruise, and `hi75_100` has `4/72` falls and `82` GPU self-contacts vs. `40` on `hi75_300`).
- Zero audit falls & zero audit/slope self-contacts (`min clear = 0.0251 m` flat, `0.0111 m` slopes with `63` knee/base ground touch ticks on `slope25_down_4.19_10kg`); `std_mean = 1.8917` (`min = 0.9785`, `max = 4.004`).

#### 4.4 Eliminated Follow-up Screen: `hi8` (`cap = 8.0`, Not Selected)
A subsequent `500`-iteration `cap = 8.0` test from `hi75_300` (`branch_speed6_wheel_m5_hi8` -> `hi8_300`) raised `deploy_audit` peak by only `+0.05 m/s` (`7.17` vs `7.12 m/s`, `0 kg` `speed_probe` plateaued at `6.85 m/s`) while regressing to **`15 / 288` falls** on broad `Terrain.py` (`cruise = 1.89 m/s`, `steer4 = 2.95 m/s`) and `44` GPU self-contacts (`486,400` steps). **`hi75_300` remains the best checkpoint to carry into `conv2`.**

---

### Stage 4B (`hi75_edge_v2`): Pre-`conv2` Edge-Case Robustness Stage (`hi75_300` → `hi75_edge_v2`)

**Goal:** Harden `hi75_300` before `conv2` on the four remaining deployment edge-case failure clusters—**without** sacrificing flat speed, obstacle `cruise55` speed, or nominal stability:
1. **Self-collisions (`RMP_23`, `RPO_23`, `BDC_08`, `HSS_03`):** left–right `calf <-> calf`, left–right `wheel <-> calf`, and same-side `wheel <-> hip`.
2. **Exact `+20 ms` observation delay (`RPO_23`, `CMB_07`):** `+1` control tick (`20 ms`) proprioception delay on top of the nominal `5–20 ms` (`1–4` substeps) leg actuator lag.
3. **High-speed multi-directional `10 cm` box impacts (`RPO_24`, `BDC_08`):** diagonal, turning, compound `vx+vy+wz`, and straight sprints over `[0.07, 0.12] m` boxes at random spawn yaws.
4. **`<= 25°` 3D ramps & steep downhill clearance (`RMP_23`, `RMP_26`, `slope25_down_4.19_10kg` `63` knee/base touches on `hi75_300`):** pyramidal slopes across all headings.

> [!IMPORTANT]
> **Explicit Exclusions (Do Not Add):** Keep `low_mu_frac = 0.0`, `mid_brake_p = 0.0`, `dash_tilt_keep_p = 0.0`, `lock_brake_k = 0.0`, exact `20 ms` obs delay only (`exact_obs_20ms: true` — do **not** add `>= 25–40 ms` / extra wheel lag), and strictly **fast** multi-directional commands (`vx >= 3.5 m/s`) on `edge_box` (no slow `vx` band that induces obstacle stalling).

#### 4B.1 Exact Code Changes on Top of `hi75` (`b8b36c7`)
To reproduce `hi75_edge_v2` from a `hi75` codebase (`b8b36c7`), apply the following 5 code edits and 1 config file:

1. **`xterra_loco/mjlab/tasks/velocity/mdp/self_clearance.py` & `deploy_terms.py` (`extra_pairs`):**
   - Extend `SelfClearance.__init__(self, geom_names, geom_type, geom_size, device="cpu", extra_pairs: bool = False)` and forward `extra_pairs = bool(cfg.params.get("extra_pairs", False))` from `self_clearance_margin.__init__` / `__call__`:
     - Cross left–right calves (`("FL", "FR")`, `("RL", "RR")`): `cap_cap` for all `9` pairs of `(calf_collision1..3) x (calf_collision1..3)`.
     - Cross left–right wheel–calf: `disk_cap` between `{l}_wheel_collision` and `{r}_calf_collision{2,3}` (both directions).
     - Same-side front–rear wheel–hip (`("FL", "RL")`, `("FR", "RR")`): `disk_cap` between `{front}_wheel_collision ~ {rear}_hip_collision` and `{rear}_wheel_collision ~ {front}_hip_collision`.
2. **`xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` (`exact_obs_20ms` & `tilt_gravity.skip_cols`):**
   - Add `exact_obs_20ms: bool = False` to `loop_latency_reset.__call__(..., p_nominal=0.3, obs_prob=0.5, nominal_lag=(1, 4), exact_obs_20ms=False)`:
     - When `exact_obs_20ms=True`: set `obs_ticks = (torch.rand(n, device=dev, generator=g) >= float(p_nominal)).long()` (so `1 - p_nominal = 50%` of envs get `+1` tick = `20 ms` obs delay, `50%` get `0` obs delay), keep leg lag at `nl = torch.randint(1, 5, (n,))` (`5–20 ms`, nominal band), and set `wheel_lag = torch.zeros_like(lag)` (`0 ms` wheel lag, matching nominal `dhav1w` and `XT_OBS_DELAY_TICKS=1` headless sweep).
     - Store `_xt_obs_delay_ticks` and `_xt_act_lag` on `env` for `loop_latency_log`.
   - Add `skip_cols: tuple[int, ...] = ()` and `low_mu_frac: float = 0.0` (kept `0.0`) to `tilt_gravity.__call__`, and record `env._xt_tilt_phi = phi`, masking `on &= tt != int(c)` for geometric `slope_*` columns so robots on 3D `HfPyramidSlopedTerrainCfg` tiles are not double-tilted by gravity.
3. **`xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py` (`edge_reset`, `_speed_lanes`, `terrain_levels_box_mix`):**
   - **`edge_reset` (reset event registered after `dash_reset`):** tracks `box_cols` and `slope_cols`; independently draws `sel_box = on_box & (rand < box_yaw_p)` and `sel_slope = on_slope & (rand < slope_yaw_p)`, sets `env._xt_edge_box`, and for selected envs samples full `yaw = (rand * 2 - 1) * pi` (`[-180°, +180°]`) composed with `default_root_state[:, 3:7]` at `env_origins + default_root_state[:, :3]` with zero initial velocity.
   - **`Speed6VelocityCommandCfg` & `upgrade_to_speed6_command_cfg`:** add fields `edge_box_share: float = 0.0`, `edge_box_cols: tuple[int, ...] = ()`, `edge_slope_share: float = 0.0`, `edge_slope_cols: tuple[int, ...] = ()`, `mid_brake_p: float = 0.0` (kept `0.0`).
   - **`Speed6VelocityCommand._speed_lanes`:** compute `free = ~dash & ~self.is_standing_env[env_ids] & ~self.is_world_env[env_ids] & ~turn`, then sample three **disjoint** slices (`is_lane_env` set to `True` on each):
     1. **`eb_sel` (`free & on_box` with prob `edge_box_share = 0.15` across `boxes_a..d`):** draw `modes = randint(0, 4)`, `sign_y`, `sign_z in {-1, +1}`, `lat_max = getattr(self.cfg, "lat_acc_max", 2.943)`:
        - Mode `0` (diagonal sprint): `vx in [min(4.5, cap), cap]`, `vy = sign_y * [0.4, 0.9]`, `wz = 0`.
        - Mode `1` (high-speed turn): `vx in [min(4.0, cap), min(6.5, cap)]`, `vy = 0`, `wz = sign_z * [0.35, clamp(lat_max / vx, 0.35, 1.5)]`.
        - Mode `2` (compound `vx + vy + wz` for `RPO_24`/`BDC_08`): `vx in [min(3.5, cap), cap]`, `vy = sign_y * [0.3, 0.7]`, `wz = sign_z * [0.3, clamp(lat_max / vx, 0.30, 1.0)]`.
        - Mode `3` (straight sprint): `vx in [min(dash_lo=5.5, cap), cap]`, `vy = 0`, `wz = 0`.
     2. **`es_sel` (`free & ~eb_sel & on_sl` where `tilt > 0.07` or `terrain_types in edge_slope_cols`, prob `edge_slope_share = 0.45`):** `vx in [min(lane_lo=4.5, cap), cap]`, keeping `vel_command_b` `vy/wz` unchanged (`vx` pushed to high-speed downhill/uphill band).
     3. **Nominal lane `sel` (`free & ~eb_sel & ~es_sel`, prob `lane_share = 0.45`):** `vx in [min(lane_lo, cap), cap]`, `vy = 0`, `wz = 0`.
   - **`terrain_levels_box_mix(..., slope_cols=(), slope_frac=0.0, slope_row_lo=6)`:** also calls `mix_box_rows` on `slope_cols` (`slope_frac = 0.50`, `slope_row_lo = 6`) so `50%` of slope-column episodes sample rows `6..9` (`~16°..25°`).
4. **`xterra_loco/mjlab/tasks/velocity/config/dhav1w/speed6_cfg.py` (`apply_speed6`):**
   - **3D `slope_terrain`:** update existing sub-terrain proportions from `slope_terrain.shares` and add `HfPyramidSlopedTerrainCfg` entries `"slope_up"` (`inverted=True`, `proportion=0.03`) and `"slope_down"` (`inverted=False`, `proportion=0.07`) with `slope_range=(0.0, tan(25°))`, `platform_width=2.0`, `horizontal_scale=0.2`. Pass `slope_cols` into `tilt_gravity.params["skip_cols"]` and `terrain_levels_box_mix`.
   - **`edge_reset` & `upgrade_to_speed6_command_cfg`:** register `edge_reset` after `dash_reset`; wire `edge.box_share`, `edge.slope_share`, `box_cols`, `slope_cols`, and `mid_brake_p=0.0`.
   - **`latency`:** wrap actor `_DELAY_TERMS` (`base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_vel`) with `adr.obs_delayed`; set robot actuators to `delay_min_lag=0 if is_wheel else 1`, `delay_max_lag=dt.LAG_CAPACITY` (`8`), `delay_hold_prob=1.0`, `delay_update_period=0`; add `"loop_latency_ms": {"nominal": 20.0, "lim_lo": 20.0, "lim_hi": max(25.0, hi_ms), "delta": 5.0, "fixed": True, "init_lo": lo_ms, "init_hi": hi_ms}` into **both** `xt_adr_sample` and `xt_adr` sharing the same `dims` dict; add `loop_latency` reset event (`p_nominal=0.50`, `obs_prob=1.0`, `exact_obs_20ms=True`) and `loop_latency_log` curriculum logger.
   - **`extra_self_clearance`:** set `extra_pairs: True` on `cfg.rewards["self_clearance"].params`.
5. **`train/branches/launch_speedlane.sh`:**
   - Change `export OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to:
     ```bash
     export OMP_NUM_THREADS=8
     export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
     ```
     (so passing `PYTORCH_CUDA_ALLOC_CONF=""` disables expandable segments cleanly on hosts with kernel/userland NVML mismatch).
6. **Config file [speed6_wheel_m5_edge_v2.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m5_edge_v2.yaml):**
   Exact diff on top of [speed6_wheel_m5.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m5.yaml) (all `wheel_adapt`, `dash`, `lane`, `obstacle_mix`, `stumble`, `impact_relax`, `thigh_drive`, `sustained_torque`, `progress_weight`, `stroke_weight`, `drag_scale`, `x_track_k`, and reward weights remain **identical**):
   ```yaml
   # Append under speed6:
     extra_self_clearance: true
     latency: {enabled: true, min_ms: 20.0, max_ms: 20.0, p_nominal: 0.50, obs_prob: 1.0, exact_obs_20ms: true}
     slope_terrain:
       enabled: true
       max_deg: 25.0
       platform_m: 2.0
       horizontal_scale: 0.2
       shares: {flat: 0.12, random_rough: 0.10, boxes_a: 0.17, boxes_b: 0.17, boxes_c: 0.17, boxes_d: 0.17}
       slope_up_share: 0.03
       slope_down_share: 0.07
       row_mix: 0.50
       row_lo: 6
       low_mu_frac: 0.0
     edge:
       enabled: true
       box_yaw_p: 0.15
       box_share: 0.15
       slope_yaw_p: 0.70
       slope_share: 0.45
       dash_tilt_keep_p: 0.0
       mid_brake_p: 0.0
   ```

#### 4B.2 Pre-Launch Verification & Launch (`beta = 0.35`, `400` iters, `cap = 7.5`, `seed = 42`)
1. **Unit tests:**
   ```bash
   PYTHONPATH="" OMP_NUM_THREADS=1 /home/robotiucs/miniconda3/envs/dhav/bin/python -m pytest -q tests/
   # Expected: 328 passed, 2 skipped (includes tests/test_edge_stage.py::TestEdgeStage::test_edge_v2_yaml_and_exact_obs_20ms)
   ```
2. **64-env 5-step GPU smoke check:**
   ```bash
   XT_E2E_CONFIG=configs/branches/speed6_wheel_m5_edge_v2.yaml PYTHONPATH="" PYTORCH_CUDA_ALLOC_CONF="" \
     /home/robotiucs/miniconda3/envs/dhav/bin/python -c '
   import torch
   from mjlab.envs import ManagerBasedRlEnv
   from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import e2e_env_cfg
   from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
   cfg = e2e_env_cfg("S4V", play=False); cfg.scene.num_envs = 64
   env = ManagerBasedRlEnv(cfg, device="cuda:0"); obs, _ = env.reset()
   act = torch.zeros((64, env.action_manager.total_action_dim), device="cuda:0")
   for _ in range(5):
       obs, rew, *_ = env.step(act)
   print("actor:", tuple(obs["actor"].shape), "critic:", tuple(obs["critic"].shape),
         "lat:", dt.loop_latency_log(env, torch.arange(64, device="cuda:0")))
   env.close()
   '
   # Verified: actor (64, 360), critic (64, 418), 0 NaNs, obs_delay_share ~0.50, total_ms_mean ~22.5-24.6 ms
   ```
3. **Training launch (`0:36:46` on `NVIDIA RTX A4000`, `6.32 s/iter`, `400` iters → `model_0, 100, 200, 300, 399.pt`):**
   ```bash
   HI75=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_16-19-43_branch_speed6_wheel_m5_hi75/model_300.pt
   PYTHONPATH="" PYTORCH_CUDA_ALLOC_CONF="" bash train/branches/launch_speedlane.sh \
     branch_speed6_wheel_m5_hi75_edge_v2 \
     configs/branches/speed6_wheel_m5_edge_v2.yaml \
     "$HI75" 0.35 "" 400 7.5 "$HI75" 42
   ```

**Training Output:** `logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_15-39-51_branch_speed6_wheel_m5_hi75_edge_v2/model_{100,200,300,399}.pt`

#### 4B.3 Evaluated Checkpoints (`selfcol_probe`, `speed_probe`, `Terrain.py` `0 ms` & `+20 ms`)
All checkpoints exported via:
```bash
scripts/export_deploy.py <ckpt> --out <dir> --vx-max 7.5 --lat-acc 2.943 \
  --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 --lock-brake-k 0.0
```

| Checkpoint | `Terrain.py` `0 ms` `72` runs (`cruise55 / stopgo / steer4`) | `Terrain.py` `+20 ms` obs `72` runs (`cruise55 / stopgo / steer4`) | GPU `selfcol` (`S4V`, `CAP=7.5`, `speed6_wheel_m5.yaml`) | `speed_probe` `0 kg` (`5.5..7.5` m/s) | `speed_probe` `10 kg` (`5.5..7.5` m/s) |
|---|---|---|---|---|---|
| `hi75_300` (Parent) | **`3/72`** (`3.04 / 2.17 / 3.91`; `-x-y 0/18, -x+y 0/18, +x-y 0/18, +x+y 3/18`) | `35/72` (`cruise 2.87`; `-x-y 6/18, -x+y 4/18, +x-y 13/18, +x+y 12/18`) | `76` SC (`0.16/1k`), `19` fell `<1s`, `22` all falls | `5.81 / 6.29 / 6.65 / 6.86 / 6.89` | `5.59 / 5.70 / 5.77 / 5.76 / 5.22` |
| `edge_v2_100` | `13/72` (`7/24@2.68 / 5/24@2.14 / 1/24@3.91`; `-x-y 1/18, -x+y 1/18, +x-y 6/18, +x+y 5/18`) | `27/72` (`15/24@2.45 / 6/24@2.00 / 6/24@3.86`; `-x-y 5/18, -x+y 3/18, +x-y 9/18, +x+y 10/18`) | `38` SC (`0.08/1k`), `11` fell `<1s`, `18` all falls | `5.85 / 6.48 / 6.82 / 6.92 / 6.91` | `5.63 / 5.80 / 6.07 / 5.98 / 5.43` |
| `edge_v2_200` | `18/72` (`6/24@2.37 / 4/24@1.90 / 8/24@3.56`; `-x-y 0/18, -x+y 1/18, +x-y 9/18, +x+y 8/18`) | `40/72` (`15/24@2.21 / 12/24@1.90 / 13/24@3.58`; `-x-y 6/18, -x+y 3/18, +x-y 14/18, +x+y 17/18`) | `82` SC (`0.17/1k`), `9` fell `<1s`, `11` all falls | `6.23 / 6.79 / 7.14 / 7.19 / 7.18` | `5.81 / 5.97 / 6.00 / 5.83 / 5.07` |
| **`edge_v2_300`** | **`3/72`** (`1/24@1.42 / 1/24@1.54 / 1/24@2.68`; `-x-y 0/18, -x+y 0/18, +x-y 2/18, +x+y 1/18`) | **`17/72`** (`6/24@1.35 / 3/24@1.59 / 8/24@2.95`; `-x-y 0/18, -x+y 0/18, +x-y 8/18, +x+y 9/18`) | **`25` SC (`0.05/1k`), `4` fell `<1s`, `6` all falls** | `5.97 / 6.39 / 6.84 / 7.03 / 7.05` | `5.74 / 5.87 / 6.01 / 5.70 / 5.02` |
| `edge_v2_399` | `8/72` (`3/24@2.37 / 0/24@1.70 / 5/24@3.24`; `-x-y 0/18, -x+y 0/18, +x-y 4/18, +x+y 4/18`) | `26/72` (`10/24@2.19 / 7/24@1.74 / 9/24@3.22`; `-x-y 4/18, -x+y 3/18, +x-y 8/18, +x+y 11/18`) | `63` SC (`0.13/1k`), `8` fell `<1s`, `9` all falls | `5.86 / 6.38 / 6.96 / 7.19 / 7.25` | `5.64 / 5.73 / 5.84 / 5.79 / 5.11` |

*(Evaluation ended after the `+20 ms` `terrain72` sweep per user decision; `deploy_audit`, `--slopes`, and `torque_rms_probe` were not run.)*

**Observations through `+20 ms` (`edge_v2_300` vs `edge_v2_399` vs `hi75_300`):**
- **`edge_v2_300`** delivers huge robustness and flat-speed gains: **`25` GPU self-contacts** (vs `76` on `hi75_300`, falls `22 -> 6`), **`17/72` falls at `+20 ms`** (over `2x` fewer than `hi75_300` `35/72`, `0/36` falls on rear-heavy `-x±y`), matches `hi75_300` **`3/72` at `0 ms`**, and raises flat speed (`0 kg` `7.05` vs `6.89 m/s`, `10 kg` `6.01` vs `5.77 m/s`). However, it slows down aggressively on `Terrain.py` obstacles (`cruise55 = 1.42 m/s` at `0 ms` / `1.35 m/s` at `+20 ms`, `steer4 = 2.68 m/s` vs `hi75_300`'s `3.04` / `3.91 m/s`).
- **`edge_v2_399`** keeps higher obstacle speed (`cruise55 = 2.37 m/s` at `0 ms`, `2.19 m/s` at `+20 ms`, `steer4 = 3.24 m/s`) and highest `0 kg` peak speed (`7.25 m/s`), still beats `hi75_300` at `+20 ms` (`26/72` vs `35/72`) and on self-collisions (`63` vs `76`, falls `9` vs `22`), but has `8/72` falls at `0 ms` (vs `3/72` on `hi75_300`).
- `submission/final.pt`, root `final.pt`, `submission/deploy.yaml`, root `deploy.yaml`, `submission/final_weights.pt`, `submission/agent.yaml`, and `submission/MODEL_CARD.md` have been updated to **`edge_v2_300`** (`logs/speed6/eval_w35/hi75_edge_v2_300/export/`) ready for submission on `main`.

---

### Stage 5: `conv2` Action-Std Convergence (`hi75_edge_v2` / `hi75_300` → `model_1199.pt`)

**Goal:** Collapse the stochastic training action `std` down to **`0.2500`** (`< 0.3` rule threshold) over `1000` geometric anneal iterations plus `200` hold iterations (`1200` total → `model_1199.pt`) **without** mean-policy drift or stability regression, running under the `35.0 rad/s` (`38.85` no-load, `3.01 m/s` roll limit, `0.0339` damping) constants (`0913daa`) and [speed6_wheel_m5.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m5.yaml) (or `speed6_wheel_m5_edge_v2.yaml` if preserving edge hooks during `conv2`).

#### 5.1 Required `conv2` Mechanisms in [anchored_ppo.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/rl/anchored_ppo.py)
Launched via [launch_conv2.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_conv2.sh):
1. **`XT_STD_ANNEAL="0.25,1000"`**: Sets `std_param` once per iteration to `s0 * (0.25 / s0) ** min(k / 1000, 1)` and sets `requires_grad_(False)` (freezes `std` across `1000..1199`).
2. **`XT_ANCHOR_SCALE="current"`** (with `XT_ANCHOR_BETA="0.3"` and `XT_ANCHOR_CKPT=<candidate_ckpt>`): Normalizes `(mu - mu_ref)` by the actor's **current** `std` instead of the reference `std`. *(Using `"ref"` becomes ~`40x` too weak once `std` reaches `0.25`, causing policy drift and `82/288` falls.)*
3. **`XT_STD_TIMING="after"`**: Applies `_std_schedule_step()` at the *end* of `update()`, so rollout `k` uses the exact `std` scheduled at the end of update `k - 1`.
4. **`XT_ACT_PERTURB="1.0"`**: Injects residual environment noise `N(0, sqrt(max(s0^2 - s^2, 0))^2)` in `act()` so the robot continues experiencing the original exploration disturbance level while the policy's own `std_param` shrinks to `0.25`.
5. **`XT_ENTROPY_COEF="0.0"`**: Disables PPO entropy bonus while `std` is frozen (`desired_kl: 0.01`, `max_iterations: 1200`, `seed: 42`).

#### 5.2 Launch Command
Run via [launch_conv2.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_conv2.sh) (`~98 min` on `cuda:0` for `1200` iters):
- **Continuing sequentially from Stage 4 (`hi75_300` at `cap = 7.5`) — next step for converged `hi75`:**
  ```bash
  HI75=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_16-19-43_branch_speed6_wheel_m5_hi75/model_300.pt
  bash train/branches/launch_conv2.sh branch_conv2_w35_hi75 \
    "$HI75" \
    configs/branches/speed6_wheel_m5.yaml \
    xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V \
    7.5 \
    logs/pipeline/S4V/carried_ranges.json \
    1000 1200 0.3 1.0
  ```
- **Previous `conv2_m1199` reference (from `m5_300` at `cap = 6.5`, archived in `logs/speed6/eval_w35/post_conv2/export_backup/`):**
  ```bash
  M5=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-04_01-13-41_branch_speed6_wheel_m5/model_300.pt
  bash train/branches/launch_conv2.sh branch_conv2_w35_m5 \
    "$M5" \
    configs/branches/speed6_wheel_m5.yaml \
    xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V \
    6.5 \
    logs/pipeline/S4V/carried_ranges.json \
    1000 1200 0.3 1.0
  ```

**Output checkpoint:** `logs/him_rsl_rl/mjlab/e2e/dhav1w/<timestamp>_branch_conv2_.../model_1199.pt` (`mean_std = 0.2500`).

---

## 6. Post-Training Export, MuJoCo Viewer & PS Verification (`35.0 rad/s` Limits)

1. **Export selected checkpoint (`edge_v2_300` / `hi75_300`, or post-`conv2` `model_1199.pt`) to TorchScript (`final.pt`):**
   Use `--vx-max 7.5` (for `hi75_edge_v2` / `hi75`) or `--vx-max 6.5` (for `conv2_m1199`):
   ```bash
   PY=/home/robotiucs/miniconda3/envs/dhav/bin/python
   CKPT=logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_15-39-51_branch_speed6_wheel_m5_hi75_edge_v2/model_300.pt
   OUT=logs/speed6/eval_w35/hi75_edge_v2_300
   $PY scripts/export_deploy.py "$CKPT" --out "$OUT/export" \
     --vx-max 7.5 --lat-acc 2.943 \
     --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 --lock-brake-k 0.0
   ```
   *(Current `submission/` + root export holds **`hi75_edge_v2_300`**: `final.pt` `sha256 = 1e175277...`, `deploy.yaml` `sha256 = 4541266e...`, `final_weights.pt` `sha256 = c1e82f4d...`, `std_mean = 1.8807` pre-`conv2`; run Stage 5 `conv2` before final freeze to bring `std_param` mean `< 0.3`.)*
2. **Interactive MuJoCo viewer (`hi75_300`):**
   ```bash
   # Ramps & obstacles (unloaded flat = --gamma 0.0, 10 kg obstacle course = --gamma 1.0):
   XT_ACT_LAW=xterra2026 /home/robotiucs/miniconda3/envs/dhav/bin/python train/eval/terrain_ramps.py \
     --model submission/final.pt --gamma 1.0

   # Standard Terrain.py viewer:
   XT_ACT_LAW=xterra2026 /home/robotiucs/miniconda3/envs/dhav/bin/python train/eval/terrain_view_xt2026.py \
     --model submission/final.pt --gamma 1.0
   ```
3. **Run the verification suite & PS packaging checks sequentially (`OMP_NUM_THREADS=1`):**
   - **Unit & consistency tests**: `PYTHONPATH="" OMP_NUM_THREADS=1 $PY -m pytest -q tests/` (`328 passed, 2 skipped, 3 subtests passed` with `test_edge_stage.py`).
   - **Export & YAML verification**: Confirm `final.pt == submission/final.pt`, `deploy.yaml == submission/deploy.yaml` (`velocity_limit: 38.85` on wheels, `24.3`/`12.15` on legs, `lin_vel_x: [-1.5, 7.5]` for `hi75`), and run:
     `$PY runners/policy.py final.pt`, `$PY runners/policy.py submission/final.pt`, `$PY scripts/export_final.py --check final.pt`, and `$PY scripts/export_final.py --check submission/final.pt`.
   - **Organisers' starter sanity check**: `PY=$PY scripts/eval_hs_dhav1w.sh submission/final.pt`
   - **Flat top speed**: `$PY train/eval/speed_probe.py "$OUT/export/final.pt" --cmds 5.5 6.0 6.5 7.0 7.5 --payloads 0 10 --workers 4 --actuator-model xterra2026 --out "$OUT/speedprobe.json"`
   - **Sustained `100 m` torque**: `$PY train/eval/torque_rms_probe.py "cand=$OUT/export/final.pt" --cmds 6.5 7.0 7.5 --secs 24 --workers 4 --actuator-model xterra2026 --out "$OUT/torque_rms.json"`
   - **Deployability audit**: `$PY scripts/deploy_audit.py --policy "$OUT/export/final.pt" --actuator-model xterra2026 --workers 4 --out "$OUT/audit"`
   - **Slopes (`15°/20°/25°`)**: `$PY scripts/deploy_audit.py --policy "$OUT/export/final.pt" --slopes --only slope15 slope20 slope25 --actuator-model xterra2026 --workers 4 --out "$OUT/slope"`
   - **Broad 288-run `Terrain.py`** (use `--workers 8`, `~0.73 GiB` RSS/worker):
     ```bash
     OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 \
     XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py \
       --models "$OUT/export/final.pt" \
       --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 \
       --workers 8 --out "$OUT/terrain288.json"
     ```

### Reference Benchmarks (`35.0 rad/s` Native Physics)
- **Current pre-`conv2` submission (`hi75_300`, `cap = 7.5`):** `7.12 m/s` audit peak (`6.74` mean), `6.89 m/s` `speed_probe`, `6.95 m/s` 24 s sustained (`17.1 s` 100 m), `3/72` (`4.17%`) `Terrain.py` falls (`cruise 3.04`, `steer 3.91`, `stopgo 2.17 m/s`), `0/72` slope falls, `273/307` audit (`0` falls, `0` SC), `40` GPU self-contacts / `486,400` steps; `std_mean = 1.8917` (pre-`conv2`) and sustained thigh torque `25.6–27.5 / 27.6–29.9 N·m` (`0 kg` `6.5–7.5`) exceeds `26.5 N·m`.
- **Previous converged reference (`conv2_m1199` from `m5_300`, `cap = 6.5`):** `mean_std = 0.2500` (`< 0.3`), **`5 / 288` falls (`1.74%`)** (`cruise55 1/96` at `2.39 m/s`, `steer4 4/96` at `3.37 m/s`, `stopgo 0/96` at `1.80 m/s`), flat `0 kg` `5.22 / 5.53 / 5.91 / 6.15 m/s`, `10 kg` `5.11 / 5.37 / 5.56 / 5.59 m/s`, worst `10 kg @ 6.5` thigh torque `23.7 / 26.0 N·m` (`<= 26.5 N·m`), `deploy_audit` `284 / 307` (`0` falls, `0` SC, `top_speed_0kg = 6.24 m/s`, `top_speed_10kg = 5.77 m/s`), `--slopes` `0 / 72` falls (`6/7` targets).
