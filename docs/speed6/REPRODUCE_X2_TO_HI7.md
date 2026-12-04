# Agent Reproduction Curriculum: `X2 model_399` → `hi7` → `[Finetune]` → `conv2_m1199`

> **Naming Note:** User shorthand `hi17` refers to **`hi7`** (`branch_speed6_wheel_m5_hi7`, checkpoint `model_299.pt`).
> Note on historical vs. sequential lineage: in the repo's actual run log, `branch_conv2_w35_m5` (`conv2_m1199`) forked directly from `m5_300` at `cap = 6.5 m/s`. This curriculum follows your requested sequential template (`X2 -> m4 -> m5 -> hi7 -> [empty Finetune stage] -> conv2`) while documenting both the sequential continuation command and the exact `conv2_m1199` parameters.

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
                          │     └── Stage 4: Finetune (empty placeholder)
                          │           └── Stage 5: conv2 (1200 iters, std 1.76->0.25) ──► model_1199.pt
                          └── [Repo conv2_m1199 path]: m5_300 ─► conv2 (cap 6.5, 1200 iters) ─► conv2_m1199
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

## 5. Step-by-Step Training Curriculum (`X2 → m4 → m5 → hi7`)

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

**Output checkpoint:** `logs/him_rsl_rl/mjlab/e2e/dhav1w/<timestamp>_branch_speed6_wheel_m5_hi7/model_299.pt` (`hi7_299`).

---

### Stage 4: Finetune

---

### Stage 5: `conv2` Action-Std Convergence (`→ conv2_m1199`)

**Goal:** Collapse the stochastic training action `std` from `~1.76` down to **`0.2500`** (`< 0.3` rule threshold) over `1000` geometric anneal iterations plus `200` hold iterations (`1200` total → `model_1199.pt`) **without** mean-policy drift or stability regression, running under the `35.0 rad/s` (`38.85` no-load, `3.01 m/s` roll limit, `0.0339` damping) constants (`0913daa`) and [speed6_wheel_m5.yaml](file:///home/robotiucs/x_constrained_test/configs/branches/speed6_wheel_m5.yaml).

#### 5.1 Required `conv2` Mechanisms in [anchored_ppo.py](file:///home/robotiucs/x_constrained_test/xterra_loco/mjlab/rl/anchored_ppo.py)
Launched via [launch_conv2.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_conv2.sh):
1. **`XT_STD_ANNEAL="0.25,1000"`**: Sets `std_param` once per iteration to `s0 * (0.25 / s0) ** min(k / 1000, 1)` and sets `requires_grad_(False)` (freezes `std` across `1000..1199`).
2. **`XT_ANCHOR_SCALE="current"`** (with `XT_ANCHOR_BETA="0.3"` and `XT_ANCHOR_CKPT=<candidate_ckpt>`): Normalizes `(mu - mu_ref)` by the actor's **current** `std` instead of the reference `std`. *(Using `"ref"` becomes ~`40x` too weak once `std` reaches `0.25`, causing policy drift and `82/288` falls.)*
3. **`XT_STD_TIMING="after"`**: Applies `_std_schedule_step()` at the *end* of `update()`, so rollout `k` uses the exact `std` scheduled at the end of update `k - 1`.
4. **`XT_ACT_PERTURB="1.0"`**: Injects residual environment noise `N(0, sqrt(max(s0^2 - s^2, 0))^2)` in `act()` so the robot continues experiencing the original exploration disturbance level while the policy's own `std_param` shrinks to `0.25`.
5. **`XT_ENTROPY_COEF="0.0"`**: Disables PPO entropy bonus while `std` is frozen (`desired_kl: 0.01`, `max_iterations: 1200`, `seed: 42`).

#### 5.2 Launch Command
Run via [launch_conv2.sh](file:///home/robotiucs/x_constrained_test/train/branches/launch_conv2.sh) (`~98 min` on `cuda:0` for `1200` iters):
- **Continuing sequentially from Stage 4 (`hi7` / Finetune candidate):**
  ```bash
  CANDIDATE=logs/him_rsl_rl/mjlab/e2e/dhav1w/<stage4_or_hi7_run>/<ckpt>.pt
  bash train/branches/launch_conv2.sh branch_conv2_w35_hi7 \
    "$CANDIDATE" \
    configs/branches/speed6_wheel_m5.yaml \
    xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V \
    7.0 \
    logs/pipeline/S4V/carried_ranges.json \
    1000 1200 0.3 1.0
  ```
- **Exact command that produced repo's latest `conv2_m1199` (from `m5_300` at `cap = 6.5`):**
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

## 6. Post-Training Export & Verification Under Organizer `35.0 rad/s` Limits

1. **Export `model_1199.pt` (or `hi7_299`) to TorchScript (`final.pt`):**
   Use `--vx-max 6.5` (for `conv2_m1199` / `cap = 6.5`) or `--vx-max 7.0` (for `hi7` / `cap = 7.0`):
   ```bash
   PY=/home/robotiucs/miniconda3/envs/dhav/bin/python
   CKPT=logs/him_rsl_rl/mjlab/e2e/dhav1w/<conv2_run>/model_1199.pt
   OUT=logs/speed6/eval_w35/post_conv2
   $PY scripts/export_deploy.py "$CKPT" --out "$OUT/export" \
     --vx-max 6.5 --lat-acc 2.943 \
     --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 --lock-brake-k 0.0
   ```
   *(Verify `distribution.std_param` mean `< 0.3` in exported weights `final_weights.pt`.)*
2. **Run the verification suite & packaging checks sequentially (`OMP_NUM_THREADS=1`):**
   - **Unit & consistency tests**: `OMP_NUM_THREADS=1 $PY -m pytest -q tests/` (must pass with `0` failures; `325 passed, 2 skipped, 3 subtests passed` on `Lim_33-35`).
   - **Export & YAML verification**: Verify `deploy.yaml` and `submission/deploy.yaml` are byte-identical (`velocity_limit: 38.85` on wheels, `24.3`/`12.15` on legs, `lin_vel_x: [-1.5, 6.5]`), and run:
     `$PY runners/policy.py submission/final.pt` and `$PY scripts/export_final.py --check submission/final.pt`.
   - **Flat top speed**: `$PY train/eval/speed_probe.py "$OUT/export/final.pt" --cmds 5.0 5.5 6.0 6.5 --payloads 0 10 --workers 4 --actuator-model xterra2026 --out "$OUT/speedprobe.json"` *(include `7.0` for `hi7`)*
   - **Sustained `100 m` torque**: `$PY train/eval/torque_rms_probe.py --models "$OUT/export/final.pt" --cmds 5.5 6.0 6.5 --duration 24 --workers 4 --actuator-model xterra2026 --out "$OUT/torque_rms.json"` *(include `7.0` for `hi7`)*
   - **Deployability audit**: `$PY train/eval/deploy_audit.py "$OUT/export/final.pt" --actuator-model xterra2026 --workers 4 --out "$OUT/audit"`
   - **Slopes (`15°/20°/25°`)**: `$PY train/eval/deploy_audit.py "$OUT/export/final.pt" --slopes --only slope15 slope20 slope25 --actuator-model xterra2026 --workers 4 --out "$OUT/slope"`
   - **Broad 288-run `Terrain.py`** (use `--workers 8`, `~0.73 GiB` RSS/worker):
     ```bash
     OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 \
     XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py \
       --models "$OUT/export/final.pt" \
       --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 \
       --workers 8 --out "$OUT/terrain288.json"
     ```

### Reference Benchmark (`conv2_m1199` at `35.0 rad/s`, `cap = 6.5`)
- `mean_std`: **`0.2500`** (`< 0.3` gate met)
- Broad `Terrain.py`: **`5 / 288` falls** (`1.74%`, `cruise55 1/96` at `2.39 m/s`, `steer4 4/96` at `3.37 m/s`, `stopgo 0/96` at `1.80 m/s`)
- Flat `speed_probe`: `0 kg` `5.22 / 5.53 / 5.91 / 6.15 m/s`; `10 kg` `5.11 / 5.37 / 5.56 / 5.59 m/s` (`5.0–6.5`)
- Sustained `100 m` thigh torque: worst `10 kg @ 6.5` = `23.7 / 26.0 N·m` (`<= 26.5 N·m` limit)
- `deploy_audit`: **`284 / 307`** checks pass (`0` falls, `0` self-contacts, `top_speed_0kg = 6.24 m/s`, `top_speed_10kg = 5.77 m/s`); `--slopes` `15°–25°`: **`0 / 72` falls**, `6/7` targets.

*(Note: continuing from `hi7_299` with `cap = 7.0` trades higher peak speed `6.75 / 5.85 m/s` against `> 26.5 N·m` sustained thigh torque above `cmd 5.5` unless Stage 4 addresses thermal torque before `conv2`.)*
