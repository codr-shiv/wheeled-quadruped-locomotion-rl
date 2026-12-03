# `speedmaxnew`: End-to-End Fine-Tuning Plan (`wheel34 m400`, 33–35 rad/s Weighted Toward 35)

**Target branch:** `m400_finetuning` (based on `final_submission` `5015503`, `wheel34 model_400` @ `6.5 m/s` cap)  
**Goal:** Improve deployable flat & loaded (`10 kg`) speed while keeping `wheel34 m400` / `X2 m399` stability (`Terrain.py <= 5/288` falls, `0` audit falls/self-contacts, `0` slope falls, `<= 26.5 N·m` 5 s motor RMS), on the **33–35 rad/s wheel band weighted toward 35 rad/s**, followed by action-std convergence (`< 0.3`), latency/constants finalization, and endterm packaging.

---

## 1. Robot Physics, Operating Point & Starting Baseline (`REF`)

### 1.1 Fixed Physical Constants (Never Changed by Fine-Tuning)
- **Leg actuators (`xterra2026` `o40` curve, flipped braking):**
  - Hip / thigh: $\tau(\omega) = \min(38.71,\; 53.34 - 0.9759|\omega| - 0.04997\omega^2)$, zero torque at $24.3\text{ rad/s}$.
  - Calf / knee (`2:1` reduction): $\tau_k(\omega) = 2\,\tau(2\omega)$, plateau $77.42\text{ N}\cdot\text{m}$, zero torque at $12.15\text{ rad/s}$.
- **PD gains, armature, stance height (`0.44049 m`), action scales (`0.125 / 0.25 / 0.25 / 5.0`), and collision model:** unchanged.
- **Wheel actuators (`33–35 rad/s` weighted toward `35`):**
  - Stall torque `14.0 N·m`, radius `0.086 m`, frictionloss `0.2 N·m`, velocity-loop `kd = 0.5`.
  - Pure rolling ceiling: `2.84 m/s` at `33 rad/s`, `2.924 m/s` at `34 rad/s`, **`3.01 m/s` at `35 rad/s`**.
  - Mixed plant (`p_vnl = 0.5`): half the robots solve $W$ via viscous damping $b(W) = (14(1 - W/45) - 0.2)/W$, half via motor no-load speed $v_{nl}(W) = W/(1 - (0.2 + b_{\text{ADR}}\cdot W)/14)$.

### 1.2 Starting `REF` = `wheel34 model_400` (`logs/speed6/14_wheel34/selected/model_400.pt`)
Measured performance (already recorded in `logs/speed6/eval_wheel34/wheel34_final` and `wheel34_m400`):

| wheel speed `W` | `0 kg` cmd `5.5 / 6.0 / 6.5 / 7.0` | `10 kg` cmd `5.5 / 6.0 / 6.5 / 7.0` | Terrain.py | audit | torque 5 s RMS |
|---|---|---|---|---|---|
| **`34 rad/s` (damping)** | `5.56 / 5.80 / 5.84 / 5.32` | `5.15 / 4.56 / 4.17 / 3.90` | `0/72`, **`1/288`** | `279/307` (`0` bad) | **`25.73 N·m`** |
| **`35 rad/s` (damping)** | `— / 5.83 / 5.97 / —` | `— / 5.01 / 4.40 / —` | — | — | — |
| **`33 rad/s` (damping)** | `— / 5.56 / 5.54 / —` | `— / 4.27 / — / —` | — | — | — |
| Slopes (`15–33°`, `W=34`) | `0/120` falls, `0` self-contacts, `470/500` checks | — | — | — | — |

Also known from the `B1` (`thigh_legs + knee_wall`) and `B2` (`+ sweep_match`) screens on `[32.5, 35.5]` (measured from `speed_34_damping.json`, `speed_35_damping.json`, `audit/audit.json`, `torque_rms.json`):
- **`wheel34 m400` (`279/307` audit, `25.73 N·m` max 5 s thigh RMS):** at `34 rad/s`, `0 kg @ 6.5` runs `P_th = 82 W`, `P_cf = 291 W`, rear calf saturation `0.33–0.34`, rear knee `spd95 = 1.18/1.11`; at `10 kg @ 6.5` (`4.17 m/s`) leg power collapses (`P_th = 61 W`, `P_cf = 109 W`, `0%` saturation, `cfA = 0.11 rad`).
- **`B1 m300` (`0/72` falls, `274/307` audit, `26.14 N·m` max 5 s thigh RMS):** @ `35 rad/s` `0 kg 5.64/5.79`, **`10 kg 5.28/4.76`** (`@ 34 rad/s`: `10 kg 4.98/4.56`). Rear knee `spd95` dropped to **`0.95/0.95`** (`cf_sat = 0.26`), `P_th` rose to `97 W` (`0 kg`) and `87 W` (`10 kg`). Only missed the `276` audit bar by 2 checks (`lat_±0.5mps|tracks vy` `0.223/0.224` vs `0.20`, `fwd_5mps|reaches cmd`, lateral smoothness).
- **`B1 m400` (`0/72`, `275/307`, `25.65 N·m`) & `B1 m499` (`0/72`, `281/307`, `25.65 N·m`):** both only failed `top_speed_0kg >= 5 m/s` (`4.94 / 4.77`) because the audit ramped toward `8 m/s` on a `cap=7.5` policy; at `m499` `0 kg` leg power also over-damped (`P_cf: 291 -> 222 W`, `0 kg 5.23 m/s` @ `34`, `5.74` @ `35`).
- **`B2` (`+ sweep_match 1.0`):** strictly worse than `B1` (`4/72` and `7/72` falls at `m300/m400`; `0 kg 5.41 m/s` at `m499`). Therefore **`sweep_match` stays `0.0` (dropped from search)**.

---

## 2. Post-Mortem of `speedmax` v1 (Why 10/10 Members Failed)

From `speedmaxfinetune` (`logs/speedmax/hub/reports/round_01.md`, `round_02.md`, `PBT_LOG.md`, `speedmax.py`, `pbt_sm.py`):

1. **Infeasible & zero-tolerance vetoes (`P(pass) ≈ 0`):**
   - `torque_max` was `26.5 N·m` while `REF (X2)` itself hit `27.37 N·m` (`8/10` members vetoed on torque, including `r01/m0` with `{}` scales).
   - `audit` vetoed on *any single* lost binary check out of 287 (`r01/m1` `283/307`, `r02/m3` `286/307` > `REF 276/307`, both vetoed).
   - `ww_share` compared `1e-5` tail bins (`4.18e-6` vs `1.1e-5`), vetoing `r01/m0`, `r01/m2` (`ww_events 3 < 14`), and `r02/m1` (`ww_events 10 < 14`).
   - `falls_scen` / `falls_corner` / `sub72` vetoed on `<= REF + 1` per slice on *both* `screen` and `fresh` (`r02/m1` had `3/288` screen and `6/288` fresh falls, yet was vetoed because `4` fresh falls fell in `sub72`).
2. **Dead-end surrogate (`fit_model` = 0 points):** `fit_model()` discarded every vetoed member, so Round 1 gave 0 regression points, `trust` never updated, and Round 2 ran blind random `±0.25` coin flips before stopping.
3. **Speed dropped in `9/10` runs (`6.055 -> 5.21..5.99 m/s`):**
   - `r01/m0` (`{}` scales) dropped `-0.46 m/s` due to terrain-curriculum reset + tight `anchor_beta = 0.3`.
   - `G1..G5` scaling lacked `thigh_legs` and `knee_wall`, so scaling `G5` only pushed harder with the walled rear knees (`11/288` falls, `2` audit self-contacts).
   - Averaging `cmd 7.0` with `10 kg` optimized inside the stroke-collapse zone.
4. **Missing infrastructure on `m400_finetuning`:** `fine_tune/` was never ported here, and `speedmax` v1 had no `XT_WHEEL_W` / `speed6.wheel_limit` wiring.

---

## 3. Pre-Flight Code & Hazard Fixes (Before Launching Any Run)

Fix these concrete hazards on `m400_finetuning` first (all covered by unit tests):

1. **Weighted `[33.0, 35.0]` wheel sampling (`speed6_terms.py`):**
   - Add optional `w_bias: float = 1.0` to `wheel_limit_reset.__call__` and `roll_gates(..., bias=1.0)` (default `1.0` = exact uniform backward compatibility for all existing configs/tests).
   - Sample $u \sim U(0, 1)$, transform $u' = 1 - (1 - u)^{\text{bias}}$, and set $W = w_{\text{lo}} + u' (w_{\text{hi}} - w_{\text{lo}})$.
   - For **`w_lo = 33.0, w_hi = 35.0, w_bias = 2.0`**:
     - PDF is linear $f(W) = \frac{W - 33}{2}$ on $[33, 35]$: **mean $W_c = 34.33\text{ rad/s}$** (rolling gate `2.953 m/s`, `v_lo = 2.575 m/s`), **$P(W \ge 34.0) = 75\%$**, **$P(W \ge 34.5) = 43.75\%$**, while preserving `25%` exposure in `[33.0, 34.0)` so the gait stays safe down to `33 rad/s`.
   - Pass `w_bias` from `speed6.wheel_limit.bias` in `e2e_env_cfg.py` (`_add_speed`).
2. **Fix `play=True` skipping `wheel_limit` in `e2e_env_cfg.py`:**
   - Move `cfg.events["wheel_limit"]` registration above `if play: return` (or ensure `play=True` registers `wheel_limit_reset` when `wl.get("enabled")` is true) so `scripts/mjlab/play.py` matches training wheel physics.
3. **Update `ww_probe.py` rolling-limit band:**
   - Allow `XT_WHEEL_W` (or `--roll-limit`) in `train/eval/ww_probe.py` so `BANDS` splits around `W * 0.086` (`2.953 / 3.01 m/s`) instead of hardcoded `3.44 m/s`.
4. **Scrub `XT_WHEEL_W` / `XT_WHEEL_MODE` in `fine_tune/pbt/common.py`:**
   - Add `XT_WHEEL_W` and `XT_WHEEL_MODE` to `EXTRA_SCRUB` so training workers never inherit evaluation overrides from a caller's shell.

---

## 4. Base Training Config & 6-Dimensional Search Space (`G1..G6`)

### 4.1 Base Segment Config: `configs/branches/speed6_wheel35_base.yaml`
Clone `configs/branches/speed6_wheel34_hold.yaml` with:
- `speed6.wheel_limit`: `{enabled: true, start: 35.0, lo: 33.0, hi: 35.0, bias: 2.0, anneal_iters: 0, steps_per_iter: 24, p_vnl: 0.5}`
- `speed6.gap`: `{share: 0.0}` (Plan A's `0.25` hurt `gap_probe` and lateral/audit tracking) and `speed6.progress_norm: 7.0`.
- `speed6.thigh_legs`: `{weight: 1.5, cap: 0.45, weights: [1.0, 1.0, 2.0, 2.0]}` (rear thighs `spd95` are `0.32–0.36 < 0.45`, so `0.45` keeps `0.09–0.13` headroom for rear thighs without over-rewarding front thighs already at `0.46–0.52`; `thigh_drive` weight `0.0`).
- `speed6.knee_wall`: `{weight: 1.0, thr: 0.9}`.
- `speed6.sweep_match`: `{weight: 0.0, sigma: 0.5}` (disabled — `B2` underperformed `B1`).
- `cap`: **`6.5`** (matches the deployed `final.pt` clamp; prevents `7.5` instability and `8 m/s` ramp collapse).

### 4.2 Reward Partition & Purely Multiplicative `G1..G6` Encoding (`e2e_env_cfg.py` + `worker.py`)
`apply_reward_scales` scales `G1..G4` directly on `cfg.rewards`, and `segment_config()` writes `G5..G6` directly into `P["speed6"]` (purely positive multiplicative factors `×0.8 / ×1.25` everywhere — no `0.0`, no `log(0)` or additive special-cases):
- `G1`: `lin_vel_z_l2`, `ang_vel_xy_l2`, `flat_orientation_l2`, `upward`, `nose_down_rate`, `ride_attitude_rate`, `cg_circle`, `cg_rate` (`0.60 – 1.60`, init `1.0`).
- `G2`: `joint_pos_penalty`, `joint_deviation_hip`, `joint_mirror`, `stand_still` (`0.60 – 1.60`, init `1.0`).
- `G3`: `feet_air_time_step`, `feet_air_time_variance`, `diagonal_pair_gait`, `stroke_headroom`, `stumble_reflex` (`0.60 – 1.80`, init `1.0`).
- `G4`: `joint_torques_l2`, `joint_acc_l2`, `joint_acc_wheel_l2`, `joint_power`, `action_rate_l2`, `smoothness_legs`, `contact_forces` (`0.50 – 1.60`, init `1.0`).
- `G5` (`speed6.thigh_legs.weight`): `[0.50, 2.50]`, baseline `1.5`.
- `G6` (`speed6.knee_wall.weight`): `[0.25, 2.00]`, baseline `1.0`.
- **`REWARD_ANCHOR` (unscaled):** `track_lin_vel_x_exp`, `track_lin_vel_x_progress`, `track_lin_vel_y_exp`, `track_ang_vel_z_exp`, `track_lin_vel_x_wide`, `stand_hold`.
- **`SPEEDMAXNEW_FIXED` (never scaled):** `base_height`, `cg_outside`, `joint_pos_limits`, `soft_torque_limit`, `undesired_contacts`, `self_clearance`, `fall_penalty`, `sustained_torque` (with optional `thigh_drive`, `knee_wall`, `sweep_match` allowed in `check_partition()`).
- **Surrogate feature vector (`features()`):** `[1.0, log(s_G1), ..., log(s_G6), parent_F]` (8 weights total).

### 4.3 KL Anchor & Initial Round-1 Portfolio
- **Anchor:** `wheel34 model_400` at every command (`XT_ANCHOR_CMD_MAX=""`), **`anchor_beta: 0.15`** (half of v1's `0.30` so speed isn't frozen while preserving `m400`'s `1/288` robustness).
- **Round 1 (5 members, `500` iterations, `save_interval: 100`, `cap = 6.5`):**
  - `m0`: `B1` baseline (`G5=1.5, G6=1.0`, `G1..G4=1.0`)
  - `m1`: `B1` strong thigh (`G5=2.0, G6=1.25`)
  - `m2`: `B1` lighter knee wall + stronger thigh (`G5=1.8, G6=0.60`)
  - `m3`: `B1` lighter effort/smoothness (`G4=0.75, G5=1.5, G6=1.0`) — counters `B1 m499`'s `222 W` calf power drop
  - `m4`: `B1` tighter posture/CG (`G1=1.25, G5=1.5, G6=1.0`)

---

## 5. Evaluation, Scoring, Vetoes & Surrogate Logic (`speedmaxnew.py`, `pbt_sm_new.py`, `eval_speedmaxnew.py`)

### 5.1 Two-Stage Checkpoint Selection per Segment (`m300` & `m499`) — Overlapped (`~2h 40m / round`)
Because `wheel34` (`m400`) and `B1` (`m300` fastest `10 kg`, `m499` highest audit) peaked before `m499`:
1. **Stage A — Fast 6-min filter on `model_300.pt` (runs while `301..499` trains on GPU!) vs `model_499.pt`:**
   - As soon as `model_300.pt` saves mid-segment, export it (`--vx-max 6.5`) and run **only** `speed_probe` (`3.0, 5.5, 6.0, 6.5`) + `terrain_broad` (`24` seeds = `72` runs, `XT_WHEEL_W=35`) (`~6 min`, zero duplicate `deploy_audit`/`torque_rms`).
   - When `model_499.pt` finishes, run the same 6-min filter on `model_499.pt` and pick the better checkpoint (`fewest terrain72 falls`, then `F_speed`).
2. **Stage B — Full evaluation on the single winning checkpoint (overlapped on CPU while the next member trains on GPU):**
   - Run **`288` screen runs** (`seeds 200..295`) + **`288` fresh runs** (`seed0 = 800 + 100*(r-1)`) + `deploy_audit` + `--slopes` (`XT_WHEEL_W=35`) + `torque_rms_probe` + `34/33` rad/s `speed_probe` spot check + GPU probes.
   - **Resource cap:** `12–14` total CPU workers (`Terrain.py` `--workers 12` or `8` + `4` probes); check for `0`-byte JSON files before parsing. With CPU eval overlapped behind `5 × ~25 min` GPU trainings + `~25–35 min` trailing eval for `m4`, total wall-clock is **`~2h 35m – 2h 50m` per round** (matching `speedmax` v1's `~2h 40m` after overlapping `fresh` screens).

### 5.2 Speed Objective $F_{\text{speed}}$ (Units of `0.05 m/s`)
Evaluated on `XT_WHEEL_W=35` (`damping`, unclamped export):
$$F_{\text{speed}} = \frac{1}{0.05}\Big(0.35\,(v_{10,6.0} - v^{\text{ref}}_{10,6.0}) + 0.35\,(v_{10,6.5} - v^{\text{ref}}_{10,6.5}) + 0.15\,(v_{0,6.0} - v^{\text{ref}}_{0,6.0}) + 0.15\,(v_{0,6.5} - v^{\text{ref}}_{0,6.5})\Big)$$
- `cmd 7.0` is excluded (above the `6.5` deployment clamp).
- `10 kg` carries `70%` weight because payload speed loss (`5.01 / 4.40` vs `5.83 / 5.97` at `W=35`) is the primary bottleneck.

### 5.3 Calibrated Vetoes (Zero Tail-Noise Traps)
- **Hard gates (must pass):**
  1. `health == "ok"` and no eval errors (`V0`, `V6`).
  2. `audit_falls == 0`, `audit_self_contact == 0`, `audit_errors == []`, `gap_min >= 0.015 m`, `audit_pass >= REF_pass - 3` (`>= 276/307`).
  3. Critical audit checks strictly retained: zero-cmd standing drift (`<= 0.05 m/s`), all 4 push scenarios (`no fall`), `onset_step_2mps|no nosedive (accel)`, `turn_3mps_0.8|tracks wz` (`<= REF + 0.03`), and standstill yaw `tracks wz` (`mu 0.4 / 1.0 / 1.6`).
  4. `slope_falls == 0` and `slope_selfc == 0`.
  5. `torque_5s_rms <= 26.5 N·m` (verified feasible: `REF m400` is `25.73 N·m`, `B1 m300` is lower).
  6. `ww_fall_after <= REF_ww_fall_after` and total `selfcol <= ceil(1.25 * REF_selfcol)` (no `1e-5` `ww_share` micro-bins).
- **Terrain.py robustness bounds (`screen` + `fresh`, at `W=35`):**
  - `screen_falls <= 5/288` (`X2 @ 40` stability bar).
  - `fresh_falls <= REF_fresh_falls + 2` (or `<= 6/288`).
  - `falls_scen <= REF + 2` on `screen` (no `sub72` or single-corner `extra = 1` traps).
  - `trips/min <= 1.15 * REF` and `unrecovered <= REF + 8`.
- **33 rad/s floor guard (no brittle `35`-only overfit):**
  - At `W = 33 rad/s`, `speed_probe` (`0 kg` & `10 kg` at `6.0/6.5`) must not fall and must stay `>= REF_33 - 0.15 m/s`.

### 5.4 Non-Blocking Surrogate Decision Logic (`pbt_sm_new.py`)
- Continuous veto-violation penalty $P_{\text{pen}}(m, \text{REF}) \ge 0$ (in the same `0.05 m/s` units as $F_{\text{speed}}$):
  $$P_{\text{pen}} = 2.0\,\max(0,\; \text{falls}_{\text{screen}} - 5) + 2.0\,\max(0,\; \text{falls}_{\text{fresh}} - (\text{falls}^{\text{ref}}_{\text{fresh}} + 2)) + 2.0\,\max(0,\; \tau_{5\text{s}} - 26.5) + 1.0\,\max(0,\; 276 - \text{audit}_{\text{pass}}) + 5.0\,(\text{audit}_{\text{falls}} + \text{audit}_{\text{selfc}} + \text{slope}_{\text{falls}} + \text{slope}_{\text{selfc}})$$
  - Surrogate target: $F_{\text{surr}} = F_{\text{speed}} - P_{\text{pen}}$ (when all bounds pass, $P_{\text{pen}} = 0 \implies F_{\text{surr}} = F_{\text{speed}}$).
  - Example (`B1_m300`): `0/72` falls, `26.14 <= 26.5 N·m`, `0` audit/slope falls, `274/307` audit (`2` below `276`) $\implies P_{\text{pen}} = 2.0$; `W=35` speed gain $+0.163\text{ m/s}$ ($F_{\text{speed}} = +3.26$) $\implies F_{\text{surr}} = +1.26$, keeping a usable gradient.
- **Ranking:** all veto-free members sorted by `(-F_speed, screen_falls, -v_cruise55, mid)`.
- **Surrogate fit (`MODEL_MIN_POINTS = 6`):** fit ridge regression on *all* finite completed segments using $F_{\text{surr}}$ (not just zero-veto points), so Round 1 always informs Round 2.
- **Exploit / Backjump / Restart:**
  - If `>= 1` veto-free member improves over `REF` (or `top`), propagate top members with trust-guided nudges (`TRUST0 = 0.6`).
  - If all members are vetoed in a round: pick the lowest-$P_{\text{pen}}$ member as temporary parent if `P_pen <= 4.0` and all hard safety checks (`audit_falls == 0`, `slope_falls == 0`, `audit_self_contact == 0`) pass; only `restart_from_ref` on hard failure or `P_pen > 4.0`.
  - Early stop: `rounds_max = 6`, stop after `2` consecutive rounds with zero non-vetoed gain (`>= +0.05 m/s`) or `2` consecutive `restart_from_ref` rounds.

---

## 5B. Architecture Audit & Runtime Budget Notes

- **Why `m400_finetuning` (`wheel34 m400` @ `6.5` cap) over `Lim_33-35` (`m4_300`):** `Lim_33-35` has an unguarded `adr_scale` 2× wheel-damping compounding risk in `wheel_max_speed_reset`, misses `deploy_audit`/`torque_rms_probe` in `wheel_eval_hook.py` (silently evaluating them at `40 rad/s`), lacks `HeadingHoldPolicy` (`k = 2.0`) and `6.5` clamp, and falls `8/288` vs `m400`'s `1/288`.
- **Remaining `m400` open items tracked to resolution by this plan:**
  1. Action `std = 1.595` in `model_400.pt` (needs `conv2` `< 0.3` before shipping).
  2. `S4V` skips `S5` loop latency (`20–40 ms`); consider latency exposure in `conv2` (step 6 below).
  3. Nominal constants/MJCF/`deploy.yaml` still carry `45/40 rad/s` until step 7.
- **Wall-clock budget (`~2h 40m – 2h 50m` per 5-member round):** `5 × ~25 min` GPU training (`~2h 05m`) runs overlapped with Stage A (`m300` vs `m499` `~6 min` filter) and Stage B (`288 + 288 + audit + slopes` at `12–14` CPU workers), leaving only `m4`'s trailing CPU eval (`~25–35 min`) after training finishes (matching `speedmaxfinetune`'s `~2h 40m` Round 2 cadence once `fresh` screens overlapped).

---

## 6. Exact Implementation & Porting Map (Files to Add / Edit)

| file | action | purpose |
|---|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py` | edit | Add `w_bias` to `wheel_limit_reset` & `roll_gates`; keep default `1.0` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` | edit | Pass `w_bias`, move `wheel_limit` out of `if play: return`, port `PBT_GROUPS` / `SPEEDMAXNEW_GROUPS` + optional terms in `check_partition()` |
| `train/eval/ww_probe.py` | edit | Support `XT_WHEEL_W` roll-limit band instead of hardcoded `3.44` |
| `configs/branches/speed6_wheel35_base.yaml` | create | `wheel34_hold` + `lo: 33.0, hi: 35.0, bias: 2.0` + `B1` (`thigh_legs 1.5, knee_wall 1.0`) |
| `fine_tune/pbt/{__init__,archive,common,coordinator,pbt_v2,resume,worker}.py` | port + edit | Port from `speedmaxfinetune`; add `XT_WHEEL_*` to `EXTRA_SCRUB`; write `G5..G6` in `segment_config()` |
| `fine_tune/pbt/{speedmaxnew,pbt_sm_new,eval_speedmaxnew}.py` | create | Calibrated `F_speed`, hard/soft vetoes, `F_surr` model, two-stage `m300`/`m499` `W=35` + `34/33` eval |
| `fine_tune/speedmaxnew.yaml`, `fine_tune/{run,launch}_speedmaxnew.sh` | create | Config (`cap: 6.5`, `anchor_beta: 0.15`, `REF = wheel34 m400`), systemd unit `xt-speedmaxnew` |
| `tests/test_speedmaxnew.py` | create | Unit tests: `w_bias` PDF/mean/gates, `check_partition` with `G1..G6`, `F_speed`, vetoes, `F_surr`, `m400` REF check |

---

## 7. Execution Sequence (Each Training / Final Replace Requires User Go)

1. **Build & test (`CPU` only):** apply Section 6 edits, verify `OMP_NUM_THREADS=1 python -m pytest -q tests/` passes 100%.
2. **Pre-search baseline (`B1_w35`, ~50 min total, on user go):**
   - Run one 500-it `B1` check directly in `speed6_wheel35_base.yaml` (`cap: 6.5, gap: 0.0, bias: 2.0, anchor_beta: 0.15`) and evaluate `m300`/`m499` at `W=35 / 34 / 33` (`eval_wheel34.py --cap 6.5`). If it immediately hits `0–1/72` falls, `>= 278/307` audit, and beats `m400` cleanly, confirm on 288/864 runs or use it as the Round-1 `m0` baseline for `speedmaxnew`.
3. **Initialize hub & baseline `REF`:**
   - `python fine_tune/pbt/coordinator.py --config fine_tune/speedmaxnew.yaml init`
   - `python fine_tune/pbt/coordinator.py --config fine_tune/speedmaxnew.yaml ref` (evaluates `wheel34 m400` at `W=35 / 34 / 33` + `288` screen + `slopes` + GPU probes).
4. **Launch `speedmaxnew` rounds (on user go):**
   - `bash fine_tune/launch_speedmaxnew.sh` (`~25 min` GPU train + overlapped CPU eval per member; **`~2h 40m – 2h 50m`** per 5-member round).
   - Monitor for regressions, stalls, or `0`-byte JSONs after every round.
5. **Winner 864-seed & multi-plant confirmation (`W = 35, 34, 33`, `damping` & `vnl`):**
   - Run `coordinator.py --config fine_tune/speedmaxnew.yaml final` (`seeds [600, 700, 1700] × 96 × 3` = `864` never-used runs) comparing winner vs `wheel34 m400`.
6. **Action-std convergence (`conv2`, `std -> < 0.3`, on user go):**
   - Wire winner (if better than `m400`) as step 15 in `train/run_all.py`, run `launch_conv2.sh` (`1000` it, `std` annealed to `0.25` over `700` it, `XT_ANCHOR_SCALE=current`, `XT_ACT_PERTURB=1.0`, in `speed6_wheel35_base.yaml` + optional `20–40 ms` latency if approved).
   - Re-verify `864` fresh seeds + `deploy_audit` + `--slopes` at `W = 35 / 34 / 33` after std reduction.
7. **Constants, export & packaging (on user word):**
   - Export with `--vx-max 6.5 --lat-acc 2.943 --heading-hold 2.0 --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0`.
   - Update `dhav1w_constants.py`, MJCF, `deploy.yaml`, `tests/test_constants_consistency.py`, `README.md`, `CLAUDE.md`, `submission/MODEL_CARD.md`, `logs/eval/EVALUATION.md`, rebuild TensorBoard (`tb_sync_final.py`), compile `report/team8914_technical_report.pdf` & `presentation/team8914_novelty_presentation.pdf`, and commit on `final_submission` (never push without user approval).
