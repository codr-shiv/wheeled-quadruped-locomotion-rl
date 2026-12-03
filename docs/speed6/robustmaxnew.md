# `robustmaxnew`: Aligned Robustness-First CDCL + PBT Plan (`33–35 rad/s` & `o40` Hardware)

**Target branch:** `m400_finetuning` (based on `final_submission` `5015503`, `wheel34 model_400` @ `6.5 m/s` cap)  
**Replaces:** `speedmaxfinetune:docs/speed6/ROBUSTMAX_METHOD.md` (`2026-12-02` draft on `X2 m399` / `40 rad/s` / `speed6_stage5.yaml`)  
**Goal:** Maximize deployed robustness across rough/payload terrain, slopes, pushes, self-clearance, and motor thermal limits on the **`33–35 rad/s` wheel band (weighted toward `35 rad/s`)**, breaking robustness ties by flat & `10 kg` speed (`cmd 6.0 / 6.5`), followed by action-std convergence (`< 0.3`) and final shipping packaging.

---

## 1. Audit of Original `ROBUSTMAX_METHOD.md` (Why v1 Needed Realignment)

`ROBUSTMAX_METHOD.md` (`2026-12-02`) targeted `xterra_speed6` (`speed6_rebuild`) before the `33–35 rad/s` wheel change, the `6.5 m/s` cap change, the `wheel34` branches (`A`, `A75`, `B1`, `B2`), and the `speedmax` v1 post-mortem. Nine concrete gaps would break or misdirect it on current hardware:

| # | Original `ROBUSTMAX_METHOD.md` | Current Hardware / Empirical Finding | Aligned Fix in `robustmaxnew` |
|---|---|---|---|
| 1 | `40 rad/s` wheels (`speed6_stage5.yaml`, `WHEEL_ROLL_LIMIT = 3.44 m/s`) | Organisers `2026-12-03`: max wheel speed is **`33–35 rad/s`** (`p_vnl = 0.5` damping / `v_nl` dual plant, roll gate `2.84–3.01 m/s`) | Train on `[33.0, 35.0]` with `w_bias = 2.0` (`mean 34.33`), `play=True` `wheel_limit` fix, `XT_WHEEL_W=35/34/33` eval, dynamic `WL` in `ww_probe.py` |
| 2 | Speed veto gate: `flat 0 kg cmd 7.0 >= 6.5 m/s` | Deployed clamp is **`6.5 m/s`** (`deploy.yaml`); `cmd 7.0` sits `>= 1.0 m/s` above reachable `34 rad/s` speed and triggers **ACS collapse** (`m400`: `5.84 -> 5.32 m/s`) | Drop `cmd 7.0`; gate at `cmd 6.5` (`W=35`: `0 kg` & `10 kg >= REF_35 - 0.10`) + **`33 rad/s` floor guard** (`>= REF_33 - 0.15`, `0` falls) |
| 3 | Starting `REF = X2 m399` (`5/288`, `27.37 N·m` RMS) | `X2 @ 34` collapses at `10 kg` (`4.35 / 3.96 / 3.68 m/s`) & fails `26.5 N·m`; **`wheel34 m400`** is already `1/288` (`0/72`), `279/307` audit, `0/120` slopes, `25.73 N·m` | Start from **`wheel34 model_400`** (or verified `B1` candidate if selected), `cap = 6.5` |
| 4 | No 5 s motor RMS veto gate (`torque_rms_probe.py`) | Thermal limit **`<= 26.5 N·m`** vetoed `8/10` members in `speedmax` v1 (`r01/m0` hit `27.86 N·m`, `X2` `27.37 N·m`) | Add hard veto **`torque_5s_rms <= 26.5 N·m`** (`0` & `10 kg` at `cmd 5.5 / 6.5`) + thermal headroom term |
| 5 | Quantized fall score with `±2–3` fall noise tie-break | `wheel34 m400` already sits at `1/288` (`0/72` falls), so `[0..3]/288` fall differences are nearly all noise | Combine falls/trips with **continuous sub-fall margins** (`min_self_clear_m`, `torque_5s_rms` headroom, `unrecovered` trips, `fast_trip_falls`, `ww`, `audit_pass`) |
| 6 | Scalar `thigh_drive` fixed; no `knee_wall` | On `o40` (`2:1` knee zero-torque `12.15 rad/s`), `m400` rear knees hit `1.18/1.11` (`33–34%` saturated); `B1` (`thigh_legs + knee_wall`) dropped rear knee to `0.95/0.95` and boosted `10 kg` & audit (`281/307`) | Expose **`G5 = thigh_legs.weight`** and **`G6 = knee_wall.weight`** (`sweep_match = 0.0`) instead of frozen scalar `thigh_drive` |
| 7 | `anchor_beta = 0.3` | `0.3` over-froze policy adaptation in `speedmax` v1 (`r01/m0` lost `-0.46 m/s`) | Relax to **`anchor_beta = 0.15`** (`XT_ANCHOR_CMD_MAX=""`) |
| 8 | Strict `fwd_6mps` / `fwd_6.5mps` audit checks for `0 & 10 kg` | On `34 rad/s` wheels, `10 kg` flat max is `4.17–4.77 m/s`; strict `6.5 m/s` tracking check would fail every `10 kg` run | Run `fwd_6mps` & `fwd_6.5mps` (`0 kg`) with calibrated thresholds; log `10 kg` clearances/torques without `6.5 m/s` velocity-tracking veto |
| 9 | `m500`-only eval & non-vetoed-only `fit_model()` | `wheel34` (`m400`) & `B1` (`m300` speed / `m499` audit) peaked mid-segment; excluding vetoed runs left `fit_model()` with `0` points | Add fast 6-min Stage A filter (`m300` vs `m499`) + overlapped `288+288` Stage B (`~2h 40m/round`); fit ridge regression on **all** segments via continuous $P_{\text{pen}}$ |

---

## 2. Fixed Physics Constants, Hardware Conditions & Baseline (`REF`)

### 2.1 Fixed Hardware & Physics (Never Modified by Search)
- **Leg actuators (`xterra2026` `o40` curve, flipped braking, [dhav1w_constants.py](file:///home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py)):**
  - Hip / thigh (`XT_PLATEAU = 38.71`, `XT_ZERO_SPEED = 24.3`): $\tau(\omega) = \min(38.71,\; 53.34 - 0.9759|\omega| - 0.04997\omega^2)$.
  - Calf / knee (`KNEE_REDUCTION = 2.0`): $\tau_k(\omega) = 2\,\tau(2\omega)$, plateau `77.42 N·m`, zero torque at `12.15 rad/s`.
- **Wheel actuators (`33–35 rad/s` weighted toward `35`):**
  - Stall torque `14.0 N·m`, radius `0.086 m`, frictionloss `0.2 N·m`, velocity `kd = 0.5`.
  - Pure rolling ceiling: `2.84 m/s` @ `33 rad/s`, `2.924 m/s` @ `34 rad/s`, **`3.01 m/s` @ `35 rad/s`**.
  - Mixed plant (`p_vnl = 0.5`): per reset, `50%` damping $b(W) = (14(1 - W/45) - 0.2)/W$, `50%` motor no-load speed $v_{nl}(W) = W/(1 - (0.2 + b_{\text{ADR}}\cdot W)/14)$.
- **Deployment wrappers ([deploy.yaml](file:///home/team8914/interiit/xterra_final_submission/deploy.yaml)):**
  - Command clamp `lin_vel_x: [-1.5, 6.5]`, `lin_vel_y: [-1.0, 1.0]`, `ang_vel_z: [-1.5, 1.5]`, `lat_acc_max: 2.943`, `heading_hold` (`gain: 2.0`), `wheel_lock` (`cmd_eps: 0.05`, `wheel_speed_eps_rad_s: 8.0`).
- **Network:** Actor `360 -> 16`, critic `418` inputs (`payload_critic: true`).

### 2.2 Baseline `REF` = `wheel34 model_400` (`logs/speed6/14_wheel34/selected/model_400.pt`)
Measured baseline on `damping` plant (from `logs/speed6/eval_wheel34/wheel34_final`):
- **Terrain.py (`W=34`):** `0/72` falls (`m400`), **`1/288` falls** (FL/FR/RL/RR = `0/1/0/0`).
- **Slopes (`15–33°`, `W=34`):** `0/120` falls, `0` self-contacts, `470/500` checks.
- **Audit (`W=34`):** `279/307` pass (`0` falls, `0` self-contacts, push recovery `4/4` pass).
- **Motor 5 s RMS (`W=34`, `cmd 5.5`):** **`25.73 N·m`** worst thigh 5 s RMS (`10 kg`; `23.57 N·m` @ `0 kg`), `14.30 N·m` calf (`10 kg`).
- **Flat speeds (`0 kg / 10 kg`, `cmd 6.0 / 6.5`):**
  - `W = 34`: `0 kg 5.80 / 5.84`, `10 kg 4.56 / 4.17 m/s` (`cmd 7.0`: `5.32 / 3.90`).
  - `W = 35`: `0 kg 5.83 / 5.97`, `10 kg 5.01 / 4.40 m/s`.
  - `W = 33`: `0 kg 5.56 / 5.54`, `10 kg 4.27` (`cmd 6.0`).
- **Actuator / gait signature:** rear knee `spd95 = 1.18 / 1.11` (`33–34%` torque-saturated), rear thigh `spd95 = 0.32 / 0.31`, action `std = 1.595`.

---

## 3. Pre-Flight Code & Environment Alignment

Apply these fixes on `m400_finetuning` before launching any training (CPU-verified by `pytest`):

1. **Weighted `[33.0, 35.0]` wheel sampling (`speed6_terms.py`, `e2e_env_cfg.py`):**
   - Add `w_bias: float = 1.0` to `wheel_limit_reset.__call__` and `roll_gates(..., bias=1.0)`.
   - Sample $u \sim U(0, 1)$, $u' = 1 - (1 - u)^{\text{bias}}$, $W = w_{\text{lo}} + u'(w_{\text{hi}} - w_{\text{lo}})$.
   - For **`w_lo = 33.0, w_hi = 35.0, w_bias = 2.0`**: linear PDF $f(W) = (W - 33)/2$ on $[33, 35]$; mean **$W_c = 34.33\text{ rad/s}$** (rolling gate `2.953 m/s`, `v_lo = 2.575 m/s`), `75%` in $[34, 35]$ and `25%` in $[33, 34)$.
2. **Fix `play=True` skipping `wheel_limit` in [e2e_env_cfg.py](file:///home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py#L329-L350):**
   - Register `cfg.events["wheel_limit"]` *before* `if play: return` when `wl.get("enabled")` is true so `scripts/mjlab/play.py` matches training wheel physics.
3. **Update [ww_probe.py](file:///home/team8914/interiit/xterra_final_submission/train/eval/ww_probe.py#L66-L67) rolling band:**
   - Read `XT_WHEEL_W` (or `--roll-limit`) so `BANDS` splits around `W * 0.086` (`3.01 / 2.953 m/s`) instead of hardcoded `3.44 m/s`.
4. **Scrub `XT_WHEEL_W` / `XT_WHEEL_MODE` in `fine_tune/pbt/common.py`:**
   - Add both to `EXTRA_SCRUB` (alongside `XT_ANCHOR_CMD_MAX`) so workers never inherit caller eval overrides.

---

## 4. Base Config, Reward Partition (`G1..G6`) & Round-1 Portfolio

### 4.1 Base Config: `configs/branches/speed6_wheel35_base.yaml`
Clone `configs/branches/speed6_wheel34_hold.yaml` with:
- `speed6.wheel_limit`: `{enabled: true, start: 35.0, lo: 33.0, hi: 35.0, bias: 2.0, anneal_iters: 0, steps_per_iter: 24, p_vnl: 0.5}`
- `speed6.gap`: `{share: 0.0}`, `speed6.progress_norm: 7.0`
- `speed6.thigh_legs`: `{weight: 1.5, cap: 0.45, weights: [1.0, 1.0, 2.0, 2.0]}` (`thigh_drive.weight: 0.0`)
- `speed6.knee_wall`: `{weight: 1.0, thr: 0.9}`
- `speed6.sweep_match`: `{weight: 0.0, sigma: 0.5}` (`sweep_match` stays disabled — `B2` fell `4/72` and `7/72`)
- `cap`: **`6.5`**
- `impact_relax` remains active on its wrapped terms (`track_lin_vel_x_wide`, `track_lin_vel_x_progress`, `track_lin_vel_x_exp`, `diagonal_pair_gait`, `stroke_headroom`, `thigh_drive`).

### 4.2 Reward Groups, Anchor & Fixed Safety Terms (`ROBUSTMAX_GROUPS`)
Purely positive multiplicative scaling (`×0.8 / ×1.25` normal, `×0.9 / ×1.1` when rule activity $\ge 1$), plus `apply_reward_scales` + `segment_config()` partitioning checked by `check_partition()`:
- **`G1` (attitude & CG stability, `[0.50, 2.00]`, init `1.0`):** `lin_vel_z_l2`, `ang_vel_xy_l2`, `flat_orientation_l2`, `upward`, `nose_down_rate`, `ride_attitude_rate`, `cg_circle`, `cg_rate`.
- **`G2` (joint pose & stance, `[0.50, 2.00]`, init `1.0`):** `joint_pos_penalty`, `joint_deviation_hip`, `joint_mirror`, `stand_still`.
- **`G3` (gait & obstacle reflex, `[0.50, 2.00]`, init `1.0`):** `feet_air_time_step`, `feet_air_time_variance`, `diagonal_pair_gait`, `stroke_headroom`, `stumble_reflex`.
- **`G4` (effort & smoothness, `[0.40, 2.00]`, init `1.0`):** `joint_torques_l2`, `joint_acc_l2`, `joint_acc_wheel_l2`, `joint_power`, `action_rate_l2`, `smoothness_legs`, `contact_forces`.
- **`G5` (`speed6.thigh_legs.weight`, `[0.50, 2.50]`, init `1.5`):** rear-weighted thigh drive (relieves `o40` rear knees without stalling).
- **`G6` (`speed6.knee_wall.weight`, `[0.25, 2.50]`, init `1.0`):** penalty past `90%` calf zero-torque speed.
- **`ANCHOR` (unscaled):** `track_lin_vel_x_exp`, `track_lin_vel_x_progress`, `track_lin_vel_y_exp`, `track_ang_vel_z_exp`, `track_lin_vel_x_wide`, `stand_hold`.
- **`FIXED` (safety invariants — never scaled):** `base_height`, `cg_outside`, `joint_pos_limits`, `soft_torque_limit`, `undesired_contacts`, **`self_clearance` + same-side floor**, **`fall_penalty`**, **`sustained_torque`** (note: `B1`'s `thigh_legs` moves from old `thigh_drive` into `G5`; `sustained_torque` stays `FIXED` to protect motor thermals).

### 4.3 KL Anchor, Force DR & Round-1 Portfolio
- **Anchor:** `anchor_beta: 0.15` to `REF` at all commands (`XT_ANCHOR_CMD_MAX=""`).
- **Force DR:** frozen at `REF`'s `carried_ranges.json` (`v2.freeze_forces: true`, checked via `[XT_PBT_FORCES] frozen`).
- **Round 1 (`5` members, `500` iters, `save_interval: 100`, `cap = 6.5`):** biased toward stability + rear-knee relief rather than pure effort reduction:
  - `m0`: `B1` baseline (`G1..G4 = 1.0, G5 = 1.5, G6 = 1.0`)
  - `m1`: Stronger posture/attitude & CG guard (`G1 = 1.4, G5 = 1.5, G6 = 1.0`)
  - `m2`: Stronger gait/obstacle reflex & headroom (`G3 = 1.4, G5 = 1.5, G6 = 1.0`)
  - `m3`: Stronger knee-wall protection + thigh drive (`G5 = 1.8, G6 = 1.4`)
  - `m4`: Lower joint-power/torque penalty (`G4 = 0.8, G5 = 1.5, G6 = 1.25`) — tests thermal vs `10 kg` speed headroom

---

## 5. Robustness-First Scoring, Aligned Vetoes & Lexicographic Ranking

This section preserves `ROBUSTMAX_METHOD.md`'s core principle—**never trade falls, clearances, slopes, or thermals for speed**—while fixing the `1/288` fall tie degeneracy and the impossible `cmd 7.0 >= 6.5 m/s` gate.

### 5.1 Two-Stage Overlapped Evaluation (`~2h 40m – 2h 50m / round`)
1. **Stage A — Fast 6-min filter on `model_300.pt` (runs while `301..499` trains!) vs `model_499.pt`:**
   - Export with `--vx-max 6.5` (`unclamped` probe copy too) and run `speed_probe` (`3.0, 5.5, 6.0, 6.5`, `XT_WHEEL_W=35`) + `terrain_broad` (`24` seeds = `72` runs, `XT_WHEEL_W=35`).
   - Select the safer checkpoint between `m300` and `m499`: fewer `terrain72` falls first; ties broken by higher `F_speed`.
2. **Stage B — Full robustness & multi-band eval on the single winning checkpoint (overlapped on `12–14` CPU workers during next member training):**
   - `288` screen runs (`seeds 200..295`, `W=35`) + `288` fresh runs (`seed0 = 800 + 100*(r-1)`, `W=35`; `REF` evaluated once on each round's fresh seeds).
   - `deploy_audit` (`W=35`, adding `fwd_6mps` & `fwd_6.5mps` @ `0 kg`; `10 kg` logged cleanly without infeasible `6.5` tracking veto) + `--slopes` (`W=35`, `15/20/25°`).
   - `torque_rms_probe.py` (`cmds 5.5 6.5`, `payloads 0 10`, `W=35`).
   - `speed_probe` spot-checks at `W=34` and `W=33` (`0` and `10 kg`, `cmd 6.0 / 6.5`) + `ww_probe.py` (with `W=35` dynamic bands).

### 5.2 Aligned Hard & Calibrated Vetoes (`vetoes()`)
A candidate is **vetoed** if any of the following fail:
1. **Runtime / health (`HARD`):** `eval_failed` (`0`-byte JSON or runner crash), `health != "ok"`, `audit_errors != []`.
2. **Audit safety & clearance (`HARD`):** `audit_falls > 0` or `audit_self_contact > 0` or `gap_min < 0.015 m`; lost critical audit rule (`no fall`, `no ground touch`, `250 N push`, `hips near 0`, `front wheels ahead of COM`, `front wheels not behind hips`, `stance` within margins); `audit_pass < REF_pass - 3` (`< 276/307`).
3. **Slopes & Standing (`HARD`):** `slope_falls > 0`, `slope_selfc > 0`, or zero-cmd drift `> 0.05 m/s` (incl. uphill/downhill slope hold regression beyond tolerance).
4. **Yaw tracking gate (`ROBUSTMAX §6.4`):** `turn_3mps_0.8|tracks wz` or standstill yaw (`mu 0.4/1.0/1.6`) error exceeds `REF + 0.03 rad/s`.
5. **Motor 5 s thermal ceiling (Hardware):** worst 5 s motor-side RMS `torque_5s_rms > 26.5 N·m` (over hip/thigh/calf across `cmd 5.5/6.5` × `0/10 kg`).
6. **Terrain robustness caps (`W=35`):**
   - `screen_falls > 5/288` (`X2 @ 40` ceiling; preferred `<= 2/288`).
   - `fresh_falls > REF_fresh + 2` (or `> 6/288`).
   - `falls_scen > REF + 2` on `screen`; `unrecovered > REF + 5`; `trips/min > 1.10 * REF`.
   - `ww_fall_after > REF_ww_fall_after` and total `selfcol > ceil(1.20 * REF_selfcol)`.
7. **Speed floors replacing `cmd 7.0 >= 6.5` (`W=35` & `W=33` band):**
   - **`W=35` floor (`cmd 6.0 / 6.5` mean):** `0 kg >= REF_35_0kg - 0.10 m/s` and `10 kg >= REF_35_10kg - 0.10 m/s`.
   - **`W=33` lower-band guard (`cmd 6.0 / 6.5`):** `0` falls and mean speed `>= REF_33 - 0.15 m/s` (prevents overfitting `35` at the expense of `33`).

### 5.3 Robustness Index $R$ (Continuous, Sub-Fall Aware)
Every term is paired vs `REF` on the same seeds (`> 0` means strictly safer/healthier than `REF`):
$$R(m, \text{REF}) = R_{\text{fall}}(m, \text{REF}) + R_{\text{margin}}(m, \text{REF})$$
- **Fall & trip protection ($R_{\text{fall}}$):**
  $$R_{\text{fall}} = 2.0\,(\text{falls}^{\text{ref}}_{\text{576}} - \text{falls}_{\text{576}}) + 1.0\,(\text{fast\_trip\_falls}^{\text{ref}} - \text{fast\_trip\_falls}) + 0.25\,(\text{unrecov}^{\text{ref}} - \text{unrecov}) + 1.0\,(\text{ww\_fall}^{\text{ref}} - \text{ww\_fall})$$
  where subscript `576` sums `288` screen + `288` fresh runs (weighting front-corner payload falls and high-speed `>= 4.5 m/s` trip falls directly, matching `ROBUSTMAX §6.2`).
- **Continuous hardware/clearance margins ($R_{\text{margin}}$):**
  $$R_{\text{margin}} = \frac{\text{gap}_{\min} - \text{gap}^{\text{ref}}_{\min}}{0.005\text{ m}} + \frac{\tau^{\text{ref}}_{5\text{s}} - \tau_{5\text{s}}}{0.5\text{ N}\cdot\text{m}} + 0.25\,(\text{audit}_{\text{pass}} - \text{audit}^{\text{ref}}_{\text{pass}}) + 2.0\,\frac{\text{selfcol}^{\text{ref}} - \text{selfcol}}{\max(10,\; 0.1\,\text{selfcol}^{\text{ref}})}$$
  This resolves ties cleanly even when multiple candidates share `0–1/288` falls.

### 5.4 Speed Tie-Breaker $F_{\text{speed}}$ (Units of `0.05 m/s`, `W=35`)
$$F_{\text{speed}} = \frac{1}{0.05}\Big(0.35\,(v_{10,6.0} - v^{\text{ref}}_{10,6.0}) + 0.35\,(v_{10,6.5} - v^{\text{ref}}_{10,6.5}) + 0.15\,(v_{0,6.0} - v^{\text{ref}}_{0,6.0}) + 0.15\,(v_{0,6.5} - v^{\text{ref}}_{0,6.5})\Big)$$

### 5.5 Lexicographic Ranking + Noise-Band Tie-Break
- Let $R_{\max} = \max_{k \in \text{veto-free}} R(k)$.
- Candidates within the **calibrated robustness equivalence band** $\Delta R = R_{\max} - R(k) \le \varepsilon_R$ (default $\varepsilon_R = 2.5$, roughly `±1` fall + small margin tolerance, verified via Step 10.3 historical replay before launch) are tied in robustness and ranked by **`(-F_speed, -R, mid)`**.
- Any candidate strictly below $R_{\max} - \varepsilon_R$ cannot overtake a safer candidate via speed (ranked below the equivalence tier by `(-R, -F_speed, mid)`).

### 5.6 Non-Blocking Surrogate ($P_{\text{pen}}$ + Dual Ridge Fit)
To prevent `speedmax` v1's zero-point regression trap while keeping `ROBUSTMAX §6.6`'s dual prediction (`robustness` first, `speed` second):
- Compute continuous veto excess $P_{\text{pen}} \ge 0$ (in `R` units):
  $$P_{\text{pen}} = 2.0\,\max(0,\; \text{falls}_{\text{screen}} - 5) + 2.0\,\max(0,\; \text{falls}_{\text{fresh}} - (\text{falls}^{\text{ref}}_{\text{fresh}} + 2)) + 2.0\,\max(0,\; \tau_{5\text{s}} - 26.5) + 1.0\,\max(0,\; 276 - \text{audit}_{\text{pass}}) + 5.0\,(\text{audit}_{\text{falls}} + \text{audit}_{\text{selfc}} + \text{slope}_{\text{falls}} + \text{slope}_{\text{selfc}}) + 2.0\,\max(0,\; \text{speed\_floor\_deficit} / 0.05)$$
- Fit two ridge models (`MODEL_MIN_POINTS = 6`, `lam = 1.0`, features `[1, log(s_G1..G6), parent_R]`) on **every** finite completed segment:
  1. `coef_R` predicting $R_{\text{surr}} = R - P_{\text{pen}}$
  2. `coef_S` predicting $S_{\text{surr}} = F_{\text{speed}} - 0.5\,P_{\text{pen}}$
- Direction choice (`pbt_rm_new.py`): choose per-group nudge direction maximizing predicted $R_{\text{surr}}$; when a group's $|\partial R_{\text{surr}} / \partial \log s_g| < \theta_{\text{flat}}$ (robustness-flat), break the direction tie using $\partial S_{\text{surr}} / \partial \log s_g$. Earned trust starts at `TRUST0 = 0.6` in `[0.5, 0.9]`.
- **CDCL Rules & Archive:** fresh archive anchored to `REF` (`wheel34 m400`); old `S4V` rule `R1` disabled unless observed on `wheel34`. `backjump` triggers when a child loses to its parent by $\ge 2.0$ in $R$ (or suffers a hard safety failure). Early stop after `2` consecutive rounds with zero non-vetoed gain (`>= +0.5` in $R$ or `>= +0.05 m/s` inside the robustness band) or `rounds_max = 6`.

---

## 6. Architecture & Porting Checklist (`m400_finetuning`)

| File | Action | Purpose |
|---|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py` | edit | Add `w_bias` to `wheel_limit_reset` & `roll_gates` (`1.0` default) |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` | edit | Pass `w_bias`, move `wheel_limit` above `if play: return`, add `ROBUSTMAX_GROUPS` + `check_partition()` |
| `train/eval/ww_probe.py` | edit | Support `XT_WHEEL_W` roll-limit band instead of hardcoded `3.44` |
| `scripts/deploy_audit.py` | edit | Add `fwd_6mps`, `fwd_6.5mps` (`0 kg` critical clearance/wheel-pos checks; `10 kg` diagnostic) |
| `configs/branches/speed6_wheel35_base.yaml` | create | `wheel34_hold` + `lo: 33.0, hi: 35.0, bias: 2.0` + `B1` (`thigh_legs 1.5, knee_wall 1.0`) |
| `fine_tune/pbt/{__init__,archive,common,coordinator,pbt_v2,resume,worker}.py` | port + edit | Port from `speedmaxfinetune`; add `XT_WHEEL_*` to `EXTRA_SCRUB`; write `G5..G6` in `segment_config()` |
| `fine_tune/pbt/{robustmaxnew,pbt_rm_new,eval_robustmaxnew}.py` | create | Continuous `R`, `F_speed`, lexicographic noise-band ranking, calibrated vetoes, `P_pen` dual ridge, two-stage `m300`/`m499` eval |
| `fine_tune/robustmaxnew.yaml`, `fine_tune/{run,launch}_robustmaxnew.sh` | create | Config (`cap: 6.5`, `anchor_beta: 0.15`, `REF = wheel34 m400`), systemd unit `xt-robustmaxnew` |
| `tests/test_robustmaxnew.py` | create | Unit tests: `w_bias`, `check_partition`, `R` / `F_speed` / tie-band ranking, vetoes (`torque_5s_rms`, `W=33` floor), `P_pen` dual ridge |

---

## 7. Execution & Validation Sequence (Requires User Go per Training / Replace)

1. **Build, Replay Calibration & CPU Tests:**
   - Apply Section 6 edits + calibrate $\varepsilon_R$ by replaying `R` & lexicographic ranking on all historical `wheel34` / `A` / `A75` / `B1` / `B2` / `speedmax` snapshots (verifying predicted safety aligns with observed `288`-seed falls & audit). Run `OMP_NUM_THREADS=1 python -m pytest -q tests/`.
2. **Pre-Search `B1_w35` Baseline Check (~50 min total, on user go):**
   - Run one `500`-it `B1` check on `speed6_wheel35_base.yaml` (`cap: 6.5, bias: 2.0, anchor_beta: 0.15`) and evaluate `m300`/`m499` at `W=35/34/33`. Verify whether `B1_w35` or `wheel34 m400` serves better as `REF` / `m0`.
3. **Initialize Hub & Launch `robustmaxnew` (on user go):**
   - `coordinator.py --config fine_tune/robustmaxnew.yaml init` -> `ref` -> `launch_robustmaxnew.sh` (`~2h 40m – 2h 50m/round`).
4. **Winner `864`-Seed & Multi-Plant Confirmation:**
   - Evaluate top candidate vs `wheel34 m400` across `seeds [600, 700, 1700] × 96 × 3` at `W = 35, 34, 33` (`damping` & `vnl`).
5. **Action-Std Convergence (`conv2`, `std -> < 0.3`, on user go):**
   - Anneal `std` to `0.25` over `700` it (`1000` it total, `XT_ANCHOR_SCALE=current`, `XT_ACT_PERTURB=1.0`, optional `20–40 ms` `S5` latency exposure if approved); re-verify `864` runs + `deploy_audit` + `--slopes` + `torque_rms` at `W = 35/34/33`.
6. **Constants, Final Export & Packaging (on user word):**
   - Export `--vx-max 6.5 --lat-acc 2.943 --heading-hold 2.0 --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0`.
   - Update [dhav1w_constants.py](file:///home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py), MJCF (`dhav1w.xml`), [deploy.yaml](file:///home/team8914/interiit/xterra_final_submission/deploy.yaml), `tests/test_constants_consistency.py`, `README.md`, `CLAUDE.md`, `submission/MODEL_CARD.md`, `logs/eval/EVALUATION.md`, rebuild TensorBoard & PDFs, and commit only on explicit approval.
