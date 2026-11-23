# REWARDS.md — every reward term, its exact formula, why it exists, and its tested weight

This is the single reference for the reward function of the DHAV1W high-speed task. It merges
`REWARD_TERMS.md` (verdicts and measured shares) and `IMPLEMENTATION_GUIDE.md` §21 (file locations), and every
formula and parameter below was **re-read from the code and from the built config** on 2026-11-23
(`dhav1w_highspeed_twofold_cg_scratch_env_cfg()`, branch `gallop_experiment`). Where the code and §21 disagreed,
this file follows the code; those places are marked **(code ≠ §21)**.

- Task: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, **66 reward terms + 7 termination rules**.
- "Tested weight" = the weight the term had in the last healthy run (resumed from 37,000). Where the term was run
  at other weights earlier, the history is given, so you can see what was actually tried.
- "Share" = the term's mean contribution per episode at iteration 37,100, out of a total mean reward of about 84.
- All paths are under `xterra_loco/mjlab/tasks/velocity/mdp/` unless noted.

---

## 0. How the reward is computed

### 0.1 The sum

Every control step (`dt = 0.02 s`, 50 Hz), mjlab's reward manager computes

```
r_t = Σ_i  w_i · f_i(s_t) · dt
```

`f_i` is the raw value the function returns (the formulas below), `w_i` is the weight. Weights are therefore
**per second**: a term that returns 1 for the whole of a 20 s episode at weight +1 earns +20.

A positive weight is a reward, a negative weight a penalty. All penalty functions return a **positive magnitude**.

### 0.2 Notation

| Symbol | Meaning |
|---|---|
| `c_x, c_y, c_wz` | Commanded forward speed (m/s), sideways speed (m/s), yaw rate (rad/s), from the `twist` command |
| `\|c\|` | `sqrt(c_x² + c_y²)` |
| `v_x, v_y, v_z` | Base linear velocity in the body frame (m/s) |
| `w_x, w_y, w_z` | Base angular velocity in the body frame (rad/s) |
| `g_b` | Gravity direction projected into the body frame (`g_z ≈ −1` when upright) |
| `q, q̇, q₀` | Joint positions, velocities, default (stance) positions |
| `τ` | Actuator torques (`qfrc_actuator`) |
| `a_t` | Policy action at step t (12 leg position targets + 4 wheel velocity targets) |
| `h` | True CG height (robot + payload) above the wheel-contact ground |
| `ramp(x; lo, hi)` | `clamp((x − lo) / (hi − lo), 0, 1)`: 0 below lo, 1 above hi, linear between |

### 0.3 Gating helpers used by many terms

| Helper | Formula | Purpose |
|---|---|---|
| `speed_gate_scale(lo, hi, relax)` (`common_fix_rewards.py:48`) | `1 − relax · ramp(\|c_x\|; lo, hi)` | Relaxes a penalty at high forward commands, where leg strokes are wanted |
| `agility_scale(relax, vy_ref=0.4, wz_ref=2.0)` (`skate_rewards.py:326`) | `1 − relax · min(\|c_y\|/vy_ref + \|c_wz\|/wz_ref, 1)` | Relaxes leg-motion penalties for sideways and turn commands (the wheels cannot steer, so sidesteps need steps) |
| `_action_relax(relax, (lo, hi))` | `1 − relax · ramp(c_x; lo, hi)` | Same idea for the smoothness terms (signed `c_x`) |
| `upright` | `clamp(−g_z, 0, 0.7) / 0.7` | Posture terms do not charge a robot that has already fallen |
| `gallop ramp` (`gallop_terms.py:_ramp`) | `min(1, start + (1 − start) · n / 72000)` | The 5 gallop terms ramp in over 72,000 env steps (3,000 iterations × 24 steps); `start` was 0.4 on the last resume |
| `new_terms_on` (`cg_terms.py`) | 1 once the CG phase ≥ 1, else 0 | CG terms switch on with the CG phase |

---

## 1. Velocity and command tracking (20 terms)

### 1.1 `track_lin_vel_x` — **Essential** — tested weight **+1.0**
- **Function:** `track_lin_vel_x_percmd_exp`, `rewards.py:402`
- **Formula:**
  ```
  f = exp( −(c_x − v_x)² / σ² ),   σ = clip(k · |c_x|, 0.1, 2.5),   k = 0.25
  ```
  When the TwoFold curriculum is running, `k` is replaced by a band-adaptive coefficient that blends linearly
  between a low-speed and a high-speed `k` learned by the curriculum (`_axis_band_k`).
- **Why:** the standard main reward. The kernel widens with the command because a fixed 0.25 m/s width gives zero
  gradient once the robot is about 0.5 m/s off, which at a 5 m/s command is almost always.
- **Share:** +0.52. Weight +1.0 since the Phase1 task; never changed.

### 1.2 `track_lin_vel_x_lin` — **Drop** — tested weight **+0.3**
- **Function:** `track_lin_vel_x_lin_percmd`, `common_fix_rewards.py:261`
- **Formula:** `f = clamp(1 − |c_x − v_x| / s, 0, 1)`, `s = max(1.0, |c_x| + 1.0)`
- **Why:** a linear slope at any error. An early mini-task drove 1.9 m/s at a 0.5 m/s command because the exp
  kernel had no pull back.
- **Share:** +0.24. `low_speed_linear` (+4.0) does the same job and is 13× stronger.

### 1.3 `track_lin_vel_x_filtered` — **Optional (keep this one of the two average-speed terms)** — tested weight **+0.5**
- **Function:** `track_lin_vel_x_filtered`, `skate_rewards.py:537`
- **Formula:**
  ```
  v_f ← 0.9 · v_f + 0.1 · v_x          (reset to v_x at episode start)
  f   = exp( −((c_x − v_f) / s)² ),    s = max(0.4 · |c_x|, 0.2)
  ```
- **Why:** a stroke gait surges and dips within each stride. Raw-speed tracking punishes that natural wobble; the
  filtered speed (about a 10-step average) does not. From roller-skating AMP-PPO (Cheng et al., arXiv 2607.10815).
- **Share:** +0.33.

### 1.4 `track_avg_lin_vel_xy` — **Optional (duplicate of 1.3)** — tested weight **+0.5**
- **Function:** `track_avg_lin_vel_xy_percmd_exp_segmented`, `common_fix_rewards.py:207`
- **Formula:**
  ```
  ema ← (1 − α) · ema + α · v_xy,   α = dt / 1.0 s = 0.02      (reset only when a new command segment starts)
  f   = exp( −‖c_xy − ema‖² / σ² ),  σ = clip(0.25 · ‖c‖, 0.1, 1.6875)
  ```
- **Why:** pays the mean speed of a stride. The original xTerra version reset the average every step under ramped
  commands, which removed the averaging.
- **Share:** +0.18. Keep 1.3 instead if you keep only one.

### 1.5 `track_lin_vel_y` — **Essential (the one sideways term)** — tested weight **+1.5**
- **Function:** `track_lin_vel_y_percmd_exp`, `rewards.py:430`
- **Formula:** `f = exp( −(c_y − v_y)² / σ² )`, `σ = clip(0.4 · |c_y|, 0.3, 0.5)`
- **Why:** precise sideways tracking. Kept tight because the sideways range is only ±0.5 m/s; a wide kernel makes
  sideways drift during a fast straight run free. Sideways tracking is scored.
- **Share:** +1.06.

### 1.6 `track_lin_vel_y_lin` — **Optional** — tested weight **+1.2**
- **Function:** `track_lin_vel_y_lin`, `rewards.py:733`
- **Formula:** `f = clamp(1 − |c_y − v_y| / 2.5, 0, 1)`
- **Why:** a constant sideways slope. The wheels cannot steer, so sideways motion means stepping; early runs stayed
  at 0 m/s sideways, and this linear term was added to make sideways matter.
- **Share:** +1.04. Keep it instead of (or with) 1.5 only if sideways motion never starts.

### 1.7 `track_ang_vel_z_lin` — **Essential** — tested weight **+3.0**
- **Function:** `track_ang_vel_z_lin`, `common_fix_rewards.py:243`
- **Formula:** `f = clamp(1 − |c_wz − w_z| / 1.0, 0, 1)`
- **Why:** with only the narrow exp kernel the robot did not turn at all. This term alone took turning from 0 to
  ±0.98 rad/s at a ±1 rad/s command.
- **Share:** +2.13, the largest single reward.

### 1.8 `track_ang_vel_z` — **Optional** — tested weight **+1.5**
- **Function:** `track_ang_vel_z_percmd_exp`, `rewards.py:351`
- **Formula:** `f = exp( −(c_wz − w_z)² / σ² )`, `σ = clip(0.4 · |c_wz|, 0.3, 0.8)` (band-adaptive `k` as in 1.1)
- **Why:** precise yaw-rate tracking, with its own width in rad/s (an earlier version reused the m/s width, a units
  bug).
- **Share:** +0.94.

### 1.9 `low_speed_linear` — **Essential** — tested weight **+4.0**
- **Function:** `low_speed_linear`, `skate_rewards.py:637`
- **Formula:**
  ```
  e     = ‖c_xy − v_xy‖
  width = max(1.0, 0.3 · ‖c‖)
  f     = clamp(1 − e / width, 0, 1)    if 0.1 < ‖c‖ ≤ 10,  else 0
  ```
- **Why:** run 7 settled about 13 % slow at every command from 1 to 5 m/s, because the exp kernels are flat near
  the target. A linear score makes every 0.1 m/s of shortfall cost the same. The width grows past 3.3 m/s so a
  fast command that is well off target still has a slope.
- **Share:** +1.73. History: `max_cmd` was 7.5 in run 22, now 10 (covers every command).

### 1.10 `low_speed_precision` — **Drop** — tested weight **+0.5**
- **Function:** `low_speed_precision`, `skate_rewards.py:612`
- **Formula:** `f = exp( −(‖c_xy − v_xy‖ / 0.15)² )` if `0.1 < ‖c‖ ≤ 3.0`, else 0
- **Why:** run 4 ran 14 % slow at 1–3 m/s; a narrow kernel pays only for near-exact slow tracking.
- **Share:** +0.04. Too narrow to earn anything; `low_speed_linear` fixed the same problem.

### 1.11 `speed_beyond_rolling` — **Keep (if top speed matters)** — tested weight **+2.0**
- **Function:** `speed_beyond_rolling`, `skate_rewards.py:589`
- **Formula:**
  ```
  f = clamp( (v_x − 3.2) / max(c_x − 3.2, 0.001), 0, 1 )    if c_x > 3.4,  else 0
  ```
- **Why:** the wheels roll out at about 3.44 m/s (40 rad/s × 0.086 m). Above that the exp kernel is nearly flat, so
  4.8 → 5.0 m/s earned almost nothing. This pays linearly for each m/s gained above rolling speed, and nothing past
  the command (no overspeed incentive). Works for rolling, striding or skating alike.
- **Share:** +0.44.

### 1.12 `com_forward_progress` — **Essential (the one progress term)** — tested weight **+2.0**
- **Function:** `com_forward_progress`, `finetune10.py:262`
- **Formula:**
  ```
  d     = world-frame unit vector of the command (c_xy rotated by the current heading)
  v_par = v_COM · d          (whole robot + payload centre of mass)
  f     = min( max(v_par, 0), 1.1 · ‖c‖ ) / max(‖c‖, 0.5)    if ‖c‖ > 0.1,  else 0
  ```
- **Why:** with strides, the trunk surges forward on each stroke while the legs lag, so trunk speed overstates
  progress. The true COM cannot be gamed that way. Linear, so each m/s of real progress is worth the same at any
  speed; capped at 1.1 × command, so overspeeding pays nothing.
- **Share:** +1.26.

### 1.13 `com_off_direction` — **Keep (pair with 1.12)** — tested weight **−0.5**
- **Function:** `com_off_direction`, `finetune10.py:277`
- **Formula:** `f = |v_COM × d|` (COM speed perpendicular to the command, m/s) if `‖c‖ > 0.1`, else 0
- **Why:** the partner of `com_forward_progress`, so sideways drift of the true COM costs.
- **Share:** −0.07.

### 1.14 `directional_progress` — **Optional (redundant with 1.12)** — tested weight **+1.0**
- **Function:** `directional_progress_segmented`, `common_fix_rewards.py:136`
- **Formula:** a high-water-mark ledger in the world frame:
  ```
  cum  ← cum + Δp_xy · d̂        (d̂ = command direction, anchored at the segment start, rotated by ∫c_wz dt)
  new  = max(cum − hwm, 0);  hwm ← max(hwm, cum)
  f    = min( new / dt, 10, ‖c‖ )    if ‖c‖ > 0.1,  else 0
  ```
  The ledger restarts on a new command, at episode start, when `‖c‖ ≤ 0.1`, or when the command direction swings
  by more than acos(0.7) ≈ 46°.
- **Why:** pays real ground gained, which wobbling cannot fake. Capped at `‖c‖` because an early run earned more
  for overspeeding at a slow command than for tracking it.
- **Share:** +2.07. History: rate cap 7.5 in run 22, now 10. Pick this or 1.12, not both.

### 1.15 `off_direction` — **Keep only with 1.14** — tested weight **−0.5**
- **Function:** `off_direction_penalty`, `go2_parity_rewards.py:1188`
- **Formula:**
  ```
  along = v_xy,w · d̂;   perp = ‖v_xy,w − along · d̂‖
  f = min( max(−along − 0.1, 0) + 0.5 · max(perp − 0.1, 0),  1.5 )    if ‖c‖ > 0.1
  ```
- **Why:** `directional_progress` never punishes going backwards. Runs scored 0.91–0.97 body-frame tracking while
  travelling −2.0 to −2.6 m in the world: turning round and walking off was free. The 0.1 m/s dead zone allows
  re-angling.
- **Share:** −0.11.

### 1.16 `heading_hold` — **Essential** — tested weight **−5.0**
- **Function:** `heading_hold_all`, `finetune10.py:219`
- **Formula:**
  ```
  ψ_ref = heading at segment start + ∫ c_wz dt
  err   = wrap(ψ − ψ_ref)                          (to [−π, π])
  m     = max(|c_x|, |c_y|, 0.5 · |c_wz|)
  f     = min(|err|, 0.5) · ramp(m; 0.1, 0.5)
  ```
- **Why:** drift at any speed and spot turns that fall short both cost. It pairs with the deploy wrapper, which
  feeds this same heading error to the policy in the wheel slots, so the policy can learn to correct it.
- **Share:** −0.89. History: −2.5 in the run-14 submission, −3.0 in run 22 (ramp 0.3–0.6), −5.0 since Skate10.

### 1.17 `straight_line_bias` — **Optional** — tested weight **+4.0**
- **Function:** `straight_line_bias`, `skate_rewards.py:863`
- **Formula:**
  ```
  wz_f, vy_f = w_z, v_y low-passed with α = dt / 0.5 s     (reset on a new segment)
  f = exp( −(wz_f / 0.10)² − (vy_f / 0.20)² ) · [|c_y| < 0.1 and |c_wz| < 0.1] · ramp(c_x; 2.5, 3.5)
  ```
- **Why:** a steady drift of 0.1 rad/s turns the robot 69° in 12 s, and an off-centre payload makes it worse. The
  filter removes stroke-by-stroke wobble so only steady bias counts. Added in run 14.
- **Share:** +0.58. History: +1.5 in run 14, +2.5 in run 22, +4.0 now. `heading_hold` does the same job at every
  speed.

### 1.18 `segment_position_goal` — **Drop** — tested weight **+2.0**
- **Function:** `segment_position_goal`, `skate_rewards.py:269`
- **Formula:**
  ```
  e ← e + (R(ψ_ref) · c_xy − v_xy,w) · dt      (world-frame position error to the goal; reset each segment; |e| ≤ 5 m)
  f = [time left in segment ≤ 2 s] / ( 2 · (1 + (‖e‖ / 1.0)²) )
  ```
- **Why:** speed rewards forgive lost time; a position goal forces the robot to make up lost ground (Chamorro et
  al., arXiv 2402.06143).
- **Share:** +0.08. Hardly earns anything; the progress terms already reward ground covered.

### 1.19 `position_progress` — **Drop** — tested weight **+0.5**
- **Function:** `position_progress`, `skate_rewards.py:284`
- **Formula:** `f = clamp( (‖e‖_{t−1} − ‖e‖_t) / dt, −2, 2 )` with the same `e` as 1.18
- **Why:** potential-based shaping (Ng et al. 1999) toward the same goal every step. It cannot change the optimal
  policy, only speed up learning.
- **Share:** −0.17 (the robot slowly falls behind). Goes with 1.18.

### 1.20 `position_stall` — **Optional** — tested weight **−1.0**
- **Function:** `position_stall`, `skate_rewards.py:304`
- **Formula:** `f = 1` if `‖v_xy,w‖ < 0.1` and `‖c_xy‖ > 0.3` and `‖e‖ > 0.5 m`, else 0
- **Why:** breaks the "stand still and collect the survival bonus" trap early in training and on obstacles.
- **Share:** −0.002 (the robot no longer stalls). A cheap guard rail for a from-scratch start.

---

## 2. Staying upright and posture (10 terms)

### 2.1 `fall` — **Essential** — tested weight **−250**
- **Function:** mjlab `is_terminated`
- **Formula:** `f = 1` on the step an episode ends for any reason except time-out (the rules in §8)
- **Why:** turns every termination rule into a hard limit.

### 2.2 `alive` — **Optional** — tested weight **+0.5**
- **Function:** mjlab `is_alive`
- **Formula:** `f = 1` every step not terminated
- **Why:** a small standard survival bonus.
- **Share:** +0.46. With −250 for a fall, survival is already strongly rewarded; a survival bonus can also teach
  "stand still and survive" early on. Harmless at this size.

### 2.3 `lin_vel_z` — **Keep** — tested weight **−2.0**
- **Function:** `lin_vel_z_speed_relaxed`, `cg_terms.py:357`
- **Formula:** `f = clamp(v_z, −1, 1)² · (1 − 0.6 · ramp(c_x; 4.0, 5.5))`
- **Why:** stops bouncing. Eased at high commands (fix at 11,000) because a longer flight stride moves the body up
  and down. The 1 m/s clamp bounds a measured 89× tail.
- **Share:** −0.16.

### 2.4 `ang_vel_xy` — **Keep** — tested weight **−0.05**
- **Function:** `ang_vel_xy_speed_scaled`, `skate_rewards.py:523`
- **Formula:** `f = (w_x² + w_y²) · (1 + 2 · ramp(|c_x|; 2.0, 5.0))` (×1 below 2 m/s, ×3 above 5 m/s)
- **Why:** roll and pitch wobble at speed is what leads to falls, so it costs more there.
- **Share:** −0.20.

### 2.5 `flat_orientation` — **Essential** — tested weight **−2.5**
- **Function:** `orientation_lean_ramped`, `cg_terms.py:337` → `orientation_command_lean`, `finetune10.py:189`
- **Formula:**
  ```
  lean   = clamp( atan(k · v_x · w_z / g), −0.30, 0.30 )       k ramps 0.6 → 0.9 over 1,000 iterations
  roll*  = roll_cmd − lean;   pitch* = pitch_cmd               (from the base_pose command)
  f      = (g_x − sin pitch*)² + (g_y + sin roll* · cos pitch*)²
  ```
- **Why:** keeps the body level, but asks it to lean into turns like a cyclist. A robot that stays perfectly level
  in a fast turn is the one that rolls over.
- **Share:** −0.08.

### 2.6 `base_height` — **Keep** — tested weight **−15.0**
- **Function:** `base_height_speed_gated`, `cg_terms.py:346` → `base_height_command`, `rewards.py:605`
- **Formula:**
  ```
  target = 0.44 m + base_pose command
  f = clamp(h_base − target, −0.3, 0.3)² · upright · (1 − 0.7 · ramp(|c_x|; 1.0, 3.0))
  ```
- **Why:** ride-height control. Eased 70 % at speed so the CG band decides the height there.
- **Share:** −0.21.

### 2.7 `joint_deviation_hip` — **Keep (the one hip-posture term)** — tested weight **−0.4**
- **Function:** `joint_deviation_speed_gated`, `skate_rewards.py:347`
- **Formula:** `f = Σ_hips |q − q₀| · speed_gate_scale(2.5, 3.4, 0.5) · agility_scale(0.8)`
- **Why:** keeps the legs under the body sideways so it does not splay out; relaxed for sidesteps and turns.
- **Share:** −0.09.

### 2.8 `joint_pos_penalty` — **Optional (overlaps 2.7 and 7.1)** — tested weight **−0.5**
- **Function:** `joint_pos_penalty_agility`, `skate_rewards.py:363` → `joint_pos_penalty`, `rewards.py:1364`
- **Formula:**
  ```
  n = ‖q_hips − q₀,hips‖₂                                 (hips only: CgCfg.hips_only_posture)
  f = n · (15 if ‖c‖ ≤ 0.1 and ‖v_xy‖ ≤ 0.1 else 1) · upright
        · speed_gate_scale(2.5, 3.4, 0.8) · agility_scale(0.7)
  ```
- **Why:** default pose at rest; the README requires the zero-command pose to match the default pose. Thighs and
  calves were freed for strokes, which is why the 10 kg standing stance sagged (fixed by 7.1).
- **Share:** −0.09.

### 2.9 `stand_still` — **Drop** — tested weight **−0.5**
- **Function:** `stand_still`, `go2_parity_rewards.py:641`
- **Formula:** `f = Σ_all joints |q − q₀|` if `‖c_xy‖ + |c_wz| < 0.1` and `‖v_xy,w‖ + |w_z| < 0.1` and `g_z < −0.94`
- **Why:** go2-style "hold the default pose when idle".
- **Share:** −0.004. `thigh_calf_hold` does this better (it also covers the first 0.4 s of the episode).

### 2.10 `no_command_motion` — **Keep** — tested weight **−0.005**
- **Function:** `no_command_base_velocity`, `rewards.py:68`
- **Formula:** if `‖(c_x, c_y, c_wz)‖ < 0.1`:
  `f = clamp(v_x,±3)² + clamp(v_y,±3)² + clamp(w_z,±2)² + Σ_wheels clamp(ω,±45)²`
- **Why:** the exp kernels still pay a slow creep at zero command, so nothing else pins a wheeled robot to a dead
  stop. The clamps bound a measured 403× tail (a free-spinning wheel).
- **Share:** −0.04. Tiny, but the only thing that stops the wheels.

---

## 3. Smoothness and energy (7 terms)

### 3.1 `action_rate` — **Essential** — tested weight **−0.06**
- **Function:** `action_rate_speed_relaxed`, `skate_rewards.py:844`
- **Formula:** `f = Σ_12 legs (a_t − a_{t−1})² · (1 − 0.6 · ramp(c_x; 4.0, 5.5))`
- **Why:** real motors cannot follow jumpy targets. Eased at very high commands (run 13) because a fast stroke needs
  fast targets.
- **Share:** −0.37.

### 3.2 `smoothness` — **Keep** — tested weight **−0.03**
- **Function:** `smoothness_speed_relaxed`, `skate_rewards.py:856`
- **Formula:** `f = Σ_12 legs (a_t − 2a_{t−1} + a_{t−2})² · (1 − 0.6 · ramp(c_x; 4.0, 5.5))`
- **Why:** catches back-and-forth buzzing, which has a near-zero mean rate (so `action_rate` misses it) but large
  jerk. A steady ramp has zero jerk and is not charged.
- **Share:** −0.32.

### 3.3 `wheel_action_rate` — **Keep** — tested weight **−0.0075**
- **Function:** `action_rate_l2_term`, `rewards.py:1270`
- **Formula:** `f = Σ_4 wheels (a_t − a_{t−1})²`
- **Why:** much lighter than the legs' (arXiv 2506.05516 §4.2). A leg-strength rate penalty on the wheels fights
  wheel-speed tracking; none at all lets the wheel action std run away.
- **Share:** −0.08.

### 3.4 `wheel_action_smoothness` — **Keep** — tested weight **−0.00375**
- **Function:** `smoothness_term`, `rewards.py:1294`
- **Formula:** `f = Σ_4 wheels (a_t − 2a_{t−1} + a_{t−2})²`
- **Why:** same, for wheel jitter.
- **Share:** −0.10.

### 3.5 `cost_of_transport` — **Keep (scored)** — tested weight **−0.4**
- **Function:** `cost_of_transport_phased`, `skate_rewards.py:417` → `cost_of_transport`, `common_fix_rewards.py:282`
- **Formula:**
  ```
  CoT = min( Σ_j |τ_j · q̇_j| / (22.914 kg · 9.81 · max(‖v_xy‖, 0.5)),  3 )
  f   = CoT · (1 − 0.7 · ramp(|c_x|; 3.5, 4.5))          full price ≤ 3.5 m/s, ×0.3 at ≥ 4.5 m/s
  ```
  **(code ≠ §21):** §21 says the dip follows the curriculum cap. Because `cmd_ramp=(3.5, 4.5)` is set, the code takes
  the per-robot command branch above and the cap-based phase is never used.
- **Why:** energy per metre is the efficiency metric the organisers judge. Per metre rather than per second, so it
  does not fight speed. Eased at high commands (run 6) so the strokes that go past 5 m/s are not taxed.
- **Share:** −0.26. For a fresh start, consider leaving it out for the first few thousand iterations.

### 3.6 `joint_torques` — **Optional** — tested weight **−2e-5**
- **Function:** `joint_torques_l2`, `go2_parity_rewards.py:157`
- **Formula:** `f = Σ_j τ_j²` (all 16 joints)
- **Why:** standard go2 effort term.
- **Share:** −0.035. `cost_of_transport` already measures energy the way it is judged.

### 3.7 `ground_reaction_force_moving` — **Optional** — tested weight **−2e-5**
- **Function:** `grf_when_moving_speed_gated`, `common_fix_rewards.py:86` → `rewards.py:1508`
- **Formula:** if `‖(c_x, c_y, c_wz)‖ > 0.1`:
  `f = Σ_wheels min( max(‖F_i‖ − 100 N, 0), 150 )² · speed_gate_scale(2.5, 3.4, 0.5)`
- **Why:** prices wheel overload (stomping), not load. The first version, raw `Σ‖F‖²`, was a near-constant survival
  tax that was worst for the heavy-payload envs.
- **Share:** −0.09. `soft_landing` targets hard landings more directly.

---

## 4. Wheel contact and gait shape (10 terms)

### 4.1 `wheel_air_dwell` — **Essential** — tested weight **−1.0**
- **Function:** `wheel_air_dwell_speed_gated`, `common_fix_rewards.py:61` → `wheel_air_dwell`, `rewards.py:1399`
- **Formula:**
  ```
  f = mean_wheels clamp((t_air − 0.01) / 0.04, 0, 1)          (0 for the first 10 ms, 1 after 50 ms)
        · (1 − 0.8 · min(|c_y|/0.4 + |c_wz|/2.0, 1))          sideways / turn relax
        · (0.15 if stalled, else 1)                             stalled = ‖c‖>0.1 and v along c < 0.2 m/s; held 0.3 s
        · speed_gate_scale(2.5, 3.4, 0.9)                       90 % off at ≥ 3.4 m/s
  ```
- **Why:** a wheeled robot should drive on its wheels. Without it, policies hop or hold a wheel 1 mm off the ground.
  Relaxed exactly where steps are needed: at speed, sideways, turning, and to climb out of a stall.
- **Share:** −0.04.

### 4.2 `wheel_contact_cycles` — **Keep (pair with 4.1)** — tested weight **−0.005**
- **Function:** `wheel_touchdown_rate_agility`, `skate_rewards.py:383` → `wheel_touchdown_rate`, `rewards.py:1476`
- **Formula:** `f = (Σ_wheels first_contact) / dt · speed_gate_scale(2.5, 3.4, 0.9) · agility_scale(0.8)`
  (the `/dt` makes the weight roughly a cost per touchdown)
- **Why:** closes a loophole in 4.1: tiny rapid hops, each shorter than the 10 ms grace window, were never charged.
- **Share:** −0.04.

### 4.3 `soft_landing` — **Keep** — tested weight **−0.006**
- **Function:** `soft_landing`, `go2_parity_rewards.py:733`
- **Formula:** `f = Σ_wheels first_contact · min( max over substeps ‖F‖, 500 N )` if `‖c‖ > 0.12`
- **Why:** hard landings damage hardware and cause bounces. The 500 N clamp bounds a measured 2,777 N spike.
- **Share:** −0.68. History: −0.002 through run 22 and the CG run; tripled to −0.006 on `gallop_experiment` as the
  alternative to tucking the front wheels under the CG.

### 4.4 `touchdown_slip` — **Optional** — tested weight **−0.02**
- **Function:** `touchdown_slip`, `skate_rewards.py:455`
- **Formula:**
  ```
  f = Σ_wheels [first contact and last air time ≥ 0.05 s] · min(|v_axle,x − ω · 0.086|, 3) / dt
        · ramp(|c_x|; 2.0, 3.0)
  ```
- **Why:** a wheel should land already rolling at ground speed; a skidding landing wastes speed and scrubs the tyre.
  Only real strides count, not terrain bounces.
- **Share:** −0.07. A fine-tuning term.

### 4.5 `neighbor_swing` — **Keep** — tested weight **−0.5**
- **Function:** `neighbor_swing`, `skate_rewards.py:200`
- **Formula:** `f = Σ_pairs air_a · air_b` over the 4 neighbouring pairs (FL–FR, RL–RR, FL–RL, FR–RR), 0–4
- **Why:** Bjelonic et al. (arXiv 2010.06322): two neighbouring legs in the air leaves too narrow a support base.
- **Share:** −0.40, so it actively shapes the gait.

### 4.6 `coordinated_stroke` — **Keep (if speed above about 3.5 m/s matters)** — tested weight **+5.0**
- **Function:** `coordinated_stroke`, `skate_rewards.py:796`
- **Formula:**
  ```
  v = axle velocity relative to the body produced by the joints alone (body rotation removed)
  f = mean_4 legs [ grounded · clamp(−v_x, 0, 3.5)/3.5 · exp(−(v_z/0.8)²) ]
        · ramp(c_x; 3.4, 4.0) · ramp(v_x,body; 3.2, 3.8)
  ```
- **Why:** the actual thrust stroke. Wheel torque is `14 (1 − ω/45)` N·m minus losses: about 0 at 40 rad/s. A
  flat, rearward hub sweep with thigh and knee working together lets the body outrun the wheel. Run 12 rework of
  `stance_leg_push`; run 14 made the mean over all 4 legs so wheel-down time also pays.
- **Share:** +0.14 (only active at high commands).

### 4.7 `stride_air_time` — **Keep** — tested weight **+1.0**
- **Function:** `stride_air_time`, `skate_rewards.py:496`
- **Formula:** `f = Σ_wheels first_contact · clamp(t_air,last − 0.1, 0, 0.3) / dt · ramp(c_x; 3.0, 3.6)`
- **Why:** legged_gym's feet-air-time reward (Rudin et al. 2022). In the 11,000 plateau analysis, speed followed
  stroke length, and longer flight means a longer stroke. The 0.3 s cap stops it paying for hanging in the air.
- **Share:** +0.31. History: +0.25 in run 22, +0.4, then +1.0 from 11,000.

### 4.8 `leg_utility_swing` — **Drop** — tested weight **+0.5**
- **Function:** `leg_utility_swing`, `skate_rewards.py:149`
- **Formula:**
  ```
  u = clamp( 1 − sqrt((Δx / 0.20)² + (Δy / 0.10)²), −1, 1 )     Δ = axle position − default-stance axle position
  per leg: airborne → clamp((0.25 − u) / 0.25, −1, 1);  grounded → −clamp(−u, 0, 1)
  negative values × agility_scale(0.8);   f = mean over legs
  ```
- **Why:** Bjelonic's leg-utility ellipse: lift a leg only near the edge of its reach.
- **Share:** +0.04. Complex and inert here.

### 4.9 `diagonal_stroke` — **Drop** — tested weight **+0.4**
- **Function:** `diagonal_stroke`, `skate_rewards.py:179`
- **Formula:** `f = [exactly FL+RR or exactly FR+RL airborne] · ramp(|c_x|; 3.0, 3.6)`
- **Why:** points the robot toward the stable trotting pair.
- **Share:** +0.014. History: +0.2, then +0.4 from 3,200. Never earned, so it teaches nothing.

### 4.10 `stance_leg_push` — **Drop** — tested weight **+0.6**
- **Function:** `stance_leg_push`, `skate_rewards.py:209`
- **Formula:** `f = mean_legs [ grounded · clamp(−v_axle,rel,x, 0, 2)/2 · ramp(|ω_wheel|; 34, 40) ] · [c_x > 1]`
- **Why:** above about 40 rad/s the wheel has no torque left, so sweeping the leg back is the only way to go faster.
- **Share:** +0.019. History: +0.3, then +0.6 from 3,200. Replaced by `coordinated_stroke`; its 34–40 rad/s wheel
  gate punished exactly the slower-wheel, bigger-sweep stroke it wanted.

---

## 5. Safety limits and leg geometry (8 terms)

Most show near-zero shares because they work: the robot has learned not to break the rule. Removing one risks
bringing the problem back.

### 5.1 `self_collision` — **Essential (scored)** — tested weight **−1.0**
- **Function:** `self_collision_count`, `common_fix_rewards.py:301`
- **Formula:** `f = number of leg bodies touching another robot body`
- **Share:** −0.003.

### 5.2 `self_collision_barrier` — **Keep** — tested weight **−2.0**
- **Function:** `self_collision_barrier`, `cg_terms.py:314`
- **Formula:** over lower-leg segments (knee → wheel centre), `d` = segment-to-segment distance:
  `f = Σ_pairs clamp((d_min − d) / 0.03, 0, 2)²`, `d_min = 0.19 m` for same-side pairs, `0.10 m` for cross pairs
- **Why:** an early warning before contact is much easier to learn from than a rare actual collision. Legs may come
  close; only almost touching costs.
- **Share:** −0.002.

### 5.3 `stance_width` — **Keep** — tested weight **−1.0**
- **Function:** `stance_width`, `skate_rewards.py:567`
- **Formula:** for the front and rear wheel pairs, `w` = left − right axle y (default 0.395 m):
  `f = Σ_pairs [ clamp((0.22 − w)/0.05, 0, 1) + clamp((w − 0.55)/0.05, 0, 1) ]`
- **Why:** run 3: with the hip penalty relaxed at speed, the legs closed in until the robot rolled over.
- **Share:** −0.07. History: near limit 0.30 m with band 0.10 in run 22; 0.22 m with band 0.05 now.

### 5.4 `knee_clearance` — **Keep** — tested weight **−3.0**
- **Function:** `knee_clearance`, `finetune10.py:164`
- **Formula:** `c` = knee height above terrain (+3 cm offset): `f = Σ_knees (clamp(0.12 − c, 0, 0.12) / 0.12)²`
- **Why:** knees near the ground at speed come right before a knee strike, which ends the episode. Quadratic: just
  inside the radius is cheap, near the ground is expensive.
- **Share:** −0.005. History: radius 0.08 → 0.12 m during the CG run.

### 5.5 `joint_stop_proximity` — **Keep** — tested weight **−5.0**
- **Function:** `joint_stop_proximity`, `skate_rewards.py:666`
- **Formula:** `f = Σ_j max(0.1 − min(q_j − q_lo, q_hi − q_j), 0)` (rad)
- **Why:** run 7's calves sat on their straight-leg stop 12–20 % of the time at speed. The joint limits are
  unchanged; only the last 0.1 rad of range costs.
- **Share:** −0.07.

### 5.6 `calf_overspeed` — **Keep** — tested weight **−2.0**
- **Function:** `joint_speed_over_no_load`, `skate_rewards.py:685`
- **Formula:** `f = Σ_calves max(|q̇| / 9.51575 − 0.9, 0)`
- **Why:** a DC motor has no torque at its no-load speed; past it, the ground is dragging the joint. Calves reached
  102–127 % of no-load speed in run 7.
- **Share:** −0.02.

### 5.7 `hip_thigh_overspeed` — **Optional** — tested weight **−2.0**
- **Function:** `joint_speed_over_no_load`, `skate_rewards.py:685`
- **Formula:** `f = Σ_hips+thighs max(|q̇| / 19.0315 − 0.9, 0)`
- **Share:** 0.000. These motors never come near their limit.

### 5.8 `hip_excess` — **Keep** — tested weight **−2.0**
- **Function:** `hip_excess`, `cg_terms.py:329`
- **Formula:** `f = Σ_hips clamp((|q_hip| − 0.419) / 0.1, 0, 2)²`
- **Why:** the action clip limits only the hip target. Under turns and pushes the compliant hip was still forced
  out to 0.73 rad.
- **Share:** −0.11.

---

## 6. CG terms (6 terms)

These read the true simulator state from `cg_state` (`cg_terms.py`): CG height `h` including the payload, wheel
normal and tangential forces, per-wheel friction. Only the critic sees these quantities; the actor is blind to them.
The safe band is `h_lo < h < h_safe(v)`, with `h_lo = 0.28 m` (never lower on `gallop_experiment`) and
`h_safe ≈ 0.48–0.51 m` depending on speed (`cg_band/current.json`).

### 6.1 `tip_margin_lateral` — **Keep (the most important CG term)** — tested weight **−3.0**
- **Function:** `tip_margin_lateral`, `cg_terms.py:288`
- **Formula:**
  ```
  r_lat = |v_x · w_z| · h / (g · d_out)        d_out = CG-to-outer-wheel-line distance (≥ 0.02 m); 1 = rolling over
  f     = clamp((r_lat − 0.5) / 0.5, 0, 2)²
  ```
- **Why:** the physics of rollover. A direct signal before the robot actually tips in a fast turn.
- **Share:** −0.09.

### 6.2 `tip_margin_longitudinal` — **Optional** — tested weight **−1.5**
- **Function:** `tip_margin_longitudinal`, `cg_terms.py:294`
- **Formula:** `r_lon = |a_x| · h / (g · d_front or d_rear)`, `a_x` = EMA of the finite-difference acceleration;
  `f = clamp((r_lon − 0.5) / 0.5, 0, 2)²`
- **Why:** pitching over on hard braking or acceleration. Rare, and the deploy wrapper's command slew limit already
  limits acceleration.
- **Share:** −0.05.

### 6.3 `cg_band_violation` — **Keep** — tested weight **−1.0**
- **Function:** `cg_band_violation`, `cg_terms.py:277`
- **Formula:**
  ```
  above = clamp((h − h_safe) / (h_limit − h_safe + 0.01), 0, 3)²
  below = s_low · clamp((h_lo − h) / 0.05, 0, 2)²       s_low = 4, blended to FAST_LOW_SCALE above 3.6–4.4 m/s
  f     = above + below
  ```
  (`FAST_LOW_SCALE` was set to 1 on the gallop runs, so crouching at speed costs 4× less than at low speed.)
- **Why:** too high and the robot tips in turns; too low and the knees strike the ground. The scratch run crouched
  to 0.26 m at speed with knees within 5 cm of the ground.
- **Share:** −0.012.

### 6.4 `friction_use` — **Keep** — tested weight **−0.5**
- **Function:** `friction_use`, `cg_terms.py:307`
- **Formula:** `u_i = ‖F_t,i‖ / (μ_i · F_n,i + 1)`; `f = Σ_wheels in contact clamp((u_i − 0.8) / 0.2, 0, 1)`
- **Why:** a wheel using more than 80 % of its grip is about to slip. Matters most for the evaluator's
  uneven-grip test; per-wheel μ since 4,500.
- **Share:** −0.22.

### 6.5 `load_transfer` — **Optional (same danger as 6.1)** — tested weight **−1.0**
- **Function:** `load_transfer`, `cg_terms.py:300`
- **Formula:** `LTR = (F_n,left − F_n,right) / Σ F_n`; `f = clamp((|LTR| − 0.6) / 0.4, 0, 1)` when ≥ 3 wheels are
  down or `|w_z| > 0.3`
- **Why:** one side going light is the first sign of tipping.
- **Share:** −0.14.

### 6.6 `cg_band_inside` — **Drop** — tested weight **+0.5**
- **Function:** `cg_band_inside`, `cg_terms.py:270`
- **Formula:** `f = σ((h − h_lo)/0.01) · σ((h_safe − h)/0.01)` while moving (`‖c_xy‖ > 0.3` or `|c_wz| > 0.3`)
- **Share:** +0.39, but the robot is inside the band 98 % of the time, so it is just a second survival bonus.

---

## 7. Terms added on `gallop_experiment` (5 terms)

All five are multiplied by the gallop ramp (§0.3). Settings are in `CgCfg`'s gallop section of
`config/dhav1w/twofold_curriculum_cfg.py`. "Standing" means `‖c_xy‖ < 0.15 and |c_wz| < 0.15`, **or** the first
0.4 s of the episode.

### 7.1 `thigh_calf_hold` — **Essential** — tested weight **−0.5**
- **Function:** `thigh_calf_hold`, `gallop_terms.py:76`
- **Formula:** `f = Σ_thighs+calves min( ((q − q₀) / 0.08)², 4 ) · [standing] · ramp`
- **Why:** with 10 kg at zero command the old policy sagged: front knee down to 0.198 m (should be 0.241), body to
  0.384 m (should be 0.44). The hardware dash starts from the default pose with at least 10 kg.
- **Share:** −1.26, the largest penalty (the robot still works against it). It fixed the stance (knee 0.24–0.30 m).
  −0.3 would cost less but **has not been tried**.

### 7.2 `wheel_fore_aft_range` — **Keep, but weigh carefully** — tested weight **−0.25** (speed held) / −0.6 (last)
- **Function:** `wheel_fore_aft_range`, `gallop_terms.py:133`
- **Formula:** `dx` = wheel x − hip x in the base frame (default: front +0.006, rear −0.084 m);
  windows: front `[−0.06, +0.15]`, rear `[−0.20, +0.04]`:
  `f = Σ_wheels min( (distance outside the window / 0.05)², 4 ) · ramp`
- **Why:** at 6 m/s the old policy ran its front wheels 0.20 m behind the front hips, under the CG, leaving almost no
  support in front.
- **Share:** −0.39.
- **Tested history (important):**

  | Weight | Run | Result |
  |---|---|---|
  | −1.0, no ramp | 00-42-25 | Placement met in 300 its, but speed fell to ~3 m/s, falls ×8 |
  | −1.0, ramp 1,500 | 05-28-25 | Speed down to 4.3 m/s by 35,200: up to 8/step of penalty vs ~1.5/step of forward reward |
  | **−0.25**, width 0.05, ramp 3,000 | 06-28-39 | Speed recovered to ~5.0 m/s, 0 falls from 36,400, stance and CG goals met — **but placement did not move** (front dx stayed −0.19) |
  | −0.6, ramp start 0.4 | 13-37-00 | Only ~100 iterations before the stop: not evaluated |

  So: −0.25 is the tested value that keeps speed; nothing tried so far both keeps speed and moves the wheels.

### 7.3 `wheelbase_min` — **Optional (duplicates 7.2)** — tested weight **−0.25** / −0.6 (same history as 7.2)
- **Function:** `wheelbase_min`, `gallop_terms.py:145`
- **Formula:** per side, `d = 0.447 + dx_front − dx_rear` (default 0.537 m):
  `f = min( Σ_sides (max(0.43 − d, 0) / 0.05)², 8 ) · ramp`
- **Why:** the wheelbase shrank to 0.23 m at speed.
- **Share:** −0.41.

### 7.4 `touchdown_impact` — **Optional (duplicates 4.3)** — tested weight **−0.5**
- **Function:** `touchdown_impact`, `gallop_terms.py:157`
- **Formula:** `f = Σ_wheels first_contact · clamp(−v_z,wheel − 0.3, 0, 3)² · ramp`
- **Why:** land softly with the knee giving way, instead of tucking the front legs back.
- **Share:** −0.03.

### 7.5 `base_height_standing` — **Drop** — tested weight **−0.5**
- **Function:** `base_height_standing`, `gallop_terms.py:89`
- **Formula:** `h` = base height above the mean wheel-contact ground: `f = min( (max(0.44 − h, 0) / 0.03)², 4 ) · [standing] · ramp`
- **Share:** −0.009. If the joints are at default, the height is right automatically, so 7.1 covers it.

---

## 8. Termination rules (any of these, except `time_out`, also costs `fall` = −250)

| Rule | Fires when |
|---|---|
| `time_out` | Episode length reached. No penalty. |
| `base_contact` | Trunk touches the ground (> 1 N) |
| `knee_contact` | A knee touches the ground (> 1 N) |
| `fell_over` | Tilt > 70° (1.222 rad), the scoring definition of a fall |
| `bad_root_state` | `‖w‖ > 20 rad/s` or `‖v‖ > 14 m/s` (blown-up simulation) |
| `nonfinite_obs` | NaN/Inf observation (`nan_guard.py`); reset as a time-out so one NaN does not kill the run |
| `cg_below_floor` | True CG < 0.28 − 0.03 m for 3 steps in a row, ignoring a push and the 0.3 s after it |

---

## 9. Summary

### 9.1 All 66 terms at a glance

| # | Term | Tested weight | Verdict | Share |
|---|---|---|---|---|
| 1.1 | `track_lin_vel_x` | +1.0 | Essential | +0.52 |
| 1.2 | `track_lin_vel_x_lin` | +0.3 | Drop | +0.24 |
| 1.3 | `track_lin_vel_x_filtered` | +0.5 | Optional | +0.33 |
| 1.4 | `track_avg_lin_vel_xy` | +0.5 | Optional | +0.18 |
| 1.5 | `track_lin_vel_y` | +1.5 | Essential | +1.06 |
| 1.6 | `track_lin_vel_y_lin` | +1.2 | Optional | +1.04 |
| 1.7 | `track_ang_vel_z_lin` | +3.0 | Essential | +2.13 |
| 1.8 | `track_ang_vel_z` | +1.5 | Optional | +0.94 |
| 1.9 | `low_speed_linear` | +4.0 | Essential | +1.73 |
| 1.10 | `low_speed_precision` | +0.5 | Drop | +0.04 |
| 1.11 | `speed_beyond_rolling` | +2.0 | Keep | +0.44 |
| 1.12 | `com_forward_progress` | +2.0 | Essential | +1.26 |
| 1.13 | `com_off_direction` | −0.5 | Keep | −0.07 |
| 1.14 | `directional_progress` | +1.0 | Optional | +2.07 |
| 1.15 | `off_direction` | −0.5 | Keep with 1.14 | −0.11 |
| 1.16 | `heading_hold` | −5.0 | Essential | −0.89 |
| 1.17 | `straight_line_bias` | +4.0 | Optional | +0.58 |
| 1.18 | `segment_position_goal` | +2.0 | Drop | +0.08 |
| 1.19 | `position_progress` | +0.5 | Drop | −0.17 |
| 1.20 | `position_stall` | −1.0 | Optional | −0.002 |
| 2.1 | `fall` | −250 | Essential | – |
| 2.2 | `alive` | +0.5 | Optional | +0.46 |
| 2.3 | `lin_vel_z` | −2.0 | Keep | −0.16 |
| 2.4 | `ang_vel_xy` | −0.05 | Keep | −0.20 |
| 2.5 | `flat_orientation` | −2.5 | Essential | −0.08 |
| 2.6 | `base_height` | −15.0 | Keep | −0.21 |
| 2.7 | `joint_deviation_hip` | −0.4 | Keep | −0.09 |
| 2.8 | `joint_pos_penalty` | −0.5 | Optional | −0.09 |
| 2.9 | `stand_still` | −0.5 | Drop | −0.004 |
| 2.10 | `no_command_motion` | −0.005 | Keep | −0.04 |
| 3.1 | `action_rate` | −0.06 | Essential | −0.37 |
| 3.2 | `smoothness` | −0.03 | Keep | −0.32 |
| 3.3 | `wheel_action_rate` | −0.0075 | Keep | −0.08 |
| 3.4 | `wheel_action_smoothness` | −0.00375 | Keep | −0.10 |
| 3.5 | `cost_of_transport` | −0.4 | Keep | −0.26 |
| 3.6 | `joint_torques` | −2e-5 | Optional | −0.035 |
| 3.7 | `ground_reaction_force_moving` | −2e-5 | Optional | −0.09 |
| 4.1 | `wheel_air_dwell` | −1.0 | Essential | −0.04 |
| 4.2 | `wheel_contact_cycles` | −0.005 | Keep | −0.04 |
| 4.3 | `soft_landing` | −0.006 | Keep | −0.68 |
| 4.4 | `touchdown_slip` | −0.02 | Optional | −0.07 |
| 4.5 | `neighbor_swing` | −0.5 | Keep | −0.40 |
| 4.6 | `coordinated_stroke` | +5.0 | Keep | +0.14 |
| 4.7 | `stride_air_time` | +1.0 | Keep | +0.31 |
| 4.8 | `leg_utility_swing` | +0.5 | Drop | +0.04 |
| 4.9 | `diagonal_stroke` | +0.4 | Drop | +0.014 |
| 4.10 | `stance_leg_push` | +0.6 | Drop | +0.019 |
| 5.1 | `self_collision` | −1.0 | Essential | −0.003 |
| 5.2 | `self_collision_barrier` | −2.0 | Keep | −0.002 |
| 5.3 | `stance_width` | −1.0 | Keep | −0.07 |
| 5.4 | `knee_clearance` | −3.0 | Keep | −0.005 |
| 5.5 | `joint_stop_proximity` | −5.0 | Keep | −0.07 |
| 5.6 | `calf_overspeed` | −2.0 | Keep | −0.02 |
| 5.7 | `hip_thigh_overspeed` | −2.0 | Optional | 0.000 |
| 5.8 | `hip_excess` | −2.0 | Keep | −0.11 |
| 6.1 | `tip_margin_lateral` | −3.0 | Keep | −0.09 |
| 6.2 | `tip_margin_longitudinal` | −1.5 | Optional | −0.05 |
| 6.3 | `cg_band_violation` | −1.0 | Keep | −0.012 |
| 6.4 | `friction_use` | −0.5 | Keep | −0.22 |
| 6.5 | `load_transfer` | −1.0 | Optional | −0.14 |
| 6.6 | `cg_band_inside` | +0.5 | Drop | +0.39 |
| 7.1 | `thigh_calf_hold` | −0.5 | Essential | −1.26 |
| 7.2 | `wheel_fore_aft_range` | −0.25 (−0.6 last) | Keep, weigh carefully | −0.39 |
| 7.3 | `wheelbase_min` | −0.25 (−0.6 last) | Optional | −0.41 |
| 7.4 | `touchdown_impact` | −0.5 | Optional | −0.03 |
| 7.5 | `base_height_standing` | −0.5 | Drop | −0.009 |

Counts: 12 Essential, 27 Keep (including `off_direction` only with `directional_progress`), 17 Optional, 10 Drop.

### 9.2 Recommended set for a fresh start (39 terms), with the weights to use

All weights are the tested values above unless marked.

| Group | Terms (weight) |
|---|---|
| Tracking | `track_lin_vel_x` (+1.0), `low_speed_linear` (+4.0), `speed_beyond_rolling` (+2.0), `track_lin_vel_x_filtered` (+0.5), `track_lin_vel_y` (+1.5), `track_ang_vel_z_lin` (+3.0), `heading_hold` (−5.0), `com_forward_progress` (+2.0), `com_off_direction` (−0.5) |
| Upright and posture | `fall` (−250), `lin_vel_z` (−2.0), `ang_vel_xy` (−0.05), `flat_orientation` (−2.5), `base_height` (−15.0), `joint_deviation_hip` (−0.4), `thigh_calf_hold` (−0.5), `no_command_motion` (−0.005) |
| Smoothness and energy | `action_rate` (−0.06), `smoothness` (−0.03), `wheel_action_rate` (−0.0075), `wheel_action_smoothness` (−0.00375), `cost_of_transport` (−0.4; consider adding it after the first few thousand iterations) |
| Wheels and gait | `wheel_air_dwell` (−1.0), `wheel_contact_cycles` (−0.005), `soft_landing` (−0.006), `neighbor_swing` (−0.5), `coordinated_stroke` (+5.0), `stride_air_time` (+1.0) |
| Safety | `self_collision` (−1.0), `self_collision_barrier` (−2.0), `stance_width` (−1.0), `knee_clearance` (−3.0), `joint_stop_proximity` (−5.0), `calf_overspeed` (−2.0), `hip_excess` (−2.0) |
| CG | `cg_band_violation` (−1.0), `tip_margin_lateral` (−3.0), `friction_use` (−0.5) |
| Stability ask | `wheel_fore_aft_range`: start at the tested −0.25 (or weaker), raise only once speed is stable |

To go smaller, drop first: `track_lin_vel_x_filtered`, `speed_beyond_rolling` (only if top speed does not matter),
`friction_use`, `wheel_contact_cycles`, and `cost_of_transport` (add it back once the gait is learned).

### 9.3 Redundancies: which one of each group to keep

| Purpose | Terms doing it | Keep |
|---|---|---|
| Forward speed | 12 | `track_lin_vel_x` + `low_speed_linear` + `com_forward_progress` (+ `speed_beyond_rolling`) |
| Smoothed speed for strides | 2 | `track_lin_vel_x_filtered` |
| Sideways | 2 | `track_lin_vel_y` |
| Turning | 2 | `track_ang_vel_z_lin` |
| Drift / heading | 2 | `heading_hold` |
| Progress pair | 2 pairs | `com_forward_progress` + `com_off_direction` |
| Posture | 4 | `joint_deviation_hip` + `thigh_calf_hold` |
| Landing impact | 3 | `soft_landing` |
| Tipping sideways | 2 | `tip_margin_lateral` |
| Wheel spacing | 2 | `wheel_fore_aft_range` |

### 9.4 Three lessons the runs taught

1. **Weigh every penalty against the speed rewards.** The forward-speed terms together pay about 6–7 per
   episode-second (about 1.5 per step at speed). Any single penalty that can reach that size will win, and the robot
   will trade speed for it. That is exactly what the wheel-placement terms did at −1.0.
2. **Stroke terms only make sense once rolling works.** `coordinated_stroke`, `stride_air_time` and the relaxed
   smoothness/dwell gates are all keyed to commands above about 3–3.4 m/s, so early training learns to drive on its
   wheels first.
3. **Guard-rail penalties look useless in the logs because they work.** Do not drop `self_collision_barrier`,
   `knee_clearance`, `cg_band_violation` or `hip_excess` because their shares are near zero.

### 9.5 Printing the live list yourself (CPU only)

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -c "
import inspect
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_scratch_env_cfg as f
for k, v in f().rewards.items():
    print(k, v.weight, v.func.__name__, inspect.getsourcefile(v.func), inspect.getsourcelines(v.func)[1], v.params)"
```
