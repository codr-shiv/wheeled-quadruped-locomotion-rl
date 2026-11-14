# CG-aware policy: final implementation plan

**Status:** plan only, written 2026-11-14. Nothing here is implemented yet.

**Audience:** a teammate running a fresh AI coding session. Every file, number, reward term and command needed is in this document. Read sections 0–3 before writing any code.

**Starting point:** our best policy, iteration 11,400. It is `models/final_weights.pt` (full checkpoint) and `models/final.pt` (exported). We continue training from it; there is no retrain.

**Idea in one paragraph (from the professor meeting):**
- Stability at speed is about the whole robot's **centre of gravity (CG)**: where it sits over the wheels, how high it is, and how hard the turn pulls on it. "Whole robot" means body, legs in their current pose, and payload together.
- Give the policy everything about the CG that can be **computed exactly** from the sensors (a fixed physics module).
- **Learn** the rest with a predictor that looks at 1 s of history.
- Reward the policy for keeping the CG height inside a speed- and turn-dependent band, banking into turns, and keeping a tipping margin.
- Clip hip abduction to half its range.
- Stop penalising legs for being close; only stop them actually touching.

---

## 0. Hard rules (read first, never break)

1. **Never change the URDF/MJCF or any physical constraint:** masses, inertias, actuator limits, torque–speed curves, PD gains (Kp 40 / Kd 1 legs, Kd 0.5 wheels), action scales (hip 0.125, thigh/calf 0.25 rad, wheel 5.0 rad/s), joint limits, wheel speed limits. Domain randomisation that already exists stays as it is.
2. **Policy contract:**
   - Input: `history_size` × 60-d frames, term-major, oldest first. It is 50 frames now, and `deploy.yaml` says so.
   - Output: 16-d, interleaved `[FL_hip, FL_thigh, FL_calf, FL_wheel, FR_…, RL_…, RR_…]`.
   - The 60-d frame terms and their order are fixed:

     | Cols | Term | Note |
     |---|---|---|
     | 0:3 | command | |
     | 3:6 | gyro | ×0.25 |
     | 6:9 | projected gravity | |
     | 9:25 | joint_pos | minus default; wheel slots 3/7/11/15 carry the heading error, see 2.3 |
     | 25:41 | joint_vel | ×0.05 |
     | 41:57 | last action | raw |
     | 57:60 | pose command | |

   - The history length is the only thing we may tune.
   - **Everything new in this plan is computed inside the network from that input.** No new sensor and no new observation term reaches the actor.
3. **Only the actor's own input is allowed at deploy.** Privileged simulator values (true CG, contact forces, friction, terrain) may only be used as:
   - training labels for the predictor;
   - critic inputs;
   - reward inputs.
4. **50 Hz control** (decimation 4, sim dt 0.005). Do not change it. The friend's 100 Hz version is illegal.
5. **Git:**
   - Work on a new branch `cg_predictor`, cut from `upcomming_leaderboard`.
   - Commit after each step with author `team-8914`.
   - Never push without asking, never add a public remote, never publish.
   - Keep personal names out of code, commits and docs.
6. **GPU queue rule:**
   - Never stop another job on the GPU.
   - If `nvidia-smi` shows a python job, wait.
   - Run CPU tests with `OMP_NUM_THREADS=1`.
7. Python environment: `/home/robotics/miniconda3/envs/dhav/bin/python` (conda env `dhav`). Tests use stdlib `unittest` (no pytest). Run them as:
   ```bash
   PYTHONPATH=. python -m unittest tests.<module> -v
   ```

---

## 1. Robot facts this plan uses (measured from the MJCF, default stance)

| Quantity | Value |
|---|---|
| Total mass (no payload) | 22.91 kg (base body 8.08 kg; per leg: hip 0.954, thigh 1.456, calf 0.737, wheel 0.562 kg) |
| CG height above ground, default stance | 0.354 m (base origin at 0.440 m); CG x = −0.031 m (behind the base origin) |
| Track (left–right wheel distance) / wheelbase | 0.395 m / 0.537 m |
| Wheel radius | 0.086 m (wheel disc half-width 0.027 m); calf capsules radius 0.015 m |
| Leg chain (body offsets) | base→hip (±0.2235, ±0.0535, 0); hip→thigh (0, ±0.0982, 0); thigh→calf (0, 0, −0.25); calf→wheel (0, ±0.046, −0.2209). Joint axes: hip about x, thigh and calf about y. |
| Hip limit | ±0.8378 rad (48°) → **professor's clip ±θ/2 = ±0.419 rad (24°)** |
| Thigh / calf limits | thigh −1.7169…2.5758; calf −2.80…−0.86 |
| Torque limits | hip, thigh 40 N·m (no-load 19.03 rad/s); calf 80 N·m (no-load 9.516 rad/s); wheel 14 N·m (no-load 45 rad/s). DC-motor line: motoring torque = sat·(1 − \|dq\|/v_nl), braking = sat·(1 + \|dq\|/v_nl), capped at sat. |
| Wheel rolling ceiling | about 3.44 m/s. Above it only leg strokes add speed. |

**Crouch levels** (thigh +0.5·s, calf −1.0·s from default; wheels on the ground):

| crouch s | base z | CG height | knee-joint height | wheelbase |
|---|---|---|---|---|
| −0.3 | 0.483 | 0.386 | 0.263 | 0.547 |
| 0.0 | 0.440 | 0.354 | 0.241 | 0.537 |
| +0.3 | 0.392 | 0.318 | 0.218 | 0.524 |
| +0.6 | 0.337 | 0.276 | 0.191 | 0.510 |
| +0.9 | 0.276 | 0.230 | 0.162 | 0.495 |
| +1.2 | 0.210 | 0.181 | 0.131 | 0.478 |

The knee geometry is about 3 cm below the knee joint. The knee clearance radius used in training is 8 cm.

**Static tipping limit (no bank)**: tipping starts when a_lat · h > g · (track/2 − y_cg).

| Payload | Max lateral accel | Max yaw rate at 6 m/s | at 9 m/s |
|---|---|---|---|
| 0 kg | 5.5 m/s² | 0.91 rad/s | 0.61 |
| 10 kg centred (mount height assumed) | 5.0 | 0.84 | 0.56 |
| 10 kg, +7 cm y, +14 cm z | 4.0 | 0.67 | 0.45 |

**Banking is the strongest lever.** A 0.25 rad bank raises the 0 kg limit to about **9.3 m/s²**. Crouching to CG 0.30 m only gives 6.5.

**Where 11,400 stands** (MuJoCo checker, xTerra driver):

| Measure | Value |
|---|---|
| 10 m/s command, 0 kg / 10 kg | 5.90 / 5.41 m/s |
| Falls / knee contacts | 0 / 0 |
| Deploy clamps | vx 7.4, wz `min(2.5, max(0.3, 3.0/|vx|))` |

From the last fine-tune (checkpoint 12,200):
- the ±2 rad/s spot turn is fine (yaw ratio 1.02 / 0.85);
- turning at 6 m/s with an off-centre payload is weak (yaw ratio 0.42);
- one turn test tilted **41°**.

This plan targets that weakness.

---

## 2. What the policy can know, and from where

### 2.1 Sensors (actor)

| Sensor | Status |
|---|---|
| Gyro (3), projected gravity (3, from the IMU orientation), joint encoders (pos, vel), last action | In the frame |
| Accelerometer | In the MJCF, but **not** in the frame. Adding it breaks the contract: do not add. |
| Magnetometer | Not in the MJCF and not in the frame |

A magnetometer gives compass heading, **not CG**. Even with a 9-axis IMU on the robot, the CG still has to be computed or learned as below.

### 2.2 Layer A: fixed physics module (computed exactly, no learning, inside `final.pt`)

All from the 60-d frames, so it is identical in training and at deploy. Computed **per frame for all 50 frames**: the predictor reads the whole sequence, and the head reads the newest frame. First undo the obs scaling: gyro ÷0.25, joint_vel ÷0.05, and joint_pos is already relative to default.

| Feature | Dims | Formula | Norm |
|---|---|---|---|
| Leg torque estimate τ̂ | 12 | `Kp·(s_j·a_j − jp_rel_j) − Kd·dq_j`, then clipped by the DC-motor line at that dq. Kp 40, Kd 1, s = 0.125/0.25/0.25. | ÷ effort (40/40/80) |
| Wheel torque estimate τ̂_w | 4 | `0.5·(5.0·a_w − dq_w)`, clipped by the motor line (14 N·m, 45 rad/s) | ÷14 |
| Wheel rim speed | 4 | `dq_w · 0.086` (m/s) | ÷10 |
| Wheel-hub positions in the base frame | 12 | Forward kinematics of hip→thigh→calf→wheel (section 1 offsets) from leg joint_pos + default | ÷0.5 |
| Robot-only CG cg0(q) in the base frame | 3 | Σ m_i·p_i / Σ m_i over the 17 bodies using FK and each body's `body_ipos`. Payload excluded: that's the predictor's job. | ÷0.3 |
| Roll, pitch | 2 | From projected gravity g_b: roll = atan2(−g_y, −g_z), pitch = atan2(g_x, −g_z) (check signs against MuJoCo in the unit test) | rad |

That is **37 per frame**.

Notes:
- **Timing.** `last_action` in frame t is the action that was applied during (t−1, t]. The estimate is the torque at the end of that interval. That's good enough; the predictor learns the residual.
- **Wheel slots.** joint_pos wheel slots are **not wheel angles** (they hold the heading error). The physics module must ignore them. Wheel angle is not needed.
- **Encoder bias.** Joint encoders have per-episode bias domain randomisation (DR) in training. The estimates inherit it, which is correct, because hardware has bias too.
- **Hardware caveat.** The torque estimate assumes the real motor PD matches the given Kp/Kd. That's true by contract, but flag it in the model card.

### 2.3 Layer B: learned predictor P2 (new, 50 frames)

**Input:** 50 frames × (60 raw + 37 physics) = 97 channels, using the existing running-statistics normalisation.

**Outputs (physical units):**

| Output | Dims | Label in sim (true) | Loss |
|---|---|---|---|
| Body linear velocity (base frame) | 3 | `est_body_vel` (exists) | normalised MSE |
| Body horizontal acceleration a_x, a_y (yaw frame) | 2 | finite difference of root linear velocity over one control step, EMA α = 0.3 | normalised MSE |
| **CG residual** ΔCG = CG_true − cg0(q_true) (base frame) | 3 | `data.subtree_com[:, root_body]` rotated into the base frame minus the **same** FK cg0 code on true joint positions | Gaussian NLL (with log-var) |
| Payload mass Δm (kg above nominal) | 1 | `body_mass[base] − default_mass[base]` (signed; see `payload_system_privileged`) | Gaussian NLL |
| Wheel contact probability | 4 | `foot_contact` (exists) | BCE |
| Wheel normal force F_n | 4 | `wheels_ground_contact` net force (global frame) · ẑ_world. Sign check: standing Σ F_n ≈ M_sys·g. Normalise by M_sys·g/4. | MSE, masked when the wheel is in the air |
| Wheel friction force F_t, longitudinal and lateral | 8 | Same force, horizontal part, rotated into the base **yaw** frame | MSE, masked when in the air |
| Friction coefficient μ | 1 | `est_wheel_friction` (exists) | Gaussian NLL, weight 0.25 |

- Total: **26 outputs + 5 log-variances** (ΔCG ×3, Δm, μ) = **31 head inputs**.
- Predict the CG as a **residual on top of cg0(q)**. The leg part of the CG is exact geometry, so the network only has to learn the payload effect, which is slow-varying and easy.

### 2.4 Layer C: derived quantities (fixed formulas on A + B, inside `final.pt`)

| Quantity | Dims | Formula |
|---|---|---|
| Ground-frame velocity | 3 | rotate predicted v_body by roll/pitch (yaw-aligned horizontal frame) |
| Speed v | 1 | ‖v_ground,xy‖ |
| Centripetal accel a_c | 1 | v_x,ground · ω_z (gyro, unscaled) |
| Centrifugal force F_c | 1 | (M0 + Δm̂) · a_c, ÷ (M_sys·g) |
| Path curvature κ | 1 | ω_z / max(\|v\|, 0.3) (use curvature, not the radius: no division blow-up going straight) |
| Whole CG in base frame | 3 | cg0(q) + ΔĈG |
| Contact points in base frame | 12 (internal) | hub_i − 0.086·ĝ (wheel bottom along gravity) |
| CG height h_cg above the contact plane | 1 | −(CG − mean(contact points of wheels with p > 0.5; all four if none)) · ĝ, where ĝ = projected gravity (unit, points down) |
| CG horizontal position, gravity-aligned | 2 | relative to the support-polygon centre |
| Outer-edge distances d_left, d_right | 2 | gravity-aligned lateral distance from the CG to the left and right wheel-contact lines. Banking automatically shows up here: leaning in moves the CG inward. |
| Lateral tip ratio r_lat | 1 | a_c · h_cg / (g · d_outer), with d_outer = the edge on the outside of the turn. 0 = safe, 1 = tipping. |
| Longitudinal tip ratio r_lon | 1 | \|a_x\| · h_cg / (g · d_front or d_rear) |
| Contact count | 1 | Σ p_i |
| Load-transfer ratio LTR | 1 | (ΣF_n,left − ΣF_n,right) / ΣF_n |
| Friction use per wheel | 4 | ‖F_t,i‖ / (μ̂ · F_n,i + 1 N), clipped at 2 |

That is **20** values. These cover everything the professor listed:
- CG coordinates;
- ground-frame velocity;
- number of contacts;
- friction per wheel;
- centrifugal force;
- radius of curvature (as κ).

### 2.5 Old predictor P1 stays

11,400's head already reads P1's 20 values (velocity, trunk payload descriptor, contact, μ, plus 4 log-variances). **Keep P1 exactly as it is, still training on its own loss.** The 11,400 policy then sees the same inputs at step 0. P2 is a second, separate module.

---

## 3. Network after the change

```
obs (B, 50*60) ─┬─ newest 6 frames ── LSTM(128) ──────────────────────────────┐
                ├─ newest frame (60) ──────────────────────────────────────────┤
                ├─ 50 frames ── P1 (existing CNN) ── 20 (detached) ────────────┤
                ├─ 50 frames ── Layer A (fixed) ─ newest 37 ───────────────────┤── head MLP (512,256,128) ── 16
                │                       └─ 50×37 ─┐                            │
                └─ 50 frames ─────────────────────┴─ P2 (CNN) ── 31 (detached) ┤
                                          Layer C (fixed, on A+B) ── 20 ───────┘
head input = 128 + 60 + 20 + 37 + 31 + 20 = 296  (11,400 has 208)
```

- **Zero-initialised widening.** Columns 208…295 of `mlp.0.weight` start at **zero**, so the policy is identical at step 0. Extend `PredictorWindowRNNModel.load_state_dict` (`xterra_loco/mjlab/rl/predictor.py`), which already does this for the 20 P1 columns.
- **All new head inputs are detached.** PPO learns how to use them; only the supervised loss shapes P2, so a CG stays a CG and can be checked against MuJoCo.
- **P2 size:**
  - Conv1d stack over time: 97 → 96 → 96 → 64 channels, kernel 5, ELU, strides 1/2/2.
  - Then flatten and MLP (256, 128) → 26 means + 5 log-variances (log-variance clamp −6…4).
  - Start from the `TemporalPredictor` code; pass `frame_dim=97`.
- **Hip clip.** Clip hip actions to ±0.419/0.125 = **±3.35** (raw action units):
  - in the training env's action path (hip position action terms);
  - in the deploy wrapper output.

  Both must match. Do **not** touch the joint limit in the MJCF or `deploy.yaml` joint limits.

  **Pre-check:** measure 11,400's hip usage first (section 7, Phase 0). If more than 2 % of steps exceed 0.419 rad, ramp the clip from ±0.84 to ±0.419 rad over the first 1,000 fine-tune iterations instead of applying it at once.

---

## 4. Critic (privileged, true values)

Keep the existing critic inputs (414 + payload 8 + friction 1, as in Skate10P). Add true values for:

| Input | Dims |
|---|---|
| CG in base frame | 3 |
| h_cg | 1 |
| Band (h_lo, h_hi) for the current state (section 5) | 2 |
| r_lat, r_lon | 2 |
| LTR | 1 |
| F_n | 4 |
| F_t | 8 |
| a_c | 1 |

That is **22** more. Use `WideningMLPModel` (`rl/estimator.py`, `zero_input_cols`) so the loaded critic starts unchanged.

---

## 5. The CG band (the professor's "two curves")

The band is the professor's upper and lower curve on CG height, for turns and for straight-line running.

**Interface:** new file `xterra_loco/mjlab/tasks/velocity/mdp/cg_band.py`.

```python
def cg_band(v_head: Tensor, wz: Tensor, cfg) -> tuple[Tensor, Tensor]:
    """CG height band (h_lo, h_hi) in metres above the wheel-contact plane.
    v_head = forward speed along the heading (m/s), wz = yaw rate (rad/s); both TRUE values.
    Symmetric in wz (mirror) -> use |wz|."""
```

**Source 1, `cfg.band_source = "table"` (the user's curves; preferred):**
- The user is deriving the upper and lower curves as functions of v and ω_z.
- Store them as `config/dhav1w/cg_band.npz`:
  - `v` grid (0…10 m/s), `wz` grid (0…4 rad/s, absolute);
  - `h_lo[v, wz]`, `h_hi[v, wz]`.
- Bilinear interpolation, clamped at the grid edges.
- Unit test: interpolation at grid nodes returns the stored values.

**Source 2, `"analytic"` (fallback until the table exists):**
```
a_lat  = |v_head * wz|
h_hi_t = (track/2 - |y_cg| - 0.03) * g / (k_s * a_lat + 1e-3)      # lateral tipping with safety factor k_s = 1.5
h_hi_l = (0.27 - 0.03) * g / (k_s * |a_x| + 1e-3)                  # straight line: braking / accelerating
h_hi   = clamp(min(h_hi_t, h_hi_l), 0.25, 0.50)
h_lo   = 0.25                                                       # knee clearance + 10 cm obstacles (crouch ~0.9)
```

Example values (0 kg, y_cg = 0, a_x = 0):

| Situation | h_hi |
|---|---|
| Standing | 0.50 |
| 6 m/s at 0.5 rad/s | 0.365 |
| 9 m/s at 0.45 rad/s | 0.27 |

- The table should replace this as soon as it exists.
- Log which source is in use as `CG/band_source` (0 analytic, 1 table).

---

## 6. Rewards: the complete list

**General rules:**
- **Reward inputs are always TRUE simulator values**, never the predictions.
- Weights below are multiplied by the env step dt by the reward manager, as for all existing terms.
- `ramp` = the new-term weight multiplier: 0 → 1, linear over the first 500 fine-tune iterations (section 7, Phase 3). This avoids a policy shock.

### 6.1 New terms (file `mdp/cg_rewards.py`, values in a new `CgCfg` in `twofold_curriculum_cfg.py`)

Each term gets an on/off flag.

| # | Term | Formula (true values) | Weight | Why |
|---|---|---|---|---|
| N1 | `cg_band_inside` (**constant**) | `sigmoid((h_cg − h_lo)/0.01) · sigmoid((h_hi − h_cg)/0.01)`, only when \|cmd\| > 0.3 | **+0.5** × ramp | Professor point 6 (constant variant): a steady bonus for being in the golden range |
| N2 | `cg_band_violation` (**proportional**) | `−(clamp((h_lo − h_cg)/0.05, 0, 2)² + clamp((h_cg − h_hi)/0.05, 0, 2)²)` | **1.0** × ramp (term is negative) | Professor point 6 (proportional variant): pushes back harder the further out |
| N3 | `tip_margin_lateral` | `−(clamp((r_lat − 0.5)/0.5, 0, 2))²` | **3.0** × ramp | Physics safety: never trade the tipping margin for yaw. 0 below r = 0.5. |
| N4 | `tip_margin_longitudinal` | same with r_lon, threshold 0.5 | **1.5** × ramp | Straight-line upper curve (hard accel/brake pitch-over) |
| N5 | `load_transfer` | `−clamp((|LTR| − 0.6)/0.4, 0, 1)`, LTR from true F_n, only when ≥ 3 wheels in contact or turning | **1.0** × ramp | The measured counterpart of N3 (includes dynamics) |
| N6 | `friction_use` | `−Σ_i clamp((‖F_t,i‖/(μ_i F_n,i + 1) − 0.8)/0.2, 0, 1)`, wheels in contact | **0.5** × ramp | Stop sliding out of turns |
| N7 | `self_collision_barrier` (**replaces** `self_collision_proximity`) | For the 6 lower-leg pairs (knee → wheel-centre segments, `seg_seg_dist` in `finetune10.py`): `−Σ clamp((d_safe − d)/0.03, 0, 2)²`. d_safe = **0.19 m** for same-side front/rear pairs (wheels in the same plane: 2 × 0.086 + 0.02) and **0.10 m** for left/right and diagonal pairs (disc half-widths 2 × 0.027 + capsule radii + margin). | **2.0** | Professor points 8/11: close is fine; only near-contact costs. The old term charged anything under 0.20 m, including left/right legs that are nowhere near touching. |
| N8 | `coordinated_bank` | Existing `flat_orientation` term (`orientation_command_lean`) with roll target `−atan(k·v·ω/g)`. Change **lean_k 0.6 → 0.9** (ramped over 1,000 its) and **lean_max 0.25 → 0.30 rad**. | −2.5 (as now) | Professor point 4. k = 1 is a perfectly coordinated turn. A 0.30 rad bank on a 0.395 m track is a 0.12 m left/right height difference, well within the crouch range. |
| N9 | Hip clip | Action clip ±3.35 (section 3), not a reward | — | Professor point 8 |

**Constant vs proportional (professor point 6):** do both, in this order.
1. The **main run** has N1 + N2 on together.
2. **Ablation** (only if GPU time allows): from the same post-warm-up checkpoint, 1,000 iterations each of (a) N1 only and (b) N2 only. Compare the checker battery (section 8).
3. Keep the winner. Change one thing at a time.

**"Knees follow the CG" (professor point 5)** is emergent:
- The policy sees CG, F_c, κ, the tip ratio and the band in its inputs.
- It is rewarded on N1–N5.
- Its only way to move the CG is the thigh and calf, which are left free (section 6.2).

No separate knee reward is needed.

### 6.2 Changes to existing terms

| Term | Now | Change | Why |
|---|---|---|---|
| `self_collision_proximity` | −2.0, min 0.20 m all pairs | **remove**, replaced by N7 | Professor points 8/11 |
| `stance_width` | −1.0, near 0.30, far 0.55, band 0.10 | **near 0.22, band 0.05** (far unchanged) | Allow a narrower track. Run 3's roll-over from closed-in legs is now guarded by N3/N5. |
| `joint_pos_penalty` | −0.5 on hip + thigh + calf (agility-relaxed) | **hips only** while moving. `stand_still` (−0.5, all joints) keeps the standing pose. | Professor point 9: thigh and calf are free. The zero-command pose must still equal `default_joint_pos` for the hardware dash start. |
| `base_height` | −15, tracks the pose command (nominal 0.44049) | Multiply by `1 − 0.7·ramp01(|cmd_vx|; 1.0, 3.0)`: full weight below 1 m/s, 0.3× above 3 m/s | Above 3 m/s the CG band (N1/N2) decides height, not a fixed 0.44 m |
| `actuator_saturation` | off (0.0) | keep off | It lowered effort without redistributing it, and top speed fell 5.95 → 5.46 |
| `heading_hold` (`heading_hold_all`) | −2.5 | keep | |
| Everything else | — | keep exactly (6.3) | These produced 11,400 |

### 6.3 Every existing term that stays (as in the 11,400 run, task `…-TwoFold-Skate10P`)

Weights and parameters are as built by `dhav1w_highspeed_twofold_skate10p_env_cfg()`. Re-dump them before starting and diff against this list.

**Tracking**

| Term | Weight | Function | Notes |
|---|---|---|---|
| track_lin_vel_x | +1.0 | `track_lin_vel_x_percmd_exp` | k 0.25, std 0.1…2.5 |
| track_lin_vel_x_lin | +0.3 | `track_lin_vel_x_lin_percmd` | |
| track_lin_vel_x_filtered | +0.5 | `track_lin_vel_x_filtered` | α 0.1 |
| track_lin_vel_y | +1.5 | `track_lin_vel_y_percmd_exp` | k 0.4, std 0.3…0.5 |
| track_lin_vel_y_lin | +1.2 | `track_lin_vel_y_lin` | scale 2.5 |
| track_avg_lin_vel_xy | +0.5 | `track_avg_lin_vel_xy_percmd_exp_segmented` | window 1 s |
| track_ang_vel_z | +1.5 | `track_ang_vel_z_percmd_exp` | k 0.4, std 0.3…0.8 |
| track_ang_vel_z_lin | +3.0 | `track_ang_vel_z_lin` | |
| low_speed_precision | +0.5 | | σ 0.15, ≤ 3 m/s |
| low_speed_linear | +4.0 | | scale_k 0.3, max 10 |

**Progress and speed**

| Term | Weight | Notes |
|---|---|---|
| directional_progress | +1.0 | segmented, capped to command, max rate 10 |
| off_direction | −0.5 | |
| com_forward_progress | +1.0 | |
| com_off_direction | −0.5 | |
| segment_position_goal | +2.0 | t_r 2, σ 1, e_max 5 |
| position_stall | −1.0 | |
| position_progress | +0.5 | |
| speed_beyond_rolling | +2.0 | v_roll 3.2 |
| straight_line_bias | +1.5 | τ 0.5 s, ramp 2.5…3.5 |
| heading_hold | −2.5 | `heading_hold_all`, gate 0.1…0.5, clip 0.5 |

**Gait / skating**

| Term | Weight | Notes |
|---|---|---|
| leg_utility_swing | +0.5 | |
| neighbor_swing | −0.5 | |
| diagonal_stroke | +0.2 | gate 3.0…3.6 |
| stance_leg_push | +0.3 | |
| coordinated_stroke | +5.0 | cmd ramp 3.4…4.0 |
| stride_air_time | +0.25 | 0.1…0.3 s, gate 3.0…3.6 |
| touchdown_slip | −0.02 | |
| wheel_air_dwell | −1.0 | speed-gated, stall relax |
| wheel_contact_cycles | −0.005 | |
| soft_landing | −0.002 | |

**Posture and stability**

| Term | Weight | Notes |
|---|---|---|
| flat_orientation | −2.5 | → N8 |
| base_height | −15 | → speed gate, 6.2 |
| lin_vel_z | −2.0 | |
| ang_vel_xy | −0.05 | speed-scaled k 3, 2…5 m/s |
| joint_deviation_hip | −0.4 | speed-gated |
| joint_pos_penalty | −0.5 | → hips only, 6.2 |
| stand_still | −0.5 | |
| no_command_motion | −0.005 | |
| stance_width | −1.0 | → 6.2 |
| knee_clearance | −3.0 | radius 0.08, knee offset 0.03, ray-cast `knee_terrain` |

**Effort and smoothness**

| Term | Weight | Notes |
|---|---|---|
| joint_torques | −2e-5 | |
| action_rate | −0.06 | speed-relaxed, legs |
| smoothness | −0.03 | speed-relaxed, legs |
| wheel_action_rate | −0.0075 | |
| wheel_action_smoothness | −0.00375 | |
| ground_reaction_force_moving | −2e-5 | |
| cost_of_transport | −0.4 | phased |
| joint_stop_proximity | −5.0 | margin 0.1 |
| hip_thigh_overspeed | −2.0 | > 0.9 no-load |
| calf_overspeed | −2.0 | > 0.9 no-load |

**Safety**

| Term | Weight |
|---|---|
| alive | +0.5 |
| fall | −250 |
| self_collision (count) | −1.0 |

**Terminations (unchanged):**
- time_out;
- base_contact (trunk touches the ground);
- bad_root_state (ang vel 20, lin vel 14);
- fell_over (70°);
- nonfinite_obs;
- **knee_contact** (thigh, knee or upper shin on the ground = fall).

Do not add a tip-ratio termination. The 70° fall already covers it, and a soft margin (N3) teaches better.

### 6.4 Reward-budget check (lesson from the last runs)

Lateral and yaw tracking dominated the budget while the speed terms were small.
- After the first 100 fine-tune iterations, read `Episode_Reward/*` in TensorBoard.
- **The new terms N1–N7 together should be about 10–20 % of the absolute reward per episode.**
- If they exceed 25 %, halve N2/N3/N5.
- If they are below 5 % after the ramp, double N1/N3.
- Change one weight at a time and note it in the run log.

---

## 7. Training procedure (continue from 11,400)

### Phase 0: build and verify (CPU, no GPU needed)

1. **Branch:**
   ```bash
   git switch upcomming_leaderboard && git switch -c cg_predictor
   ```
2. **Seed run folder** (the resume needs the run layout). **Already prepared (2026-11-14):** `logs/him_rsl_rl/mjlab/overnight/highspeed/2026-11-15_00-00-00_cg_seed/` holds:
   - `model_11400.pt`, a copy of `models/final_weights.pt`. It is a full checkpoint (actor, critic, optimizer, predictor optimizer, iteration 11,400, curriculum state).
   - `params/agent.yaml`, `params/env.yaml`, `params/deploy.yaml` and `params/deploy_model_11400.yaml`.

   If `logs/` has been wiped, rebuild it from `models/` (`final_weights.pt`, `agent.yaml`, `env.yaml`, `deploy.yaml`). Point `train_cg.sh` at `SEED_RUN=2026-11-15_00-00-00_cg_seed`, `--checkpoint model_11400.pt`.
3. **Write the code** (section 9 lists the files).
4. **Unit tests** (`tests/test_cg.py`; all must pass):
   1. FK hubs vs MuJoCo `xpos` of the wheel bodies over 200 random joint configs: < 1 mm.
   2. cg0(q) vs `subtree_com[base]` of the pristine model: < 1 mm.
   3. Torque estimate vs MuJoCo `qfrc_actuator`, using one recorded 5 s rollout of `models/final.pt` in the xTerra driver: median error < 1.5 N·m legs, < 0.5 N·m wheels.
   4. Loading 11,400 into the new model: actions identical (atol 1e-5) for random 50-frame inputs with heading slots zeroed.
   5. **Mirror consistency:** `layerA(mirror(x)) == mirror(layerA(x))`, and the same for layer C (section 7.1).
   6. TorchScript export equals eager (atol 1e-5).
   7. `cg_band` analytic values (section 5), table interpolation, and symmetry in wz.
   8. Hip clip: wrapper output hip actions stay within ±3.35.
   9. Contact-force label sign: a 1 s standing rollout gives Σ F_n ≈ M_sys·g ± 5 %.
   10. Each new reward returns finite, correctly signed values on hand-made states.
5. **Hip usage of 11,400** (decides the clip ramp, section 3):
   - Run the checker battery on `models/final.pt`.
   - Histogram |hip angle|; report the p99 and the fraction above 0.419 rad.
6. **50-iteration smoke run** (GPU, only when free):
   - Check there are no NaNs.
   - Check every new TensorBoard tag appears.
   - Check iteration time ≤ 1.3 × the old 7.2 s.

### Phase 1: P2 warm-up (policy, critic and P1 frozen; old rewards)

```bash
MODE=warmup ITERS=600 scripts/train_cg.sh
```
- `XTERRA_PREDICTOR_WARMUP=600`.
- Resume with `XTERRA_RESUME_FRESH_OPTIMIZER=1`, which **carries Adam moments over by parameter name**. Never start a fresh Adam on the policy: last time that took the policy from 5.9 to 0.7 m/s in one update.
- **Hold the curriculum** during the warm-up: no cap changes. Check that `Curriculum/*` stays flat; if it moves, add an env flag that skips the curriculum decision while warming up.
- New rewards off (ramp = 0).
- Data comes from 11,400's own behaviour plus the full DR (payload −1…+12 kg, COM band, friction 0.04–1.5, pushes), which is exactly the distribution the predictor will see.
- P2: Adam lr 1e-3, 2 epochs × 4 minibatches per iteration, mirrored batch.
  - Target statistics: running average for the first updates, then EMA; output-scale floor 0.05. Without these the loss exploded to 240 last time.
- **Stop when all gates hold for 50 consecutive iterations** (minimum 300, maximum 1,000 iterations):

| Gate | Threshold |
|---|---|
| Velocity error | < 0.15 m/s |
| ΔCG xy error | < 1.5 cm |
| ΔCG z error | < 2 cm |
| h_cg error | < 1.5 cm |
| Δm error | < 1.0 kg |
| Contact accuracy | > 95 % |
| F_n error | < 15 % of M·g/4 |
| μ error | < 0.15 |

- Then run `skate10_probe.py check` on the last checkpoint. It must report P2's CG and velocity error vs MuJoCo truth (in the xTerra driver) close to the training numbers. If MuJoCo is much worse, fix that before going on.

### Phase 2: critic warm-up (policy frozen; new rewards on at full weight)

```bash
MODE=critic ITERS=150 scripts/train_cg.sh
```
- New env flag `XTERRA_CRITIC_ONLY=150`: set `p.grad = None` for every actor parameter (except P1/P2) before `optimizer.step()`. Adam skips parameters with no gradient, so the actor's moments stay untouched.
- The value function learns the new reward scale before the policy moves.
- **Gate:** `Loss/value_function` back within 1.5× of its Phase-1 level.

### Phase 3: joint fine-tune

```bash
MODE=finetune ITERS=3000 LOAD_RUN=<phase-2 run> scripts/train_cg.sh
```
- Plain resume: optimizer, learning rate (about 7.6e-5, settled) and the predictor optimizer all come along.
- New-term ramp: 0 → 1 over 500 iterations; lean_k 0.6 → 0.9 over 1,000; hip clip ramp per Phase 0.
- P1 and P2 keep training every iteration on their supervised losses.
- Mirror augmentation on (rsl_rl Symmetry, `mdp/symmetry.py`; rules for the new quantities in 7.1).
- MuJoCo checker every 200 iterations (`skate10_probe.py watch`).
- Yaw curriculum:
  - Keep `yaw_up_rel` at **0.40**. 0.35 never passed; 0.50 let the cap run away to 4 rad/s while the turning error grew to 1.28.
  - **Extra gate:** the yaw cap may only grow if the true r_lat p95 of the top-band envs is < 0.7.
- Time: about 3,000 × 7–9 s ≈ 6–8 h at 4,096 envs. Check the GPU isn't throttling (section 10).

**Stop and roll back rules** (check every probe):

| Condition | Action |
|---|---|
| `speed_10cmd_10kg` < 5.1 (0.3 below 11,400's 5.41) for 2 checks in a row | Halve N2/N3/N5, resume from the best checkpoint |
| Any fall or knee contact in the battery for 2 checks in a row | Same |
| `turn_tilt_max_deg` not below 30° by +1,500 iterations | Raise N3 to 4.5 and lean_k to 1.0 (one at a time) |
| P2 errors grow by > 50 % vs end of Phase 1 | Lower P2's lr to 3e-4 |

### Phase 4: export and check

```bash
python scripts/export_cg.py <run>/model_N.pt
```
- Produces `final.pt`, a TorchScript of the whole graph: P1, A, P2, C, head and the deploy wrapper.
- The wrapper keeps:
  - forward clamp to the cap actually reached (≤ 10 m/s) with a 3 m/s² rise;
  - turn clamp `min(cap_yaw, max(0.3, 3.0/|vx|))` written into all history slots;
  - the heading-error integrator in the wheel slots (resets on the backfilled first frame);
  - **the hip clip**.
- **Put `deploy.yaml` (history_size 50) next to `final.pt`.** Without it the driver uses default gains and the policy collapses.
- `export_final.py --check` only knows 360/270/60-input policies and rejects a 3,000-input one. Use `skate10_probe.py check` plus the sim2sim driver instead, and mention this in `MODEL_CARD.md`.
- Pick the best checkpoint by the battery: 0 falls, 0 knee contacts, highest speed at 10 kg, turn tilt < 30°, yaw ratio at 6 m/s ≥ 0.8.
- Copy it to `models/final.pt` (+ `final_weights.pt`, `deploy.yaml`, `agent.yaml`) only after comparing against 11,400.

### 7.1 Mirror rules for the new quantities (left ↔ right)

| Quantity | Rule |
|---|---|
| Per-wheel and per-leg vectors (τ̂, τ̂_w, rim speed, contact p, F_n, F_t, friction use, hub positions) | Swap FL↔FR and RL↔RR |
| Hip torque, hub y, CG y, ΔCG y, a_y, v_y, F_t lateral, ω_z, a_c, F_c, κ, roll, LTR | Flip sign |
| x and z components, speeds, h_cg, Δm, μ, r_lat, r_lon, contact count, band | Unchanged |
| d_left ↔ d_right | Swap |

Add these to `mdp/symmetry.py` with a unit test that applying the mirror twice is the identity, plus the consistency test in Phase 0.

---

## 8. What to watch (TensorBoard `_important` + checker)

Mirror only these into `<run>/_important` (`scripts/tb_important.py`; add the new tags):

| Group | Tags | Want |
|---|---|---|
| Speed | `Probe/speed_10cmd_0kg`, `Probe/speed_10cmd_10kg`, `Probe/speed_10cmd_10kg_rough`, `Curriculum/twofold/cap_x` | ≥ 5.9 / 5.41 (11,400), rising |
| Safety | `Probe/falls`, `Probe/knee_contact_runs`, `Probe/knee_min_m`, `Probe/turn_tilt_max_deg` | 0, 0, > 0.08, **< 30°** |
| Turning | `Probe/yaw_ratio_*`, `Curriculum/twofold/cap_yaw` | ≥ 0.8 at 6 m/s incl. side payload |
| CG (new, true) | `CG/h_mean_fast` (\|cmd\| > 4), `CG/band_inside_frac`, `CG/r_lat_p95`, `CG/r_lon_p95`, `CG/ltr_p95`, `CG/bank_err_rad` | inside > 0.9, r_lat p95 < 0.7 |
| P2 accuracy | `Predictor2/vel_err_mps`, `cg_xy_err_cm`, `cg_z_err_cm`, `h_err_cm`, `mass_err_kg`, `contact_acc`, `fn_err_frac`, `mu_err` | Phase 1 gates |
| Legs | `Legs/hip_abs_p99_rad`, `Legs/min_pair_dist_same_side_m`, `Legs/min_pair_dist_cross_m`, `Episode_Reward/self_collision` | ≤ 0.419, > 0.19, > 0.10, ~0 |
| Budget | `Episode_Reward/cg_*`, `Episode_Reward/tip_*`, `Episode_Reward/track_*` | 6.4 |
| PPO | `Loss/value_function`, `Policy/std_legs`, `Policy/std_wheels`, `Loss/mirror` | stable |

**New checker metrics** to add to `scripts/skate10_probe.py`:
- `Probe/est_cg_h_err_cm`
- `Probe/est_cg_y_err_cm_side_payload`
- `Probe/r_lat_max_turns`
- `Probe/hip_abs_max_rad`
- `Probe/leg_min_dist_m`

---

## 9. Files to create or change

| File | What |
|---|---|
| `xterra_loco/mjlab/rl/cg_physics.py` (new) | Layer A (`PhysicsFeatures`: FK, cg0, torque, rim speed, tilt) and Layer C (`DerivedFeatures`). TorchScript-able; constants as buffers taken from the MJCF at build time. |
| `xterra_loco/mjlab/rl/predictor.py` | `CgPredictorWindowRNNModel` (P1 + A + P2 + C, head widening 208 → 296), `cg_predictor_loss`, `CgPredictorPPO` (P2 optimizer, warm-up, `XTERRA_CRITIC_ONLY`, P2 metrics) |
| `xterra_loco/mjlab/tasks/velocity/mdp/cg_labels.py` (new) | Label obs terms (`est_target2` group): accel, CG residual, Δm, F_n, F_t. Critic extras. |
| `xterra_loco/mjlab/tasks/velocity/mdp/cg_band.py` (new) | Section 5 |
| `xterra_loco/mjlab/tasks/velocity/mdp/cg_rewards.py` (new) | N1–N7 plus `base_height` speed gate; `cg_monitor` logging `CG/*` and `Legs/*` |
| `xterra_loco/mjlab/tasks/velocity/mdp/symmetry.py` | 7.1 rules |
| `config/dhav1w/twofold_curriculum_cfg.py` | `CgCfg`: all weights, flags, thresholds, ramps, band source, hip clip |
| `config/dhav1w/highspeed_twofold_env_cfg.py` | `apply_cg(cfg, cc)` + `dhav1w_highspeed_twofold_cg_env_cfg` (on top of Skate10P); hip action clip; 6.2 changes |
| `config/dhav1w/rl_cfg.py` | `dhav1w_cg_ppo_runner_cfg` (`CgPredictorPPO`, symmetry, critic widening) |
| `config/dhav1w/__init__.py` | Register `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG` |
| `scripts/train_cg.sh` (new) | Copy `scripts/train_skate10p.sh`; modes `warmup` / `critic` / `finetune`; seed run from Phase 0 |
| `scripts/export_cg.py` (new) | From `scripts/export_predictor.py`, plus the hip clip |
| `scripts/skate10_probe.py` | Choose exporter by `cg_predictor.*` weights; new metrics (section 8) |
| `scripts/tb_dashboard.py`, `scripts/tb_important.py` | New tags |
| `tests/test_cg.py` (new) | Phase 0 tests |
| `IMPLEMENTATION_GUIDE.md` | New section 20 summarising this plan as built |

Mechanisms that already exist and should be reused, not rewritten:

| Mechanism | Where |
|---|---|
| Adam remap on resume | `XTERRA_RESUME_FRESH_OPTIMIZER`, `runner._remap_optimizer` |
| Frozen-policy warm-up | `XTERRA_PREDICTOR_WARMUP` |
| Zero-column widening | `WideningMLPModel`, `PredictorWindowRNNModel.load_state_dict` |
| Predictor statistics | running average + floor |
| Knee clearance / termination | `finetune10.py` |
| Heading slots | `finetune10.py` |
| Probe | `skate10_probe.py` (exports exactly like submission, runs from a detached worktree) |
| Curriculum persistence across resume | `_xt_speed*` |

---

## 10. Practical notes and lessons (do not repeat these mistakes)

1. **One change at a time** where possible. The ramps and gates above exist so that each effect can be seen.
2. **Never a fresh Adam on the policy** when resuming. Always remap by name.
3. **`deploy.yaml` next to every exported `final.pt`.**
4. **Probe from a detached git worktree** (the probe already does this). A branch switch in the shared checkout mid-run changes the code under a running eval.
5. **Commands in the xTerra evaluator jump instantly** (no ramp), and it builds history from `deploy.yaml` `history_size`. The deploy wrapper's clamps are what make an instant 10 m/s command safe.
6. **GPU throttling.** At 97 °C the clock drops to 420 MHz and iterations take 11.8 s instead of 7.2 s. Check with:
   ```bash
   nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,power.limit --format=csv
   ```
   If it's throttling, set the 110 W limit. The setting is lost on reboot.
   ```bash
   sudo nvidia-smi -pl 110
   ```
7. **Don't trust training-env numbers alone.** The MuJoCo checker (xTerra's driver, physics and obs pipeline) is the judge. Every 200 iterations.
8. **Keep the best checkpoint by the battery, not by the last iteration.** Last time speed peaked at 10,800 and then declined.
9. **Contact-force frame.** mjlab's `ContactSensor` with `reduce="netforce"` returns the force in the **global** frame. Verify the sign once (Phase 0 test 9).
10. **Payload in sim** is applied by changing the base body's mass, COM and inertia (`pseudo_inertia`, `base_inertia` event). That's why the CG label must be `subtree_com` of the root (whole robot), not the base body's `ipos` (which is what P1's "COM" is).
11. **Things to tell the hardware team / model card:**
    - the torque estimate assumes Kp 40 / Kd 1 (legs) and Kd 0.5 (wheels) on the robot;
    - hip actions are clipped to ±24°;
    - turn rate is clamped by speed.
12. **Before the first GPU job:** check `nvidia-smi` for other python jobs (GPU queue rule). The previous fine-tune (`…_skate10p_ft2b`) was stopped and deleted on 2026-11-14; 11,400 is the only model kept.
13. **Old test fixtures:** `tests/test_skate10.py` and `tests/test_predictor.py` point some tests at run 14's `model_10100.pt`, which is no longer on disk. Those tests skip themselves. Point the new load test at `models/final_weights.pt`.

---

## 11. Done means

- [ ] All `tests/test_cg.py` pass, and the old `tests/test_predictor.py` / `tests/test_skate10.py` still pass.
- [ ] Phase 1 gates are met and confirmed in MuJoCo.
- [ ] Phase 3 best checkpoint vs 11,400 on the checker battery:
  - [ ] 0 falls and 0 knee contacts;
  - [ ] speed at 10 kg ≥ 5.41 m/s;
  - [ ] turn tilt < 30°;
  - [ ] yaw ratio ≥ 0.8 at 6 m/s including the side payload;
  - [ ] hip |angle| ≤ 0.419 rad;
  - [ ] `CG/band_inside_frac` > 0.9.
- [ ] `final.pt` + `deploy.yaml` + `final_weights.pt` + `agent.yaml` + `MODEL_CARD.md` exported from the same run, checked in the xTerra driver.
- [ ] Every step committed on `cg_predictor` (team-8914), nothing pushed without asking.
