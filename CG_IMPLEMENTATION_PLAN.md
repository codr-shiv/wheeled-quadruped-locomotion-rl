# CG-aware policy: final implementation plan

**Status:** plan only, written 2026-11-14. Nothing here is implemented yet.

**Audience:** a teammate running a fresh AI coding session. Every file, number, reward term and command needed is in this document. Read sections 0–3 before writing any code.

**Starting point:** our best policy, iteration 11,400. It is `models/final_weights.pt` (full checkpoint) and `models/final.pt` (exported). We continue training from it; there is no retrain.

**Idea in one paragraph (from the professor meeting):**
- Stability at speed is about the whole robot's **centre of gravity (CG)**: where it sits over the wheels, how high it is, and how hard the turn pulls on it. "Whole robot" means body, legs in their current pose, and payload together.
- **Physics first:** compute everything about the CG and the contacts that physics allows directly from the sensors: torques, wheel forces, mass, CG left/right and front/back, velocity by leg odometry. This is a fixed physics wrapper inside the network (section 2.2).
- **Learn** only what physics can't see (CG height, friction) and small corrections, with a predictor that looks at 1 s of history.
- Reward the policy for keeping the CG height under a **measured speed-vs-CG curve** (section 5: 120k GPU sims of 11,400), banking into turns, and keeping a tipping margin.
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

**Measured CG limits** (section 5; 92k turning sims + 566k obstacle crossings, braking excluded):
- Every turning fall is a roll-over, and the limit is set mainly by how hard the turn is.
- With the deploy turn cap (≤ 3 m/s² lateral acceleration), the safe CG ceiling is about **0.48 m at every speed from 1 to 6.5 m/s**.
- 10 cm bars fell 1.6 % of the time, almost independent of CG.

---

## 2. What the policy can know, and from where

### 2.1 Sensors (actor)

| Sensor | Status |
|---|---|
| Gyro (3), projected gravity (3, from the IMU orientation), joint encoders (pos, vel), last action | In the frame |
| Accelerometer | In the MJCF, but **not** in the frame. Adding it breaks the contract: do not add. |
| Magnetometer | Not in the MJCF and not in the frame |

A magnetometer gives compass heading, **not CG**. Even with a 9-axis IMU on the robot, the CG still has to be computed or learned as below.

### 2.2 Principle: formulas in a wrapper where physics allows; a network only where it does not

Decided 2026-11-14:
- Everything physics can compute from the actor's own input is computed by **exact formulas in a fixed "physics wrapper"**: no learned weights, inside the model in training and in `final.pt`.
- A neural network (predictor P2) is used **only** for:
  - quantities physics cannot observe (**CG height**, **friction coefficient**);
  - a **learned correction (residual)** on formula values that the measurement below shows to be unreliable in some regime (high speed).
- P2 is **trained first, alone, until it is robust** (Phase 1, policy frozen). It then keeps training **with its own supervised loss and optimizer** while the actor trains (Phase 3). Its outputs are detached from the policy gradient.

**The wrapper must run in training as well as at deploy.** A policy trained on one set of inputs and deployed on another acts on inputs it never saw.

Every formula below was **implemented and measured against MuJoCo truth** on 2026-11-14:
- script `scripts/check_physics_wrapper.py`, class `PhysicsWrapper`, a working prototype to lift into `rl/cg_physics.py`;
- 87,040 env-steps of the 11,400 policy, flat ground, training command generator and payload randomisation;
- with and without the training observation noise.

### 2.3 The exact formulas (Layer A, physics wrapper)

**Notation.**
- Per frame, decoded from the actor obs (term-major, oldest first, 50 frames; terms command 3, gyro 3, gravity 3, joint_pos 16, joint_vel 16, action 16, pose 3).
- ω = gyro ÷ 0.25 (rad/s, base frame).
- ĝ = projected gravity (unit vector pointing down, base frame).
- q_j = q0_j + joint_pos_j for the 12 leg joints. The wheel slots of joint_pos hold the heading error and are ignored; wheel angle is never needed.
- q̇_j = joint_vel_j ÷ 0.05 for all 16 joints.
- a_j = raw action.
- Joint order everywhere: FL hip, thigh, calf, wheel, FR …, RL …, RR ….
- All constants come from the MJCF and `deploy.yaml`, read once at build time and stored as buffers.

**A1. Joint torque** (exact copy of the simulator's actuator):
```
legs  : τ_cmd = Kp (q0 + s·a − q) − Kd q̇          Kp 40, Kd 1, s = 0.125 hip, 0.25 thigh/calf
wheels: τ_cmd = Kd_w (5.0·a − q̇)                    Kd_w 0.5   (velocity-controlled)
DC-motor clip (mjlab dc_motor_clip):
  v* = v_lim (1 + τ_lim / τ_sat);   v̄ = clamp(q̇, −v*, v*)
  τ_hi = min(τ_sat (1 − v̄ / v_lim),  τ_lim);   τ_lo = max(τ_sat (−1 − v̄ / v_lim), −τ_lim)
  τ = clamp(τ_cmd, τ_lo, τ_hi)
  τ_sat = τ_lim = 40 hip/thigh, 80 calf, 14 wheel;  v_lim = 19.0315 hip/thigh, 9.51575 calf, 45 wheel
```
Measured vs MuJoCo `qfrc_actuator`:
- leg median 0.03 N·m (p90 0.8), wheel 0.01 (p90 0.12);
- with obs noise: 0.39 (p90 1.9) and 0.13.

**A2. Leg forward kinematics** (all body frames have identity orientation in the MJCF; joint axes hip x, thigh/calf/wheel y):
```
R1 = Rx(q_hip);  R2 = R1·Ry(q_thigh);  R3 = R2·Ry(q_calf)
o_hip = P_hip;  o_thigh = o_hip + R1 P_thigh;  o_calf = o_thigh + R2 P_calf;  o_wheel = o_calf + R3 P_wheel
axes: e_hip = x̂,  e_thigh = R1 ŷ,  e_calf = R2 ŷ,  n = e_wheel = R3 ŷ  (axle)
link COMs: com_k = o_k + R_k · ipos_k   (wheel ipos lies on the axle, so wheel spin does not move it)
P_hip = (±0.2235, ±0.0535, 0), P_thigh = (0, ±0.0982, 0), P_calf = (0, 0, −0.25), P_wheel = (0, ±0.046, −0.2209)
```
**A3. Contact point** (flat ground, normal = −ĝ):
```
d = normalize(ĝ − (ĝ·n) n);   c = o_wheel + r·d,   r = 0.086
```
**A4. Contact-point Jacobian** (columns per joint, base frame):
```
J_j = e_j × (c − o_j),   j ∈ {hip, thigh, calf, wheel}   (the wheel column uses the axle n and o_wheel)
```
**A5. Wheel contact force from leg statics** (the wheel joint makes it 4 equations for 3 unknowns):
```
passive_j = damping_j q̇_j + frictionloss_j tanh(q̇_j / 0.05)        damping 0.1 legs / 0.0339 wheel, frictionloss 0.2
τg_j      = Σ_{k ≥ j} e_j · ((com_k − o_j) × m_k g ĝ)               own-weight torque of the links below joint j
b_j       = τ_j − passive_j + τg_j
J F = −b  (J: 4×3, rows J_jᵀ)   →   F = −(JᵀJ + λI)⁻¹ Jᵀ b,  λ = 1e-3   (damped least squares)
F_n = −F·ĝ (normal, up);  F_t = F − F_n·(−ĝ) (horizontal), resolved along the heading and sideways
```
F is the ground force **on** the wheel, base frame. MuJoCo's `wheels_ground_contact` net force (world frame) is the **negative** of this: the sign was verified, and Σ F_n = m·g within 0.1 %.

Measured error:

| Speed | F_n median | F_n p90 | F_t median | Contact flag agreement |
|---|---|---|---|---|
| < 1 m/s | 3.2 N (5 % of m·g/4) | 7.8 N | 3.0 N | 95 % |
| 1–3 m/s | 4.0 N | 16 N | 5.0 N | 89 % |
| 3–5 m/s | 4.5 N | 18 N | 7.4 N | 85 % |
| **5–8 m/s** | **26 N (42 %)** | **157 N** | 23 N | **58 %** |

With obs noise: 4.7 / 5.2 / 5.6 / 26.6 N.

Above 5 m/s the statics assumption fails: fast leg strokes (leg inertia) and wheels that skate. **Needs a learned residual at speed** (2.4).

Possible improvement to try in Phase 0, keeping it only if it measures better: add the leg's inertial torque M_leg(q) q̈ + Coriolis, with q̈ from the 2-frame difference of q̇.

**A6. Contact flag:** c_i = sigmoid((F_n,i − 15 N) / 5 N). Number of contacts = Σ c_i.

**A7. Mass** (window): m̂ = mean over the 50 frames of Σ_i F_n,i / g.
- Per step: median error 1.3 kg (1.7 noisy), p90 4.6 kg, **bias −1.0 kg**.
- Add +1.0 kg, or let the residual learn it. The window mean removes most of the per-step scatter; Phase 0 measures the windowed error.

**A8. CG horizontal position = centre of pressure** (window):
```
p_cop = Σ F_n,i c_i / Σ F_n,i, projected on the plane ⟂ ĝ, then averaged over the window
```
Per step vs true CG: median 1.7 cm (3.8 noisy), p90 8–9 cm. Valid when accelerations average out.

**A9. Body velocity by leg odometry:** the ground point of a gripping wheel does not move.
```
v_i = −ω × c_i − Σ_j J_j q̇_j        (wheel spin included through J_wheel)
v   = Σ w_i v_i / Σ w_i,   w_i = clamp((F_n,i − 15) / 20, 0, 1)
spread = std_i(v_i)  (slip indicator)
```
Measured |v error|:

| Speed | Median | p90 |
|---|---|---|
| < 1 m/s | 0.01 m/s | 0.10 |
| 1–3 m/s | 0.03 | 0.29 |
| 3–5 m/s | 0.06 | 1.05 |
| **5–8 m/s** | **2.5** | — |

With obs noise: 0.12 / 0.14 / 0.21 / 2.5 m/s.

Above the wheel rolling ceiling (3.44 m/s) the wheels slide and skate, so "the ground point does not move" is false. **Velocity above about 3.5 m/s must come from the learned residual.**

**A10. CG height by moment balance** (exact for a rigid body without rotational acceleration):
```
Σ_i (c_i − CG) × F_i = 0  →  h = −Σ_i (x_i − x_cg) F_z,i / Σ_i F_x,i   (braking/accelerating)
                              h = −Σ_i (y_i − y_cg) F_z,i / Σ_i F_y,i   (turning)
```
Only defined when |Σ F_t| > 0.15 m·g. **Measured median error 12–16 cm (p90 about 35 cm)**: unusable on its own because of body pitch/roll acceleration and the force errors.
- Feed it to P2 as an input, with a validity flag.
- **CG height is the NN's job.**

**A11. Exact once v and m are known:**
- centripetal acceleration a_c = v_x·ω_z;
- centrifugal force F_c = m·a_c;
- path curvature κ = ω_z / max(|v|, 0.3);
- acceleration a_x, a_y = slope of v over the last 5 frames.

### 2.4 Decision per quantity (from the measurements)

| Quantity | Source | Why |
|---|---|---|
| Joint torques (16) | **Wrapper only** | Exact (0.03 N·m) |
| Leg kinematics, contact points, Jacobians, robot-only CG cg0(q) | **Wrapper only** | Exact geometry |
| Roll, pitch, yaw rate | **Wrapper only** | IMU |
| Centrifugal force, curvature, tip ratios (given v, m, CG) | **Wrapper only** | Exact formulas |
| Wheel contact forces F_n, F_t (12) | **Wrapper + NN residual** | 5–7 % error below 5 m/s, 42 % above |
| Contact flags (4) | **Wrapper + NN residual** (logit correction) | 58 % agreement above 5 m/s |
| Mass | **Wrapper (window) + NN residual** | −1 kg bias, scatter |
| CG horizontal (x, y) | **Wrapper (CoP window) + NN residual** | 2–4 cm |
| Body velocity (3) | **Wrapper (odometry) + NN residual** | Good below 3 m/s, wrong when skating |
| **CG height** | **NN** (gets A10 as an input) | Not observable from statics; A10 is 12–16 cm off |
| **Friction coefficient μ** | **NN** | Only visible during slip |

### 2.5 Layer A features given to the network (computed for all 50 frames)

**Per frame, 57 values:**

| Feature | Dims | Norm |
|---|---|---|
| τ (A1) | 16 | ÷ τ_lim |
| Wheel rim speed q̇_w·r | 4 | ÷ 10 |
| Wheel-hub positions o_wheel | 12 | ÷ 0.5 |
| cg0(q) | 3 | ÷ 0.3 |
| Roll, pitch | 2 | |
| F_n (4) + F_t heading/sideways (8) | 12 | ÷ (m0·g/4) |
| Contact flags | 4 | |
| Odometry velocity | 3 | ÷ 10 |
| Odometry spread | 1 | |

**Window, 7 values:**

| Feature | Dims | Norm |
|---|---|---|
| m̂ | 1 | ÷ 40 |
| CoP x, y | 2 | ÷ 0.3 |
| a_x, a_y | 2 | ÷ 10 |
| A10 height | 1 | |
| A10 validity | 1 | |

The head receives the newest frame's 57 plus the 7 window values. P2 receives all 50 frames × (60 raw + 57).

### 2.6 Layer B: predictor P2 (the only learned estimator; trained first)

**Input:** 50 × 117 channels, with running-statistics normalisation.

**Outputs (physical units):**

| Output | Dims | Label (true, from sim) | Loss |
|---|---|---|---|
| Velocity residual Δv | 3 | `root_link_lin_vel_b` − odometry (A9) | normalised MSE (Gaussian NLL on v_x) |
| Contact-force residual ΔF_n, ΔF_t | 12 | −(`wheels_ground_contact` force, rotated to base frame) − A5 | normalised MSE, masked when the wheel is in the air |
| Contact logit residual | 4 | `foot_contact` | BCE on (A6 logit + residual) |
| Mass residual Δm | 1 | Σ robot `body_mass` − m̂ (A7) | Gaussian NLL |
| CG horizontal residual Δcg_xy | 2 | `subtree_com` (base frame, projected ⟂ ĝ) − CoP window (A8) | Gaussian NLL |
| **CG height h** | 1 | `subtree_com` z above the mean contact point (flat ground: world z) | Gaussian NLL |
| **Friction μ** | 1 | `est_wheel_friction` | Gaussian NLL, weight 0.25 |

- Total: 24 outputs + 6 log-variances (v_x, Δm, Δcg_xy ×2, h, μ) = **30 head inputs**.
- Final values used downstream = wrapper value + residual. The policy also sees the raw wrapper values (2.5), so it can learn when to trust which.

### 2.7 Layer C: derived quantities (formulas on A + B)

| Quantity | Dims | Formula |
|---|---|---|
| Velocity (body, corrected) | 3 | A9 + Δv |
| Ground-frame velocity | 3 | rotate by roll/pitch |
| Speed v | 1 | |
| Mass | 1 | m̂ + Δm |
| Whole CG (base frame) | 3 | horizontal: CoP window + Δcg_xy; height h along −ĝ above the contact plane |
| Centripetal a_c, centrifugal F_c | 2 | a_c = v_x ω_z; F_c = mass·a_c ÷ (m·g) |
| Curvature κ | 1 | |
| Outer-edge distances d_left, d_right | 2 | gravity-aligned lateral distance from the CG to the left and right wheel-contact lines |
| Tip ratios r_lat, r_lon | 2 | a_c·h / (g·d_outer); \|a_x\|·h / (g·d_front or d_rear) |
| Contact count | 1 | from the corrected flags |
| LTR | 1 | (ΣF_n,left − ΣF_n,right) / ΣF_n, from the corrected forces |
| Friction use per wheel | 4 | ‖F_t,i‖ / (μ̂ F_n,i + 1 N), clipped at 2 |
| **CG band at the current speed** h_safe(v), h_limit(v) | 2 | Section 5 |
| Margin to the band | 1 | (h_safe − h) ÷ 0.05 |

That is **28** values.

### 2.8 Old predictor P1 stays

11,400's head already reads P1's 20 values (velocity, trunk payload descriptor, contact, μ, plus 4 log-variances). **Keep P1 exactly as it is, still training on its own loss.** The 11,400 policy then sees the same inputs at step 0. P2 is a second, separate module.

---

## 3. Network after the change

```
obs (B, 50*60) ─┬─ newest 6 frames ── LSTM(128) ────────────────────────────────────────┐
                ├─ newest frame (60) ────────────────────────────────────────────────────┤
                ├─ 50 frames ── P1 (existing CNN, unchanged) ── 20 (detached) ───────────┤
                ├─ 50 frames ── Layer A physics wrapper ─ newest 57 + window 7 ─────────┤── head MLP (512,256,128) ── 16
                │                        └─ 50×57 ─┐                                     │
                └─ 50 frames ──────────────────────┴─ P2 (CNN, residuals + h + μ) ─ 30 ───┤  (detached)
                                     Layer C (formulas on A + B) ── 28 ──────────────────┘
head input = 128 + 60 + 20 + 64 + 30 + 28 = 330  (11,400 has 208)
```

- **Zero-initialised widening.** Columns 208…329 of `mlp.0.weight` start at **zero**, so the policy is identical at step 0. Extend `PredictorWindowRNNModel.load_state_dict` (`xterra_loco/mjlab/rl/predictor.py`), which already does this for the 20 P1 columns.
- **All new head inputs are detached.** PPO learns how to use them; only P2's own supervised loss shapes P2.
- **P2 size:**
  - Conv1d 117 → 96 → 96 → 64 channels, kernel 5, ELU, strides 1/2/2.
  - Then MLP (256, 128) → 24 means + 6 log-variances (clamp −6…4).
  - Start from the `TemporalPredictor` code; pass `frame_dim=117`.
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
| Band (h_lo, h_safe, h_limit) at the true speed (section 5.4) | 3 |
| r_lat, r_lon | 2 |
| LTR | 1 |
| F_n | 4 |
| F_t | 8 |
| a_c | 1 |

That is **23** more. Use `WideningMLPModel` (`rl/estimator.py`, `zero_input_cols`) so the loaded critic starts unchanged.

---

## 5. The CG band: one curve of CG height vs speed (measured)

**Decisions (2026-11-14):**
- The band is a function of **forward speed v only**. A band in v and yaw rate over-constrained the robot.
- It is built from **turning** (turn-rate steps and direction changes at speed) and **10 cm obstacles**. Falls while braking are accepted and **not** used.
- Turn severity is collapsed by taking the worst turn the deployed robot can be given: the deploy wrapper caps the turn rate at 3.0/|v|, i.e. **lateral acceleration v·ω ≤ 3 m/s²**.
- Harder turns are left to the tip-ratio terms (N3/N5), which include ω.

### 5.1 How it was measured (to reproduce or cross-check)

Policy 11,400 (`models/final_weights.pt`), run raw (no deploy clamps), in the training simulator (mjlab / MuJoCo-Warp) on the GPU. One env = one simulation. Fall = 70° of pitch or roll.

**Payload.** Every sim gets a random point mass of 0–15 kg at a random height (−0.25…+0.60 m) on the trunk. It is written into the trunk's inertial fields in memory (pseudo-inertia sum, exact; `set_const` recomputed). The training payload event is disabled for these runs. This spreads the whole-robot CG over 0.21–0.60 m.

**CG height h** = MuJoCo `subtree_com` of the base (trunk + legs in their current pose + payload), world z, on flat ground.

**Turning**, `scripts/cg_turn_obstacle_sweep.py run --mode turn`: **92,160 sims**.
- Stand 0.5 s, then the forward command v_cmd (0.5–8 m/s) ramped at 3 m/s² and held.
- At 4.5 s, a turn +ω for 2 s; at 6.5 s, the opposite turn −ω for 2 s; at 8.5 s, straight. End at 10 s. No stop.
- ω = a / v_cmd (≤ 3 rad/s), with a uniform 0.5–8 m/s² lateral-acceleration demand.
- Half the sims get instant turn commands (xTerra's evaluator), half ramped at 3 rad/s².
- Per sim: **v and h = means over the 1 s of straight cruise just before the turn command**; outcome = fell during or after the turn.

**Obstacles**, `--mode obstacle`: **92,160 sims → 566,386 bar crossings**.
- Bars 10 cm high × 10 cm deep, 30 m wide, at x = 4, 8, 13, 19, 26, 34, 43, 53, 64, 76, 89 m.
- Forward command ramped at 3 m/s² to v_cmd and held for 15 s.
- Each bar reached is one record: **v and h = means over the 0.3 s before the robot reaches the bar** (base 0.45 m before it); outcome = fell within 2 s.
- Crossings where the robot had drifted past the end of the bar are dropped.

**Turning it into a curve.** Pool:
- the turning runs with **instant** turn commands, demand a ≤ 3 m/s², excluding falls before the turn command;
- all bar crossings.

Then, per 0.5 m/s speed bin and separately for turning and for obstacles:
1. Fit P(fall | h) = 1 / (1 + e^−(α + β·h)) by maximum likelihood (Newton, L2 1e-3).
2. h at 10 % = (ln(0.1/0.9) − α) / β; h at 50 % = −α / β.
3. A bin gives no value when it has fewer than 30 runs, fewer than 5 falls or 5 survivors, β ≤ 0, or the solution lies outside the CG range seen.

Combine:
- `h_safe(v)` = min(turning h₁₀, obstacle h₁₀); `h_limit(v)` = min of the h₅₀ values.
- A bin with no value = no falls seen up to the highest CG tested, so it takes the low-speed cap (0.52 / 0.56 m).
- Then force non-increasing in v (pool-adjacent-violators), and `h_limit ≥ h_safe + 0.01`.

Script and outputs:
- `analysis/cg_band_final/cg_band_table.json`
- figure `analysis/cg_band_final/fig_cg_vs_v_final.png`
- raw data `analysis/cg_turn/2026-11-14_20-25-18/` and `analysis/cg_obstacle/2026-11-14_20-47-01/` (`runs.csv`, `curve_*.csv`, TensorBoard `tb/`).

### 5.2 What it showed (11,400)

**Turning.**
- Every turning fall was a **roll-over**: 7,725 falls, 0 pitch.
- 99 % happened in the first turn, not at the direction switch.
- The fall limit depends on how hard the turn is (v·ω) far more than on v. 10 %-fall CG heights:

| Lateral accel | 10 %-fall CG |
|---|---|
| < 2 m/s² | about 0.50–0.52 m |
| 2–3 m/s² | 0.45–0.49 m |
| 4–6 m/s² | 0.41–0.43 m |
| 6–8 m/s² | 0.39–0.43 m |

- The policy reaches only 50–70 % of the demanded lateral acceleration.

**Obstacles.**
- 1.6 % of crossings fell, mostly pitching. The fall rate barely depends on CG height: falls occurred from CGs of 0.25–0.60 m.
- The 10 %-fall CG is 0.47–0.54 m.
- The obstacle limit is mainly a skill limit, not a CG limit.

**Braking** (separate study `scripts/cg_headon_sweep.py`, kept for reference, **not used**): 95 % of head-on falls happen at a stop, more likely at high CG and high speed. See 5.6.

### 5.3 The final curve (CG height above ground, metres)

| v (m/s) | 0.75 | 1.25 | 1.75 | 2.25 | 2.75 | 3.25 | 3.75 | 4.25 | 4.75 | 5.25 | 5.75 | 6.25 | 6.75 | > 6.75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **h_safe** (10 % fall) | 0.512 | 0.486 | 0.486 | 0.486 | 0.486 | 0.479 | 0.479 | 0.479 | 0.479 | 0.479 | 0.479 | 0.479 | 0.479 | hold, re-measure (5.5) |
| **h_limit** (50 % fall) | 0.579 | 0.554 | 0.540 | 0.524 | 0.524 | 0.521 | 0.521 | 0.521 | 0.521 | 0.521 | 0.521 | 0.521 | 0.521 | hold |
| **h_lo** | 0.24 at all speeds | | | | | | | | | | | | | |

- h_lo comes from knee clearance (8 cm) and 10 cm obstacles. No fall ever came from a low CG: CGs down to 0.21 m survived.
- **4-parameter fit** (rms 0.6 cm): `h_safe(v) = max(0.475, 0.494 − 0.0032·max(0, v − 0.50))`.
- **Reading it:**
  - With the deploy turn cap, the safe CG ceiling is about **0.48 m at any speed from 1 to 6.5 m/s**, slightly higher (0.51 m) when crawling.
  - The robot alone sits at 0.35 m. A 10 kg payload 14 cm above the trunk puts it at about 0.43 m, inside the band.
  - The band bites for heavier or higher payloads, or when the policy stands tall at speed.
- The curve is a property of **11,400's** turning and obstacle skill. Section 5.5 re-measures it during training and moves it.

### 5.4 Band used in training

**Interface:** new file `xterra_loco/mjlab/tasks/velocity/mdp/cg_band.py`. Table from `cg_band_table.json` at the start, then `<run>/cg_band/current.json` (5.5).
```python
def cg_band(v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(h_lo, h_safe, h_limit) in metres above the wheel-contact plane at forward speed v (|v| used).
    Linear interpolation in the table (speed grid 0.75 ... 6.75 m/s), held flat outside it."""
```

| Use | Inputs |
|---|---|
| **Rewards N1/N2 and critic** | **true** simulator values. v = `robot.data.root_link_lin_vel_b[:, 0]`. h = `sim.data.subtree_com[:, root_body]` z minus the ground height under the CG. Flat ground: world z. Rough terrain: the mean contact-point height of the wheels in contact. |
| **Actor** (Layer C) | the same function at the **estimated** speed (odometry + P2 residual) and estimated CG height (P2) |

**Rewards** (section 6.1):
- N1: constant bonus while h_lo < h < h_safe(v);
- N2: penalty 0 at h_safe(v), 1 at h_limit(v), growing quadratically beyond.

**The turn cap is part of the definition.** If the deploy wrapper's turn clamp is ever raised above 3 m/s² lateral acceleration, re-measure with the new cap before using the band.

### 5.5 Live band updates during training (the table follows the policy)

The curve is a property of the **current policy**: its gait, posture and turning skill. As training improves the robot, the safe CG height at each speed moves, usually up. The table is therefore re-measured on new checkpoints **while training runs** and updated gradually.

**Mechanism:**
1. **Watcher process** `scripts/cg_band_watch.py <run_dir> --every 500` (new; same pattern as `skate10_probe.py watch`). Whenever a new `model_N.pt` appears at a multiple of 500 iterations:
   - Run `cg_turn_obstacle_sweep.py run --mode turn --batches 3` and `--mode obstacle --batches 3` on that checkpoint.
     - Add `--ckpt <model_N.pt> --task <task>` flags to both sweep scripts. Today they read `models/final_weights.pt` and the Skate10P task from module constants.
     - 2,304 envs each, alongside training on the same GPU: about 10 min, training slows about 20 % meanwhile.
   - Compute the new per-bin h_safe / h_limit as in 5.1:
     - logistic fit per 0.5 m/s bin;
     - turning restricted to lateral acceleration ≤ the deploy turn cap (3 m/s²);
     - minimum of the turning and obstacle curves.
2. **Safe update rule** (so the reward never jumps):
   - `table_new = 0.5 · table_old + 0.5 · measured`, per speed point;
   - change limited to **±1.5 cm per update**;
   - speed points without enough data (fewer than 30 runs, 5 falls or 5 survivors) keep the old value;
   - then force non-increasing in speed, `h_safe ≤ h_limit − 0.01`, and `h_safe ≥ h_lo + 0.03`.
3. **Write** `<run_dir>/cg_band/table_<iter>.json` (speed grid, h_lo, h_safe, h_limit, iteration, version) and update `<run_dir>/cg_band/current.json` atomically (write a temp file, then rename).
4. **Training reads it:**
   - The reward terms (N1/N2) and the critic's band inputs check `current.json`'s version every 100 iterations, from the runner's iteration hook, and reload on change.
   - The actor's Layer C band is a **buffer** (`cg_band_v`, `cg_band_h_safe`, `cg_band_h_limit`); the runner copies the new table into it at the same moment.
   - Changes are at most 1.5 cm, so the policy sees a gradual shift.
5. **Export** embeds the table that was current at the exported checkpoint (`final.pt` buffers + `deploy.yaml` key `cg_band`), so deploy matches training.
6. **Logging** (TensorBoard `_important`):
   - `Band/h_safe_2ms`, `Band/h_safe_4ms`, `Band/h_safe_6ms`, `Band/h_limit_6ms`, `Band/version`, `Band/max_change_cm`;
   - the sweep's `Curve/v_vs_cg` image at each update.

   Keep every `table_<iter>.json`, so the band's history is visible and any checkpoint can be re-exported with its own table.
7. **Guards:**
   - If an update would **lower** h_safe by more than 3 cm in total over the last 2 updates, the policy got worse at that speed. Do not apply the change; flag it in the run log (`Band/regression = 1`) and check the probe battery.
   - Measure only checkpoints with 0 falls in the probe battery, so a bad intermediate checkpoint doesn't drag the band down.
   - When the policy's top speed passes the last measured bin (7 m/s), the new bins get values from the sweep. The table extends itself up to 10 m/s as speed grows. Until then, values beyond the last measured point are held flat.

### 5.6 Appendix: braking study (not used for the band)

`scripts/cg_headon_sweep.py`, 92,160 + 27,648 sims, results in `analysis/cg_headon/` and `analysis/cg_headon_ax6/`.

| Profile | Fall behaviour |
|---|---|
| Instant stop | 10 %-fall CG 0.49 m at 2 m/s, falling to 0.27 m at 6.5 m/s |
| 6 m/s² stop (the current deploy wrapper's `ax_down`) | falls above about 0.44 m at 4–6.5 m/s |
| 3 m/s² stop | about 0 falls |
| Instant start | falls only with the CG above about 0.44–0.51 m (the 3 m/s² start ramp prevents it) |

Optional deploy-side fix if stopping matters: wrapper `ax_down` 6 → 3 m/s².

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
| N1 | `cg_band_inside` (**constant**) | `sigmoid((h_cg − h_lo)/0.01) · sigmoid((h_safe(v) − h_cg)/0.01)`, only when \|cmd\| > 0.3. v = true forward speed, curves from section 5.4. | **+0.5** × ramp | Professor point 6 (constant variant): a steady bonus for being under the measured safe curve |
| N2 | `cg_band_violation` (**proportional**) | `−(clamp((h_lo − h_cg)/0.05, 0, 2)² + clamp((h_cg − h_safe(v))/(h_limit(v) − h_safe(v) + 0.01), 0, 3)²)`: 0 at the safe curve, 1 at the 50 %-fall curve | **1.0** × ramp (term is negative) | Professor point 6 (proportional variant): pushes back harder the closer the CG gets to where falls were measured |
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
- The policy sees CG, F_c, κ, the tip ratio, and the band at its own estimated speed plus its margin to it (Layer C).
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
| **Commands: new stop lane** (`mdp/twofold_commands.py`, **optional**: braking falls were declared acceptable on 2026-11-14) | Braking is always a plain ramp at the env's own rate, so an instant stop from speed is never trained | **Add `stop_lane_frac = 0.05`.** For moving envs above 3 m/s, the target drops to 0, with the braking split equally between instant, 6 m/s² and 3 m/s². Exclude these envs from the speed gate, like the full-stick lane. Log `Curriculum/twofold/stop_falls`. | Section 5: stops cause 95 % of head-on falls, and 11,400 has never practised one |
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
6. **Physics-wrapper accuracy** (GPU, about 5 min).
   - New script `scripts/check_physics_wrapper.py`: roll out 11,400 in the training env (copy the env setup of `scripts/cg_headon_sweep.py`, with random payload, speed, turn and friction). Compare every Layer A quantity with MuJoCo truth, binned by speed. Print a table.
   - Gates (they decide what the policy may rely on, section 2.2):

     | Quantity | Gate |
     |---|---|
     | Leg torque | < 1.5 N·m median |
     | Normal force F_n | < 20 % of M·g/4 median while in contact |
     | Contact flag | > 95 % agreement |
     | Window mass | < 1.5 kg |
     | Window CoP vs true CG xy | < 2 cm |
     | Odometry velocity | < 0.2 m/s while ≥ 2 wheels grip |

   - A quantity that fails stays an input but gets a learned residual (section 2.4). Write the table into the run log.
7. **(Optional) braking limit of the deploy wrapper:** add `--ax-down` to `export_predictor.py` / `export_cg.py` and default it to **3 m/s²** (section 5.4). Confirm with the sweep:
   ```bash
   scripts/cg_headon_sweep.py run --ax-down 3
   ```
8. **50-iteration smoke run** (GPU, only when free):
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
- **Robustness during the warm-up:**
  - training observation noise **on**;
  - full domain randomisation: payload, COM band, friction 0.04–1.5, pushes, encoder bias;
  - the training terrain mix;
  - the full-stick lane and the stop lane, so P2 also sees instant commands, turns and high speed.

  P2 must learn exactly the conditions the policy will meet. Log every error **per speed band** (< 1, 1–3, 3–5, 5–8 m/s), because the formulas fail mostly above 5 m/s (section 2.3).
- **Stop when all gates hold in every speed band for 50 consecutive iterations** (minimum 300, maximum 1,500 iterations):

| Corrected quantity (wrapper + P2) | Gate (median, every speed band) |
|---|---|
| Velocity | < 0.15 m/s below 5 m/s; < 0.30 m/s at 5–8 m/s |
| CG height h | < 2 cm |
| CG horizontal | < 1.5 cm |
| Mass | < 1.0 kg |
| Contact flag agreement | > 95 % |
| F_n | < 10 % of m·g/4 |
| μ | < 0.15 |

- **Hold-out check before Phase 2:** run the same errors once on a fresh env set that P2 did not train on (different seed, rough terrain on), and once in the xTerra MuJoCo driver (`skate10_probe.py check`, which reports P2 vs truth). If either is more than 1.5× the training error, P2 is overfitting: lower its lr to 3e-4 and add 300 iterations.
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
- **P1 and P2 keep training every iteration on their own supervised losses with their own Adam optimizers**, separate from PPO (`PredictorPPO._update_predictor` pattern). Their outputs stay detached from the policy gradient, so PPO can never bend an estimate to suit the reward. The wrapper (Layer A/C) has no weights and never changes.
- Mirror augmentation on (rsl_rl Symmetry, `mdp/symmetry.py`; rules for the new quantities in 7.1).
- MuJoCo checker every 200 iterations (`skate10_probe.py watch`).
- **The CG band updates itself during training** (section 5.5): start `scripts/cg_band_watch.py <run_dir> --every 500` next to the probe watcher. `train_cg.sh` starts it in finetune mode.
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
| Stop-lane fall rate (`Curriculum/twofold/stop_falls`) > 20 % after +1,000 iterations | Lower the instant share of the stop lane from 1/3 to 1/6 (6.2) |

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
- `Probe/stop_falls_6ms` and `Probe/stop_falls_6ms_10kg_high`: run at 6 m/s, then a stop command (instant and 6 m/s²), with 0 kg and with 10 kg at +14 cm. Want 0.
- `CG/margin_to_safe_p05` (training): 5th percentile of h_safe(v) − h_cg over moving envs. Want > 0.

---

## 9. Files to create or change

| File | What |
|---|---|
| `xterra_loco/mjlab/rl/cg_physics.py` (new) | Physics wrapper. Layer A (`PhysicsFeatures`): FK, contact-point Jacobians, cg0, leg/wheel torque (PD + motor curve + joint damping/friction), leg-gravity torques, wheel contact forces by damped least squares, contact flags, window mass and CoP, leg odometry, acceleration. Layer C (`DerivedFeatures`, incl. the section-5.3 band table). TorchScript-able; constants as buffers taken from the MJCF at build time. Used **inside the model** in training and in `final.pt`. |
| `scripts/check_physics_wrapper.py` (**exists**, 2026-11-14) | Prototype `PhysicsWrapper` (A1–A10 in torch, from the actor obs only) and its accuracy table vs MuJoCo truth. Lift the class into `rl/cg_physics.py`, and re-run this script after any formula change: `python scripts/check_physics_wrapper.py [--noise]`. |
| `scripts/cg_headon_sweep.py` (**exists**, written 2026-11-14) | Speed-vs-CG fall curves on the GPU (section 5). Edit `CKPT` / `TASK` for a new policy. |
| `scripts/cg_turn_obstacle_sweep.py` (**exists**, 2026-11-14) | Speed-vs-CG fall curves for **turning** (turn-rate steps and direction changes at speed) and **10 cm obstacles** (section 5). `run --mode turn|obstacle`, live TensorBoard in `<out>/tb`. |
| `scripts/cg_band_watch.py` (new) | Section 5.5: re-measures the CG band on checkpoints every 500 iterations during training, applies the safe update rule, writes `<run>/cg_band/current.json`; add `--ckpt` / `--task` to both sweep scripts |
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
  - [ ] `CG/band_inside_frac` > 0.9;
  - [ ] turn + obstacle sweeps (section 5) with the new policy: h_safe(v) at least as high as 11,400's (0.48 m) at every measured speed; turning falls at ≤ 3 m/s² below 3 %; bar falls below 1.6 %; and the measured speed range extended past 7 m/s.
- [ ] `final.pt` + `deploy.yaml` + `final_weights.pt` + `agent.yaml` + `MODEL_CARD.md` exported from the same run, checked in the xTerra driver.
- [ ] Every step committed on `cg_predictor` (team-8914), nothing pushed without asking.
