# High-Speed Locomotion & Obstacle Clearance Plan
## Unified Hybrid Locomotion (Push-Glide, Swizzles, Stall Reflexes) Powered by a 2-Fold+ Curriculum

**Target Platform:** xTerra DHAV-Hy (16-DoF Wheeled Quadruped)  
**Target Velocity:** $\ge 5.0\text{ m/s}$ (Cap: $6.0\text{ m/s}$)  
**Obstacle Ceiling:** $10.0\text{ cm}$ Discrete Steps  
**Curriculum Architecture:** 2-Fold+ Adaptive Banded Progression  
**Status:** Approved Technical Implementation Specification v2.0  

---

## 1. Executive Summary & Physical Foundations

The objective is to train an end-to-end RL policy for the DHAV-1W wheeled quadruped that breaks the **3.44 m/s pure-rolling limit** to achieve **$\ge 5.0\text{ m/s}$**, navigates **10 cm discrete obstacles**, and minimizes Cost of Transport ($\text{COT} \le 0.45$). This plan synthesizes the proven physical push-glide and swizzling reward mechanics with the high-performing **2-Fold+ Curriculum Architecture**, which decouples speed progression from broken terrain promotion and eliminates HACL grid bin sparsity.

### 1.1 The Back-EMF Wall (3.44 m/s Rolling Ceiling)
The DHAV-1W wheel hub motors operate under a linear DC envelope:
$$\tau = 14 \cdot \left(1 - \frac{\omega}{45}\right)\text{ N}\cdot\text{m}$$
balanced by joint frictionloss ($0.2\text{ N}\cdot\text{m}$) and viscous damping ($0.0339 \cdot \omega$). In `dhav1w_constants.py`, no-load terminal velocity balances at $\omega_{\max} = 40.0\text{ rad/s}$ with wheel radius $r = 0.086\text{ m}$. Thus:

$$v_{\text{pure-roll}} = 40.0\text{ rad/s} \times 0.086\text{ m} = \mathbf{3.440\text{ m/s}}$$

Attempting to roll faster without leg propulsion forces the motors into dynamic regenerative braking. Leg work (thigh sweeping at $\sim 8\text{ rad/s}$ adds $2.5\text{--}3.0\text{ m/s}$ axle speed) is mechanically necessary to reach $5.0\text{--}6.0\text{ m/s}$.

### 1.2 The 10 cm Obstacle Jamming Paradox
Because the wheel radius is $r = 0.086\text{ m}$ ($8.6\text{ cm}$), when encountering a **10 cm vertical obstacle**, the contact point occurs above the wheel axle center. The normal contact force vector points downward and backward ($F_{N, x} < 0$). Forward wheel drive torque pushes the axle further into the ground, causing kinetic jamming. Continuous-contact rolling fails mechanically; the front legs **must** execute a swing recovery phase elevating $> 12\text{ cm}$.

---

## 2. Research Paper Synthesis: The Four Behavioral Regimes

We unite four foundational research breakthroughs into a cohesive control policy:

1. **Paper 1A — Kinematic Leg Utility (Bjelonic et al., ETH Zurich, IROS 2021):** Formulates utility:
   $$u_i = \max\left(0, 1 - \frac{\|\mathbf{p}_{\text{wheel}, i} - \mathbf{p}_{\text{hip}, i}\|}{d_{\max}}\right)$$
   When reach reaches singularity ($d > 0.34\text{ m}$), leg liftoff is triggered asynchronously, decoupling striding from rigid periodic clocks.
2. **Paper 1B — Positive Mechanical Power Optimization (DeepSkate, IEEE ICRA 2024):** Penalizes:
   $$P_{\text{mech}} = \sum_{j=1}^{16} \max(0, \; \tau_j \cdot \dot{q}_j)$$
   instead of $\tau^2$. Holding a crouched stance on rolling wheels costs zero mechanical work ($\dot{q}=0$), forcing the policy to discover long ballistic glides that cut COT by 70.9%.
3. **Paper 2A — Non-Holonomic Swizzle Vectoring (SKATER, arXiv:2601.04948, 2026):** Exploits lateral scrub friction ($\mu_{\text{lat}} \approx 0.6\text{--}0.8$) vs rolling ease ($\mu_{\text{roll}} \approx 0.01$). Sinusoidal hip abduction resolves into forward thrust:
   $$F_x = \sum_{i=1}^4 F_{y, i} \sin(\theta_i)$$
   with zero air time on flat ground.
4. **Paper 2B — Blind Obstacle Stall Reflexes (Chamorro et al., ICRA 2024):** Detects collision via:
   $$\text{Stall} = ( \|\mathbf{v}_{\text{cmd}}\| > 0.5 ) \land ( \mathbf{v}_{\text{proj}} < 0.20 \|\mathbf{v}_{\text{cmd}}\| )$$
   Attenuates air penalties by 85% and activates upward body lift and foot clearance ($> 12\text{ cm}$).

### Synthesis Comparison Matrix

| Regime | Target Domain | Air Time ($t_{\text{air}}$) | COT Impact | Core Mechanics & Active Terms |
| :--- | :--- | :---: | :---: | :--- |
| **1. Pure Rolling** | $0.0\text{--}3.0\text{ m/s}$ | $0.0\text{ s}$ (continuous) | Minimal ($\text{COT} \le 0.25$) | Wheel motors drive hub; legs hold rigid nominal stance. |
| **2. Swizzle Pumping** | $3.44\text{--}4.5\text{ m/s}$ | $0.0\text{ s}$ (continuous) | Low ($\text{COT} \approx 0.35$) | Hip abduction/adduction resolves lateral force forward. |
| **3. Push-Glide Sprint** | $4.0\text{--}6.0\text{ m/s}$ | $150\text{--}220\text{ ms}$ | Moderate ($\text{COT} \approx 0.45$) | Kinematic utility resets leg; positive power rewards glide. |
| **4. Stall Step Clear** | $10\text{ cm}$ obstacle collision | $250\text{--}350\text{ ms}$ lift | Transient spike only | Stall gate activates front leg lift $> 12\text{ cm}$ and body vertical lift. |

---

## 3. The 2-Fold+ Curriculum Architecture

### Why Replace the HACL Grid Curriculum?
The 3D grid discretizes velocity into 4,000 bins, causing severe state sparsity. Furthermore, the grid increased command limits even when the policy failed to track them (opening up to 4.0 m/s while speed plateaued at 2.9 m/s). The **2-Fold+ Curriculum** solves this by linking progression directly to tracked capability, smoothing commands with an ACS leash, and guarding against rollover.

### 3.1 Fold 1: Adaptive Banded Range Curriculum
1. **Decoupled Speed Progression:** Completely removes `speed_from_terrain_level`, which was tied to broken displacement promotion (0.2% promotion rate). Forward velocity cap advances purely based on tracking ability.
2. **Dual-Banded Gating Accumulators:** Tracks two distinct velocity regimes:
   - *High Band:* $|v_{\text{cmd}}| > \max(0.75 \cdot \text{cap}, 0.5\text{ m/s})$ — verifies top-speed capability.
   - *Low Band:* $0.15\text{--}0.50\text{ m/s}$ — verifies precision; prevents catastrophic low-speed forgetting.
   - *Signed Error:* Tracks $e_x = v_x - v_{\text{cmd}}$ to distinguish undershoot from runaway overshoot.
   - *Expansion Condition:* Cap expands by $0.15\text{ m/s}$ ($0.10\text{ m/s}$ above $3.2\text{ m/s}$) **only if** High Band passes AND Low Band has not regressed.
3. **Adaptive Threshold Bar:** $\text{Threshold} = \max(\text{rel} \cdot |cmd|, \text{abs\_floor})$, e.g., $\max(0.25 \cdot |cmd|, 0.15\text{ m/s})$. This avoids being unfairly strict at $0.2\text{ m/s}$ while remaining rigorous at $5.0\text{ m/s}$.
4. **Hysteresis & Shrinking:** Evaluated every $N = 350$ control steps. Requires $K$ consecutive passes and fall fraction $< 15\%$. **Shrinks cap on regression** if fall fraction $> 30\%$ or tracking score collapses.
5. **Quasi-Static Rollover Yaw Cap:** With half-track $w/2 \approx 0.198\text{ m}$ and payload COM $h \approx 0.55\text{ m}$, rollover acceleration binds first at $a_{\text{lat}} \approx g \cdot (w/2)/h \approx 3.5\text{ m/s}^2$. We enforce:
   $$\omega_{\max}(v) = \min\left(\omega_{\text{range}}, \; \frac{a_{\text{lat}}}{\max(|v|, v_0)}\right) \implies \omega_{\max}(3.4) \approx 0.88\text{ rad/s}, \; \omega_{\max}(5.0) \approx 0.60\text{ rad/s}$$

### 3.2 Fold 2: Dynamic Command Generator (Ramps, ACS Leash, Lanes & Delayed Yaw)
1. **Acceleration Ramping:** Draws target $v^*$. In `_update_command`, ramps command toward $v^*$ at randomized $a_{\max} \sim U[1.0, 4.0]\text{ m/s}^2$.
2. **ACS Leash (~75% of envs):** Clamps commanded speed to within $\pm \Delta v$ ($1.0\text{--}1.5\text{ m/s}$) of measured body speed:
   $$v_{\text{cmd}} = \text{clamp}(v^*, \; v_{\text{meas}} - \Delta v, \; v_{\text{meas}} + \Delta v)$$
   Eliminates violent collapse from sudden 5 m/s step jumps from rest.
3. **Unleashed Step (~25% of envs):** Retains pure step commands to train sudden acceleration response for evaluation.
4. **Delayed Yaw:** Yaw commands turn on after random $1\text{--}3\text{ s}$ delay, once $|v - v^*|$ is small, ensuring straight-line sprint stability.
5. **Specialized Command Lanes:**
   - *Standing Still (10–15%):* $v^* = 0$, enforces zero-drift compliance at rest.
   - *Standing-Start Dash (20–25%):* $v^* \sim U[0.8, 1.0] \cdot \text{cap}$, directly trains the 100m sprint from rest.
   - *Low-Speed Precision (15–20%):* Commands $0.15\text{--}0.50\text{ m/s}$.
   - *At-Cap Frontier (25%):* Commands top 10% of current cap.
   - *Probe Lane (5–10%):* Commands slightly *above* current cap to establish forward gradient.
6. **Certification:** Only counts settled steps toward gating.

### 3.3 Fold 3: Robustness Phase-In
Payload COM offset ($\pm 7\text{ cm}$ xy, $+14\text{ cm}$ z), lateral impulses ($250\text{ N} \times 0.1\text{ s}$ every $5\text{--}10\text{ s}$), friction range ($0.3\text{--}1.5$), and terrain difficulty advance **only while speed and fall metrics hold**, preventing premature domain randomization collapse.

---

## 4. Concrete Code & Reward Refinements

```python
# 1. Speed-Gated wheel_air_dwell (Unlocks Striding & Obstacle Liftoff)
# Relaxation ramps from 0 at |cmd| <= 2.5 to 0.85 at |cmd| >= 3.4 m/s
cfg.rewards["wheel_air_dwell"].params.update({
    "grace": 0.18,              # 180 ms stride window
    "ramp": 0.08,
    "stall_relax": 0.85,        # 85% penalty reduction when stalled at 10cm step
    "stall_relax_hold": 0.30,
})

# 2. Posture & Swizzling Unlocking
cfg.rewards["joint_deviation_hip"].weight = -0.005  # Relaxed from -0.04 (enables swizzle)
# Speed-gate moving branch of joint_pos_penalty; keep 3x standing branch rigid

# 3. DeepSkate Positive Work (COT per distance)
# P_mech / (m * g * max(|v|, 0.5))
cfg.rewards["joint_torques_l2"].weight = -5.0e-6
cfg.rewards["mechanical_power_pos"] = R(
    func=xr.mechanical_power_pos,
    weight=-1.0e-4,
    params={"asset_cfg": SceneEntityCfg("robot")},
)

# 4. Chamorro Stall-Recovery Reflexes
cfg.rewards["body_lift_when_stalled"] = R(
    func=gpr.body_lift_when_stalled,
    weight=0.50,
    params={"command_name": "twist", "body_velocity_threshold": 0.30, "max_assist_rate": 0.50},
)
cfg.rewards["feet_clearance_when_stalled"] = R(
    func=gpr.feet_clearance_when_stalled,
    weight=1.00,
    params={
        "sensor_name": "wheels_ground_contact",
        "height_sensor_name": "feet_ground_height",
        "baseline_clearance": 0.08,
        "max_clearance": 0.20,
        "command_name": "twist",
    },
)

# 5. Directional Progress Cap & Yaw Linear Gradient
cfg.rewards["directional_progress"].params["cap_to_cmd"] = True  # Prevents over-speed exploits
cfg.rewards["track_ang_vel_z_lin"] = R(
    func=xr.track_ang_vel_z_lin,
    weight=1.0,
    params={"scale": 1.0},
)

# 6. Terminations & Safety: 60 deg roll/pitch termination + -5.0 fall penalty
cfg.terminations["bad_orientation"] = DoneTerm(
    func=xr.orientation_cutoff,
    params={"limit_deg": 60.0},
)
# Enable internal robot geom self-collision bitmask to match evaluator probe
```

---

## 5. Master Reward & Penalty Specification Table

| Term Name | Weight | Function / Source | Target Mechanics & Scientific Rationale |
| :--- | :---: | :--- | :--- |
| `track_lin_vel_x_exp` | **+2.50** | `xr.track_lin_vel_x_percmd_exp` | Exponential speed tracking kernel; std_max tied statically to hard limit (6.0 m/s). |
| `directional_progress` | **+1.50** | `xr.directional_progress` | Capped at commanded speed (fixes bug where overspeeding paid more than tracking). |
| `wheel_air_dwell` | **-1.00** | `xr.wheel_air_dwell` | Speed-gated (grace=0.18s, stall_relax=0.85). Allows push-glide strides & obstacle lifts. |
| `mechanical_power_pos` | **-1.0e-4** | `xr.mechanical_power_pos` | **DeepSkate:** Penalizes $\max(0, \tau \cdot w)$. Zero cost on rolling stance; forces ballistic glides. |
| `kinematic_leg_stride` | **+0.35** | `xr.kinematic_leg_utility_stride` | **Bjelonic:** Rewards foot liftoff when wheel reaches reach limit $d > 0.34\text{ m}$ at high speed. |
| `feet_clearance_when_stalled` | **+1.00** | `gpr.feet_clearance_when_stalled` | **Chamorro:** Forces front feet $> 12\text{ cm}$ elevation when forward velocity stalls at a 10cm step. |
| `body_lift_when_stalled` | **+0.50** | `gpr.body_lift_when_stalled` | **Chamorro:** Imparts upward base vertical velocity to clear front chassis over 10cm step. |
| `joint_deviation_hip` | **-0.005** | `mjlab_mdp.joint_pos_limits` | **Loosened 8x:** Permits hip abduction $\pm 0.35\text{ rad}$ for SKATER lateral swizzling propulsion. |
| `track_ang_vel_z_lin` | **+1.00** | `xr.track_ang_vel_z_lin` | Provides linear gradient beyond $0.5\text{ rad/s}$ error where exp kernel vanishes. |
| `fall_penalty` | **-5.00** | `gpr.fall_penalty` | Fixes MT bug where falling paid off (-0.5 vs $|Q| \sim 2.0$). Now falling strictly penalized. |

---

## 6. Architecture Mapping & Phased Execution Protocol

* **`two_fold_curriculum_cfg.py`:** Houses Fold 1 banded gating parameters, rollover yaw limits, and Fold 2 lane distribution shares.
* **`two_fold_curriculum.py`:** Implements the banded update function, signed error accumulators, hysteresis state, and cap shrink rule.
* **`phase1_twofold_env_cfg.py`:** Master environment configuration registering `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold`.
* **Phase 1 (Iterations 0 – 1500):** 2-Fold cap ramps to $4.0\text{ m/s}$ on flat/rough ground with ACS leash active. Hip swizzles and initial push-glide emerge.
* **Phase 2 (Iterations 1500 – 3000):** $10\text{ cm}$ discrete obstacles injected; stall-gated clearance active. Cap ramps to $5.0\text{ m/s}$ with delayed yaw.
* **Phase 3 (Iterations 3000 – 4500):** Full cap opens to $6.0\text{ m/s}$. Robustness phase-in (payload $\pm 7\text{ cm}$, $250\text{ N}$ impulses). DeepSkate mechanical work enforces glide phases.
* **Verification:** Export final policy via `python scripts/export_final.py --checkpoint ... --check submission/final.pt`.

---

## 7. Privacy & Submission Verification

1. **Strict Anonymity:** All author, committer, and branch metadata strictly technical (Team 8914). Zero personal names, emails, or laptop handles.
2. **Zero Autonomous Git Actions:** All git checkouts, branch creation, commits, and pushes remain under explicit user execution.
3. **Private Repository Scope:** All models and artifacts isolated in private team repositories.
