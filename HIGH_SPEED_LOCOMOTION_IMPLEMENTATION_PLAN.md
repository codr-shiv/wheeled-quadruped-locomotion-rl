# High-Speed Locomotion & Obstacle Clearance Plan
## Unified Hybrid Locomotion (Push-Glide, Swizzles, Stall Reflexes) Powered by the 2-Fold+ Curriculum

**Target Platform:** xTerra DHAV-Hy (16-DoF Wheeled Quadruped)  
**Target Velocity:** $\ge 5.0\text{ m/s}$ (Cap: $6.0\text{ m/s}$)  
**Obstacle Ceiling:** $10.0\text{ cm}$ Discrete Steps  
**Curriculum Architecture:** 2-Fold+ Adaptive Banded Progression (Merged, 25/25 Tests Passing)  
**Status:** Approved Technical Implementation Specification v2.1  

---

## 1. Executive Summary & Physical Foundations

The objective is to train an end-to-end RL policy for the DHAV-1W wheeled quadruped that breaks the **3.44 m/s pure-rolling limit** to achieve **$\ge 5.0\text{ m/s}$**, navigates **10 cm discrete obstacles**, and minimizes Cost of Transport ($\text{COT} \le 0.45$). The repository now contains the merged **2-Fold+ Curriculum Architecture** (registered as `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold`, with 25/25 passing unit tests). This plan identifies the remaining mechanical gaps between the curriculum scaffolding and physical push-glide execution.

### 1.1 The Back-EMF Wall (3.44 m/s Rolling Ceiling)
The DHAV-1W wheel hub motors operate under a linear DC envelope:
$$\tau = 14 \cdot \left(1 - \frac{\omega}{45}\right)\text{ N}\cdot\text{m}$$
balanced by joint frictionloss ($0.2\text{ N}\cdot\text{m}$) and viscous damping ($0.0339 \cdot \omega$). In `dhav1w_constants.py`, no-load terminal velocity balances at $\omega_{\max} = 40.0\text{ rad/s}$ with wheel radius $r = 0.086\text{ m}$. Thus:

$$v_{\text{pure-roll}} = 40.0\text{ rad/s} \times 0.086\text{ m} = \mathbf{3.440\text{ m/s}}$$

Attempting to roll faster without leg propulsion forces the motors into dynamic regenerative braking. Leg work (thigh sweeping at $\sim 8\text{ rad/s}$ adds $2.5\text{--}3.0\text{ m/s}$ axle speed) is mechanically necessary to reach $5.0\text{--}6.0\text{ m/s}$.

### 1.2 The 10 cm Obstacle Jamming Paradox
Because the wheel radius is $r = 0.086\text{ m}$ ($8.6\text{ cm}$), when encountering a **10 cm vertical obstacle** (now present in the 15% `obstacles` terrain column), the contact point occurs above the wheel axle center. The normal contact force vector points downward and backward ($F_{N, x} < 0$). Forward wheel drive torque pushes the axle further into the ground, causing kinetic jamming. Continuous-contact rolling fails mechanically; the front legs **must** execute a swing recovery phase elevating $> 12\text{ cm}$.

---

## 2. Research Paper Synthesis: The Four Behavioral Regimes

1. **Paper 1A — Kinematic Leg Utility (Bjelonic et al., ETH Zurich, IROS 2021):** Formulates utility $u_i = \max(0, 1 - \|\mathbf{p}_{\text{wheel}, i} - \mathbf{p}_{\text{hip}, i}\| / d_{\max})$. When reach reaches singularity ($d > 0.34\text{ m}$), leg liftoff is triggered asynchronously, decoupling striding from rigid periodic clocks.
2. **Paper 1B — Positive Mechanical Power Optimization (DeepSkate, IEEE ICRA 2024):** Penalizes $P_{\text{mech}} = \sum \max(0, \tau_j \cdot \dot{q}_j)$ instead of $\tau^2$. Holding a crouched stance on rolling wheels costs zero mechanical work ($\dot{q}=0$), forcing the policy to discover long ballistic glides that cut COT by 70.9%.
3. **Paper 2A — Non-Holonomic Swizzle Vectoring (SKATER, arXiv:2601.04948, 2026):** Exploits lateral scrub friction ($\mu_{\text{lat}} \approx 0.6\text{--}0.8$) vs rolling ease ($\mu_{\text{roll}} \approx 0.01$). Sinusoidal hip abduction resolves into forward thrust $F_x = \sum F_{y, i} \sin(\theta_i)$ with zero air time on flat ground.
4. **Paper 2B — Blind Obstacle Stall Reflexes (Chamorro et al., ICRA 2024):** Detects collision via $\text{Stall} = ( \|\mathbf{v}_{\text{cmd}}\| > 0.5 ) \land ( \mathbf{v}_{\text{proj}} < 0.20 \|\mathbf{v}_{\text{cmd}}\| )$. Attenuates air penalties by 85% and activates upward body lift and foot clearance ($> 12\text{ cm}$).

### Locomotion Regimes Comparison Matrix

| Regime | Target Domain | Air Time ($t_{\text{air}}$) | COT Impact | Core Mechanics & Active Terms |
| :--- | :--- | :---: | :---: | :--- |
| **1. Pure Rolling** | $0.0\text{--}3.0\text{ m/s}$ | $0.0\text{ s}$ (continuous) | Minimal ($\text{COT} \le 0.25$) | Wheel motors drive hub; legs hold rigid nominal stance. |
| **2. Swizzle Pumping** | $3.44\text{--}4.5\text{ m/s}$ | $0.0\text{ s}$ (continuous) | Low ($\text{COT} \approx 0.35$) | Hip abduction/adduction resolves lateral force forward. |
| **3. Push-Glide Sprint** | $4.0\text{--}6.0\text{ m/s}$ | $150\text{--}220\text{ ms}$ | Moderate ($\text{COT} \approx 0.45$) | Kinematic utility resets leg; positive power rewards glide. |
| **4. Stall Step Clear** | $10\text{ cm}$ obstacle collision | $250\text{--}350\text{ ms}$ lift | Transient spike only | Stall gate activates front leg lift $> 12\text{ cm}$ and body vertical lift. |

---

## 3. The 2-Fold+ Curriculum Architecture (Verified in Code)

The codebase has completely replaced the HACL Grid with the **2-Fold+ Curriculum** (`tests/test_twofold_curriculum.py` passing 25/25 tests).

### 3.1 Fold 1: Adaptive Banded Range Curriculum (`twofold_curriculum.py`)
1. **Decoupled Speed Progression:** Replaced `speed_from_terrain_level` with `twofold_command_curriculum`.
2. **Dual-Banded Gating Accumulators:**
   - *High Band:* $|v_{\text{cmd}}| > \max(0.75 \cdot \text{cap}, 0.5\text{ m/s})$ with relative error bar $x_{\text{up, rel}} = 0.20$ and absolute floor $x_{\text{up, abs}} = 0.15\text{ m/s}$.
   - *Low Band:* $0.15\text{--}0.50\text{ m/s}$ with `lo_err_max = 0.25 m/s`; guards against low-speed overspeeding.
   - *Standing Watch:* `stand_speed_max = 0.25 m/s`; verifies zero drift when stationary.
   - *Hysteresis & Shrinking:* Step interval 350 steps. Requires 2 consecutive passes, fall fraction $< 15\%$. Shrinks cap if falls $> 30\%$.
3. **Quasi-Static Rollover Yaw Cap:** Enforces $\omega_{\max}(v) \le \min(\omega_{\text{range}}, 3.0 / \max(|v|, 0.3))$, binding at $\sim 0.88\text{ rad/s}$ at $3.4\text{ m/s}$ and $\sim 0.60\text{ rad/s}$ at $5.0\text{ m/s}$ to prevent rolling over with high-payload COM.

### 3.2 Fold 2: Dynamic Command Generator (`twofold_commands.py`)
1. **Acceleration Ramping:** Ramps commands toward target $v^*$ at $a_{\max} \sim U[1.0, 4.0]\text{ m/s}^2$.
2. **ACS Leash (`leash_frac = 0.75`):** Clamps commanded speed to $v_{\text{meas}} \pm 1.0\text{ m/s}$, preventing shock falls from rest.
3. **Standing-Start Dash Lane (`dash_frac = 0.20`):** Target $v^* \sim U[0.7, 1.0] \cdot \text{cap}$ directly trains the 100m sprint from rest.
4. **Delayed Yaw (`delayed_yaw_frac = 0.50`):** Yaw targets activate after random $1\text{--}3\text{ s}$ delay, ensuring straight-line sprint stability.
5. **Specialized Lanes:** Standing (10–15%), Dash (20%), Low-speed (15%), At-cap (25%), Probe (5%).

### 3.3 Fold 3: Robustness Phase-In (rho Level)
Payload COM ($\pm 7\text{ cm}$ xy, $+14\text{ cm}$ z), lateral pushes ($250\text{ N} \times 0.1\text{ s}$ in `disturbances.py`), and friction ($0.3\text{--}1.5$) scale with level $\rho \in [0, 1]$ only while speed and fall metrics pass.

---

## 4. Concrete Code Gaps & Actionable Modifications

To operationalize the 2-fold curriculum with push-glide and swizzles, the following 3 surgical additions must be made:

```python
# GAP 1: Speed-Gate Hip Deviation (Unlocks SKATER Lateral Swizzles)
# In twofold_curriculum_cfg.py, w_hip_dev = -0.4 is rigid at high speed.
# Fix: In common_fix_rewards.py, wrap joint_deviation_hip with speed gating:
def joint_deviation_hip_speed_gated(
    env, command_name="twist", gate_lo=2.5, gate_hi=3.4, relax=0.95
):
  r = mjlab_mdp.joint_pos_limits(env)  # nominal hip deviation
  cmd_vx = env.command_manager.get_command(command_name)[:, 0].abs()
  scale = 1.0 - relax * torch.clamp(
      (cmd_vx - gate_lo) / (gate_hi - gate_lo), 0.0, 1.0
  )
  return r * scale  # drops from -0.4 down to -0.02 at speed!


# GAP 2: Chamorro Stall Recovery on 10cm Obstacles
# In highspeed_twofold_env_cfg.py (apply_common_fixes), add stall reflexes:
R["body_lift_when_stalled"] = RewardTermCfg(
    func=gpr.body_lift_when_stalled,
    weight=0.50,
    params={
        "command_name": "twist",
        "body_velocity_threshold": 0.30,
        "max_assist_rate": 0.50,
    },
)
R["feet_clearance_when_stalled"] = RewardTermCfg(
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

# GAP 3: Bjelonic Kinematic Stride Trigger
# In common_fix_rewards.py, reward foot liftoff when reach > d_max at speed:
def kinematic_leg_utility_stride(
    env, sensor_name="wheels_ground_contact", d_max=0.34, v_thresh=3.2
):
  cmd = env.command_manager.get_command("twist")
  gate = (cmd[:, 0].abs() > v_thresh).float()
  robot = env.scene["robot"]
  wheel_b = robot.data.body_pos_b[:, robot.data.wheel_body_ids, :]
  hip_b = robot.data.body_pos_b[:, robot.data.hip_body_ids, :]
  reach = torch.norm(wheel_b - hip_b, dim=-1)
  is_airborne = (env.scene[sensor_name].data.current_air_time > 0.02).float()
  over_reach = torch.clamp((reach - (d_max - 0.05)) / 0.05, 0.0, 1.0)
  return gate * torch.sum(over_reach * is_airborne, dim=-1)


R["kinematic_stride"] = RewardTermCfg(
    func=cfr.kinematic_leg_utility_stride, weight=0.35
)
```

---

## 5. Master Reward & Penalty Specification Table

| Term Name | Weight | Function / Source | Target Mechanics & Scientific Rationale |
| :--- | :---: | :--- | :--- |
| `track_lin_vel_x_exp` | **+2.50** | `xr.track_lin_vel_x_percmd_exp` | Exponential speed tracking kernel; std_max tied statically to hard limit (6.0 m/s). |
| `directional_progress` | **+1.50** | `cfr.directional_progress_segmented` | Capped at commanded speed (fixes bug where overspeeding paid more than tracking). |
| `wheel_air_dwell` | **-1.00** | `cfr.wheel_air_dwell_speed_gated` | Speed-gated (relax=0.9 above 2.5 m/s). Allows push-glide strides & obstacle lifts. |
| `cost_of_transport` | **-0.40** | `cfr.cost_of_transport` | **DeepSkate:** $P_{\text{mech}} / (m \cdot g \cdot \max(|v|, 0.5))$. Zero work on rolling crouch; rewards glides. |
| `kinematic_stride` | **+0.35** | `cfr.kinematic_leg_utility_stride` | **Bjelonic:** Rewards foot liftoff when wheel reaches reach limit $d > 0.34\text{ m}$ at high speed. |
| `feet_clearance_when_stalled` | **+1.00** | `gpr.feet_clearance_when_stalled` | **Chamorro:** Forces front feet $> 12\text{ cm}$ elevation when forward velocity stalls at 10cm step. |
| `body_lift_when_stalled` | **+0.50** | `gpr.body_lift_when_stalled` | **Chamorro:** Imparts upward base vertical velocity to clear front chassis over 10cm step. |
| `joint_deviation_hip` | **-0.40** | `cfr.joint_deviation_hip_speed_gated` | **Speed-Gated:** Rigid -0.4 at rest; relaxes to -0.02 at speed for SKATER lateral swizzles. |
| `track_ang_vel_z_lin` | **+1.00** | `cfr.track_ang_vel_z_lin` | Provides linear gradient beyond $0.5\text{ rad/s}$ error where exp kernel vanishes. |
| `fall_penalty` | **-250.0** | `envs_mdp.is_terminated` | Trip at 70 deg orientation + -5.0 fall penalty (-250 x dt 0.02) prevents falling exploits. |

---

## 6. Architecture Mapping & Phased Execution Protocol

* **Launch Command:** `TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold scripts/train_hs_dhav1w.sh`
* **Phase 1 (Iterations 0 – 1500):** 2-Fold cap walks to $4.0\text{ m/s}$ on flat/rough ground with ACS leash active. Hip swizzles and initial push-glide emerge.
* **Phase 2 (Iterations 1500 – 3000):** $10\text{ cm}$ discrete obstacles active; stall-gated clearance carrots pop front feet over curbs. Cap walks to $5.0\text{ m/s}$.
* **Phase 3 (Iterations 3000 – 4500):** Full cap opens to $6.0\text{ m/s}$. Robustness level $\rho$ advances (payload $\pm 7\text{ cm}$, $250\text{ N}$ pushes). Cost of transport penalty enforces glide phases.
* **Verification:** Export final TorchScript model via `python scripts/export_final.py --checkpoint logs/him_rsl_rl/.../model_*.pt --check submission/final.pt`.

---

## 7. Privacy & Submission Verification

1. **Strict Anonymity:** All author, committer, and branch metadata strictly technical (Team 8914). Zero personal names, emails, or laptop handles.
2. **Zero Autonomous Git Actions:** All git checkouts, branch creation, commits, and pushes remain under explicit user execution.
3. **Private Repository Scope:** All models and artifacts isolated in private team repositories.
