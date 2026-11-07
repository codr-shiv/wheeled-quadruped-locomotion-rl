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

---

## 8. Revision v3: review against the two papers and the code (final plan)

This section supersedes the conflicting parts above. Sections 1–7 are kept for
history; the PDF copy is **not** updated.

### 8.1 What the two papers actually say

**Bjelonic et al., arXiv 2010.06322 (IROS 2021), Whole-Body MPC and Online Gait Sequence Generation.**
- Each leg has a *kinematic utility*, an ellipse around the wheel's reference position:
  `u_i = 1 - sqrt((e_par / λ_par)^2 + (e_perp / λ_perp)^2)`.
  - `e_par` and `e_perp` are the wheel's position error along and across its rolling direction.
  - `λ_par` and `λ_perp` are the half-axes, set by kinematic reach.
- A leg stays on the ground while `u_i ≥ ū`. Below that threshold it gets a swing phase of constant duration.
- **Neighbouring-legs rule:** a leg may only swing if its neighbours (front/rear pair and left/right pair) are in contact. This restricts gaits to pure driving, static gaits (three wheels down) and hybrid trotting.
- **Results:**
  - Cost of transport is up to 85 % lower than with periodic stepping, because the robot steps only when a leg runs out of reach.
  - Maximum reliable speed is 2.5 m/s, which is MPC, not RL.
- The paper never mentions skating or propulsion. Its utility is a *recovery* trigger. Plan §2's formula (`1 - ||p_wheel - p_hip|| / d_max` with `d > 0.34 m`) is not the paper's.

**Chamorro et al., arXiv 2402.06143 (2024), RL for Blind Stair Climbing with Legged and Wheeled-Legged Robots.**
- **Position-based task, not velocity tracking.** The main reward is paid only in the last `T_r = 2 s`:
  `r = (1/T_r) * 1/(1 + ||x - x_goal||^2)`, with weight 10.
- **Shaping terms:**

  | Term | Condition | Value | Weight |
  |---|---|---|---|
  | stall | `‖v‖ < 0.1 m/s` and `‖x - x_goal‖ > 0.5 m` | −1 | 1.0 |
  | pos-bias | — | cosine of velocity toward goal | — |
  | face-goal | — | — | 0.1 |

- **Mechanism:** the robot may slow down at a step and catch up afterwards. That freedom is what makes blind step-reflexes emerge; pure velocity tracking did not produce them.
- **Asymmetric actor-critic:** the critic gets heights, contact forces and friction. Without it, step success fell to about 0.
- **Other details:**
  - A boolean "stair mode" observation.
  - About 20 ms control-delay randomisation.
  - Too much friction teaches wheel grip-climbing that does not transfer.
  - Discrete obstacles up to 10 cm.
- The paper's stall definition is not the plan's "85 % attenuation" rule. That rule is our own idea; it is kept below and labelled as ours.

**Neither paper is about skating.** "Skating" past 3.44 m/s comes from combining them with the physics in §1.1:
1. A wheel rolling at its 40 rad/s limit moves its hub at up to 3.44 m/s.
2. If the stance leg sweeps that hub **backwards relative to the body** at speed `s`, the body moves at `3.44 + s`.
3. The sweep runs the leg out of reach, so Bjelonic's utility falls and the leg must swing forward in the air to recover.
4. That stroke–recover cycle, with diagonal pairs to obey the neighbour rule, is a roller-skating trot.

The RL policy has to discover it. These terms make it findable but do not guarantee 5 m/s.

### 8.2 Changes to the plan

| Plan item | Decision | Why |
|---|---|---|
| §2.1 leg utility `1-d/d_max` | **Replace** with Bjelonic's ellipse. Error = axle position in the body frame minus the default-stance axle position (FK of the MJCF). | Matches the paper. Separate along/lateral half-axes. Stateless, so it needs no touchdown memory. |
| `kinematic_leg_stride` (+0.35) | **Replace** with `leg_utility_swing` (+0.5): an airborne leg earns `(ū-u)/ū` (positive when out of reach, negative when not needed), and a grounded leg with `u<0` is penalised. | Bjelonic's lift-off rule as a reward. Also penalises needless steps, which helps CoT. |
| *(missing)* | **Add** `neighbor_swing` (−0.5): adjacent pairs airborne at once. | Bjelonic's neighbouring-legs rule. Allows only driving, tripod and trot. |
| *(missing)* | **Add** `stance_leg_push` (+0.3): rearward axle speed relative to the body while in contact, active only for commands above about 3.0–3.6 m/s. | Our addition, not from the papers. It gives the stroke half of the cycle a gradient. |
| `feet_clearance_when_stalled`, `body_lift_when_stalled` | **Drop.** Use Chamorro's formulation instead: `segment_position_goal` (+2.0) and `position_stall` (−1.0). The position reference is the command integrated over each 7 s segment in the world frame. | This is the mechanism the paper credits for step reflexes. Hand-made lift rewards are what it argues against. |
| stall relax 0.85 on `wheel_air_dwell` | **Keep.** It already exists in `xr.wheel_air_dwell` as `stall_relax` / `stall_relax_hold`; only parameters are set. | Stepping onto a 10 cm obstacle happens at low speed, where the speed gate is off. |
| `joint_deviation_hip` −0.005 | **Change.** Keep the code's −0.4, but speed-gate it with relax 0.9 above 2.5–3.4 m/s command. | Swizzle is only needed at speed; standing stance stays strict (README). |
| `mechanical_power_pos` | **Drop.** | `cost_of_transport` (−0.4, per metre) is already active and is the judged metric. |
| Boolean stair mode (Chamorro) | **Not possible.** | It needs an extra actor input, and the actor is fixed at 360-d. |
| Control-delay randomisation (Chamorro) | **Already done.** | Actuators have a 1–4 step delay (`DHAV1W_*_DELAYED_CFG`). |
| Privileged critic (Chamorro) | **Already done.** | The critic has a height scan, base velocity and foot terrain history. Not extended, so warm starts stay valid. |
| Friction up to 1.5 (Fold 3) | **Lower** the top to 1.25 in the skate task. | Chamorro: high friction teaches wheel grip-climbing that does not transfer. |
| §6 iteration-scheduled phases | **Drop.** The two-fold gates already advance speed and robustness on measured performance. | Performance gates beat a fixed schedule. |
| §5 reward weights | Use the code's values. | §5 disagrees with `CommonFixesCfg`; the code is what trains. |

### 8.3 Where it lives

- **Task:** a new task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`. It is TwoFold plus the terms above, so TwoFold stays available as the baseline for comparison.
- **Values:** `SkateCfg` in `config/dhav1w/twofold_curriculum_cfg.py`, each with an on/off flag.
- **Terms:** `mdp/skate_rewards.py`.
- **Tests:** `tests/test_skate_rewards.py`.
- **Policy contract unchanged:** 360-d in, 16-d out, same MLP. The exporter and `deploy.yaml` are untouched.

### 8.4 Revision v4: robustness first, denser rewards

**Robustness before speed.** The problem statement's operating conditions are trained before speed rises past 2 m/s.

- **Before:** `rho` started only at `cap_x = 2.0` and reached 1 at 3.4 m/s.
- **Now (skate task):** `rho` rises on every healthy decision from the first iteration, and `cap_x` is held at 2.0 m/s until `rho = 1` (`TwoFoldCurriculumCfg.rho_first`).

What each condition looks like at `rho = 0` and `rho = 1`:

| Condition | `rho = 0` | `rho = 1` (problem statement) |
|---|---|---|
| COM shift | ±2.5 cm xy, +10 cm z | ±7 cm xy, +14 cm z |
| Push | 50–120 N | 150–300 N for 0.08–0.12 s (PS: 250 N × 0.1 s) |
| Friction | 0.3–1.2 | 0.15–1.25 |
| Payload mass | −1 to +12 kg from the start | same |

- **Payload detail:** the PS minimum is 10 kg on top. 10 % of envs carry no payload, so the unloaded robot is still seen.
- **Already active from the start:** obstacles up to 10 cm, rough ground, and a 1–4 step actuator delay.
- **Falls at speed:** the forward gate allows 8 % falls (instead of 15 %) once `cap_x ≥ 3.4`.

**Wheels: no free-wheel stage.** The wheel motor is `τ ≤ 14·(1 − ω/45)` N·m (`dc_motor_clip`), so above 45 rad/s, i.e. 3.87 m/s of rolling, a grounded wheel can only brake. At 5 m/s of pure rolling that is about 50 N per wheel. Skating therefore means keeping each grounded hub below about 3.4–3.9 m/s while the leg sweeps it backwards. A stage with unpowered wheels:
1. would change the actuator model the policy trains on, which the rules forbid;
2. would remove nothing physical, since joint damping and friction are in the MJCF;
3. would teach wheel commands the second stage must unlearn.

The policy can already free-wheel by commanding its wheel target equal to the wheel's current speed, which gives zero motor torque. Staging is automatic in one run:
1. `rho` rises to 1 at ≤ 2 m/s.
2. `cap_x` climbs to the rolling limit.
3. The anti-lift penalties relax with command speed (2.5–3.4 m/s).
4. `stance_leg_push` switches on per wheel as that wheel nears 40 rad/s.

**New and changed terms (skate task):**

| Term | Weight | What |
|---|---|---|
| `position_progress` | +0.5 | `(‖e‖ₜ₋₁ − ‖e‖ₜ)/dt` on the Chamorro position error. It is potential-based, so it shifts no optimum; it pays every step. |
| `stance_leg_push` | +0.3 | Now gated per wheel by speed (34 → 40 rad/s) instead of by command. |
| `cost_of_transport` | −0.4 × s | `s = 1` up to cap 3.0, falling to 0.3 at 3.4, back to 1 at 5.0 m/s. |
| `touchdown_slip` | −0.05 | `Σ` over landings of `‖v_axle,x − ω r‖ / dt`, so a wheel learns to spin up before it lands. |
| `ang_vel_xy` | −0.05 × (1 → 3) | The roll/pitch-rate penalty scales up as the command goes from 2 to 5 m/s. |

**Anti-stall (v4.1):** speed unlocks at `rho ≥ 0.8`, or after 60 curriculum decisions held at the 2 m/s lock (about 900 iterations), whichever is first. Once open it stays open, even if `rho` later retreats. `rho` keeps rising to 1 after the unlock, and continues rising while top-band falls are at or below 12 % (was 10 %). Without this, a long spell of falls just above 10 % could leave the forward cap at 2 m/s for a whole unattended run.

### 8.5 Revision v5: after run 1 (`skate_overnight`, iterations 0–900)

**Diagnosis.** Reward fell at every check from iteration 200 to 900 (19.9 → 0.1), while top speed held at about 3.2 m/s.
- **Two difficulty ramps ran at once:** `rho` went 0 → 0.8, and the terrain level went 0.9 → 8.2 of 20.
- **`touchdown_slip` grew fastest** (−0.10 → −0.32): it punished terrain bounces and leg lifts.
- **Smoothness and action-rate penalties reached about −1.0/s,** roughly as large as tracking.

**Changes (skate task):**

| Change | Why / source |
|---|---|
| Terrain held at row ≤ 5 of 20 until speed unlocks | One ramp at a time (diagnosis above). |
| `rho_step` 0.05 → 0.025 | A gentler robustness ramp. |
| Smoothness and action-rate weights × 0.5 | Penalty-dominated rewards make policies conservative. Rapid Locomotion (Margolis et al., RSS 2022; 3.9 m/s on a real quadruped) keeps action rate about 1 % of tracking. |
| `touchdown_slip` −0.05 → −0.02; only after ≥ 0.05 s of air; ramped in at 2–3 m/s | Punishes slipping landings of real strides at speed, not bounces. |
| New `stride_air_time` (+0.5): `clamp(t_air − 0.10, 0, 0.30)` at touchdown, at 3.0–3.6 m/s and above | Feet air-time reward from legged_gym (Rudin et al., CoRL 2022), also used in Rapid Locomotion. Rewards real recovery strides; capped so it never pays for hanging in the air. |

**Considered, not adopted:**
- **World-frame commands** (quadruped skating co-design, arXiv 2603.18408): they would change the command semantics of the fixed observation.
- **Motor-strength randomisation** (Rapid Locomotion, ATRos): the problem statement says not to focus on unit-to-unit differences.
- **`‖τ‖²` per distance as the energy term** (2603.18408): our CoT already uses mechanical power `|τ q̇|`, which Fu et al. (CoRL 2021) show drives natural gait emergence.

### 8.6 Revision v6: exploration noise, alive bonus, filtered tracking

**Diagnosis from both runs.**
- **Action std rose throughout training:**
  - run 1: 0.55 → 0.72 by iteration 900;
  - run 2: 0.55 → 0.78 by iteration 300;
  - wheel dimensions in run 2: 0.9 → 1.38, about ±7 rad/s of wheel-target noise.
- **The entropy loss climbed** from 12 to 17.7. As the randomisation got harder, the entropy bonus beat the return signal.
- **The extra noise fed the penalties that grew fastest:** smoothness, action rate and slip.
- **The learning rate was healthy:** adaptive, about 2–4 × 10⁻⁴.

**Validated references with published reward tables:**
- **SKATER** (Gu et al., arXiv 2601.04948; PPO, humanoid on roller skates, 22 terms): linear tracking 3.2, alive 0.15, action rate −0.05, wheel axial slip −0.1.
- **Roller-skating AMP-PPO** (Cheng et al., arXiv 2607.10815; Push/Pump Glide):
  - weights: survival 0.5, x-tracking 12.0, action rate −0.004;
  - tracking on a first-order filtered velocity, `v_f = 0.9 v_f + 0.1 v`;
  - contact-timing terms phased in over training.

**Changes (skate task only; TwoFold and Phase1 are unchanged):**

| Change | Why |
|---|---|
| PPO `entropy_coef` 0.01 → 0.005; wheel std cap 4.0 → 2.0 (`dhav1w_skate_ppo_runner_cfg`) | The rising noise is the root cause. |
| `alive` +0.5 per second | Both PPO skating papers use one. Without it, a negative per-step reward makes falling attractive; run 1 ended with negative mean reward. |
| `track_lin_vel_x_filtered` +0.5: forward tracking on the low-pass speed | Push-glide speed oscillates within each stroke (2607.10815). |
| `smoothness_scale` 0.5 → 0.75 | Run 2's noise rose fastest with the full halving. |

**Not adopted:** SKATER's wheel axial (sideways) slip penalty. Our wheels can't steer, so every yaw command scrubs them sideways; the penalty would fight yaw tracking.
