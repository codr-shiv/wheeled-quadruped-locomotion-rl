# High-Speed Locomotion & Obstacle Traversal Architecture
## Breaking the 3.44 m/s Actuator Ceiling via Hybrid Push-Glide Kinematics, Continuous Swizzles, and Stall-Gated Elevation

**Target Platform:** xTerra DHAV-Hy (16-DoF Wheeled Quadruped)  
**Target Velocity:** $\ge 5.0\text{ m/s}$ (Ceiling: $5.2\text{ m/s}$)  
**Obstacle Clearance:** $10.0\text{ cm}$ Discrete Step Terrain  
**Status:** Approved Technical Implementation Specification  

---

## 1. Executive Summary & Physical Bottlenecks

The xTerra DHAV-Hy high-speed locomotion challenge requires developing an end-to-end RL control policy that achieves maximal forward velocity ($\ge 5.0\text{ m/s}$), low Cost of Transport ($\text{COT} \le 0.45$), and robust traversal over $10\text{ cm}$ discrete obstacles. Standard rolling locomotion in the current repository reaches an insurmountable speed barrier at **$3.44\text{ m/s}$** and experiences severe kinetic jamming when encountering $10\text{ cm}$ obstacles.

### 1.1 The Mathematical Derivation of the 3.44 m/s Speed Barrier
The DHAV-1W platform features four driven wheel hubs with a calibrated physical radius of $r_{\text{wheel}} = 0.086\text{ m}$ and maximum rotational velocity limit $\omega_{\max} = 40.0\text{ rad/s}$ (governed by actuator torque curves in `dhav1w_constants.py`). Under pure passive or motor-driven rolling without leg striding, forward velocity is bounded by:

$$v_{\text{pure-roll}} = \omega_{\max} \times r_{\text{wheel}} = 40.0\text{ rad/s} \times 0.086\text{ m} = 3.440\text{ m/s}$$

Attempting to exceed $3.44\text{ m/s}$ purely by driving wheel velocity produces counter-electromotive force saturation and reverse braking torque. To reach **$5.0 - 5.2\text{ m/s}$**, forward kinetic energy must be supplied by the 12 revolute leg joints (hip abduction, hip pitch, knee pitch).

### 1.2 The 10 cm Obstacle Collision Wall
The challenge terrain features discrete step obstacles and curbs up to $h_{\text{obs}} = 0.10\text{ m}$ ($10\text{ cm}$). Because the wheel radius is only $r_{\text{wheel}} = 0.086\text{ m}$ ($8.6\text{ cm}$), the wheel axle center sits at $8.6\text{ cm}$ above ground. When a rolling wheel impacts a $10\text{ cm}$ step face, the contact point occurs *above the axle height*. Consequently, the ground normal contact force vector points horizontally backwards into the chassis:

$$F_{\text{normal}, x} = - |F_N| \cdot \cos(\theta) < 0, \quad \text{where } \theta = \arcsin\left(\frac{h_{\text{obs}} - r_{\text{wheel}}}{r_{\text{wheel}}}\right) > 0$$

No amount of forward wheel torque can roll over this step face; forward torque simply drives the tire downward into the corner. Continuous-contact rolling becomes mechanically locked. Overcoming $10\text{ cm}$ obstacles strictly requires a **swing recovery phase** where the front feet elevate $z_{\text{foot}} \ge 0.12\text{ m}$ to step over the vertical lip.

---

## 2. Scientific Foundations: Synthesizing the Two Research Paradigms

### 2.1 Paper Paradigm A: Push-Glide & Mechanical Energy Minimization
* **Bjelonic et al. (ETH Zurich, IROS 2021)**: *"Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots"* ([arXiv:2010.06322](https://arxiv.org/abs/2010.06322))
* **Petri & Lacey / DeepSkate (IEEE ICRA 2024)**: *"DeepSkate: Reinforcement Learning of a Robust Controller for Energy Efficient Quadruped Skating"* ([DOI: 10.1109/ICRA57147.2024.10610738](https://ieeexplore.ieee.org/document/10610738))

#### Core Concept 1: Kinematic Leg Utility ($u_i$)
During high-speed rolling, as the wheels push against the ground, the contact point moves rearward relative to the base frame. As the wheel approaches its maximum backward reach limit $d_{\max} \approx 0.35\text{ m}$, joint limits prevent further propulsion. Bjelonic et al. formulate **Kinematic Leg Utility** $u_i \in [0, 1]$:

$$u_i = \max\left(0, 1 - \frac{\|\mathbf{p}_{\text{wheel}, i}^B - \mathbf{p}_{\text{hip}, i}^B\|}{d_{\max}}\right)$$

When $u_i \to 0$, the leg enters a reach singularity. Rather than imposing an arbitrary periodic clock, Bjelonic uses utility depletion to trigger liftoff and swing recovery. Rewarding foot unsticking when $u_i < 0.15$ allows the robot to break through $3.44\text{ m/s}$ asynchronously without destroying natural glide dynamics.

#### Core Concept 2: Positive Mechanical Work Optimization
Standard RL locomotion utilizes an $L_2$ torque regularization term $- w \sum \tau_j^2$. This heavily penalizes the static joint torques required to maintain a low stance on rolling wheels, even when zero mechanical work is being performed. Petri & Lacey demonstrated that replacing or augmenting torque penalties with **Positive Mechanical Power**:

$$P_{\text{mech}} = \sum_{j=1}^{16} \max(0, \; \tau_j \cdot \dot{q}_j)$$

allows the robot to maintain an extended, rigid rolling stance at zero cost. Energetic expense is only priced during active leg extension. This forces the policy to discover **ballistic glide phases**, reducing Cost of Transport by **70.9%** compared to trotting.

---

### 2.2 Paper Paradigm B: Continuous Swizzling & Blind Obstacle Clearance
* **SKATER (2026)**: *"SKATER: Synthesized Kinematics for Advanced Traversing Efficiency on a Humanoid Robot via Roller Skate Swizzles"* ([arXiv:2601.04948](https://arxiv.org/abs/2601.04948))
* **Chamorro et al. (ICRA 2024)**: *"Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots"* ([arXiv:2402.06143](https://arxiv.org/abs/2402.06143))

#### Core Concept 1: Non-Holonomic Lateral Swizzle Propulsion
Wheels exhibit extreme directional friction anisotropy: rolling resistance is minimal ($\mu_{\text{roll}} \approx 0.01$), while lateral scrub friction is substantial ($\mu_{\text{lat}} \approx 0.6 - 0.8$). By oscillating the hip abduction joints in sinusoidal antiphase, inward-outward lateral ground forces resolve along the non-holonomic wheel direction into forward propulsion:

$$F_{\text{thrust}, x} \approx \sum_{i=1}^4 F_{\text{contact}, y, i} \cdot \sin(\theta_{\text{yaw}, i})$$

This produces forward acceleration beyond $3.44\text{ m/s}$ with **zero air time ($t_{\text{air}} = 0\text{ s}$)**, completely bypassing foot-strike impact shock and ground bounce losses.

#### Core Concept 2: Stall-Gated Blind Step Clearance
When encountering a discrete vertical obstacle, a blind quadruped cannot see the step. Chamorro et al. detect the collision kinematically using the **Stall Gate**:

$$\text{Stall} = ( \|\mathbf{v}_{xy}^{\text{cmd}}\| > v_{\text{thresh}} ) \land ( \mathbf{v}_{\text{base}} \cdot \hat{\mathbf{v}}^{\text{cmd}} < 0.20 \cdot \|\mathbf{v}_{xy}^{\text{cmd}}\| )$$

When Stall is asserted, standard airborne penalties are attenuated, and specific vertical carrots activate: `body_lift_when_stalled` (upward momentum) and `feet_clearance_when_stalled` (raising front feet $> 12\text{ cm}$). Once the front wheels crest the step edge, the stall condition clears, and rolling traction resumes immediately.

---

## 3. Deep Codebase Audit: Root Causes of Previous Failures

1. **The `wheel_air_dwell` Grace Window Suffocation:** In `phase1_env_cfg.py` (line 250), `wheel_air_dwell` has `grace: 0.01` (10 ms) with penalty weight `-1.0`. A leg taking a push-glide stride requires 150 - 200 ms in the air. At 10 ms grace, any attempted stride incurs a massive penalty after 0.05 s, strictly forcing all four wheels to stay glued to the floor.
2. **Strict Hip Abduction Immobilization:** In `phase1_env_cfg.py` (line 274), `joint_deviation_hip` penalizes deviation from nominal (0.0 rad) with weight `-0.04`. This mathematically forbids the hip abduction/adduction movements required for swizzling thrust.
3. **L2 Torque Surcharge vs Mechanical Work:** In `phase1_env_cfg.py` (line 232), `joint_torques_l2` applies `weight: -2.0e-5`. Holding a deep crouching stance on rolling wheels costs torque squared, discouraging the policy from adopting the low-slung, extended posture necessary for skating propulsion.
4. **Omission of Obstacle Step Terrain & Incompatible Drop Terrain:** In `phase1_highspeed_env_cfg.py` (lines 138-144), 20% of environments spawn on `drop2m` (a 2.0 m sheer cliff drop), resulting in frequent terminal falls at high speed. Conversely, discrete 10 cm step columns are completely missing from the generator.
5. **Dormant Chamorro Stall-Recovery Functions:** In `go2_parity_rewards.py` (lines 1229-1320), full implementations of `body_lift_when_stalled`, `stall_gate`, and `feet_clearance_when_stalled` exist but are not wired into `phase1_highspeed_env_cfg.py`.

---

## 4. Line-by-Line Code Modifications

### 4.1 Master Curriculum: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py`
```python
@dataclass(frozen=True)
class GridCurriculumCfg:
    # Velocity Milestones (Breaking through 3.44 m/s barrier)
    level_targets: tuple[float, ...] = (1.0, 2.0, 3.0, 3.44, 4.0, 4.6, 5.2)
    max_forward_speed: float = 5.2          # Target high-speed sprint ceiling
    gating_mode: str = "lin_vel_x"           # Strict forward speed progression
    gating_threshold: float = 0.82           # Promotes when 82% target achieved
    episode_length_s: float = 12.0          # Extended from 8.0s for glide phases
    track_std_max_x: float = 1.2            # Kernel width scales with 5.2 m/s
    track_avg_std_max: float = 1.0          # Prevents gradient collapse at speed
```

### 4.2 Master Environment Config: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py`
```python
# 1. Replace 2m suicide drop with discrete obstacles & steps (up to 10 cm)
sub_terrains = {
    "flat": BoxFlatTerrainCfg(proportion=0.25),
    "random_rough": HfRandomUniformTerrainCfg(proportion=0.35, noise_range=(0.005, 0.08)),
    "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(proportion=0.15, slope_range=(0.0, _SLOPE_TAN)),
    "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(proportion=0.15, inverted=True),
    "discrete_steps": HfSteppedTerrainCfg(proportion=0.10, step_height_range=(0.04, 0.10)),
}

# 2. Dwell Window Relaxation (Push-Glide Strides & Obstacle Liftoff)
cfg.rewards["wheel_air_dwell"].params.update({
    "grace": 0.18,              # 180 ms grace window allows natural strides
    "ramp": 0.08,               # Gradual saturation curve
    "stall_relax": 0.85,        # Attenuates penalty by 85% when stalled at 10cm step
    "stall_relax_hold": 0.30,   # Holds relaxation for 300ms while clearing obstacle
})

# 3. Hip Deviation Relaxation (Permits Lateral Swizzles)
cfg.rewards["joint_deviation_hip"].weight = -0.005  # Relaxed from -0.04

# 4. Activate Chamorro Stall-Recovery Reflexes
cfg.rewards["body_lift_when_stalled"] = R(
    func=gpr.body_lift_when_stalled,
    weight=0.50,
    params={"command_name": "twist", "body_velocity_threshold": 0.30, "max_assist_rate": 0.50}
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
    }
)

# 5. DeepSkate Positive Mechanical Work Optimization
cfg.rewards["joint_torques_l2"].weight = -5.0e-6    # Scaled down 4x
cfg.rewards["mechanical_power_pos"] = R(
    func=xr.mechanical_power_pos,
    weight=-1.0e-4,
    params={"asset_cfg": SceneEntityCfg("robot")}
)
```

### 4.3 Kinematic Leg Utility Stride Function: `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`
```python
def kinematic_leg_utility_stride(
    env: ManagerBasedRlEnv,
    sensor_name: str = "wheels_ground_contact",
    d_max: float = 0.34,
    command_name: str = "twist",
    v_thresh: float = 3.2,
) -> torch.Tensor:
    """Rewards lifting leg when reaching posterior kinematic singularity at high speed."""
    cmd = env.command_manager.get_command(command_name)
    vx_cmd = cmd[:, 0].abs()
    active_gate = (vx_cmd > v_thresh).float()
    
    robot = env.scene["robot"]
    # Wheel position in base frame [B, 4, 3]
    wheel_pos_b = robot.data.body_pos_b[:, robot.data.wheel_body_ids, :]
    hip_pos_b = robot.data.body_pos_b[:, robot.data.hip_body_ids, :]
    reach_dist = torch.norm(wheel_pos_b - hip_pos_b, dim=-1)  # [B, 4]
    
    sensor = env.scene[sensor_name]
    is_airborne = (sensor.data.current_air_time > 0.02).float() # [B, 4]
    over_reach = torch.clamp((reach_dist - (d_max - 0.05)) / 0.05, min=0.0, max=1.0)
    
    # Reward lifting when over-extended
    stride_reward = torch.sum(over_reach * is_airborne, dim=-1)
    return active_gate * stride_reward
```

---

## 5. Master Reward & Penalty Specification Table

| Term Name | Weight | Source / Function | Target Behavioral Mechanics & Scientific Purpose |
| :--- | :---: | :--- | :--- |
| `track_lin_vel_x_exp` | **+2.50** | `xr.track_lin_vel_x_percmd_exp` | Primary exponential speed tracking. Scaled dynamically with grid target up to 5.2 m/s. |
| `directional_progress` | **+1.50** | `xr.directional_progress` | Pure linear displacement along commanded heading vector; maintains strong gradient. |
| `wheel_air_dwell` | **-1.00** | `xr.wheel_air_dwell` | **Modified:** grace=0.18s, stall_relax=0.85. Permits push-glide strides & obstacle lifts. |
| `mechanical_power_pos` | **-1.0e-4** | `xr.mechanical_power_pos` | **DeepSkate:** Penalizes $\max(0, \tau \cdot w)$. Zero cost on rolling stance; forces glide phases. |
| `kinematic_leg_stride` | **+0.35** | `xr.kinematic_leg_utility_stride` | **Bjelonic:** Rewards foot liftoff when wheel reaches reach limit $d > 0.34\text{ m}$ at high speed. |
| `feet_clearance_when_stalled` | **+1.00** | `gpr.feet_clearance_when_stalled` | **Chamorro:** Forces front feet to raise $> 12\text{ cm}$ when forward velocity is stalled by step. |
| `body_lift_when_stalled` | **+0.50** | `gpr.body_lift_when_stalled` | **Chamorro:** Imparts upward base vertical velocity to clear front chassis over 10cm step. |
| `joint_deviation_hip` | **-0.005** | `mjlab_mdp.joint_pos_limits` | **Loosened 8x:** Allows hip abduction $\pm 0.35\text{ rad}$ for SKATER lateral swizzling propulsion. |
| `joint_torques_l2` | **-5.0e-6** | `mjlab_mdp.joint_torques_l2` | Secondary regularization. Scaled down so mechanical power drives energy conservation. |
| `flat_orientation_l2` | **-0.25** | `mjlab_mdp.flat_orientation_l2` | Penalizes roll and pitch tilt; maintains flat chassis for stable high-speed tracking. |
| `action_rate_l2` | **-0.015** | `mjlab_mdp.action_rate_l2` | Suppresses high-frequency motor chatter; ensures smooth real-world deployability. |

---

## 6. Phased Training Execution & Verification Protocol

* **Phase 1: Flat Sprint & Swizzle Emergence (Iterations 0 – 1500):** Train on 80% flat, 20% rough terrain. Grid curriculum active from 1.0 to 4.0 m/s. Hip deviation relaxed. *Objective:* Robot masters lateral hip swizzling and breaks through the 3.44 m/s pure rolling barrier, reaching stable 4.0 m/s sprint.
* **Phase 2: Obstacle Traversal & Stride Integration (Iterations 1500 – 3000):** Inject 10 cm discrete step obstacles into terrain generator. Activate `feet_clearance_when_stalled` and `body_lift_when_stalled`. Grid target opens to 4.6 m/s. *Objective:* Policy learns to execute instantaneous front leg stepping over obstacles upon stall detection.
* **Phase 3: Energy Consolidation & Speed Ceiling (Iterations 3000 – 4500):** Full grid ceiling opened to 5.2 m/s. `mechanical_power_pos` weight ramped up to -1.0e-4. *Objective:* Emergence of extended ballistic glide phases, driving COT below 0.45 at 5.0+ m/s.

### Official Model Export & TorchScript Verification
```bash
# Export best checkpoint to submission/final.pt
python scripts/export_final.py     --checkpoint logs/rsl_rl/dhav1w_highspeed/model_4500.pt     --check submission/final.pt
```
