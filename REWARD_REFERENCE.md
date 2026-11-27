# DHAV-Hy ultimate reward reference

Final reward set for the xTerra high-speed wheeled-quadruped task. 44 reward terms in 11 behaviour groups, plus the gates, terminations and training rules they depend on. Every term is given as a formula, with what it makes the robot do and which requirement it serves. Terms that were modified are given in their final form; their pre-change version is noted in one line. Everything not in the final set is at the end, under **Ditch**.

Version 2.4, 2026-11-27. Final version, matched to `CURRICULUM_PLAN.md` v2.6. Changes are listed at the end of section 12 (12.7 for 2.0, 12.8 for 2.1, 12.9 for 2.2, 12.10 for 2.3, 12.11 for 2.4: the team's decisions D1-D19).

---

## 0. Foundations

### 0.1 Requirements the rewards serve

| ID | Requirement | Source |
| --- | --- | --- |
| P1 | Maximum forward speed (100 m dash is the main score) | PS |
| P2 | Follow vx, vy and yaw commands accurately (controllability, 30 s hardware check) | PS, xTerra review |
| P3 | Never fall, including under pushes (up to 250 N) and hard stops; a run is ranked only with zero falls | PS |
| P4 | No self-collision in any scenario (ranking condition) | PS |
| P5 | Carry 0-10 kg payload (checked to 12 kg), possibly off-centre or moving | PS |
| P6 | Terrain: 10 cm kerbs/obstacles, rough ground, grass, low friction (rain moves the final to marble tiles) | PS |
| P7 | Low cost of transport (judged from summed instantaneous motor power) | PS |
| P8 | Deployable on hardware: sensible ride height, no bobbing, wheels not tucked or behind the hips, hips not spreading, smooth motion, no unnecessary leg use, no gallop/bound/flight, still at zero command, no reliance on peak torque (derated motors) | xTerra review |
| P9 | Hold a straight line over 100 m without a camera (no drift) | PS, xTerra review |
| CG | Professor's CG design: CG height band set by speed, knees adjust height, CG xy zones (7 cm circle, trunk projection, wheel quadrilateral), hips only for sideways motion and pushes, front legs supporting, front trunk never below h/2, diagonal walking only, wheel locking on low friction | Professor |

### 0.2 Notation

| Symbol | Meaning |
| --- | --- |
| $v_x, v_y$ | trunk linear velocity in the yaw-aligned frame (m/s) |
| $\omega_z$ | yaw rate (rad/s); $\omega_x, \omega_y$ roll and pitch rates |
| $v^c_x, v^c_y, \omega^c_z$ | commanded velocities |
| $\psi$ | yaw angle; $r, p$ roll and pitch |
| $h$ | true whole-system CG height (robot + payload) above the mean wheel-contact plane |
| $h_0$ | stance CG height with the current payload |
| $d$ | horizontal distance from the trunk centre's ground projection to the CG's ground projection |
| $q_j, \dot q_j, \tau_j$ | joint position, velocity, torque; $q^0_j$ default stance |
| $a_t$ | policy action at step $t$ (16-d: 12 legs + 4 wheels) |
| $n_{air}$ | number of wheels off the ground (0-4) |
| $t^{air}_i$ | time wheel $i$ has been airborne |
| $F_i$ | contact force on wheel $i$ |
| $m, g$ | total mass incl. payload; 9.81 m/s² |
| $\mathrm{clamp}(x,a,b)$, $\mathrm{relu}(x)$ | $x$ limited to $[a,b]$; $\max(x,0)$ |
| $[\cdot]$ | 1 if the condition is true, else 0 |
| $\mathrm{ramp}(x;a,b)$ | 0 below $a$, 1 above $b$, linear between |
| $\mathrm{LPF}_\tau(x)$ | first-order low-pass (EMA) with time constant $\tau$ |

**Weights are per second.** The step reward is $\sum_k w_k f_k \,\Delta t$ with $\Delta t = 0.02$ s (50 Hz policy, 4 × 5 ms physics). A positive $w$ rewards, a negative $w$ penalises. Every $f_k$ below is written as a non-negative quantity, so the sign is in the weight. Event terms (paid once at an event) are written as $1/\Delta t$ at the event step, so they pay $w$ per event.

**Penalty sum cap (D19).** The summed penalty of sections 4, 5, 7 and 9 (all terms there except the `fall` event) is clamped at 60 per second: if $\sum_{k} |w_k| f_k > 60$, every one of those terms is scaled down by the same factor. With a value horizon of about 2 s, a penalty held above about 125/s would make ending the episode (−250) the cheaper option; several single caps (zone 4, `hip_limit`, the CG band) reach 180-200/s.

**Tracking target $\bar v^c$ (D16).** Every tracking term (1.1, 1.2, 2.1, 2.3, 2.4) and the linear part of `no_command_motion` read the command before jitter, except **during a stop**: from the step the planar command drops below 0.1 m/s from a speed $v_0$ until the profile reaches zero, they read $\bar v^c_{xy} = \max(0,\ v_0 - 3.0\,(t - t_0))\,\hat u$, with $\hat u$ the direction of travel at $t_0$. Braking faster than the 3 m/s² deploy limit therefore no longer earns extra tracking pay.

**Progress factor (D17).** With $\lVert v^c_{xy}\rVert \ge 0.5$: $P = 0.3 + 0.7\,\mathrm{clamp}\big(v_{xy}\cdot v^c_{xy}/\lVert v^c_{xy}\rVert^2,\ 0,\ 1\big)$; otherwise $P = 1$. Sections 2.1, 2.3 and 2.4 are multiplied by $P$, so standing still under a fast command no longer earns the sideways and yaw tracking pay.

**All CG quantities in rewards are the true CG from the simulator.** The actor never sees them; it sees the 50-frame predictor's estimate. The critic may see the true values.

### 0.3 Robot geometry used

| Quantity | Value |
| --- | --- |
| Wheel radius | 0.086 m |
| Wheel free-spin ceiling | 40 rad/s = 3.44 m/s |
| Rolling limit $v_{roll}$ | the sustained top speed with legs locked under the evaluator's rolling resistance; **measured before training** (about 3.0 m/s expected) and used wherever a term needs "the speed the wheels can reach alone" |
| Front hip pitch joint, x (trunk frame) | +0.224 m |
| Trunk front edge, x | +0.178 m |
| Trunk half-size (x, y) | 0.178 m, 0.10 m |
| Trunk front-bottom edge height at stance | 0.384 m |
| Default front knee x | +0.072 m |
| Default wheelbase (front-rear) | 0.537 m |
| Stance CG offset from trunk centre | 3.1 cm (behind) |
| Hip action clip | ±24° (0.419 rad) |
| Leg torque limit | xTerra's measured curve (curriculum plan 6.6): hip and thigh $\tau^{max}(\omega) = \mathrm{clamp}(\min(38.71,\ 53.34 - 0.9759\,\omega - 0.04997\,\omega^2),\ 0)$ with $\omega = |\dot q|$ (flat to 9.9 rad/s, zero at 24.3 rad/s); knee $2\,\tau^{max}(2\omega)$ (77.42 N·m, zero at 12.15 rad/s); the same limit when braking |

### 0.4 Gates shared by many terms

**Leg need** says when the legs may be used. It is 0 when rolling is enough.

$$
\text{leg\_need} = \max\Big(\underbrace{\mathrm{clamp}\big(\tfrac{v^c_x - v_{roll}}{0.4},0,1\big)[v_x \ge v_{roll} - 0.5]}_{\text{beyond the wheels}},\ \underbrace{\mathrm{clamp}\big(\tfrac{|v^c_y|}{0.15},0,1\big)}_{\text{sideways}},\ \underbrace{\mathrm{clamp}\big(\tfrac{|\omega^c_z|-0.8}{0.4},0,1\big)}_{\text{hard turns}},\ \underbrace{[\text{kerb}]\,[\lVert v^c_{xy}\rVert \ge 0.3]\,[t_{stall}\le 2\,\text{s}]}_{\text{obstacle}}\Big)
$$

[kerb] = the terrain sensor sees a step ≥ 6 cm within ±10 cm of a wheel. The obstacle part needs a moving command ($\lVert v^c_{xy}\rVert \ge 0.3$, as on `cg_implementation`): without it a robot standing next to a kerb would have its legs unlocked indefinitely. $t_{stall}$ counts only while that command is given and progress along it is under 0.1 m/s; it resets once the robot makes progress again.

Two rules stop leg pay being earned by standing still. The **kerb + 2 s rule** fixed the original "step in place" hack: v2's old stall rule (forward command, no progress) unlocked the legs anywhere, and the robot learned to step in place instead of driving. The **speed guard** $[v_x \ge v_{roll} - 0.5]$ closes the same hole in the speed trigger, which reads the *commanded* speed: without it, a robot standing still under a fast command would count as needing its legs.

**Gait gate.** Let $S$ be the set of wheels off the ground, and let the allowed sets be "none" and one diagonal pair:

$$
\mathcal{D} = \big\{\varnothing,\ \{\text{FL,RR}\},\ \{\text{FR,RL}\}\big\}
$$

Every term that pays for leg use is multiplied by

$$
G_{gait} = \big[\, S \in \mathcal{D}\ \ \lor\ \ (|S| = 1\ \land\ t_{out} \le 0.06\ \text{s}) \,\big]
$$

where $t_{out}$ is the time since $S$ was last in $\mathcal{D}$, **whatever sets it has passed through since** (not the time spent in the current set). The 0.06 s grace applies only while a **single** wheel is up: it covers one diagonal partner leaving or touching the ground a moment before the other, and contact flicker on one wheel. Two non-diagonal wheels, three wheels or four wheels up get no grace: $G_{gait} = 0$ from the first step.

**Kerb exception (D18).** During wheel $i$'s 0.3 s struck-leg window on an obstacle tile ($K_i = 0$, below), $S = \{i\}$ counts as allowed: $G_{gait} = 1$ and `non_diagonal_gait` charges nothing for it. A single front wheel lifting onto a kerb it has hit is the natural way over, and v2 never passed the 10 cm kerb.

Why (v2.3): with the grace measured per set and allowed for any set, a bound could pass through {FL}, {FL,FR}, {FL,FR,RL} in under 0.06 s each and never be gated, and a flying trot with up to 0.06 s of four-wheel flight per alternation (up to 30 % of the time airborne at 5 alternations per second) kept every leg reward and paid no penalty.

So no lift, stroke or speed-above-rolling reward can be earned in flight, with three wheels up, in a bound or pace (front pair, rear pair or same side up), or on one leg. Every lineage that beat about 5 m/s did it through flight; and with the earlier gate ($n_{air} \le 2$) a front-pair bound still netted about +1.5/s (rear-leg stroke and speed pay against the −3/s non-diagonal penalty). With $G_{gait}$ it earns nothing and pays the penalty.

**Hip need** says when the hips may leave zero.

$$
\text{hip\_need} = \max\Big(\mathrm{clamp}\big(\tfrac{|v^c_y|}{0.05},0,1\big),\ [\text{push active or ended} < 1\,\text{s ago}],\ [|\omega^c_z| \ge 0.1],\ z_{need}\Big)
$$

The turn term $[|\omega^c_z| \ge 0.1]$ is the professor's ruling of 2026-11-25 (D6): the hips are relaxed in turns, as on `cg_implementation`. `hip_limit` (24°) still always applies.

$z_{need}$ = 0 with the CG in the 7 cm circle, rising linearly across the trunk band (zone 2, section 5) to 1 at the trunk edge, 1 outside it.

**Struck-leg exemption.** For 0.3 s after an edge strike on wheel $i$ (the `kerb_lift` detector, 11.1), that leg is free of the pose penalties:

$$
K_i = 1 - [	ext{wheel } i 	ext{ struck an edge less than 0.3 s ago}]
$$

`knee_height`, `wheel_placement`, `front_knee_limit` and `front_thigh_above_parallel` multiply each leg's contribution by $K_i$. Lifting a wheel onto a kerb needs exactly the leg fold those terms charge; `cg_implementation` added this (`hit_keep`) after kerb lifts were being punished. Hips, self-collision and joint limits are never exempted.

### 0.5 Rewards under sim2real randomisation

Training adds sensor noise, gyro and encoder bias, command jitter, actuator delay, rolling resistance, payload and friction variation (curriculum plan, section 6). **None of it needs a reward term**: the rewards say what good behaviour is, and the randomisation makes the robot earn them under varied conditions. Adding terms for it would only grow the penalty side (32 penalties against 12 rewards already).

What it does require is that every reward reads the **true simulator state** and **each robot's own randomised physics**, never the noisy actor observation. Otherwise the robot is paid for agreeing with a wrong sensor, or charged for physics it cannot control.

| Randomisation | Terms affected | What they must read |
| --- | --- | --- |
| IMU noise and bias | `heading_hold`, `straight_yaw_bias`, `track_ang_vel_z`, `track_ang_vel_z_lin`, `flat_orientation`, `ang_vel_xy`, `tip_margin_lateral` | true yaw, yaw rate, roll and pitch from the simulator |
| Joint encoder noise and bias | `hip_posture`, `hip_limit`, `stance_hold`, `joint_stop_proximity`, `leg_motion_when_rolling`, `actuator_saturation`, `front_knee_limit`, `wheel_placement` | true joint positions and velocities |
| Command jitter | every tracking term, `stopping_speed`, `no_command_motion`, `straight_yaw_bias`, `heading_hold` | the command **before** jitter (what the driver meant) |
| Payload (mass, CG, moving payload) | `cg_height_band`, `cg_xy_zone_*`, tip margins, `cost_of_transport` | that robot's true CG and total mass; stance height $h_0$ recomputed at every reset |

Randomising the robot's own parameters (masses, gains, motor strength, battery sag, wheel geometry, contact stiffness) is off unless xTerra approves (curriculum plan 6.5). If it is approved, `actuator_saturation` must read that robot's scaled torque and no-load speed, and `wheel_slip_low_mu` its wheel radius.

The actor sees noisy inputs; the critic sees clean privileged values; rewards use true values.

---

## 1. High speed and forward tracking

Together these make the robot match the forward command at every speed and go past the 3.44 m/s wheel ceiling with a grounded rear-leg stroke instead of flight. Speed followed rear-thigh stroke amplitude (r = 0.77) while the front thighs were torque-limited 72-74 % of stance, so the rear legs drive and the front legs support.

### 1.1 `track_lin_vel_x`, w = +2.0

$$
f = \exp\!\Big(-\frac{(v_x - v^c_x)^2}{\sigma_x^2}\Big),\qquad \sigma_x = \mathrm{clamp}(0.25\,|v^c_x|,\ 0.1,\ 2.5)
$$

- **Does:** the main forward-speed reward; the bell widens with the command so a fast command still has a slope.
- **PS:** P1, P2.

### 1.2 `low_speed_linear`, w = +4.0 (modified)

$$
f = \Big(0.75\,\mathrm{clamp}\Big(1 - \frac{e}{\max(0.5,\ 0.3\lVert \bar v^c_{xy}\rVert)},0,1\Big) + 0.25\,\mathrm{clamp}\Big(1 - \frac{e}{\max(0.5,\ \lVert \bar v^c_{xy}\rVert)},0,1\Big)\Big)\big(1 - [\lVert v^c_{xy}\rVert < 0.1]\,[|\omega^c_z| \ge 0.1]\big),\quad e = \lVert v_{xy} - \bar v^c_{xy}\rVert
$$

- **Does:** a linear pull toward the command at every speed, so every 0.1 m/s of shortfall costs the same (the bell is flat near its peak). Took 1-5 m/s commands from 0.85/1.74/2.20/3.59/4.24 to 0.89/1.85/2.73/3.78/4.60 m/s.
- **PS:** P1, P2.
- **Changed:** width floor 1.0 → 0.5 m/s (at 1.0 it paid 70 % for standing at a 0.3 m/s command), and off during spot turns. v2.4 (D17): a wide part (25 %) keeps a slope all the way from standing to the command, so a robot far below a fast command (a dash or full-stick start) is still pulled up; before, it paid 0 below 3.5 m/s under a 5 m/s command. Reads the tracking target $\bar v^c$ (D16).

### 1.3 `speed_beyond_rolling`, w = +2.0 (modified)

$$
f = [v^c_x > v_{roll} + 0.2]\ \mathrm{clamp}\Big(\frac{v_x - v_{roll}}{v^c_x - v_{roll}},0,1\Big)\, G_{gait}\, Y,\qquad Y = \begin{cases}\exp\big(-(\omega^c_z - \omega_z)^2/0.25^2\big) & |\omega^c_z| \ge 0.1\\ 1 & \text{otherwise}\end{cases}
$$

- **Does:** pays the fraction of the gap between rolling speed and the command that the robot closes. Only legs can earn it.
- **PS:** P1.
- **Changed:** gait gate added; $v_{roll}$ is the measured rolling limit under rolling resistance (was a fixed 3.2 m/s). Yaw gate $Y$ (D3, from v2): in a commanded turn the speed pay drops unless the yaw rate is within about 0.25 rad/s of the command. It took v2's 5 m/s + 0.5 rad/s turn ratio from 0.29 to 0.55; before it, going straight fast simply paid more. Its later side effect (paying for slowing) came from 4 m/s² turn commands, which the friction-aware 3 m/s² limit now prevents.

### 1.4 `coordinated_stroke`, w = +5.0 (modified)

$$
f = \frac{1}{4}\sum_{i} c_i\, m_i\ \frac{\mathrm{clamp}(-u_{i,x},0,3.5)}{3.5}\ \exp\!\Big(-\Big(\frac{u_{i,z}}{0.8}\Big)^2\Big)\ \mathrm{ramp}(v^c_x;\,v_{roll}+0.4,\,v_{roll}+1.0)\ \mathrm{ramp}(v_x;\,v_{roll},\,v_{roll}+0.6)\ G_{gait}\ Y
$$

$Y$ = the yaw gate of 1.3 (D3).

$u_i$ = wheel-hub velocity relative to its hip produced by the leg joints only (body rotation removed); $c_i$ = wheel $i$ grounded; $m_i$ = 1 for rear legs, and for front legs $[\text{front wheel inside its placement window}]$ (section 7.1).

- **Does:** pays a flat, backward sweep of a grounded hub, the thrust stroke that lets the body outrun the wheel near the motor's speed limit. Took top speed 5.03 → 5.12 m/s, and 5.32 with the body-speed gate.
- **PS:** P1; CG (front legs support, rear legs drive).
- **Changed:** gait gate (a bound with the front pair up no longer earns rear-leg stroke pay); front legs paid only inside the placement window; ramps tied to the measured rolling limit (were fixed at 3.4-4.0 and 3.2-3.8 m/s).

---

## 2. Sideways, turning and straight-line holding

Together these make the robot follow vy and yaw commands, side-step with the hips, and drive straight without drifting. Drift was measured to be a small yaw-rate bias (0.04 rad/s) that the wide yaw kernel charged only about 2 %, so training never removed it; a narrow straight-line term fixes that.

### 2.1 `track_lin_vel_y`, w = +3.0

$$
f = \exp\!\Big(-\frac{(v_y - v^c_y)^2}{\sigma_y^2}\Big),\qquad \sigma_y = \mathrm{clamp}(0.4\,|v^c_y|,\ 0.08,\ 0.15)
$$

- **Does:** tight sideways tracking (the range is only ±0.5 m/s). With `hip_sidestep`, the sideways ratio went 0.09 → 0.78.
- **PS:** P2.
- **Watch:** with $\sigma_y = 0.08$ at $v^c_y = 0$, check that it does not charge the natural sideslip of fast turns.
- **v2.4:** × the progress factor $P$ (0.2, D17); reads $\bar v^c$.

### 2.2 `hip_sidestep`, w = +1.0

For $|v^c_y| \ge 0.05$, with $\dot\phi_i$ the hip abduction rate, $s = \mathrm{sign}(v^c_y)$ and 0.46 m/rad the wheel's lateral travel per radian of hip:

$$
f = \sum_i \mathrm{clamp}\Big(\frac{0.46\,\dot\phi_i\, s\, \kappa_i}{|v^c_y|},0,1\Big)\ \mathrm{clamp}\Big(\frac{v_y}{v^c_y},0,1\Big),\qquad \kappa_i = \begin{cases}+1 & \text{wheel } i \text{ lifted}\\ -1 & \text{wheel } i \text{ planted}\end{cases}
$$

Lifted-leg contributions count only while $S \in \mathcal{D}$ (section 6), so side-stepping must use a diagonal pair.

- **Does:** pays lifted legs swinging toward the commanded side and planted legs pushing the body, only while the body actually moves sideways. The wheels cannot steer, so sideways motion needs the hips.
- **PS:** P2; CG (hips used for sideways motion).
- **Changed:** lifted legs pay only inside a diagonal lift.

### 2.3 `track_ang_vel_z`, w = +3.0 (modified)

$$
f = \exp\!\Big(-\frac{(\omega_z - \omega^c_z)^2}{\sigma_\omega^2}\Big),\qquad \sigma_\omega = \mathrm{clamp}(0.4\,|\omega^c_z|,\ 0.1,\ 0.8)
$$

- **Does:** yaw tracking with a width that grows with the command.
- **PS:** P2.
- **Changed:** upper clip 0.4 → 0.8 (at 0.4 it paid 0.001 at a 2 rad/s command with a 0.45 ratio: no gradient). v2.4: × the progress factor $P$ (D17); on straights the target is $\omega^*$ (2.5, D14).

### 2.4 `track_ang_vel_z_lin`, w = +3.0 (modified)

$$
f = 0.75\,\mathrm{clamp}\Big(1 - \frac{|\omega_z - \omega^c_z|}{\max(0.3,\ 0.6\,|\omega^c_z|)},0,1\Big) + 0.25\,\mathrm{clamp}\Big(1 - \frac{|\omega_z - \omega^c_z|}{\max(0.3,\ 1.5\,|\omega^c_z|)},0,1\Big)
$$

- **Does:** a linear yaw pull that never goes flat. **v2.6:** the narrow part alone was flat at zero turning (its width is smaller than the command), so the first run never learned to turn and cancelled the feedforward; the wide part (25 %, width max(0.3, 1.5|ω_c|)) keeps a slope from standstill (`TRAINING_LOG.md`, change 2). This term alone took turning from 0 to ±0.98 rad/s at a ±1 rad/s command.
- **PS:** P2.
- **Changed:** fixed width 0.4 → $\max(0.3, 0.6|\omega^c_z|)$ (no gradient beyond 0.4 rad/s error before). v2.4: × the progress factor $P$ (D17); on straights the target is $\omega^*$ (2.5, D14).

### 2.5 `heading_hold`, w = −5.0 (modified)

$$
f = [|\omega^c_z| < 0.1]\ \min\big(|\mathrm{wrap}(\psi - \psi_{ref})|,\ 0.5\big)
$$

$\psi_{ref}$ is latched to the current heading at the first step where **both** $|\omega^c_z| < 0.1$ and $|\omega_z| < 0.1$ (and at episode start), and held until the next turn command. Latching only once the body has stopped turning (v2.4, D14) avoids locking in the overshoot of a turn that is still ending.

**Corrective yaw target (D14).** While $|\omega^c_z| < 0.1$, the yaw terms 2.3, 2.4 and 2.6 use the target

$$
\omega^* = \mathrm{clamp}\big(-0.5\,\mathrm{wrap}(\psi - \psi_{ref}),\ -0.15,\ 0.15\big)
$$

in place of $\omega^c_z$ (2.6 reads $\mathrm{LPF}_{1s}(\omega_z) - \omega^*$). Without it, removing 1 rad of heading error saved about 10 from this term but cost 23-55 in the yaw kernels, so an existing error (after a push, a kerb or a turn) was never corrected; the terms now pay the robot to turn back gently. All from the true heading.

- **Does:** an integral-type correction of heading drift on straights. The deploy wrapper feeds the same heading error to the policy, so the policy can see what it is penalised for. Cut 6 m/s drift from 9-22 m to 2.2-4.8 m.
- **PS:** P9, P2.
- **Changed:** active only without a turn command. Before, $\psi_{ref}$ integrated $\omega^c_z$ during turns; any under-tracked turn saturated it at 0.5 rad within 0.5 s, giving a constant −2.5/s with no gradient.

### 2.6 `straight_yaw_bias`, w = +2.5 (new form)

$$
f = \exp\!\Big(-\Big(\frac{\mathrm{LPF}_{1s}(\omega_z) - \omega^*}{0.05}\Big)^2\Big)\ [|\omega^c_z| < 0.05]\ [|v^c_x| \ge 0.5]\ \mathrm{clamp}\Big(\frac{v_x/v^c_x - 0.7}{0.15},0,1\Big)
$$

- **Does:** pays a zero mean yaw rate on straights with a narrow (0.05 rad/s) kernel, at full value only when the robot is within 15 % of the commanded speed, so slowing down cannot earn it. Targets the measured drift causes: 10 kg gave 2.5°/s at 7 m/s, an off-centre COM 6.6°/s.
- **PS:** P9.
- **Changed:** replaces `straight_line_bias` and the earlier `straight_yaw_rate`, which paid from half the commanded speed.

---

## 3. Stopping and standing still

Together these make the robot stop cleanly from speed and then stand at its default pose, wheels pinned, with any payload.

### 3.1 `stopping_speed`, w = −1.0 (modified)

After the command drops to zero at time $t_0$ with speed $v_0$:

$$
f = [\lVert v^c\rVert < 0.1]\ \mathrm{relu}\big(\lVert v_{xy}\rVert - \max(0,\ v_0 - 3.0\,(t - t_0))\big)
$$

- **Does:** charges speed above a 3 m/s² deceleration profile. Braking at that rate is free; dawdling is charged. In tests, the stop lane with this term was the only setting that stopped cleanly from 7 m/s at 0 and 10 kg, and 95 % of head-on falls in the CG sweep happened at a stop.
- **PS:** P3, P2.
- **Changed:** was $\lVert v_{xy}\rVert[\lVert v^c\rVert<0.1]$, which also charged the allowed deceleration and so pushed for harsher stops than the 3 m/s² deploy limit.

### 3.2 `stance_hold`, w = −0.5

$$
f = \big[\text{standing} \lor t_{ep} < 0.4\,\text{s}\big]\ \Big(\sum_{j\in\text{thigh,calf}} \min\Big(\Big(\frac{q_j - q^0_j}{0.08}\Big)^2,4\Big) + (1-\text{hip\_need})\sum_{j\in\text{hip}} \min\Big(\Big(\frac{q_j - q^0_j}{0.08}\Big)^2,4\Big)\Big)
$$

standing = $\lVert v^c_{xy}\rVert < 0.1$, $|\omega^c_z| < 0.1$ and not inside a stop profile (0.2). **v2.5:** no condition on the robot's own speed: with $[\lVert v_{xy}\rVert < 0.2]$ in the gate, creeping above 0.2 m/s switched this term off, and the first run learned a 0.5 m/s forward creep at zero command (`TRAINING_LOG.md`, iteration 1,695). The stop profile covers a robot still braking after a stick release. The turn command is part of the gate (v2.4, D13, as on v2): a spot turn is not "standing", or it would pay up to 16/s for stepping and so barely beat not turning.

- **Does:** holds the default pose at rest and in the first 0.4 s, so the dash starts from the default pose under load. Its predecessor fixed the 10 kg sag (front knee 0.198 → 0.24-0.30 m).
- **PS:** P5, P8.

### 3.3 `no_command_motion`, w = −0.05

$$
f = [\lVert v^c_{xy}\rVert < 0.1]\,[|\omega^c_z| < 0.1]\ \Big(\min(\lVert v_{xy} - \bar v^c_{xy}\rVert^2,3) + \min(\omega_z^2,2) + \min\big(\textstyle\sum_{w}\dot q_w^2,\ 45\big)\Big)
$$

- **Does:** the only term that pins the wheels at zero command; the bell kernels still pay almost fully for a slow creep.
- **v2.4:** gated on the turn command too (D13); during a stop the linear part reads the 3 m/s² profile $\bar v^c$ (D16), and the wheel part applies only once the profile has reached zero.
- **PS:** P8 (zero-command drift is a fail), P9.

---

## 4. CG bounds, vertical

Together these keep the CG height in a speed-dependent band: below the measured safe ceiling, no lower than the robot's own stance allows, and steady rather than bobbing. The knees adjust the height inside the band.

### 4.1 `cg_height_band`, w = −10.0 (modified)

$$
h_{hi} = \min\big(h_{safe}(v_x),\ h_0 + 0.04\big),\qquad h_{lo} = \max\big(h^{tab}_{lo}(v_x),\ h_0 - 0.05\big)
$$

$$
f = \lambda_{hi}\,\min\Big(\Big(\frac{\mathrm{relu}(h - h_{hi})}{h_{limit}(v_x) - h_{safe}(v_x)}\Big)^2,\ 9\Big) + \min\Big(\Big(\frac{\mathrm{relu}(h_{lo} - h)}{0.02}\Big)^2,\ 9\Big),\qquad \lambda_{hi} = 0.2
$$

$\lambda_{hi} = 0.2$ (v2.3) makes the upper side an effective −2: `cg_implementation` ran its rise term at 0.2 and its upper-curve term at 0.1 of this weight (effectively −2 and −1, `cg_height_limits`), and the full −10 on the upper side has no training evidence. Raise $\lambda_{hi}$ between resumes only if the reward budget check (12.4 rule 4) shows more than 1 % of moving robots above $h_{limit}$.

Hard floor: terminate after 3 steps with $h < \max(0.24,\ h_0 - 0.08)$, except within 0.3 s of a push.

$h_{safe}$ and $h_{limit}$ are the measured 10 % and 50 % fall heights, used as the table below (no fitted formula: the earlier fit gave 0.493 m at 0.75 m/s against the measured 0.512):

| $v$ (m/s) | 0.75 | 1.25 | 1.75-2.75 | 3.25-6.75 |
| --- | --- | --- | --- | --- |
| $h_{safe}$ (m) | 0.512 | 0.486 | 0.486 | 0.479 |
| $h_{limit}$ (m) | 0.579 | 0.554 | 0.540-0.524 | 0.521 |

Measured on 92,160 turning simulations and 566,386 crossings of 10 cm bars, at the deploy wrapper's 3 m/s² lateral-acceleration cap. No fall came from a low CG. A band in speed and yaw rate over-constrained the robot, so the band depends on speed only; harder turns are `tip_margin_lateral`'s job.

| Payload | $h_0$ | $h_{hi}$ at 5 m/s | Hard floor |
| --- | --- | --- | --- |
| 0 kg | 0.354 | 0.394 | 0.274 |
| 10 kg on trunk | 0.398 | 0.438 | 0.318 |
| 10 kg at +14 cm | 0.440 | 0.480 | 0.360 |
| 12 kg at +14 cm | 0.451 | 0.480 | 0.371 |

Payload heights are measured from the **trunk's top surface** (0.497 m above ground at stance): "10 kg on trunk" has its CG on that surface, "+14 cm" 14 cm above it. This is the reading that reproduces the $h_0$ values in the table.

**How the band starts.** At iteration 0 every quantity has a defined value; nothing waits for training data:

| Quantity | Starting value |
| --- | --- |
| $h_{safe}(v)$, $h_{limit}(v)$ | the measured table above, per 0.5 m/s speed bin. Below 0.75 m/s the 0.75 values are used; above 6.75 m/s the 6.75 values. This table is also the file the actor's derived features read at start-up |
| $h_0$ | computed for each robot at every reset: the whole-system CG height at the default stance with that robot's payload |
| $h^{tab}_{lo}(v)$ | 0.28 m at every speed (`H_LO_FLOOR`, the branch's starting curve); so at start $h_{lo} = h_0 - 0.05$ for every payload ($h_0 \ge 0.354$) |
| Hard floor | $\max(0.24,\ h_0 - 0.08)$ |

For an unloaded robot standing still that gives a band of 0.304-0.394 m and a hard floor of 0.274 m. For most robots the upper bound is set by $h_0 + 0.04$, not by $h_{safe}$; the measured curve only binds with a heavy payload carried high (10-12 kg at +14 cm). So the starting table matters mainly for those robots, and it starts from a trained policy's measured limits (the 11,400 sweep), which is a reasonable prior for a policy that is still learning.

**How the band moves (D1: `cg_implementation`'s calibration, ported unchanged, off in S1).** The CG graph is re-estimated in training exactly as `cg_band_calibration` / `BandCalibCfg` does on that branch (`mdp/curriculums.py`):

- **Statistics, every control step:** for each moving robot (planar command > 0.3 m/s and more than 25 steps into the episode), count one step in its (speed bin, CG-height cell): speed bins are the table's speed grid by $|v_x|$ (true), height cells 0.15-0.70 m in 1 cm. Each robot keeps a ring of its last 50 steps (1 s).
- **Falls:** when a robot's episode ends by termination (not time-out), every cell in its 1 s ring counts one fall. All terminations count, on every tile.
- **Every 250 iterations (from S2; S1 is off, D1):** per speed bin with at least 20,000 steps, and per height cell with at least 500 steps, P(fall within 1 s) = falls / steps. Above the bin's median height, $h_{safe}$'s candidate is the lowest height where P ≥ 0.10 and $h_{limit}$'s where P ≥ 0.50; below the median, $h^{tab}_{lo}$'s candidate is the highest height where P ≥ 0.10.
- **Safe update:** new = old + clamp(0.5 × (candidate − old), ±1.5 cm) for $h_{safe}$ and $h_{limit}$, ±1 cm for $h^{tab}_{lo}$; $h^{tab}_{lo}$ may only **rise**, never below 0.28 m; a regression guard **clamps** $h_{safe}$ to at most 3 cm below its value two updates ago; then $h^{tab}_{lo} \le h_{safe} - 0.03$, $h_{safe} \ge h^{tab}_{lo} + 0.03$, $h_{limit} \ge h_{safe} + 0.01$. Bins without enough data keep their values. The counters reset after each update.
- **Files:** each update writes the table `{v, h_lo, h_safe, h_limit, version, iteration}` to the **run folder** (`cg_band/current.json` plus `cg_band/table_<it>.json`) and into the checkpoint; never to a file shared between runs (in v2 a shared file let a resume load an abandoned branch's band).
- **Frozen in S5**, so the band exported with the final model is the one it was polished with; the table is written into the policy's derived features and `deploy.yaml`. The actor gets its own $h_0$ from the predictor (D11) to place itself in the band.

- **Does:** the professor's "two curves": no cost up to the safe height, cost 1 at the limit height, quadratic beyond; a payload-relative floor below.
- **PS:** P3, P5, P8 (base not too high or low); CG.
- **Changed:** replaces a fixed ceiling around $h_0$ and an analytic tipping formula; no "inside" bonus (inside 98 % of the time, it was a second alive bonus). v2.4 (D1): the lower bound is the branch's rising table $h^{tab}_{lo}$ combined with $h_0 - 0.05$ (as `cg_height_limits` on `cg_implementation`), replacing the plan's adjustable $\delta_{lo}$.

### 4.2 `cg_vertical`, w = −4.0 (modified)

$$
f = \mathrm{clamp}(\dot h,-1,1)^2 + \min\Big(\Big(\frac{h - \mathrm{LPF}_{1s}(h)}{0.02}\Big)^2,9\Big),\quad \times 0.5 \text{ only if exactly one diagonal pair is airborne and leg\_need} > 0
$$

- **Does:** charges fast vertical CG motion and slow bobbing.
- **PS:** P8 (height bobbing); CG ("no unnecessary up-down").
- **Changed:** the easing applied whenever any wheel was airborne, so lifting wheels halved the largest penalty, an incentive toward flight.

### 4.3 `knee_height`, w = −8.0

$$
f = \sum_{k\in\text{knees}} \mathrm{clamp}\Big(\frac{z^{floor}_k - z_k}{0.02},0,2\Big)^2,\qquad z^{floor} = \begin{cases}0.21 / 0.25\ \text{m (front/rear)}\\ 0.19 / 0.23\ \text{m if leg\_need} > 0\\ 0.17 / 0.21\ \text{m if } |\omega^c_z| \ge 0.3\end{cases}
$$

$z_k$ = knee height above the terrain under it (ray cast). Thigh or calf ground contact terminates.

- **Does:** keeps knees off the ground at speed. −2 → −8 raised the lowest 1 % of front knees from 16.9 to 19.0 cm.
- **Changed:** the floor drops 4 cm under any turn command of 0.3 rad/s or more (was 2 cm, only above 1 rad/s): the bank `flat_orientation` asks for (up to 0.25 rad) lowers the inner knees by about 4 cm, and `cg_implementation` had to raise its turn drop to 4 cm for that reason. Each leg × $K_i$ (0.4).
- **PS:** P3, P8; CG (knees adjust height, within limits).

### 4.4 `front_trunk_height_floor`, w = −5.0 (new)

$$
f = \min\Big(\Big(\frac{\mathrm{relu}(0.222 - h_f)}{0.03}\Big)^2,\ 9\Big),\qquad \text{terminate if } h_f < 0.192\ \text{m}
$$

$h_f$ = height of the trunk's front-bottom edge above the terrain under it; 0.192 m = half its stance height.

- **Does:** stops nose-diving; the front of the trunk never drops below half its height.
- **PS:** P3, P8; CG (professor: lower bound h/2 for the front of the trunk).

---

## 5. CG bounds, horizontal

Together these keep the CG's ground projection near the trunk centre and make leaving the support polygon very expensive. Inside the 7 cm circle the robot is paid; outside it, the hips are progressively allowed to help (`hip_need`).

Zones, by where the projected CG is:

| Zone | Region |
| --- | --- |
| 1 | $d \le 0.07$ m |
| 2 | outside the circle, inside the trunk's ground projection (box ±0.178 × ±0.10 m) |
| 3 | outside the trunk box, inside the quadrilateral of the four wheel contact points |
| 4 | outside the wheel quadrilateral |

$r_{box}(\theta)$ = distance from the centre to the box edge along the CG's direction (0.10 m sideways, 0.178 m fore-aft); $e_{box}$ = distance outside the box; $e_{quad}$ = distance outside the quadrilateral.

### 5.1 `cg_xy_zone_reward`, w = +1.0 (modified)

$$
f = [d \le 0.07]\ \Big(0.5 + \big(1 - \tfrac{d}{0.07}\big)\Big)
$$

- **Does:** a constant part for being in the circle plus a proportional part that pays more for a well-centred CG (professor: "proportional and constant CG reward").
- **PS:** P3, P5; CG.
- **Changed:** was a constant +2 inside 5 cm: with 94 % occupancy it acted as an alive bonus with no gradient.

### 5.2 `cg_xy_zone_penalty`, w = −1.0 (modified)

$$
f = \begin{cases}
0 & \text{zone 1}\\[2pt]
3\,\dfrac{d - 0.07}{r_{box}(\theta) - 0.07} & \text{zone 2 (linear, 0 to 3)}\\[8pt]
3\Big(1 + \big(\tfrac{e_{box}}{0.02}\big)^2\Big) & \text{zone 3 (quadratic)}\\[8pt]
\min\Big(3\big(1 + (\tfrac{e_{box}}{0.02})^2\big) + 30\big(1 + (\tfrac{e_{quad}}{0.02})^2\big),\ 180\Big) & \text{zone 4 (quadratic, x10)}
\end{cases}
$$

- **Does:** linear inside the trunk projection, quadratic beyond it, ten times heavier outside the wheels. Zone 2 is a 3 cm band sideways and an 11 cm band fore-aft. The default CG (3.1 cm) and every payload corner up to 12 kg sit in zone 1, so payload alone is never penalised: at the PS's ±7 cm offsets the worst corner (12 kg, rear-side) puts the CG 5.0 cm from the centre; at rho = 1's ±10 cm it is 6.5 cm, only 0.5 cm inside the circle.
- **PS:** P3, P5; CG (bounded by the contact points).
- **Changed:** zones were 5 cm / 8 cm circles; now the professor's circle → trunk projection → wheel quadrilateral.

---

## 6. Gait: four wheels by default, diagonal steps when needed, never flight

Together these make the robot roll on all four wheels whenever rolling is enough (cheapest: cost of transport 0.39 rolling against 0.66 striding) and, when legs are needed, step in alternating diagonal pairs with at least two wheels always down. **Any wheel lift that is not part of a diagonal pair is penalised**, whatever the reason for it (speed, sideways step, turn or kerb).

The airborne set $S$ and the allowed sets $\mathcal{D}$ (none, or one diagonal pair) are defined in 0.4.

A **diagonal lift-off** is both wheels of one diagonal pair leaving the ground within 0.06 s of each other.

### 6.1 `diagonal_gait`, w = +1.0

At each diagonal lift-off (both partners up within 0.06 s) of the pair opposite to the previous lift-off, at least 0.2 s after it:

$$
f = \frac{1}{\Delta t}\ \text{leg\_need}\ \pi\ G_{gait}\ \frac{\min(\Delta t_{prev},\ 0.35)}{0.35}
$$

$\Delta t_{prev}$ = time since the previous diagonal lift-off (D15): the pay per second is capped at about $w/0.35 \approx 2.9$/s, so a faster cadence stops paying more. Before, it paid up to 3.8/s, more than sideways tracking in a sidestep.

$$
\pi = \begin{cases}
\mathrm{clamp}\Big(\dfrac{v_{xy}\cdot v^c_{xy}}{\lVert v^c_{xy}\rVert^2},0,1\Big) & \lVert v^c_{xy}\rVert \ge 0.1 \quad\text{(progress along the commanded planar velocity: forward, sideways or both)}\\[8pt]
\mathrm{clamp}\Big(\dfrac{\omega_z}{\omega^c_z},0,1\Big) & \lVert v^c_{xy}\rVert < 0.1,\ |\omega^c_z| \ge 0.1 \quad\text{(spot turn)}\\[8pt]
0 & \lVert v^c_{xy}\rVert < 0.1,\ |\omega^c_z| < 0.1 \quad\text{(no command: nothing to step for, and no division by zero)}
\end{cases}
$$

$\pi$ uses the command before jitter (0.5). One formula covers forward, sideways, mixed and kerb cases; the old text gave two examples and no rule for a mixed command.

- **Does:** pays each alternation of diagonal pairs, only when legs are needed and the body is making progress (two earlier hacks, stepping in place and stamping, were closed by the progress factor and the stall rule).
- **PS:** P8 (gait), P1, P6; CG (diagonal walking, not gallop).

### 6.2 `non_diagonal_gait`, w = −1.5 (modified, replaces `gait_pattern`)

Two parts. The first charges every airborne set outside $\mathcal{D}$, with the same grace as $G_{gait}$ (0.4): a single wheel up is free for 0.06 s after leaving $\mathcal{D}$ (one partner a moment ahead of the other, or flicker on one wheel); every other set outside $\mathcal{D}$ is charged from its first step. The second charges stepping with the same diagonal pair twice in a row.

$$
v(S) = \begin{cases}
0 & S \in \mathcal{D}\\
0.5 & |S| = 1 \quad\text{(one wheel up: half a diagonal step, or a single-leg step; 0.5 to start, v2.3)}\\
2 & |S| = 2,\ S \notin \mathcal{D} \quad\text{(front pair, rear pair or same side: bound, pace)}\\
3 & |S| = 3\\
5 & |S| = 4 \quad\text{(flight)}
\end{cases}
$$

$$
f = v(S)\,\big(1 - [\,|S| = 1\ \land\ t_{out} \le 0.06\ \text{s}\,]\big) \;+\; \frac{1}{\Delta t}\,[\text{diagonal lift-off of the same pair as the previous one, within 1.5 s}]
$$

$t_{out}$ = time since $S$ was last in $\mathcal{D}$ (0.4).

| Pattern | Cost |
| --- | --- |
| Rolling, or one diagonal pair up | 0 |
| One diagonal partner up ≤ 0.06 s before the other (single wheel up, then the pair) | 0 |
| Single wheel up (single-leg step, kerb step on one wheel, partner out of sync > 0.06 s) | −0.75 /s (start; raise to −1.5 if single-wheel airborne time stays above 2 % of stepping time) |
| Front pair, rear pair or same-side pair up (bound, pace, gallop phase), from the first step | −3 /s |
| Three wheels up, from the first step | −4.5 /s |
| All four up (flight), from the first step | −7.5 /s |
| Same diagonal pair stepping twice in a row | −1.5 per repeat |

- **Does:** makes the diagonal trot the only free way to use the legs. Every other stepping pattern, including a single-leg step, costs, and so does limping on one diagonal.
- **PS:** P8 (no gallop, bound, flight or erratic stepping), P3; CG (diagonal walking).
- **Changed:** `gait_pattern` charged neighbouring pairs, three up and flight, but a single wheel up and same-pair repeats were free; a 0.06 s grace, for a single wheel only and timed from the last allowed set, now separates real patterns from lift-off timing and bumps (v2.3: the grace no longer covers flight, three wheels or non-diagonal pairs).
- **Consequence:** kerbs and sidesteps must also be crossed with diagonal pairs (the stepping front wheel's diagonal rear partner lifts with it). `kerb_lift` and `hip_sidestep` pay only for lifts inside a diagonal pair (2.2, 11.1), so a single-leg kerb step earns nothing and costs 0.75/s. Check kerb success after this change; single-front-wheel lifts were the old way over kerbs.

### 6.3 `wheel_air_dwell`, w = −1.0 (modified)

$$
f = \frac{1}{4}\sum_i \mathrm{clamp}\Big(\frac{t^{air}_i - 0.01}{0.04},0,1\Big)\ \big(1 - \text{leg\_need}\; G_{gait}\big)
$$

- **Does:** keeps all wheels down when rolling is enough; relaxed only for diagonal stepping.
- **PS:** P8 (no unnecessary leg use), P7.
- **Changed:** the relaxation was $(1-\text{leg\_need})$ alone, which switched the only air-time penalty off exactly where flight appeared (51-53 % of the time with no wheel down at 7 m/s in one lineage).

### 6.4 `soft_landing`, w = −0.006

$$
f = \sum_i [\text{touchdown}_i]\ \min\big(\max_{\text{landing}}\lVert F_i\rVert,\ 500\ \text{N}\big)
$$

- **Does:** charges hard landings at every touchdown: a 500 N landing costs 0.006 × 500 × 0.02 = 0.06. The 500 N clamp removed 2,777 N spikes. Never relaxed at speed.
- **PS:** P8 (violent motion, hardware), P3.
- **Changed:** this is a per-step value at the touchdown step, as in the live term. Version 1.x wrote it as an event (÷ Δt), which made a 500 N landing cost −3 (50× the live value), more than `kerb_lift` pays for the lift.

### 6.5 `leg_motion_when_rolling`, w = −0.01 (new)

$$
f = \gamma \sum_{\ell\in\text{legs}} \omega_\ell \sum_{j\in\{\text{thigh,calf}\}_\ell} \min(\dot q_j^2,\ 25),\qquad \gamma = (1-\text{leg\_need})(1-\text{hip\_need})\,[\lVert v^c\rVert \ge 0.1]\,[\text{no push}],\ \ \omega_{front} = 2,\ \omega_{rear} = 1
$$

- **Does:** charges fast leg motion while the robot should just be rolling. Slow knee adjustments for the CG band cost almost nothing.
- **PS:** P8 (unnecessary leg use), P7; CG (minimise front-leg use).

---

## 7. Leg geometry: front legs, knees, hips

Together these hold the posture the review and the professor asked for: front wheels below and ahead of the front hips and the trunk's front edge, front knees never ahead of the trunk, front thighs never above parallel, hips near zero unless sideways motion, a push or the CG zone needs them.

### 7.1 `wheel_placement`, w = −0.3 → −0.5 over 1,000 iterations (modified)

For each front wheel, $x$ = contact-point x in the trunk yaw frame:

$$
e_1 = \mathrm{relu}\big((0.224 - 0.02) - x\big),\quad e_2 = \mathrm{relu}(0.178 - x),\quad e_3 = \mathrm{relu}\big(x - (0.224 + 0.15)\big)
$$

$$
f_{front} = \min\Big(\big(\tfrac{e_1}{0.03}\big)^2,4\Big) + 10\min\Big(\big(\tfrac{e_2}{0.02}\big)^2,4\Big) + \min\Big(\big(\tfrac{e_3}{0.05}\big)^2,4\Big)
$$

For each rear wheel, with $x_r$ the contact x relative to its hip: $f_{rear} = \min\big((\mathrm{dist}(x_r, [-0.20, +0.04])/0.05)^2, 4\big)$. $f = \sum f_{front} + \sum f_{rear}$.

The "inside the placement window" test used by `coordinated_stroke` is $e_1 = e_2 = e_3 = 0$.

- **Struck leg:** each leg × $K_i$ (0.4).
- **Does:** front wheel at most 2 cm behind the front hip (soft), never behind the trunk's front edge (hard, ×10), not over-reaching. The weight ramps because −1.0 applied at once cut top speed from 6.03 to 4.3 m/s with eight times the falls. **v2.3: the ramp ends at −0.5, not −1.0.** The window is tighter than any tested one (2 cm behind the hip, against 6 cm before), and the ×10 trunk-edge part alone can cost up to 12/s per wheel even at −0.3. Go on to −1.0 (a second 1,000-iteration ramp, every dial held) only if the deployability gate's "front wheel contact at least hip − 2 cm" check fails at −0.5, and only after a MuJoCo check that the front stroke range is not cut.
- **PS:** P8 (wheels not tucked or behind the hips), P3; CG (front wheels below/ahead of the hips and trunk front).
- **Changed:** the front window allowed 6 cm behind the hip and had no trunk-edge limit; it also merges `wheelbase_min`.

### 7.2 `front_knee_limit`, w = −5.0 (new)

$$
f = \sum_{k\in\text{front knees}} \min\Big(\Big(\frac{\mathrm{relu}(x_k - 0.158)}{0.02}\Big)^2,\ 9\Big)
$$

- **Does:** keeps each front knee at least 2 cm behind the trunk's front edge (default knee x = +0.072 m, a 10.6 cm margin). Each leg × $K_i$ (0.4).
- **PS:** P8, P4; CG (knees never ahead of the trunk).

### 7.3 `front_thigh_above_parallel`, w = −2.0

$$
f = \sum_{\text{front legs}} \min\Big(\Big(\frac{\mathrm{relu}(z_{knee} - z_{hip})}{0.02}\Big)^2,\ 4\Big)\quad (\text{trunk frame})
$$

- **Does:** a front thigh never rises above the trunk line. It never fires in practice: a guard rail on a hard rule. Each leg × $K_i$ (0.4).
- **PS:** P8; CG (front hips parallel, never above).

### 7.4 `hip_posture`, w = −1.0 (modified)

Per hip, $a = |q_{hip}|$:

$$
f = (1 - \text{hip\_need}) \sum_{\text{hips}} 3\ \mathrm{clamp}\Big(\frac{a - 10^\circ}{24^\circ - 10^\circ},0,1\Big)
$$

- **Does:** hips free up to 10°, then a linear cost to 3/s at 24°; switched off for sideways commands, during and 1 s after a push, and progressively as the CG leaves the 7 cm circle.
- **PS:** P8 (hips spreading); CG (hips only for vy/push, relaxed by CG zone).
- **Changed:** relaxation tied to the professor's zones instead of a 5-8 cm band. The free band stays at 10° (v2.3), as tested: 6° had been proposed, but v2's hips sat at p99 0.25-0.37 rad and a tighter band is untested. Move to 6° only after the professor confirms it.

### 7.5 `hip_limit`, w = −1.0

$$
f = \sum_{\text{hips}} \min\Big(5\Big(1 + \Big(\frac{\mathrm{relu}(a - 24^\circ)}{2^\circ}\Big)^2\Big)[a > 24^\circ],\ 50\Big)
$$

- **Does:** the hard bound beyond 24°, always on, never relaxed (the action clip alone did not stop the hip being forced to 0.73 rad under turns and pushes).
- **PS:** P8, P4; CG (sideways leg motion very small, clipped).

---

## 8. Body stability and smoothness

Together these keep the trunk level except for leaning into real turns, keep a tipping margin in turns and under acceleration, and remove jitter.

### 8.1 `flat_orientation`, w = −2.5 (modified)

$$
f = \big(g^b_x - \sin p^*\big)^2 + \big(g^b_y + \sin r^*\cos p^*\big)^2,\qquad p^* = 0,\quad r^* = -\,\mathrm{clamp}\Big(\arctan\frac{0.9\,v_x\,\omega_z}{g},\ -0.25,\ 0.25\Big)
$$

$g^b$ = gravity direction in the body frame; $v_x\omega_z$ uses the measured, not commanded, velocities. **Sign:** positive roll lifts the left side ($g^b_y = -\sin r$), so a left turn ($v_x\omega_z > 0$) needs a negative roll to lean inward; hence the minus in $r^*$, as in `cg_implementation`'s `orientation_lean` (`roll = roll_cmd - lean`). Versions up to 2.2 had the sign the other way, which asked for an outward lean.

- **Does:** level trunk, banked into turns like a cyclist. A 0.25 rad bank raises the unloaded lateral-acceleration limit from 5.5 to 9.3 m/s². No lean for pure sideways motion ($v_x\omega_z = 0$).
- **PS:** P3, P8 (no leaning in sideways motion); CG (natural banking).
- **Changed:** bank limit 0.20 → 0.25 rad; this is now the only bank term (`bank_into_turn` and `bank_error` ditched).
- **Pose command:** held at zero in training and at deploy (curriculum plan 7.2), so the trunk target never comes from it; $p^* = 0$ always.
- **Watch:** this term is a weak bank signal: a full 0.25 rad bank error costs only $2.5\sin^2 0.25 \approx 0.15$/s. v2 measured the same kind of lean at about 0.05/s and banked 2.5° against an 8.9° target, which is why it added `bank_into_turn`. If the drift or turn checks show no banking, revive a commanded-turn bank term (open decision, implementation guide).

### 8.2 `tip_margin_lateral`, w = −3.0

$$
\rho_{lat} = \frac{|v_x\,\omega_z|\ h}{g\ d_{out}},\qquad f = \mathrm{clamp}\Big(\frac{\rho_{lat} - 0.5}{0.5},0,2\Big)^2
$$

$d_{out}$ = lateral distance from the CG projection to the outer side's wheel line, in the base frame (small-tilt): the line through the **current positions of both outer wheels, whether or not they touch the ground**, $d_{out} \ge 0.02$ m. $h$, CG from the whole system. Using only the wheels in contact would put a trot's support on its diagonal line, $d \to 0$, and charge the maximum in every swing; this is `cg_implementation`'s definition (`cg_state.py`).

- **Does:** the rollover ratio (1 = on the edge); charged above 0.5. Covers turns harder than the 3 m/s² the CG band was measured at.
- **PS:** P3; CG (centrifugal force, radius of curvature).

### 8.3 `tip_margin_longitudinal`, w = −1.5 (modified)

$$
\rho_{lon} = \frac{|\bar a_x|\ h}{g\ d_{fa}},\quad \bar a_x = \mathrm{LPF}_{0.1s}(\dot v_x),\qquad f = \mathrm{clamp}\Big(\frac{\rho_{lon} - 0.5}{0.5},0,2\Big)^2
$$

$d_{fa}$ = distance from the CG projection to the front wheel line when braking, to the rear wheel line when accelerating; each line through both wheels' current positions whether or not they touch the ground (as for $d_{out}$), $d_{fa} \ge 0.02$ m.

- **Does:** keeps a pitch-over margin under hard braking and acceleration.
- **PS:** P3, P8 (nosedive at high acceleration).
- **Changed:** acceleration filtered (finite-difference $a_x$ was noisy); whole-system CG.

### 8.4 `ang_vel_xy`, w = −0.05

$$
f = (\omega_x^2 + \omega_y^2)\,\big(1 + 2\,\mathrm{ramp}(v^c_x; 2, 5)\big)
$$

- **Does:** damps roll and pitch wobble, harder at speed where wobble precedes falls.
- **PS:** P3, P8.

### 8.5 `action_rate`, w = −0.3 (legs)

$$
f = \sum_{j\in\text{legs}} (a_{t,j} - a_{t-1,j})^2\ \big(1 - 0.6\,\mathrm{ramp}(v^c_x;4.0,5.5)\big) \;+\; \frac{1}{15}\sum_{j\in\text{legs}} \mathrm{relu}\Big(\frac{s_j\,|a_{t,j} - a_{t-1,j}|}{\Delta t} - 0.5\,\omega^0_j\Big)^2
$$

**Rate hinge (D8).** The second part charges a leg target that moves faster than half the joint's zero-torque speed $\omega^0_j$ (measured curve: 12.15 rad/s hip and thigh, 6.08 rad/s knee); $s_j$ = action scale (0.125 hip, 0.25 thigh and knee). It is never eased (effective weight −0.02). It is zero below the limit, so rolling is untouched, and it moves stroke work from the knee onto the thigh: constrained_test measured knee target rates at 136-222 % of this limit at 4-5 m/s. Untested weight: check its share in the reward budget.

- **Does:** smooth leg targets; −0.06 → −0.3 cut spot-turn leg jitter from 6.7° to 4.6° RMS. Eased at very high commands where strokes need fast changes.
- **PS:** P8 (erratic motion), hardware transfer.

### 8.6 `smoothness`, w = −0.03 (legs)

$$
f = \sum_{j\in\text{legs}} (a_{t,j} - 2a_{t-1,j} + a_{t-2,j})^2\ \big(1 - 0.6\,\mathrm{ramp}(v^c_x;4.0,5.5)\big)
$$

- **Does:** catches back-and-forth buzzing that `action_rate` misses; without it, 8-16 Hz leg reversals appeared in sidesteps.
- **PS:** P8.

### 8.7 `wheel_action_rate`, w = −0.01

$$
f = \min\Big(\sum_{w\in\text{wheels}} (a_{t,w} - a_{t-1,w})^2,\ 3\Big)
$$

- **Does:** keeps wheel commands from running away (without it, wheel action noise rose from 0.9 to 1.38).
- **PS:** P8.

---

## 9. Safety, limits and self-collision

Together these make falling and self-contact never worth it: nothing on the robot comes within 4 cm of another part, wheels never come close to each other, and joints stay off their stops.

### 9.1 `fall`, w = −250 (event)

$$
f = \frac{1}{\Delta t}\,[\text{episode terminated, not by time-out}]
$$

- **Does:** makes every termination (section 12.1) a hard limit. Early runs learned that falling paid until this existed.
- **PS:** P3.

### 9.2 `self_collision`, w = −2.0 (modified)

Two bodies count as too close when their surfaces are within $r = 0.04$ m of each other (equivalently, every collision geometry inflated by 2 cm), measured in a training-only distance check (physics unchanged). For every non-adjacent body pair $(A,B)$ (trunk-thigh, trunk-calf, trunk-wheel, thigh-thigh, calf-calf, wheel-wheel, wheel-other leg's calf) with surface gap $\text{gap}_{AB}$:

$$
f = \sum_{(A,B)} \min\Big(\Big(\frac{\mathrm{relu}(r - \text{gap}_{AB})}{r}\Big)^2,\ 4\Big) + 0.5\sum_{(A,B)} [\text{gap}_{AB} \le 0]
$$

- **Does:** a barrier that starts 4 cm before contact, over the whole robot. Without a barrier 45 of 84 turn runs self-collided; with one, 0.
- **PS:** P4.
- **Changed:** the live barrier covered leg segments only (capsules). It stays a geometric distance check (the barrier works before contact).
- **Self-contact is physical (D2).** Training sets the robot's collision geoms to conaffinity 1, as in the evaluator's MJCF (the starter's 0 let parts pass through each other), and a real self-contact ends the episode as a fall (12.1). The barrier is the early warning; the termination is the hard limit, as on constrained_test.
- **Check $r$ before training:** measure every pair's gap at the default stance and over poses logged from the v2 run, and use the largest $r$ for which under 1 % of normal-driving steps pay anything (expected 2-4 cm). Pairs that are naturally close (calves near the trunk in a crouch) would otherwise pay constantly and fight the CG band.
- **Thigh-trunk is the closest pair:** at stance the front thigh is only 4.2 cm from the trunk box (constrained_test), and it is the pair that touched in stress tests. At $r$ = 4 cm the stance would pay; $r$ must sit below the stance gap (or the pair gets its own $r$).
- **Implementation:** reuse constrained_test's analytic `self_clearance.py` (validated against exact point-to-box distances). MuJoCo 3.10's `mj_geomDistance` returned wrong values for 45 of 734 box-box poses (trunk vs thigh), and mujoco_warp rejects a contact margin with MULTICCD on.

### 9.3 `wheel_min_distance`, w = −2.0 (modified)

$$
f = \sum_{\text{wheel pairs}} \mathrm{clamp}\Big(\frac{d^{min}_{pair} - d_{pair}}{0.04},0,2\Big)^2,\qquad d^{min} = \begin{cases}0.30\ \text{m} & \text{left-right}\\ 0.40\ \text{m} & \text{front-rear}\\ 0.45\ \text{m} & \text{diagonal}\end{cases}
$$

$d_{pair}$ = wheel-centre distance. Never relaxed (not for sidesteps, pushes or CG zones).

- **Does:** wheels may come close (legs close together is fine), never too close.
- **PS:** P4, P3; CG (wheels never too close).
- **Changed:** one 0.26 m threshold for every pair → per-pair limits. Replaces `stance_width`.

### 9.4 `joint_stop_proximity`, w = −5.0

$$
f = \sum_j \mathrm{relu}\big(0.1 - \mathrm{dist}(q_j, \text{hard stop}_j)\big)
$$

- **Does:** keeps joints off their mechanical stops (calf time near its stop 12-20 % → 3 %).
- **PS:** P8 (hardware).

---

## 10. Energy and actuators

### 10.1 `cost_of_transport`, w = −0.4 (modified)

$$
f = \min\Big(\frac{\sum_{j} |\tau_j\,\dot q_j| + 0.02\,\tau_j^2}{m\,g\,\max\big(\lVert v_{xy}\rVert,\ 0.25|\omega_z|,\ 0.5\big)},\ 3\Big)
$$

$m$ includes the payload; sum over all 16 joints.

- **Does:** energy per metre, the judged metric, so it does not fight speed. Spot turns are priced by their rotation rather than charged as standing still.
- **PS:** P7.
- **Changed:** denominator floor $\max(v, 0.5)$ → includes $0.25|\omega_z|$; no easing at speed. Do not raise it during S1-S3: rolling resistance makes grounded wheels expensive while an airborne wheel is nearly free, which favours lifting.

### 10.2 `actuator_saturation`, w = −0.3

$$
f = \sum_{j\in\text{legs}} \mathrm{clamp}\Big(\frac{|\tau_j|/\max(\tau^{avail}_j(\dot q_j),\ 0.5) - 0.8}{0.2},0,1\Big)
$$

$\tau^{avail}_j(\dot q)$ = xTerra's measured torque limit at that joint speed (0.3): hip and thigh $\tau^{max}(|\dot q|)$, knee $2\,\tau^{max}(2|\dot q|)$, the same whether the joint drives or brakes. It is the same function the simulator's actuators use (`measured_actuator.py`), so the term and the physics can't disagree. The 0.5 N·m floor keeps the ratio finite at and beyond the zero-torque speed, where the term saturates at 1.

- **Does:** keeps each leg motor below 80 % of the torque it can give at its current speed; also covers knee overspeed. Moves stroke work from the torque-limited front thighs to the rear.
- **Changed:** the available torque is xTerra's measured curve (flat to 9.9 rad/s, zero at 24.3 rad/s) instead of the starter's straight line ($\tau^{peak}(1 - |\dot q|/\omega^0)$, 40 N·m to zero at 19.03 rad/s). Below the 9.9 rad/s corner the two barely differ in effect; near top-speed strokes the curve is the real limit.
- **PS:** P8 (motors derated, do not rely on peak torque), P7.

---

## 11. Terrain, kerbs and low friction

A 10 cm kerb is taller than the 8.6 cm wheel radius, so the front leg must lift at least 12 cm; wheels alone jam.

### 11.1 `kerb_lift`, w = +2.0 (modified)

After an edge strike on wheel $i$ **on an obstacle tile** (contact normal > 45° from vertical, > 30 N), with $\Delta z_i$ the best axle rise in the strike window. Strikes on rough and slope tiles are not paid: the detector fires on 26.6 % of steps on rough heightfield (constrained_test), which would make lifting over bumps a farm:

$$
f = \frac{1}{\Delta t}\ \kappa_i\ \mathrm{clamp}\Big(\frac{\Delta z_i}{0.12},0,1\Big)\ [v^c_x \ge 0.3 \lor |v^c_y| \ge 0.1]\ [S \in \mathcal{D} \lor S = \{i\}]\ G_{gait}\ [\text{past}_i]\ [t_{stall} \le 2\,\text{s}],\qquad \kappa_{front} = 1,\ \kappa_{rear} = 0.5
$$

paid once per wheel per **edge**, at the step it is earned. $[\text{past}_i]$ (D18): the wheel has landed beyond the edge it struck, or the body has advanced at least 0.15 m along the command within 1 s of the strike. Hit-lift-drop-hit again earned about 5/s before, with nothing requiring the robot to get past; now a second strike on the same edge pays nothing. $S = \{i\}$: the struck wheel may lift on its own (the kerb exception of 0.4).

- **Does:** pays lifting a wheel over a kerb it has hit, bounded so it cannot be farmed.
- **PS:** P6, P3.
- **Changed:** gait gate; paid only when the lift is part of a diagonal pair ($S \in \mathcal{D}$ at the best rise); also paid for sideways commands (the 10 Nov leaderboard fall was stepping sideways into a step).

### 11.2 `wheel_slip_low_mu`, w = −0.05 in S5a-S5b, −0.1 in S5c (new, introduced last)

$$
f = \sum_{i\ \text{grounded}} [\mu_i < 0.35]\ \min\big(|v_{hub,i,x} - \dot q_{w,i}\,r_w|,\ 3\big)
$$

$\mu_i$ = that wheel's own current friction (friction is drawn per wheel and changes mid-episode); $r_w$ = wheel radius. On from S5c. The gate is per wheel and by friction, not by lane: the slippery lane (μ 0.1-0.35) is what gives robots enough exposure, but any wheel below 0.35 elsewhere (the main range reaches 0.25 at rho = 1, the low tail 0.2-0.25) is charged too. That costs nothing for a wheel that rolls without slipping, so it only adds signal.

- **Does:** on slippery ground the cheapest answer is to stop spinning the wheels (lock them) and step: the professor's conditional wheel locking.
- **PS:** P6 (rain, marble tiles); CG (conditional wheel locking).

---

## 12. Rules the set depends on

### 12.1 Terminations

- Tilt > 0.9 rad (52°). The evaluator counts a fall at 57-64°; terminating at 70° let the policy learn from states the evaluator already scores as falls (SPEED_PLAN X27).
- Any non-wheel body on the ground (trunk, thigh, calf).
- Any self-contact between robot bodies (D2; conaffinity 1 as in the evaluator's MJCF).
- CG below the hard floor $\max(0.24, h_0 - 0.08)$ for 3 steps (not within 0.3 s of a push).
- Trunk front-bottom edge below 0.192 m.
- Leaving the terrain grid onto the border (curriculum plan 8.2): a **time-out**, not penalised.
- Blown-up state or NaN: reset as a **time-out**, not a fall (no −250, not counted in fall statistics or the CG band), as on both earlier branches.

Time-outs are not penalised.

### 12.2 Training settings that are part of the reward design

| Setting | Value | Why |
| --- | --- | --- |
| Rolling resistance | on from iteration 0: a backward force $c\,F_z$ on each grounded wheel ($F_z$ = normal load), $c$ calibrated to the evaluator (about 0.116); fallback ramp if flight passes 7 % | the evaluator has it; adding it to a trained policy took flight from 0.05 to 0.19; with $G_{gait}$ from the start flight earns nothing |
| Stop lane | 8 % of moving robots get a stick release at speed | `stopping_speed` needs practice |
| Deploy limits | deceleration and lateral acceleration 3 m/s² | the CG band was measured at this cap |
| Symmetry | left-right mirror augmentation from iteration 0 only | on a warm-started policy it collapsed (84 % falls) |
| Lateral payload COM | ±7 cm from the start | largest drift cause |
| Friction | 0.25-1.25 (15 % tail at 0.2), each wheel re-drawn every 2.5-4 s; a high-grip tail 1.25-1.6 in S5a onward (D4); very low friction only in the S5c slippery lane | per-wheel changes removed push-rolls; a 0.15 floor cost top speed |
| Payload | a box on the trunk (as the evaluator adds it), per episode, 40 % unloaded, 0-12 kg; a slow slide in 15 % of loaded episodes | 40 % unloaded was free in a one-change test; instant mid-episode re-draws are on SPEED_PLAN's avoid list |
| Grass drag | rolling drag Crr ≤ 0.03 on 20-30 % of episodes, only in S5b | early drag cost 0.26 m/s and made flight free |
| Robustness order | one difficulty dial at a time (the curriculum's interlock) | heavy randomisation from the start made the policy hedge 25-30 % below the command; three simultaneous ramps took v2's falls from 3.5 % to 20 % |
| Sim2real: what the policy sees | **from iteration 0**, actor only: joint position ±0.01 rad, joint velocity ±0.5 rad/s, gyro ±0.05 rad/s (10 % of episodes at xTerra's ±0.2), gravity ±0.05, wheel speed ±0.5 rad/s; gyro bias ±0.01 rad/s per episode; encoder bias ±0.015 rad per robot; command jitter ±0.05 + 2 % with a dead band; xTerra's official delayed actuators | a policy trained on clean inputs overreacts to noise later; the CG models collapse at about 5× their trained joint-velocity noise |
| Robot-parameter randomisation | masses, gains, motor strength, battery sag, joint friction: **off unless xTerra approves**, then S5a only, one at a time | xTerra calls these characterisations and asks to be consulted; team rule SPEED_PLAN R0.2 |

### 12.3 When each term starts (from scratch)

All 44 terms are on from iteration 0, with the gates ($G_{gait}$, `leg_need` with the kerb rule and speed guard) and the evaluator realism of 12.2, except:

| Term | Starts | Why |
| --- | --- | --- |
| `straight_yaw_bias` | S2 | needs straight driving to judge |
| `wheel_placement` | −0.3 from iteration 0; ramped to −0.5 over 1,000 iterations at the start of S3, with every curriculum dial held; −1.0 only if needed (7.1) | applied at full weight at once it cut top speed from 6.03 to 4.3 m/s |
| `wheel_slip_low_mu` | −0.05 from S5a (rho → 1 brings wheels down to μ 0.2-0.25); −0.1 in S5c with the slippery lane | introduced last, once the core set is stable; half weight first so it doesn't arrive at full strength together with a new lane in the last 750 iterations |

Terms that only pay above the rolling limit (`speed_beyond_rolling`, `coordinated_stroke`) need no switch: they pay nothing until the robot passes $v_{roll}$.

**Warm start** (only if from scratch is too slow; curriculum plan section 14): a critic-only warm-up of about 150 iterations with the new rewards at full weight, then new and changed terms ramped from 0 to 1 over 500 iterations, with the optimizer state carried over by parameter name.

### 12.4 Reward budget

Check per-term episode sums after the first 100 iterations of each step and every 500 iterations.

1. The forward-speed group (1.1-1.4) is the largest positive group for robots at the speed cap. In one earlier run it fell to +1.5 per episode against +7 for everything else, and speed stalled at 5 m/s.
2. Sections 4, 5, 7 and 9 together stay within 10-20 % of the absolute reward. Above 25 %, halve the largest of them, one at a time.
3. No single penalty's mean exceeds half of the forward-speed group's mean.
4. Zone 4, the band above $h_{limit}$ and the front-trunk floor are near-termination states: under 1 % occupancy of moving robots.
5. Mean reward per episode stays positive, so ending an episode early never pays.

### 12.5 Checks before any long run

- [ ] Scripted cheat policies score worse than honest driving (also measure the rolling limit $v_{roll}$ first): standing still under a forward command, stamping in place, hopping on all four, a single-leg kerb step, limping on one diagonal pair, a bound (front pair then rear pair), crouching to the floor, leaning without turning, spreading the hips, tucking the wheels under.
- [ ] Each term's joint selection is unit-tested (legs vs wheels).
- [ ] `actuator_saturation` and the simulator's leg actuators use the same measured torque limit at the same joint speed, driving and braking.
- [ ] Bank sign: a scripted left turn at 3 m/s is charged less by `flat_orientation` when it leans left (left side down) than when level or leaning right.
- [ ] Tip margins during a grounded diagonal trot in a straight line stay near 0 (support lines from all four wheels).
- [ ] At zero command, next to a kerb: `leg_need` = 0 and `diagonal_gait` pays 0 (no division by zero).
- [ ] Rewards read true state: a robot with a large gyro bias driving perfectly straight reads about zero error in `straight_yaw_bias` and `heading_hold`.
- [ ] Per-robot values reach the rewards: $h_0$ recomputed at reset and total mass, both with that robot's payload.
- [ ] Tracking rewards read the command before jitter.
- [ ] $G_{gait}$: scripted bound, pace, three-wheel and flight patterns earn no stroke, speed-beyond-rolling, `diagonal_gait`, `kerb_lift` or lifted-leg `hip_sidestep` pay from their first step, a single-leg step after 0.06 s, a bound passing through short sets is caught, and a flying trot with 0.05 s of four-wheel flight per alternation is gated; a grounded diagonal trot earns all of them.
- [ ] The CG band starts from the measured table, extrapolates flat beyond 0.75-6.75 m/s, and its updates skip kerb, obstacle and push falls.
- [ ] Self-collision $r$ chosen from logged poses (9.2), with the thigh-trunk pair included and the stance gap paying nothing.
- [ ] Struck-leg exemption: a scripted kerb lift pays `kerb_lift` and is not charged by `knee_height`, `wheel_placement`, `front_knee_limit` or `front_thigh_above_parallel` within 0.3 s of the strike; strikes on rough tiles pay nothing.
- [ ] Sign and frame tests: bank direction, contact-force frame, CG label = whole-robot subtree COM.
- [ ] Every posture and CG term is about 0 at the default stance with every payload corner.
- [ ] Self-collision sweep across 2.5-3.5 m/s commands (the rolling-to-stride switch).
- [ ] Decisions between variants: 400-iteration one-change tests against a control; gait decisions need ≥ 3 seeds and ≥ 1,500 iterations; differences under 0.05 m/s are noise.

### 12.6 First-run targets

- Zone-1 occupancy ≥ 90 % of moving robots.
- Hip abduction p99 < 10° outside sideways commands.
- Front wheel contact x ≥ hip − 2 cm.
- Flight share at speed < 2 %.
- Non-diagonal airborne time (single wheel beyond the 0.06 s grace, or any non-diagonal pair, three or four wheels) < 2 % of stepping time; same-pair repeats < 5 % of lift-offs.
- Top speed and falls against the previous from-scratch run (4.21 m/s), and kerb success ≥ 80 %.

The weights and new formulas in sections 4.4, 5.1, 6.2, 6.5, 7.2, 9.2, 9.3, 11.2 and the modified `stopping_speed` and `heading_hold` have no training evidence yet; check them first.

### 12.7 Changes in version 2.0

| Change | Section | Why |
| --- | --- | --- |
| Flight gate $[n_{air} \le 2]$ → gait gate $G_{gait}$ (no wheels or one diagonal pair up, 0.06 s grace) on every leg-paid term | 0.4 | a front-pair bound still netted about +1.5/s under the old gate |
| Rolling limit $v_{roll}$ measured, not fixed at 3.0 m/s; used in `leg_need`, `speed_beyond_rolling`, `coordinated_stroke` | 0.3, 0.4, 1.3, 1.4 | rolling resistance changes the wheels' sustained top speed |
| Origin of the speed guard corrected | 0.4 | the step-in-place hack was fixed by the kerb + 2 s rule; the guard closes the same hole in the speed trigger |
| 0.5 table: robot-parameter rows removed (pending xTerra); command jitter and encoder bias added | 0.5 | curriculum plan 6.1, 6.5 |
| How the CG band starts, and updates from the fleet's own tip-over falls every 250 iterations from S2 | 4.1 | matches the curriculum plan; replaces checkpoint sweeps every 500 iterations |
| `soft_landing` is a per-step value, not an event | 6.4 | as written in 1.x it was 50× the live term |
| Self-collision: $r$ is a 4 cm surface gap, to be validated on logged poses | 9.2 | wording; untested value |
| `cost_of_transport`: not raised during S1-S3 | 10.1 | rolling resistance is on from the start |
| Tilt termination 70° → 52° | 12.1 | the evaluator counts a fall at 57-64° |
| 12.2 settings matched to the curriculum plan v2.2; stairs removed | 12.2 | team decision on stairs; rolling resistance from iteration 0; environment-only randomisation |
| 12.3 rewritten as "when each term starts" for a from-scratch run | 12.3 | the old order was for resuming the live v2 run |

### 12.8 Changes in version 2.1

| Change | Section | Why |
| --- | --- | --- |
| `actuator_saturation` reads xTerra's measured leg torque curve; curve added to 0.3 | 0.3, 10.2 | team decision: use xTerra's own characterisation (curriculum plan 6.6) |
| `diagonal_gait`: one progress-ratio rule (planar progress, or yaw ratio for spot turns) | 6.1 | the old text gave two examples and no rule for a mixed command |
| `wheel_slip_low_mu`: gated per wheel by its own friction | 11.2 | friction is per wheel; "applied in a lane" left the gate unclear |
| Pose command held at zero noted under `flat_orientation` | 8.1 | curriculum plan 7.2 (v2.3) |

### 12.9 Changes in version 2.2 (audit of `cg_implementation` and `constrained_test`)

| Change | Section | Why |
| --- | --- | --- |
| Struck-leg exemption $K_i$ on the pose terms | 0.4, 4.3, 7.1-7.3 | `cg_implementation`'s `hit_keep`: the kerb lift needs the fold these terms charge |
| `knee_height` floor −4 cm under turn commands ≥ 0.3 rad/s | 4.3 | banking drops the inner knees about 4 cm (`cg_implementation` turn_drop) |
| `h_safe` fit removed; the measured table is used | 4.1 | the fit gave 0.493 at 0.75 m/s against 0.512 measured |
| Payload height reference stated (trunk top); zone-1 margin at ±10 cm corrected to 6.5 cm | 4.1, 5.2 | the old "≤ 5.0 cm" holds only for ±7 cm |
| Self-collision pairs add thigh-trunk and thigh-thigh; analytic distance code | 9.2 | closest pair (4.2 cm at stance); `mj_geomDistance` box-box errors (constrained_test) |
| `kerb_lift` paid for strikes on obstacle tiles only | 11.1 | the detector fires on 26.6 % of rough-ground steps |
| NaN, blown-up state and off-grid reset as time-outs | 12.1 | both branches; keeps the fall statistics clean |

### 12.10 Changes in version 2.3 (reward audit)

| Change | Section | Why |
| --- | --- | --- |
| Bank target sign flipped: $r^* = -\mathrm{clamp}(\ldots)$ | 8.1 | positive roll lifts the left side, so the old sign asked for an outward lean in every turn (`cg_implementation` used `roll_cmd − lean`) |
| Gait grace only for a single wheel, timed from the last allowed set; no grace for non-diagonal pairs, three or four wheels | 0.4, 6.2 | a bound through short sets, and a flying trot with ≤ 0.06 s flight per step, both kept every leg reward |
| `leg_need`'s obstacle part needs a moving command; `diagonal_gait`'s π = 0 with no command | 0.4, 6.1 | legs unlocked indefinitely beside a kerb; division by a zero turn command |
| Tip margins use wheel lines through all four wheels' positions, floored at 2 cm | 8.2, 8.3 | contact-only lines put a trot's support on its diagonal and charged the maximum every swing |
| `cg_height_band` upper side × 0.2 | 4.1 | v2 effectively ran −2 / −1 on the upper side; −10 is untested |
| `wheel_placement` ramp ends at −0.5; −1.0 only if needed | 7.1 | tighter window than ever tested; the ×10 part costs up to 12/s per wheel |
| `non_diagonal_gait` single-wheel cost 0.5 to start | 6.2 | new term; single-wheel kerb steps were the old way over kerbs |
| `hip_posture` free band stays 10° until the professor confirms 6° | 7.4 | v2 hips p99 0.25-0.37 rad; 6° untested |
| `wheel_slip_low_mu` at half weight from S5a | 11.2 | not at full strength together with a new lane in the last 750 iterations |

### 12.11 Changes in version 2.4 (team decisions D1-D19)

| Change | Section | Decision |
| --- | --- | --- |
| CG band recalibration = `cg_implementation`'s rules (rising $h_{lo}$ table, all terminations, clamp guard), off in S1, files per run; $\delta_{lo}$ removed | 4.1 | D1 |
| Self-contact physical (conaffinity 1) and a termination | 9.2, 12.1 | D2 |
| Yaw gate $Y$ on `speed_beyond_rolling` and `coordinated_stroke` | 1.3, 1.4 | D3 |
| High-grip friction tail 1.25-1.6 from S5a | 12.2 | D4 |
| Hips relaxed under turn commands | 0.4 | D6 |
| Rate hinge in `action_rate` | 8.5 | D8 |
| Spot turns are not "standing" | 3.2, 3.3 | D13 |
| Corrective yaw target $\omega^*$ on straights; latch after the turn ends | 2.3-2.6 | D14 |
| `diagonal_gait` pay capped by cadence | 6.1 | D15 |
| Stop: tracking reads the 3 m/s² profile | 0.2, 1.1-3.3 | D16 |
| Progress factor on sideways and yaw tracking; wide part in `low_speed_linear` | 0.2, 1.2, 2.x | D17 |
| `kerb_lift` only past the edge, once per edge, stall-gated; single struck wheel may lift | 0.4, 11.1 | D18 |
| Penalty sum cap 60/s on sections 4, 5, 7, 9 | 0.2 | D19 |

D5 (ceiling +0.3), D7 (LR floor, one demotion), D9 (drag force), D10 (governor A/B in S4), D11 ($h_0$ from the predictor) and D12 (bank term off, revive if no bank) change the curriculum plan or the code, not a reward.

---

## Ditch

Not part of the final set. The first table can be revived if its symptom appears. The second should not be brought back.

### D.1 Revive only if the symptom appears

| Term | Formula (short) | Revive if | Why it is out |
| --- | --- | --- | --- |
| `track_lin_vel_x_filtered` | Gaussian on $\mathrm{LPF}(v_x)$, w +0.5 | stride speed oscillation is punished by tracking | duplicate of 1.1/1.2 |
| `com_forward_progress` + `com_off_direction` | whole-system COM speed along / across the command, w +2 / −0.5 | trunk surging inflates speed rewards | duplicate progress pay |
| `position_stall` | $[\text{cmd}]\,[\text{stopped}]\,[\text{> 0.5 m behind goal}]$, w −1 | early from-scratch stalls | never fired (−0.002/ep) |
| `track_lin_vel_world` | world-frame velocity tracking, w +1 / +2.5 | heading drift persists after 2.5-2.6 | never fairly tested (heading was unobservable then) |
| `wheel_contact_cycles` | $\sum_i [\text{touchdown}_i]/\Delta t$, w −0.005 | micro-hops under 0.05 s | makes fewer, longer flights cheaper |
| `long_slip` | longitudinal wheel slip, w −0.02 | wheel spin on hard ground | rolling was already nearly slip-free |
| `joint_mirror` | diagonal joint symmetry, w −0.05 | asymmetric diagonal gait | no evidence; may restrict the gait |
| `base_acceleration` | $\lVert \dot v + \omega\times v\rVert^2$, w −0.02 | trunk jerk at kerbs | overlaps 8.4-8.6; needed the $\omega\times v$ fix |
| `joint_acc_legs` | $\sum \ddot q^2$, w −2.5e-7 | leg acceleration spikes | weight too small to act |
| `ride_attitude_rate` | trunk attitude rate at obstacles, w −2.5 | kerb strikes pitch the trunk | moved the disturbance into a 6.7 cm heave |
| `wheel_action_smoothness` | second difference of wheel actions, w −0.005 | wheel command buzz | 8.7 suffices |
| `alive` | +0.5 every step | mean reward goes negative | survival already enforced by `fall` |
| `obstacle_flow` | $\mathrm{clamp}(v_\parallel/\lVert v^c\rVert)^2$ over relief > 4 cm, w +1 | stalls at obstacles | only tested bundled with other changes |

### D.2 Ditched for good

| Term(s) | What went wrong | Job now done by |
| --- | --- | --- |
| `stride_air_time` | pays airborne time with no flight check (up to 15 per touchdown); raised 0.4 → 1.0 it produced a gallop | 6.1 |
| `swing_clearance` | pays every airborne wheel: 4 up = +8/s, cancelling the anti-gallop term | 11.1 |
| speed-scheduled relaxations of anti-air terms (`regime_mix`, `relax_at_speed`, gates at 2.5-3.4 m/s) | skating past 3.44 m/s and 51-53 % of the time with no wheel down at 7 m/s: the main gallop driver | $G_{gait}$-gated `leg_need` |
| `rear_thigh_drive`, `coordinated_stroke_thigh`, `front_thigh_economy` | shaped a rear-drive bound (6.12-6.22 m/s, banned gait) | 1.4 |
| `stance_leg_push`, `stroke`, `stroke_headroom`, `leg_speed_contribution`, `stance_sweep`, `thigh_stroke`, `wheel_nominal_velocity` | wrong wheel-speed gate, free lifting of other wheels, paid braking or airborne swing, or knee/thigh antagonism (5.03 → 4.99 m/s) | 1.4 |
| `excess_speed`, `speed_linear`, `track_lin_vel_x_lin`, `low_speed_precision`, `track_avg_lin_vel_xy`, `directional_progress`, `off_direction` | gait-agnostic or duplicate speed pay; uncapped progress overspeeds; too narrow to earn | 1.1-1.3 |
| `segment_position_goal`, `position_progress` | earned nothing (+0.08) or a net cost (−0.17) | 1.1-1.2 |
| `straight_line_bias`, `straight_yaw_rate`, `world_heading_drift` / `_pos_drift` / `_vel_drift` | earned by slowing down; or zero when heading hold was off | 2.5, 2.6 |
| MUJICA tracking set (`cross_track`, `heading_drift`, `lateral_vel_error`, `yaw_rate_error`, `track_lin_vel_xy`, `forward_progress`), `_exp` kernels with fixed width 0.5 | no gradient beyond ~1 m/s error; never isolated | 1-2 |
| `track_lin_vel_y_lin`, `sideways_swing`, `low_speed_step` | wide scale made drift cheap; replaced by hip-based sidestep; `low_speed_step` unlocked stepping on any stall | 2.1, 2.2 |
| `diagonal_sync`, `diagonal_alternation`, `diagonal_pair_gait`, `diagonal_stroke` | all four airborne scored 1.0; rolling scored 0 so lifting paid; never earned | 6.1 |
| `gait_pattern` (old form), `neighbor_swing`, `air_time_variance`, `feet_air_time_variance`, `stance_balance`, `support_count` | flight had zero variance or was cheap next to stroke pay | 6.2 |
| `feet_air_time_step`, `leg_utility_swing`, `swing_time_band`, `step_over_stalled` | paid lifts or stride frequency without a flight check | 6.1, 11.1 |
| `touchdown_impact`, `ground_reaction_force_moving` / `_stalled`, `contact_forces`, `wheel_impact` | an airborne wheel cost nothing; duplicates | 6.4 |
| `touchdown_slip`, `stance_slip`, `friction_use` | contact-only costs: flight was free | 6.4, 11.2 |
| `wheel_air_low_speed` | anti-lift switched off above 3 m/s | 6.3 |
| `gait_lr_balance`, `lr_symmetry`, hip-mirror penalty, mirror loss on a warm start | no evidence; at speed `lr_symmetry` turned the stroke into a bound; mirror loss gave no drift gain | 2.6 + mirror augmentation from scratch |
| `landing_window` | landing position got worse (19.6 → 23.1 cm), more kerb falls | 7.1 |
| `bank_into_turn`, `bank_error` | paid leaning without turning; charged wobble in spot turns | 8.1 |
| `nose_down_rate` | one-sided | 8.3, 8.4 |
| `lin_vel_z` | eased 60 % at speed for flying strides | 4.2 |
| `base_height`, `base_height_deadband`, `height_band`, `tilt_beyond`, `cg_band_violation`, `cg_height_limits` | world-z height wrong on slopes, drops and stairs; fixed ceilings ignored payload | 4.1 |
| `cg_band_inside`, `upward`, constant `cg_zone_reward` (+2) | paid almost always: alive bonuses | 5.1 |
| `cg_zone_penalty` (5/8 cm circles), `cg_circle`, `cg_rate`, `cg_outside`, `support_margin`, `front_support`, `front_rear_load_share` | zones not tied to trunk or wheels | 5.2 |
| `cg_over_contacts` | no rule in flight; fitted to a gallop | 5.2 |
| `load_transfer`, `load_lr_balance` | gated off with fewer than 3 wheels down | 8.2 |
| `knee_clearance`, `knee_trunk_clearance` | duplicate guards | 4.3, 9.2 |
| `stance_width` | the professor: legs close together is good, only touching is bad | 9.3 + 7.4 |
| `wheel_fore_aft_range`, `wheelbase_min` | −1.0 at once cut speed 6.03 → 4.3 m/s; duplicate window | 7.1 (ramped) |
| `joint_deviation_hip`, `hip_excess`, `hip_range` | relaxed only by forward speed, blocked sidestepping; duplicates | 7.4, 7.5 |
| `joint_pos_penalty`, `thigh_calf_hold`, `stand_still`, `rolling_stance`, `zero_command_stance`, `base_height_standing`, `stance_contact_when_still` | overlapping standing-pose terms; one penalised the wheels through a joint-selection bug | 3.2 |
| `gravity_alignment`, `stand_pose` | fall-recovery skill the PS does not require | — |
| `self_collision_barrier`, `self_clearance`, `self_collision_skin`, `virtual_self_collision`, `trunk_clearance`, `wheel_clearance` | partial coverage of the robot | 9.2, 9.3 |
| `body_contact`, `leg_ground`, `undesired_contacts` | replaced by the ground-contact termination | 9.1 |
| `joint_pos_limits` | duplicate | 9.4 |
| `calf_overspeed`, `hip_thigh_overspeed`, `soft_torque_limit`, `thigh_torque_reserve`, `torque_margin`, `wheel_action_saturation` | duplicates of the torque-speed line | 10.2 |
| `joint_torques`, `joint_power`, `power`, `leg_cot` | ineffective at their weights (0.2 % of reward) or anti-stroke | 10.1 |
| `stumble_reflex` | never fired | — |
| `command_change_smoothness`, `support_count` | inert | — |
| `ground_rolling_drag` (event) | −0.26 m/s; made contact costly and flight free | late grass drag (12.2) |
