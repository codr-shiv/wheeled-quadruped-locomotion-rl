# DHAV-Hy ultimate reward reference

Final reward set for the xTerra high-speed wheeled-quadruped task. 44 reward terms in 11 behaviour groups, plus the gates, terminations and training rules they depend on. Every term is given as a formula, with what it makes the robot do and which requirement it serves. Terms that were modified are given in their final form; their pre-change version is noted in one line. Everything not in the final set is at the end, under **Ditch**.

Version 2.0, 2026-11-27. Final version, matched to `CURRICULUM_PLAN.md` v2.2. Changes from 1.1 are listed at the end of section 12.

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

### 0.4 Gates shared by many terms

**Leg need** says when the legs may be used. It is 0 when rolling is enough.

$$
\text{leg\_need} = \max\Big(\underbrace{\mathrm{clamp}\big(\tfrac{v^c_x - v_{roll}}{0.4},0,1\big)[v_x \ge v_{roll} - 0.5]}_{\text{beyond the wheels}},\ \underbrace{\mathrm{clamp}\big(\tfrac{|v^c_y|}{0.15},0,1\big)}_{\text{sideways}},\ \underbrace{\mathrm{clamp}\big(\tfrac{|\omega^c_z|-0.8}{0.4},0,1\big)}_{\text{hard turns}},\ \underbrace{[\text{kerb}]\,[t_{stall}\le 2\,\text{s}]}_{\text{obstacle}}\Big)
$$

[kerb] = the terrain sensor sees a step ≥ 6 cm within ±10 cm of a wheel. The stall timer refills once the robot makes progress again.

Two rules stop leg pay being earned by standing still. The **kerb + 2 s rule** fixed the original "step in place" hack: v2's old stall rule (forward command, no progress) unlocked the legs anywhere, and the robot learned to step in place instead of driving. The **speed guard** $[v_x \ge v_{roll} - 0.5]$ closes the same hole in the speed trigger, which reads the *commanded* speed: without it, a robot standing still under a fast command would count as needing its legs.

**Gait gate.** Let $S$ be the set of wheels off the ground, and let the allowed sets be "none" and one diagonal pair:

$$
\mathcal{D} = \big\{\varnothing,\ \{\text{FL,RR}\},\ \{\text{FR,RL}\}\big\}
$$

Every term that pays for leg use is multiplied by

$$
G_{gait} = \big[\, S \in \mathcal{D}\ \ \lor\ \ t_S \le 0.06\ \text{s} \,\big]
$$

where $t_S$ is how long the robot has been continuously in a set outside $\mathcal{D}$. The 0.06 s grace covers the moment between two diagonal partners leaving or touching the ground, and contact flicker on bumps.

So no lift, stroke or speed-above-rolling reward can be earned in flight, with three wheels up, in a bound or pace (front pair, rear pair or same side up), or on one leg. Every lineage that beat about 5 m/s did it through flight; and with the earlier gate ($n_{air} \le 2$) a front-pair bound still netted about +1.5/s (rear-leg stroke and speed pay against the −3/s non-diagonal penalty). With $G_{gait}$ it earns nothing and pays the penalty.

**Hip need** says when the hips may leave zero.

$$
\text{hip\_need} = \max\Big(\mathrm{clamp}\big(\tfrac{|v^c_y|}{0.05},0,1\big),\ [\text{push active or ended} < 1\,\text{s ago}],\ z_{need}\Big)
$$

$z_{need}$ = 0 with the CG in the 7 cm circle, rising linearly across the trunk band (zone 2, section 5) to 1 at the trunk edge, 1 outside it.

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
f = \mathrm{clamp}\Big(1 - \frac{\lVert v_{xy} - v^c_{xy}\rVert}{\max(0.5,\ 0.3\lVert v^c_{xy}\rVert)},\,0,\,1\Big)\cdot\big(1 - [\lVert v^c_{xy}\rVert < 0.1]\,[|\omega^c_z| \ge 0.1]\big)
$$

- **Does:** a linear pull toward the command at every speed, so every 0.1 m/s of shortfall costs the same (the bell is flat near its peak). Took 1-5 m/s commands from 0.85/1.74/2.20/3.59/4.24 to 0.89/1.85/2.73/3.78/4.60 m/s.
- **PS:** P1, P2.
- **Changed:** width floor 1.0 → 0.5 m/s (at 1.0 it paid 70 % for standing at a 0.3 m/s command), and off during spot turns.

### 1.3 `speed_beyond_rolling`, w = +2.0 (modified)

$$
f = [v^c_x > v_{roll} + 0.2]\ \mathrm{clamp}\Big(\frac{v_x - v_{roll}}{v^c_x - v_{roll}},0,1\Big)\, G_{gait}
$$

- **Does:** pays the fraction of the gap between rolling speed and the command that the robot closes. Only legs can earn it.
- **PS:** P1.
- **Changed:** gait gate added; $v_{roll}$ is the measured rolling limit under rolling resistance (was a fixed 3.2 m/s).

### 1.4 `coordinated_stroke`, w = +5.0 (modified)

$$
f = \frac{1}{4}\sum_{i} c_i\, m_i\ \frac{\mathrm{clamp}(-u_{i,x},0,3.5)}{3.5}\ \exp\!\Big(-\Big(\frac{u_{i,z}}{0.8}\Big)^2\Big)\ \mathrm{ramp}(v^c_x;\,v_{roll}+0.4,\,v_{roll}+1.0)\ \mathrm{ramp}(v_x;\,v_{roll},\,v_{roll}+0.6)\ G_{gait}
$$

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
- **Changed:** upper clip 0.4 → 0.8 (at 0.4 it paid 0.001 at a 2 rad/s command with a 0.45 ratio: no gradient).

### 2.4 `track_ang_vel_z_lin`, w = +3.0 (modified)

$$
f = \mathrm{clamp}\Big(1 - \frac{|\omega_z - \omega^c_z|}{\max(0.3,\ 0.6\,|\omega^c_z|)},0,1\Big)
$$

- **Does:** a linear yaw pull that never goes flat. This term alone took turning from 0 to ±0.98 rad/s at a ±1 rad/s command.
- **PS:** P2.
- **Changed:** fixed width 0.4 → $\max(0.3, 0.6|\omega^c_z|)$ (no gradient beyond 0.4 rad/s error before).

### 2.5 `heading_hold`, w = −5.0 (modified)

$$
f = [|\omega^c_z| < 0.1]\ \min\big(|\mathrm{wrap}(\psi - \psi_{ref})|,\ 0.5\big)
$$

$\psi_{ref}$ is latched to the current heading at the moment $|\omega^c_z|$ drops below 0.1 (and at episode start), and held until the next turn command.

- **Does:** an integral-type correction of heading drift on straights. The deploy wrapper feeds the same heading error to the policy, so the policy can see what it is penalised for. Cut 6 m/s drift from 9-22 m to 2.2-4.8 m.
- **PS:** P9, P2.
- **Changed:** active only without a turn command. Before, $\psi_{ref}$ integrated $\omega^c_z$ during turns; any under-tracked turn saturated it at 0.5 rad within 0.5 s, giving a constant −2.5/s with no gradient.

### 2.6 `straight_yaw_bias`, w = +2.5 (new form)

$$
f = \exp\!\Big(-\Big(\frac{\mathrm{LPF}_{1s}(\omega_z)}{0.05}\Big)^2\Big)\ [|\omega^c_z| < 0.05]\ [|v^c_x| \ge 0.5]\ \mathrm{clamp}\Big(\frac{v_x/v^c_x - 0.7}{0.15},0,1\Big)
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

standing = $\lVert v^c\rVert < 0.1$ and $\lVert v_{xy}\rVert < 0.2$.

- **Does:** holds the default pose at rest and in the first 0.4 s, so the dash starts from the default pose under load. Its predecessor fixed the 10 kg sag (front knee 0.198 → 0.24-0.30 m).
- **PS:** P5, P8.

### 3.3 `no_command_motion`, w = −0.05

$$
f = [\lVert v^c\rVert < 0.1]\ \Big(\min(\lVert v_{xy}\rVert^2,3) + \min(\omega_z^2,2) + \min\big(\textstyle\sum_{w}\dot q_w^2,\ 45\big)\Big)
$$

- **Does:** the only term that pins the wheels at zero command; the bell kernels still pay almost fully for a slow creep.
- **PS:** P8 (zero-command drift is a fail), P9.

---

## 4. CG bounds, vertical

Together these keep the CG height in a speed-dependent band: below the measured safe ceiling, no lower than the robot's own stance allows, and steady rather than bobbing. The knees adjust the height inside the band.

### 4.1 `cg_height_band`, w = −10.0 (modified)

$$
h_{hi} = \min\big(h_{safe}(v_x),\ h_0 + 0.04\big),\qquad h_{lo} = h_0 - \delta_{lo},\ \delta_{lo}\in[0.03,0.08]\ (\text{start } 0.05)
$$

$$
f = \min\Big(\Big(\frac{\mathrm{relu}(h - h_{hi})}{h_{limit}(v_x) - h_{safe}(v_x)}\Big)^2,\ 9\Big) + \min\Big(\Big(\frac{\mathrm{relu}(h_{lo} - h)}{0.02}\Big)^2,\ 9\Big)
$$

Hard floor: terminate after 3 steps with $h < \max(0.24,\ h_0 - 0.08)$, except within 0.3 s of a push.

$h_{safe}$ and $h_{limit}$ are the measured 10 % and 50 % fall heights (fit $h_{safe}(v) = \max(0.475,\ 0.494 - 0.0032\max(0, v-0.5))$):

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

**How the band starts.** At iteration 0 every quantity has a defined value; nothing waits for training data:

| Quantity | Starting value |
| --- | --- |
| $h_{safe}(v)$, $h_{limit}(v)$ | the measured table above, per 0.5 m/s speed bin. Below 0.75 m/s the 0.75 values are used; above 6.75 m/s the 6.75 values. This table is also the file the actor's derived features read at start-up |
| $h_0$ | computed for each robot at every reset: the whole-system CG height at the default stance with that robot's payload |
| $\delta_{lo}$ | 0.05 m, so $h_{lo} = h_0 - 0.05$ |
| Hard floor | $\max(0.24,\ h_0 - 0.08)$ |

For an unloaded robot standing still that gives a band of 0.304-0.394 m and a hard floor of 0.274 m. For most robots the upper bound is set by $h_0 + 0.04$, not by $h_{safe}$; the measured curve only binds with a heavy payload carried high (10-12 kg at +14 cm). So the starting table matters mainly for those robots, and it starts from a trained policy's measured limits (the 11,400 sweep), which is a reasonable prior for a policy that is still learning.

**How the band moves (learnable bounds).**

- **Upper curves, from S2 on, every 250 iterations:** re-estimated from the training fleet's own falls as P(tip-over within 1 s | speed bin, CG height). Only roll-over and pitch-over falls on flat, rough and slope tiles count; falls at kerbs and obstacles, and pushes, are excluded, so falls that have nothing to do with CG height don't pull the curve down. The new table is 0.5 old + 0.5 estimated, moved at most 1.5 cm per update; a drop of more than 3 cm over two updates is refused and flagged. Speed bins without enough data (for example above the current speed cap) keep their values. Off in S1, where falls come from learning to stand.
- **Lower bound, every 250 iterations:** floor events (knee-height violations, front-trunk floor hits, CG-floor terminations) above 1 % of moving robots → $\delta_{lo}$ −= 0.005; below 0.2 % with kerb success under 80 % → $\delta_{lo}$ += 0.005; always within [0.03, 0.08].
- **Frozen in S5**, so the band exported with the final model is the one it was polished with. The current table and $\delta_{lo}$ are written into the policy's derived features and `deploy.yaml`, and given to the actor with its estimated $h$.

- **Does:** the professor's "two curves": no cost up to the safe height, cost 1 at the limit height, quadratic beyond; a payload-relative floor below.
- **PS:** P3, P5, P8 (base not too high or low); CG.
- **Changed:** replaces a fixed ceiling around $h_0$ and an analytic tipping formula; no "inside" bonus (inside 98 % of the time, it was a second alive bonus).

### 4.2 `cg_vertical`, w = −4.0 (modified)

$$
f = \mathrm{clamp}(\dot h,-1,1)^2 + \min\Big(\Big(\frac{h - \mathrm{LPF}_{1s}(h)}{0.02}\Big)^2,9\Big),\quad \times 0.5 \text{ only if exactly one diagonal pair is airborne and leg\_need} > 0
$$

- **Does:** charges fast vertical CG motion and slow bobbing.
- **PS:** P8 (height bobbing); CG ("no unnecessary up-down").
- **Changed:** the easing applied whenever any wheel was airborne, so lifting wheels halved the largest penalty, an incentive toward flight.

### 4.3 `knee_height`, w = −8.0

$$
f = \sum_{k\in\text{knees}} \mathrm{clamp}\Big(\frac{z^{floor}_k - z_k}{0.02},0,2\Big)^2,\qquad z^{floor} = \begin{cases}0.21 / 0.25\ \text{m (front/rear)}\\ 0.19 / 0.23\ \text{m if leg\_need} > 0 \text{ or } |\omega^c_z| > 1\end{cases}
$$

$z_k$ = knee height above the terrain under it (ray cast). Thigh or calf ground contact terminates.

- **Does:** keeps knees off the ground at speed. −2 → −8 raised the lowest 1 % of front knees from 16.9 to 19.0 cm.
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

- **Does:** linear inside the trunk projection, quadratic beyond it, ten times heavier outside the wheels. Zone 2 is a 3 cm band sideways and an 11 cm band fore-aft. The default CG (3.1 cm) and every payload corner up to 12 kg (at most 5.0 cm) sit in zone 1, so payload alone is never penalised.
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
f = \frac{1}{\Delta t}\ \text{leg\_need}\ \pi\ G_{gait},\qquad \pi = \text{progress ratio, e.g. } \mathrm{clamp}(v_x/v^c_x,0,1) \text{ or } \mathrm{clamp}(v_y/v^c_y,0,1)
$$

- **Does:** pays each alternation of diagonal pairs, only when legs are needed and the body is making progress (two earlier hacks, stepping in place and stamping, were closed by the progress factor and the stall rule).
- **PS:** P8 (gait), P1, P6; CG (diagonal walking, not gallop).

### 6.2 `non_diagonal_gait`, w = −1.5 (modified, replaces `gait_pattern`)

Two parts. The first charges every airborne set outside $\mathcal{D}$ once it has lasted longer than a 0.06 s grace window (so the few milliseconds between two partners leaving or touching the ground, and contact flicker on bumps, are free). The second charges stepping with the same diagonal pair twice in a row.

$$
v(S) = \begin{cases}
0 & S \in \mathcal{D}\\
1 & |S| = 1 \quad\text{(one wheel up: half a diagonal step, or a single-leg step)}\\
2 & |S| = 2,\ S \notin \mathcal{D} \quad\text{(front pair, rear pair or same side: bound, pace)}\\
3 & |S| = 3\\
5 & |S| = 4 \quad\text{(flight)}
\end{cases}
$$

$$
f = v(S)\,[\,t_{S} > 0.06\ \text{s}\,] \;+\; \frac{1}{\Delta t}\,[\text{diagonal lift-off of the same pair as the previous one, within 1.5 s}]
$$

$t_S$ = how long the robot has been continuously in a set outside $\mathcal{D}$.

| Pattern | Cost |
| --- | --- |
| Rolling, or one diagonal pair up | 0 |
| Diagonal partners out of sync by ≤ 0.06 s | 0 |
| Single wheel up (single-leg step, kerb step on one wheel, partner out of sync > 0.06 s) | −1.5 /s |
| Front pair, rear pair or same-side pair up (bound, pace, gallop phase) | −3 /s |
| Three wheels up | −4.5 /s |
| All four up (flight) | −7.5 /s |
| Same diagonal pair stepping twice in a row | −1.5 per repeat |

- **Does:** makes the diagonal trot the only free way to use the legs. Every other stepping pattern, including a single-leg step, costs, and so does limping on one diagonal.
- **PS:** P8 (no gallop, bound, flight or erratic stepping), P3; CG (diagonal walking).
- **Changed:** `gait_pattern` charged neighbouring pairs, three up and flight, but a single wheel up and same-pair repeats were free; a 0.06 s grace window now separates real patterns from lift-off timing and bumps.
- **Consequence:** kerbs and sidesteps must also be crossed with diagonal pairs (the stepping front wheel's diagonal rear partner lifts with it). `kerb_lift` and `hip_sidestep` pay only for lifts inside a diagonal pair (2.2, 11.1), so a single-leg kerb step earns nothing and costs 1.5/s. Check kerb success after this change; single-front-wheel lifts were the old way over kerbs.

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

### 7.1 `wheel_placement`, w = −0.3 → −1.0 over 1,000 iterations (modified)

For each front wheel, $x$ = contact-point x in the trunk yaw frame:

$$
e_1 = \mathrm{relu}\big((0.224 - 0.02) - x\big),\quad e_2 = \mathrm{relu}(0.178 - x),\quad e_3 = \mathrm{relu}\big(x - (0.224 + 0.15)\big)
$$

$$
f_{front} = \min\Big(\big(\tfrac{e_1}{0.03}\big)^2,4\Big) + 10\min\Big(\big(\tfrac{e_2}{0.02}\big)^2,4\Big) + \min\Big(\big(\tfrac{e_3}{0.05}\big)^2,4\Big)
$$

For each rear wheel, with $x_r$ the contact x relative to its hip: $f_{rear} = \min\big((\mathrm{dist}(x_r, [-0.20, +0.04])/0.05)^2, 4\big)$. $f = \sum f_{front} + \sum f_{rear}$.

The "inside the placement window" test used by `coordinated_stroke` is $e_1 = e_2 = e_3 = 0$.

- **Does:** front wheel at most 2 cm behind the front hip (soft), never behind the trunk's front edge (hard, ×10), not over-reaching. The weight ramps because −1.0 applied at once cut top speed from 6.03 to 4.3 m/s with eight times the falls.
- **PS:** P8 (wheels not tucked or behind the hips), P3; CG (front wheels below/ahead of the hips and trunk front).
- **Changed:** the front window allowed 6 cm behind the hip and had no trunk-edge limit; it also merges `wheelbase_min`.

### 7.2 `front_knee_limit`, w = −5.0 (new)

$$
f = \sum_{k\in\text{front knees}} \min\Big(\Big(\frac{\mathrm{relu}(x_k - 0.158)}{0.02}\Big)^2,\ 9\Big)
$$

- **Does:** keeps each front knee at least 2 cm behind the trunk's front edge (default knee x = +0.072 m, a 10.6 cm margin).
- **PS:** P8, P4; CG (knees never ahead of the trunk).

### 7.3 `front_thigh_above_parallel`, w = −2.0

$$
f = \sum_{\text{front legs}} \min\Big(\Big(\frac{\mathrm{relu}(z_{knee} - z_{hip})}{0.02}\Big)^2,\ 4\Big)\quad (\text{trunk frame})
$$

- **Does:** a front thigh never rises above the trunk line. It never fires in practice: a guard rail on a hard rule.
- **PS:** P8; CG (front hips parallel, never above).

### 7.4 `hip_posture`, w = −1.0 (modified)

Per hip, $a = |q_{hip}|$:

$$
f = (1 - \text{hip\_need}) \sum_{\text{hips}} 3\ \mathrm{clamp}\Big(\frac{a - 6^\circ}{24^\circ - 6^\circ},0,1\Big)
$$

- **Does:** hips free up to 6°, then a linear cost to 3/s at 24°; switched off for sideways commands, during and 1 s after a push, and progressively as the CG leaves the 7 cm circle.
- **PS:** P8 (hips spreading); CG (hips only for vy/push, relaxed by CG zone).
- **Changed:** free band 10° → 6°; relaxation tied to the professor's zones instead of a 5-8 cm band.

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
f = \big(g^b_x - \sin p^*\big)^2 + \big(g^b_y + \sin r^*\cos p^*\big)^2,\qquad p^* = 0,\quad r^* = \mathrm{clamp}\Big(\arctan\frac{0.9\,v_x\,\omega_z}{g},\ -0.25,\ 0.25\Big)
$$

$g^b$ = gravity direction in the body frame; $v_x\omega_z$ uses the measured, not commanded, velocities.

- **Does:** level trunk, banked into turns like a cyclist. A 0.25 rad bank raises the unloaded lateral-acceleration limit from 5.5 to 9.3 m/s². No lean for pure sideways motion ($v_x\omega_z = 0$).
- **PS:** P3, P8 (no leaning in sideways motion); CG (natural banking).
- **Changed:** bank limit 0.20 → 0.25 rad; this is now the only bank term (`bank_into_turn` and `bank_error` ditched).

### 8.2 `tip_margin_lateral`, w = −3.0

$$
\rho_{lat} = \frac{|v_x\,\omega_z|\ h}{g\ d_{out}},\qquad f = \mathrm{clamp}\Big(\frac{\rho_{lat} - 0.5}{0.5},0,2\Big)^2
$$

$d_{out}$ = lateral distance from the CG projection to the outer wheels' contact line; $h$, CG from the whole system.

- **Does:** the rollover ratio (1 = on the edge); charged above 0.5. Covers turns harder than the 3 m/s² the CG band was measured at.
- **PS:** P3; CG (centrifugal force, radius of curvature).

### 8.3 `tip_margin_longitudinal`, w = −1.5 (modified)

$$
\rho_{lon} = \frac{|\bar a_x|\ h}{g\ d_{fa}},\quad \bar a_x = \mathrm{LPF}_{0.1s}(\dot v_x),\qquad f = \mathrm{clamp}\Big(\frac{\rho_{lon} - 0.5}{0.5},0,2\Big)^2
$$

$d_{fa}$ = distance from the CG projection to the front contact line when braking, to the rear contact line when accelerating.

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
f = \sum_{j\in\text{legs}} (a_{t,j} - a_{t-1,j})^2\ \big(1 - 0.6\,\mathrm{ramp}(v^c_x;4.0,5.5)\big)
$$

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

Two bodies count as too close when their surfaces are within $r = 0.04$ m of each other (equivalently, every collision geometry inflated by 2 cm), measured in a training-only distance check (physics unchanged). For every non-adjacent body pair $(A,B)$ (trunk-calf, trunk-wheel, calf-calf, wheel-wheel, wheel-other leg's calf) with surface gap $\text{gap}_{AB}$:

$$
f = \sum_{(A,B)} \min\Big(\Big(\frac{\mathrm{relu}(r - \text{gap}_{AB})}{r}\Big)^2,\ 4\Big) + 0.5\sum_{(A,B)} [\text{gap}_{AB} \le 0]
$$

- **Does:** a barrier that starts 4 cm before contact, over the whole robot. Without a barrier 45 of 84 turn runs self-collided; with one, 0.
- **PS:** P4.
- **Changed:** the live barrier covered leg segments only (capsules). Must be a geometric distance check: the stock training model has `conaffinity=0`, which hides robot-robot contacts.
- **Check $r$ before training:** measure every pair's gap at the default stance and over poses logged from the v2 run, and use the largest $r$ for which under 1 % of normal-driving steps pay anything (expected 2-4 cm). Pairs that are naturally close (calves near the trunk in a crouch) would otherwise pay constantly and fight the CG band.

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
f = \sum_{j\in\text{legs}} \mathrm{clamp}\Big(\frac{|\tau_j|/\tau^{avail}_j(\dot q_j) - 0.8}{0.2},0,1\Big),\qquad \tau^{avail}_j(\dot q) = \tau^{peak}_j\Big(1 - \frac{|\dot q|}{\omega^{0}_j}\Big)
$$

$\omega^0_j$ = motor no-load speed.

- **Does:** keeps each leg motor below 80 % of the torque it can give at its current speed; also covers knee overspeed. Moves stroke work from the torque-limited front thighs to the rear.
- **PS:** P8 (motors derated, do not rely on peak torque), P7.

---

## 11. Terrain, kerbs and low friction

A 10 cm kerb is taller than the 8.6 cm wheel radius, so the front leg must lift at least 12 cm; wheels alone jam.

### 11.1 `kerb_lift`, w = +2.0 (modified)

After an edge strike on wheel $i$ (contact normal > 45° from vertical, > 30 N), with $\Delta z_i$ the best axle rise in the strike window:

$$
f = \frac{1}{\Delta t}\ \kappa_i\ \mathrm{clamp}\Big(\frac{\Delta z_i}{0.12},0,1\Big)\ [v^c_x \ge 0.3 \lor |v^c_y| \ge 0.1]\ [S \in \mathcal{D}]\ G_{gait},\qquad \kappa_{front} = 1,\ \kappa_{rear} = 0.5
$$

paid once per wheel per strike.

- **Does:** pays lifting a wheel over a kerb it has hit, bounded so it cannot be farmed.
- **PS:** P6, P3.
- **Changed:** gait gate; paid only when the lift is part of a diagonal pair ($S \in \mathcal{D}$ at the best rise); also paid for sideways commands (the 10 Nov leaderboard fall was stepping sideways into a step).

### 11.2 `wheel_slip_low_mu`, w = −0.1 (new, introduced last)

$$
f = [\mu < 0.35]\ \sum_{i\ \text{grounded}} \min\big(|v_{hub,i,x} - \dot q_{w,i}\,r_w|,\ 3\big)
$$

applied in a low-friction lane ($\mu$ 0.1-0.35); $r_w$ = wheel radius.

- **Does:** on slippery ground the cheapest answer is to stop spinning the wheels (lock them) and step: the professor's conditional wheel locking.
- **PS:** P6 (rain, marble tiles); CG (conditional wheel locking).

---

## 12. Rules the set depends on

### 12.1 Terminations

- Tilt > 0.9 rad (52°). The evaluator counts a fall at 57-64°; terminating at 70° let the policy learn from states the evaluator already scores as falls (SPEED_PLAN X27).
- Any non-wheel body on the ground (trunk, thigh, calf).
- CG below the hard floor $\max(0.24, h_0 - 0.08)$ for 3 steps (not within 0.3 s of a push).
- Trunk front-bottom edge below 0.192 m.
- Blown-up state or NaN.

Time-outs are not penalised.

### 12.2 Training settings that are part of the reward design

| Setting | Value | Why |
| --- | --- | --- |
| Rolling resistance | on from iteration 0: a backward force $c\,F_z$ on each grounded wheel ($F_z$ = normal load), $c$ calibrated to the evaluator (about 0.116); fallback ramp if flight passes 7 % | the evaluator has it; adding it to a trained policy took flight from 0.05 to 0.19; with $G_{gait}$ from the start flight earns nothing |
| Stop lane | 8 % of moving robots get a stick release at speed | `stopping_speed` needs practice |
| Deploy limits | deceleration and lateral acceleration 3 m/s² | the CG band was measured at this cap |
| Symmetry | left-right mirror augmentation from iteration 0 only | on a warm-started policy it collapsed (84 % falls) |
| Lateral payload COM | ±7 cm from the start | largest drift cause |
| Friction | 0.25-1.25 (15 % tail at 0.2), each wheel re-drawn every 2.5-4 s; very low friction only in the S5c slippery lane | per-wheel changes removed push-rolls; a 0.15 floor cost top speed |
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
| `wheel_placement` | −0.3 from iteration 0; ramped to −1.0 over 1,000 iterations at the start of S3, with every curriculum dial held | applied at full weight at once it cut top speed from 6.03 to 4.3 m/s |
| `wheel_slip_low_mu` | S5c, with the slippery lane | introduced last, once the core set is stable |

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
- [ ] Rewards read true state: a robot with a large gyro bias driving perfectly straight reads about zero error in `straight_yaw_bias` and `heading_hold`.
- [ ] Per-robot values reach the rewards: $h_0$ recomputed at reset and total mass, both with that robot's payload.
- [ ] Tracking rewards read the command before jitter.
- [ ] $G_{gait}$: scripted bound, pace, single-leg and flight patterns earn no stroke, speed-beyond-rolling, `diagonal_gait`, `kerb_lift` or lifted-leg `hip_sidestep` pay once past the 0.06 s grace; a diagonal trot earns all of them.
- [ ] The CG band starts from the measured table, extrapolates flat beyond 0.75-6.75 m/s, and its updates skip kerb, obstacle and push falls.
- [ ] Self-collision $r$ chosen from logged poses (9.2).
- [ ] Sign and frame tests: bank direction, contact-force frame, CG label = whole-robot subtree COM.
- [ ] Every posture and CG term is about 0 at the default stance with every payload corner.
- [ ] Self-collision sweep across 2.5-3.5 m/s commands (the rolling-to-stride switch).
- [ ] Decisions between variants: 400-iteration one-change tests against a control; gait decisions need ≥ 3 seeds and ≥ 1,500 iterations; differences under 0.05 m/s are noise.

### 12.6 First-run targets

- Zone-1 occupancy ≥ 90 % of moving robots.
- Hip abduction p99 < 10° outside sideways commands.
- Front wheel contact x ≥ hip − 2 cm.
- Flight share at speed < 2 %.
- Non-diagonal airborne time (beyond the 0.06 s grace) < 2 % of stepping time; same-pair repeats < 5 % of lift-offs.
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
