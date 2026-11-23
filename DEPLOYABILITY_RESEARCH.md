# Deployability research (2026-11-24)

Trigger: organisers' review PDF ("XTerra Robotics Review Meet"). A policy must pass a **deployability gate** in sim, meaning stable posture, no self-collision, smooth motion and good command tracking. Only then do top speed and COT rank it. This document collects the literature and turns it into a plan. Nothing is implemented yet.

## 1. Where we stand

The current task (CG-V2-FT) has **66 reward terms and 7 terminations**. Measured against the PDF:

| PDF item | Our setup | Status |
|---|---|---|
| Heavy leg use or large contact forces when not needed | `stance_leg_push`, `diagonal_stroke`, `coordinated_stroke` (+5), `rear_thigh_drive` (+5), `stride_air_time`, `speed_beyond_rolling` (+2) all *pay* for leg strokes | **against the gate** |
| Large height changes; nosedive | `base_height` speed-gated (relax 0.7); `lin_vel_z` relaxed 0.6 at 4–5.5 m/s | **relaxed at speed** |
| Jerky joints | `action_rate` and `smoothness` relaxed 0.6 at speed | **relaxed at speed** |
| Hips spreading, keep hip at 0 | `joint_deviation_hip` gated 2.5–3.4 m/s, relax 0.5 | **relaxed at speed** |
| Yaw tested at high friction | friction DR capped at 1.25 on purpose; ±3 rad/s skid deadzone; spin-out at top speed | **untested regime** |
| vy tracking | vy05 0.92 and vy03_10kg 0.80 (35,400), below 34,900 | weak |
| Self-collision with a gap | barrier, termination, knee-trunk barrier; 23 mm min clearance at 35,400 | good, keep |
| Stance and CG | CG band, h/2 lower bound, CG over contacts | good, keep |
| Pushes and payload | 50–300 N × 0.1 s every 4–8 s; COM band; −1 to +12 kg | good, check while moving fast |
| Zero-command drift | `stand_still`, `joint_pos_penalty` ×15, `no_command_motion` | present, unmeasured |

**Conclusion:** the stability terms were deliberately relaxed at speed, and the speed terms pay for exactly the behaviour the organisers reject. Tuning weights will not get us out of this. The reward needs restructuring.

## 2. Literature findings

### 2.1 How wheeled-legged RL controllers move (consensus)
- **They drive with the legs held near the default pose at all speeds** and use the legs as suspension only. Sources:
  - ETH ANYmal-W (Lee et al., Sci. Robotics 2024, arXiv 2405.01792): 5 m/s on wheels only, mechanical COT about 0.01 when driving.
  - Unitree Go2-W / B2-W in robot_lab (github.com/fan-ziqi/robot_lab, `config/wheeled/unitree_go2w`): **the same action scales as ours** (hip 0.125, thigh/calf 0.25, wheel 5.0).
- robot_lab's key term is `joint_pos_penalty`: L2 distance of the legs from the default pose, **always on**, ×5 at zero command (weight −1.0).
- **vy comes from stepping** (lateral foot placement, trot-like). No published policy skates sideways. In arXiv 2601.10723 an end-to-end baseline *failed to learn vy*; a gait prior fixed it.
- **Yaw comes from skid steer plus stepping at high rates.** Skid steer saturates at high μ, because the long wheelbase scrubs. That explains our high-friction yaw risk (2601.10723, 2507.22345, 2010.06322).
- **No RL work uses leg strokes on driven wheels to exceed the rolling limit.** Our 6 m/s bound/skate is off the published path, and it is the behaviour the PDF flags.
- Height is held with a deadband (±5 cm, Lee), v_z² −1.25…−2, roll/pitch rate −0.05…−0.4, orientation −1…−2.

### 2.2 Enforcing hard rules without weight tuning (constrained RL)

| Method | Mechanism | Evidence | Effort | Pitfalls |
|---|---|---|---|---|
| **CaT**, Constraints as Terminations (arXiv 2403.18765) | per step δ = maxᵢ pᵢᵐᵃˣ·clip(cᵢ⁺/cᵢᵐᵃˣ,0,1); rewards ×(1−δ), δ used as a soft done. Hard rules p=1; soft p 0.05→0.25 ramped to about 60% of training | Solo-12 sim2real; more than 60 constraints; 0.5% torque violation vs 8% for N-P3O | about 1 day. With our LSTM, keep real `dones` for hidden-state resets and add a separate float δ buffer in GAE | rewards must be **positive** (a negative penalty × (1−δ) rewards violation), so our negative terms would have to go; a constraint violated from the start blocks learning |
| **N-P3O** (arXiv 2309.15430, ETH, wheeled-legged ANYmal) | penalised PPO with cost critic(s) on indicator costs, normalised so κ≈1 | **the only wheeled-legged constrained-RL sim2real result**; joint-speed violations 533 → 0.49 per episode | about 2 days (cost critic, normalisation, κ schedule) | κ annealing details inconsistent in the paper |
| PID-Lagrangian (arXiv 2007.03964) | λ from PID on J_C − d | Safety Gym; on legged robots it needed 5 tuning rounds | about 1.5 days on top of cost critics | λ blow-up when ε = 0 |
| CBF / safety filter (arXiv 2510.14959) | projection during training only | humanoid sim2real | geometric constraints only | organisers run the raw policy, so transfer is partial |

Literature thresholds:
- joint speed and torque ≤ 75% of physical (P3O);
- |hip ab/ad| ≤ 0.2 rad (CaT);
- base roll/pitch ≤ 0.1 rad (CaT);
- action rate ≤ half the joint speed limit (P3O);
- foot force ≤ about 2× the static per-foot load (CaT; the scaling is inferred);
- probabilistic constraint limit 0.025 (Kim et al., arXiv 2308.12517).

### 2.3 Smoothness and deployability techniques
- **First- and second-order action smoothness on leg targets.** legged_gym −0.01; walk-these-ways −0.1 each on scaled targets; Hound, a 6.5 m/s quadruped (arXiv 2312.17507), −2.5 / −0.8. Plus joint acceleration −2.5e-7.
- **Lipschitz gradient penalty (LCP)** (arXiv 2410.11825): λ·E‖∇ₛ log π‖² over the full history, λ = 0.002. It gives the best jitter/return trade-off in its Table I, better than low-pass filters or smoothness rewards alone. The L2C2-v2 follow-up on Go2 stays upright under abrupt command changes. The change is a few lines in the PPO loss and leaves the contract alone.
- **Zero command:** Spot/robot_lab pose penalty ×5 at zero command; wheel-velocity penalty at zero command; 10–15% exactly-zero commands, with pushes applied to them.
- **Command onset:** keep the ramp, but put about 20% of envs on unramped step commands so a joystick step doesn't jolt the robot. Penalise base acceleration.
- **Derating:** soft torque limit Σ clip(|τ| − 0.75 τ_lim, 0), or a CaT torque constraint. This is not an actuator change.
- **COT:** positive mechanical power plus an I²R (τ²) term, which tracks battery draw better than |τq̇| alone (arXiv 2509.06342), eased in over training.
- **Pushes while moving:** impulses at all speeds, plus a continuous random force of ±30–50 N (HIMLoco).
- **Symmetry augmentation** (Mittal et al., arXiv 2403.04359) beats a mirror loss and makes the policy more predictable. The LSTM needs whole mirrored sequences.
- **Size cap:** an MLP over short history (HIMLoco uses 6 frames) is the standard. Distil later if needed.

## 3. Proposed plan (for discussion)

**Stage 0: deployability audit (about half a day).** Turn every PDF item into a MuJoCo metric: height mean and deviation, height-rate RMS, hip |q|, wheel x vs hip and COM, roll during vy, pitch during acceleration and braking, minimum self-clearance, joint acceleration and jerk, action rate, leg contact force, leg power at each speed, zero-command drift (position and yaw over 10 s, with and without a push), yaw drift on pure vx, vx/vy/yaw tracking error at μ = 0.4 / 1.0 / 1.6, command-onset jolt (peak base acceleration in the first 0.5 s), and pushes while rolling at 1/2/3 m/s with 10 kg. Each metric gets a pass threshold and the results combine into one score. This becomes the checkpoint selector. Run it on 34,900 and 35,400 first.

**Stage 1: clean "Deploy" task (about 1 day to build, plus overnight training).**
- Start from Phase1 rather than the skate stack, so about 20 terms instead of 66.
- Base rewards:
  - robot_lab Go2-W style, legs held near the default pose at all speeds;
  - height deadband;
  - orientation and roll during vy;
  - first- and second-order smoothness and joint acceleration;
  - stand-still package;
  - contact force above a threshold;
  - soft torque limit at 0.75;
  - power plus τ².
- Keep from our work: the self-collision barrier and termination, the knee-trunk barrier, the CG band and h/2 bound, CG over contacts, payload, pushes and the NaN guard.
- Commands: vx up to the wheel ceiling (about 3.4 m/s) first, vy about 0.7 m/s with stepping allowed only when vy or yaw dominates, yaw about 1.5 rad/s.
- Friction DR 0.3–1.6, oversampling high μ on yaw commands.
- Pushes at all speeds; 20% unramped step commands.
- Optionally add the LCP gradient penalty.

**Stage 2: hard constraints.** If the audit still shows violations (self-contact, hip, height, torque), move those items to CaT, after converting the remaining penalties to positive form, or to N-P3O indicator costs.

**Stage 3: speed beyond the wheel ceiling, only after the gate passes.** Leg strokes only above about 3.4 m/s, and only where they actually reach the commanded speed (the PDF flags "5 m/s without reaching it"). The PDF tolerates slightly erratic motion at very high speed.

Open questions:
- Deadline.
- Whether a top speed of about 3.4 m/s with low COT is an acceptable first target.
- Scratch training vs a warm start. A warm start carries the bounding habit; robot_lab-style policies train from scratch in a few thousand iterations.
- Organisers' pending observation doc and policy-size cap: history length may change, and so may the actor architecture (MLP vs LSTM).
