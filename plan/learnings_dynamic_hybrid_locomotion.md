# Learnings: "Dynamic Hybrid Locomotion and Jumping for Wheeled-Legged Quadrupeds"

**Paper:** Hosseini, Rodriguez and Behnke (University of Bonn), IROS 2023, DOI 10.1109/IROS55552.2023.10341824 (IEEE document 10341824). The file is at `resources/newest/Dynamic_Hybrid_Locomotion_and_Jumping_for_Wheeled-Legged_Quadrupeds.pdf`.

## What the paper does

**It is not an RL paper.** It's a model-based controller:
- **MPC:** linear time-varying (LTV), at 100 Hz, on a rigid-body model whose mass, inertia and COM change with leg position.
- **Whole-body controller:** 500 Hz.
- **Wheel controller:** turns the planned forces into wheel torques.
- **Robots:** a wheeled Mini Cheetah (up to 20 km/h) and an AlienGo, both on hardware and in MuJoCo.

It has three parts:
1. **Time-varying dynamics:** the effective mass, inertia and COM of the robot change during each leg's swing, because the wheels on the feet are heavy.
2. **Dynamic jumping, including jumping while driving:** clearing obstacles without slowing down.
3. **A "driving assistant":** it keeps the legs still while rolling, and steps only when a leg is blocked, the robot is pushed, or a turn is commanded. It uses a per-leg "utility" score (from Bjelonic et al., IROS 2021) to decide.

**What we can't use directly:** the PS asks for "a Reinforcement Learning policy… a single policy… at 50 Hz", so an MPC + WBC controller can't be our submission. What we can use are the **physical findings** and the **design rules**, turned into rewards, training conditions and evaluation checks.

---

## Learnings, mapped to the PS

### L1. Battery sag makes the hardware weaker than the sim exactly when many joints push hard at once
**Paper:** in simulation, the wheeled Mini Cheetah cleared 35 cm while driving and jumping. **On the hardware it cleared 8 cm**, because "electronic limitations… impeded simultaneous full-torque application on multiple joints, leading to voltage drops and movement failure".

**PS link:** "The robot operates on a 7S battery, which will experience voltage sag under load, naturally reducing top speed and torque" (doubt session). The real run is 60% of the score.

**For us:**
- **Model sag as a shared limit, not per motor.** Our current motor-strength randomisation (0.85–1.0) scales each motor independently. Battery sag hits **all motors together, and more when the total power drawn is high**. Add a training condition where available torque on every joint drops with the robot's **total** instantaneous power, for example strength = 1 − k·(P_total / P_peak), k randomised.
- **Penalise many joints at peak torque at once.** The stroke gait at 5+ m/s drives wheels and legs hard together, which is the paper's failure case. A penalty on the sum of joint torque ratios above about 0.8 of each joint's limit discourages that.
- **Evaluation check:** rerun top speed with all actuators at 0.75–0.85 strength **together**. The speed drop and any fall show how much margin we have on hardware.

### L2. Lifting a heavy wheel moves the whole robot's COM and inertia
**Paper:** "Leg mass does not impact the robot's effective mass during contact, but alters effective mass, inertia, and CoM during the swing phase, especially in hybrid robots with heavy wheels." Accounting for this improved height and pitch tracking in **bounding and pacing** the most. Pronking changed the least.

**PS link:** no fall (70° pitch/roll), 10 kg payload on top (COM up to +14 cm), and the trot-skate gait we already have.

**For us:**
- **Prefer diagonal gaits.** In a trot the two airborne wheels sit on opposite corners, so their effect on pitch and roll partly cancels. In a bound or pace both lifted wheels are on one side or one end. This supports keeping the trot-skate gait over a bound, especially with a high payload.
- **Fold the swing-mass effect into the payload condition.** The worst case for pitch is a high payload COM (+14 cm) **and** a pair of wheels in the air. Test top speed with 10 kg at COM +14 cm z and ±7 cm x, which is the battery's payload corner.
- **No extra observation is needed.** The policy already sees joint positions, so the leg configuration (and the COM shift it causes) is in its input.

### L3. Don't swing the legs when rolling is enough
**Paper:** the driving assistant keeps the legs still during pure driving, because lifting the heavy wheels costs energy and gives "a natural motion". It steps only for an obstacle, a push, or a turn command.

**PS link:** "A low cost of transport (COT)". The doubt session says CoT is "summing the instantaneous power draw (torque multiplied by velocity) at every step and dividing it by the 100-meter distance". Also "highly erratic motions like… jumping in place" count as stability failures.

**For us:**
- **Keep the speed gate on the air-time penalties.** Below the wheels' rolling limit (about 3.0–3.4 m/s command), penalise wheel air time and leg swing; above it, let them go. This is what bg2 does. The paper confirms it from the energy side.
- **Zero command must mean zero swing:** no stepping at a standstill (PS: no "drifting at zero velocity or jumping in place").
- **Measure CoT in both regimes**, rolling at 2–3 m/s and striding at 5+ m/s, so the report can show that legs are used only where they add speed.

### L4. A wheel blocked by an obstacle shows up in proprioception, and the fix is a higher, earlier swing
**Paper:** leg utility u(e) = exp(−e_x²/2σ_x² − e_y²/2σ_y²), where e is the foot's position error along (x) and across (y) the rolling direction. **Errors across the rolling direction count more** (σ_y < σ_x), because the wheel can't roll sideways. When a wheel hits an obstacle, its utility drops near zero and a **recovery swing** runs: the lift (z) happens **before** the forward swing (x, y), with a higher apex. Other legs stay on the ground.

**PS link:**
- "upto ~10 cm obstacles";
- the 30-second hardware test checks "obstacle clearance (e.g., 10cm obstacles)" (doubt session).

The paper's introduction notes that wheeled robots "fail to overcome obstacles larger than their wheel radius". **DHAV's wheel radius is 0.086 m, so a 10 cm obstacle is taller than the wheel.** Rolling can't always get over it; the leg has to lift.

**For us:**
- **Train with discrete obstacles of 6–12 cm**, steps and blocks, not just smooth bumps, at low to medium speed. This is a different case from the "no stairs" rule: stairs are long climbs; this is a single block in the way.
- **A blind policy can detect a blocked wheel:** the wheel stops while its command and the body keep going, and the leg is pushed back from its default position. Both are in the observation (joint velocity, joint position, last action).
- **Teacher (privileged):** add a per-wheel "blocked" flag (wheel in contact with a vertical face, or forward wheel-ground speed near zero while commanded forward) to the privileged block (`ultimate-teacher-student.md` §5.2). The student learns to infer it.
- **Reward shaping (optional):** the Skate task already has `leg_utility_swing` (Bjelonic). Set σ_y smaller than σ_x, as this paper does.
- **Evaluation check:** a single 10 cm block across the path at 0.5, 1.0 and 2.0 m/s. Pass = crosses it, or stops in front of it, without falling or self-colliding. Hitting it and flipping is the failure.

### L5. Turning with fixed wheels needs leg steps or side slip
**Paper:** "the non-steerable wheels make the robot turn only by stepping", so a turn command forces leg steps even while driving.

**PS link:** "the robot must be able to yaw comfortably even at its high speed forward velocity" and yaw tracking in general.

**For us:**
- DHAV's wheels are also fixed. It can turn by running the left and right wheels at different speeds, but the wheels then slip sideways, which is limited by friction. **On marble (low friction), turning by wheel speed alone gets weak.**
- **Test yaw at speed on low friction too:** wz ±1 at vx ≥ 4, at friction 0.2–0.4. If yaw tracking drops sharply, the policy needs to learn stepping turns. Raise the yaw-at-speed lane's share on low friction.

### L6. Push recovery = step farther the more the speed is off
**Paper:** the foothold rule is p = k_s·(t_c/2)·(v̂ + v_sh) + k₁·(v̂ − v_cmd) + k₂·v_sh, a Raibert-style heuristic. A push changes the velocity, the error (v̂ − v_cmd) grows, and the foot lands farther out to catch it. Without a push or a turn, the formula gives no swing.

**PS link:** "The lateral push will be of 250N for 0.1 seconds"; "only push recovery (small disturbances)".

**For us:**
- **Push recovery depends on knowing the base velocity.** That's another reason to put base linear velocity first in the teacher's privileged input; the student must learn to estimate it.
- **Expect lateral steps under a 250 N push.** Don't penalise a recovery step in the moments right after a push. A slight relaxation of the air-time penalty for about 0.5 s after the push starts lets it learn the catch step.
- **Self-collision risk:** a sideways catch step is where legs can hit each other (the teammate's policy self-collided under a 0.3 s 250 N push). Keep self-collision on in training.

### L7. Longer stance = more control
**Paper:** with d_gait < 1, the stance phase is longer and the gait slower, "improving control by reducing underactuated periods".

**For us:** at top speed, a duty factor of about 0.5 or more (each wheel on the ground at least half the cycle) keeps more wheels pushing and supporting at once. Our gait-diagnostics target (duty 0.45–0.6) already matches. If falls appear at the top of the ladder, check the duty factor first.

### L8. Wheel velocity ≠ body velocity
**Paper:** their state estimator separates the gait velocity from the driving velocity: v_g = ṗ − ṗ_w, where ṗ_w is the wheel's rolling contribution.

**For us:** the gap between wheel rim speed and body speed (slip) tells the policy whether legs are adding speed (body faster than the rims) or wheels are spinning (rims faster than the body). It's in the teacher's privileged block as "wheel slip speed" and in G2's slip penalty. Keep it.

---

## What does not carry over

| Paper element | Why not |
|---|---|
| MPC + whole-body controller as the policy | The PS requires one RL policy at 50 Hz |
| Discrete gait parameter sets (P_stepping, P_recovery) | A single policy is required; "mode-switching mid-run is strictly prohibited". The paper itself blends them continuously, and an RL policy learns the blend |
| Jumping over large obstacles (40–53 cm) | Outside the PS (~10 cm obstacles). A jump also risks the 70° safety cut-off |
| Using the MPC as a teacher | Possible in principle, but a large engineering effort, and the RL teacher in `ultimate-teacher-student.md` already has privileged information |

---

## Action list

| # | Change | Where | PS item |
|---|---|---|---|
| A1 | Battery sag shared across all joints, scaled by total power | Domain randomisation | Sim-to-real, real run 60% |
| A2 | Penalty for many joints near peak torque at once | Rewards | Sim-to-real (L1) |
| A3 | Eval: top speed with every actuator at 0.75–0.85 strength together | Battery | Sim-to-real |
| A4 | Eval: 10 kg at COM +14 cm z and ±7 cm x, at top speed | Battery | Payload, no fall |
| A5 | Discrete 6–12 cm blocks in training; "blocked wheel" flag in the teacher's privileged input | Terrain, teacher observation | ~10 cm obstacles |
| A6 | Eval: one 10 cm block at 0.5 / 1 / 2 m/s | Battery | Obstacle clearance test |
| A7 | Eval: yaw ±1 at vx ≥ 4 on friction 0.2–0.4 | Battery | Yaw at speed, marble |
| A8 | Relax the air-time penalty for ~0.5 s after a push | Rewards | Push recovery |
| A9 | σ_y < σ_x in `leg_utility_swing` | Skate rewards | Obstacle recovery |
| A10 | CoT reported for rolling (2–3 m/s) and striding (5+ m/s) | Eval / report | CoT |

A1, A5 and A6 matter most: A1 because the real run is 60% of the score, A5 and A6 because the 30-second hardware test checks 10 cm obstacle clearance, and that's taller than the wheel.
