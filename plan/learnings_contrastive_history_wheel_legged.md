# Learnings: "Robust Locomotion Control of Quadrupedal Wheel-Legged Robots via Contrastive History-Aware Reinforcement Learning in Complex Environments"

**Paper:** Dai, Liu and Tang (Zhejiang University / Zhejiang Sci-Tech University), *Machines* 2026, 14, 568, doi 10.3390/machines14050568. The file is at `resources/rest/machines-14-00568-v2.pdf`.

## Summary row

| Gait | Curriculum | Yaw control | RL framework details | Domain Randomization | Drift control | Remarks |
|---|---|---|---|---|---|---|
| No fixed gait: rolling plus stepping, learned from rewards | Terrain difficulty goes up at 80% of the tracking reward and down on failure | Yaw-rate tracking reward; yaw up to ±3.14 rad/s | PPO; critic sees extra info; 5-step history; contrastive learning to estimate velocity and terrain | Mass, COM, payload, friction, bounce, motor strength, PD gains, delay, pushes, start pose, sensor noise | Hip-angle penalty to stop the body twisting; side-drift error 0.24 → 0.13 m/s | Wheeled quadruped; only up to 1 m/s; works on real stairs and gravel |

## What the paper does

- **Robot:** their own wheeled quadruped: 12 leg joints and 4 hub-motor wheels. Tested in Isaac Gym (training), MuJoCo (checking) and on hardware (stairs up to 20 cm, a 45 cm platform, grass, gravel).
- **Policy interface, almost the same as ours:**
  - **Input:** 57-d per step: velocity command, joint angles and velocities, base angular velocity, gravity direction, last action. That's DHAV's frame minus the 3-d pose command.
  - **Output:** 16-d: 12 leg position offsets and 4 wheel velocity offsets.
  - **Rates:** 50 Hz policy, 500 Hz PD loop (Kp 100, Kd 5).
- **Networks:**
  - **Actor and critic:** MLP [512, 256, 128], ELU, PPO. This is the same as our stock actor.
  - **Critic's extra inputs:** the push force (3), true base velocity (3) and a 187-point terrain height grid.
  - **Estimator:** MLP [128, 64, 32] over the last **5 steps** of observations. It outputs three parts, which feed the actor:
    1. **Velocity:** trained with MSE against the simulator's true linear and angular velocity;
    2. **External force:** a feature kept smooth over time (a cosine "temporal consistency" loss);
    3. **Terrain:** a feature trained with prototype-based contrastive learning, so features from consecutive moments agree.
- **No teacher.** The paper argues that two-stage teacher-student "suffers from representation collapse and information loss". It trains everything in one stage instead.
- **Speed:** commands only within ±1 m/s (±3.14 rad/s yaw). **There is no high-speed result.**

**Their main result** (MuJoCo, target 1 m/s or 1 rad/s), tracking error (RMSE):

| | With estimator | Without | With estimator, under pushes | Without, under pushes |
|---|---|---|---|---|
| Forward (m/s) | 0.111 | 0.139 | 0.111 | 0.143 |
| Sideways (m/s) | 0.134 | 0.244 | 0.132 | 0.242 |
| Yaw (rad/s) | 0.126 | 0.174 | 0.130 | 0.189 |

The estimator adds about 70 K parameters in training and **costs nothing extra at inference** (258 KFLOPs either way).

**What the evidence doesn't cover:** they compare only with and without their estimator. There is no comparison with a teacher-student method, HIM or DreamWaQ, so the claim that it beats teacher-student isn't tested here.

---

## Learnings, mapped to the PS

### L1. A velocity-estimate head is cheap and helps tracking, especially sideways
**Paper:** the velocity and push-force estimates from 5 steps of history cut the sideways tracking error by about 45% (0.24 → 0.13 m/s), with or without pushes, at no inference cost.

**PS link:**
- "Velocity tracking for other low speed motions (lateral and yaw motion)";
- stability failures include "drifting at zero velocity";
- "Onboard compute will be equivalent to a Raspberry Pi".

**For us:**
- **Add an explicit base-velocity head to the student encoder,** trained with MSE against the simulator's true base velocity. It fits the CTS plan (`ultimate-teacher-student.md` §5.3) as an extra loss on E_s, and supports the plan's ablation A8 (base velocity in the privileged block).
- **It also works without a teacher.** If the teacher-student run stalls, this one-stage estimator on our current MLP is the cheapest fallback (plan §15).
- **History:** they use 5 steps; our 6 frames already cover that.

### L2. Estimate the push, not just the terrain
**Paper:** a separate "external force" feature, kept smooth over time, shortened balance recovery after pushes and improved joint and wheel tracking under force.

**PS link:** "The lateral push will be of 250N for 0.1 seconds"; "only push recovery (small disturbances)".

**For us:**
- In the teacher-student plan the **current push force** is already in the teacher's privileged block (§5.2). This paper supports keeping it, and suggests the student's latent should be **smooth over time** (a cosine consistency loss between consecutive steps) rather than jumping step to step.
- **Caution:** a 0.1 s push is a short spike, not a steady force. The temporal-consistency loss is designed for slowly changing forces. Check that it doesn't blur the push onset; use a light weight.

### L3. Penalise the hip (abduction) angle to stop the body twisting while turning on wheels
**Paper:** when a wheeled robot turns or slides sideways on its wheels, "the asymmetric lateral friction torques generated between the tires and the ground are highly likely to cause the base to twist". They add a penalty (q_hip − q_default)² on the hip abduction joints. They list it as a key wheel-legged-specific term.

**PS link:** "Controllability, the robot must be able to yaw comfortably even at its high speed forward velocity"; drift.

**For us:**
- The Skate task already has a speed-gated hip deviation penalty. This paper supports keeping a hip penalty **during turning and at speed**, not only at low speed.
- **Watch the conflict with the stroke gait:** at 5+ m/s the legs need some hip motion for the stroke and for catch steps after a push. Keep the penalty light above the rolling limit, and check yaw tracking at vx ≥ 4.

### L4. Model actuator delay as "hold the previous action for a random number of physics steps"
**Paper:** at every control step, each environment samples a delay of **0 to decimation (4) physics steps**. During the delay it keeps applying the previous action, then switches.

**PS link:**
- The doubt session says "The simulation currently does not model delays or latency", while the real robot has them.
- "Missing inference deadlines results in invalid outputs."

**For us:**
- This is a simple, concrete delay model for the dash and the 30-second hardware test. We use decimation 2 (README), so the delay is 0–2 physics steps per control step. Our bg2 runs already used `MAX_DELAY=2`.
- **Evaluation check:** run with a fixed delay of 1 and 2 physics steps at top speed and check there's no fall.

### L5. Randomise the start pose, and the bounce on wheel contact
**Paper:** of their 10 randomised quantities, two are missing from our list: the **restitution coefficient** (how much energy contacts lose) and the **initial joint positions**.

**PS link:**
- "The robot will begin the 100m dash from a standing pose";
- "The xTerra team will do the zero state calibration of the robot";
- sim-to-real transfer.

**For us:**
- **Start pose:** small random offsets around `default_joint_pos` (a few hundredths of a radian) make the dash start robust to calibration error. Keep them small, because the README requires the zero-command stance to match the calibrated pose.
- **Restitution:** a small range helps the wheels' touchdown in the stroke gait. Low priority.

### L6. A joint-acceleration limit protects the motors and the battery
**Paper:** a penalty on joint accelerations above a hardware-based threshold, because "an ultra-high transient acceleration command will inevitably cause a sharp mutation in the internal motor current", with heat and wear.

**PS link:** the 7S battery "will experience voltage sag under load"; sim-to-real.

**For us:**
- This lines up with the Hosseini et al. finding (`learnings_dynamic_hybrid_locomotion.md`, L1): current spikes are what break hardware runs. A thresholded penalty (zero below the limit, quadratic above it) is gentler on speed than a plain acceleration penalty everywhere.
- Put it in the rewards **with** the shared battery-sag randomisation, not instead of it.

### L7. Terrain curriculum: promote at 80% of the tracking reward, demote on failure
**Paper:** 20 × 10 terrain grid. A robot moves up a level at 80% of the linear-velocity tracking reward, and down if it doesn't cross half the terrain in the time limit.

**PS link:** "flat + uneven terrain, upto ~10 cm obstacles".

**For us:** our curriculum already gates terrain on tracking (`terrain_levels_tracking`). Their 80% threshold is a reasonable starting value for the uneven-ground and 6–12 cm block levels.

### L8. Check every policy in a second simulator
**Paper:** trained in Isaac Gym, checked in MuJoCo before hardware.

**For us:** we train in mjlab (MuJoCo Warp) and check with xTerra's own MuJoCo evaluator at 0.5 ms. That's the same idea, already in our gates (plan §12).

---

## What does not carry over

| Paper element | Why not |
|---|---|
| Speeds up to 1 m/s | Our main criterion is top forward speed (5+ m/s); nothing here is tested at speed |
| Stairs, 45 cm platform | The user confirmed there are no stairs in the tests |
| 187-point terrain grid for the critic | Fine for the critic, but on flat and slightly uneven ground a small grid under the wheels is enough (plan §5.2) |
| Claim that one-stage beats teacher-student | Not tested in the paper; CTS (2405.10830) reports the opposite comparison for a concurrent teacher |

---

## Action list

| # | Change | Where | PS item |
|---|---|---|---|
| B1 | Base-velocity head on the student encoder, MSE to the simulator's true velocity | `cts_model.py` E_s (plan §5.3) | Lateral/yaw tracking, drift |
| B2 | Smoothness (temporal-consistency) loss on the student latent, light weight | Training losses (plan §8) | Push recovery |
| B3 | Hip abduction penalty kept on at speed and during turns, light above the rolling limit | Rewards | Yaw at speed, drift |
| B4 | Action delay = hold the previous action for 0–2 random physics steps | Domain randomisation | Hardware latency |
| B5 | Eval: fixed delay of 1 and 2 physics steps at top speed | Battery | Hardware latency |
| B6 | Small random start-pose offsets around `default_joint_pos` | Resets | Dash from standing, calibration |
| B7 | Thresholded joint-acceleration penalty | Rewards | Battery sag, motor safety |
| B8 | One-stage estimator on the current MLP as the fallback if the teacher stalls | Plan §15 | — |

B1 and B3 matter most. B1 targets the sideways error the paper cut nearly in half; B3 targets the twist during turns that limits yaw at speed.
