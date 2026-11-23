# DHAV-Hy High-Speed Locomotion: Implementation Guide

**Branch:** `test/sub1_robust` · **Team:** 8914 · **Written:** 8 November 2026 · **Updated for run 22 (10 November 2026)**

This guide is kept up to date as training moves on. Rebuild the PDF from the Markdown source with `scripts/build_guide_pdf.sh`.

This document explains everything we built for the xTerra DHAV-Hy high-speed challenge on this branch. It covers what the robot is, how it learns, every reward term, the curriculum, what happened in each training run and what we learned from it, how to monitor and evaluate a run, and how to debug and improve it.

It is written for someone who has never seen this codebase; it assumes you know reinforcement learning. Every technical word is explained the first time it appears, and again in the glossary at the end (section 16). If a sentence still feels unclear, the glossary is the place to look.

---

## Contents

1. How to read this document
2. The challenge in plain words
3. The robot and the physics that shape everything
4. Our training setup
5. What the robot sees and what it controls (the policy and its memory)
6. The curriculum: what the robot is asked to do, and when
7. Domain randomisation: training for a world we cannot predict
8. The reward function, term by term
9. The story of the runs: what happened and what we changed
10. Results so far
11. How to monitor a training run
12. How to evaluate a policy (xTerra's tools and ours)
13. Debugging guide: symptom, cause, fix
14. How to improve from here
15. Submission checklist and open flags
16. Glossary
17. File structure: every important file, explained
18. Saving and sharing your work: commit and push
19. The Skate10 fine-tune and the 50-frame predictor (November 14)

**Appendices:** A. Every reward term with its exact weight · B. Curriculum and training parameters

---

## 1. How to read this document

- **If you only have ten minutes:** read sections 2, 3 and 11. They tell you what the task is, why it is hard, and where we stand.
- **If you are going to train or tune:** read sections 7, 9, 12 and 14.
- **If you are going to evaluate or submit:** read sections 13 and 16.

Numbers in this document were measured on this branch. Where something is our own design choice rather than a measured fact or a published result, the text says so.

Throughout, "the policy" means the neural network that controls the robot, "the PS" means xTerra's problem statement (the PDF `xTerra Robotics.pdf` in the repository root), and "the README" means `README.md` in the repository root.

---

## 2. The challenge in plain words

xTerra Robotics builds DHAV-Hy, a four-legged robot that has a wheel at the end of each leg. The challenge is to train a controller for it, entirely in simulation, that makes it go **as fast as possible in a straight line** while staying safe and controllable. The same controller is then run on the real robot.

### What is scored

The PS lists what the policy is judged on. In order of importance:

1. **Forward speed.** This is the main criterion. The public leaderboard ranks teams by "fastest forward speed reached without falling".
2. **Low cost of transport (CoT).** CoT measures how much energy the robot spends per metre, scaled by its weight. Lower is better. It is roughly "how efficient is the gait".
3. **Tracking at low speed.** When the operator asks for a slow sideways movement or a slow turn, the robot should do it accurately.
4. **No falls.** A fall on the real run ends that attempt and scores zero for it. The policy must also recover from small pushes.
5. **No self-collisions.** The legs must not hit the body or each other.
6. **Controllability at speed.** The robot must be able to turn ("yaw") comfortably even when going fast.
7. **Payload.** It must carry at least 10 kg on top.
8. **Sim-to-real transfer.** It must work on the real robot, not just in simulation.

The final score is split into the real-robot test (60 %), a hidden simulation evaluation by xTerra (25 %), a technical report (10 %) and a short novelty presentation (5 %).

### The operating conditions we must survive

The PS says the real test will include:

- a **payload of at least 10 kg** mounted on top;
- the **centre of mass (COM)** shifting by up to ±7 cm forwards/backwards and sideways, and up to +14 cm upwards (because the payload sits on top and may not be centred);
- a **sideways push of 250 newtons for 0.1 seconds** (a sharp shove);
- **unknown ground friction** (we do not know how grippy the floor will be);
- **uneven ground and obstacles up to about 10 cm** high.

A **fall** is when the body tips past 70 degrees of pitch (nose up or down) or roll (side to side).

### The rules we set for ourselves

These are fixed and must never be broken:

1. **Never change the robot model files or any physical constraint we were given.** The robot description (the MJCF/URDF files), masses, inertias, motor limits, motor torque curves, PD gains, action scales, joint limits and wheel speed limits are measurements of the real robot, not tuning knobs. Changing them would make the simulation lie about the hardware.
2. **The policy's input and output sizes are fixed.** The policy reads exactly 360 numbers and outputs exactly 16 numbers, in a fixed order (section 5). Changing this breaks the contract with xTerra's deployment code.
3. **Submissions follow the docs exactly** (section 15).

---

## 3. The robot and the physics that shape everything

### The robot

DHAV-Hy has four legs: front-left (FL), front-right (FR), rear-left (RL) and rear-right (RR). Each leg has four motors:

| Joint | What it does |
|---|---|
| **hip** | swings the leg outwards or inwards, sideways (called "abduction") |
| **thigh** | swings the upper leg forwards or backwards |
| **calf** | bends the knee |
| **wheel** | spins the wheel at the foot |

So there are 16 motors in total: 12 leg motors and 4 wheel motors.

**An important limitation:** the wheels cannot steer. Each wheel always rolls straight along the robot's forward direction. There is no joint that turns a wheel's heading left or right. This matters later: it means the robot cannot simply drive sideways, and turning on the spot requires the left and right wheels to spin at different speeds, like a tank.

### The standing pose

When the command is zero, the robot should stand in its calibrated pose:

| Joint | Front legs | Rear legs |
|---|---|---|
| hip | 0.0 rad | 0.0 rad |
| thigh | 0.65 rad | 0.87 rad |
| calf | −1.44 rad | −1.37528 rad |

In this pose the body sits 0.44049 m above the ground with all four wheels level. The left and right wheels are about 0.395 m apart. The README stresses that the real run starts from this pose with 10 kg on top, so a policy that "rests" in a different pose would lurch at the start.

### Why going fast is hard: the wheel speed wall

This is the single most important piece of physics in the project.

Each wheel motor is a brushless DC (BLDC) motor. Such a motor can push hard when it spins slowly, but its available torque **falls in a straight line** as it spins faster. For DHAV-Hy's wheel motor:

- at standstill it can give **14 N·m** of torque;
- at **45 rad/s** (radians per second) it can give **zero** torque. This is called the "no-load speed";
- in between, the maximum torque is `14 × (1 − ω / 45)` N·m, where ω is the wheel's spin speed.

The wheel also has its own friction and damping losses. The wheel reaches a balance where the motor's remaining torque exactly cancels these losses at **40 rad/s**. That is the fastest the motor can spin the wheel by itself.

The wheel radius is 0.086 m, so at 40 rad/s the wheel rolls the robot forward at `40 × 0.086 = 3.44 m/s`. **This is the "rolling ceiling": pure rolling cannot exceed about 3.44 m/s.**

What happens above that? The wheel *can* spin faster than 40 rad/s if something else turns it: for example if the body is moving fast and the wheel is rolling on the ground. But above 45 rad/s the motor's allowed torque range becomes entirely negative. The motor can then only **brake**. At 5 m/s of pure rolling (58 rad/s), each grounded wheel would brake the robot with about 75 N of force (motor braking plus joint losses). Rolling faster is therefore not just unhelpful, it actively slows the robot down.

### How the robot can still go faster than 3.44 m/s: skating

The wheel's hub (its centre) moves at the body's speed minus however fast the leg is sweeping that hub backwards relative to the body:

```
hub speed over the ground  =  body speed  −  backward sweep speed of the leg
```

So if a grounded leg sweeps its wheel backwards relative to the body at 1.5 m/s, the body can move at about `3.44 + 1.5 ≈ 5 m/s` while that wheel still rolls at a speed the motor can drive.

A leg can only sweep backwards so far before it runs out of reach. It must then lift, swing forward through the air, and land again. That **stroke → swing → land** cycle, usually with diagonal pairs of legs alternating (FL with RR, FR with RL), is what we call **skating**. It is similar to a roller-skater pushing with their legs while the wheels keep rolling.

This is why the whole project is built around helping the policy discover and refine a stroke-and-roll gait. It is also why the README says "rolling tops out at about 3.44 m/s, the robot does not".

### Other motor facts

- **Hip and thigh motors:** 40 N·m maximum, no-load speed 19.03 rad/s.
- **Calf (knee) motor:** 80 N·m maximum, no-load speed 9.52 rad/s (same motor with a 2:1 gearbox).
- Leg motors rarely hit their limits; the wheel is what limits speed.

---

## 4. Our training setup

### Software stack

- **MuJoCo** is the physics simulator (it computes how the robot moves under forces).
- **MuJoCo-Warp** runs thousands of MuJoCo simulations in parallel on the GPU.
- **mjlab** is the framework that organises the simulation into "environments" with observations, actions, rewards, resets, commands and curricula.
- **rsl_rl** provides the PPO implementation.

The training entry point is the shell script `scripts/train_hs_dhav1w.sh`, which calls `scripts/mjlab/train.py`, which builds the task and runs PPO through our runner class `XTerraOnPolicyRunner` (in `xterra_loco/mjlab/rl/runner.py`).

### The task we train

Our task is registered as **`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`**. It is built in three layers:

1. **Phase1** (`phase1_env_cfg.py` + `phase1_highspeed_env_cfg.py`): xTerra's starter task: the robot, its sensors, observations, actions, the base reward set, payload randomisation and terrain.
2. **TwoFold** (`highspeed_twofold_env_cfg.py`): our "two-fold curriculum" plus a set of environment fixes (section 6).
3. **Skate** (`apply_skate` in the same file): all the skating, stability and tracking rewards and the robustness-first schedule.

Almost all tuning values live in one file: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py`. It contains three groups: `TwoFoldCurriculumCfg` (the curriculum), `CommonFixesCfg` (shared environment fixes) and `SkateCfg` (the skate-task rewards). Each feature has an on/off flag so it can be tested in isolation.

### Timing

- The physics runs at 200 Hz (every 0.005 s).
- The policy acts at **50 Hz** (every 0.02 s); each action is held for 4 physics steps.
- An **episode** lasts up to **14 seconds** (700 policy steps).
- The velocity command is re-drawn every 7 seconds, so each episode has two command "segments". A 100 m dash lasts about 18 to 20 s, longer than one episode.

### Hardware notes

Training uses one NVIDIA RTX A4000 with 4,096 parallel robots. This workstation's GPU runs hot (around 95 °C) and the driver slows it down to protect itself. Training still works, but each iteration is about 6.2 seconds instead of about 4.4. We set a power limit of 110 W (`sudo nvidia-smi -pl 110`; the lowest this card allows is 100 W). It helped only a little, because the card already draws less than that while throttled. The real fix would be better airflow around the GPU.

---

## 5. What the robot sees and what it controls

### The observation (360 numbers)

Every 0.02 s the policy receives an observation. One "frame" of observation has 60 numbers:

| Part | Count | What it is |
|---|---|---|
| command | 3 | the operator's request: forward speed, sideways speed, turn rate |
| angular velocity | 3 | how fast the body is rotating, from the IMU (the robot's motion sensor) |
| gravity direction | 3 | which way is down, as seen from the body; tells the robot how it is tilted |
| joint positions | 16 | the angle of every joint (wheel angles are set to zero, because a wheel's angle carries no useful information) |
| joint velocities | 16 | how fast every joint is moving |
| last action | 16 | what the policy commanded on the previous step |
| pose command | 3 | the requested body height, pitch and roll |

The policy does not see just the current frame; it sees the **last 6 frames** (the current one and the five before it), so it has a short memory of 0.12 seconds. 6 × 60 = **360 numbers**.

The order is fixed and matters enormously: the 360 numbers are arranged **term by term, oldest first** ("term-major"). That means the 6 frames of "command" come first (oldest to newest), then the 6 frames of "angular velocity", and so on. If anyone rebuilds this vector in a different order, nothing will crash, but the policy will behave like random noise, because it will be reading every number in the wrong place.

**The policy is "blind".** It has no camera and no terrain map. Everything it knows about the ground it must infer from how its own joints and body move. This is what the PS requires ("without any perceptive sensors").

### The action (16 numbers)

The 16 outputs are interleaved leg by leg: `[FL hip, FL thigh, FL calf, FL wheel, FR hip, …, RR wheel]`.

- For the 12 leg joints, the output is a **position target**: an offset from the standing pose. A low-level **PD controller** (a simple controller that pulls the joint towards a target angle like a spring with a damper) then produces the motor torque. Scales: 0.125 rad per unit for hips, 0.25 rad per unit for thighs and calves.
- For the 4 wheels, the output is a **speed target**, scaled by 5.0 rad/s per unit. The wheel motor then tries to reach that speed within its torque-speed limits.

### The network: an LSTM over the 6 frames

We compared three ways for the policy to use its 6-frame memory:

- **MLP**: a plain network (a "multi-layer perceptron": stacked layers of weighted sums with a simple nonlinearity in between). It reads all 360 numbers at once.
- **GRU** and **LSTM**: "recurrent" networks designed to read sequences one step at a time and summarise them. Here they read the 6 frames in order, oldest to newest.

In a 300-iteration comparison from the same start (`analysis/actor_arch_comparison.png`), the final results were close: reward 13.4 / 13.9 / 14.7, tracking error 0.47 / 0.47 / 0.44 m/s and falls 16 / 17 / 15 % for MLP / GRU / LSTM. The MLP learned fastest early and was 1.5× quicker per iteration. Training time was not a concern, so we chose the **LSTM**.

**Our LSTM actor:**

- An LSTM with 128 hidden units reads the 6 frames (60 numbers each) in order.
- Its final summary (128 numbers) plus the newest frame (60 numbers) feed an MLP head of 188 → 512 → 256 → 128 → 16, with ELU activations (ELU is a smooth "bend" function between layers).
- **No memory is carried from one control step to the next.** The LSTM only runs across the 6 frames inside each observation. So the policy is still a plain function: 360 numbers in, 16 numbers out. This keeps the deployment contract unchanged and makes `final.pt` simple.
- Size: **360,336 parameters** (about 1.4 MB). That is almost exactly the size of the plain MLP.
- Compute: about 0.84 million multiply-adds per action. On this workstation's CPU that takes 0.13 ms; on a Raspberry Pi 5 we estimate 0.5–1.5 ms, far below the 20 ms control period.

The code is in `xterra_loco/mjlab/rl/window_rnn.py`. The training script chooses the network with `ACTOR_ARCH=lstm` (default), `gru` or `mlp`. The exporter (`scripts/export_final.py`) and the evaluators know how to load all three.

### The critic's privileged view

The critic sees 414 numbers: the same proprioception, plus the body's true linear velocity, a height scan of the ground around the robot, and the terrain height under each foot over recent steps. None of this reaches the actor.

---

## 6. The curriculum: what the robot is asked to do, and when

A **curriculum** is a schedule that starts easy and makes the task harder as the robot improves, like a training plan for an athlete. If we asked for 6 m/s from the first second, the robot would fall over every time and learn nothing.

Our curriculum is called **"two-fold"** because it has two main parts (plus a third for robustness): **Fold 1** decides the *range* of commands (how fast it may be asked to go); **Fold 2** decides *how each command is delivered* (ramps, lanes, leashes); **Fold 3** decides *how hard the world is* (robustness).

### Fold 1: the speed cap and its gates

The curriculum keeps a **speed cap** for each direction:

- forward cap `cap_x` (starts at 1.0 m/s, may grow to 6.0 m/s);
- sideways cap `cap_y` (starts at 0.5 m/s, may grow to 1.0 m/s);
- turning cap `cap_yaw` (starts at 0.5 rad/s, may grow to 2.0 rad/s).

Commands are only drawn up to the current caps. Roughly every 15 iterations, a **gate** (a pass/fail test) decides whether each cap should grow, stay or shrink:

- **Grow by one step** (0.2 m/s forward; 0.1 for sideways and turning) if, on commands near the top of the current range, the robot's average speed error is small enough (within 20 % of the command, or 0.15 m/s, whichever is larger) on **two decisions in a row**, *and* the fall rate is low enough, *and* slow commands and standing have not got worse.
- **Shrink by one step** if the error is very large (over 35 %) or more than 30 % of top-speed episodes end in a fall.
- **Otherwise hold.**

Only episodes on easier ground count towards these decisions (terrain rows up to 9, excluding the drop and obstacle areas), so the hardest terrain cannot hold back the speed.

**Fall limits for growing the forward cap:** at most 15 % of high-speed episodes may end in a fall; once the cap reaches 3.4 m/s, at most 8 %. Any fall on the real run scores zero, so the bar is stricter at the speeds we will actually use.

### Robustness first, then speed (Fold 3)

The PS conditions (payload, COM shift, friction, pushes) are applied gradually through a **robustness level** called **rho**, from 0 (easy) to 1 (the full PS conditions). We decided the robot should be robust *before* it goes fast:

- rho rises by 0.025 each time a decision is "healthy" (tracking is fine and at most 12 % of high-speed episodes fall). It steps back if more than 25 % fall.
- While rho is below 0.8, the **forward cap is held at 2 m/s** (the "speed lock").
- **Anti-stall:** the lock opens when rho reaches 0.8, *or* after 60 decisions held at the lock (about 900 iterations), whichever comes first. Once open it stays open. This guarantees the robot can never stay stuck at 2 m/s overnight.

What rho changes:

| Condition | At rho = 0 | At rho = 1 (the PS values) |
|---|---|---|
| COM shift | ±2.5 cm sideways/forwards, up to +10 cm up | ±7 cm, up to +14 cm up |
| Push force | 50–120 N | 150–300 N, for 0.08–0.12 s |
| Ground friction | 0.3 to 1.2 | 0.15 to 1.25 |

The payload mass (−1 to +12 kg on top of the 7.3 kg trunk) is applied from the start, not through rho.

### Fold 2: how each command is delivered

Real operators do not jump from 0 to 6 m/s instantly, and the hardware dash starts from standing. So commands are shaped:

- **Ramps:** each new command is a *target*; the command the robot actually sees moves towards it at a random acceleration of 1–4 m/s² per segment.
- **Leash (75 % of segments):** while speeding up, the command may lead the robot's real speed by at most 1 m/s. This keeps the command reachable. It comes from the "ACS" idea in the literature.
- **Delayed turning (50 % of segments):** the turn command starts 1–3 s late, so the robot first gets up to speed in a straight line.
- **Speed-dependent turn limit:** at high speed the allowed turn rate shrinks (max turn rate ≈ 3.0 / forward speed, at least 0.3 rad/s), because turning hard at speed would tip the robot over.
- **Sideways fades with speed:** sideways commands are reduced at high forward speed.

**Lanes:** different robots get different kinds of commands at the same time, so the policy practises everything:

| Lane | Share | What it practises |
|---|---|---|
| **Standing** | 15 % | zero command: stand still in the calibrated pose |
| **Low speed** | 15 % | slow commands (0.15–0.5 m/s), to keep precision |
| **At cap** | 35 % (25 % until run 6) | commands at the top of the current range, to push speed |
| **Probe** | 5 % | slightly *above* the cap (up to +20 %), to preview the next level. Not graded |
| **Dash** | 20 % of episode starts | a step command to 70–100 % of the cap from standing, like the real dash |
| **Skate practice** | 10 % | straight-line 3.6–4.5 m/s targets from the first iteration, leashed. Not graded. Lets the policy practise leg strokes before the main cap gets there |
| **Turn** (run 5) | 10 % (20 % in runs 5–6) | pure sideways or pure turning commands, at 30–100 % of their caps. Graded, so the sideways and turning caps can grow |

"Not graded" means these robots are excluded from the curriculum gates (they are marked as "probe" robots), because they are deliberately asked for something beyond the current limit; counting them would keep the gates shut.

### Terrain curriculum

The ground is split into a grid of terrain tiles of increasing difficulty (rows 0 to 19): flat, random rough ground (up to 10 cm), pyramid slopes up to 20°, inverted slopes, discrete obstacles (2–10 cm) and small drops (0.1–0.3 m). A robot is promoted to a harder row when it covers about 80 % of the distance its commands asked for without falling, and demoted when it falls or covers less than half. While the speed lock is active, robots may not go past row 5. We added this after run 1 showed that a terrain ramp and a robustness ramp at the same time overwhelmed the policy (section 9).

---

## 7. Domain randomisation: training for a world we cannot predict

**Domain randomisation (DR)** means changing the simulated world randomly during training, so the policy cannot rely on any one exact setting and becomes robust to variation. Because the real robot, payload and floor are never exactly like the simulation, this is our main tool for **sim-to-real transfer**.

What we randomise:

| What | Range | Why |
|---|---|---|
| Payload mass | 0 to +12 kg on the trunk; 40 % of robots carry nothing (run 21) | PS: at least 10 kg on top; unloaded top speed stays practised. Run 20's heavier mix (6 to 12 kg) cost speed |
| COM shift | up to ±7 cm, +14 cm (through rho) | PS operating condition |
| Ground friction (wheels) | 0.15 to 1.25 (through rho) | PS: friction is unknown. Kept at or below 1.25 because very high friction teaches a trick that does not transfer (gripping a step edge), as reported by Chamorro et al. |
| Pushes | a horizontal force for 0.08–0.12 s every 4–8 s, mostly sideways, up to 300 N (through rho) | PS: 250 N × 0.1 s push |
| Actuator delay | 1–4 physics steps (5–20 ms) on the legs | real motors respond with a delay |
| Observation noise, encoder bias | gyro ±0.05 rad/s (run 20, was ±0.2), radio stick jitter ±0.05 on the command, joint noise, encoder bias | real sensors and radios are imperfect |
| Terrain | see section 6 | uneven ground and obstacles |
| Soft ground (run 20) | wheel contact time constant 0.02 to 0.08 s | football field |
| Grass drag (run 21) | rolling coefficient 0.02 to 0.06; 60 % of episodes on hard ground | football field; published grass values are about 0.05 to 0.08 |

`RobustMarginCfg` in `twofold_curriculum_cfg.py` sets how far these go at full level. `WIDE_MARGIN` holds limits past the problem statement (COM ±10 cm and +18 cm, 12 cm obstacles) for a later run.

We do **not** randomise motor strength or PD gains: those are given physical characterisations (rule 1), and the PS says not to focus on unit-to-unit differences.

**Payload resampling:** the payload mass and COM are re-drawn for the whole fleet every 4–6 seconds, so the policy experiences a payload changing under it.

**Radio commands (runs 20 and 21):** 20 % of episodes start with an instant full-stick command. Also, 15 % of command segments jump with no ramp or leash, and 8 % of fast robots have the stick released to zero.

---

## 8. The reward function, term by term

*Weights in this section describe each term when it was introduced, and some have changed since. Appendix A has the current values.*

The reward is the sum of many **terms**. Each term measures one thing and is multiplied by a **weight**. Positive weights reward something; negative weights penalise it. mjlab multiplies every term by the time step (0.02 s), so a weight is effectively "reward per second". Appendix A lists every term with its exact current weight.

A useful mental picture: the **positive terms** say what we want (go at the commanded speed, stay alive, stroke with the legs when needed); the **negative terms** say what we do not want (falling, wobbling, jerky motors, wasted energy, legs too close together). Balancing them is most of the craft.

### 8.1 How the main tracking rewards work (kernels)

Most "do what the operator asked" terms use a **kernel**: a function that turns an error into a reward. Two kinds:

- **Exponential kernel:** `reward = exp(−(error / width)²)`. It gives 1 for zero error and falls smoothly towards 0 as the error grows. The **width** sets how forgiving it is. If the width is too small, a big error gives almost exactly 0, and then improving a little gives no extra reward either; the robot gets **no gradient** (no hint of which direction is better) and never learns. This happened to sideways and turning (section 9, run 5).
- **Linear kernel:** `reward = max(0, 1 − error / scale)`. It falls in a straight line, so every bit of improvement always helps, even when far from the target.

We use both: the exponential one to reward precision near the target, and the linear one to give a steady pull from far away.

### 8.2 Following the command (tracking)

| Term | Weight | What it rewards, and why |
|---|---|---|
| `track_lin_vel_x` | +1.0 | Forward speed close to the command. Exponential kernel whose width grows with the command (0.4 × the command, between 0.1 and 2.4 m/s), so it stays useful at 6 m/s. Without the growing width, the kernel would flatten at high speed and standing still would look as good as trying. |
| `track_lin_vel_x_lin` | +0.3 | Same, linear kernel, with scale = command + 1. Strong pull at low speed, still a pull at high speed. |
| `track_lin_vel_x_filtered` | +0.5 | Forward speed after smoothing it over about 0.2 s. A skating stroke makes speed rise and fall within each stroke; this term does not punish that natural ripple. From the roller-skating paper by Cheng et al. (2026). |
| `track_lin_vel_y` | +1.5 | Sideways speed close to the command. Exponential kernel, width 0.3–0.5. Widened and up-weighted in run 5 (it was 1.0 with width 0.1–0.25, which gave no gradient). |
| `track_lin_vel_y_lin` | +0.8 | Sideways, linear kernel. Up-weighted in run 5 (was 0.3). |
| `track_ang_vel_z` | +1.5 | Turn rate close to the command. Exponential kernel, width 0.3–0.8. Widened and up-weighted in run 5. |
| `track_ang_vel_z_lin` | +1.5 | Turning, linear kernel. Added because the exponential kernel alone stops helping when the error is large. |
| `track_avg_lin_vel_xy` | +0.5 | Speed averaged over about 1 s matches the command. Rewards holding the speed on average, not just at single instants. |
| `low_speed_precision` | +0.5 | **New in run 5.** For commands between 0.1 and 3.0 m/s: `exp(−(error / 0.15)²)`, a narrow kernel. The main kernels are wide, so a robot going 14 % too slow at 1 m/s still got about 90 % of the reward; this term gives sharp credit for hitting slow commands exactly. |
| `directional_progress` | +1.0 | Distance actually covered in the commanded direction, capped at the commanded speed so over-speeding earns nothing extra. |
| `off_direction` | −0.5 | Movement in a direction that was not asked for (drifting sideways when asked to go straight). |

### 8.3 Speed beyond rolling

| Term | Weight | What it rewards, and why |
|---|---|---|
| `speed_beyond_rolling` | +2.0 | **New in run 4; doubled from 1.0 in run 6.** For commands above 3.4 m/s: `clamp((speed − 3.2) / (command − 3.2), 0, 1)`. It gives steady, linear credit for every m/s gained above rolling speed, up to the command and no further. At 5.8 m/s commands the exponential tracking kernel is nearly flat between 4.8 and 5.0 m/s, so pushing from 4.8 to 5.0 earned almost nothing; this term fixes that. It does not care which gait produces the speed. Run 6 doubled its weight to pull harder past 5 m/s. |

### 8.4 Skating and gait

These terms help the policy discover and refine leg strokes. They come from two papers, adapted to RL (sections 10 and 15 discuss them):

- **Bjelonic et al. (2021), "Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots" (arXiv 2010.06322).** Introduces the idea of a leg's **kinematic utility**: how comfortably within reach its wheel is. A leg should lift and swing only when its utility runs low. Also introduces the **neighbouring-legs rule**: a leg may only swing if its neighbours are on the ground, which keeps the robot stable (allowing driving, three-wheel and trotting gaits).
- **Chamorro et al. (2024), "Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots" (arXiv 2402.06143).** Trains a blind robot to reach a *position* by the end of a time window, rather than to match a speed every instant. That freedom lets the robot slow down at an obstacle and catch up afterwards, which is how step-climbing reflexes emerged. Also penalises stalling.

| Term | Weight | What it rewards, and why |
|---|---|---|
| `leg_utility_swing` | +0.5 | Bjelonic's leg utility as a reward. Each leg's utility is `1 − sqrt((dx / 0.20)² + (dy / 0.10)²)`, where dx and dy are how far its wheel has drifted from its standing position (along and across the body). An airborne leg is rewarded when its utility is low (it needed to step: about 0.15 m of sweep) and penalised when its utility is high (a needless step wastes energy). A grounded leg dragged past its reach is penalised. **Run 6:** under sideways and turning commands the *negative* parts are relaxed by up to 80 %, because a sidestep starts with the leg still in reach and was being punished as "needless". |
| `neighbor_swing` | −0.5 | Penalises two neighbouring legs (front pair, rear pair, left pair or right pair) being in the air at the same time, which leaves one end or side unsupported. Diagonal pairs are allowed. Bjelonic's rule. |
| `diagonal_stroke` | +0.2 | Rewards exactly one diagonal pair (FL with RR, or FR with RL) being in the air together, ramping in for commands between 3.0 and 3.6 m/s. The good trotting pattern that the neighbour rule allows. |
| `stance_leg_push` | +0.3 | Rewards a grounded leg sweeping its wheel backwards relative to the body, but only on wheels that are already near their speed limit (34 → 40 rad/s) and for forward commands above 1 m/s. That is exactly the moment when only a leg stroke can add speed. Our own design, based on the physics in section 3. |
| `stride_air_time` | +0.5 | At each wheel landing, pays `clamp(time in the air − 0.10 s, 0, 0.30 s)`, ramping in for commands between 3.0 and 3.6 m/s. Rewards real recovery strides, not tiny hops, and does not pay for hanging in the air. The "feet air time" reward from legged_gym (Rudin et al., 2022) and Rapid Locomotion (Margolis et al., 2022). |
| `touchdown_slip` | −0.02 | Penalises a wheel that lands spinning at a different speed from the ground, which wastes energy and jolts the body. Only counts landings after at least 0.05 s in the air (real strides, not bounces) and only at commands of 2–3 m/s and above. |
| `stance_width` | −1.0 | **New in run 4.** Penalises the left and right wheels of the front pair or rear pair being closer than 0.30 m or wider than 0.55 m (standing width: 0.395 m). Added after we saw the legs close in at high speed and the robot roll over. Same idea as the "feet too near / too far" terms in the SKATER and roller-skating papers. |

### 8.5 Chamorro's position goal

The policy's input is a velocity command (fixed by the contract), so we build a position goal from it: the commanded velocity, added up over the current 7-second segment, gives "where you should be by now".

| Term | Weight | What it rewards, and why |
|---|---|---|
| `segment_position_goal` | +2.0 | In the last 2 seconds of each segment: `(1/2) / (1 + distance to goal²)`. Being where the command says by the end of the segment. |
| `position_progress` | +0.5 | Every step: how much closer to the goal you got since the last step. Rewards catching up immediately. It is a "potential-based" term, meaning it gives earlier feedback without changing which behaviour is ultimately best. |
| `position_stall` | −1.0 | Penalises being nearly stopped (under 0.1 m/s) while more than 0.5 m behind the goal and a moving command is active. Chamorro's stall penalty: discourages giving up in front of an obstacle. |

### 8.6 Posture, stability and safety

| Term | Weight | What it penalises, and why |
|---|---|---|
| `fall` | −250 (× 0.02 s = −5 per fall) | Ending the episode by falling. Large, so falling is never worth it. |
| `alive` | +0.5 | A small bonus for every step survived. From both PPO skating papers. Without it, if the other terms ever add up to a negative number per step, ending the episode early (by falling) would *stop* the losses and look attractive. |
| `base_height` | −15 | The body height differing from the commanded height (capped at 0.3 m of error). |
| `flat_orientation` | −2.5 | The body tilting (relative to the slope it stands on). |
| `lin_vel_z` | −2.0 | Bouncing up and down. |
| `ang_vel_xy` | −0.05, × 1 → 3 | Rolling or pitching quickly (wobbling). The penalty triples as the command goes from 2 to 5 m/s, because wobbling at speed is what turns into falls. |
| `joint_deviation_hip` | −0.4 | The hips moving away from their standing angle. At forward commands above 2.5–3.4 m/s this is relaxed by 50 % so the legs have some freedom at speed (it was 90 % until run 4, which let the legs close in). **Run 6:** also relaxed by up to 80 % under sideways and turning commands, because a sidestep needs the hip to swing out. |
| `joint_pos_penalty` | −0.5 | Leg joints moving away from the standing pose (3× stronger when standing still; relaxed 80 % at forward speed). **Run 6:** also relaxed by up to 70 % under sideways and turning commands. |
| `stand_still` | −0.5 | Joint motion when the command is zero: keeps the standing pose quiet. |
| `no_command_motion` | −0.005 | Body or wheels moving when the command is zero. |
| `self_collision` | −1.0 | Each leg body touching another part of the robot. The PS counts self-collisions. |

### 8.7 Wheels on the ground

| Term | Weight | What it penalises, and why |
|---|---|---|
| `wheel_air_dwell` | −1.0 | A wheel staying in the air for more than about 0.05 s. Keeps all four wheels down when rolling is enough. Relaxed when it should not apply: by up to 90 % at forward commands above 2.5–3.4 m/s (strokes need air time), by up to 80 % under sideways and turning commands (sidestepping needs it; widened in run 5), and by 85 % when stalled in front of an obstacle (to allow stepping up). |
| `wheel_contact_cycles` | −0.005 | Wheels touching down too often (bouncing on and off). Relaxed at forward speed. **Run 6:** also relaxed by up to 80 % under sideways and turning commands, since sidestepping lifts and replants wheels. |
| `soft_landing` | −0.002 | Hard impacts when a wheel lands. |
| `ground_reaction_force_moving` | −0.00002 | Excessive ground force while moving (pounding). Relaxed at speed. |

**How the run-6 sideways relaxation is measured.** For each robot, "agility" = `|sideways command| / 0.4 + |turn command| / 2.0`, capped at 1. A penalty relaxed by R % is multiplied by `1 − R/100 × agility`. Going straight or standing still gives agility 0, so those penalties keep their full strength exactly where the stable standing pose and efficient rolling matter.

### 8.8 Smoothness and energy

| Term | Weight | What it penalises, and why |
|---|---|---|
| `action_rate` | −0.06 | Leg commands changing a lot from one step to the next (jerky motion). |
| `smoothness` | −0.03 | Leg commands changing direction rapidly (jitter). |
| `wheel_action_rate`, `wheel_action_smoothness` | −0.0075, −0.00375 | The same for wheel commands. |
| `joint_torques` | −0.00002 | Large motor torques in general. |
| `cost_of_transport` | −0.4 × a speed-dependent factor | Energy spent per metre: `sum over joints of |torque × joint speed| / (mass × gravity × speed)`, with the speed floored at 0.5 m/s and the result capped at 3. This is the PS's CoT measure. **Until run 5** the factor followed the global speed cap: 1.0 up to a 3.0 m/s cap, 0.3 at 3.4, back to 1.0 at 5.0. Once the cap reached 6 m/s that put the full price on every high-speed command and taxed the leg strokes needed past 5 m/s. **From run 6** the factor follows each robot's own forward command: 1.0 up to 3.5 m/s, easing linearly to 0.3 at 4.5 m/s and above. Low and mid speeds stay fully efficiency-driven. Skate-practice robots always use the low factor. |

The smoothness weights are 0.75 × the starter values. In run 2 we halved them, which made exploration noise grow fastest (section 9), so run 3 restored them part of the way.

---

## 9. The story of the runs: what happened and what we changed

This section is the "lab notebook". It explains why the code looks the way it does. All iteration numbers are PPO iterations.

### Before run 1: choosing the network

We ran MLP, GRU and LSTM actors for 300 iterations each from the same start (section 5) and chose the LSTM. The choice was close; MLP would also have been reasonable.

### Run 1 (`skate_overnight`): from scratch, robustness first

- **Setup:** the skate task with robustness-first, the skate-practice lane, `diagonal_stroke` and best-policy saving. Started from zero.
- **What happened:** reward rose to 19.9 by iteration 200, then fell at every check to about 0 by iteration 900. Speed held at about 3.2 m/s (pure rolling).
- **Diagnosis:** two difficulty ramps were running at the same time. Robustness rho went 0 → 0.8 while the terrain level went 0.9 → 8.2 (of 20). The penalty `touchdown_slip` grew fastest (−0.10 → −0.32), punishing terrain bounces and the leg lifts skating needs. Smoothness penalties grew to be as large as the main tracking reward.
- **Changes (code `c3c603a`):** terrain held at row 5 until speed unlocks; rho rises half as fast (step 0.025); smoothness penalties halved; `touchdown_slip` counts only real strides at speed; new `stride_air_time`.
- **Stopped at:** iteration 990.

### Run 2 (`skate_v2_ws200`): warm start from run 1's iteration 200

- **Setup:** started from run 1's best point with the new code.
- **What happened:** good start (reward 26 at iteration 100, falls halved), then reward fell and **exploration noise rose quickly** (std 0.55 → 0.78 in 300 iterations; wheel noise 0.9 → 1.38, about ±7 rad/s of random wheel command).
- **Diagnosis:** the entropy bonus (which rewards keeping noise high) was beating the reward signal as the randomisation got harder. Halving the smoothness penalties made it worse, because those penalties also hold the noise down. The rising noise was what drove the growing smoothness, slip and fall penalties.
- **Research:** two PPO skating papers with published reward tables: SKATER (Gu et al., 2026, arXiv 2601.04948) and the AMP roller-skating paper (Cheng et al., 2026, arXiv 2607.10815). Both use an alive bonus; the second tracks a filtered speed.
- **Changes (code `887aa15`):** PPO entropy coefficient 0.01 → 0.005; exploration noise cap 4.0 → 2.0; `alive` +0.5; `track_lin_vel_x_filtered` +0.5; smoothness 0.5 → 0.75 of the starter value.
- **Stopped at:** iteration 369, to run the A/B test below.

### Run 3 (`skate_v3_ws200`): an A/B test that became the main run

- **Setup:** same start checkpoint, same random seed (42) and same 4,096 robots as run 2, so the code was the only difference.
- **A/B result:** at iterations 100, 200 and 300 the new code was better on 7 of 9 measures each time. At iteration 300: median speed 2.91 vs 2.20 m/s, noise 0.49 (flat) vs 0.78 (rising). So run 3 continued.
- **What happened next:**
  - rho reached 0.8 around iteration 800, which **unlocked speed**; rho reached 1.0 (full PS conditions) at iteration 1,000.
  - Once the world stopped getting harder, falls dropped sharply (top-speed falls 11 % → 4 % by iteration 1,200).
  - The cap climbed past the rolling ceiling (4.2 m/s at 1,500) and the skating rewards jumped.
  - **Skating emerged:** measured top speed 4.23 m/s at 2,000, 4.72 at 4,000 and 4.86 at 5,000, with the wheels at about 40 rad/s. The legs were adding about 1.4 m/s.
- **Problems observed in the viewer:** at high speed the gait looked more like running than skating, and the left and right legs closed in towards each other until the robot rolled over.
- **Stopped at:** iteration 5,829, when the `logs/` folder was accidentally moved to the desktop Trash (it was restored from there).

### Run 4 (`skate_v4_resume`): stance fix and dense speed reward

- **Setup:** resumed from run 3's iteration 5,800, keeping the curriculum state (cap 5.8 m/s, rho 1.0).
- **Changes:** `stance_width` −1.0 (keep wheels 0.30–0.55 m apart); hip relaxation at speed 90 % → 50 %; `speed_beyond_rolling` +1.0; the skating-specific rewards halved, so the policy could choose its own gait.
- **What happened:** a quick gain in the first 100 iterations (top speed 4.80 → 4.97 m/s, falls 4.8 % → 3.4 %), then a slow drift: reward 50 → 42, exploration noise rising again (0.578 → 0.60), energy cost per metre worse, median speed 3.13 → 2.83 m/s, top speed flat.
- **Evaluation of the best point (iteration 5,900) with xTerra's evaluator:**
  - **forward: 5.01 m/s maximum with no falls at any command;**
  - but **sideways: about 0 m/s** at every sideways command, and **turning: only 0–0.2 rad/s** at turn commands up to 2 rad/s;
  - and forward speeds about 14 % below the command at 1–3 m/s.
- **Diagnosis of the sideways/turning failure:** the sideways and turning exponential kernels were far too narrow (width at most 0.25). A robot not moving sideways at a 0.5 m/s command scored `exp(−(0.5 / 0.2)²) ≈ 0.002`: no reward and, crucially, no gradient. The policy had nothing to learn from, so the sideways and turning caps never left ±0.5.
- **Stopped at:** iteration about 6,335.

### Run 5 (`skate_v5_turns`): sideways, turning and low-speed precision (in progress)

- **Setup:** resumed from run 4's iteration 5,900 (the best measured point), keeping the 6 m/s cap and full robustness.
- **Changes:**
  - sideways and turning kernels widened (width 0.3–0.5 sideways, 0.3–0.8 turning) and up-weighted (exponential 1.0 → 1.5; linear sideways 0.3 → 0.8, linear turning 1.0 → 1.5);
  - a new **turn lane** (20 % of robots) with pure sideways or pure turning commands;
  - `wheel_air_dwell` relaxed more under sideways and turning commands (up to 80 %), because sidestepping with non-steerable wheels needs a wheel in the air;
  - new `low_speed_precision` +0.5;
  - PPO entropy coefficient 0.005 → 0.0025, to stop the noise drift;
  - the skating-specific rewards restored to their run 3 values, to protect the skating skill already learned.
- **Results (iterations 5,900–6,200):** turning at a 0.5 rad/s command improved from 0.11 to about 0.30 rad/s; exploration noise fell from 0.57 to 0.46 (the entropy fix worked); top-speed falls stayed below 3 %; measured max speed held at about 4.75 m/s. **Sideways stayed at 0 m/s.**
- **Diagnosis:** turning works by spinning the left and right wheels at different speeds, with no stepping, so the wider kernels were enough. Sideways needs stepping, and four penalties (hip deviation, leg pose, wheel touchdown and the "needless step" part of leg utility) were relaxed only by *forward* speed, so a sidestep still paid all four. Separately, the CoT penalty had returned to full strength at every high-speed command once the cap reached 6 m/s, taxing the strokes needed to pass 5 m/s.

### Run 6: unblock sidestepping, ease energy cost at top speed

- **Setup:** resumed from run 5's best checkpoint around iteration 6,400–6,500 (keeps the 6 m/s cap, full robustness and the improved turning).
- **Changes:**
  - hip deviation, leg pose, wheel touchdown and the negative part of leg utility relaxed by up to 80 / 70 / 80 / 80 % in proportion to the sideways and turning command (section 8.7);
  - CoT eased per robot by its own forward command: full price up to 3.5 m/s, ×0.3 at 4.5 m/s and above;
  - `speed_beyond_rolling` 1.0 → 2.0.
- **Judged against run 5** at every check: sideways and turning at 0.5, measured max speed, falls.
- **Results so far (iterations 6,400–6,800):**

  | Iteration | Max speed | Median | Sideways at 0.5 m/s | Turning at 0.5 rad/s | Top-speed falls |
  |---|---|---|---|---|---|
  | run 5's best, 6,400 | 4.80 | 2.91 | 0.00 | 0.24 | 3.4 % |
  | 6,500 | 4.89 | 2.96 | 0.00 | 0.23 | 2.3 % |
  | 6,700 | **4.92** | 2.93 | 0.00 | **0.37** | 3.4 % |
  | 6,800 | 4.86 | 2.88 | **0.39** | 0.34 | 3.2 % |

  **Sidestepping appeared at iteration 6,800** (0.39 m/s on a 0.5 m/s pure-sideways command; every earlier run measured 0.00), 400 iterations after the sidestep penalties were relaxed. In training the sideways error had been falling slowly before that (0.41 → 0.37). Max speed rose above run 5's best, and turning improved, so relaxing the leg penalties under turning commands also helped turning.

- **Later checks (6,900–7,400):**

  | Iteration | Max speed | Median | Sideways | Turning | Top-speed falls |
  |---|---|---|---|---|---|
  | 6,900 | 4.80 | 3.03 | **0.46** | 0.30 | **2.5 %** |
  | 7,000 | 4.60 | 2.85 | 0.45 | 0.28 | 3.4 % |
  | 7,200 | 4.71 | 2.86 | 0.36 | 0.32 | 2.9 % |
  | 7,400 | 4.81 | 2.91 | 0.35 | 0.26 | 1.9 % |

  Sideways reached 0.46 m/s (92 % of the command) by iteration 6,900, but measured max speed slid from its 4.92 peak and settled around 4.7–4.8 m/s, and sideways itself drifted back to about 0.35. With 20 % of the fleet practising sideways and turning, the policy traded top speed for the new skill. Iteration 6,900 was run 6's best balance. Stopped at iteration 7,475.

### Run 7: rebalance the command lanes

- **Setup:** resumed from run 6's iteration 6,900 (code `eda6139`), to iteration 12,000.
- **Change:** turn lane 20 % → 10 % of moving robots, at-cap (top-speed) lane 25 % → 35 %. Sideways is already learned, so the extra share goes back to top-speed practice.
- **Judged against run 6 at 6,900:** max 4.80 m/s, median 3.03, sideways 0.46, turning 0.30, top-speed falls 2.5 %.
- **Early results:** 4.85 m/s at 7,000 and 4.90 at 7,100, with sideways at 0.50 (on target) and turning 0.34. Over the same 100 iterations run 6 had slid to 4.60, so the rebalance works.

### Why run 8: low-speed accuracy, the 5 m/s wall and sideways drift

Two problems remained after run 7, and a 12-second MuJoCo test at a 6 m/s command showed what causes each.

**Problem 1: slow commands run about 13 % short** (0.87 at 1 m/s, 1.73 at 2, 2.31 at 3). The main speed reward's tolerance grows with the command (40 % of it), so being 13 % slow only costs about 10 % of that reward, and close to the target the reward is almost flat. The energy penalty is cheaper when slower, so the robot settles a little slow. The earlier fix, `low_speed_precision`, only pays within about 0.15 m/s of the command; real errors were bigger, so it paid almost nothing (0.06 per episode).

*Fix:* a new term **`low_speed_linear`** = `1 - error / 1 m/s` (never below 0), for commands up to 4 m/s, weight 1.0. A straight line has the same slope everywhere, so closing each 0.1 m/s of shortfall always earns the same 0.1 × weight, whether the robot is far off or nearly there.

**Problem 2: top speed stuck near 4.9 m/s.** The test showed which motors are at their limit:

| Joint | Peak speed vs the motor's no-load speed | Distance to its end stop |
|---|---|---|
| Calf (knee) | 102–127 % (no-load is only 9.52 rad/s) | pressing 13–75 mrad *into* the stop |
| Thigh | 39–70 % (no-load 19.03 rad/s) | about 1 rad clear |
| Wheel | 89–95 % | – |

"No-load speed" is the fastest a motor can spin with nothing to push; at that speed it has zero torque left. The calf has half the thigh's top speed (it has a 2:1 gearbox), yet the policy drove each stroke mostly with the calf, slamming it into its straight-leg stop at −0.86 rad. Nothing in training charged for that, so the policy never looked for the better option: a longer, faster sweep from the thigh, which has twice the speed to spare.

*Fix (no physical limit changed):*
- **`joint_stop_proximity`** (weight −5): for each leg joint, charges for every radian inside the last 0.1 rad before a hard stop.
- **`hip_thigh_overspeed`** and **`calf_overspeed`** (weight −2 each): charge for joint speed above 90 % of that motor's no-load speed.

Both push the stroke from the calf onto the thigh. They also fix a submission problem: the evaluator's report marked the 6 m/s run FAIL for joint-limit margin and joint speed, and a calf hitting its stop at 5 m/s is a real hardware risk.

**Problem 3: sideways drift at high speed.** Straight-line tests, sideways distance after 10 s:

| Command | Run 7 (7,100) | Run 4 (best) |
|---|---|---|
| 3 m/s | 0.15 m (straight) | 15.4 m: drives in a circle, crouched |
| 4.5 m/s | 4.1 m left | 0.0 m |
| 6 m/s | 12.7 m right (21 m in a 12 s test) | 14.2 m left |

It starts once the robot skates, and the direction changes from test to test. Each leg stroke twists the body very slightly, and the twists add up into a slow change of heading. Two things let this go unpunished:
- The turning reward scores the turning *rate*, and these twists are far too small for it to notice.
- The position goal is measured along the robot's *current* facing, so when the robot turns, its goal turns with it.

The policy also cannot see which way it is facing. Its inputs include the turning rate but not the heading.

*Fix:* **`heading_hold`** (weight −1). At the start of each command segment the robot's heading is remembered. The target heading then moves only by the turning that was commanded. The penalty is the gap between the actual and target heading, capped at 0.5 rad. It is off below 2 m/s and fully on from 3 m/s. A commanded turn costs nothing; only unasked-for heading change is charged. The policy cannot see its heading, so it cannot steer back. What it can learn is a gait whose strokes twist equally left and right.

### Run 8: limits, low-speed accuracy, heading

- **Setup:** resumed from run 7's iteration 7,100, to iteration 12,000. Run 7 was stopped at 7,241; its checks were 4.85 at 7,000, 4.90 at 7,100 and 4.86 at 7,200.
- **New terms:** `low_speed_linear` (+1.0), `joint_stop_proximity` (−5), `hip_thigh_overspeed` and `calf_overspeed` (−2 each), `heading_hold` (−1).
- **Judged against run 7 at 7,100:** max 4.90 m/s, median 2.97, sideways 0.50, turning 0.34, top-speed falls 3.8 %.
- **What to watch:**
  - Speed at 1–3 m/s commands should close in on the command.
  - Top speed should pass 5 m/s once the thigh takes over the stroke.
  - In TensorBoard, `joint_stop_proximity`, `calf_overspeed` and `heading_hold` should shrink toward 0.
- **Expect a dip first:** the new penalties make the old calf-heavy stroke cost more, so top speed may drop for a few hundred iterations before it rises.
- **Motor usage in TensorBoard (section 5 of Custom Scalars):** at every checked checkpoint, `scripts/motor_probe.py` runs one 10 s MuJoCo test at a 6 m/s command. For each motor type (hip, thigh, calf, wheel) it logs:
  - speed used, as % of that motor's no-load speed;
  - torque used (RMS), as % of its limit;
  - % of time at its torque-speed limit;
  - its share of the total mechanical power.

  It also logs the calf's time near its stop and the test's speed and sideways drift. If the thigh takes over the stroke, the thigh's power share rises and the calf's speed and time-at-limit fall.
- **Result:** stopped at iteration 7,290. Its 7,200 checkpoint was the best measured so far: 4.99 m/s, median 3.08, sideways 0.50, turning 0.30, top-speed falls 2.9 %. Low speeds were improving, but a 5 m/s command still reached only 4.41.

### Run 9: thigh stroke, precision at every speed, limit raised to 7.5 m/s

- **Setup:** resumed from run 8's iteration 7,200, to iteration 14,000. Full problem-statement randomisation stays on (rho = 1), as in every run since run 3: payload, COM offset, push, friction, terrain.
- **Speed limit 6.0 → 7.5 m/s** (`x_limit`). This is our command range, not a physical limit; the motors and joints are untouched. The curriculum opens the cap 0.2 m/s at a time, only while the top band tracks without falls. The terrain border grows 80 → 110 m so a 7.5 m/s robot cannot run off the world in a 14 s episode.
- **`thigh_stroke`** (new, weight 0.5): pays the backward hub speed that the *thigh* produces while the wheel is on the ground and spinning near its limit. It ramps in between 3.4 and 4.0 m/s commands. The hub speed is computed from the leg geometry: thigh speed × (0.25 cos(thigh) + 0.221 cos(thigh + calf)), about 0.35 m of hub travel per radian of thigh. Why the wheel gate: if the wheel were slow, the hub could move back just because the wheel brakes, which does not propel the robot. At the wheel's limit, the only way the hub moves back is the leg pushing. A 7 m/s run needs about 3.6 m/s of sweep (7 − 3.44); the calf can give about 1.5, the thigh over 4.
- **Command precision at every speed:** `low_speed_linear` now covers all commands up to 7.5 m/s, with its weight doubled (1 → 2). It pays `1 − error / width`, where width = max(1 m/s, 0.3 × command). Below 3.3 m/s every 0.1 m/s closed is worth the same; at high commands the width grows so a robot that is far off still feels a slope. It pays for overshoot as well as undershoot, so the target is the command itself.
- **Speed probe:** now includes a 7 m/s command (1–7), so median and mean are not directly comparable with earlier rows.
- **Judged against run 8 at 7,200:** max 4.99 m/s, median 3.08, sideways 0.50, turning 0.30, 5 m/s command → 4.41.
- **Result:** stopped at 7,460. Top speed stayed flat (5.03 → 5.02 → 4.99), and sideways and turning dipped (0.53 → 0.44, 0.31 → 0.24) while the speed cap jumped 6.0 → 6.8. Watching the robot showed the thigh moving in the wrong way, which the next section explains.

### Run 10: coordinated stroke (thigh and knee together)

**What was wrong.** At a 6 m/s command, the hub velocity during stance split into the part from the thigh and the part from the knee:

| Leg | Thigh sweeps hub back | Knee moves hub | Time the knee works *against* the thigh |
|---|---|---|---|
| Front left / right | 2.3 / 2.8 m/s | **0.4–0.7 m/s forward** | 57–74 % of stance |
| Rear left / right | 1.2–1.5 m/s | 0.4–0.6 m/s back (helps) | 27–36 % |

The hub also moved up and down at 0.47 m/s RMS during stance. The front legs swing the thigh back while the knee drags the hub forward again, so much of the thigh's effort is wasted, and the body bobs. Run 9's `thigh_stroke` paid the thigh's share *by itself*, so it rewarded exactly this. The same pattern was already in run 8, so run 9 did not cause it, but it paid for it.

**Fix: `coordinated_stroke`** (weight 0.6, replaces `thigh_stroke`). For each grounded wheel spinning near its limit, it pays the hub's *real* backward speed relative to the body, from all leg joints together, up to 3.5 m/s. That pay is multiplied by exp(−(vertical hub speed / 0.3)²). So:
- A thigh swing that the knee cancels earns nothing, because the hub does not actually move.
- A sweep that lifts or drops the hub (bobbing, or the wheel leaving the ground) is discounted: at 0.3 m/s vertical it keeps 37 % of the pay.
- The best stroke is the hub sliding straight back along the ground, which needs the thigh and knee to move together.

The joint-stop and calf-overspeed penalties stay, so the knee still cannot carry the stroke on its own.

- **Setup:** resumed from run 9's iteration 7,200, to 14,000. Run 9's other changes stay: speed limit 7.5 m/s and linear tracking at every speed.
- **Judged against run 9 at 7,200:** max 5.03 m/s, sideways 0.53, turning 0.31.
- **Result to 7,346:** top speed rose to 5.12 m/s (5.17 in the 6 m/s motor test), but the front knees still pushed against the thigh in 54–72 % of stance. Sideways fell 0.62 → 0.45 as the speed cap raced 6.0 → 6.6 in 100 iterations.

### Run 10b: a stricter speed gate

**What was wrong.** The curriculum raises the speed cap when the robot tracks the top commands to within a tolerance. That tolerance was 20 % of the command. At a 6 m/s command, 20 % is 1.2 m/s, so a robot stuck at 5.1 m/s still "passed". The cap kept rising (6.0 → 6.8 in run 9, 6.0 → 6.6 in run 10). Each time, more of the fleet trained on speeds it could not reach, and sideways and turning practice was squeezed out: sideways dropped from about 0.5–0.6 to about 0.4.

**Fix:**
- **Tolerance 20 % → 12 %** (`x_up_rel`). The cap now rises only when the robot is within 12 % of the top commands, about 0.7 m/s at 6 m/s.
- **The saved cap was reset 6.6 → 5.8** in a copy of run 10's iteration-7,300 checkpoint, with its gate statistics cleared. Training resumes from that copy, so the old 6.6 m/s cap does not carry over.

The cap still lowers itself only if the robot is more than 35 % off (unchanged).

- **Setup:** resumed from run 10's iteration 7,300 (5.12 m/s), to 14,000. Everything else as run 10.
- **Judged against run 10 at 7,300:** max 5.12 m/s, sideways 0.45, turning 0.26.
- **Expect:** the cap stays near 5.8–6.0 until real speed rises, and sideways recovers toward 0.5.

### Run 11: accuracy first

**Why.** While the runs chased top speed, accuracy at ordinary commands slipped. Run 10b at 7,300:

| Command (m/s) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Reached | 0.85 | 1.74 | 2.20 | 3.59 | 4.24 |

Turning reached 0.27 rad/s of a 0.5 command. The robot hitting what it is told matters more than another 0.1 m/s at the top, so the reward balance moves toward accuracy.

**Changes** (no new terms, only weights):
- `low_speed_linear` (linear speed tracking at every speed) **2 → 4**. It is now the largest single tracking term.
- `track_std_k` **0.4 → 0.25**. The main speed reward's tolerance shrinks from 40 % to 25 % of the command, so being 13 % slow now costs about 24 % of that reward instead of 10 %.
- Turning, linear kernel **1.5 → 3.0**. Sideways, linear kernel **0.8 → 1.2**.

Top speed should not suffer: going faster at a high command also gets closer to the command, so the same terms still pull speed up.

- **Setup:** resumed from run 10b's iteration 7,300 (speed cap 5.8, gate 12 %), to 14,000.
- **Judged against run 10b at 7,300** (the table above, plus max 5.12 m/s, sideways 0.48, turning 0.27).
- **Result:** accuracy-first worked and did not cost speed. At 7,600: 5.23 m/s max, commands 1–5 m/s reached 0.89, 1.85, 2.73, 3.78, 4.60, and calf time near its stop fell to 3 %. Sideways 0.41, turning 0.27.

### Run 12: pay for thrust, and hold the line

**Why the stroke reward was not working.** A wheel on the ground can only pass on the torque its motor makes. The motor's torque falls with speed, and losses eat the rest:

| Wheel speed | Net torque | Forward force per wheel |
|---|---|---|
| 40 rad/s | about 0 N·m | about 0 N |
| 35 rad/s | 1.7 N·m | 20 N |
| 30 rad/s | 3.5 N·m | 40 N |

Sweeping the hub backward lets the body travel faster than the wheel rolls: body speed = wheel rolling speed + hub sweep. So a bigger sweep means a *slower* wheel and *more* thrust. A sweep works like a gearbox. At a 6 m/s command the wheels on the ground ran at 35–39 rad/s. But `coordinated_stroke` only paid when the wheel was at 34–40 rad/s (17 % at 35, nothing below 34), and it cut the pay hard for hub bobbing (limit 0.3 m/s, measured 0.5). It was paying almost nothing, and it punished the very thing that produces thrust.

**Changes:**
- `coordinated_stroke`: the wheel-speed condition is gone. It now pays only when the *body* is past rolling speed (3.2–3.8 m/s), because then a backward hub sweep cannot be the wheel braking. Bob tolerance 0.3 → 0.8 m/s, weight 0.6 → 1.5, and it is averaged over the wheels on the ground, so it scores the quality of each contact.
- **Drift:** `heading_hold` −1 → −2.5. The position goal is now measured along the *reference* heading (segment start plus commanded turning). Before, the goal turned with the robot, so drift cost nothing; now sideways drift is a position error.
- **Speed gate** 12 % → 14 %, so the cap cannot stall at 5.8.
- **Models:** `best_balanced/` is a second saved best, scored on top speed, command accuracy, sideways and turning together, with top-speed falls at most 8 %. `best_measured/` still ranks by top speed only. Older intermediate checkpoints were removed; every run keeps its best.

- **Setup:** resumed from run 11's iteration 7,600, to 11,100.
- **Judged against run 11 at 7,600:** max 5.23 m/s, sideways 0.41, turning 0.27, drift 3.3 m in one test.
- **Result to 8,034:** top speed 5.24 → 5.26 → 5.32 → 5.28 m/s (best at 7,900). Commands 1–5 m/s at 8,000: 0.91, 1.79, 2.85, 3.86, 4.75. Sideways 0.44, turning 0.27. Sideways drift in the 6 m/s test: 4.0, 2.2, 4.8, then 11.7 m, down from 9–22 m before. `coordinated_stroke` rose from about 0.01 to 0.13 per episode.

### Run 13: a faster stroke

Two things were still holding the stroke back:
- **The stroke reward was still small** (0.13 per episode, against 0.59 for `speed_beyond_rolling`). Its weight goes 1.5 → 2.5.
- **The smoothness penalties charge for fast leg motion.** `action_rate` (−0.36) and `smoothness` (−0.27) were among the largest penalties, and a faster stroke needs faster leg targets. They are now eased at high forward commands: full price below 4 m/s, sliding down to 40 % of the price at 5.5 m/s and above. Wheel smoothness terms and everything below 4 m/s are unchanged, so ordinary driving stays as smooth as before.

- **Setup:** resumed from run 12's iteration 8,000 (balanced best), to 11,100.
- **Judged against run 12 at 8,000:** max 5.28 m/s (5.32 at 7,900), sideways 0.44, turning 0.27.
- **Results (measured in MuJoCo, deterministic):**

  | Iteration | 1 | 2 | 3 | 4 | 5 | 6 | 7 m/s command | Sideways ±0.5 | Turning ±0.5 |
  |---|---|---|---|---|---|---|---|---|---|
  | 8,100 | 0.92 | 1.79 | 2.81 | 3.87 | 4.74 | 5.31 | 5.35 | 0.44 | 0.26 |
  | 9,000 | 0.86 | 1.87 | 2.72 | 3.81 | 4.68 | 5.39 | 5.39 | +0.38 / −0.45 | +0.11 / −0.22 |
  | 9,300 | 0.94 | 1.82 | 2.73 | 3.84 | 4.62 | 5.42 | 5.58 | +0.40 / −0.46 | +0.20 / −0.18 |
  | **9,500** | 0.91 | 1.93 | 2.80 | 3.87 | 4.75 | 5.50 | **5.59** | +0.40 / −0.52 | +0.24 / −0.28 |
  | 9,700 | 0.91 | 1.87 | 2.74 | 3.94 | 4.69 | 5.39 | 5.46 | +0.43 / −0.48 | +0.21 / −0.22 |
  | **9,900** | 0.94 | 2.01 | 2.78 | 3.95 | 4.75 | 5.43 | 5.57 | **+0.47 / −0.49** | +0.25 / −0.30 |

  Top speed reached 5.59 m/s (iteration 9,500); 6 m/s was not reached. Iteration 9,900 is the best overall: 5.57 m/s, within about 1–7 % at 1–5 m/s commands, and sideways nearly equal in both directions. The automatic checks were interrupted between about 19:05 and 22:24, so iterations 8,300–9,800 were not checked as they were saved and no tuning happened in that window.
- **Randomised stability at a 5.5 m/s command** (12 s each, iterations 9,500 and 9,900): nominal; 12 kg payload, COM +7/−7/+14 cm, friction 0.5, 250 N push; 10 kg, COM −7/+7/+5 cm, friction 1.0, 250 N push. **No falls in all 6 tests.** Sideways drift for 9,900: 3.5 m nominal, 7.6 m and 27 m with randomisation, so drift under heavy offset payloads is still large.
- **xTerra's evaluator on iteration 9,900:** no falls in 100 test runs (flat, terrain, 3.5–7 m/s). Top speed 5.65 m/s. Forward within about 7 % from 0.5 to 4 m/s except 2.5 m/s (12 % short). Sideways close to the command at ±1 m/s and even left and right. Weak spots: stairs (2 m/s command reached 0.63) and turning (50–77 % of the command up to ±1 rad/s, erratic above).

### Run 14: more time on the ground, a straighter line

**What the 7 m/s test showed.** At a 7 m/s command, **no wheel touched the ground for 53 % of the time**, and each wheel was down only 15–24 % of the time. A wheel in the air makes no thrust. Average thrust over the whole stride was only about 25 N, so the robot stops gaining speed near 5.6–5.7 m/s. The robot needs to spend more time pushing.

**Changes:**
- `coordinated_stroke` is now averaged over all four legs instead of only the grounded ones, so a wheel that stays down longer earns more. Weight 2.5 → 5.0.
- `stride_air_time` (pays for airtime) 0.5 → 0.25.
- **`straight_line_bias`** (new, weight 1.5): on straight commands above 2.5–3.5 m/s it pays exp(−(yaw rate/0.10)² − (sideways speed/0.20)²), with both filtered over 0.5 s. The filter averages out the stroke-by-stroke wobble and leaves the steady bias, which is what turns into drift: 0.1 rad/s turns the robot 69° in 12 s. An offset payload makes that bias worse but also tilts the body, and the policy can see tilt.
- Entropy bonus 0.0025 → 0.0012, because action noise had climbed to 0.56.

- **Setup:** resumed from run 13's iteration 9,900, to 13,000.
- **Judged against run 13 at 9,900:** max 5.57 m/s (5.61 at 10,000), commands 1–5 m/s: 0.94, 2.01, 2.78, 3.95, 4.75, sideways +0.47 / −0.49, turning +0.25 / −0.30.
- **Result:** iteration 10,100 reached 5.78 m/s in xTerra's evaluator with much better turning at high rates, but fell twice on stairs (100 runs in total). It is the submission on `main` (commit `ad9784b`).

### Runs 15–22, briefly

Everything after run 14 was explored and **none of it beat the submission
checkpoint** (run 14, iteration 10,100), so the detailed accounts are gone.
What each attempted, so the lessons below have context:

- **Run 15** added ascending stairs to training; removed after 200 iterations
  (stairs halved the training speed for a feature the rules describe as
  ~10 cm obstacles). Its kerb test and mirror-loss ideas survive in the
  tooling.
- **Runs 16–18** tuned thrust and per-leg workload rewards. No measured speed
  gain; measuring the gait (landing position, motor limits) explained why.
- **Run 19** was a speed-only limit test: the current gait tops out near
  6.0 m/s (5.66 at 10 kg). An upper bound, not a submission candidate — it
  does not train payload, rough ground, turning or standing starts.
- **Runs 20–21** pushed real-run robustness (payload, grass, sudden
  commands); each cost about 0.4 m/s of cruise.
- **Run 22** tried to train heading-holding at all speeds. Superseded: the
  drift is now corrected at deploy time by the heading-hold wrapper inside
  `submission/final.pt` (see section 10 and `docs/heading_hold_explained.md`),
  which needs no retraining.

### Lessons learned

1. **One difficulty ramp at a time.** Robustness, terrain and speed ramps running together overwhelmed the policy.
2. **Watch the exploration noise.** Rising noise (std) is the earliest warning sign. It shows up before reward falls.
3. **Penalties must not dominate.** When negative terms add up to more than the positive ones, the policy becomes timid, and falling can even look attractive. An alive bonus helps.
4. **A reward with no gradient teaches nothing.** A narrow kernel that gives about 0 for "far off" makes a skill impossible to discover (sideways and turning).
5. **Measure, don't trust the training reward.** The reward's meaning changes every time we change the reward function. Measured speed in a separate simulator is the honest yardstick.
6. **Resume, don't warm-start, when the curriculum is advanced.** A warm start copies the network but resets the curriculum, costing about 1,000 iterations.
7. **Measure the gait before tuning rewards.** Runs 15 to 17 changed rewards and gained no speed; measuring landing position and motor limits showed why.
8. **Test the limit on its own.** A short speed-only run answers whether a gait has room, far faster than tuning a full training setup.
9. **Train the same launch you test.** Run 19 had instant starts switched off and lost the ability to start at full command from standing.
10. **Add difficulty gradually, even robustness.** Run 20 added payload, grass and sudden commands at once, and cruise fell by about 0.4 m/s in 300 iterations.
11. **Do not pay for behaviour that going slower can earn.** A straight-line reward paid at any speed may reward slowing down, so it is now paid only near the commanded speed.
12. **Check every speed.** Heading rewards only acted at speed, so drift at 1 to 3 m/s went unnoticed until it was tested directly.

---

## 10. Results so far

### Best policy: run 14, iteration 10,100

This is `models/bestmodel.pt` and the contents of `submission/` on `main`. The raw checkpoint is `logs/him_rsl_rl/previous_runs/2026-11-08_22-49-12_skate_v14_contact/model_10100.pt`.

| Measure | Result |
|---|---|
| xTerra's evaluator, top speed | 5.78 m/s |
| 14 s cruise at a 7 m/s command (official simulator, first 6 s discarded) | 5.92 m/s no payload, 5.66 at 5 kg, 5.36 at 10 kg, 5.23 at 12 kg with the COM 14 cm up |
| Speed check at commands 1 to 7 m/s | 0.90, 1.93, 2.84, 3.90, 4.69, 5.55, 5.68 |
| Sideways at a 0.5 m/s command | 0.45 m/s |
| Turning at a 0.5 rad/s command | 0.26 rad/s |
| Randomised high-speed tests | 0 falls of 12 |
| 10 cm kerbs | 0 falls of 10 in separate tests, 0 of 3 in the automatic test |
| Falls at top speed in training | 2.9 % |

The same policy scores differently by test because each measures a different length of run. Iteration 10,500 reached 5.83 m/s in xTerra's evaluator but falls more often (9.1 % at top speed against 2.9 %) and fell on 1 of 3 kerb runs.

Run 19, a speed-only limit test on flat ground, held about 6.0 m/s (peak 6.04) and 5.66 m/s at 10 kg, but it is not a submission candidate. No policy trained under full randomisation has held 6 m/s. For comparison on the public leaderboard (4 November 2026): xTerra's baseline 5.54 m/s; best team 5.15 m/s.

### Official evaluation: 10,100 against run 19's iteration 10,400

Run 19's 10,400 is a speed-only limit test, not a submission candidate. Both were run through xTerra's `eval_hs_dhav1w.sh` with the terrain pass, plus forward commands up to 7 m/s and with 10 kg.

| Test | 10,100 | Run 19, 10,400 |
|---|---|---|
| Top speed at a 7 m/s command | 5.78 m/s | 5.96 m/s |
| With 10 kg at a 7 m/s command | 5.25 m/s | 5.54 m/s |
| Forward at 0.5 / 1 / 3 m/s commands | 0.44 / 0.88 / 2.85 | 0.00 / 0.59 / 2.76 |
| Sideways at +0.5 / +1.0 m/s commands | 0.45 / 0.94 | 0.17 / 0.37 |
| Flat-ground falls | 0 of 41 | 1 of 41 |
| Uneven-ground falls | 0 of 17 | 0 of 17 |
| 10 cm kerbs, 12 runs | 0 falls | 1 fall (12 kg, 5 m/s) |
| Self-collisions on kerb runs | 0.8 % of the time at most | 2.5 % of the time at most |

10,100 is the better all-round policy. Iteration 10,400 is faster and better with payload, but it does not track low speeds or sideways commands.

### The deploy-side heading hold (added 2026-11-13)

The straight-line drift turned out to be architectural, not an IMU-frame bug:
the actor has no heading input, and training corrected heading from outside
(mjlab's `heading_command`) while deployment fed a constant yaw command.
`submission/final.pt` now wraps the unchanged actor in the same loop
(`scripts/export_heading_hold.py`), with the hidden state declared in
`deploy.yaml`. Paired validation against the bare actor: identical speeds and
falls everywhere (commanded turns bit-identical), straight-run lateral drift
1.39 → 0.72 m per 10 m under problem-statement randomisation (corner payload
1.75 → 0.69), 20 s straight run 1.69 → 0.15 m lateral. Full story, file map
and caveats: `docs/heading_hold_explained.md`.

**On the 2026-11-10 leaderboard entry (fell = yes, 2.59 m/s):** it most
likely scored the old rolling-baseline model, not this one — run 14 was
pushed only 39 minutes after run 13 late on Nov 8, and the rolling baseline
(3.25 m/s plateau, 24 % falls under randomisation) is the only pushed model
matching that line; the current model shows 0 falls in 120 randomised runs.
Worth confirming the evaluated commit with the organisers.

### Is the policy small enough for a Raspberry Pi 5?

Yes. 360,336 parameters (1.4 MB), about 0.84 million multiply-adds per action; estimated 0.5–1.5 ms per action on a Pi 5 against a 20 ms budget (section 5). It took 0.65 ms on one thread of the workstation CPU. It has not been measured on a Pi.

---

## 11. How to monitor a training run

### TensorBoard dashboard

TensorBoard is a web page that plots training numbers over time. Open `http://localhost:6006/#custom_scalars`. TensorBoard runs with `--bind_all`, so from another computer on the same network use `http://<workstation address>:6006`, or the workstation's Tailscale address. An SSH tunnel also works: `ssh -N -L 16006:localhost:6006 robotics@<workstation address>`, then open `http://localhost:16006`. Point TensorBoard at one run's folder to see only that run. A chart with one point draws no line, so a chart stays blank until a new run has two checks. The dashboard (built by `scripts/tb_dashboard.py`) has four sections:

The dashboard has four sections and twelve charts. Point TensorBoard at one run's folder to see only that run.

**1. Speed**

- **Cruise at a 7 m/s command, 0 and 10 kg:** from `scripts/gait_probe.py`. This is the main speed number. Want: at or above 5.8 m/s unloaded.
- **Short speed check:** the top speed from `scripts/speed_probe.py`, in a 7 s test that includes the launch.
- **Accuracy:** speed reached at 1, 3 and 5 m/s commands.

**2. Drift and stability**

- **Sideways drift at 100 m, nobody steering:** from `scripts/robust_suite.py`, unloaded and with payload.
- **Falls in the checks:** the real-run suite, randomised worlds and kerbs. Want: zero.
- **Stopping distance from top speed:** after the stick is released.
- **Top-speed falls in training:** the share of fast training episodes ending in a fall.

**3. Gait and motors**

- **Ground time per stride:** left and right should match.
- **Where wheels land ahead of the hip:** front wheels at most 15 cm, rear wheels at least 5 cm.
- **Time on the torque limit during stance:** rear thighs should share the work.

**4. Training health**

- **Mean reward:** only compare within one run.
- **Action noise:** want flat or falling.

**The 30-second check:** cruise at or above 5.8 m/s, no falls in the checks, drift falling, action noise flat.

### The progress log and the checks

Every 100 iterations in runs 20 and 21, `scripts/overnight_watch.sh` runs `scripts/overnight_check.py`. The last checkpoint of a run is saved one iteration short of the round number (for example 11,199), so run that final check by hand:

1. **Health checks:** no errors or NaN events (a NaN, "not a number", is a broken value from a physics glitch); reward, value loss and noise finite; the policy weights finite; the checkpoint exports to TorchScript and loads in the evaluator with identical actions.
2. **Speed probe** (`scripts/speed_probe.py`): measured max, median and average speed.
3. **Sideways and turning probe** (run 5): achieved sideways speed at a 0.5 m/s command and turn rate at 0.5 rad/s.
4. **Best by measured speed:** if the checkpoint's measured max speed is the best so far and training falls are at most 8 %, it is copied to `<run>/best_measured/` with its matching `deploy.yaml`.

5. **Motor probe** (`scripts/motor_probe.py`): how hard each motor type works.
6. **Randomised and kerb tests** (`scripts/robust_probe.py`): every 400 iterations.
7. **Gait probe** (`scripts/gait_probe.py`): every 100 iterations in runs 20 and 21.
8. **Real-run suite** (`scripts/robust_suite.py`): drift, stopping and launches every 100 iterations, and the full set every 400.
9. **Speed guard:** a warning if unloaded cruise is below 5.75 m/s.

Each check appends a row to `analysis/overnight_log.md`.

### Three "best" folders

- **`<run>/best/`** is chosen by the training runner: the highest speed *cap* reached with rho ≥ 0.8 and top-speed falls ≤ 8 %. Since the cap is close to its 7.5 m/s limit, this mostly picks the checkpoint with the fewest falls. It does not know the measured speed.
- **`<run>/best_measured/`** is chosen by the checks: the highest *measured* max speed with training falls ≤ 8 %. Use this one for speed.
- **`<run>/best_robust/`** (runs 20 and 21) keeps the checkpoint with the least drift, among those with cruise at or above 5.8 m/s and no falls in the real-run suite. Use this one for a robust submission.

For the final submission, compare the top candidates on the full evaluation (section 12).

### Training process facts

- Training runs fully detached (`nohup setsid`), so it survives closing the terminal or the monitoring session.
- The stdout log is `logs/him_rsl_rl/mjlab/overnight/<run_name>.stdout.log`. `tail -f` it to watch live.
- The NaN guard (`mdp/nan_guard.py`) catches rare physics glitches in a single robot, resets that robot, and lets training continue. A few NaN-guard messages over a long run are normal.

---

## 12. How to evaluate a policy (xTerra's tools and ours)

### What xTerra provides

| Script | What it does |
|---|---|
| `scripts/eval_hs_dhav1w.sh` | **The README's official pre-submission check.** Runs `eval_policy_dhav1w.py` over the whole command box on flat ground (forward −2…3 m/s, sideways ±1.5 m/s, turning ±2 rad/s, plus body pose sweeps); `TERRAIN=1` adds a terrain pass. Writes `runs.csv`, `summary.csv` and plots under `analysis/hs_dhav1w/<run>/<checkpoint>/`. |
| `scripts/eval_policy_dhav1w.py` | The evaluator behind it: command sweeps on flat, uneven, stairs or drop terrain, using the policy's own `deploy.yaml`. |
| `scripts/sim2sim_mujoco_dhav1w.py` | A single MuJoCo rollout: live viewer, video, pushes, payload, and a full analysis report with hardware checks (`--analyze`). |
| `scripts/export_final.py` | Converts a checkpoint into the TorchScript `final.pt` for submission; `--check` verifies one. |
| `scripts/mjlab/eval_speed_sweep.py`, `scripts/mjlab/play.py` | A GPU speed sweep and a visualiser inside the training simulator. |

**The official scoring is not in the repository.** The PS says the hidden simulation evaluation "is not shared"; xTerra runs it on the `final.pt` committed to the repository. The leaderboard reports maximum forward speed reached, whether the robot fell, and self-collisions. The README says: run `scripts/eval_hs_dhav1w.sh submission/final.pt` and "if that works, we can score it". So `eval_hs_dhav1w.sh` is the compatibility check and our closest stand-in.

### What we added

- `scripts/speed_probe.py`: wraps xTerra's evaluator to measure max, median and average forward speed at commands 1–6 m/s, and writes them to TensorBoard.
- `scripts/tb_dashboard.py`: the TensorBoard dashboard.
- In `scripts/sim2sim_mujoco_dhav1w.py` and `scripts/_scene_load.py` (see the flag in section 15): live keyboard control in the viewer, payload COM x/y and wheel friction options, LSTM checkpoint loading, and a fix so the viewer runs without `--analyze`.

Also ours: `scripts/gait_probe.py` measures the top-speed gait in the official simulator without changing it (section 11).

- `scripts/eval_extreme_ps_200.py`: 200-run Monte-Carlo evaluation under problem-statement (or harsher) randomisation — payload with corner COM, pushes, friction, sensor noise, delays — reporting pass/fall/self-collision rates and drift per 10 m.
- `--heading-hold` (on `sim2sim_mujoco_dhav1w.py`, `eval_extreme_ps_200.py`, `live_mujoco_dr.py`): closes the yaw-rate command around the IMU yaw exactly as training's `heading_command` did, for testing bare checkpoints. The submitted `final.pt` has this loop built in, so it needs no flag.

### Commands

Set up once per terminal:

```
cd ~/xterra_high_speed_challenge
PY=/home/robotics/miniconda3/envs/dhav/bin/python
R=$(ls -d logs/him_rsl_rl/mjlab/overnight/highspeed/*skate_v5_turns)
```

**Run xTerra's benchmark** (CPU only, about 3–5 minutes; the `--vx` list extends the forward sweep to 6 m/s):

```
CUDA_VISIBLE_DEVICES="" PY=$PY scripts/eval_hs_dhav1w.sh $R/best_measured/model_best.pt --vx -2.0 -1.0 0.0 1.0 2.0 3.0 4.0 5.0 6.0
```

Prefix `TERRAIN=1` for the terrain pass, `VIEWER=1` to watch; append `--payload-kg 12 --payload-com-z 0.14` for a payload. Results: `analysis/hs_dhav1w/best_measured/model_best/flat/runs.csv` (one row per command: `cmd_vx`, `vx_mean`, `fell`, `cot`, …) and the plots next to it.

**Measure speed only** (about 30 s):

```
$PY scripts/speed_probe.py $R/best_measured/model_best.pt 0 /tmp/probe
```

**The one command to watch the best policy so far, in a random problem-statement world** (the same command whichever run is training):

```
scripts/view_best.sh
```

It searches every `best_measured/` folder under `logs/him_rsl_rl/` (the current run and `previous_runs/`), picks the highest measured top speed (ties: higher average speed), draws a random payload (10–12 kg), COM shift (±7 cm, +0–14 cm), wheel friction (0.3–1.25) and a 250 N push in a random direction at a random time, prints them, and opens the live viewer. Options: `--no-dr` for the nominal robot, `--video out.mp4` to record 12 s at 4.5 m/s, `--list` to print the ranking only. Note that "best" here means fastest; a slower checkpoint may turn or sidestep better.

**Watch a specific policy live and drive it with the keyboard:**

```
PYGLFW_LIBRARY_VARIANT=x11 $PY scripts/sim2sim_mujoco_dhav1w.py -m xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml -p $R/best_measured/model_best.pt --deploy-cfg $R/best_measured/params/deploy.yaml --cmd-vel 0 0 0 --viewer
```

Keys (click the window first): ↑/↓ forward speed ±0.25 m/s; ←/→ turn left/right ±0.25 rad/s; `,` / `.` sideways ±0.1 m/s; Backspace stop. `--key-step 0.5 0.2 0.5` changes the step sizes.

**Add the PS disturbances** to the viewer command: `--payload-kg 12 --payload-com-z 0.14 --payload-com-xy 0.07 0.05 --wheel-friction 0.5 --push-force-n 250 --push-dir 0 1 0 --push-start-s 10 --push-dur-s 0.1`. The MuJoCo player never randomises anything by itself; it only applies what is on the command line, fixed for that run. To draw a new random world on each launch (within the training ranges), let the shell pick the values first:

```
read PK CZ CX CY FR PD PT <<< $($PY -c "import random as r; print(round(r.uniform(10,12),1), round(r.uniform(0,0.14),3), round(r.uniform(-0.07,0.07),3), round(r.uniform(-0.07,0.07),3), round(r.uniform(0.3,1.25),2), r.choice(['0,1,0','0,-1,0','1,0,0','-1,0,0']), round(r.uniform(5,15),1))"); PD=${PD//,/ }
echo "payload $PK kg | COM $CX $CY $CZ m | friction $FR | push dir [$PD] at $PT s"
PYGLFW_LIBRARY_VARIANT=x11 $PY scripts/sim2sim_mujoco_dhav1w.py -m xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml -p $R/best_measured/model_best.pt --deploy-cfg $R/best_measured/params/deploy.yaml --cmd-vel 0 0 0 --viewer --payload-kg $PK --payload-com-z $CZ --payload-com-xy $CX $CY --wheel-friction $FR --push-force-n 250 --push-dir $PD --push-start-s $PT --push-dur-s 0.1
```

**Record a video instead of a live window:** replace `--viewer` with `--duration 12 --video-out analysis/videos/name.mp4` and a fixed `--cmd-vel`, e.g. `4.5 0 0`.

---

## 13. Debugging guide: symptom, cause, fix

| Symptom | Likely cause | What to do |
|---|---|---|
| **Action noise (std) rising** and reward slowly falling | The entropy bonus is beating the reward signal; often after the curriculum stops getting easier or harder | Lower `entropy_coef` in `rl_cfg.dhav1w_skate_ppo_runner_cfg`; avoid weakening the smoothness penalties too much |
| **Reward falling at every check** while speed holds | Penalties are growing faster than rewards, often because difficulty is ramping (rho, terrain) | Check which terms grew most (compare `Episode_Reward/*` between two iterations); slow down the ramp; make sure only one ramp runs at a time |
| **Falls rising** as rho rises | The randomisation is getting harder faster than the policy adapts | Normal up to a point; rho pauses above 12 % top-speed falls and steps back above 25 %. If it persists, lower `rho_step` |
| **Speed cap stuck at 2.0** | The robustness lock: rho has not reached 0.8 | Wait for the 60-decision timeout, or check falls (rho only rises when falls are low) |
| **Speed cap stuck near 3.4** | The 8 % fall limit above 3.4 m/s, or the robot has not learned strokes | Look at falls first; then at the leg-stroke graphs |
| **A skill never improves at all** (e.g. sideways, turning) | The reward for it has no gradient: a kernel so narrow that "far off" scores 0, or the commands are rarely sampled, or a penalty forbids the needed motion | Widen the kernel or add a linear kernel; add a lane that practises it; relax the conflicting penalty |
| **Legs close together at speed, robot rolls over** | Hip posture penalty relaxed too much at speed | `stance_width` term; `relax_hip` |
| **Robot "runs" instead of rolling at low speed** | Anti-lift penalties relaxed when they should not be | Check the speed gates (`speed_gate_lo/hi`) and the agility relaxation of `wheel_air_dwell` |
| **Slow commands consistently undershot** | Wide tracking kernels plus the energy penalty make "a bit slow" almost free | `low_speed_precision`; check the CoT weight |
| **Training crashes with a NaN error** | A physics glitch produced a broken number | The NaN guard should catch it; if not, check `nan_guard.py` is wired in |
| **Speed probe gives different results for the "same" policy** | It isn't the same: a resumed run's first checkpoint is saved after one update | The probe itself is deterministic (repeats give identical numbers) |
| **The MuJoCo viewer shows no randomisation** | The player only applies what is on its command line | Add the payload, friction and push flags |
| **TensorBoard shows old runs** | It reads every run under its log folder | Move old runs out of the folder (we use `logs/him_rsl_rl/previous_runs/`) and restart TensorBoard |
| **GPU very hot, training slow** | Poor cooling; the driver throttles the clock | `nvidia-smi` shows temperature and throttling; improve airflow; a power limit only helps if the card is drawing more than it |

**Never** change the robot model, motor limits, PD gains, action scales or observation/action sizes to fix a training problem (section 2, rules 1 and 2).

---

## 14. How to improve from here

**Open problems, in order of importance:**

1. **Keeping 5.8 m/s while becoming robust.** Runs 20, 21 and 22 all lost about 0.4 m/s each; isolating which single change costs the speed (one-change A/B runs from the same checkpoint and seed) is the way forward.
2. **Drift at every speed — now handled at deploy time.** 10 kg at 100 m drifted 19 to 77 m on the bare 10,100 with nobody steering. The cause is architectural (the actor has no heading observation), so the fix is the heading-hold wrapper inside `submission/final.pt` (`scripts/export_heading_hold.py`): straight-run drift halved under randomisation, 0.15 m lateral over 20 s on flat. The bare weights (`final_weights.pt`) still drift; run 22's training-side attempt is superseded.
3. **Going well above 6 m/s.** Run 19 showed the current gait is good for about 6.0 m/s (section 9). The plan: repeat the speed-only test with exploration kept high and standing launches at full command, search for other gaits such as bounding on the CPU, and then train the winner with a fading action prior. 10 m/s does not fit these motors.
4. **Payload speed.** Each kilogram costs about 0.056 m/s, and the real test carries at least 10 kg. Cruise at 10 kg is 5.36 m/s on 10,100. Run 19 reached 5.66 m/s without payload training.
5. **Front legs.** Front wheels land about 20 cm ahead of the hip and FR does much less than FL. Run 21's landing and balance terms made landing worse, so they are off for now. Run 19's balanced checkpoint is another possible starting point.
6. **Not yet trained:** motor strength and PD variation, battery voltage sag (about 0.33 m/s lost per 5 % sag), turning above 0.5 rad/s, and the wider limits in `WIDE_MARGIN`.
7. **Knee limits (CaT, arXiv 2403.18765).** Replace the knee-stop penalties with stochastic terminations. It cannot remove the calf's motor speed limit, so expect safer joints and only a small speed gain.
8. **Policy memory.** The LSTM sees only the 6 frames (0.12 s, about 38 % of a stride) and is reset at every step. A true recurrent policy would keep the 360-in, 16-out contract but needs recurrent training and care that memory resets between rollouts.

**Main tuning knobs** (all in `twofold_curriculum_cfg.py`):

| Knob | Effect |
|---|---|
| `SkateCfg.w_speed_beyond_rolling` | How hard to push for speed above rolling |
| `SkateCfg.w_stance_push`, `w_stride_air`, `w_diagonal_stroke` | How strongly to encourage leg strokes |
| `SkateCfg.lam_par`, `u_bar` | How far a leg sweeps before it should step (stroke length) |
| `SkateCfg.stance_near_m`, `stance_far_m` | Allowed wheel spacing |
| `SkateCfg.cot_dip_scale`, `cot_phase_caps` | How cheap energy is while strokes are being learned |
| `SkateCfg.turn_lane_frac`, `y_std_*`, `yaw_std_*`, `w_track_y*`, `w_track_yaw*` | Sideways and turning learning |
| `SkateCfg.w_low_speed_precision`, `low_speed_sigma` | Low-speed precision |
| `SkateCfg.rho_step`, `rho_unlock_at`, `lock_max_decisions` | Robustness ramp speed and the speed lock |
| `TwoFoldCurriculumCfg.x_up_rel`, `max_fall_frac_fast` | How strict the forward cap's gate is |
| `rl_cfg.dhav1w_skate_ppo_runner_cfg` | PPO entropy coefficient and noise cap |
| `RobustMarginCfg`, `WIDE_MARGIN` | How far randomisation goes at full level |
| `SkateCfg.step_segment_frac`, `stop_segment_frac`, `stick_noise` | Radio command behaviour |
| `SkateCfg.grass_crr`, `grass_hard_frac`, `soft_time_const` | Grass drag and soft ground |
| `SkateCfg.w_heading_hold`, `w_straight_bias`, `straight_bias_sigma_wz` | Drift |
| `SkateCfg.w_landing_window`, `w_stance_balance` | Landing position and left-right balance at fast commands |

**Always test a change** with the unit tests (`PYTHONPATH=. python -m unittest tests.test_twofold_curriculum tests.test_skate_rewards tests.test_window_rnn`) and a short smoke run before a long training run. For a fair comparison between two versions, start both from the same checkpoint with the same seed and compare measured outcomes, not reward totals.

---

## 15. Submission checklist and open flags

### What the submission must contain

The `submission/` folder, all from the same run and checkpoint:

- `final.pt`: the policy as TorchScript (xTerra does not import our code). Ours is the actor wrapped in a declared-state heading hold — built by `scripts/export_heading_hold.py`, declared in `deploy.yaml` under `stateful_wrapper`, validated speed-for-speed against the bare actor (see `docs/heading_hold_explained.md`).
- `final_weights.pt`: the raw checkpoint.
- `deploy.yaml`: the policy contract (joint order, gains, action scales, observation layout, velocity limits).
- `agent.yaml`: the training configuration.
- `MODEL_CARD.md`: what the policy is and what it cannot do.

### Steps

1. Pick the checkpoint by measured results (section 12).
2. `python scripts/export_final.py <checkpoint>` (it copies the checkpoint's own `deploy.yaml`).
3. `python scripts/export_heading_hold.py submission/final.pt --out submission/final.pt.new && mv submission/final.pt.new submission/final.pt` — wraps the actor with the heading hold; keep the `stateful_wrapper` block in `deploy.yaml` in sync.
4. Open `submission/deploy.yaml` and check the velocity limits, joint order, action scales and PD gains match training.
5. `python scripts/export_final.py --check submission/final.pt`.
6. `scripts/eval_hs_dhav1w.sh submission/final.pt` (add `--vx … 6.0` to see top speed).
7. Write `MODEL_CARD.md`, including that the actor is an LSTM over the 6-frame window and carries the heading-hold wrapper.
8. The LSTM code (`xterra_loco/mjlab/rl/window_rnn.py`) and the wrapper source (`scripts/export_heading_hold.py`) must be committed in the same commit as the checkpoint.

### Open flags

- **Evaluation helper files:** `scripts/sim2sim_mujoco_dhav1w.py` and `scripts/_scene_load.py`, which xTerra's `eval_policy_dhav1w.py` imports, were changed on an earlier branch and later restored from `main`. On this branch they are identical to `main`. Our modified simulator copy is in `scripts/dev/`.
- **"Best" by cap versus by measured speed** (section 11).
- **Run 19 is an upper-bound test.** Do not submit a policy from it: it does not train payload, rough ground or turning.
- **Hidden safety check:** its contents are not known, and failing it blocks the hardware run. The closest available test is the official evaluation.
- **Raspberry Pi timing** has not been measured on real hardware.
- **Reproducibility:** 10,100 comes from a long chain of resumed runs with rewards changed between them, so no single command recreates it. Ask xTerra what they accept.
- **Technical report (10 %) and novelty presentation (5 %)** are still to be written. The report asks for ablations, and most runs changed several things at once.

---

## 16. Glossary

- **Action:** the 16 numbers the policy outputs each step (12 leg position targets, 4 wheel speed targets).
- **Actor:** the policy network; it chooses actions.
- **Advantage:** how much better an action turned out than the critic expected.
- **Asymmetric actor-critic:** the critic sees extra (privileged) information that the actor does not.
- **BLDC motor:** brushless DC motor; its available torque falls linearly with speed.
- **Checkpoint:** a saved copy of the network weights at some iteration (`model_N.pt`).
- **COM (centre of mass):** the balance point of the robot plus payload.
- **CoT (cost of transport):** energy used per metre, divided by weight. Lower is more efficient.
- **Critic (value function):** a network that predicts future reward; used only in training.
- **Curriculum:** a schedule that makes the task harder as the robot improves.
- **Decision (curriculum):** one gate evaluation, about every 15 iterations.
- **Deploy.yaml:** the file that tells the evaluator and the real controller how to talk to the policy.
- **Domain randomisation (DR):** randomly varying the simulated world so the policy becomes robust.
- **Entropy coefficient:** the weight of a bonus for keeping exploration noise high.
- **Episode:** one attempt, up to 14 s or until a fall.
- **Exploration noise (std):** random variation added to actions during training.
- **Gate:** a pass/fail test that decides whether a speed cap grows, holds or shrinks.
- **Gradient:** the direction in which a small change improves reward. A reward with no gradient gives the policy nothing to learn from.
- **Iteration:** one PPO cycle (collect experience, update the networks). About 6 s here.
- **Kernel (reward):** a function turning an error into a reward (exponential or linear).
- **Lane:** a group of training robots that receive a particular kind of command.
- **Leash:** a limit that keeps the command within 1 m/s of the robot's actual speed while accelerating.
- **LSTM / GRU:** neural networks designed to read sequences; ours reads the 6 history frames.
- **MLP:** a plain feed-forward neural network.
- **NaN:** "not a number", a broken value from a numerical glitch.
- **Observation:** what the policy senses each step (360 numbers here).
- **PD controller:** a simple controller that pulls a joint to a target angle like a spring with a damper.
- **Policy:** the neural network controller.
- **PPO:** Proximal Policy Optimization, the training algorithm.
- **Privileged information:** simulator-only data (true velocity, terrain heights) given to the critic.
- **Probe lane:** robots commanded slightly above the cap; not graded.
- **Resume vs warm start:** resume continues a run with its curriculum and optimizer; warm start copies only the network weights.
- **Reward:** the per-step score the policy tries to maximise.
- **rho:** our robustness level, 0 (easy) to 1 (full PS conditions).
- **Rolling ceiling:** about 3.44 m/s, the fastest pure rolling can go.
- **Self-collision:** the robot touching itself.
- **Sim-to-real:** making a policy trained in simulation work on the real robot.
- **Skating:** rolling while the legs push the wheels backwards and swing forward, adding speed beyond rolling.
- **Speed cap:** the highest command the curriculum currently uses.
- **Speed probe:** our separate MuJoCo test that measures the real speeds a checkpoint reaches.
- **TensorBoard:** a web page that plots training numbers.
- **TorchScript:** a self-contained file format for PyTorch models; `final.pt` must be TorchScript.
- **Utility (leg):** how comfortably within reach a leg's wheel is (Bjelonic).
- **Weight (reward):** the multiplier for a reward term. **Weights (network):** the adjustable numbers inside the neural network.

---

## 17. File structure: every important file, explained

This section is a map of the repository for someone who has never opened it. Use it to find the file behind a problem and debug it yourself. It has five parts:

- **18.1 How to read this map**: a few words you need first.
- **18.2 The whole tree at a glance**.
- **18.3 Files common to `main` and this branch**: everything that is the same on both, folder by folder.
- **18.4 What is new or changed on `test/sub1_robust` only**: kept separate, so you can see exactly what this branch adds.
- **18.5 Where to look when something goes wrong**: symptom to file.

### 17.1 How to read this map

A few words come up again and again:

| Word | Meaning here |
|---|---|
| **Repository (repo)** | This whole folder, `xterra_high_speed_challenge/`, with its history kept by git. |
| **Tracked file** | A file git keeps a history of. It goes to GitHub when you push. |
| **Ignored file / folder** | Listed in `.gitignore`. Git never saves it, so it stays on this PC only. Our training output (`logs/`, `analysis/`) is ignored because it is huge. |
| **Branch** | A named line of commits. `main` is the submitted version; `test/sub1_robust` is this robustness work. Switching branch swaps the tracked files on disk. Ignored files stay put. |
| **Python package** | A folder with an `__init__.py` file. `xterra_loco/` is our package; Python code imports it as `xterra_loco....`. |
| **Task** | A named training setup, for example `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`. It fixes the robot, rewards, commands, randomisation and network. |
| **Config (cfg)** | A Python file that only sets values (weights, ranges, on/off flags). No physics happens there. |
| **mdp** | "Markov decision process". The folder `mdp/` holds the pieces that define the problem the robot learns: rewards, commands, curriculum, disturbances, observations. |
| **Checkpoint** | A saved policy, `model_N.pt`, where N is the training iteration. |
| **Run folder** | One training run's output folder under `logs/`. |

**Three rules from the problem statement and `CLAUDE.md`** decide which files you may change:

1. Never edit the robot model (`dhav1w.xml`, `dhav1w_rl.urdf`, meshes) or any physical constant: masses, motor limits, PD gains, action scales, joint limits.
2. The policy must take 360 numbers in and give 16 out, in a fixed order. Never change that.
3. `submission/` must hold five files from the same run.

**The path you will use most:** almost every tuning value lives in one file, `xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py`. If you only remember one file, remember that one.

### 17.2 The whole tree at a glance

Files marked **[B]** are new or changed on `test/sub1_robust` (see 17.4). Folders marked *(ignored)* are on this PC only and never reach GitHub.

```
xterra_high_speed_challenge/
├── README.md                     organisers' starter guide: rules, contract
├── CLAUDE.md, AGENTS.md, GEMINI.md   rules for AI assistants
├── IMPLEMENTATION_GUIDE.md / .pdf  [B]  this document
├── reward_functions.md           older reward reference (runs 8-9 era)
├── xTerra Robotics.pdf           the problem statement
├── requirements.txt, pyproject.toml  Python dependencies, package setup
├── LICENSE, licenses/            licences of the code we use (mjlab, MuJoCo, rsl_rl)
├── .gitignore                    what git must not save
├── .vscode/                      editor settings
│
├── xterra_loco/                  OUR PYTHON PACKAGE
│   ├── mjlab/assets/dhav1w/      the robot: MJCF, URDF, meshes, constants (DO NOT EDIT)
│   ├── mjlab/rl/                 training runner, LSTM actor, console logger
│   ├── mjlab/tasks/velocity/
│   │   ├── config/dhav1w/        task definitions and all tuning values  [B: 2 files]
│   │   └── mdp/                  rewards, commands, curriculum  [B: 3 files]
│   ├── mjlab/terrains/           extra terrain (cliff)
│   └── deploy/mjlab_writer.py    writes deploy.yaml for every checkpoint
│
├── scripts/                      everything you run from the terminal
│   ├── train_hs_dhav1w.sh        start training
│   ├── mjlab/train.py            the training program the .sh calls
│   ├── eval_hs_dhav1w.sh         official evaluation (battery)
│   ├── eval_policy_dhav1w.py     official evaluator
│   ├── sim2sim_mujoco_dhav1w.py  official single-run simulator
│   ├── _*.py                     helpers for the simulator (contacts, motors, scenes)
│   ├── export_final.py           checkpoint -> submission/final.pt
│   ├── speed_probe.py, motor_probe.py         speed and motor checks
│   ├── gait_probe.py, robust_probe.py, robust_suite.py   [B] gait and real-run checks
│   ├── overnight_check.py, overnight_watch.sh, health_check.py   [B] automatic checks
│   ├── run_ablations.sh, ablation_report.py   [B] the eight one-change tests
│   ├── tb_dashboard.py, view_best.sh          [B changed] dashboard, viewer
│   ├── dev/                      [B] our simulator copy with payload COM and grass
│   ├── build_guide_pdf.sh        rebuild this PDF
│   └── older experiments: hpc/, stride_probe/, diagnose_*, eval_*_suite, test_*.py ...
│
├── tests/                        unit tests (CPU, no simulator)  [B: 2 new, 1 changed]
├── submission/                   the five graded files (final.pt ...)
├── models/                       bestmodel.pt + its deploy.yaml (policy chosen by hand)
│
├── logs/          (ignored)      every training run: checkpoints, TensorBoard, results
├── analysis/      (ignored)      check logs, status files, TensorBoard links
├── outputs/, videos/ (ignored)   simulator outputs and recordings
├── MUJOCO_LOG.TXT (ignored)      MuJoCo's own warnings
└── xterra_loco.egg-info/         created by "pip install -e ."; ignore it
```

### 17.3 Files common to `main` and this branch

Everything in this part is identical on `main` and `test/sub1_robust`, unless it is marked [B] in the tree above.

#### 17.3.1 Top-level files

| File | What it is | When you open it |
|---|---|---|
| `README.md` | The organisers' starter guide: the challenge, the submission contract (section 1), how to train and evaluate. | To check a rule or the exact submission format. |
| `xTerra Robotics.pdf` | The problem statement: scoring (100 m dash 60%, hidden sim 25%, report 10%, presentation 5%), payload, push, obstacles, fall rule. | Before any decision about what to train for. |
| `CLAUDE.md` | Short rules and commands for AI assistants, and a compact description of the architecture. It is also a good cheat sheet for you. | For the training, test and export commands. |
| `AGENTS.md`, `GEMINI.md` | The same rules for other AI tools: never push, keep personal identity out, keep the repo private. | Rarely. |
| `reward_functions.md` | A detailed reward reference written around runs 8-9. Some weights are out of date; Appendix A of this guide is current. | For the maths behind an older reward term. |
| `docs/heading_hold_explained.md` | The drift investigation and the heading-hold wrapper: problem, fix, file map, validation numbers, open items. | To understand why `final.pt` is wrapped and what it changes. |
| `requirements.txt`, `pyproject.toml` | Python dependencies and the package description. `pip install -e .` uses `pyproject.toml` and creates `xterra_loco.egg-info/`. | Only when setting up a new PC. |
| `.gitignore` | The list of what git must not save: `logs/`, `analysis/`, `outputs/`, `videos/`, `__pycache__/`, `MUJOCO_LOG.TXT`, generated scene files. It says `submission/` and `models/` are saved on purpose. | If a file you expected to commit does not show in `git status`. |
| `LICENSE`, `licenses/` | Licences of MuJoCo, MuJoCo-Warp, mjlab and rsl_rl. | Never, unless you add a library. |
| `.vscode/` | Editor settings. `browse.vc.db*` files there are an editor cache; never commit them. | Never. |

#### 17.3.2 The robot: `xterra_loco/mjlab/assets/dhav1w/` (do not edit)

| File | What it is |
|---|---|
| `xmls/dhav1w.xml` | The **MJCF**: MuJoCo's description of the robot. Bodies, joints, masses, inertias, joint limits, motors, contact geometry. Training and every simulator script load it. Total mass 22.914 kg, wheel radius 0.086 m. |
| `xmls/scene_flat.xml`, `scene_stairs.xml`, `scene_uneven.xml` | Scene files: they include the robot and add ground. `scene_flat.xml` is used by most of our checks. Other `scene_*` files are generated by `scripts/_scene_builder.py` and ignored by git. |
| `urdf/dhav1w_rl.urdf` | The same robot in URDF format (another robot-description standard). |
| `meshes/*.STL` | 3D shapes of each body part, used for drawing and contact. |
| `dhav1w_constants.py` | Python constants from the model: joint names and order, default stance angles, motor limits (hip/thigh 40 N·m, calf 80 N·m, wheel 14 N·m), PD gains (Kp 40, Kd 1). Training reads them from here. |
| `LICENSE` | The organisers' licence for the robot model. |

**Debug tip:** if something "physical" looks wrong (a joint limit, a motor too weak), the answer is never to change these files. Check that the code reads them correctly instead.

#### 17.3.3 The training machinery: `xterra_loco/mjlab/rl/`

| File | What it does | Read it when |
|---|---|---|
| `runner.py` | `XTerraOnPolicyRunner`, the class that runs training. It adds three things to the stock rsl_rl runner: (1) it checks the joint order and action layout at start-up and stops if they are wrong; (2) at every save it writes `params/deploy.yaml` and a pinned copy `params/deploy_model_N.yaml`; (3) it saves the curriculum state (every env attribute named `_xt_speed*`) so `--resume` continues where it stopped. It also saves `best/` (the best policy by the curriculum's measure). | A resumed run behaves as if it started over; `deploy.yaml` looks wrong; `best/` is missing. |
| `window_rnn.py` | The actor network: an LSTM (or GRU) reads the six 60-number frames, oldest first, and an MLP (512-256-128) turns the result plus the newest frame into 16 actions. No memory is kept between steps, so it behaves like a plain function of the 360 inputs. | You change the network; an export fails. |
| `logging.py` | Prints the training table in the terminal in clean sections. TensorBoard values are unchanged. | The console output looks odd. |
| `algorithms/atros_ppo.py`, `networks/prpn.py` | An older experiment (ATRos, a paper that adds a speed estimator). Not used by the current task. | Never for current work. |

#### 17.3.4 Task definitions: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/`

A task is built in layers. Each layer takes the one below and changes some things:

```
env_cfgs.py                    robot, actions, observations, events (the base)
  -> phase1_env_cfg.py         organisers' flat recipe: rewards, payload, pushes
     -> phase1_highspeed_env_cfg.py   higher speed range, terrain, stance height
        -> highspeed_twofold_env_cfg.py   our curriculum, command generator, fixes
           -> dhav1w_highspeed_twofold_skate_env_cfg()   + skate rewards   <- WE TRAIN THIS
```

| File | What it does |
|---|---|
| `__init__.py` | **Registers the tasks**: gives each task its name and says which env config and which training config build it. If a task name is "not found", look here. |
| `env_cfgs.py` | The base: scene, the 16 action terms (12 leg positions, 4 wheel speeds, interleaved per leg FL, FR, RL, RR), the 60-number observation and its 6-frame history, start-up events. |
| `phase1_env_cfg.py` | The organisers' flat recipe: 6-number command (speed x, y, turn rate, plus body height, pitch, roll), reward terms, payload randomisation, pushes. |
| `phase1_highspeed_env_cfg.py` | Phase 1 aimed at top speed: wider speed range, terrain mix, divergence guard. |
| `highspeed_twofold_env_cfg.py` **[B]** | Builds our two tasks, TwoFold and TwoFold-Skate. `apply_common_fixes` adds the shared fixes; `dhav1w_highspeed_twofold_skate_env_cfg` adds the skate rewards. All values come from `twofold_curriculum_cfg.py`. Changes on this branch: 18.4. |
| `twofold_curriculum_cfg.py` **[B]** | **The tuning file.** `TwoFoldCurriculumCfg` (curriculum), `CommonFixesCfg` (shared fixes, each with on/off), `SkateCfg` (every skate reward weight and setting). Changes on this branch: 18.4. |
| `rl_cfg.py` | PPO settings (learning rate, epochs, batch sizes), network sizes, and the wheel action noise cap (4.0). `dhav1w_skate_ppo_runner_cfg` is the one for our task. |
| `atros_e2_env_cfg.py`, `atros_rl_cfg.py`, `b0_env_cfg.py`, `e2_env_cfg.py`, `r1_env_cfg.py` | Older experiments (ATRos, B0, E2, R1), kept so their tasks still load. Not used now. |

#### 17.3.5 What the robot learns from: `xterra_loco/mjlab/tasks/velocity/mdp/`

| File | What it does | Read it when |
|---|---|---|
| `rewards.py` | The organisers' reward functions plus some of ours (speed tracking, posture, torque, power, contact terms). About 2,000 lines. | A starter reward term behaves oddly. |
| `go2_parity_rewards.py` | Reward functions ported from the Go2 robot reference set: `directional_progress`, the `*_when_stalled` terms, plain tracking terms. | |
| `common_fix_rewards.py` | Shared fixes: anti-lift penalties that fade above about 2.5-3.4 m/s command (so the legs may stride), progress capped to the command, cost of transport, yaw tracking, self-collision count. | The robot refuses to lift its wheels at speed. |
| `skate_rewards.py` **[B]** | Our skating rewards: leg utility, diagonal stroke, stance push, position goal and progress, touchdown slip, stride air time, low-speed precision, heading hold, straight-line bias, stopping, landing window, stance balance. About 1,000 lines; one function per term. | Any reward in Appendix A misbehaves. |
| `twofold_commands.py` **[B]** | **The command generator** (curriculum fold 2). Draws a target speed and turn rate, ramps the command toward it, leashes it to the real speed, and runs the lanes: dash from standing, skate practice, delayed turns. | Commands look wrong in TensorBoard. |
| `twofold_curriculum.py` | **The curriculum** (folds 1 and 3). Every few hundred steps it decides to widen, hold or shrink the speed range (`cap_x`) and raises the robustness level `rho`. Also the terrain curriculum. State lives in `env._xt_speed_twofold`. | `cap_x` stops rising, or falls. |
| `commands.py` | The base command class and the body-pose command (height, pitch, roll). | |
| `curriculums.py` | The organisers' simple speed curriculum, used by older tasks. | |
| `disturbances.py` **[B]** | Pushes (250 N for 0.1 s, as a real force), and on this branch soft wheel contact and grass rolling drag. | Push or grass tests fail. |
| `domain_randomization.py` | Payload mixture (some robots unloaded, most loaded) and short foot impulses. | Payload range looks wrong. |
| `nan_guard.py` | Catches "not a number" values from rare physics blow-ups and resets only that robot. Without it one bad robot out of 4096 stops the whole run. | Log shows `[NAN-GUARD]` often. |
| `observations.py` | Extra observation functions, mostly for the critic (terrain rays). | |
| `terminations.py` | When an episode ends: falls (tilt), bad states. | Episodes end too early. |
| `b0.py`, `r1.py` | Building blocks for the old B0 and R1 tasks. | Never for current work. |

`xterra_loco/mjlab/terrains/drop_terrain.py` adds a cliff terrain for landing tests. `xterra_loco/deploy/mjlab_writer.py` writes the `deploy.yaml` file: joint order, action scales, PD gains, observation layout, control rate. The evaluator and the hardware read that file, so it must always match training.

#### 17.3.6 Scripts you run: `scripts/`

**Training**

| File | What it does | Example |
|---|---|---|
| `train_hs_dhav1w.sh` | Starts training in the background. Defaults: our skate task, LSTM actor, 1536 robots (we use `NUM_ENVS=4096`). Writes the console output to `<run_name>.stdout.log`. Extra arguments pass to `train.py`. | `NUM_ENVS=4096 MAX_ITER=20000 scripts/train_hs_dhav1w.sh` |
| `mjlab/train.py` | The actual training program: builds the task, the runner and PPO, and handles `--resume`, `--load_run`, `--checkpoint`, `--warm_start`. | Called by the .sh file. |

`--resume true --load_run <folder> --checkpoint model_N.pt` continues a run with its optimiser and curriculum. `--warm_start model_N.pt` copies only the weights; the curriculum starts again.

**Official evaluation (from the organisers; keep identical to `main`)**

| File | What it does |
|---|---|
| `eval_hs_dhav1w.sh` | Runs the evaluator over a speed battery and writes figures. `VIEWER=1` to watch, `TERRAIN=1` for terrain. Default speeds stop at 3 m/s; add `--vx ...` for more. |
| `eval_policy_dhav1w.py` | The evaluator itself: speed, side and turn sweeps on flat, uneven, stairs or cliff. Writes `runs.csv`. |
| `sim2sim_mujoco_dhav1w.py` | Runs one policy in plain MuJoCo (CPU, fine 0.0005 s step). Viewer, video, and with `--analyze`, detailed CSVs. Its docstring is the reference for the exact 360-in/16-out layout. |
| `_actuator.py` | The motor torque-speed law, identical to training. |
| `_contacts.py` | Per-wheel contact forces. |
| `_analytics.py` | The `--analyze` reports: torque limits, power, transfer checks. |
| `_scene_builder.py`, `_scene_load.py` | Build scenes (flat, cliff, stairs) and load the robot with a payload. |
| `_rewards.py` | Recomputes training rewards from a MuJoCo rollout. |
| `_chase_cam.py`, `_replay_recorder.py`, `_pose_frame.py` | Camera, CSV recorder, and reading the pose block of `deploy.yaml`. |

**Our measurement scripts (on main)**

| File | What it measures |
|---|---|
| `speed_probe.py` | Speed reached at commands 1-7 m/s on the official evaluator. Logs `Speed/top_speed` and friends to TensorBoard. |
| `motor_probe.py` | How hard each motor type works at 6 m/s: speed and torque as a percentage of the limit. |
| `export_final.py` | Turns `model_N.pt` into `submission/final.pt` (TorchScript, needs no code of ours) and copies `deploy.yaml` and `agent.yaml`. `--check` tests a `final.pt`. |
| `export_heading_hold.py` | Wraps a TorchScript actor with the deploy-side heading hold (declared state; same 360-in/16-out contract). Built the current `submission/final.pt`. |
| `eval_extreme_ps_200.py` | 200-run Monte-Carlo evaluation under problem-statement or harsher randomisation: pass/fall/self-collision rates, drift per 10 m, speed per command band. `--heading-hold` adds the script-side loop for bare checkpoints. |
| `live_mujoco_dr.py` | Interactive MuJoCo viewer with live randomisation presets, keyboard driving and a drift HUD. |
| `_ps_dr.py` | Shared library for the two above: policy bundle loading, DR parameter sampling, scaled actuators. |
| `tb_dashboard.py` | Writes a TensorBoard Custom Scalars page with only the useful charts. |
| `deep_analysis.py` | A full report of one run: every scalar, NaN events, how much the weights changed. |
| `analyze_log.py`, `mjlab/plot_training_curves.py` | Read a console log, or plot standard curves. |
| `mjlab/eval_speed_sweep.py` | Pins the command at fixed speeds in the training simulator (GPU). |
| `mjlab/play.py` | Organisers' viewer for older tasks. |
| `view_best.sh` | Opens the MuJoCo viewer on `models/bestmodel.pt` in a random problem-statement world. |
| `build_guide_pdf.sh` | Rebuilds `IMPLEMENTATION_GUIDE.pdf` from the `.md` using headless Chrome. |

**Older experiments (kept for reference, not used now):** `hpc/*.sbatch` (cluster job files), `stride_probe/` (hand-coded stride controller), `test_scripted_gaits.py`, `test_b0.py`, `test_r1_mirror.py`, `eval_battery.py`, `eval_steer.py`, `eval_corrected_suite.py`, `eval_fixed_speed_suite.py`, `diagnose_atros_drift.py`, `diagnose_steering_deep.py`, `monitor_resume500.py`, `inspect_checkpoints_pre_launch.py`.

#### 17.3.7 Tests, submission and saved models

| Path | What it holds |
|---|---|
| `tests/test_twofold_curriculum.py` | Checks the curriculum's decisions (widen, hold, retreat) and shared reward fixes with a fake environment. |
| `tests/test_skate_rewards.py` **[B]** | Checks every skate reward: sign, gating, size. |
| `tests/test_window_rnn.py` | Checks the LSTM/GRU actor: 360 in, 16 out, same as the exported version. |
| `submission/` | What the organisers grade: `final.pt` (the policy), `final_weights.pt` (raw checkpoint), `deploy.yaml` (contract), `agent.yaml` (training settings), `MODEL_CARD.md` (description). All five from one run. Currently run 14, iteration 10,100. |
| `models/bestmodel.pt`, `bestmodel_deploy.yaml` | The policy chosen by hand for viewing, with its contract. |

Run all tests (takes seconds, CPU only):

```
PYTHONPATH=. python -m unittest tests.test_twofold_curriculum tests.test_skate_rewards tests.test_window_rnn tests.test_ablation_cfg tests.test_margin_cfg -v
```

#### 17.3.8 What a run folder contains (`logs/`, not in git)

Every run lands in `logs/him_rsl_rl/mjlab/overnight/highspeed/<date>_<time>_<run name>/`. The console output is next to it as `logs/him_rsl_rl/mjlab/overnight/<run name>.stdout.log`. Older runs (3-11) are in `logs/him_rsl_rl/previous_runs/`. Using the control test as the example:

| Item | What it is |
|---|---|
| `model_10100.pt` ... `model_10500.pt` | Checkpoints every 100 iterations. A run started with `MAX_ITER=401` from 10,100 ends at 10,500. |
| `events.out.tfevents.*` | TensorBoard data from training (rewards, curriculum, losses). |
| `params/agent.yaml` | The training settings used. |
| `params/deploy.yaml`, `params/deploy_model_N.yaml` | The contract at the latest save, and pinned per checkpoint. `export_final.py` uses the pinned one. |
| `best/` | Best policy by the curriculum (highest `cap_x` with `rho ≥ 0.8` and few falls). |
| `best_measured/` | Fastest policy measured by `speed_probe.py`. |
| `best_balanced/` | Best overall score of speed, tracking, side drift and turning. |
| `best_robust/` | Best policy that passes the real-run checks while keeping speed (from run 20 on). |
| `_speedprobe/`, `_motorprobe/`, `_gaitprobe/`, `_robustprobe/`, `_suite/` | TensorBoard data written by each check. |
| `suite_N.json` | Full real-run check results at checkpoint N (read by the ablation report). |
| `git/` | The git state when training started, so you know which code produced the run. |

### 17.4 What is new or changed on `test/sub1_robust` only

`test/sub1_robust` was created from `main` (run 14, checkpoint 10,100) to make the robot robust for the real dash without losing speed. Compared with `main`, it adds 13 files and changes 10:

| Status | File | In one line |
|---|---|---|
| changed | `IMPLEMENTATION_GUIDE.md`, `.pdf` | This guide, updated through runs 20-22 and the one-change tests. |
| changed | `config/dhav1w/twofold_curriculum_cfg.py` | New robustness settings in `SkateCfg`, `RobustMarginCfg`, the eight test definitions. |
| changed | `config/dhav1w/highspeed_twofold_env_cfg.py` | Plugs the new settings into the task; reads `XT_ABLATION`. |
| changed | `mdp/skate_rewards.py` | New terms: `stopping_speed`, `landing_window`, `stance_balance`; heading and straight-line changes. |
| changed | `mdp/twofold_commands.py` | Instant command jumps and stick releases. |
| changed | `mdp/disturbances.py` | Soft wheel contact and grass rolling drag. |
| new | `scripts/robust_suite.py` | Real-run checks: drift, stopping, launch, driver, standing pose, grass, stick, battery. |
| new | `scripts/robust_probe.py` | High speed in randomised worlds, and 10 cm kerbs. |
| new | `scripts/gait_probe.py` | Top-speed gait: landing position, stance times, motor limits. |
| new | `scripts/overnight_check.py`, `overnight_watch.sh`, `health_check.py` | Run all checks on each checkpoint automatically. |
| new | `scripts/run_ablations.sh`, `ablation_report.py` | The eight one-change tests and their report. |
| new | `scripts/dev/sim2sim_dr.py`, `_scene_load.py`, `README.md` | Our copy of the simulator with payload COM shift, friction and grass. |
| changed | `scripts/tb_dashboard.py`, `scripts/view_best.sh` | Fewer, more useful charts; viewer picks up new best folders. |
| new | `tests/test_ablation_cfg.py`, `tests/test_margin_cfg.py` | Tests for the test definitions and the margin dial. |
| changed | `tests/test_skate_rewards.py` | Tests for the new reward terms. |

#### 17.4.1 `twofold_curriculum_cfg.py`: the new settings

New fields in **`SkateCfg`** (values as of run 22; comments in the file give the history):

| Setting | Value | What it does |
|---|---|---|
| `w_heading_hold`, `heading_hold_ramp` | -3, (0.3, 0.6) m/s | Penalty for turning away from the starting heading when no turn is commanded. On from 0.3 m/s so slow driving is straight too. |
| `heading_keep_straight` | True | Keeps the heading reference across straight segments, so slow drift adds up and is punished. |
| `w_straight_bias`, `straight_bias_tau_s`, `straight_bias_sigma_wz`, `straight_bias_ramp`, `straight_bias_speed_gate` | 2.5, 1 s, 0.05 rad/s, (0.3, 0.6), 0.85 | Reward for an average turn rate near zero over about 1 s. Pays in full only at 85% or more of the commanded speed, so it does not reward slowing down to go straight. |
| `step_segment_frac`, `stop_segment_frac` | 0.15, 0.08 | Share of commands that jump instantly (like a radio stick) and of fast robots whose stick is released to zero. |
| `w_stopping_speed` | -1 | Penalty for still moving after the command went to zero. |
| `stick_noise`, `gyro_noise` | 0.05, 0.05 | Noise on the observed command (radio) and on the gyro. |
| `soft_ground`, `soft_time_const` | True, 0.02-0.08 s | Softer wheel contact, like grass. |
| `grass_drag`, `grass_crr`, `grass_hard_frac` | True, 0.02-0.06, 0.6 | Rolling drag like grass, off in 60% of episodes. |
| `payload_min_kg`, `payload_zero_frac` | 0, 0.4 | Payload range and the share of unloaded robots. |
| `stand_still_scale` | 15 | How strongly the standing pose is held at zero command (was 3). |
| `speed_ref_target_ramp` | (4.5, 5.5) | Scores speed against the real target rather than the ramped command, for fast targets. |
| `landing_window`, `stance_balance` | False | Run 21's landing and balance terms, off until speed holds. |

**`RobustMarginCfg`** sets how far beyond the problem statement training goes: payload up to 12 kg, COM ±7 cm sideways and +14 cm up, pushes up to 300 N, obstacles 10 cm, friction 0.15-1.25. `ROBUST_MARGIN` holds these values; `WIDE_MARGIN` goes further (COM ±10 cm and +18 cm, 12 cm obstacles) for later.

**`ABLATIONS`** and **`apply_ablation(sk, name)`** define the eight one-change tests. `control` turns every new group off, at run 14 settings. Each other name turns on one group: `heading`, `commands`, `grass`, `payload`, `noise`, `stand`, `target`. Training picks the test from the `XT_ABLATION` environment variable.

#### 17.4.2 `highspeed_twofold_env_cfg.py`: plugging it in

- In `dhav1w_highspeed_twofold_skate_env_cfg`: reads `XT_ABLATION` and calls `apply_ablation`; passes the heading setting to the reward module; applies the margin.
- `_real_run_randomisation(cfg, sk)`: adds the command and gyro noise, the soft-contact event and the grass drag event.
- Adds the `stopping_speed`, `landing_window` and `stance_balance` reward terms when switched on.

#### 17.4.3 `skate_rewards.py`: new and changed terms

| Function | What it computes |
|---|---|
| `_speed_reference` | The speed a reward compares against: the ramped command, or the target for fast segments (`speed_ref_target_ramp`). |
| `stopping_speed` | Forward speed left while the command is zero (penalty). |
| `_heading_ref`, `heading_hold` | Heading error from the reference kept since the last commanded turn. |
| `straight_line_bias` | Averaged turn rate near zero, scaled by the speed gate. |
| `_forward_ramp` | Fades a term in between two command speeds. |
| `landing_window` | Penalises a front wheel landing more than 15 cm ahead of the hip, or a rear wheel less than 5 cm ahead. |
| `stance_balance` | Penalises unequal ground time between left and right legs of a pair. |

#### 17.4.4 `twofold_commands.py` and `disturbances.py`

- `twofold_commands.py`, in `_resample_command`: a share of segments jump straight to the target (stick pushed fully), and a share of fast robots get the target set to zero (stick released).
- `disturbances.py`: `wheel_contact_softness` sets each robot's wheel contact softness at reset (MuJoCo's `geom_solref`). `rolling_drag_force` and `ground_rolling_drag` push back on each grounded wheel with force = coefficient × wheel load, like rolling on grass.

#### 17.4.5 The check scripts

All of them run on the CPU, so they do not slow training on the GPU.

- **`robust_suite.py`**: the real-run checks. Prints lines starting with `SUITE`. Writes `suite_N.json` and TensorBoard `_suite`. Tests:
    - drift at 7 m/s (unloaded, 10 kg, COM forward/back, 12 kg);
    - low-speed drift at 1, 2, 3 m/s;
    - stop from speed;
    - launch from standing;
    - a simulated driver over 100 m;
    - standing pose under payload;
    - stick jitter;
    - grass;
    - battery sag (`--voltage`).
    - `--margin` uses the wider worlds.
- **`robust_probe.py`**: 12 randomised high-speed worlds and 3 kerb runs. Prints `ROBUST falls ... | speed ... drift ...`.
- **`gait_probe.py`**: one unloaded and one 10 kg run at 7 m/s. Prints `GAIT cruise ...` with landing position, stance times and torque limits.
- **`overnight_check.py N`**: runs all of the above on checkpoint N, appends a row to `analysis/overnight_log.md`, and keeps `best_balanced/` and `best_robust/` up to date. The `SPEED GUARD` line flags speed below the target. Environment variables choose how often each check runs: `XT_GAIT_EVERY`, `XT_ROBUST_EVERY`, `XT_SUITE_EVERY`, `XT_SUITE_FULL_EVERY`, `XT_SUITE_MARGIN`.
- **`overnight_watch.sh`**: waits for each new checkpoint of the run named by `XT_RUN` and calls `overnight_check.py` on it. Runs by itself, so it works with no Claude session open.
- **`health_check.py`**: checks a checkpoint loads, exports and gives identical actions in `final.pt`.
- **`run_ablations.sh`**: runs the one-change tests one after another, each 400 iterations from 10,100. Each test resumes the start folder with `XT_ABLATION=<name>` and runs the watcher. Status lines (`START`, `DONE`, `ALL DONE`) go to `analysis/ablation_status.txt`, check output to `analysis/ablation_watch.log`. With no arguments it runs all eight and clears the status file. With names (`scripts/run_ablations.sh heading commands ...`) it runs only those and appends; this is how the sequence resumed after the shutdown on 10 November.
- **`ablation_report.py`**: reads every test's checks and writes `ABLATION_REPORT.md` with tables against the control.
- **`scripts/dev/sim2sim_dr.py`**: our copy of the official simulator with payload COM shift, wheel friction and grass. The official script stays byte-identical to `main`.

### 17.5 Where to look when something goes wrong

| Symptom | First file to open | What to check |
|---|---|---|
| Training will not start: "task not found" | `config/dhav1w/__init__.py` | Task name spelled the same as in `train_hs_dhav1w.sh`. |
| Start-up error about joint order or action layout | `rl/runner.py`, `config/dhav1w/env_cfgs.py` | The order must be FL, FR, RL, RR, each hip, thigh, calf, wheel. |
| Error in a reward function | `mdp/skate_rewards.py` (or `rewards.py`) | The traceback names the function; test it in `tests/test_skate_rewards.py`. |
| Run stops with NaN | `mdp/nan_guard.py`, the `.stdout.log` | Count `[NAN-GUARD]` lines; check recent reward or randomisation changes. |
| `cap_x` (speed range) stuck or falling | `mdp/twofold_curriculum.py`, `TwoFoldCurriculumCfg` | Gate thresholds; fall rate; slow-band regression. |
| Commands look wrong in TensorBoard | `mdp/twofold_commands.py` | Lane shares, ramp rates, leash. |
| Robot drifts sideways | `SkateCfg` heading and straight-line settings; `robust_suite.py` drift lines | Is the heading term on at that speed? |
| Robot falls when stopping | `stopping_speed`, `stop_segment_frac` | Is the stop lane on? Look at `SUITE stop`. |
| `--resume` restarts the curriculum | `rl/runner.py` | State must live in an attribute starting `_xt_speed`. |
| Checks stop appearing | `analysis/ablation_watch.log`, `overnight_watch.sh` | Is the watcher still running? (`ps -eo pid,args | grep overnight`) |
| Export fails or `final.pt` differs | `scripts/export_final.py`, `health_check.py` | LSTM weights present; use the pinned `deploy_model_N.yaml`. |
| Evaluator speed lower than training | `eval_policy_dhav1w.py`, `deploy.yaml` | Same gains, scales, joint order; evaluator uses a finer time step. |
| TensorBoard charts empty | `scripts/tb_dashboard.py` | Re-run it on the folder TensorBoard reads; check `_suite`, `_gaitprobe` folders exist. |
| Guide PDF out of date | `scripts/build_guide_pdf.sh` | Run it after editing the `.md`. |

---

## 18. Saving and sharing your work: commit and push

This section explains git from zero, for this repository. **Only you push.** AI assistants working here commit when asked but never push.

### 18.1 The four ideas

1. **Working folder**: the files on disk as you see them now.
2. **Commit**: a saved snapshot of chosen files, with a message and an author. It lives only on this PC until pushed.
3. **Branch**: a named line of commits. `main` holds the submitted version. Experiments live on `test/...` branches, so `main` stays safe.
4. **Remote (`origin`)**: the private GitHub copy at `git@github.com:team-8914/xterra_high_speed_challenge.git`. **Push** sends your commits there; **pull** brings others' commits here.

Commits are made with the team identity `team-8914` (`git config user.name`). Never put a personal name or email in commits, branch names, code or documents.

### 18.2 See where you are

```bash
git status -sb          # branch, ahead/behind GitHub, and changed files
git branch -vv          # every branch and what it tracks on GitHub
git log --oneline -10   # last 10 commits
git diff                # exact changes not yet committed
git diff --stat main    # which files differ from main
```

`git status -sb` shows `## test/sub1_robust...origin/test/sub1_robust [ahead 1]`. That means one commit here is not on GitHub yet.

### 18.3 Commit (save a snapshot)

**Step 1.** Check what changed: `git status` and `git diff`.

**Step 2.** Add only the files you mean to save, by name. Avoid `git add .`, which can sweep in editor caches such as `.vscode/browse.vc.db*`, or large files.

```bash
git add IMPLEMENTATION_GUIDE.md IMPLEMENTATION_GUIDE.pdf ABLATION_REPORT.md
```

**Step 3.** Commit with a message saying what and why:

```bash
git commit -m "Ablation report: which change costs speed"
```

**Step 4.** Check: `git log --oneline -3`.

What never gets committed: anything under `logs/`, `analysis/`, `outputs/`, `videos/` (ignored). To keep a policy in git, copy it to `models/` (with its `deploy.yaml`) or export it to `submission/`.

### 18.4 Push (send to GitHub)

On this branch, which already exists on GitHub:

```bash
git push origin test/sub1_robust
```

On a new branch, the first push also links it to GitHub:

```bash
git push -u origin <branch-name>
```

Afterwards `git status -sb` should show no `ahead`. **Never use `git push --force`** on a shared branch: it deletes commits others may have.

### 18.5 Before pushing to `main` (the submission)

`main` is what the organisers grade. Before anything goes to `main`:

1. Open `submission/deploy.yaml`. Check velocity limits, joint order, action scales and PD gains match training.
2. `python scripts/export_final.py --check submission/final.pt`
3. `scripts/eval_hs_dhav1w.sh submission/final.pt`
4. Confirm all five `submission/` files come from the same run and checkpoint.

To bring this branch into `main`, either open a pull request on GitHub (it stays private) and merge there, or do it locally:

```bash
git checkout main
git pull origin main
git merge test/sub1_robust
git push origin main
```

Do not switch branches while a training run or the test sequence is running. The checks re-read scripts from disk, and a branch switch changes those files under them.

### 18.6 Undoing mistakes

| Situation | Command |
|---|---|
| Throw away uncommitted changes to one file | `git restore <file>` |
| Un-stage a file added by mistake | `git restore --staged <file>` |
| Fix the last commit's message or add a forgotten file, **before pushing** | `git add <file>` then `git commit --amend` |
| Undo a commit that is already pushed | `git revert <commit>` (adds a new commit that reverses it) |
| See an old version of a file | `git show <commit>:<path>` |
| Put work aside to switch branch | `git stash`, later `git stash pop` |

### 18.7 Branches in this repository

| Branch | Purpose |
|---|---|
| `main` | Submitted policy: run 14, iteration 10,100. |
| `test/sub1_robust` | This branch: robustness for the real dash, runs 20-22, the one-change tests. |
| `test/gait_worthy` | Run 19, speed-only training to test the flying-trot gait. |
| `test/knee_method` | Run 18: landing position and left-right balance. |
| `test/2_fold/skater` | Earlier skate runs (to run 16). |
| `test/grid_curriculum` | An alternative grid curriculum. Two commits behind GitHub; pull before using. |

---

## Appendix A. Every reward term with its exact weight

Current values for the TwoFold-Skate task (run 22), read from the built configuration. Weights are per second.

| Term | Weight | Settings |
|---|---|---|
| fall | -250 | – |
| base_height | -15 | max_error 0.3 |
| coordinated_stroke | +5 | v_max 3.5, sigma_z 0.8, cmd_ramp (3.4, 4), body_ramp (3.2, 3.8) |
| joint_stop_proximity | -5 | margin 0.1 |
| low_speed_linear | +4 | scale 1, max_cmd 7.5, scale_k 0.3, target_ramp (4.5, 5.5) |
| track_ang_vel_z_lin | +3 | scale 1 |
| heading_hold | -3 | ramp (0.3, 0.6), clip 0.5 |
| flat_orientation | -2.5 | max_slope_deg 40 |
| straight_line_bias | +2.5 | tau_s 1, ramp (0.3, 0.6), sigma_wz 0.05, speed_gate_ratio 0.85 |
| lin_vel_z | -2 | max_vel 1 |
| segment_position_goal | +2 | t_r 2, sigma 1, e_max 5 |
| speed_beyond_rolling | +2 | v_roll 3.2, target_ramp (4.5, 5.5) |
| hip_thigh_overspeed | -2 | no_load_speed 19.0315, frac 0.9 |
| calf_overspeed | -2 | no_load_speed 9.51575, frac 0.9 |
| track_lin_vel_y | +1.5 | k 0.4, std_min 0.3, std_max 0.5 |
| track_ang_vel_z | +1.5 | k 0.4, std_min 0.3, std_max 0.8 |
| track_lin_vel_y_lin | +1.2 | scale 2.5 |
| track_lin_vel_x | +1 | k 0.25, std_min 0.1, std_max 1.875 |
| wheel_air_dwell | -1 | grace 0.01, ramp 0.04, relax_max 0.8, vy_ref 0.4, wz_ref 2, gate_lo 2.5, gate_hi 3.4, relax 0.9, stall_relax 0.85, stall_relax_hold 0.3, stall_velocity_threshold 0.2 |
| directional_progress | +1 | command_threshold 0.1, max_progress_rate 7.5, cap_to_command True |
| self_collision | -1 | – |
| position_stall | -1 | speed_thr 0.1, dist_thr 0.5, cmd_thr 0.3, e_max 5 |
| stance_width | -1 | near_m 0.3, far_m 0.55 |
| stopping_speed | -1 | – |
| track_avg_lin_vel_xy | +0.5 | k 0.25, std_min 0.1, std_max 1.26562, window_s 1 |
| joint_pos_penalty | -0.5 | stand_still_scale 15, velocity_threshold 0.1, command_threshold 0.1, gate_lo 2.5, gate_hi 3.4, relax 0.8, agility_relax 0.7, vy_ref 0.4, wz_ref 2 |
| stand_still | -0.5 | command_threshold 0.1, velocity_threshold 0.1 |
| off_direction | -0.5 | lateral_scale 0.5, dead_zone 0.1, max_rate 1.5, command_threshold 0.1 |
| leg_utility_swing | +0.5 | lam_par 0.2, lam_perp 0.1, u_bar 0.25, agility_relax 0.8, vy_ref 0.4, wz_ref 2 |
| neighbor_swing | -0.5 | – |
| position_progress | +0.5 | clip 2, e_max 5 |
| low_speed_precision | +0.5 | sigma 0.15, max_cmd 3 |
| alive | +0.5 | – |
| track_lin_vel_x_filtered | +0.5 | alpha 0.1 |
| joint_deviation_hip | -0.4 | gate_lo 2.5, gate_hi 3.4, relax 0.5, agility_relax 0.8, vy_ref 0.4, wz_ref 2 |
| cost_of_transport | -0.4 | mass_kg 22.914, v_floor 0.5, clip 3, caps (3, 3.4, 5), dip 0.3, cmd_ramp (3.5, 4.5) |
| track_lin_vel_x_lin | +0.3 | – |
| stance_leg_push | +0.3 | w_lo 34, w_hi 40, v_max 2, min_cmd 1 |
| stride_air_time | +0.25 | threshold_s 0.1, max_s 0.3, gate_lo 3, gate_hi 3.6 |
| diagonal_stroke | +0.2 | gate_lo 3, gate_hi 3.6 |
| action_rate | -0.06 | relax 0.6, ramp (4, 5.5) |
| ang_vel_xy | -0.05 | k 3, lo 2, hi 5 |
| smoothness | -0.03 | relax 0.6, ramp (4, 5.5) |
| touchdown_slip | -0.02 | radius 0.086, clip 3, min_air_s 0.05, gate_lo 2, gate_hi 3 |
| wheel_action_rate | -0.0075 | – |
| wheel_contact_cycles | -0.005 | gate_lo 2.5, gate_hi 3.4, relax 0.9, agility_relax 0.8, vy_ref 0.4, wz_ref 2 |
| no_command_motion | -0.005 | command_threshold 0.1, wheel_asset_cfg SceneEntityCfg(name='robot', joint_names=('.*_wheel_joint',), joint_ids=slice(None, None, None), body_names=None, body_ids=slice(None, None, None), geom_names=None, geom_ids=slice(None, None, None), site_names=None, site_ids=slice(None, None, None), actuator_names=None, actuator_ids=slice(None, None, None), tendon_names=None, tendon_ids=slice(None, None, None), camera_names=None, camera_ids=slice(None, None, None), light_names=None, light_ids=slice(None, None, None), material_names=None, material_ids=slice(None, None, None), pair_names=None, pair_ids=slice(None, None, None), preserve_order=False), max_lin_vel 3, max_ang_vel 2, max_wheel_vel 45 |
| wheel_action_smoothness | -0.00375 | – |
| soft_landing | -0.002 | command_threshold 0.12, max_force 500 |
| joint_torques | -2e-05 | – |
| ground_reaction_force_moving | -2e-05 | command_threshold 0.1, reference_force 100, max_excess 150, gate_lo 2.5, gate_hi 3.4, relax 0.5 |

---

## Appendix B. Curriculum and training parameters

| Parameter | Value |
|---|---|
| Forward cap | start 1.0, limit 7.5, step 0.2 m/s |
| Sideways cap | start 0.5, limit 1.0, step 0.1 m/s |
| Turning cap | start 0.5, limit 2.0, step 0.1 rad/s |
| Decision interval | 350 environment steps (about 15 iterations) |
| Passes needed to grow | 2 in a row |
| Grow if error ≤ | max(14 % of target, 0.15 m/s) |
| Shrink if error > | max(35 % of target, 0.30 m/s) |
| Fall limit to grow | 15 %; 8 % above 3.4 m/s |
| Retreat if falls > | 30 % |
| Speed lock | 2.0 m/s until rho ≥ 0.8 or 60 decisions |
| rho step / healthy / retreat | 0.025 / ≤ 12 % / > 25 % falls |
| Lanes | standing 15 %, low speed 15 %, at cap 35 %, probe 5 %, dash 20 % of starts, skate 10 %, turn 10 % |
| Radio commands (run 21) | 15 % of segments jump instantly, 8 % of fast robots have the stick released |
| Acceleration of command ramps | 1–4 m/s² |
| Leash | 75 % of segments, ±1 m/s |
| Payload (run 21) | 0 to 12 kg, 40 % unloaded |
| Grass (run 21) | rolling drag 0.02 to 0.06, 60 % hard ground; wheel contact time constant 0.02 to 0.08 s |
| Episode / segment | 14 s / 7 s |
| Robots / steps per iteration | 4,096 / 24 |
| PPO | lr 0.001 adaptive (KL 0.01), γ 0.99, λ 0.95, clip 0.2, 5 epochs, 8 mini-batches |
| Entropy coefficient | 0.0012 |
| Exploration noise cap | 2.0 |
| Network | LSTM 128 over 6 × 60 frames → MLP 512–256–128 → 16, ELU |


---

## 19. The Skate10 fine-tune and the 50-frame predictor (November 14)

This section records what was decided and built on 13–14 November, after the leaderboard showed the submission falling. It is written so the work can be continued without the conversation it came from.

### 19.1 Why: what the measurements showed

All numbers come from xTerra's MuJoCo driver (`scripts/sim2sim_mujoco_dhav1w.py`) with commands applied from the first step, as their evaluator does.

| Finding | Measured on run 14's 10,100 |
|---|---|
| Leaderboard fall | An instant 10 m/s command tips the robot past 70° in 1.2 s. 10,100 was trained only up to 7.2 m/s, and nothing limited the command. |
| Knees on the ground | 8–9.2 m/s commands with 10 kg put both **front** knees on the ground (knee height 1.3 cm; rear knees stay above 15 cm). On rough ground the front shins still touch even with a command limit. |
| Turning at speed | A 0.5 rad/s command gives 0.25 rad/s standing, 0.45 at 2 m/s, 0.29 at 4 m/s, 0.21 at 6 m/s. Turning at 4–6 m/s tilts the body 20–27°, and 41–45° with 10 kg placed 7 cm to the side. The turning cap never left 0.5 rad/s in training (51 % error against a 30 % gate). |
| Load sharing at 7 m/s | Calves at 102–113 % of their no-load speed (no torque left); front thighs on the torque-speed curve 60 % of the time; **rear thighs only 0–8 %** (unused headroom); hips about 3 % of the power. |

A command limiter inside `final.pt` (clamp to the trained maximum, rise at most 3 m/s²) removed the instant-launch fall without retraining: 5.85 m/s at a 10 m/s command, no fall, no knee contact on flat ground.

### 19.2 Skate10: the fine-tune task

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10`, values in `Finetune10Cfg` (`twofold_curriculum_cfg.py`), terms in `mdp/finetune10.py`. It resumes run 14's 10,100.

| Change | What it does |
|---|---|
| Speed to 10 m/s | Forward limit 10 m/s; `bad_root_state` raised to 14 m/s; terrain border 150 m. |
| Full-stick lane | 5 % of episodes start with an instant 10 m/s command from standing, not counted in the curriculum gates: "the command is beyond me, go as fast as I safely can". |
| Knees never on the ground | A thigh or upper-calf touching the ground ends the episode as a fall. On top, `knee_clearance` charges a knee closer than 8 cm to the ground under it (a ray-cast per knee): the "inflation radius". |
| Turning in stages | Turning cap 0.5 → 4.0 rad/s in 0.1 steps, gate 35 % error. The speed-dependent limit (3 m/s² sideways) keeps 2–4 rad/s for slow and spot turns; at 5 m/s about 0.6 rad/s is the physical limit. |
| Lean into turns | The attitude target leans inward by atan(0.6 v ω / g), at most 0.25 rad (IEEE 11385280, eq. 4). In this code positive roll lifts the left side, so a left turn targets negative roll; a unit test pins the sign. |
| Heading at every speed | `heading_hold` now charges heading error for any motion command (it was gated on 2–3 m/s forward). |
| Learned heading hold | The four wheel slots of `joint_pos` (always zero in the contract) carry the heading error: +2e on the left wheels, −2e on the right. e is the integrated gyro yaw rate against the integrated commanded yaw rate, limited to ±0.5 rad. The actor learns what to do with it; `final.pt` computes the same value from its own inputs. |
| Whole-body COM terms | `com_forward_progress` (+1.0) and `com_off_direction` (−0.5) from the kachua branch, on the true robot-plus-payload centre of mass. |
| Self-collision proximity | kachua's lower-leg segment distance term (−2.0 inside 0.20 m), a gradient before contact. |
| Load sharing | `actuator_saturation` (−0.3): torque at the edge of the torque-speed curve is charged on all 12 leg joints, so work moves to the rear thighs (KAIST Hound, arXiv 2312.17507). |
| Mirror | Left/right data augmentation (`mdp/symmetry.py`, from kachua): every PPO mini-batch is doubled with its mirror image. 10,100 is strongly one-sided (mirror loss about 3.6). |

Lesson from the first smoke test: resuming with a fresh Adam optimizer moved every weight by about the full learning rate in one update and took the policy from 5.9 to 0.7 m/s. The runner now carries Adam's moments over **by parameter name** and resumes at the learning rate the checkpoint had settled at (7.6e-5 for 10,100). Do not resume without it.

The Skate10 run was stopped at iteration 10,459 on 14 November in favour of Skate10P (below). Its MuJoCo check at 10,400: 5.75 m/s at a 10 m/s command (5.25 with 10 kg), 0 falls, turning at 6 m/s up from about 0.4 to about 0.5 of the command, side-payload drift down from 36–52 to 14 m per 10 m.

### 19.3 Skate10P: a 50-frame predictor in front of the actor

Task `...-TwoFold-Skate10P`, values in `Predictor10Cfg`, code in `rl/predictor.py`.

```
final.pt input: 50 frames × 60 = 3000 numbers (deploy.yaml history_size 50)
 ├─ newest 6 frames ──► LSTM(128) (run 14's weights) ───────────┐
 ├─ newest frame ────────────────────────────────────────────────┤──► MLP head ──► 16 actions
 └─ all 50 frames ───► 1-D CNN predictor ──► 20 predictions ─────┘
      velocity 3, payload 8 (added mass, total mass, centre of mass x/y/z, 3 inertia values),
      wheel contact probability 4, wheel friction 1, confidence (log-variance) for COM x/y/z and friction 4
```

* **Why 50 frames.** 6 frames is 0.12 s, under half a stride (about 3.2 strides per second). An off-centre payload shows only as a consistent lean and load pattern over whole strides; 50 frames is 1 s, about 3 strides.
* **Why a 1-D CNN.** It slides the same small filters along time (5, 5 and 3 frames wide, stride 2), so a touchdown or a lean is recognised wherever it falls in the window; about 60 k weights, well under a millisecond on a Raspberry Pi. Engineered features can be added after the convolutions (`HistoryFeatures`, mode 1 = integrated gyro, mean tilt, mean joint speed and 5-frame differences; mode 0 = none, the default). Raw derivatives are deliberately left out: they multiply sensor noise about 50 times.
* **The actor reads the predictions, detached.** PPO only learns how to use them; a supervised loss alone shapes them, so a centre of mass stays a centre of mass. The actor is trained on the PREDICTED values, never the true ones, so it learns how far to trust each (friction only right after a slip, for example).
* **The loss.** Each output is divided by its running scale (velocity would otherwise dominate the payload); contact uses cross-entropy; COM and friction use a Gaussian likelihood with their predicted confidence; friction has a quarter weight, because it is only observable while a wheel slips.
* **Legal.** Only the history length changes (README §8 allows it); everything is computed inside `final.pt` from the inputs xTerra provides. xTerra's evaluator builds the history from `deploy.yaml`. Confirm with xTerra that the real-robot controller does the same for 50 frames.
* **No harm at load.** Loading 10,100 copies the LSTM and the head; the 20 prediction inputs start at zero weight. A unit test checks the actions are identical and that the older 44 frames have no effect yet.

### 19.4 Warm-up first, then everything together

1. **Warm-up** (`MODE=warmup scripts/train_skate10p.sh`): resumes 10,100; for 200 iterations the policy and critic are frozen and only the predictor learns, from live robots with full randomisation, falls included (the predictor matters most in the hard moments). It starts the 14 November warm-up run, `logs/him_rsl_rl/mjlab/overnight/highspeed/2026-11-14_02-28-07_skate10p_warmup`.
2. **Check** the predictor in xTerra's MuJoCo: `python scripts/skate10_probe.py check <warm-up run>/model_N.pt`. It exports the checkpoint (`scripts/export_predictor.py`) and reports `est_vel_err`, `est_mass_err_kg`, `est_comy_err_cm` against the payload actually placed. Small in training but large in MuJoCo means the predictor learned simulator-specific cues.
3. **Fine-tune** (`MODE=finetune LOAD_RUN=<warm-up run folder> scripts/train_skate10p.sh`): a plain resume (optimizer, adapted learning rate and the predictor's optimizer included), warm-up off; the MuJoCo checker runs every 200 iterations and keeps the best no-fall, no-knee-contact checkpoint in `<run>/best_probe/`.

### 19.5 Fresh start (branch `privileged_predictor`)

The from-scratch alternative lives on its own branch (section 19.8 there). It uses the same predictor architecture, plugs in the warmed-up predictor (`XTERRA_PREDICTOR_INIT`), and learns symmetric from the first step. Fine-tuning stays the main line: it starts at 5.9 m/s with 0 falls, while from-scratch runs have plateaued near 5.0 m/s before. The fresh start wins only if the mirror cannot fix 10,100's one-sidedness without losing speed, or for a single reproducible command for the technical report.

### 19.6 What to watch (TensorBoard, CUSTOM SCALARS: `python scripts/tb_dashboard.py <run> --skate10`)

| Curve | Want |
|---|---|
| Probe/falls, Probe/knee_contact_runs | 0 |
| Probe/speed_10cmd_0kg / _10kg | at or above 5.8 / 5.3 m/s |
| Curriculum/twofold/cap_yaw | rising past 0.5 rad/s |
| Probe/yaw_ratio_* | rising; left and right similar |
| Curriculum/skate10/sat_thigh_rear vs sat_thigh_front | rear rising, front falling |
| Loss/predictor_vel_err_mps, Loss/predictor_com_err_cm, Probe/est_* | falling, and MuJoCo close to training |
| Loss/symmetry | falling as the policy becomes symmetric |

### 19.7 Export

`python scripts/export_predictor.py <checkpoint>` writes `submission/final.pt` (3000 in, 16 out) with the command clamp (the speed cap the run reached, at most 10 m/s), the 3 m/s² rise limit and the heading slots, plus `deploy.yaml` with a `stateful_wrapper` block. Then `export_final.py --check` and `scripts/eval_hs_dhav1w.sh submission/final.pt` as in section 15. CLAUDE.md still describes a 360-input actor; update it when a Skate10P policy is submitted.

### 19.8 Fresh start on this branch (`privileged_predictor`)

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P-Scratch`, values in `FreshStartCfg` (`twofold_curriculum_cfg.py`). The policy starts from nothing; everything else is Skate10P (sections 19.2–19.3): the run-14 skate reward set, knee rules, turning stages to 4 rad/s, lean, learned heading hold, whole-body COM terms, load sharing, mirror augmentation, the 50-frame predictor.

**How the predictor is plugged in.** Step one ran on `upcomming_leaderboard`: the predictor warmed up for 200 iterations behind run 14's frozen 10,100, learning from live robots with full randomisation. Its checkpoint is `models/privileged_predictor/warmup_predictor.pt`. `MODE=fresh scripts/train_skate10p.sh` sets `XTERRA_PREDICTOR_INIT` to it: the fresh actor gets a predictor that already reads velocity, payload, contact and friction, and it keeps training online as the new policy's gait develops. The seed it was warmed behind is `models/privileged_predictor/seed_run14_model_10100.pt`.

**Reward and curriculum choices for a fresh policy** (each from the guide's lessons or our discussions):

| Choice | Value | Why |
|---|---|---|
| Rewards | run 14's skate set (Appendix A) + Skate10 terms (19.2) | The best measured policy came out of this set; the Skate10 terms fix what it lacked (knees, turning, drift, load sharing) |
| `com_forward_progress` | +2.0 (Skate10: +1.0) | A strong, linear pull for real whole-body progress at every speed; the kachua SprintV3 used it as its largest term |
| `heading_hold` / `straight_line_bias` | −5 / +4 (Skate10: −2.5 / +1.5) | The team's drift defaults after runs 1–20; with the heading error in the wheel slots the actor can act on them from the start |
| Standing pose | `stand_still_scale` 15 (was 3) | The dash starts from the calibrated stance with 10 kg on top (README §5) |
| Payload | 0–12 kg, 25 % unloaded | Run 20's 6–12 kg mix cost speed; the PS needs ≥ 10 kg |
| Full-stick lane | cap + 3 m/s (≤ 10) | Always beyond reach, but not a 10 m/s step on day one |
| Exploration | entropy 0.0025, std 1.0 → cap 2.0 | A fresh policy needs more than run 14's final 0.0012 |
| Curriculum | robust first (speed lock at 2 m/s until ρ ≥ 0.8 or 60 decisions), terrain ≤ row 5 until unlock, one ramp at a time, 75 % leash, 20 % instant launches, skate lane 10 % | Lessons 1, 9, 10 of section 9 |
| Mirror | on from the first iteration | The policy is symmetric from the start instead of being corrected later |

**Not carried over** (they live on other branches): grass drag and soft ground, the stop lane and stick jitter of runs 20–21.

**Run:** `MODE=fresh scripts/train_skate10p.sh` (12,000 iterations by default; about 17–20 h at 5–6 s per iteration). The MuJoCo checker and the dashboard start with it. Compare it with the Skate10P fine-tune on the same checks (section 19.6): falls and knee contacts 0, speed at a 10 m/s command, turn ratios, mirror loss. Fine-tuning stays the main line unless this run beats it.

## 20. The CG run from scratch on `privileged_predictor` (November 15–16): what we did, what went wrong, what we fixed

This section records the whole CG ("centre of gravity") run on the `privileged_predictor` branch, including every mistake and correction, so the next person does not repeat them.

### 20.1 What the run is

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, trained from iteration 0 to a target of 20,000. Launch with `./train_model.sh` in the worktree (`RESUME=1` continues; `LOAD_RUN=` / `LOAD_CKPT=` restart from a chosen checkpoint).
- **Actor:** a fixed physics wrapper (joint torques from the PD law, leg kinematics, wheel contact forces, centre of pressure, leg odometry), a 1-D CNN predictor over 50 frames (CG height, friction, residual velocity, wheel contact), derived tip-over and CG-band features, then an LSTM over the newest 6 frames. Inputs and outputs keep the 60-d frame and the 16-d action.
- **Professor's guidance it follows:** CG-centred predictor outputs, CG height kept inside a speed-dependent band, banking into turns, hip abduction clipped to ±0.419 rad, legs allowed close together.
- **User's goals:** at least 6.8 m/s on flat ground with no payload, no falls, high robustness, good turning.
- **Monitoring:** `scripts/cg_goal_probe.py watch` runs a MuJoCo goal check every 200 iterations on the CPU: flat top speed at 0 kg and 10 kg, a 2 rad/s spot turn, a 0.5 rad/s turn at 5 m/s, falls, and a 250 N push. Results go to `<run>/_goal/<N>.json` and to TensorBoard as `0_Goal_MuJoCo/*`.

### 20.2 Timeline of fixes

| Iteration | Problem seen | Change |
|---|---|---|
| ~2,000 | Predictor labels noisy; hip abduction drifted to 0.73 rad | Labels averaged over physics substeps; penalty on the actual hip angle beyond 0.419 rad (−2); NaN-safe acceleration and tip ratios |
| ~2,600 | Robot crouched too low; knees near the ground | CG band floor 0.24 → 0.28 m, crouch penalty ×4, knee-clearance radius 0.08 → 0.12 m |
| 3,500 | Speed stuck at ~3.2 m/s (the wheels' rolling limit) | Above 3.6–4.4 m/s the band floor eases back to 0.24 m and the crouch penalty to ×1; stroke rewards raised (diagonal 0.4, stance push 0.6, air time 0.4); forward gate 0.17. Speed went 3.18 → 4.84 m/s |
| 5,000 | Top speed fell 4.84 → 4.36 m/s as terrain climbed from level 0.8 to 13 | Terrain held below row 10 (`terrain_max_row`); restarted from 4,200 |
| 4,800 | Goal checks swung 5.07 → 3.93 → 4.35 m/s | 40 % flat terrain (was 25 %), PPO KL target 0.005, goal checks every 200 iterations; restarted from 4,400 |
| 6,000 | Plateau at 4.7–4.95 m/s | Skate-practice lane raised to 4.5–6.5 m/s (it had been below the robot's own top speed), full-stick lane 5 % → 10 %. **Did not help** |
| 11,200 | No checkpoint had beaten 4,400 in 6,600 iterations | Stride-length fix (20.4); restarted from 4,400 |
| 4,400 → 11,000 | With 10 kg, 4,400 fell on 10 cm curbs and box fields; training obstacles capped at ~6 cm; turns at speed limited to 3 m/s² | Obstacles 4–14 cm, training turn limit 4 m/s²; restarted from 11,000 (20.7) |

Other lessons from this run:
- Every resume resets terrain to level 0, which gives a false early speed peak. Judge a resume only once terrain has climbed back.
- Power cuts can leave the newest `params/deploy_model_N.yaml` empty. Check it before exporting.
- On this workstation the GPU throttles from heat (92–97 °C), so iterations take 11–13 s. That is heat, not code.

### 20.3 Diagnosing the ~5 m/s plateau

All 70 flat-ground goal rollouts (iterations 0–11,000) were analysed:
- Above ~3.2 m/s every checkpoint drives its **calves at 94–105 % of their no-load speed**, with the front calf on its hard stop. Thighs stay at 20–40 % with 0 % saturation, and the wheels sit on their torque-speed limit 90 % of the time. The feet lift only 4–8 cm: a short, fast calf shuffle, not a stride.
- **Speed tracks the rear-thigh stroke amplitude** (correlation 0.77). The fastest checkpoints (4,200 and 4,400) have the biggest rear-thigh swing and the slowest cadence (4.5 Hz). Later checkpoints moved work to the front thighs, stepped faster (5.4 Hz) and got slower.
- In the training log, forward-speed rewards summed to about +1.5, against +7 for turning, sideways and low-speed tracking. Stroke rewards were nearly zero, while penalties that grow with longer strides summed to about −1.8.
- The speed cap sat at 6.0 m/s while the robot reached 5. With the command that far above measured speed, the leash flattens the forward-speed reward.

This is the same calf-driven pattern that stalled earlier runs near 5 m/s. A calf-overspeed penalty on its own had already been tried and cut speed, and this run already has one (−2 above 90 %), which the policy exceeds anyway.

### 20.4 The stride-length fix (restart from 4,400 at 2026-11-16 21:02, commit `a3ffe63`)

1. **Air-time reward** (`stride_air_time`, legged_gym feet air time) raised from 0.4 to 1.0. Longer flight per stride means a longer stroke.
2. **Vertical-bounce penalty** (`lin_vel_z`) eased ×0.4 above a 5.5 m/s command (ramp from 4.0). A flight stride moves the body up and down.
3. **Speed cap tied to measured speed.** The goal watcher writes `cap_ceiling.txt`: best flat top speed of the run folder's last 3 checks + 0.5 m/s, rounded to 0.25. Training reads it through `XT_CAP_CEILING_FILE`, and the curriculum never lets `cap_x` exceed it. It started at 5.50.
4. **Best model saved automatically.** After every goal check, a checkpoint with no falls, the push survived and both turning ratios ≥ 0.9 that has the highest mean of its 0 kg and 10 kg top speeds is copied (export + raw checkpoint + `best.json`) to `logs/him_rsl_rl/mjlab/cg/highspeed/best_goal/`. The current best (4,400) is committed in `models/cg_best/`.
5. Tests: `tests/test_cg_speed_fix.py` (9 tests).

### 20.5 The test-tool noise bug (found 2026-11-16)

**Symptom:** in `scripts/live_mujoco_dr.py` and in ultimate_test's `Terrain.py`, the CG models stalled near 0 m/s at a 7 m/s command or kept switching gait erratically, while the plain `sim2sim` viewer gave 5.08 m/s.

**Search:** switching off one randomisation component at a time showed that sensor noise alone caused it. Payload, friction, motor gains, encoder bias, delay and mass did not.

**Cause:** `scripts/_ps_dr.py::apply_obs_noise_and_bias` read the `deploy.yaml` noise values as if they applied after scaling. mjlab's `ObservationManager` adds the noise to the **raw** value first (func → noise → clip → scale). So the trained noise is gyro ±0.2 rad/s and joint velocity ±0.5 rad/s, but the tool added ±0.8 and ±10 rad/s: 4× and 20× too much. `Terrain.py` at gamma 1.0 applies half of that, which is still 2× and 10×.

**Fix:** `_ps_dr.py` now uses ±0.2 rad/s and ±0.5 rad/s, on both branches (`000e3c6` on `privileged_predictor`, `ccda4c6` on `ultimate_test`).

| Policy (flat, 7 m/s command, PS randomisation) | Old noise | Old noise ×0.5 | Old noise ×0.25 | Fixed noise |
|---|---|---|---|---|
| CG 4,400 | −0.10 m/s | 0.11 m/s | 5.10 m/s | **5.21 m/s** (5.26 extreme, 4.90 with 10 kg) |
| CG 4,200 | −0.13 m/s | −0.07 m/s | 3.12 m/s | — |
| Run-14 10,100 (6-frame MLP) | 4.89 m/s | 5.54 m/s | — | 5.81 m/s with no noise |

The CG models are fine under their real training noise. They do collapse outright beyond about 5× it, while the older MLP only slows down; the likely reason is that their physics wrapper and predictor use joint velocity directly.

**Problems that turned out to be this bug, not the model:**
- "Stops galloping when obstacles arrive and never restarts until a yaw command." Dense 10 cm obstacle field from 20 m to 40 m with a 10 kg corner payload: under the old noise, 4,400 and 11,000 never galloped at all (1.7–3.0 m/s). With the fixed noise they hold 4.4–4.9 m/s through the field and after it. A yaw command was simply a big enough disturbance to kick the robot into a stride.
- "The latest model turns less than 4,200." With correct sensing, 11,000 tracks 0.75 rad/s at 4 m/s, against 0.63 for 4,200. At speed every export caps the turn rate at 3/|vx| rad/s, so no model turns faster than about 0.6 rad/s at 5 m/s.

**Second tool trap:** `Terrain.py` ignores `--model`. It reads the model only as a positional argument, otherwise it silently loads that branch's `submission/final.pt`:
```bash
cd /home/robotics/xterra_ultimate_test && python scripts/Terrain.py <path/to/final.pt> --gamma 1.0
```

### 20.6 The submission: iteration 4,400 with safe clamps (2026-11-16)

`submission/` holds iteration 4,400 (`2026-11-15_22-42-58_cg_scratch/model_4400.pt`), the fastest checkpoint by the goal checks (5.07 m/s at 0 kg, 4.68–4.84 at 10 kg). Export:

```bash
python scripts/export_cg.py <run>/model_4400.pt --out submission --vx-min -3 --vx-max 6.5 --vy-max 0.5 --wz-max 2.0 --ax 3.0 --ax-down 3.0
```

| `final.pt` wrapper | Setting | Why |
|---|---|---|
| Forward clamp | −3.0 … +6.5 m/s | Requested range. Reverse was trained to −2; −3 was tested with 10 kg (−3.02 m/s, no fall) |
| Forward rise / fall | 3 / 3 m/s² | 95 % of falls in the head-on sweep came from stopping; 3 m/s² stops gave about 0 falls. A stop from 6.5 m/s takes 2.2 s |
| Lateral clamp | ±0.5 m/s | The trained range |
| Turn-rate clamp | `min(2.0, max(0.3, 3.0 / |vx|))` | 2 rad/s spot turn tested; 3 m/s² lateral is below the 4.0 m/s² static tipping limit with 10 kg at the corner |
| Heading hold | heading error into the wheel slots, gain 2.0, ±0.5 rad | As trained |

MuJoCo results are in `submission/MODEL_CARD.md`. All pass, including hard stops with a 10 kg corner payload at fall limits of 3, 4 and 6 m/s². One weakness was found:

| 10 kg at the (+7, ±7, +14) cm corner; full-width 10 cm curbs and a dense box field; commands 3 and 6 m/s | Falls | Top speed 0 / 10 kg |
|---|---|---|
| 4,400 | 3 of 6 valid runs | 5.07 / 4.84 |
| 9,600 | 1 of 8 | 4.90 / 4.75 |
| 11,000 | 0 of 8 | 4.97 / 4.44 |

4,400 is the fastest but the least robust over obstacles with payload. The later checkpoints trained longer on rough terrain.

**Update (2026-11-16 21:50): the submission is now iteration 11,000** (`2026-11-16_05-31-08_cg_scratch/model_11000.pt`), with the same clamps and the same export command (`model_11000.pt`). It is about as fast with no payload (4.97 vs 5.07 m/s goal check) and did not fall in any of 12 obstacle runs with a 10 kg corner payload. Its MuJoCo safety matrix (hard stops, −3 m/s reverse, turns at speed, 4 rad/s spot command, lateral, curbs and box field at 3 and 6 m/s) is in `submission/MODEL_CARD.md`. Lateral tracking is also better: 0.40 m/s of the 0.5 m/s clamp with 10 kg, against 0.09 for 4,400. `models/cg_best/` still holds 4,400, the best by the flat-speed score.

To make `main` exactly this branch while keeping both histories (as was done for this submission):

```bash
git checkout main && git pull origin main
git merge --no-ff --no-commit privileged_predictor
git read-tree -u --reset privileged_predictor
git commit -m "Merge privileged_predictor into main (branch content wins)"
git diff --stat privileged_predictor main     # must print nothing
git push origin main
```

### 20.7 Obstacles and turning fix (restart from 11,000 at 2026-11-16 21:18)

- **Why obstacles:** obstacle height scales with the terrain row (2–10 cm over rows 0–19). The row-10 ceiling added at 5,000 therefore capped training obstacles at about 6 cm, while the problem statement scores about 10 cm. `CgCfg.obstacle_height_range` = 4–14 cm raises only the obstacle column: about 9–10 cm at row 10, while rough ground and slopes stay as they were.
- **Why turning:** the command generator caps turns at `yaw_lat_accel / |vx|` (3 m/s²: 0.46 rad/s at 6.5 m/s). `CgCfg.yaw_lat_accel_train` = 4 m/s² in training only. The lean and tip-margin terms guard against rollover. The deploy clamp stays at 3 m/s² until MuJoCo checks with payload show the faster turns are safe.
- **Why 11,000:** it was the most robust checkpoint (0 of 8 falls above) and as fast as 4,400 with no payload. The stride fix of 20.4 stays on.
- Launch: `RESUME=1 LOAD_RUN=2026-11-16_05-31-08_cg_scratch LOAD_CKPT=model_11000.pt ./train_model.sh` (run folder `2026-11-16_21-18-51_cg_scratch`, to 20,000).
- The best-model score (20.4) still uses flat speed only. Check obstacle robustness by hand before submitting a new best:

```bash
python scripts/live_mujoco_dr.py --model <final.pt> --terrain steps --no-endless-obstacles --payload-kg 10 --payload-offset 0.07 0.07 0.14 --no-auto-dr --dr ps --cmd-stages 3:25
```

### 20.8 "It never starts galloping again after obstacles" in `Terrain.py` (investigated 2026-11-16)

**Report:** in ultimate_test's `Terrain.py` at gamma 1.0 with a 10 m/s command, the robot slows to a roll among obstacles and never gallops again unless a yaw command is given.

**Method:** `Terrain.py` was run off-screen with scripted keys and a 50 Hz log (speed, pose, joint speeds, obstacles in a 1.2 m × 3 m corridor ahead): 4 model/clamp variants, then one factor switched off at a time (2 seeds each), then all obstacles removed at 20 s.

| Finding | Evidence |
|---|---|
| **The obstacles never end at gamma 1.0.** `Terrain.py` streams them endlessly ahead | The 3 m corridor ahead holds an obstacle 92–98 % of the time |
| In a continuous field the policy rolls at about 3 m/s, a mix of strides and rolling | Mean 2.7–3.6 m/s; rolling (1.5–3.3 m/s) 27–55 % of the time. No single factor fixes it: noise, wheel friction, payload, pushes, a lower command (4.5 m/s), or a command leashed to measured speed |
| **When the obstacles end, it gallops again within seconds**, with everything else on (rough ground, 10 kg corner, wheel μ 0.25–0.95, pushes, noise) | 11,000: 3.0–3.8 m/s among obstacles → 3.9–4.9 in the first 5 s after → 4.8–5.1 m/s after 25 s. 4,400: 4.2–4.8 m/s |
| **Why a yaw command "restarts" it:** `Terrain.py`'s own heading hold. Any yaw key re-anchors the held heading to where the robot points | After an obstacle knocks the robot off course, the hold commands a large turn (heading error up to 180°). With heading error > 30° the speed was 0.9–2.2 m/s. A yaw key clears the error, the turn command drops, and the robot speeds up |
| **Real problem found: falls in dense fields with the corner payload** | Over 60 s at gamma 1.0, 11,000 fell in 2 of 4 runs and 1 of 4 runs; 4,400 in 1 of 4. Always while among obstacles |

**Conclusion:** the policy's recovery after obstacles works. The test never leaves the obstacle field, and its heading hold slows the robot after a big knock. The action items are the fall rate in dense 10 cm fields with 10 kg at the corner, which the 4–14 cm obstacle training of 20.7 targets, and giving `Terrain.py` clear stretches so it measures recovery at all.

The harness used is reproducible: `Terrain.main()` with `mujoco.viewer.launch_passive` and the key reader replaced by fakes, `time.sleep` disabled, and `mujoco.mj_step` wrapped to log every 40 substeps.

### 20.8a Goal checks now score the shipped clamp (2026-11-17)

At 11,800 and 12,000 the goal check dropped to 4.01 and 3.40 m/s and looked like a collapse. The check commanded 10 m/s on an export with the forward clamp opened to 10. That is ~4.5 m/s above the trained cap (5.45), far out of distribution. At in-range commands the same checkpoints were fine:

| Checkpoint | 6.5 m/s cmd (0 / 10 kg) | 7.0 m/s (0 / 10 kg) | 10 m/s (0 / 10 kg) |
|---|---|---|---|
| 11,600 | 5.82 / 5.01 | **6.22** / 5.04 | 5.28 / 4.67 |
| 12,000 | 5.56 / 4.94 | 5.54 / 4.85 | 3.45 / 3.13 |

`scripts/cg_goal_probe.py` now exports every checkpoint exactly like the submission (vx −3…7.0, vy ±0.5, wz min(2, 3/|vx|), rise/fall 3 m/s², heading hold). The 7.0 clamp sits just above the 6.8 m/s goal. Re-scored on that basis: 11,000 5.35 / 4.87, 11,200 5.79 / 5.10, 11,400 5.77 / 5.07, **11,600 6.20 / 5.06** (new best, the fastest of the project), 11,800 5.55 / 4.99, 12,000 5.53 / 4.92. Scores from before this change are not comparable; `best_goal/best.json` was reset to the new basis, and the cap ceiling is now 6.75 m/s. On the 10 kg corner-payload curbs at 6 m/s, 11,600 still fell in 2 of 5 seeds, so it is not the submission yet.

### 20.8b The speed gate was blind once terrain hit its ceiling (fix at 12,200, restart from 11,600 on 2026-11-17 01:20)

**Symptom:** on the 7.0 m/s goal check, top speed slid 6.20 (11,600) → 5.55 → 5.53 → 5.46 (12,200) over three checks. The 10 kg speed held at 4.9–5.0, and there were no falls.

**Cause:** the forward speed cap was frozen at **5.45 m/s** from 11,200 on, although the ceiling was 6.75 and the robot reached 6.2. The gate that lets the cap grow only counts envs on terrain rows ≤ `gate_max_terrain_row` (9), but the terrain ceiling is row 10. Once terrain reached it (mean 9.8, flat column 9.9), the envs doing well were all on row 10 and excluded. The gate then saw only the demoted, struggling envs: top-band error 1.18–1.35 against a 5.0 m/s target, too high to expand. With most training commands held at ≤ 5.45 m/s, the top speed drifted down to that value.

| Iteration | cap_x | Top-band error | Terrain mean | Goal check 0 kg |
|---|---|---|---|---|
| 11,000–11,200 | 5.36 → 5.45 | 0.94 | 2.0 → 6.0 | 5.35 → 5.79 |
| 11,600 | 5.45 | 1.35 | 9.4 | 6.20 |
| 12,200 | 5.45 | 1.18 | 9.8 | 5.46 |

**Fix:** `CgCfg.gate_max_terrain_row = 10`, so the gate counts every row the terrain curriculum can reach (obstacles and drops stay excluded). `tests/test_cg_speed_fix.py` checks gate row ≥ terrain ceiling. Restarted from 11,600 as `2026-11-17_01-20-23_cg_scratch`. Watch `Curriculum/twofold/cap_x`: it should rise toward the 6.75 ceiling once terrain climbs back.

**General lesson:** any gate that filters by terrain row must include every row the terrain curriculum can reach. Otherwise, the better the policy gets, the more biased the gate becomes.

### 20.8c Speed gate judges tracking on flat ground (2nd fix at 12,200, restart from 11,600 on 2026-11-17 03:27)

After 20.8b the cap rose once (5.45 → 5.65) and froze again once terrain passed about level 5. Goal checks: 11,800 5.68 / 5.08, 12,000 5.44 / 5.11, 12,200 5.63 / 5.11. The 10 kg speed improved, but flat top speed sat at the cap again.

**Cause:** the gate now saw every row, but it averaged tracking over rough ground and slopes with up to 12 kg payloads, 250 N pushes and wheel μ down to 0.15. Under those conditions the top-band error stayed at 1.0–1.2 m/s against a 5.2 m/s target, about 20 % against a 17 % threshold, so the cap could not expand. Top speed again converged to the cap.

**Fix:** `TwoFoldCurriculumCfg.gate_track_terrains` (new, default `None` = unchanged), set by `CgCfg.gate_track_terrains = ("flat",)`. The tracking errors that decide expansion now come from the flat column only. The fall rate still counts flat, rough and slopes, and the MuJoCo ceiling (best goal speed + 0.5 m/s) still bounds the cap. Code: `_gate_track_mask` in `mdp/twofold_curriculum.py`; test `GateTrackMaskTest`. Restarted from 11,600 (`2026-11-17_01-20-23` copy, the best by score) as `2026-11-17_03-27-08_cg_scratch`.

### 20.8d Gate threshold 17 % → 20 % (3rd fix at 12,200, restart from 11,600 on 2026-11-17 05:21)

With flat-only tracking (20.8c) the cap rose 5.65 → 5.85, then stalled again once terrain passed level 9. Goal checks: 11,800 5.53 / 5.01, 12,000 5.63 / 5.10, 12,200 5.43 / 5.08. Even on flat ground the training robots carry up to 12 kg, wheel μ down to 0.15 and pushes, so the top-band error settled at 17.5–18 % against the 17 % threshold. `CgCfg.x_up_rel` = 0.20. An older run (10b) showed 0.20 can let the cap race ahead of the robot; here the MuJoCo ceiling (best goal speed + 0.5 m/s, now 6.75) bounds it.

**Check noise:** three copies of 11,600 (the original and two re-saves one update after a resume) scored 6.20, 6.17 and 5.71 m/s at 0 kg, and 5.06–5.12 at 10 kg. Judge the no-payload number over several checks. The 10 kg number is the steadier one.

**Obstacles:** on 10 cm curbs with 10 kg at the corner, 11,600 and 12,200 both fell in 2 of 5 runs at 6 m/s (seeds 31 and 34) and in no run at 3 m/s. Neither is ready to replace the 11,000 submission.

Run folder `2026-11-17_05-21-17_cg_scratch`.

### 20.9 Rules this run taught us

- Before trusting a live tester, compare it with the plain `sim2sim` driver with no randomisation. If they disagree, switch randomisation components off one at a time.
- Read noise and scale order from the training library, not from the field names in `deploy.yaml`.
- Choose the best model by MuJoCo goal checks, not by the runner's `best/` folder. That folder picked 9,200, which scored only 3.23 m/s.
- Restart from the best checkpoint, not the latest, when a change does not help.
- Check that a test loaded the model you meant: the first log lines print its path and history length.
- A test that never leaves the obstacle field cannot show recovery after obstacles. Check how the test streams its obstacles before calling it a policy bug.
- When you cap the terrain rows, move every row filter (speed gate, logs) with it.
- Score checkpoints at the commands you ship. A command far above the trained cap tests out-of-distribution behaviour, not speed.
- Test obstacles **with** the 10 kg corner payload. Without payload every checkpoint crossed the 10 cm curbs; with it the fastest one fell.
- A terrain ceiling also caps obstacle height. Check what a row limit does to every sub-terrain, not only to the one you are worried about.

## 21. Every reward term in the CG task, as trained on `gallop_experiment` (2026-11-23)

This is the complete list of the **66 reward terms and 7 termination rules** in the task
`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, exactly as the last `gallop_experiment` run
(resumed from 37,000) built it. It is meant for picking terms by hand for a fresh start.

### 21.1 How to read it

- **What the robot gets each step:** for every term, `weight × value × step_dt` (step_dt = 0.02 s), summed over the
  terms. A positive weight is a reward and a negative weight a penalty. In the tables, the "value" column is what
  the function returns before the weight.
- **Where a term is built:** the task is assembled in
  [`highspeed_twofold_env_cfg.py`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_twofold_env_cfg.py)
  by a chain of `apply_*` functions:
  - Phase1 / TwoFold / Skate base;
  - `apply_finetune10` (Skate10);
  - `apply_predictor10`;
  - `apply_cg`;
  - `apply_gallop`.

  Most weights live in the dataclasses in
  [`twofold_curriculum_cfg.py`](xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py):
  `CommonFixesCfg`, `SkateCfg`, `Finetune10Cfg`, `FreshStartCfg` and `CgCfg`.
- **Switching a term off:** set its weight to 0, or `cfg.rewards.pop("<name>")` in the `apply_*` function that adds it.
- **Printing the live list** (name, weight, function, file:line), CPU only:

  ```bash
  CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -c "
  import inspect
  from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_scratch_env_cfg as f
  for k, v in f().rewards.items():
      print(k, v.weight, v.func.__name__, inspect.getsourcefile(v.func), inspect.getsourcelines(v.func)[1])"
  ```

- **Gating helpers** that many terms multiply by:
  - **`speed_gate_scale`** ([common_fix_rewards.py:48](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L48)):
    `1 - relax * clamp((|cmd_vx| - gate_lo) / (gate_hi - gate_lo), 0, 1)`. It **relaxes** a penalty at high forward
    commands, where leg strokes are wanted.
  - **`agility_scale`** ([skate_rewards.py:326](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L326)):
    `1 - relax * clamp(|cmd_vy|/vy_ref + |cmd_wz|/wz_ref, 0, 1)`. It relaxes leg-motion penalties under sideways and
    turn commands. The wheels cannot steer, so sideways motion needs steps.
  - **The gallop ramp** (`_ramp` in [gallop_terms.py](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py)): the
    gallop penalties are multiplied by a factor that goes 0 → 1 over `CgCfg.gallop_ramp_iters`.
- **CG quantities:** the CG terms read the true simulator state (CG height including the payload, wheel forces,
  friction) from `cg_state` in [cg_terms.py](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py). Each is computed once
  per step.

All paths below are under `xterra_loco/mjlab/tasks/velocity/mdp/` unless noted.

### 21.2 Velocity and command tracking (20 terms, the "go where you are told" rewards)

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `track_lin_vel_x` | +1.0 | `track_lin_vel_x_percmd_exp`, [rewards.py:402](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L402) | `exp(-(cmd_x - v_x)^2 / std^2)`, `std = clip(0.25 \|cmd_x\|, 0.1, 2.5)` | Main forward tracking. The kernel widens with the command because a fixed 0.25 width gives zero gradient once the speed cap reaches 5 m/s. |
| `track_lin_vel_x_lin` | +0.3 | `track_lin_vel_x_lin_percmd`, [common_fix_rewards.py:261](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L261) | `clamp(1 - \|e_x\| / s, 0, 1)`, `s = max(scale_min, \|cmd_x\| + offset)` | Linear slope at any error. The exp kernel is flat far from the target, and slow commands were overshot (1.9 m/s at a 0.5 m/s command). |
| `track_lin_vel_x_filtered` | +0.5 | `track_lin_vel_x_filtered`, [skate_rewards.py:537](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L537) | Forward tracking on a low-pass speed `v_f = 0.9 v_f + 0.1 v` | Stroke gaits oscillate within a stride. Without the filter, every stroke is punished (from roller-skating AMP-PPO). |
| `track_lin_vel_y_lin` | +1.2 | `track_lin_vel_y_lin`, [rewards.py:733](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L733) | `clamp(1 - \|cmd_y - v_y\| / 2.5, 0, 1)` | Sideways tracking with a constant slope. Sized to the narrow lateral range. |
| `track_lin_vel_y` | +1.5 | `track_lin_vel_y_percmd_exp`, [rewards.py:430](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L430) | `exp(-(cmd_y - v_y)^2 / std^2)`, `std = clip(0.4 \|cmd_y\|, 0.3, 0.5)` | Precise sideways tracking. Kept tight so sideways drift at speed is not free. |
| `track_avg_lin_vel_xy` | +0.5 | `track_avg_lin_vel_xy_percmd_exp_segmented`, [common_fix_rewards.py:207](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L207) | Same exp kernel on a 1 s average of the xy velocity. The average resets only when a new command is drawn. | Pays the mean speed of a stride gait. The original reset the average every step under ramped commands. |
| `track_ang_vel_z` | +1.5 | `track_ang_vel_z_percmd_exp`, [rewards.py:351](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L351) | `exp(-(cmd_wz - w_z)^2 / std^2)`, `std = clip(0.4 \|cmd_wz\|, 0.3, 0.8)` | Yaw-rate tracking, with its own width in rad/s. Using the m/s width here was a units bug. |
| `track_ang_vel_z_lin` | +3.0 | `track_ang_vel_z_lin`, [common_fix_rewards.py:243](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L243) | `clamp(1 - \|cmd_wz - w_z\| / 1.0, 0, 1)` | Constant yaw gradient. With only the narrow exp kernel the robot did not turn at all; this took turning to ±0.98 rad/s at a ±1 command. |
| `low_speed_precision` | +0.5 | `low_speed_precision`, [skate_rewards.py:612](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L612) | `exp(-(\|e_xy\| / 0.15)^2)` for commands up to 3 m/s | The wide kernels let the robot run 14 % slow at 1–3 m/s. A narrow kernel pays for exact slow tracking. |
| `low_speed_linear` | +4.0 | `low_speed_linear`, [skate_rewards.py:637](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L637) | `clamp(1 - \|e_xy\| / width, 0, 1)`, `width = max(1.0, 0.3 \|cmd\|)`, at every speed | Every 0.1 m/s of shortfall costs the same. Run 7 settled about 13 % slow at every command between 1 and 5 m/s. |
| `speed_beyond_rolling` | +2.0 | `speed_beyond_rolling`, [skate_rewards.py:589](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L589) | For commands above 3.2 m/s: `clamp((v_x - 3.2) / (cmd - 3.2), 0, 1)` | Dense credit for each m/s above the wheel rolling speed. There the exp kernel is nearly flat (4.8 → 5.0 m/s earned almost nothing). Nothing is paid past the command. |
| `directional_progress` | +1.0 | `directional_progress_segmented`, [common_fix_rewards.py:136](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L136) | World-frame distance gained along the command direction (high-water mark per command segment), at most \|cmd\| per second | Pays real progress, not just instantaneous velocity. Capped so overspeeding at a slow command earns nothing. |
| `off_direction` | −0.5 | `off_direction_penalty`, [go2_parity_rewards.py:1188](xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L1188) | World-frame horizontal speed NOT along the command (0.1 m/s dead zone) | `directional_progress` never punishes going backwards. Runs were turning around and walking away for free. |
| `com_forward_progress` | +2.0 | `com_forward_progress`, [finetune10.py:262](xterra_loco/mjlab/tasks/velocity/mdp/finetune10.py#L262) | Whole robot + payload COM velocity along the command / \|cmd\|, capped at (1 + slack) \|cmd\| | Pays the true COM speed. A trunk that surges with each stroke while the legs lag earns nothing extra. |
| `com_off_direction` | −0.5 | `com_off_direction`, [finetune10.py:277](xterra_loco/mjlab/tasks/velocity/mdp/finetune10.py#L277) | \|COM velocity perpendicular to the command\| (m/s) | COM counterpart of `off_direction`. |
| `segment_position_goal` | +2.0 | `segment_position_goal`, [skate_rewards.py:269](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L269) | `(1/T_r) / (1 + (\|e\|/1.0)^2)` during the last 2 s of each command segment, where `e` = distance to the goal (the command integrated in the world frame since the segment began) | Position goal (Chamorro 2402.06143). Rewards actually arriving, so lost time must be made up. |
| `position_progress` | +0.5 | `position_progress`, [skate_rewards.py:284](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L284) | `(\|e\|_prev - \|e\|) / dt`, clipped to ±2 | Potential-based shaping toward the same goal on every step. It does not change which policy is optimal. |
| `position_stall` | −1.0 | `position_stall`, [skate_rewards.py:304](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L304) | 1 while motion is commanded, the robot is almost stopped and it is more than 0.5 m behind its goal | Stops the "stand still and collect the alive bonus" solution. |
| `straight_line_bias` | +4.0 | `straight_line_bias`, [skate_rewards.py:863](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L863) | `exp(-(wz_f/σ)^2 - (vy_f/σ)^2)` on straight commands above 2.5–3.5 m/s, with yaw rate and sideways speed low-passed over 0.5 s | Steady yaw bias is what becomes drift (0.1 rad/s turns the robot 69° in 12 s), and an offset payload makes it worse. Run 14. |
| `heading_hold` | −5.0 | `heading_hold_all`, [finetune10.py:219](xterra_loco/mjlab/tasks/velocity/mdp/finetune10.py#L219) | `min(\|heading - heading_ref\|, 0.5)` rad, ref = segment-start heading + integrated commanded yaw. Gated by command size (0.1–0.5). | Heading error at any speed and in spot turns. It pairs with the deploy wrapper, which feeds the heading error into the wheel slots. |

### 21.3 Body stability and posture (10 terms)

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `alive` | +0.5 | `is_alive`, site-packages `mjlab/envs/mdp/rewards.py:22` | 1 every step not terminated | Small survival bonus. |
| `fall` | −250 | `is_terminated`, site-packages `mjlab/envs/mdp/rewards.py:27` | 1 on a termination that is not a timeout (every rule in 21.9) | The big cost of falling; it makes every termination rule a hard constraint. |
| `lin_vel_z` | −2.0 | `lin_vel_z_speed_relaxed`, [cg_terms.py:357](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L357) | `v_z^2` (clamped at 1 m/s), × (1 − 0.6 ramp) for forward commands 4.0 → 5.5 m/s | Stops bouncing. Eased at high commands (fix at 11,000) because a longer flight stride moves the body up and down. |
| `ang_vel_xy` | −0.05 | `ang_vel_xy_speed_scaled`, [skate_rewards.py:523](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L523) | `w_x^2 + w_y^2`, scaled 1 → 3 as the command goes 2 → 5 m/s | Roll and pitch rates; wobble at speed costs more. |
| `flat_orientation` | −2.5 | `orientation_lean_ramped`, [cg_terms.py:337](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L337) (→ `orientation_command_lean`, [finetune10.py:189](xterra_loco/mjlab/tasks/velocity/mdp/finetune10.py#L189)) | `(g_x - sin(pitch_cmd))^2 + (g_y - target(roll))^2`, where the roll target includes an inward lean ≈ `k·v·w_z/g` (k 0.6 → 0.9, at most 0.30 rad) | Keeps the body level, but leaning INTO turns like a bicycle, so fast turns do not roll it over. |
| `base_height` | −15.0 | `base_height_speed_gated`, [cg_terms.py:346](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L346) (→ `base_height_command`, [rewards.py:605](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L605)) | `(h_base - target)^2` (error clamped at 0.3 m), target = nominal 0.44 m + base-pose command; × (1 − 0.7) above a 1–3 m/s command | Holds ride height. Eased at speed so the CG band sets the height there. |
| `joint_pos_penalty` | −0.5 | `joint_pos_penalty_agility`, [skate_rewards.py:363](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L363) (→ `joint_pos_penalty`, [rewards.py:1364](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1364)) | `‖q − q_default‖` on the **hips only** (`CgCfg.hips_only_posture`); × 15 while standing; relaxed by `speed_gate_scale(2.5–3.4, 0.8)` and `agility_scale(0.7)` | Pulls hips to default. Thigh and calf were freed for strokes, which is why the 10 kg standing stance sagged. `thigh_calf_hold` (21.8) was added for that. |
| `joint_deviation_hip` | −0.4 | `joint_deviation_speed_gated`, [skate_rewards.py:347](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L347) | `Σ\|q_hip − q_hip_default\|` (L1), relaxed by `speed_gate_scale(2.5–3.4, 0.5)` × `agility_scale(0.8)` | Keeps the hips (abduction) near zero; relaxed for sidesteps and turns. |
| `stand_still` | −0.5 | `stand_still`, [go2_parity_rewards.py:641](xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L641) | `Σ\|q − q_default\|` when the command is still, the body is still and upright | Default pose at rest (go2 parity). |
| `no_command_motion` | −0.005 | `no_command_base_velocity`, [rewards.py:68](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L68) | At zero command: `‖v_xy‖^2 + w_z^2 + Σ wheel speed^2` (clamped) | Nothing else pins a wheeled robot to a dead stop; the exp kernels still pay a slow creep. |

### 21.4 Smoothness and energy (7 terms)

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `joint_torques` | −2e-5 | `joint_torques_l2`, [go2_parity_rewards.py:157](xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L157) | `Σ τ^2` | Effort regulariser (go2 parity). |
| `action_rate` | −0.06 | `action_rate_speed_relaxed`, [skate_rewards.py:844](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L844) | `Σ (a_t − a_{t−1})^2` on the 12 leg actions, × (1 − 0.6 ramp) for commands 4.0 → 5.5 m/s | Smooth leg targets. Eased at speed because a fast stroke needs fast targets (run 13). |
| `smoothness` | −0.03 | `smoothness_speed_relaxed`, [skate_rewards.py:856](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L856) | `Σ (a_t − 2a_{t−1} + a_{t−2})^2` (jerk) on the leg actions, same easing | Kills buzzing and jitter (jerk, not rate, catches back-and-forth). |
| `wheel_action_rate` | −0.0075 | `action_rate_l2_term`, [rewards.py:1270](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1270) | Action rate on the 4 wheel actions only | Much lighter than the legs' (2506.05516): a leg-weight rate penalty fights wheel speed tracking, and none at all lets the wheel std run away. |
| `wheel_action_smoothness` | −0.00375 | `smoothness_term`, [rewards.py:1294](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1294) | Jerk on the 4 wheel actions | Same reason, for jitter. |
| `cost_of_transport` | −0.4 | `cost_of_transport_phased`, [skate_rewards.py:417](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L417) (→ [common_fix_rewards.py:282](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L282)) | `Σ\|τ q̇\| / (m g max(\|v_xy\|, 0.5))`, clipped at 3; × a phase factor that dips to 0.3 while the speed cap is 3.0–3.4 m/s (skating being learned), and for skate-lane envs | The judged efficiency metric, per metre rather than per second (a per-second power penalty fights speed). |
| `ground_reaction_force_moving` | −2e-5 | `grf_when_moving_speed_gated`, [common_fix_rewards.py:86](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L86) (→ `ground_reaction_force_when_moving`, [rewards.py:1508](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1508)) | While moving: `Σ max(0, \|F_i\| − 100 N)^2` (excess clamped at 150); relaxed 50 % above 2.5–3.4 m/s | Prices wheel OVERLOAD (stomping), not load. Raw `\|F\|^2` was a constant. |

### 21.5 Wheel contact and gait shape (10 terms)

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `wheel_air_dwell` | −1.0 | `wheel_air_dwell_speed_gated`, [common_fix_rewards.py:61](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L61) (→ `wheel_air_dwell`, [rewards.py:1399](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1399)) | Mean over wheels of `clamp((air_time − 0.01)/0.04, 0, 1)`; relaxed by sideways/yaw commands, by stalls, and 90 % above 2.5–3.4 m/s | A wheeled robot should keep its wheels down (catches a wheel held 1 mm up). Relaxed where steps are needed: at speed, sideways, and to get unstuck. |
| `wheel_contact_cycles` | −0.005 | `wheel_touchdown_rate_agility`, [skate_rewards.py:383](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L383) (→ `wheel_touchdown_rate`, [rewards.py:1476](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py#L1476)) | Touchdowns per second, summed over wheels; relaxed at speed (90 %) and for sideways/yaw (80 %) | Closes the micro-hop loophole in `wheel_air_dwell` (hops shorter than its grace window). |
| `soft_landing` | −0.006 (was −0.002 before gallop) | `soft_landing`, [go2_parity_rewards.py:733](xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py#L733) | At each wheel's first contact: peak contact force over the substeps (clamped at 500 N), while moving | Impact force at touchdown. Tripled on `gallop_experiment` as the alternative to tucking the front wheels under the CG. |
| `touchdown_slip` | −0.02 | `touchdown_slip`, [skate_rewards.py:455](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L455) | At touchdown after ≥ 0.05 s of air: `min(\|v_axle,x − ω r\|, 3) / dt`, ramped in over 2 → 3 m/s commands | A wheel should land already rolling at ground speed; a skidding landing wastes speed and scrubs. |
| `leg_utility_swing` | +0.5 | `leg_utility_swing`, [skate_rewards.py:149](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L149) | Per leg, from a "utility" ellipse around the default axle position (Bjelonic 2010.06322): airborne → `clamp((0.25 − u)/0.25, −1, 1)`; grounded and dragged past reach → `−clamp(−u, 0, 1)` | Lift a leg only when it is near the edge of its reach, then put it back. That gives purposeful steps instead of random hops. |
| `neighbor_swing` | −0.5 | `neighbor_swing`, [skate_rewards.py:200](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L200) | Number of neighbouring leg pairs (front pair, rear pair, same side) airborne together (0–4) | Bjelonic's rule: two neighbouring legs in the air is unstable. |
| `diagonal_stroke` | +0.4 | `diagonal_stroke`, [skate_rewards.py:179](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L179) | 1 when exactly one diagonal pair (FL+RR or FR+RL) is airborne; ramped in over 3.0 → 3.6 m/s commands | Pays the stable trot pair, so the stroke/recover cycle is found sooner. Weight 0.2 → 0.4 at 3,200. |
| `stance_leg_push` | +0.6 | `stance_leg_push`, [skate_rewards.py:209](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L209) | Mean over grounded legs of rearward axle speed vs the body (clipped at 2 m/s, normalised), only on wheels spinning at 34–40 rad/s and commands > 1 m/s | Past 40 rad/s the wheel cannot push harder; only sweeping the leg back adds speed. Weight 0.3 → 0.6 at 3,200. |
| `coordinated_stroke` | +5.0 | `coordinated_stroke`, [skate_rewards.py:796](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L796) | Mean over grounded legs of `clamp(−v_x, 0, 3.5)/3.5 · exp(−(v_z/0.8)^2)`, where v = axle velocity from the joints alone (body rotation removed); gated on command 3.4 → 4.0 and body speed 3.2 → 3.8 m/s | A flat, rearward hub sweep: the actual thrust stroke above rolling speed, with thigh and knee working together. Run 12 rework of `stance_leg_push`. |
| `stride_air_time` | +1.0 | `stride_air_time`, [skate_rewards.py:496](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L496) | At touchdown: `clamp(t_air − 0.1, 0, 0.3) / dt`, summed over wheels; ramped in over 3.0 → 3.6 m/s | Feet air-time (legged_gym). Longer flight means a longer stroke; speed tracked stroke amplitude in the 11,000 plateau analysis. Weight 0.4 → 1.0 at 11,000. |

### 21.6 Safety limits and leg geometry (8 terms)

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `self_collision` | −1.0 | `self_collision_count`, [common_fix_rewards.py:301](xterra_loco/mjlab/tasks/velocity/mdp/common_fix_rewards.py#L301) | Number of leg bodies touching another robot body | Self-collision is counted in scoring. |
| `self_collision_barrier` | −2.0 | `self_collision_barrier`, [cg_terms.py:314](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L314) | Over lower-leg segments (knee → wheel centre): `((d_min − d)/0.03)^2` (clamped), `d_min` 0.19 m for same-side pairs and 0.10 m for cross pairs | Prices near-contact before it happens (replaced `self_collision_proximity`). Legs may come close; only almost touching costs. |
| `stance_width` | −1.0 | `stance_width`, [skate_rewards.py:567](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L567) | For the front and rear wheel pairs: `clamp((0.22 − w)/0.05, 0, 1) + clamp((w − 0.55)/0.05, 0, 1)`, w = left − right axle y (default 0.395 m) | Run 3: with the hip penalty relaxed at speed, left and right legs closed in until the robot rolled over. |
| `knee_clearance` | −3.0 | `knee_clearance`, [finetune10.py:164](xterra_loco/mjlab/tasks/velocity/mdp/finetune10.py#L164) | Over knees: `(clamp(0.12 − c, 0, 0.12)/0.12)^2`, c = knee (+3 cm offset) height above terrain | Knees near the ground at speed. A knee touching also ends the episode (21.9). Radius 0.08 → 0.12 m during the CG run. |
| `joint_stop_proximity` | −5.0 | `joint_stop_proximity`, [skate_rewards.py:666](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L666) | `Σ relu(0.1 − distance to the nearer hard stop)` (rad) | Run 7 calves sat on their straight-leg stop 12–20 % of the time. Limits are unchanged; only the last 0.1 rad costs. |
| `hip_thigh_overspeed` | −2.0 | `joint_speed_over_no_load`, [skate_rewards.py:685](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L685) | `Σ relu(\|q̇\| / 19.03 − 0.9)` on hip and thigh | Asking a DC motor for more than its no-load speed means the ground is dragging the joint (no torque left). |
| `calf_overspeed` | −2.0 | `joint_speed_over_no_load`, [skate_rewards.py:685](xterra_loco/mjlab/tasks/velocity/mdp/skate_rewards.py#L685) | Same, calves: `/ 9.516` | Calves reached 102–127 % of no-load speed in run 7; the stroke should come from the thigh. |
| `hip_excess` | −2.0 | `hip_excess`, [cg_terms.py:329](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L329) | `Σ ((\|q_hip\| − 0.419)/0.1)^2`, clipped at 4 per hip | The action clip limits only the hip TARGET. Under turns and pushes the actual hip swung out to 0.73 rad. |

### 21.7 CG terms (6 terms; CG_IMPLEMENTATION_PLAN.md section 6)

`h` is the true CG height (robot + payload) above the wheel-contact ground. The band `h_lo < h < h_safe(v)` comes
from `cg_band/current.json`: `h_lo` = 0.28 m, `h_safe` ≈ 0.48–0.51 m depending on speed.

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `cg_band_inside` | +0.5 | `cg_band_inside`, [cg_terms.py:270](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L270) | 1 while `h_lo < h < h_safe(v)` (smooth 1 cm edges), while moving | Keep the CG in the measured safe band. |
| `cg_band_violation` | −1.0 | `cg_band_violation`, [cg_terms.py:277](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L277) | Above the band: `((h − h_safe)/(h_limit − h_safe))^2`. Below `h_lo`: `low_scale · ((h_lo − h)/0.05)^2`, with `low_scale` 4, eased to `fast_low_scale` (1) above 3.6–4.4 m/s. | Too high: easy to tip. Too low: knees near the ground (CG 0.26 m at speed in the scratch run). |
| `tip_margin_lateral` | −3.0 | `tip_margin_lateral`, [cg_terms.py:288](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L288) | `((r_lat − 0.5)/0.5)^2`, `r_lat = \|v_x w_z\| · h / (g · d_out)`, d_out = CG-to-outer-wheel distance; 1 = on the edge of rolling over | Rollover margin in turns. |
| `tip_margin_longitudinal` | −1.5 | `tip_margin_longitudinal`, [cg_terms.py:294](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L294) | Same with `r_lon = \|a_x\| · h / (g · d_front/rear)` | Pitch-over margin when braking or accelerating hard. |
| `load_transfer` | −1.0 | `load_transfer`, [cg_terms.py:300](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L300) | `(\|LTR\| − 0.6)/0.4`, LTR = (left − right normal load) / total, with ≥ 3 wheels down or turning | Warns before a side unloads completely (precursor of tipping). |
| `friction_use` | −0.5 | `friction_use`, [cg_terms.py:307](xterra_loco/mjlab/tasks/velocity/mdp/cg_terms.py#L307) | Over wheels in contact: `(u − 0.8)/0.2`, `u = \|F_tangential\| / (μ_wheel F_n + 1)`, μ per wheel | Near the friction limit a wheel is about to slip. Per-wheel μ since 4,500 (uneven grip test). |

### 21.8 Terms added on `gallop_experiment` (5 terms; [gallop_terms.py](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py), settings in `CgCfg`'s gallop section)

All five are multiplied by the gallop ramp (0 → 1 over `gallop_ramp_iters`, starting at `gallop_ramp_start`).

| Term | Weight | Function, file:line | What it calculates | Why it was added |
|---|---|---|---|---|
| `thigh_calf_hold` | −0.5 | `thigh_calf_hold`, [gallop_terms.py:76](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py#L76) | `Σ min(((q − q_default)/0.08)^2, 4)` over the thigh and calf joints, while the command is < 0.15 or in the first 0.4 s of an episode | Request 1 (stable initial stance): 34,900 with 10 kg at zero command sagged to a front knee height of 0.198 m (default 0.241). |
| `base_height_standing` | −0.5 | `base_height_standing`, [gallop_terms.py:89](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py#L89) | `min(((0.44 − h_base)/0.03)^2, 4)`, below the target only, same standing gate | Request 1: base sagged to 0.384 m. |
| `wheel_fore_aft_range` | −0.6 (−1.0 → −0.25 → −0.6 during the run) | `wheel_fore_aft_range`, [gallop_terms.py:133](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py#L133) | Per wheel, distance of (wheel x − hip x, base frame) outside its window — front [−0.06, +0.15] m, rear [−0.20, +0.04] m — as `min((out/0.05)^2, 4)` | Request 3: at 6 m/s the front wheels ran 0.20 m behind the front hips, under the CG. |
| `wheelbase_min` | −0.6 | `wheelbase_min`, [gallop_terms.py:145](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py#L145) | Per side (FL–RL, FR–RR): `((0.43 − d)/0.05)^2` for front-to-rear wheel distance d < 0.43 m (default 0.537) | Request 3: the wheelbase shrank to 0.23 m. |
| `touchdown_impact` | −0.5 | `touchdown_impact`, [gallop_terms.py:157](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py#L157) | At each wheel's first contact: `(max(0, downward wheel speed − 0.3), clipped at 3)^2` | Request 3, the alternative impact fix: land softly with the knee giving way instead of tucking the legs back. |

**Lesson from the run:** at full strength the placement penalties (up to 8 per step) outweighed all the
forward-tracking rewards (about 1.5 per step at speed), and top speed fell from 6 to about 4.3 m/s. Weight these
against the speed terms when you pick them.

### 21.9 Termination rules (these end the episode, and `fall` charges −250)

| Rule | Function, file | Fires when |
|---|---|---|
| `time_out` | mjlab `time_out` | Episode length reached (not a fall, no penalty) |
| `base_contact` | mjlab `illegal_contact` | Trunk touches the ground (> 1 N) |
| `knee_contact` | mjlab `illegal_contact` | A knee touches the ground (> 1 N) |
| `fell_over` | mjlab `bad_orientation` | Tilt > 70° (1.222 rad), the scoring fall |
| `bad_root_state` | xTerra `terminations.py` | Angular velocity > 20 rad/s or linear > 14 m/s (blown-up sim) |
| `nonfinite_obs` | [nan_guard.py](xterra_loco/mjlab/tasks/velocity/mdp/nan_guard.py) | A NaN or Inf observation (reset as a timeout so one NaN does not kill the run) |
| `cg_below_floor` | `cg_below_floor`, [gallop_terms.py](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py) | True CG < 0.28 − 0.03 m for 3 steps in a row, ignoring a push and the 0.3 s after it (request 2: the CG floor holds everywhere) |

### 21.10 Not rewards but they shape what is learned

- **Pushes:** `omni_push_impulse` in [gallop_terms.py](xterra_loco/mjlab/tasks/velocity/mdp/gallop_terms.py).
  - **Where:** the trunk at a random point, or any hip, thigh or calf link.
  - **Direction:** horizontal or anywhere on the sphere.
  - **Duration:** a 0.1 s impulse or a 0.3–1 s shove.
  - **Strength and frequency:** 150–300 N at full robustness, every 2.5–6 s.
  - The older trunk-only horizontal push is `horizontal_push_impulse` in
    [disturbances.py](xterra_loco/mjlab/tasks/velocity/mdp/disturbances.py).
- **CG lower bound 0.28 m:** clipped in `CgBand` ([`rl/cg_physics.py`](xterra_loco/mjlab/rl/cg_physics.py), `H_LO_FLOOR`)
  and in `cg_state` (`H_LO_MIN`).
- **Curriculum:** the speed cap, robustness level rho (payload COM, push force, friction) and terrain rows come from
  the TwoFold curriculum ([twofold_curriculum.py](xterra_loco/mjlab/tasks/velocity/mdp/twofold_curriculum.py)), with
  commands from [twofold_commands.py](xterra_loco/mjlab/tasks/velocity/mdp/twofold_commands.py).
