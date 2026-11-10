# DHAV-Hy High-Speed Locomotion: Implementation Guide

**Branch:** `test/2_fold/gait` (runs 1-22 on `test/sub1_robust`) · **Team:** 8914 · **Written:** 8 November 2026 · **Updated for run 23 setup (11 November 2026)**

This guide is kept up to date as training moves on. Rebuild the PDF from the Markdown source with `scripts/build_guide_pdf.sh`.

This document explains everything we built for the xTerra DHAV-Hy high-speed challenge on this branch. It covers what the robot is, how it learns, every reward term, the curriculum, what happened in each training run and what we learned from it, how to monitor and evaluate a run, and how to debug and improve it.

It is written for someone who has never seen this codebase and does not already know reinforcement learning. Every technical word is explained the first time it appears, and again in the glossary at the end (section 17). If a sentence still feels unclear, the glossary is the place to look.

---

## Contents

1. How to read this document
2. The challenge in plain words
3. The robot and the physics that shape everything
4. Reinforcement learning, explained from zero
5. Our training setup
6. What the robot sees and what it controls (the policy and its memory)
7. The curriculum: what the robot is asked to do, and when
8. Domain randomisation: training for a world we cannot predict
9. The reward function, term by term
10. The story of runs 1 to 23: what happened and what we changed
11. Results so far
12. How to monitor a training run
13. How to evaluate a policy (xTerra's tools and ours)
14. Debugging guide: symptom, cause, fix
15. How to improve from here
16. Submission checklist and open flags
17. Glossary
18. File structure: every important file, explained
19. Saving and sharing your work: commit and push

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
2. **The policy's input and output sizes are fixed.** The policy reads exactly 360 numbers and outputs exactly 16 numbers, in a fixed order (section 6). Changing this breaks the contract with xTerra's deployment code.
3. **Submissions follow the docs exactly** (section 16).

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

## 4. Reinforcement learning, explained from zero

### The basic idea

**Reinforcement learning (RL)** is a way of teaching a computer program by trial and error. The program (called the **agent**) tries actions, gets a score for each one (called the **reward**), and slowly changes itself to get more reward in future.

For us:

- the **agent** is the robot controller;
- an **action** is a set of 16 motor commands, sent 50 times per second;
- an **observation** is what the controller senses (joint angles, body rotation and so on) before choosing an action;
- the **reward** is a number we compute every step that says "how good was that" (for example: positive for going at the commanded speed, negative for falling);
- an **episode** is one attempt: the robot starts, runs for up to 14 seconds (or until it falls), then is reset.

### The policy

The **policy** is the decision maker. It is a **neural network**: a large mathematical function with hundreds of thousands of adjustable numbers called **weights** (or **parameters**). It takes an observation in and produces an action out. Training means adjusting the weights so the actions earn more reward.

During training the policy does not output one exact action. It outputs an average action plus some random variation, called **exploration noise**. The noise makes the robot try slightly different things so it can discover better ones. The size of the noise is measured by its **standard deviation (std)**. A healthy training run slowly reduces the noise as the policy becomes confident. On the real robot the noise is switched off and only the average action is used.

### PPO: the training algorithm

We use **PPO (Proximal Policy Optimization)**, the standard algorithm for training robot locomotion. In plain words, one PPO **iteration** does this:

1. **Collect experience.** 4,096 simulated robots run the current policy for 24 steps each (about half a second of robot time). That gives 98,304 examples of "in this situation I did this and got this reward".
2. **Judge each action.** A second neural network, the **critic** (or **value function**), estimates how much future reward each situation is worth. Comparing what actually happened with what the critic expected tells us whether each action was better or worse than usual. This difference is called the **advantage**.
3. **Update the policy.** Change the policy's weights so it makes better-than-usual actions more likely and worse-than-usual actions less likely. PPO deliberately keeps each change small ("proximal" means "nearby"), because big changes can wreck a policy that was working.
4. **Update the critic** so its predictions get more accurate.

Then it repeats. A run is thousands of iterations. Each iteration takes about 6 seconds on our GPU, so 1,000 iterations is roughly 1 hour 45 minutes.

### Actor and critic

The policy is also called the **actor** (it acts). The critic only helps during training and is thrown away afterwards. The critic is allowed to see extra information that the real robot cannot sense, such as the exact ground height around the feet and the body's true velocity. This is called **privileged information**, and this setup is called an **asymmetric actor-critic**. It helps the critic judge actions better, which helps the actor learn, while the actor itself only uses information the real robot has.

### Important training settings

| Setting | Our value | Plain meaning |
|---|---|---|
| Learning rate | starts at 0.001, adjusted automatically | How big a step each update takes. "Adaptive" means it shrinks when updates change the policy too much (measured by **KL divergence**, a number for "how different is the new policy from the old one", target 0.01) |
| Discount (gamma) | 0.99 | How much the policy cares about future reward versus immediate reward. 0.99 means it looks ahead roughly 100 steps (2 seconds) |
| GAE lambda | 0.95 | A smoothing setting for how advantages are computed. Standard value |
| Clip | 0.2 | PPO's limit on how much one update may change the action probabilities |
| Epochs, mini-batches | 5, 8 | Each batch of experience is reused 5 times, split into 8 pieces |
| Entropy coefficient | 0.0025 (skate task) | A small bonus for keeping exploration noise high. Too high and the noise grows forever (we saw this; section 10). Too low and the policy stops exploring |
| Exploration noise cap | std ≤ 2.0 | A hard limit on noise, so wheels cannot get absurdly random commands |

### Checkpoints

Every 100 iterations the training saves a **checkpoint**: a file `model_N.pt` containing the policy's and critic's weights at iteration N. Next to it, `params/deploy_model_N.yaml` records the exact settings the policy was trained with. Checkpoints let us go back to any point in training, compare points, and pick the best one for submission.

---

## 5. Our training setup

### Software stack

- **MuJoCo** is the physics simulator (it computes how the robot moves under forces).
- **MuJoCo-Warp** runs thousands of MuJoCo simulations in parallel on the GPU.
- **mjlab** is the framework that organises the simulation into "environments" with observations, actions, rewards, resets, commands and curricula.
- **rsl_rl** provides the PPO implementation.

The training entry point is the shell script `scripts/train_hs_dhav1w.sh`, which calls `scripts/mjlab/train.py`, which builds the task and runs PPO through our runner class `XTerraOnPolicyRunner` (in `xterra_loco/mjlab/rl/runner.py`).

### The task we train

Our task is registered as **`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`**. It is built in three layers:

1. **Phase1** (`phase1_env_cfg.py` + `phase1_highspeed_env_cfg.py`): xTerra's starter task: the robot, its sensors, observations, actions, the base reward set, payload randomisation and terrain.
2. **TwoFold** (`highspeed_twofold_env_cfg.py`): our "two-fold curriculum" plus a set of environment fixes (section 7).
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

## 6. What the robot sees and what it controls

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

## 7. The curriculum: what the robot is asked to do, and when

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

The ground is split into a grid of terrain tiles of increasing difficulty (rows 0 to 19): flat, random rough ground (up to 10 cm), pyramid slopes up to 20°, inverted slopes, discrete obstacles (2–10 cm) and small drops (0.1–0.3 m). A robot is promoted to a harder row when it covers about 80 % of the distance its commands asked for without falling, and demoted when it falls or covers less than half. While the speed lock is active, robots may not go past row 5. We added this after run 1 showed that a terrain ramp and a robustness ramp at the same time overwhelmed the policy (section 10).

---

## 8. Domain randomisation: training for a world we cannot predict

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
| Terrain | see section 7 | uneven ground and obstacles |
| Soft ground (run 20) | wheel contact time constant 0.02 to 0.08 s | football field |
| Grass drag (run 21) | rolling coefficient 0.02 to 0.06; 60 % of episodes on hard ground | football field; published grass values are about 0.05 to 0.08 |

`RobustMarginCfg` in `twofold_curriculum_cfg.py` sets how far these go at full level. `WIDE_MARGIN` holds limits past the problem statement (COM ±10 cm and +18 cm, 12 cm obstacles) for a later run.

We do **not** randomise motor strength or PD gains: those are given physical characterisations (rule 1), and the PS says not to focus on unit-to-unit differences.

**Payload resampling:** the payload mass and COM are re-drawn for the whole fleet every 4–6 seconds, so the policy experiences a payload changing under it.

**Radio commands (runs 20 and 21):** 20 % of episodes start with an instant full-stick command. Also, 15 % of command segments jump with no ramp or leash, and 8 % of fast robots have the stick released to zero.

---

## 9. The reward function, term by term

*Weights in this section describe each term when it was introduced, and some have changed since. Appendix A has the current values.*

The reward is the sum of many **terms**. Each term measures one thing and is multiplied by a **weight**. Positive weights reward something; negative weights penalise it. mjlab multiplies every term by the time step (0.02 s), so a weight is effectively "reward per second". Appendix A lists every term with its exact current weight.

A useful mental picture: the **positive terms** say what we want (go at the commanded speed, stay alive, stroke with the legs when needed); the **negative terms** say what we do not want (falling, wobbling, jerky motors, wasted energy, legs too close together). Balancing them is most of the craft.

### 9.1 How the main tracking rewards work (kernels)

Most "do what the operator asked" terms use a **kernel**: a function that turns an error into a reward. Two kinds:

- **Exponential kernel:** `reward = exp(−(error / width)²)`. It gives 1 for zero error and falls smoothly towards 0 as the error grows. The **width** sets how forgiving it is. If the width is too small, a big error gives almost exactly 0, and then improving a little gives no extra reward either; the robot gets **no gradient** (no hint of which direction is better) and never learns. This happened to sideways and turning (section 10, run 5).
- **Linear kernel:** `reward = max(0, 1 − error / scale)`. It falls in a straight line, so every bit of improvement always helps, even when far from the target.

We use both: the exponential one to reward precision near the target, and the linear one to give a steady pull from far away.

### 9.2 Following the command (tracking)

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

### 9.3 Speed beyond rolling

| Term | Weight | What it rewards, and why |
|---|---|---|
| `speed_beyond_rolling` | +2.0 | **New in run 4; doubled from 1.0 in run 6.** For commands above 3.4 m/s: `clamp((speed − 3.2) / (command − 3.2), 0, 1)`. It gives steady, linear credit for every m/s gained above rolling speed, up to the command and no further. At 5.8 m/s commands the exponential tracking kernel is nearly flat between 4.8 and 5.0 m/s, so pushing from 4.8 to 5.0 earned almost nothing; this term fixes that. It does not care which gait produces the speed. Run 6 doubled its weight to pull harder past 5 m/s. |

### 9.4 Skating and gait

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

### 9.5 Chamorro's position goal

The policy's input is a velocity command (fixed by the contract), so we build a position goal from it: the commanded velocity, added up over the current 7-second segment, gives "where you should be by now".

| Term | Weight | What it rewards, and why |
|---|---|---|
| `segment_position_goal` | +2.0 | In the last 2 seconds of each segment: `(1/2) / (1 + distance to goal²)`. Being where the command says by the end of the segment. |
| `position_progress` | +0.5 | Every step: how much closer to the goal you got since the last step. Rewards catching up immediately. It is a "potential-based" term, meaning it gives earlier feedback without changing which behaviour is ultimately best. |
| `position_stall` | −1.0 | Penalises being nearly stopped (under 0.1 m/s) while more than 0.5 m behind the goal and a moving command is active. Chamorro's stall penalty: discourages giving up in front of an obstacle. |

### 9.6 Posture, stability and safety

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

### 9.7 Wheels on the ground

| Term | Weight | What it penalises, and why |
|---|---|---|
| `wheel_air_dwell` | −1.0 | A wheel staying in the air for more than about 0.05 s. Keeps all four wheels down when rolling is enough. Relaxed when it should not apply: by up to 90 % at forward commands above 2.5–3.4 m/s (strokes need air time), by up to 80 % under sideways and turning commands (sidestepping needs it; widened in run 5), and by 85 % when stalled in front of an obstacle (to allow stepping up). |
| `wheel_contact_cycles` | −0.005 | Wheels touching down too often (bouncing on and off). Relaxed at forward speed. **Run 6:** also relaxed by up to 80 % under sideways and turning commands, since sidestepping lifts and replants wheels. |
| `soft_landing` | −0.002 | Hard impacts when a wheel lands. |
| `ground_reaction_force_moving` | −0.00002 | Excessive ground force while moving (pounding). Relaxed at speed. |

**How the run-6 sideways relaxation is measured.** For each robot, "agility" = `|sideways command| / 0.4 + |turn command| / 2.0`, capped at 1. A penalty relaxed by R % is multiplied by `1 − R/100 × agility`. Going straight or standing still gives agility 0, so those penalties keep their full strength exactly where the stable standing pose and efficient rolling matter.

### 9.8 Smoothness and energy

| Term | Weight | What it penalises, and why |
|---|---|---|
| `action_rate` | −0.06 | Leg commands changing a lot from one step to the next (jerky motion). |
| `smoothness` | −0.03 | Leg commands changing direction rapidly (jitter). |
| `wheel_action_rate`, `wheel_action_smoothness` | −0.0075, −0.00375 | The same for wheel commands. |
| `joint_torques` | −0.00002 | Large motor torques in general. |
| `cost_of_transport` | −0.4 × a speed-dependent factor | Energy spent per metre: `sum over joints of |torque × joint speed| / (mass × gravity × speed)`, with the speed floored at 0.5 m/s and the result capped at 3. This is the PS's CoT measure. **Until run 5** the factor followed the global speed cap: 1.0 up to a 3.0 m/s cap, 0.3 at 3.4, back to 1.0 at 5.0. Once the cap reached 6 m/s that put the full price on every high-speed command and taxed the leg strokes needed past 5 m/s. **From run 6** the factor follows each robot's own forward command: 1.0 up to 3.5 m/s, easing linearly to 0.3 at 4.5 m/s and above. Low and mid speeds stay fully efficiency-driven. Skate-practice robots always use the low factor. |

The smoothness weights are 0.75 × the starter values. In run 2 we halved them, which made exploration noise grow fastest (section 10), so run 3 restored them part of the way.

---

## 10. The story of runs 1 to 23: what happened and what we changed

This section is the "lab notebook". It explains why the code looks the way it does. All iteration numbers are PPO iterations.

### Before run 1: choosing the network

We ran MLP, GRU and LSTM actors for 300 iterations each from the same start (section 6) and chose the LSTM. The choice was close; MLP would also have been reasonable.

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
  - hip deviation, leg pose, wheel touchdown and the negative part of leg utility relaxed by up to 80 / 70 / 80 / 80 % in proportion to the sideways and turning command (section 9.7);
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

### Run 15: stairs, more thrust, left-right symmetry

**Stairs.** Earlier runs never trained on stairs: the terrains were flat, rough, slopes, 10 cm obstacles and drops. That is why stair runs fell. Run 15 adds an ascending-stairs column (steps from 3 to 12 cm, about 12 % of the robots). Commands on that column are limited to −1 to 1.5 m/s forward and ±0.5 m/s sideways, because the policy cannot see the steps and has to feel them. The stairs column is excluded from the speed gates, so it cannot hold the speed cap back.

**More thrust.** `coordinated_stroke` weight 5 → 7, with rear legs counting 1.5 times (their thighs were doing less work). `stride_air_time` now fades out between 4.5 and 5.5 m/s commands, so that above that speed flight no longer earns anything and wheels are pushed to stay on the ground.

**Left-right symmetry.** A small *mirror loss* (coefficient 0.02): the policy is asked to act as the left-right mirror of itself when given a mirrored input, so the gait stops favouring one side. That targets drift and uneven turning. Full mirror *data augmentation* is deliberately not used: it collapsed a warm-started run on `main` (84 % falls), because it assumes the policy is already nearly symmetric.

**The 10 cm obstacle requirement.** The problem statement asks for stable high speed on flat and uneven ground with obstacles up to about 10 cm. A 10 cm obstacle is taller than the 8.6 cm wheel radius, so a wheel cannot roll over it and the leg must lift. xTerra's evaluator has no obstacle test, so we built one: a row of 10 cm kerbs every 6 m across the path, at commands from 1 to 5.5 m/s.

| 10 cm kerbs | Iteration 10,100 (on `main`) | Iteration 9,900 |
|---|---|---|
| No payload | 0 falls in 5 | 0 falls in 5 |
| 12 kg, COM +7/−7/+14 cm, friction 0.6 | 0 falls in 5 | 2 falls in 5 (2 and 4 m/s) |

The worst body tilt for 10,100 was about 30°, against the 70° fall limit. There was no push during the crossings, so this is evidence and not proof.

**Training cost of the stairs.** Adding the stairs column dropped training from about 15,800 to 6,650 steps per second, because stairs are built from many box shapes, and GPU memory rose to 15.2 of 16 GB. An iteration now takes about 14 s instead of 6 s.

**Viewing without touching the submission.** `scripts/view_best.sh` now runs its own simulator copy in `scripts/dev/` (raw LSTM checkpoints, keyboard, wheel friction, payload COM offsets). The official `scripts/sim2sim_mujoco_dhav1w.py` and `scripts/_scene_load.py` stay identical to `main`.

**Charts after a resume.** Speed and motor charts have one point per checked checkpoint, so a new run shows nothing until it has two. Earlier values are copied into a new run's `_speedprobe` and `_motorprobe` folders so that the curves are continuous.

**Run 15 outcome.** Stairs were removed after 200 iterations (run 15b kept the thrust and mirror changes without them), because the rules name about 10 cm obstacles and stairs cut training speed by more than half.

### Run 16: the overnight plan

**What limits speed now (iteration 10,500, 7 m/s command).** Average tangential force from all wheels together is about 27 N. The wheels on the ground spin at 34–37 rad/s, where the motors still give 2.4–3.6 N·m (28–41 N each), but no wheel touches the ground for 51 % of the time, and each wheel is down only 13–25 % of the time. Top speed is set by thrust *time*, not by the motors alone. The knees are at 105–108 % of their no-load speed, so faster strokes have to come from the thighs.

**What recent papers say (2024 onward).**

| Paper | Key point | Use here |
|---|---|---|
| Tao et al. 2026, arXiv 2609.13289 (quadruped sprinting, 11.65 m/s outdoors) | Adaptive command scheduling, with next command within ±1 m/s of the current speed, beat uniform sampling (12.4 vs 11.0 m/s in sim) and fixed-acceleration schedules (collapsed). A second training stage adds regularisation at high speed. Too much randomisation limits the top speed | Leash share 75 % → 90 %. Low friction end 0.15 → 0.25. Hip-mirror penalty from their stage 2 |
| Mittal et al. 2024, arXiv 2403.04359 (symmetry) | Data augmentation gave the most symmetric policies; a mirror loss alone is weaker, and its weight is task-dependent | Kept the mirror loss, since augmentation collapsed a resumed run on `main` |
| Chane-Sane et al. 2024, arXiv 2403.18765 (CaT) | Constraints as stochastic terminations gave near-zero joint-limit violations | Not used yet: needs changes inside PPO. A candidate if the knee limits stay a problem |
| Lee et al. 2024, arXiv 2405.01792 / Science Robotics | Wheeled-legged ANYmal: 5.0 m/s on flat ground, on a 6.3 m/s hardware limit | Context: our 5.78 m/s in simulation is already beyond that reported speed |
| Sun et al. 2025, arXiv 2510.09980 (ATRos) | Wheeled-legged energy-efficient locomotion with a learned state predictor | Idea for later: an estimator for body speed |
| Wang et al. 2026, arXiv 2603.18408 (quadruped skating) | Passive wheels; wheel toe angle gives thrust through side friction | Not applicable: our wheels have no steering joint |

**Changes in run 16.** Resumed from run 14's iteration 10,500, to 15,500 (about 8–10 hours), with run 15's changes (`coordinated_stroke` 7.0, rear legs ×1.5, airtime fading above 4.5–5.5 m/s, mirror loss 0.02), no stairs, and:

- **Hip mirror** (`abad_mirror`, weight −2): on fast straight runs the left and right hip angles should mirror each other. At 7 m/s the rear hips sat at −0.23 and +0.09 rad.
- **Leash share 75 % → 90 %.**
- **Friction low end 0.15 → 0.25.** A football field is not ice, and very slippery worlds cost top speed.

**Automatic tests.** `scripts/overnight_watch.sh` runs by itself, independent of any Claude session. Every 200 iterations it runs the speed, motor, sideways and turning checks. Every 400 iterations it also runs `scripts/robust_probe.py`: 12 fixed randomised worlds at 5.5 and 6.5 m/s (10–12 kg, COM offsets, friction 0.3–1.2, 250 N push) and 10 cm kerbs at 2, 4 and 5.5 m/s with a 12 kg offset payload. Results go to `analysis/overnight_log.md` and TensorBoard section 6. A checkpoint is saved to `best_balanced/` only if it passes those tests with no falls. Before this, randomisation was always on in training, but the regular checks measured only the undisturbed robot.

Baseline for comparison, iteration 10,100 on `main`: 0 falls of 12 randomised runs, 0 falls of 3 kerb runs, 17 m mean sideways drift, worst tilt 28°.

**Run 16 outcome (stopped at 14,040).** Top speed stayed at 5.36–5.63 m/s from 10,800 on, below the 5.74 it started from. The extra stroke rewards raised wheel-down time (no wheel down fell from 51 % to 29 % of the time, and forward force from 27 to 34 N), but speed did not follow, so more contact on its own was not the answer. The mirror loss and hip-mirror penalty brought no measurable drift gain. Kerb falls appeared in 5 of 9 tests. Accuracy improved.

### Run 17: a high-speed stage from the fastest checkpoint

**Start point.** Tested with xTerra's evaluator at commands up to 7 m/s: iteration 10,500 reached 5.83 m/s (12,800: 5.55; 11,400: 5.71). So run 17 resumes from 10,500.

**Changes** (all effects are limited to high forward commands):
- **Undoing what did not help:** `coordinated_stroke` back to 5.0, rear legs back to 1×, airtime fade off, mirror loss off, hip mirror off.
- **Speed limited on hard terrain** (TransCurriculum, arXiv 2603.14156, ties speed, terrain and randomisation together). The top command falls with the terrain row: full cap to row 6, falling to 4 m/s by row 15. The flat column keeps the full cap. Before, most of the fleet practised top speed on rough rows it could not reach; average terrain row had climbed to 12.8.
- **A high-speed stage** (idea from Tao et al. 2026, arXiv 2609.13289, who use a separate stage for high speed). Above 4.5–5.5 m/s commands, `neighbor_swing`, `soft_landing`, `joint_pos_penalty` and `base_height` are eased by 60–80 %.
- **Stronger pull to go fast:** `speed_beyond_rolling` 2 → 5, and `track_lin_vel_x` doubled above 6.5 m/s commands.
- Kept from run 16: leash share 90 %, low friction end 0.25, automatic randomised and kerb tests.

Checks now run every 200 iterations to leave more CPU for training, and training runs at about 21,000 steps per second.

**Run 17 outcome (stopped at about 14,400).** The best was 5.81 m/s in xTerra's evaluator at iteration 11,200, level with run 14. At a 7 m/s command speed held better than in run 16, but kerb falls rose to 9 of 21 runs, and the 1 and 3 m/s commands reached only 0.32–0.93 and 2.36–2.71 m/s. We went back to iteration 10,100.

### Why top speed stopped at 5.9 m/s

Runs 15 to 17 changed rewards without gaining speed: the best stayed at 5.83 m/s, from run 14. So before run 18 we measured what iteration 10,100 physically does at a 7 m/s command, in the official simulator, with the first 6 s discarded.

| Measured at a 7 m/s command | Result |
|---|---|
| Cruise speed | 5.92 m/s with no payload, 5.66 at 5 kg, 5.36 at 10 kg, 5.23 at 12 kg with the COM 14 cm up |
| Where the speed comes from | about 3.3 m/s from the wheel rolling on the ground, about 2.6 m/s from the leg sweeping the wheel back |
| Front legs | wheels land 19 to 27 cm ahead of the hip; front thighs are on their torque-speed limit for 72 to 74 % of stance |
| Rear legs | wheels land at or just ahead of the hip and finish 22 to 26 cm behind it, so the knee does the pushing: rear calves are on their limit for 41 to 54 % of stance (60 to 89 % with 12 kg), rear thighs for 0 to 2 % |
| Left-right balance | stance is 91 ms FL and 106 ms RR, but 60 ms FR and 40 ms RL. One diagonal does most of the work |
| Stride | about 3.2 Hz, with the calves at 104 to 106 % of their no-load speed during the leg's return |
| Payload | each kilogram costs about 0.056 m/s and lowers the body about 5 mm (0.43 m with no payload, 0.37 m at 12 kg) |

**Why 9 m/s does not apply.** Adding the wheel's 3.44 m/s to the sweep a thigh gives at its no-load speed comes to around 9 m/s, but a motor at its no-load speed has no torque left. At 10 rad/s a thigh has about 20 N·m, and carrying 240 N with the wheel 19 cm ahead of the hip needs about 45 N·m. The README says leg limits rarely bind; above 5 m/s they do.

**Why more thrust rewards did not help.** At a steady speed the average forward force is zero, so more force on its own does not raise the speed. Run 16 raised wheel-down time and force without any speed gain. What has to grow is how fast the leg can sweep while it also carries the body.

**The leash flattened the speed reward.** The leash keeps the shown command at most 1 m/s above the measured speed. With a target more than 1 m/s away, the tracking error stays at 1 m/s however fast the robot goes. From 5.5 to 6.2 m/s at a 7.2 m/s target, the tracking terms pay 0.55 reward per m/s, against 3.35 without the leash. Raising the leash share to 90 % in run 16 made this worse, so it stays at 75 %.

**A physics-only gait search.** With no RL and the real motor curves and PD gains, a search over periodic joint-target gaits reached 5.76 m/s in the official simulator, held for 6 s. Moving the strokes 3 to 5 cm toward the hips gave 5.75 m/s against 5.63 for the same search time; moving them 8 to 10 cm gave about 5.0. Nothing tested so far has held 6 m/s, so 6+ m/s is an estimate and not a demonstrated result. A short-horizon predictive controller was also tried, and it only found plain rolling at 3.4 m/s.

### Run 18: spread the work across all four legs

- **Setup:** resumed from iteration 10,100 (run 14) on branch `test/knee_method`, for 1,100 iterations (about 2 hours). None of the run 15 to 17 reward changes are in this code.
- **`landing_window`** (new, weight −2): above 4.5–5.5 m/s commands, each real landing pays the distance a wheel lands outside its window. Front wheels should land at most 15 cm ahead of the hip, rear wheels at least 5 cm ahead of it.
- **`stance_balance`** (new, weight −2): on straight commands above 4.5–5.5 m/s, pays the left-right difference in ground time, for the front pair and the rear pair. Ground time is filtered over 1 s.
- **Speed rewards use the real target.** Once the robot is above 4.5–5.5 m/s and the target is above the shown command, `low_speed_linear` and `speed_beyond_rolling` score against the target. The policy still sees the leashed command, and the launch from standing is unchanged.
- **New test:** `scripts/gait_probe.py` measures cruise speed at 0 and 10 kg, landing position, stance time per leg and motor limits in the official simulator, every 400 iterations (TensorBoard section 8).
- **Physics, observations and actions are unchanged.**
- **Pass at the end of the run:** at least 6.05 m/s cruise with no payload, at least 0.9 and 2.75 m/s at 1 and 3 m/s commands, and 0 kerb and 0 randomised falls.
- **Next if it passes:** train top speed mostly at 8 to 12 kg (target: at least 5.8 m/s at 10 kg), then the knee-limit method. **If it fails:** a fading action prior built by mirroring the stronger diagonal (APEX, arXiv 2505.10022).

Baseline for comparison, iteration 10,100: cruise 5.92 m/s (5.36 at 10 kg), commands 1 to 7 m/s reach 0.90, 1.93, 2.84, 3.90, 4.69, 5.55, 5.68 in the speed check, 0 falls of 12 randomised runs, 0 falls of 3 kerb runs.

**Run 18 outcome (finished at 11,199): failed its target.** The gait changed as intended, but cruise speed did not rise and kerb stability got slightly worse.

| Check | 10,100 | 10,400 | 10,800 | 11,199 | Target |
|---|---|---|---|---|---|
| Cruise, no payload (m/s) | 5.92 | 5.87 | 5.88 | **5.86** | at least 6.05 |
| Cruise, 10 kg (m/s) | 5.36 | 5.40 | 5.39 | 5.35 | |
| Speed at 1 m/s command | 0.90 | 0.90 | 0.96 | 0.92 | at least 0.9 |
| Speed at 3 m/s command | 2.84 | 2.89 | 2.83 | 2.97 | at least 2.75 |
| Speed at 5 m/s command | 4.69 | 4.93 | 4.87 | 4.92 | |
| 10 cm kerb falls (of 3) | 0 | 0 | 1 | **1** | 0 |
| Randomised falls (of 12) | 0 | 0 | 0 | 0 | 0 |
| Falls at top speed in training | 2.9 % | 4.4 % | 4.0 % | 4.0 % | |
| All falls in training | 4.4 % | 6.8 % | 10.3 % | 9.2 % | |
| Front / rear landing ahead of the hip (cm) | 19.6 / 3.1 | 16.8 / 5.8 | 17.1 / 6.3 | 16.4 / 7.1 | at most 15 / at least 5 |
| Stance FL / FR / RL / RR (ms) | 91 / 60 / 40 / 106 | 79 / 42 / 78 / 111 | 80 / 42 / 89 / 107 | 80 / 41 / 99 / 96 | |
| Front thigh torque-limited in stance | 73 % | 77 % | 72 % | 53 % | |
| Rear thigh torque-limited in stance | 1 % | 6 % | 26 % | 20 % | |
| Rear calf torque-limited in stance | 47 % | 43 % | 40 % | 36 % | |

The rear legs became even (99 and 96 ms) and the rear thighs began to work. Front thigh saturation fell from 73 % to 53 %, and accuracy at 3 and 5 m/s improved. But the front pair stayed uneven (FL 80 ms, FR 41 ms), front landings stopped at about 16 cm, and speed did not follow. Iteration 10,100 stays the best policy.

**What the run taught us about the setup.** Penalties say what to avoid, not how to go faster, and a policy this settled explores little. The balance penalty was also weak (about −0.04 against −0.29 for the landing penalty). Three changes went in together, so their separate effects are unknown.

### Run 19: how far can this gait go at all?

Nothing so far has shown that 6 m/s is reachable, so run 19 tests that directly on branch `test/gait_worthy`. It is an upper-bound test, not a submission candidate: nothing in it trains payload, rough ground or turning.

- **Setup:** resumed from iteration 10,100 for 2,000 iterations (to about 12,100), about 2 to 3 hours. Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-SpeedOnly`, built in `config/dhav1w/speed_only_env_cfg.py`.
- **World:** flat plane, wheel friction fixed at 0.8, no payload, no COM offset, no pushes, no encoder bias, no observation noise.
- **Commands:** every target is straight ahead at 6.5 to 7.5 m/s, with no leash, starting from standing.
- **Rewards:** only 21 terms stay, for speed, staying upright, holding course and smooth actions. `speed_beyond_rolling` is 5 instead of 2. All gait and posture terms are removed (stroke, base height, joint pose, landing, balance, cost of transport), so the policy can move however it likes.
- **Unchanged:** robot model, motor limits, PD gains, observations and actions, so any speed it reaches is physically valid. The entropy coefficient is also unchanged.
- **Checks:** speed, motor and gait tests every 100 iterations; randomised and kerb tests every 400.

| Cruise, no payload, by the end | Verdict |
|---|---|
| 6.2 m/s or more | The gait has room. Return to `test/knee_method` and work on reaching that speed with payload and robustness |
| 6.0 to 6.2 m/s | Some room, but not enough to count on with a 10 kg payload. A better gait is likely needed too |
| Under about 6.0 m/s | This gait is at its limit, unless the motor and gait numbers show the resumed policy simply could not explore far enough |

**Run 19 outcome (finished at 12,099): this gait is good for about 6.0 m/s.** It peaked at 6.04 m/s and settled at about 5.96, short of the 6.2 m/s that would show room to grow, and at the edge between "some room" and "at its limit".

| Iteration | 10,100 | 10,200 | 10,300 | 10,400 | 10,600 | 10,800 | 11,000 | 11,100 onward |
|---|---|---|---|---|---|---|---|---|
| Cruise, no payload (m/s) | 5.92 | 6.01 | **6.04** | 6.03 | 5.98 | 5.93 | 5.96 | launch fails |
| Cruise, 10 kg (m/s) | 5.36 | 5.56 | 5.59 | 5.61 | 5.66 | 5.66 | 5.66 | launch fails |
| Stance FL / FR (ms) | 91 / 60 | 82 / 41 | 71 / 43 | 63 / 44 | 56 / 43 | 40 / 44 | 41 / 43 | |
| Stance RL / RR (ms) | 40 / 106 | 69 / 103 | 78 / 84 | 79 / 83 | 83 / 83 | 91 / 81 | 83 / 77 | |
| Front / rear landing ahead of the hip (cm) | 19.6 / 3.1 | 16.8 / 5.6 | 14.9 / 6.3 | 15.2 / 6.7 | 13.6 / 7.2 | 13.9 / 8.3 | 13.0 / 8.6 | |
| Front thigh torque-limited in stance | 73 % | 83 % | 67 % | 70 % | 54 % | 61 % | 55 % | |
| Rear thigh torque-limited in stance | 1 % | 15 % | 43 % | 50 % | 47 % | 60 % | 61 % | |
| Rear calf torque-limited in stance | 47 % | 50 % | 42 % | 40 % | 31 % | 28 % | 29 % | |
| Randomised falls (of 12) | 0 | | | 0 | | 2 | | 8 at 11,200, 8 at 11,600, 7 at 12,000 |
| 10 cm kerb falls (of 3) | 0 | | | 0 | | 0 | | 1 at 11,200, 11,600 and 12,000 |
| Action noise | 0.49 | 0.42 | 0.36 | 0.32 | 0.27 | 0.24 | 0.22 | 0.21 falling to 0.17 |

**What it showed:**

- **The gait moved to where run 18 tried to push it, with no penalty asking for it.** Front wheels landed closer to the hips, rear thighs took on work, and stance became even left to right. Chasing speed alone produced this.
- **Balance and shared work did not add much speed.** Unloaded cruise rose only about 0.1 m/s and then eased back. Balance appears necessary, but it is not enough by itself.
- **The largest gain was under payload:** about +0.30 m/s at 10 kg, in a run with no payload training.
- **From 11,100 the launch failed.** Commanded 6 or 7 m/s from standing in the official simulator, the robot reads about 0 m/s with no wheels down 96 % of the time, so it appears to tip over at launch. At some checks this spread to 5 m/s commands. Training showed 0 % falls because commands ramp up there, while the simulator asks for full speed at once. Later checkpoints are therefore unusable, and cruise cannot be measured on them.
- **How sure this is:** strong evidence, not proof of a hard limit. Action noise fell from 0.42 to 0.17, so a resumed policy may have been unable to explore a different gait.
- **Best checkpoint for later use:** iteration 10,400 of `skate_v19_speedonly` (cruise 6.03 m/s, 5.61 at 10 kg, 0 randomised falls of 12, 0 kerb falls of 3). Its low-speed accuracy is poor (1 m/s command reaches 0.59) and sideways motion is lost, so it is a starting point and not a submission.

### Speeds under full randomisation

Both policies were tested at a 7 m/s command for 14 s in 42 worlds (30 flat, 12 uneven), with the first 6 s and 1.5 s after each push left out. Each world drew a payload of 10 to 12 kg, COM offsets up to ±7 cm in x and y and up to +14 cm in z, friction from 0.3 to 1.2, and one 250 N push for 0.1 s in a random direction. Worlds were the same for both.

| Forward speed (m/s) | 10,100 (on `main`) | Run 19, iteration 10,400 |
|---|---|---|
| Best | 5.37 | **5.64** |
| Worst | 4.17 | **5.40** |
| Average | 5.24 | 5.53 |
| Middle 80 % of worlds | 5.18 to 5.35 | 5.47 to 5.59 |
| Falls | 0 of 42 | 0 of 42 |
| Worst tilt (70° is a fall) | 17° | 19° |

10,100's slowest run (4.17 m/s) was at friction 0.35; its next slowest was 5.07 m/s. These results cover flat and uneven ground only. Kerbs are tested separately, and run 19's checkpoint has poor low-speed accuracy and little sideways motion.

### What 10 m/s would take

This is an estimate from the motor limits, not a test. Body speed is about the wheel's spin speed plus how fast the leg rotates about the hip and sweeps the wheel back. For 10 m/s:

| Needed | Amount | Available |
|---|---|---|
| Thigh speed during the push | about 15 rad/s | 19 rad/s at no load, so about 8 N·m is left at that speed |
| Rearward wheel sweep | about 5.3 m/s | about 2.6 m/s today; the knee's 9.5 rad/s limit keeps a flat sweep this fast within about ±9 cm of the hip |
| Time on the ground per push | about 34 ms | under 2 control decisions at 50 Hz |
| Force per leg during the push | about 500 N unloaded, about 700 N with 10 kg | needs the knee's full 80 N·m while it is moving, which it has only at standstill |

So 10 m/s does not fit these motors. A better gait might reach 6.5 to 7.5 m/s unloaded, which is a guess that nothing has yet demonstrated.

### Run 20: real-run robustness from iteration 10,100

Runs 20 and 21 are on branch `test/sub1_robust`, which starts from `main`. A new check, `scripts/robust_suite.py`, tests what the official evaluator does not cover. Measured on iteration 10,100:

| Check | Result on 10,100 |
|---|---|
| Drift at 100 m, nobody steering | 1.3 m unloaded, 44.5 m with 10 kg centred, 19.2 m with COM forward-left, 77.0 m with COM back-right, 70.9 m with 12 kg high offset COM |
| Heading change at 100 m | 3° unloaded, up to 154° with payload |
| Stick released at top speed | stops in 2.2 m with 10 kg; **falls with no payload** |
| Simulated driver (0.3 s reaction) | holds within 0.2 to 2.6 m, but by steering constantly |
| Standing pose under load (largest joint error) | 0.206 rad at 10 kg, 0.298 rad at 12 kg |
| Full-stick launches, 10 kg | 0.87 / 2.81 / 4.68 / 5.34 m/s at 1 / 3 / 5 / 7 m/s commands, no falls |
| Stick jitter | no speed loss |
| Grass, 10 kg | soft ground alone costs nothing; rolling drag of 0.08 costs about 0.5 m/s (5.35 to 4.82) |
| Battery sag, 10 kg | 5.35 m/s at full voltage, 5.03 at 95 %, 4.67 at 90 %, 4.31 at 85 %, no falls |
| Motor heating | not testable without thermal data; a published case took about 7 minutes to overheat (arXiv 2603.01631), and the dash lasts about 20 s |

Instant full-stick starts were already trained: 20 % of episodes begin with one. What had never been trained were sudden stick changes mid-run, stick releases at speed, and stick jitter.

**Changes:**

- **Drift:** `heading_hold` −5, `straight_line_bias` 4 (narrower, filtered over 1 s), and the heading reference is kept across consecutive straight segments. Gyro noise went from ±0.2 to ±0.05 rad/s, closer to a real IMU.
- **Radio:** 25 % of command segments jump with no ramp or leash, 15 % of fast robots get the stick released, and the observed command carries jitter. A new `stopping_speed` term pays for stopping, because the tracking rewards had no slope at a zero command.
- **Grass:** soft wheel contact (MuJoCo time constant 0.02 to 0.08 s, after arXiv 2504.13619) and rolling drag of 0.02 to 0.12, with 35 % of episodes on hard ground. Published grass values are about 0.05 (short) to 0.08 (long).
- **Standing pose:** `stand_still_scale` 15, up from 3.
- **Payload:** 6 to 12 kg, 30 % unloaded.
- **Speed:** rewards scored against the real target once the robot is fast. A new `best_robust` folder only keeps checkpoints that cruise at 5.8 m/s or more with no falls in the checks.

**Run 20 outcome (stopped at about 10,500): speed fell, so it was restarted.** Stopping, standing pose and centred-payload drift improved, but cruise fell in three reports in a row and kerb falls appeared.

| Check | 10,100 | 10,200 | 10,300 | 10,400 |
|---|---|---|---|---|
| Cruise, no payload (m/s) | 5.92 | 5.85 | 5.72 | 5.53 |
| Cruise, 10 kg (m/s) | 5.35 | 5.40 | 5.25 | 5.09 |
| Short speed check, 7 m/s command | 5.68 | 5.61 | 5.46 | 5.21 |
| 10 cm kerb falls (of 3) | 0 | | | 2 |
| Drift, 10 kg centred (m) | 44.5 | 20.3 | 10.2 | 11.6 |
| Standing pose error, 10 kg (rad, largest) | 0.206 | | | 0.146 |
| Stick release, no payload | falls | 2.5 m | 2.6 m | 3.1 m |

The likely cause is too much new difficulty at once: most robots carried heavy payloads and rolling drag, and command changes cut into time at top speed. Motors were on their limit less often (front thigh 44 %, down from 73 %), so the policy was holding back. This is a reading of the results and has not been proven by a controlled test.

### Run 21: the same robustness with a lighter mix, plus landing and balance

Resumed from iteration 10,100 for 5,000 iterations on `test/sub1_robust`.

| Setting | Run 20 | Run 21 |
|---|---|---|
| Payload | 6–12 kg, 30 % unloaded | 0–12 kg, 40 % unloaded |
| Grass drag | up to 0.12, 35 % hard ground | up to 0.06, 60 % hard ground |
| Instant command changes | 25 % | 15 % |
| Stick releases at speed | 15 % | 8 % |
| `landing_window` | off | −1, half of run 18's −2 |
| `stance_balance` | off | −3, stronger than run 18's −2 |

Heading, stopping and standing-pose rewards are kept. `landing_window` and `stance_balance` only act on fast commands, so low-speed behaviour is not affected. Together they are a risk to top speed, so the same flags and speed guard apply.

**Going beyond the problem statement.** `RobustMarginCfg` in `twofold_curriculum_cfg.py` is the one place to set how far training goes past the problem statement. Run 21 uses the statement's own limits. `WIDE_MARGIN` holds the wider ones (COM ±10 cm and +18 cm, 12 cm obstacles), to use once top speed is secure.

**Run 21 outcome (stopped at about 10,500): speed fell again, so it was restarted.** Stopping, kerbs and low-speed accuracy held, but the landing and balance terms made landing worse.

| Check | 10,100 | 10,200 | 10,300 | 10,400 |
|---|---|---|---|---|
| Cruise, no payload (m/s) | 5.92 | 5.81 | 5.54 | 5.48 |
| Cruise, 10 kg (m/s) | 5.35 | 5.31 | 4.99 | 4.82 |
| Short speed check, 7 m/s command | 5.68 | 5.53 | 5.34 | 5.24 |
| Speed at 1 / 3 m/s commands | 0.90 / 2.84 | 0.97 / 2.98 | 1.03 / 2.84 | 1.02 / 2.97 |
| Stick release, no payload | falls | falls | 2.5 m | 2.5 m |
| Drift at 100 m, no payload (m) | 1.3 | 38.5 | 16.6 | 4.9 |
| Drift, 10 kg centred (m) | 44.5 | 61.5 | 39.9 | 27.7 |
| Drift, 10 kg COM back-right (m) | 77.0 | 67.6 | 68.5 | 68.7 |
| Front wheels land ahead of the hip (cm) | 19.6 | 21.3 | 22.1 | 23.1 |

Kerbs were 0 falls of 3 and randomised worlds 0 of 12 at 10,400. Run 18, which used landing and balance with the target-speed fix but not the stronger heading rewards, held cruise near 5.86 m/s. Runs 20 and 21 both lost speed and both have the stronger heading and straight-line rewards, so those rewards are the main suspect. That is a reading of the results, not a controlled test.

**Low-speed drift.** Measured on 12 s straight runs with nobody steering, 10,100 drifted 8.9 m at a 2 m/s command, and 13.8 m at 3 m/s with 10 kg. Run 21 at 10,300 drifted 12.9 m at 2 m/s and 17.0 m at 3 m/s, unloaded. The heading rewards only applied above 2 to 3.5 m/s commands, so nothing trained it at low speed.

### Run 22: heading held at all speeds, without paying for going slower

Resumed from iteration 10,100 for 5,000 iterations on `test/sub1_robust`.

| Setting | Run 21 | Run 22 |
|---|---|---|
| `heading_hold` | −5, above 2 to 3 m/s commands | −3, above 0.3 to 0.6 m/s commands |
| `straight_line_bias` | 4, above 2.5 to 3.5 m/s commands | 2.5, above 0.3 to 0.6 m/s commands, and paid in full only at 85 % of the commanded speed or more |
| `landing_window`, `stance_balance` | on | off until speed holds |

Stick releases, sudden commands, the standing pose, soft ground, grass drag and the payload mix are unchanged from run 21. Low-speed drift at 1, 2 and 3 m/s, with and without 10 kg, is added to the checks at every report.

**Run 22 outcome (stopped at 10,400): speed fell again, so the heading rewards were not the main cause.** Cruise was 5.77 m/s at 10,200 and 5.60 at 10,300, the same decline as runs 20 and 21, even with the heading rewards scaled back and the straight-line reward tied to speed. There were no falls in the real-run checks and stopping stayed good, but drift was mixed.

### One-change tests: finding what costs speed

Runs 20, 21 and 22 all lost about 0.3 to 0.4 m/s of cruise within 300 iterations, so changing the mix by guesswork stopped being useful. `scripts/run_ablations.sh` now runs eight tests, one after another. Each one resumes from iteration 10,100 for 400 iterations, with `XT_ABLATION` selecting exactly one group of changes.

| Test | What it adds to the settings of 10,100 |
|---|---|
| `control` | Nothing |
| `heading` | Heading and straight-line rewards, as in run 22 |
| `commands` | Sudden commands, stick releases and the stopping reward |
| `grass` | Grass drag and soft ground |
| `payload` | Payload 0 to 12 kg, 40 % unloaded |
| `noise` | Gyro noise 0.05 and stick jitter |
| `stand` | Stronger standing pose |
| `target` | Speed reward scored against the real target |

The results are in `ABLATION_REPORT.md`.

**Results (10 November).** Cruise in m/s at 10,500; control was 5.85 unloaded and 5.30 at 10 kg. Differences under about 0.05 m/s are noise. Full tables are in `ABLATION_REPORT.md`.

| Test | Unloaded | 10 kg | Verdict |
|---|---|---|---|
| `heading` | −0.08 | −0.14 | Small cost; low-speed drift 6.0 → 2.1 m |
| `commands` | +0.05 | +0.05 | Helps; the only test that stops cleanly at both loads |
| `grass` | **−0.26** | **−0.22** | **Main cause of the speed loss in runs 20–22**; steady decline, more kerb falls |
| `payload` | −0.01 | +0.02 | Free |
| `noise` | +0.01 | −0.06 | Free |
| `stand` | +0.03 | +0.01 | Free, but the pose did not improve |
| `target` | −0.01 | −0.05 | Peaked at 6.03 m/s at 10,200, then fell back |

No test fixed high-speed drift with payload (36–52 m sideways at 100 m in every test).

**Next run:** start from 10,100 with `commands`, `payload`, `noise` and `stand` on. Leave grass off at first, then add it weaker. Keep heading for low speed. Add stairs, sideways steps, and a heading signal that stays on at full speed with an off-centre payload.

**Interruptions:**
- The PC shut down at about 05:15. `heading` restarted at 10:33; the partial run is kept as `..._heading_interrupted`.
- At 15:32 the main folder was switched to `main`, so `target`'s first try trained on `main`'s code. It is kept as `..._target_on_main_invalid`.
- `target` was rerun in a separate git worktree, `/home/robotics/xterra_sub1_robust` (see section 19).

**Leaderboard, 10 November.** The policy on `main` was listed as fallen, with 2.59 m/s. In our runs of the official tools:
- It falls only on stairs, which were never in training: 2.0 m/s forward into 8 cm steps, and 1.0 m/s sideways into a step edge.
- With 10 kg it turns about 3°/s, 46–54° off course after 18 s, and its speed along the track falls to 3.3–3.8 m/s.
- If the leaderboard measures progress along the track, that explains the low number. This is not confirmed.

### Run 23 (`test/2_fold/gait`): a new policy from scratch, with every lesson built in

Runs 1-22 were a chain of resumed runs with rewards changed between them, and the best policy (10,100) drifts 46-56 degrees with 10 kg. Run 23 starts again from zero on the organisers' clean code, with one reproducible command and the playbook's lessons on from iteration 0 (`RETRAINING_PLAYBOOK.md`). Algorithm and actor stay as before: PPO, the stock MLP over the 360 inputs, 16 outputs, the 414-input critic.

**One task, one tuning file.** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait`. Every value is in `config/dhav1w/gait_cfg.py` with the run or paper it comes from; the builder is `gait_env_cfg.py`. Terms that did not help were removed, not left switched off: the heading reward and the old straight-line bias (they cost 0.08-0.14 m/s and did not fix payload drift), the landing window and stance balance (run 21), the thigh stroke (run 10), the target-speed reference (its gain did not last) and the ablation switches.

**Robustness first, one ramp at a time.** Speed is held at 2 m/s until the robustness level rho reaches 0.8, or after 60 decisions (about 875 iterations), whichever comes first; it then stays unlocked. rho rises in steps of 0.025, and terrain stays at row 5 or below until speed unlocks. The skate lane (straight targets past rolling speed) opens only after the unlock.

**Randomisation, beyond the problem statement.** Payload 0-12 kg with 40 % of robots unloaded; COM up to 7 cm either way and 14 cm up; pushes of 250-300 N for 0.1 s; friction 0.25-1.25; obstacles 2-10 cm; a stairs column (steps 3-12 cm, 10 % of robots) where commands stay at -1 to 1.5 m/s forward and 0.5 m/s sideways and which never counts for the speed gates; gyro noise 0.05 rad/s; stick jitter 0.05; soft ground. Grass rolling drag stays off until a late one-change test. Radio commands: 20 % instant full-stick starts, 15 % sudden jumps, 8 % stick releases at speed with the stopping reward. A wider set (`WIDE_ROBUST`: COM 10 / 18 cm, 12 cm obstacles) is ready for once top speed is secure.

**Drift measures from iteration 0** (playbook section 6.5):

- World-frame velocity tracking: one kernel on the vector error `e = v_world - R(psi_ref) cmd` replaces the body-frame x and y kernels, plus a linear kernel; the yaw rewards are multiplied by a gate that falls when the robot is far off its line.
- The heading hold in the training loop: the same PI correction as the deployed wrapper is added to the yaw-rate command the policy sees, from a heading estimated only from the gyro and gravity (the exact Euler relation). The reference heading of the rewards follows the driver's command, not the correction, so a correction is never a free turn. A unit test checks that the training correction equals what the deployed wrapper adds.
- A tight straight-line term: the yaw rate minus the shown yaw command, filtered over 1 s, scored with a 0.05 rad/s kernel, only when no turn is commanded, and paid in full only at 85 % of the commanded speed or more.
- Left-right mirror augmentation from scratch (it only collapsed when added to an already lopsided policy).

**Two ideas from Yang et al. (arXiv 2601.10723)**, adapted to our fixed 360 / 16 contract:

- Their nominal wheel velocity (their eq. 3), `w = (v_x - y_i w_z) / R` for wheel i at lateral offset y_i, is a reward on our own wheel targets: yaw by wheel-speed difference, equal speeds on straight commands. It counts only grounded wheels and fades out above the rolling limit (3.0-3.6 m/s commands). Their ablation without it tracked forward speed and yaw rate worse.
- Their collision penalty (-2 per body part): hips, thighs, calves and the trunk's corner pads touching the ground are now charged (on stairs the calves hit the first riser before the flips), and self-collision is charged -2 instead of -1. The trunk itself touching the ground already ended the episode.

Their main robustness gain comes from switching between preset gaits under a residual policy; that needs a different action space, so it is not used.

**Decimation 2.** The organisers train with decimation 2 (README section 6); the starter code used 4 at a 0.005 s physics step. Run 23 uses 2 at 0.01 s, so the policy still runs at 50 Hz, and the contact-sensor histories follow (two substeps per policy step). Nothing physical changes. The checks still run at 0.0005, 0.005 and 0.01 s.

**Checks every 100 iterations, from iteration 0** (`scripts/overnight_check.py`, started by `scripts/train_gait.sh`): health and two exports (the network alone, and with the heading hold); speed at 1-7 m/s; motor use; gait; the drift grid (2, 4, 7 m/s x 0 kg, 10 kg, 12 kg COM +14 cm, 10 kg COM 7 cm left and right x physics steps 0.0005 and 0.01 s, heading from the quaternion, pass at 5 degrees and 5 m at 100 m, and the robot must move at 30 % of the command or more); stop, launch, stick jitter and standing pose. Every 400: randomised worlds and 10 cm kerbs; the battery at three physics steps with a sweep through the 2.5-3.5 m/s self-collision band; the official evaluator on flat, uneven and stairs with sideways and yaw commands and forward commands to 7 m/s; drift again with the heading hold. Results go to TensorBoard (`_checks`), `analysis/checks/<run>/report.md`, the folders `best_measured/`, `best_balanced/`, `best_robust/`, and DIP lines against the stage start.

**Smoke tests (11 November).**

| Test | Result |
|---|---|
| 50 iterations, decimation 4, 4096 robots | no NaN, no errors; 18.8k steps/s at the start, 11.2k at iteration 60 |
| Resume 50 -> 60 with `train_gait.sh` | curriculum state restored (decision counter and gate sums carried over); `model_60.pt` and its pinned `deploy_model_60.yaml` written |
| Export and `--check`, network alone and heading hold | both load; `deploy.yaml` records the heading hold as a stateful policy (the README contract allows state only when `deploy.yaml` says so) |
| 100 iterations, decimation 2, with the checks running | no NaN; 24k steps/s at the start, 16.7k at iteration 50; 100 iterations in 11 minutes |
| Check at every 100 | about 5.3 minutes; a full check (every 400) about 18 minutes; they keep up with training |

The first smoke attempt crashed on the first reward step: the wheel action scale is stored per joint (`{".*_wheel_joint": 5.0}`), not as a number. Fixed, with a test. The checks also showed that a policy that stands still "passed" drift (it cannot drift if it does not move) and was saved as best; drift now needs 30 % of the commanded speed, the best folders need 1 m/s, and dips are judged from the first checkpoint that moves.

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

## 11. Results so far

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

### Is the policy small enough for a Raspberry Pi 5?

Yes. 360,336 parameters (1.4 MB), about 0.84 million multiply-adds per action; estimated 0.5–1.5 ms per action on a Pi 5 against a 20 ms budget (section 6). It took 0.65 ms on one thread of the workstation CPU. It has not been measured on a Pi.

---

## 12. How to monitor a training run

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

For the final submission, compare the top candidates on the full evaluation (section 13).

### Training process facts

- Training runs fully detached (`nohup setsid`), so it survives closing the terminal or the monitoring session.
- The stdout log is `logs/him_rsl_rl/mjlab/overnight/<run_name>.stdout.log`. `tail -f` it to watch live.
- The NaN guard (`mdp/nan_guard.py`) catches rare physics glitches in a single robot, resets that robot, and lets training continue. A few NaN-guard messages over a long run are normal.

---

## 13. How to evaluate a policy (xTerra's tools and ours)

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
- In `scripts/sim2sim_mujoco_dhav1w.py` and `scripts/_scene_load.py` (see the flag in section 16): live keyboard control in the viewer, payload COM x/y and wheel friction options, LSTM checkpoint loading, and a fix so the viewer runs without `--analyze`.

Also ours: `scripts/gait_probe.py` measures the top-speed gait in the official simulator without changing it (section 12).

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

## 14. Debugging guide: symptom, cause, fix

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

## 15. How to improve from here

**Open problems, in order of importance:**

1. **Keeping 5.8 m/s while becoming robust.** The one-change tests found that grass training costs about 0.25 m/s and the heading terms about 0.1. Everything else was free. Add grass late and weaker.
2. **Payload drift at speed and stairs.** With 10 kg the robot turns about 3°/s at 7 m/s, and it has never trained on stairs. Both cost points on the leaderboard and in the real dash (section 10).
2. **Drift at every speed.** 10 kg at 100 m drifted 19 to 77 m on 10,100 with nobody steering, and low speeds drift too (9 m at a 2 m/s command). Run 22 trains heading from 0.3 m/s up.
   - **The correction to use from now on** (11 November, branch `test/heading_hold`): track velocity in the **world frame** as one vector, `e = v_world − R(psi_ref)·cmd_xy`. Here `psi_ref` is the heading at the start of the command plus the commanded turning, so commanded turns are free. One exp kernel and one linear kernel on |e| replace the body-frame forward and sideways kernels. The yaw-rate rewards are scaled by k, which is 1 while |e| is small and falls to 0 past a threshold that grows with speed. A body-frame kernel kept paying while the robot turned off its line; this one charges about 0.37 m/s of error for 3° at 7 m/s.
   - **Measure it** with `scripts/drift_check.py`: straight runs at 2, 4 and 7 m/s with 0–12 kg and side COM, at two time steps, heading from the base orientation, pass at 5° and 5 m per 100 m.
   - **At deploy**, the heading hold trims what is left.
   - Details in `RETRAINING_PLAYBOOK.md` sections 3.2, 6.4 and 6.5.
3. **Going well above 6 m/s.** Run 19 showed the current gait is good for about 6.0 m/s (section 10). The plan: repeat the speed-only test with exploration kept high and standing launches at full command, search for other gaits such as bounding on the CPU, and then train the winner with a fading action prior. 10 m/s does not fit these motors.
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
| `SkateCfg.w_heading_hold`, `w_straight_bias`, `straight_bias_sigma_wz` | Drift (heading rewards; they did not fix high-speed payload drift) |
| `WorldFrameCfg` (branch `test/heading_hold`): `w_world_exp`, `world_std_*`, `w_world_lin`, `gate_*` | Drift: world-frame vector velocity tracking and the yaw gate |
| `SkateCfg.w_landing_window`, `w_stance_balance` | Landing position and left-right balance at fast commands |

**Always test a change** with the unit tests (`PYTHONPATH=. python -m unittest tests.test_twofold_curriculum tests.test_skate_rewards tests.test_window_rnn`) and a short smoke run before a long training run. For a fair comparison between two versions, start both from the same checkpoint with the same seed and compare measured outcomes, not reward totals.

---

## 16. Submission checklist and open flags

### What the submission must contain

The `submission/` folder, all from the same run and checkpoint:

- `final.pt`: the policy as TorchScript (xTerra does not import our code).
- `final_weights.pt`: the raw checkpoint.
- `deploy.yaml`: the policy contract (joint order, gains, action scales, observation layout, velocity limits).
- `agent.yaml`: the training configuration.
- `MODEL_CARD.md`: what the policy is and what it cannot do.

### Steps

1. Pick the checkpoint by measured results (section 13).
2. `python scripts/export_final.py <checkpoint>` (it copies the checkpoint's own `deploy.yaml`).
3. Open `submission/deploy.yaml` and check the velocity limits, joint order, action scales and PD gains match training.
4. `python scripts/export_final.py --check submission/final.pt`.
5. `scripts/eval_hs_dhav1w.sh submission/final.pt` (add `--vx … 6.0` to see top speed).
6. Write `MODEL_CARD.md`, including that the actor is an LSTM over the 6-frame window.
7. The LSTM code (`xterra_loco/mjlab/rl/window_rnn.py`) must be committed in the same commit as the checkpoint.

### Open flags

- **Evaluation helper files:** `scripts/sim2sim_mujoco_dhav1w.py` and `scripts/_scene_load.py`, which xTerra's `eval_policy_dhav1w.py` imports, were changed on an earlier branch and later restored from `main`. On this branch they are identical to `main`. Our modified simulator copy is in `scripts/dev/`.
- **"Best" by cap versus by measured speed** (section 12).
- **Run 19 is an upper-bound test.** Do not submit a policy from it: it does not train payload, rough ground or turning.
- **Hidden safety check:** its contents are not known, and failing it blocks the hardware run. The closest available test is the official evaluation.
- **Raspberry Pi timing** has not been measured on real hardware.
- **Reproducibility:** 10,100 comes from a long chain of resumed runs with rewards changed between them, so no single command recreates it. Ask xTerra what they accept.
- **Technical report (10 %) and novelty presentation (5 %)** are still to be written. The report asks for ablations, and most runs changed several things at once.

---

## 17. Glossary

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

## 18. File structure: every important file, explained

This section is a map of the repository for someone who has never opened it. Use it to find the file behind a problem and debug it yourself. It has five parts:

- **18.1 How to read this map**: a few words you need first.
- **18.2 The whole tree at a glance**.
- **18.3 Files common to `main` and this branch**: everything that is the same on both, folder by folder.
- **18.4 What is new or changed on `test/sub1_robust` only**: kept separate, so you can see exactly what this branch adds.
- **18.5 Where to look when something goes wrong**: symptom to file.

### 18.1 How to read this map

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

### 18.2 The whole tree at a glance

Files marked **[B]** are new or changed on `test/sub1_robust` (see 18.4). Folders marked *(ignored)* are on this PC only and never reach GitHub.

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

### 18.3 Files common to `main` and this branch

Everything in this part is identical on `main` and `test/sub1_robust`, unless it is marked [B] in the tree above.

#### 18.3.1 Top-level files

| File | What it is | When you open it |
|---|---|---|
| `README.md` | The organisers' starter guide: the challenge, the submission contract (section 1), how to train and evaluate. | To check a rule or the exact submission format. |
| `xTerra Robotics.pdf` | The problem statement: scoring (100 m dash 60%, hidden sim 25%, report 10%, presentation 5%), payload, push, obstacles, fall rule. | Before any decision about what to train for. |
| `CLAUDE.md` | Short rules and commands for AI assistants, and a compact description of the architecture. It is also a good cheat sheet for you. | For the training, test and export commands. |
| `AGENTS.md`, `GEMINI.md` | The same rules for other AI tools: never push, keep personal identity out, keep the repo private. | Rarely. |
| `reward_functions.md` | A detailed reward reference written around runs 8-9. Some weights are out of date; Appendix A of this guide is current. | For the maths behind an older reward term. |
| `requirements.txt`, `pyproject.toml` | Python dependencies and the package description. `pip install -e .` uses `pyproject.toml` and creates `xterra_loco.egg-info/`. | Only when setting up a new PC. |
| `.gitignore` | The list of what git must not save: `logs/`, `analysis/`, `outputs/`, `videos/`, `__pycache__/`, `MUJOCO_LOG.TXT`, generated scene files. It says `submission/` and `models/` are saved on purpose. | If a file you expected to commit does not show in `git status`. |
| `LICENSE`, `licenses/` | Licences of MuJoCo, MuJoCo-Warp, mjlab and rsl_rl. | Never, unless you add a library. |
| `.vscode/` | Editor settings. `browse.vc.db*` files there are an editor cache; never commit them. | Never. |

#### 18.3.2 The robot: `xterra_loco/mjlab/assets/dhav1w/` (do not edit)

| File | What it is |
|---|---|
| `xmls/dhav1w.xml` | The **MJCF**: MuJoCo's description of the robot. Bodies, joints, masses, inertias, joint limits, motors, contact geometry. Training and every simulator script load it. Total mass 22.914 kg, wheel radius 0.086 m. |
| `xmls/scene_flat.xml`, `scene_stairs.xml`, `scene_uneven.xml` | Scene files: they include the robot and add ground. `scene_flat.xml` is used by most of our checks. Other `scene_*` files are generated by `scripts/_scene_builder.py` and ignored by git. |
| `urdf/dhav1w_rl.urdf` | The same robot in URDF format (another robot-description standard). |
| `meshes/*.STL` | 3D shapes of each body part, used for drawing and contact. |
| `dhav1w_constants.py` | Python constants from the model: joint names and order, default stance angles, motor limits (hip/thigh 40 N·m, calf 80 N·m, wheel 14 N·m), PD gains (Kp 40, Kd 1). Training reads them from here. |
| `LICENSE` | The organisers' licence for the robot model. |

**Debug tip:** if something "physical" looks wrong (a joint limit, a motor too weak), the answer is never to change these files. Check that the code reads them correctly instead.

#### 18.3.3 The training machinery: `xterra_loco/mjlab/rl/`

| File | What it does | Read it when |
|---|---|---|
| `runner.py` | `XTerraOnPolicyRunner`, the class that runs training. It adds three things to the stock rsl_rl runner: (1) it checks the joint order and action layout at start-up and stops if they are wrong; (2) at every save it writes `params/deploy.yaml` and a pinned copy `params/deploy_model_N.yaml`; (3) it saves the curriculum state (every env attribute named `_xt_speed*`) so `--resume` continues where it stopped. It also saves `best/` (the best policy by the curriculum's measure). | A resumed run behaves as if it started over; `deploy.yaml` looks wrong; `best/` is missing. |
| `window_rnn.py` | The actor network: an LSTM (or GRU) reads the six 60-number frames, oldest first, and an MLP (512-256-128) turns the result plus the newest frame into 16 actions. No memory is kept between steps, so it behaves like a plain function of the 360 inputs. | You change the network; an export fails. |
| `logging.py` | Prints the training table in the terminal in clean sections. TensorBoard values are unchanged. | The console output looks odd. |
| `algorithms/atros_ppo.py`, `networks/prpn.py` | An older experiment (ATRos, a paper that adds a speed estimator). Not used by the current task. | Never for current work. |

#### 18.3.4 Task definitions: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/`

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

#### 18.3.5 What the robot learns from: `xterra_loco/mjlab/tasks/velocity/mdp/`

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

#### 18.3.6 Scripts you run: `scripts/`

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
| `tb_dashboard.py` | Writes a TensorBoard Custom Scalars page with only the useful charts. |
| `deep_analysis.py` | A full report of one run: every scalar, NaN events, how much the weights changed. |
| `analyze_log.py`, `mjlab/plot_training_curves.py` | Read a console log, or plot standard curves. |
| `mjlab/eval_speed_sweep.py` | Pins the command at fixed speeds in the training simulator (GPU). |
| `mjlab/play.py` | Organisers' viewer for older tasks. |
| `view_best.sh` | Opens the MuJoCo viewer on `models/bestmodel.pt` in a random problem-statement world. |
| `build_guide_pdf.sh` | Rebuilds `IMPLEMENTATION_GUIDE.pdf` from the `.md` using headless Chrome. |

**Older experiments (kept for reference, not used now):** `hpc/*.sbatch` (cluster job files), `stride_probe/` (hand-coded stride controller), `test_scripted_gaits.py`, `test_b0.py`, `test_r1_mirror.py`, `eval_battery.py`, `eval_steer.py`, `eval_corrected_suite.py`, `eval_fixed_speed_suite.py`, `diagnose_atros_drift.py`, `diagnose_steering_deep.py`, `monitor_resume500.py`, `inspect_checkpoints_pre_launch.py`.

#### 18.3.7 Tests, submission and saved models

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

#### 18.3.8 What a run folder contains (`logs/`, not in git)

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

### 18.4 What is new or changed on `test/sub1_robust` only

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

#### 18.4.1 `twofold_curriculum_cfg.py`: the new settings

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

#### 18.4.2 `highspeed_twofold_env_cfg.py`: plugging it in

- In `dhav1w_highspeed_twofold_skate_env_cfg`: reads `XT_ABLATION` and calls `apply_ablation`; passes the heading setting to the reward module; applies the margin.
- `_real_run_randomisation(cfg, sk)`: adds the command and gyro noise, the soft-contact event and the grass drag event.
- Adds the `stopping_speed`, `landing_window` and `stance_balance` reward terms when switched on.

#### 18.4.3 `skate_rewards.py`: new and changed terms

| Function | What it computes |
|---|---|
| `_speed_reference` | The speed a reward compares against: the ramped command, or the target for fast segments (`speed_ref_target_ramp`). |
| `stopping_speed` | Forward speed left while the command is zero (penalty). |
| `_heading_ref`, `heading_hold` | Heading error from the reference kept since the last commanded turn. |
| `straight_line_bias` | Averaged turn rate near zero, scaled by the speed gate. |
| `_forward_ramp` | Fades a term in between two command speeds. |
| `landing_window` | Penalises a front wheel landing more than 15 cm ahead of the hip, or a rear wheel less than 5 cm ahead. |
| `stance_balance` | Penalises unequal ground time between left and right legs of a pair. |

#### 18.4.4 `twofold_commands.py` and `disturbances.py`

- `twofold_commands.py`, in `_resample_command`: a share of segments jump straight to the target (stick pushed fully), and a share of fast robots get the target set to zero (stick released).
- `disturbances.py`: `wheel_contact_softness` sets each robot's wheel contact softness at reset (MuJoCo's `geom_solref`). `rolling_drag_force` and `ground_rolling_drag` push back on each grounded wheel with force = coefficient × wheel load, like rolling on grass.

#### 18.4.5 The check scripts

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

### 18.5 Where to look when something goes wrong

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

## 19. Saving and sharing your work: commit and push

This section explains git from zero, for this repository. **Only you push.** AI assistants working here commit when asked but never push.

### 19.1 The four ideas

1. **Working folder**: the files on disk as you see them now.
2. **Commit**: a saved snapshot of chosen files, with a message and an author. It lives only on this PC until pushed.
3. **Branch**: a named line of commits. `main` holds the submitted version. Experiments live on `test/...` branches, so `main` stays safe.
4. **Remote (`origin`)**: the private GitHub copy at `git@github.com:team-8914/xterra_high_speed_challenge.git`. **Push** sends your commits there; **pull** brings others' commits here.

Commits are made with the team identity `team-8914` (`git config user.name`). Never put a personal name or email in commits, branch names, code or documents.

### 19.2 See where you are

```bash
git status -sb          # branch, ahead/behind GitHub, and changed files
git branch -vv          # every branch and what it tracks on GitHub
git log --oneline -10   # last 10 commits
git diff                # exact changes not yet committed
git diff --stat main    # which files differ from main
```

`git status -sb` shows `## test/sub1_robust...origin/test/sub1_robust [ahead 1]`. That means one commit here is not on GitHub yet.

### 19.3 Commit (save a snapshot)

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

### 19.4 Push (send to GitHub)

On this branch, which already exists on GitHub:

```bash
git push origin test/sub1_robust
```

On a new branch, the first push also links it to GitHub:

```bash
git push -u origin <branch-name>
```

Afterwards `git status -sb` should show no `ahead`. **Never use `git push --force`** on a shared branch: it deletes commits others may have.

### 19.5 Before pushing to `main` (the submission)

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

### 19.6 Undoing mistakes

| Situation | Command |
|---|---|
| Throw away uncommitted changes to one file | `git restore <file>` |
| Un-stage a file added by mistake | `git restore --staged <file>` |
| Fix the last commit's message or add a forgotten file, **before pushing** | `git add <file>` then `git commit --amend` |
| Undo a commit that is already pushed | `git revert <commit>` (adds a new commit that reverses it) |
| See an old version of a file | `git show <commit>:<path>` |
| Put work aside to switch branch | `git stash`, later `git stash pop` |

### 19.7 Branches in this repository

| Branch | Purpose |
|---|---|
| `main` | Submitted policy: run 14, iteration 10,100. |
| `test/sub1_robust` | This branch: robustness for the real dash, runs 20-22, the one-change tests. |
| `test/gait_worthy` | Run 19, speed-only training to test the flying-trot gait. |
| `test/knee_method` | Run 18: landing position and left-right balance. |
| `test/2_fold/skater` | Earlier skate runs (to run 16). |
| `test/grid_curriculum` | An alternative grid curriculum. Two commits behind GitHub; pull before using. |

**Worktrees.** A worktree is a second folder checked out at another branch from the same repository, so two branches can be open at once. `/home/robotics/xterra_sub1_robust` holds `test/sub1_robust`; its `logs/` and `analysis/` are links to the main folder's. While it exists, `test/sub1_robust` cannot be checked out in the main folder: work on it in the worktree. Run Python there with `PYTHONPATH=$PWD`, or the installed package imports the main folder's code. List worktrees with `git worktree list`; remove one with `git worktree remove /home/robotics/xterra_sub1_robust`.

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
