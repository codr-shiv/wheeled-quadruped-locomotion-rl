# DHAV-Hy High-Speed Locomotion: Final Evaluation Report

**Team 8914 · Inter IIT Tech Meet 15.0 · xTerra Robotics High-Speed Locomotion Challenge**
*Draft of 2026-11-26. Sections marked "to update" will change before submission: the achievements in 1.3, the final reward list in section 6 (currently the policy on main, iteration 34,900), and the results of the run still in training.*

**Sources.** The git history of every branch in the team repository (250 commits, 1–26 November 2026) sets the timeline. Our working notes give the detail:

- `docs/IMPLEMENTATION_GUIDE.md`, `docs/ONE_SHOT_V2_PLAN.md` and `docs/ONE_SHOT_V2_LOG.md`;
- the model cards of every submission;
- the paper notes;
- the Claude Code working sessions behind the project (61 sessions).

---

## Contents

1. The goal: what we are solving and what we have achieved
2. How we started, the approaches we took, what failed and how we fixed it
3. Major changes of approach (including restarts from scratch)
4. Main technical events: drift correction, gait, predictor network, CG optimisation, kerbs, contact physics
5. Research papers behind our approaches
6. Rewards and penalties of the policy submitted on main, with weights
7. Points from the professor's meetings
8. How we implemented the professor's ideas: results, pros and cons
9. Every approach and idea: pros and cons
10. Appendix: timeline at a glance, glossary

---

## 1. The goal

### 1.1 The problem

We train **one neural-network policy** that drives the **DHAV-Hy wheeled quadruped** as fast as possible without falling, while still obeying commands.

**The robot**

- Four legs (hip, thigh and calf joints), each ending in a driven wheel: **16 motors**.
- About **22.9 kg**, carrying a payload of **at least 10 kg**.
- Wheel radius 8.6 cm; wheel motors top out near 40 rad/s. **Pure rolling therefore stops at about 3.44 m/s.** Anything faster needs the legs to push the body forward (skating or galloping strokes).

**The rules**

| Rule | Effect on our design |
|---|---|
| **Blind policy**: no camera, no height map | Obstacles and kerbs are felt only through contact; the policy must react, not plan |
| **Fixed interface**: each control step the policy sees a 60-number frame (gyro, gravity direction, command, joint positions and speeds, last action) and outputs 16 numbers | The history length is ours to choose (6 frames at first, 50 later); everything else, e.g. a CG estimate, must be computed inside the exported `final.pt` |
| **50 Hz control** in MuJoCo; URDF/MJCF and physics may not be changed | All improvements come from training, rewards, curriculum and the network |
| **Scoring**: distance in 60 s runs with a human radio driver, payload of at least 10 kg, pushes up to 250 N, unknown friction, uneven ground and about 10 cm obstacles; no re-run after a fall | Robustness is as important as top speed |

### 1.2 What "good" means for us

1. Highest forward speed (target set by the team: **≥ 6.8 m/s** unloaded).
2. **No falls** and no self-collision in any scenario. xTerra's evaluator and leaderboard mark both.
3. Accurate tracking of forward, sideways and turning commands; no drift on straight runs.
4. Robust to payload (0–12 kg, off-centre), pushes, friction, rough ground and kerbs.
5. Low cost of transport (energy per metre), which is also judged.

### 1.3 What we have achieved so far *(to update)*

**Public leaderboard (xTerra evaluator)**

| Date | Our entry | Fell | Self-collision | Max vx | Notes |
|---|---|---|---|---|---|
| 5 Nov | starter checkpoint | no | no | 0.51 m/s | organisers' undertrained baseline |
| 10 Nov | rolling baseline | no | no | 2.59 m/s | wheels only |
| 13 Nov | run 14, iteration 10,100 | **yes** | no | 6.01 m/s | fell on an instant 10 m/s command; fixed by a command clamp + ramp (section 4.1) |
| 17 and 21 Nov | CG policy, iteration 11,000 | no | no | **5.41 m/s** | stable entry; xTerra's own baseline is 5.54 m/s |

**Best internal results (official MuJoCo driver, our goal checks)**

| Policy | Flat top speed, 0 kg | With 10 kg | Notes |
|---|---|---|---|
| Run 14, iteration 10,100 (8 Nov) | 5.78 (evaluator) / 5.92 (cruise) | 5.36 | best "skate" policy; drift and turning weak |
| CG scratch run, iteration 11,600 (17 Nov) | 6.20 | 5.06 | fastest checkpoint measured; fell on 6 m/s kerbs with a corner payload in 2 of 5 seeds |
| CG scratch run, iteration 34,900 (main submission, 22 Nov) | 6.05 | 5.01 | turning ratio 1.0, sideways 1.04 |
| CG-V2 fine-tune, iteration 35,400 (24 Nov) | 6.12–6.22 | 5.12–5.16 | rear-thigh drive; sideways slightly worse |
| One-shot v2, current run (26 Nov, iteration 9,600) | 4.1–4.9 | 3.7–4.2 | all professor rules built in; spot turns 0.92 / 0.97; pushes survived; 10 cm kerb at 2 m/s with 10 kg still fails |

**Capabilities reached along the way**

- Speed beyond the 3.44 m/s rolling limit, using learned leg strokes.
- Sideways and spot-turn tracking.
- Drift on straight runs cut from 9–22 m to under 1 m per 10 m.
- Survival of 250 N pushes with 10 kg.
- A CG kept inside 8 cm of the trunk centre 99.3 % of the time.

---

## 2. How we started, the approaches we took, what failed and how we fixed it

### 2.1 Starting point (1–6 November)

- The organisers' starter repository: mjlab (MuJoCo-Warp, GPU physics) plus rsl_rl PPO.
- The starter checkpoint was deliberately undertrained: 1,040 iterations, forward only, 1 m/s.
- Team setup: repository rules (`CLAUDE.md`: never change the robot model, keep the 16-d output and the 60-d frame) and TorchScript export.

### 2.2 Approach 1: HACL grid curriculum (6–7 Nov, branch `test/grid_curriculum`)

**Idea.** Grow the command space as a grid of (vx, vy, yaw) cells, opening only the cells the robot already tracks well. This follows HACL (History-Aware Curriculum Learning, which reached 6.7 m/s on a 7 m/s command).

**What failed and the fixes**

| Problem | Fix |
|---|---|
| The grid expanded in a runaway | Expansion fixes |
| Cell weights collapsed to zero | Weight fixes |
| The speed range outran the robot | Speed range limited |

**Outcome.** Replaced by a simpler "two-fold" curriculum; the grid was hard to tune and slow to open fast commands.

### 2.3 Approach 2: two-fold curriculum and the "skate" task (7–9 Nov, branches `test/2_fold_curriculum`, `test/2_fold/skater`)

**The two-fold curriculum.** It has three parts, called folds:

- **Fold 1:** separate forward, sideways and turn limits ("caps"). Each widens only when tracking at its top edge is good, and retreats when it isn't.
- **Fold 2:** how each command is delivered: ramps, a "leash" (the command leads the robot by at most 1 m/s), instant-start "dash" lanes, delayed yaw.
- **Fold 3:** a robustness level, **rho**, that raises payload, CG offset, pushes and friction range only while training is healthy.

**The skate task**

- Bjelonic's *leg utility* idea: legs move only when useful.
- Chamorro's *position goal*: progress toward a moving target, plus a stall penalty.
- An LSTM actor over the 6-frame history; MLP, GRU and LSTM were compared for 300 iterations each.

**Parallel baselines.** A rolling-only policy (3.25 m/s, branch `approach/rolling`) was the first real submission. A "stride-roll" variant was also tried (`approach/stride-roll`).

**Runs 1–14: what failed and how we fixed it** (details in `IMPLEMENTATION_GUIDE.md` §9)

| Run | Problem | Cause found | Fix | Result |
|---|---|---|---|---|
| 1 | Reward rose, then collapsed; stuck at 3.2 m/s | Two difficulty ramps (robustness and terrain) at once; slip and smoothness penalties dominated | One ramp at a time; terrain held until speed unlocks; penalties halved | — |
| 2 | Exploration noise blew up (std 0.55 → 0.78) | Entropy bonus beat the reward as randomisation hardened | Entropy 0.01 → 0.005; noise cap; alive bonus; filtered speed tracking (SKATER, AMP-skating papers) | A/B test (run 3) won on 7 of 9 measures |
| 3 | — | — | — | **Skating emerged**: 4.23 → 4.86 m/s; legs added about 1.4 m/s past rolling |
| 3–4 | Legs closed in until the robot rolled over | No stance-width limit | `stance_width` penalty | Top 5.01 m/s, no falls |
| 4 | Sideways 0 m/s; turning 0–0.2 rad/s | Tracking kernels too narrow: no gradient | Wider kernels and a turn lane | Turning 0.11 → 0.30 |
| 5–6 | Sideways still 0 | Leg penalties relaxed only by forward speed, so a sidestep paid every penalty | Relax them by the sideways/turn command | **Sidestepping appeared** at 6,800 (0.39 → 0.46 m/s) |
| 7 | Top speed slid as the turn lane grew | Lane balance | Turn lane 20 → 10 % | 4.90 m/s with sideways on target |
| 8 | Slow commands 13 % short; calf on its hard stop; drift 4–21 m | Flat reward near target; no charge for joint stops; no heading signal | `low_speed_linear`, joint-stop and overspeed penalties, `heading_hold` | 4.99 m/s |
| 9–10 | Thigh and knee fought each other in the front legs | Stroke reward paid the thigh alone | `coordinated_stroke` (real hub motion) | 5.12 m/s |
| 10b | Speed cap raced ahead of the robot | 20 % gate tolerance | Gate 20 → 12 % | — |
| 11 | Accuracy slipping | Weights favoured top speed | Accuracy-first weights | 5.23 m/s, better tracking |
| 12 | Stroke reward paid almost nothing | Wheel-speed condition wrong | Pay above rolling speed; heading-referenced position goal | 5.32 m/s, drift 2–12 m |
| 13 | Stroke reward small; smoothness costs fought fast strokes | — | Stroke weight 2.5; smoothness eased above 4 m/s | 5.59 m/s; xTerra evaluator 5.65, 0 falls in 100 runs |
| 14 | No wheel on the ground 53 % of the time at 7 m/s | Strokes too airborne | Stroke averaged over all legs (weight 5); `straight_line_bias` | **Iteration 10,100: 5.78 m/s (evaluator), 5.92 cruise; submitted** |

### 2.4 Approach 3: robustness runs 15–22 and the speed-barrier study (9–10 Nov)

- **What was tried:** stairs, more thrust, mirror loss, landing position and payload mixes, grass (soft ground and rolling drag), radio-style commands.
- **Result:** none beat run 14. A speed-only run (run 19) topped out near 6.0 m/s, which showed the limit of that gait.
- **Measurement** (`speed_barrier` study) explained why:
    - calves ran at 102–127 % of their no-load speed;
    - rear thighs were almost unused (0–8 % at the torque limit);
    - no wheel was on the ground 52 % of the time;
    - the command leash flattened the speed reward when the target ran more than 1 m/s ahead.
- **Lesson:** measure the gait and the motor limits before tuning rewards.

### 2.5 Approach 4: drift fix and from-scratch "gait_v2" (10–13 Nov, `test/heading_hold`, `test/world_execution`, `test/2_fold/gait`)

- Straight runs drifted sideways by metres (section 4.1 has the full story).
- Fixes, in order:
    1. a world-frame velocity task;
    2. a deploy-side heading-hold wrapper;
    3. a from-scratch run (gait_v2) that feeds the heading error to the network through four always-zero wheel-angle slots of the input.
- gait_v2 plateaued at about 5.0 m/s. The cause: the speed cap ran 0.7–1.0 m/s ahead of the robot. The fix tied the cap to MuJoCo-measured speed (the "cap ceiling", reused in every later run).

### 2.6 Approach 5: Skate10 fine-tune and the 50-frame predictor (13–14 Nov, `upcomming_leaderboard`)

- **Why:** the 13 Nov leaderboard showed our run-14 entry falling. The cause was an instant 10 m/s command, far above the 7.2 m/s it was trained on.
- **Immediate fix:** a command clamp plus a 3 m/s² ramp inside `final.pt`.
- **Skate10 fine-tune of 10,100 added:**
    - knee-contact termination and a knee-clearance barrier (Constraints-as-Terminations idea);
    - turning stages;
    - leaning into turns;
    - learned heading hold;
    - actuator-saturation load sharing (KAIST Hound);
    - left/right mirror augmentation.
- **Skate10P:** a **1-D CNN predictor over 50 frames** (1 s) estimating velocity, payload and CG offset, wheel contact and friction, fed to the actor (section 4.3).
- **Pitfall fixed:** resuming with a fresh Adam optimiser dropped the policy from 5.9 to 0.7 m/s in one update. The runner now carries the optimiser state over.

### 2.7 Approach 6: the CG-aware policy from scratch (14–22 Nov, `privileged_predictor`, merged to `main`)
After the **first professor meeting (14 Nov)** we rebuilt the actor around the centre of gravity (CG):

- **Physics wrapper:** a fixed, exact block inside the network that computes:
    - joint torques from the PD law;
    - contact forces via the leg Jacobian;
    - centre of pressure;
    - leg odometry.
- **P2 predictor:** a learned CNN that estimates CG height, friction, velocity residuals and contacts.
- **Derived tip-over and CG-band features.**
- **A speed-dependent CG height band**, measured from 92k turning simulations and 566k obstacle crossings.

**Problems and fixes**

| Problem | Fix |
|---|---|
| Noisy predictor labels | Labels averaged over physics substeps |
| Hips drifting to 0.73 rad | Hip penalty beyond 0.419 rad |
| Robot crouching too low | Band floor raised |
| Speed stuck at 3.2 m/s | Stroke rewards raised; band floor eased at speed → 4.84 m/s |
| Speed falling as terrain climbed | Terrain ceiling |
| Plateau near 5 m/s | Stride-length fix |
| Speed cap frozen | Gate bugs fixed (counting the top terrain row; tracking measured on flat ground) |
| Testers showed the CG models "stalling" | Bug in our own MuJoCo testers: sensor noise 4–20× too high (section 4.6) |

**Results**

- Submissions: 4,400 → 11,000 (0 falls in 12 kerb runs with a corner payload) → **34,900** (6.05 m/s; on `main` since 22 Nov).
- Fastest checkpoint: 11,600 at 6.20 m/s.

### 2.8 Approach 7: gallop / CG-V2 fine-tune (22–24 Nov, `gallop_experiment`, `gallop01`)

- Video review of 34,900 found two problems: wheels came too close together before a gallop, and the trunk sank on obstacles.
- **CG-V2 added:**
    - a "virtual skin" between legs;
    - a hard floor under the trunk;
    - a rear-thigh ("bio-inspired") drive with per-leg weights;
    - an agility lane;
    - a no-regression guard against 34,900.
- **Result:** iteration 35,400 reached 6.12–6.22 m/s (0 kg) and 5.12–5.16 m/s (10 kg), but sideways tracking was worse.
- A from-scratch CG-V2 run stalled at 3.5 m/s (the cap ceiling was on from iteration 0) and lost spot turns, so we stopped it.

### 2.9 Approach 8 (current): clean baseline and the one-shot staged run (23–26 Nov, `cg_implementation`)

- **The decision:** start fresh from a clean copy of the starter (commit `ea5e820`).
    - All reward code in one file, all weights in one file, one environment file.
    - 69 unused reward functions removed.
    - Galloping dropped.
- **One-shot v1 (23–24 Nov)** used the second professor meeting's rules and xTerra's review meeting (hips near 0, wheels not tucked, stance near default height, flight banned, cost of transport at full price, measured leg-motor curves). It reached 3.1 m/s rolling, but:
    - never turned on the spot;
    - ignored sideways commands;
    - fell at every 10 cm kerb.

    We stopped it at 3,536.

- **One-shot v2 (24 Nov onward)** adds the professor's four changes from the third meeting, and then the fourth meeting's changes:
    - diagonal walking only when legs are needed;
    - no bobbing of the CG;
    - the hip rule;
    - CG zones around the trunk.

    It is a single run with gated stages: stand → roll → diagonal stepping → speed → polish. Section 3 of `ONE_SHOT_V2_LOG.md` lists every fix (turning gates, banking, kerbs, contact physics). Its state is in section 1.3.

### 2.10 Teammates' parallel lines

- **`kachua`:** sprint task with whole-body COM progress terms, mirror augmentation, terrain work. Several terms were adopted into Skate10.
- **`MUJICA`:** a run based on the MUJICA paper's estimator design (checkpoint 3,400).
- **`constrained_test`:** a deploy-focused line:
    - constrained-RL ideas;
    - an obstacle-dense terrain grid;
    - an IMU "slow-down governor";
    - a "ride-quality" term after obstacle hits.

    Its kerb package was ported into the current run on 25 Nov.

---

## 3. Major changes of approach (and restarts from scratch)

| # | Date | From → to | Kept or discarded | Why |
|---|---|---|---|---|
| 1 | 7 Nov | HACL grid → two-fold curriculum | Discarded the grid | Runaway expansion, weight collapse, slow to open fast commands |
| 2 | 7–8 Nov | Rolling → skating with leg strokes | Kept the rolling baseline as a safe submission | Rolling stops at 3.44 m/s |
| 3 | 9–10 Nov | Reward tuning (runs 15–18) → measurement first (speed-barrier study) | Runs 15–22 discarded | No speed gain without understanding the motor limits |
| 4 | 11 Nov | Skate line → **restart from scratch** (gait_v2) | Kept the drift and robustness lessons | Heading error and robustness designed in from iteration 0 |
| 5 | 13–14 Nov | gait_v2 → **fine-tune of run 14** (Skate10) and the 50-frame predictor | gait_v2 stopped at about 5.0 m/s | Fine-tuning started at 5.9 m/s with 0 falls |
| 6 | 14–15 Nov | Velocity/payload predictor → **CG-centred physics wrapper + predictor, from scratch** | Restart from scratch | Professor: robustness comes from CG awareness |
| 7 | 22–24 Nov | CG policy → gallop / CG-V2 fine-tune and a CG-V2 scratch run | Scratch run stopped; fine-tune kept as a candidate (35,400) | Close-wheel and sinking-trunk defects |
| 8 | 23 Nov | Everything → **clean baseline**, one file per concern | Old code, 69 reward functions and galloping discarded | Too much accumulated code; a new, simpler design |
| 9 | 24 Nov | One-shot v1 → **one-shot v2 from scratch** | v1 stopped at 3,536 | Professor's third-meeting changes; turning and sideways never learned |
| 10 | 24 Nov | v2 run 1 → **v2 run 2 from scratch** | Run 1 discarded at 1,150 | Reward hack: the robot stepped in place to earn the stepping reward |

Within one run we often **resumed from the best checkpoint with changes** rather than restarting. Every resume is logged in `ONE_SHOT_V2_LOG.md`, `GAIT_V2_LOG.md` or the implementation guide.

---

## 4. Main technical events

### 4.1 Drift correction: the heading-hold concept and how it became part of the policy

#### 4.1.1 The problem
When told to drive straight, the robot slowly veered off line, and the error kept growing:

- 4–21 m sideways in 10 s at 3–6 m/s (run 7);
- up to about 96° of heading error with an off-centre payload.

The direction was random from test to test. The real run is a straight 100 m dash with a human driver and no re-run after a mistake, so drift costs distance and can take the robot off the course.

#### 4.1.2 Why it happens

- **Stroke twist.** Every leg stroke twists the body very slightly about the vertical axis. The twists do not cancel exactly, so they add up into a slow heading change. An off-centre payload or uneven friction makes the bias bigger.
- **The policy has no compass.** Its inputs are gyro, gravity direction, joint states and the command. A gyro says "you are turning right now", never "you have turned 15° since you started". Once the heading is off, nothing in the input shows it, so the network cannot correct it.
- **Training hid the problem.** mjlab's default command generator recomputes the yaw-rate command from the true heading every step, so the simulator itself steered the robot back. At deployment a constant yaw command of zero is sent and nobody does that job.

#### 4.1.3 The heading-hold concept
Keep a **target heading** and measure the error from it.

1. **Estimate yaw** by integrating the gyro's yaw rate, already in the input, over time: ψ̂ = Σ ω_z·Δt.
2. **Estimate the target yaw** by integrating the *commanded* yaw rate: ψ_ref = Σ ω_cmd·Δt. When the driver commands a turn, the target turns with it; when the driver commands straight, the target stays put.
3. **Heading error** e = wrap(ψ_ref − ψ̂), clipped to ±0.5 rad. Only un-commanded heading change counts; a commanded turn costs nothing.
4. **Correct** by steering against e.

Steps 1–3 use only the robot's own gyro and the command, so they can run inside `final.pt` without breaking the input contract.

#### 4.1.4 How we built it, step by step

| Step | Where the correction happens | What we did | Result |
|---|---|---|---|
| 1. Reward only (runs 8 and 12) | Training reward | `heading_hold` penalty on e (−1, then −2.5); position goal measured along the reference heading, so drift became a position error | Drift 9–22 m → 2–12 m. Limited: the policy is penalised for something it cannot see |
| 2. Straight-line reward (run 14) | Training reward | `straight_line_bias`: pays low *filtered* yaw rate and sideways speed on straight fast commands. Filtering averages out stroke wobble and leaves the steady bias that becomes drift (0.1 rad/s of bias is 69° in 12 s) | Further reduction; trains a gait whose strokes twist equally left and right |
| 3. Deploy-side heading hold (10–13 Nov) | A wrapper inside `final.pt`, around the unchanged network | Each step: integrate the gyro, and when the driver's yaw command is about 0, replace it with clip(2.0·e, ±0.5 rad/s), a gentle "turn back on line" command inside the trained range. When the driver commands a turn, output is bit-identical to the bare network and the target re-anchors where the turn ends. A new episode is detected and the state reset. Hidden state declared in `deploy.yaml` (`stateful_wrapper`) | 20 s straight run: 1.69 → 0.15 m lateral. Randomised payload + 250 N pushes (120 runs): 1.39 → 0.72 m per 10 m, corner payload 1.75 → 0.69 m. Speeds and falls unchanged |
| 4. Learned heading hold (gait_v2, 11–13 Nov, then every later run) | Inside the network's input | The four wheel-angle slots of `joint_pos` are always zero (a spinning wheel has no useful angle), so they are free channels in the fixed 60-number frame. We write the heading error there: **+2e on the left wheels, −2e on the right**. The same e is computed in training (from the simulated gyro) and in `final.pt`. The policy now **sees** its heading error and learns its own correction, together with `heading_hold` (−5) and `straight_line_bias` (+4) | Drift checks passed 15/15 (gait_v2); side-payload drift 36–52 → 14 m per 10 m (Skate10); kept in the CG policy on `main` |
| 5. Gyro-bias handling at deploy | `final.pt` wrapper | A gyro with a small constant bias makes the integrated yaw drift. `DriftHold` calibrates the bias while the robot stands still and subtracts it, with anti-windup (error clipped to ±0.5 rad) | Robust to sensor bias |

#### 4.1.5 Gain choice and checks

- The deploy loop uses gain 2.0 (training's reference loop used 0.5), because the policy under-responds to tiny yaw commands. Flat 20 s straight runs, mean heading drift / lateral drift per 10 m:

    | Gain | Heading drift | Lateral drift per 10 m |
    |---|---|---|
    | none | 15.0° | 1.30 m |
    | 0.5 | 7.1° | 0.72 m |
    | 1.0 | 3.6° | 0.42 m |
    | **2.0** | **1.0°** | **0.16 m** |

    The output is always clipped to ±0.5 rad/s, inside the trained range.

- `drift_check.py` is our standard test: straight runs at 2, 4 and 7 m/s, with payload and side CG offsets, at two simulator time steps.
- We found that apparent low-speed drift at a 0.01 s time step was an evaluator artefact (wrong gyro at coarse steps), so drift is judged at the official step.

#### 4.1.6 Pros and cons

- **Pros:** works without new sensors and keeps the input contract. Commanded turns are untouched. Fixes the cause (the missing heading), not the symptom. The learned version lets the policy plan its correction with the gait.
- **Cons:** relies on the gyro (bias must be handled). The wrapper is a stateful part of `final.pt` that the organisers must run as declared. Heading error is clipped, so a very large disturbance is corrected slowly.

### 4.2 Gait optimisation: why we changed it, what went wrong, and how it helped

The wheels alone stop at about 3.44 m/s (40 rad/s × 0.086 m). Above that the body can only go faster if the legs sweep the wheel hubs backward while the wheels roll: body speed ≈ wheel rolling speed + hub sweep speed. Each stroke is 0.2–0.3 m long, so the leg must lift and swing forward to repeat it. That makes a gait with short wheel air phases. Every gait change below was made to get more, cleaner thrust from that sweep without falling.

| Stage | Why we changed | Problems we had | What we did | Benefit |
|---|---|---|---|---|
| **1. Rolling only** (to 7 Nov) | First safe policy | Hard limit 3.25–3.44 m/s | Penalties kept the wheels down | Stable baseline submission (3.25 m/s) |
| **2. Skating / flying trot** (runs 1–14) | Rolling could never beat 3.44 m/s | Penalties against lifting a wheel made strokes a net loss; noise blew up when two ramps ran together | Leg-lift penalties fade above 2.5–3.4 m/s commanded; `speed_beyond_rolling`; skate-practice lane | **Skating emerged** in run 3: 4.2 → 4.9 m/s, about 1.4 m/s added by the legs |
| **3. Coordinated stroke** (runs 9–13) | Speed stuck near 4.9–5.1 m/s | Measured: calves at 102–127 % of no-load speed and pressing into their hard stop; in the front legs the knee pushed the hub *forward* while the thigh swept it back, in 54–74 % of stance (wasted effort, body bobbing) | `joint_stop_proximity` and overspeed penalties move work from calf to thigh. `coordinated_stroke` pays the hub's real backward speed from thigh and knee together, discounted for vertical bobbing. Then paid only past rolling speed, with a looser bob tolerance; smoothness costs eased above 4 m/s | 5.12 → 5.59 m/s (run 13), 0 falls in 100 evaluator runs |
| **4. More time on the ground** (run 14) | At 7 m/s no wheel touched the ground 53 % of the time, so average thrust was only about 25 N | — | Stroke reward averaged over all four legs, so a wheel that stays down longer earns more (weight 5); air-time reward halved | **5.78 m/s** evaluator, 5.92 m/s cruise |
| **5. Load sharing and longer strides** (Skate10, CG runs) | Plateau near 5–6 m/s | Rear thighs almost unused (0–8 % at their torque limit); later checkpoints stepped faster (5.4 Hz) with shorter strides and got slower. Speed tracked rear-thigh stroke amplitude (r = 0.77), not cadence | `actuator_saturation` load sharing (KAIST Hound); stride fix: air-time reward 0.4 → 1.0, vertical-bounce penalty eased at speed, speed cap tied to measured speed | CG policy 4.4 → 6.05–6.20 m/s |
| **6. Gallop, rear-thigh drive** (CG-V2) | Videos: wheels too close before a gallop; front legs doing the rear's job | Front thigh share of power 0.65 at 4 m/s in the scratch version | Per-leg stroke weights (rear 1.3, front 0.7); `front_thigh_economy`; longer flight cap; footfall monitor | Rear-thigh power 62 → 75 W; 6.12–6.22 m/s |
| **7. Diagonal walking when needed** (professor, v2) | Flight and odd footfalls are unstable; xTerra's review banned flight; sideways moves, turns and kerbs need legs | Turning and sideways were never learned in v1; run 1 of v2 hacked the stepping reward by stepping in place | Roll on four wheels when rolling is enough. Step with diagonal pairs only when legs are needed (`leg_need`: above rolling speed, sideways or turn command, real obstacle). `gait_pattern` penalises other pairs and flight. Stepping pays only with real progress | Sideways and spot turns learned (ratios about 1.1 and 0.9); diagonal share about 0.84 of stepping; flight below 6 % |

**What the gait work bought overall:** from 3.25 m/s rolling to 5.8–6.2 m/s with legs, with 0 falls in the official evaluator, plus sideways stepping and spot turns. The main lesson was that **measuring motor limits and footfalls** (which joint is saturated, how long each wheel is down) pointed to the right change, where adding thrust rewards blindly did not.

### 4.3 The predictor network: what it predicts and how it improves accuracy

#### 4.3.1 Why a predictor
The policy is blind and has no velocity sensor, no force sensors and no payload information. Several things it needs to stay upright are not directly in its input:

- its real speed (wheels slip and skate above 3.44 m/s, so wheel speed is not body speed);
- the payload's mass and where its CG sits;
- which wheels are on the ground and how hard they press;
- how slippery the ground is.

With 6 frames (0.12 s, under half a stride) these cannot be inferred reliably. An off-centre payload shows only as a steady lean and load pattern over whole strides. So we lengthened the history to **50 frames (1 s, about 3 strides)**; the rules allow choosing the history length. We added networks whose only job is to estimate these quantities.

#### 4.3.2 The design on `main` (CG policy, iteration 34,900)
Everything runs inside `final.pt` from the standard 60-number frames:

```
50 frames x 60 inputs
 |- newest 6 frames ---------> LSTM (128) ----------------------+
 |- newest frame (60) ------------------------------------------+
 |- P1: 1-D CNN predictor (20 values, detached) ----------------+
 |- Layer A: physics wrapper (exact formulas) ------------------+--> MLP head (512-256-128) --> 16 actions
 |- Layer B: P2 1-D CNN (24 values + 6 confidences, detached) --+
 |- Layer C: derived quantities (28 values) --------------------+
```

**Layer A, physics wrapper: what can be computed exactly.** Principle: use exact physics wherever the input allows; use a network only where it doesn't.

| Quantity | How | Measured accuracy vs simulator truth |
|---|---|---|
| Joint torques (16) | PD law + DC-motor torque–speed clip, an exact copy of the actuator | 0.03 N·m median |
| Leg kinematics, wheel contact points | Forward kinematics from joint angles | exact geometry |
| Wheel contact forces (normal + traction, 12) | Leg statics through the contact Jacobian (damped least squares) | 3–5 N median below 5 m/s; 26 N (42 %) above |
| Contact flags (4) | From normal force | 85–95 % below 5 m/s; 58 % above |
| Mass | Window mean of total normal force ÷ g | 1.3 kg median, −1 kg bias |
| CG horizontal position | Centre of pressure over the window | 1.7 cm median |
| Body velocity | Leg odometry (a gripping wheel's ground point does not move) | 0.01–0.06 m/s below 5 m/s; 2.5 m/s above (wheels skate) |
| CG height | Moment balance | 12–16 cm off: unusable alone |

**Layer B, predictor P2: what physics cannot give.** A 1-D CNN (117 → 96 → 96 → 64 channels over time) reads all 50 frames plus the Layer A features. It outputs:

| Output | Dims | Kind |
|---|---|---|
| Velocity residual | 3 | correction on odometry, needed above about 3.5 m/s |
| Contact-force residuals | 12 | correction, needed above 5 m/s |
| Contact-logit residuals | 4 | correction |
| Mass residual | 1 | correction |
| CG horizontal residual | 2 | correction |
| **CG height** | 1 | learned directly |
| **Friction coefficient μ** | 1 | learned directly; visible only when a wheel slips |
| Confidences (log-variances) | 6 | for v_x, mass, CG x/y, CG height, μ |

Final value = physics value + learned residual.

**Layer C, derived features (28):**

- corrected body and ground-frame velocity; mass; whole-body CG (x, y, height);
- centripetal acceleration and centrifugal force; path curvature;
- distances from the CG to the left and right wheel lines;
- **tip-over ratios** (lateral and longitudinal: 1 = wheels about to lift);
- load-transfer ratio; friction use per wheel;
- the CG band's safe and limit heights at the current speed, and the margin to them.

**P1**, the earlier Skate10P predictor (velocity 3; payload 8: added mass, total mass, CG x/y/z, 3 inertia values; wheel contact 4; friction 1; 4 confidences), stays as a second, independent module.

#### 4.3.3 How it is trained

- **Supervised, separate from the policy.** The simulator knows the true values (velocity, contact forces, payload, CG, friction), so each predictor learns from them with its own loss and optimiser:
    - regression with a learned confidence (Gaussian likelihood) for velocity, mass, CG and friction;
    - cross-entropy for contacts;
    - friction weighted ×0.25 because it is only observable during slip.

    Each output is scaled by a running average so velocity does not dominate the small CG values.

- **Detached.** The policy reads the predictions but its gradient never changes them. A CG estimate stays a CG estimate instead of becoming whatever helps the reward.
- **Trained on predictions, not truth.** The actor always sees the *predicted* values with their confidences, so it learns how much to trust each (for example, friction only right after a slip).
- **Warm-up first:** the predictor trains alone (policy frozen) before the joint fine-tune. New inputs enter the head with zero weights, so the policy is unchanged at the switch.
- **Labels averaged over physics substeps**, because single-substep contact readings flicker.

#### 4.3.4 How it improves accuracy and robustness (evidence)

1. **Estimation accuracy** (one-shot v2, iteration 9,400, training data):

    | Estimate | Error |
    |---|---|
    | CG horizontal | 0.4–0.5 cm |
    | CG height | 0.8 cm |
    | Payload mass | 0.2–0.3 kg |
    | Body speed | 0.12 m/s below 1 m/s; 0.18–0.21 m/s at 1–5 m/s |
    | Wheel-contact accuracy | 92–95 % |
    | Friction | 0.17–0.21 |

    Before the predictor, the robot had no information about any of these.

2. **On/off test** (same policy, MuJoCo, 26 Nov): with the predictor switched off, the robot
    - **fell** in the 250 N side push with 10 kg (it survives with it on);
    - lost 0.33 m/s on flat ground and 0.75 m/s on rough ground;
    - turned worse at 5 m/s (0.41 vs 0.49).

    The policy relies on these estimates to react to disturbances.

3. **Payload and drift:** with the 50-frame predictor, Skate10 cut drift with a side payload from 36–52 m to 14 m per 10 m. The CG policy built on it went 0 for 12 obstacle runs with a 10 kg corner payload (iteration 11,000) and holds 5.0–5.1 m/s with 10 kg (iteration 34,900).
4. **Safety features the policy could not have otherwise:** tip-over ratios and the CG-band margin let the policy see how close it is to rolling over or crouching too low, *before* it happens. That is how the CG rules (section 4.4) can be followed blind.

#### 4.3.5 Limits we found

- Speed, contact, force and friction estimates still miss their accuracy targets at speed (physics assumptions break when wheels skate).
- The CG policies use joint velocity directly, so they are sensitive to sensor noise: fine at the trained noise, but they collapse beyond about 5× it (found through a bug in our own tester).
- Spot turns measured slightly better with the predictor off: one weak estimate may mislead slow turns (open question).

### 4.4 CG optimisation

**What we control.** The true whole-body CG, payload included (MuJoCo `subtree_com`):

- its horizontal distance **d** from the trunk centre;
- its height **h**;
- its margin to the wheel support area.

**Mass budget**

- Trunk 8.08 kg; legs 14.83 kg (65 % of the robot); 34.9 kg with 12 kg of payload.
- Unloaded stance CG: 3.06 cm behind the trunk centre, about 35 cm high.
- A payload alone moves d by at most about 5.7 cm (worst case, rear). Only posture and motion can move it past 8 cm.

**Steps**

1. **CG height band** (CG run, 15 Nov):
    - lower floor h_lo 0.24–0.28 m;
    - safe height about 0.48 m and limit about 0.52 m across 1–6.5 m/s, measured from simulation sweeps;
    - re-measured live during training;
    - a function of speed only (a speed-and-yaw band over-constrained the robot).
2. **Floor at half height** (second meeting): `cg_height_limits` keeps h above h0/2 at all times, and within −5/+4 cm of stance height while moving.
3. **No bobbing** (third meeting): `cg_vertical` penalises the CG's vertical speed and its deviation from a 1 s average.
4. **CG zones** (third and fourth meetings), around the trunk centre:

    | Zone | d | Effect |
    |---|---|---|
    | 1 | ≤ 5 cm | reward (+2) |
    | 2 | 5–8 cm | linear penalty to −3 |
    | 3 | > 8 cm | quadratic penalty |
    | 4 | outside the wheel area | very large penalty |

    The team chose 8 cm as the bound (the professor's starting value was 7 cm).

5. **Speed gate** (25 Nov): speed rewards pay in full only while d ≤ 8 cm, fading to 0 at 10 cm.
6. **Support margin** (26 Nov): penalty when the CG comes within 8 cm (moving) or 10 cm (standing) of the wheel-area edge. Added because the 5th-percentile margin fell from 15.4 to 10.6 cm while d stayed small (the wheels were pulling in).

**Results**

- d inside 8 cm 99.3 % of the time.
- CG height on target; no falls from CG excursions in the goal checks.

**Cost.** Flat top speed slid from 4.73 to 4.38 m/s after the stronger CG rules (7,700) and other changes landed together. Partly recovered to 4.59 after a turn-limit fix.

### 4.5 Kerbs (10 cm obstacles, larger than the 8.6 cm wheel radius)

- **Failure mode** (MuJoCo replay, 2 m/s with 10 kg): the front wheel hits the kerb face; the rear legs extend; the body pitches over the stuck wheel and flips within 0.3 s.

**Steps in v2**

| Iteration | What | Result |
|---|---|---|
| 5,000 | `swing_clearance` around kerbs; kerb tiles 15 → 25 % of the terrain | — |
| 5,300 | Terrain rows saved in checkpoints (bug: every resume had reset all robots to the easiest row) | — |
| 7,600 | Kerb runs capped at 2.5 m/s; `wheel_stumble` | — |
| 7,700 | `stumble_lift` (fired too rarely) | — |
| 8,300 | **Kerb package from `constrained_test`**: edge-strike detector (contact normal > 45° from vertical, > 30 N); `kerb_lift`; `ride_attitude_rate` damps pitch/roll for 0.6 s after a hit; pose penalties paused on the struck leg | Training kerb success 52 → 61 %; kerb terrain level 1.3 → 2.5 |
| 8,800 | Wheel contact stiffness set to the evaluation model's (section 4.6) | — |

The MuJoCo 10 cm kerb test at 2 m/s with 10 kg **still fails** (to update).

### 4.6 Matching training physics to the evaluator (25–26 Nov)

1. **Contact stiffness:** training used soft wheel contacts (solimp width 0.023 m from the starter); the organisers' model uses MuJoCo's hard default (0.001). Every kerb hit in training was cushioned. Training now uses 0.001.
2. **Contact friction model (condim):** training used sliding friction only; the evaluation wheels also have twisting (0.02) and rolling (0.01) friction.
    - A/B test on one policy: rolling friction alone cost **0.7 m/s** of top speed (5.19 → 4.49) and caused the 10 cm kerb fall.
    - Training now uses condim 6 with the evaluation values.
3. **Tester noise bug (16 Nov):** our live MuJoCo testers added 4–20× the trained sensor noise, which made CG models look broken. Fixed.

### 4.7 Turning and the curriculum gates

**The problem.** The turn-rate cap repeatedly swung between "stuck" and "runaway":

- runaway: 0.3 → 2.0 rad/s while spot turns degraded 1.00 → 0.46;
- stuck at 0.3 for 900 iterations.

**Fixes, in turn**

1. Judge a 0.5 s average instead of the instantaneous rate.
2. A separate small-turn check.
3. Limit that check to ≤ 2 m/s.
4. An absolute error floor.
5. Tighter pass/retreat bars (25 %/45 %, then 20 %/30 %).
6. Fast runs ask only physically possible turns: lateral acceleration 3 m/s².

**Banking.** A reward for leaning into turns (`bank_into_turn`) and a penalty for the wrong lean (`bank_error`, target from the commanded speed). Bank went 2.5° → 4.6° against a 7.1° target.

**Result.** Spot turns recovered to 0.92 / 0.97 (0.5 / 2 rad/s) by 9,600. Turning at 5 m/s is still about 0.4–0.5.

---

## 5. Research papers behind our approaches

*Confirmed from our paper notes, code citations and chat history. Rows marked ⚠ need the exact title or ID added by hand.*

### 5.1 Papers we took methods from

| Paper | ID / link | What we used |
|---|---|---|
| Mishra, Raj, Xiao, Manocha, **HACL: History-Aware Curriculum Learning for Fast Locomotion** | arXiv 2505.18429 | Grid curriculum (approach 1); command history; leash idea |
| Bjelonic et al., **Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots** (IROS 2021) | arXiv 2010.06322 | Leg-utility reward; leg-position + wheel-velocity action split; skid-steer limits |
| Chamorro et al., **RL for Blind Stair Climbing with Legged and Wheeled-Legged Robots** (ICRA 2024) | arXiv 2402.06143 | Position-goal task, stall penalty, progress-based terrain curriculum |
| **CaT: Constraints as Terminations** | arXiv 2403.18765 | Knee/thigh ground contact ends the episode; self-collision handling |
| **Actuator-constrained RL for high-speed quadrupeds (KAIST Hound)** | arXiv 2312.17507; IEEE RAM 2025, DOI 10.1109/MRA.2024.3487322 | Motor torque–speed envelope, `actuator_saturation` load sharing, derated torque, running starts, in-network estimator |
| **MUJICA: multi-skill unified control for wheeled-legged robots** (Go2-W) | arXiv 2605.13058 | Estimator design with a short history; motor-limit constraint; teammate's `MUJICA` branch |
| **AttnWalk** (attention + reward-predicted curriculum, wheel-legged) | IEEE 11695297, DOI 10.1109/TIE.2026.3722976 | Second source for the in-network velocity estimator; longer-history argument |
| ⚠ IEEE document **11385280** (turning / banking) | IEEE 11385280 | Lean-into-turn target atan(0.6·v·ω/g), eq. 4 (Skate10) |
| Gu et al., **SKATER** | arXiv 2601.04948 | Alive bonus; feet-too-near / too-far terms |
| Cheng et al., **roller-skating with AMP-PPO** | arXiv 2607.10815 | Filtered speed tracking; stride surge/dip tolerance |
| Mittal et al., **Symmetry considerations for learning task-symmetric robot policies** | arXiv 2403.04359 | Left/right mirror augmentation (built into rsl_rl) |
| Rudin et al., **legged_gym** | arXiv 2109.11978 | Terrain curriculum; feet air-time reward |
| Lee et al., **ETH wheeled ANYmal** (Science Robotics 2024) | arXiv 2405.01792 | Stance-height target; passive legs while rolling |
| Wang et al., **Learning to Recover: dynamic reward shaping with wheel-leg coordination** | arXiv 2506.05516 | Wheel anti-oscillation: wheel action scale and action-rate scoping |
| Liu et al., **FLORES** | arXiv 2507.22345 | Observation history; hip-anchor posture; MuJoCo validation before hardware |
| **Walk These Ways** | arXiv 2212.03238 | Auxiliary terms (thigh/calf collision) |
| **ATRos: energy-efficient agile locomotion for wheeled-legged robots** | arXiv 2510.09980 | Gallop branch: PPO variant and network (PRPN) reference |
| Cheng et al., **Extreme Parkour** | arXiv 2309.14341 | Capped linear forward-progress reward |
| **CTBC** (impact-triggered leg lift) | arXiv 2509.02986 | Kerb reflex: lift on large horizontal wheel force |
| **N-P3O** (ETH, constrained PPO, wheeled-legged) | arXiv 2309.15430 | `constrained_test`: joint-speed constraint at about 75 % of the limit |
| Kim et al., constrained RL | arXiv 2308.12517 | `constrained_test`: orthogonal-velocity constraint |
| Spot flat config (Isaac Lab) | arXiv 2504.17857 | Speed-scaled tracking weight |
| Battery-aware CoT | arXiv 2509.06342 | Cost of transport with an I²R (copper loss) term |
| Wheeled-legged sideways stepping study | arXiv 2601.10723 | Sideways needs stepping; skid steer saturates at high friction |
| Skating reward study | arXiv 2606.31807 | Skate reward design (without it the robot stepped instead of skating) |
| UniLab Go2-W | arXiv 2605.30313 | Reference penalty weight |

### 5.2 Papers we reviewed and decided not to use (with reasons)

| Paper | ID | Reason |
|---|---|---|
| Symmetry-guided gait transitions | arXiv 2403.10723 | Method breaks our single-policy rule; reward ideas only |
| Mixture of experts for a blind wheeled-legged quadruped | IEEE 10680005 | Policy switching is not allowed |
| Jumping via NMPC + DE optimisation | arXiv 2602.21612 | Model-based, not RL |
| ETH deep RL for wheeled-legged quadrupeds (CLAWAR 2022) | Springer 10.1007/978-3-031-15226-9_14 | Abstract only |
| Pegasus hybrid motion control (IEEE CASE 2025) | — | MPC at 0.1–0.2 m/s |
| Thigh-use / teacher methods: Tao et al.; kickstarting; APEX; Rapid Locomotion | arXiv 2609.13289, 1803.03835, 2505.10022, 2205.02824 | Teacher and action-prior blending tested in MuJoCo and rejected (dead band) |
| Lipschitz-constrained policies | arXiv 2410.11825 | Would add lag to impact reactions |
| CBF safety filter | arXiv 2510.14959 | Evaluator runs the raw policy |

⚠ Two curriculum sources are cited in our two-fold design doc only as "Paper 1 (ACS)" and "Paper 4 (S-Cheetah)", and need their full references. The chat history suggests Paper 1 is probably KAIST Hound (arXiv 2312.17507): its command scheduling is what our command "leash" follows.

---

## 6. Rewards and penalties of the policy submitted on `main` *(final list to update)*

The submission on `main` (merged 22 Nov, commit `dca04ee`) is the **CG policy, iteration 34,900**, task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, trained from scratch. The list below was read from `main`'s own task configuration: **60 active terms**.

- Weights are per second of simulated time; positive = reward, negative = penalty.
- "Speed-gated" terms fade between 2.5 and 3.4 m/s commanded, so leg strokes are not punished at speed.
- "Agility-relaxed" terms ease under sideways and turn commands, so stepping is not punished.

### 6.1 Command tracking

| Term | Weight | What it does |
|---|---|---|
| `track_lin_vel_x` | +1.0 | Forward speed, exponential kernel; tolerance 25 % of the command (0.1–2.5 m/s) |
| `track_lin_vel_x_lin` | +0.3 | Forward speed, linear kernel whose width grows with the command |
| `track_lin_vel_x_filtered` | +0.5 | Forward tracking on a low-pass filtered speed, so stroke surges are not punished (AMP skating paper) |
| `low_speed_linear` | +4.0 | Linear speed tracking at every speed: each 0.1 m/s closed earns the same |
| `low_speed_precision` | +0.5 | Tight kernel (0.15 m/s) for commands up to 3 m/s |
| `speed_beyond_rolling` | +2.0 | Credit for every m/s above 3.2 m/s, up to the command |
| `track_avg_lin_vel_xy` | +0.5 | 1 s-averaged velocity tracking (fair to stride gaits) |
| `track_lin_vel_y` | +1.5 | Sideways speed, exponential |
| `track_lin_vel_y_lin` | +1.2 | Sideways speed, linear |
| `track_ang_vel_z` | +1.5 | Turn rate, exponential |
| `track_ang_vel_z_lin` | +3.0 | Turn rate, linear (constant gradient at any error) |
| `directional_progress` | +1.0 | World-frame progress along the commanded direction |
| `off_direction` | −0.5 | World-frame motion away from the commanded direction |
| `com_forward_progress` | +2.0 | Whole-robot (payload included) CG velocity along the command |
| `com_off_direction` | −0.5 | Whole-robot CG velocity perpendicular to the command |
| `segment_position_goal` | +2.0 | Reaching the moving position goal of each command segment (Chamorro) |
| `position_progress` | +0.5 | Closing the gap to the position goal |
| `position_stall` | −1.0 | Stopped while commanded to move and behind the goal |

### 6.2 Drift (heading)

| Term | Weight | What it does |
|---|---|---|
| `heading_hold` | −5.0 | Heading error against the commanded heading (≤ 0.5 rad), any motion command |
| `straight_line_bias` | +4.0 | Low filtered yaw rate and sideways speed on straight fast commands |

### 6.3 Speed and gait (leg strokes)

| Term | Weight | What it does |
|---|---|---|
| `coordinated_stroke` | +5.0 | Backward hub sweep from thigh and knee together, past rolling speed; discounted for vertical bobbing |
| `stance_leg_push` | +0.6 | Grounded legs pushing the hub back while their wheel spins near its limit |
| `diagonal_stroke` | +0.4 | Exactly one diagonal pair in the air, at speed |
| `stride_air_time` | +1.0 | Air time 0.1–0.3 s per touchdown, at speed (longer strides) |
| `leg_utility_swing` | +0.5 | Bjelonic leg utility: legs lift only when useful |
| `neighbor_swing` | −0.5 | Two neighbouring legs in the air at once |
| `wheel_air_dwell` | −1.0 | Wheels in the air when not needed; speed-gated |
| `wheel_contact_cycles` | −0.005 | Frequent touchdowns; speed-gated, agility-relaxed |
| `touchdown_slip` | −0.02 | Wheel landing with a speed mismatch to the ground |
| `soft_landing` | −0.002 | Peak impact force at touchdown |
| `ground_reaction_force_moving` | −0.00002 | Excess ground force while moving; speed-gated |

### 6.4 Centre of gravity and tipping (professor's first meeting)

| Term | Weight | What it does |
|---|---|---|
| `cg_band_inside` | +0.5 | **Constant** reward while the CG height is inside the speed-dependent band (h_lo < h < h_safe(v)) |
| `cg_band_violation` | −1.0 | **Proportional** penalty above the band (0 at h_safe, 1 at h_limit); below the floor, ×4 quadratic |
| `tip_margin_lateral` | −3.0 | Rollover ratio a_lat·h/(g·d) above 0.5 |
| `tip_margin_longitudinal` | −1.5 | Nose-dive / wheelie ratio above 0.5 |
| `load_transfer` | −1.0 | Left/right load-transfer ratio beyond its start value |
| `friction_use` | −0.5 | A wheel using more than 80 % of its grip (about to slip) |
| `base_height` | −15.0 | Body height error; eased at speed so the CG band sets the height there |

### 6.5 Posture and safety

| Term | Weight | What it does |
|---|---|---|
| `fall` | −250 | Episode ends: tilt > 70°, a knee/thigh or trunk on the ground (Constraints-as-Terminations), or a blown-up state |
| `alive` | +0.5 | Per step survived |
| `flat_orientation` | −2.5 | Body tilt against a lean-into-turn target atan(k·v·ω/g) |
| `ang_vel_xy` | −0.05 | Roll/pitch rate, scaled up at speed |
| `lin_vel_z` | −2.0 | Vertical body speed; eased above a 5.5 m/s command for flight strides |
| `hip_excess` | −2.0 | Actual hip angle beyond ±0.419 rad (θ/2) |
| `joint_deviation_hip` | −0.4 | Hips away from default; speed-gated, agility-relaxed |
| `joint_pos_penalty` | −0.5 | Leg pose away from default (×15 when standing) |
| `stand_still` | −0.5 | Pose error when commanded and measured still |
| `no_command_motion` | −0.005 | Creeping while told to stand |
| `knee_clearance` | −3.0 | Knee closer than 12 cm to the ground under it |
| `stance_width` | −1.0 | Wheel track outside 0.22–0.55 m |
| `self_collision` | −1.0 | Leg bodies touching another robot body |
| `self_collision_barrier` | −2.0 | Lower-leg segments closer than 19 cm (same side) / 10 cm (cross); legs may come close, only near-contact costs |
| `joint_stop_proximity` | −5.0 | Leg joints within 0.1 rad of a hard stop |
| `hip_thigh_overspeed` | −2.0 | Hip/thigh speed above 90 % of no-load speed |
| `calf_overspeed` | −2.0 | Calf speed above 90 % of no-load speed |

### 6.6 Energy and smoothness

| Term | Weight | What it does |
|---|---|---|
| `cost_of_transport` | −0.4 | Power per (weight × speed); eased for skating commands |
| `joint_torques` | −0.00002 | Sum of squared torques |
| `action_rate` | −0.06 | Change of leg actions; eased above 4 m/s |
| `smoothness` | −0.03 | Leg action jerk; eased above 4 m/s |
| `wheel_action_rate` | −0.0075 | Change of wheel actions (lighter than legs) |
| `wheel_action_smoothness` | −0.00375 | Wheel action jerk |

### 6.7 How the reward set evolved

- **Skate runs (to 14 Nov):** about 40 terms. These are the base of `main`'s set (tracking, strokes, position goal, drift terms).
- **Skate10 additions:** knee termination and clearance, lean, learned heading hold, whole-body COM progress, self-collision barrier.
- **CG policy (`main`):** the CG band (constant + proportional, as the professor asked), tip-over margins, load transfer, friction use, hip excess. 60 terms.
- **Later lines** (not submitted on `main`): CG-V2 added rear-thigh drive and a virtual skin. The one-shot v2 run in training now has 37 terms, after pruning, with the professor's CG zones, diagonal walking and kerb package.

The full catalogue of every function ever written, including the 69 removed, is in `REWARD_FUNCTION_CATALOG.md`.

---

## 7. Points from the professor's meetings

*Dates for meetings 2–4 are inferred from when the changes were made (git history and run logs).*

### Meeting 1 (14 Nov)

1. Contact forces and centrifugal force: inverse kinematics of joints and wheels, acceleration data.
2. Radius of curvature → acceleration.
3. CG range for turns and for straight lines.
4. While turning, follow the arc with a natural banking motion.
5. Change the knee values automatically as the CG changes.
6. Try both a proportional and a constant reward for CG values.
7. Not COM: we need the CG.
8. The range can be set by us at first; later make it a learnable parameter.
9. Sideways leg movement must be very small: clip the angles so it never moves too much.
10. Hip and knee are free angles.
11. With a 9-axis IMU, CG could come directly from the magnetometer; otherwise calculate it.
12. Legs coming close together is actually good.

### Meeting 2 (around 23 Nov; implemented in one-shot v1)

1. Lower bound h/2.
2. Minimise the use of the forward legs.
3. For the forward hips, add a limit so they stay parallel with the base.
4. CG bounded between the contact points.

### Meeting 3 (24 Nov; one-shot v2 plan)

1. Implement diagonal walking.
2. Penalise sudden changes in CG; it should not go up and down unnecessarily.
3. Use the hip joint only for vy or in a sideways push.
4. Implement a 7 cm CG circle: quadratic penalty outside it, a penalty close to it, proportional otherwise.
5. Put robustness evidence in the presentation.
6. Pebble terrain; randomise reaction forces (to simulate mud); a band of elasticity; slippery plus mud.
7. Conditional locking of the wheels in low friction.

### Meeting 4 (25 Nov; applied at iteration 7,600)

1. Take the projection of the trunk and put a quadratic penalty if the CG is outside it. Remove the hip penalty there.
2. If the CG is between the trunk and the 7 cm circle, use a proportional penalty and reduce the hip penalty.
3. Observe the moment of inertia during impacts with obstacles.
4. Proceed with the 50-frame history ("his50") predictor network.

---

## 8. How we implemented the professor's ideas: results, pros and cons

Status: ✅ implemented · ◐ partly · ✗ not yet.

### Meeting 1

| # | Idea | Status | How we implemented it | Results | Pros | Cons / limits |
|---|---|---|---|---|---|---|
| 1 | Contact and centrifugal forces from kinematics | ✅ | Physics wrapper inside the actor: PD-law torques, contact forces via the leg Jacobian, centre of pressure, leg odometry; tip-over ratio from lateral acceleration × CG height | Torques exact; contact forces good below 5 m/s; odometry good below 3 m/s | Exact physics instead of learned guesses; no extra sensors | Degrades at high speed; sensitive to joint-velocity noise (CG models collapse beyond about 5× the trained noise) |
| 2 | Radius of curvature → acceleration | ✅ | Lateral acceleration = v·ω; turn commands capped at 3–4 m/s² in training; deploy clamp \|ω\| ≤ 3/\|v\| | No rollovers in turning checks | Physically grounded limit; prevents impossible commands | Limits turning at speed (about 0.6 rad/s at 5 m/s) |
| 3 | CG range for turns and straight lines | ✅ | CG height band from 92k turning and 566k obstacle simulations; re-measured live in training; speed-only | CG height on target | Data-driven band; adapts during training | A band in speed and yaw rate over-constrained the robot, so turning is left to the tip-margin terms |
| 4 | Natural banking in turns | ✅ | Lean target atan(0.6·v·ω/g) (Skate10); `bank_into_turn` +1.5 and `bank_error` (v2) | Bank 2.5° → 4.6° against a 7.1° target | Robot now leans into turns | The first `bank_error` used measured speed and taught the robot to slow down (fixed: commanded speed); still under target |
| 5 | Knees adapt to the CG | ◐ | CG band crouch costs and `knee_height` floors depend on speed and turning; the predictor's CG estimate is an input, so the policy can adapt | Knee floor held; no knee contacts in goal checks | Learned, not hand-coded | No explicit CG → knee mapping |
| 6 | Proportional vs constant CG reward | ✅ | Both: constant +2 inside 5 cm (zone 1), proportional penalty 5–8 cm | CG inside 5 cm about 78–80 % of the time | Smooth gradient plus a clear target | Constant reward doubled at 7,700 together with other changes; possible speed cost |
| 7 | CG, not COM | ✅ | True whole-body CG including payload (`subtree_com`); predictor trained on CG labels | CG xy error 0.4–0.5 cm; height 0.8 cm | Payload included | — |
| 8 | Range learnable later | ◐ | Band and curves re-measured from rollout statistics during training | — | Range follows the policy | Not a learnable network parameter yet |
| 9 | Sideways leg movement small, clipped | ✅ | Hip action clip ±0.419 rad (θ/2 = 24°); `hip_limit` always on | Hip 99th percentile 0.35–0.37 rad | Hard guarantee | Limits sidestep size and catching steps |
| 10 | Hip and knee free | ✅ | Thigh and calf free; hips free only when needed | — | Gait freedom | — |
| 11 | 9-axis IMU / magnetometer | ✅ (checked) | The problem statement gives only gyro and gravity direction; no magnetometer in the model; a magnetometer gives heading, not CG. So CG is calculated (physics wrapper + predictor) | — | Rules respected | — |
| 12 | Legs close together is good | ◐ → revised | No penalty on close legs, only a minimum distance (wheels ≥ 0.26 m) | — | More agility | Wheels later tucked in, cut the tipping margin and caused rollovers in early runs; `stance_width` (≥ 0.34 m) and `support_margin` were re-added |

### Meeting 2

| # | Idea | Status | How | Results | Pros | Cons |
|---|---|---|---|---|---|---|
| 1 | Lower bound h/2 | ✅ | `cg_height_limits` absolute floor h0/2 (stance height with this payload), plus a moving floor of −5 cm | Below-half-stance time about 0.015 % | Prevents the sinking trunk seen in CG-V2 videos | Constrains low crouches over obstacles |
| 2 | Minimise the forward legs | ✅ | Gallop: rear-weighted stroke and `front_thigh_economy`; v2: `wheel_fore_aft_range` and front-thigh limits | Rear-thigh power 62 → 75 W (CG-V2) | Uses the stronger rear drive; fewer nose dives | The front leg must still lift at kerbs: pose penalties are paused on the struck leg |
| 3 | Front hips parallel with the base | ✅ | `front_thigh_above_parallel` (−2) | — | Keeps the front clear | — |
| 4 | CG between the contact points | ✅ | Zone 4 (outside the wheel quadrilateral, ×10) and `support_margin` | Zone-4 time about 0.01 % | Directly targets tipping | — |

### Meeting 3

| # | Idea | Status | How | Results | Pros | Cons |
|---|---|---|---|---|---|---|
| 1 | Diagonal walking | ✅ | `diagonal_gait` +1, `gait_pattern` −1.5 (flight ×5), `leg_need` gate (above rolling speed, sideways and turns, obstacles) | Diagonal share about 0.84 of stepping; sideways and spot turns learned | Cheap rolling when possible, stable stepping when needed | First run was reward-hacked (stepping in place); flight still about 5.7 % at speed |
| 2 | No unnecessary CG up/down | ✅ | `cg_vertical` (−4) | Penalty steady at about −2 per episode | Smoother body | Not decreasing over training |
| 3 | Hips only for vy or pushes | ✅ | `hip_need` gate frees the hips for sideways, pushes (+1 s), turns (added later) and CG beyond 8 cm; `hip_sidestep` reward | Sideways ratio about 1.06–1.2 | Sideways finally learned | Hips freed in turns may be pulling the wheels inward |
| 4 | 7 cm CG circle | ✅ (8 cm) | CG zones around the trunk centre: 5 cm reward, 5–8 cm proportional, beyond 8 cm quadratic | 99.3 % inside 8 cm | Clear, graded rule | Trunk centre is not the true tipping reference: wheels can move inward under a centred CG (hence `support_margin`); speed slid after the CG speed gate |
| 5 | Robustness evidence | ✅ | MuJoCo goal checks every 200 iterations: 0/10 kg speed, rough ground, kerbs, 250 N push, standing push, turns, sideways; deployability gate | Pushes survived at every check since 5,800 | Independent of training rewards | Kerb test still failing |
| 6 | Pebbles, mud, elastic band, slippery + mud | ◐ | Per-wheel friction 0.15–1.5; rough heightfield; earlier grass runs with soft contact and rolling drag (runs 20–21); evaluation-matched contact | — | Wide friction coverage | No dedicated pebble terrain or reaction-force randomisation yet; grass cost about 0.4 m/s |
| 7 | Conditional wheel locking in low friction | ✗ | — | — | — | Not implemented |

### Meeting 4

| # | Idea | Status | How | Results | Pros | Cons |
|---|---|---|---|---|---|---|
| 1 | Quadratic penalty outside the trunk projection; no hip penalty there | ✅ | Zone 3 quadratic beyond 8 cm; `hip_posture` switches off at 8 cm (only θ/2 remains) | — | Hips can catch the body | — |
| 2 | Proportional between trunk and circle; reduced hip penalty | ✅ | Zone 2 linear 5–8 cm; hip penalty free up to 10°, eased band | — | — | — |
| 3 | Moment of inertia at impacts | ◐ | `ride_attitude_rate` watches roll/pitch rates for 0.6 s after a strike; payload inertia predicted (Skate10P) | Training kerb success 52 → 61 % | Targets the nose-dive flip | MOI itself not observed or logged yet |
| 4 | Proceed with the his50 predictor | ✅ | 50-frame P2 kept fully on | Off: push fall, −0.33 m/s flat, −0.75 m/s rough | Needed for robustness | Speed, contact and friction estimates miss their accuracy targets; spot turns better without it |

---

## 9. Every approach and idea: pros and cons

| Approach / idea | Pros | Cons | Verdict |
|---|---|---|---|
| HACL grid curriculum | Opens commands only where tracked well | Runaway expansion; weight collapse; slow to open speed | Replaced |
| Two-fold curriculum (caps + delivery + rho) | Independent caps; robustness only when healthy; reused in every run | Gates can run ahead of the robot or freeze; needs careful thresholds | Kept |
| Cap ceiling from MuJoCo checks | Cap can't outrun measured speed | Stalls a fresh run if on from iteration 0 | Kept, with a floor |
| Rolling-only baseline | Very stable; safe submission | Hard 3.44 m/s limit | Superseded |
| Skating / coordinated stroke | Beats the rolling limit (5.9 m/s) | Calf overspeed; wheels airborne; drift | Basis of all later gaits |
| LSTM actor over 6 frames | Memory of recent motion; small and fast | 0.12 s is under half a stride | Kept, plus a 50-frame predictor |
| Reward tuning without measurement (runs 15–18) | — | No speed gain | Lesson: measure first |
| Speed-only limit run (run 19) | Quickly showed the gait ceiling (about 6.0 m/s) | Not deployable | Useful diagnostic |
| Grass / soft-ground randomisation | Realistic ground | Cost about 0.4 m/s | Not used by default |
| Heading-hold penalty only | Simple | Policy can't see its heading | Superseded |
| Deploy-side heading-hold wrapper | No retraining; drift halved | Outside the network; depends on the gyro | Used in submissions |
| Learned heading hold (wheel slots) | Policy sees and corrects heading; contract unchanged | Gyro bias needs calibration | Kept |
| Command clamp + ramp in `final.pt` | Removed the leaderboard fall instantly | Limits the commanded range | Kept |
| Fine-tune of the best policy (Skate10) | Starts fast and stable | Inherits its asymmetries and gait limits | Used, then replaced |
| Mirror (symmetry) augmentation | Symmetric gait; balanced turning | Doubles batch cost | Kept in later lines |
| 50-frame CNN predictor | Sees payload and CG over whole strides; needed for pushes and rough ground | Some estimates inaccurate; joint-velocity-noise sensitive | Kept |
| CG physics wrapper | Exact torques and forces; no extra sensors | Noise sensitivity; poor at very high speed | Kept |
| CG height band | Measured safe heights | Over-constrains if made a function of yaw | Kept (speed only) |
| Gallop / CG-V2 fine-tune | Fastest results (6.1–6.2 m/s) | Sideways worse; scratch version stalled | Dropped with the fresh start |
| Clean baseline (one file per concern) | Easy to reason about and audit | Lost proven tuning; re-learning from zero | Current line |
| Gated staged curriculum (one-shot) | One reproducible run, skills in order | Stages can be gamed (stepping-in-place hack) | Current line |
| Diagonal walking | Stable stepping for sideways, turns, obstacles | Flight still creeps in; reward-hack risk | Kept |
| CG zones around the trunk | Clear CG target; 99 % compliance | Not the true tipping reference; may cost speed | Kept, plus `support_margin` |
| CG speed gate | No reward for fast but unstable motion | Possibly reduces stroke amplitude | Under review |
| Hip rule (θ/2 always; free when needed) | Small sideways leg motion; sideways learned | May let wheels pull inward in turns | Kept |
| Banking terms | Robot leans into turns | Measured-speed target taught slowing (fixed) | Kept |
| Small-turn and absolute-floor turn gates | Fixed runaway turn caps | Repeated tuning needed | Kept |
| Kerb package (edge-strike, lift, ride) | Lift now fires; training kerb success up | MuJoCo kerb test still fails | Kept |
| Evaluation-matched contact (stiffness, condim 6) | Training feels the evaluation's hits and rolling drag; 0.7 m/s and the kerb were lost to this mismatch | Short-term dip while adapting; slower simulation | Kept |
| Independent MuJoCo goal checks | Honest measure; best model saved by real performance | CPU time; noisy single checks | Kept |
| Teammates' constrained RL / slow-down governor | Smooth over obstacles; governor reduces impact falls | Governor is a hand rule outside the policy | Kerb ideas adopted |

---

## 10. Appendix

### 10.1 Timeline at a glance

| Date | Event (commit / branch) |
|---|---|
| 1–6 Nov | Starter repo, setup, repo rules |
| 6–7 Nov | HACL grid curriculum (`test/grid_curriculum`) |
| 7 Nov | Two-fold curriculum; skate task (Bjelonic + Chamorro); LSTM actor |
| 8 Nov | Rolling baseline submitted (3.25 m/s); runs 1–14; run 14 10,100 submitted (`ad9784b`) |
| 9–10 Nov | Runs 15–22, speed-barrier study, robustness suite |
| 10 Nov | Deploy-side heading hold (`be953e5`); retraining playbook |
| 11 Nov | World-frame task; drift check; TwoFold-Gait from scratch; paper notes |
| 12–13 Nov | gait_v2 stages; MUJICA and kachua branches; leaderboard fall found → clamp + ramp |
| 14 Nov | Professor meeting 1; Skate10 fine-tune; Skate10P 50-frame predictor; `privileged_predictor` |
| 15–16 Nov | CG physics wrapper + P2; CG scratch run; submissions 4,400 → 11,000; tester noise bug fixed |
| 17 Nov | Goal checks use the shipped clamp; 11,600 = 6.20 m/s; speed-gate fixes |
| 17–22 Nov | CG run continues to 34,900; merged to `main` (22 Nov) |
| 23 Nov | Gallop / CG-V2; clean baseline `ea5e820` on `cg_implementation` |
| 23–24 Nov | Professor meeting 2 and xTerra review meeting → one-shot v1 |
| 24 Nov | CG-V2 fine-tune 35,400 (`gallop01`); professor meeting 3 → one-shot v2 from scratch |
| 25 Nov | Professor meeting 4 (hips, CG zones); banking; CG speed gate; kerb package; contact stiffness |
| 26 Nov | condim 6 (rolling friction); support margin; predictor on/off test |

### 10.2 Glossary

| Term | Meaning |
|---|---|
| CG | Centre of gravity of the whole robot including payload |
| d | Horizontal distance from the CG to the trunk centre |
| Cap | The current maximum command trained for forward speed, sideways speed or turn rate |
| rho | Robustness level, 0–1, scaling payload, CG offset, pushes and friction |
| Goal check | MuJoCo test of a checkpoint every 200 iterations with the official driver |
| Ratio | Achieved ÷ commanded (1.0 = perfect) |
| θ/2 | Hip limit, half the joint range = 24° (0.419 rad) |
| Flight | All four wheels in the air |
| CoT | Cost of transport: energy per unit weight per metre |
| condim | MuJoCo contact friction dimensions (3 = sliding only; 6 = sliding + twisting + rolling) |
