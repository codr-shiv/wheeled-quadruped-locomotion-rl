# DHAV-Hy curriculum plan

How to train the DHAV-Hy robot with the final 44-term reward set (`REWARD_REFERENCE.md`): what the robot is asked to do, in what order, how training decides it is ready for more, and how the result is checked. The document starts from the basics, so it can be read without knowing the earlier branches.

Version 2.5, 2026-11-27, final (2.1 removed stairs; 2.2 matches reward reference v2.0 and explains how the CG band starts; 2.3 records the team's decisions on the pose command, the leg actuator curve, lane shares, rolling resistance and the deploy wrapper's state; 2.4 applies the audit of `cg_implementation` and `constrained_test`; 2.5 matches reward reference v2.3 after the reward audit; 2.6 records the team's decisions D1-D19 and matches reward reference v2.4). Version 2.0 applies the lessons of the team's implementation guide, the one-shot v2 run log, the CG implementation plan, the retraining playbook, SPEED_PLAN, MASTER_PLAN and FINAL_AUDIT. What changed from 1.3, and why, is listed in section 17.

**In one paragraph.** One training run from scratch, in five stages: stand, roll, trot, speed, polish. In each stage the robot is asked for a little more: faster commands, taller and faster obstacles, harder pushes, more off-centre payload. Training measures how well the robot tracks its commands, raises the difficulty only when the robot copes, lowers it when it stops coping, and **moves only one difficulty dial at a time**. At the end the top speed is frozen and the robot is polished at that speed. The final model is chosen by tests in MuJoCo (the evaluator's simulator), never by the training reward.

---

## Part A. The basics

### A.1 What training looks like

| Term | Meaning here |
| --- | --- |
| **env** | one simulated robot. 4,096 run in parallel, each on its own patch of terrain with its own commands. |
| **step** | one policy decision: 0.02 s (50 Hz). The physics runs 4 sub-steps of 5 ms per step. |
| **episode** | one robot's attempt: 14 s (700 steps), from rest, until time runs out or it falls. Then it resets. |
| **segment** | half an episode, 7 s. A new command target is drawn at the start of each segment. |
| **iteration** | one PPO update: every env runs 24 steps, then the policy learns from all of them. About 14.6 iterations pass per segment. |
| **policy / actor** | the network that drives the robot. It sees noisy sensor data, like the real robot. |
| **critic** | a second network used only in training to judge how good a situation is. It may see true, clean simulator values. |
| **CG predictor (P2)** | a small network inside the actor that estimates CG height, payload, friction and contacts from the 50-frame history. It learns by supervised loss on true simulator values, separately from PPO. |

### A.2 Why a curriculum

PPO learns by trial and error. A new policy asked to run at 6 m/s over 13 cm kerbs with a 12 kg off-centre payload while being pushed would fall in every episode and never learn what worked. A **curriculum** starts with easy tasks and makes them harder only when the robot handles the current level.

The difficulty is set by **dials**:

| Dial | What it controls | Name in this plan |
| --- | --- | --- |
| Command caps | the fastest forward and sideways commands the robot is given | $c_x$, $c_y$ (section 4) |
| Obstacle speed | the fastest command a robot gets while on obstacles | $c_{obs}$ (section 5) |
| Terrain row cap | how tall or steep the ground features may get | row cap (section 8) |
| Robustness level | pushes, payload offset, friction range | rho, 0 to 1 (section 6) |
| Predictor blend | how much the actor relies on the CG predictor's estimates | blend, 0 to 1 (section 3) |
| Reward weight ramps | rewards brought in gradually (`wheel_placement`) | section 9 |

A **stage machine** limits how far each dial may go in each stage (section 2). An **interlock** lets only one dial move at a time (section 3). **Checks outside training**, in MuJoCo, decide which saved model is actually good (section 12).

### A.3 Words used throughout

| Word | Meaning |
| --- | --- |
| **target** | the command a robot is supposed to reach in this segment (for example 4.0 m/s) |
| **command** | what the robot is told this step. It moves gradually toward the target (ramp, leash); the robot never sees the target directly. |
| **ramp** | the command changes toward the target at a limited rate, like a driver pushing the stick smoothly |
| **leash** | while speeding up, the command may only be 1 m/s ahead of the robot's actual speed, so it always stays reachable |
| **jump** | a command change with no ramp and no leash, like a driver flicking the stick |
| **settled step** | a step after the robot has had time to reach a new target. Only settled steps are judged. |
| **lane** | a type of command practice (standing, at-cap, dash, stop, turn …). Each robot is assigned a lane at every new target. |
| **gate** | a check that decides whether a dial goes up, down or stays |
| **decision** | one run of the gates: every 7 s of simulated time (350 steps), about every 15 iterations |
| **window** | the statistics collected between two decisions |
| **top band** | samples near the current cap (targets above about 75-90 % of it). The cap is judged only on these. |
| **promote / demote / hold** | raise a dial one step / lower it one step / leave it |
| **hysteresis** | a gap between the promote bar and the demote bar, so the dial doesn't flip back and forth on noise |
| **interlock** | the rule that at most one dial is promoted at a time (section 3) |
| **freeze** | stop a dial moving for the rest of training |
| **flight share** | fraction of fast steps (above 3 m/s) with 3 or 4 wheels in the air. Must stay under 2 %. |
| **diagonal share** | among fast steps with exactly 2 wheels in the air, the fraction where those two are a diagonal pair. Must be at least 80 %. |
| **strike** | a wheel hitting an edge (contact pushing sideways more than 45° from vertical, more than 30 N) |
| **$G_{gait}$** | the reward gate on every reward that pays for leg use: it pays only with no wheel or exactly one diagonal pair in the air (a single wheel may lead its partner by up to 0.06 s; two non-diagonal, three or four wheels up get no grace; a single struck wheel may lift onto a kerb), so flight, bounds, pacing and one-leg steps earn nothing (reward reference 0.4) |
| **deployability gate** | a set of posture checks matching the xTerra review (section 10) |
| **deploy wrapper** | the code exported inside `final.pt` around the policy: command clamp, 3 m/s² acceleration shaper, turn limit, heading hold. It keeps state between calls (shaped command, heading reference), which `deploy.yaml` declares (section 12.4) |

### A.4 One episode, from one robot's point of view

The run is in S4: the forward cap is 4.6 m/s, rho is 0.85, and this robot is on a flat tile, row 6.

1. **Reset.** The robot appears at rest. It gets a payload box on its trunk (say 7 kg, 3 cm left of centre and 12 cm up), and a friction value for each wheel. Its sensors are noisy for the whole episode, its gyro has a small constant bias, and its actuators respond with a small delay. Every grounded wheel feels the evaluator's rolling resistance.
2. **First segment.** It is in the at-cap lane: target 4.3 m/s straight, passed through the deploy wrapper, which ramps the command at 3 m/s² and holds its heading. After about 4 s the robot has settled, and from then on every step adds to the top-band error statistics.
3. **A push** of 200 N hits it from the side at 9 s. Its rear-left wheel's friction changes at 10 s. It stays up.
4. **Second segment.** The new target is a 0.6 rad/s turn at 4 m/s (speed-turn lane), limited so the sideways acceleration stays under 3 m/s².
5. **End of episode.** At 14 s it resets. The terrain gate compares how far it went with how far its commands asked it to go; if it was close, it may move to row 7 next time (if the row cap allows).

Meanwhile, every 7 s, the gates pool the statistics of the last 3 windows across all robots. If the forward cap is the dial whose turn it is, it may go to 4.7, stay, or drop to 4.5.

---

## Part B. The plan

## 1. Design rules

Each rule answers a failure measured on an earlier run.

| # | Rule | Why |
| --- | --- | --- |
| 1 | Gates read **tracking errors** (m/s or rad/s off the target), never rewards. | On constrained_test the gate read the reward; when the speed reward was scaled up, the cap reached 5.5 m/s at 55-60 % tracking. Errors don't depend on weights, so rewards can be retuned without moving the curriculum. |
| 2 | Caps are judged only on **samples near the cap**, pooled over 3 decisions. | A fleet average is dominated by easy commands; single windows can be lucky. |
| 3 | **Every cap can also go down**, with a hold zone between promote and demote. | constrained_test's v7 could only go up: noise pushed it to 6.0 m/s while it reached about 3.3, and it learned to give up at its own cap. |
| 4 | The forward cap promotes at **14 %** error, not 20 %. | At 20 % the cap ran away and squeezed out other skills (playbook); 12-14 % worked (implementation guide, SPEED_PLAN). |
| 5 | **Only one dial moves at a time** (interlock), and the CG predictor is blended in on its own. | In v2's S2 the cap, rho and the predictor blend ramped together: falls went 3.5 → 20 % and CG zone 1 from 99 → 76 %, and never recovered. Run 1 failed the same way with rho and terrain. Run 20 lost 0.4 m/s from three robustness changes at once. |
| 6 | **Falls block promotion and force a step back.** | Otherwise speed is bought with falls. |
| 7 | Turn commands obey $\lvert\omega_z\rvert \le a_{lat}/\lvert v_x\rvert$ with $a_{lat} = \min(3.0,\ 0.9\,\mu_{min} g)$ m/s², $\mu_{min}$ = that robot's lowest current wheel friction. No margin above 3 m/s². | The CG height band was measured at 3 m/s², and it is the deploy limit. The v2 run tried 4.0 m/s² in training and it cost top speed (4.73 → 4.38 m/s); lowering it to 3.0 recovered it (v2 log, 8,400-8,500). Above $0.9\,\mu g$ the turn can't be tracked at all, and untrackable commands teach the robot to give up (constrained_test capped at 0.3 g for this reason). |
| 8 | Obstacles are trained **at speed**, with their own graded speed cap. | A fixed 2.5 m/s kerb limit left the robot stalling at obstacles in MuJoCo. |
| 9 | **Every hard case that is excluded from the speed gates gets its own no-fall gate** (obstacles: section 5). | A case excluded from the gates with no gate of its own is never checked: the submission went unranked that way (SPEED_PLAN X26). |
| 10 | **Evaluator realism is on from iteration 0:** the evaluator's wheel rolling resistance, sensor noise, latency, command jitter. | They aren't difficulty, they're the real world. Adding rolling resistance to a trained policy took flight from 5 % to 19 %. |
| 11 | **Randomise the environment, not the robot.** No randomisation of the robot's own masses, gains, motor strength, damping, contact parameters or geometry unless xTerra approves. | xTerra: these are "characterisations, not hyperparameters … ask us"; the team's own SPEED_PLAN rule R0.2. |
| 12 | The speed cap is **frozen** for the final polish, and the deploy command limit equals it. | A moving cap can ratchet; a frozen one can't. |
| 13 | The final model is **chosen outside training**, by MuJoCo tests that include the deploy wrapper, full-stick starts, drift and obstacles. | Training reward can be gamed; v2's slow-ramp speed tests passed while full stick through the submission shaper fell. |
| 14 | Commands never ask for more than the PS scores: sideways at most ±0.6 m/s. | cg's sideways cap grew to 2.0 m/s against a scored ±0.5. |
| 15 | **Exploration noise is capped, separately for legs and wheels, and watched.** | Rising noise was the earliest warning sign in every lineage; uncapped wheel noise once reached 84. |

---

## 2. The stages

| Stage | Teaches | Dials that may move (one at a time) | Forward cap | Terrain row cap | rho up to | Ends at most after |
| --- | --- | --- | --- | --- | --- | --- |
| **S1 Stand** | standing with payload, pushes at rest, spot turns, small sidesteps | rho; then the predictor blend | ≤ 1.0 m/s | ≤ 2 | 0.5 | 2,000 it |
| **S2 Roll** | rolling to the wheels' limit under the evaluator's rolling resistance, tracking, stopping | $c_x$, $c_y$, rho, row cap | ≤ rolling limit | ≤ 5 | 0.8 | 3,000 it |
| **S3 Trot** | diagonal stepping: sidesteps, kerbs, crossing the rolling-to-stride switch | `wheel_placement` ramp first, then $c_x$, $c_{obs}$, row cap, rho | grows | ≤ 10 | 0.85 | 4,000 it |
| **S4 Speed** | top speed with a diagonal stroke; obstacle speed follows | $c_x$, $c_{obs}$ | grows to the MuJoCo ceiling | ≤ 10 | 0.85 | until both caps stop rising |
| **S5a Robust** | full robustness | rho | **frozen** | ≤ 10 | 0.85 → 1.0 | 750 it |
| **S5b Grass** | soft-ground drag | — | frozen | ≤ 10 | 1.0 | 500 it |
| **S5c Low friction** | locking wheels and stepping on slippery ground | — | frozen | ≤ 10 | 1.0 | 750 it |

**S1 Stand.** 40 % of robots stand still; the rest get slow commands (up to 1 m/s), spot turns up to 1 rad/s and small sidesteps. rho rises to 0.5. The CG predictor trains from iteration 0 on its own loss; once its accuracy gates pass, it is blended into the actor over 300 iterations with every other dial held (section 3.3). S1 ends when the robot stands without falling, holds its pose, doesn't drift, turns on the spot, and the blend is complete.

**S2 Roll.** The forward cap grows to the **rolling limit**: the top speed the robot reaches with its legs locked under the evaluator's rolling resistance, measured before launch (about 3.0 m/s expected; section 16). Below it no leg reward pays, so the robot learns to drive on four wheels. Stops from speed are practised from here on.

**S3 Trot.** The legs come in. First `wheel_placement` ramps from −0.3 to −0.5 with every other dial held (−1.0 only if the deployability gate needs it; reward reference 7.1). Then the forward cap passes the rolling limit (the skate and transition lanes ask for a little more, which needs leg strokes), the obstacle cap starts growing, and the terrain row cap opens towards row 10, one dial at a time. Speed only grows if flight stays under 2 % and stepping is diagonal.

**S4 Speed.** The forward cap climbs toward the speed the policy actually reaches in MuJoCo; obstacle speed follows as far as the robot copes. When both stop rising, the forward cap is **frozen** at the highest speed the MuJoCo speed sweep confirmed. That value becomes the deploy command limit.

**S5 Polish.** Three short steps at the frozen speed, each adding one difficulty: rho to 1.0, then grass, then slippery ground. If a step makes falls or flight worse than allowed, training goes back to the best model of the previous step.

**Length and time.** About 13,000-15,000 iterations, depending on S4. Measured iteration time for this code: about 11 s on the workstation, about 17 s on an HPC A100 (CPU-bound there). That is about 40-46 h on the workstation or 61-71 h on the A100, plus checks and resumes. It fits before the HPC account is deleted on Dec 15, with room for about one relaunch.

---

## 3. The interlock: one dial at a time

### 3.1 The rule

At every decision:

1. **Demotions always happen**, but **at most one per decision** (the highest-priority dial whose demote condition holds), unless falls exceed 30 %, when every dial whose condition holds demotes (D7). In v2, the forward cap (4.85 → 1.0) and rho (0.85 → 0.45) demoted together and the run never recovered.
2. **At most one promotion** happens, for the highest-priority dial whose promote condition holds. Priority in S2-S4: $c_x$, then $c_{obs}$, then the terrain row cap, then $c_y$, then rho.
3. **After any change, all promotions pause for 3 decisions** (about 45 iterations), so the effect of the change is visible before the next one.
4. **While a continuous ramp runs** (the predictor blend in S1, the `wheel_placement` weight ramp in S3), **no dial is promoted**.
5. **While exploration noise is rising** (section 11), no dial is promoted.

Rotating priority: if the highest-priority dial promoted at the last change, the next promotion goes to the next eligible dial in the list, so one dial can't starve the others.

### 3.2 What changes because of it

- Stages take a little longer, but each change can be seen and undone. v2's three simultaneous ramps cost far more: falls stayed at 20 % for over 1,000 iterations.
- rho additionally needs **2 healthy decisions in a row** to rise (section 6.3), because rho 0 → 0.5 in 300 iterations raised falls from 4 % to 8 % in v2.

### 3.3 The CG predictor: warm-up, then blend

1. **From iteration 0** the predictor trains on its own supervised loss, with its own optimizer, on the noisy actor history and true simulator labels. Its outputs are detached from PPO, so PPO can't bend an estimate to suit the reward. The actor doesn't use it yet (blend 0).
2. **Gates**, checked every iteration in every speed band that has data (< 1, 1-3, 3-5, 5-8 m/s). These are the values `cg_implementation` set at 9,600 from measured errors (`rl_cfg.py`); the CG implementation plan's original gates (0.15 / 0.30 m/s, contact 95 %, force 10-15 %, μ 0.15) were **never met in the whole v2 run** (measured: velocity 0.18-0.24 m/s, contact 0.92-0.95, force 15-19 %, μ 0.13-0.21), so they would stop this run at 2,000 iterations:

| Estimate | Gate (median error) |
| --- | --- |
| Velocity | < 0.25 m/s below 5 m/s; < 0.50 m/s at 5-8 m/s |
| CG height | < 2 cm |
| CG horizontal | < 1.5 cm |
| Payload mass | < 1.0 kg |
| Stance CG height $h_0$ (D11) | < 2 cm |
| Contact flag agreement | > 92 % (the 1.5× rule below means > 88 %) |
| Wheel normal force | < 20 % of $\max(F_{n,own},\ m_0 g/4)$, as the branch measures it |
| Friction μ | < 0.25 |

3. **Blend** 0 → 1 over 300 iterations once the gates hold for 50 consecutive iterations (at least 300 iterations of warm-up). Every other dial holds during the blend. If the gates haven't passed by iteration 2,000, stop and diagnose; don't force the blend on (v2 forced it with contact accuracy at 0.90-0.94 and force error at 21-23 %).
4. **After the blend**, the predictor keeps training. When a new speed band gets data (the cap passes 3 or 5 m/s), its errors are checked against the gates; if any is more than 1.5× its gate (for contact agreement: more than 1.5× its allowed disagreement, i.e. below 88 %), the forward cap holds until it recovers.

---

## 4. Command caps

### 4.1 What is measured, and why only certain samples count

Three filters decide which steps count:

1. **Only settled steps:** after a new target, the speed change divided by 1.5 m/s², plus 1.5 s. Going from 0 to 4 m/s ignores the first 4.2 s.
2. **Error against the target, not the command.** The leash may hold the command below the target; measuring against the target means an unreachable target counts as a failure.
3. **Flat tiles only for tracking.** On a kerb, slowing down is right, so obstacle tiles would make a good robot look slow. Falls are counted on flat, rough and slope tiles. Obstacles, kerbs, drops and the slippery lane are excluded from these gates and have their own (sections 5, 10). Probe, skate and transition robots never count.

| Statistic | Which samples | Error | Used for |
| --- | --- | --- | --- |
| top band, forward | moving robots with target $v_x > \min(\max(0.75\,c_x, 0.5), 0.9\,c_x)$ | $\lvert v^{target}_x - v_x\rvert$ | $c_x$ |
| slow band | targets of 0.15-0.5 m/s | $\lvert v^{target}_{xy} - v_{xy}\rvert$ | catching overshoot of slow commands |
| standing | standing robots, command at zero | $\lvert v_{xy}\rvert$ | catching drift at rest |
| top band, sideways | $\lvert v^c_y\rvert > \min(\max(0.75\,c_y, 0.2), 0.9\,c_y)$ | $\lvert v^c_y - \mathrm{EMA}_{0.5s}(v_y)\rvert$ | $c_y$ |
| large turns | $\lvert\omega^c_z\rvert \ge 0.6$ | $\lvert\omega^c_z - \mathrm{EMA}_{0.5s}(\omega_z)\rvert$ | stage exits |
| small turns | $\lvert\omega^c_z\rvert$ 0.15-0.6, $\lvert v^c_x\rvert \le 2$ | same | stage exits |
| turns at speed | $v_x > 3.5$, $\lvert\omega^c_z\rvert \ge 0.15$ | same | monitor only |
| flight share | $v_x > 3$ | fraction of steps with 3-4 wheels up | forward gate from S3 |
| diagonal share | $v_x > 3$, exactly 2 wheels up | fraction where they are a diagonal pair | forward gate from S3 |

Sideways speed and yaw rate are averaged over 0.5 s before the error is taken: the stepping gait wobbles both by about ±0.15 even when the average is right.

**Every threshold must be reachable at the starting cap.** In v2 the sideways and turn thresholds equalled their start caps, so no sample ever counted and those caps never moved. The $\min(\cdot, 0.9\,c)$ form above prevents it; a pre-launch test checks no statistic reads empty (section 16).

### 4.2 How a cap moves

Every decision (7 s), for each cap whose turn it is under the interlock:

1. Pool the **last 3 valid windows** (a window is valid with enough samples) into an average error $\bar e$ and average target $\bar t$.
2. Compare with two bars:

```
promote  if  ē ≤ promote bar  and every extra condition holds   → cap goes up one step
demote   if  ē > demote bar   or falls > 30 %                    → cap goes down one step (never below the floor)
hold     otherwise
after any change: forget the old windows and start collecting again
```

**Example, forward cap at 4.0 m/s.** Promote bar = max(0.14 × 4.0, 0.15) = 0.56 m/s. Demote bar = max(0.30 × 4.0, 0.30) = 1.20 m/s.

- Pooled error 0.45 m/s, falls 5 %, flight 1 %, diagonal 85 % → **promote** to 4.2 (if it's this dial's turn).
- Pooled error 0.80 m/s → **hold** at 4.0.
- Pooled error 1.30 m/s, or falls above 30 % → **demote** to 3.8.

| Cap | Start | Highest | Step | Samples needed per window | Promote bar | Demote bar | Floor | Also needed to promote |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $c_x$ forward | 1.0 | the stage limit, later the MuJoCo ceiling (section 4.3), at most 10 | 0.2 (0.1 above 4.5) | 2,000 top-band steps | $\max(0.14\,\bar t, 0.15)$ | $\max(0.30\,\bar t, 0.30)$ | 1.0; **the rolling limit from S3** | falls ≤ 8 %; slow band ≤ 0.25 m/s; standing drift ≤ 0.15 m/s; from S3 flight < 2 % and diagonal ≥ 80 %, each over ≥ 500 qualifying steps; predictor errors in the current speed band within 1.5× their gates |
| $c_y$ sideways | 0.2 | **0.6** | 0.1 | 500 | $\max(0.30\,\bar t, 0.10)$ | $\max(0.50\,\bar t, 0.20)$ | 0.2 | falls ≤ 8 % |
| yaw | ±1.0 in S1 | **±2.0, fixed from S2** | — | — | — | — | — | — |

**Reverse** speed follows the forward cap up to 2 m/s: $v_x \in [-\min(c_x, 2.0),\ c_x]$.

**Why yaw has no growing cap.** On cg, growing the yaw cap to 2.0 broke turning on the spot, and the rule that could shrink it then pinned it at 0.3. So the range is fixed (±1.0 in S1, ±2.0 from S2), and turning quality is checked at the stage exits instead. If spot turns get worse, give the turn lane more small turns; don't shrink the range.

### 4.3 The MuJoCo ceiling

From S2, a process outside training tests recent saved models in MuJoCo and writes "best flat top speed + 0.3 m/s" to the run's ceiling file (D5: +0.3 kept). Training won't raise $c_x$ above it, but never lowers an existing cap because of it: $x_{limit} = \min(x_{limit}, \max(\text{ceiling}, c_x))$.

The top speed for the ceiling comes from a **slow-ramp test only** (command rising at 0.5 m/s², best 1 s average before any fall). In v2, early full-stick tests from rest read 0 m/s and pinned the ceiling at 0.5 m/s. Before the first valid test, the ceiling is the stage limit.

---

## 5. Obstacle speed cap $c_{obs}$

**The problem.** A fixed 2.5 m/s limit on kerb tiles meant the robot never met an obstacle at speed, and it stalls at obstacles in MuJoCo.

**The fix.** Speed on obstacle tiles (kerb rings, scattered blocks, drops, fast-obstacle runs) gets its own cap, $c_{obs}$. It starts at 2.5 m/s and goes up whenever the robot handles obstacles well at the current speed, all the way to the flat cap if it can: $c_{obs} \le c_x$.

**How it is judged.** Every strike **on an obstacle tile** (kerb rings, scattered blocks, step-downs, fast-obstacle runs) by a robot commanded above 75 % of $c_{obs}$ is scored over the next 2 s. Strikes on rough and slope tiles don't count: the edge detector fires on 26.6 % of steps on rough heightfield against 2.7 % on flat (constrained_test), which would swamp the gate.

| Outcome | Definition |
| --- | --- |
| success | no fall within 2 s, and the robot got past the edge |
| stall | slower than 0.5 × target for 1 s or more within those 2 s, without falling (constrained_test: a 0.3 m/s threshold missed a 0.7 m/s crawl under a 5 m/s command) |
| fall | the episode ended within 2 s |
| speed kept | average speed in those 2 s ÷ target (recorded only) |

**How it moves** (pooled over 3 windows, at least 200 strikes per window, under the interlock):

```
promote  if  success ≥ 90 %  and  falls ≤ 5 %  and  stalls ≤ 5 %   → c_obs + 0.25 (but not above c_x)
demote   if  success < 75 %  or  falls > 12 %                      → c_obs − 0.25 (but not below 2.0)
hold     otherwise
```

| | Value |
| --- | --- |
| Start | 2.5 m/s |
| Moves from | S3. In S1-S2 obstacle speed is $\min(2.5, c_x)$. |
| Step | 0.25 m/s |
| Floor, ceiling | 2.0 m/s, $c_x$ |

**Example.** The flat cap is 4.6 and $c_{obs}$ is 3.0. Over the last 3 windows, 93 % of strikes succeeded, 3 % fell and 4 % stalled: $c_{obs}$ goes to 3.25 when it's this dial's turn.

**Height and speed are separate.** The terrain row cap makes obstacles **taller**; $c_{obs}$ makes the robot meet them **faster**. Obstacles never hold back the flat cap, because obstacle tiles aren't in the flat-speed gates.

**The obstacle lane** (section 7.1) keeps enough robots on obstacle tiles near $c_{obs}$ for this gate to judge.

**Freezing, and the gap.** $c_{obs}$ freezes with $c_x$ at the end of S4. If it freezes below $c_x$, the robot will meet obstacles at speeds it never trained on whenever the driver holds full stick: the policy has no height scan and can't slow down for a kerb it can't see. The gap is reported, and the IMU slow-down governor at deploy (section 12.4) is the backstop.

---

## 6. Robustness and sim2real: what the world does to the robot

Everything in this section changes the **environment**, never the robot's own parameters (rule 11). None of it is a reward term. Rewards always read the true state (reward reference 0.5).

### 6.1 Evaluator realism: on from iteration 0

These aren't difficulty; the real robot and the evaluator always have them. Adding them to an already-trained policy breaks it (rule 10), so they are in from the first iteration at full strength.

| Item | Setting | Why |
| --- | --- | --- |
| **Wheel rolling resistance** | see 6.4 | the evaluator's wheels have it; training had none |
| Joint position noise | ±0.01 rad | xTerra default |
| Joint velocity noise | ±0.5 rad/s | xTerra default. The CG models collapse at about 5× their trained noise, because the physics wrapper uses joint velocity directly; don't go higher |
| Gyro noise | ±0.05 rad/s in 90 % of episodes; xTerra's default ±0.2 rad/s in 10 % | ±0.2 is about 100× a real IMU and cost speed as the main setting, but the hidden evaluator may use it |
| Gravity-direction noise | ±0.05 | xTerra default |
| Wheel speed noise | ±0.5 rad/s | |
| Gyro bias | ±0.01 rad/s per axis, constant for the episode | a constant bias is what makes a robot drift; the heading hold must learn to live with it |
| Encoder bias | ±0.015 rad per joint, drawn once per robot at start-up | calibration offsets |
| Command jitter | ±0.05 m/s or rad/s plus ±2 % of the command, lightly smoothed; any command inside ±0.05 reads exactly 0 (dead band) | a real radio stick; free in tests; the dead band keeps the standing pose and dash start clean |
| Actuator latency | xTerra's official delayed-actuator configuration (1-4 physics sub-steps, 5-20 ms) | shipped with the robot; no custom delay code needed |

**How noise is applied.** mjlab adds observation noise to the raw value, before clipping and scaling. All ranges above are in raw units (rad, rad/s). An evaluation tool once got this order wrong and added 4-20× the trained noise; the pre-launch test checks it (section 16). Noise goes to the actor only; the critic sees clean values. The CG predictor learns from the noisy history with true labels.

### 6.2 Robustness level rho: grows with the robot

rho is one number from 0 to 1. Everything in this table slides between its two columns as rho moves:

| Quantity | rho = 0 | rho = 1 | Notes |
| --- | --- | --- | --- |
| Payload centre of mass, forward-back | ±2.5 cm | ±10 cm | |
| Payload centre of mass, **sideways** | **±7 cm** | ±10 cm | already ±7 cm at the start: a sideways-shifted payload is the largest cause of drift (6.6°/s) |
| Payload centre of mass, height | up to +10 cm | up to +18 cm | |
| Push force | 50-120 N | 150-300 N | the PS uses 250 N |
| Friction, main range | 0.35-1.2 | 0.25-1.25 | a 0.15 floor cost top speed; very low friction lives only in the slippery lane (S5c) |
| Friction, low tail | none | 15 % of draws at 0.2-0.25 | |
| Friction, high-grip tail (D4) | none | from S5a: 15 % of draws at 1.25-1.6 | the organisers test yaw at high friction; at μ 1.6 constrained_test's spot turns switched to a leg-assisted mode (hips to 0.84 rad, high torque) |

**Always on, whatever rho is:**

- **Payload as a box on the trunk**, as the evaluator adds it (a child body, not a change to the trunk's own mass). Drawn per episode: 40 % of robots unloaded, the rest U(0, 12) kg. 0-12 kg with 40 % unloaded cost no speed in a one-change test; 6-12 kg with 30 % unloaded did.
- **Moving payload:** in 15 % of loaded episodes the box slides once, at a random time, by up to ±5 cm forward-back and sideways over 1-2 s. This replaces instant mid-episode re-draws, which SPEED_PLAN lists as a mistake (X20).
- **Friction per wheel, changing mid-episode:** each wheel's friction is re-drawn every 2.5-4 s in half the robots; 20 % of draws are high-grip, 1.0-1.25. On constrained_test, run A (per-wheel friction 0.15-1.6 on every robot, changed together with obstacle exposure and a fixed cap) had 0 push-rolls against 6 (p = 0.03), but run B with the same friction still had 2. This plan's version (half the robots, 0.25-1.25, 20 % high grip) is untested: watch push-roll falls.
- **Pushes as forces**, never velocity kicks (X19): every 4-8 s, 0.08-0.12 s long, 70 % sideways (±30°); 20 % of pushes long and gentle (0.3-1.0 s at 0.35× force). **Where (D6, as on v2):** 40 % on the trunk-plus-payload volume (a random point in it, near the whole-robot CG height), 60 % on a hip, thigh, calf or wheel body at half force. Disturbances on the real robot don't all land on the trunk.
- **Left-right mirroring** of the training data from iteration 0.

### 6.3 How rho moves

Checked at decisions with at least 2,000 top-band steps, under the interlock:

- **Up 0.025** after **2 healthy decisions in a row**: the forward cap promoted or held, falls ≤ 8 %, slow band and standing drift within limits, CG outside the wheels (zone 4) less than 1 % of the time.
- **Down 0.025** when falls exceed 20 % (always allowed).
- **Never above the stage limit:** 0.5 (S1), 0.8 (S2), 0.85 (S3, S4), 1.0 (S5a onward).

Going from 0 to 0.5 now takes at least 40 decisions (about 600 iterations), against 300 iterations in v2, which raised falls from 4 % to 8 %.

**Robust-first lock.** The forward cap can't pass 2.0 m/s until rho reaches 0.5, or 60 decisions have passed, whichever is first. Once released it stays released. While locked, the terrain row cap stays at 3 or below.

### 6.4 Wheel rolling resistance

The evaluator's model gives each wheel a rolling friction of 0.01 m. On a grounded wheel this resists rolling with a torque of about 0.01 m × the wheel's normal force, equivalent to a backward drag of about 0.116 × the normal force (0.01 / 0.086 m wheel radius), roughly 26 N for the unloaded robot. Training had none.

**Mechanism (decided, v2.3): an external drag force.** On each grounded wheel, a force $F = c\,F_{z}$ against the wheel's rolling direction, where $F_z$ is the wheel's **normal** load (an earlier drag event used the full contact force, a bug). $c$ is calibrated before launch so that the training robot's locked-legs top speed and coast-down match the evaluator's within 0.05 m/s (expected $c \approx 0.116$), **and** checked on a 10 cm kerb at 2 m/s against the condim-6 model: on `cg_implementation` rolling friction alone was what made that kerb fall (MuJoCo A/B on model_9000: 5.19 m/s and kerb passed without it, 4.49 m/s and kerb fell with it). This leaves the robot's official contact settings untouched (rule 11; SPEED_PLAN D17).

**Port hazard.** `cg_implementation`'s `dhav1w_constants.py` already sets the wheels to condim 6 with rolling friction 0.01 (it is in the same file as the dyno curve). Port only the actuator part of that file, or rolling resistance is counted twice.

**Not used: the evaluator's own wheel contact model** (`condim 6`, rolling 0.01, torsional 0.02, from `dhav1w.xml`; training's collision config overrides it to `condim 3`, friction 0.6). It would need no calibration and would model torsional friction, but it edits the official training collision configuration. The team chose the drag force (v2.3); this stays a fallback only if xTerra asks for it. The drag force misses torsional friction, so spot turns are checked in MuJoCo at the S1 exit (section 15.2, item 2).

**On from iteration 0, at full strength.** With the $G_{gait}$ gates in from the start, flight earns nothing, which was the cause of the 5 % → 19 % flight jump. If flight above 3 m/s nonetheless passes 7 %, fall back to a ramp: hold the ramp above 7 % flight, step it back above 12 % (the live code's thresholds).

**What it changes downstream:** the wheels' sustained top speed (the **rolling limit**) drops, probably to about 3.0 m/s. It is measured before launch and sets S2's speed target and S3's floor.

### 6.5 Robot-parameter randomisation: only if xTerra approves

Randomising the robot's own masses, inertias, joint friction, damping, armature, PD gains, motor strength (including battery sag), contact parameters or wheel geometry is **off**. (Setting two contact parameters to the evaluator's own values, 6.7, is not randomisation.) xTerra calls these characterisations and asks to be consulted; the team's SPEED_PLAN forbids it (R0.2); soft wheel contacts are on SPEED_PLAN's avoid list (X22).

If xTerra approves (section 15.1, question 1), add them in **S5a only**, one at a time, each kept only if MuJoCo clean top speed drops by no more than 0.15 m/s:

| Item | Range |
| --- | --- |
| Trunk and link masses | ±10 % |
| Joint friction / damping / armature | 0-0.5 N·m / ±30 % / ±20 % |
| PD gains | ±10 % |
| Motor strength, then battery sag | 0.85-1.0; then a drift down by up to 5 % within the episode (about −0.33 m/s per 5 %) |

### 6.6 Leg actuator model: xTerra's measured curve

The leg motors use **xTerra's measured dyno curve** (shared 2026-11-24), not the starter's straight torque-speed line. This is xTerra's own characterisation of the robot, so it is not a randomisation and rule 11 doesn't apply to it.

| Joint | Torque limit at joint speed $\omega$ |
| --- | --- |
| hip, thigh | $	au(\omega) = \min(38.71,\ 53.34 - 0.9759\,\omega - 0.04997\,\omega^2)$: flat 38.71 N·m up to 9.9 rad/s, zero at 24.3 rad/s |
| knee (2:1 reduction) | twice the torque at half the speed: 77.42 N·m flat, zero at 12.15 rad/s |
| braking | the same curve (xTerra has no braking data yet and said to mirror the motoring side) |
| wheel | the linear DC model stays until xTerra sends a wheel curve |

The starter's line (40 N·m falling to zero at 19.03 rad/s) understated the real motor by 2-3× at speed and allowed full braking torque at any speed.

**One formula, used everywhere:** the simulator's leg actuators, the CG actor's physics wrapper (inside `final.pt`), the `actuator_saturation` reward (reward reference 10.2) and the MuJoCo check tools all call the same function (`measured_actuator.py`, ported from `cg_implementation`). `deploy.yaml` must describe this curve, so the evaluator replays the policy against the envelope it trained in.

### 6.7 Collision settings matched to the evaluator's MJCF (D2, D6)

Two of the starter's training collision settings differ from the evaluator's own MJCF (`dhav1w.xml`). Both are changed **to match the evaluator**, which rule 10 (evaluator realism) asks for; nothing is changed beyond what the evaluator already has:

| Setting | Starter training | Evaluator's MJCF | Now |
| --- | --- | --- | --- |
| Robot collision conaffinity | 0: the robot's parts pass through each other | 1 | **1**, and a self-contact ends the episode as a fall (D2; constrained_test did the same) |
| Wheel contact softness (solimp width) | 0.023 | MuJoCo default 0.001 | **0.001**: kerb hits were cushioned in training (D6) |

Wheel friction stays randomised (6.2) and rolling resistance stays the drag force (6.4); condim stays 3 in training (D9).

---

## 7. Commands: lanes and shaping

### 7.1 Lanes

Every 7 s each robot gets a new target. Which kind depends on its **lane**; each lane practises one thing. **Each moving robot draws exactly one lane per new target**, from its stage's share table below, which sums to 100 %. Lanes don't take robots from each other, so the measured shares equal the table (checked in section 16); in S4 the at-cap lane gets its full 40 %.

| # | Lane | What the target is | Leashed | Counts in gates | Practises |
| --- | --- | --- | --- | --- | --- |
| 1 | standing | stand still | — | standing only | pose with payload, wheels pinned |
| 2 | stop | first segment fast ($[0.6, 1.0]\,c_x$), then the stick **snaps to zero** | — | no | stopping from speed; most head-on falls happened at stops |
| 3 | at-cap | within 10 % below the cap | 75 % | yes | the speed being judged |
| 4 | low-speed | 0.15-0.5 m/s | 75 % | yes | precise slow driving |
| 5 | probe | slightly above one cap (at most 1.2 × cap, or cap + 0.5) | 75 % | no | a preview of the next level |
| 6 | dash | from rest, an **instant** jump to 70-100 % of the cap | no | yes | the stick slammed forward |
| 7 | full-stick | from rest, the cap, **through the deploy wrapper** (as on the real robot) | no | no | the real full-stick start; v2 fell here at 3.6 m/s while its slow-ramp tests passed |
| 8 | skate | above the cap, straight: +0.25 to +0.5 m/s in S3, +0.25 to +1.0 in S4 | yes | no | reaching past the cap. Kept small in S3: about 1 m/s of legs-only demand drove bounding (FINAL_AUDIT) |
| 9 | **transition** (new) | straight, from 2.0 m/s up to rolling limit − 0.3, then a ramp (1-3 m/s²) to rolling limit + 0.3 … $\min(c_x$, rolling limit + 1.0) | yes | no | crossing the rolling-to-stride switch (3.0-3.6 m/s), where run 14 self-collided and v2 fell |
| 10 | turn | half sidesteps ($v_x$ 0-0.5, $v_y$ 10-100 % of $c_y$); half turns, split evenly between small (0.15-0.6 rad/s) and large (0.6 rad/s to the limit), $v_x$ 0-2 | 75 % | yes | spot turns and sidesteps |
| 11 | speed-turn | $v_x$ from min(3, $c_x$) to $c_x$, turning 0.3-0.8 rad/s within the turn limit (7.2) | yes | no | turning at speed, leaning into the turn |
| 12 | fast-turn | adds a turn to 30 % of dash and skate robots | as its lane | as its lane | turns that start at speed |
| 13 | obstacle | placed on an obstacle tile at reset (a fast-obstacle run half the time); straight, 75-100 % of $c_{obs}$, turning ≤ 0.3 rad/s | 50 % | $c_{obs}$ only | obstacles at speed |
| 14 | slippery | friction 0.1-0.35, speed up to min($c_x$, 3) | 75 % | no | locking wheels and stepping (`wheel_slip_low_mu`) |

**Shares by stage** (% of moving robots unless noted; each column of moving lanes sums to 100):

| Lane | S1 | S2 | S3 | S4 | S5a, S5b | S5c |
| --- | --- | --- | --- | --- | --- | --- |
| standing (% of all robots) | 40 | 12 | 12 | 12 | 12 | 12 |
| stop | — | 8 | 6.2 | 6.6 | 8 | 8 |
| at-cap | 20 | 30 | 30 | **40** | 35 | 35 |
| low-speed | 15 | 15 | 9.3 | 8.2 | 12 | 12 |
| probe | — | 5 | 3.9 | 4.1 | — | — |
| skate | — | — | 7.8 | 8.2 | — | — |
| transition | — | — | 7.8 | 4.1 | 5 | 5 |
| turn | 20 | 20 | 15.5 | **8.2** | 10 | 10 |
| speed-turn | — | 10 | 7.8 | 8.2 | 10 | 10 |
| obstacle | — | — | 11.7 | 12.4 | 10 | 10 |
| slippery | — | — | — | — | — | 10 |
| uniform (remainder) | 45 | 12 | — | — | 10 | — |
| dash (% of episode starts) | 15 | 15 | 15 | 15 | 15 | 15 |
| full-stick (% of episode starts) | — | 5 | 5 | 5 | 5 | 5 |

**How the table was made (v2.3).** The v2.2 shares added up to 120 % (S3) and 113 % (S4). With lanes drawn one after another, each taking robots from the earlier ones, the at-cap lane would have ended near 23 % in S4, below its 30 % floor. So at-cap keeps its listed share and the other moving lanes are scaled down in proportion (S3 × 0.78, S4 × 0.82). Where the listed lanes add to less than 100 % (S1, S2, S5a-b), the remainder gets **uniform** commands: forward, sideways and yaw drawn uniformly inside the current caps, with the usual shaping. In S1 that is the "slow commands, spot turns and small sidesteps" the stage describes.

**Dash and full-stick** are counted per episode start, not per segment: they replace the first segment's target of an episode and come out of whichever lane that robot drew.

**Watch the obstacle lane.** It is now 11.7-12.4 % instead of 15 %. The $c_{obs}$ gate needs ≥ 200 strikes per window; if the section 16 test shows fewer, raise the obstacle lane and take the difference from the turn lane.

The turn lane is cut back in S4 because a 20 % share cost top speed (4.92 → 4.7 m/s) once the turning skills were learned.

**Two modifiers on top of the lanes:**

- **Jumps:** 15 % of non-standing segments change the command instantly, with no ramp and no leash, like a driver flicking the stick. Measured free (+0.05 m/s).
- **Deploy wrapper in the loop:** from S2, 40 % of straight segments (at-cap, dash, full-stick, skate, transition) pass their command through the **same code module that is exported** in `final.pt` (clamp, 3 m/s² shaper, turn limit). The robot trains with the exact launch it is tested with (implementation guide lesson 9; SPEED_PLAN D27).
- **Heading error in every segment:** the heading-hold part of the wrapper is not limited to those 40 %. In every segment of every lane, the heading error is computed from the noisy, biased gyro and the commanded yaw rate, exactly as `final.pt` computes it (the gyro noise is sampled **inside** this term: mjlab adds observation noise after the term function, and `cg_implementation` integrated the clean gyro while `final.pt` integrates the noisy one), and written into the four wheel slots of `joint_pos` (always zero in the observation contract): $+k\,e$ on the left wheels, $-k\,e$ on the right, $k = 2$, $|e| \le 0.5$ rad. The observation therefore means the same thing in training and on the robot. `heading_hold` still reads the true heading (reward reference 0.5).

Every episode starts from rest, with history back-filled as the evaluator does.

### 7.2 Shaping: how the command reaches the target

- **Ramp.** Forward speed changes at a rate drawn per segment between 1 and 4 m/s²; sideways at 2 m/s²; turning at 1-4 rad/s². Dash, jumps, the stop lane's snap and full-stick (before the wrapper) are instant on purpose.
- **Leash.** In 75 % of segments (always in skate, transition and speed-turn), while speeding up, the command may be at most 1 m/s ahead of the actual speed. 90 % was tried and was worse.
- **Delayed turns.** In half the segments with a turn, the turn starts 1-3 s late.
- **Turn limit.** $\lvert\omega^c_z\rvert \le \mathrm{clip}(a_{lat}/\lvert v_x\rvert,\ 0.3,\ 2.0)$ with $a_{lat} = \min(3.0,\ 0.9\,\mu_{min} g)$ per robot (rule 7): 1.0 rad/s at 3 m/s, 0.6 rad/s at 5 m/s on good grip; at $\mu_{min} = 0.25$, $a_{lat} = 2.2$ m/s². No lane goes above 3.0 m/s² (the v2.2 margin to 3.75 was based on a misread of the v2 log).
- **Sideways fade.** $\lvert v^c_y\rvert \le c_y\,\mathrm{clip}(1 - (\lvert v_x\rvert - 1.5)/2.0,\ 0.2,\ 1)$: full sideways below 1.5 m/s, 20 % at 3.5 m/s and above.
- **Pose command held at zero (v2.3).** The `base_pose` command (ride height, pitch, roll) is fixed at 0 in training and at deploy. Its three slots stay in the 60-d frame as zeros, so the observation contract is unchanged. Why: a −15 cm height command put the CG below the band's lower edge (stance − 5 cm) and below the hard floor (stance − 8 cm), which ends the episode; no reward term pays for following the pose command; and the dash starts from the standing pose. The CG band's stance height $h_0$ therefore needs no link to a height command.
- **Obstacle limit.** On any obstacle tile the forward target is at most $c_{obs}$.

---

## 8. Terrain

### 8.1 How a robot moves between rows

Tiles are 24 × 24 m; columns are terrain types, rows 0-19 difficulty. At reset:

- **Expected travel** = where its commands should have taken it (using its actual heading).
- **Error** $rel = \max(\lVert\text{moved} - \text{expected}\rVert - 0.71\,\text{m},\ 0)\ /\ \lVert\text{expected}\rVert$, judged only if the commands asked for at least 2 m.
- **Up a row** if judged, no fall, $rel < 0.2$. **Down a row** on a fall or $rel > 0.5$.
- **Never above the row cap.**

**The row cap** is a dial under the interlock: it rises by 1 when the mean terrain level is within 1 row of the cap and falls on non-flat tiles are ≤ 10 %; it drops by 1 when those falls exceed 20 %. Its stage limits are 2 (S1), 5 (S2), 10 (S3 onward), and 3 while the robust-first lock holds. Never above 10: above it, earlier policies gave up flat speed for rough-terrain caution, and in the CG run terrain climbing from level 0.8 to 13 cut top speed from 4.84 to 4.36 m/s.

**Terrain levels are saved in the checkpoint.** Every resume of the CG run reset terrain to row 0, which gave a false early speed peak.

### 8.2 Terrain types

Grid: 20 rows of 24 m tiles, 150 m border (10 m/s × 14 s).

**Off-grid time-out.** A robot that leaves the terrain grid onto the flat border ends its episode as a **time-out** (no fall penalty, judged by the terrain gate as usual). Without it fast robots spend most of their time on the border: on constrained_test robots at ≥ 4.5 m/s spent only 21.5 % of their time on obstacle tiles and 48.7 % on the border; the off-grid reset raised obstacle time to 71.6 %. Obstacle exposure by speed band is measured before launch (section 16).

| Type | Share | Row 0 → row 19 | Notes |
| --- | --- | --- | --- |
| flat | **0.35** | — | the only tiles the tracking gates read. The CG run raised flat from 25 % to 40 % to steady its checks |
| random rough | 0.14 | bumps 0.5 → 10 cm | |
| slopes (up and down pyramids) | 0.08 | 0 → 20° | |
| scattered blocks | 0.10 | 4 → 14 cm | speed ≤ $c_{obs}$ |
| kerb rings | 0.15 | 7 → 13 cm, a kerb every 2.5 m | speed ≤ $c_{obs}$ |
| step-downs | 0.08 | 5 → 10 cm | |
| fast-obstacle runs | 0.10 | blocks 4 → 16 cm along 24 m straight runs (about 10 cm at the row cap of 10) | speed ≤ $c_{obs}$; obstacles at speed. At 4 → 10 cm the row cap would have stopped them at about 7 cm, below the 8.6 cm wheel radius where trips happen |

---

## 9. What switches on in which stage

All 44 reward terms are on from iteration 0, except the items below. The $G_{gait}$ gates, the `leg_need` speed guard and the 2 s kerb rule are in from iteration 0.

| Item | S1 | S2 | S3 | S4 | S5 |
| --- | --- | --- | --- | --- | --- |
| Evaluator realism (6.1): noise, bias, jitter, latency, rolling resistance | on | on | on | on | on |
| CG predictor | trains; blended in once its gates pass | in use | in use | in use | in use |
| `straight_yaw_bias` | off | on | on | on | on |
| `wheel_placement` weight | −0.3 | −0.3 | −0.3 → −0.5 over 1,000 it, first thing in S3, every other dial held | −0.5 (−1.0 only if needed, RR 7.1) | as S4 |
| `wheel_slip_low_mu` | off | off | off | off | −0.05 in S5a-b; −0.1 in S5c |
| rho (6.2) | to 0.5 | to 0.8 | to 0.85 | 0.85 | S5a: to 1.0 |
| Robot-parameter randomisation (6.5) | off | off | off | off | S5a, only if xTerra approves |
| Grass drag (20-30 % of episodes, Crr ≤ 0.03) | off | off | off | off | S5b |
| CG band recalibration (D1: `cg_implementation`'s rules) | off | every 250 it | every 250 it | every 250 it | frozen |
| High-grip friction tail 1.25-1.6 (D4) | off | off | off | off | S5a onward |

### 9.1 The CG band: how it starts and how it moves

The CG height band (reward reference 4.1) needs values from the first iteration. Nothing waits for training data:

| Quantity | At iteration 0 |
| --- | --- |
| Safe and limit CG heights per speed, $h_{safe}(v)$ and $h_{limit}(v)$ | the team's measured table from the 11,400 sweep, per 0.5 m/s bin (safe about 0.51 m at 0.75 m/s, 0.48 m from 3.25 m/s up). Below 0.75 m/s and above 6.75 m/s the end values are held. This is also the file the actor's derived features read at start-up |
| Stance CG height $h_0$ | computed for each robot at every reset: the CG height at the default stance with that robot's payload |
| Lower curve $h^{tab}_{lo}(v)$ | 0.28 m at every speed; the lower bound is $\max(h^{tab}_{lo}(v),\ h_0 - 0.05)$, which at start is $h_0 - 0.05$ for every payload |
| Hard floor | $\max(0.24,\ h_0 - 0.08)$ |

**Example.** An unloaded robot: $h_0$ = 0.354 m, band 0.304-0.394 m, hard floor 0.274 m. With 10 kg carried 14 cm high: $h_0$ = 0.440 m, band 0.390-0.480 m at speed, hard floor 0.360 m.

For most robots the upper bound is $h_0 + 4$ cm, which is lower than the measured safe height; the measured curve only binds with a heavy, high payload. So the starting table matters mainly for those robots. It comes from a trained policy's measured limits, which is a reasonable prior for a policy still learning.

**How it moves (D1):** exactly as `cg_implementation`'s `cg_band_calibration` (reward reference 4.1 has the full rule): every moving step and every termination of the fleet is counted per (speed bin, CG height), and every 250 iterations $h_{safe}$, $h_{limit}$ and the lower curve are re-estimated from P(fall within 1 s), blended 50/50 and moved at most 1.5 cm (lower curve 1 cm, and it only rises); a regression guard clamps $h_{safe}$ to at most 3 cm below its value two updates ago.

- **S1: no updates.** Falls in S1 come from learning to stand, not from CG height.
- **S2-S4: every 250 iterations.**
- **S5: frozen.** The band exported with the final model is the one it was polished with; the table is written into `final.pt`'s derived features and `deploy.yaml`.
- **Files per run:** the table lives in the run folder and the checkpoint, never in a shared file.

---

## 10. When a stage ends

A stage ends when all its conditions hold on 2 decisions in a row. If it hits its time limit first, the run moves on and the log flags it, **except** S1's predictor gates, which stop the run for diagnosis instead (section 3.3).

**Deployability gate** (snapshot of all moving robots; needed to leave S2, S3 and S4):

| Check | Limit | xTerra / professor point |
| --- | --- | --- |
| CG more than 5 cm below stance | ≤ 5 % of robots | body not too low |
| CG within the 7 cm circle | ≥ 90 % | CG near the centre |
| CG outside the wheels | < 1 % | never outside the support area |
| Nearest self-collision gap under 2 cm | ≤ 1 % | no near self-collision |
| Front wheel contact at least hip − 2 cm | ≥ 95 % | wheels not behind the hips |
| Hip angle, 99th percentile (outside sideways commands) | < 10° | hips not spreading |
| Lowest 1 % of front knees | ≥ 19 cm | knees off the ground |

| Stage | Ends when |
| --- | --- |
| **S1** | falls ≤ 5 % (standing and overall); standing pose error ≤ 0.05 rad; standing drift ≤ 0.1 m/s; spot turns at 1 rad/s within 30 %; rho at 0.5; predictor blend complete |
| **S2** | $c_x$ ≥ rolling limit − 0.1; rho ≥ 0.8; row cap at 5; deployability gate; large turns within **70 %** of the command (v2 measured 66-75 % here; 30 % would never pass); stop-lane falls ≤ 2 % |
| **S3** | `wheel_placement` ramp complete; $c_x$ ≥ rolling limit + 0.6; flight < 2 % and diagonal ≥ 80 % (each over ≥ 500 qualifying steps); $c_y$ ≥ 0.5 with error ≤ 30 %; kerb success ≥ 80 % at the current $c_{obs}$; $c_{obs}$ raised at least once; deployability gate; MuJoCo: kerbs at 2 m/s and the full-stick test (through the deploy wrapper) pass with no fall |
| **S4** | $c_x$ unchanged for 80 decisions, or at the MuJoCo ceiling for 40; **and** $c_{obs}$ unchanged for 40 decisions or equal to $c_x$; large turns within 50 %; deployability gate; MuJoCo: no giving up in the speed sweep, full-stick test with no fall, drift battery passed |
| **S5a, b, c** | fixed length. Each must keep falls ≤ 8 %, flight < 2 %, and MuJoCo clean top speed within 0.15 m/s of S4's; otherwise go back to the previous step's best model |

**At the end of S4** the forward cap is frozen at the highest speed the MuJoCo speed sweep confirmed; this becomes the deploy command limit. $c_{obs}$ freezes at the same moment.

---

## 11. Exploration and PPO settings

Rising exploration noise was the earliest warning sign in every lineage, and the plan had no settings for it.

| Setting | Value | Why |
| --- | --- | --- |
| PPO | adaptive learning rate with KL target **0.005**, **floor 1e-4** (D7); clip 0.2; 5 epochs; 8 mini-batches; γ 0.99; λ 0.95 | KL 0.01 → 0.005 steadied the CG run's goal checks; v2's adaptive rate had fallen to 2.25e-5 when it collapsed (the floor value is untested) |
| Entropy coefficient | 0.005 at start, linearly to 0.0012 by iteration 3,000 | runs needed 0.01 → 0.005 → 0.0025 → 0.0012 to stop noise drifting up |
| Action-noise cap | legs ≤ 2.0, **wheels ≤ 1.0, capped separately** | a wheel target saturated at its clip makes noise free; uncapped wheel noise once reached 84 |
| Action-noise floor (S4-S5) | legs ≥ 0.2, wheels ≥ 0.1 | the speed-only run's noise collapsed to 0.17 and it lost standing launches |
| Mirror augmentation | on from iteration 0 | symmetric from scratch; on a warm-started lopsided policy it collapsed |
| Optimizer on resume | always carried over, matched by parameter name; never a fresh optimizer | a fresh optimizer once took the policy from 5.9 to 0.7 m/s in one update |
| NaN guard | on; a NaN or blown-up robot is reset as a **time-out**, not a fall (no −250, not counted in fall gates or the CG band) | one NaN in 4,096 robots otherwise kills the run; both earlier branches reset it as a time-out |

**Noise watch.** `Policy/std_legs` and `Policy/std_wheels` are read separately. If either rises by more than 15 % over 300 iterations, the interlock pauses all promotions and the log flags it. If it keeps rising for another 300 iterations, halve the entropy coefficient at the next resume.

---

## 12. Checks outside training

Training decides what to practise; these checks decide which saved model is good. They run on the CPU so the GPU keeps training. "Fall" in every check uses the evaluator's definition.

### 12.1 The checks

| Check | When | What it decides |
| --- | --- | --- |
| **MuJoCo goal watcher:** slow-ramp top speed (0 and 10 kg); **full-stick test** (from rest through the exported wrapper); spot turn and sideways ratios; turn at speed; kerbs at 2 m/s and at the current $c_{obs}$; an obstacle course at $c_x$ (to measure the obstacle gap); 250 N pushes; **raw probes without the deploy wrapper** (instant 4 m/s from rest, 1 m/s sideways, 2 rad/s spot turn: diagnostic, not used for the ceiling); **spot turns at μ 1.0 and 1.6** (hip angle, torque share, clearance; D4); **bank angle** in the 5 m/s turn (D12: if the robot doesn't bank, `bank_into_turn` comes back). Run **twice**: clean, and with sensor noise and gyro bias at 2× (environment-side only). Probe CSVs are gzipped after each check (v2 filled the disk at about 1.2 GB per check). | every 200 it | the MuJoCo ceiling (slow-ramp, clean run); best models |
| **Drift battery:** straight runs at 2, 4 and 7 m/s, each at 0 kg, 10 kg centred, 12 kg with CG +14 cm, and 10 kg with ±7 cm sideways offset. Heading from the orientation quaternion, never the integrated gyro (that once read −15° for a true −3.4°) | every 400 it | pass: ≤ 5° heading and ≤ 5 m sideways at 100 m in every case |
| **Physics time step:** the goal watcher's main runs at 0.5 ms and 10 ms steps | stage exits, then every 1,000 it | drift once grew from 1 m to 12 m between steps; the hidden evaluator's step is unknown |
| **Leaderboard-style battery:** every training terrain, falls and self-collision in every scenario | every 400 it from S3 | a run is ranked only with no fall and no self-collision anywhere |
| **Self-collision sweep:** commands 2.5-3.5 m/s | every 400 it from S3 | run 14 touched its base at exactly 3.0 m/s |
| **Deployability audit:** 22 scenarios, about 300 checks | each stage exit; every 1,000 it in S4-S5 | stage exits; selection |
| **Stress test:** Terrain.py (`origin/ultimate_test`, with the `--model` fix d78d522 and raw-unit noise ccda4c6), **with its gain, mass, effort and damping randomisation switched off** (it breaks the rule below otherwise); 4 seeds per check, **36 or more for the final run-off** | S4 and S5 | final selection. On constrained_test, 12 seeds could not separate checkpoints with fall rates near 10 % (36 seeds: p = 0.71) |
| **Speed sweep:** commands from 3 m/s to the cap in 0.5 m/s steps | end of S4, and S5 | the frozen cap; more command giving less speed means the robot gives up at its cap |
| **Reward budget** (reward reference 12.4) | first 100 it of each stage, then every 500 it | weight corrections between resumes |

**The collapse alarm (v2 lesson).** v2's goal checks all went through the deploy shaper and stayed green while the robot, given instant commands, drove backwards (full-stick lane 2.76 → −1 m/s). So training also logs the **achieved speed per lane** (full-stick, dash, at-cap, skate, transition) every iteration, and the raw probes above run at every check. A lane whose achieved speed drops by more than 30 % over 300 iterations flags the run like a noise rise (section 11).

**No physics-changing evaluators.** Checks change only the environment (payload, pushes, terrain, sensors, commands). An earlier tool randomised gains, masses and damping and inflated noise 4-20×; its results were misleading (SPEED_PLAN R0.4).

**Reading the clean and noisy runs.** If the noisy run falls apart while the clean one holds, the realism settings in 6.1 are too weak. If the clean top speed drops more than 0.1 m/s after a change, that change is too strong or too early.

### 12.2 Best models and the stop rule

Four "best" folders, updated after every goal check. v2's single strict gate never passed (kerbs always failed), so for hours nothing was saved.

| Folder | Requirement | Ranked by |
| --- | --- | --- |
| `best_strict` | no fall and no self-contact in every scenario, kerbs included | mean top speed at 0 and 10 kg |
| `best_no_kerbs` | the same without kerbs | the same |
| `best_speed` | full-stick test with no fall | slow-ramp top speed |
| `best_robust` | full-stick test, drift battery, pushes | top speed at 10 kg |

Keep a copy of every best model outside `logs/`, with its `params/` folder. The submission is chosen by measured results across all four.

**Stop rule.** Two audits in a row without improvement: stop, find out why, resume from the best stable model. A single bad check is a flag, not a verdict.

### 12.3 Judging fairly

- Same start, same seed, same number of robots, same fixed check worlds; compare measured outcomes, never training reward.
- Differences under about 0.05 m/s are noise. Gait decisions need ≥ 3 seeds and ≥ 1,500 iterations (SPEED_PLAN X29).

### 12.4 On the robot (deploy side)

- **Command limit:** the frozen cap.
- **Acceleration and braking:** 3 m/s²; **turning:** the turn limit of 7.2. The same limits the CG band was measured at.
- **Heading hold** inside `final.pt`, as trained (section 7.1): the heading error goes into the wheel slots of `joint_pos`.
- **Declared state.** `final.pt` keeps state between calls: the shaped command and the heading reference. The submission contract allows hidden state only if `deploy.yaml` says so, so `deploy.yaml` declares it, and says that the state resets when the input is a back-filled first observation (every history frame identical, as `history_backfill_first_frame` produces at episode start). The pre-launch test checks that two episodes run back to back through the same `final.pt` start from the same state.
- **Optional IMU slow-down governor:** if roll or pitch rate exceeds 1.5 rad/s, limit speed to $v_{roll} - 0.4$ m/s for 1 s, then release at 1.5 m/s². On constrained_test it cut falls about 3× at 5 m/s, but gave no benefit at 4 m/s and cost about 0.8 m/s of mean speed at 5 m/s (3.85 → 3.06). Its old 3.0 m/s limit was set below the 3.44 m/s wheel limit; with rolling resistance the rolling limit is about 3.0, right in the 3.0-3.6 m/s switch where v2 fell, hence $v_{roll} - 0.4$. The wrapper rewrites the command in every history frame; order: clamp, governor, 3 m/s² shaper, turn limit. **D10:** it is built and exported switched off; at the end of S4 it is A/B-tested in MuJoCo on the leaderboard battery (falls against speed), and shipped only if it removes falls the policy itself can't.

---

## 13. Using the second GPU: control runs for decisions and the report

The HPC account allows 2 GPUs. While the main run trains, the second runs one-change control runs from the main run's stage-exit checkpoints. Each comparison pins $c_x$, $c_y$, rho and the lane mix, runs ≥ 1,500 iterations, and is judged by the MuJoCo checks.

| Branch point | Control run | Answers |
| --- | --- | --- |
| S3 exit | transition lane off | is the transition lane what keeps the full-stick test standing? |
| S3 exit | $c_{obs}$ fixed at 2.5 m/s | does graded obstacle speed cost flat speed? |
| S4 exit | speed-turn margin off (3.0 m/s² only) | does the turn margin help kerb-plus-turn falls? |
| S4 exit | rho held at 0.85 vs raised to 1.0 | what does full robustness cost in speed? |
| S5a | each robot-parameter item (if approved) | its speed cost |

These also give the professor's requested robustness evidence for the presentation. Weight tuning (by hand, population-based training or self-tuning penalty weights) follows the same rules: pinned dials, MuJoCo judgement.

---

## 14. Resume and warm start

**Resume, don't warm-start**, once the curriculum has moved. A warm start copies the network but resets the curriculum, costing about 1,000 iterations. Everything below is saved in the checkpoint and restored by `--resume`:

- caps, their window lists, the interlock's pause counter and rotation position;
- rho, the stage, the row cap and **every robot's terrain level**;
- $c_{obs}$ and its windows;
- the predictor's weights, optimizer, blend value and gate streak;
- the entropy schedule position and the adaptive learning rate;
- the CG band table, and the band calibrator's accumulators, rings and history;
- the MuJoCo ceiling, stored **per run** inside the checkpoint, not in a shared file. In v2 the shared `cap_ceiling.txt` once cut the cap on resume, and the shared `cg_band/current.json` let a resume from 10,100 load an abandoned branch's band.

**Every run folder records the git commit and the full `git diff`** of the code that trained it. v2 trained on uncommitted code that was later stashed and nearly lost.

**Warm start from the v2 model** (only if from scratch is too slow for the deadline):

1. Set the curriculum state explicitly to S2's start (cap 1.0, rho 0.5, row cap 3). Check the predictor gates before using it.
2. **Critic-only warm-up**, 150 iterations: actor frozen, new rewards at full weight, until the value loss is back within 1.5× its starting level. The value function learns the new reward scale before the policy moves.
3. New and changed reward terms ramp 0 → 1 over 500 iterations; under the interlock this is a continuous ramp, so no dial is promoted meanwhile.
4. Optimizer state carried over by parameter name.
5. Watch flight from the first iteration: v2 learned its gait while rewards still paid for flight.

---

## 15. Open issues and questions

### 15.1 Questions for xTerra

1. **May we randomise the robot's own parameters** in training (masses, gains, motor strength, battery sag, joint friction)? It decides section 6.5.
2. ~~May training use the evaluator's wheel contact model instead of an external drag force?~~ Decided by the team (v2.3): the external drag force (section 6.4). Ask only if xTerra raises it.
3. **What does the hidden evaluator add:** sensor noise (defaults?), actuator delay, physics time step?
4. **What tilt counts as a fall** in the evaluator? Measured: 57-64°.
5. **Is a non-diagonal fast gait really disallowed?** It's the team's reading of the review; a ranked team reached 8.43 m/s with an unknown gait. The S3 diagonal gate depends on it.
6. **How does the payload move** in the hardware test? It decides the moving-payload design (6.2).

### 15.2 Known weak points

1. **The rolling limit under rolling resistance is unknown** until measured; S2's target and S3's floor depend on it.
2. **The external drag force doesn't model torsional friction**, which affects skid turns. Check spot turns in MuJoCo at the S1 exit.
3. ~~The height command and the CG band aren't connected.~~ Resolved (v2.3): the pose command is held at zero (section 7.2), so the band needs no link to it.
4. **The fixed yaw range is only partly tested.** v2 fixed it at ±2 rad/s from 10,300: training yaw error fell to 0.09 of the command and MuJoCo spot turns at 2 rad/s reached about 1.0 of the command, but spot turns at 0.5 rad/s stayed at 0.60-0.87 and 5 m/s + 0.5 rad/s at 0.42-0.55 (v2 log, 10,300-11,358). Small turns are the weak point.
5. **The obstacle gap.** If $c_{obs}$ freezes below $c_x$, the blind policy meets obstacles faster than it trained for. Only a height scan would remove this; it would change the observation contract.
6. **The moving-payload design is a guess:** SPEED_PLAN lists instant re-draws as a mistake but doesn't record why.
7. **The interlock makes stages longer.** The S1 and S3 time limits were raised (2,000 and 4,000 iterations); watch whether they are hit.
8. **The entropy schedule** (0.005 → 0.0012 over 3,000 iterations) is a judgement from earlier runs' final values, not a tested schedule.
9. **Stairs are not trained** (team decision). The 10 Nov leaderboard fall (stepping sideways into a step) and the submission's unranked result both came from stairs; if the final evaluation includes stairs, this case is uncovered.

---

## 16. Before launch

**Measure first:**

- [ ] **Rolling limit:** with legs locked, under the chosen rolling-resistance mechanism, the sustained top speed and coast-down match the evaluator's within 0.05 m/s; record the rolling limit and set S2's target and S3's floor from it.
- [ ] **Throughput** with the full terrain grid, in the 64-robot smoke run and a 4,096-robot short run; recompute the time budget.

**Test the machinery:**

- [ ] Cap logic on made-up statistics: promote, hold and demote on pooled windows; floors; windows cleared after a change.
- [ ] **No gate statistic reads empty at the starting caps** (v2's sideways and turn caps never moved for this reason).
- [ ] Interlock: never two promotions at one decision; demotions still happen; the 3-decision pause; no promotion during a continuous ramp or a noise rise; rotation works.
- [ ] Predictor gates logged per speed band; the blend waits for them and holds every dial while it runs.
- [ ] Lane shares measured over 10,000 new targets match the stage table within 1 point (one draw per robot per target); at-cap share in S4 is 40 %; obstacle robots give ≥ 200 strikes per window at the starting $c_{obs}$.
- [ ] The pose command reads exactly zero in every slot, in training and through the exported `final.pt`.
- [ ] The heading error in the wheel slots is the same in training and in `final.pt` for the same gyro and command stream, in every lane.
- [ ] `final.pt`'s state: `deploy.yaml` declares it; two episodes run back to back through one `final.pt` start from the same state.
- [ ] Leg actuators: the simulator, the physics wrapper, `actuator_saturation` and the MuJoCo tools give the same torque limit at the same joint speed (`measured_actuator.py`), and `deploy.yaml` carries the curve.
- [ ] No command breaks the turn limit after shaping: $\min(3.0,\ 0.9\,\mu_{min} g)/|v_x|$ for its robot.
- [ ] The deploy-wrapper lanes call the same code module that is exported.
- [ ] Command jitter's dead band returns exactly zero inside ±0.05.
- [ ] Observation noise is added to raw values before scaling; reaches the actor only; the critic's inputs are clean.
- [ ] Separate leg and wheel action-noise caps and floors work.
- [ ] Stop lane snaps to zero, and `stopping_speed` reads the release time.
- [ ] Each wheel's friction changes mid-episode; the payload is a child body; the moving-payload slide happens once.
- [ ] Strike detector: driving into 10 cm kerbs counts one strike per front wheel per kerb; success, stall and fall are classified correctly on scripted cases.
- [ ] $c_{obs}$ promotes, holds, demotes and stays within [2.0, $c_x$].
- [ ] Fast-obstacle tiles generate and are excluded from the tracking gates.
- [ ] A robot with a large gyro bias driving perfectly straight reads about zero error in `straight_yaw_bias` and `heading_hold` (rewards use the true state).
- [ ] Every item of section 14's list survives `--resume`.
- [ ] Obstacle exposure by speed band: robots at ≥ 4.5 m/s spend most of their time on obstacle tiles in the obstacle lane; the off-grid time-out fires and is not counted as a fall.
- [ ] Strikes are counted on obstacle tiles only; a scripted 0.7 m/s crawl under a 5 m/s command scores as a stall.
- [ ] A forced NaN resets that robot as a time-out: no −250, not in the fall gates, not in the CG band statistics.
- [ ] Payload as a child body: the stance CG height, the critic's payload descriptor and the predictor's mass and CG labels read the payload body, not the base (all three read the base on `cg_implementation`); mirror rules cover the predictor's labels and outputs (CG y, per-wheel quantities), not only the 60-d frame.
- [ ] The numba gap kernel and `tests/test_numba_gaps.py` match the new self-collision pair list (reward reference 9.2).
- [ ] Every run folder holds the git commit and diff; the ceiling and the CG band are restored from the checkpoint on `--resume`, never from a shared file.
- [ ] Smoke run: 64 robots × 3 iterations, export, one MuJoCo run including the full-stick test.

---

## 17. What changed, and why

### 17.000 Version 2.6 (team decisions D1-D19, 2026-11-27)

| Decision | Change |
| --- | --- |
| D1 | CG band recalibration uses `cg_implementation`'s rules, off in S1, per-run files (9.1) |
| D2, D6 | Self-contact physical + termination; wheel solimp 0.001; both match the evaluator's MJCF (6.7) |
| D3 | Yaw gate on the speed rewards; command-to-wheel feedforward head in the actor |
| D4 | μ 1.0 / 1.6 spot-turn checks; high-grip tail 1.25-1.6 from S5a |
| D5 | Ceiling margin stays +0.3 |
| D6 | Pushes: 40 % trunk, 60 % on leg and wheel bodies at half force; hips relaxed in turns |
| D7 | At most one demotion per decision unless falls > 30 %; LR floor 1e-4 |
| D8 | Rate hinge added to `action_rate`; easing kept |
| D9 | Drag force confirmed |
| D10 | Governor A/B at the end of S4 |
| D11 | The predictor estimates $h_0$ (gate < 2 cm) |
| D12 | Bank term off; bank angle measured; revived if the robot doesn't bank |
| D13-D19 | Reward changes, reward reference 12.11 |

### 17.00 Version 2.5 (reward audit, 2026-11-27)

| Change | Why |
| --- | --- |
| Glossary and section 9 matched to reward reference v2.3: $G_{gait}$ grace for a single wheel only; `wheel_placement` ramp ends at −0.5; `wheel_slip_low_mu` at half weight from S5a | reward audit: the old grace let flying trots and bounds keep leg pay; the tighter placement window is untested at −1.0 |

### 17.0 Version 2.4 (audit of `cg_implementation` and `constrained_test`, 2026-11-27)

| Change | Why (source) |
| --- | --- |
| Predictor gates set to v2's measured values (velocity 0.25 / 0.50, contact 92 %, force 20 %, μ 0.25) | the original gates were never met in the whole v2 run; at 2,000 iterations this plan would have stopped (`cg_implementation` rl_cfg.py) |
| Turn limit $\min(3.0,\ 0.9\,\mu_{min} g)/|v_x|$; 3.75 m/s² margin removed | v2: 4.0 m/s² cost top speed 4.73 → 4.38, 3.0 recovered it; turns above the friction circle can't be tracked (constrained_test 0.3 g) |
| Strikes scored on obstacle tiles only; stall = under 0.5 × target for 1 s | edge detector open 26.6 % of steps on rough ground; the 0.3 m/s stall missed a 0.7 m/s crawl (constrained_test) |
| Off-grid time-out; fast-obstacle runs 4 → 16 cm | fast robots spent 48.7 % of their time on the border (constrained_test); row cap 10 left the runs at about 7 cm |
| NaN and blown-up robots reset as time-outs | both branches; a −250 fall would pollute the gates and the CG band |
| Raw (unwrapped) probes and per-lane achieved speed as a collapse alarm | v2's wrapped goal checks stayed green while the robot drove backwards |
| Stress test without physics randomisation; 36+ seeds for the final pick | Terrain.py randomises gains and masses; 12 seeds couldn't separate checkpoints (p = 0.71) |
| Governor limit $v_{roll} - 0.4$; its speed cost recorded; wrapper order fixed | the old 3.0 m/s sits on the new rolling limit; it cost 0.8 m/s at 5 m/s |
| Resume adds the learning rate, band calibrator, per-run ceiling; git hash and diff per run | v2: shared ceiling and band files leaked across resumes; training on stashed code |
| Drag checked on a 10 cm kerb; port only the actuator part of the branch constants | rolling friction alone made v2's kerb fall; the branch file also sets condim 6 (double counting) |
| Friction and yaw-range claims corrected | per-wheel friction didn't remove all push-rolls; the fixed yaw range was tested in v2 |

### 17.1 Version 2.3 (team decisions, 2026-11-27)

| Change | Why |
| --- | --- |
| Pose command (height, pitch, roll) held at zero; height command removed from 7.2 | a −15 cm command put the CG under the band's lower edge and hard floor (termination); no term pays for pose tracking; the dash starts from stance |
| Lanes: one draw per robot from a table that sums to 100 %; at-cap keeps its share, other lanes scaled; remainder gets uniform commands | v2.2 listed 120 % (S3) and 113 % (S4); sequential draws would have left at-cap near 23 % in S4 |
| Rolling resistance: external drag force decided; the MJCF wheel contact is a fallback only | team decision; leaves the official training contact settings untouched |
| Leg actuators use xTerra's measured dyno curve (6.6) | xTerra's own characterisation (2026-11-24); the starter's line understated the motor 2-3× at speed |
| Heading error written into the wheel slots in every segment; `final.pt`'s state declared in `deploy.yaml` | the observation must mean the same in training and on the robot; the submission contract allows hidden state only if declared |
| Reward reference renamed in the text (`REWARD_REFERENCE.md`); "MuJoCo ceiling (section 4.3)" | file name; the bare "(4.3)" read like a speed |

### 17.2 Version 2.0 to 2.2, compared with version 1.3

| Change | Why (source) |
| --- | --- |
| One dial at a time (interlock); predictor blended on its own with accuracy gates | v2 ramped cap, rho and predictor blend together: falls 3.5 → 20 %, CG zone 1 99 → 76 % (v2 log); run 1 (implementation guide); CG plan phases |
| rho needs 2 healthy decisions in a row | v2: rho 0 → 0.5 in 300 it raised falls 4 → 8 % |
| Forward promote bar 20 % → 14 % | the cap ran away at 20 % (playbook, SPEED_PLAN) |
| S2 turn exit 30 % → 70 %; S4 adds 50 % | v2 measured 66-75 % and had to relax its own bar |
| A no-fall gate for every case excluded from the speed gates | SPEED_PLAN X26 |
| Reward gate $G_{gait}$: leg pay only with no wheel or one diagonal pair up (v2.2) | a front-pair bound still earned net reward under the old "≤ 2 wheels up" gate (reward reference 0.4) |
| How the CG band starts, and band updates from tip-over falls only (v2.2) | unrelated falls (kerbs, pushes) would drag the curve down |
| Stairs removed: no stair tiles, lane or gate | team decision |
| Rolling resistance from iteration 0, as an external force on the normal load | evaluator realism (SPEED_PLAN 8.1, D17); the old drag used the full contact force |
| Robot-parameter randomisation removed unless xTerra approves; no soft wheel contacts | xTerra README; SPEED_PLAN R0.2, X22 |
| Joint velocity noise ±1.5 → ±0.5 rad/s; gyro ±0.05 with a 10 % tail at ±0.2; gyro bias ±0.01; encoder bias; command jitter with dead band; official delayed actuators | team-trained values; CG models collapse at about 5× noise (implementation guide 20.5); SPEED_PLAN D21, D24 |
| Friction floor 0.15 → 0.25 (tail 0.2), high grip ≤ 1.25 | 0.15 cost top speed (playbook); SPEED_PLAN K21 |
| Payload as a child body, per episode, 40 % unloaded, slow moving-payload slide | one-change test; SPEED_PLAN X18, X20 |
| Exploration and PPO section | implementation guide lessons 2, runs 2 and 5; MASTER_PLAN E5; playbook 3.3; CG plan lesson 2 |
| Lane shares by stage; turn lane 10 % in S4; at-cap 40 % in S4 | 20 % turn lane cost top speed (implementation guide run 7) |
| Jumps 15 % of segments; deploy wrapper in 40 % of straight segments | playbook 7; implementation guide lesson 9; SPEED_PLAN D27 |
| Transition lane; full-stick test through the wrapper as a gate; skate margin ≤ 0.5 m/s in S3 | v2 fell at 3.6 m/s in the full-stick test; run 14 self-contact at 3.0 m/s; FINAL_AUDIT recommendation 5 |
| Speed-turn margin up to 3.75 m/s² (**reverted in 2.4**, see 17.0) | CG run raised training turns to 4 m/s² after turn-plus-obstacle falls (a misread: the v2 log shows 4.0 cost top speed and was lowered to 3.0) |
| Flat terrain 18 % → 35 %; row cap as an interlocked dial; terrain levels saved | CG run (flat 40 %, terrain climbing cut speed, resume reset terrain) |
| MuJoCo ceiling from slow-ramp tests only | v2: early full-stick tests read 0 and pinned the ceiling at 0.5 m/s |
| Drift battery, time-step checks, leaderboard battery, self-collision sweep, four best folders, no physics-changing evaluators | playbook 3.1-3.2, 10; v2 best-model gap; SPEED_PLAN R0.4 |
| Second-GPU control runs | SPEED_PLAN X29; professor's request for robustness evidence |
| Resume list and warm-start procedure | implementation guide lesson 6; CG plan phases 2-3 |
| Time budget from measured iteration times | v2 log (about 11 s); HPC guardrails (about 17 s on the A100) |

---

## 18. Where each piece came from

| Piece | From |
| --- | --- |
| Stage machine, deployability gate, MuJoCo ceiling, lanes and shaping, rho and the robust-first lock, tracking-based terrain, CG band recalibration | cg_implementation (one-shot v2) |
| Pooled 3-window hysteresis, frozen cap for the polish, mid-episode per-wheel friction, obstacles at speed, audit, stress test, speed sweep, slow-down governor | constrained_test |
| Interlock, predictor gates and warm-up, critic warm-up | implementation guide lessons; CG implementation plan section 7 |
| Gate tolerance, turn-lane share, robustness values, drift battery, best folders | retraining playbook; implementation guide |
| Evaluator realism, environment-only randomisation, gyro model, command jitter, wrapper in the loop | SPEED_PLAN |
| Noise caps and entropy | MASTER_PLAN; implementation guide |
| Rolling-friction risk and gates | FINAL_AUDIT |
