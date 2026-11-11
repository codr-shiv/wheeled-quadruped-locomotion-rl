# Retraining playbook: what to do differently when training DHAV-Hy from scratch

This file collects everything learned from runs 1–22, the eight one-change tests, the leaderboard check of 10 November and the drift work on 10 November. Read it before writing the first line of a new training setup. It is written so that a new run can start with the right defaults instead of rediscovering them over ten resumed runs.

Sources inside this repository:

- `IMPLEMENTATION_GUIDE.md`: section 10 has the run-by-run story.
- `ABLATION_REPORT.md`: the one-change tests.
- `submission/MODEL_CARD.md` on branch `test/heading_hold`: the heading hold.
- `scripts/robust_suite.py`, `scripts/eval_battery.py`: the checks.

Branches:

- `main`: run 14, iteration 10,100, the submission.
- `test/sub1_robust`: robustness code, the checks, and this file.
- `test/heading_hold`: the heading hold.
- `test/gait_worthy`: run 19, speed-only.
- `test/knee_method`: run 18.

---

## 0. The rules that never change

1. **Never edit the robot model** (`dhav1w.xml`, URDF, meshes) or any physical value: masses, inertias, motor limits and torque curves, PD gains (Kp 40, Kd 1 on legs), action scales (hip 0.125, thigh/calf 0.25, wheel 5.0 rad/s), joint limits, wheel speed limits. To fix a trainingop from problem, change rewards, curriculum, randomisation or network. Never the robot.
2. **The actor takes 360 numbers and gives 16, in a fixed order.**
   - Input: 6 frames × 60, term-major, oldest first: command 3, gyro 3, gravity 3, joint position 16 (wheels zeroed), joint velocity 16, last action 16, pose command 3.
   - Output: interleaved per leg FL, FR, RL, RR, each hip, thigh, calf, wheel.
   - A wrong order raises no error: the policy just behaves like noise.
3. **Submission:** `submission/` holds `final.pt` (TorchScript), `final_weights.pt`, `deploy.yaml`, `agent.yaml` and `MODEL_CARD.md`, all from the same run. The network code that built the weights must be committed in the same commit.
4. **Git:** commit as you work, on a technical branch name, with team identity `team-8914`. Only the owner pushes. Keep the repository private.
5. **The policy is blind.** Anything the actor sees must exist on the real robot from joint encoders and the IMU. Privileged information goes only to the critic.

---

## 1. What is actually scored, and what that means for training

| Part                                       | Weight | What it really tests                                                                                                               | Training consequence                                                                                                                               |
| ------------------------------------------ | ------ | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| Real 100 m dash on a football field        | 60 %   | Standing start with at least 10 kg on top, a human radio driver, two attempts, **a fall scores zero**                        | Payload is the normal case, not a corner case. Launch from standing at full stick. Hold a straight line by itself under payload. Grass. Never fall |
| Hidden simulation evaluation (leaderboard) | 25 %   | Ranked only with **no fall and no self-collision in any scenario**; then by max forward speed. Mostly one-direction commands | One fall anywhere (stairs, sideways into a step) removes the ranking. Self-collision counts. Drift lowers the speed they measure                   |
| Report                                     | 10 %   | Asks for ablations                                                                                                                 | Plan one-change tests from the start; most of our runs changed several things at once                                                              |
| Presentation                               | 5 %    | Novelty                                                                                                                            |                                                                                                                                                    |

**Leaderboard lesson (10 November).** Our policy was listed as fell = yes, max vx 2.59 m/s, while it ran 5.78 m/s with no fall on flat ground in our own runs of the official evaluator.

- **The fall:** on stairs, which were never in training.
- **The low speed:** most likely payload drift. With 10 kg the robot turned about 3°/s, so its speed along the track fell from 5.2 to 3.3 m/s within 18 s.

**Test what the organisers test, not only what the README script runs by default.** Their default forward sweep stops at 3 m/s and does not drive into stairs sideways.

---

## 2. Physics numbers that shape every decision

Measured in the official simulator unless marked as an estimate.

| Fact                                   | Number                                                                                                                                               | Consequence                                                                                                       |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Wheel rolling ceiling                  | 40 rad/s × 0.086 m ≈ **3.44 m/s** (45 rad/s is no-load, unreachable)                                                                         | Above about 3.4 m/s only leg strokes add speed                                                                    |
| Wheel command at speed                 | The policy asks for the full ±45 rad/s cap **100 % of the time** at every command from 4 to 7 m/s (raw output 108–186 rad/s before the clip) | The wheel channel is saturated; all extra speed is leg sweep. The real wheel drivers must accept 45 rad/s targets |
| Where speed comes from (7 m/s command) | about 3.3 m/s wheel rolling + about 2.6 m/s rearward hub sweep                                                                                       |                                                                                                                   |
| Knee (calf) motor                      | no-load 9.52 rad/s; runs at **104–108 %** at top speed                                                                                        | Faster strokes must come from the thigh (no-load 19.03 rad/s)                                                     |
| Front thigh                            | torque-limited 72–74 % of stance; front wheels land 19–27 cm ahead of the hip                                                                      | Landing closer to the hip needs a different gait, not a penalty (run 18)                                          |
| Payload cost                           | about **0.056 m/s per kg**; body sags 0.43 → 0.37 m at 12 kg                                                                                  | 10 kg costs about 0.5 m/s: train top speed under payload                                                          |
| Gait limit                             | the flying trot is good for about **6.0 m/s** unloaded (run 19 speed-only peaked at 6.04)                                                      | 6+ needs a different gait or a different start, not more reward tuning                                            |
| Realistic ceiling (estimate)           | 7.1–7.3 m/s unloaded, 6.6–6.8 with 10 kg; 8.1–8.7 absolute                                                                                        | **10 m/s does not fit these motors** (about 500–700 N per leg in about 34 ms of stance)                    |
| Thrust at steady speed                 | averages to zero                                                                                                                                     | More thrust rewards do not add speed (run 16 raised wheel-down time and force, no speed gain)                     |
| Low friction 0.3                       | 1.7 m/s, no fall                                                                                                                                     | Football grass is not ice; keep the friction floor at about 0.25                                                  |
| Battery sag                            | about −0.33 m/s per 5 % voltage drop                                                                                                                | Not trained yet (section 7)                                                                                       |

---

## 3. Before the first iteration: infrastructure checklist

Set all of this up and test it in a 50-iteration smoke run before a long run.

### 3.1 Checks that run on every checkpoint, from iteration 0

Run them with `scripts/overnight_watch.sh` and `scripts/overnight_check.py`, on the CPU, so the GPU keeps training.

| Check                                                                       | Script                                                                                                               | Every                   | Notes                                                                                                                                            |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Speed at 1–7 m/s commands                                                  | `speed_probe.py`                                                                                                   | 100                     | Official evaluator                                                                                                                               |
| Motor use at top speed                                                      | `motor_probe.py`                                                                                                   | 100                     | Speed and torque as % of limit per motor                                                                                                         |
| Gait: cruise 0/10 kg, landing, stance per leg, torque limits                | `gait_probe.py`                                                                                                    | 100                     |                                                                                                                                                  |
| **Drift: heading angle and sideways at 100 m**                        | `robust_suite.py` (drift, lowdrift)                                                                                | **100**           | See 3.2: this was the most important missing check                                                                                               |
| Stop from speed, launch from standing, stick, standing pose, grass          | `robust_suite.py`                                                                                                  | 100 (quick), 400 (full) |                                                                                                                                                  |
| Randomised worlds and 10 cm kerbs                                           | `robust_probe.py`                                                                                                  | 400                     |                                                                                                                                                  |
| **Leaderboard-style battery**                                         | `eval_hs_dhav1w.sh`, `eval_policy_dhav1w.py --terrain all`, `eval_battery.py` (time steps 0.0005, 0.005, 0.01) | 400                     | Falls **and self-collision** in every scenario, including stairs and sideways into stairs. We only ran this after the leaderboard came out |
| Health: checkpoint finite, export works, `final.pt` equals the checkpoint | `health_check.py`                                                                                                  | 100                     |                                                                                                                                                  |

### 3.2 Drift check: what we forgot, and how to do it right

We only started measuring drift at every check in run 20, and only measured payload drift properly on 10 November. A full day of training went by without knowing that a 10 kg payload sent the robot 150° off course. From now on, every check must include:

- **Heading from the base orientation (quaternion), never from integrating the gyro.** Integrating body yaw rate during a bounding gait read −15° when the truth was −3.4°.
- **Straight runs at 2, 4 and 7 m/s commands**, each at 0 kg, 10 kg centred, 12 kg with COM +14 cm, and 10 kg with COM ±7 cm sideways. Record the heading at 18 s, sideways distance at 100 m, and the time to reach 100 m.
- **Physics time steps 0.0005 and 0.01 s.** Drift grew from 1 m to 12 m unloaded on the coarser step, and the hidden evaluator's step is unknown.
- **A pass/fail line:** at most 5° heading and 5 m sideways at 100 m in every case. Flag any check above it in the report.

Baseline drift of 10,100 for comparison (7 m/s command, heading at 18 s):

| Case                     | Network alone                      | With heading hold |
| ------------------------ | ---------------------------------- | ----------------- |
| Unloaded                 | 3.4°                              | 0.8°             |
| 10 kg                    | 46–56°                           | 2.7°             |
| 12 kg, COM +14 cm        | 66°                               | 1.3°             |
| 10 kg, COM 7 cm sideways | **150°** (turns round)      | 3.7°             |
| Unloaded, 2 m/s          | +4.5°/s (62° in 12 s with 10 kg) | under 2°         |

### 3.3 Training mechanics that bit us

- **Curriculum state must survive `--resume`:** keep it in env attributes named `_xt_speed*`.
- **Pinned contract per checkpoint:** the runner writes `params/deploy_model_N.yaml`; export from that file. `export_final.py` needs `--lin-vel-x-max <validated>` or `--keep-deploy-range`.
- **The last checkpoint is N−1.** Use `MAX_ITER=401` to get `model_10500.pt` from 10,100, and run the final check by hand.
- **Resume, don't warm-start, once the curriculum is advanced.** A warm start resets the curriculum and costs about 1,000 iterations.
- **NaN guard on:** one NaN in 4,096 robots otherwise kills the run.
- **Noise cap:** cap the action std. The base cap is 4.0 and the skate runner uses 2.0; with no cap, wheel std once climbed from 1.2 to 84. Read `Policy/std_legs` and `Policy/std_wheels` separately.
- **Stairs training is expensive:** about 15,800 → 6,650 steps/s and 15.2 of 16 GB GPU memory. Budget for it.
- **CPU contention:** heavy analysis on the CPU during checks made three drift checks error out. Run extra analysis between checks, or pin the checks to their own cores.

### 3.4 Operations: incidents that cost us hours

| Incident                                                                                       | Fix to build in from the start                                                                                                                                                                                    |
| ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PC shut down mid-test (05:15)                                                                  | Every long job is a resumable sequence (`run_ablations.sh <names…>` takes a list); status file with START/DONE lines; checkpoints every 100 iterations                                                         |
| Folder switched to another branch while a test ran (15:32): the test trained on the wrong code | **Never switch branches in a folder that is training.** Run each branch in its own `git worktree`, and run Python with `PYTHONPATH=<worktree>`, or the installed package imports the main folder's code |
| Check scripts had the main folder's path hardcoded                                             | Find the repository from the script's own path (fixed in `5d6804a`). No absolute paths in scripts                                                                                                               |
| `logs/` moved to the desktop Trash during run 3                                              | Keep a copy of every checkpoint you care about outside `logs/` (`models/`), with its `params/` folder                                                                                                       |
| `pkill -f` killed its own shell                                                              | Find processes by PID with `ps -eo pid,args \| awk …`, then `kill <pid>`                                                                                                                                      |
| A waiter script matched the wrong process and exited at once                                   | Test the waiter's process match before relying on it                                                                                                                                                              |
| A regex in a monitor filter missed iterations 10,600 and 10,800                                | Test filters on real log lines                                                                                                                                                                                    |
| A guide was emptied by redirecting `git show` of a stash that did not exist                  | Never redirect a git command's output over a tracked file                                                                                                                                                         |
| `pytest` and `pandas` are not installed                                                    | Tests use stdlib `unittest`; analysis uses `csv`/`numpy`                                                                                                                                                    |

---

## 4. Network and observation design

- **History:** an LSTM (128) over the 6 frames, then an MLP 512-256-128 (360,336 actor parameters, 0.65 ms per step on one CPU thread). MLP, GRU and LSTM were close (reward 13.4 / 13.9 / 14.7 after 300 iterations); LSTM is about 1.5× slower per iteration.
- **The LSTM is reset every step**, so the policy is a pure function of the 6 frames (0.12 s, about 38 % of a stride). It cannot remember anything longer, including its heading.
- **Heading is not observable.** Plan the heading hold from day one (section 6). Do not expect a reward to make a blind, memoryless policy hold a heading it cannot see.
- **The command the policy sees is leashed** (at most 1 m/s above measured speed in 75 % of segments). This flattens the speed reward 6× when the target is far above the current speed. Keep the leash share at 75 %: 90 % made it worse.
- **Optional, if the network may change:** a truly recurrent actor with memory between steps (360 in, 16 out unchanged). It needs recurrent PPO and resets between rollouts, and is a new architecture to export and commit with its weights.

---

## 5. Curriculum and training order: what worked

Run one difficulty ramp at a time.

1. **Robustness first, at low speed** (runs 1–3).
   - The speed cap holds at 2.0 m/s while robustness `rho` rises to the problem-statement values.
   - Speed unlocks at `rho ≥ 0.8`, or after 60 decisions held, whichever is first; it latches.
   - Terrain held at row ≤ 5 until speed unlocks; `rho_step` 0.025.
   - Run 1 failed because robustness and terrain ramps ran together.
2. **Speed past rolling** (run 3): skating appeared by itself once the world stopped getting harder: 4.23 m/s at 2,000 iterations, 4.86 at 5,000.
3. **Sideways and turning** (runs 5–7).
   - Use wide kernels (sideways 0.3–0.5, turning 0.3–0.8) plus linear kernels; a narrow kernel gives no gradient and the skill never starts.
   - A turn lane for 10 % of robots (20 % cost top speed).
   - Relax the leg penalties (hip deviation, leg pose, wheel touchdown, leg utility) in proportion to the sideways and turning command. Sidestepping appeared 400 iterations later.
4. **Accuracy at every speed** (runs 8, 11): `low_speed_linear` = 1 − error/width (width = max(1 m/s, 0.3 × command)) at weight 4; main speed kernel 25 % of the command. Accuracy came with no speed cost.
5. **High-speed stroke** (runs 9–14):
   - `coordinated_stroke` pays the real rearward hub speed from all leg joints together, averaged over all four legs, once the body is past rolling speed. It pays nothing when the knee cancels the thigh.
   - Ease the smoothness penalties above 4 m/s commands only.
   - Cap the speed gate tolerance at 12–14 %; at 20 % the cap ran away and squeezed out other skills.
6. **Real-run robustness** (runs 20–22 and the one-change tests): add one group at a time (section 7).

**A good from-scratch order:**

1. Steps 1 → 5, with section 7's "free" robustness on from the start.
2. Section 6's drift measures on from the start.
3. Stairs at a low share from the start, with commands limited on them.
4. Grass last and weak.
5. A speed-only stage at the end, keeping the instant-start lane.

---

## 6. Drift: causes, what failed, what works

### 6.1 Causes (measured on 10,100)

- **The policy cannot see its heading.** It sees only its yaw rate over 0.12 s, so a small, steady yaw-rate bias adds up into a large heading error.
- **The yaw reward ignores that bias.** The yaw-rate tracking kernel is 0.3–0.8 rad/s wide, and the drift is about 0.04 rad/s, which costs about 2 % of the reward. Training never had a reason to remove it.
- **The drift changes with payload, COM and speed** (7 m/s command unless noted):

| Case                       | Turn rate   |
| -------------------------- | ----------- |
| Unloaded                   | −0.2 °/s  |
| 5 kg                       | −1.8 °/s  |
| 10 kg                      | −2.45 °/s |
| 12 kg                      | −2.6 °/s  |
| COM 7 cm to one side       | −6.6 °/s  |
| COM 7 cm to the other side | +1.0 °/s   |
| 2 m/s command, unloaded    | +4.5 °/s   |

  No fixed trim can cancel all of these.

- **The gait is lopsided.** Stance FL/FR 91/60 ms, RL/RR 40/106 ms: one diagonal does most of the work, which twists the body every stride.
- **The policy does follow small turn commands at speed.** At 10 kg, +0.06 rad/s cancels the drift almost exactly. That is why a feedback loop works.

### 6.2 What did not fix it (do not repeat as the main fix)

- **Heading reward (`heading_hold`)** at −1, −2.5, −3 or −5: the policy cannot observe heading, so this gives noisy credit. It cost 0.08–0.14 m/s and fixed low-speed drift, not high-speed payload drift.
- **`straight_line_bias`** at 1.5, 2.5 or 4 (filtered yaw rate and sideways speed): same story.
- **Mirror loss (0.02) and hip-mirror penalty**, warm-started: no measurable drift gain (run 16).
- **Full mirror data augmentation on a warm-started policy:** collapsed with 84 % falls, because augmentation assumes an already symmetric policy.

### 6.3 What works: the heading hold (no retraining)

- **What it does:** wraps the trained network (`xterra_loco/mjlab/rl/heading_hold.py`, branch `test/heading_hold`). While no turn is commanded and a move is, it adds a PI correction to the yaw-rate command the network sees: kp 2.0, ki 0.5, ±0.3 rad/s.
- **Heading estimate:** from the network's own newest gyro and gravity frame, with the **exact Euler relation** psi_dot = (q sin φ + r cos φ)/cos θ. The simpler gyro·up estimate was off by 13° at 7 m/s; plain body-z gyro was off by 12°.
- **Driver control:** any commanded turn, or a stop, resets the reference, so the driver keeps full control. It also resets on a back-filled history (every episode start).
- **Results:** 10 kg at 7 m/s went from 56° to 2.7°; the worst side-COM case from 150° to 3.7°. The battery went from 130 to 137 of 138 gates. No falls under 250 N pushes; speed unchanged.
- **Deploy notes:**
  - `export_final.py --heading-hold` builds it.
  - The `heading_hold` block in `agent.yaml` makes `WindowRNNModel.as_jit()` include it when the organisers rebuild from weights.
  - It keeps state between calls. **Ask the organisers whether a stateful TorchScript policy is allowed.**

### 6.4 How to train against drift from scratch

1. **Put the heading hold in the training loop.** Use the same correction on the command the policy sees, as legged_gym turns a heading target into a yaw-rate command (Rudin et al., arXiv 2109.11978). The policy then learns to follow the small corrections it will get at deploy time. Use the privileged heading for training if needed, but the deployed loop must use only the IMU.
2. **A yaw-rate term that does not tolerate bias on straight commands.** Keep the wide kernel for turning. Add a narrow term (about 0.05 rad/s), or a linear one, on the yaw rate filtered over about 1 s, active only when the commanded yaw is 0. Pay it only near the commanded speed, so slowing down cannot earn it.
3. **Randomise lateral COM from the start** (±7 cm, margin ±10 cm). The sideways COM causes the largest drift (6.6°/s).
4. **Left-right symmetry from scratch:** data augmentation or an equivariant network (Su et al., arXiv 2403.17320; Mittal et al., arXiv 2403.04359). It is safe from scratch; it only collapsed when added to an already lopsided policy.
5. **Randomise the physics time step** in training or at least in the checks (0.005–0.01 s): drift depended strongly on it.
6. **Check drift every 100 iterations** (section 3.2), and stop or change course if a check shows more than 5° or 5 m.

---

## 7. Robustness: every item we identified, with values and verdicts

Values in **bold** are the defaults to start with. "Margin" is beyond the problem statement, set in `RobustMarginCfg` / `WIDE_MARGIN` in `twofold_curriculum_cfg.py`. The problem statement is a minimum, so training goes past it.

| Item                                | Problem statement                   | Train with                                                                                                                              | Verdict from tests                                                                                               |
| ----------------------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Payload mass                        | at least 10 kg                      | **0–12 kg, 40 % unloaded** (margin 12 kg)                                                                                        | Free (one-change test: −0.01 / +0.02 m/s). 6–12 kg with 30 % unloaded (run 20) cost speed                      |
| Payload COM                         | ±7 cm xy, +14 cm z                 | **±7 cm xy, +14 cm z**; later ±10 / +18 cm                                                                                      | Sideways COM drives drift; randomise it from the start                                                           |
| Push                                | 250 N × 0.1 s lateral              | **250–300 N × 0.1 s**, a real force at the top of the trunk                                                                     | No falls at 0, 2 and 7 m/s                                                                                       |
| Friction                            | unknown                             | **0.25–1.25** (0.15 floor cost top speed)                                                                                        | 0.3 gives 1.7 m/s, no fall                                                                                       |
| Obstacles                           | about 10 cm                         | **discrete 2–10 cm** (margin 12 cm)                                                                                              | A 10 cm kerb is taller than the wheel radius, so the leg must lift. Test kerbs every check                       |
| **Stairs**                    | not named, but in the evaluator     | **3–12 cm steps, about 10 % of robots, forward −1 to 1.5 m/s and sideways ±0.5 m/s on that column, excluded from speed gates** | Never trained → the leaderboard fall. Costs half the training throughput                                        |
| **Sideways into a step edge** |                                     | in the stairs column, at low speed                                                                                                      | Rolls over at 1 m/s sideways into 8–10 cm steps                                                                 |
| Uneven ground                       | yes                                 | random rough 0.5–10 cm                                                                                                                 | 0 falls                                                                                                          |
| Instant full-stick start            | yes (standing start)                | **20 % of episodes**                                                                                                              | Never remove it (run 19 lost launches without it)                                                                |
| Sudden command changes              | radio driver                        | **15 % of segments jump with no ramp or leash**                                                                                   | Free; part of `commands` (+0.05 m/s)                                                                           |
| Stick released at speed             | radio driver                        | **8 % of fast robots, plus `stopping_speed` −1**                                                                               | The only setting that stops cleanly at both loads                                                                |
| Stick jitter                        | radio                               | **±0.05 on the observed command**                                                                                                | Free                                                                                                             |
| Gyro noise                          | real IMU (BMI088 about 0.002 rad/s) | **±0.05 rad/s** (0.2 was far too high)                                                                                           | Free                                                                                                             |
| Standing pose under payload         | the dash starts from it             | `stand_still_scale` 15                                                                                                                | Free, but the pose did not improve (0.066 rad mean error at 10 kg); needs a stronger, payload-aware posture term |
| **Grass: soft ground**        | football field                      | MuJoCo contact time constant 0.02–0.08 s                                                                                               | Soft ground alone costs nothing                                                                                  |
| **Grass: rolling drag**       | football field                      | Crr **0.02–0.03 at most**, 70–80 % hard-ground episodes, added late                                                             | **Main speed cost:** −0.26 m/s in 400 iterations; up to 0.12 cost about 0.5 m/s                           |
| Physics time step                   | hidden evaluator unknown            | check 0.0005 / 0.005 / 0.01 s; randomise if possible                                                                                    | Drift 1 m → 12 m between steps                                                                                  |
| Self-collision                      | counted on the leaderboard          | penalty or termination; check the 3 m/s band                                                                                            | The right thigh touched the base at exactly a 3.0 m/s command (rolling-to-stride switch)                         |
| Battery voltage sag                 | real hardware                       | **motor strength scaling 0.85–1.0** (not trained yet)                                                                            | −0.33 m/s per 5 % sag; no falls down to 85 %                                                                    |
| Motor strength and PD variation     | sim-to-real                         | ±10 % torque, ±10 % Kp/Kd (not trained yet)                                                                                           | Not tested                                                                                                       |
| Action / sensor delay               | sim-to-real                         | 0–1 control steps (not trained yet)                                                                                                    | Not tested                                                                                                       |
| Turning above 0.5 rad/s             | driver may steer hard               | widen the turn range once speed holds                                                                                                   | Reaches 40–80 % of the command up to ±2 rad/s                                                                  |
| Motor heating                       | real hardware                       | not needed: the dash lasts about 20 s; a published overheating case took about 7 minutes (arXiv 2603.01631)                             |                                                                                                                  |

**How to add them:**

- One group at a time, each with a 400-iteration one-change test against a control, same seed and same start.
- Differences under about 0.05 m/s are noise.
- Stop a group if cruise falls in 2–3 reports in a row.

---

## 8. Reward design rules learned the hard way

1. **One difficulty ramp at a time** (run 1).
2. **Watch exploration noise first.** Rising std is the earliest warning, before reward falls. The entropy coefficient went 0.01 → 0.005 → 0.0025 → 0.0012 over the runs; start near 0.005 and lower it when std climbs.
3. **Penalties must not dominate.** When negatives exceed positives the policy becomes timid and falling can look attractive. Use an alive bonus (+0.5).
4. **Every skill needs a gradient.** A kernel that scores about 0 when far off teaches nothing: sideways stayed at 0 m/s until the kernels were widened and linear terms added.
5. **Do not pay for what going slower can earn.** Straight-line and heading terms must pay in full only near the commanded speed.
6. **Check every speed.** Heading terms that act only at speed left 9–13 m of drift at 2–3 m/s.
7. **Penalties say what to avoid, not how to go faster.** Landing and balance penalties (runs 18 and 21) changed the gait but not the speed; run 21's made landing worse.
8. **More thrust or contact rewards do not add speed** at steady state (run 16).
9. **Measure the gait and motors before tuning rewards** (`gait_probe.py`, `motor_probe.py`). Runs 15–17 tuned blind and gained nothing.
10. **Tolerance-based gates must be strict** (12–14 %). At 20 % the speed cap ran away (6.0 → 6.8 m/s) and squeezed out sideways practice.
11. **Charge for motor abuse:** `joint_stop_proximity` −5 and the over-speed terms −2 moved the stroke from the knee to the thigh and stopped the knee hitting its stop.
12. **Score speed against the real target only briefly.** The `target` test peaked at 6.03 m/s at 10,200, then fell back to 5.84 by 10,500.
13. **Train the same launch you test:** keep the instant full-stick lane in every stage.
14. **Judge by measured results, never by training reward.** The reward's meaning changes with every reward edit.

---

## 9. Getting above 6 m/s (if speed is the goal again)

- **The flying trot tops out near 6.0 m/s unloaded.** A physics-only gait search reached 5.76 m/s, and a short predictive controller only found rolling.
- **Speed-only stage:** run 19's balanced gait came from chasing speed alone (6.04 peak, +0.30 m/s at 10 kg), but action noise fell to 0.17 and launches broke.
  - Next time keep exploration up (fixed std floor or higher entropy).
  - Keep the instant-start lane.
  - Run it at 8–12 kg as well as unloaded.
- **Other gaits:** search on the CPU first (bounding, a longer thigh sweep with landing 3–5 cm closer to the hip), then train the winner with a fading action prior (APEX, arXiv 2505.10022).
- **Knee limits:** constraints as stochastic terminations (CaT, arXiv 2403.18765) instead of penalties; expect safer joints and only a small speed gain.
- **Command scheduling:** next command within ±1 m/s of the current speed (Tao et al., arXiv 2609.13289). Too much randomisation limits top speed.

---

## 10. Monitoring and stop/restart rules

- **Speed guard:** cruise at least 5.8 m/s unloaded at every check; save only through `best_robust`.
- **Flag every dip** against the starting checkpoint in every report. Recommend a restart only when a dip holds across 2–3 reports; a single noisy check is a flag, not a verdict.
- **Fair comparison:** same start, same seed, same number of robots, the same fixed check worlds; compare measured outcomes.
- **Best folders:**
  - `best/`: by curriculum cap.
  - `best_measured/`: by top speed.
  - `best_balanced/`: by speed, accuracy, sideways and turning.
  - `best_robust/`: speed plus passing the real-run checks.
  - Pick the submission by measured results across all of them.
- **TensorBoard:** keep only the useful charts (`scripts/tb_dashboard.py`), and point it at a folder holding only the runs you care about.

---

## 11. Submission and deploy lessons

1. Export from the checkpoint's pinned `deploy_model_N.yaml`, with `--lin-vel-x-max` set to the highest command the full battery passed.
2. `python scripts/export_final.py --check submission/final.pt`, then `scripts/eval_hs_dhav1w.sh submission/final.pt` in a clean checkout, then the leaderboard-style battery (section 3.1) **including stairs and sideways commands**.
3. **Zero command must hold the calibrated stance** (`default_joint_pos`, base 0.44 m) with 10 kg on top: the dash starts from it.
4. **The organisers may rebuild the policy from `final_weights.pt` and the model code**, not only from `final.pt`. Anything deploy-time, like the heading hold, must live in the model code (`as_jit()`) and in `agent.yaml` as well as in `final.pt`.
5. **Ask the organisers** whether a stateful TorchScript policy (the heading hold) is allowed, before relying on it.
6. Model card: state the architecture, the heading hold, measured drift, stairs and the 3 m/s self-collision band honestly.
7. Real hardware: wheel targets saturate at 45 rad/s for the whole dash. A radio stick with jitter above the heading hold's 0.05 rad/s dead band would switch the hold off; set the dead band from the real radio.

---

## 12. Things we never got to (do these in the new bot)

- [ ] Drift check every 100 iterations with payload, side COM, three speeds and two time steps (section 3.2).
- [ ] Heading hold in the training loop; a tight straight-line yaw term; symmetry from scratch.
- [ ] Stairs and sideways-into-step training; leaderboard-style battery every 400 iterations.
- [ ] Self-collision check across 2.5–3.5 m/s commands, and a penalty for it.
- [ ] Motor strength scaling (battery sag), PD gain variation, action delay.
- [ ] Physics time-step randomisation or at least checks at 0.005 and 0.01 s.
- [ ] Payload-aware standing pose (current term did not improve it).
- [ ] Top-speed training under 8–12 kg.
- [ ] Turning range above 0.5 rad/s once speed holds.
- [ ] Wider margin (`WIDE_MARGIN`: COM ±10 / +18 cm, 12 cm obstacles) after speed is secure.
- [ ] A single reproducible training command; 10,100 came from a chain of resumed runs with rewards changed between them.
- [ ] Ablations planned from day one for the report.

---

## 13. Suggested from-scratch plan

| Stage                          | Iterations (rough)  | On                                                                                                                                                                                                                                                                              | Gate to move on                                                                 |
| ------------------------------ | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| A. Robust rolling              | 0–1,000            | Payload 0–12 kg, COM, push, friction 0.25–1.25, rough and obstacles (row ≤ 5), gyro noise 0.05, stick jitter, instant starts 20 %, stops 8 %, sudden commands 15 %, stand-still 15, side COM, symmetry augmentation, heading hold in the loop, stairs 5–10 % (low commands) | `rho ≥ 0.8`; falls under 5 %; drift check under 5° at 2 m/s                 |
| B. Speed past rolling          | 1,000–5,000        | Speed unlock, skate lane, `speed_beyond_rolling`, `coordinated_stroke`, gate 12–14 %                                                                                                                                                                                       | Cruise at least 4.8 m/s; no kerb falls                                          |
| C. Sideways, turning, accuracy | 5,000–8,000        | Wide plus linear kernels, turn lane 10 %, leg-penalty relaxation by lateral command, `low_speed_linear` 4                                                                                                                                                                     | Sideways at least 0.45 of 0.5; turning at least 0.3 of 0.5; 1–5 m/s within 7 % |
| D. High-speed stroke           | 8,000–11,000       | Smoothness eased above 4 m/s, joint-stop and over-speed penalties, top speed at 8–12 kg                                                                                                                                                                                        | Cruise at least 5.9 unloaded, 5.5 at 10 kg; drift under 5° in every case       |
| E. Real-run extras             | one group at a time | Grass (weak, late), motor strength scaling, PD variation, delay, time-step randomisation                                                                                                                                                                                        | Each passes a 400-iteration one-change test with no speed loss over 0.05 m/s    |
| F. Optional speed-only stage   | short               | Speed-only rewards, exploration floor, instant starts kept                                                                                                                                                                                                                      | Cruise above 6.0 unloaded; then return to D's checks                            |

At every stage:

- the checks in section 3.1 run every 100 iterations;
- every dip is flagged;
- one change goes in at a time where possible.

---

## Sources

- Rudin et al., Learning to Walk in Minutes Using Massively Parallel Deep RL, arXiv 2109.11978 (legged_gym; heading target turned into a yaw-rate command).
- Su et al., Leveraging Symmetry in RL-based Legged Locomotion Control, arXiv 2403.17320.
- Mittal et al. 2024, symmetry in learned robot policies (augmentation versus mirror loss), arXiv 2403.04359.
- Tao et al., quadruped sprinting with adaptive command scheduling, arXiv 2609.13289.
- Chane-Sane et al., CaT: constraints as terminations, arXiv 2403.18765.
- APEX action priors, arXiv 2505.10022; DecAP, arXiv 2310.05714.
- Lee et al., wheeled-legged navigation and locomotion, arXiv 2405.01792.
- Singh et al., soft-contact modelling, arXiv 2504.13619; rolling resistance on grass (Pytka et al., Sensors 2019).
- SKATER, arXiv 2601.04948; AMP roller skating, arXiv 2607.10815.
- Motor thermal case, arXiv 2603.01631; TransCurriculum, arXiv 2603.14156.
- RGB: RL-guided whole-body MPPI (drift-correcting layer over a frozen policy), arXiv 2606.25123.
