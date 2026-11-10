# One-change tests from iteration 10,100

Each test resumed from iteration 10,100 for 400 iterations with one group of changes on its own. Measured in the simulator checks; the final checkpoint is iteration 10,500.

## Results at iteration 10,500

| Test | Cruise (m/s) | vs control | Cruise 10 kg | vs control | Short check | Speed at 1 / 3 m/s | Falls | Mean drift 100 m (m) | Low-speed drift (m) | Stop 0 kg / 10 kg (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| Starting point, 10,100 | 5.92 | | 5.36 | | 5.68 | 0.90 / 2.84 | 1 | 42.6 | 5.6 | n/a / 2.2 |
| Control: nothing changed from 10,100 | 5.85 | +0.00 | 5.30 | +0.00 | 5.65 | 0.84 / 2.72 | 2 of 15 | 45.0 | 6.0 | n/a / n/a |
| Heading and straight-line rewards (run 22 version) | 5.77 | -0.08 | 5.16 | -0.14 | 5.49 | 0.89 / 2.74 | 1 of 15 | 45.3 | 2.1 | n/a / 2.3 |
| Sudden commands, stick releases, stopping reward | 5.90 | +0.05 | 5.35 | +0.05 | 5.68 | 0.98 / 2.75 | 0 of 15 | 42.3 | 2.8 | 3.0 / 2.0 |
| Grass drag and soft ground | 5.59 | -0.26 | 5.08 | -0.22 | 5.33 | 1.00 / 2.94 | 1 of 15 | 36.1 | 4.4 | n/a / 2.9 |
| Payload mix: 0-12 kg, 40 % unloaded | 5.84 | -0.01 | 5.32 | +0.02 | 5.62 | 0.95 / 2.70 | 2 of 15 | 45.9 | 4.5 | n/a / n/a |
| Gyro noise 0.05 and stick jitter | 5.86 | +0.01 | 5.24 | -0.06 | 5.63 | 1.02 / 2.77 | 1 of 15 | 46.7 | 5.7 | n/a / 1.7 |
| Stronger standing pose | 5.88 | +0.03 | 5.31 | +0.01 | 5.60 | 0.87 / 2.65 | 1 of 15 | 45.6 | 1.2 | n/a / 2.4 |
| Speed reward scored against the real target | 5.84 | -0.01 | 5.25 | -0.05 | 5.58 | 0.95 / 2.75 | 2 of 15 | 52.1 | 5.8 | n/a / n/a |

## Cruise speed by checkpoint (no payload, m/s)

| Test | 10,100 | 10,200 | 10,300 | 10,400 | 10,500 |
|---|---|---|---|---|---|
| Control: nothing changed from 10,100 | 5.92 | 5.92 | 5.93 | 5.88 | 5.85 |
| Heading and straight-line rewards (run 22 version) | 5.92 | 5.85 | 5.76 | 5.71 | 5.77 |
| Sudden commands, stick releases, stopping reward | 5.92 | 5.97 | 5.96 | 5.99 | 5.90 |
| Grass drag and soft ground | 5.92 | 5.99 | 5.85 | 5.64 | 5.59 |
| Payload mix: 0-12 kg, 40 % unloaded | 5.92 | 5.88 | 5.90 | 5.82 | 5.84 |
| Gyro noise 0.05 and stick jitter | 5.92 | 5.93 | 5.91 | 5.97 | 5.86 |
| Stronger standing pose | 5.92 | 5.95 | 5.88 | 5.85 | 5.88 |
| Speed reward scored against the real target | 5.92 | 6.03 | 6.02 | 5.91 | 5.84 |

## Randomised and kerb tests at iteration 10,400

| Test | Randomised falls (of 12) | 10 cm kerb falls (of 3) |
|---|---|---|
| Control: nothing changed from 10,100 | 0 | 0 |
| Heading and straight-line rewards (run 22 version) | 0 | 1 |
| Sudden commands, stick releases, stopping reward | 0 | 0 |
| Grass drag and soft ground | 0 | 2 |
| Payload mix: 0-12 kg, 40 % unloaded | 0 | 0 |
| Gyro noise 0.05 and stick jitter | 0 | 2 |
| Stronger standing pose | 0 | 1 |
| Speed reward scored against the real target | 0 | 2 |

## Findings

**How to read the numbers.** One seed, 400 iterations per test. The control moves by about ±0.05 m/s between checkpoints with nothing changed, so a difference under about 0.05 m/s is noise.

### What costs speed

1. **Grass drag and soft ground: the main cause.** Cruise falls steadily, 5.99 → 5.85 → 5.64 → 5.59 m/s, ending −0.26 m/s unloaded and −0.22 at 10 kg against control. The front wheels land further ahead (+23 cm against +19 cm), and kerb falls rose to 2 of 3. Runs 20–22 had grass on from the start and lost 0.3–0.4 m/s, which matches this test.
2. **Heading and straight-line rewards: a small cost.** −0.08 m/s unloaded and −0.14 at 10 kg. In return, drift at 1–3 m/s fell from 6.0 m to 2.1 m over 12 s. Drift at 7 m/s with payload did not improve.

### What is free, or helps

3. **Sudden commands, stick releases, stopping reward: helps.** +0.05 m/s; it is the only test that stops cleanly from 7 m/s at both loads (3.0 m and 2.0 m), with 0 falls in the suite. Keep it.
4. **Payload mix (0–12 kg, 40 % unloaded): free.** −0.01 / +0.02 m/s.
5. **Gyro noise and stick jitter: free.** +0.01 / −0.06 m/s. Kerb falls 2 of 3 at 10,400 (one check).
6. **Stronger standing pose: free, but no gain.** +0.03 / +0.01 m/s. Standing joint error under 10 kg did not improve (0.066 rad mean against control's 0.044). Three low-speed drift checks errored at 10,500 while the CPU was busy with other analyses.
7. **Speed reward against the real target: early gain that did not last.** Cruise peaked at **6.03 m/s at 10,200**, the highest of any test, then fell back to 5.84 by 10,500 (−0.01 against control, −0.05 at 10 kg). Kerb falls 2 of 3.

### Not fixed by any change

- **High-speed drift with payload.** Mean sideways drift at 100 m stayed at 36–52 m in every test. With 10 kg the robot turns about 3 °/s (see the leaderboard section below). This is the biggest open problem for the real dash.
- **Stopping without the stop lane.** Every test except `commands` falls in at least one stop-from-speed check.

### Recommendation for the next run

- Start from 10,100 with **commands, payload mix, noise and stand on**: they cost nothing.
- **Leave grass off** for the first part of the run. Add it later, weaker (rolling drag at most 0.02–0.03 and most episodes on hard ground), and stop it if cruise falls.
- **Keep the heading terms for low speed only.** Fix the high-speed payload drift separately: the yaw torque from an off-centre payload needs its own training signal, for example payload COM offsets with a heading-error penalty that stays on at full speed.
- Try `target` again with a lower weight, or only until about 10,200, where it helped.
- **Add stairs and sideways steps** to the training terrain (see the leaderboard section).

### Interruptions during the tests

- **PC shutdown at about 05:15:** `heading` was cut off at 10,200 and restarted from 10,100 at 10:33. The partial run is kept as `..._skate_abl_heading_interrupted`.
- **Branch switch at 15:32:** the main folder was moved to `main`, so `target`'s first try trained on `main`'s code. It was stopped and kept as `..._skate_abl_target_on_main_invalid`. `target` was rerun at 18:14 in a separate worktree, `/home/robotics/xterra_sub1_robust`.
- **Hardcoded path:** the check scripts had the main folder's path hardcoded, so the gait, suite and kerb checks for `target` were rerun by hand. Commit `5d6804a` fixes the path.

## Leaderboard check of the policy on main (run 14, 10,100)

On 10 November the organisers' leaderboard listed team 8914 as fell = yes, self-collision = no, max vx 2.59 m/s. It does not say which scenarios it uses. The same `final.pt` on the official evaluator and our problem-statement battery (physics steps 0.0005, 0.005, 0.01 s):

- **Passes:**
  - flat forward −2 to 7 m/s, top 5.78 m/s, 0 falls in 49 runs;
  - 100 m dash in 18.1 s;
  - 10 kg at all 8 COM corners;
  - 250 N pushes;
  - friction 0.6 and 1.0.
- **Falls only on stairs:** 2.0 m/s forward into 8 cm steps (flips backwards after the calves hit the first riser), and 1.0 m/s sideways into 8 or 10 cm steps (rolls over within 0.15 s). At 1.0–1.5 m/s forward it stops at the first step and never climbs. Training has never included stairs.
- **Self-collision** at exactly a 3.0 m/s command on flat ground: the right thigh touches the base.
- **Heading drift.** Measured from the base orientation in the dash:

| Case | Heading at 18 s | Sideways at 100 m | Speed along track |
|---|---|---|---|
| Unloaded, step 0.0005 s | −3.4° | −1.3 m | 5.9 m/s |
| Unloaded, step 0.01 s | −12.6° | −12.4 m | 5.9 m/s |
| 10 kg, step 0.0005 s | −46° | −53 m (100 m not reached in 22 s) | 5.2 → 3.8 m/s |
| 10 kg, step 0.005 s | −54° | −62 m (100 m not reached in 22 s) | 5.1 → 3.3 m/s |

**Why the leaderboard speed is low.** The official evaluator measures vx along the robot's own body axis, so heading drift alone does not lower it. If the leaderboard instead measures progress along the track with a payload, the 3 °/s turn alone would bring 5.2 m/s down to about 2.6 m/s near 60° off course. That is the most plausible explanation for 2.59, but it is not confirmed.
