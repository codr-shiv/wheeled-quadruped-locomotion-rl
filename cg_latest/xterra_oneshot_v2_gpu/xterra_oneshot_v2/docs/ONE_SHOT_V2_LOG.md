# One-shot v2: run log

This file records what we are doing, as we do it. The design is in [ONE_SHOT_V2_PLAN.md](ONE_SHOT_V2_PLAN.md);
this log adds what changed, when, and what the run shows. Stats are added every 500 iterations
(`python scripts/run_stats.py <train log> <iteration>`).

## Run

| | |
|---|---|
| Run folder | `logs/him_rsl_rl/mjlab/oneshot/highspeed/2026-11-24_19-01-00_oneshot_v2` (run 2) |
| Training log | `logs/him_rsl_rl/mjlab/oneshot/highspeed/train_20261124_190056.log` |
| Run 1 (stopped) | `logs/him_rsl_rl/mjlab/oneshot/discarded/` (stepping-reward hack, see below) |
| Started | run 2: 2026-11-24 19:01 (run 1: 15:29), from scratch, 4,096 robots, 20,000 iterations (~11 s/iteration, ~2.5 days) |
| Control | physics 5 ms, decimation 4, policy 50 Hz; 50-frame history (3000 inputs), 16 actions |
| Beside it | MuJoCo goal checks every 200 iterations (`goal_watch.log`, best model to `best_goal/`); TensorBoard on port 6006 (CUSTOM SCALARS) |

## What changed before the launch (2026-11-24)

1. **Professor's four changes** (plan 2.1-2.4): diagonal stepping when the legs are needed, CG not bobbing,
   hips only when needed, CG zones.
2. **CG zones around the trunk centre** (user, 2026-11-24): +1.0 /s inside 5 cm (constant); 5-8 cm linear to
   -3.0 /s; beyond 8 cm quadratic (-6 at 10 cm, -15 at 12 cm); CG outside the wheels x10 on top, cap -180 /s.
   The critic sees the distance d. Stages S2 and S3 need >= 95 % of moving robots inside 8 cm.
3. **Hip rule** (user, 2026-11-24): 0-5 deg low (to -0.25 /s per hip), 5-24 deg heavy (to -3.0 /s); both off
   while the hips are needed (sideways command >= 0.3 m/s, a push and 1 s after it, CG at 8 cm). Beyond
   24 deg (theta/2) always penalised: -5 (1 + (excess / 2 deg)^2) /s per hip. Hip action clip +-24 deg.
4. **Reward set**: 37 terms (58 in v1).
5. **Checks passed**: zone and hip numbers match the tables; smoke run (64 robots x 3 iterations); export
   and a MuJoCo run of the smoke policy.
6. TensorBoard cleared (the old `logs/` had been moved to the Trash) and restarted on an empty folder.

## Progress (every 500 iterations)

## Run 1 (15:29-18:58, stopped at about iteration 1,150)

### Iteration 153 (launch check)
* Stage S1, caps vx 1.00 m/s, vy 0.20, yaw 0.30 rad/s, rho 0.00
* Mean reward 93.2, episode length 688/700, falls 1.5 %
* CG zones (moving): zone 1 99.9 %, zones 3-4 0 %; d worst 5 % 3.9 cm
* Hips: mean |hip| 0.044 rad, 99th percentile 0.172 rad (limit 0.419)
* Note: the first MuJoCo goal check (untrained, iteration 0) set the cap ceiling to 0.50 m/s. The ceiling
  only blocks the forward cap from growing (cap_x stays 1.0); the next goal checks raise it as the policy
  learns to roll. Watch `stage_cap_ceiling`.

### Iteration 500
* Stage S1, caps vx 1.00 m/s, vy 0.20, yaw 0.30 rad/s, rho 0.00; cap ceiling still 0.50
* Mean reward 132.9 (93 at 153), episode length 692/700, falls 2.2 %, action std 0.56
* Speed: forward error at the cap 1.42 m/s (it barely drives forward yet); low-speed error 0.30
* CG zones (moving): zone 1 99.6 %, zones 3-4 0 %; d worst 5 % 4.4 cm; inside 8 cm 100 %
* Hips: mean |hip| 0.037 rad, 99th percentile 0.138 rad; hip_limit almost never hit
* Kerb tiles without a fall 90.7 %; deploy gate (training) passing
* CG curves: recalibrated at 250 and 500; only the low-speed lower limit moved (0.29 -> 0.30 m)
* MuJoCo goal check @ 400: no forward motion (top speed ~0), 4/8 scenario falls, spot turn ratio 1.0,
  sideways 0.06, pushes survived; xTerra gate not passed
* Watch: forward driving has not started, so the cap ceiling stays at 0.50 m/s

### Iteration 1000
* Stage S1, caps vx 1.00 m/s, vy 0.20, yaw 0.30 rad/s, **rho still 0.00**; cap ceiling 0.50
* Mean reward 145.8, episode length 688/700, falls 1.5 %, action std 0.50
* Speed: forward error at the cap 0.93 m/s with a 1.0 m/s cap (it still does not drive forward)
* CG zones (moving): zone 1 100 %, zones 3-4 0 %; d worst 5 % 4.1 cm
* Hips: mean |hip| 0.036 rad, 99th percentile 0.148 rad; kerb tiles without a fall 94.8 %
* MuJoCo goal check @ 800: 0 / 8 falls, pushes survived, spot-turn ratio 1.0, xTerra gate passed;
  but top speed 0.04 m/s (at 600 it even drove **backwards** at 2.6 m/s)
* **Diagnosis: reward hack in the stepping reward.** `leg_need` counts a "stall" (a forward command but
  no progress, meant for a kerb in front) as needing the legs. So a robot that stands still when told
  to go forward unlocks `diagonal_gait`, which pays 7.5 per episode, the largest positive term (forward
  tracking pays 0.22). The policy learned to step in place instead of driving. Because forward tracking
  never passes, rho cannot grow and S1 cannot end (it needs rho >= 0.5); S1 ends by its 1,500-iteration
  limit at best.

## Fix and restart (2026-11-24 19:00, user approved)

* **Change** (`rewards.py`, `leg_need`): a "stall" (forward command, no progress) now unlocks the legs
  only when (a) the terrain sensor sees a ground step of at least 6 cm under some wheel's +-10 cm patch
  (a kerb edge), and (b) for at most 2 s; the 2 s refill once the robot makes progress again.
* **Check** (256 robots standing still with a 1 m/s forward command, 4-6 s in): leg need 0.00 on flat,
  slopes, obstacles, kerbs and drops (it was 1.0 everywhere before); 0.04 on random rough tiles.
* Run 1 stopped and moved to `logs/.../oneshot/discarded/` (TensorBoard shows only run 2); run 2 launched
  from scratch with the same settings.

## Run 2 (from 19:01)

### Knees too close to the ground (2026-11-24 19:44, user report; resumed, not restarted)
* **Seen**: in forward motion the knees come close to the ground. Checkpoint 100 in MuJoCo: the body
  sinks 2 cm at 1 m/s and 5.4 cm at a 3 m/s command; in training the lowest 1 % of front knees were at
  16.9 cm against a 21 cm floor. The penalty was weak (4 cm under the floor cost ~ -2 /s; -0.05 per
  episode on average).
* **Change** (`reward_weights.py`, `knee_height`): weight -2 -> -8; width 4 -> 2 cm (2 cm under the floor
  now costs -8 /s, 4 cm -32 /s); the easing at stroking speeds and in turns 4 -> 2 cm (front floor never
  below 19 cm, rear 23 cm).
* Run 2 resumed from `model_200.pt` (new training log `train_20261124_194447.log`, new TensorBoard run
  folder continuing the same curves).

### Iteration 500 (run 2)
* Stage S1, caps vx 1.00 m/s, vy 0.20, yaw 0.30 rad/s; **rho 0.50** (S1's maximum; it was 0 at 200);
  MuJoCo cap ceiling 0.50 -> 1.75 m/s
* Mean reward 61.7, episode length 676/700, action std 0.53
* **Forward speed works in training**: error at the 1 m/s cap 0.10 m/s (0.92 at 78, 0.45 at 177)
* **Falls rose** from ~4 % (iteration 200-300) to 6-8 % (tipping episodes in the chart 0.04 -> 0.15), as rho
  went 0 -> 0.5 in 300 iterations (pushes, payload, low friction switch on). S1 needs falls <= 5 % to exit,
  so it holds S1 until the robot copes.
* CG zones: zone 1 91.7 % (99.6 % before rho), zones 3-4 0 %; d worst 5 % 5.3 cm
* Hips: mean 0.046 rad, 99th percentile 0.177 rad; knee_height -0.54 /episode (the stronger penalty is active)
* Kerb tiles without a fall 87 % (98 % at 177)
* MuJoCo goal check @ 400: 6 / 8 falls, no forward speed (one run peaked at 3.4 m/s while falling); spot turn
  ratio 1.0; pushes survived. Worse than training: the next checks (600, 800) decide if this is a trend.

### Iteration 1000 (run 2; resumed at 700 for TF32 and at 800 for step timers)
* Stage S1, caps vx 1.00 m/s, vy 0.20, yaw 0.30 rad/s, rho 0.50; iteration time ~10.4 s
* Mean reward 80.7, episode length 683/700, falls 5.4 % (S1 exit needs <= 5 %)
* Forward error at the 1 m/s cap 0.10 m/s; CG zone 1 88.5 %, zones 3-4 0 %, d worst 5 % 5.7 cm
* Hips 99th percentile 0.171 rad; knee_height -0.64 /episode; kerb tiles without a fall 87 %
* **MuJoCo, model_1000, commands inside the trained range** (videos `_videos/1000`): stands still; 1 m/s ->
  0.82 m/s; 3 m/s -> 2.32 m/s; spot turn 0.5 -> 0.52 rad/s; 150 N push with 10 kg survived; sideways
  0.4 -> 0.08 m/s. No falls.
* **MuJoCo goal checks @ 600 / 800: 6-7 of 8 falls, top speed 0.** These scenarios give the full stick
  (7 m/s) instantly from rest, far above the 1 m/s the policy has been trained on; it tips over (roll
  180 deg). So the goal-check top speed reads 0 and the **cap ceiling fell back to 0.50 m/s**: once S1
  ends, it would stop the forward cap from growing past 1.0 m/s.

### Goal-check top speed changed (2026-11-24, user approved)
* `scripts/cg_goal_probe.py`: the four top-speed scenarios use a second export whose command rises at
  0.5 m/s^2 (0 -> 7 m/s over 14 s, 16 s run) and report the best 1 s mean speed before any fall.
  Falls are still counted. The submission export (3 m/s^2) is unchanged.
* model_1000 with the new check: top speed flat 3.31 m/s (10 kg 3.03, 6 cm bumps 3.23, kerbs 1.44).
  It still falls once the command passes what it can do (13-16 s), and at the first kerb (4.4 s).
* Goal watcher restarted with the new code; the cap ceiling will follow (about 3.75 m/s).

### Jitter (user report on the spot-turn video, model_1000, MuJoCo)
| Scenario | Leg target change per 20 ms step (RMS) | Wheel target change | Body roll / pitch rate (RMS) |
|---|---|---|---|
| standing | 0.06 deg | 0.09 rad/s | 0.00 / 0.00 rad/s |
| 1 m/s | 0.08 deg | 0.02 rad/s | 0.00 / 0.00 rad/s |
| spot turn 0.5 rad/s | **6.7 deg** | **2.0 rad/s** | **0.33 / 0.45 rad/s** |

### Anti-jitter fix and resume (2026-11-24 22:45, user approved)
* **Changes** (`reward_weights.py`, `rewards.py`):
  * leg action rate -0.06 -> -0.3;
  * new `wheel_action_rate` -0.01 (per-step change clamped at 3 rad/s);
  * `base_acceleration` back at -0.02 (horizontal body acceleration + 0.02 x roll/pitch angular acceleration);
  * `diagonal_gait` pays a lift-off only >= 0.1 s after the previous one (quick stomping earns nothing).
* Resumed from `model_1100.pt` (run folder `2026-11-24_22-45-07_oneshot_v2`, log `train_20261124_224504.log`).
  First iterations: action_rate -0.56, base_acceleration -0.14, wheel_action_rate -0.01 per episode.
* TensorBoard: the earlier parts merged into the new folder; TensorBoard restarted (it kept showing deleted
  folders); goal checks now watch only the current run folder, so old checkpoints no longer add a second line.

### Iteration 1500 (run 2)
* **S1 -> S2 at iteration 1,502** (S1 time limit; the CG predictor blend was forced on at 1,500 because
  its accuracy gates were still short: contact accuracy 0.90-0.94 vs 0.95, contact force 21-23 % vs 15 %,
  friction 0.18-0.19 vs 0.15). Blend ramps in over 300 iterations.
* Caps vx 1.00 m/s (now free to grow), vy 0.20, yaw 0.30; rho 0.50; **MuJoCo cap ceiling 3.75 m/s**
* Mean reward 66.2, episode length 673/700, falls 3.5 %, action std 0.37
* Forward error at the cap 0.14 m/s; CG zone 1 88 %, zones 3-4 0 %; hips 99th percentile 0.165 rad
* Front knees, lowest 1 %: **19.0 cm** (16.9 before the knee fix); kerb tiles without a fall 88 %
* MuJoCo goal check @ 1400 (slow ramp): top speed flat 3.12 m/s (10 kg 3.00, bumps 3.27, kerbs 1.38);
  4 / 8 falls; spot turn ratio 1.0; sideways 0.43; CoT 0.46
* Jitter (model_1500, MuJoCo), per 20 ms step, RMS:
  | | leg target | wheel target | roll / pitch rate |
  |---|---|---|---|
  | standing | 0.01 deg | 0.01 rad/s | 0 / 0 |
  | 1 m/s | 0.06 deg | 0.03 rad/s | 0 / 0 |
  | spot turn | 4.6 deg (6.7 at 1000) | 1.95 rad/s (2.0) | 0.25 / 0.40 (0.33 / 0.45) |
* Videos `_videos/1500`: spot turn 0.51 rad/s, 3 m/s -> 2.1 m/s, sideways 0.4 -> 0.17 m/s, no falls

### Sideways stamping, frozen sideways / turn caps (2026-11-25 00:16, user approved; resumed)
* **Seen** (model_1500, sideways 0.4 m/s in MuJoCo): fast stamping in place, each leg ~4 steps/s, wheels
  on the ground only 36-53 % of the time, 5 % with all four wheels up, hips only ~+-9 deg; 0.18 m/s reached.
* **Causes**:
  1. `diagonal_gait` paid every alternating lift-off, moving or not;
  2. hip relief was |vy| / 0.3, so at the 0.2 m/s training cap a third of the hip penalty stayed on;
  3. **bug**: the sideways and turn caps never grew. A sample counted only above max(0.75 x cap, 0.2) for
     sideways and max(0.75 x cap, 0.3) for turns, equal to the start caps (0.2, 0.3), so no sample ever
     counted (`y_err`, `yaw_err` = nan; the S2 exit's turn check read 1.0 and could never pass).
* **Changes**:
  * `twofold_commands.py`: the sideways / turn thresholds capped at 0.9 x the cap (as forward already was);
  * `rewards.py` `hip_need`: any sideways command >= 0.05 m/s relaxes the 0-24 deg hip penalty fully
    (the 24 deg limit stays always on);
  * `rewards.py` `diagonal_gait`: pays x progress along the command (speed along the commanded direction /
    commanded speed, or yaw rate / commanded yaw rate, clamped 0-1) and only >= 0.2 s after the previous
    lift-off (at most ~2.5 steps/s).
* **Check** (stub test, steps every 0.24 s for 5 s): stamping in place with a 0.4 m/s sideways command earns
  0 (it earned full pay before); moving 0.4 m/s earns 19; turning at half the commanded rate earns half.
* Resumed from `model_1600.pt` (folder `2026-11-25_00-16-40_oneshot_v2`, log `train_20261125_001637.log`).
  By iteration 1,633 both are measured: sideways error 0.16 m/s, turn error 0.18 rad/s (63 % of the command;
  S2 needs < 40 %).
* Goal check: heading drift is now measured only up to 0.5 s before a fall (`_drift_before_fall` in `scripts/cg_goal_probe.py`); the +-180 deg points at 600-1400 were the robot tumbling after a fall. Re-measured: 1,400 -> 0.0 deg, 1,600 -> -1.0 deg.

### Sideways: legs only vibrated (2026-11-25 01:01, user approved; resumed)
* **Seen** (model_1700, sideways 0.4 m/s in MuJoCo, 0.06 m/s reached): no stepping. Thigh +-1 deg (front) and
  +-4 deg (rear), calf +-2-5 deg, hips +-1 deg, reversing 8-16 times a second; the vibration bounced the wheels
  (on the ground 48-67 % of the time), which looked like stamping.
* **Cause**: standing still earned 64 % of `track_lin_vel_y` at the 0.2 m/s cap (tolerance 0.3 m/s), so a
  sidestep gained ~+0.5 /s against its action-rate, acceleration and fall costs; nothing rewarded the
  sidestep motion itself.
* **Changes**:
  * `track_lin_vel_y`: tolerance 0.3 -> 0.08-0.15 m/s, weight 1.5 -> 3.0 (standing still at 0.3 m/s now earns
    ~2 % instead of 37 %);
  * new `sideways_swing` (+1.0): for sideways commands, per lifted wheel, its sideways speed relative to the
    trunk toward the commanded side / the command, clamped 0-1 (wheels on the ground and other commands: 0);
  * sideways cap starts at 0.3 m/s (was 0.2); a resumed run is raised to it.
* Stub check: a sidestep with two wheels lifted and swinging the right way earns 2.0; the wrong way, or all
  wheels down: 0.
* Resumed from `model_1800.pt` (folder `2026-11-25_01-01-06_oneshot_v2`, log `train_20261125_010103.log`):
  cap_y 0.3, sideways_swing +0.06 per episode in the first iterations.

### Turn gate and hip free band (2026-11-25, user; resume at checkpoint 1900)
* `curriculums.py`: the S2 exit's turn check 0.40 -> **0.70** (turn error / turn command; it read 0.66-0.75), so
  S3 starts sooner; turns keep training in S3. S2 still needs the forward cap at 3.2 m/s, rho >= 0.8 and the
  deployability gate.
* `reward_weights.py` `hip_posture` (hips not needed): **no penalty 0-10 deg** (was low 0-5, heavy 5-24), then
  linear 0 -> -3.0 /s at 24 deg (12 deg -0.43, 17 deg -1.50). Beyond 24 deg unchanged, always on (27 deg -16.2).
* Both take effect when training resumes from `model_1900.pt` (scripted: waits for the save, so no iterations
  are lost).

### Sideways with the hips (2026-11-25, user; resume at checkpoint 2000)
* New `hip_sidestep` (+1.0) replaces `sideways_swing`. In the MJCF +0.1 rad of hip moves every wheel +4.6-4.8 cm
  sideways (left). For a sideways command |vy| >= 0.05 m/s, per leg: lifted leg, the hip swinging the wheel toward
  the commanded side; planted leg, the hip moving the wheel the other way (pushing the body); each clamped 0-1 at
  0.46 m/rad x hip speed / the command; summed, x the body's sideways progress (v_y / vy, 0-1).
* Stub check: a diagonal sidestep (two lifted hips swinging, two planted pushing) at 0.3 m/s earns 4.0 (mirrored
  the same); the same leg motion without the body moving: 0; hips the wrong way: 0; forward command: 0.

### Iteration 2000 (run 2)
* Stage S2, caps vx **3.00 m/s**, vy 0.30, yaw 0.30; rho 0.85; MuJoCo cap ceiling 3.25 m/s
* Mean reward 30.1, episode length 637/700, **falls 20 %** (3.5 % at 1,500: in S2 the speed cap went 1 -> 3 m/s,
  rho 0.5 -> 0.85 and the predictor blend 0 -> 1, all at once)
* Forward error at the cap 0.44 m/s; turn error / command 0.705 (S2 exit <= 0.70); sideways error 0.23 m/s
* CG zone 1 75 %, zone 3 0.6 %, zone 4 0.1 %; inside 8 cm 99.3 %; hips 99th percentile 0.248 rad
* Front knees, lowest 1 %: 19.0 cm; kerb tiles without a fall 55 %
* MuJoCo goal check @ 1800: top speed flat 2.84 m/s (10 kg 2.78, bumps 2.72, kerbs 1.25), 2 / 8 falls, spot
  turn 1.0, sideways 0.09, CoT 0.42
* Videos `_videos/2000` (before `hip_sidestep`): full stick 2.81 m/s; 3 m/s -> 2.18; 250 N side push at 3 m/s
  with 10 kg survived; spot turn 0.49 rad/s; sideways 0.4 -> 0.10 m/s; 2 m/s over 10 cm kerbs fell at 2.5 s
* Resumed from `model_2000.pt` with `hip_sidestep` (folder `2026-11-25_01-39-26_oneshot_v2`, log
  `train_20261125_013923.log`); hip_sidestep +0.14 per episode by iteration 2,021

### Best-model saving (2026-11-25)
* Found: no best model had been saved this run. `best_goal/` needs the xTerra deployability gate (no falls,
  no self-contact, both pushes, posture, turns), and since the slow-ramp change the top-speed sweeps always end
  in a fall, so "falls" was never 0. The kerb scenarios also fail (S3 has not trained stepping), and every
  self-contact came from legs hitting while tumbling at a kerb.
* `scripts/cg_goal_probe.py`:
  * ramp scenarios' falls no longer count (`ramp_falls` reports them); a new `sprint_flat` scenario (full stick
    through the submission's own 3 m/s^2 shaper) is the top-speed fall check;
  * a provisional best, `best_goal_no_kerbs/`: the same gate without the kerb scenarios. `best_goal/` stays
    strict (with kerbs).
* model_2000 re-checked: sprint_flat 3.02 m/s, no fall; top speed (ramp) 3.03 / 2.44 m/s (0 / 10 kg); CoT 0.43;
  strict gate fails only on the kerb test; **saved as `best_goal_no_kerbs/` (score 2.61)**: model_2000.pt +
  exported final.pt + deploy.yaml.

### Robustness held at 0.85 (2026-11-25 02:00, user; resumed from model_2100)
* Since S2 began (iteration 1,500) the CG charts moved away from ideal: zone 1 99 % -> 76 %, worst-5 % CG
  distance 4.4 -> 7.0 cm, zone 3 0 -> 0.6 %, falls 3.5 -> 20 %, as the speed cap (1 -> 3 m/s), rho (0.5 -> 0.85)
  and the predictor blend (0 -> 1) all ramped together.
* `twofold_curriculum.py`: new `rho_max` (hard ceiling on rho); `env_cfg.py`: `rho_max=0.85`. Rho can still step
  down if falls pass 25 %. Raise it again once falls and the CG settle.
* Stepping at 2,101: diagonal_gait +0.11 /episode, stride_air_time +0.05, diag share of two-wheel lifts at speed
  42 %, flight (fast) 0.9 %, one wheel down (fast) 4.6 %: legs lift only now and then; it mostly rolls.
* Sideways at 2,101: target 0.26 m/s, error 0.22 m/s (moves ~0.05 m/s); hip_sidestep 0.14 -> 0.22 /episode
  since 2,020.
* TensorBoard goal charts (2026-11-25): max roll / pitch now over runs without a fall (a fall reads ~180 deg), self-contact and falls also shown without the kerb runs; set TensorBoard smoothing to 0 for the goal charts (one point per 200 iterations). model_2000: falls 1 (kerbs only), self-contact 0 without kerbs; upright max roll 8.1 deg and pitch 22.4 deg come from the 10 kg top-speed ramp (pitch 22.4 near its limit) and the 2 rad/s spot turn (roll 8.1, pitch 19.0, spinning ~1.9x too fast); every other run stays within 5 deg roll and 8 deg pitch.

### Stage 3 started; iteration ~2,440 (run 2)
* **S2 -> S3 at about iteration 2,200** (after 700 S2 iterations: forward cap 3.2, rho >= 0.8, turn error / command
  under 0.70 at that decision, deployability gate passing).
* Forward cap **3.4 m/s**; rho 0.85 (held); MuJoCo cap ceiling 3.75 -> **4.75 m/s**
* MuJoCo top speed (slow ramp, best 1 s held): 2,200: 3.24 m/s; **2,400: 4.21 m/s flat, 4.21 on 6 cm bumps,
  3.20 with 10 kg**: past the 3.4 m/s rolling limit for the first time. CoT 0.49.
* But full stick through the submission shaper (`sprint_flat`) now **falls**: 2,200 at 3.5 s (3.60 m/s), 2,400 at
  3.2 s (3.64 m/s); at 2,000 it held 3.02 m/s. The policy pushes past rolling speed and falls during the
  transition. So the best model stays `best_goal_no_kerbs/` = model_2000 (2,200 and 2,400 fail its gate).
* Training: falls ~20 % (flat since 1,700); terrain mean level 0.7 -> 6.1 in 250 iterations (S3 allows rows to
  10; kerbs at level 2); kerb tiles without a fall 54 -> 60 %; action std 0.37 -> 0.46 (S3 stepping rewards on);
  value loss 2 -> 6. Mean reward fell from ~75 to ~30-40 at 1,600-2,000: the stricter sideways reward, the
  jitter penalties and the harder S2/S3 tasks (speed, rho, terrain) all lowered it; it has been flat since.

### Iteration 2500 (run 2)
* Stage S3, caps vx 3.40 m/s, vy 0.30, yaw 0.30; rho 0.85 (held); MuJoCo cap ceiling 4.75 m/s
* Mean reward 25.3, episode length 626/700, falls 20.8 %, action std 0.47; terrain mean level 6.9
* Forward error at the cap 0.34 m/s; turn error / command 0.74; sideways error 0.14 m/s at a 0.26 m/s target
* CG zone 1 77 %, zone 3 0.8 %; inside 8 cm 99.3 %; hips 99th percentile 0.252 rad; front knees p01 18.3 cm
* Stepping: diag share of two-wheel lifts at speed 60 % (S3 exit needs 80 %), diagonal_gait +0.17, stride_air_time
  +0.08; flight at speed 2.8 % (rising, banned: watch); kerb tiles without a fall 56 %
* **Sideways works now**: hip_sidestep 0.22 -> 0.41; MuJoCo check @ 2400 sideways ratio 0.78 (0.09 at 1,800).
  model_2500 in MuJoCo, 0.4 m/s sideways -> **0.36 m/s**; hips swing -15 to +4 deg, calf 15-20 deg, wheels
  down 47-67 %, flight 0.3 %
* model_2500 full stick (submission shaper): **3.8 m/s, no fall** (2,200 and 2,400 fell at 3.6 m/s)
* Videos `_videos/2500`: sideways, full stick, spot turn 0.48 rad/s
