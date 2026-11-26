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

### Turn rate (2026-11-25, user report; resume at checkpoint 2800)
* Training at 2,704: turn cap still 0.3 rad/s (never grew); turn error 0.21 rad/s at a 0.28 target, so in
  training it turns only ~25-30 % of the command (MuJoCo checks on flat ground are better: spot 0.5 rad/s ratio
  1.0, 5 m/s + 0.5 rad/s ratio 1.0, but 2 rad/s overshoots ~1.9x).
* Same cause as sideways: the turn rewards were forgiving. At a 0.3 rad/s command, not turning at all earned
  2.65 of 4.5 (59 %).
* `reward_weights.py`: `track_ang_vel_z_lin` scale 1.0 -> 0.4; `track_ang_vel_z` weight 1.5 -> 2.0, std 0.3-0.8
  -> 0.1-0.4. Not turning at 0.3 rad/s now earns 0.75 of 5.0 (15 %); half the rate 2.29; exact 5.0.

### Iteration 3000 (run 2)
* Stage S3, caps **vx 4.00 m/s**, vy 0.30, yaw 0.30; rho 0.85 (held); MuJoCo cap ceiling 4.75
* Mean reward 18.5 (the sharper turn rewards lowered it), episode length 640/700, falls 19.2 %, action std 0.50
* Forward error at the cap 0.32 m/s; turn error / command 0.77 (200 iterations after the turn change);
  sideways error 0.15 m/s at the 0.3 target
* Stepping: diag share 73 % (S3 exit 80 %); **flight at speed 4.1 %** (0.9 -> 2.8 -> 4.1: watch, act above 5 %)
* CG zone 1 78 %, zone 3 0.9 %; hips 99th percentile 0.277 rad; front knees p01 18.5 cm; kerb tiles 59 %
* MuJoCo goal checks: top speed flat 4.27 (2,600) / **4.35 m/s (2,800)**, 10 kg 4.02 / 3.92, bumps 4.21 / 4.35;
  falls only on kerbs; sideways ratio **0.98** (2,800); spot turn 0.5 rad/s 1.0
* Best model still model_2000: 2,600 and 2,800 pass every gate item except turning at large commands
  (2 rad/s spot turn ratio 0.82 / 0.72, needs 0.9; 5 m/s + 0.5 rad/s 0.88 / 0.63, needs 0.8). The turn cap
  is still 0.3 rad/s in training, so this should clear as it grows.

### Iteration 3500 (run 2)
* Stage S3, caps vx 4.00 m/s, vy 0.30, **yaw still 0.30**; rho 0.85 (held); MuJoCo cap ceiling **5.25**
* Mean reward 3.4, episode length 611/700, falls 20.7 %, action std 0.52
* Forward error at the cap 0.35 m/s; turn error / command 0.73; CG zone 1 79 %, zone 3 0.8 %, inside 8 cm 99.3 %
* Hips 99th percentile 0.282 rad (limit 0.419); kerb tiles 56 %; diag share 71 %
* **Flight at speed 6.2 %** (4.1 -> 6.1 -> 6.2): over the 5 % line
* MuJoCo goal checks: top speed flat 4.46 (3,000) / **4.72 m/s (3,200)** / 4.48 (3,400); 10 kg 4.13 (3,200);
  bumps 4.70; falls only on kerbs; sideways 0.91 / 0.83 / 0.92; spot turn 0.5 rad/s 1.0
* Turning at speed gets worse: 5 m/s + 0.5 rad/s ratio 0.88 (2,600) -> 0.63 -> 0.47 -> 0.39 -> 0.42 (3,400).
  MuJoCo at 3,400: at 4.1 m/s it turns 0.21 rad/s for a 0.5 command, and the yaw rate wobbles +-0.14-0.17 rad/s
  from the stepping (sprint straight: std 0.17). The 2 rad/s spot turn also drives forward at 0.9 m/s.
* Why the turn cap never grew: the gate judged the instantaneous yaw rate, so the stepping wobble alone kept
  the error near 0.2 rad/s (training turn error has sat at 0.25-0.37 rad/s since iteration 250).

### Fixes (resume at checkpoint 3600)
* `mdp/twofold_commands.py`: the yaw gate now judges a 0.5 s average of the yaw rate (the turn, not the wobble).
  The turn rewards still use the instantaneous rate, so wobble is still discouraged.
* `reward_weights.py`: `gait_pattern` all-four-wheels-up cost `flight_cost` 2.0 -> 5.0 (-7.5/s while airborne).

### Iteration 4000 (run 2)
* Stage S3, caps **vx 4.20 m/s**, vy 0.30, **yaw 1.30 rad/s** (0.3 -> 0.6 -> 0.9 -> 1.2 -> 1.3 in 400 its after the
  smoothed gate); rho 0.85; ceiling 5.00
* Mean reward -2.1, episode length 655/700, falls 22.2 %, action std 0.53
* Forward error at the cap 0.42 m/s; turn error / command at the cap 0.39 (was 0.73)
* **Flight at speed 4.8 %** (6.2 % before the flight cost change); CG inside 8 cm 99.4 %; hips p99 0.290 rad
* MuJoCo top speed flat 4.51 (3,600) / 4.60 (3,800) / 4.57 m/s (4,000); 10 kg 4.10; bumps 4.57
* Big turns better: 2 rad/s spot turn ratio 0.54 (3,600) -> 0.84 -> 0.80
* **Small turns broke:** spot 0.5 rad/s ratio 0.99 (3,600) -> 0.63 -> **0.03** (4,000): the robot no longer answers a
  0.5 rad/s command; 5 m/s + 0.5 rad/s 0.21. In training, turns of 0.15-0.6 rad/s have error ~81 % of the command.
  Sideways 0.79.
* Cause: the yaw cap ran away (only the top band was checked, and there was no retreat), and the turn lane only
  sampled 30-100 % of the cap, so at cap 1.3 small turns were rare.

### Fixes (resume at checkpoint 4100)
* `mdp/twofold_commands.py`: new small-turn evidence (0.15-0.6 rad/s, 0.5 s averaged rate); the turn lane samples
  10-100 % of the yaw cap (was 30-100 %).
* `mdp/twofold_curriculum.py`: the yaw cap expands only if small-turn error <= 40 % of the command; it backs off
  0.1 rad/s per decision while small-turn error > 60 %, or while the top-band error > max(45 %, 0.3 rad/s).
  New chart value `ylo_rel`.

### Kerbs (2026-11-25, user report; resume at checkpoint 5000)
* The MuJoCo check "2 m/s over 10 cm kerbs, 10 kg" has fallen at every check since the start (speed 0 on the
  chart). Trace at 4,800: accelerates to 2.1 m/s, reaches the first kerb at 2.85 m, drives straight into it,
  pitches 63 deg and flips at 2.0 s.
* Why: the wheel radius is 8.6 cm, so a 10 cm kerb needs a leg step. Training kerb level has sat at 2-4 of 10
  (~7.5-8.5 cm) since iteration 2,000 with ~55 % success. The step-over reward (`swing_clearance`, +0.3) was
  x `leg_need`, which is 0 when driving straight at 2 m/s, so nothing paid for lifting a wheel over a kerb.
* `rewards.py`: new `swing_clearance_kerb`. It pays for each airborne wheel's clearance where that wheel has a
  ground step of at least 7 cm in its +-10 cm patch while a move is commanded (or where `leg_need` is on).
* `reward_weights.py`: `swing_clearance` uses it, weight 0.3 -> 2.0.
* `env_cfg.py`: kerb tiles 15 % -> 25 % of the terrain (flat 25 -> 20 %, random rough 20 -> 15 %).
* Not done: a "slow down before kerbs" reward. The actor is blind (no height scan), so it cannot see a kerb
  coming; such a reward would only teach it to drive slower everywhere.

### Turning at speed and sideways (2026-11-25, user report; same resume at checkpoint 5000)
* MuJoCo goal-check trend: turn at 5 m/s + 0.5 rad/s 0.95 (~2,400) -> 0.27 (4,800); sideways 0.4 m/s
  0.88 (~3,000) -> 0.67; spot turn 2 rad/s flat at ~0.73. Speed rose while agility fell.
* Turning at speed: the dash, full-stick and skate lanes (all the training above ~3.4 m/s) were straight-only;
  the turn lane runs at 0-2 m/s. `twofold_commands.py`: 40 % of dash / full-stick / skate segments now carry a
  yaw target of 30-100 % of the yaw cap (the speed-dependent cap 3 m/s^2 / vx still limits the command).
  New training chart `fyaw_rel`: error / command for turns above 3.5 m/s (chart only, no gate).
* Sideways: `cap_y` stayed 0.3 the whole run; error ~0.15 m/s at a 0.26 target, mostly the stepping swinging v_y.
  The sideways gate now judges a 0.5 s average of v_y (like the yaw gate).
* `tb_layout.py`: charts `ylo_rel` and `fyaw_rel` (94 charts).
* Resumed from model_5000 at 10:42 with these and the kerb changes. Kerb terrain level restarts at 0 (terrain
  levels are not saved in the checkpoint), so the kerb tiles start again from 7 cm.
* If `fyaw_rel` and the 5 m/s turn check do not improve within ~500 iterations: lower `coordinated_stroke` (5.0).

### Terrain rows kept across resumes (2026-11-25, user request; resume at checkpoint 5300)
* Each robot's terrain row (difficulty) lived only in the running env, so every resume sent every robot back to
  row 0: the kerb tiles went back to 7 cm about 10 times overnight, which kept the kerb level at 2-4.
* `xterra_loco/mjlab/rl/runner.py`: every checkpoint now also stores the rows (`xt_terrain`: per-robot row,
  terrain type and the sub-terrain names). On resume, the robots on each terrain get rows drawn from the saved rows
  of that terrain, so it still works if the number of robots or the terrain shares change.
* CPU mock test: saved kerbs at row 4 and the rest at row 9 with the old shares (kerbs 15 %), restored with the new
  shares (kerbs 25 %): kerbs 4.0, others 9.0, spawn points match the rows.
* This resume (from model_5300, saved by the old code) still starts at row 0 once; checkpoints from 5,400 on carry
  the rows.

### Banking and turn rates (2026-11-25, user report; resume at checkpoint 5500)
* MuJoCo roll during turns (mean after 3 s; positive roll lifts the left side):
  * 2,600, 5 m/s + 0.5 rad/s command: vx 3.50, wz 0.44 (1.54 m/s^2): roll -2.5 deg; full bank 8.9 deg.
  * 5,200, same command: vx 4.34, wz 0.15: roll -2.4 deg (it barely turns, so little bank is needed).
  * Spot turns lean slightly OUTWARD (+0.6 / +1.4 deg).
* Cause: the only bank term was the lean inside `flat_orientation`, built from the MEASURED turn (no turn -> no bank
  asked) and worth ~0.05/s.
* Training turn metrics since 5,000: yaw cap held at 0.6 rad/s (small-turn error 0.42-0.50 of the command, between
  the 0.40 expand and 0.60 retreat lines); error at the cap ~0.24 rad/s at 0.53 (45 %); turns above 3.5 m/s:
  error 0.68 -> 0.77 of the command (getting worse as cap_x rose to 5.25).
* `rewards.py`: new `bank_into_turn` = exp(-(roll - target)^2 / 0.12^2) x clamp(|vx_cmd wz_cmd| / 1 m/s^2, 0, 1),
  target = inward lean atan(vx_cmd wz_cmd / g), max 0.25 rad, from the COMMANDED turn.
  E.g. 3.5 m/s x 0.44 rad/s: target 8.9 deg; level 0.28/s, half bank 0.98/s, full bank 1.50/s.
* `reward_weights.py`: `bank_into_turn` +1.5 (new); `track_ang_vel_z` 2.0 -> 3.0; `knee_height` `turn_drop`
  0.02 -> 0.04 m (the inner knees may drop ~2.8 cm when banking 8 deg over the 0.4 m track).
* `tb_layout.py`: chart "Bank into turns reward" (95 charts).
* Terrain rows are restored from model_5500 (first resume with saved rows).

### Iteration 5500 (run 2)
* Stage **S4** (since 5,200), caps **vx 5.25 m/s**, **vy 1.40** (0.3 -> 1.4 in 500 its after the smoothed gate),
  yaw 0.60; rho 0.85; ceiling 5.25
* Mean reward 8.7, episode length 613/700, falls 22.8 %, action std 0.54
* Forward error at the cap **0.68 m/s** (0.54 at 5,350); turn error / command 0.46; small turns 0.50; turns above
  3.5 m/s 0.74
* CG inside 8 cm 99.5 %; **hips p99 0.356 rad** (0.290 at 4,000; limit 0.419), hip_limit -0.25: the sideways cap
  is pulling the hips out; flight at speed 5.9 %
* Kerbs: level 2.0, success 61 %, step-over reward 0.99
* MuJoCo 5,400: top speed flat **4.77**, 10 kg 4.31, bumps 4.77; no falls outside kerbs; spot 0.5 rad/s 0.89,
  spot 2 rad/s 0.76, 5 m/s + 0.5 rad/s 0.31, sideways 0.80; roll max 4.7 deg, pitch 6.9 deg
* Watch: vy cap growing fast with hips near the limit (the turn cap ran away the same way at 4,000); error at the
  forward cap rising.

## Iteration 6,000 (run 2026-11-25_12-15-51, resumed from 5,500 with the bank reward)

- Stage S4. Caps: vx 5.05 m/s, vy 2.00 (now at its 2.0 limit), yaw 0.60 rad/s; rho 0.85, cap ceiling 5.25.
- Mean reward -10.3, episode length 592/700, falls 28 % (up from 23 %, while the terrain got much harder; see below), action std 0.56.
- Speed: error at the forward cap 0.64 m/s; low-speed error 0.16; turn error per command 0.49.
- Hips: 99th percentile 0.371 rad, limit 0.419 (still rising slowly). Flight at speed 5.7 %.
- Terrain rows (kept across restarts): mean 3.3 → 7.3. Flat 9.8, slopes 8.6/9.0, obstacles 8.3, drop 8.0, kerbs 1.9 → 2.8. Kerb success 54 %.
- Bank reward 0.03 → 0.15 (it is learning to lean in).
- Small turns (ylo_rel) 0.56; turns above 3.5 m/s (fyaw_rel) 0.70, still poor.
- MuJoCo goal check at 5,800:
  - top speed flat 4.86 m/s, with 10 kg 4.45, uneven 4.86;
  - kerbs: still falls at 2 m/s with 10 kg;
  - spot turns: 0.5 rad/s ratio 0.84, 2 rad/s ratio 0.83;
  - **5 m/s + 0.5 rad/s turn ratio 0.29** (flat since 4,000);
  - sideways 0.80; pushes survived; strict gate not passed.

### Fix at 6,000: speed rewards now require the turn to be tracked
The 5 m/s turn has stayed at about 0.3 of the command since iteration 4,000. Above 3.5 m/s, `coordinated_stroke` (weight 5.0) and `speed_beyond_rolling` (2.0) pay up to 7 per second for raw speed whether or not the robot turns. Turning earns at most 3, and close to nothing while the error is large. Going straight fast was simply worth more.

- New `_yaw_gate` in `rewards.py`: `exp(-(wz_cmd - wz)^2 / 0.25^2)` whenever |wz_cmd| ≥ 0.1, otherwise 1.
- `coordinated_stroke` and `speed_beyond_rolling` are multiplied by it (`yaw_std=0.25`). Straight-line running is unchanged. In a turn, the speed reward now drops toward 0 unless the yaw rate is within about 0.25 rad/s of the command.
- Resumed from model_6100. Terrain rows are restored from the checkpoint.

## Iteration 6,500 (run 2026-11-25_14-05-21, resumed from 6,100 with the yaw-gated speed rewards)

- Stage S4. Caps: vx 5.05, vy 2.00, **yaw 0.30** (it retreated from 0.60 at iterations 6,050–6,080; see the fix below). rho 0.85.
- Mean reward -10.3 → -1.6, because the speed rewards now pay in turns too. Episode length 589/700, falls 25.5 %, action std 0.57.
- Speed: error at the forward cap 0.75 m/s; low-speed error 0.16. Hips: 99th percentile 0.362 rad (it was 0.371). Flight at speed 5.2 %.
- Terrain mean 7.5; kerbs 2.4; kerb success 57 %. Bank reward 0.15 → 0.22.
- Turns above 3.5 m/s (fyaw_rel): 0.70 → 0.52.
- MuJoCo, 5 m/s + 0.5 rad/s turn ratio: **0.34 (6,000) → 0.44 (6,200) → 0.55 (6,400)**. The yaw gate is working.
- MuJoCo at 6,400:
  - spot turn 0.5 rad/s 0.99, 2 rad/s 0.84; sideways 0.88;
  - top speed flat 4.70 m/s (was 4.88 at 6,000), with 10 kg 4.35;
  - kerbs: still falls at 2 m/s with 10 kg.

### Fix at 6,500: the small-turn check no longer counts fast turns
- What happened: `ylo_rel` went above 0.60 at 6,050, which forced the yaw cap to retreat to its 0.3 floor. But MuJoCo small turns are 0.90–0.99.
- Cause: the band counted every turn of 0.15–0.6 rad/s while moving. Since 5,500 that includes the fast-lane turns at 4–5 m/s, which the policy is still learning and which already have their own `fyaw` band.
- Fix: `ylo` now also requires |cmd vx| ≤ 2 m/s (`twofold_commands.py`). The yaw cap can rebuild from 0.3.
- Resumed from model_6600.

## Iteration 7,000 (run 2026-11-25_15-37-52, resumed from 6,600 with the small-turn check limited to ≤ 2 m/s)

- Stage S5 (it was S4). Caps: vx 5.05, vy 2.00, yaw 0.30. rho 0.85.
- Mean reward -1.6 → 9.5. Episode length 592/700, falls 26.6 %, action std 0.57.
- Speed: error at the forward cap 0.55 m/s (was 0.75); low-speed error 0.17; turn error per command 0.39 (was 0.50).
- Hips: 99th percentile 0.354 rad (falling: 0.371 → 0.362 → 0.354). Flight at speed 5.7 %.
- Terrain mean 7.5; kerbs 2.4; kerb success 58 %.
- MuJoCo:

| Iteration | Flat top speed (m/s) | With 10 kg | Spot 0.5 rad/s | Spot 2 rad/s | 5 m/s + 0.5 rad/s | Sideways 0.4 |
|---|---|---|---|---|---|---|
| 7,000 | 4.74 | 4.41 | 0.985 | 0.91 | 0.56 | 1.05 |
| 7,200 | 4.66 | 4.34 | 0.986 | 0.96 | 0.56 | 1.12 |
| 7,400 | 4.73 | 4.32 | 0.985 | 0.95 | 0.58 | 1.33 |

  Kerbs at 2 m/s with 10 kg are still a fall. No falls off the kerbs. Strict gate not passed (it needs the 5 m/s turn ≥ 0.8).
- Sideways now overshoots small commands (1.33× at 0.4 m/s) since vy reached 2.0. Watching it.

### Fix at 7,500: the small-turn check gets an absolute floor
- The yaw cap stayed at 0.3 from 6,600 to 7,539. The main yaw check was passing through its absolute allowance: error 0.116 rad/s, which is under 0.15.
- The small-turn check was relative-only. With commands of 0.15–0.3 rad/s, the stride's yaw wobble alone reads as 40–50 %, so it blocked every expansion. MuJoCo spot 0.5 rad/s meanwhile tracked 0.985.
- Now it passes if mean error ≤ max(0.40 × mean command, 0.15 rad/s), and retreats only if > max(0.60 × mean command, 0.20 rad/s). This is the same form as the main yaw check (`twofold_curriculum.py`).
- Resumed from model_7600.

## Professor's changes (2026-11-25), applied with the resume from model_7600

Together with the small-turn absolute floor from 7,500:

1. **Hip posture penalty switches off once the CG leaves the 8 cm circle**; only `hip_limit` (θ/2 = 24°) stays.
   - Before: the relief ramped in from 5 cm and was full at 8 cm.
   - Now: it is a switch at 8 cm (`hip_need` `cg_edge` (0.05, 0.08) → (0.079, 0.08)).
2. **Off while a push (lateral force) acts**: unchanged; it was already on for the push plus 1 s.
3. **Off during turns** (user): any yaw command |wz| ≥ 0.1 rad/s now frees the hips fully, the same as a sideways command (`hip_need` `wz_on`).
4. **`stance_width` too-wide penalty** is freed whenever the hips are (CG outside 8 cm, push, sideways, turn). Otherwise it would still block a wide catching step. The too-narrow (rollover) penalty always applies.
5. **Pushes at any point, wheels included** (`omni_push_impulse`):
   - before: any direction and any body already, but legs and wheels were pushed only at the link centre;
   - now: a random point within 8 cm of the link centre, or on the tyre (r = 0.086 m) for wheels, which adds the matching torque;
   - share of pushes on the base: 0.6 → 0.4, so 60 % now land on hips, thighs, calves or wheels.
6. CPU test: 300 steps with 8 envs and frequent pushes, no errors; `hip_need` read 1 during pushes.

### More changes in the same resume (7,600): banking, kerbs, hips limited only by θ/2

**Banking (user: no visible bank in turns, yaw rate low)**
- New penalty `bank_error`, weight -0.5:
  - target roll = −clamp(atan(v_x,measured · ω_cmd / g), ±0.30 rad), the lean the commanded turn needs at the speed actually run;
  - cost = min(((roll − target) / 2°)², 9), for any yaw command 0.1–2 rad/s; nothing above 2 rad/s.
- The `bank_into_turn` reward stays. The penalty adds a push wherever the bank is wrong, including slow turns, where the reward paid almost nothing.
- Yaw rate: the yaw cap sat at 0.3 rad/s since 6,080 (measurement bug, fixed at 7,500 with the absolute floor). It should now grow again toward 2 rad/s.

**Kerbs**
- MuJoCo 7,400, 2 m/s with 10 kg: the front wheel hits the first 10 cm kerb at t = 1.74 s. The kerb is taller than the 8.6 cm wheel radius. Pitch rate jumps to 4 rad/s, the nose goes down and the robot flips at 2.08 s.
- In training, kerb tiles sat at row ~2.4 (7.8 cm), so a kerb taller than the wheel was never practised. Fast runs into kerbs fail and demote the row.
- `kerb_vx_max = 2.5`: forward targets on kerb tiles are capped at 2.5 m/s, so success at the tested speed can lift the rows toward 10 cm.
- New penalty `wheel_stumble`, weight -1.0: counts wheels whose horizontal contact force is more than 3× the vertical (and above 5 N), i.e. a wheel driven into a kerb face. Friction stays below μ·F_z, so normal rolling and turning do not trigger it.

**Hips: only θ/2 when the CG leaves the circle (professor)**
- `stance_hold` (standing) also held the hips at 0. Its hip part is now multiplied by (1 − `hip_need`), like `hip_posture`.
- With the CG outside 8 cm, during a push, sideways or turning, the hips are now limited only by:
  - `hip_limit` (θ/2 = 0.419 rad);
  - the ±0.419 rad hip action clip.
- The hard-stop penalty sits at ±0.84 rad and never binds inside θ/2.

CPU test: 200 steps with 16 envs, no errors; `bank_error` and `wheel_stumble` produce values.

### Speed rewards tied to the CG (user, resume from 7,700)

- 8 cm is the bound. New `cg_speed_gate`: 1 while the CG projection is inside 8 cm, linear down to 0 at 10 cm.
- New wrapper `cg_gated(inner, ...)` multiplies a reward by the gate. It now wraps `track_lin_vel_x`, `low_speed_linear`, `speed_beyond_rolling` and `coordinated_stroke`. The last two keep their yaw gates too.
- `track_lin_vel_x`: weight 1.0 → 2.0 (reward matching the command while the CG is in bounds).
- `cg_zone_reward` (CG inside 5 cm): weight 1.0 → 2.0. The 5–8 cm penalty stays at -3.0.
- Before: CG inside 8 cm 99.1 % of the time while moving, inside 5 cm 77 %, worst 5 % at ~7 cm.
- Expect a small top-speed dip while it learns to keep the CG centred at speed.
- CPU test: 120 steps with 8 envs, no errors.

### Lift reflex on a wheel hit (user, resume from 7,700)

- New reward `stumble_lift`, weight +3.0.
- Trigger: a wheel driven into a vertical face (horizontal contact force > 2× vertical and > 5 N) opens a 0.3 s window.
- Reward: during that window it pays clamp(v_up / 0.6 m/s, 0, 1), where v_up is that wheel's axle speed upward relative to the body, i.e. the leg folding the wheel up onto the step. Front wheels count fully, rear wheels ×0.5.
- Why: the policy is blind, so a 10 cm kerb is felt only at the hit. MuJoCo 7,400 flipped 0.3 s after the front wheel hit. This pays for the reaction that clears the step. `wheel_stumble` (-1.0) charges for staying jammed against the face.
- CPU test: 150 steps with 8 envs, no errors (no kerb hits there; check the training log for non-zero `stumble_lift`).

## Iteration 8,000 (run 2026-11-25_19-05-43, resumed from 7,700 with every change above)

- Stage S5. Caps: vx 5.05, vy 2.00, **yaw 0.3 → 1.7 rad/s** (grew again after the small-turn floor at 7,500). rho 0.85; cap ceiling 5.00.
- Mean reward 16.8. Episode length 606/700, falls 27 %, action std 0.57.
- Speed: error at the forward cap **0.86 m/s** (was 0.55 at 7,000); low-speed error 0.20; turn error per command **0.155** (was 0.39).
- CG: inside 8 cm 99.3 % of the time, inside 5 cm 77 %, worst 5 % at 6.9 cm.
- Hips: 99th percentile 0.361 rad (limit 0.419); hip_limit -0.20.
- Terrain mean 7.4; obstacles 8.9; **kerbs 2.1** (no climb yet); kerb success 52 %.
- New terms: `stumble_lift` 0.012 → 0.059 (rising), `wheel_stumble` -0.003, `bank_into_turn` 0.18 → 0.29, `bank_error` -1.06.
- Small turns (ylo_rel) 0.30; turns above 3.5 m/s (fyaw_rel) 0.62.
- MuJoCo:

| Iteration | Flat top speed (m/s) | With 10 kg | Spot 0.5 rad/s | Spot 2 rad/s | 5 m/s + 0.5 rad/s | Sideways 0.4 | Kerbs 2 m/s, 10 kg |
|---|---|---|---|---|---|---|---|
| 7,400 | 4.73 | 4.32 | 0.985 | 0.95 | 0.58 | 1.33 | falls at 2.08 s |
| 7,600 | 4.67 | 4.26 | 0.97 | 0.83 | 0.50 | 1.45 | falls |
| 7,800 | 4.46 | 4.06 | 1.00 | 0.93 | 0.57 | 1.32 | falls at 2.08 s |

- **Banking now shows in MuJoCo.** At 7,800 the 5 m/s turn ran 4.28 m/s at 0.29 rad/s and banked 4.6° inward; the target for that turn is 7.1°. At 2,600 it banked 2.5° against an 8.9° target.
- **Top speed fell 4.73 → 4.46 m/s** after the CG gate and bank penalty (300 iterations in). The error at the forward cap rose to 0.86. Watch at 8,500: if speed is still falling, soften the CG gate.
- **Kerbs:** no change yet. The front-wheel hit still flips it at 2.08 s; the lift reward is rising but kerb rows have not climbed.
- Sideways still overshoots small commands (1.32× at 0.4 m/s).
- No new fixes at 8,000: every change is ≤ 400 iterations old.

### Fix at 8,200: the bank penalty was teaching the robot to slow down

- MuJoCo flat top speed: 4.73 (7,400) → 4.67 (7,600) → 4.46 m/s (7,800). The drop began with the 7,600 resume, before the CG gate (7,700).
- Training means over the same span:
  - `speed_beyond_rolling` 0.27 → 0.17 → 0.14;
  - `coordinated_stroke` 0.085 → 0.059 → 0.045;
  - `bank_error` -0.69 → -1.04 per step, the largest new term and bigger than both speed rewards together.
- Cause: the bank target used the MEASURED forward speed. Running slower shrank the target, and with it the penalty. With the yaw cap now 1.7 rad/s and 40 % of fast runs carrying a turn, slowing was the cheapest way to cut it.
- Fix (`bank_error`):
  - target from the COMMANDED speed and yaw rate, so slowing earns nothing;
  - weight -0.5 → -0.2;
  - tolerance 2° → 3°;
  - cap 9 → 4;
  - maximum target 17° → 14°.
- The `bank_into_turn` reward (+1.5) is unchanged.
- Kept: the CG gate (the CG is rarely past 8 cm: worst 5 % at 6.9 cm) and the 2.5 m/s cap on kerb tiles. The kerb cap removes fast runs on 25 % of the tiles, which lowers the mean of the speed terms but not top speed directly.
- Resumed from model_8200 (user: restart now).

### Kerb package ported from constrained_test run B (user, resume from 8,300)

Background:
- origin/constrained_test at `bc02cdb`. Their research note: their force-ratio `stumble_reflex` detector opened windows on only 1.9 % of steps and its reward earned ~0.
- Our `wheel_stumble` / `stumble_lift` used the same kind of detector, on the NET wheel force, where the ground support hides a kerb hit (0.03–0.06 per step).
- Their run B ride term halved obstacle falls (18 → 9 of 144) and cut impact slow-downs from 52–55 % to 19 %.

Changes:
- **Sensor** `wheels_edge_contact` (`env_cfg.py`): each wheel's strongest terrain contact with force and normal (`reduce="maxforce"`). Rewards only; the actor's inputs are unchanged.
- **`hit_state`** (`rewards.py`), shared and computed once per step:
  - strike: a wheel contact pushes > 30 N along a normal tilted > 45° from vertical;
  - per-wheel 0.3 s lift window, one per event;
  - 0.6 s ride gate after any strike.
- **`kerb_lift`** (+2.0) replaces `stumble_lift`:
  - pays the new best axle height gained since the strike / 12 cm, so at most 1 per wheel per strike, whatever the window length;
  - front wheels full, rear ×0.5;
  - only with a forward command ≥ 0.3 m/s (no seeking edges at rest).
- **`ride_attitude_rate`** (−2.5): Σ over roll and pitch of relu(|rate| − 0.8 rad/s)² inside the 0.6 s gate. It targets the pitch-over seen in MuJoCo at 8,200: rear legs extend after the front hit, nose down 0.04 → 0.59 rad in 0.2 s.
- **Pose penalties skip the struck leg for 0.3 s:** `knee_height`, `front_thigh_above_parallel`, `wheel_fore_aft_range`. These punished exactly the fold that lifts a wheel onto a kerb.
- **Removed** `wheel_stumble` and `stumble_lift`.
- **Not taken:**
  - their `upward` +1, fixed-std vx kernel, farmable diagonal-pair and wheel-centred CG guard (ours are stronger);
  - eval wheel contact stiffness (physics: needs the user's OK);
  - per-wheel friction re-sampling (left for later).
- **CPU test:** 8 envs on kerb tiles, driven at 2 m/s for 150 steps. 10 wheel strikes detected, `kerb_lift` +10.1 and `ride_attitude_rate` −40.9 in total, no errors.
- **Training:** first log lines show `kerb_lift` 0.05–0.10 and `ride_attitude_rate` −0.02 to −0.06.

## Iteration 8,500 (run 2026-11-25_21-20-23, resumed from 8,300 with the kerb package)

- Stage S5. Caps: vx 5.05, vy 2.00, **yaw 2.00** (ran 0.6 → 2.0 between 7,682 and 8,090, one step every ~29 iterations). rho 0.85.
- Mean reward 23.7. Episode length 613/700, falls 27.8 %.
- Speed: error at the forward cap 0.74 m/s; low-speed error 0.20; turn error per command 0.20.
- Hips: 99th percentile 0.349 rad. CG: inside 8 cm 99.3 %.
- Kerb package:
  - `kerb_lift` 0.05 → 0.48 (now firing);
  - `ride_attitude_rate` −0.21;
  - kerb rows 1.41 (flat), success 52 %;
  - obstacles 8.5; terrain mean 6.9.
- Bank: `bank_error` −1.04 → −0.15 after the 8,200 fix; `bank_into_turn` 0.27.
- MuJoCo:

| Iteration | Flat top speed (m/s) | With 10 kg | Spot 0.5 rad/s | Spot 2 rad/s | 5 m/s + 0.5 rad/s | Sideways 0.4 | Kerbs 2 m/s |
|---|---|---|---|---|---|---|---|
| 7,800 | 4.46 | 4.06 | 1.00 | 0.93 | 0.57 | 1.32 | falls |
| 8,000 | 4.47 | 4.11 | 0.58 | 0.90 | 0.53 | 1.33 | falls |
| 8,200 | 4.48–4.52 | 4.14 | 0.46–0.50 | 0.75 | 0.42–0.45 | 1.12–1.15 | falls |
| 8,400 | 4.38 | 3.96 | 0.71 | 0.70 | 0.46 | 1.13 | falls |

### Fix at 8,500: yaw cap runaway, and fast lanes asked impossible turns
1. **Yaw cap runaway.**
   - What happened: with the absolute floor added at 7,500, every decision passed. The cap went 0.3 → 2.0 rad/s in ~500 iterations, while MuJoCo spot turns fell from 1.00 to 0.46–0.71 (0.5 rad/s) and from 0.93 to 0.70 (2 rad/s).
   - Cause: a 40 % relative bar is 0.4 rad/s of error at a 1 rad/s command.
   - Fix:
     - main gate `yaw_up_rel` 0.40 → 0.25;
     - small-turn gate passes at ≤ max(0.25 × cmd, 0.10) (was 0.40 / 0.15);
     - small-turn gate retreats at > max(0.45 × cmd, 0.15) (was 0.60 / 0.20).
   - The cap should now retreat until turns are tracked.
2. **Top speed still falling** (4.73 at 7,400 → 4.38 at 8,400).
   - `yaw_lat_accel` was 4.0 m/s², so fast lanes with the cap at 2.0 asked up to 0.8 rad/s at 5 m/s.
   - The policy follows only about half of that. The yaw gate (std 0.25) then zeroes `speed_beyond_rolling` and `coordinated_stroke` in those runs, which pays the policy for slowing.
   - Fix: lowered to 3.0 m/s² (0.6 rad/s at 5 m/s; the deploy test asks for 0.5).
- Resumed from model_8500.

### Evaluation wheel contact stiffness (user, resume from 8,800)

- Between 8,500 and 8,800, after the yaw/turn-limit fix:
  - MuJoCo flat top speed 4.38 → **4.59 m/s** (10 kg 3.96 → 4.19): the lower fast-turn limit helped.
  - Spot turns did not recover: 0.5 rad/s 0.68 / 0.65, 2 rad/s 0.74 / 0.73. The yaw cap is still at 2.0. With `ylo_rel` 0.33 the small-turn check now holds (no expansion) but does not retreat.
  - 5 m/s turn 0.45 / 0.44. Kerbs still fall.
  - `kerb_lift` ~0.39, `ride_attitude_rate` −0.18; kerb rows 1.46 → 1.64.
- **Change:** wheel `solimp` (0.9, 0.95, 0.023) → (0.9, 0.95, 0.001), set in `dhav1w_env_cfg` (`EVAL_WHEEL_SOLIMP`), training task only.
  - The organisers' `dhav1w.xml` sets no `solimp`, so MuJoCo's default 0.001 applies in the evaluation and in our goal checks.
  - Training used the starter's 0.023 m width, so every kerb hit was cushioned.
  - Same override as constrained_test.
- **CPU check:**
  - compiled model shows 0.001 on all four wheel geoms;
  - 8 standing robots for 250 steps: base height steady at 0.40–0.45 m, max speed 0.006 m/s at the end, no NaNs.
- Other training/evaluation differences noted but **not changed** (physics, needs the user's OK): wheel `condim` 3 in training vs 6 in `dhav1w.xml`; wheel friction 0.6 vs 0.8.
- Resumed from model_8800 (the previous run had reached 8,874).

## Iteration 9,000 (run 2026-11-25_23-21-07, resumed from 8,800 with the evaluation wheel stiffness)

- Stage S5. Caps: **vx 5.05 → 4.85** (the forward gate stepped back after the stiffer contact), vy 2.00, yaw 2.00. rho 0.85.
- Mean reward 24.6. Episode length 622/700, falls 26 % (was 27.8 %).
- Speed: error at the forward cap 0.58 m/s (was 0.74); turn error per command 0.17.
- CG: inside 8 cm 99.3 %. Hips: 99th percentile 0.373 rad.
- Kerbs:
  - `kerb_lift` 0.44, `ride_attitude_rate` −0.19;
  - kerb rows 1.66; **kerb success 52 → 58 %**.
- `speed_beyond_rolling` 0.17, `coordinated_stroke` 0.055.
- MuJoCo 8,800 (the 9,000 check is not out yet):
  - flat 4.57–4.59 m/s, 10 kg 4.19–4.20;
  - spot 0.5 rad/s 0.65, spot 2 rad/s 0.73–0.74;
  - 5 m/s turn 0.42–0.44; sideways 1.08–1.14;
  - kerbs still fall.

### Fix at 9,000: the small-turn check now retreats at 30 %
- The yaw cap held at 2.0 with `ylo_rel` 0.33–0.36. That was below the 0.45 retreat line, so the cap never came down, while MuJoCo spot turns stayed at 0.65.
- Now: pass at ≤ max(0.20 × cmd, 0.08 rad/s), retreat at > max(0.30 × cmd, 0.10 rad/s).
- With `ylo_rel` ~0.35 the cap should step down until small turns are tracked within 30 %.
- Resumed from model_9000.

## Fix at 9,400: wheel contact matches the evaluation model (condim 6)

Wheel collision changed in `dhav1w_constants.py` (user's request, made in another session): condim 3 → 6 and
friction (0.6,) → (0.6, 0.02, 0.01), matching the organisers' `dhav1w.xml`. Sliding friction (axis 0) is still
randomised as before. Resumed from model_9400.

Why: a MuJoCo A/B on model_9000, same policy, changing only the wheel condim in the evaluation XML.

| Wheel condim | Flat top speed | 10 kg | 10 cm kerb at 2 m/s | 5 m/s turn | Spot 0.5 rad/s | Spot 2 rad/s |
|---|---|---|---|---|---|---|
| 6 (evaluation) | 4.49 | 4.22 | fell | 0.37 | 0.56 | 0.77 |
| 4 (no rolling friction) | 5.19 | 4.91 | passed | 0.56 | 0.34 | 0.78 |
| 3 (what training used) | 5.20 | 4.90 | passed | 0.37 | 0.49 | 0.84 |

The rolling friction (0.01) the policy never trained with costs about 0.7 m/s of top speed and causes the 10 cm kerb
fall. Twisting friction is not why spot turns are weak. Expect a short dip in speed while the policy adapts, and
slightly slower iterations (more contact rows).

## Iteration 9,500 (100 iterations on condim 6)

* Caps: vx 4.85, vy 2.0, **yaw 0.30 rad/s** (the tighter small-turn check retreated it from 2.0).
* Falls 22 % (26 % at 9,000); episode length 621/700; mean reward 5.3.
* Speed error at the forward cap 0.82 m/s (0.58 at 9,000): the new rolling friction slows the robot for now.
* CG inside 8 cm 99.4 %; hips p99 0.365 rad (limit 0.419).
* Kerb success in training 62.8 % (58 % at 9,000).
* MuJoCo check at 9,400 (still trained on condim 3; the check uses the evaluation XML with condim 6):
  flat 4.39 m/s, 10 kg 4.09, 10 cm kerb at 2 m/s still falls, spot turns 0.82 at 0.5 rad/s and 0.88 at
  2 rad/s (0.65 / 0.73 at 8,800). The first check on a condim-6-trained policy is 9,600.

## Resume at 9,600: Numba kernels, support-margin term, realistic P2 gates

**Numba (NUMBA_PLAN.md, user request).** Three fused kernels ported from the kit onto this branch (the hooked
files `cg_state.py` / `cg_physics.py` / `measured_actuator.py` are unchanged since `cd904aa`, so the kernel maths
needed no edits):

| Kernel | File | Hook |
|---|---|---|
| 70 self-collision gaps | `mdp/_numba_gaps.py` | `cg_state._self_gaps` |
| per-step CG geometry | `mdp/_numba_geom.py` | `cg_state.cg_state` (torch reference moved to `_geom_torch`) |
| Layer A per-frame physics | `rl/_numba_layer_a.py` | `PhysicsWrapper.frame_features` (`@torch.jit.unused`, skipped in TorchScript) |

* Numba 0.68.1 + numba-cuda 0.30.4 + llvmlite 0.50.0 installed with `pip --target /home/robotics/numba_lib`
  (not in the conda env). `scripts/train_oneshot.sh` now adds it to PYTHONPATH and sets `XT_NUMBA=1` by default.
* Tests: `tests/test_numba_gaps.py` 8/8 pass, CPU and RTX A4000 (CUDA kernels included).
* Live check (real simulator states, model_9400): geometry and gaps match torch to float rounding (positions
  ~1e-7 m, forces ~1e-4 N). Layer A vs a float64 reference on live frames: Numba max force error 7e-5 N, plain
  float32 torch 5e-4 N, but the torch path as training ran it (TF32 matmuls on) 0.29 N. Numba is the more precise.
* Export: `final.pt` built with XT_NUMBA=1 and =0 gives identical actions (difference 0.0).
* Timing, 4,096 robots, resumed from model_9600, iterations 6-30 of each arm:

| | XT_NUMBA=0 | XT_NUMBA=1 |
|---|---|---|
| iteration | 12.38 s | 11.83 s (-0.55 s, -4.5 %) |
| collection | 3.99 s | 3.82 s |
| learning | 8.39 s | 8.01 s |
| Layer A precompute | 1.39 s | 0.98 s |

* Phase 5 (what else could pay): per rollout, the Layer A window stage, packing and history check take ~20 ms
  each (x2 with the mirror), below the 0.1 s/iteration bar; the rest of the precompute and all of PPO / P1 / P2
  are network maths Numba cannot speed up. The only per-step GPU sync in the active rewards was
  `support_margin_penalty`'s `bool(three.any())`: removed (same values, checked); live from the next resume.

**support_margin switched on** (`reward_weights.py`, weight -1.0, 8 cm moving / 10 cm standing, triangle 0.5):
the 5th-percentile CG margin to the wheel quad fell 15.4 -> 10.6 cm (6,000 -> 9,350). Watch support_p05 recover
toward >= 12 cm; if turns drop, lower to -0.5 first.

**P2 gates** (`rl_cfg.py`, monitoring only, P2 alpha is already 1): vel 0.15 -> 0.25 m/s, fast vel 0.30 -> 0.50,
contact 0.95 -> 0.92, force 0.15 -> 0.20, friction 0.15 -> 0.25 (h, CG xy, mass unchanged). Before, cg_gates_ok
was 0 the whole run. Report the P2 error graphs every time; if speed or friction errors trend up after condim 6,
report it rather than loosening the gate.

Resumed from model_9600 into `2026-11-26_02-24-38_oneshot_v2` with all of the above; ~12.1 s/iteration while
the GPU sits at 91 C.

## Crash at 9,811: disk full; resumed from 9,800

The disk (883 GB, shared with everything else on the machine) hit 0 MB free and TensorBoard's write killed
training at iteration 9,811. Nothing big went wrong at once: the disk was nearly full, and each MuJoCo goal check
writes ~1.2 GB, mostly raw `timeseries_sim.csv` files (48.7 GB of them across the run folders; nothing reads them
back, `_analytics.py` only writes them).

* Deleted only my own Numba test runs (`oneshot/agent/numba_ab`, `numba_check`, 114 MB).
* Compressed the older runs' goal CSVs with gzip (reversible: `gunzip`); the current run's folder untouched.
* model_9800 checked intact; resumed into `2026-11-26_03-20-10_oneshot_v2` (XT_NUMBA=1, 11.8 s/iteration).
* Still growing ~1.2 GB per goal check: compress or delete old goal CSVs, or lower what the probe writes,
  before space runs low again. User decision.

## Iteration 10,000

* Caps vx 4.85, vy 2.0, yaw 0.30 rad/s. Falls 21.8 %, episode 614/700. Mean reward 5.3 -> -3.9 is the new
  support_margin penalty being counted (per-term rewards otherwise moved < 0.1); not comparable across the change.
* Speed error at the forward cap 0.73 m/s (0.82 at 9,500); low-speed 0.16; turn error / command 0.33 (0.46).
* CG inside 8 cm 99.4 %; hips p99 0.352 rad; kerb success in training 67 % (63 % at 9,500).
* MuJoCo check at 9,800 (first condim-6-trained policy): flat 4.49 m/s (4.39 at 9,400), 10 kg 4.03,
  uneven 4.48, spot-turn ratio 0.93 (0.82), sideways 1.09, pushes 1/1, 1 fall in 8 (10 cm kerb still falls).
* **Support margin (CG to the wheel-contact quad):** support_p05 10.3 cm (9,600) -> 9.8 -> 10.2 -> 9.2 -> 9.3 cm
  (9,950): still falling. front_support_p05 steady at 19 cm. The penalty at 8 cm only reached the tail below 8 cm.
  **Fix:** safe_moving 0.08 -> 0.10, safe_standing 0.10 -> 0.12, weight still -1.0. Resume at the next checkpoint
  after the 10,000 goal check.
* **P2 errors (median, by speed band 0-1 / 1-3 / 3-5 m/s), 9,300 -> 9,950:**
  speed 0.116/0.183/0.212 -> 0.120/0.209/0.236 m/s (slight rise after condim 6, under the 0.25 gate);
  friction 0.19/0.16/0.18 -> 0.18/0.13/0.13 (better); contact 0.945/0.932/0.939 -> 0.941/0.950/0.970 (better);
  force 0.19/0.17/0.16 -> 0.18/0.17/0.18 (flat); CG xy 0.4-0.5 cm, height 0.8-1.0 cm, mass 0.2-0.3 kg (pass).
  cg_gates_ok mostly 1. Watch: speed error at 3-5 m/s is creeping up (0.212 -> 0.236; gate 0.25).
* Disk: 33 GB free after compressing the old goal CSVs.
* MuJoCo check at 10,000: flat 4.38 m/s, 10 kg 4.04, spot turns 0.84 (0.5 rad/s) / 0.98 (2 rad/s), 10 cm kerb
  still falls, no non-kerb falls. Resumed from model_10100 into `2026-11-26_04-20-21_oneshot_v2` with the
  10 / 12 cm support-margin thresholds.

## Night of 2026-11-26: 10,100 -> 11,734, machine crash, resumed from 11,700

* The machine crashed at ~09:39 (log stops at 11,734). model_11700 loads fine; resumed at 10:26 into a new run
  folder with the same settings (`train_20261126_102619.log`).
* **The 10 / 12 cm support-margin change backfired.** Right after the resume at 10,100, speed error at the forward
  cap jumped 0.75 -> 1.6-2.2 m/s, and the curriculum backed cap_x off from 4.85 to its 1.0 m/s floor by 10,852.
  support_p05 did not improve either (9.6 -> 7.3-7.9 cm). Training falls in the stage then rose 0.20 -> 0.41,
  rho dropped 0.85 -> 0.60, kerb success 0.67 -> 0.44.
* MuJoCo checks still improved (eval commands do not follow the training cap): flat 4.43 (10,200) -> 5.24 m/s
  (11,200, best), 10 kg 4.87, uneven 5.19, spot turns 0.86-1.02 / 1.16-1.39 (overshoot at 2 rad/s); the 10 cm kerb
  at 2 m/s still falls in every check except 10,400; no falls away from kerbs.
* User: revert and resume from 11,700. support_margin back to 8 / 10 cm (weight -1.0); resumed model_11700 into
  `2026-11-26_10-28-51_oneshot_v2` (penalty -0.08 -> -0.015 per step, cap_x starts at 1.0 and must climb back).

## Iteration 12,000 (300 iterations after the revert to 8 / 10 cm)

* Forward cap still at its 1.0 m/s floor; rho 0.41 -> 0.38. Stage falls 0.36 -> 0.33, top-band falls 0.24 -> 0.18,
  both still above the curriculum limits (rho retreats above 0.25, cap expands only below 0.15).
* Speed error in the top band is rising, 0.34 -> 0.55 -> 0.71 m/s at a 1 m/s cap; the cap cannot expand
  while it is that high. Low-speed error 0.115, turn error / command 0.33.
* support_p05 8.0 cm (flat since the revert), front 20 cm; CG inside 8 cm 100 %; kerb success 0.49.
* P2 (0-1 / 1-3 m/s; no 3-5 m/s samples at this cap): speed 0.098 / 0.122 m/s, friction 0.15 / 0.12,
  contact 0.954 / 0.948, force 0.15 / 0.17, CG xy 0.33 cm, height 0.65 cm. Unchanged from 11,600; all pass.
* MuJoCo check at 11,800: flat 5.11 m/s, 10 kg 4.81, uneven 5.10, kerb top speed 4.16, spot turns 1.01,
  sideways 1.06, pushes 1/1, 10 cm kerb at 2 m/s still falls.

## Why training is stuck at a 1 m/s cap (investigated at 12,050)

MuJoCo, flat, no command shaper (instant commands), model_10000 vs model_12000:

| Command | 10,000 | 12,000 |
|---|---|---|
| vx 1.0 | 1.09 m/s | 1.06 m/s |
| vx 4.0 from rest | 4.01 m/s | **-1.36 m/s (drives backwards)** |
| vy 0.4 | 0.40 | 0.43 |
| vy 1.0 | 0.59 sideways | **0.0 sideways, -1.53 m/s backwards** |
| vy +/-1.7 | 0.5 sideways, no fall | **falls in ~1 s** |

* Training shows the same: full-stick lane speed 2.76 m/s (10,000) -> 0.02 (10,500) -> -0.6 to -1.0 m/s (11,900+);
  sideways error / command 0.31 (6,000) -> 0.65 (10,000) -> 1.0 (11,000+); fell_over terminations 0.75 -> 1.7-2.8.
* The break started with the 10 / 12 cm support-margin change (10,100) and has not reversed since the revert
  (learning rate 2.25e-5).
* The goal checks hid it: they go through the deploy shaper (forward ramp 3 m/s^2, |vy| clamped to 0.5), and the
  shaped sprint still reaches 5.1 m/s at 11,800.
* cap_y sits at 2.0 m/s (user limit, 2026-11-23) and has no retreat rule, so untrackable sideways commands stay in
  training whatever the error.

## Resumed from 10,100 (user, 2026-11-26 12:23)

* The 10,100 -> 12,100 branch (runs 04-20-21 and 10-28-51) is moved to `oneshot/discarded/abandoned_10100_branch/`
  (checkpoints, goal checks and event files kept there). Pre-10,100 training history stays in TensorBoard.
* At 10:36 the uncommitted training code had been stashed ("wip before rewriting commit authors") and not restored;
  re-applied it with `git stash apply` (stash entry kept) before resuming. support_margin 8 / 10 cm, XT_NUMBA=1.
* Resumed model_10100 into `2026-11-26_12-23-30_oneshot_v2`: cap_x 4.85, rho 0.85, 11.2 s/iteration.
  cap_ceiling.txt reset 5.50 -> 5.00 (its value at 10,100; the abandoned branch had raised it).

## Turning fixes A + B (user, resumed from 10,300 at 13:05)

* A: `yaw_cap_fixed=True`: the yaw command range stays at +-2 rad/s. The small-turn retreat had held it at the
  0.3 rad/s floor for 6,500-7,900 and 9,500-10,300. Rewards unchanged; the yaw gate still logs its errors.
* B: turn-at-speed lane, 15 % of moving resamples: 3 m/s..cap_x forward + 0.3-0.8 rad/s yaw (limited by 3 / vx),
  leashed, not gated. Before, turns at speed only rode on the dash / skate lanes and scaled with cap_yaw.
* Goal probe: + turn 2 m/s at 1 rad/s (shaped, counts as a fall check); + instant 4 m/s and 1 m/s sideways without
  the shaper (diagnostic, not in falls / roll / gate). New TensorBoard charts for all four.
* Run `2026-11-26_13-05-41_oneshot_v2`; cap_yaw 2.0 from 10,311. cap_x had already backed off 4.85 -> 3.85 during
  10,100-10,311 (watch).

## 11,358: the collapse came back with 8 / 10 cm

* From 10,100 again: speed error at the cap 0.77 -> 2.2 m/s by 10,300, cap_x 4.85 -> 1.0 by 10,700, falls 0.19 ->
  0.46, rho 0.85 -> 0.45, full-stick lane +0.5 -> -0.6 m/s. MuJoCo instant 4 m/s: 0.0 (10,400) -> -0.54 (11,200);
  sideways 1 m/s ratio 0.46 -> 0.15. So the 10 / 12 cm change was not the (only) cause: both branches broke within
  ~200 iterations of resuming model_10100.
* Turning: training yaw error 0.35 -> 0.09 of the command with cap_yaw 2.0; MuJoCo spot 2 rad/s 1.01-1.02,
  2 m/s + 1 rad/s 0.94-0.99; spot 0.5 rad/s 0.60-0.87 and 5 m/s + 0.5 rad/s 0.42-0.55, no better yet.
* Shaped top speed 4.0 -> 5.17 m/s (11,200). Disk at 6 GB free; old goal CSVs gzipped again.
