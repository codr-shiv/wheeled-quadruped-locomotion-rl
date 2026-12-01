# Why the policy does not learn slopes: root-cause analysis (2026-11-30 23:50)

Requested by the user after S4S showed no slope gain: find the causes with evidence before any further plan or
training. Every statement below is measured, or taken from a cited source; hypotheses are labelled as such.

## 0. The symptom
- **S4S** (1500 iterations, slope columns 0→33°, posture relaxation, `slope_hold`, slope friction floor) ended with
  slope falls 57–60/120, the same as S4 (57/120).
- **Selected checkpoint (1000):** 15/288 broad falls vs S4's 9/288.
- **Uphill curriculum:** the slope_up mean row went only 5.34 → 5.64 → 5.78 at 500 / 1000 / 1500 iterations (about
  21–22°).

## 1. Ruled out (with data)
| hypothesis | test | result |
|---|---|---|
| Physics: the robot cannot climb 30° | DC wheel law (14 N·m × (1 − ω/45), damping 0.5, target ≤ 45 rad/s) | wheels alone climb **30° at up to 3.2 m/s** (2.9 with 10 kg); 2.4 N·m per wheel ≪ 14 |
| The policy is pushed to the torque limit | slope probe at 25°, command 2 m/s | wheel torque 1–5 N·m; the policy commands **backward** wheel targets |
| The KL anchor to S4 holds the old behaviour | 400 iterations with vs without the anchor (`branch_s4s_noanchor*`) | uphill row identical: iteration 100: 2.16 / 2.14; 200: 3.88 / 3.95; 400: 5.09 vs 5.83 / 5.90 (noise level) |
| Falls on slopes scare the policy off (−250) | in-training replay (below) | **0 falls / 1000 steps at every slope angle** in training; robots roll back, they do not fall |
| Penalties make climbing expensive | per-term reward on 25–30° uphill vs flat | of the −3.0 /s drop, **~2.2 /s is lost tracking reward**; extra penalties are small (cg_circle −0.19, joint_pos_limits −0.16) |

## 2. Causes (measured)
**Source:** `train/eval/slope_train_probe.py`. It replays S4S model_1500 in its own training state: 4096 robots,
their terrain rows and columns, 20 s.
Data: `logs/branches/analysis/slope_train_S4S_m1500.json`.

**C1. Steep slopes are almost absent from the training data.**
- Share of all robot-steps by local slope angle (terrain-scan plane fit):

  | angle | 0–4° | 4–10° | 10–15° | 15–20° | 20–25° | 25–30° | 30–36° |
  |---|---|---|---|---|---|---|---|
  | share | 80.0 % | 4.4 % | 5.0 % | 5.4 % | 3.5 % | **1.55 %** | **0.15 %** |

- Uphill steps at 25–30° are **0.69 %**, at ≥ 30° **0.04 %**.
- Even robots assigned to a slope column spend **52 % of their time on flat ground**, and only 2.8 % (up) / 4.6 %
  (down) at 25–30°. Three things combine:
  - a 10 m tile has only ~4 m of incline (platform 2 m);
  - the curriculum's success test is "ended > 5 m from spawn" (mjlab `terrain_levels_vel`, the same as legged_gym), so
    a robot that climbs out spends the rest of the 20 s episode on neighbouring flat tiles;
  - the curriculum holds the robots where they climb out about half the time.
- **Reference check (legged_gym source, verified):** `slope = difficulty * 0.4` (max ≈ 22°), 8 m tiles, 3 m platform,
  the same promotion rule. The standard recipe was never meant to reach 30°, and ours stalls at the same ~22°.

**C2. On steep uphill, the tracking reward gives almost no learning signal.**
- In-training uphill achievement (command ~1.8 m/s up the slope):

  | slope | achieved | share of command |
  |---|---|---|
  | 10–15° | 1.13 m/s | 65 % |
  | 15–20° | 0.85 m/s | 47 % |
  | 20–25° | 0.56 m/s | 31 % |
  | 25–30° | 0.31 m/s | 17 % |
  | > 30° | −0.13 m/s | rolls back |

- `track_lin_vel_x_exp` is exp(−err²/0.5²). At the ~1.5 m/s shortfall on 25–30° it is ≈ 6·10⁻⁵, so climbing a little
  faster earns nothing from it.
- Only the linear `track_lin_vel_x_progress` (weight 2, commands > 1 m/s) still pays per m/s gained.
- So the policy improves only via one weak term, on 0.7 % of the data.

**C3. Holding still on a slope is a skill, and the actuator gives no help.**
- The wheels have damping only (0.5 N·m·s/rad, no position gain). At a zero wheel target they creep at τ/kd:
  25° 0.35 m/s (measured 0.40), 30° 0.42 m/s (0.51).
- Holding needs a +4–5 rad/s uphill target lead.
- Standing-on-a-slope data is tiny: "across or still" at 25–30° is 0.19 % of steps.
- `slope_hold` cut the 25° roll-back from 0.40 to 0.24 m/s in S4S, which is the right direction but data-starved like
  C1.

**C4. What the probe's falls mean.**
- In the slope probe (an infinite incline) the robot keeps rolling back, gains speed and tips: those are the 30–33°
  falls.
- On training pyramids it rolls back to the flat platform and never falls.
- Same behaviour, different consequence. The probe is the stricter and correct test (real ramps are longer than 4 m).

## 3. Not yet tested (hypothesis)
**H1. Slope observability.** With the body kept level (`flat_orientation_l2`), body pitch on 25° is only ~6–8°
(probe), similar in size to pitching during fore-aft acceleration on flat ground. The blind policy may confuse the two
and fail to apply the needed wheel lead.
- **Test:** compare the actor's gravity / joint inputs on 25° vs accelerating on flat. This is cheap, but it only
  matters if the fixes for C1–C3 are not enough.

## 4. Fixes, each tied to a cause, each with a pass / fail test before any long run
| fix | cause | what changes (config, S4S stage only) | expected, measurable effect |
|---|---|---|---|
| **F1. Steep-slope exposure** | C1 | slope columns: part of the robots (e.g. 50 %) get a **uniform random row** each episode instead of the curriculum's row, so 25–33° is sampled at a fixed rate. Safe: no falls on training slopes (C4), they roll back. The rest keep the curriculum. | share of steps ≥ 25° goes from 1.7 % to ≥ 8 %; uphill ≥ 25° from 0.7 % to ≥ 3 % (measured with the same replay probe) |
| **F2. Dense uphill signal** | C2 | on detected slopes only: the x-tracking kernel widened in proportion to the slope (std 0.5 → 0.5·(1 + k·sinθ)), so a 1 m/s shortfall still pays (the "add-on 5" of the plan, now with a measured reason) | in-training uphill achievement at 20–25° above 31 % and at 25–30° above 17 % after 400 iterations |
| **F3. Standing-on-slope data** | C3 | slope columns: more zero-command episodes (standing share 15 % → 30 %, slope columns only) | hold roll-back at 25° (probe) below 0.24 m/s, trending to < 0.05 |

**Validation before any long run.** Two 400-iteration runs from S4, using the orchestrator's own environment via
`launch_screen.py`:
- **A = F1 + F3** (data only);
- **B = F1 + F2 + F3** (data + signal).

Each is judged on the numbers in the table, plus the slope probe and a 72-run broad screen (no worse than S4). A fix
that does not move its number is dropped. Only fixes that pass go into the full slope stage.

## 5. What this does not solve
- Uphill above ~3.2 m/s needs leg stroking, which slips on slopes. The slope targets are about 1–4.19 m/s commands;
  climbing at top speed is a later question (S4V).
- H1 (observability) is open: if F1–F3 move their numbers but the 30° targets still fail, test H1 next.

## 6. Validation of F1-F3 (2026-12-01 00:35): FAILED, and the reason (measured)
400 it from S4 each; in-training replay (same probe as section 2) vs the no-fix control (S4S model_400):

| run | steps >= 25 deg | uphill >= 25 deg | uphill achieved/cmd 20-25 / 25-30 deg | still on 25-30 deg (v uphill) |
|---|---|---|---|---|
| control S4S m400 | 1.44 % | 0.54 % | 27 % / 10 % | -0.34 m/s |
| A = F1 + F3 | 1.25 % | 0.53 % | 25 % / 7 % | -0.46 |
| B = F1 + F2 + F3 | 1.42 % | 0.63 % | 24 % / 7 % | -0.47 |
(S4S final m1500: 1.70 % / 0.73 % / 30 % / 16 % / -0.38.)
F1 fail (exposure did not rise), F2 fail (no achievement gain), F3 fail (hold not better).

WHY F1 could not work (new, measured): F1 did place robots on steep tiles (slope_up rows 7-9: 162 robots vs ~60), yet
those robots spend 62 % of their time on < 4 deg and 0 % on > 30 deg. The tile is not the problem: mjlab's pyramid
(`height_max * xx * yy`, product of two tents, top / bottom clipped at the platform corner) has ~51 % of its area at
>= 25 deg at nominal 33 deg and only ~7 % flat. The robots START on the flat bottom (tile origin) and cannot climb out,
so steep-uphill experience exists only for robots that can already climb it: a chicken-and-egg lock. The curriculum's
~22 deg stall is the same lock. => C1 refined: the training never puts a robot ON a steep incline unless it climbed
there; fixes that reshuffle tiles / rewards cannot help. Data must start ON the incline.

## 7. Spawn on the incline (2026-12-01 ~01:00): built and verified, NOT sufficient
Built: `deploy_terms.pyramid_height_grad` (exact surface of mjlab's pyramid; matches a pixel-exact copy of the generator
to within its 5 mm rounding at 15-33 deg, up and inverted), `spawn_on_slope` (reset event: a share of slope-column
robots start at a random point of their tile, body tilted to the local normal, random heading),
`terrain_levels_incline_aware` (their curriculum level is frozen for that episode); config `slope.incline_spawn`
(default 0). Tests pass.

In-sim check (replay probe, no training), steps >= 25 deg / uphill >= 25 deg / still >= 25 deg:

| terrain state | no spawn | spawn 50 % |
|---|---|---|
| S4S m1500 (curriculum rows ~5-6) | 1.70 / 0.73 / - % | 1.74 / 0.81 / 0.37 % |
| fixA m399 (F1 random rows) | 1.29 / 0.57 / 0.14 % | 1.51 / 0.65 / 0.38 % |

Spawned robots land cleanly (max 0.05 falls / 1000 steps). Exposure barely rises: a pyramid face is <= ~4 m long, so a
robot started on it leaves the incline within ~1-3 s (driving off, or rolling back to the bottom) and spends the rest
of the 20 s episode on flat ground. **Root cause, final form: the training slopes are too SHORT** to hold a robot on a
steep incline for more than a moment, whatever the start, rows or rewards. (Obstacle screens of the validation runs:
control 8/72, A 0/72, B 9/72: no harm, no gain.)

## 8. What can give sustained steep-slope experience (analysis, not built)
- **Tilted gravity ("infinite incline")**, per robot per episode, on flat tiles: physically identical to an endless
  ramp of angle theta (rigid-body rotation; it is exactly what our slope probe uses, and the probe reproduces the
  review's failures). Exposure is set directly (e.g. 30 % of robots at theta ~ U(0, 33 deg)).
  Feasibility found:
  - mujoco_warp's `opt.gravity` is a batched array (`array("*", vec3)`);
  - mjlab keeps the robot's gravity direction PER ENVIRONMENT (`EntityData.gravity_vec_w`, nworld x 3), and the
    policy's projected-gravity input, fall termination and orientation rewards all read it.

  Needed:
  - expand `opt.gravity` per world (mjlab's DR mechanism handles only top-level fields: manual tile + graph re-capture);
  - set `gravity_vec_w` per env with it;
  - slope gate / friction floor from the gravity tilt instead of the terrain plane fit.

  Risk: touches simulator internals, so a feasibility test (no training) comes first: per-world gravity really changes
  the physics per robot, the observation reads the tilt, and the probe's 25 deg roll-back (0.40 m/s) is reproduced
  inside the training env.
- Long-ramp terrain (tile-sized single inclines): cliffs between tiles at 33 deg (a 10 m ramp rises 6.5 m) make it
  impractical in the tile grid.

## 9. CORRECTION (2026-12-01 ~01:40): the slope probe was blind -- all earlier slope-probe numbers are invalid
The slope probe tilts gravity, but the CPU rollouts (`scripts/eval_policy_dhav1w.py` used by `deploy_audit.py`, and
`scripts/sim2sim_mujoco_dhav1w.py`) computed the policy's projected-gravity input as `rot.T @ (0, 0, -1)`: on a tilted-
gravity "slope" the policy saw LEVEL ground. A real IMU measures true gravity. Fixed (both files): the gravity
direction is `model.opt.gravity` normalised -- exactly (0, 0, -1) on flat ground, so every flat / Terrain.py / audit
number is unchanged; the vendored Terrain.py (real terrain, never tilts gravity) is correct and untouched.
Found by the tilted-gravity feasibility test (train/eval/tilted_gravity_feasibility.py): per-robot gravity works in
mujoco_warp (opt.gravity[worldid]); the policy's gravity input shows the tilt; S4 HOLDS 25 deg in training (creeps
uphill ~0.45 m/s) while the old probe said it rolled back 0.40 -- the old probe hid the slope.

Corrected slope battery (logs/branches/slope/v2/), falls / self-contact scenarios / 7.1 targets:
| policy | falls | selfc | targets |
|---|---|---|---|
| S4 model_1500 (final.pt) | 23/118 | 28 | 5/9 |
| S4S model_1000 (selected) | 27/120 | 23 | 5/9 |
| S4S ctrl m400 | 28/120 | 32 | 5/9 |
| fix A m399 | 34/120 | 34 | 3/9 |
| fix B m399 | 28/120 | 16 | 5/9 |
What the corrected numbers say:
- 15-20 deg: all policies fine (0 falls, hold 0, climb at command).
- 25 deg: S4 climbs 1-2 m/s but slides back at cmd 3; S4S climbs at cmd 3 (1.85 m/s). DOWNHILL: S4 cannot brake
  (cmd 1 -> 4.47 m/s); S4S tracks downhill commands (0.65 / 1.72 / 2.77 / 3.94 for 1 / 2 / 3 / 4.19) -> S4S DID learn
  slope speed control the old probe could not see.
- >= 30 deg: every policy fails uphill (all speeds), runs away downhill, rolls back holding (S4S 3.8 m/s; S4 0.11).
- Traverse (forward across the slope, 2 m/s): drifts downhill 1-1.6 m/s at 25 deg (review: lateral slide).
- Uphill at cmd 4.19 on >= 25 deg: above the wheels-only envelope (~3.3 m/s at 25 deg) -> fails everywhere (physics).
Consequences: the S4S gates' slope scores and selection used the blind probe (selection still chose m1000; its 96-seed
broad result 15/288 vs S4 9/288 is not significantly worse, Wilson CIs overlap). F1-F3 conclusions about the probe are
void; their in-training replay conclusions (short slopes, curriculum at ~22 deg) stand. Remaining real gaps: >= 30 deg
(curriculum never trains there: short pyramid faces), traverse drift, uphill above the wheel envelope (physics).
Tilted-gravity training is physically feasible (per-world gravity verified); its 30 deg hold in the training env
(slides 2 m/s) still disagrees with the corrected probe (0.12 m/s) -- unexplained, must be resolved before using it.

## 10. User findings (2026-12-01 ~01:50) checked against data, and the resulting design
**(a) Forward creep at zero command on flat ground (user, MuJoCo GUI): confirmed, pre-existing, made worse by S4S.**
Flat audit `stand_10kg`, check "no drift at zero command" (threshold 0.05 m/s, Lee et al. 2405.01792):
S4 0.078 m/s FAIL, S4S m500 0.094, S4S m1000 0.144 FAIL; S4S also fails yaw drift while driving (onset / fwd_2:
0.064 / 0.063 rad/s vs S4 0.023 / 0.036). Cause (reward code): at zero command only the x-tracking kernel (std 0.5)
resists motion -- 0.08 m/s drift costs ~2.5 % of it; `stand_still` penalises leg posture, not wheel / body motion;
`slope_hold` penalises motion only on detected slopes, so the "push the wheels forward while standing" habit it
teaches (needed to hold on a slope) leaks to flat ground.
**(b) 25 deg ascent works up to ~3 m/s, fails once the gait (leg stroke) starts (user GUI)**: matches the corrected probe
(S4S at 25 deg: 1.51 / 2.02 / 1.85 m/s at cmd 1 / 2 / 3, falls at 4.19) and physics (wheels-only limit ~3.3 m/s at 25 deg).
**(c) Training slopes are too short (user)**: matches section 7 (robots leave a <= 4 m face in 1-3 s; 0 falls ON the
training slopes -- the probe's falls are on an infinite incline).
**Scope (user): train slopes up to 25 deg only.**

Design (proposed, not built):
1. Tilted gravity per robot = sustained incline, 0-25 deg, random direction, for a share of robots each episode
   (feasibility verified: per-world gravity in mujoco_warp; policy's gravity input follows it; S4 at 25 deg holds /
   creeps uphill ~0.45-0.5 m/s both in the training env and the corrected probe -> they agree at <= 25 deg). Replaces the
   short pyramids (remove the slope columns: S4's terrain mix back).
2. Replace the gated `slope_hold` with ONE ungated zero-command term: |base velocity| (and yaw rate) when the command is
   zero, everywhere -- fixes the flat-ground drift that already fails the audit AND gives the hold on slopes from the
   same rule, so no flat-vs-slope habit can leak.
3. Slope gate (posture relaxation, slope-normal vertical velocity, friction floor >= tan(theta) + 0.1) computed from the
   tilt of gravity relative to the ground normal, so it fires on tilted-gravity slopes.
4. Judge with the corrected probe (<= 25 deg rows; uphill 1-3 m/s, downhill, hold, traverse, 0 / 10 kg), the flat audit
   drift checks (must pass 0.05 m/s), and 72 / 288 broad runs (no worse than S4). Short validation run first.

## 11. Correction to 10(a): the zero-command drift is NOT caused by the slope terms (measured 2026-12-01 ~02:10)
User asked why it drifts on flat ground if the slope terms were gated. Tests:
- Standing on flat and small tilts (+-2/5/8 deg, facing up or down; train/eval/tilted_gravity_feasibility.py,
  XT_TILTS): S4 and S4S both drive FORWARD in their own frame whichever way the slope tilts (S4 ~0.03-0.09 m/s,
  S4S ~0.12-0.17 m/s on flat). A learned "push uphill to hold" would push backward when facing downhill: it does not.
- Flat audit drift (stand_10kg): S4 0.078; screen CTRL (NO slope reward changes) 0.075; CORE05 0.066; CORE08 0.067;
  CORECG 0.075 (all 400 it); S4S stage 0.086 / 0.094 / 0.144 at 400 / 500 / 1000 it; fix A 0.045, fix B 0.103.
  -> at equal training length, runs with and without the slope terms drift the same; the drift grows with training
  length (S4S 400 -> 1000 it) and varies +-0.03 between runs.
Cause: a forward bias in the policy's own frame that ALREADY fails the audit in S4 (0.078 > 0.05) and that no reward
term holds down -- at zero command only the x-tracking kernel (std 0.5) resists it (0.08 m/s costs ~2.5 % of that term),
`stand_still` penalises leg posture only. An unpenalised output wanders with further training (S4S: 0.086 -> 0.144).
(Likely origin, not proven: the forward-heavy command range -1.5..4.19 m/s.) Fix stays as proposed in 10, now with the
right reason: an explicit zero-command body-velocity / yaw-rate penalty on all terrain.

## 12. S4T validation (tilted gravity <= 25 deg + stand_hold w 3; 400 it from S4S m1000) -- 2026-12-01 02:35
Corrected slope battery 15 / 20 / 25 deg, 0 / 10 kg (72 scenarios): **T30 0 falls, 0 self-contacts, targets 7/7;
T50 0 / 0 / 7/7** (S4S m1000 on the same rows: 2 falls, 1 self-contact). Uphill at 25 deg, cmd 4.19 (gait): S4S fell;
T30 / T50 climb slowly (0.44-0.54 m/s) without falling. Downhill tracks the command. Holds (roll-back 0).
NOT improved: traverse (forward across the slope at 2 m/s) still drifts downhill ~1.5-1.7 m/s at 15-25 deg (S4S the same).
Broad 72: T30 3/72 (cruise 3.96), T50 6/72 (3.90) -- no regression vs S4 (5/72). Audit 271 / 278 of 307.
**FAILED: flat drift at zero command: T30 0.117, T50 0.121 m/s** (S4S 0.144, S4 0.078, limit 0.05); idle-axis vx drift
checks fail in the lateral / yaw scenarios too. Cause (measured, stand_10kg rollout): the policy commands a constant
forward WHEEL target at zero command with the legs still: S4 +2.98, S4S +3.80, T30 +3.46 rad/s (wheel speed +0.9 / +1.7 /
+1.4). stand_hold (w 3) lowered S4S's drift only 0.144 -> 0.117 in 400 it.

## 13. stand_wheel validation (zero command => zero wheel target; 400 it from S4S m1000, share 0.3) -- 2026-12-01 03:40
Flat drift (audit stand_10kg, limit 0.05): **W1 (w 0.1) 0.113, W3 (w 0.3) 0.093 -- still FAIL** (T30 0.117).
Wheel target at zero command, deploy CPU: W1 +3.42, W3 +3.19 rad/s (T30 +3.46). Training env (GPU, flat, all robots
standing): S4 +2.43 (vx 0.069), S4S +3.62 (0.125), W3 +3.35 (0.126) => the bias is a learned behaviour present in
the training sim itself, not a sim2sim gap. stand_wheel is already W3's largest penalty (-0.36 vs stand_still -0.21,
stand_hold -0.16, x tracking +1.07) on 15 % standing envs, yet the output barely moves in 400 it. Suspect (not yet
proven): the KL anchor (beta 0.1) to S4S m1000, which itself carries the +3.6 bias, holds the wheel output in place.

## 14. Was the zero-command drift already in S4? YES (verified 2026-12-01 04:05)
- S4 selected model_1500 (sha256 ff3164e1...) is byte-identical to the original run file e2e_S4_r1/model_1500.pt and to the
  copy committed in 44c992e (2026-11-30 10:25); its params/env.yaml contains no stand_hold / slope_hold / slope term.
  The first hold term (slope_hold, S4S) entered training at 2026-11-30 21:36.
- The pipeline's own S4 gate audit, written 2026-11-30 02:51, already failed it: stand_10kg drift 0.0779 m/s (limit 0.05);
  model_1000 (02:33) 0.0528; S1 model_500 (2026-11-29 16:44) 0.0588.
- Re-measured now (export + audit stand_10kg, xterra2026 law), selected checkpoint per stage:
  S0 vx +0.001 (wheel target +1.28 rad/s, wheels do not turn) | S1 +0.059 (+2.72) | S2 +0.012 (+2.13) | S3 +0.043 (+2.54) |
  S4 +0.079 (+2.98) | S4S +0.144 (+3.80). Training sim, S4: +2.43 rad/s, vx 0.069.
=> A forward wheel-target bias at zero command exists from S0 on and grows through the speed / forces stages; it moves the
robot from S1 on. The slope hold terms did not create it; S4S (+3.80) made it larger.

## 15. Anchor-vs-weight test and why reward penalties cannot remove the bias -- 2026-12-01 04:35
Zero-command drift (limit 0.05) / wheel target: A0 (no anchor, w 0.3) 0.096 / +3.20; W10 (anchor, w 1.0) 0.111 / +3.38.
=> Neither the anchor nor the weight is the cause (W3 with anchor, w 0.3: 0.093 / +3.19). Slopes <= 25 deg: 0 falls / 0
self-contacts for all (T30, W1, W3, A0, W10). Broad 72: T30 3, W1 10, W3 4, A0 7, W10 9 (S4 5).
Measured reason: exploration noise. Wheel action std after 400 it: 3.85-4.0, x action scale 5.0 => ~19-20 rad/s sampled
noise on each wheel target vs a 3.4 rad/s mean bias. Every reward that sees the sampled target or the motion it causes
is dominated by the noise: E|N(mu, 19)| changes by ~2 % between mu = 0 and 3.4, so the gradient toward mu = 0 is tiny.
Low std alone does not remove the bias either: conv2 (S4, std 0.25, 1000 it, no zero-command term) +3.01 rad/s, 0.081 m/s.
Candidate (not built): an auxiliary loss on the actor's MEAN wheel output for zero-command samples (std-independent,
same mechanism as the KL anchor in AnchoredPPO), or the zero-command reward applied during the std-convergence step.


## 16. Wheel lock in final.pt (user decision 2026-12-01) -- evaluation
`scripts/export_deploy.py --wheel-lock` (`WheelLockPolicy`): newest command |vx|,|vy|,|wz| < 0.05 AND every wheel
slower than 2 rad/s -> the 4 wheel actions are 0 (velocity target 0: the loop brakes the wheel); otherwise the output is
unchanged (asserted at export, `tests/test_wheel_lock.py`). Same seeds, lock off -> on (logs/branches/screens/eval/wheel_lock):
- zero-command drift (stand_10kg): S4 0.078 -> PASS, T30 0.117 -> PASS.
- broad 72: S4 5 -> 3 falls, T30 3 -> 1. Every run differs because every Terrain.py scenario starts with 1 s at zero
  command (the lock correctly holds the robot) and the different start then diverges; the screen itself is
  deterministic (3 seeds re-run: identical).
- audit: no check lost except one joint-acceleration failure that moved from lat_+0.5 to lat_-0.5 (T30; noise).
- slope battery: T30 identical (0 falls, 0 self-contacts); S4 one more fall (slope25_up_3_0kg).
Adopted (A1 criteria met); wired into every pipeline export via `export.wheel_lock` in configs/pipeline.yaml.

## 17. Yaw tracking and zero-command hold on slopes (deploy_audit --slope-yaw, 2026-12-01 ~07:30)
New scenario set `slope_yaw_battery` (0 / 15 / 20 / 25 deg, 0 / 10 kg): spin in place wz +-1 / +-0.5, a 3 m/s turn at
wz 0.8 starting uphill / across, zero-command hold facing up / down / across; new metric `hold_speed_mps` (any
movement; the gates' `rollback_mps` counted only rolling back and missed uphill creep). Exports with the wheel lock.
Results in logs/branches/screens/eval/slope_yaw/{S4,S4S,S4T_g1000}. S4T gate 1000 (0 falls in the set; S4 4, S4S 2):
- hold, 0 / 10 kg: flat 0.00; facing uphill 0.46-0.66 m/s (drives uphill); facing downhill 0.03-0.40 (drives
  downhill); across 0.00. The policy's forward wheel push turns the wheels faster than the lock's 2 rad/s threshold
  whenever gravity has a component along the wheels, so the lock never engages.
- yaw, measured / commanded: spin +-1: flat 1.01-1.06, 25 deg 0.84-0.86. Spin +-0.5: flat 0.78-1.03, slopes 0.64-0.88.
  **Turning while driving (3 m/s, wz 0.8): flat 0.72-0.75 (weak even on flat), uphill 0.47-0.68, across the slope at
  20-25 deg 0.01-0.12 (0 kg; 0.88 at 25 deg with 10 kg).** S4 / S4S are similar or worse (S4: 0.03 across at 25 deg).
- Training already gives tilted robots the same yaw commands (+-1.5 rad/s, 50 % heading control) and the same reward
  (track_ang_vel_z_exp, std 0.5, weight 3). With std 0.5 a 0.2 rad/s error still earns 85 % of the reward, so
  under-turning while driving costs little; nothing in the gates measured yaw on slopes.

## 18. Holding still on a slope cannot come from the wheel lock (measured 2026-12-01 ~07:45)
S4T m1000, hold at zero command (`hold_speed_mps`, any movement), facing up / down, 0 / 10 kg:
- lock w_eps 2 (current): 15-25 deg 0.03-0.66 m/s (the policy's forward push turns the wheels faster than 2 rad/s,
  so the lock never engages).
- lock w_eps 8 (engages): 25 deg 0.24-0.42 m/s, now sliding DOWNHILL whichever way the robot faces.
  Cause: the wheel velocity loop's gain is 0.5 N m s/rad (`damping` 0.5, constants), so a zero target brakes with
  0.5 * w only and the robot must slide ~0.3 m/s for that torque to balance gravity on 25 deg.
- brake gain (locked target = -k * wheel speed, `--lock-brake-k`): k 5 and k 10 both leave ~0.13 m/s. Trace (k 5, 25 deg
  uphill): the front wheels slip forward at +2.6 rad/s against a saturated -10 target while the body slides back,
  and every 1-2 s all four targets flip between +10 and -10: with the 20-40 ms observation delay the feedback through
  the policy loop oscillates instead of settling. k 10 is no better than k 5.
=> With the fixed PD gains (rule: no PD changes) a hold on a slope needs the POLICY to output the holding wheel
target itself. The wrapper can only remove the flat-ground creep. `brake_k` stays 0 (off). Open item for the user.
**Adopted 2026-12-01 ~08:15: `export.wheel_lock.w_eps` 2 -> 8 rad/s** (brake_k 0). S4T m1000, lock 8 vs lock 2:
broad 72 identical (6/72, same runs), slope battery 0/72 falls, 0 self-contacts, audit failed-check list identical
(fwd_1mps re-run alone: 20/20; its first run hit the deploy_audit scene-file race), zero-command hold on slopes
halved (25 deg 0.48 -> 0.28 m/s facing up, 0 kg), flat 0.00 unchanged.

## 19. S4T re-run (yaw_track std 0.25 / weight 4.5) winner m1500: turning test (2026-12-01 10:35)
Selected m1500: broad 16/288 (first S4T 23/288, S4 9/288), slopes 0 falls / 0 self-contacts, check PASS.
Slope yaw set vs the first S4T m1000 (ratio measured / commanded):
- spin in place: clearly better on slopes (25 deg +-1: 0.97 vs 0.85; +-0.5: 0.97 vs 0.74 at 0 kg).
- turning while driving 3 m/s: flat 0.76-0.85 (was 0.72-0.75); uphill 0.39-0.67 (was 0.47-0.68);
  **across the slope at 25 deg: 0.00 (was 0.01 / 0.88)**: still cannot turn while crossing a steep slope.
- hold (lock w_eps 8): slides 0.09-0.49 m/s on 15-25 deg (downhill), flat 0.
=> The tighter yaw reward fixed turning in place, not turning while driving on slopes. Open item for the user.
S4V baseline on m1500 (cap 6.5): flat speed at cmd 5.0 / 5.5 / 6.0 / 6.5: 5.04 / 4.73 / 2.85 / 1.38 m/s (0 kg),
4.88 / 3.80 / 1.79 / 1.02 (10 kg): it collapses above its 4.19 training cap; ww_probe 8 same-side wheel contacts;
broad 2/72.

## 20. S4V result (2026-12-01 15:00): selected m3000, REJECTED vs S4T on same-side wheel contacts
Selection (speed rule): m3000 7/288 falls, 4.70 m/s at cmd 6.0 (mean 0 / 10 kg); m2000 7/288, 4.68; m1000 22/288, 4.66.
Acceptance (`s4v_accepts`): falls 7/288 vs S4T 16/288 (better), slopes 0 / 0, gap 5 cm, top speed above S4T -- but
ww_probe same-side wheel contacts 18 vs 7 (limit 7 + 2 sqrt(8) + 2 = 14.7) -> REJECTED. Fair comparison: same commanded
exposure (~450k robot-steps at cmd 4-6.5 each), contacts at the same command (~4.44, ACS) and body speed (3-4.4 m/s);
falls within 1 s of a contact: 2 / 18 (S4V) vs 2 / 7 (S4T). The faster, more leg-driven stride brings the same-side
wheels together more often. Per the rule S4T m1500 stays the pipeline result; overriding is the user's decision.
**User decision ~15:05: "Accept S4V anyway".** Recorded as `accept_override` on the S4V stage in configs/pipeline.yaml
(apply_accept logs "ACCEPTED ... BY USER OVERRIDE" and keeps the failed rule in state as `accept_rule_failed`), so a
fresh run reproduces the decision. S4V m3000 is the accepted result of the chain. Known cost: same-side wheel contacts
18 vs 7 in ww_probe (organisers' no-self-collision gate); candidate fix in fine-tuning (4 cm same-side floor on).
