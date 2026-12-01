# Slope stage (S4S) and speed stage (S4V) plan, warm start from S4

Written 2026-11-30 ~19:50 from the user's decisions. Nothing here is built or running yet: building needs the
user's go, and training needs a separate go.

## 1. Why
- The organisers' review (Aerofreak, 30 Nov 16:27, policy = branch I model_500) found:
  - **Fall:** the one fall plus self-contact was on the 25° ramp at vx 5.5: tipped to 140°; calf hit hip on the
    right legs, front-right thigh hit the trunk.
  - **Speed loss:** 15° vx 5.5 delivered only 2.45 m/s.
  - **Creep:** standing on 25°, it crept back at 0.25 m/s.
  - **Slide:** 25° vy +1 slid back at 0.66 m/s.
  - **Their asks:** tip control at top speed on the ramp; lateral traverse on slopes.
- Our training has **no slopes**. The pipeline terrain is flat + rough ≤ 10 cm + boxes (S4 grid, 10 m tiles,
  6 columns: flat 0.1, rough 0.2, boxes 4 × 0.175). Our gates don't test slopes either.

## 2. User decisions (19:45)
| | decision |
|---|---|
| A | **New stage after S4.** Warm start from `logs/pipeline/S4/selected/model_1500.pt` with curriculum carry; S4's forces and randomisation stay. |
| B | **Mix** slopes with all existing terrain, so nothing is forgotten. **No stairs; no obstacles on slopes**: pure slopes only. |
| C | Relax the posture penalties that block anti-tipping postures **only when the robot is on a slope**. |
| D | Uphill speed may be somewhat compromised. Anti-tipping gets maximum priority; whatever works against it is relaxed only on slopes. The robot **must hold its position** on a slope ("reverse torque" on the wheels). |
| E | Friction tied to the slope angle **and** the 10 kg payload on slopes. |
| – | **No change to the critic or actor input dimensions** (warm start). Slope information comes from the IMU or existing data. |

## 3. Physics (measured on `dhav1w.xml`, FK at stance)
- **Tipping angles at nominal stance.** COM 0.354 m above ground, 0.260 m to the front axle, 0.277 m to the rear
  axle, half track 0.198 m. The robot tips statically at:
  - **sideways 29.1°**;
  - nose-down 36.2°;
  - backwards 38.0°.

  With 10 kg at +14 cm the COM is ~0.42 m and the sideways tip angle is ~25°. So 30° traverse needs a posture
  change.
- **Ways to raise the sideways tip angle (stance stays at its height):**
  - Keep the body level with gravity on the slope. The uphill legs shorten and the downhill legs extend, which
    moves the COM uphill over the wheels.
  - Spread the hips. The hip range is ±0.84 rad. Roughly 0.15 rad of abduction (≈ +5 cm half track) lifts the
    sideways tip angle to about 35°; this will be verified with FK when building.
- **Traction.** Holding or climbing needs friction ≥ tan θ: 0.27 at 15°, 0.47 at 25°, **0.58 at 30°**. Training
  friction goes down to 0.15.
- **Holding still: the cause of the creep.** The wheels are velocity-controlled with damping 0.5 N·m·s/rad and no
  position gain.
  - Holding needs 2.4 N·m per wheel at 30° (3.5 with 10 kg).
  - With a zero wheel-speed command, that torque only appears once the wheel already rolls back at 4.8–7 rad/s,
    i.e. **0.4–0.6 m/s of creep**. That matches the review's 0.25 m/s creep and 0.66 m/s slide.
  - **Fix within the rules** (no PD gain or I/O change): the policy commands a wheel-speed target *uphill* of the
    actual speed, by about τ/kd ≈ 5–7 rad/s, i.e. an action of about 1–1.4 at scale 5. Velocity stays 0 while the
    PD produces the holding torque. That is the "reverse torque". It is learned through a hold reward (5.4).
- **Motor torque is not limiting.** 2.4–3.5 N·m per wheel is well inside 14 N·m.

## 4. Slope detection (used by rewards only; no network input changes)
- **The policy (actor)** keeps its 360 inputs. It senses the slope from what it already reads: IMU gravity
  direction, joint angles, wheel-speed history. **The critic** keeps its 414 inputs, which already include the
  terrain height scan. No dimension changes, so the S4 warm start works.
- **Reward gating** uses ground truth from the existing terrain ray scan.
  - The scan is a 1.6 × 1.0 m grid at 0.1 m, about 187 rays under the base.
  - A least-squares plane fit gives the slope angle θ and the uphill direction.
  - A plane-fit residual threshold rejects box edges and rough ground.
  - Smooth gate: `on_slope = clamp((θ − 4°) / (8° − 4°), 0, 1)`.
- **Why not gate on the IMU:** the IMU measures *body* tilt, which the policy controls. If rewards keyed off body
  tilt, the policy could tilt on flat ground to switch penalties off. Rewards may use privileged data because they
  are not network inputs.
- The terrain generator also knows each robot's tile (slope column and row). That serves as a second check and
  drives the friction coupling (6.1).

## 5. Reward changes: minimal set (user 20:20: "do not over-engineer the rewards; find the sweet spot")
Every existing term stays as it is unless a measured problem needs a change. On flat ground, rough ground and boxes,
nothing changes. On slopes there are three changes, one of them a new term:

| change | what | why it is needed (measured / physical) |
|---|---|---|
| 1. **posture terms relaxed on slopes** | `joint_pos_penalty`, `joint_mirror`, the `stand_still` posture term, `joint_deviation_hip`, all × (1 − r·on_slope), one factor r | anti-tipping needs uneven leg lengths (level body over a slope) and some hip spread (29° sideways tip at stance); these terms pull back to the flat-ground default pose |
| 2. **`lin_vel_z_l2` measured along the slope normal on slopes** | same term and weight, different axis on slopes | body-frame vertical speed with a level body on a slope is v·sinθ: −8 per second at 4 m/s on 30°, i.e. it punishes climbing itself |
| 3. **new `slope_hold`** (the only new term) | on a slope with a zero command: penalty on world-frame horizontal base speed (capped) | the wheels creep 0.4–0.6 m/s at a zero wheel-speed target (damping 0.5, no position gain); holding needs the policy to command the "reverse torque" (section 3) |

**Left unchanged, with the reason:**
- `flat_orientation_l2`: it already keeps the body level, which is the anti-tipping posture.
- The horizontal CG guard: it already uses gravity's projection, the true tipping measure.
- `self_clearance`, `undesired_contacts`, the self-collision termination and `base_height` (stance rule): they already
  guard the self-contacts and the stance.
- Speed tracking: the user accepts slower uphill; a lost-speed penalty uphill is the price, not a bug.

Only **two numbers** to tune, in a `slope:` block of `configs/pipeline.yaml`:
- **r**, the posture relaxation (screen 0.5 / 0.8);
- the **`slope_hold` weight**.

If the screen shows tipping or self-contact that these do not cover, the next candidate is a stronger CG guard on
slopes, added only then.

## 6. Terrain and randomisation
1. **Grid.** 10 m tiles, 10 columns × 10 rows (curriculum rows):
   - flat 1, rough 1, boxes 4 (the same 4 box columns as S4);
   - **slope-up 2 + slope-down 2**: mjlab `HfPyramidSlopedTerrainCfg` and the `inverted=True` variant, smooth
     (no noise, no obstacles), platform 2 m;
   - slope angle by row: 0° → **33°** (3° margin over the 30° goal); the tile's slope reaches 33° only on the top row.

   Slopes are 40 % of robots and boxes 40 % (S4: 70 %), with the KL anchor to S4 protecting box skills.
   - Pyramid faces give uphill, downhill and sideways crossings from the random heading commands (vy ±1,
     yaw ±1.5), so lateral traverse is trained without a special terrain.
   - 10 m tiles give ramps about 4 m long. At 4.19 m/s that is ~1 s on the incline: enough for tip control at the
     cap. Long ramps (24 m tiles) are an option if the probe shows run-in problems.
2. **Terrain-level carry.** Keep the rows the robots reached on the 6 existing columns and start the new slope
   columns at row 0. This is a small mapping in `runner._restore_terrain`; today a changed grid drops all levels.
3. **Friction tied to slope (E).** On slope tiles, each wheel's friction is sampled from
   `[max(lo, tan θ_tile + 0.1), hi]`. Elsewhere it stays at 0.15–1.6. No robot gets an impossible slope.
4. **Payload on slopes (E).** The existing payload randomisation (−1..+12 kg, corner lane) stays on for every
   terrain, slopes included.
5. **Forces / motor / sensor randomisation:** S4's ranges, frozen as carried.

## 7. Procedure
1. **Slope probe first (no training), `train/eval/slope_probe.py`, on S4 `model_1500`.** Fixed-angle pyramid slopes
   15 / 20 / 25 / 30 / 33°:
   - **scenarios:** uphill and downhill at 1 / 2 / 3 / 4.19 m/s; standstill hold 10 s; lateral vy ±1; yaw ±1.5;
     each at 0 and 10 kg;
   - **metrics:** falls (70° tilt / trunk contact), self-contacts, min self-clearance, roll-back speed and distance
     while holding, tracking error, tip margin (CG projection distance inside the wheel rectangle).

   This gives the baseline and proves the probe works. About 1 h to build and run.
2. **Build stage S4S** (sections 4–6): task `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4S` = S4 env + slope terrain, gate,
   reward changes, hold term, friction coupling. Then tests, a 5-iteration smoke run, and a check that the plane fit
   reads 0° on flat ground and the right angle on each row.
3. **Screen: 400 iterations each, 2 at a time (two pairs, ~1 h)**, judged on the slope probe and a 72-run broad
   screen against the targets in 7.1:
   - **CTRL-S:** slope terrain plus friction / payload only, no reward changes (shows what terrain alone gives);
   - **CORE-0.5:** section 5 with r 0.5 and the mid `slope_hold` weight;
   - **CORE-0.8:** r 0.8, same `slope_hold`;
   - **CORE+CG:** the better r, plus the horizontal CG guard ×2 on slopes only (add-on 1 in 7.2), screened now
     because the review's one fall was tipping at top speed on a 25° ramp.

   Pick the lightest candidate that meets 7.1; confirm with **288 broad runs** (must stay near S4's 9/288) plus the
   full slope probe. If none meets 7.1, apply the matching add-on from 7.2 and screen once more (400 it).
### 7.1 Targets (what "desired results" means, fixed before training)
| | target | measured by |
|---|---|---|
| slopes up to 30°, 0 kg | 0 falls, 0 self-contacts up / down at 1–4.19 m/s and lateral vy ±1 | slope probe |
| slopes up to 25°, 10 kg corner payload | 0 falls, 0 self-contacts | slope probe |
| standstill hold, 25° and 30° | roll-back < 0.05 m/s (review: 0.25) and < 10 cm in 10 s | slope probe |
| flat / rough / boxes | falls not significantly worse than S4 (9/288, Wilson), cruise ≥ S4 − 5 % | 288 broad runs |
| tracking on flat | not worse than S4 beyond 0.03 | track probe |
| deployability audit | no check lost vs S4 (self-contact, smoothness, clearance) | audit |

### 7.2 Add-ons, each tied to a specific failure, used only if the screen shows that failure
| if the screen shows | add-on (on slopes only) |
|---|---|
| 1. tipping on steep ramps at speed (the review's fall) | horizontal CG guard ×2 on slopes (already screened as CORE+CG) |
| 2. still creeping back when holding | `slope_hold` ×2, plus a drift term (distance from where the command went to zero, capped) |
| 3. self-contact on slopes (calf / hip, thigh / trunk) | smaller r (less posture freedom) or self-clearance margin 2 → 3 cm on slopes |
| 4. sliding sideways in traverse | relax `joint_deviation_hip` more than the other posture terms (separate r_hip) |
| 5. giving up uphill (stalls, rolls back while commanded) | wider uphill tracking kernel (std × (1 + k·sinθ)) |
| 6. forgetting boxes (288-run falls up) | box columns back to 50 % (3 box + 3 slope of 12 columns) or stronger KL anchor (0.2) |

4. **Full S4S stage** through `run_pipeline.py`:
   - 1500–2500 iterations, KL anchor 0.1 to S4;
   - gates every 500: the usual broad screen and audit, plus the slope probe;
   - selection on 96 seeds.
5. **Report** to the user, then stage S4V (section 10). Std convergence (< 0.3) comes after S4V, as the last step.

## 8. What stays fixed
Actor and critic inputs; the action space; PD gains; the motor law (official curve, flipped braking); no governor;
stance height; constants file as the single source; ≤ 10 sim workers, ≤ 2 GPU trainings; ask before every run.

## 9. Risks
- **Forgetting boxes:** box share drops from 70 % to 40 %. Mitigations: anchor to S4, the 288-run check, and the
  option of 3 box columns + 3 slope columns of 12.
- **Self-contact from uneven legs:** the clearance terms stay; the probe counts contacts. If they rise, relax less
  (smaller r).
- **Plane fit on mixed tiles** (slope edge next to the flat platform): the residual threshold plus the tile-type
  check.
- **Checkpoint drift:** S4 model_1500 is an unusually good checkpoint (500/1000 had 35–36/288). CTRL-S is the fair
  reference.
- **Time:** probe ~1 h, build ~2–3 h, screen ~1.5 h, full stage ~2–3 h plus gates.

## 10. Stage S4V: speed after slopes (user 2026-11-30 ~20:05; appended, S4S unchanged)

### 10.1 What it is
Warm start from **S4S's selected checkpoint** (curriculum and terrain carry), in S4S's full environment (slope mix,
slope gating and hold, friction coupling, payload), plus:

1. **G's speed recipe, unchanged** (branch G, 30 Nov 13:56; pipeline `s6_fixed` phase S6_G):
   - forward cap raised to **6.5 m/s** (user 20:15: the review calls 5.5 "very modest"; G used 5.5). Why 6.5:
     - under the same motor law best_s2 reached 5.87 m/s flat (cmd 6.0) and I 5.5, so above 5.5 is physically
       possible;
     - ACS keeps every new command within +1.0 m/s of the robot's actual speed, so a 6.5 cap never trains
       impossible jumps, only lets the command follow as the gait gets faster;
     - 7.0 would mostly add commands the stroke cannot reach (G / H gave up above their limit).
     
     The cap is a config value (`s4v.cap`); the SHIPPED clamp is chosen later on fresh seeds among 5.5 / 6.0 / 6.5;
   - **adaptive command scheduling (ACS)**: a new forward command may exceed the robot's current forward speed by at
     most 1.0 m/s, never below the wheel limit + 1.0;
   - KL anchor **β 0.3 to S4S's winner**;
   - S6's wide forward-tracking kernel (std 2.0, weight 3) above the wheel limit and the 20 % at-cap command lane.
2. **Same-side wheel clearance relaxed to a 4 cm floor** (the review: "with this clearance margin there is room to
   raise it").
3. **No hip use for this**, and **no narrowing between left and right**.

### 10.2 How clearance works today and what changes
Today:
- **Penalty:** `self_clearance` (weight −1) is sum over pairs of (relu(0.02 − gap)/0.02)², i.e. a 2 cm margin on
  every pair in `mdp/self_clearance.py`. That includes the same-side front/rear group (wheel–wheel, wheel–other-leg
  calf, calf–calf) and the cross-body wheel pairs (FL–FR, RL–RR).
- **Termination:** any real self-contact ends the episode.
- **Speed-stage gate:** S6 accepted a step only if same-side wheel *contacts* did not rise vs the reference beyond
  Poisson noise (`ww_worse`); S6_4.44 was rejected by it.
- **Nothing holds 7.7 cm:** the reviewer's 7.7 cm is the policy's own habit; no term enforces it.

Change in S4V (gaps from the existing analytic `SelfClearance`, conservative vs `mj_geomDistance`):

| pair group | margin / rule in S4V | meaning |
|---|---|---|
| same-side front–rear (FL↔RL, FR↔RR: wheel–wheel, wheel–calf, calf–calf) | **floor 4 cm**: no penalty above 5 cm; quadratic 5 → 4 cm; steep (×10) below 4 cm; contact still ends the episode | wheels may close from ~8 cm to 4–5 cm, enough for a longer fore-aft stroke; never below 4 cm |
| cross-body (FL↔FR, RL↔RR wheel–wheel) | **unchanged**: 2 cm margin, plus the existing `joint_deviation_hip` (−0.1, penalises hip motion both ways, inward included) | no new term: the existing ones already keep the left–right distance (user 20:20) |
| thigh–trunk, calf–own-hip | unchanged (2 cm) | the review's slope self-contact type stays guarded |
| hips | **unchanged** `joint_deviation_hip` off-slope, so same-side wheels pass in line, without a hip offset (the hip-based "lateral wheel offset" idea stays dropped); on slopes S4S's relaxation (change 1) carries over | no hip use for passing |

- Margins live in `configs/pipeline.yaml` (`clearance: {default: 0.02, same_side: {floor: 0.04, soft: 0.05}}`).
- Implementation: `self_clearance_margin` takes per-group margins over `SelfClearance.names`, a pure change to the
  term's params. Off the speed stage the defaults reproduce today's term exactly, which is tested.
- The only S4V reward change is these per-group margins (the existing `self_clearance` term). Logged:
  `min_same_side_gap`, `min_cross_gap` (TensorBoard + probes).

### 10.3 Acceptance and selection (replaces the old contact-count rule for this stage)
A candidate or checkpoint passes only if, vs S4S's winner:
- **falls** (288 broad runs, export at the trained cap 6.5 and at 5.5 for a like-for-like check) are not significantly
  worse (Wilson);
- the **slope probe** is not worse (falls, self-contacts, roll-back);
- **same-side wheel gap**:
  - 0.1st percentile ≥ 4.0 cm;
  - 0 wheel–wheel contacts in the clearance probe (`ww_probe`, extended to report the true same-side gap per step and
    the 10.2 groups);
- **cross-body gap** is not lower than S4S's (p0.1);
- the **audit**'s self-contact / clearance checks are not lost;
- **flat top speed** (speed probe at cmd 5.0 / 5.5 / 6.0 / 6.5, 0 and 10 kg) is above S4S's beyond noise; the report
  also gives the speed reached per command (does it track 6.0 / 6.5 or give up?).

### 10.4 Procedure
1. **Measure first (no training):** the clearance probe on S4S's winner at cap 6.5.
   - Today's same-side gap distribution by speed band: how far it is from 4 cm, and whether contacts happen.
   - Top speed and stride (Hz, thigh amplitude) with the existing knee/thigh probes.
2. **Build:** stage S4V (task `...E2E-S4V` = S4S env + G overlay + per-group clearance), tests, 5-iteration smoke.
3. **Screen, 400 iterations each, 2 at a time (two pairs), all at cap 6.5:**
   - **G-only:** G recipe, today's clearance rule (reference);
   - **G + 4 cm:** G recipe + the 4 cm same-side floor;
   - **G + 4 cm, anchor 0.1:** more freedom to change the gait;
   - **G + 4 cm + light stroke:** branch I's `thigh_drive` at a third of I's weight (1.0 instead of 3.0, cap 0.6).
     It is the one term that broke the 5.0 m/s wall (I: 5.5 m/s); I lost stability at weight 3. It is screened
     because G alone stalled at ~5.0 m/s and the target is > 5.5.

   **Targets:**
   - flat top speed ≥ 5.5 m/s at 0 kg (stretch 6.0) and ≥ 5.0 at 10 kg;
   - every 10.3 check passes: falls not worse than S4S, slope probe not worse, same-side gap p0.1 ≥ 4 cm, 0 wheel
     contacts.

   **Pick the lightest candidate that meets both.** If only the light-stroke candidate reaches 5.5 m/s, its
   stability numbers decide, as with I. If nothing reaches 5.5, report the measured speed limit (stride frequency,
   knee speed) before adding anything else. 72-run screens first, 288 for the pick.
4. **Full S4V** through `run_pipeline.py`: ~600–1000 iterations (G plateaued by ~300–600), gates every 500 + last,
   selection on 96 seeds; then the report.
5. Then **std convergence (< 0.3, entropy 0)** as the last training step, and `final` re-enabled (fresh seeds).

### 10.5 Risks
- **G's recipe alone (cap 5.5) stalled at ~4.9–5.0 m/s on flat** (rear knee at its zero-torque speed, short fast stride
  3.6–3.9 Hz, thigh amplitude ~0.25). The 4 cm floor gives *room* for a longer stroke but adds no *incentive*.
  - Branch I got 5.5 m/s from an added thigh-stroke reward, but lost stability (28/288 vs 9/288). That reward is
    **not** in this plan.
  - If G + 4 cm also stalls near 5.0, that is the measured reason; any extra speed term needs a separate decision.
- **Wheel contacts rose with speed before** (G: 41 vs 17 in the old probe). The 4 cm floor plus contact termination
  plus the 10.3 gate is stricter than G was on contacts.
- **Slope stability at 5.5-6.5 m/s:** S4V keeps the slope mix and slope gates, so a faster gait that tips on ramps fails
  10.3.

## 11. Reproducibility (binding: CLAUDE.md, RULES_AND_DECISIONS.md "Reproducibility contract", REPRODUCIBILITY.md section 4)
The result must come from **one command**: `train/run_pipeline.py run` with `configs/pipeline.yaml` reproduces
S0 → S4 → S4S → S4V (→ convergence → final). It is the same procedure with the same seed, not bit-identical (GPU
nondeterminism).

1. **Stages live in the pipeline, not in branches.**
   - S4S and S4V become entries in `configs/pipeline.yaml` `stages` (warm S4 → S4S → S4V, anchor on, seed 42, 4096
     envs).
   - Their environments are tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4S` / `-S4V`, built in `e2e_env_cfg.py` from the
     config only.
   - The orchestrator trains, gates, selects and freezes them (`logs/pipeline/<stage>/selected/`,
     `carried_ranges.json`) exactly like S0–S4.
2. **Every knob is in the config.** Nothing comes from a shell variable or a literal in code:
   - the slope block (gate thresholds, r, `slope_hold` weight, chosen add-ons), the terrain mix and slope angles,
     the friction-vs-slope rule, payload;
   - for S4V: cap 6.5, ACS, the anchor β, the per-group clearance margins, and the stroke term only if it is chosen.

   The orchestrator's `stage_env` sets the only XT_* variables, and a new one has to be added to the scrub list.
   Physical numbers (wheel radius, damping, joint limits, wheel limit) are imported from `dhav1w_constants.py`
   (`tests/test_constants_consistency.py`).
3. **S0–S4 stay bit-for-bit the same environment.**
   - Every new term and every changed term (posture relaxation, slope-normal `lin_vel_z`, per-group clearance) is
     gated or defaulted so that the S0–S4 tasks build exactly as they did.
   - A test rebuilds each S0–S4 env and agent config and diffs them with the frozen runs' `params/env.yaml` /
     `agent.yaml`, the `adopt_check.py` method; 0 differing lines are required.

   So S4's checkpoint stays the valid start, and `plan` / `run` re-create S0–S4 unchanged.
4. **Screens are only for choosing numbers.**
   - The 400-iteration screens are offline `branch_*` runs, never in the lineage (`run_dirs()` never matches them),
     each with a per-run config copy (no env-var leaks).
   - Their only output is the chosen values. Those go into `configs/pipeline.yaml` as a `[decision]` line in
     `pipeline.log` (orchestrator stopped).
   - Then the **pipeline trains the full stage itself** from the frozen previous stage. A screen checkpoint is never
     shipped.
5. **Evaluation is part of the pipeline.**
   - `train/eval/slope_probe.py` and the clearance probe join `gate()` for S4S / S4V (config `gates.slope`,
     `gates.clearance`, fixed seeds).
   - Acceptance (sections 7.1 and 10.3) is coded in `run_pipeline.py` like `s6_accepts`.
   - Terrain.py stays the vendored copy (`third_party/xterra_ultimate_test/`, pinned).
   - Every gate's raw results go to `logs/pipeline/<stage>/gates/<iter>/`.
6. **Provenance and logs.**
   - Every (re)start writes `logs/pipeline/<stage>/provenance/<ts>/` (config, git head + status, code snapshot) and
     `stage_env.json`.
   - `freeze()` copies params and TensorBoard events into `logs/pipeline/<stage>/runs/`.
   - `tb_sync` appends S4S and S4V to the merged curves (`logs/tensorboard/pipeline`), as the organisers' logs rule
     asks.
7. **Changes only at stage boundaries.** Any code or config change goes in between stages or right after a
   checkpoint, with the orchestrator stopped, and a `[decision]` / `[recovery]` line. Then check that the new run
   dir's `params/env.yaml` matches the previous segment.
8. **Tests before any run.** Unit tests for:
   - the slope plane fit, gate, relaxation factor, slope-normal `lin_vel_z`, `slope_hold`, friction coupling and
     per-group clearance;
   - the terrain mix and level carry, stage chaining (`stage_env`) and acceptance rules;
   - the S0–S4 identity diff.
   
   All tests must pass, then a 5-iteration smoke run per stage.
9. **Convergence and final** (after S4V) are also pipeline stages / steps from the config: std anneal to < 0.3,
   entropy 0, as the last training step; then `final.enabled: true`, with the shipped clamp chosen on fresh seeds.
10. **Commit on the user's word only.** The repo must then hold code + config + tests + `logs/pipeline/` (selected
    checkpoints, gates, provenance, curated runs), never `logs/him_rsl_rl`, so `final.pt` can be reproduced from the
    repository alone. CLAUDE.md, the handover and REPRODUCIBILITY.md get a section for these stages.

## 12. Revisions (2026-11-30 ~20:30–20:55, approved plan ~/.claude/plans/leave-the-fine-tune-*.md)
- **Order:** S4 → S4S → S4V → **S4F fine-tuning** (method from the user; placeholder) → S4C std < 0.3 → final.
  Fine-tuning raises std again, so the std step stays last. S4F's fixed requirements are in the approved plan (our
  env and flipped-braking law, no governor, config not env vars, multipliers at the end of `e2e_env_cfg()`, curriculum
  carry, screens via `launch_screen.py`, acceptance vs its start).
- **Horizontal CG guard** (user): from S4S on, on every terrain, the COM and the wheel CONTACT points
  (axle − r·ground normal from the terrain-scan plane fit) are projected along gravity onto the gravity-normal plane
  (`cg_guard(contact=True)`, `slope.cg_contact`). Flat ground with vertical gravity gives exactly the old values;
  S0–S4 keep the term they trained with. The slope probe's cg metrics use the same geometry (projection along the
  tilted gravity). If tipping at speed remains: `slope.cg_dynamic` (gravito-inertial projection) as add-on 1.
- **S4V wiring:**
  - stage entry with `cap_from: speed.cap` (6.5), `anchor_beta: 0.3`, `accept_vs: S4S` (`s4v_accepts` after
    selection);
  - `speed:` config block;
  - `gates.speed_cmds` S4V 5.0–6.5;
  - `self_clearance(same_side=...)` floor;
  - exact same-side clearance in the audit (`min_same_side_clear_m`, `run_pipeline.same_side_gap`);
  - `hold: true` until its screen picks values: `run` stops cleanly before a held stage.


## 13. Revisions 2026-12-01
- **S4T replaces pyramids for slopes <= 25 deg** (SLOPE_ROOT_CAUSE.md 7-12): tilted gravity per robot, T30 values
  (share 0.3, `stand_hold` 3, `stand_wheel` off). Scope <= 25 deg (user).
- **S4V warms from S4T's winner** (not S4S), anchor 0.3 to it; S4V's env is S4T's + the speed block, so 30 % of robots
  keep training on inclines.
- **Zero-command creep -> wheel lock in every export** (`export.wheel_lock`; RULES_AND_DECISIONS.md exception).
- **Slope gates use 15 / 20 / 25 deg only** (`gates.slope_angles`).
- Fine-tuning (S4F) and std convergence (S4C) removed from the current plan (user: plan only to the end of S4V).
- The user pre-authorised running S4T -> S4V screens -> S4V to the end with the checks and thresholds defined here
  (stop and report on any failed check; thresholds are never relaxed).
- **S4V wheel-contact rule (user 2026-12-01):** "0 wheel-wheel contacts" (10.3) is replaced by "not more than the
  S4T winner beyond Poisson noise" (`ww_worse`: new > ref + 2 sqrt(ref + 1) + 2), both measured with `ww_probe` in the
  S4V environment at cap 6.5 (`gates.s4v_ww`, `run_pipeline.ww_count` in `apply_accept`). Reason: S4T m1000 already
  has 27 contacts there. The 4 cm same-side gap floor stays.
