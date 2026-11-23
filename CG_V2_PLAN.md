# CG v2: plan for the next from-scratch run

Status (2026-11-23, branch `gallop01`): **decisions taken (section 6), code implemented, not trained.**
Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2`, launcher `MODE=v2 ./train_model.sh`.
Baseline policy: submission iteration **34,900** (`2026-11-18_11-15-33_cg_scratch`).
Section 7 lists what was built, file by file, and the values used.

Aim: **more speed without losing any stability**. Every change below is checked against the CG
stability terms that already exist (band, tip margins, load transfer, lean into turns, hip clip),
and none of those is weakened.

---

## 1. What the three videos show (Terrain.py, gamma 1, 10 kg at +7/+7/+14 cm)

| Video | What you reported | What I checked in the frames and the code |
|---|---|---|
| 1. Turning in place | One leg lifted while spinning | Agreed, minor: with wheels that cannot steer, a spot turn pivots on three wheels. No change planned. |
| 2. Slow rolling, then galloping | Wheels come very close together before the gallop starts | Confirmed. At 1–4 m/s (the `MEAS` readout showed 4.15 m/s), the front wheel tucks back and the rear wheel comes forward on the same side, leaving roughly one tyre width between them. The barrier term that should stop this is weak (section 2.1). |
| 3. Obstacles at speed | Drops back to rolling (acceptable), but the purple trunk sinks almost to the ground | Confirmed. In several frames the trunk sits low over the obstacle field, with the payload high and off-centre. Five separate causes found in the code (section 2.2). |

---

## 2. Root causes found in the code

### 2.1 Legs and wheels too close (video 2)
1. **The margin is almost zero for same-side wheels.**
   - `self_collision_barrier` (N7) measures the distance between the lower-leg segments (knee → wheel centre).
   - The same-side safe distance is `d_same = 0.19 m`. Two wheels of radius 0.086 m touch at 0.172 m, so the barrier only starts **1.8 cm** before the tyres touch.
2. **The barrier is weak.**
   - Weight −2, width 0.03 m, quadratic, clipped at 2.
   - At 1.5 cm from tyre contact it costs about −0.5 per second, against roughly +10 per second of tracking reward. Brushing past each other is cheap.
3. **Nothing protects the front-to-rear distance (wheelbase).** `stance_width` only watches left–right width. A shorter wheelbase also shrinks the longitudinal tipping margin (`d_front`/`d_rear` in r_lon), so this is a CG-stability problem as well as a collision problem.
4. **Low speed has less protection.** At 1–3.4 m/s the posture terms are partly relaxed for agility, and the gait terms do not act yet, so the legs drift.

### 2.2 Trunk sinks on obstacles (video 3)
1. **The CG floor bounds the CG, not the trunk.**
   - Band floor h_lo is 0.28 m, eased to 0.24 m above 3.6–4.4 m/s.
   - The robot alone has its CG 8.6 cm below the trunk origin. With 10 kg at +14 cm, the combined CG is only about 1.7 cm below it.
   - So **with the payload, the same CG floor lets the trunk sit about 7 cm lower**. At the eased 0.24 m floor that is a trunk origin near 0.26 m, and a trunk underside about 15 cm above the wheel-contact plane.
2. **The floor eases exactly in the regime of video 3.** Above 3.6 m/s measured speed it drops to 0.24 m (the fix that unlocked strokes past 3.44 m/s).
3. **"Height" is measured above the wheels, not above the ground under the trunk.**
   - The CG height is taken relative to the mean contact height of the wheels.
   - An obstacle *between* the wheels, under the belly, is invisible to it. A 10–14 cm obstacle can leave only a few cm under the trunk.
4. **The trunk-contact termination misses the lowest trunk parts.**
   - `base_contact` only watches the geom `trunk_collision`, whose underside is 5.7 cm below the trunk origin.
   - The four under-trunk boxes (`trunk_*_collision`, underside 10.7 cm below the origin) touch the ground first. That contact is not penalised and does not end the episode.
5. **Crouching is actively trained.**
   - The `base_pose` command sends 70 % of envs a random height of −0.30 … +0.05 m (plus pitch ±0.3 and roll ±0.2 rad) below 2.5 m/s.
   - That is a trunk height down to 0.14 m, so the policy learns that a very low trunk is a normal posture. At deploy the pose command is 0.

### 2.3 Using the hips for speed: what the physics allows
The hip joint rotates about the body's **x axis** (abduction). It moves the wheel **sideways**, not forwards or backwards.
- With the leg extended about 0.45 m, the full ±24° hip clip moves the wheel about 18 cm sideways but only about **4 cm vertically**, and **0 cm along the direction of travel**.
- So the hip cannot add stroke length or forward thrust directly. Air time and stride length come from the thigh and knee: vertical push and the rearward sweep.
- The earlier speed diagnosis agrees (guide §20.3):
  - speed tracks the **rear-thigh stroke amplitude** (r = 0.77);
  - the calves run at 94–105 % of their no-load speed, while the thighs sit at 20–40 % with no saturation;
  - hips carry about 3 % of the power.

The hips *can* help speed **indirectly**, and in a way that fits the CG idea:
- **A wider track at speed** (splaying the hips outward) raises the rollover limit a_lat·h < g·(track/2 − y_cg). That allows a higher CG and longer, harder strokes before N3/N5 start penalising.
- It also increases the clearance between left and right legs, which helps issue 2.1.
- **Placing the feet sideways during flight** keeps roll balanced on landing, so landings stay stable with longer air time.

Proposal: use the hips for **width and balance at speed**, and get the extra air time and stride from the **thigh**, the joint with spare speed and torque (section 3.3). Decision needed (Q2).

---

## 3. Proposed changes

All values go in one new config object, `CgV2Cfg` in `twofold_curriculum_cfg.py`, each with an on/off flag. They are applied by a new task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2` (built on `CG-Scratch`), so the 34,900 task stays reproducible. URDF/MJCF, masses, gains, action scales, joint limits, wheel limits and the 3,000-in / 16-out contract are unchanged.

### 3.1 Fix A: keep legs and wheels apart ("virtual skin")
| # | Change | Value |
|---|---|---|
| A1 | Measure the real geometry: same-side pairs use wheel-centre distance minus 2 × 0.086 m (the tyre gap); cross pairs keep the segment distance but subtract the calf radius 0.015 m and the tyre half-width 0.027 m | new helper in `cg_terms.py` |
| A2 | **Virtual skin** (training only) around each lower leg and wheel: soft barrier starts at a tyre gap of **5 cm** (same side) and a surface gap of **4 cm** (cross) | was 1.8 cm / about 0 |
| A3 | Stronger barrier | weight −2 → **−6**, width 0.03 → 0.04, clip 2 → 3 |
| A4 | **Virtual self-collision event**: a gap under **1.5 cm** counts as a self-collision, charged like a real one (shared `self_collision` term, weight −1 → **−5** per event) | option: also end the episode (Q1) |
| A5 | **Wheelbase floor**: same-side front–rear axle distance below 0.40 m is penalised (default 0.537 m); quadratic, weight −2, all speeds | protects r_lon too |
| A6 | Monitor: `Legs/min_tyre_gap_same_m` p01, `Legs/min_gap_cross_m` p01, `Legs/virtual_collision_rate`, `Legs/wheelbase_min_m` | TensorBoard |

### 3.2 Fix B: hard floor under the trunk
| # | Change | Value |
|---|---|---|
| B1 | **Trunk clearance** = lowest trunk point (the four under-trunk boxes, with the body's tilt applied) minus the **highest ground under the trunk footprint**, from the existing `terrain_scan` ray grid (1.6 × 1.0 m at 0.1 m spacing, under the trunk). This sees obstacles between the wheels. | new `trunk_clearance` in `cg_terms.py` |
| B2 | Barrier on it: 0 above **10 cm** clearance, quadratic below, steep under 4 cm | weight **−5** (knee clearance is −3) |
| B3 | **Hard floor**: `trunk_ground_touch` also watches the four `trunk_*_collision` boxes, so any trunk contact ends the episode as a fall (−250) | sensor pattern only, no MJCF change |
| B4 | Keep the CG band exactly as it is (floor 0.28 m, eased to 0.24 m at speed). The trunk floor is a separate guard, so the speed fix that needed the eased CG floor is kept. | unchanged |
| B5 | **Pose command**: crouch range −0.30 → **−0.10 m**, pitch ±0.3 → ±0.15 rad, roll ±0.2 → ±0.10 rad, and default-pose envs 30 % → 60 % | `base_pose` ranges |
| B6 | **Obstacle terrain closer to the test**: add a full-width "curbs and logs" sub-terrain (bars 4–12 cm high, 0.1–0.3 m deep, crossing the whole tile) next to the existing boxes. This also targets "stops at a full-width 10 cm step". | generator config, our code |
| B7 | Monitor: `CG/trunk_clearance_p01`, `CG/trunk_clearance_obstacles_p01`, trunk-contact termination rate | TensorBoard |

### 3.3 Speed: longer, higher gallop strides, gait kept
| # | Change | Value |
|---|---|---|
| C1 | **Thigh-share stroke**: `coordinated_stroke` (+5) gets a multiplier that pays more when the rearward hub sweep comes from the **thigh** rather than the calf. Per grounded leg, share = thigh-driven sweep / total sweep, multiplier 0.5 + 0.5 × share. | directly targets the measured limiter |
| C2 | **Longer flight per stride**: `stride_air_time` cap 0.30 → **0.40 s**, only for commands ≥ 5 m/s, with the same 3.0–3.6 m/s gate | weight stays 1.0 |
| C3 | **Hips for width at speed** (if Q2 accepts): above 4 m/s commanded, `stance_width` far limit 0.55 → 0.65 m, plus a small reward (+0.3) for front/rear track width up to 0.50 m, while the ±0.419 rad hip clip and `hip_excess` stay | raises the rollover margin |
| C4 | **Gait guard** (monitor only, Q3): log the footfall pattern of the moving robots (time share of each of the 16 wheel-contact states, stride frequency, duty factor) as `Gait/*`. Record 34,900's pattern at 5–6 m/s as the reference. | monitor first; reward only if needed (Q3) |
| C5 | ~~Optional `gait_match` reward~~ dropped (Q3): similarity of the 1 s contact-state histogram to the reference above 4.5 m/s, weight +0.5 | prevents a switch to bounding or pronking |

Note on training from scratch: the gait that emerges is not guaranteed to be the same gallop, even with identical gait rewards. C4 tells us early if it isn't; C5 is the guard if you want one.

### 3.4 Other improvements I recommend
| # | Change | Why |
|---|---|---|
| D1 | **Re-measure the CG band on 34,900** before training, and start the new run from that table, not from the 11,400 one | The scratch run trained against a band measured on a *different* policy (`BAND=0` in `train_model.sh`). |
| D2 | **Live band updates on** (`BAND=1`) if GPU memory allows; otherwise re-measure every 5,000 iterations by hand | The band should follow the policy (plan §5.5). |
| D3 | **Export with braking ≤ 3 m/s²** (`--ax-down 3`) | 34,900 was exported at 6 m/s²; the braking study found 95 % of head-on falls happen when stopping, and about 0 falls at 3 m/s². Export-only change. |
| D4 | One turn limit for both: train at 4 m/s² but publish the band at the deploy clamp of 3 m/s², or train at 3.5 m/s² | Training and deploy limits currently disagree. |
| D5 | Fix the two missing `return cfg` lines (`Skate10P-Scratch` env and runner config) | Latent bug; that task builds `None`. |
| D6 | New Terrain.py-style **headless battery** in the goal checker: trunk clearance, minimum tyre gap, self-collision steps, falls, speed, on flat, curbs and the box field with the 10 kg corner payload | The same issues you saw get measured automatically every 200 iterations. |
| D7 | Ask the organisers about wheel contact (`condim` 3 in training vs 6 with rolling friction 0.01 in the evaluation MJCF) | Not ours to change; it may explain sim-to-eval gaps. |

---

## 4. Stability must not degrade: acceptance rules
The new run is only accepted if its best checkpoint, against 34,900 on the same battery:
- has **0 falls, 0 self-collision steps, 0 virtual collisions, 0 trunk contacts**;
- has trunk clearance p01 ≥ 5 cm on the obstacle battery, and a minimum same-side tyre gap ≥ 3 cm;
- keeps max tilt in turns ≤ 34,900's, `CG/band_inside_frac` ≥ 0.9, and `CG/r_lat_p95` ≤ 0.7;
- reaches flat speed ≥ 6.07 m/s (0 kg) and ≥ 5.06 m/s (10 kg), and rough-ground speed ≥ 2.84 m/s with 10 kg;
- keeps the gait pattern at 5–6 m/s close to 34,900's (or better, if you want that).

Existing CG terms N1–N9, lean into turns, the tip margins and the hip clip are **unchanged in weight**. New penalty terms ramp in over the first 500 iterations after speed unlocks, so early learning is not swamped.

---

## 5. Steps after you approve
1. **Baseline (no GPU training):** a measurement script on 34,900 in MuJoCo for the A6/B7/C4 metrics and hip usage at 0.5–7 m/s (flat, curbs, box field, 0 / 10 kg corner payload); re-measure the band (D1).
2. **Code:** `CgV2Cfg`, the new terms, sensor pattern, pose range, curbs terrain, monitors, the new task, D3/D5/D6.
3. **Unit tests** (CPU): tyre-gap geometry, trunk clearance on hand-made heights, the virtual-collision count, the thigh-share multiplier sign, the gait histogram, mirror symmetry of the new terms, existing CG tests still passing.
4. **Smoke run:** 50 iterations; check for no NaNs, all new tags present, iteration time ≤ 1.2× the old.
5. **Full run from scratch** (no warm start): `CG-V2`, 4096 envs, target about 35,000 iterations (34,900 needed about that), with the MuJoCo goal checker every 200 iterations.
6. **Stop and adjust rules:**
   - new terms above 25 % of the absolute reward after the ramp: halve A3/B2;
   - `Gait/*` drifts from the reference for 2 checks in a row: turn on C5;
   - virtual collisions above 1 % of steps after 5,000 iterations: raise A3.
7. **Pick the best checkpoint** by the acceptance rules (not the newest), export with D3, run Terrain.py, and compare with 34,900.

---

## 6. Decisions (answers of 2026-11-23)
| Q | Answer | What was built |
|---|---|---|
| Q1 virtual collision | Very high penalty, no termination; a REAL collision ends the episode | `virtual_self_collision` −20 per leg pair per step (×dt, ≈ one fall after 0.25 s); new termination `self_collision` on any leg-body contact with another robot body (charged by `fall`, −250); real-contact count −1 → −5 |
| Q2 hips | Hips for a wider stance, but **learned, only when needed**: hip = lateral stance, thigh = fore/aft stroke and lift, calf = as before | C3 reworked: `stance_width_adaptive`, target track = 0.395 m + (0.50 − 0.395) × balance demand (lateral tip ratio, roll, roll rate, 0.4 × speed); deviation past ±3 cm costs, so a wide stance with no demand costs too. `stance_width` far limit stays 0.55 m. C1 thigh share on the stroke, C2 longer flight. |
| Q3 gait guard | Probably not worth the complexity | Monitor only (`gait_*`, cheap); no `gait_match` reward (C5 dropped) |
| Q4 pose shrink | Unsure about −0.10 m; trunk clearance and full-width curbs are good | Crouch range −0.30 → **−0.15 m** (middle ground: lowest commanded trunk origin 0.29 m, underside 18 cm up); pitch/roll ranges and the 30 % default-pose share **unchanged**. Trunk clearance (B1–B3) and curbs (B6) as planned. |
| Q5 upcomming_leaderboard | Nothing needed | Nothing ported |
| Q6 GPU | Overnight from scratch | RTX 4090 (23 GB) here; 4096 envs; TARGET 35,000 |

## 7. What was implemented
| Item | File | Value |
|---|---|---|
| Config `CgV2Cfg` / `CG_V2` (every switch and value) | `config/dhav1w/twofold_curriculum_cfg.py` | see below |
| Terms A/B/C + monitor | `mdp/cg_v2_terms.py` | |
| Curbs terrain `CurbRingsTerrainCfg` (square rings of bars round the spawn, crossed at any heading) | `xterra_loco/mjlab/terrains/curb_terrain.py` | 4–14 cm over difficulty 0–1 (≈9 cm at the row-10 ceiling), ±20 % per ring, depth 0.10–0.30 m, spacing 0.8–1.6 m |
| `apply_cg_v2`, `dhav1w_highspeed_twofold_cg_v2_env_cfg` | `config/dhav1w/highspeed_twofold_env_cfg.py` | |
| Runner (CG-Scratch runner, experiment `mjlab/cg_v2`) and task registration | `rl_cfg.py`, `__init__.py` | |
| Launcher | `train_model.sh` `MODE=v2` | from iteration 0, then resumes its own run; band, goal checks and cap ceiling as scratch |
| D5: missing `return cfg` (Skate10P-Scratch env + runner) | | fixed |
| Tests | `tests/test_cg_v2.py` (14) | gap geometry, mirror symmetry, skin, clearance, demand / width, thigh share, gait, ramp, curbs, task config |

Values: skin starts at 5 cm tyre gap (same side) / 4 cm (cross), width 4 cm, clip 3, weight −6 (replaces N7);
virtual collision < 1.5 cm; wheelbase floor 0.40 m at −2, on below 3.0 m/s command, off above 3.6 m/s (so it
cannot squeeze the gallop stride); trunk clearance barrier 0 above 10 cm, steep below 4 cm, −5; trunk
contact termination on all five trunk geoms; adaptive track −0.5; stroke multiplier 0.6 + 0.8 × thigh share
(1.0 at an even thigh/calf split); flight cap 0.30 → 0.40 s at 4.5–5.0 m/s command. All new penalties ramp
in over the first 500 iterations; the self-collision termination is on from iteration 0. Curbs are kept out
of the speed gate like obstacles; the flat share stays 0.40.

Unchanged by design: observations (actor 50 × 60, critic, P2 labels), actions, MJCF, gains, limits, CG band
table (the 11,400 table 34,900 trained with), N1–N9 weights, lean into turns, hip clip, train turn limit
4 m/s² (deploy 3: a deliberate margin, D4). Export (D3): `--ax-down 3`. D6 (obstacle battery in the goal
checker) is not built: the training monitors log the same quantities (`Curriculum/cg_v2/*`), and Terrain.py
is run on the chosen checkpoint. D1 (band re-measure on 34,900): see the status note at the end.

New TensorBoard tags (`Curriculum/cg_v2/*`): `tyre_gap_same_p01`, `gap_cross_p01`, `virtual_collision_rate`,
`self_contact_rate`, `trunk_clearance_p01|mean|obstacles_p01|curbs_p01`, `track_width_mean|demand_hi|demand_lo`,
`balance_demand_mean`, `wheelbase_p01`, `gait_n0..n4`, `gait2_diag|side|fore_hind`, `duty`,
`power_share_hip|thigh|calf`, `thigh_share_grounded`, `ramp`.

**D1/D2 status:** not applied for this run, deliberately. 34,900 itself trained on the 11,400 band table
(BAND=0), so v2 keeps exactly that table: the only differences against 34,900 are the v2 changes, and the
comparison stays clean. Re-measuring the band on the v2 result (`scripts/cg_turn_obstacle_sweep.py`) is the
follow-up once the run shows where it lands.

**Smoke run (2026-11-23, RTX 4090, 4096 envs, 40 iterations):** no errors or NaNs; 4.42 s per iteration vs 4.18 s for CG-Scratch (1.06×); all new reward terms and
`Curriculum/cg_v2/*` tags present; trunk clearance ≈ 0.29 m on flat (expected 0.33 m at the default pose
minus early crouching), curbs column active, real self-contact ≈ 0 at the default pose.

## 8. Fixes during the first run (2026-11-23)
Run `2026-11-23_04-49-59_cg_v2` (from iteration 0), resumed once as `2026-11-23_14-00-09_cg_v2`, and
stopped at **7,900** (`model_7900.pt` kept) for the fixes below and the user's next points.

### 8.1 Speed cap locked at 3.5 m/s (fixed at 7,700)
- **Symptom:** `best/model_best.pt` stayed at 3,800, and `Curriculum/twofold/cap_x` sat at 3.5 m/s from
  about 2,000 on, although the gate kept passing or expanding (`x_status` ~2.5).
- **Cause:** the MuJoCo cap ceiling (best flat top speed of the last 3 goal checks + 0.5 m/s, rounded to
  0.25) was on from iteration 0. A new run only rolls (~3.1 m/s), so the ceiling was 3.5 m/s, and the
  robot was never asked to go faster than it could already roll. 34,900's run only got the ceiling at
  4,400, starting at 5.50 m/s.
- **Fix:** `cg_goal_probe.py watch --ceiling-floor` (never write a ceiling below it), set to 5.5 m/s by
  `MODE=v2` in `train_model.sh` (`CEIL_FLOOR=0` turns it off); the launcher also raises
  `cap_ceiling.txt` to the floor. After resuming, `cap_x` rose 3.75 → 3.89 within 60 iterations.

### 8.2 No turning in place and no sideways motion (fixed at 7,900)
- **Measured** (flat MuJoCo, `sim2sim_mujoco_dhav1w.py`, last 3 s of 8 s):

  | Command | 34,900 | v2 at 7,700 |
  |---|---|---|
  | Spot turn 0.5 / 1.0 / 2.0 rad/s | 100 / 100 / 100 % | 1 / 2 / 8 % |
  | Sideways 0.3 / 0.5 m/s (and 0.5 with 10 kg) | 103 / 104 / 103 % | 0 / 0 / 0 % |

  In training, the sideways error stayed at ~0.43 m/s (of a 0.5 m/s command) from iteration 500, and
  `cap_y` / `cap_yaw` never left 0.5.
- **Cause**, found by replaying 34,900's joint angles from those rollouts through the v2 terms (FK):
  - spot turn: 34,900 pulls front and rear wheels together to a **0.22–0.24 m wheelbase** and pivots;
    the A5 wheelbase floor (0.40 m, on below 3 m/s command) charges exactly that;
  - sidestep: the track width swings **0.26–0.53 m**; the C3 adaptive width (±3 cm deadband) charged it
    80–90 % of the time;
  - v2 held the default stance (zero penalty) and did not move.
- **Fix:** both terms are scaled by `1 − relax × agility`, `agility = clamp(|vy|/0.25 + |wz|/0.4, 0, 1)`
  (`skate_rewards.agility_scale`, the run-6 sidestep relaxation), with `relax = 1.0`:
  `CgV2Cfg.wheelbase_agility_relax`, `stance_agility_relax`, `agility_vy_ref`, `agility_wz_ref`.
  Straight driving and standing keep both terms at full strength, so the video-2 fix (wheels creeping
  together while accelerating) is unchanged. The skin (5 cm) and the real-collision termination still
  apply under turn and sideways commands (34,900's closest gap in its spot turn was 4.8 cm).
- **Tests:** `TestAgilityRelax` in `tests/test_cg_v2.py` (17 tests; 117 across the CG, curriculum and
  skate files); 5-iteration GPU smoke run clean.

## 9. Round 2: user points of 2026-11-23 (built, not trained)
Run name `cg_v2r2` (`MODE=v2 ./train_model.sh`), from iteration 0. Every number below is from xTerra's
MuJoCo driver on flat ground (`sim2sim_mujoco_dhav1w.py`): 34,900 (`submission/final.pt`) against v2 at
7,700, at 6 m/s (0 kg), 5 m/s (10 kg at +14 cm), a 5 m/s / 0.5 rad/s turn, a 2 m/s / 1 rad/s turn with
10 kg, a 250 N push at 3 m/s with 10 kg, and 1 m/s with 10 kg.

| # | Point | What was built | Why it should not cost anything 34,900 had |
|---|---|---|---|
| 0 | Speed cap must not stall learning | `MODE=v2` runs **without** the MuJoCo cap ceiling (`CAP_CEILING=1` turns it back on); the speed gate alone decides | 34,900's run had no ceiling until 4,400 |
| D | CG floor at robot height / 2 | Floor **0.25 m** (0.497 m ground to trunk top / 2) at every speed (was 0.28, eased to 0.24 above 3.6–4.4 m/s), crouch cost ×4 below it; at speed the ×4 needs ≥ 2 wheels down (in flight tucked wheels make h read low; there ×1 as before). The actor's band input uses the same floor (`cg_band_v2.json`) | 34,900 keeps its CG at 0.33–0.44 m (p01), well above 0.25; v2 at 7,700 sank to 0.245 m with 10 kg |
| E | CG over the contact points | `cg_over_contacts` (−2): the dynamic CG point (CG − h/g × acceleration) with ≥ 3 wheels down must be inside their polygon with 2 cm margin; with 2 down within 0.30 m of their line; in flight no rule (user's choice) | The 2-wheel limit is loose on purpose: in 34,900's gallop the point is 12–15 cm off that line (median), up to ~0.30 m. With ≥ 3 down, 34,900 had it outside in 2–9 % of steps in turns / after the push (by 4–9 cm), so that is where the term pushes for more than 34,900 |
| F | Bio-inspired rear drive | `coordinated_stroke` per-leg weights (front 0.7, rear 1.3; mean 1, so an even push earns what it did); `front_thigh_economy` (−1): cost when the front share of thigh power (0.5 s average) exceeds 0.45 at commands above 3.6–4.4 m/s | 34,900: front share 0.33 at 5.8 m/s, 0.41–0.46 at 4.3–4.5 m/s, i.e. ~no cost. v2 at 7,700: 0.65 at 4 m/s, front-thigh swing 1.2 rad vs 0.76 rear (the opposite of the idea). Only the share is charged, so the front legs can still lift for flight and obstacles |

### 9.1 No-regression guard ("nothing may get worse")
Training cannot be guaranteed to improve, so the guarantee is put on the checkpoint we pick:
- the goal checker (every 200 iterations, CPU) now runs 9 scenarios: the 5 old ones plus turning in place
  at 0.5 and 1 rad/s, sideways 0.5 m/s, and sideways 0.3 m/s with 10 kg;
- the same battery was run on 34,900 (`cg_goal_probe.py check-final submission/final.pt`), saved as
  `config/dhav1w/cg_goal_baseline_34900.json`: 6.05 / 5.01 m/s flat (0 / 10 kg), turning in place
  1.00 / 1.00 / 1.00 at 0.5 / 1 / 2 rad/s, 1.00 at 5 m/s, sideways 1.04 (0 kg) / 0.93 (10 kg), 0 falls,
  push survived, max roll 10.1° in the fast turn and 2.1° after the push;
- each check lists its **regressions** against that baseline (speed −3 %, ratios −0.05, roll +2°, any
  fall), logged as `0_Goal_MuJoCo/n_regressions`;
- `best_noreg_cg_v2r2/` keeps the best-scoring checkpoint with **zero** regressions. Only that folder is
  a submission candidate; it stays empty until v2 matches 34,900 on every test.
- `best_goal_cg_v2r2/` (the old rule) now also requires turning in place ≥ 0.9 and sideways ≥ 0.8.

New monitors (`Curriculum/cg_v2/*`): `support_inside_frac`, `support_margin_p05`, `support_line_p95`,
`contacts_ge3_frac`, `cg_h_p01`, `front_thigh_share`. Tests: `tests/test_cg_v2.py` (27; 127 across the
CG, curriculum and skate files). GPU smoke run (4096 envs, 40 iterations): clean, 4.38 s per iteration.

## 10. Round 2b: agility-practice lane (2026-11-23, resumed from 2,400)

**Symptom at 2,100–2,300.** Speed and terrain were on track. Iteration 2,600 of the 34,900 run measured 3.17 m/s flat; r2 reaches 3.08. Spot turning was not on track: ratio 0.06–0.12, and a fall at 2 rad/s. The 34,900 run already turned at a ratio of 1.0 by 2,600. Sideways was 0 in both runs at this stage; the 34,900 run learned it later.

**Diagnosis.**
- `cap_yaw` never left 0.5 rad/s. The yaw error was 58 % of the target, against a 50 % bar to pass the gate. The 34,900 run was at 9 % error and cap_yaw 4.0 by iteration 2,600.
- In the MuJoCo spot turn, all four r2 wheels turn at about +1 rad/s, so there is no skid-steer. The 34,900 run drives left and right wheels in opposite directions.
- Per-term reward replay under the CG-V2 rewards, with the twist command pinned:

  | Command | Policy | Reward per step |
  |---|---|---|
  | Spot turn at 0.5 rad/s | 34,900 | 6.0 |
  | Spot turn at 0.5 rad/s | r2 | 4.2 |
  | Sidestep at 0.5 m/s | 34,900 | 11.5 |
  | Sidestep at 0.5 m/s | r2 | 7.6 |

  The new v2 terms cost 34,900 only 0.1–0.3 per step. So no term blocks the skill: the policy is stuck in a local optimum. At 0.5 rad/s, standing still already earns most of the linear yaw kernel.

**Fix.** `TwoFoldCurriculumCfg.agility_frac`, set from `CgV2Cfg.agility_lane_frac = 0.06`:
- 6 % of moving envs get either a pure spot turn (60 %, |wz| 0.6–2.0 rad/s) or a pure sidestep (|vy| 0.25–0.5 m/s), whatever the y and yaw caps are.
- These envs are exempt from the cap clamp and from yaw delay.
- They are excluded from every gate (probe), like the skate lane, so gates and cap_x are unaffected.
- No reward, observation, action or physics change.
- Tests: `tests/test_cg_v2.py::TestAgilityLane`.

**Resume.** Resumed with `--resume` from model_2400, which keeps the optimizer and curriculum state.

**Watch.** In the goal checks: spot05, spot1, spot2 and vy05 should rise within about 1,000 iterations. Flat speed must not drop by more than 3 %.

## 11. Round 2c: skid-steer shaping, and the reboots (2026-11-23 19:40)

### The agility lane alone did not work

Goal checks from 2,400 to 3,200: spot05 went 0.03 → 0.007 and spot1 went 0.10 → 0.002. The run still fell at 2 rad/s. Flat speed slid 3.076 → 3.027 m/s (−1.6 %). By the 3,400 judgement point there was no spot-turn gain.

### Why: a scrub deadzone

I ran a scripted MuJoCo sweep with no policy (`outputs/diag/skid_sweep.py`), using the real gains (legs kp 40 / kd 1, wheel kd 0.5, DC clip). Left wheels got −d and right wheels +d:

| d (rad/s, per side) | Yaw rate (rad/s) |
|---|---|
| ±0.5 to ±3 | 0.000–0.006 (the wheels do not even turn) |
| ±5 | 0.21 |
| ±8 | 0.46 |
| ±12 | 1.01 |
| ±20 | 1.82 |

The results are the same with 10 kg. Wheel kd 0.5 × 3 rad/s gives 1.5 Nm, which is below the tyre-scrub torque. So any exploratory differential under about 0.7 action units per side (5 rad/s per unit) earns exactly nothing from yaw tracking, and there is no gradient. The 0.5 rad/s turn needs a coherent ±1.6 per side.

Independent per-wheel, per-step noise (std 0.45–0.85) almost never produces that differential. The 34,900 run most likely learned to turn early, while its exploration was still broad. The reward does favour turning: §10 replays and a 1 rad/s replay at 3,100 show 4.9 vs 2.3 per step. So the problem is getting through the deadzone, not the reward.

### Fix: `cg_v2_terms.skid_steer_shaping`, weight +1.0

- `diff = (a_FR + a_RR − a_FL − a_RL) / 2`, using the raw action, wheel columns 3, 7, 11 and 15.
- `reward = gate · clamp(sign(wz_cmd) · diff / tgt(|wz_cmd|), 0, 1) · unmet`, where:
  - `tgt = (3.5 + 9|wz|) / 5`, fitted to the sweep;
  - `unmet = clamp(1 − sign · wz_meas / |wz_cmd|, 0, 1)`;
  - `gate` = |vx_cmd| < 0.4 and |wz_cmd| > 0.2.

Why it is safe:
- It is linear in the action, so it gives a gradient inside the deadzone.
- It is capped at the measured need, so it gives no incentive to over-spin.
- It goes to 0 as soon as the robot turns, so a solved turn (or one done with the legs) is unaffected.
- Its maximum of 1/step is about 1/3 of the 2.8/step yaw-tracking gain of a real turn, so tracking stays dominant.
- It is active only on spot-turn commands: the turn lane at low vx, and the §10 agility lane, which is kept because it supplies real spot-turn magnitudes.

No physics, observation or action change. Tests: `tests/test_cg_v2.py::TestSkidSteer`, and 134 tests pass.

**Resume.** Resumed with `--resume` from model_2800, the best goal check on speed (3.076 / 3.013) with no extra falls. The 2,900–3,400 checkpoints stay in their folder.

**Watch.** spot05 and spot1 should be above 0.3 by about 3,800; flat speed must stay within 3 % of 3.076.

### The reboots are hardware instability, not the code

- Both crashes (about 16:05 and about 19:37) are hard resets: the journal stops with no shutdown entry.
- The kernel logged `mce: [Hardware Error]: Machine check events logged` at 15:24 and 18:40.
- Unrelated programs segfaulted randomly: dpkg-deb, libz inside Python, and tb_cg_important (pure Python, at 19:10). The 15–17 Nov boot had 12 MCEs and 7 segfaults.
- The CPU is an i9-14900K on microcode 0x133. This is the known Raptor Lake instability under sustained all-core boost.

Software mitigation, no root needed:
- The goal checker's MuJoCo rollouts are capped at 6 workers (`XT_GOAL_WORKERS`, 9 before).
- The goal checker and the curve mirror are pinned to the E-cores (CPUs 16–31) at nice 19, so the P-cores don't run 9 all-core loads every 200 iterations.

The real fix is in the BIOS (needs the user):
- Update the BIOS and select the "Intel Default Settings" power profile: PL1/PL2 253 W, IccMax 307 A.
- Disable XMP to test.
- Or disable turbo: `echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo`.

## 12. Round 3: why the scratch runs stalled, and fine-tuning 34,900 (2026-11-23 20:30)

### Root causes, all measured

1. **Two v2 terms punished the proven gait.**
   - Setup: 34,900 replayed with the command pinned (`outputs/diag/term_replay.py`).
   - At 3 m/s it earns 14.8/step under CG-Scratch and **5.2 under CG-V2**:
     - `wheelbase_floor`: −7.4. Its 3.0–3.6 m/s gate sits exactly where strokes must start, since strokes close the wheelbase.
     - `stance_width_adaptive`: −1.3 at 3 m/s and −3.8 at 5 m/s (±3 cm deadband).
   - Both scratch runs stalled at cap_x 3.4–3.5, the rolling ceiling.
2. **A late-run config applied from iteration 0.**
   - `CgCfg` is the config the 34,900 lineage *ended* with, not the one it started with. Its fixes were added at iterations 3,200, 4,500, 4,800 (desired_kl 0.01 → 0.005), 5,000, 6,000, 11,000 and 12,200 of that run.
   - `models/cg_scratch/model_2600.pt` is the same lineage early on. It trained at desired_kl 0.01, with LR 5e-5 at iteration 2,600. v2 at the same point was at the 1e-5 floor, so its updates were 5× slower.
3. **Exploration was costly.** At the same iteration, v2 action std was 0.34 (legs) and 0.76 (wheels), against the lineage's 0.435 and 1.03. Wheel noise of 3.8 rad/s sits right at the ±3 rad/s skid deadzone (§11).

### Decision (user, 20:15): fine-tune 34,900 with the v2 ideas

- **Removed:** `wheelbase_floor` and `stance_width_adaptive`. Collisions are still guarded by the skin, the virtual-collision term and the self-contact termination; the stock `stance_width` term stays.
- **Kept:**
  - CG floor at h/2 = 0.25 m;
  - CG over the wheel contacts (`cg_over_contacts`);
  - rear drive (`front_thigh_economy`, stroke leg weights front 0.7 / rear 1.3);
  - skin, virtual collision, trunk clearance, curbs, self-contact termination;
  - agility lane and skid shaping.
- **Cost of the kept ideas** to 34,900 at full strength: about 0.4/step at 3 m/s and about 1.5/step at 5 m/s, mostly rear drive. That is directed pressure, not a wipe-out.
- **New task `-CG-V2-FT`:** the same env with `CgV2Cfg.ramp_from_start`. The new terms ramp 0 → 1 over 500 iterations from the warm start; the replay at the start shows 0.000. The start is kept in `env._xt_speed_v2ramp`, so it survives a resume.
- **Band:** 34,900's own actor band buffers, with h_lo 0.24 → 0.25, so the actor input is essentially unchanged.
- **Curriculum and optimizer:** restored from the checkpoint (cap_x 7.4, cap_yaw 4.0).
- **KL:** stays at 0.005, the regime 34,900 converged in. 0.01 was the lineage's scratch-phase setting, and a larger step on a converged policy risks forgetting.
- **Seed:** `logs/.../cgv2/highspeed/2026-11-23_20-30-00_cg_v2ft/model_34900.pt`, byte-identical to `submission/final_weights.pt`.
- **Launch:** `V2_FT=1 MODE=v2 LOAD_RUN=2026-11-23_20-30-00_cg_v2ft LOAD_CKPT=model_34900.pt TARGET=50000 ./train_model.sh`.
- **Tests:** `TestRound3FineTune`; 137 tests pass.

### What must happen (check every 20–25 min; act after 1–2 bad checks)

- Goal checks must hold at or above the 34,900 baseline: 6.05 / 5.01 m/s, spot turns about 1.0, vy05 about 1.0, 0 falls, push survived. `n_regressions` must stay at 0.
- Watch `front_thigh_share` falling, and `support_inside_frac` and `cg_h_p01` holding.

**Risk to watch:** the self-contact termination is not ramped. In the mjlab replay at 5 m/s, 34,900 fired it 12 times over 64 envs × 5 s. MuJoCo eval tests showed no self-collision, so the contact model differs. If top speed drops at the first checks, this is the first suspect.

## 13. Round 3b: the self-contact termination cost speed (2026-11-23 21:00)

### Symptom

Two consecutive goal checks regressed. Flat speed went 5.93 → 5.86 → 5.83 m/s (−3.7 % vs 6.05) and 10 kg went 5.06 → 5.05 → 4.85. vy03_10kg went 0.87 → 0.73 → 0.75 (baseline 0.93). n_regressions went 1 → 3 → 4. Training was stopped at 35,556.

### Evidence

- **Gait (MuJoCo rollouts, flat 0 kg):** total leg power fell 532 → 479 W, mostly rear thigh, 118 → 91 W (−23 %). The front share rose 0.40 → 0.44, so it is not rear drive: the strokes got weaker.
- **Terminations (mjlab replay at a 6 m/s command, 64 envs × 5 s):** the self-contact termination fired 15 times for 34,900 and once for 35,500. The policy bought collision-free steps with stroke power.
- **The contacts** (`outputs/diag/selfcontact_probe.py`):
  - 52 of 66 are front calf against trunk;
  - all are real penetrations (dist −0.1 to −21 mm), force median 17 N, p90 192 N, and 47 % under 1 N.
  - The skin and virtual-collision terms read about 0, because they don't model calf–trunk.
- **MuJoCo evaluation:** 34,900 has 0 self-collision steps in all 7 goal scenarios (0 kg, 10 kg, push, fast turn, spot turn, both sidesteps), with min clearance 2.2 cm, calf to trunk. The contacts come only from training randomisation (payload COM, pushes, friction).
- **Penalty size:** the termination charged −250 (`fall`) from iteration 0 and was not ramped. That is about 3 orders of magnitude more than the count penalty, and it is what reshaped the gait.

### Fix

- `CgV2Cfg.self_contact_terminate = False`. The count penalty `self_collision` stays at −5 and reads the same sensor, so contacts are still discouraged, without a cliff.
- **Guard:** the goal checker now records `self_collision_steps` (summed `steps_frac` over the 9 MuJoCo scenarios) and treats it as a lower-is-better regression metric with tolerance 0. A checkpoint that starts self-colliding in evaluation can never become `best_noreg`. The baseline is 0.
- **Resume:** from 34,900 itself (the seed), not 35,000. 35,000 already had a −2 % speed loss and the vy03_10kg drop. The ramp restarts at 0.
- **Expect:** speed stays within 3 % at the first checks (no gait-reshaping cliff any more), and self_collision_steps stays at 0.
- **Watch next:** vy03_10kg. If it drops again without the termination, the next suspect is `cg_over_contacts`, which costs a sidestep 0.14–0.18/step.

## 14. Round 3c: keep the hardware safety, without the cliff (2026-11-23 21:30)

**User:** the self-collision rule exists because legs and wheels were coming close enough to collide, and the hardware can't be cleared like that. Stability matters as much as speed. Section 13 had turned the termination off. That fixed the speed loss but left a gap.

### What the coverage actually was

- The leg skin and virtual-collision terms cover only the **6 leg–leg pairs** (calf and wheel vs calf and wheel).
- **Nothing smooth covered leg–trunk.** That is exactly the pair that fired: 52 of 66 training self-contacts of 34,900 at 6 m/s were front calf vs trunk.
- So the only guard on that pair was the −250 termination. The policy got no gradient toward clearance, just a cliff, and it cut stroke power instead (§13).

### Fix: shape first, then enforce

1. **`knee_trunk_clearance`** (weight −6, the same shape as the skin): `Σ_legs ((0.04 − gap)/0.04)²`, ratio clipped at 3, ramped with the other new terms.
   - Gap = signed distance from 6 points along each calf (knee → wheel) to the trunk box (0.1781 × 0.10 × 0.057, base frame), minus the calf radius.
   - Validated against MuJoCo `mj_geomDistance` over 400 random stroke poses: default stance 13.6 vs 14.3 cm exact, 0 false fires, 0.06 % misses, bias +0.9 cm.
   - Size on 34,900 at full strength: 0 standing, −0.05/step at 3 m/s, −0.29/step at 6 m/s (where the contacts are), and −0.007 in the 2 rad/s spot turn.
2. **Self-contact termination back on**, armed once the new terms have fully ramped in (`self_contact_after_ramp`, 500 iterations). The barriers move the legs away first, so the termination is a hard safety rule without reshaping the gait in one go.
3. **Evaluation guards in the goal checker**, both no-regression metrics:
   - `self_collision_steps`, which must stay 0;
   - `min_self_clearance_m`, the smallest robot–robot geom gap over the 9 MuJoCo scenarios, which must not shrink more than 2 mm.
   - 34,900's closest pair is **FL wheel vs RL wheel at 2.6 mm** in the 2 rad/s spot turn: the "about to collide" case. The same-side skin (5 cm tyre-gap barrier) targets it, so this number is expected to **rise**.

### Monitors and resume

- New monitor `cg_v2/knee_trunk_gap_p01`, beside the existing `self_contact_rate`.
- Resumed from 34,900 (seed). Tests: `TestKneeTrunkAndGatedTermination`; 140 tests pass.

**Watch:** around 35,400, when the termination arms, `self_contact_rate` must already be low and `knee_trunk_gap_p01` rising. If speed drops right after arming, the barrier is too weak at speed, and the fix is a stronger barrier rather than removing the termination.

## 15. Round 4: where 34,900's speed limit actually is, and the rear-thigh drive (2026-11-23 22:00)

**User:** why can't we gain speed (thighs) while keeping stability? Everything trades one thing for another and nothing beats 34,900. Analyse properly first.

### Findings, all measured (`outputs/diag/`)

1. **Actuator saturation at top speed** (MuJoCo, 34,900 flat 0 kg, `sat_analysis.py`):
   - Calves are at their torque/speed limit 44–47 % of the time, |dq| p95 = 0.89–0.97 of their 9.5 rad/s no-load speed.
   - Wheels are at their limit 100 % of the time (rolling ceiling).
   - **Thighs are at their limit 0–0.7 % of the time**, |dq| p95 = 0.40 of 19 rad/s, mean |τ| 9–16 of 40 Nm.
   - Positive power: wheels 314 W, calves 272 W, thighs 69 W. The front thighs do net negative work (−36 W each).
2. **Leg geometry** (thigh 0.25 m, calf 0.221 m, knee backward, wheel 0.354 m below the hip). Rearward hub sweep per rad/s is 0.354 m/s for the thigh and 0.156 m/s for the calf.
   - Maximum sweep: **thigh about 6.7 m/s, calf about 1.5 m/s**. Calf-driven strokes cap speed at about rim 3.4 + 1.5 to 2.6, i.e. **5–6 m/s, which is 34,900's top speed**.
   - Passing 6 m/s needs thigh-driven stance sweeps: about 7 rad/s of thigh speed at 6 m/s, 38 % of its no-load speed.
   - Swinging the front thigh back puts the front knee about 3 cm under the trunk. That is exactly the calf/trunk contact of §13–14. **Rear** thigh sweeps move the knee behind the trunk, so the free lever is the rear thigh. This is the user's bio-inspired idea, confirmed by the geometry.
3. **Stance decomposition** (`stance_analysis.py`):
   - The gait is a bound: each wheel is on the ground 15–18 % of the time.
   - Rear stance sweep: thigh +1.98 + calf +1.00 + rim 2.87 ≈ 5.85 m/s (body 6.05). But the rear thigh averages only 16 of 40 Nm.
   - Front stance sweep is only 4.9 m/s (thigh 0.54, calf 1.17, rim 3.19), so **every front touchdown brakes**. The front thigh does −28 W in stance.
4. **Reward economics** (`marginal.py`; same policy, same 7 m/s command, ~100 robots spread across 0–6.9 m/s by terrain and payload):
   - **d(total reward)/d(vx) = +4.0/step per m/s.** All speed-growing penalties together come to about −0.44 per m/s (`neighbor_swing` −0.19, `action_rate`, `touchdown_slip`, `ang_vel_xy`, `lin_vel_z`).
   - No penalty wall holds speed back. The policy sits in a calf-stroke optimum it cannot leave by small steps.
5. **What faster robots do differently** (same run):
   - **Rear-thigh positive power correlates +0.91 with speed** (fastest quarter 72 W, slowest 27 W).
   - Calves +0.87, but they are saturated.
   - **Front thighs −0.17**: the faster robots use them less.
6. **`stance_leg_push` clips the leg sweep at 2.0 m/s**, which is exactly the calf-limited regime. Past 6 m/s the sweep must be 2.6–3.6 m/s, so the term gives no credit where it matters.

### Changes (minimal, each tied to a finding)

- **`rear_thigh_drive`** (new, weight +5): mean over the rear legs of `grounded · clamp(τ_thigh·q̇_thigh / 300 W, 0, 1)`. Positive rear-thigh work while the wheel is on the ground, i.e. propulsive work (findings 1, 2, 3, 5).
  - Gated by the forward command (ramp 3.6 → 4.4 m/s, as for `front_thigh_economy`) and ramped in with the new terms.
  - 300 W is reachable: 40 Nm × 7.5 rad/s.
  - Bounded: at about 15–25 % stance it is worth at most about 0.75–1.25/step, against `speed_beyond_rolling` 1.2 and `directional_progress` 4.8 at top speed. Tracking stays dominant, and energy terms still charge internal work.
- **`stance_leg_push.v_max` 2.0 → 4.0** (finding 6).
- **Kept unchanged:** everything else, including `front_thigh_economy` (front braking, findings 3 and 5), the CG and clearance stability terms, the knee/trunk barrier and the armed self-contact termination.

### Measurement noise, and what to check

- Within one MuJoCo rollout the 3-second speed mean varies by only 0.02–0.07 m/s. Checkpoint-to-checkpoint differences are real policy changes: the fine-tune moves top speed ±3 % within about 100 iterations.
- **Watch:**
  - in the goal rollouts, rear-thigh positive power rising above 34,900's 61.6 W, calf saturation falling, and front-stance sweep or braking improving;
  - flat speed rising above 6.05;
  - base height not sinking during the run (the §14 run's 35,000 crouched 0.43 → 0.39 m and slowed);
  - all safety metrics (self-collision 0, clearance ≥ baseline) and stability metrics (falls, push, roll) holding.

## 16. Reward audit, and round 4b: the 3-wheel rule of cg_over_contacts (2026-11-23 22:20)

### Round 4 result so far (resumed from 34,900 at 21:37)

- **35,400 is the best checkpoint yet:**
  - flat **6.22** m/s (34,900: 6.05) and 10 kg **5.12** (5.01);
  - push roll 1.6° (2.1°); clearance **21.2 mm** (2.6 mm);
  - turns about 1.0, falls 0, self-collision 0;
  - MuJoCo mechanics: rear-thigh +power 61.6 → **74.4 W**, front stance sweep 4.91 → 5.06, rear 5.85 → 6.12, base height steady at 0.46.
- **Sideways regressed on three checks running:** vy03_10kg 0.825 / 0.704 / 0.807, vy05 0.907 (baseline 0.93 / 1.04). The earlier fine-tune runs showed the same drop.

### Cause

- **Fewer steps:** in the MuJoCo sidestep with 10 kg, RL lift-offs fell 3.0 → 2.0 per second and vy fell 0.278 → 0.211.
- **The cost comes from the 3-wheel case.** About 100 % of the `cg_over_contacts` penalty comes from 3-wheel phases; the 2-wheel line rule contributes about 0.001/step in every regime (`outputs/diag/support_probe.py`).
- **The geometry makes this a tax on stepping.** Lifting one corner of the rectangle leaves a triangle whose long edge passes through the centre, so a centred CG point sits on the edge. The 3-wheel median margin is +1 to +2 cm, against a required +2 cm inside.
- **The rule is inverted.** With 2 wheels down (less support) the point may be 30 cm off the line, but with 3 (more support) it must be 2 cm inside. The rule taxed exactly the single-leg steps of a sidestep: 0.16/step at side 0.3, and 0.84/step in a 3 m/s turn.

### Fix

- **`CgV2Cfg.support_margin_m` +0.02 → −0.04:** charge only when the dynamic CG point is more than 4 cm outside the 3-wheel triangle.
- **Effect** (re-evaluated on the same data): sidestep 0.16 → 0.008–0.012/step, turn 0.84 → 0.036, cruise 0.23 → 0.022. Real excursions are still charged (the top-speed tail at −7.5 cm, pushes and hard turns at 4–9 cm outside per the term's own evidence), so the stability purpose stays.

### Reward audit (`outputs/diag/audit.py`, 72 terms; 34,900 over 9 regimes, plus 494 training iterations)

1. **Redundant clusters** (step-level correlation):
   - forward-speed tracking ×6 (`track_lin_vel_x`, `_filtered`, `_lin`, `track_avg_lin_vel_xy`, `low_speed_linear`, `com_forward_progress`): 0.72–0.91;
   - forward progress ×3 (`directional_progress`, `straight_line_bias`, `speed_beyond_rolling`): 0.79–0.88;
   - yaw ×2: 0.95; lateral ×2: 0.84; smoothness ×3: 0.73–0.75; landing ×2: 0.74; collision skin and virtual: 0.72; stand ×2: 0.78.
   - **Kept in the fine-tune.** Duplicates act as one larger weight. Removing them shifts the optimum 34,900 converged to, and every such shift so far moved speed by ±3 % with no benefit. For any future from-scratch run, merge them (about 13 fewer terms).
2. **Inactive in training:** `hip_thigh_overspeed` (0.0000), `position_stall`, `knee_clearance`, `skid_steer_shaping`, `self_collision`, `diagonal_stroke`, `stand_still` (all < 0.01/episode).
   - **Kept:** the safety and event guards (`self_collision`, `knee_clearance`, `fall`, `hip_excess`, `tip_margin_lateral`), which are zero while behaviour is good. **`hip_thigh_overspeed` is kept on purpose:** `rear_thigh_drive` speeds the thighs up, so this hardware guard will start to matter.
   - **Removed:** `skid_steer_shaping`, a scratch-run crutch that is identically 0 while turning works (34,900 turns at 1.0). The agility lane stays.
3. **Charges the needed gait:** `neighbor_swing`, the largest penalty at top speed (−0.98/step, −0.19 per m/s). It penalises neighbouring legs airborne together, which a bound needs above about 4.5 m/s. **Proposed** (not applied without the user's OK): gate it off above the rolling regime. Stability stays guarded by `cg_over_contacts`, the tip margins, falls, and the push/roll goal metrics.

**Resume** from round-4 model_35400 (best), keeping the ramp state; the self-contact termination arms right away. **Watch:** vy05 and vy03_10kg recovering to baseline, speed holding 6.2 or better, push and fast-turn roll holding.

## 17. Round 4c: neighbour-legs rule faded out above the rolling regime (user OK, 2026-11-23 22:40)

- **Change:** `neighbor_swing` → `cg_v2_terms.neighbor_swing_gated`, which is the same rule × (1 − ramp(|cmd_vx|, 3.6, 4.4)).
- **Evidence:** §15–16. It was the largest penalty at top speed (−0.98/step for 34,900) and cost −0.19 per m/s across robots. It charges neighbouring legs airborne together, which the bound past the rolling ceiling requires.
- **Unchanged below 3.6 m/s:** walking, trotting, sidesteps and turns keep the full rule.
- **Verified on 34,900:**
  - 7 m/s: 0.000/step (was −0.98);
  - 3 m/s: −0.183 (unchanged);
  - sidestep: −0.064 (unchanged).
- **Stability at speed** stays guarded by `cg_over_contacts` (the −4 cm 3-wheel rule and the 2-wheel line rule), the tip margins, `ang_vel_xy`, `soft_landing`, falls, and the push and fast-turn roll goal metrics.
- **Restarted** together with §16, from round-4 model_35400 (best). The effects separate by regime: the gate acts only on forward commands ≥ 3.6 m/s, while the §16 3-wheel fix shows in sidesteps and turns.
- **Tests:** `TestNeighborGate`; 145 tests pass.

## 18. Round 4c reverted: the neighbour rule was holding the rear-drive bound (2026-11-23 23:12)

- **35,600** (200 iterations of 4b + 4c, from 35,400): flat 5.96–5.98 m/s (35,400: 6.12–6.22, so −4 %), 10 kg 5.05–5.13. MuJoCo rear-thigh +power 74.4 → **46.5 W**, front-thigh 4.9 → 9.5 W, front/rear stance sweep 5.08/6.05 → 4.89/5.74.
- **The rear-drive pattern collapsed in the speed regime**, which is where 4c acts (forward command ≥ 3.6 m/s). Without the neighbour rule the policy let the front pair fly and work more.
- **Noise check:** the same 35,400 checkpoint scored 6.124 / 6.209 / 6.218 across three goal checks (±1.5 %). The −4 % drop is beyond it.
- **Reverted 4c** (`CgV2Cfg.neighbor_gate = False`; the term stays available) and **resumed from model_35400**, per the user's rule (speed down ≥ 3 % → revert).
- **Kept 4b** (3-wheel margin −0.04): vy05 recovered 0.90 → **1.03–1.11**, at or above baseline 1.04.
- **Open: sideways with 10 kg** fell 0.78 → 0.65. Analysed in parallel (next section) before any change.

## 19. Round 4d: the armed self-contact termination is what cost speed; stronger barrier first (2026-11-24 00:00, user choice)

### Correction to §18

- Reverting 4c did not restore speed. From 35,400 with only 4b: 35,600 flat 5.80 / 10 kg 4.98, 35,800 5.86 / 4.91 (−5.5 %), with MuJoCo rear-thigh +power 75.6 → 39–49 W, the same collapse as with 4c.
- Common to every run from 35,400: **the self-contact termination armed at about 35,417.** Round 4's own checkpoints stopped at 35,400, before it armed. 4c was blamed wrongly.
- **Self-contacts at 6.5 m/s** (`selfcontact_probe.py`, 64 envs × 5 s):

  | Checkpoint | Contacts | Speed |
  |---|---|---|
  | 34,900 | 99 | baseline |
  | 35,400 (smooth knee/trunk barrier, termination not armed) | 62 (−37 %) | rising |
  | 35,800 (termination armed) | 14 (−86 %) | −5.5 %, rear-thigh +power −35 % |

  The contacts are still mostly front calf vs trunk; about half are grazes under 1 N.
- **The barrier removes contacts without costing speed. The armed −250 cliff removes the rest by cutting stroke power**, the same mechanism as §13.
- MuJoCo evaluation is unchanged: 0 self-collision, 21–24 mm clearance.

### Fix (user chose "stronger barrier first")

1. **`knee_trunk_clearance` weight −6 → −18.** Cost to 35,400's gait at −6: 7 m/s −0.46/step, 5 m/s −0.08, 3 m/s −0.03, sidestep −0.02, spot turn 0. At −18 it is about −1.4/step at top speed, and about −18 per leg-step at contact (gap 0): a steep gradient exactly where contacts happen, mild at 2–4 cm.
2. **Self-contact termination armed adaptively**, not at a fixed iteration:
   - an EMA (about 50 iterations) of the per-step training self-contact fraction is tracked in `env._xt_speed_selfc`, which persists through `--resume`;
   - the termination latches on once the EMA has stayed below 2e-5 for 100 iterations (training shows about 1e-4 now), or at the latest 3,000 iterations after the ramp, so the hard rule is guaranteed to arrive;
   - it is still unarmed during the ramp, and it never re-disarms;
   - monitors: `cg_v2/self_contact_ema` and `cg_v2/self_contact_armed`.
3. **Resume** from model_35400 (best). §16's 4b stays; 4c stays off (it was blamed wrongly, but it is not re-enabled without a separate test).

**Expect:** speed at or above 6.12 and rear-thigh +power about 75 W or more while contacts fall (training `selfC` and `kneeGap` rising); arming happens when contacts are near zero, with no speed drop at arming; MuJoCo self-collision 0 and clearance holding or rising.

## 20. Three resumes from 35,400 all lost ~5 % within 200 iterations (2026-11-24 00:28)

| Attempt from 35,400 | Config | 35,600 flat / 10 kg | Rear-thigh +power |
|---|---|---|---|
| A (22:44) | 4b + 4c + termination armed at 35,417 | 5.96–5.98 / 5.05–5.13 | 46.5 W |
| B (23:12) | 4b + termination armed | 5.80 / 4.98 (35,800: 5.86 / 4.91) | 39–49 W |
| C (00:03) | 4b + barrier −18, termination **never armed** (armed = 0) | 5.87 / 4.96 | 53.5 W |

- Attempt C rules out the termination as the cause of this drop. §19's attribution was wrong, as was §18's.
- **Common to all three:** 4b (3-wheel margin −0.04, skid off) and starting from 35,400.
- Round 4's own trend into 35,400 was 5.87 → 6.11 → 6.22 at 35,000 / 35,200 / 35,400, without 4b.
- Stopped. No further change without the user's decision.
- **Discriminating test** (proposed): resume from 35,400 with the exact round-4 config (4b off, knee barrier −6, termination unarmed).
  - If it holds at 6.2 or better, 4b costs speed and should be re-scoped (for example, applied only at slow commands).
  - If it also drops, 35,400 is a local peak, and continuing from it degrades regardless.
