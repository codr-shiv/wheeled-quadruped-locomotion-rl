# Why Terrain.py falls rose in S1 (measured 2026-11-29)

## CORRECTION (2026-11-29 21:15): the cause is the 10 kg corner payload, not the speed

The conclusion further down ("the falls come from the speed regime") does not hold. Two measurements:

**1. At equal trip speed our checkpoints recover ~10x worse than best_s2** (same pinned Terrain.py, flipped braking;
trip -> fall conversion by speed at the trip, `trip_speeds` of terrain.json):

| speed at trip (m/s) | 3.0-3.5 | 3.5-4.0 | 4.0-4.5 | 4.5-5.0 |
|---|---|---|---|---|
| best_s2 raw, flipped (seeds 300-395) | 5 % (60) | 7 % (54) | 2 % (53) | 6 % (65) |
| S0 all gates | 51 % (428) | 65 % (113) | - | - |
| S1 all gates | 45 % (73) | 62 % (259) | 63 % (419) | 56 % (94) |
| S2 gates 500 / 1000 | 71 % (7) | 70 % (27) | 70 % (27) | - |

Trips per run are similar (best_s2 1.25, S1 0.85-1.19). The policy is not tripping more; it fails to recover.

**2. Terrain.py ablation of S2 model_500** (cruise55, 16 seeds from 200, one evaluator ingredient off at a time;
wrapper `analysis/corner_lane_test/ablation/ablate.py` + `run_ablate.sh`, results `abl_*.json`; it patches only the
worker process, the pinned evaluator is untouched):

| Terrain.py with | falls /16 | trips | cruise m/s |
|---|---|---|---|
| everything (gate condition) | 12 | 20 | 3.50 |
| no 250 N shoves | 12 | 17 | 3.48 |
| all wheels mu 0.8, no friction shifts | 10 | 18 | 3.65 |
| no motor / sensor DR (kp, kd, effort, mass, damping, delay, noise, encoder bias) | 6 | 14 | 3.71 |
| **no payload** (Terrain.py: 10 kg at +7 / +7 / +14 cm in EVERY gamma-1 run) | **0** | 24 | **3.96** |

Without the payload the policy trips as often (24) and recovers from every trip, faster. Shove timing adds little
(S1: 38 % of falls within 1.5 s after a shove vs 25 % uniform).

**Why:** S0/S1 train the uniform payload box only (COM +-4.5 cm xy, -3..+10 cm z, 20 % zero), which gives the heavy
corner case to ~1 % of robots (AUTONOMOUS_RUN_REPORT fix 2). S2's corner lane gives it to 30 % of payload draws = ~24 %
of robots, ~6 % per corner. S2 is also KL-anchored (beta 0.1) to S1/model_500, a policy that never learned the case.
S2 gates: 45/72 at 500, 40/72 at 1000 (S1/500's gate was 18/72 on the same seeds).

**History to respect:** in the earlier lineage, corner exposure alone ("v3", lane 0.3) did NOT fix it: checkpoints
swung 7-41/72 because a fall cost only ~21 reward units, so risk paid. This pipeline already prices a fall at -250
from S1, which removes that cause; that is why more exposure is worth testing here, but it must be measured.

**Outcome 22:12: the offline test REJECTED lane 0.6** (branch 33/72 vs live S2 gate 1500 22/72; live gate 2000 42/72). S2 at 0.3 plus S3's motor / sensor DR carry the fix. Original proposal, for the record:

**Proposed fix (needs the user's approval; not applied):** `corner_lane` 0.3 -> 0.6 from S2 on (still all four
corners at the problem statement's +-7 cm / +14 cm envelope, not tuned to the hidden eval's corner).
Offline test prepared in `analysis/corner_lane_test/`:
- `pipeline_corner06.yaml` = `configs/pipeline.yaml` with only `corner_lane: 0.6` (resolved S2 env verified: only
  `corner_frac` differs; events, rewards, cap identical);
- `launch_branch.sh`: live S2 env vars, warm start live S2 `model_1000.pt`, 500 iterations, run name `cornertest06`
  (outside the orchestrator's `*_e2e_S2*` glob);
- `eval_branch.sh <ckpt> <tag> [workers]`: the gate's Terrain.py screen (24 seeds x 3 from 200) + fall anatomy.
- Control: the live S2 gate at 1500 (= model_1000 + 500 iterations at lane 0.3, same seeds).
- Accept if the branch's falls at +500 are clearly below the live gate 1500 with no audit / speed regression.

Not proposed now: payload in the critic (it observes no mass / COM; adding it changes the critic input, not possible
with a warm start mid-run).

---

*The original analysis follows; its Findings 1-3 (data) stand, its Conclusion does not.*

**The user's complaint:** "falls have actually increased". S0's final gate had 12/72 falls; S1's gates range 18-65/72,
and the S1 selection reached 97/288 vs S0's 53/288.

## Finding 1: the commands are not out of range
Gate exports clamp the forward command to the checkpoint's trained cap (`scripts/export_deploy.py`: "forward clamp
4.44 (checkpoint curriculum cap 4.44)"). The Terrain `cruise55` schedule asks for 5.5, but the policy receives ≤ 4.44.

## Finding 2: the same policy at the old speed is about as stable as S0
Run on the pinned Terrain.py, seeds 200-223 × 3 scenarios, 10 workers
(command in COMMANDS.md, outputs in `<scratchpad>/diag/`):

| policy | falls /72 | cruise |
|---|---|---|
| S0 model_6000 (cap 3.44) | 12 | 3.16 |
| **S1 model_4000 exported with `--vx-max 3.44`** | **16** | **3.34** |
| S1 model_4500 at its cap 4.44 | 63 | 3.61 |

## Finding 3: falls are trips at speed, converted to forward pitch-over or roll
Script: `scripts/fall_anatomy.py`. It reads the `tail` of each fallen run: the last 100 samples of
(t, x, y, z, v_fwd, yaw, roll, pitch, wx, wy, wz, cap).

- **Almost every fall starts with a trip:** smoothed speed drops ≥ 1 m/s within 0.5 s, from a wheel or leg catching.
  For example, S1/5500 had 63 of 65 falls with a trip.
- **How the robot goes down:**
  - pitch forward (nose-down): 21-55 per gate;
  - roll: 6-36 per gate;
  - backward falls: none;
  - low height or trunk-only falls: rare.
- **Speed 1 s before the fall:** 3.30 m/s in S0/6000, **4.1-4.3 m/s** in S1 gates.

**Trip → fall conversion by speed at the trip** (pooled: S0 gates 4000-6000, 360 runs; S1 gates 500-6000, 864 runs):

| speed at trip | S0 | S1 |
|---|---|---|
| 2.5-3.0 | 38 % (52 trips) | 60 % (5) |
| 3.0-3.5 | 49 % (187) | 45 % (73) |
| 3.5-4.0 | 77 % (30) | **62 % (259)** |
| 4.0-4.5 | — | 63 % (419) |
| 4.5-5.0 | — | 56 % (94) |

Trips per run: S0 0.76, S1 1.00.

## Conclusion
- **The policy did not degrade.** At equal speed S1 recovers from trips as well as S0, and better at 3.5-4.0 (the
  fall penalty and more training worked).
- **The falls come from the speed regime:** S1 cruises at 4-4.5 m/s, where trips carry ~1.6× the kinetic energy of
  trips at 3.3 m/s and are a little more frequent.
- **Nothing in S2-S5 targets trip recovery at speed.** They add the corner payload, DR, pushes and latency, which
  build general robustness.

## What follows (options; none applied, all need the user)
1. **(Recommended, no training change.)** At `final`, export the S5 winner and the accepted S6 step at several
   forward clamps (for example 3.6, 3.9, 4.19/4.44 and the S6 cap). Evaluate each on fresh seeds 300-395 and
   400-495, and ship the fastest clamp that passes the stability bar. Use `--vx-max` in `scripts/export_deploy.py`;
   `final()` currently exports at the stage's cap only, so this means extending `final()` and is a code change for
   approval.
2. **Training-side:** more obstacle or trip exposure at high speed in S2+. This changes the curriculum mid-run and
   needs an offline test (for example, a short branch from the S2 checkpoint, compared on 96 seeds) before the user
   decides.
3. The S1 selection picked model_500 (cap 4.19), the lowest-speed S1 candidate. That is consistent with the rule:
   falls first.
