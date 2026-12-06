# Speed push plan (drafted 2026-11-30 ~10:40, user: "plan it"; nothing run yet)

## Where we are
- `final.pt` = S5@4.19 (S4 checkpoint 1500): flat top speed 4.25 / 4.31 m/s (0 / 10 kg), obstacle cruise 3.89 m/s,
  16/576 fresh-seed falls (the earlier baseline 26/576). It stays the fallback whatever happens below.
- S6's only real step, S6_4.44 (cap 4.44, 500 iterations), reached 4.57 / 4.54 m/s flat and 4.18 m/s obstacle cruise,
  but was REJECTED: same-side front-rear wheel self-contacts 15 vs the S5 winner's 4 (selfcol probe, 972,800 robot-steps).

## Diagnosis so far (measured, `logs/pipeline/S6_4.44/selfcol.json` vs `logs/pipeline/S6/selfcol_S5_winner.json`)
| | first contacts | wheel-wheel (same side) | median speed at contact | median tilt | commands |
|---|---|---|---|---|---|
| S5 winner | 35 | 4 | 0.7 m/s | 11 deg | mixed (-0.9 .. 4.0) |
| S6_4.44 | 42 | **15** | **3.6 m/s** | **4.9 deg** (upright) | **4.0-4.4** (all but 2) |

- The new contacts are **upright, at top speed, at normal ride height**: the stroke reaches too far (front wheel back
  into the rear wheel or the rear forward), the "stroke reach" mode in SELFCOL_DIAGNOSIS.md, not a stumble.
- Earlier lineage, do NOT repeat: fix 11 (a front-wheel-gap SHAPING cost) failed: the pinch lasts ~0.1 s, the cost acts
  in its last 4-5 steps, and self-collision already ends the episode, so shaping could not remove it
  (AUTONOMOUS_RUN_REPORT "Why fix 11 cannot work"). Also: best-of-N winners look better than their neighbours
  (winner's curse), so a single 500-iteration candidate judged against a selected winner is a coin flip.

## Plan
**Phase 0 - finish the diagnosis (no training, ~1 h, GPU probe + CPU):**
1. Time course before each front-rear wheel contact (selfcol_probe history, as done for fix 11): which leg moves, hip /
   thigh / calf angles and rates, wheel speed, command; is it the front leg's backstroke or the rear leg's forestroke.
2. Front-rear wheel gap distribution at 4.0-4.4 m/s commands for S5 winner vs S6_4.44 (how often the gap gets small,
   not only contacts).
3. Does it appear in Terrain.py / the audit (self_contact_ticks in S6_4.44's gate audit), i.e. would the organisers'
   gate see it.

**Phase 1 - two candidate fixes, each tested OFFLINE as a branch first (outside the pipeline lineage):**
- **A (orchestration only, most reproducible): longer S6 steps with several candidates.** `command.s6_steps.iters`
  500 -> 1000 (gates at 500 and 1000), and a step is accepted if ANY of its gated candidates passes all S6 checks
  (fastest passing wins), instead of judging one selected candidate. Gives the stroke time to adapt and removes the
  one-candidate coin flip.
- **B (training, only if Phase 0 shows a specific stroke-reach mechanism): a constraint, not a shaping cost.** E.g.
  CaT-style constraint-as-termination on the same-side front-rear wheel distance at speed, or a hard kinematic margin
  derived from the measured contact geometry. Chosen from Phase 0's data; never a lower stance (user rule).
- Branch test: from the S5 winner at cap 4.44 (and 4.69), 1000 iterations; judge on the selfcol probe (wheel-wheel not
  above the S5 winner beyond noise), P1 top speed, 288 broad-screen runs at 0 and 40 ms, audit. Cost ~1.5-2 h each.

**Phase 2 - run it through the pipeline (needs the user's go):**
- Put the accepted change into `configs/pipeline.yaml` (S6 settings only), archive the current S6 attempt and `final`
  (moved out of logs/him_rsl_rl, `run_dirs` ignores ABORTED), `[decision]` line, `train/run_pipeline.py run`: it re-runs
  S6 from the S5 winner and then `final` (which keeps the current final.pt's variants as candidates, so it can only
  ship something at least as good on fresh seeds).
- Cost: S6 ~40-80 min per step x up to 7 steps + final ~2 h. Realistic outcome if B works: cap 4.94-5.44, flat
  ~5.0-5.5 m/s.

## Reproducibility (see also REPRODUCIBILITY.md)
- Every change goes through config / code at a stage boundary (S6 is the last stage, so S0-S5 stay exactly as run);
  the offline branches are outside the lineage, like analysis/corner_lane_test/.
- The current `final.pt` and its whole lineage must be COMMITTED before any of this (nothing is committed since 071c281).

## S7 "top speed" (user 2026-11-30 ~10:50: train commands up to 7.5 m/s as a stage after S6) - planned, not built
- Note: commands above the cap are already SAFE (final.pt clamps the forward command to its trained cap; a 7.5 stick
  gives the cap). S7 is about actually reaching higher speed. Wheels alone top out at 3.44 m/s; above that only leg
  stroking under the official knee curve adds speed; the earlier lineage reached ~5.8-6.0 m/s flat; 7.5 is unmeasured.
- Design: continue the forward cap past S6's last accepted step in +0.25 m/s steps up to 7.5, 1000 iterations each,
  warm start from the previous accepted step; every step judged like S6 (falls not significantly worse, 40 ms falls not
  higher, wheel-wheel contacts not up, P1 flat top speed beats the previous step); the first rejected step ends S7; the
  final clamp = highest accepted cap. Asking far above the trained cap made the policy stop stroking (measured 2026-11-29),
  hence the gradual steps with P1.
- Phase 0 addition: joint-speed / torque headroom at top speed for the current policy -> estimate of the reachable max.
- Order: Phase 0 -> S6 fix (Phase 1/2) -> S7 -> final. Cost ~1 h per S7 step (+ final ~2 h).
- Reproducibility: S7 is a new stage in configs/pipeline.yaml after S6; S0-S6 stay as run; one command runs to final.

## Phase 0 results (2026-11-30 ~11:30; no training)
1. Speed ceiling = the KNEE: at 4.57 m/s (S6_4.44, speed probe) rear calves p95 joint speed = 1.00 of their limit
   (official knee 2tau(2w): zero torque at ~12 rad/s), front 0.86-0.89; thighs 0.29-0.35; hips < 0.1; wheels torque-saturated.
2. Front-rear wheel contact mechanism (train/eval/ww_probe.py, logs/pipeline/S6/ww_probe/): in the 4 steps (0.08 s)
   before contact the same-side gap closes 0.54 -> 0.16 m: FRONT thigh swings back (5-7.5 rad/s) with a fast KNEE
   EXTENSION (13 rad/s, S5 winner 8) = stance push-off; REAR thigh swings forward (6-7 rad/s) = swing; hips ~0. A
   timing/reach effect of the diagonal trot at long strides.
3. S6's selfcol check was unlike-for-like: reference probed at its cap 4.19, step at 4.44. Same env, both at 4.44:
   S5 winner 17 vs S6_4.44 26 first wheel-wheel contacts = within noise (s6_accepts -> 'ok').
4. But S6_4.44 is less stable: 288-run selection 42/288 vs the S5 winner 9/288 (S6's falls check uses the 72-run gate,
   15/72 vs 5/72, too coarse). Terrain.py cruise (12 seeds): S6_4.44 3 wheel-wheel contacts, 2 falls; S5 winner none.
5. Hip-calf self-contact (< 1 mm, knee flexion) in nearly every Terrain.py cruise run for the earlier baseline (11/12), final.pt
   (12/12) and S6_4.44 (9/12 first contacts); no falls; audit (flat) never sees it. Report item, not a speed blocker.

## Revised plan
- A (orchestration): selfcol reference probed at the step's cap; S6 falls judged on the 288-run selection (as P3).
- B (training, offline branch first): knee-speed headroom penalty (calf |dq| above ~80 % of its curve's zero-torque
  speed) to move stroke power to the thighs -> compact, higher-frequency stroke; targets the speed ceiling and the
  wheel reach together (unlike fix 11, which penalised the gap itself, too late). Branch: S5 winner, cap 4.44,
  1000 iterations; judged on ww_probe like-for-like, 288-run falls, top speed, knee use. ~1.5-2 h.
- If B works: A + B into S6's config, re-run S6 -> S7 (to 7.5) -> final via the pipeline (S0-S5 unchanged).

## Branch B result (2026-11-30 ~12:05): REJECTED (degraded)
`branch_s6_kneeB` (knee_headroom weight 50, frac 0.8; S5 winner -> cap 4.44, 1000 it), eval `logs/branches/eval/branch_s6_kneeB/`:
falls 8/288 (1.4-5.4 %), cruise **1.34 m/s**, wheel-wheel contacts 5, flat top speed **1.78 / 1.65 m/s** (0 / 10 kg), rear
knee p95 0.75. The policy gave up speed (training error_vel_xy 2.2-3.0, wide-kernel reward ~0.08 vs ~2.3): fewer falls
and contacts only because it barely moves.
Cause: calibration error (mine): the term was calibrated on easy terrain (calibration env used the default terrain start);
training carries the rough terrain levels (mean ~5.8) where the knee works as suspension. In training the term cost
1.7-2.5 /s (estimate 0.36 /s), so it punished terrain absorption, not only the push-off stroke.
Next candidate B2 (needs the user's go): penalty only while the command is above the wheel limit (3.44 m/s, the stroking
regime), weight recalibrated on the training terrain levels (~5-10). Control branch result pending.

## Branch B2 launched (2026-11-30 ~12:20, user go)
`configs/branches/s6_knee_headroom_B2.yaml`: knee_headroom weight 10, frac 0.8, gate = wheel limit (only robots
commanded above 3.44 m/s pay it). Recalibration: B's logged 1.7-2.5 /s was mostly episodes ending early (logged as
episode sum / max episode length) and exploration noise (the stochastic actor doubles the term vs the deterministic
one: 0.0041 vs 0.0019 on rough terrain); offline numbers understate the training cost by ~2-10x, so the weight is
chosen safe at the worst case (~0.2 /s steady at a B-size blow-up, vs 2-3 /s tracking; a push-off spike still costs
~1 /s that step). Same launcher / env / evaluation as B and the control; run `branch_s6_kneeB2`.

## B3 measurement (2026-11-30 ~12:45; train/eval/knee_work_probe.py, logs/pipeline/S6/knee_work/S6_4.44.json): B3 DROPPED
Knee samples above 80 % of the knee's zero-torque speed (S6_4.44, S6 env, rough levels 0-9):
- the knee DRIVES the motion (P = tau * dq > 0) in 81-87 % of them and does 91-97 % of the |work| positively, at every
  commanded speed and on smooth (levels 0-2) and rough (5-9) ground alike: near its limit the knee is propulsion, not
  suspension. Branch B therefore removed propulsion (not mainly suspension) and the policy stopped stroking. A
  positive-work penalty (B3) would hit the same samples: dropped.
- In the 4 steps before 20 same-side wheel-wheel contacts the front knee was above 80 % in only 17 of 80 steps and
  driving in only 4 of those: the contacts are NOT caused by a motor-driven knee push-off (the Phase 0 reading from
  median joint speeds was wrong). Knee penalties are the wrong lever for the contacts; B2 is expected to lose speed too.
Remaining route: A (orchestration only): wheel contacts judged like for like, S6 falls judged on 288 runs, longer S6
steps; decided by the control branch (plain S6, 1000 it) result.

## Control result (2026-11-30 ~13:00): plain S6 at cap 4.44 for 1000 iterations
falls **122/288** (36.8-48.1 %), cruise 3.94, same-side wheel contacts 42 (only 3 followed by a fall), flat top speed
**4.98 / 4.86 m/s**, rear knee p95 1.11. More training at a higher cap buys top speed but falls go 9 -> 42 (500 it) ->
122 (1000 it), obstacle cruise does not improve. Route A (longer steps) fails alone. The wheel contacts are not the
main cause of the falls. Term C (user idea: hips keep same-side wheels laterally offset >= 7 cm at commands > 4.0 m/s)
can remove the contacts but not these falls; the falls at speed need their own diagnosis (trip type / speed / payload
corner; KL anchor; terrain levels).

## Fall diagnosis (2026-11-30 ~13:20; train/eval/fall_diagnosis.py, logs/pipeline/S6/fall_diag/; no training)
Same 288 broad-screen runs:
| | S5 winner | S6_4.44 (500 it) | control (1000 it) |
|---|---|---|---|
| trips per minute | 1.53 | 1.59 | 1.82 |
| trip -> fall at 4.0-4.5 / 4.5+ m/s | 2 % / 3 % | 10 % / 9 % | 22 % / 35 % |
| falls with front / rear corner payload | 8 / 1 of 144 | 37 / 5 | 101 / 21 |
| how it goes down | 5 pitch, 4 roll | 12 pitch, 29 roll | 46 pitch, 76 roll |
Not the speed itself (the S5 winner recovers 97 % of trips even at 4.5+): S6 training erodes trip recovery with a
front-corner payload (rolls over) while it learns flat speed.
Why training does not stop it: in the training env falls almost never happen (fell_over ~0 per window in S4 / S6),
while self-collision terminations climb in S6 (0.33 -> 0.50; control 0.42 -> 0.71). With the self-collision
termination removed (selfcol_probe, S6 env, cap 4.44): S5 winner 38 first self-contacts, 10 falls, 9 of them within 1 s
after a self-contact; control 77 contacts (38 wheel-wheel), 23 falls, 20 after a self-contact. ~90 % of falls start as
a self-contact, which in training ENDS the episode as self_collision: the fall and its -250 never happen in training,
and recovery after a leg touches the body is never practised.
Candidate D (training change, offline branch like the control): S6's self-collision termination replaced by a
per-contact penalty (e.g. -50), so the episode continues and a real fall pays -250. Needs the user's go.

## In-depth: how to get speed without losing stability or adding self-contacts (2026-11-30 ~13:00)
### Where speed comes from (speed probe, flat, 0 kg)
| policy | flat top speed | stride Hz | thigh amp (rad) | knee speed p95 / limit | wheel speed p95 / limit |
|---|---|---|---|---|---|
| S5 winner (clamp 4.19) | 4.24 | 3.45 | 0.18 | ~1.0 (rear) | 0.89 |
| control (1000 it, cap 4.44, cmd 5.0) | 4.98 | 3.74 | 0.25 | 1.11 | 0.89 |
- The wheels are saturated for everyone (DC law: torque-saturated, rotation pinned at 0.89 of the limit, hub ~3.44 m/s).
  Every m/s above that is leg stroke: faster (3.45 -> 3.74 Hz) and wider (0.18 -> 0.26 rad thigh) strides.
- The knee is the speed limiter (at / past its zero-torque speed); thighs use ~30 % of theirs. Penalising the knee
  (B, B2) removes thrust (the knee near its limit is > 90 % propulsive): not a viable lever.
### What costs stability at speed (fall diagnosis above)
- Not tripping more (1.5-1.8 trips/min for every policy) but recovering worse: trip -> fall 2-3 % (S5 winner, even at
  4.5+ m/s) -> 10 % (S6 500 it) -> 22-35 % (S6 1000 it), mostly ROLL with a FRONT-corner payload.
- More training at the same cap made it worse (42 -> 122 / 288): it is DRIFT away from S5's recovery behaviour under
  the speed reward, not under-training.
- Training never sees those falls: ~90 % start as a self-contact, which ended the episode (self_collision) before the
  fall and its -250.
### Levers, ranked by evidence (and status)
1. **D: self-collision as a penalty, not a termination** (running: `branch_s6_selfcontactD`): lets training see and pay
   for falls at speed and practise recovery. Directly targets the measured mechanism.
2. **C: same-side wheel lateral offset >= 7 cm above 4 m/s** (running on top of D: `branch_s6_DplusC`, weight 1.0;
   today median offset 3.4 cm, cost ~0.9 /s at speed): removes the wheel-wheel contacts at their geometry.
3. **E: stronger KL anchor in S6 (beta 0.1 -> 0.3) on top of D** (queued: starts when a GPU slot frees): the falls come
   from drift away from the S5 winner's recovery; a stronger anchor keeps it while the speed reward adds stroke.
   Config-only, low risk; may slow the speed gain.
4. Front-corner payload exposure in S6 (corner_lane per-stage map, e.g. S6: 0.5): falls are 101/144 on front corners;
   only meaningful once falls are paid for (after D). Candidate after D's result.
5. Thrust: a thigh-led stroke (thighs have ~70 % speed headroom) via a positive incentive, not a knee penalty.
   Speculative; only after 1-4 give a stable base.
6. Orchestration (A): judge S6 / S7 steps on 288-run falls and like-for-like self-contacts; longer steps only with an
   anchor (more training alone drifts).
Not levers: wheel speed (hardware-saturated); lowering the stance (user rule).
Note for the real 100 m dash (60 % of the score, open grass, standing start): flat top speed counts most; the
Terrain.py screen (10 cm obstacles, 10 kg corner, 250 N shoves) is a deliberately hard stability check.
