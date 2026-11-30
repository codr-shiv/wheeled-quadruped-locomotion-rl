# Speed push plan (drafted 2026-11-30 ~10:40, user: "plan it"; nothing run yet)

## Where we are
- `final.pt` = S5@4.19 (S4 checkpoint 1500): flat top speed 4.25 / 4.31 m/s (0 / 10 kg), obstacle cruise 3.89 m/s,
  16/576 fresh-seed falls (best_s2 26/576). It stays the fallback whatever happens below.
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
