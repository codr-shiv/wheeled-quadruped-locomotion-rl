# Heading hold — what happened, what we built, and which file does what

_Written 2026-11-13. For the team. Plain language first, details after._

## 1. The problem, in one paragraph

When the robot is told "drive straight" it slowly veers off course, and the
veer grows forever (we measured up to ~96° of heading error with a payload).
This is NOT an IMU bug — the IMU data was always in the correct (body) frame.
The real cause: the policy's inputs (gyro, gravity direction, joint states)
contain **no compass**. A gyro says "you are turning right now", never "you
have turned 15° since you started". So once a payload or friction nudges the
robot off line, nothing in the network can notice or undo it. During
training, the simulator itself corrected the heading from outside (mjlab's
`heading_command` recomputes the yaw-rate command from the true heading every
step). At deployment nobody did that job, so the robot drifted.

## 2. The fix, in one paragraph

Put the corrector back. A small loop estimates the robot's yaw and, whenever
the commanded yaw rate is zero, replaces that command with
`clip(2.0 × heading_error, ±0.5 rad/s)` — a gentle "turn back on line"
instruction, always inside the command range the policy was trained on. The
network itself is **unchanged**; it just receives smarter commands, exactly
like in training. We built this twice: once as an opt-in flag on our own
test scripts, and once baked inside `submission/final.pt` so it works when
the organisers run the model.

## 3. What changed, file by file

| File | What it is now |
|---|---|
| `scripts/export_heading_hold.py` | **The wrapper source.** `HeadingHoldActor` wraps any TorchScript actor with the heading loop; running the script produces a wrapped `.pt`. This is what built the current `submission/final.pt`. |
| `submission/final.pt` | The iteration-10,100 actor **plus** the wrapper. Same interface (360-d obs in, 16-d action out). SHA in the model card. |
| `submission/deploy.yaml` | Unchanged contract **plus** a new `stateful_wrapper:` block declaring the wrapper's hidden state, as the export contract requires. |
| `submission/MODEL_CARD.md` | Describes the wrapper, its validation numbers, updated SHA256s, and what to do if only the bare weights are deployed. |
| `submission/final_weights.pt` | **Untouched.** The bare actor without the wrapper. If anyone deploys from this, the drift returns unless they add the loop in their command source. |
| `scripts/sim2sim_mujoco_dhav1w.py` | Has a `HeadingHold` class and a `--heading-hold` flag (opt-in, default off) for our own runs. Also fixed: the headless (non-`--analyze`) path used to crash on missing probes. |
| `scripts/eval_extreme_ps_200.py` | Same `--heading-hold` / `--heading-gain` flags for the randomised Monte-Carlo evaluator. |
| `scripts/live_mujoco_dr.py` | Same flag for the interactive viewer; the `C` key re-anchors the hold along with the drift display. |
| `docs/heading_hold_explained.md` | This document. |

## 4. How the wrapper works (the 30-second version)

Every control step, inside `final.pt`, before the actor runs:

1. **Estimate yaw** by integrating the gyro value that is already in the
   observation (index 35, unscaled by ÷0.25) at the 0.02 s policy step.
2. **If the incoming yaw command is ~0** (|wz| ≤ 0.02): overwrite the yaw
   command slots the actor sees (indices 2,5,8,11,14,17 — all 6 history
   frames, kept consistent via a ring of past outputs) with
   `clip(2.0 × wrap(target − yaw), ±0.5 rad/s)`.
3. **If the incoming yaw command is non-zero**: change nothing at all — the
   actor's output is bit-identical to the unwrapped model (verified) — and
   re-anchor the target heading to wherever the turn ends.
4. **Detect a new episode** (the evaluator backfills the first observation
   with 6 identical frames — something that never occurs mid-run) and reset
   all state. A false reset merely re-anchors the hold: harmless.

Gain 2.0, not training's 0.5: the policy under-responds to tiny yaw commands,
leaving steady-state error. Measured on flat 20 s straight runs — mean
|heading drift| / lateral drift per 10 m: no hold 15.0°/1.30 m, k=0.5
7.1°/0.72 m, k=1.0 3.6°/0.42 m, **k=2.0 1.0°/0.16 m**. The output is clipped
to the trained ±0.5 rad/s either way, so it stays in-distribution.

## 5. Validation (wrapped vs bare, paired, same seeds)

| Check | Bare | Wrapped |
|---|---|---|
| Flat battery (25 cmds: fwd/lat/yaw) | 0 falls | 0 falls; speeds equal; yaw runs **bit-identical** |
| Terrain battery (flat/uneven/stairs) | 1 stair fall | 0 falls |
| 20 s straight drive, lateral offset | 1.69 m | **0.15 m** |
| PS-randomised ×120 (payload, 250 N push): falls | 0% | 0% |
| … straight-dash lateral drift per 10 m | 1.39 m | **0.72 m** |
| … corner-payload lateral drift per 10 m | 1.75 m | **0.69 m** |
| … yaw tracking error on forward runs | 0.077 | 0.059 |

Caveats we logged honestly: the strict any-contact self-collision flag flips
on ~9% more randomised runs (all grazes touching <1% of steps, mean contact
fraction 0.0030→0.0035, several cases flip the other way — trajectory chaos,
not a mechanism; the bare model already trips this strict detector in 30% of
runs, which is a **training** issue to fix, independent of the wrapper). The
report's "max vx 4.97→4.63" is an exclusion artifact: the fastest paired case
actually ran 4.97→**5.00** but was excluded from the wrapped maximum by a
grazing-contact flag.

## 6. Why we did this at all (the score, honestly)

The leaderboard entry (team 8914: fell=yes, 2.59 m/s) was most likely scored
on the **old rolling-baseline model** — the current run-14 model was pushed
only 39 minutes after run 13, late on Nov 8, and the rolling baseline is the
only pushed model whose behaviour (3.25 m/s plateau, 24% fall rate under
randomisation) matches the scored line. The published evaluator measures
speed in the robot's own body frame, which drift cannot reduce. BUT we
cannot see the organisers' actual harness, and two drift mechanisms remain
possible: a world-frame speed measurement pays cos(heading error), and a
drifting robot can wander off a bounded terrain strip and register as a fall
(it wanders 1.6 m per 10 m on average, up to 4 m, under payload). The wrapper
hedges both for free, and it matters regardless on the two hardware dash
attempts, where veering off line can end an unrepeatable run.

## 7. What you can do now

```bash
# Rebuild the wrapped submission from any TorchScript actor
python scripts/export_heading_hold.py <bare_actor.pt> --out final.pt --gain 2.0

# Verify the submission artifact loads and has the right interface
python scripts/export_final.py --check submission/final.pt

# Watch the hold work in our own sims
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  --policy submission/final.pt --duration 20 --cmd-vel 0.5 0 0          # wrapped: ~0.15 m lateral
python scripts/eval_extreme_ps_200.py --model <bare.pt> --heading-hold  # script-side loop on a bare model
```

## 8. Open items (the real score levers)

1. **Commit the changes** — everything above is uncommitted until the team
   says go (repo rule: never commit without asking).
2. **Tell the organisers** one line: the submitted TorchScript contains a
   declared stateful heading hold (deploy.yaml `stateful_wrapper`).
   Disclosure beats surprise; it also answers whether a heading loop is
   allowed on the hardware dash.
3. **Confirm which commit they scored** — if it was the rolling baseline, the
   current model should score ~5 m/s with no falls on the next run.
4. **Fix the real fall risk: stairs** (2/17 falls in our battery) — the one
   change that moves us from unranked to ranked.
5. **Investigate self-collisions** (30% of randomised runs graze, bare or
   wrapped) — if the organisers' detector is strict, this flips our
   "self-collision: no" to "yes".
