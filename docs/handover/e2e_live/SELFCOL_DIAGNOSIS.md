# Self-collision: what causes it (measured 2026-11-29 21:40)

## Data
1. **Training terminations** (`Episode_Termination/self_collision`, per log window, from the event files):
   S0 0.24-0.29, S1 0.36-0.64, S2 0.41-0.55 (the earlier baseline's own run ~0.20); falls 0.006-0.03 in the same windows.
   The jump came within S1's first ~100 iterations, cap still 3.44 and leg action std almost unchanged
   (0.84 → 0.87).
2. **Probe** (`analysis/selfcol/selfcol_probe_e2e.py`, results `probe_S0_S1_S2.json`): S0/model_6000, S1/model_500
   and S2/model_1400, deterministic policy, all in the SAME S2 training env (training DR, corner lane, terrain
   levels 0-9, commands vx −1.5..4.19 / vy ±1 / yaw ±1.5), 1024 robots × 20 s, self-collision termination removed;
   at each episode's first self-contact: body pair from MuJoCo-warp's contact list, tilt, speed, commands, terrain
   level, base height, and whether a fall followed within 1 s.

| policy | first self-contacts | per 1000 robot-steps | fall within 1 s after | all falls |
|---|---|---|---|---|
| S0 model_6000 | 55 | 0.06 | 12 (22 %) | 13 |
| S1 model_500 | 47 | 0.05 | 14 (30 %) | 15 |
| S2 model_1400 | 37 | 0.04 | 9 (24 %) | 11 |

| kind (pooled, 139 events) | n | falls after | tilt (median) | speed / command vx | yaw cmd | terrain level | base height |
|---|---|---|---|---|---|---|---|
| **calf against its own hip** | **90 (65 %)** | 27 | **26°** | **1.85 / 3.88 m/s** | 0.33 | 6.5 | **0.28 m** (stance 0.44) |
| front wheel against rear wheel, same side | 20 (14 %) | 5 | 7° | 3.13 / 3.89 | 0.42 | 7 | 0.40 |
| thigh against trunk | 18 (13 %) | 2 | 8° | 1.35 / 3.24 | **0.74** | 5.5 | 0.41 |
| other leg-leg / cross wheels | 11 | 1 | — | — | — | — | — |

## What causes it
1. **Mostly the stumble collapse** (65 %): a high-speed command (3.9 m/s) on the hard terrain rows (6-9), the
   robot has lost half its speed, is tilted ~26° and the trunk has dropped 16 cm: a knee buckles fully and the
   calf meets its own hip link. It is the same event chain as the falls: 35 of the 39 falls in the probe were
   preceded by a self-contact within 1 s. Most collapses (~70 %) are recovered when the episode is allowed to go on.
2. **Front wheel stroking into the rear wheel** (14 %), upright at ~3.1 m/s: the leg stroke above the wheel limit
   reaches too far back. It will grow with speed (S6), as the earlier lineage found (fix 10 → 19-30 % on rough rows).
3. **Thigh into the trunk in turns** (13 %): yaw commands twice as large as in the other kinds.

**Why the training rate doubled at S1 although the policies did not get worse:** in the same environment the three
policies collide at the same or a lower rate (S2 lowest). What changed at S1 is the environment: yaw held at
±1.5 (S0 only reached ±1.0), vy held at ±1, wheel friction down to 0.15. More hard commands → more collapses and
turn contacts per step. (Inferred from the equal deterministic rates; not separately ablated.)

**Hypotheses rejected by the data:**
- *Fall-penalty loophole* (self-collision ends an episode without the −250, so the policy might "prefer" it):
  no sign. The rate did not rise from S0 to S2 under the same conditions, and 76 % of self-contacts are not
  followed by a fall.
- *Exploration noise*: leg std moved 0.84 → 0.87 at the jump.
- *Speed alone*: the jump preceded any cap increase.

## Fix (proposed; needs the user's go; nothing changed)
- **The main mode is the fall mechanism, so fix it with the falls:** the corner-lane change (S1_FALLS_DIAGNOSIS.md)
  and S3's motor / sensor DR target the collapse after a trip. Check it directly: run the probe on the branch's
  model_500 vs live S2 model_1500 (same env, ~10 min GPU) together with the Terrain.py screen.
- **Wheel-wheel at speed:** add the probe's same-side wheel-wheel rate to S6's step acceptance (no rise vs the S5
  winner), because S6 raises the stroke speed. Code change in `s6_accepts`, for approval.
- **Not recommended:** another clearance shaping term (fix 11 in AUTONOMOUS_RUN_REPORT acted too late and
  self-collisions rose); adding −250 to self-collision terminations (no exploitation found, and it would price
  the ~76 % recoverable contacts like falls).
- Probe gap: the payload mass per robot was not read correctly (field returned 0), so the payload's share in the
  collapse mode is not measured.
