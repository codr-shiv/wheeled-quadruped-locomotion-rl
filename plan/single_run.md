# Single run: best-guess recipe ("R1")

> **Update (2026-11-06): R1 cancelled at iteration about 780, replaced by R1b from scratch.**
> - **What happened:** R1 (warm start + mirror augmentation + leg std 0.6) collapsed. Seed 1 had 84% of episodes ending in a fall; seed 2 had 15% falls. The ladder never left 0.5 m/s, and the symmetry loss rose 2 → 14.
> - **Likely cause:** rsl_rl's augmentation reuses old log-probs for mirrored copies, which assumes a near-symmetric policy, and the E2 donor isn't symmetric.
> - **Current run:** task `…-E2-R1b`, i.e. R1 without mirroring, **from scratch** (no donor, initial std 1.0, which also suits an emergent gait). 8192 robots, **6000 iterations, about 10-11 h**.
> - Drift is to be fixed later with a gentler method (mirror loss).

**Base:** commit `217a2a6` (`approach/hs_speed`), task `xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2` (stock MLP, flat ground, tracking-gated speed ladder).
**Start:** `--warm_start` from the teammate's Baseline-E2 `model_1798` (same network and input/output sizes, so it loads strictly). A copy lives in `ws_hs2/donors/baseline_e2_1798/`.
- **Not `--resume`:** the old ladder's level index would point at the wrong speed on the new ladder.
- **Leg action σ reset to 0.6 after loading** (wheels keep theirs): the donor's converged, low σ would barely explore the new leg behaviour.
- The critic recalibrates to the new rewards within a few hundred iterations.
**Goal:** see how far one well-chosen run gets past the 3.4 m/s wheel ceiling.

## What changes (6 items; each is the strongest-evidence fix for a known blocker)
| # | Change | Blocker it removes | Evidence |
|---|---|---|---|
| 1 | **Speed ladder to 7.0 m/s** (… 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0), with the tracking kernel std_max = 2.8 (0.4 × 7) and the progress cap at 7.5 | The robot never trains above 5 m/s; the kernel must scale with the cap or standing still wins | Hound trained to 7 to run 6.5; repo comment K5 |
| 2 | **Looser promotion at high rungs:** relative error ≤ 0.35 (instead of 0.25) for rungs ≥ 4.0; survival rule unchanged | At 5 m/s a wheel-capped 3.4 gives 0.32 error, so the ladder sticks and the robot never sees fast commands | Our curriculum analysis (W4) |
| 3 | **Speed-gated air penalties:** `wheel_air_dwell`, `wheel_contact_cycles`, `soft_landing` × g(v_cmd), with g = 1 below 3.0 m/s, fading linearly to 0 at 3.6 m/s | The stock reward forbids any wheel in the air beyond 10 ms, so legs can never propel. **The key change.** | K3; teammate's runs plateau with idle legs; xTerra's 5.54 shows legs can work |
| 4 | **ACS:** new forward commands drawn from [v_now − 1, v_now + 1] m/s, within the ladder; the 25% at-cap lane stays | Commands jumping far above what the body can do lead to "stand still" or flailing; it also gives a natural standing-start ramp | BlackPanther2: +1.4 m/s, smoother; fixed schedules collapsed |
| 5 | **Left-right mirror augmentation** (rsl_rl's built-in symmetry hook) | The baselines drift off the track at speed (83/128 out of bounds at 4 m/s) | Mittal 2403.04359 |
| 6 | **Tracking weight that grows with commanded speed:** × (1 + v_cmd/7) | Speed-dependent penalties make the robot give up on high commands | Hound; Go2-W (tracking ×2) |

**Deliberately left out** (risk of fighting the leg gait, or unproven settings):
- wheel-placement penalty: it penalises the exact backward wheel sweep a stroke needs
- posture tightening / 45° termination: it suppresses bounding pitch
- gait rewards: unspecified parameters; let the gait emerge, as Lee 2024 and Fu 2021 report
- estimator and longer history: they change the network, which means training from scratch
- PPO changes

## How it's run
- **2 seeds in parallel** (one per GPU): same recipe, so no extra time, and we take the better seed. **8192 robots × 24 steps = 196,608 samples per update** (the teammate's measured setting; within Rudin's best batch range), **4000 iterations ≈ 790M samples** (warm start). Measured on these A100s: **about 2.3 s per iteration**, so **about 2.5 h per run**; both seeds run in parallel. Checkpoint every 200 iterations. If the ladder and reward flatten earlier, stop early (xTerra README).
- **Watch during the run** (TensorBoard, no extra jobs): ladder level (`speed_cap_x`), fall rate, wheel air time at high commands, action σ, forward speed.
  - **Good sign:** the ladder passes 4.0, and air time rises only at high commands.
  - **Bad sign:** the ladder stuck at 3.5-4.0 for more than 2000 iterations with zero air time. That means legs never engaged, so stop and rethink.
- **At the end, one CPU evaluation job per seed on the last checkpoint:**
  - xTerra's evaluator, forward sweep 0.5-7.0 m/s (max speed without falling)
  - the 100 m dash from rest
  - the default battery as a regression check

  Results go in `results.md` next to 1798.

## Before it can start (my work, about one sitting)
1. Implement items 1-6 as a **new registered task** `…-E2-R1` (so the baseline stays intact), plus a mirror-function self-test (mirror twice = identity; known joint pairs map correctly).
2. Extra log terms: wheel air time split by command band.
3. `train.sbatch` for `ws_hs2`, taking task, seed and the warm-start checkpoint; plus the leg-σ reset after warm-start loading.

The `deploy.yaml` export fix isn't needed for training. It comes at export time, only when you decide to submit.
