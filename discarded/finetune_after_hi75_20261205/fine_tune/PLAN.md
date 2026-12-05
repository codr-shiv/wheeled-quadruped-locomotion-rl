# S4F fine-tune: complete plan (draft for discussion, 2026-12-01 ~13:40; single GPU ~14:10)

**Hardware (user 2026-12-01):** the whole fine-tune runs on this PC's single GPU: one training at a time, never two.
**User decisions (2026-12-01 ~14:20), binding:**
- **D1:** start from S4V's winner.
- **D2:** priority slope → falls → speed → turning → CoT.
- **D3:** yes, a turning group G5 = {track_ang_vel_z_exp} at ×1.5 only.
- **D4:** ×2 / ×0.5.
- **D5:** 500 iterations.
- **D6:** apply to this repo once S4V's winner is chosen.
- **D7:** do not commit or push anything.

**Status:** a plan only. No code in this repo has been changed for S4F. The port exists in
`/home/team8914/interiit/xterra_fine_tuning` (branch `fine_tuning`, local commits) and as `fine_tune/s4f_port.patch`.

**Implementation:** when you say "start", step A runs (about 1 h, no GPU). Step B (the screen) starts as soon as
S4V's winner is frozen.

## 0. Where we are
- **S4V** is training: iteration ~2800 of 4000, finishing around 15:15. Gates and selection follow, so the winner is
  expected around 16:00.
- **Gates so far** (72 broad runs; top speed at cmd 5.5):

  | Gate | Falls / 72 | Top speed 0 kg | Top speed 10 kg |
  |---|---|---|---|
  | 1000 | 6 | 5.46 m/s | 5.15 m/s |
  | 1500 | 2 | | |
  | 2000 | 1 | 5.33 m/s | 4.94 m/s |
  | 2500 | 3 | 5.12 m/s | 4.86 m/s |

- **Slopes:** 0 falls at every gate.
- **Above a 5.5 command it slows down:** at 6.0 it reaches 4.8–4.95 m/s. Top speed is plateauing at about
  5.1–5.5 m/s.
- **Fine-tune start point:** S4V's frozen winner, which will be at `logs/pipeline/S4V/selected/model_<N>.pt`.

## 1. What the fine-tune is (and is not)
- **Same environment as S4V:**
  - slopes by tilted gravity, ≤ 25°, on 30 % of robots;
  - payload, forces and ADR carried;
  - the official leg curve with flipped braking;
  - cap 6.5 with adaptive command scheduling;
  - the wheel lock in every export.
- **Only the reward weights change, by group:** 4 multipliers on 4 groups (G1 body stability, G2 posture/standing,
  G3 gait/obstacles, G4 effort/smoothness). Tracking and constraint terms are never scaled.
- **It must give nothing back.** Compared with S4V's winner:
  - falls not significantly worse;
  - slopes not worse;
  - wheel contacts not worse;
  - top speed ≥ ref − 0.1;
  - audit ≥ ref − 3, with no audit self-contact or fall.
- **It is not a new skill stage.**
  - It cannot teach something the environment doesn't ask for.
  - It cannot scale tracking (turning) unless you allow it (decision D3).
- **Std convergence (< 0.3) still comes after it,** as the last training step.

## 2. Step A: make the code ready (on "start"; about 1 h; no GPU; S4V keeps training)
**A1. Re-base the port onto the current repo.** The working tree changed after the snapshot (S4V 4000 iterations,
`speed_progress`, wheel lock `w_eps 8` / `brake_k`).
- Regenerate the patch against the current files rather than applying the old one blindly.
- Set `total_iterations` = the sum of stage caps + 1001; today that is 33501.

**A2. Identity guarantee.** S4F with all multipliers 1.0 must build exactly S4V's environment and agent config,
apart from the task name. Two new tests:
- the S4F-at-1.0 rewards equal S4V's, term by term;
- the `adopt_check` method: dump S4F's env/agent yaml and diff it against S4V's frozen `params/*.yaml`, requiring
  0 differing lines.

S0–S4V must keep building exactly as before (the existing identity tests).

**A3. Scorer covers your priorities.** It adds these scores, read from evaluations we already have:
- **Turning while driving and spinning in place, on flat and slopes:** `deploy_audit --slope-yaw`, the yaw/hold
  battery the other session built.
- **Holding still on slopes at zero command** (`hold_speed_mps`): this catches uphill creep, which the old hold test
  missed.
- **Cost of transport** at cmd 5.0, 0 kg: total joint power / (m · g · v) from the speed probe. The organisers rank
  on speed + CoT.

The screen evaluation adds that battery, about +2 min per candidate.

**A4. Single GPU.** The screen runner trains ONE candidate at a time; `ww_probe` (GPU) runs alone right after each
training, then the next candidate starts while the previous one's CPU evaluation runs (one evaluation at a time).

**A5. Timing / ordering safety.** No pipeline code changes while S4V's orchestrator runs.
- The patch goes in only after S4V is frozen, the orchestrator stops at S4F's `hold`, and a `[decision]` line is
  logged.
- Before that, I prepare and test it in the clone, against a fresh copy of the current tree.

**A6. Tests and smoke runs:**
- the full test suite;
- `plan` shows S4F (warm S4V, anchor 0.1, cap 6.5);
- a 5-iteration smoke run of `E2E-S4F` through `launch_screen.py`;
- a dry run of the screen runner on 1 candidate with `--iters 5`, end to end through the scorer.

**A7. Docs:**
- `FINE_TUNE_STAGE.md` goes into `docs/handover/e2e_live/`;
- `PLAN_AND_CURRICULUM.md` gets the chain S4V → S4F;
- `RULES_AND_DECISIONS.md`;
- the CLAUDE.md state line and test count;
- an `AGENT_CONTEXT.md` event.

## 3. Step B: the screen (starts when S4V is frozen; about 4 h)
**Reference:** S4V's winner, evaluated once as `ft_REF`.

**Round 1** (9 candidates, 500 iterations each, ONE training at a time, KL anchor 0.1 to S4V's winner; ~18 min each
plus ~3 min `ww_probe`, so ~3.2 h):
- CTRL and CTRL2 (seed 43) measure the noise;
- then one group at a time: G3 ×2, G1 ×2, G3 ×0.5, G1 ×0.5, G4 ×0.5, G2 ×2, G2 ×0.5;
- G4 ×2 is skipped, because harder effort penalties hurt before.

**Evaluation of each candidate,** one at a time while the next pair trains:
- broad 72;
- audit;
- slopes 15/20/25°;
- the yaw/hold battery;
- the speed probe at 5.0–6.5 (0 and 10 kg), plus CoT;
- `ww_probe`.

**Verdict:**
- **Vetoes first:** any loss in falls, slopes, wheel contacts, top speed or audit.
- **Then the scores:** falls, cruise, top speed at 0 and 10 kg, turning, slope hold, CoT, wheel contacts.
- **Noise** = max(|CTRL − CTRL2|, floor).
- **WIN** = no veto, at least 2 scores better by more than 2 × noise, none worse.

**Round 2** (optional, about 1 h):
- **If 2 or more groups win:** screen one combination of the two best.
- **If exactly one wins:** screen one refinement (×1.5 or ×0.67 of it).

**Confirmation** (about 30 min each): the best 1–2 go to 288 runs (seeds 200–295), judged with Wilson intervals
against REF.

**If nothing wins,** I report it, and S4F is skipped (S4V stays the result).

## 4. Step C: the S4F stage itself (about 1.5 h)
- Write the chosen multipliers into `fine_tune.scales` (a `[decision]` line), remove `hold`, and launch with
  `train/launch.sh`.
- The stage: 1001 iterations (min 500), gates every 500 plus the last one, and selection on 96 seeds.
- **Acceptance:** `ft_accepts` vs S4V's winner.
  - If rejected, S4V's winner stays the result.
  - If accepted, the S4F winner becomes the input to std convergence.
- This is reproducible with one command: `run_pipeline.py run` re-creates S0 → … → S4V → S4F from
  `configs/pipeline.yaml`.

## 5. Timeline (if started at S4V freeze, ~16:00)
| step | time |
|---|---|
| A (code ready, tested) | before ~16:00, during S4V |
| reference evaluation + round 1 (single GPU) | 16:00 – ~19:30 |
| round 2 (2 candidates) + 288-run confirmation | ~19:30 – ~21:00 |
| S4F stage (train + gates + selection) | ~21:00 – ~22:30 |

## 6. Decisions for you (my recommendation first)
- **D1. Start point if S4V is REJECTED vs S4T** (no speed gain beyond noise): **fine-tune from S4V's winner
  anyway** (it is still the most recent stable policy), or from S4T's winner.
- **D2. What "better" means, in priority order.**
  - **Recommended:** 1 fewer falls (incl. front-corner payload) → 2 turning while driving → 3 slope hold at zero
    command → 4 top speed → 5 CoT.
  - The verdict needs ≥ 2 wins and no losses, but the priority decides between two winners.
- **D3. May the turning reward (`track_ang_vel_z_exp`, in the never-scaled tracking group) be screened as its own
  group?**
  - **Recommended: yes**, as G5 = {track_ang_vel_z_exp} with ×1.5 only.
  - The other session already raised it from 3 → 4.5 in S4T with a tighter kernel. Turning while driving is still
    0.6–0.75 of command, and near 0 across 25° slopes.
  - Alternative: leave tracking fixed (the old kit's rule).
- **D4. Multipliers:**
  - **Recommended:** ×2 / ×0.5, as in the old kit; a big step is needed to stand out of the noise in 500 iterations.
  - Alternative: ×1.5 / ×0.67, which is safer but likely within noise.
- **D5. Iterations per candidate:**
  - **Recommended: 500**, about 18 min each on the single GPU (9 candidates ≈ 3.2 h).
  - Alternative: 300, faster but noisier.
- **D6. When to apply the patch to this repo:**
  - **Recommended:** prepared and tested in the clone now; applied the moment S4V is frozen (orchestrator stopped,
    logged).
  - Alternative: apply now. Not recommended: a gate subprocess or a resume during S4V would load the new config.
- **D7. Commit:** the clone's `fine_tuning` commits stay local. Should this repo's S4F changes be committed after
  step A? (Push stays "not now".)
