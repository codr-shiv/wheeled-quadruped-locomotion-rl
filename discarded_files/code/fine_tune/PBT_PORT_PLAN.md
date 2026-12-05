# PBT reward-group search, ported to `scratch_run`: implementation plan (draft for the user's review)

Written 2026-12-01 ~15:30 IST against `scratch_run` @ `fd0c9c4` (working tree clean except the running `xt-final`
logs). **Source:** `/home/team8914/interiit/xterra_fine_tuning/docs/PBT_IMPLEMENTATION_PLAN.md` (written for
`fine_tuning` @ `9357cca`, copy in this repo at `fine_tune/docs/old_plans/PBT_IMPLEMENTATION_PLAN.md`) and its
tested decision core `fine_tune/pbt_kit/train/pbt/pbt_core.py` (+ `fine_tune/pbt_kit/tests/test_pbt_core.py`).

**Status: a plan only.** Nothing is implemented, changed, launched or committed. The user's instruction: port **every
mechanism exactly**; **no logic or mechanism change without asking**. Therefore every item in this file carries one
of three tags:

| Tag | Meaning |
|---|---|
| **[SAME]** | identical to the source plan: same rule, same number, same formula, same order |
| **[MAP]** | the same mechanism; only a *fact* changes because this repo differs (a path, a stage name, a term name, a measured number). No behaviour changes. Each [MAP] says what it maps from and to |
| **[Q-n]** | the source plan cannot be applied literally here, or it disagrees with a later binding rule, or its own code disagrees with its own text. **Not decided.** Part K lists every Q with the options and my recommendation; nothing is built for a Q until the user answers |

Every path, flag, string and number below marked [MAP] was read from this repo today (commands in Appendix 5).

### User answers, 2026-12-01 ~15:45 (override the recommendations in Part K where they differ)
- **Q1:** this PC only (variant A). P = 4 or 5: pending (role of the 5th member explained in chat).
- **Q2:** REF = S4V `model_3000`.
- **Q3a:** keep `track_lin_vel_x_wide` exactly as in S4V, handled by the mechanism like the other terms
  (interpretation to confirm: a tracking term → anchor group).
- **Q3b:** S4V's force randomisation as is (moving; option a).
- **Q6:** broad screen.
- **Q8:** drop the 40 ms latency evaluation and veto V5 (rounds and final).
- **Q11:** anchor β like S4V (0.3), reference = REF (S4V m3000).
- **Q12:** keep the source's initial vectors unless something better is proposed.
- **Q14:** both: `replay.py` and a pipeline fine-tuning stage, so one command (`run_pipeline.py run`) reproduces the
  best path; the pipeline must end up with a fine-tuning stage defined in `configs/pipeline.yaml`.
- **Q15:** the fine-tuning runs after S4V (the latest stage).
- **Q18:** compare against the shipped `final.pt` (clamp chosen by `xt-final`) and S4V at 6.5.
- **Q19:** this branch (`scratch_run`), after `xt-final` ends.
- **Q20:** missing health = veto.
- **Q21:** align `segment_health` with the pipeline's `hard_failure`.
- **Second answers (~16:05):** Q13 = 8 rounds, ONE training at a time (dates still to set); Q3a = exactly like S4V
  (wide kernel in the anchor group, weight 3.0 x1); Q5 = per-segment config copy; Q7 = (a) vetoes with "no new
  slope fall" (slope falls > REF, new slope self-contact, wheel contacts beyond Poisson noise); Q15 = fine-tune
  directly after S4V (the S4F one-group screen is not run); Q17 = 8 workers.
- **Pending:** P = 4 / 5 and the 5th member's vector; Q4; Q9 (measure and floor); Q10 (user wrote
  `xterra2026_dcbrake`: to confirm, it is NOT the flipped-braking law); Q14 adopt vs retrain; Q16.
- **Third answers (~16:20):** P = 5 members; Q4 = `stand_hold` in the anchor bucket (never scaled) and
  `track_lin_vel_x_wide` must be SEARCHED (its group and the 5 starting vectors: pending); Q9 = floor REF − 0.1 on
  the speed probe's best over cmds 5.0/5.5/6.0/6.5 at 0 and 10 kg; Q10 = `xterra2026` only (official leg curve,
  flipped braking in all four quadrants; wheels DC law), no other law anywhere; Q14 = adopt (the pipeline's
  fine-tune stage takes the winning path's checkpoints after the adopt check; replay as evidence if time allows).
- **Fourth answer (~16:30), supersedes the wide-kernel line above:** `track_lin_vel_x_wide` stays in the anchor
  (never scaled). Final partition: G1-G4 exactly the source's terms; anchor = `track_lin_vel_x_exp`,
  `track_lin_vel_x_progress`, `track_lin_vel_y_exp`, `track_ang_vel_z_exp`, `track_lin_vel_x_wide`, `stand_hold`;
  fixed = the source's 7. P = 5 with the source's vectors: m0 {}, m1 G1 x2, m2 G2 x0.5, m3 G3 x2, m4 G4 x0.5.
- **Fifth answers (~16:40):** Q16 = overlap allowed (member k's evaluation on the CPU while member k+1 trains);
  Q13 = no date bound (the `deadline` stop rule is off: stop only at round 8 or by the early-stop rule); ~30 h
  available in total. **All Part K questions are now answered.**
- **Sixth answers (2026-12-01 ~22:20, after round 1; user "Apply both"), applied at round 2's gate (stop, code swap,
  new code hash, restart; no training lost):**
  1. **F gains a top-speed term:** F = 2·z_f + z_s + 0.5·z_t **+ 1·z_v**, z_v = (mean of the speed probe's best at
     0 and 10 kg − REF's) / (2 % of REF's), not scaled with N (`pbt_core.W_*`, `fitness`). Reason: F's speed term is
     the obstacle-course mean speed; nothing rewarded dash top speed (V3 only forbids losing it).
  2. **Margin tolerance on the five team-chosen critical checks:** a lost check vetoes (V2) only when missed by more
     than: self-clearance gap 5 mm, front wheels ahead of COM 1 cm, front wheels not behind hips 1 cm, hips near 0
     0.05 rad, stance 0.05 rad (`pbt_core.MARGIN_TOL`, `beyond_tolerance`; a missing value = veto). The four actual
     failures (self-contact, knee/base ground touch, fall, push recovery) stay strict. Values come from the audit's
     `check_values` (written by `eval_member` from now on, backfilled from `eval/audit/audit.json` by
     `common.read_metrics` for older evaluations).
  Round 1's recorded best F (stall rule) is recomputed under the new F so round 4 compares like with like.
### Implementation status (2026-12-01 ~17:30, user "Yes, implement"; nothing committed, nothing trained)
| File | What |
|---|---|
| `xterra_loco/.../dhav1w/e2e_env_cfg.py` (additive) | `REWARD_GROUPS` (source G1-G4), `REWARD_ANCHOR` (5 tracking terms + `stand_hold`), `REWARD_FIXED`, `apply_reward_scales`, `pbt_scales` (reads `fine_tune.scales` from the config), `pbt_env_cfg` (= `e2e_env_cfg("S4V")` + scales, prints `[XT_PBT_SCALES]`) |
| `xterra_loco/.../dhav1w/__init__.py` (additive) | task `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT` |
| `fine_tune/pbt.yaml` | every PBT setting with the user's answers |
| `fine_tune/pbt/pbt_core.py` | the kit's decision core; vetoes per the answers: V3 REF − 0.1 per payload on the probe's best, V5 removed, V6 strict, V7 slopes (no new slope fall / self-contact), V8 wheel contacts (Poisson); a twice-failed evaluation = V0 |
| `fine_tune/pbt/common.py` | hub layout, atomic JSON, content hash of the code (instead of a git commit: code may be uncommitted), audit lock, GPU wait, instruction validation |
| `fine_tune/pbt/worker.py` | one segment: D.1 checks, per-segment config copy, train, D.2 log checks, health = `run_pipeline.hard_failure`, `ww_probe` (GPU) right after, push `out/`, `done.json` last |
| `fine_tune/pbt/eval_member.py` | export (wheel lock) → audit (1 worker, lock) → speed probe 5.0-6.5 → broad Terrain.py (gates' settings) → slope battery → `metrics.json` |
| `fine_tune/pbt/coordinator.py` | `init`, `ref`, `run` (one training at a time, one CPU evaluation overlapping), `status`, `lineage`, `final` (Part J, writes `final/FINAL.md`, ships nothing) |
| `fine_tune/pbt/replay.py` | re-trains a lineage segment by segment (evidence; the official path is the adopt stage) |
| `tests/test_pbt_core.py`, `test_pbt_env.py`, `test_pbt_protocol.py` | 28 tests; full suite 259 passed |

Implementation choices that are infrastructure only (no mechanism change): `segment.sh` became Python (`worker.py`,
the config copy needs YAML); variant B pieces (rsync / git transport, sbatch, `bench.py`) are not built (user Q1);
the code-version check is a content hash of the PBT code + env builder + configs. Not built yet: the pipeline's
fine-tuning stage (adopt) — it needs the winner's lineage, so it comes after `coordinator.py final`.
Dry hub: `logs/pbt/_dry/` (config `logs/pbt/_dry/pbt_dry.yaml`: 21 iterations, 4 seeds, 2 rounds).

### Dry run (2026-12-01 17:27-18:08, logs/pbt/_dry/) and move (18:10)
- 2 rounds x 5 members x 21 iterations: every segment health ok (2.23-2.24 s/it); evaluations overlapped training;
  REF metrics = S4V gate 3000 exactly. Round 1: all 5 vetoed -> restart_from_ref; round 2: m4 eligible, m0-m3
  exploit m4 with perturbed scales; STOPPED at the round limit; lineage + replay --dry correct.
- **Measured risk:** the critical audit check "front wheels not behind hips" (limit 0.05 m) passes for REF in
  `yaw_+1_mu1.6` at 0.047 m (3 mm margin); after only 21 iterations members scatter 0.036-0.065 m, so V2 vetoed all
  5 members in round 1 (the control too) and 3 of 5 in round 2. Rule kept as the source's (user decision pending).
- Added the source's I.3 rule that was missing: everyone vetoed in two rounds -> stop and report.
- Code moved (user): `train/pbt/` -> `fine_tune/pbt/`, `configs/pbt.yaml` -> `fine_tune/pbt.yaml`; full suite 259
  passed. Unaudited S4F-era files removed from `fine_tune/` (list in `fine_tune/README.md`).

- Measured: `ww_probe` ~1.5 min on the GPU (S4V accept: 14:58:59 -> S4T probe 15:00:21).

> **Nothing here may be launched without the user's explicit go.** `xt-final` (`run_pipeline.py final`) is running
> right now: no file it imports or runs (`train/run_pipeline.py`, `train/eval/*`, `scripts/export_deploy.py`,
> `scripts/deploy_audit.py`, `xterra_loco/**`) may change until it has finished (Part G.0).

---

## Contents

- **Part A** Context for an agent arriving cold (this repo, today)
- **Part B** Every design decision of the source, mapped (B1-B18)
- **Part C** The mechanism: one PBT round, end to end
- **Part D** Checks and metrics at each genetic step (exact formulas)
- **Part E** Projections on this hardware
- **Part F** Machines: roles, allocation, setup (two variants, by Q1)
- **Part G** Implementation specification (files, code, config, protocol, state)
- **Part H** Testing: unit tests, smoke, dry run
- **Part I** Operating it: start, watch, failures, stop
- **Part J** Final decision, submission, reproducibility
- **Part K** Questions for the user (every [Q-n]) and risks
- **Appendix 1** The 37 reward terms of S4V and their groups
- **Appendix 2** Timeline (relative; dates need Q13)
- **Appendix 3** Pre-launch checklist
- **Appendix 4** Discrepancy register: source text vs source code vs binding rules
- **Appendix 5** How the facts were read

---

## Part A. Context for an agent arriving cold

### A.1 The task [SAME]
- One blind RL policy for xTerra's DHAV-Hy wheel-legged quadruped (Inter-IIT Tech Meet 15): 50 Hz, 360 inputs
  (6 x 60), 16 outputs (12 leg position targets + 4 wheel velocity targets).
- Scoring: 25 % hidden sim, 60 % real 100 m dash (a fall = no re-run), 5 % novelty, 10 % report.
- Guidelines §4: no `final.pt` the repository cannot reproduce. Organisers' gate first (stability, smoothness, no
  self-collision, tracking), then speed and CoT. Mean action std in training must end < 0.3 (convergence = LAST step).

### A.2 Repository and branch [MAP]
- Source: branch `fine_tuning` @ `9357cca`, stages S0..S6. **Here:** repo
  `/home/team8914/interiit/xterra_high_speed_challenge`, branch `scratch_run` @ `fd0c9c4`.
- Chain as run here (`configs/pipeline.yaml` `stages`): **S0 → S1 → S2 → S3 → S4 → S4S → S4T → S4V**, then `final`.
  S5 (latency) and S6 are archived (`discarded_logs/pipeline_superseded_20261130_s5_s6_GI/`); their code stays.
- Already in this repo, **not wired in**: `fine_tune/` (S4F port: `s4f_port.patch`, `PLAN.md`, the PBT kit). The S4F
  screen and PBT share the reward-group hook (G.2) but are different procedures (Q15).

### A.3 The pipeline state the PBT starts from [MAP]

| Item | Source plan | Here (read today) |
|---|---|---|
| REF stage | S5 selected (`logs/pipeline/S5/selected/model_<N>.pt`) | **S4V selected: `logs/pipeline/S4V/selected/model_3000.pt`** (Q2) |
| REF = shipped policy? | no (pipeline's `final` came later) | **yes:** `final.pt` = S4V m3000 exported at cap 6.5 with the wheel lock (commit `fd0c9c4`); `xt-final` is re-running the fresh-seed clamp choice (5.5 / 6.0 / 6.5) now |
| REF trained cap | S1's frozen cap | **6.5** (`stages.S4V.cap_from: speed.cap`, `state.json` S4V cap 6.5). S1's cap is 4.19 and must NOT be used (it is what the source formula `st["stages"]["S1"]["cap"]` would give) |
| REF anchor (how REF itself was trained) | β 0.1 | S4V: β **0.3** to S4T's winner |
| REF env reward set | 35 terms | **37 terms** (Appendix 1): + `stand_hold` (−3.0, S4T), + `track_lin_vel_x_wide` (+3.0, S4V); `track_ang_vel_z_exp` is **4.5** (S4T yaw fix), not 3.0 |
| REF env ADR | S5/S6 builder: every range frozen (`moving=False`) | **S4V is built on the S4 branch of `e2e_env_cfg`: force ADR keeps moving** (`_adr_events(..., moving=True)`, DR carried). See Q3b |
| Latency | S5 trained 20→40 ms | REF never trained latency (Q8) |
| Throughput (4090, 4096 envs) | 2.25 s/it (S5) | **2.22 s/it** median over 4065 S4V iterations |
| REF gate (m3000, 72 broad runs, seeds 200-223) | — | 0/72 falls, cruise 3.42 m/s, audit 276/307, 0 audit self-contact / fall, turn yaw err 0.104, slope battery 0/72 falls, 0 self-contact |
| REF selection (96 seeds, 288 broad runs) | — | 7/288 falls, cruise 3.35 m/s |
| REF audit top speed (`top_speed_0kg` / `_10kg`, cmd 8 ramp, export clamp 6.5) | — | **4.43 / 3.85 m/s**; CoT (`cot_mech`) `fwd_4mps` 0.354, `fwd_5mps` 0.417, `top_speed_0kg` 0.493 |
| REF speed probe | — | 5.13 / 5.31 / 4.93 / 4.42 m/s at cmd 5.0 / 5.5 / 6.0 / 6.5 (0 kg); 4.96 / 5.00 / 4.47 / 3.84 (10 kg) |

### A.4 What PBT adds, and what it must not touch [SAME, paths MAP]
- **Adds:** a population-based search over **reward-group multipliers**, warm-started from REF; its best member
  competes with the pipeline's shipped pick on fresh seeds and ships only if clearly better (Part J).
- **Must not touch** [SAME in intent]: the running orchestrator / `xt-final` and any file they import while they run;
  the robot model, PD gains, I/O (360/16), stance, posture; the constants file (single source of truth);
  `~/interiit/xterra_ultimate_test` (here: the vendored evaluator `third_party/xterra_ultimate_test/` is used instead,
  [MAP], see Appendix 4 #6); `xt-oneshot`.
- Source: "all PBT code on a new branch `pbt` cut from `9357cca`, never pulled into the pipeline checkout before the
  pipeline's `final`". Here: branch / worktree choice is Q19.

### A.5 Standing rules [MAP: the source's table, updated by the current binding rules in CLAUDE.md]

| Rule | Source | Here (binding today) |
|---|---|---|
| Ask before launching | same | same, plus: ask before any config / reward change, commit, push (push: "not now") |
| Commits | on the user's word | same |
| Never stop someone else's job | same | same (`xt-oneshot`, other users' GPU jobs) |
| Simulation load | ≤ ~14 workers per desktop | **≤ ~10 CPU sim workers in total, ≤ 2 GPU trainings at once (~9 GB each), `OMP_NUM_THREADS=1` for sim workers** |
| Training runs alone on a desktop | no eval batches next to training | conflicts with a single-PC PBT (Q16) |
| Motor law | — | official leg curve, flipped braking (`xterra2026`) in training and every gate; wheels DC law; no governor |
| Exports | — | every pipeline export carries the zero-command wheel lock (`export.wheel_lock`, via `run_pipeline.export_flags`), the only allowed output change |
| Reward scales | env var `XT_PBT_SCALES` | "from the config, never an env var" (Q5) |
| Reproducibility | replay script | "whatever ships must be reproducible by `run_pipeline.py run`" (Q14) |
| Diagnose before changing | — | measured cause → research → offline validation (288 runs) → user review |
| Reporting | lead with regressions | same; watch every 20-25 min while things run; keep `AGENT_CONTEXT.md` current |

---

## Part B. Every design decision of the source, mapped

| # | Source decision (verbatim intent) | Here | Tag |
|---|---|---|---|
| B1 | Every member starts from the pipeline's last selected checkpoint (S5) | S4V selected `model_3000.pt` (the chain's last stage) | [MAP] → **Q2** |
| B2 | PBT task = the REF stage's following env *without* new additions: everything REF reached frozen, cap = REF's cap, no wide-x kernel, + group multipliers; task `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT` | S4V env + multipliers, cap 6.5. Two points cannot be mapped literally: (a) `track_lin_vel_x_wide` was an S6 *addition* in the source; here REF trained WITH it; (b) S4V's force ADR is *moving*, the source's env was fully frozen | [MAP] + **Q3a, Q3b** |
| B3 | Search 4 multipliers a1..a4 for G1 body, G2 posture, G3 gait/obstacles, G4 effort; tracking = anchor (x1); 7 constraint terms incl. `fall_penalty` fixed | same 4 groups and same members; two S4V terms are in no source group (`stand_hold`, `track_lin_vel_x_wide`); S4F's G5 turning group is not in the source | [SAME] + **Q4** |
| B4 | P = 5 if a host can take 2 members at no loss, else 4. Initial: m0 `{}`, m1 G1 x2, m2 G2 x0.5, m3 G3 x2, m4 G4 x0.5 (P = 4 drops m2) | same vectors | [SAME]; P depends on **Q1** |
| B5 | Synchronous rounds of exactly 501 iterations (`--max_iterations 501` → `model_500.pt`) | same; this repo's trainer also saves `model_<N-1>.pt` (CLAUDE.md gotcha) | [SAME] |
| B6 | Every round = warm start with `XT_CARRY_CURRICULUM=1` from the parent's `model_500.pt` (not `--resume`) | same; this repo's `runner.py` prints `[INFO] warm start: actor + critic transferred; optimizer and iteration counter start fresh` and `[INFO] terrain levels restored (mean …)`, and restores the speed-curriculum / ADR state | [SAME] |
| B7 | KL anchor β = 0.1 to REF, fixed for all members and rounds (`XT_ANCHOR_BETA`, `XT_ANCHOR_CKPT`); never chained to the parent | same values; `rl_cfg.py:89` switches to `AnchoredPPO` when `XT_ANCHOR_BETA > 0`, log line `[INFO] AnchoredPPO: beta=0.1 reference=<path>` | [SAME]; note REF itself was trained at β 0.3 → **Q11** (confirm only) |
| B8 | All evaluation on one host, never on the training desktops | on a single PC, evaluation and training share the host | **Q1 / Q16** |
| B9 | Eval per member per round: export, audit (`xterra2026`, workers 1), speed probe, Terrain.py 48 seeds x 3 schedules (144 runs, seeds 500-547), Terrain.py at 40 ms 24 seeds x 3 (72 runs) | same tools exist here (`scripts/export_deploy.py`, `scripts/deploy_audit.py`, `train/eval/speed_probe.py`, `terrain_headless.py`, `terrain_headless_sweep.py`); seeds 500-547 unused by the pipeline here (200-295 gates/selection, 300-495 final). Which screen (pinned vs broad) and whether slopes count are open | [SAME] + **Q6, Q7, Q8** |
| B10 | Fitness F = 2·z_falls + z_speed + 0.5·z_yaw (noise units vs REF on the same seeds) | same formula, `pbt_core.fitness` | [SAME] |
| B11 | Vetoes V0-V6 | same list; V3's floor differs between the source text and its own code | [SAME] + **Q9, Q20** |
| B12 | Exploit: vetoed members + the bottom one if F_top − F_bottom ≥ 2.0 copy a parent, top-down. Explore: x0.8 / x1.25 per group (p 0.5), clip [0.25, 4], 3 decimals, seeded RNG | same, `pbt_core.decide` / `perturb` | [SAME] |
| B13 | ≤ 8 rounds (4008 it); early stop if best F has not improved by ≥ 1.0 for 3 rounds (from round 4); hard date stops | same rules; dates must be re-set | [SAME] + **Q13** |
| B14 | Final decision on fresh seeds 600-695 and 700-795 (576 runs/policy), PBT top 2 vs the pipeline's pick vs REF, under 3 motor laws | seeds [SAME]; here REF = the pipeline's pick (same checkpoint, clamp aside); 3 laws conflict with the motor-law rule | [SAME] + **Q10, Q18** |
| B15 | Hub = sarang (coordinator + storage), desktop workers push/pull over SSH/rsync; fallback orphan git branch `pbt-exchange` | depends on the hardware | **Q1** |
| B16 | Reproducibility: every segment recorded (parent SHA-256, multipliers, seed, iterations, code commit); `fine_tune/pbt/replay.py` replays the winner's lineage on one GPU from the tracked REF | same records; REF = `logs/pipeline/S4V/selected/model_3000.pt` (tracked by the pipeline's freeze) | [SAME] + **Q14** |
| B17 | 4096 envs everywhere; a machine that cannot fit 4096 drops out | same (`num_envs: 4096` in `configs/pipeline.yaml`) | [SAME] |
| B18 | Ship rule (J.3): falls not significantly worse AND fresh F ≥ +2 AND no veto under any law AND the user's visual check | same, except "any law" (Q10) and the 5.0 floor (Q9) | [SAME] + **Q9, Q10** |

---

## Part C. The mechanism: one PBT round, end to end

### C.1 Vocabulary [SAME]

| Term | Meaning |
|---|---|
| member *m* | one population slot (m0…m4), bound to one machine slot |
| round *r* | one synchronous step: every member trains 501 iterations, then everyone is evaluated, then the genetic step |
| segment | one member's training in one round: `train.py --warm_start <parent ckpt> --max_iterations 501` → `model_500.pt` |
| REF | [MAP] S4V's selected checkpoint (`model_3000.pt`); also the KL anchor reference |
| scales | the member's multipliers, e.g. `{"G1": 2.0, "G2": 1.0, "G3": 1.0, "G4": 1.0}` |
| parent | the checkpoint a segment warm-starts from: REF in round 1; afterwards the member's own previous `model_500.pt`, or the copied member's after an exploit |

### C.2 Round r, step by step [SAME; "hub" = wherever Q1 puts it]

```
                           ┌──────────────────────────── hub ────────────────────────┐
 round r instructions ───► │ rounds/rRR/mM/instruction.json (parent, scales, seed)   │
                           └──────────────────────────────────────────────────────────┘
        │ workers pull                                             ▲ workers push
        ▼                                                          │
 GPU slot:  verify parent SHA → train segment (501 it) → health check → push model_500.pt + logs + done.json (LAST)
        │                                                          │
        ▼                                                          │
 hub: on each done.json → one eval job (export, audit, probe, Terrain 144 + latency 72) → metrics.json
        │
        ▼ when all P metrics.json exist
 hub: pbt_core.decide(): vetoes → fitness → rank → exploit / explore → decision.json → round r+1 instructions
```

1. **Instructions.** The coordinator writes `rounds/rRR/mM/instruction.json` for every member (schema G.6).
2. **Pull.** Each worker sees its instruction, pulls the parent checkpoint, its `params/` and (once) the REF bundle,
   and verifies every SHA-256. A mismatch stops the worker, which reports `bad_parent`.
3. **Train.** `segment.sh` launches `scripts/mjlab/train.py` with the PBT task and environment (G.3). The trainer
   loads the parent's actor + critic, its curriculum, ADR state and terrain levels; builds `AnchoredPPO` with the REF
   actor frozen as reference; trains 501 iterations with the member's reward weights; saves `model_0, 100, …, 500.pt`.
4. **Health.** The worker reads its own tfevents (`Loss/value`, `Policy/mean_std`, `Train/mean_reward`) and applies
   `segment_health()` (D.2).
5. **Push.** `model_500.pt` (+ SHA), `params/`, the tfevents file, the gzipped console log, and `done.json` LAST
   (timings, s/it, health, the `[XT_PBT_SCALES]` line seen in the log).
6. **Evaluate.** On every `done.json`, the coordinator starts one evaluation for that member (G.5) → `metrics.json`.
   Evaluating as members arrive puts only the slowest member's evaluation on the critical path.
7. **Decide.** When all P `metrics.json` exist: `pbt_core.decide(metrics, ref_metrics, scales, r)` → `decision.json`,
   a human block in `PBT_LOG.md`, `state.json` + lineage updated, then round r+1's instructions:
   - "continue" → parent = own `model_500.pt`, same scales;
   - "exploit" → parent = the copied member's `model_500.pt`, perturbed scales;
   - "restart_from_ref" → parent = REF, same scales (only if no member is eligible).
8. **Stop check** (D.6).

### C.3 What is copied on exploit [SAME]

| Copied from the parent | Not copied |
|---|---|
| actor and critic weights (warm start); curriculum, ADR state and terrain levels (`XT_CARRY_CURRICULUM=1`) | Adam moments and iteration counter (fresh each round, as at every stage transition); the member's machine and seed |
| the parent's scales, then perturbed | — |

**[Q-3b] consequence, stated so it is not missed:** in the source, "ADR state" was frozen ranges (nothing moved). In
the S4V env the **force ADR moves** during training, so under option Q3b-(a) a copied member also inherits its
parent's force-ADR progress, and members can differ in force difficulty as well as reward. Under Q3b-(b) they cannot.

---

## Part D. Checks and metrics at each genetic step (exact formulas)

### D.1 Checks before training (worker, every segment) [SAME]

| Check | Rule | On failure |
|---|---|---|
| instruction valid | JSON has `round, member, parent.path, parent.sha256, scales (each group in [0.25, 4]), seed, iters_arg = 501` | report `bad_instruction`, do not train |
| parent integrity | `sha256(parent file) == parent.sha256`; `params/deploy.yaml` present | re-pull once, then `bad_parent` |
| REF bundle | `ref/model_REF.pt` [MAP: the source's `model_S5.pt`] SHA matches `ref/ref_meta.json`; `ref/carried_ranges.json` present | stop worker |
| GPU free | `nvidia-smi --query-compute-apps=pid --format=csv,noheader` empty (desktops) [single PC: see Q1, "≤ 2 trainings" replaces "empty"] | wait, re-check every 5 min; never stop someone else's job |
| code version | `git rev-parse HEAD` == `state.json["code_commit"]` | stop worker |

"each group" = the groups of Q4's answer (4 in the source).

### D.2 Checks after training (worker → `done.json`) [SAME, strings MAP-verified]

| Check | Rule | Result |
|---|---|---|
| hook active | console log contains `[XT_PBT_SCALES]` and the printed scales equal the instruction's | else `health = "hook_missing"` (V6) |
| warm start | log contains `warm start: actor + critic transferred` and `terrain levels restored` (both printed by `xterra_loco/mjlab/rl/runner.py:156,305`) | else `health = "warm_start_failed"` |
| anchor | log contains `AnchoredPPO: beta=0.1 reference=<ref path>` (`anchored_ppo.py:79`; `run_pipeline.ANCHOR_LINE` regex reusable) | else `health = "anchor_missing"` |
| completed | `model_500.pt` exists | else retry once, then `health = "crashed"` |
| `segment_health()` | over the segment's TensorBoard series: any non-finite `Loss/value` or `Train/mean_reward` → `"nan"`; mean of the last 50 `Loss/value` > 5 x the segment median **and** mean of the last 50 `Policy/mean_std` > 1.25 x the first 50 → `"value_blowup"`; mean of the last 50 `Train/mean_reward` < 0.5 x the mean of iterations 50-100 → `"reward_collapse"`; else `"ok"` | written to `done.json` |

[MAP] The thresholds 5.0 / 0.25 / 0.5 are this repo's `gates.hard_failure` (`value_loss_x_median: 5.0, std_rise: 0.25,
reward_drop: 0.5`), read from the config, not literals. Note: the source's `segment_health` compares the recent
**mean** with the median; this repo's `hard_failure` moved to the recent **median** and requires real degradation
(2026-11-29 fix after two false stops). The source formula is ported as written ([SAME]); whether to align it with
the pipeline's newer `hard_failure` is **Q21**.

### D.3 Evaluation and vetoes (hub)

`eval_member.py` writes `metrics.json`. Sources [MAP-verified in this repo]:

| Field | Source (exact) |
|---|---|
| `falls`, `runs` | Terrain.py screen on 3 schedules (`cruise55 stopgo steer4`) x 48 seeds from 500, `XT_ACT_LAW=xterra2026`, `OMP_NUM_THREADS=1`; summarised by `train/eval/gate_report.py::terrain_stats` (a fall = `fell is not None`). Screen tool = `terrain_headless.py` (source) or `terrain_broad.py` (pipeline today): **Q6** |
| `v_cruise55`, `v_steer4`, `v_stopgo` | `terrain_stats(...)[scen]["v_mean"]` |
| `trips_per_min`, `rec_med` per schedule | `terrain_stats` (reported, not used in F) |
| `lat40_falls`, `lat40_runs` | the sweep variant (`terrain_headless_sweep.py`, or `terrain_broad.py --base sweep`) with `XT_ACT_DELAY_MS=40`, 24 seeds from 500, 3 schedules (**Q8**) |
| `audit_pass`, `audit_total`, `checks` | `scripts/deploy_audit.py --policy <export>/final.pt --workers 1 --actuator-model xterra2026 --out …`; `checks` = {`"<scenario>|<rule>"`: pass} from `audit.json["checks"]` (same fields `run_pipeline.gate()` reads) |
| `audit_self_contact`, `audit_falls` | count of `audit.json["results"]` with `self_contact_ticks` > 0 / `fell` true (as `run_pipeline.gate()`) |
| `turn_yaw_err` | value of the check `tracks wz` in the scenario starting `turn` (`turn_3mps_0.8`; `deploy_audit.py:695` builds `f"tracks {ax}"`) |
| `yaw_stand` | `tracks wz` in `yaw_+1_mu0.4`, `yaw_+1_mu1`, `yaw_+1_mu1.6`, `yaw_-1_mu1.6` (reported) |
| `top0`, `top10` | `results["top_speed_0kg"]["top_speed_mps"]`, `results["top_speed_10kg"]["top_speed_mps"]` (scenarios exist: `deploy_audit.py:204-206`) |
| `cot` | mean of non-null `results[s]["cot_mech"]` for `fwd_4mps`, `fwd_5mps`, `top_speed_0kg` (all three exist; REF: 0.354 / 0.417 / 0.493 → 0.421) |
| `audit_errors` | `audit.json["errors"]` keys |
| `health` | copied from `done.json` |
| *(new, only if Q7 says so)* `slope_falls`, `slope_runs`, `slope_selfc` | `run_pipeline.slope_gate` equivalent: `deploy_audit.py --slopes --only slope15 slope20 slope25` + `train/eval/slope_summary.py` |
| *(new, only if Q7 says so)* `ww_events` | `train/eval/ww_probe.py --task <PBT task> --ckpt … ` (GPU, 1024 envs x 1500 steps, seed 7) |

**Vetoes** [SAME list; all against REF's own `metrics.json` on the same seeds]:

| | Rule (as in the source code `pbt_core.vetoes`) | Why |
|---|---|---|
| V0 | any audit scenario errored | an incomplete audit cannot clear a member |
| V1 | `audit_self_contact > 0` or `audit_falls > 0` | organisers' gate: no self-collision, no fall |
| V2 | a check that passes for REF fails for the member and its rule is in `CRITICAL_RULES` (`no self-contact`, `self-clearance gap`, `no knee/base ground touch`, `no fall (70 deg tilt)`, `recovers from 250 N push`, `hips near 0`, `front wheels ahead of COM`, `front wheels not behind hips`, `stance matches default_joint_pos` — **all 9 rule strings exist verbatim in this repo's `deploy_audit.py`**); or `audit_pass < REF − 3` | flat-out fails strict; marginal losses limited to net 3 |
| V3 | `min(top0, top10) < floor` with **floor = `min(REF top0, REF top10) − 0.1`** in the kit code; the source *text* says `max(5.0, …)`. With REF = 4.43 / 3.85 m/s, the text's floor (5.0) vetoes every member and REF itself | **Q9** |
| V4 | `cot > 1.05 x REF cot` | CoT is the second criterion |
| V5 | Wilson lower bound of the member's 40 ms falls > Wilson upper bound of REF's | **Q8** (REF never trained latency) |
| V6 | health not ok (text: `!= "ok"`; kit code: `not in (None, "ok")`) | **Q20** |

### D.4 Fitness (ranking among non-vetoed members) [SAME]

Noise units for N Terrain runs (N = 144 per round):
- falls unit u_f = 3 · √(N/144) = 3 falls;
- speed unit u_s = 2 % / √(N/144) of REF's speed index;
- yaw unit u_t = 0.03.

```
speed_index(m) = (v_cruise55 + v_steer4 + v_stopgo) / 3
z_f = (REF.falls · m.runs/REF.runs − m.falls) / u_f        positive = fewer falls than REF
z_s = (speed_index(m) − speed_index(REF)) / (u_s · speed_index(REF))
z_t = (REF.turn_yaw_err − m.turn_yaw_err) / u_t
F   = 2·z_f + z_s + 0.5·z_t
```

- Ranking by F descending; ties → fewer falls, then lower CoT, then member id.
- Worked example [SAME]: 3 fewer falls → F +2; +2 % speed → F +1; 2 more falls and 4 % more speed → F +0.67.
- [MAP, information only] u_f = 3 was calibrated at a ~5 % fall rate. REF's measured rate here is 7/288 ≈ 2.4 %
  (0/72 on its gate). At 2.4 % over 144 runs the mean is ~3.5 falls, SD ~1.9, paired-difference SD ~2.6, so u_f = 3 is
  ~1.15 SD instead of ~1 SD: slightly more conservative, not changed (would be a logic change; part of **Q21**).
- [Q7] If slopes enter the fitness (option Q7-c), F gets a new term; otherwise F is exactly the formula above.

### D.5 The genetic step [SAME; code = `pbt_core.decide`]

1. Replace set = all vetoed members.
2. If ≥ 2 members are eligible and F(rank 1) − F(last rank) ≥ **2.0**, add the last-ranked member.
3. If no member is eligible: every member restarts from REF with its own scales (`restart_from_ref`), logged loudly.
4. Parents top-down: first replaced member copies rank 1, the second rank 2, … (never itself).
5. Explore: each group's multiplier of the copied vector x 0.8 or x 1.25 (p = 0.5), clip [0.25, 4], 3 decimals.
6. RNG = `random.Random(42 * 100003 + r)` (decision seed 42), deterministic (unit-tested).
7. Survivors keep their scales ("continue").
8. Recorded per round: rows (F, z_f, z_s, z_t, vetoes, falls, CoT), ranking, actions →
   `logs/pbt/rounds/rRR/decision.json` + a block in `logs/pbt/PBT_LOG.md`.

Code facts to keep exactly (read from the kit, Appendix 4 #9-#11): `perturb` iterates over `GROUPS` and writes **every**
group into the child's scales (missing = 1.0 before perturbing); `decide` dedupes the replace list with
`dict.fromkeys`; a replaced member that is rank 1 copies itself → skipped (`continue`).

### D.6 Stop rules [SAME rules; dates Q13]

- `r == rounds_max` (8) → stop.
- `r ≥ 4` and best F has not improved by ≥ 1.0 over the best F of 3 rounds earlier → stop (stalled).
- Projected end of round r+1 (start + measured round time) after `deadline.last_round_end`, or now after
  `deadline.no_new_round_after` → stop. **Both dates: Q13.**
- On stop: write `logs/pbt/STOPPED` with the reason, then Part J.

---

## Part E. Projections on this hardware

### E.1 Throughput [MAP, measured here]

| Machine | s/it (4096 envs) | Source |
|---|---|---|
| this PC (RTX 4090 23 GB, 32 cores, 62 GB) | **2.22** (S4V env, one training alone) | median over 4065 iterations of `logs/pipeline/S4V/train.log` |
| this PC, 2 trainings at once | **unknown [estimate: 3.5-4.5 each]** | must be measured by `bench.py` (F.4) |
| Dell-24 / Dell-16 (A4000), sarang (A6000), eagle (TITAN RTX) | 6.5 / 7-8 / 9.77 [source estimates] | only if Q1 = the source's 4 machines |

### E.2 Round time (single PC, Q1 option A) [estimate]

- Segment: 501 x 2.22 s = 18.5 min + ~4 min startup (env build, warm start) ≈ **22.5 min** alone.
- Evaluation per member (measured on S4V gate 3000 at 8 workers: export ~10 s, audit 33 s at 3 workers, speed probe
  16 s, 72 broad runs 2 min 43 s, slope battery 44 s): 216 Terrain runs ≈ 8 min + audit at 1 worker ~1.5 min + probe
  + export ≈ **10-12 min** (+ ~1 min slopes, + ~3 min `ww_probe` on the GPU, only if Q7).
- P = 5, one training at a time: 5 x 22.5 = 112 min training; evaluations overlap the next training (one at a time,
  ≤ 8 workers); last member's eval ~12 min; decide ~2 min → **≈ 2.1 h per round**.
- P = 5, two trainings at once (≤ 2 rule): 3 batches; ≈ 1.5-1.8 h per round if the bench shows ≤ ~4 s/it each.
- 8 rounds ≈ 12-17 h; plus REF eval ~12 min first; plus Part J ≈ 1.5-2 h (576 runs x 4 policies at 8 workers ≈ 4 x
  ~21 min, plus the latency and audit runs).

### E.3 When things happen

Depends on Q1 and Q13. Template in Appendix 2.

### E.4 What can be detected [SAME numbers, REF rate MAP]

| Quantity | Source (5 %) | At REF's 2.4 % | Consequence |
|---|---|---|---|
| falls in 144 runs | 7.2 ± 2.6 | 3.5 ± 1.9 | u_f = 3 ≈ 1.15 SD of a paired difference |
| exploit margin 2.0 F | e.g. 3 fewer falls or 4 % speed | same | swaps below it are mostly noise |
| falls in 576 runs (final) | 28.8 ± 5.2, Wilson half-width ~1.8 pp | 13.8 ± 3.7, half-width ~1.3 pp | ~2-3 pp differences detectable at the end |
| 40 ms falls in 72 runs | 5 ± 2.2 at 7 % | REF unknown (never measured) | V5 fires only on clear regressions |

Honest expectation [SAME]: no gain can be promised; outcomes range from "nothing beats REF beyond noise" (then the
pipeline's pick ships and PBT is a documented experiment) to "one direction gives a detectable fall reduction". m0
(control) shows how much is just extra training.

### E.5 Why not other set-ups [SAME logic, numbers MAP]

| Alternative | Projection here | Verdict |
|---|---|---|
| PBT over the whole chain S0→S4V | ~26k it per member x 2.22 s ≈ 16 h per member, x5 | impossible in time |
| equal wall-clock rounds | members differ in training amount | rejected (unfair) |
| fewer envs | changes PPO batch size, breaks curriculum / terrain carry | rejected (B17) |

---

## Part F. Machines: roles, allocation, setup (two variants; Q1 chooses)

### F.A Variant A: this PC only (the user's 2026-12-01 statement "single GPU", `fine_tune/PLAN.md`)

| Role | Where |
|---|---|
| hub (coordinator + storage) | `logs/pbt/hub/` on this PC (local filesystem transport: same `get/put/exists/ls` API, `shutil` instead of rsync) |
| training slots | 1 or 2 (≤ 2 GPU trainings rule; bench decides, F.4) |
| evaluation | CPU on this PC, one evaluation at a time, `--workers 8` (≤ ~10 sim workers in total); audits serialised by `flock logs/pbt/hub/locks/audit.lock` [SAME mechanism] |
| ww_probe (if Q7) | GPU; runs only when the GPU has a free slot (counts as one of the 2) |

Member → slot: all members on `local1` (and `local2` if 2 slots). Fairness is unchanged: every member trains the same
501 iterations at 4096 envs; the slot only changes wall time [SAME argument as F.2].

### F.B Variant B: the source's 4 machines (sarang hub, Dell-24, Dell-16, eagle)

Exactly the source's Part F (roles F.1, assignment F.2, setup F.3, benchmarks F.4, sarang specifics F.5, transport
F.6), with these [MAP] changes only:
- `git checkout <branch from Q19>` instead of `pbt` from `9357cca`;
- the evaluator is the vendored `third_party/xterra_ultimate_test/` inside the clone (`XT_ULTIMATE_TEST` set by the
  eval script to `<repo>/third_party/xterra_ultimate_test`, as `run_pipeline.terrain()` does); no separate copy of
  the organisers' repo;
- REF bundle = S4V's (A.3);
- the ≤ ~10 workers rule is a rule for *this* PC; sarang's SLURM job size (`-c 32`) is the source's and is kept unless
  the user says otherwise.

Whether those machines are still available and set up is unknown to me (Q1).

### F.4 Benchmarks [SAME]

```bash
$PY train/pbt/bench.py --ckpt logs/pipeline/S4V/selected/model_3000.pt --iters 30 --num_envs 4096
# median s/it over iterations 10-30, peak host RSS (VmHWM), peak GPU memory
```

| Measurement | Rule |
|---|---|
| CUDA OOM or host RAM peak > 85 % | machine drops out (B17) |
| two benchmarks at once on one GPU | **2 slots** if each run's s/it ≤ 1.05 x the slowest other slot's s/it [SAME]; on a single PC (no other slot) the rule cannot be applied literally → Q1 sub-question: 2 slots if the pair's round time is shorter than one-at-a-time? |
| P | number of slots, P = 5 if ≥ 5 slots else 4 [SAME]. On a single PC P is not limited by slots (members queue) → Q1 sub-question |

---

## Part G. Implementation specification

### G.0 Order and safety [MAP of A.4]
1. Wait until `xt-final` has ended (`systemctl --user is-active xt-final` → inactive), or work in a separate git
   worktree (Q19) so the running checkout is never edited.
2. All new code is additive: new files under `fine_tune/pbt/`, `fine_tune/pbt.yaml`, new tests; the only edits to existing
   files are additive (G.2: new functions in `e2e_env_cfg.py`, one registration in `__init__.py`). S0-S4V must still
   build identically (existing identity tests + H.1).
3. No orchestrator restart is needed: PBT does not run through `run_pipeline.py run` (unless Q14 = pipeline stage).

### G.1 Files [SAME list, MAP paths]

| Path | New / changed | Content |
|---|---|---|
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` | changed (additive) | `REWARD_GROUPS`, `REWARD_ANCHOR`, `REWARD_FIXED`, `apply_reward_scales()`, `pbt_env_cfg()` (G.2). If the S4F patch is applied first (Q15), reuse its `reward_partition` / `apply_reward_scales` instead of a second copy |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` | changed (additive) | register `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT` after the E2E registrations |
| `fine_tune/pbt.yaml` | new | every PBT setting (G.7) |
| `fine_tune/pbt/pbt_core.py` | new = **byte copy** of `fine_tune/pbt_kit/train/pbt/pbt_core.py` (plus `GROUPS` per Q4) | decision logic |
| `fine_tune/pbt/segment.sh` | new | trains one segment (G.3) |
| `fine_tune/pbt/worker.py` | new | worker loop (G.6); variant A: one process driving the local slots |
| `fine_tune/pbt/eval_member.py` | new | one member's evaluation → `metrics.json` (G.5) |
| `fine_tune/pbt/coordinator.py` | new | hub state machine: `init`, `ref`, `run`, `status`, `final`, `lineage` (G.6) |
| `fine_tune/pbt/transport.py` | new | `Local` (variant A), `Rsync`, `GitBranch` back-ends with `get / put / exists / ls` |
| `fine_tune/pbt/bench.py` | new | F.4 |
| `fine_tune/pbt/replay.py` | new | J.4 |
| `fine_tune/pbt/sarang_round.sbatch`, `fine_tune/pbt/eval.sbatch` | new, variant B only | as the source G.3 / G.5 |
| `tests/test_pbt_core.py` | new = copy of `fine_tune/pbt_kit/tests/test_pbt_core.py` with the import path `train/pbt` | H.1 |
| `tests/test_pbt_env.py` | new | H.1 |
| `logs/pbt/` | new, tracked | `state.json`, `PBT_LOG.md`, `rounds/rRR/{decision.json, mM/{instruction,done,metrics}.json}`, `lineage_<member>.json`, `final/` (checkpoints themselves stay out of git, as `logs/him_rsl_rl` does) |
| `README.md`, `train/README.md` | changed (later, on the user's word) | "PBT reward-group search" section with the replay command |
| `docs/handover/e2e_live/AGENT_CONTEXT.md` | changed | event lines (living-file rule) |

### G.2 The environment hook (code) [SAME mechanism; base env and term lists MAP / Q]

Appended to `e2e_env_cfg.py`. **Shown with the source's 4 groups; the two unassigned S4V terms are marked with Q4.**

```python
# --------------------------------------------------------------------------- #
# PBT reward-group search (fine_tune/PBT_PORT_PLAN.md). Tracking = anchor (x1), constraints fixed.
# --------------------------------------------------------------------------- #
REWARD_GROUPS = {
    "G1": ("lin_vel_z_l2", "ang_vel_xy_l2", "flat_orientation_l2", "upward", "nose_down_rate",
           "ride_attitude_rate", "cg_circle", "cg_rate"),
    "G2": ("joint_pos_penalty", "joint_deviation_hip", "joint_mirror", "stand_still"),   # + "stand_hold"?  (Q4)
    "G3": ("feet_air_time_step", "feet_air_time_variance", "diagonal_pair_gait", "stroke_headroom",
           "stumble_reflex"),
    "G4": ("joint_torques_l2", "joint_acc_l2", "joint_acc_wheel_l2", "joint_power", "action_rate_l2",
           "smoothness_legs", "contact_forces"),
}
REWARD_ANCHOR = ("track_lin_vel_x_exp", "track_lin_vel_x_progress", "track_lin_vel_y_exp", "track_ang_vel_z_exp")
#                + "track_lin_vel_x_wide"?  (Q3a / Q4)
REWARD_FIXED = ("base_height", "cg_outside", "joint_pos_limits", "soft_torque_limit", "undesired_contacts",
                "self_clearance", "fall_penalty")
_PBT_SHOWN: set = set()


def apply_reward_scales(rewards: dict, scales: dict) -> dict:
    """[SAME as the source G.2] Copy of ``rewards`` with every term of each named group x its factor (order kept)."""
    import math as _m
    out = dict(rewards)
    for group, factor in scales.items():
        if group not in REWARD_GROUPS:
            raise ValueError(f"XT_PBT_SCALES: unknown group {group!r}; allowed {sorted(REWARD_GROUPS)}")
        factor = float(factor)
        if not _m.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"XT_PBT_SCALES: factor for {group} must be finite and > 0, got {factor}")
        for name in REWARD_GROUPS[group]:
            if name not in out:
                raise KeyError(f"XT_PBT_SCALES: term {name!r} of {group} is not in this task's rewards")
            out[name] = dataclasses.replace(out[name], weight=out[name].weight * factor)
    return out


def pbt_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """[MAP] REF's environment (S4V: cap from XT_E2E_CAP = 6.5, DR from XT_E2E_CARRIED) with the reward groups
    scaled. Source: e2e_env_cfg("S6") minus track_lin_vel_x_wide."""
    cfg = e2e_env_cfg("S4V", play=play)
    # Q3a: cfg.rewards.pop("track_lin_vel_x_wide", None)   <- source line; kept or dropped per the user's answer
    # Q3b: freeze the force ADR at REF's ranges (moving=False) or leave S4V's moving force ADR
    scales = _pbt_scales()   # Q5: json.loads(os.environ["XT_PBT_SCALES"]) (source) or the per-segment config copy
    if not isinstance(scales, dict):
        raise ValueError("XT_PBT_SCALES must be a JSON object, e.g. {\"G3\": 2.0}")
    cfg.rewards = apply_reward_scales(cfg.rewards, scales)
    key = json.dumps(scales, sort_keys=True)
    if key not in _PBT_SHOWN:          # printed once per process (the cfg is built at import for task registration)
        _PBT_SHOWN.add(key)
        print(f"[XT_PBT_SCALES] {key}")
        for n, t in cfg.rewards.items():
            print(f"[XT_PBT_SCALES]   {n:28s} {t.weight:+.6g}")
    return cfg
```

Registration [SAME pattern; this repo's E2E registrations use `rl_cfg=dhav1w_phase1_ppo_runner_cfg()` and
`runner_cls=Dhav1wSymmetryRunner`]:

```python
from .e2e_env_cfg import pbt_env_cfg as _pbt_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT",
    env_cfg=_pbt_env_cfg(),
    play_env_cfg=_pbt_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)
```

**Facts this relies on, checked here [MAP]:**
- `e2e_env_cfg("S4V")` = `e2e_env_cfg("S4T")` + `_add_speed` = `e2e_env_cfg("S4")` + `_add_slopes(block="slope_tilt")`
  + `_add_speed`. The S4 branch builds force ADR with `moving=True` and DR from `carried_dims(XT_E2E_CARRIED)` (Q3b).
- The cap comes from `XT_E2E_CAP` (`_frozen_cap`); the orchestrator set 6.5 for S4V (`stage_env.json`).
- `fall_penalty` weight −12500 per second = −250 per fall at step_dt 0.02 [SAME].
- `RewardTermCfg` is a dataclass (`dataclasses.replace` is used on reward terms throughout the file).
- `XT_ANCHOR_BETA > 0` at import switches PPO to `AnchoredPPO` (`rl_cfg.py:89`), which needs `XT_ANCHOR_CKPT`.
- `--experiment_name mjlab/dhav1w/pbt` → runs in `logs/him_rsl_rl/mjlab/pbt/dhav1w/<date>_<run_name>/` (same layout
  as `mjlab/dhav1w/e2e` → `logs/him_rsl_rl/mjlab/e2e/dhav1w/…`). PBT run names start with `pbt_`, so the pipeline's
  `run_dirs()` glob `*_e2e_<TAG>*` never matches them.
- Registering a new task builds `_pbt_env_cfg()` at import of the task package (every `train.py`, every probe). With
  `XT_PBT_SCALES` unset it is all-1.0 and prints one `[XT_PBT_SCALES] {}` block per process [SAME as the source].
  It also requires `XT_E2E_CAP`-free import to work (S4V's builder falls back to `speed_cap`): verified by H.1.

### G.3 Training one segment [SAME script, MAP values]

`fine_tune/pbt/segment.sh` (bash, `set -euo pipefail`):

```bash
#!/usr/bin/env bash
# usage: segment.sh <instruction.json> <workdir>
#   workdir holds: ref/model_REF.pt, ref/carried_ranges.json, ref/ref_meta.json (cap), parent/model_500.pt + parent/params/
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
: "${PY:?set PY to the dhav env python}"
INS="$1"; W="$2"
j() { "$PY" -c "import json,sys; d=json.load(open('$INS')); print(eval(sys.argv[1]))" "$1"; }
RUN="pbt_r$(j "'%02d' % d['round']")_m$(j "d['member']")"
CAP=$("$PY" -c "import json; print(repr(json.load(open('$W/ref/ref_meta.json'))['cap']))")
# = run_pipeline.LEGACY_ENV (read from the module, never a second hand-written list) + XT_REWARD_SCALES
for v in $("$PY" -c "import sys; sys.path.insert(0,'train'); import run_pipeline as r; print(' '.join(r.LEGACY_ENV))") \
         XT_REWARD_SCALES XT_E2E_PHASE XT_E2E_LAT_CEIL XT_STD_ANNEAL XT_ANCHOR_SCALE XT_STD_TIMING XT_ACT_PERTURB; do
  unset "$v"; done
export XT_E2E_CONFIG="$REPO/configs/pipeline.yaml" XT_E2E_CAP="$CAP" XT_E2E_CARRIED="$W/ref/carried_ranges.json" \
       XT_CARRY_CURRICULUM=1 XT_ANCHOR_BETA=0.1 XT_ANCHOR_CKPT="$W/ref/model_REF.pt" \
       XT_PBT_SCALES="$(j "__import__('json').dumps(d['scales'], sort_keys=True)")" \
       OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$PY" scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT --num_envs 4096 \
  --device "${XT_DEVICE:-cuda:0}" --max_iterations "$(j "d['iters_arg']")" --experiment_name mjlab/dhav1w/pbt \
  --run_name "$RUN" --logger tensorboard --headless --seed "$(j "d['seed']")" --warm_start "$W/parent/model_500.pt"
```

[MAP] differences from the source script, none of them behavioural:
- the scrub list is read from `run_pipeline.LEGACY_ENV` (identical to the source's 18 names) plus the env switches
  this repo added since (`XT_E2E_PHASE`, `XT_E2E_LAT_CEIL`, convergence-v2 switches), so no stray variable from the
  shell changes the env or PPO (same purpose as the source's scrub);
- `ref/model_REF.pt` instead of `ref/model_S5.pt`; cap from `ref_meta.json` written with `repr()` (6.5);
- `XT_PBT_SCALES` line: kept **only if Q5 = env var**; otherwise replaced by `XT_E2E_CONFIG=<segment copy of
  configs/pipeline.yaml with pbt.scales set>` (the `launch_screen.py` mechanism) and `pbt_env_cfg` reads the scales
  from that config. The printed `[XT_PBT_SCALES]` check (D.2) is identical either way.
- XT_E2E_CARRIED: REF's carried file = `logs/pipeline/S4V/carried_ranges.json` (what `stage_env` gives a stage
  warm-started from S4V). Under Q3b-(a) only its DR entries are read (the S4 builder reads DR only); under Q3b-(b) its
  force entries (kick 20, push_offset 0.2, push_vertical 0.0, pull 12) would be frozen into the env. **Note:** these
  differ from S4T's file (kick 100, push_offset 1.0, push_vertical 0.56) that REF itself trained with.

Round 1: `parent/model_500.pt` is a copy of REF with REF's `params/` [SAME]. Seed = `1000 · r + member_index` [SAME].
**Seed caution [MAP]:** the pipeline's training seed is 42; segment seeds are 1001…8004, never 42 (as in the source).

### G.4 The decision logic [SAME]
`fine_tune/pbt/pbt_core.py` = the kit file. Functions `wilson`, `speed_index`, `units`, `fitness`, `vetoes`, `perturb`,
`decide`. Inputs: `metrics.json` dicts per member and for REF, the scales, the round. Output:
`{"round", "rows", "rank", "actions"}`, each action `{"action": continue|exploit|restart_from_ref, "parent": id|"REF",
"scales": {...}}`. Only edits allowed without a question: none. Edits that depend on answers: `GROUPS` (Q4), the V3
floor line (Q9), the V6 condition (Q20), slope vetoes (Q7).

### G.5 Evaluation of one member: `fine_tune/pbt/eval_member.py` [SAME steps, MAP flags]

```
usage: eval_member.py --ckpt <model_500.pt> (or --policy <final.pt>) --out <dir> --cap <REF cap>
                      [--seeds 48 --seed0 500 --lat-seeds 24 --workers 8 --laws xterra2026]
```

1. If `--ckpt`: `scripts/export_deploy.py <ckpt> --out <out>/export --lat-acc 2.943 --vx-max <cap>
   <run_pipeline.export_flags(P)>` [MAP: + the wheel-lock flags `--wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0`,
   from the config, so PBT judges what would ship]. Then grep `[export] forward clamp <cap> m/s` in the export log
   (`export_deploy.py:140` prints exactly that), else exit 3. `params/` must sit next to the checkpoint. `<cap>` is
   the exact float from `ref_meta.json` (`repr`).
2. **Audit**, serialised with `flock <hub>/locks/audit.lock`, once per law in `--laws`:
   `scripts/deploy_audit.py --policy <out>/export/final.pt --workers 1 --actuator-model <law> --out <out>/audit_<law>`.
3. **Speed probe:** `train/eval/speed_probe.py <policy> --cmds 4.0 5.0 <cap> --payloads 0 10 --workers 4
   --actuator-model xterra2026 --out <out>/speedprobe.json` [SAME cmds: 4.0, 5.0, cap=6.5; the pipeline's S4V gates
   use 5.0/5.5/6.0/6.5 — the probe is reported only, not used by F or vetoes, so the source's list is kept].
4. **Terrain:** `XT_ACT_LAW=xterra2026 OMP_NUM_THREADS=1 XT_ULTIMATE_TEST=<repo>/third_party/xterra_ultimate_test
   <screen tool (Q6)> --models <policy> --scen cruise55 stopgo steer4 --seeds 48 --seed0 500 --workers 8
   [broad flags] --out <out>/terrain.json`. Workers 32 → **8** [MAP: compute rule; time only].
5. **Latency (Q8):** the sweep variant with `XT_ACT_DELAY_MS=40`, `--seeds 24 --seed0 500`, `--out <out>/lat40.json`.
6. *(Q7 only)* slope battery, `ww_probe`.
7. **Summary:** `metrics.json` with the D.3 fields (`sys.path.insert(0, "train/eval"); from gate_report import
   terrain_stats`).

REF is evaluated once by the same script (`coordinator.py ref`), on the same seeds.

### G.6 Protocol, state, worker and coordinator [SAME schemas; hub path per Q1]

Hub tree (`<hub>` = `logs/pbt/hub/` in variant A, `/sarang/<user>/xt_pbt/` in variant B):

```
ref/   model_REF.pt  params/  carried_ranges.json  ref_meta.json  metrics.json (REF on seeds 500-547)
rounds/rRR/mM/  instruction.json  parent/{model_500.pt,params/}  out/{model_500.pt,params/,events.*,console.log.gz}
                done.json  eval/{export/,audit_xterra2026/,speedprobe.json,terrain.json,lat40.json}  metrics.json
rounds/rRR/decision.json
state.json   PBT_LOG.md   STOPPED (when stopped)   STOP (user's clean stop)   locks/   logs/
```

`ref_meta.json` [MAP]:

```json
{"source": "logs/pipeline/S4V/selected/model_3000.pt", "sha256": "...", "selected_iter": 3000,
 "cap": 6.5, "cap_source": "state.json stages.S4V.cap (cap_from speed.cap)",
 "pipeline_commit": "<git rev-parse HEAD>", "copied_at": "..."}
```

`instruction.json`, `done.json`, `state.json`: exactly the source's schemas (source G.6), with `slot` values from Q1
(`local1`, `local2` or the source's names).

`worker.py` loop [SAME]: every 60 s find the newest round with an instruction for my member and no `done.json` → D.1
checks → pull ref (cached) and parent → verify SHA-256 → run `segment.sh` (console → `<workdir>/train.log`) → find
`logs/him_rsl_rl/mjlab/pbt/dhav1w/*_pbt_rRR_mM/model_500.pt` (retry once if missing) → D.2 + `segment_health` → push
`out/` → push `done.json` LAST. Variant A: one systemd user unit `xt-pbt-worker` driving 1-2 local slots (queue of
members per round); `MemoryMax` set like the other units.

`coordinator.py` [SAME commands]: `init`, `ref <bundle>`, `run`, `status`, `lineage <member>`, `final`. The `run`
loop is the source's (start segments for free slots, start one eval per `done.json`, decide when all P `metrics.json`
exist, stop rules, write round r+1 instructions with parent path + SHA, scales, seed `1000(r+1)+m`). Variant A runs it
as systemd user unit `xt-pbt-coord`; variant B in `tmux` on sarang (or a 1-CPU job).

Clean stop [SAME]: `touch <hub>/STOP` → the coordinator finishes the current decision and stops.

### G.7 `fine_tune/pbt.yaml` [SAME keys; values per answers]

```yaml
# PBT reward-group search (fine_tune/PBT_PORT_PLAN.md). Read by train/pbt/*.py only.
task: xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT
experiment: mjlab/dhav1w/pbt
num_envs: 4096
iters_arg: 501                 # -> model_500.pt
anchor_beta: 0.1               # Q11 (confirm)
ref: {stage: S4V}              # Q2: logs/pipeline/S4V/selected/model_<selected_iter>.pt, cap from state.json
seed_base: 1000                # segment seed = seed_base * round + member
decision_seed: 42
rounds_max: 8
early_stop: {from_round: 4, window: 3, min_gain: 1.0}
deadline: {no_new_round_after: "<Q13>", last_round_end: "<Q13>"}
exploit_margin: 2.0
explore: {factors: [0.8, 1.25], clip: [0.25, 4.0]}
groups: [G1, G2, G3, G4]       # Q4
initial_scales:
  m0: {}
  m1: {G1: 2.0}
  m2: {G2: 0.5}
  m3: {G3: 2.0}
  m4: {G4: 0.5}
slots:                          # Q1 + F.4 benchmarks
  m0: local1
  m1: local1
  m2: local1
  m3: local1
  m4: local1
eval:
  screen: <Q6>                  # pinned (terrain_headless.py, source) | broad (terrain_broad.py, pipeline today)
  seeds: 48
  seed0: 500
  lat_seeds: 24                 # Q8
  lat_ms: 40
  workers: 8                    # source 32; <= ~10 sim workers rule
  scenarios: [cruise55, stopgo, steer4]
  laws: [xterra2026]
  slopes: <Q7>
final:
  seed0: [600, 700]
  seeds: 96
  laws: <Q10>                   # source: [xterra2026, xterra2026_dcbrake, auto]
  latency_ms: [0, 20, 40, 60]   # Q8
hub: {root: logs/pbt/hub, transport: local}   # Q1
```

---

## Part H. Testing

### H.1 Unit tests (CPU, before anything runs) [SAME + MAP]
- `tests/test_pbt_core.py` (the kit's, unchanged): units; each veto V1-V6; non-critical loss alone allowed; V3 floor
  follows REF below 5 m/s; exploit on veto and on margin; no churn below margin; top-down parents; determinism;
  clip range; all-vetoed → `restart_from_ref`.
- `tests/test_pbt_env.py`:
  - builds `pbt_env_cfg()` with `XT_E2E_CAP=6.5`, `XT_E2E_CARRIED` = a temp copy of `logs/pipeline/S4V/carried_ranges.json`,
    scales unset (patch `E.CONFIG_PATH` as the existing tests do);
  - the reward set is exactly the 37 names of Appendix 1 (35 if Q3a drops the wide kernel, 38 if any other change);
  - every term is in exactly one of `REWARD_GROUPS`, `REWARD_ANCHOR`, `REWARD_FIXED` (fails today for `stand_hold`
    and `track_lin_vel_x_wide` until Q3a/Q4 are answered — intended);
  - **identity at 1.0** [new safety test, no behaviour]: with scales `{}` every weight equals `e2e_env_cfg("S4V")`'s,
    term by term (and, if Q3a keeps the wide kernel, the whole env + agent yaml dump equals S4V's frozen
    `params/*.yaml` apart from the task name, the `adopt_check` method);
  - for each group and factor 0.5 / 2.0: only that group's weights change; dict order kept;
  - bad scales raise (unknown group, ≤ 0, non-finite, term missing);
  - `fall_penalty × step_dt == −250`;
  - with `{"G3": 2.0}`: `stumble_reflex` = 4.0, tracking weights unchanged.
- `tests/test_pbt_protocol.py` [new; covers code the source specified but did not test]: instruction validation (D.1),
  `segment_health` on synthetic series (each of nan / value_blowup / reward_collapse / ok), lineage writer/reader
  round trip, stop rules (round limit, stall window, deadline), local transport `get/put/exists/ls`.
- Full suite: `OMP_NUM_THREADS=1 $PY -m pytest -q tests/` — every test that passes on `fd0c9c4` must still pass.

### H.2 Smoke test (≈ 5 min) [SAME, MAP start point]
`segment.sh` with `iters_arg: 3`, parent = REF = S4V m3000, `carried_ranges.json` = S4V's, cap 6.5, 4096 envs, a
throw-away hub. Pass when: the log shows `[XT_PBT_SCALES]`, the warm-start line, `terrain levels restored` and the
anchor line with β 0.1; the run dir holds `model_0.pt` and `model_2.pt` (last = `iters_arg − 1`); `eval_member.py` on
`model_2.pt` with `--seeds 2 --lat-seeds 2` writes a complete `metrics.json`.
(The source used S0 selected because S5 did not exist yet; here REF exists, so the smoke runs on the real REF.)

### H.3 Dry run of the whole loop (≈ 45-60 min on this PC) [SAME]
REF = S4V m3000; `iters_arg: 21`; eval seeds 4 / lat 4; 2 rounds; P as decided. Pass when instructions reach every
slot; SHA checks pass; segments train and push; evaluations run; `decision.json` is written and round 2's parents and
scales follow it; `STOPPED` appears after round 2; `coordinator.py lineage m<k>` writes a valid lineage;
`replay.py --dry` prints the right commands. Afterwards move the dry hub to `logs/pbt/_dry/`.

---

## Part I. Operating it [SAME, MAP commands]

### I.1 Launch sequence (only after the user's go)
1. `xt-final` finished; no other training on the GPU except what the ≤ 2 rule allows.
2. `$PY train/pbt/coordinator.py init` (writes `state.json` from `fine_tune/pbt.yaml`, P, slots, `code_commit`).
3. `$PY train/pbt/coordinator.py ref logs/pipeline/S4V/selected/model_3000.pt` → REF bundle (checkpoint, `params/`,
   `logs/pipeline/S4V/carried_ranges.json`, cap 6.5), REF evaluation (~12 min) → `ref/metrics.json`.
4. `systemctl --user start xt-pbt-worker` and `systemctl --user start xt-pbt-coord` (variant A), each started with
   `systemd-run --user --unit … -p MemoryMax=24G` like the other `xt-*` units.
5. `[decision]` line in `logs/pbt/PBT_LOG.md` and an `AGENT_CONTEXT.md` event.

### I.2 Watching (every 20-25 min, lead with vetoes and regressions)
`coordinator.py status`; `tail -f logs/pbt/hub/PBT_LOG.md`; `journalctl --user -u xt-pbt-worker -f`; `nvidia-smi`;
TensorBoard on `logs/him_rsl_rl/mjlab/pbt/dhav1w` (a second TB unit or `--logdir_spec`).

### I.3 Failures [SAME table]

| Symptom | Action |
|---|---|
| machine / process dies mid-segment | the worker restarts (`Restart=on-failure`); the segment reruns from its parent (no partial resume) |
| `health != ok` repeatedly on one slot | look at the machine (thermal, RAM); the member is replaced by exploit anyway |
| eval fails | rerun once; second failure → that member V0 this round |
| everyone vetoed | `restart_from_ref` (automatic); twice → stop PBT and report |
| transport fails (variant B) | switch `hub.transport: git`, restart workers |

### I.4 Stopping [SAME]
`touch <hub>/STOP`; then `systemctl --user stop xt-pbt-worker`. Never kill jobs that are not ours.

---

## Part J. Final decision, submission, reproducibility

### J.1 Candidates [SAME rule, MAP names]
- **PBT top 2:** the two highest F among every (member, round) checkpoint with no veto, across all rounds.
- **The pipeline's pick:** `final.pt` + `deploy.yaml` at the repo root as `xt-final` leaves them (S4V m3000 at the
  clamp `final_pick` chooses among 5.5 / 6.0 / 6.5).
- **REF:** S4V m3000. [MAP] REF and the pipeline's pick are the **same checkpoint**; they differ only by the forward
  clamp if `final_pick` chooses < 6.5. **Q18**: compare against both, or only the shipped one.

### J.2 Evaluation (≈ 1.5-2 h on this PC) [SAME content, MAP workers]
`coordinator.py final` runs `eval_member.py` for each candidate with: seeds 600-695 and 700-795 (2 x 96 x 3 = 576
runs); audit under the laws of **Q10**; speed probe at 3 / 4 / 5 / cap m/s with 0 and 10 kg; latency 0 / 20 / 40 /
60 ms (48 seeds x 3) (**Q8**); CoT. F recomputed with N = 576 (u_f = 6 falls, u_s = 1 %).

### J.3 The ship rule [SAME conditions; Q-dependent items marked]
The best PBT candidate replaces the pipeline's pick only if **all** hold:
1. falls on 576 fresh runs not significantly worse (Wilson lower(PBT) ≤ Wilson upper(pipeline));
2. F_fresh(PBT) − F_fresh(pipeline) ≥ 2.0;
3. no V1 / V2 veto against the pipeline's pick under the laws of **Q10**;
4. top speed ≥ (the floor of **Q9**) at 0 and 10 kg;
5. CoT ≤ 1.05 x pipeline;
6. 40 ms latency falls not significantly worse (**Q8**);
7. the user's visual check, side by side, with the vendored evaluator:
   `cd third_party/xterra_ultimate_test && $PY scripts/Terrain.py --model <abs>/final.pt --gamma 1.0`
   (or `train/eval/terrain_ramps.py` for slopes).
Otherwise the pipeline's pick ships, PBT goes into the report as an experiment [SAME].

### J.4 If PBT wins: export and reproducibility [SAME steps; Q14 decides the official path]
1. Export the winner with `run_pipeline.export` flags (wheel lock) at the chosen clamp; copy `final.pt`,
   `deploy.yaml`, `final_weights.pt`, `agent.yaml` to the root and `submission/`; check with
   `python runners/policy.py final.pt` and `$PY scripts/export_final.py --check final.pt`.
2. `logs/pbt/lineage_<winner>.json` = ordered segments from REF to the winner (source schema: ref path + SHA,
   per segment round, member, scales, seed, iters_arg, parent_sha256, out_sha256; code_commit; eval).
3. `fine_tune/pbt/replay.py logs/pbt/lineage_<winner>.json` replays those segments on one GPU through `segment.sh`, each
   warm-starting from the previous segment's `model_500.pt` (~22.5 min per segment here). Not bit-identical (GPU
   nondeterminism), like the pipeline; say so in the report.
4. Commit `logs/pbt/`, `fine_tune/pbt.yaml`, `fine_tune/pbt/`, the tests and the README section **only on the user's word**;
   push "not now".
5. Optional, recommended [SAME]: replay the winner and evaluate it on 96 fresh seeds to show the reproduction lands in
   the confidence interval.
6. **Std convergence (< 0.3)** then runs on the shipped candidate as the LAST training step, before `final` (binding
   rule; not part of PBT).

### J.5 If PBT does not win [SAME]
Ship the pipeline's pick unchanged; still commit `logs/pbt/` and the code (on the user's word) as report evidence.

---

## Part L. Search v2: memory, backjumping, grace, fresh-seed checks (user 2026-12-02, "fold it in, start from the end of round 1, ensure reproducibility is not lost")

Why: round 2 (from r01 m2) raised falls in every member (fresh seeds: r01 m2 7/144 -> r02 m2 19/144 + self-contact),
and the v1 search can neither go back to a better snapshot nor remember why a branch failed. v2 borrows from CDCL
(conflict analysis, learned clauses, non-chronological backjumping, activity) and PB2 (a model picks the nudge
direction), adapted to noisy, continuous, path-dependent results.

### L.0 User answers (2026-12-02) and implementation status
- Discarded runs count as evidence (archive entries that are never parents): `_discarded/r02_from_m2_v1` (round 2 v1,
  all from r01 m2) and `_discarded/r02_from_m1_auto_rule` (one finished member, evaluation stopped at 90 runs ->
  `metrics_partial.json`, falls only).
- Hard failures (replace even in the grace round) = actual events: V0, V1, V6, V7, V8 (option A).
- Restart from the end of round 1 keeping the user's pick m2 (`rounds/r01/choice.json` kept; the v1 decision of round
  1 is kept as `decision_v1.json`).
- Nudge direction: earned trust, start 0.6, in [0.5, 0.9], +-0.1 per round by comparing, with the model refitted on the
  new results, how often last round's model-chosen and random-chosen directions were right.
- "Ensure that the entire process is reproducible at any cost": decision_inputs.json + `redecide R --check` (byte for
  byte), code snapshot per code hash in `<hub>/provenance/<hash>/` (+ legacy copies of the two earlier hashes), the
  instruction recipe per segment (replay.py / lineage follow parent pointers across rounds), MOVED.json for archived
  runs.
- Implemented (uncommitted): `fine_tune/pbt/pbt_v2.py` (decision), `archive.py` (archive + inputs), coordinator
  (`preview`, `redecide`, fresh checks, any-round `choose`, code snapshot, final from the archive), eval_member
  `--fresh`, report, `fine_tune/pbt_rules.yaml`, `tests/test_pbt_v2.py`; 276 tests pass; plumbing tested on a hub copy.
- **Grace turned off (user 2026-12-02 01:41, "Turn grace off"):** `pbt_v2.GRACE_ROUNDS = 1`, so soft vetoes, backjump and
  bottom truncation apply after every round (L.3 is kept in the code but inactive); hard failures = option A as before.
- **Launch set-up (user 2026-12-02 02:20, "Yes, set up and launch"):** force ranges frozen at REF's (option B:
  `v2.freeze_forces`, written to every instruction's `env` and the segment config's `fine_tune.freeze_forces`, checked
  in the train log `[XT_PBT_FORCES] frozen`, health `forces_mismatch` otherwise; round-1 segments had moving ranges);
  rule R1 approved; exact-repeat block (no planned segment may equal an archived one or another plan of the same
  round). Measured before the launch (diag `logs/pbt/hub/diag/ckpt_traj`): r01 m2's falls on seeds 500 were 13 / 19 /
  19 at iterations 100 / 200 / 300 against 1 at 500, i.e. segment results are very noisy (checkpoint luck).
- **Automatic selection (user 2026-12-02 ~04:25):** `manual_gate: false`; from the round-2 gate on, the coordinator picks
  each round's best itself (top F among non-vetoed members), still running the fresh-seed checks and writing the report.
- Precisions of L.2-L.5 as built: F (and so backjump / ranking / bottom) is always computed on the search seeds
  (144 runs, comparable for every snapshot); the fresh-seed numbers are shown in the report for the user's pick, not
  mixed into F. Backjump applies after the grace round like the other soft rules. If every nudge is blocked by rules
  the member restarts from REF with all scales 1. Rule R1 (G2 <= 0.5 and G1 <= 1.0 for >= 1000 it) is proposed,
  NOT approved.

### L.1 Changes to the score (user 2026-12-02)
- z_top removed: F = 2 z_f + z_s + 0.5 z_t again (round 1's stored F is already on this formula).
- Margin tolerances kept (Sixth answers 2).

### L.2 Archive and backjumping (fixes "+5 then -15")
- Every evaluated snapshot (REF, every member of every round, including the fresh-seed confirmation) is an archive
  entry `<hub>/archive.json`: {id "rRR/mM", path, sha256, F, vetoes, hard_fail, fresh-seed falls, parent id, scales,
  cumulative iterations since REF}. Derived only from files in the hub (rebuilt from them on every run; no hidden state).
- Revert rule: a member that ends a round worse than its own parent by >= exploit_margin (2.0 in F) does not
  continue from its child: it restarts from the parent snapshot with model-chosen scales (L.5). Recorded as action
  "backjump".
- The user's pick at each gate may be any archive entry (`coordinator.py choose R rKK/mM`), not only this round's
  members; replaced members copy it.

### L.3 Grace round (fixes "-5 then +15")
- A member whose scales or parent changed this round ("new") is replaced next round only on a HARD failure
  (L.7 decision). Soft failures (margin checks, V2 audit count, V3 top-speed floor, V4 CoT) and a bottom rank do not
  replace it until it has had 2 rounds (1002 iterations) on its scales. The bottom-member truncation applies to
  members past their grace round only.

### L.4 Fresh-seed confirmation each round
- After the round's evaluations, the top 3 candidates (by F among members without a hard failure, plus the user's
  previous pick's line) get 144 broad runs on seeds 800 + 100 (r-1) .. +47 (never used by the search, the final
  (600-795) or the pipeline). Stored as `<member>/eval/fresh/`. The report shows both seed sets; ranking uses the
  pooled 288 runs for those members.

### L.5 Memory: learned rules and the direction model (CDCL-style, noise-aware)
- Rules ("learned clauses") `fine_tune/pbt_rules.yaml`, each: id, condition on (group scales, cumulative iterations on
  those scales, parent kind), effect (failure it predicts), evidence (hub files + sha256), confidence
  (low/medium/high), proposed_at, approved_by_user, expires_after_round. Proposed by me after diagnosis at each gate;
  active only when the user approves it. A nudge that falls inside an active rule is redrawn (tabu); after 20 draws
  the closest allowed vector is used. Every decision records which rules were active and which draws they rejected.
- Activity (VSIDS-like): per group, the number of active rules mentioning it; groups with activity >= 1 are nudged by
  x0.9 / x1.1 instead of x0.8 / x1.25 (smaller steps near known failure regions).
- Direction model (PB2-lite): ridge regression of z_falls and z_speed on log(scales) + parent F, fitted on every
  archive entry with metrics (data and coefficients saved to `rounds/rRR/model.json`). With >= 8 points, each
  group's nudge direction is the one that raises the predicted F (2 z_f + z_s) with probability 0.75 (0.25 random,
  for exploration); with < 8 points, random as in v1. Deterministic: RNG seed 42*100003 + r as before.

### L.6 Reproducibility (must not be lost)
- Training of any snapshot is defined by its instruction.json (parent path + sha256, scales, seed, iterations) and
  the code hash; lineage() already follows parent pointers across rounds, so backjumps replay with replay.py and the
  pipeline's adopt stage unchanged.
- Every search decision is reproducible from recorded inputs: metrics.json files, archive.json, the approved rules
  file snapshot (`rounds/rRR/rules.yaml` + sha256), model.json, choice.json, RNG seed; `decision.json` lists them.
  `coordinator.py redecide R --check` recomputes a decision from those files and must match byte for byte.
- Restart from the end of round 1: round 2 (from m2, v1 logic) is moved to `_discarded/r02_from_m2_v1/` (its runs too,
  out of logs/him_rsl_rl/mjlab/pbt/...: run_dirs never matches pbt runs, kept with the hub). Round 1 is untouched.
  Discarded data are evidence for rules and the model only through files listed with sha256.
- Code hash updated with a `[decision]` line; tests for every new rule; a dry run on the dry hub that exercises a
  backjump, a grace hold, a tabu redraw, a model-directed nudge and redecide --check.

## Part K. Questions for the user (every [Q-n]) and risks

Each question: what the source says, why it cannot be applied literally, the options, my recommendation. **Nothing is
built for a question until it is answered.**

| # | Question | Options (recommendation first) |
|---|---|---|
| **Q1** | **Hardware.** The source runs on 4 machines with sarang as hub. On 2026-12-01 you said the fine-tune runs on this PC's single GPU. Which? | **A. This PC only** (local hub, 1-2 training slots under the ≤ 2 rule, members queue within a round; ~2 h per round, E.2). B. The source's 4 machines (are they still available and set up?). C. This PC + some of them. Sub-questions for A: P = 5 (all source members) or 4? Run 2 members at once if the bench shows it saves time? |
| **Q2** | **REF / start point** (B1). | **S4V selected `model_3000.pt`** (the chain's last stage, = the shipped final.pt's checkpoint; also S4F's D1). Alternative: S4T's winner |
| **Q3a** | **`track_lin_vel_x_wide`.** The source removed it because in its pipeline it was the *S6 addition* REF had not trained with. Here REF trained with it (S4V recipe, weight 3.0). | **Keep it, in the anchor group (never scaled)** — this keeps "only the reward multipliers differ from REF's env", which is the source's intent. Alternative: remove it (literal source line; changes the env vs REF) |
| **Q3b** | **ADR.** The source's PBT env froze every range (only the reward changes). S4V's env keeps the force ADR **moving** (it is built on the S4 branch). | (a) **S4V env as is** (same env REF trained in; members may also drift in force-ADR level, which carry copies on exploit). (b) Freeze forces at REF's reached ranges from `S4V/carried_ranges.json` (kick 20, offset 0.2, vertical 0, pull 12) — closer to the source's intent, but these are lower than S4T's ranges REF started from, and it is a new env variant. I lean to (a) because it is the env REF was judged in, but (b) is the literal source mechanism: your call |
| **Q4** | **Groups.** The source has 4 groups; S4V has `stand_hold` (not in any source group). S4F (your D3) added G5 = `track_ang_vel_z_exp`; the source keeps it in the anchor. | **4 source groups; `stand_hold` → G2 (posture / standing, as S4F did); `track_ang_vel_z_exp` → anchor** (source). Alternatives: `stand_hold` → fixed; add G5 as a 5th searched group (then initial vectors need a 6th member or G5 stays 1.0 until explore moves it) |
| **Q5** | **How scales reach the env.** Source: env var `XT_PBT_SCALES`. Current rule (banner, S4F port rules): reward scales from the config, never an env var. | **Per-segment config copy** (`XT_E2E_CONFIG` = a copy of `pipeline.yaml` with `pbt.scales`, the `launch_screen.py` mechanism; same `[XT_PBT_SCALES]` print and check). Alternative: the env var as in the source |
| **Q6** | **Terrain screen** for rounds. Source: `terrain_headless.py` (pinned 10 kg corner). Pipeline from S3 on: `terrain_broad.py` (all four corners, random per-wheel friction). | **broad** (the screen that chose S3-S4V, so REF's numbers are comparable). Alternative: pinned (literal source) |
| **Q7** | **Slopes / wheel contacts.** The source's metrics have no slope battery and no `ww_probe`; the current chain judges both (S4T/S4V gates, S4V acceptance, S4F vetoes). Adding them is a logic change. | (a) **Vetoes only**, as `ft_accepts` / S4F: slope falls > REF + 2 or a new slope self-contact → veto; `ww_events` beyond Poisson noise → veto. F unchanged. (b) none (literal source). (c) slopes also inside F (needs a unit) |
| **Q8** | **Latency.** V5 and the 40 ms eval exist because the source's REF trained 20→40 ms. Ours never did (S5 archived); REF's 40 ms fall rate has not been measured. | **Keep V5 as "not significantly worse than REF at 40 ms"** (cheap, guards against regression). Alternative: drop the 72 latency runs and V5 (saves ~3 min/member) |
| **Q9** | **V3 top-speed floor.** Source text: `max(5.0, min(REF top0, REF top10) − 0.1)`; source code (kit, fixed 2026-12-01): `min(REF top0, REF top10) − 0.1`. REF's audit top speed is 4.43 / 3.85 m/s, so the text's 5.0 floor vetoes everyone. Same in ship rule 4. | **Code version (REF − 0.1)**. Also: should top0/top10 come from the audit's `top_speed_*` (cmd 8 ramp, clamp 6.5; source) or from the speed probe at a fixed command (5.5 / 6.0)? Recommend: audit, as the source |
| **Q10** | **Motor laws in the final decision.** Source: audit under `xterra2026`, `xterra2026_dcbrake`, `auto`, no veto under any. Current rule: `xterra2026` in training and every gate; never DC / dcbrake for gates. (The pipeline's `gates.actuator_laws` still lists all three for `final` reporting.) | **`xterra2026` decides; the other two reported only.** Alternative: the source rule (veto under any law) |
| **Q11** | **Anchor β.** Source: 0.1 to REF. REF itself was trained with β 0.3 (S4V). | **0.1** (source). Confirm |
| **Q12** | **Population and initial vectors.** Source: m0 `{}`, m1 G1 x2, m2 G2 x0.5, m3 G3 x2, m4 G4 x0.5. | **As the source** (same as your S4F D4 x2 / x0.5 directions). Confirm |
| **Q13** | **Dates.** The source's hard stops were 30 Nov 23:00 / 1 Dec 06:00. What are the repo freeze and the latest acceptable end of PBT? (Repo due 3 Dec; organisers evaluate the latest commit.) | Need: `no_new_round_after`, `last_round_end`, and whether convergence (< 0.3) + `final` must fit after it (~3-4 h) |
| **Q14** | **Official reproduction path.** Source: `replay.py` of the winner's lineage. Current rule: whatever ships must be reproducible by `run_pipeline.py run`. | **Both:** `replay.py` (source) and, if PBT wins, the lineage written into `configs/pipeline.yaml` as a PBT stage made of phases (warm from S4V, one phase per segment with its scales, `take_last`, like `s6_fixed`), so `run` reproduces it. Alternative: replay only |
| **Q15** | **S4F vs PBT.** `fine_tune/` holds the S4F screen (one group at a time, CTRL/CTRL2 noise, D1-D7). Does PBT replace it, run after it, or instead of it? Apply the S4F patch first (PBT would reuse its `apply_reward_scales`)? | Your call. If PBT replaces S4F: do not apply the S4F patch; PBT gets its own hook (G.2) |
| **Q16** | **Eval next to training.** Source rule: no evaluation batches on a training desktop (it doubled s/it once). On one PC they overlap (the pipeline's own gates already do). | **Allow overlap** with ≤ 8 sim workers and one eval at a time; s/it measured in `done.json` shows any slowdown. Alternative: evaluate only between trainings (+~1 h per round) |
| **Q17** | **Eval workers.** Source: 32 on sarang. Rule here: ≤ ~10 sim workers in total. | **8** (time only, no logic change). Confirm |
| **Q18** | **J comparison.** REF and the pipeline's pick are the same checkpoint (S4V m3000), differing only by clamp. | **Compare PBT top 2 vs the shipped `final.pt` (whatever clamp `xt-final` picks) and vs REF at 6.5.** Alternative: shipped only |
| **Q19** | **Where the code lives.** Source: new branch `pbt` cut from the base, never in the pipeline's checkout while it runs. | **Branch `pbt` from `scratch_run` `fd0c9c4` in a separate git worktree** (`../xterra_pbt`), so the live checkout and `xt-final` are never touched; merge on your word. Alternative: in this checkout after `xt-final` ends |
| **Q20** | **V6 strictness.** Source text: veto if `health != "ok"`; kit code: veto unless `health in (None, "ok")` (a missing health passes). | **Strict (text):** a missing `done.json` health is a broken segment. Alternative: keep the code |
| **Q21** | **Health / noise-unit tuning.** `segment_health` uses the source's mean-vs-median rule, which the pipeline replaced on 29 Nov after false stops; u_f = 3 was calibrated at 5 % falls (REF ~2.4 %). | **Keep both exactly (port as written)**; revisit only with evidence. Alternative: align `segment_health` with `run_pipeline.hard_failure` |

**Risks [SAME list, MAP]:**

| # | Risk | Effect | Mitigation |
|---|---|---|---|
| R1 | GPU time competes with std convergence and `final` | the last mandatory step slips | Q13 dates include convergence + final |
| R2 | It may find nothing | PBT does not ship | ship rule protects the submission [SAME] |
| R3 | Two trainings at once slower than expected | fewer rounds | bench (F.4) decides slots |
| R4 | Moving force ADR (Q3b-a) confounds reward effects | noisier comparisons | control member m0; or Q3b-b |
| R5 | Task registration builds the PBT env at every import | import cost + one print per process | measured in the smoke test; same as the source |
| R6 | Report must explain a lineage | more complex story than one pipeline | lineage + replay (+ pipeline stage per Q14) |
| R7 | PC overload | crash (twice at 18 workers) | ≤ 8 eval workers, one eval at a time, `MemoryMax` on units |

---

## Appendix 1. The 37 reward terms of S4V and their groups

Weights from `logs/pipeline/S4V/selected/params/env.yaml`. step_dt = 0.02 s. Group = the source's assignment;
**bold** = differs from the source's Appendix 1.

| Term | Weight (S4V) | Source weight | Group |
|---|---|---|---|
| `track_lin_vel_x_exp` | +2.0 | +2.0 | anchor |
| `track_lin_vel_x_progress` | +2.0 | +2.0 | anchor |
| `track_lin_vel_y_exp` | +2.0 | +2.0 | anchor |
| `track_ang_vel_z_exp` | **+4.5** (S4T yaw fix, std 0.25) | +3.0 | anchor (Q4: or G5) |
| **`track_lin_vel_x_wide`** | **+3.0** (S4V) | (S6 only, removed) | **unassigned → Q3a (anchor recommended)** |
| `lin_vel_z_l2` | −2.0 | −2.0 | G1 |
| `ang_vel_xy_l2` | −0.05 | −0.05 | G1 |
| `flat_orientation_l2` | −2.0 | −2.0 | G1 |
| `upward` | +1.0 | +1.0 | G1 |
| `nose_down_rate` | −0.4 | −0.4 | G1 |
| `ride_attitude_rate` | −2.462 | −2.462 | G1 |
| `cg_circle` | −1.0 | −1.0 | G1 |
| `cg_rate` | −1.0 | −1.0 | G1 |
| `joint_pos_penalty` | −1.0 | −1.0 | G2 |
| `joint_deviation_hip` | −0.1 | −0.1 | G2 |
| `joint_mirror` | −0.05 | −0.05 | G2 |
| `stand_still` | −2.0 | −2.0 | G2 |
| **`stand_hold`** | **−3.0** (S4T) | (absent) | **unassigned → Q4 (G2 recommended)** |
| `feet_air_time_step` | +1.0 | +1.0 | G3 |
| `feet_air_time_variance` | −1.0 | −1.0 | G3 |
| `diagonal_pair_gait` | +1.2 | +1.2 | G3 |
| `stroke_headroom` | +0.7 | +0.7 | G3 |
| `stumble_reflex` | +2.0 | +2.0 | G3 |
| `joint_torques_l2` | −2.5e-5 | −2.5e-5 | G4 |
| `joint_acc_l2` | −2.5e-7 | −2.5e-7 | G4 |
| `joint_acc_wheel_l2` | −2.5e-9 | −2.5e-9 | G4 |
| `joint_power` | −2e-5 | −2e-5 | G4 |
| `action_rate_l2` | −0.01 | −0.01 | G4 |
| `smoothness_legs` | −0.01 | −0.01 | G4 |
| `contact_forces` | −1.5e-4 | −1.5e-4 | G4 |
| `base_height` | −100.0 | −100.0 | fixed |
| `cg_outside` | −10.0 | −10.0 | fixed |
| `joint_pos_limits` | −5.0 | −5.0 | fixed |
| `soft_torque_limit` | −5.0 | −5.0 | fixed |
| `undesired_contacts` | −1.0 | −1.0 | fixed |
| `self_clearance` | −1.0 | −1.0 | fixed |
| `fall_penalty` | −12,500 /s (= −250 per fall) | same | fixed |

4 + 1 + 8 + 4 + 1 + 5 + 7 + 7 = 37. `thigh_drive` is not built (`speed.thigh_drive.weight: 0.0`); if it ever is, it
needs a group too (S4F put it in G3).
Note: the slope relax (`relax_terms`: `joint_pos_penalty`, `joint_mirror`, `stand_still`, `joint_deviation_hip`
x (1 − 0.5·gate) on slopes) multiplies inside the term, so a G2 multiplier scales the relaxed value too — same as
any weight change; no special handling [MAP note].

---

## Appendix 2. Timeline (relative; absolute dates need Q13)

| Step | Duration (variant A, estimate) |
|---|---|
| Answers to Part K | — |
| Implement Part G + H.1 tests (worktree, no GPU) | ~3-4 h |
| H.2 smoke (5 min) + bench (15 min) + H.3 dry run (~1 h) | ~1.5 h |
| REF bundle + REF evaluation | ~15 min |
| Rounds 1…≤ 8 | ~2 h each (1.5-1.8 h with 2 slots) |
| Part J final decision | ~1.5-2 h |
| User's visual check, ship decision | user |
| Std convergence (LAST) + `final` | ~3-4 h (outside PBT) |
| README / MODEL_CARD / commit (user's word) | — |

---

## Appendix 3. Pre-launch checklist

- [ ] Part K answered; the answers written into this file and `fine_tune/pbt.yaml`
- [ ] `xt-final` finished (or the work is in a separate worktree, Q19)
- [ ] H.1: full test suite passes, incl. `test_pbt_core.py`, `test_pbt_env.py`, `test_pbt_protocol.py`
- [ ] F.4 bench recorded; P and slots written
- [ ] H.2 smoke and H.3 dry run passed; dry hub archived
- [ ] REF bundle copied, SHA recorded, cap 6.5 recorded, REF `metrics.json` complete
- [ ] units use `MemoryMax`; ≤ 2 GPU trainings and ≤ ~10 sim workers in total verified with everything running
- [ ] `AGENT_CONTEXT.md` event line written
- [ ] the user said go

---

## Appendix 4. Discrepancy register (source text vs source code vs binding rules)

Every place where porting "exactly" is ambiguous. None is resolved here; each points to its question.

| # | Item | Source text | Source code (`pbt_kit`) / banner | Current binding rule / repo fact | Q |
|---|---|---|---|---|---|
| 1 | V3 floor | `max(5.0, REF − 0.1)` | `REF − 0.1` | REF audit top 4.43 / 3.85 | Q9 |
| 2 | V6 | `health != "ok"` | `health not in (None, "ok")` | — | Q20 |
| 3 | scales delivery | env var `XT_PBT_SCALES` | banner: config only, `XT_REWARD_SCALES` scrubbed | config only | Q5 |
| 4 | motor laws (final, ship rule 3) | 3 laws, veto under any | banner: `xterra2026` only for gates | same | Q10 |
| 5 | 40 ms latency (V5, J) | REF trained 40 ms | — | REF never did | Q8 |
| 6 | evaluator path | `XT_ULTIMATE_TEST=/sarang/<user>/xterra_ultimate_test` | banner: vendored evaluator | vendored `third_party/xterra_ultimate_test/` only | [MAP] |
| 7 | Terrain screen | `terrain_headless.py` | — | broad from S3 on | Q6 |
| 8 | env base | S6 env minus wide kernel, all frozen | — | S4V env, wide kernel trained, force ADR moving | Q3a, Q3b |
| 9 | `perturb` | "each group's multiplier" | iterates over `GROUPS`, writes all groups (missing = 1.0) | — | [SAME] as code |
| 10 | parent assignment | "never itself" | rank-1 replaced member → `continue` (skipped) | — | [SAME] as code |
| 11 | replace list | — | `dict.fromkeys` dedupe (a vetoed member is never added twice) | — | [SAME] as code |
| 12 | eval workers | 32 | — | ≤ ~10 in total | Q17 |
| 13 | eval next to training | forbidden on desktops | — | single PC overlaps | Q16 |
| 14 | reproduction | `replay.py` | banner: pipeline trains the stage itself | `run_pipeline.py run` must reproduce what ships | Q14 |
| 15 | groups | 4 groups, 35 terms | S4F: + `stand_hold` in G2, G5 turning | 37 terms | Q4 |
| 16 | cap source | `st["stages"]["S1"]["cap"]` | — | S4V cap 6.5 via `cap_from` (S1's is 4.19) | [MAP] |
| 17 | health rule | mean vs median | — | pipeline moved to median + degradation (29 Nov) | Q21 |
| 18 | exports | `--vx-max <cap>` | banner: no governor, wheel lock only | `export_flags` wheel lock on every export | [MAP] |
| 19 | hardware | 4 machines + sarang | — | user 1 Dec: single GPU | Q1 |
| 20 | dates | 30 Nov / 1 Dec 06:00 | — | stale | Q13 |
| 21 | speed probe cmds | 4.0 / 5.0 / cap | — | pipeline S4V uses 5.0-6.5 (reporting only) | [SAME] (reported only) |

---

## Appendix 5. How the facts were read (2026-12-01 ~15:20)

- Source plan and kit: `xterra_fine_tuning/docs/PBT_IMPLEMENTATION_PLAN.md`, `docs/pbt_kit/**` (byte-identical to
  `fine_tune/pbt_kit/**` here); S4F context: `fine_tune/PLAN.md`, `fine_tune/docs/FINE_TUNE_STAGE.md`,
  `fine_tune/s4f_port.patch`.
- Reward set: `logs/pipeline/S4V/selected/params/env.yaml` (`rewards:` block, 37 terms).
- REF numbers: `logs/pipeline/S4V/gates/3000/{gate.json,audit/audit.json,speedprobe.json}`, `logs/pipeline/state.json`
  (`stages.S4V.winner`, `cap`), `logs/pipeline/S4V/stage_env.json`, `logs/pipeline/S{4T,4V}/carried_ranges.json`.
- Throughput: `Iteration time` lines of `logs/pipeline/S4{,T,V}/train.log` (medians 2.13 / 2.12 / 2.22 s).
- Eval timing: file times in `logs/pipeline/S4V/gates/3000/`.
- Code: `train/run_pipeline.py` (`LEGACY_ENV`, `hard_failure`, `stage_env`, `train_cmd`, `run_dirs`, `terrain`,
  `screen_tool`, `summarize_terrain`, `export_flags`, `export`, `slope_gate`, `ww_count`, `gate`, `ANCHOR_LINE`),
  `e2e_env_cfg.py` (`e2e_env_cfg`, S4 ADR branches), `config/dhav1w/__init__.py`, `rl_cfg.py:89`,
  `anchored_ppo.py:79`, `rl/runner.py:156,305`, `scripts/deploy_audit.py` (rules, scenarios, flags),
  `scripts/export_deploy.py:140`, `train/eval/{gate_report,terrain_broad,speed_probe,ww_probe}.py`,
  `scripts/mjlab/train.py` (log layout).
- Running services: `systemctl --user list-units 'xt-*'` → `xt-final` active (CPU), GPU idle.
