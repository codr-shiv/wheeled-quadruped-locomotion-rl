# PBT reward-group search on 4 machines: implementation plan (branch `fine_tuning` @ `9357cca`)

> **SUPERSEDED in part (2026-12-01, branch `fine_tuning` brought to the `scratch_run` curriculum).** Kept for the
> design ideas only. Where this file disagrees with the following, the following wins:
> - **Motor law:** official XTerra leg curve with **flipped braking** (`xterra2026`) in training AND every evaluation;
>   never the DC law (`dc` / `auto`) or `xterra2026_dcbrake` for gates. Wheels: DC law (14 N·m, 45 rad/s).
> - **No governor** in any export (`--slowdown` is forbidden). The only output modification is the zero-command
>   wheel lock (`export.wheel_lock` in `configs/pipeline.yaml`).
> - **Task / start point:** the E2E stages (`xTerra-Mjlab-Velocity-Dhav1w-E2E-*`), warm-started from a checkpoint the
>   pipeline produced (`logs/pipeline/<stage>/selected/`), with curriculum carry. Never `Deploy-Ride` or B 500.
> - **Paths:** the vendored evaluator `third_party/xterra_ultimate_test/` and `train/eval/`; never
>   `~/xterra_ultimate_test` or `~/interiit/xterra_ultimate_test`.
> - **Reward scales:** from `configs/pipeline.yaml` (`fine_tune.scales`), applied at the end of `e2e_env_cfg()`;
>   never an environment variable (`XT_REWARD_SCALES` is scrubbed by the pipeline).
> - **Reproducible:** screens via `train/branches/launch_screen.py`; the chosen scales go into the config and the
>   pipeline trains the fine-tune stage itself. Top-speed veto = REF - 0.1 (no 5.0 floor).
> - **Compute:** <= ~10 CPU sim workers, <= 2 GPU trainings. **Std < 0.3** convergence stays the LAST training step.
> - Current procedure: `docs/handover/e2e_live/FINE_TUNE_STAGE.md`.


Written 2026-11-29 21:00 IST. Self-contained: an agent with no other context can implement and run this from this file
plus the repository. Every path, flag, number and code fact was read from `fine_tuning` @ `9357cca` unless marked
**[estimate]** or **[assumption: verify]**. The decision logic (Part G.4) was executed and unit-tested before this
file was written. Everything else is a specification.

> **Nothing here may be launched without the user's explicit go** (standing rule: discuss before training, start only
> when the user says so). **Nothing here may touch the running pipeline** on the `team8914` machine (Part A.4).

---

## Contents

- **Part A** Context for an agent arriving cold
- **Part B** Every design decision, with its reason
- **Part C** The mechanism: how one PBT round works, end to end
- **Part D** The checks and metrics at each genetic step (exact formulas)
- **Part E** Projections: compute, time, rounds, what can be detected
- **Part F** The four machines: roles, allocation, setup commands
- **Part G** Implementation specification (files, code, config, protocol, state)
- **Part H** Testing: unit tests, smoke, dry run
- **Part I** Operating it: start, watch, failures, stop
- **Part J** Final decision, submission, reproducibility
- **Part K** Risks and the questions that need the user
- **Appendix 1** The 35 reward terms and their groups
- **Appendix 2** Timeline with dates and cut-offs
- **Appendix 3** Pre-launch checklist

---

## Part A. Context for an agent arriving cold

### A.1 The task

- **What:** train one blind RL policy for xTerra's DHAV-Hy wheeled-legged quadruped (Inter-IIT Tech Meet 15.0).
  - 50 Hz control; 360 inputs (6 frames × 60, joint states + IMU); 16 outputs (12 leg position targets + 4 wheel
    velocity targets).
- **Scoring:** 25 % hidden simulation evaluation, 60 % real 100 m dash, 5 % novelty talk, 10 % technical report.
- **Deadline:** the repository is due 2026-12-03. The team freezes it on the **evening of 2026-12-01**.
- **Hard rule (`xTerra Endterm Submission Guidelines.pdf`, §4):** "Teams must not omit files needed to reproduce
  final.pt or commit a final.pt checkpoint that the repository cannot reproduce."
  - So every shipped policy must come from a chain the repository reproduces.
- **Fall rule:** a policy-caused fall on hardware means no re-run (70° pitch or roll ends the run).

### A.2 Repository and branches

- Repo: `git@github.com:team-8914/xterra_high_speed_challenge.git` (private).
- **`fine_tuning` = `9357cca` "ready for fine tuning"** (2026-11-29 16:30). It holds the end-to-end (E2E) pipeline:
  - `train/run_pipeline.py` (orchestrator), `configs/pipeline.yaml` (every setting);
  - `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` (tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0…S6`);
  - `train/eval/` (gate tools), `docs/TRAINING_PLAN.md`, `docs/handover/E2E_PIPELINE_HANDOVER.md`,
    `docs/FINE_TUNING_PLAN.md` (an explanation of the pipeline, untracked on the user's laptop).
- Other branches (`constrained_test`, `cg_implementation`, …) are **older lineages. Do not plan from them.**

### A.3 The pipeline that is running now

- **Where:** the `team8914` machine (RTX 4090), repo `/home/team8914/interiit/xterra_high_speed_challenge`, systemd user
  service `xt-e2e`.
- **What it does:** one run from iteration 0, then warm-started stages:

| Stage | What it adds |
|---|---|
| S0 | from scratch: stand and roll up to the 3.44 m/s wheel limit (**done 16:03**, selected `model_6000`, 53/288 falls) |
| S1 | speed: forward cap 3.44 → 5.5 m/s; the −250 fall penalty starts (**running since 16:23**) |
| S2 | 10 kg corner payload; KL anchor β 0.1 |
| S3 | ADR over PD gains, effort, motor noise, mass, damping, wheel friction, sensor noise |
| S4 | forces anywhere (one disturbance per 4–8 s), ADR |
| S5 | total latency 20 → 40 ms (sensor + leg and wheel actuators), ADR |
| S6 | optional speed polish (cap 5.75 / 6.0) |
| `final` | fresh seeds 300–495 vs `baselines/best_s2`, export to the root `final.pt` |

- **Fixed throughout:** one reward set (best_s2's 34 terms + the fall penalty from S1), the official XTerra leg curve
  with **flipped braking**, no IMU governor, 4096 envs, seed 42.
- **Expected:** `final.pt` lands **Mon 30 Nov between ~04:00 and ~13:30 [estimate]**; S5's selected checkpoint about 4 h
  before that (Part E.3).

### A.4 What this plan adds, and what it must not touch

- **Adds:** a **population-based training (PBT)** search over **reward-group multipliers**, run on 4 other machines,
  starting from the pipeline's **S5 selected checkpoint**. Its best member competes with the pipeline's `final` pick
  on fresh seeds. It ships only if it is clearly better (Part J).
- **Must not touch:**
  - the `team8914` working tree, its service `xt-e2e`, its `configs/pipeline.yaml` or any file it imports. The
    orchestrator launches a new `train.py` at every stage, so a file changed there would silently enter S2–S6. All
    PBT code lives on a **new branch `pbt`** cut from `9357cca`, and is **never pulled into the `team8914` checkout
    before the pipeline's `final` has run**;
  - `~/interiit/xterra_ultimate_test` on any machine (the organisers' repo, read-only);
  - the robot model (URDF/MJCF), PD gains, policy I/O (360/16), stance or posture.

### A.5 Standing rules (from the user)

| Rule | Detail |
|---|---|
| Ask before launching | discuss before training; launch only on the user's go |
| Commits | commit and push only when the user asks |
| Training jobs | never stop someone else's job (GPU or HPC); queue behind it |
| Simulation load | ≤ ~14 simulation workers on a desktop (50 once froze a PC). On the HPC, use SLURM allocations |
| Training runs alone on a desktop | no evaluation batches next to training on the same desktop (it doubled s/it once) |
| Reporting | report faithfully and lead with regressions; use they/them for the user |

---

## Part B. Every design decision, with its reason

| # | Decision | Reason |
|---|---|---|
| B1 | **Start every member from the pipeline's S5 selected checkpoint** (`logs/pipeline/S5/selected/model_<N>.pt` on `team8914`) | (1) The guidelines need a reproducible start; S5 is produced by the pipeline. (2) S5 is the first checkpoint that has seen everything (speed, payload, DR, forces, latency); anything earlier would still need S2–S5 afterwards. (3) Remaining S1–S5 on these machines takes 13.5–26k iterations × 6.5–9.8 s ≈ 1–3 days per member: impossible before the freeze (Part E) |
| B2 | **The PBT task = the pipeline's S6 environment without the S6 additions:** everything S5 reached frozen, cap = S1's frozen cap, no wide-x kernel, plus group multipliers (`xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT`) | It reuses the S6 builder, which already freezes every ADR range and latency from `S5/carried_ranges.json`. Only the reward changes, so only the reward is being tested. The S6 cap step stays the pipeline's own experiment, so the two do not confound each other |
| B3 | **What is searched:** 4 multipliers a₁…a₄ for G1 body, G2 posture, G3 gait/obstacles, G4 effort (Appendix 1). Tracking is the anchor (×1); the 7 constraint terms incl. `fall_penalty` are fixed | PPO normalises advantages, so only ratios to tracking matter. Constraints protect what the audit checks; the fall penalty is a user decision (−250). This is the user's group idea |
| B4 | **Population P = 5 if sarang can host 2 members at no loss, else 4.** Initial vectors: m0 control {} · m1 G1 ×2 · m2 G2 ×0.5 · m3 G3 ×2 · m4 G4 ×0.5 (P = 4 drops m2) | One candidate per group (the user's "4 group candidates") plus a control. The control separates "more training" from "different reward". G2 is dropped first at P = 4 because it has the least evidence. Directions follow the evidence: run B (body-rate pricing cut trips 52 → 19 %); G3 aims at low-speed obstacle trips; run C (more effort penalty hurt) → G4 down; trip recovery needs leg freedom → G2 down |
| B5 | **Synchronous rounds of exactly 501 iterations per member** (`--max_iterations 501` → `model_500.pt`) | Fair comparisons need equal training per round on every machine. 500 is the shortest length at which earlier fine-tunes showed their effect (flat from ~300, best at 500). The orchestrator's own logic confirms the last checkpoint is `max_iterations − 1` |
| B6 | **Every round is a warm start with `XT_CARRY_CURRICULUM=1`** from the parent's `model_500.pt` (not `--resume`) | The same mechanism as every pipeline stage transition, already exercised 6 times. It carries the curriculum, ADR state and terrain levels; it avoids `--resume`'s off-by-one and run-directory rules across machines; numbering restarts at 0 so every round ends in `model_500.pt`. Cost: the Adam moments reset every round (tens of iterations to rebuild), the same as at stage boundaries |
| B7 | **KL anchor β = 0.1 to S5 selected, fixed for all members and all rounds** (`XT_ANCHOR_BETA`, `XT_ANCHOR_CKPT`) | Members may change behaviour where the reward pays, but cannot drift cumulatively from the tested S5 policy. The anchor stopped the checkpoint lottery in the earlier lineage (s1_v5a: falls 16 → 11/288). The reference never chains to the parent, so 8 rounds cannot add up to a large drift |
| B8 | **All evaluation runs on one host: sarang (SLURM CPU jobs on cn01), never on the desktops** | Numbers are comparable only if made on the same software stack and CPU. The desktops have 12–24 GB RAM and must keep "training runs alone". cn01 has ~86 free CPUs and 93 GB free |
| B9 | **Evaluation per member per round:** export, audit (`xterra2026`, workers 1), speed probe, Terrain.py 48 seeds × 3 schedules (144 runs, seeds 500–547), Terrain.py at 40 ms actuator latency 24 seeds × 3 (72 runs) | The same tools and law as the pipeline's gates, with more seeds for less noise. **Seeds 500–547 are new:** the pipeline uses 200–295 (screen and selection) and 300–495 (its final). The audit runs with one worker because its scene file is shared (a race documented in the handover). The latency check exists because S5 trained 40 ms |
| B10 | **Fitness F = 2·z_falls + z_speed + 0.5·z_yaw**, each z in noise units relative to REF (S5 selected) on the same seeds (Part D.4) | Organisers: stability first, then speed, controllability counts. Noise units make the weights mean "how many standard errors". It is one scalar, so it is transitive and simple to log |
| B11 | **Vetoes V0–V6** (Part D.3): audit errors, audit self-contact or fall, lost critical audit checks or > 3 net, top speed below max(5.0, REF − 0.1), CoT > 1.05 × REF, 40 ms falls significantly worse, training-health failure | Each maps to a judging criterion or a flat-out fail (Review Meet). A vetoed member can never be a parent and is replaced first |
| B12 | **Exploit (truncation):** every vetoed member, plus the bottom-ranked member if F_top − F_bottom ≥ 2.0, copies a parent (top-ranked first, then second). **Explore:** the copy's multipliers ×0.8 or ×1.25 per group (p = 0.5), clipped to [0.25, 4], seeded RNG | The 2-unit margin stops noise-driven churn (Part E.4). Classic PBT perturbation factors. Top-down parents keep two lineages alive when two are replaced. Seeded so every decision is reproducible |
| B13 | **Up to 8 rounds (4,008 iterations);** stop early if the best F has not improved by ≥ 1.0 for 3 rounds (from round 4); **hard stop: no new round may start after Mon 30 Nov 23:00, and the last must end by Tue 1 Dec 06:00** | Diminishing returns after a few rounds with an anchor; the deadline needs the final decision (~2 h) and the human steps on 1 Dec |
| B14 | **Final decision on new fresh seeds 600–695 and 700–795** (576 runs per policy), comparing the PBT top 2 against the pipeline's `final` pick and REF, under 3 motor laws | Never judge on seeds a candidate was selected on. The pipeline's pick was chosen on 300–495, and PBT ranks on 500–547. The hidden evaluator's motor law is unknown, hence `xterra2026`, `xterra2026_dcbrake` and `auto` |
| B15 | **Hub = sarang:** storage plus coordinator on the sarang login node; desktop workers push and pull over SSH/rsync. Fallback transport: an orphan git branch `pbt-exchange` | Workers start every connection, so no inbound access to the lab machines is needed. sarang already runs the evaluation. Git works anywhere the repo does |
| B16 | **Reproducibility:** each segment is fully recorded (parent SHA-256, multipliers, seed, iterations, code commit). `train/pbt/replay.py` reproduces the winner's lineage on one GPU, starting from the tracked `logs/pipeline/S5/selected/model_<N>.pt` | The winner of PBT is one ancestry path: a piecewise-constant reward schedule of warm-started segments. Replaying that path alone reproduces it; the population is not needed. It is as deterministic as the pipeline itself (GPU nondeterminism applies to both) |
| B17 | **4096 envs on every machine, no exceptions;** a machine that cannot fit 4096 at 4096 drops out | The batch size changes PPO dynamics; carried per-env curriculum buffers and terrain levels are only restored at the same fleet size (`runner.py`) |
| B18 | **The ship rule** (Part J.3): PBT replaces the pipeline's pick only if falls are not significantly worse **and** fresh F is ≥ 2 units better **and** no veto under any law **and** the user's visual check is OK | A fall means no re-run. The pipeline's pick is the default; PBT has to earn the slot |

---

## Part C. The mechanism: how one PBT round works, end to end

### C.1 Vocabulary

| Term | Meaning |
|---|---|
| member *m* | one population slot (m0…m4), bound to one machine slot |
| round *r* | one synchronous step: every member trains 501 iterations, then everyone is evaluated, then the genetic step |
| segment | one member's training in one round: `train.py --warm_start <parent ckpt> --max_iterations 501` → `model_500.pt` |
| REF | the pipeline's S5 selected checkpoint; also the KL anchor reference |
| scales | the member's multipliers, e.g. `{"G1": 2.0, "G2": 1.0, "G3": 1.0, "G4": 1.0}` |
| parent | the checkpoint a segment warm-starts from: REF in round 1; afterwards the member's own previous `model_500.pt`, or the copied member's after an exploit |

### C.2 Round r, step by step

```
                           ┌─────────────── hub (sarang login node) ───────────────┐
 round r instructions ───► │ rounds/rRR/mM/instruction.json (parent, scales, seed) │
                           └───────────────────────────────────────────────────────┘
        │ workers pull                                             ▲ workers push
        ▼                                                          │
 desktop / sarang GPU slot:  verify parent SHA → train segment (501 it) → health check → push model_500.pt + logs
        │                                                          │
        ▼                                                          │
 hub: on each arrival → SLURM CPU job eval_member (export, audit, probe, Terrain 144 + latency 72) → metrics.json
        │
        ▼ when all P metrics exist
 hub: pbt_core.decide(): vetoes → fitness → rank → exploit / explore → decision.json → round r+1 instructions
```

1. **Instructions.** The coordinator writes `rounds/rRR/mM/instruction.json` for every member (schema in G.6).
2. **Pull.** Each worker sees its instruction, pulls the parent checkpoint, its `params/` and (once) the REF bundle,
   and verifies every SHA-256. A mismatch stops the worker, which reports `bad_parent`.
3. **Train.** `segment.sh` launches `scripts/mjlab/train.py` with the PBT task and environment (G.3). The trainer:
   - loads the parent's actor + critic, its curriculum, ADR state and terrain levels;
   - builds PPO as `AnchoredPPO` with the REF actor as the frozen reference;
   - trains 501 iterations with the member's reward weights;
   - saves `model_0, 100, …, 500.pt`.
4. **Health.** The worker reads its own tfevents (`Loss/value`, `Policy/mean_std`, `Train/mean_reward`) and applies
   `segment_health()` (D.2).
5. **Push.** `model_500.pt` (+ SHA), `params/`, the tfevents file, the gzipped console log and `done.json` (timings,
   s/it, health, the `[XT_PBT_SCALES]` line seen in the log).
6. **Evaluate.** On every `done.json`, the coordinator submits one SLURM CPU job `eval_member` for that member
   (G.5), which writes `metrics.json`. Evaluating as members arrive means only the slowest member's evaluation is on
   the critical path.
7. **Decide.** When all P `metrics.json` exist, the coordinator calls `pbt_core.decide(metrics, ref_metrics,
   scales, r)`. It writes `decision.json` and a human summary to `PBT_LOG.md`, updates `state.json` and the lineage,
   then writes round r+1's instructions:
   - "continue" → parent = the member's own `model_500.pt`, same scales;
   - "exploit" → parent = the copied member's `model_500.pt`, the perturbed scales;
   - "restart_from_ref" → parent = REF, same scales (only if no member is eligible).
8. **Stop check** (B13): early stop, round limit, deadline.

### C.3 What changes and what is kept when a member is exploited

| Copied from the parent | Not copied |
|---|---|
| actor and critic weights (warm start), the curriculum, ADR state and terrain levels (`XT_CARRY_CURRICULUM=1`) | Adam moments and the iteration counter (fresh each round, as at every stage transition), the member's machine and seed |
| the parent's scales, then perturbed | — |

---

## Part D. The checks and metrics at each genetic step (exact formulas)

### D.1 Checks before training (worker, every segment)

| Check | Rule | On failure |
|---|---|---|
| instruction valid | JSON has `round, member, parent.path, parent.sha256, scales (4 groups, each in [0.25, 4]), seed, iters_arg = 501` | report `bad_instruction`, do not train |
| parent integrity | `sha256(parent file) == parent.sha256`; `params/deploy.yaml` present | re-pull once, then `bad_parent` |
| REF bundle | `ref/model_S5.pt` SHA matches `ref/ref_meta.json`; `ref/carried_ranges.json` present | stop worker |
| GPU free | `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is empty (desktops) | wait and re-check every 5 min (never stop someone else's job) |
| code version | `git rev-parse HEAD` equals `state.json["code_commit"]` | stop worker (all members must run the same code) |

### D.2 Checks after training (worker → `done.json`)

| Check | Rule | Result |
|---|---|---|
| hook active | console log contains `[XT_PBT_SCALES]` and the printed scales equal the instruction's | else `health = "hook_missing"` (veto V6) |
| warm start | log contains `warm start: actor + critic transferred` and `terrain levels restored` | else `health = "warm_start_failed"` |
| anchor | log contains `AnchoredPPO: beta=0.1 reference=<ref path>` | else `health = "anchor_missing"` |
| completed | `model_500.pt` exists | else retry the segment once, then `health = "crashed"` |
| `segment_health()` | over the segment's TensorBoard series: any non-finite `Loss/value` or `Train/mean_reward` → `"nan"`; mean of the last 50 `Loss/value` > 5 × the segment median **and** mean of the last 50 `Policy/mean_std` > 1.25 × the first 50 → `"value_blowup"`; mean of the last 50 `Train/mean_reward` < 0.5 × the mean of iterations 50–100 → `"reward_collapse"`; else `"ok"` | written to `done.json` |

These thresholds are the pipeline's `hard_failure` signature (`run_pipeline.py`), adapted to a 501-iteration window.
The pipeline's reward-drop check needs ≥ 1,000 iterations, so the reference window is iterations 50–100 here.

### D.3 Evaluation and vetoes (hub)

`eval_member.py` produces, for a checkpoint, `metrics.json` with:

| Field | Source (exact) |
|---|---|
| `falls`, `runs` | `terrain_headless.py` on 3 schedules × 48 seeds from 500 with `XT_ACT_LAW=xterra2026`; summarised by `train/eval/gate_report.py::terrain_stats` (a fall = `fell is not None`) |
| `v_cruise55`, `v_steer4`, `v_stopgo` | `terrain_stats(...)[scen]["v_mean"]` (mean forward speed after the first second, averaged over runs) |
| `trips_per_min`, `rec_med` per schedule | `terrain_stats` (reported, not used in F) |
| `lat40_falls`, `lat40_runs` | `terrain_headless_sweep.py` with `XT_ACT_DELAY_MS=40`, 24 seeds from 500, 3 schedules |
| `audit_pass`, `audit_total`, `checks` | `scripts/deploy_audit.py --workers 1 --actuator-model xterra2026`; `checks` = {`"<scenario>\|<rule>"`: pass} |
| `audit_self_contact`, `audit_falls` | scenarios with `self_contact_ticks > 0` / `fell` true (same as `run_pipeline.gate()`) |
| `turn_yaw_err` | the value of the check `tracks wz` in the scenario starting `turn` (same as the pipeline's gate) |
| `yaw_stand` | `tracks wz` values in `yaw_+1_mu0.4`, `yaw_+1_mu1`, `yaw_+1_mu1.6`, `yaw_-1_mu1.6` (reported) |
| `top0`, `top10` | `results["top_speed_0kg"]["top_speed_mps"]`, `results["top_speed_10kg"]["top_speed_mps"]` |
| `cot` | mean of `results[s]["cot_mech"]` for `fwd_4mps`, `fwd_5mps`, `top_speed_0kg` (non-null) |
| `audit_errors` | `audit.json["errors"]` keys |
| `health` | copied from `done.json` |

**Vetoes** (any one → the member is vetoed this round, cannot be a parent, and is replaced). All comparisons are against REF's own `metrics.json` on the same seeds:

| | Rule | Why |
|---|---|---|
| V0 | any audit scenario errored | an incomplete audit cannot clear a member |
| V1 | `audit_self_contact > 0` or `audit_falls > 0` | organisers' gate: no self-collision, no fall (the pipeline's selection excludes these too) |
| V2 | a check that passes for REF fails for the member and its rule is one of: `no self-contact`, `self-clearance gap`, `no knee/base ground touch`, `no fall (70 deg tilt)`, `recovers from 250 N push`, `hips near 0`, `front wheels ahead of COM`, `front wheels not behind hips`, `stance matches default_joint_pos`; **or** `audit_pass < REF − 3` | Review Meet "flat-out fails" and deployability items are strict. Marginal tracking or smoothness losses are allowed one by one (the audit is deterministic but many checks sit near thresholds) and limited in total by the net-3 rule |
| V3 | `min(top0, top10) < max(5.0, min(REF top0, REF top10) − 0.1)` | top speed is the main criterion; 5.0 m/s is the team's floor |
| V4 | `cot > 1.05 × REF cot` | CoT is the second criterion; "cut unnecessary power use" |
| V5 | Wilson lower bound of the member's 40 ms falls > Wilson upper bound of REF's | S5 trained latency; no member may lose it |
| V6 | `health != "ok"` | a broken segment is not a candidate |

### D.4 Fitness (ranking among non-vetoed members)

Noise units for N Terrain runs (N = 144 per round):
- **falls unit** u_f = 3 · √(N/144) = 3 falls. That is ≈ 1 SD of the difference between two members on the same 144
  courses at a ~5 % fall rate.
- **speed unit** u_s = 2 % / √(N/144) of REF's speed index.
- **yaw unit** u_t = 0.03 (the pipeline's S4-guard tolerance).

```
speed_index(m) = (v_cruise55 + v_steer4 + v_stopgo) / 3
z_f = (REF.falls · m.runs/REF.runs − m.falls) / u_f        positive = fewer falls than REF
z_s = (speed_index(m) − speed_index(REF)) / (u_s · speed_index(REF))
z_t = (REF.turn_yaw_err − m.turn_yaw_err) / u_t
F   = 2·z_f + z_s + 0.5·z_t
```

- Ranking: by F, descending. Ties are broken by fewer falls, then lower CoT, then member id.
- **Worked example:** 3 fewer falls than REF → z_f = 1 → F = +2. +2 % speed → z_s = 1 → F = +1. A member with
  2 more falls but 4 % more speed: F = 2·(−0.67) + 2 = +0.67, a small net gain, below the exploit margin.

### D.5 The genetic step (exploit / explore)

1. Replace set = all vetoed members.
2. If at least 2 members are eligible and F(rank 1) − F(last rank) ≥ **2.0**, add the last-ranked member.
3. If no member is eligible: every member restarts from REF with its own scales (`restart_from_ref`), logged loudly.
4. Parents are assigned top-down: the first replaced member copies rank 1, the second copies rank 2, and so on (never
   itself).
5. Explore: each group's multiplier of the copied vector × 0.8 or × 1.25 (p = 0.5 each), clipped to [0.25, 4],
   rounded to 3 decimals.
6. RNG = `random.Random(42 * 100003 + r)`, so the same inputs always give the same decision (unit-tested).
7. Survivors keep their scales unchanged ("continue").
8. **Recorded per round:** rows (F, z_f, z_s, z_t, vetoes, falls, CoT), the ranking and the actions, in
   `logs/pbt/rounds/rRR/decision.json`, plus a line block in `logs/pbt/PBT_LOG.md`.

### D.6 Stop rules (coordinator, after each decision)

- `r == rounds_max` (8) → stop.
- `r ≥ 4` and the best F has not improved by ≥ 1.0 over the best F of 3 rounds earlier → stop (stalled).
- The projected end of round r+1 (start + measured round time) is after **Tue 1 Dec 06:00**, or now is after
  **Mon 30 Nov 23:00** → stop.
- On stop, the coordinator writes `logs/pbt/STOPPED` with the reason and moves to the final decision (Part J).

---

## Part E. Projections: compute, time, rounds, what can be detected

### E.1 Throughput per machine (4096 envs)

| Machine | GPU | s/iteration | Source | Iterations / hour |
|---|---|---|---|---|
| `team8914` (pipeline, not in PBT) | RTX 4090 | 2.0 (S0), 2.25 (S5) | measured (handover) | 1,600–1,800 |
| Dell Precision 3660 #1 / #2 | RTX A4000 16 GB, i7-12700 | 4.8–7.0 on run B's env; **~6.5 [estimate]** for the S5-frozen env | measured on an A4000 PC (constrained_test handover; throttles at 93 °C) | ~550 |
| sarang cn01 | RTX A6000 48 GB, EPYC | **7–8 [estimate]**, probably CPU-bound | user's table | ~480 |
| eagle | TITAN RTX 24 GB, i7-14700K | **9.77** at thread cap 1 (OMP 1); re-measure at `OMP_NUM_THREADS=8` | measured | ~370 |

**Relative compute power** (Dell : sarang : eagle) ≈ **1.5 : 1.3 : 1**. Only sarang has spare GPU capacity (48 GB,
CPU-bound), so it is the only machine that can take a second member without slowing the first. That is how the runs
are divided by compute power (B4, F.2).

### E.2 Round time

```
T_round ≈ 501 × max(s/it over all slots) + 240 s (startup, env build, warm start) + T_eval(last member) + 300 s (decide, transfer)
```

With the estimates: 501 × 9.77 s = 81.6 min, + 4 + ~12 (the slowest member's evaluation on sarang) + 5 ≈ **103 min
≈ 1.75 h**. If eagle runs faster at OMP 8 (≈ 8 s/it), ≈ 1.45 h. The faster slots idle 25–30 min per round while
eagle finishes; their own evaluations happen in that time.

Evaluation per member [estimate]:
- audit ~2–4 min serial;
- speed probe ~2 min;
- 216 Terrain runs × ~30 s each at 2× real time on EPYC ÷ 32 workers ≈ 4 min;
- export ~1 min.

That is ≈ 10–12 min. Five members evaluated as they arrive put only the slowest one on the critical path.

### E.3 When things happen (from now, Sun 29 Nov 21:00)

| Event | Estimate |
|---|---|
| PBT code implemented and tested on branch `pbt` | Sun 29 Nov ~21:00 → Mon 30 Nov ~03:00 (one agent) |
| 4 machines set up (env, repo, benchmarks); sarang also the Terrain repo | in parallel, Sun night |
| dry run (2 tiny rounds from S0 selected) passes | Mon 30 Nov ~04:00 |
| **S5 selected available on `team8914`** | Mon 30 Nov **~00:00–09:30** (pipeline estimate: `final` at 04:00–13:30, minus S6 and `final` ≈ 4 h) |
| REF bundle on the hub + REF evaluated on seeds 500–547 | S5 + ~45 min |
| round 1 starts | Mon 30 Nov ~04:45–10:15 |
| 8 rounds at ~1.75 h | end Mon 30 Nov ~18:45 – Tue 1 Dec ~00:15; the hard stop (B13) caps it |
| final decision (Part J), ~2 h on sarang | Tue 1 Dec morning, done by ~10:00 |
| user's visual check, export, commit, push, freeze | Tue 1 Dec by the evening |

### E.4 What can be detected (why the margins are what they are)

| Quantity | At a 5 % fall rate | Consequence |
|---|---|---|
| falls in 144 runs | mean 7.2, SD 2.6 | a 3-fall difference ≈ 1 SD of a paired difference → u_f = 3 |
| exploit margin 2.0 F | e.g. 3 fewer falls (F +2), or 4 % more speed | below that, swaps are mostly noise |
| falls in 576 runs (final) | mean 28.8, SD 5.2; Wilson half-width ≈ 1.8 percentage points | a ~3-point difference in fall rate is detectable at the end; smaller is not |
| 40 ms falls in 72 runs | at 7 %: 5 ± 2.2 | the V5 Wilson test only fires on clear regressions |

**What gain to expect, honestly:**
- Nobody can promise one. The earlier lineage shows a single well-chosen reward change can move trips a lot (run B:
  52 → 19 %), and a badly chosen one can hurt a lot (run C: falls 2/32 → 15/32).
- With 5 members, ~8 rounds and an anchor, the realistic outcome ranges from "no member beats REF beyond noise"
  (then the pipeline's pick ships, and PBT is a documented experiment for the report) to "one direction gives a
  clear, detectable fall reduction".
- The control member (m0) shows how much of any gain is just extra training.

### E.5 Why not other set-ups (the projections that rule them out)

| Alternative | Projection | Verdict |
|---|---|---|
| PBT over the whole pipeline (S0→S5) on these machines | 19.5–35k iterations × 6.5–9.8 s ≈ 35–95 h per member | impossible before the freeze |
| PBT from S1/S2 and let members do S2–S5 | ≥ 10k iterations each ≈ 18–27 h, then still one more selection | finishes after the freeze, no rounds left |
| equal wall-clock rounds (more iterations on faster machines) | members would differ in training amount | unfair comparisons, rejected |
| fewer envs on slower machines | changes PPO batch size, breaks curriculum and terrain carry | rejected (B17) |
| 2 members per A4000 | 16 GB VRAM, GPU-bound → each slows ~2× | rejected |

---

## Part F. The four machines: roles, allocation, setup commands

### F.1 Roles

| Machine | OS | Role | Slots |
|---|---|---|---|
| **sarang** (HPC) | Rocky 8.6, SLURM, no time limit, `/sarang` 31 TB free | **hub**: coordinator (login node), storage, every evaluation (CPU jobs on cn01), training slots on cn01's A6000 | 2 (or 1, by the F.4 benchmark) |
| **Dell-24** (Precision 3660, 24 GB RAM) | Ubuntu 22.04 | worker | 1 |
| **Dell-16** (Precision 3660, 16 GB RAM) | Ubuntu 22.04 | worker | 1 |
| **eagle** (i7-14700K, 15 GB RAM, 12 GB free) | Rocky 9.7 | worker | 1 (drops out if 4096 envs do not fit in RAM) |

### F.2 Member-to-slot assignment

| P | sarang slot 1 | sarang slot 2 | Dell-24 | Dell-16 | eagle |
|---|---|---|---|---|---|
| 5 | m0 control `{}` | m3 `{"G3": 2.0}` | m1 `{"G1": 2.0}` | m2 `{"G2": 0.5}` | m4 `{"G4": 0.5}` |
| 4 (sarang 1 slot) | m0 control | — | m1 G1 ×2 | m3 G3 ×2 | m4 G4 ×0.5 |
| 4 (eagle out) | m0 control | m3 G3 ×2 | m1 G1 ×2 | m4 G4 ×0.5 | — |

Missing groups are written as 1.0. The assignment does not affect fairness: every member trains the same 501
iterations with 4096 envs. The machine only sets how long the round takes.

### F.3 Setup, identical on every machine (≈ 1 h each, in parallel)

```bash
# 1. Conda (skip if present). On sarang: `module load conda/2024` instead, and put envs under /sarang/<user>/envs.
# 2. The environment, exactly as the repo README (Python 3.12) with requirements.txt's pins:
conda create -n dhav -c conda-forge python=3.12 -y && conda activate dhav
# torch 2.13.0 from the PyTorch index matching the driver. Check the driver first: nvidia-smi
#   driver >= 570: the CUDA 12.8 build (the team's own);  driver 560 (sarang): see F.5
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu128
git clone git@github.com:team-8914/xterra_high_speed_challenge.git ~/xt && cd ~/xt
git checkout pbt                       # the branch with this plan's code (Part G), cut from 9357cca
pip install -e . && pip install -r requirements.txt
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok', torch.cuda.is_available())"
python -m pytest -q tests/             # all must pass, including tests/test_pbt_core.py and tests/test_pbt_env.py
```

**Desktops only:**

```bash
loginctl enable-linger "$USER"         # worker units survive logout (may need the user's approval)
ssh <sarang-login> true && rsync -n <sarang-login>:/sarang/<user>/xt_pbt/ /tmp/   # transport test (F.6)
```

**sarang only:**
- the organisers' repo at `/sarang/<user>/xterra_ultimate_test` (a read-only copy of the same repo the team uses),
  and `export XT_ULTIMATE_TEST=/sarang/<user>/xterra_ultimate_test` in the job scripts (`train/eval/terrain_headless.py`
  reads it);
- the hub directory: `mkdir -p /sarang/<user>/xt_pbt/{ref,rounds,final,locks}`.

### F.4 Benchmarks (decide P and confirm the projections; ≈ 15 min per machine)

On each machine, from REF. Before S5 exists, use `logs/pipeline/S0/selected/model_6000.pt`, which is in the commit.
The numbers change little between stages (handover: 2.0 → 2.25 s/it from S0 to S5 on the 4090).

```bash
python train/pbt/bench.py --ckpt <ref.pt> --iters 30 --num_envs 4096     # prints median s/it over iterations 10-30,
                                                                         # peak host RSS, peak GPU memory
```

`bench.py` runs `segment.sh` with `--max_iterations 31` into a throwaway run name, then parses `Iteration time:`
lines, `/proc/<pid>/status VmHWM` and `nvidia-smi --query-gpu=memory.used`.

**Decision rules:**

| Measurement | Rule |
|---|---|
| any machine: CUDA OOM or host RAM peak > 85 % of total | that machine drops out (B17) |
| eagle at `OMP_NUM_THREADS=8` vs 1 | use whichever is faster (write it into `configs/pbt.yaml` → `machines.eagle.omp`) |
| sarang, two benchmarks at once in one SLURM job | **2 slots** if each run's s/it ≤ 1.05 × the slowest other machine's s/it, else 1 slot |
| P | number of slots (4 or 5) |

### F.5 sarang specifics [assumption: verify]

- **Driver 560.35.03 = CUDA 12.6.**
  - CUDA 12.x minor-version compatibility normally lets a CUDA 12.8 torch build run on a 12.x driver for prebuilt
    sm_86 kernels.
  - `warp-lang` compiles kernels at run time and may need a newer driver.
  - **The benchmark decides:** if torch or warp fail, (1) try the torch `cu126` build; (2) ask the admins for a ≥ 570
    driver; (3) else sarang trains nothing and stays hub + evaluator, and P = 3–4 from the desktops.
- **Two members in one job:** a GPU request `--gres=gpu:1` is exclusive, so both slots run inside **one** job
  (`train/pbt/sarang_round.sbatch`, G.3).
- **The login node** runs only the light coordinator (polling, rsync, `sbatch`). Every computation runs in jobs.
  If the site forbids long-lived processes on login nodes, run the coordinator as a 1-CPU job on partition `all`.
- **Evaluation jobs:** partition `all`, `-c 32 --mem=40G`. cn02–cn04 were full on Nov 29, so they will land on cn01
  next to the training job; SLURM's cgroups keep their cores apart.

### F.6 Transport

- **Primary (rsync over SSH):** every desktop must reach `<sarang-login>` with key-based SSH. Workers run only
  `rsync`/`ssh` towards the hub; the hub never connects to the desktops.
- **Fallback (git):** a branch `pbt-exchange` in the team repo, created with `git checkout --orphan pbt-exchange`,
  holding the same `rounds/…` tree. Both sides `git pull --rebase` → write → `git commit` → `git push` (retry 5×
  on conflict). Checkpoints are ~16 MB (below GitHub's 100 MB limit); ~5 × 8 × 16 MB ≈ 650 MB over the whole
  search. Use it only if the F.3 transport test fails.

---

## Part G. Implementation specification

All new code goes on branch **`pbt`** (`git checkout -b pbt 9357cca`). Nothing on `fine_tuning` changes until after
the pipeline's `final` (A.4).

### G.1 Files

| Path | New / changed | Content |
|---|---|---|
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` | changed (additive) | `REWARD_GROUPS`, `REWARD_ANCHOR`, `REWARD_FIXED`, `apply_reward_scales()`, `pbt_env_cfg()` (G.2) |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` | changed (additive) | register `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT` (G.2) |
| `configs/pbt.yaml` | new | every PBT setting (G.7) |
| `train/pbt/pbt_core.py` | new | pure decision logic (G.4; already written and tested; copy from `docs/pbt_kit/`) |
| `train/pbt/segment.sh` | new | trains one segment (G.3) |
| `train/pbt/sarang_round.sbatch` | new | runs sarang's 1–2 segments of a round in one GPU job (G.3) |
| `train/pbt/worker.py` | new | desktop worker loop (G.6) |
| `train/pbt/eval_member.py` + `train/pbt/eval.sbatch` | new | one member's evaluation → `metrics.json` (G.5) |
| `train/pbt/coordinator.py` | new | hub state machine: `init`, `ref`, `run`, `status`, `final`, `lineage` (G.6) |
| `train/pbt/transport.py` | new | `Rsync` and `GitBranch` back-ends with `get / put / exists / ls` (F.6) |
| `train/pbt/bench.py` | new | F.4 |
| `train/pbt/replay.py` | new | J.4 |
| `tests/test_pbt_core.py`, `tests/test_pbt_env.py` | new | H.1 |
| `logs/pbt/` | new, tracked | `state.json`, `PBT_LOG.md`, `rounds/rRR/{decision.json, mM/{instruction,done,metrics}.json}`, `lineage_<member>.json`, `final/` |
| `README.md`, `train/README.md` | changed | a "PBT reward-group search" section with the replay command |

### G.2 The environment hook (code)

Append to `e2e_env_cfg.py`. Every name below exists in the S5/S6 reward set: 34 terms from `params/env.yaml` of the S0
run, plus `fall_penalty` from S1 on (Appendix 1).

```python
# --------------------------------------------------------------------------- #
# PBT reward-group search (docs/PBT_IMPLEMENTATION_PLAN.md). Tracking = anchor (x1), constraints fixed.
# --------------------------------------------------------------------------- #
REWARD_GROUPS = {
    "G1": ("lin_vel_z_l2", "ang_vel_xy_l2", "flat_orientation_l2", "upward", "nose_down_rate",
           "ride_attitude_rate", "cg_circle", "cg_rate"),
    "G2": ("joint_pos_penalty", "joint_deviation_hip", "joint_mirror", "stand_still"),
    "G3": ("feet_air_time_step", "feet_air_time_variance", "diagonal_pair_gait", "stroke_headroom",
           "stumble_reflex"),
    "G4": ("joint_torques_l2", "joint_acc_l2", "joint_acc_wheel_l2", "joint_power", "action_rate_l2",
           "smoothness_legs", "contact_forces"),
}
REWARD_ANCHOR = ("track_lin_vel_x_exp", "track_lin_vel_x_progress", "track_lin_vel_y_exp", "track_ang_vel_z_exp")
REWARD_FIXED = ("base_height", "cg_outside", "joint_pos_limits", "soft_torque_limit", "undesired_contacts",
                "self_clearance", "fall_penalty")
_PBT_SHOWN: set = set()


def apply_reward_scales(rewards: dict, scales: dict) -> dict:
    """Copy of ``rewards`` with every term of each named group x its factor (dict order kept)."""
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
    """S6's environment (everything S5 reached frozen from XT_E2E_CARRIED, cap = XT_E2E_CAP = S1's frozen cap)
    WITHOUT the S6 wide-x kernel, with the reward groups scaled by XT_PBT_SCALES (JSON object string)."""
    cfg = e2e_env_cfg("S6", play=play)
    cfg.rewards.pop("track_lin_vel_x_wide", None)
    scales = json.loads(os.environ.get("XT_PBT_SCALES", "{}") or "{}")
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

Register it in `config/dhav1w/__init__.py`, directly after the E2E loop, mirroring it exactly:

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

**Facts this relies on (checked in the code):**
- `e2e_env_cfg("S6")` builds S1–S5's chain, freezes `dr_dims + force_dims` from `XT_E2E_CARRIED` (`carried_dims`),
  freezes `loop_latency_ms` from the same file, and uses `_adr_events(..., moving=False)` (ADR samples, never moves).
- It sets the forward range from `XT_E2E_CAP` (`_set_cap(cap=_frozen_cap(P))`).
- It adds `fall_penalty` (−250 / 0.02 = −12,500 per second, i.e. 250 per fall).
- It adds `track_lin_vel_x_wide`, which `pbt_env_cfg` removes.
- `RewardTermCfg` is a dataclass (the module already uses `dataclasses.replace` on reward terms in `_base()`).
- `XT_ANCHOR_BETA > 0` at import switches PPO to `AnchoredPPO` (`rl_cfg.py`, line ~89), which requires an existing
  `XT_ANCHOR_CKPT`.
- Task id → log dir: with `--experiment_name mjlab/dhav1w/pbt`, runs go to `logs/him_rsl_rl/mjlab/pbt/dhav1w/<date>_<run_name>/`
  (`train.py::_launch`).

### G.3 Training one segment

`train/pbt/segment.sh` (bash, `set -euo pipefail`):

```bash
#!/usr/bin/env bash
# usage: segment.sh <instruction.json> <workdir>
#   workdir holds: ref/model_S5.pt, ref/carried_ranges.json, ref/ref_meta.json (cap), parent/model_500.pt + parent/params/
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
: "${PY:?set PY to the dhav env python}"
INS="$1"; W="$2"
j() { "$PY" -c "import json,sys; d=json.load(open('$INS')); print(eval(sys.argv[1]))" "$1"; }
RUN="pbt_r$(j "'%02d' % d['round']")_m$(j "d['member']")"
CAP=$("$PY" -c "import json; print(json.load(open('$W/ref/ref_meta.json'))['cap'])")
for v in XT_WARM_STD_SCALE XT_ENTROPY_COEF XT_GOV XT_TERM_PEN XT_HW_ALPHA_PIN XT_SOFT_LAW XT_CORNER_LANE \
         XT_STAGE2_RANGES XT_STAGE3_RANGES XT_ADR_PB XT_ADR_M XT_DR_TLO XT_DR_THI XT_ADR_PREF XT_ADR_TLO XT_ADR_THI \
         XT_RIDE_WEIGHT XTERRA_LOG_BUCKET XT_REWARD_SCALES; do unset "$v"; done          # = run_pipeline.LEGACY_ENV
export XT_E2E_CONFIG="$REPO/configs/pipeline.yaml" XT_E2E_CAP="$CAP" XT_E2E_CARRIED="$W/ref/carried_ranges.json" \
       XT_CARRY_CURRICULUM=1 XT_ANCHOR_BETA=0.1 XT_ANCHOR_CKPT="$W/ref/model_S5.pt" \
       XT_PBT_SCALES="$(j "__import__('json').dumps(d['scales'], sort_keys=True)")" \
       OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$PY" scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT --num_envs 4096 \
  --device "${XT_DEVICE:-cuda:0}" --max_iterations "$(j "d['iters_arg']")" --experiment_name mjlab/dhav1w/pbt \
  --run_name "$RUN" --logger tensorboard --headless --seed "$(j "d['seed']")" --warm_start "$W/parent/model_500.pt"
```

- **Round 1:** `parent/model_500.pt` is a copy of REF, with REF's `params/` beside it. The name `model_500.pt` is
  only the local file name; the SHA is what identifies it.
- **Seed:** `1000 · r + member_index`, recorded in the instruction. Members differ by seed as well as reward, as in
  any PBT; the lineage records it for replay.

`train/pbt/sarang_round.sbatch`:

```bash
#!/bin/bash
#SBATCH -J xt-pbt-train -p gpu --gres=gpu:1 -c 20 --mem=60G -o /sarang/%u/xt_pbt/logs/train_%j.out
# args: one or two "<instruction.json> <workdir>" pairs; both segments share the A6000.
source ~/.bashrc; module load conda/2024; conda activate /sarang/$USER/envs/dhav
export PY=$(which python) XT_ULTIMATE_TEST=/sarang/$USER/xterra_ultimate_test
cd /sarang/$USER/xt
train/pbt/segment.sh "$1" "$2" > "$2/train.log" 2>&1 &
[ -n "${3:-}" ] && train/pbt/segment.sh "$3" "$4" > "$4/train.log" 2>&1 &
wait
```

### G.4 The decision logic (tested code)

`train/pbt/pbt_core.py` is in `docs/pbt_kit/train/pbt/pbt_core.py`, with its test at `docs/pbt_kit/tests/test_pbt_core.py`.
It was executed: fitness units, every veto, truncation with the margin, top-down parents, determinism, the clip range,
and the all-vetoed case.

- **Functions:** `wilson`, `speed_index`, `units`, `fitness`, `vetoes`, `perturb`, `decide`.
- **Inputs:** the `metrics.json` dicts (D.3) for each member and for REF; the member scales; the round number.
- **Output:** `{"round", "rows", "rank", "actions"}`. Each action is `{"action": continue|exploit|restart_from_ref,
  "parent": member id or "REF", "scales": {...}}`.

### G.5 Evaluation of one member: `train/pbt/eval_member.py`

```
usage: eval_member.py --ckpt <model_500.pt> (or --policy <final.pt>) --out <dir> --cap <S1 cap>
                      [--seeds 48 --seed0 500 --lat-seeds 24 --workers 32 --laws xterra2026]
```

1. If `--ckpt`: export with `scripts/export_deploy.py <ckpt> --out <out>/export --lat-acc 2.943 --vx-max <cap>`.
   Then `grep "forward clamp <cap> m/s"` in the export log, else exit 3. `params/` must sit next to the checkpoint.
   Pass `<cap>` as the exact float from `ref_meta.json` (Python `repr`). The pipeline records caps such as
   `3.4399999999999995`, and the export prints `--vx-max` back exactly as given.
2. **Audit**, serialised across all jobs on the hub with `flock /sarang/<user>/xt_pbt/locks/audit.lock`, once per
   law in `--laws`:
   `scripts/deploy_audit.py --policy <out>/export/final.pt --workers 1 --actuator-model <law> --out <out>/audit_<law>`.
3. **Speed probe:** `train/eval/speed_probe.py <policy> --cmds 4.0 5.0 <cap> --payloads 0 10 --workers 4
   --actuator-model xterra2026 --out <out>/speedprobe.json`.
4. **Terrain:** `XT_ACT_LAW=xterra2026 OMP_NUM_THREADS=1 train/eval/terrain_headless.py --models <policy> --scen
   cruise55 stopgo steer4 --seeds 48 --seed0 500 --workers 32 --out <out>/terrain.json`.
5. **Latency:** the same with `train/eval/terrain_headless_sweep.py`, `XT_ACT_DELAY_MS=40`, `--seeds 24`,
   `--out <out>/lat40.json`.
6. **Summary:** `metrics.json` with the D.3 fields (use `sys.path.insert(0, "train/eval"); from gate_report import
   terrain_stats`, the same summariser as the pipeline).

`train/pbt/eval.sbatch`: `#SBATCH -p all -c 32 --mem=40G -J xt-pbt-eval`, activating the env as in G.3 and running
`eval_member.py "$@"`.

### G.6 Protocol, state, worker and coordinator

**Hub tree** (`/sarang/<user>/xt_pbt/`):

```
ref/   model_S5.pt  params/  carried_ranges.json  ref_meta.json  metrics.json (REF on seeds 500-547)
rounds/rRR/mM/  instruction.json  parent/{model_500.pt,params/}  out/{model_500.pt,params/,events.*,console.log.gz}
                done.json  eval/{export/,audit_xterra2026/,speedprobe.json,terrain.json,lat40.json}  metrics.json
rounds/rRR/decision.json
state.json   PBT_LOG.md   STOPPED (when stopped)   locks/   logs/
```

**`ref_meta.json`:**

```json
{"source": "team8914:logs/pipeline/S5/selected/model_<N>.pt", "sha256": "...", "selected_iter": <N>,
 "cap": <st["stages"]["S1"]["cap"] from team8914 logs/pipeline/state.json>,
 "pipeline_commit": "<git rev-parse HEAD on team8914>", "copied_at": "..."}
```

**`instruction.json`:**

```json
{"round": 3, "member": 1, "slot": "dell24", "iters_arg": 501, "seed": 3001,
 "scales": {"G1": 2.5, "G2": 1.0, "G3": 1.0, "G4": 1.0},
 "parent": {"kind": "member", "round": 2, "member": 3, "path": "rounds/r02/m3/out/model_500.pt", "sha256": "..."},
 "code_commit": "<pbt branch HEAD>", "written_at": "..."}
```

**`done.json`:**

```json
{"round": 3, "member": 1, "sha256": "...", "s_per_it": 6.4, "started": "...", "ended": "...", "health": "ok",
 "scales_seen": {...}, "warm_start_ok": true, "anchor_ok": true, "host": "dell24"}
```

**`state.json`:**

```json
{"code_commit": "...", "P": 5, "members": {"0": {"slot": "sarang1", "scales": {...}}, "...": {}},
 "round": 3, "phase": "train|eval|decide|stopped|final", "round_started": {...}, "round_ended": {...},
 "best_F_by_round": [..], "history": [decision summaries]}
```

**`worker.py`** (desktops; systemd user unit `xt-pbt-worker`, `Restart=on-failure`):

```
loop every 60 s:
  ins = transport.ls("rounds/") → newest rRR with rRR/m<my member>/instruction.json and no done.json
  if none: continue
  run D.1 checks (instruction, code commit, GPU free) → pull ref/ (once, cached) and parent/ → verify SHA-256
  run segment.sh (child process; console → <workdir>/train.log)
  on exit: find logs/him_rsl_rl/mjlab/pbt/dhav1w/*_pbt_rRR_mM/model_500.pt; if missing → retry once
  D.2 checks + segment_health(tfevents) → push out/ (model_500.pt, params/, events, console.log.gz) → push done.json LAST
```

`done.json` is written last, so the hub never reads a half-uploaded checkpoint.

**`coordinator.py`** (sarang login node, in `tmux`, or as a 1-CPU job):

| Command | What it does |
|---|---|
| `init` | writes `state.json` from `configs/pbt.yaml`, including P from the benchmarks and the member → slot map |
| `ref <path to S5 bundle>` | copies REF to the hub, writes `ref_meta.json`, submits `eval.sbatch` for REF; waits for `ref/metrics.json` |
| `run` | the loop below |
| `status` | per member: round, scales, last F, vetoes; the next action |
| `lineage <member>` | writes `logs/pbt/lineage_<member>.json`, the ancestry path from REF (J.4) |
| `final` | Part J |

```
run:
  r = state.round or 1; if r == 1 and no instructions: write r01 instructions (parent = REF, initial scales)
  loop every 60 s:
    for each sarang member of round r without a running job: sbatch sarang_round.sbatch (pairs)
    for each mM with done.json and no eval job: sbatch eval.sbatch --ckpt out/model_500.pt --out eval/ ...
    if all P metrics.json exist:
        d = pbt_core.decide(metrics, ref_metrics, scales, r)
        write decision.json, append PBT_LOG.md, update state.json and best_F_by_round
        if stop_rule(state): write STOPPED and exit
        write round r+1 instructions from d["actions"] (parent path + SHA, scales, seed 1000(r+1)+m); r += 1
```

### G.7 `configs/pbt.yaml`

```yaml
# PBT reward-group search (docs/PBT_IMPLEMENTATION_PLAN.md). Read by train/pbt/*.py only.
task: xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT
experiment: mjlab/dhav1w/pbt
num_envs: 4096
iters_arg: 501                 # -> model_500.pt
anchor_beta: 0.1
seed_base: 1000                # segment seed = seed_base * round + member
decision_seed: 42
rounds_max: 8
early_stop: {from_round: 4, window: 3, min_gain: 1.0}
deadline: {no_new_round_after: "2026-11-30T23:00:00+05:30", last_round_end: "2026-12-01T06:00:00+05:30"}
exploit_margin: 2.0
explore: {factors: [0.8, 1.25], clip: [0.25, 4.0]}
initial_scales:
  m0: {}
  m1: {G1: 2.0}
  m2: {G2: 0.5}
  m3: {G3: 2.0}
  m4: {G4: 0.5}
slots:                          # filled from the F.4 benchmarks
  m0: sarang1
  m3: sarang2
  m1: dell24
  m2: dell16
  m4: eagle
eval:
  seeds: 48
  seed0: 500
  lat_seeds: 24
  lat_ms: 40
  workers: 32
  scenarios: [cruise55, stopgo, steer4]
final:
  seed0: [600, 700]
  seeds: 96
  laws: [xterra2026, xterra2026_dcbrake, auto]
  latency_ms: [0, 20, 40, 60]
hub: {host: "<sarang-login>", root: "/sarang/<user>/xt_pbt", transport: rsync}
```

---

## Part H. Testing

### H.1 Unit tests (CPU, before anything runs)

- **`tests/test_pbt_core.py`** (from the kit):
  - fitness units;
  - each veto V1–V5 fires, and a non-critical loss alone does not;
  - exploit on veto and on the margin;
  - no churn below the margin;
  - top-down parents;
  - determinism;
  - the clip range;
  - all-vetoed → `restart_from_ref`.
- **`tests/test_pbt_env.py`:**
  - builds `pbt_env_cfg()` with `XT_E2E_CAP=5.5`, a temp `XT_E2E_CARRIED` holding the full limits, and
    `XT_PBT_SCALES` unset;
  - asserts the reward set is exactly the 35 names of Appendix 1 (S6's set minus `track_lin_vel_x_wide`);
  - every term is in exactly one of `REWARD_GROUPS`, `REWARD_ANCHOR`, `REWARD_FIXED`;
  - for each group and factor 0.5 / 2.0: only that group's weights change, and dict order is kept;
  - bad scales raise;
  - `fall_penalty × step_dt == −250`;
  - with `XT_PBT_SCALES='{"G3": 2.0}'`: `stumble_reflex` = 4.0 and the tracking weights are unchanged.
- **The full suite:** `python -m pytest -q tests/`. Every test that passed on `9357cca` must still pass.

### H.2 Smoke test (each machine, ≈ 5 min)

`segment.sh` with an instruction `iters_arg: 3`, parent = S0 selected, REF = S0 selected, `carried_ranges.json` =
`{}`, cap 3.44, `--num_envs 4096`. **Pass when all of these hold:**
- the log shows `[XT_PBT_SCALES]`, the warm-start line and the anchor line;
- the run dir holds `model_0.pt` and `model_2.pt` (the last checkpoint = `iters_arg − 1`, confirming 501 → `model_500.pt`);
- `eval_member.py` on `model_2.pt` with `--seeds 2 --lat-seeds 2` writes a complete `metrics.json` on sarang.

### H.3 Dry run of the whole loop (all machines, ≈ 45 min, before S5 exists)

- **Set-up:** REF = S0 selected; `iters_arg: 21`; eval seeds 4 / lat 4; 2 rounds; P as benchmarked.
- **Pass when:**
  - instructions reach every slot;
  - SHA checks pass;
  - segments train and push;
  - the evaluations run;
  - `decision.json` is written and round 2's parents and scales follow it;
  - `STOPPED` appears after round 2;
  - `coordinator.py lineage m<k>` writes a valid lineage file;
  - `replay.py --dry` prints the right commands.
- **Afterwards:** delete the dry-run hub tree (move it to `xt_pbt_dry/` for the record).

---

## Part I. Operating it

### I.1 Launch sequence (only after the user's go)

1. **On `team8914`,** when `logs/pipeline/pipeline.log` shows `[S5] SELECTED iteration <N>`: copy, without changing
   anything there, `logs/pipeline/S5/selected/model_<N>.pt`, `logs/pipeline/S5/selected/params/`,
   `logs/pipeline/S5/carried_ranges.json` and `logs/pipeline/state.json` (for the S1 cap) to the hub `ref/`.
2. **On the hub:** `coordinator.py ref /sarang/<user>/xt_pbt/ref`, then wait for the REF `metrics.json`
   (~12 min).
3. **On each desktop:** `systemctl --user start xt-pbt-worker`.
4. **On the hub:** `coordinator.py run` in `tmux new -s pbt`.

### I.2 Watching

- `coordinator.py status`;
- `tail -f /sarang/<user>/xt_pbt/PBT_LOG.md`;
- `squeue -u $USER`;
- on desktops: `journalctl --user -u xt-pbt-worker -f` and `nvidia-smi`;
- TensorBoard per machine: `tensorboard --logdir logs/him_rsl_rl/mjlab/pbt/dhav1w`.

Check every 20–25 min (the team's watch protocol). Report each round's decision, leading with vetoes and regressions.

### I.3 Failures

| Symptom | Action |
|---|---|
| a desktop goes offline mid-segment | the worker restarts on boot; the segment reruns from its parent (no partial resume). If a machine is lost for good, the coordinator marks the member `lost`: the remaining P−1 continue, and its slot is not refilled |
| `health != ok` repeatedly on one machine | look at that machine (thermal throttling, RAM); the member is replaced by exploit anyway |
| sarang job pending a long time | another user's job is ahead (never cancel it); the round waits. If the deadline is threatened, run P−2 (sarang slots out) for the remaining rounds |
| eval job fails | resubmit once; on a second failure that member is vetoed `V0` this round |
| everyone vetoed | `restart_from_ref` (automatic). If it happens twice, stop PBT and report |
| transport fails | switch `hub.transport: git` (F.6) and restart the workers |

### I.4 Stopping

- **Clean stop:** `touch /sarang/<user>/xt_pbt/STOP`. The coordinator finishes the current round's decision and
  stops. Then stop the workers: `systemctl --user stop xt-pbt-worker`.
- **Never** `scancel` or kill jobs that are not yours.

---

## Part J. Final decision, submission, reproducibility

### J.1 Candidates

- **PBT top 2:** the two highest F among every (member, round) checkpoint that had no veto, across all rounds (an
  earlier round's checkpoint can be better than the last).
- **The pipeline's pick:** `team8914:final.pt` + `deploy.yaml` (from `logs/pipeline/final/decision.json`: S5 or the
  accepted S6 step).
- **REF** (S5 selected).

### J.2 Evaluation (sarang, ≈ 2 h)

`coordinator.py final` submits `eval_member.py` for each candidate with:
- seeds 600–695 and 700–795 (2 × 96 × 3 schedules = 576 runs);
- audit under `xterra2026`, `xterra2026_dcbrake`, `auto` (serialised by the audit lock);
- speed probe at 3 / 4 / 5 / cap m/s with 0 and 10 kg;
- latency 0 / 20 / 40 / 60 ms (48 seeds × 3);
- CoT.

F is recomputed with N = 576 units (u_f = 6 falls, u_s = 1 %).

### J.3 The ship rule

The best PBT candidate replaces the pipeline's pick only if **all** hold:

1. falls on 576 fresh runs not significantly worse (Wilson lower(PBT) ≤ Wilson upper(pipeline));
2. F_fresh(PBT) − F_fresh(pipeline) ≥ 2.0;
3. no V1 / V2 veto against the pipeline's pick under **any** of the 3 motor laws;
4. top speed ≥ max(5.0, pipeline − 0.1) at 0 and 10 kg;
5. CoT ≤ 1.05 × pipeline;
6. 40 ms latency falls not significantly worse;
7. **the user's visual check** in Terrain.py, side by side:
   `cd $XT_ULTIMATE_TEST && python scripts/Terrain.py --model <abs>/final.pt --gamma 1.0`.

Otherwise the pipeline's pick ships, and PBT goes into the report as an experiment.

### J.4 If PBT wins: export and reproducibility

1. **Export the winner:** copy `final.pt`, `deploy.yaml` to the repo root and to `submission/`, together with
   `final_weights.pt` and `agent.yaml`. Check with `python runners/policy.py final.pt` and
   `scripts/export_final.py --check final.pt`.
2. **`logs/pbt/lineage_<winner>.json`** = the ordered segments from REF to the winner:

   ```json
   {"ref": {"path": "logs/pipeline/S5/selected/model_<N>.pt", "sha256": "..."},
    "segments": [{"round": 1, "member": 3, "scales": {...}, "seed": 1003, "iters_arg": 501, "parent_sha256": "...",
                  "out_sha256": "..."}, "..."], "code_commit": "...", "eval": {...}}
   ```
3. **`train/pbt/replay.py logs/pbt/lineage_<winner>.json`** runs those segments one after another on one GPU, through
   `segment.sh`, each warm-starting from the previous segment's `model_500.pt`.
   - On the 4090: ~19 min per segment.
   - This is the repository's reproduction path, together with `train/run_pipeline.py run` up to S5.
   - It is not bit-identical (GPU nondeterminism), exactly like the pipeline. State that in the report.
4. **Merge** `pbt` into `fine_tuning` **after** the pipeline's `final` has run. Commit `logs/pbt/`, `configs/pbt.yaml`,
   `train/pbt/`, the tests and the README section. Push only when the user says so.
5. **Optional, recommended:** replay the winner on the 4090 (once the pipeline is done) and evaluate it on 96 fresh
   seeds, to show the reproduction lands within the confidence interval.

### J.5 If PBT does not win

Ship the pipeline's pick, unchanged. Still commit `logs/pbt/` and the PBT code: it is valid evidence for the report
("ablations, experiments") and costs nothing in the evaluation.

---

## Part K. Risks and the questions that need the user

| # | Risk / question | Effect | What is needed |
|---|---|---|---|
| K1 | **Network:** can each desktop SSH to the sarang login node with a key? | decides the transport | user: confirm; else git fallback |
| K2 | **sarang driver 560 vs torch 2.13 / warp 1.15** | sarang may not train | the F.4 benchmark; admin driver update, or the cu126 build |
| K3 | **RAM** on Dell-16 (16 GB) and eagle (12 GB free) at 4096 envs | a machine may drop out | the F.4 benchmark |
| K4 | **S5 timing**: if S5 is selected later than Mon 30 Nov ~12:00, fewer rounds fit (hard stop B13) | fewer rounds | none, automatic |
| K5 | **Login-node policy** on sarang (long-lived light process) | coordinator placement | user or admin: confirm, else run it as a job |
| K6 | **Guidelines:** a PBT-produced policy is reproducible by replay (J.4), but it is a more complex story than the single pipeline | the report must explain it | the J.4 lineage + replay, stated in the README and the report |
| K7 | **It may find nothing:** no member beats REF beyond noise | PBT does not ship | accept; the ship rule protects the submission |
| K8 | **Thermal throttling** (the A4000 PC throttled at 93 °C) | slower rounds | keep the cases ventilated; the projections already use the slow end |
| K9 | **The 4090 is not in PBT** (the user listed 4 PCs) | — | after the pipeline's `final` it can run the J.4 replay check |

---

## Appendix 1. The 35 reward terms and their groups

Weights as resolved in the S0 run's `params/env.yaml` (34 terms). `fall_penalty` is added from S1 on. `step_dt` = 0.005 s × 4 = 0.02 s.

| Term | Weight | Group |
|---|---|---|
| `track_lin_vel_x_exp` (speed-scaled) | +2.0 | anchor |
| `track_lin_vel_x_progress` | +2.0 | anchor |
| `track_lin_vel_y_exp` | +2.0 | anchor |
| `track_ang_vel_z_exp` | +3.0 | anchor |
| `lin_vel_z_l2` | −2.0 | G1 |
| `ang_vel_xy_l2` | −0.05 | G1 |
| `flat_orientation_l2` | −2.0 | G1 |
| `upward` | +1.0 | G1 |
| `nose_down_rate` | −0.4 | G1 |
| `ride_attitude_rate` | −2.462 | G1 |
| `cg_circle` | −1.0 | G1 |
| `cg_rate` | −1.0 | G1 |
| `joint_pos_penalty` | −1.0 | G2 |
| `joint_deviation_hip` | −0.1 | G2 |
| `joint_mirror` | −0.05 | G2 |
| `stand_still` | −2.0 | G2 |
| `feet_air_time_step` | +1.0 | G3 |
| `feet_air_time_variance` | −1.0 | G3 |
| `diagonal_pair_gait` | +1.2 | G3 |
| `stroke_headroom` | +0.7 | G3 |
| `stumble_reflex` | +2.0 | G3 |
| `joint_torques_l2` | −2.5e-5 | G4 |
| `joint_acc_l2` | −2.5e-7 | G4 |
| `joint_acc_wheel_l2` | −2.5e-9 | G4 |
| `joint_power` | −2e-5 | G4 |
| `action_rate_l2` | −0.01 | G4 |
| `smoothness_legs` | −0.01 | G4 |
| `contact_forces` | −1.5e-4 | G4 |
| `base_height` | −100.0 | fixed |
| `cg_outside` | −10.0 | fixed |
| `joint_pos_limits` | −5.0 | fixed |
| `soft_torque_limit` (plant law) | −5.0 | fixed |
| `undesired_contacts` | −1.0 | fixed |
| `self_clearance` | −1.0 | fixed |
| `fall_penalty` | −12,500 per second (= −250 per fall) | fixed |

4 + 8 + 4 + 5 + 7 + 7 = 35.

---

## Appendix 2. Timeline with dates and cut-offs (IST)

| When | Who / where | What |
|---|---|---|
| Sun 29 Nov 21:00 → Mon 30 Nov ~03:00 | agent, branch `pbt` | implement Part G; H.1 tests pass |
| Sun night, in parallel | each machine | F.3 setup, F.4 benchmarks → P and slots into `configs/pbt.yaml` |
| Mon 30 Nov ~03:00–04:00 | all | H.2 smoke + H.3 dry run |
| Mon 30 Nov ~00:00–09:30 | `team8914` (pipeline) | S5 selected |
| S5 + ~45 min | hub | REF bundle + REF evaluation |
| then, ~1.5–1.75 h per round | all | rounds 1…≤ 8 |
| **Mon 30 Nov 23:00** | hub | no new round starts after this |
| **Tue 1 Dec 06:00** | hub | the last round must have ended |
| Tue 1 Dec ~06:00–10:00 | sarang | final decision (Part J) |
| Tue 1 Dec ~10:00–12:00 | user | visual check, ship decision |
| Tue 1 Dec by the evening | user | export, README, MODEL_CARD, commit, push: **freeze** |
| Wed 2 Dec / Thu 3 Dec | — | fresh-clone check / buffer, due |

---

## Appendix 3. Pre-launch checklist

- [ ] branch `pbt` exists, cut from `9357cca`; the `team8914` checkout untouched
- [ ] H.1: all tests pass on every machine (same commit)
- [ ] F.4 benchmarks recorded; P and slots written into `configs/pbt.yaml`
- [ ] F.6 transport test passes from every desktop
- [ ] `XT_ULTIMATE_TEST` on sarang points to the organisers' repo; a Terrain.py headless run loads the right model
- [ ] H.2 smoke and H.3 dry run passed; the dry hub tree archived
- [ ] REF bundle copied, SHA recorded, S1 cap recorded, REF `metrics.json` complete
- [ ] the user said go
