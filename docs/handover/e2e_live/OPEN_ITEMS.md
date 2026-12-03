> **Historical (29 Nov - 1 Dec).** Current state: [STATE_2026-12-03.md](STATE_2026-12-03.md).

# Open items and the plan for what is not fixed yet (2026-11-29 23:05)

## Where we stand on the two problems

| problem | now | target | status |
|---|---|---|---|
| **Falls** (Terrain.py gamma 1, 96 seeds × 3 scenarios = 288 runs) | stage selections: S0 53, S1 97, **S2 84 / 288 (29 %)** | **best_s2 raw: 31 / 288 (10.8 %)** on fresh seeds, same law | **not fixed.** Cause measured (S1_FALLS_DIAGNOSIS.md): 10 kg corner payload + motor / sensor DR. S2 (corner payload) took 97 → 84; S3 (DR, running) is the next fix |
| **Speed** | cap **4.19 m/s** (frozen from S1's selected model_500); flat top speed ~4.1 at 0 / 10 kg; Terrain cruise ~3.7 | as fast as the stability bar allows; earlier lineage reached 5.7 / 5.5 m/s flat (0 / 10 kg) at a 6.0 clamp | **not fixed.** S1's promote rule stalled at 4.44; speed is raised in S6 (+0.25 m/s steps to 5.94) |

Be honest with the user about this: beating best_s2 on falls is not guaranteed; the final comparison is on the same
fresh seeds (300-395, 400-495) in `final`.

## Plan: falls

1. **S3 (running): motor / sensor ADR.** The Terrain.py ablation of S2 model_500 halved falls (12 → 6 / 16) without
   motor / sensor DR, and S3 trains exactly that (kp / kd ±25 %, effort 0.85-1.15, noise, mass, damping, wheel
   friction). ADR widened fast: at iteration ~430 kp 0.80-1.15, kd 0.75-1.20, effort 0.85-1.15 (full).
   - **Watch:** S3 gates 500 / 1000 / 1500 (screens, noisy: ±20 / 72 between neighbours) and above all the **S3 selection
     on 288 runs vs S2's 84 / 288**.
   - **Expected if the diagnosis holds:** clearly fewer, e.g. ≤ 60 / 288.
2. **Trigger A — S3 selection not clearly better (≥ ~70 / 288):** before S4 builds on it,
   - re-run the Terrain.py ablation on the S3 winner (`analysis/corner_lane_test/ablation/run_ablate.sh`, edit `M=`;
     2 workers while training) to see what is left: payload, DR, shoves, friction;
   - candidate fix **F1, harder obstacles in training**: box heights are U(2.5, 12 cm) × (0.2 + 0.8 · level)
     (`mjlab/terrains/primitive_terrains.py` BoxRandomSpread), so at the trained level ~5.8 / 9 most boxes are 1.8-8.6 cm,
     while Terrain.py's obstacles reach 10 cm; the policy recovers from trips ~10× worse than best_s2 at equal speed.
     Raise the floor of the box rows (e.g. heights 6-12 cm on 2 of the 4 box columns). Test as an offline branch first
     (like `analysis/corner_lane_test/`), **judged on 96 seeds (288 runs), not 24** — the 72-run screen cannot resolve
     less than a ~2× change (live S2 gates went 22 → 42 → 35 on consecutive checkpoints).
   - Apply only at a stage boundary through `configs/pipeline.yaml` (per-stage values; REPRODUCIBILITY.md §4).
3. **S4 forces / S5 latency** will add falls before they remove them (earlier lineage: forces made the policy
   defensive; 40 ms delay 15-24 % falls). The S4 guard (`apply_s4_guard`) and S5's 40 ms gates handle it; read them
   against S3's selection, not S2's.
4. **`final`**: picks the fastest of {S5 winner, accepted S6 step} × forward clamps {own cap, 3.8, 3.44, …} whose
   fresh-seed fall rate is ≤ best_s2 raw on the same seeds; if none, ships the fewest falls and flags "BAR NOT MET".

## Plan: speed

1. **S6 (after S5): cap 4.44, 4.69 … 5.94**, 500 iterations each, wide forward-tracking kernel (the one change that
   gave measured speed in the earlier lineage: +10 % obstacle cruise). Each step is accepted only if, vs the S5 winner:
   no smoothness / clearance audit check lost, falls not significantly worse (Wilson), no more falls at 40 ms, and
   front-rear wheel self-contacts not up (selfcol probe). The first rejected step ends S6.
2. **Known risk, measured 23:00:** asked for more than its trained cap, the policy at 0 kg often stops stroking and
   rolls at 3.1-3.7 m/s (S1 model_500 and S2 model_2500 at 4.44 / 5.0 commands; S2 model_1000 even at its own cap).
   Each S6 step has to learn its new top speed in 500 iterations.
3. **P1, approved by the user 23:20, implemented 23:15-23:25, NOT yet loaded by the live orchestrator** (needs a restart right after a checkpoint, any time before S6; ask first). Was: S6 step acceptance also requires the flat top speed
   at the step's cap (0 kg and 10 kg, gate `speedprobe.json`) to be **higher than the previous accepted step's**;
   otherwise the step bought nothing but risk. Today only `gates.min_top_speed_0kg` (3.44) guards selection, which is
   too weak at caps of 4.7+. Code: `s6_accepts` + `run_s6` (pass the previous step's gate), test in
   `tests/test_pipeline.py`; orchestrator restart right after a checkpoint, any time before S6.
4. **Realistic expectation:** flat ~5.2-5.7 m/s at 0 kg and a bit less with 10 kg if S6 goes well (rear knee reaches
   its zero-torque speed); Terrain obstacle cruise +~10 %.

## First thing to check (S3 gate 500, ~23:15)
- It is the first gate on the vendored evaluator: `logs/pipeline/S3/gates/500/gate.json` must have `runs: 72` (a
  0-run gate is retried 3× and then marked invalid), and the gate's Terrain.py workers must run from
  `third_party/xterra_ultimate_test` (`pgrep -af terrain_headless`, or `XT_ULTIMATE_TEST` in `/proc/<pid>/environ`).

## Routine (every 20-25 min while it runs)
- `tail logs/pipeline/pipeline.log`; gates: falls / 72, cruise, audit, self-contact; selection lines.
- Training: reward ~100, value loss, std, `Episode_Termination/fell_over` (~0.01) and `self_collision` (~0.4-0.6,
  expected, see SELFCOL_DIAGNOSIS.md), ADR `Curriculum/xt_adr/*` in S3-S5.
- No changes without a measured cause; report gates leading with regressions.

## Selection screen (user 23:20-23:30): Terrain.py is ours, not the organisers'
- It always loads 10 kg at the +7 / +7 cm corner on a fixed friction pattern. Drafted `train/eval/terrain_broad.py`
  (all four corners by seed, per-wheel friction U(0.25, 1.25), deterministic per seed, wraps both the headless and the
  latency-sweep runner) and `gates.screen: pinned | broad` in `configs/pipeline.yaml` (`screen_tool()`), used by every
  gate, selection and `final`. **Still `pinned`**: the switch needs the user's go after the re-score.
- Re-score of the S0-S2 selection candidates with it: `analysis/broad_rescore/` (unit `xt-broad-rescore`, 2 workers,
  ~4.5 h from 23:15, order S2, S1, S0). Decision rule and what it does not cover: its README.
- **User decision ~23:30: "yes, if S2 holds"** -> when `analysis/broad_rescore/compare.py S2` says HOLDS: stop right
  after a checkpoint (never during a selection), log `[decision]`, set `gates.screen: broad`, restart (this also
  loads P1). Gates now record `screen`; on restart every S3 gate from the other screen is re-run on the broad screen
  (audit / speed probe reused), so S3's shortlist and selection are all broad. If S3 has already selected on the pinned
  screen by then: re-score its 3 candidates (`rescore_stage.sh S3`) and, if the broad winner differs, restart S4 from
  it (archive the S4 run, `[recovery]`). S1 / S0 results follow (~02:15 / ~03:45): report whether they hold.

## Waiting for the user
- **Commit** (nothing since `071c281`): code (`train/run_pipeline.py`, `train/eval/*`, `xterra_loco/.../e2e_env_cfg.py`,
  `.gitignore`, `README.md`, `CLAUDE.md`), `configs/pipeline.yaml`, `tests/test_pipeline.py`, `third_party/`
  (vendored evaluator, 12 MB), docs, and `logs/pipeline/` (S1-S3). **No push** until asked.
- **P1**: approved and coded (`speed_progress`, `top_speed`, `s6_accepts(..., prev_top)`, `run_s6`; config `gates.s6_speed_progress {min_gain 0.0, payloads [0, 10]}`; test `test_s6_speed_progress`; 131 tests pass; probe checked on S3 model_500: 4.38 / 4.36 m/s at cap 4.19). **Loaded at the 2026-11-30 00:40 restart (REPRODUCIBILITY.md §7).**
- TensorBoard complaint ("curves still going wrong"): data verified correct (TENSORBOARD.md); ask what looks wrong
  before touching `tb_sync.py`.

## After `final`
- Check `final.pt`, `deploy.yaml`, `submission/`, `logs/eval/EVALUATION.md`, `MODEL_CARD.md`, the fresh-seed
  comparison vs best_s2 (`logs/pipeline/final/decision.json`).
- README (remove "interim"), model card; report and presentation PDFs per the Endterm Submission Guidelines PDF,
  including the CG-bound novelty (`../E2E_PIPELINE_HANDOVER.md` §10) and the reproducibility gaps
  (REPRODUCIBILITY.md §2-3).

## Known caveats
- A stage-end selection pauses GPU training ~20-30 min; expected.
- `[Sx] start` appears once per (re)start in `pipeline.log`; expected.
- The SELECTED line says "96 seeds" literally (it uses `gates.select_seeds`); cosmetic.
- Terrain.py writes `scene_terrain_gamma_hl<pid>.xml` files into `third_party/.../xmls/` (git-ignored).
- `~/interiit/xterra_ultimate_test` is someone else's worktree (on `constrained_test`); nothing reads it any more.
- `xt-oneshot.service` shows "activating (auto-restart)": not ours, its script is not on this branch; leave it.

## 2026-11-30 00:45 update
- Restart 00:40 done (after S3 model_2800): broad screen from S3 on, P1 loaded; S3 gates 500-2500 re-gating on broad.
- S0-S2 broad re-score running for the report only (no retraining, user 00:25): `xt-broad-s2` (3 candidates, ~02:05),
  `xt-broad-s1` / `xt-broad-s0` (top two, ~01:35); 18 sim workers allowed for this. Compare: `analysis/broad_rescore/compare.py`.

## 2026-11-30 02:35 update
- P2 (latency-aware S5 selection, 24-seed latency gates) and **P3 (S5 = latency steps 25/30/35/40 ms, stop at the first
  degraded step)** loaded at the 02:31 restart (after S4 model_1000). Also fixed `end_gate_points`: 500-iteration steps
  (S5 steps, S6 steps) end on model_499 and previously got no gate, which would have paused the pipeline.
- Broad re-score: S2 HOLDS (1500: 48/288), S1 HOLDS (500: 45/288); S0 pending. Falls concentrate on FRONT payload
  corners (+x: 16-23 of 72) vs rear (2-7 of 72).
- WATCH S5 closely (user): report every step's ACCEPTED / REJECTED line and its 0 ms / 40 ms numbers.

## 2026-11-30 07:50: what is left (pipeline finished)
1. **Decisions for the user:**
   - Latency: 40 ms actuator delay gives 53 % falls; S5's only step (25 ms) was rejected against S4's best-of-3 winner
     (winner's curse). Options: ship as is (real loop latency is likely 10-25 ms, see the delay table), or re-run S5/S6
     with longer / multi-candidate steps.
   - Speed: S6_4.44 was +0.33 m/s faster but rejected for front-rear wheel contacts (15 vs 4). Options: stop here, or a
     clearance-aware S6.
2. **Commit** (on the user's word; no push): code, configs, tests, docs, third_party/, logs/pipeline/ (incl. final/,
   _aborted_*), logs/eval/, submission/, final.pt, deploy.yaml; not logs/him_rsl_rl or the root PDFs.
3. README: remove "interim"; describe final.pt (S5@4.19) and the reproduction command.
4. Report PDF (report/team8914_technical_report.pdf) and presentation PDF (presentation/team8914_novelty_presentation.pdf):
   results above, stage table, broad-screen finding (front-corner payload drives falls), CG-bound novelty,
   reproducibility notes (REPRODUCIBILITY.md; the S0-S2 pinned-screen selections; S0 6000 vs 5500 tie), incidents.
5. EVALUATION.md label: the latency "0 ms" row is zero delay (Terrain.py default is 1 ms); fix the label in
   `evaluate_final` for any regeneration.

## 2026-11-30 ~12:42: organisers' guideline (Discord, relayed by the user): mean_action_std in training must go under 0.3
- Ours: S0 1.00 -> 1.34, S1 1.45, S2 1.54, S3 1.40, **S4 (final.pt's stage) 1.58**; speed branches rising (D 2.15).
  Per dimension (S4 winner): hip 1.10-1.12, thigh 0.84-1.04, calf 0.93-0.96, **wheel 3.28-3.33**. Cause: entropy_coef
  0.01 rewards noise and nothing anneals it. final.pt itself is deterministic (mean action), but the guideline reads sigma
  as convergence / smoothness and we fail it 5x.
- Proposed (needs the user's go): convergence stage S_conv after S6: entropy_coef 0, std annealed geometrically to
  <= 0.25 per dimension over ~500 iterations then held, KL anchor to the start checkpoint, gated like every stage
  (288-run falls, audit / smoothness, top speed, self-contacts); config-driven, then `final` re-run. Offline branch first.
- 2026-11-30 ~12:48 (user: build it first): convergence branch `branch_conv_final` built (AnchoredPPO XT_STD_ANNEAL
  "0.25,500": every std entry geometric to 0.25 over 500 iterations, held and frozen; XT_ENTROPY_COEF 0;
  train/branches/launch_conv.sh: final.pt's policy = S4 checkpoint 1500 in its own S4 env, cap 4.19, anchored to
  itself, 1000 iterations). Queued to take the first GPU slot D / D+C frees (xt-branch-queue), E the second;
  evaluated at cap 4.19 against final.pt's own 9/288 (xt-branch-conv-E-eval). Test test_std_anneal_schedule.
