# Wheel top speed 33–35 rad/s (wheel34) — live state

Organisers, 2026-12-03 (Discord): actual (not no-load) max wheel speed now varies between 33 and 35 rad/s;
"should only take 500 iterations or so ... decrease the max speed of the wheel per iteration by some amount".

## Path (one end-to-end run, `train/run_all.py`)

S0 → … → S4V (m3000) → A2 → P → stage1 → stage2 → stage4 → X2 (m399) → **14_wheel34** (checkpoint by
WHEEL34_RULE) → **15_wheel34_std** (action-std reduction) → evaluation on 34 rad/s wheels → export → one
continuous TensorBoard run (`train/branches/tb_sync_final.py`, Pipeline/stage 14 = wheel34, 15 = its std
reduction). Everything after X2 m399 on the old 40 rad/s wheels (`14_x2_std`, `logs/eval`, `logs/tensorboard`,
`logs/run_all.log`) was deleted (user, 2026-12-03): the path restarts after X2 m399 with new logs.

## What wheel34 does

- `configs/branches/speed6_wheel34.yaml` = X2's `speed6_stage5.yaml` + `speed6.wheel_limit`
  {start 40, band [32.5, 35.5], anneal_iters 300, p_vnl 0.5}. 500 it, warm start X2 m399, KL anchor 0.2 to X2 at
  every command (cmd_max ""), seed 42, 4096 envs (`train/branches/run_wheel34.sh` = the run_all call).
- `speed6_terms.wheel_limit_reset` (reset event, after `xt_adr_sample`): per robot W ~ U(band(t)); damping plant
  b(W) = (14(1 − W/45) − 0.2)/W, or v_nl plant v = W/(1 − (0.2 + b·W)/14) with ADR's damping — both exact (smoke
  test residual 1e-6). Moves every 3.44 m/s gate (23 places: 7 reward terms incl. wrapper `_kw` and signature
  defaults, + `acs_floor`) to W_c·0.086 → 2.924, and the 3.0 gates (`v_lo`, `v_wheel_target`) → 2.55.
- Evaluation: `XT_WHEEL_W=34 XT_WHEEL_MODE=damping|vnl` (`scripts/_wheel_limit.py`, installed from
  `scripts/_actuator.py`). `train/branches/eval_wheel34.py <ckpt> <tag>` → `logs/speed6/eval_wheel34/<tag>/`.
- WHEEL34_RULE (train/run_all.py, written before the results): among m300 / m400 / m499 — fewest Terrain.py falls
  (72 runs, W 34), then fewest audit falls + self-contact scenarios, then fastest 10 kg flat speed at cmd 6.0 / 6.5,
  then 0 kg. `logs/speed6/eval_wheel34/selection.json`.

## Baseline: X2 m399 on 34 rad/s wheels (`logs/speed6/eval_wheel34/x2_m399/`)

| | cmd 5.5 / 6.0 / 6.5 / 7.0, 0 kg | 10 kg | Terrain.py 72 |
|---|---|---|---|
| X2 @ 40 (shipped) | 5.69 / 6.11 / 6.42 / 6.66 | 5.54 / 5.79 / 5.82 / 5.34 | — |
| X2 @ 34 damping | 5.74 / 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 | 1/72, cruise 2.71 m/s |
| X2 @ 34 vnl | 5.75 / 5.93 / 5.84 / 5.20 | 5.12 / 4.31 / 3.96 / 3.66 | — |

(identical to the friend's report's X2 @ 34: the evaluation hook is right.)

## Log

- 2026-12-03: implementation + tests (`tests/test_wheel_limit.py`), GPU smoke test, baseline. User: "Yes, launch it".
  Launched `train/branches/run_wheel34.sh` (log `logs/speed6/branch_wheel34.train.log`, run dir
  `logs/him_rsl_rl/mjlab/e2e/dhav1w/*_branch_wheel34`), ~2.3 s/it ≈ 20 min. User: append everything to the one
  end-to-end run → run_all.py step 14 + `--stop-after`, tb_sync_final W34 / W34STD.

- 2026-12-03 21:49–22:09: wheel34 trained 500 it, healthy (0 falls in training, reward ~100, episode ~850/1000,
  anchor loss 0.04, action std 1.59; forward-progress reward 0.35 → 0.28 after the anneal).
  `logs/run_all.log` line 9 records that run_wheel34.sh made the run_all call.
- 22:11: `python train/run_all.py --stop-after chain` (detached; output `logs/speed6/run_all_wheel34_chain.out`) is
  evaluating m300 → m400 → m499 (`logs/speed6/eval_wheel34/wheel34_m*`), then selects, collects and rebuilds TensorBoard.
- User 22:2x: research papers + in-depth gait analysis + improvement plan →
  [WHEEL34_IMPROVEMENT_PLAN.md](WHEEL34_IMPROVEMENT_PLAN.md). User: keep this handover folder updated with the latest context.

- 22:18 / 22:24: selection scores (Terrain.py falls /72, audit falls+selfc, mean 10 kg and 0 kg flat speed at cmd 6.0/6.5,
  W 34): **m300 (3, 0, 4.78, 5.81)**, **m400 (0, 0, 4.36, 5.82)**; m499 being evaluated (~22:31), then select → collect →
  TensorBoard rebuild (`run_all --stop-after chain`).
- User (new session, ~22:20): (1) prepare the submission per the organisers' Endterm Guidelines (final.pt at root,
  runners/, train/ + configs/, logs/ with TensorBoard + eval of speed / CoT / push recovery / payload, report/,
  presentation/, README.md) for the latest trained model, **std reduction later**; export and commit; update `main` to
  that commit keeping main's latest commit (f502616) in its history (main = final_submission = origin = f502616, so a
  fast-forward does it); (2) then build plan A (code + tests). Push only on the user's word.
- Added `run_all.py --skip-std`: evaluates wheel34's selected checkpoint (`eval_wheel34.py --seeds 96 --slopes` →
  `logs/speed6/eval_wheel34/wheel34_final`), writes `logs/eval/EVALUATION.md`, exports into
  `logs/speed6/14_wheel34/export` → root `final.pt` / `deploy.yaml` + `submission/`. `write_evaluation` reads either
  eval folder layout. Next command after selection: `python train/run_all.py --skip-std --stop-after export`.
- Still to update at commit: README (final.pt description, curriculum table row 14, wheels 33-35, eval command),
  `submission/MODEL_CARD.md`, CLAUDE.md wheel section. Report / presentation PDFs still describe the earlier policy.

- User ~22:30: do not push anything, and leave `main` alone (no fast-forward either): commit on `final_submission` only.
  User: keep this file updated with every remaining task as it is done; after the tests, build A and test
  everything proposed (gap probe, A; then B–E as screens).

- 22:31 selection done: m499 (3, 0, 4.66, 5.88) → **selected m400** (0/72 falls) = `logs/speed6/14_wheel34/selected/model_400.pt`
  (sha 1dfef01fad6d); collected; TensorBoard rebuilt (`logs/tensorboard/curriculum`, X2 → W34 cut at 400).
- 22:57 final evaluation + export started: `python train/run_all.py --skip-std --stop-after export` (detached; output
  `logs/speed6/run_all_wheel34_final.out`; eval folder `logs/speed6/eval_wheel34/wheel34_final`: speed 33/34/35 +
  vnl, Terrain.py 288, audit, slopes, torque RMS; ~45 min). Then README / model card / commit on final_submission.
- Plan A built (tests 261 pass): `speed6_terms.Speed6VelocityCommandCfg.gap_share` (share of resamples exempt from
  ACS), `deploy_terms.forward_progress_value(norm=)` / `track_lin_vel_x_progress(norm=)`, `speed6_cfg` keys
  `speed6.gap.share` / `speed6.progress_norm`; `configs/branches/speed6_wheel34A.yaml` (= hold + gap 0.25 + norm 7.0);
  `train/eval/speed_probe.py --t-ramp` (0 = instant step); `train/eval/gap_probe.py` (ramp + step, retained speed);
  tests `TestPlanA`. GPU smoke: gap share 0.245, cmd − vx up to 7 m/s, norm reaches the wrapped term.
- 23:1x **A training launched** (user: "build A and test all that u proposed"): `train/branches/run_wheel34A.sh`
  (warm + anchor 0.2 = wheel34 m400, every command, 500 it, seed 42); log `logs/speed6/branch_wheel34A.train.log`.
  Then: gap probe + eval_wheel34 on A m300/m400/m499 vs wheel34 m400; if A wins, it becomes chain step 15 in
  run_all (std reduction renumbered 16). Next screens after A: B (rear-thigh / headroom), D (rough-terrain duty factor).

- 23:2x plan rewritten for m400 + the user's goal (higher speed on slow wheels, stability of X2 m399 @ 40 rad/s =
  5/288, audit 276/307). m400 @ 34: 0 kg 5.80/5.84/5.32, 10 kg 5.15/4.56/4.17/3.90 (cmd 5.5/6.0/6.5/7.0); 0/72;
  audit 279/307; gap probe retained 0.82. Main lever found: rear stroke is knee-led (knee at 1.15 of its wall, thigh
  0.32) and the stroke did not speed up for the slower wheels (≈3.0 m/s on both) → branch B (rear-thigh sweep,
  sweep-match reward).

- 23:22 final evaluation + export done (`run_all --skip-std --stop-after export`): **final.pt = wheel34 m400**
  (sha 3d726b170db3; heading hold 2.0, clamp 7.0); on 34 rad/s: Terrain.py **1/288** (X2 @ 40: 5/288), slopes 0/120,
  audit 279/307, 0 self-contacts, pushes all recovered, worst thigh 5 s RMS 25.7 N·m, std 1.595.
  `logs/eval/EVALUATION.md` rewritten; TensorBoard rebuilt (X2 → W34 m400).
- User: "train for commands up till 7.5" → A75 (`run_wheel34A75.sh`: plan A at cap 7.5, from m400, anchor m400)
  launched ~23:18 after A (cap 7.0) finished; `command_levels/lin_vel_x_max: 7.5` confirmed (`raise_to_floor` lifts
  the restored 7.0 range to the cap). Probes now include cmd 7.5 (`eval_wheel34.py --cap`, `gap_probe.py`); export
  clamp follows the trained cap. Queue `train/branches/eval_wheel34_branch.sh` (log
  `logs/speed6/eval_wheel34/branches_A.log`): A m300/400/499 then A75 m300/400/499, each eval_wheel34 + gap probe.
- 23:27 submission commit 4ee88f8 on `final_submission` (README, MODEL_CARD, CLAUDE.md, logs/eval, 14_wheel34, eval_wheel34
  evidence, TensorBoard, code + tests incl. plan A). `main` untouched, nothing pushed (user). Not ours / not
  committed: untracked `report/team8914_technical_report.tex`. Report / presentation PDFs still describe the
  earlier policy.

## m300 speed (first checkpoint evaluated, flat, unclamped)

| W (damping) | 0 kg cmd 6.0 / 6.5 / 7.0 | 10 kg cmd 5.5 / 6.0 / 6.5 / 7.0 |
|---|---|---|
| X2 @ 34 | 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 |
| m300 @ 34 | 5.72 / 5.91 / 5.68 | 5.21 / 5.13 / 4.43 / 3.94 |
| m300 @ 33 | 5.71 / 5.73 / – | – / 4.75 / 4.09 / – |
| m300 @ 35 | 5.74 / 5.98 / – | – / 5.35 / 4.91 / – |

vnl plant = damping plant within 0.03 m/s (wheel power 240 W vs 500 W: the damping model dissipates b·w² in the joint).

## Key finding: speed collapses when the command is far above what the robot can reach

Across X2 @ 40 / @ 34 and m300 @ 33 / 34 / 35 (32 probe points): when cmd − (best speed reached at any command) ≤
~0.8 m/s the robot holds its best speed; at ≥ ~0.9–1.0 m/s it stops stroking: speed −0.5 to −1.4 m/s, leg power
380 → 120–290 W, calf amplitude 0.4 → 0.1, ZERO torque saturation (not an actuator limit). Threshold = the ACS delta
1.0: training never commands more than ~1 m/s above the robot's own speed (except dash / lane floors), so a large
gap is out of distribution. Slower wheels lower the best speed, so the same commands now land in the collapse zone
(10 kg at cmd 6.0+). Fix candidates in the plan (ACS-exempt envs with instant command steps; progress reward not
normalised by the command).

## Next (each needs the user's word where it trains)

1. After training: `python train/run_all.py --stop-after chain` evaluates m300/m400/m499 (CPU, --workers 4,
   sequential), selects by WHEEL34_RULE, collects into `logs/speed6/14_wheel34/`, rebuilds TensorBoard. No training.
2. Std reduction (1000 it, GPU) = `python train/run_all.py --stop-after std` — ask first.
3. Eval + export (replaces final.pt) — ask first. Then constants / MJCF / deploy.yaml / README / invariants.

## Event log (continued)

- 23:28 the A / A75 evaluation queue was blocked: its `pgrep -f "run_all.py --skip-std"` wait matched my own waiting
  shells (their command line quotes that text). Killed the two waiter shells; the check now matches python
  processes only. The queue continues: A m300 → m400 → m499 → A75 (waits for its checkpoints).
- 23:51 A evals (`m300/m400/m499`) complete (vs `wheel34 m400`: 0/72, audit 279/307, 0 kg 5.80/5.84, 10 kg 4.56/4.17, gap 0.82):
  - `A m300`: 1/72 falls, audit 277/307 (0 bad), 0 kg 5.65/5.69, 10 kg 4.48/3.96, gap 0.60 (min 0.17).
  - `A m400`: 1/72 falls, audit 275/307 (0 bad), 0 kg 5.90/6.06, 10 kg 4.58/4.07, gap 0.61 (min 0.19).
  - `A m499`: 1/72 falls, audit 278/307 (0 bad), 0 kg 5.83/5.49, 10 kg 4.60/4.21, gap 0.68 (min 0.20).
- 00:00 `A75 m300` complete: 8/72 falls (over stability bar), audit 275/307 (0 bad), 0 kg 5.86/5.73, 10 kg 4.93/4.37, gap 0.70 (min 0.21).
- 00:15 `A75` evals complete (`m400`: 0/72, audit 277/307, 0 kg 5.88/5.72, 10 kg 4.49/3.97, gap 0.73 min 0.59; `m499`: 3/72, audit 276/307, 0 kg 5.76/5.89, 10 kg 4.83/4.31, gap 0.63 min 0.17).
- 00:25 `B2` & `B1` training complete (`B1` finished at 00:25). `B2 m300` eval complete: 4/72 falls, audit 273/307 (0 bad), 0 kg 5.79/5.62, 10 kg 4.48/4.14, gap 0.67 (min 0.21), rear knee p95 0.95/0.95 (≤ 1.0). `B2 m400` evaluating, then `B2 m499` and `B1 m300/400/499`.

- 01:02 `B2` & `B1` evals complete (all 12 branch checkpoints evaluated).
- 01:04 User requested max cap `6.5` m/s on `wheel34 m400`: re-exported `logs/speed6/14_wheel34/selected/model_400.pt` with `--vx-max 6.5` (heading hold 2.0, wheel lock, lat-acc 2.943) → root `final.pt` / `deploy.yaml` and `submission/`; updated `EXPORT_FLAGS` in `train/run_all.py`, `tests/test_heading_hold.py`, `README.md`, `CLAUDE.md`, and `submission/MODEL_CARD.md`.

## Branch screen results (2026-12-04 01:02, W = 34 rad/s damping)

| candidate | falls / 72 | audit (bad) | 10 kg cmd 6.0 / 6.5 (avg) | 0 kg cmd 6.0 / 6.5 (avg) | gap ret (min) | rear knee p95 | rear thigh p95 | stride / lift |
|---|---|---|---|---|---|---|---|---|
| **wheel34 m400 (shipped, cap 6.5)** | **0/72** | **279/307** (0) | 4.56 / 4.17 (4.36) | 5.80 / 5.84 (5.82) | **0.82** (0.75) | 1.18 / 1.11 | 0.32 / 0.31 | 3.74 / 0.30 |
| A m300 | 1/72 | 277/307 (0) | 4.48 / 3.96 (4.22) | 5.65 / 5.69 (5.67) | 0.60 (0.17) | 0.97 / 0.97 | 0.34 / 0.35 | 3.88 / 0.30 |
| A m400 | 1/72 | 275/307 (0) | 4.58 / 4.07 (4.32) | 5.90 / 6.06 (5.98) | 0.61 (0.19) | 1.34 / 1.19 | 0.32 / 0.33 | 3.88 / 0.31 |
| A m499 | 1/72 | 278/307 (0) | 4.60 / 4.21 (4.41) | 5.83 / 5.49 (5.66) | 0.68 (0.20) | 0.95 / 0.95 | 0.32 / 0.31 | 3.74 / 0.24 |
| A75 m300 | 8/72 | 275/307 (0) | 4.93 / 4.37 (4.65) | 5.86 / 5.73 (5.80) | 0.70 (0.21) | 1.00 / 1.00 | 0.34 / 0.34 | 3.59 / 0.31 |
| A75 m400 | 0/72 | 277/307 (0) | 4.49 / 3.97 (4.23) | 5.88 / 5.72 (5.80) | 0.73 (0.59) | 1.08 / 1.06 | 0.32 / 0.31 | 3.88 / 0.26 |
| A75 m499 | 3/72 | 276/307 (0) | 4.83 / 4.31 (4.57) | 5.76 / 5.89 (5.83) | 0.63 (0.17) | 1.05 / 1.02 | 0.34 / 0.34 | 4.02 / 0.38 |
| B2 m300 | 4/72 | 273/307 (0) | 4.48 / 4.14 (4.31) | 5.79 / 5.62 (5.71) | 0.67 (0.21) | 0.95 / 0.95 | 0.33 / 0.33 | 3.88 / 0.25 |
| B2 m400 | 7/72 | 280/307 (0) | 4.48 / 4.05 (4.26) | 5.72 / 5.30 (5.51) | 0.61 (0.19) | 0.94 / 0.94 | 0.32 / 0.33 | 3.74 / 0.18 |
| B2 m499 | 0/72 | 280/307 (0) | 4.57 / 4.20 (4.39) | 5.45 / 5.37 (5.41) | 0.68 (0.19) | 0.96 / 0.96 | 0.32 / 0.32 | 3.74 / 0.25 |
| B1 m300 | 0/72 | 274/307 (0) | **4.98 / 4.56 (4.77)** | 5.63 / 5.64 (5.63) | 0.64 (0.12) | 0.95 / 0.95 | 0.35 / 0.36 | 3.88 / 0.29 |
| B1 m400 | 0/72 | 275/307 (0) | 4.74 / 4.29 (4.52) | 5.78 / 5.72 (5.75) | 0.73 (0.21) | 1.07 / 1.04 | 0.34 / 0.34 | 3.88 / 0.30 |
| **B1 m499** | **0/72** | **281/307** (0) | 4.58 / 4.26 (4.42) | 5.68 / 5.23 (5.46) | 0.61 (0.15) | **0.95 / 0.95** | 0.32 / 0.32 | 3.74 / 0.21 |

Summary:
- Plan B (`knee_wall` + `thigh_legs`) successfully moved rear knee p95 below 1.0 (`0.95/0.95` in `B1 m300/m499` and `B2`), and `B1 m300` reached `4.98/4.56` m/s at 10 kg (`0/72` falls), though `audit` was `274/307` (2 below the `276` bar).
- Among checkpoints strictly passing the stability bar (`≤ 1/72` falls, `audit ≥ 276/307`, `0` bad), `B1 m499` is highest on audit (`281/307`) and slightly faster than `m400` at 10 kg (`4.42` vs `4.36`), while `wheel34 m400` remains fastest at 0 kg (`5.82` vs `5.46`) and best on gap retention (`0.82`). None of `A/A75/B2/B1` reached the `≥ 6.2` (0 kg) / `≥ 5.5` (10 kg) targets.

## PENDING WORK (updated 01:05, 2026-12-04)

All queued trainings and 72-seed branch evaluations are finished. Remaining items (ask the user before launching training, replacing `final.pt`, or committing):
1. Decide whether to keep `wheel34 m400` (current `final.pt`, cap `6.5`, `1/288` falls) or run 288-run + `--slopes` evaluation on `B1 m499` (`0/72`, `281/307`) / `B1 m300` (`0/72`, `10 kg 4.77`).
2. Action-std reduction (`< 0.3`, currently `1.595` on `wheel34 m400`): `python train/run_all.py --stop-after std` (requires user go; if `B1` is selected, wire into `train/run_all.py` CHAIN as step 15 first).
3. Final constants / MJCF / `deploy.yaml` / `tests/test_constants_consistency.py` update for 33–35 rad/s wheels + final 288-run evaluation + report/presentation PDF updates after std reduction.
4. Commit on `final_submission` only when the user asks; never push; leave `main` alone.
