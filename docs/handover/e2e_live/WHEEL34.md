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

## 2026-12-04 — REPRODUCE_X2_TO_HI7 (supersedes the wheel34 / A / B branch work above; those logs were deleted at 11:04)

Source: the other PC's `REPRODUCE_X2_TO_HI7.md`, copied to `docs/speed6/REPRODUCE_X2_TO_HI7.md`. Wheel constants already
35.0 / 38.85 / 3.01 / 0.0339 (`0913daa`, via `08f2f21`); code + m4/m5 configs verified identical to the doc.
- `train/run_all.py` CHAIN: + `16_wheel_m5_hi7` (m5 config, cap 7.0, 300 it, warm + anchor 0.25 = m5_300, keep model_299).
  Fixed checkpoints per the doc: m4_300, m5_300, hi7_299 (no re-selection). The doc's Stage 4 "Finetune" is empty, skipped.
  STD step retargeted to hi7: `branch_conv2_w35_hi7`, anneal 1000 / 1200 it, beta 0.3, cap 7.0 (NOT launched).
- `train/branches/tb_sync_final.py`: step 16 = HI7 (was robustmaxnew), so TensorBoard is one run S0 -> hi7.
- Not bit-identical to the other PC (GPU nondeterminism; the other PC trained m4/m5/hi7 before `0913daa`; the
  wheel_max_speed event is registered earlier in `speed6_cfg.py` here -> different RNG draw order).
- Tests: 331 passed, 3 failed only because final.pt / submission / robustmaxnew ref were deleted on purpose.
- 11:43 LAUNCHED (user: "Yes, launch"): `systemd-run --user --unit=xt-hi7-chain ... train/run_all.py --stop-after chain`
  (MemoryMax 40G). Logs: `logs/run_all.log`, `logs/speed6/branch_speed6_wheel_{m4,m5,m5_hi7}.train.log`.
  Warm start + anchor verified on X2 model_399; ~2.3 s/it. Stop: `systemctl --user stop xt-hi7-chain`.
- User: the std-reduction step trains up to 7.0 m/s. `STD["cap"] = 7.0` is now explicit in `run_all.py` (passed to
  `launch_conv2.sh` -> `XT_E2E_CAP`). Export clamp `EXPORT_FLAGS --vx-max` still 6.5 (separate decision).
- User 12:0x: export clamp raised to 7.0: `EXPORT_FLAGS --vx-max 7.0` (`run_all.py`), `tests/test_heading_hold.py`
  shipped-clamp assertion [7.0, 1.0, 1.5], CLAUDE.md. README still describes the old (deleted) wheel34 final.pt;
  rewrite it when the new final.pt is exported. Doc warns: hi7 at cap 7.0 exceeds 26.5 N·m sustained thigh torque
  above cmd 5.5 unless conv2/finetune fixes it -> check torque_rms_probe at 5.5-7.0 before shipping.
- 12:1x TensorBoard: `tb_sync_final.py` adds Curriculum/wheel_limit/{w_lo,w_hi,frac}, recomputed per iteration from each
  run's logged `params/env.yaml` wheel event with `wheel_band_at_step` (the env never logged them live). Server:
  `systemctl --user` unit `xt-tb-final`, port 6010, logdir `logs/tensorboard` (run `curriculum`). The chain's final
  step rebuilds it S0 -> hi7; the server reloads every 60 s.
- 12:1x Wheel era switch (user: "--from-zero must rebuild S0 -> X2 on the wheels they were trained on"):
  `XT_WHEEL_ERA` in `dhav1w_constants.py`: default `w35` = shipped values (38.85 / 35.0 / 3.01, MJCF damping 0.0339;
  the plain literals, MJCF and deploy values stay w35); `w40` = 45 / 40 / 3.44 and get_spec() sets the wheel joint
  damping to 0.03388889 (the pre-0913daa MJCF). `run_all.py` sets w40 for the pipeline and steps 08..13, w35 for 14+
  and the std step. Test: `tests/test_wheel_era.py`. Running chain unaffected (default path identical).
- 12:29 chain DONE: m4_300 (sha 7302cef0), m5_300 (dc47bc2f), hi7_299 (f9f0da2a) in `logs/speed6/14..16/selected/`; 0 falls
  in training; hi7 last it: reward 98.1, episode 822, action std 1.84. std step NOT run (user).
- 12:29 the chain's TensorBoard rebuild wrote an empty file: `tb_sync_final.py` imported `xterra_loco` from the dhav env's
  editable install (= worktree xterra_high_speed_challenge). Fixed (REPO first on sys.path, as scripts/mjlab/train.py
  does; training was unaffected). 12:52 rebuilt: one run, cumulative it 0 -> 19610, monotonic; m4 starts 18709,
  m5 19010, hi7 19311; wheel band 35 -> [33, 35] over m4 it 0-300. Server xt-tb-final restarted (port 6010).
- 13:xx Self-contained folder (user): the dhav env's editable `xterra_loco` install points at worktree
  `xterra_high_speed_challenge`; 8 scripts run as `python path/x.py` (export_deploy, deploy_audit, speed_probe,
  torque_rms_probe, play, eval_speed_sweep, eval_policy, sim2sim) loaded THAT worktree's code. Training was never
  affected (scripts/mjlab/train.py already puts this repo first). Fixed in-repo (env untouched, other worktrees use
  it): a 2-line repo-root preamble in the 27 scripts that import repo code, `tests/conftest.py`, and
  `tests/test_self_contained.py` (static rule + run-from-/tmp check + no foreign paths on the submitted path).
  Probe of all scripts from /tmp: 0 wrong. Tests 338 passed, same 3 deleted-file failures.
  Caveat: evaluations made in this folder before this fix by those 8 scripts may have used the other worktree's code.
  Off-path files that still point outside the folder are listed in delete.md section 4.

## 2026-12-04 13:08 — Fine-tune (step 17) LAUNCHED on hi7_299 (user: "start the fine tune on the hi7 model")

Suite: robustmaxnew CDCL + PBT (`fine_tune/robustmaxnew.yaml`, method `docs/speed6/robustmaxnew.md`, prior live state
`docs/handover/ROBUSTHOPE_HANDOVER.md`). Unit `xt-robustmaxnew` (MemoryMax 28G, eval_workers 8); live per-member TB
`xt-robustmaxnew-tb` :6009; curriculum TB :6010. Hub `logs/robustmaxnew/hub` (init 13:08, code 6bfc82ebecb9, git
fed0aa1 + uncommitted; the hub snapshots the code under provenance/). ~2 h 40 min / round, up to 6 rounds.
User decisions (13:0x):
- REF = `logs/speed6/16_wheel_m5_hi7/selected/model_299.pt` (sha f9f0da2a...), cap 7.0; selection probes / torque
  also at cmd 7.0 (`robustmaxnew.hi_cmds`; at 6.0 / 6.5 the score weights are unchanged).
- `limits.torque_max: ref` = hi7's own measured worst 5 s motor RMS (not 26.5): members must not be worse than hi7.
- Members continue from the checkpoint their evaluation SCORED (model_300 or model_500; `common.passed_on`), not
  always model_500 (conflict found in the suite: it scored one checkpoint and continued from another).
- Search once; `train/run_all.py` step 17 records the final winner's lineage in `fine_tune/lineage_hi7.json` (commit
  it) and reproduces it: collects the search's runs, or (--from-zero, new hi7) replays the segments
  (`fine_tune/pbt/replay.py`, now continuing from the same scored iteration). std step moved to 18_conv2 on 17.
- TensorBoard: stage 17 = the winner's segments in order, each cut at the checkpoint passed on.
- Segments scrub XT_WHEEL_ERA (always the 35 rad/s wheels).
Tests: 344 passed; 2 fail only because no final.pt is shipped. `fine_tune/tests/test_ft_score.py` was already broken
at HEAD (imports a missing train/branches/ft/ft_score.py).
After the search stops: `coordinator.py --config fine_tune/robustmaxnew.yaml final`, then
`python train/run_all.py --stop-after finetune` (records lineage, collects 17, rebuilds TensorBoard). std = user's go.
- 2026-12-04 (fork session) user: vendored Terrain.py patched to the 35 rad/s wheels everywhere it held them
  (`scripts/_actuator.py` wheel no-load 45 -> 38.85, `dhav1w.xml` wheel damping 0.03388889 -> 0.0339), recorded in
  its PINNED_COMMIT; CLAUDE.md rule updated. `terrain_headless.py`: `XT_RAMPS=10,15,20,25` adds terrain_ramps.py's
  ramp course headless. hi7_299 eval (export cap 7.0) running as `xt-hi7-eval`:
  `logs/speed6/eval/hi7_m299/run_eval.sh` (288 flat + 288 ramps + speed/torque probes at 34 rad/s incl. 7.0).
- 13:34 hi7_299 eval (35 rad/s, cap 7.0; logs/speed6/eval/hi7_m299): Terrain.py 13/288 (cruise 7, stopgo 4, steer 2;
  12 front-corner); ramps 124/288 (steer4 96/96 = drives off the 12 m wide course, cruise 12, stopgo 16); speed @34
  0 kg 5.92/6.14/6.36, 10 kg 5.56/5.43/4.46 at cmd 6.0/6.5/7.0 (10 kg collapses at 7.0); torque max 25.9 N*m.
- 13:38 user: fine-tune torque_max back to 26.5 (hi7 is 25.93). Stopped xt-robustmaxnew (r01/m0 ~1 min in), changed
  only fine_tune/robustmaxnew.yaml, re-stamped state + round-1 instruction code hash (6bfc82eb -> 812252b9, logged in
  PBT_LOG), resume.py archived r01/m0 and relaunched. REF evaluation kept (19/288 on REF's own screen, audit 267/307).
- 13:4x Step 18 (std reduction) PREPARED, not run: final recipe in STD_CONVERGENCE.md section 7 (conv2 in the start
  model's own env; checkpoint chosen among 1000/1100/1199 by the fine-tune's bounds vs the start model;
  `train/branches/select_std.py`, `run_all.std_env()`, `tests/test_run_all_std.py`).
- 13:38-13:40 another session changed `limits.torque_max` to 26.5 (hi7 measures 25.93 N*m) and relaunched the fine-tune,
  but deleted the hub without `coordinator.py init` -> xt-robustmaxnew FAILED at 13:40, nothing training. That session was
  messaged (init + launch command). It also edited third_party/xterra_ultimate_test (CLAUDE.md: never modify), which now
  fails tests/test_pipeline.py::test_terrain_ref_pinned / test_vendored_evaluator_matches_pin.
- 13:41 user: "delete all finetune logs and restart with 26.5": removed logs/robustmaxnew + logs/him_rsl_rl/mjlab/robustmaxnew,
  `coordinator.py init` (fresh hub, code 812252b9aef9), `launch_robustmaxnew.sh`. REF = hi7_299, cap 7.0, torque_max 26.5.
  (A first relaunch at 13:40 failed: init had not been run.)
- 13:41 the other session re-ran `coordinator.py init` (fresh hub, code 812252b9aef9, torque_max 26.5) and relaunched;
  xt-robustmaxnew active, REF (hi7_299) evaluation running. Its third_party/xterra_ultimate_test edits (35 rad/s wheel
  patch, recorded in PINNED_COMMIT) are user-approved; CLAUDE.md updated by it. The 2 pin tests in
  tests/test_pipeline.py still expect the old pin and need updating to the new PINNED_COMMIT.
- 14:0x tests/test_pipeline.py pin tests updated (user): PINNED_COMMIT first line = commit; the two patched vendored files must match TEAM_PATCH's sha256 (any further edit fails) and be declared in PINNED_COMMIT. Suite: 350 passed, 2 fail only for the missing shipped final.pt.
- 15:10 Fine-tune STOPPED and round 1 discarded (user: re-test model_300 vs model_500 on different seeds + the 250 N
  push test and pick the better). Round-1 hub + member runs moved to
  `logs/robustmaxnew/_discarded/round1_precheck_v1_20261204_1510/` (m0 model_300: 3/288 screen, 10 kg 4.70 @ 6.5).
  New Stage A pre-check (`fine_tune/pbt/eval_robustmaxnew.py::_run_stage_a`): model_300 vs model_500 on 144
  Terrain.py runs (seeds 200+24 and 3000+24), deploy_audit's 250 N push battery (stand_push_corner10kg,
  push_moving_1/3/5mps; failed = no-fall or push-recovery check), speed probe; pick fewest push failures, then falls,
  then speed (`choose_stage_a`; tie -> model_300). Tests in tests/test_robustmaxnew.py::TestStageAPrecheck; suite 353
  passed. Real-run check of the new pre-check on m0's archived checkpoints, then re-init + relaunch from hi7.
- 15:1x Real-run check of the new pre-check on m0 (archived): model_300 0/144 falls, 7/8 push checks (5 m/s push:
  no fall, recovery 3.06 s > 2.0 s); model_500 15/144 falls, 8/8 push. Push-first picked model_500 -> user changed the
  order: push-test FALLS, then Terrain.py falls (144), then slow push recoveries, then speed (`choose_stage_a`; a
  missing push result counts as a fall). Re-run on m0's cached results -> model_300. Tests 355 passed.
- 15:20 Fine-tune RE-LAUNCHED from hi7 with the new pre-check: fresh hub (code b043ec01b749), xt-robustmaxnew active.
- 15:3x Speed fine-tune PREPARED (user: "after robustness, fine-tune for speed from the best model; import its code into
  fine_tune_speed"; "do not affect the running training"). The speedmaxnew code never existed (only the plan, branch
  m400_finetuning 906d709, now docs/speed6/speedmaxnew.md). Built `fine_tune_speed/` = copy of fine_tune/pbt with the
  speed objective (README there). User calls: cap 7.0, F_speed at 6.0/6.5/7.0 on 34 rad/s; thigh_legs / knee_wall as
  patch 01, applied only after step 17. Wired as run_all step 18 (`FTS`); std moved to 19 (`19_conv2`, from 18);
  TensorBoard stage FTS = 18, CONV2 = 19. Running robustness hash verified unchanged (b043ec01b749).
- 15:3x Old-wheel audit (user: only S0-X2 may carry 40/45/3.44): code clean (only the XT_WHEEL_ERA=w40 branch used for
  pipeline + 08-13; wheel ACTION clip +-45 kept = policy I/O contract). README rewritten to the current state (no final.pt
  shipped yet; steps 14-19; 35 rad/s wheels; eval env XT_EVAL_WHEEL_WMAX), CLAUDE.md wheel section rewritten. Docs that
  describe the S0-X2 era keep their values. Tests 362 passed.
- 16:2x User: evaluation workers 8 -> 12, applied at the round-1 boundary (no work lost). Unit `xt-ft-workers12` runs
  `fine_tune/ops/resume_after_round.py`: touched hub/STOP (the coordinator stops by itself right after round 1 is
  decided), then sets eval_workers 12 in fine_tune/robustmaxnew.yaml, re-syncs state.json code_hash (old -> new in
  PBT_LOG.md and hub/provenance/config_changes.json), sets round 2 and relaunches. Only `eval_workers` may change this
  way (evaluation parallelism; results are deterministic per seed). Load: 12 eval workers + 1 GPU training <= 14.
- 16:3x BUG FIXED: parallel evaluations regenerate xmls/scene_flat.xml with an in-place write; a reader could see an
  EMPTY file -> deploy_audit scenario crash ("ParseXML: empty file"). Hit: r01/m0 model_300 push_moving_3mps (counted
  as a push "fall" by the pre-check; the choice was unaffected: model_500 9/144 vs model_300 13/144 falls), and run B's
  hi7 audit (onset_step_2mps -> 245/284). `scripts/_scene_builder.write_scene` is now atomic (temp + os.replace, skip
  if unchanged); 8 parallel writers x 200: 0 empty reads. Not in the search's code hash (run unaffected).
- 16:31 r01/m0 pre-check: model_500 chosen (9/144 falls; pushes: 0 falls, 5 m/s recovery 3.1 s) over model_300
  (13/144; 5 m/s recovery never within the window, 3 m/s crashed by the bug above).
- 19:31 ROUND 1 DECIDED (logs/robustmaxnew/hub/reports/round_01.md): every member vetoed (screen-falls cap 5/288 among
  others) -> soft recovery: all 5 round-2 members exploit r01/m1 (G1 1.4; model_300; R +30.4, F_speed +6.8, falls 10/12,
  torque 25.94, all pushes pass). Then the planned STOP -> eval_workers 12 (hash b043ec01b749 -> 7e8df1078351).
- 19:31 relaunch CRASHED at round 2 instructions: robustmaxnew decisions name parents by archive id rRR/mM, the
  coordinator looked them up as member names (pre-existing suite bug, never reached before). Fixed in
  fine_tune/pbt/coordinator.py and fine_tune_speed/pbt/coordinator.py (archive ids -> archive.parent_entry); hash
  7e8df1078351 -> f8f2d9462b4d recorded in hub/provenance/config_changes.json; relaunched 19:32:46. Round 2 parents =
  rounds/r01/m1/out/model_300.pt (the scored checkpoint), sha checked. A 19:32:20 log line came from my offline test on a
  hard-linked hub copy (noted in PBT_LOG.md).
- 23:0x SHIPPED r01/m1 model_300 as final.pt (user: "generate export of submission for r1m1 according to latest
  submission instructions ... push to the branch, then put that commit on main"). Guidelines: main's
  "xTerra Endterm Submission Guidelines.pdf". Lineage fine_tune/lineage_hi7.json (decision text inside);
  `train/run_all.py --ship 17_finetune` (new) collects step 17 (logs/speed6/17_finetune incl. its search eval),
  writes logs/eval/EVALUATION.md (std now read from the checkpoint: 1.852), exports (wheel lock -> heading hold 2.0 ->
  clamp -1.5..7.0 -> actor), copies to the root and submission/. final.pt sha 145137e03ebc. Tests 364 passed.
  NOT std-reduced (organisers asked < 0.3 on Discord 30 Nov). xt-compare-w (W 33/35 comparison) stopped for this.
- 23:2x User: main reset to 5001d21 (hi75_300 export) by force-with-lease (removed 08f8387, the r01/m1 export on top of
  main). final_submission keeps d0a9705 (r01/m1 final.pt). The final 4-model evaluation (xt-final-eval) was stopped at
  the user's request before any result.

## 2026-12-04 23:55 — REWIND to hi7, build hi75 (user, REPRODUCE_X2_TO_HI7(1).md stage 4)
- Fine-tune logs moved to `logs/_discarded/finetune_20261204/` (README there): robustmaxnew hub (rounds 1-2), former
  step 17 (r01/m1), its logs/eval, lineage, final / quick / W-comparison evaluations, member raw runs.
- `train/run_all.py` CHAIN + step 17 `17_wheel_m5_hi75`: speed6_wheel_m5.yaml, cap 7.5, 500 it, warm + KL anchor 0.25 =
  hi7_299 at every command, seed 42, keeps model_300 (hi75_300, the doc's selection). Later steps renumbered:
  18_finetune, 19_speedtune, 20_conv2 (--ship 18_finetune / 19_speedtune); TensorBoard HI75 = stage 17.
- 23:59 LAUNCHED: unit xt-hi75-chain (`run_all.py --stop-after chain`); log logs/speed6/branch_speed6_wheel_m5_hi75.train.log.
  Verified: warm start + anchor = hi7_299, beta 0.25, lin_vel_x [-1.5, 7.5], x_band_floor 7.5, wheels 38.85 no-load.
- Root final.pt / deploy.yaml / submission/ still hold the r01/m1 export (final_submission d0a9705) until hi75 is exported.
- 00:20 hi75 DONE (500 it, 23:59-00:20): hi75_300 = logs/speed6/17_wheel_m5_hi75/selected/model_300.pt (sha 02f40d16d3cc);
  at it 300: reward 91.1, episode 832, 0 training falls, std 1.87, commands to 7.5. TensorBoard rebuilt: one run,
  cumulative 0 -> 19911, monotonic; hi7 19311-19610, hi75 19611-19911 (cut at 300); wheel band [33, 35] throughout.
  Not exported (user: "not yet"); nothing committed for the rewind yet.

## 2026-12-05 00:57 — robusthope fine-tune on hi75_300 (step 18) LAUNCHED (user: "run the robusthope finetuning on the hi75")
User calls: cap 7.5 (hi75's own; speed / torque still scored at cmd 6.0 / 6.5 / 7.0), torque_max 26.5 N*m (hardware
bound; hi75 measured 27.6-29.9 on the other PC), stop rule: "every member vetoed twice" stops only WITHOUT progress
(best F - P_pen of the last two all-vetoed rounds must rise by early_stop.min_gain 0.5; `coordinator.round_progress`,
both suites; test tests/test_pbt_protocol.py::TestStopOnlyWithoutProgress). fine_tune/robustmaxnew.yaml ref =
logs/speed6/17_wheel_m5_hi75/selected/model_300.pt (sha 02f40d16d3cc), iter 300. Fresh hub (code 461f3e2479c5),
eval_workers 12, pre-check (push falls -> 144-run falls -> slow recoveries -> speed), members continue from the scored
checkpoint. Unit xt-robustmaxnew; live TB :6009. Tests 365 passed. ~3 h per round, up to 6 rounds.
- 02:3x Speed fine-tune REMOVED (user): fine_tune_speed/, configs/branches/speed6_speedmaxnew.yaml,
  tests/test_speedmaxnew.py, docs/speed6/speedmaxnew.md, run_all FTS / step_speedtune / --ship 19_speedtune, TensorBoard
  FTS stage. std step is now 19 (19_conv2, from 18_finetune). README / CLAUDE.md updated. Tests 358 passed; running
  fine-tune hash unchanged (one comment in fine_tune/pbt/coordinator.py still mentions speedmaxnew: hashed, left alone).
- Unit xt-after-search (fine_tune/ops/after_search.sh): waits for the search to stop, runs `coordinator.py final`; if it
  names a winner -> `run_all.py --stop-after finetune` (lineage, logs/speed6/18_finetune, TensorBoard) and stops; if
  no member passed every limit -> stops and waits for the user's pick (user: "ask me then"). Log:
  logs/robustmaxnew/after_search.log. No std step, export or commit afterwards.
- 02:4x User: "trained to 7.5 m/s, check up till here". Report-only probe at cmd 7.5 (34 rad/s): hi75 0 kg 6.76 /
  10 kg 4.28 m/s; r1m0 6.70 / 4.10; r1m1 5.05 / 3.76 (logs/robustmaxnew/check_7p5/). Permanent change at the round-1
  boundary: unit xt-ft-cmd75 (fine_tune/ops/boundary_cmd75.py) STOPs after round 1, applies
  fine_tune/ops/cmd75_evaluator.patch (evaluator probes speed 33/34/35 rad/s and sustained torque also at cmd 7.5 when
  cap >= 7.5; robustmaxnew.hi_cmds adds 7.5 when every compared probe has it, F_speed weights spread evenly), probes
  REF hi75 at 7.5 and merges it into ref/metrics.json (torque bound = worst over all commands), re-syncs the hash
  (provenance), relaunches round 2 and re-arms xt-after-search (paused meanwhile so the boundary STOP does not trigger it).
- 02:58 RESTART (user: restart with 7.5 checks from round 1): stopped xt-ft-cmd75 + the run; round 1 (judged to cmd 7.0)
  moved to logs/_discarded/finetune_hi75_r1_cmd70_20261205/ (README there). fine_tune/ops/cmd75_evaluator.patch applied
  to fine_tune/pbt (eval probes speed 33/34/35 + torque at cmd 7.5 when cap >= 7.5; hi_cmds / F_speed include 7.5);
  tests (test_speed_score_adds_cmd75_when_probed, test_evaluator_probes_up_to_the_cap); 360 passed. Fresh hub
  (code e04eb022055d), REF hi75_300 cap 7.5, xt-robustmaxnew launched 02:58; xt-after-search re-armed.
  fine_tune/ops/boundary_cmd75.py is no longer needed (kept as the record of the planned boundary path).

- 2026-12-05 14:01-16:54 **action-std reduction test on hi75_300** (user: test which method works; not on the curriculum):
  conv2 two arms, beta 3.0 (b3) and 0.3 (b03), 1200 it, std 1.874 -> 0.25 (`train/branches/launch_actionreduction.sh`).
  Battery vs hi75 (`train/branches/eval_actionreduction.py`, 576 Terrain.py runs + speed probe + organiser step
  commands + audit + slopes + torque): falls hi75 76, b3_m1000 82, b3_m1199 88, b03_m1000 91, b03_m1199 73 (only
  passer). 462-scenario hw-readiness suite (branch feat/hw-readiness-eval-viewer) on hi75, b3_m1000, b03_m1199
  and the Lim_33-35 submission (b03_m1000 run stopped by the user): all SAFETY_FAIL; b3_m1000 closest to hi75; b03_m1199 adds 25 deg downhill
  braking falls with trunk-thigh impacts; Lim_33-35 fails ramps with hip-calf impacts. Results: logs/actionreduction/,
  logs/hw_eval_20261205/. Committed on final_submission from a clean worktree (xterra_final_submission was switched to
  fine_tune_merged by another session). Nothing exported.
  Submission candidates (user 18:50): `sub_metA/` = method A b3_m1000, `sub_metB/` = method B b03_m1199 (final.pt,
  deploy.yaml, agent.yaml, final_weights.pt, MODEL_CARD.md; exports = the evaluated ones, hashes checked). The root
  final.pt / submission/ are unchanged.
