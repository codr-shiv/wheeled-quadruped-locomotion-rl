# Wheel top speed 33–35 rad/s (wheel34) — live state

Organisers, 2026-12-03 (Discord): actual (not no-load) max wheel speed now varies between 33 and 35 rad/s;
"should only take 500 iterations or so ... decrease the max speed of the wheel per iteration by some amount".

## Path (one end-to-end run, `train/run_all.py`)

S0 → … → S4V (m3000) → S5A → S5P → S6 → S7 → S8 → SX (m399) → **14_wheel34** (checkpoint by
WHEEL34_RULE) → **15_wheel34_std** (action-std reduction) → evaluation on 34 rad/s wheels → export → one
continuous TensorBoard run (`train/branches/tb_sync_final.py`, Pipeline/stage 14 = wheel34, 15 = its std
reduction). Everything after SX m399 on the old 40 rad/s wheels (`14_x2_std`, `logs/eval`, `logs/tensorboard`,
`logs/run_all.log`) was deleted (user, 2026-12-03): the path restarts after SX m399 with new logs.

## What wheel34 does

- `configs/branches/speed6_wheel34.yaml` = SX's `SX.yaml` + `speed6.wheel_limit`
  {start 40, band [32.5, 35.5], anneal_iters 300, p_vnl 0.5}. 500 it, warm start SX m399, KL anchor 0.2 to SX at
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

## Baseline: SX m399 on 34 rad/s wheels (`logs/speed6/eval_wheel34/SX_m399/`)

| | cmd 5.5 / 6.0 / 6.5 / 7.0, 0 kg | 10 kg | Terrain.py 72 |
|---|---|---|---|
| SX @ 40 (shipped) | 5.69 / 6.11 / 6.42 / 6.66 | 5.54 / 5.79 / 5.82 / 5.34 | — |
| SX @ 34 damping | 5.74 / 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 | 1/72, cruise 2.71 m/s |
| SX @ 34 vnl | 5.75 / 5.93 / 5.84 / 5.20 | 5.12 / 4.31 / 3.96 / 3.66 | — |

(identical to the friend's report's SX @ 34: the evaluation hook is right.)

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
  (sha 1dfef01fad6d); collected; TensorBoard rebuilt (`logs/tensorboard/curriculum`, SX → W34 cut at 400).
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

- 23:2x plan rewritten for m400 + the user's goal (higher speed on slow wheels, stability of SX m399 @ 40 rad/s =
  5/288, audit 276/307). m400 @ 34: 0 kg 5.80/5.84/5.32, 10 kg 5.15/4.56/4.17/3.90 (cmd 5.5/6.0/6.5/7.0); 0/72;
  audit 279/307; gap probe retained 0.82. Main lever found: rear stroke is knee-led (knee at 1.15 of its wall, thigh
  0.32) and the stroke did not speed up for the slower wheels (≈3.0 m/s on both) → branch B (rear-thigh sweep,
  sweep-match reward).

- 23:22 final evaluation + export done (`run_all --skip-std --stop-after export`): **final.pt = wheel34 m400**
  (sha 3d726b170db3; heading hold 2.0, clamp 7.0); on 34 rad/s: Terrain.py **1/288** (SX @ 40: 5/288), slopes 0/120,
  audit 279/307, 0 self-contacts, pushes all recovered, worst thigh 5 s RMS 25.7 N·m, std 1.595.
  `logs/eval/EVALUATION.md` rewritten; TensorBoard rebuilt (SX → W34 m400).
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
| SX @ 34 | 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 |
| m300 @ 34 | 5.72 / 5.91 / 5.68 | 5.21 / 5.13 / 4.43 / 3.94 |
| m300 @ 33 | 5.71 / 5.73 / – | – / 4.75 / 4.09 / – |
| m300 @ 35 | 5.74 / 5.98 / – | – / 5.35 / 4.91 / – |

vnl plant = damping plant within 0.03 m/s (wheel power 240 W vs 500 W: the damping model dissipates b·w² in the joint).

## Key finding: speed collapses when the command is far above what the robot can reach

Across SX @ 40 / @ 34 and m300 @ 33 / 34 / 35 (32 probe points): when cmd − (best speed reached at any command) ≤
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

## 2026-12-04 — REPRODUCE_SX_TO_S75 (supersedes the wheel34 / A / B branch work above; those logs were deleted at 11:04)

Source: the other PC's `REPRODUCE_SX_TO_S75.md`, copied to `docs/speed6/REPRODUCE_SX_TO_S75.md`. Wheel constants already
35.0 / 38.85 / 3.01 / 0.0339 (`0913daa`, via `08f2f21`); code + SW1/m5 configs verified identical to the doc.
- `train/run_all.py` CHAIN: + `16_S70` (SW2 config, cap 7.0, 300 it, warm + anchor 0.25 = SW2_300, keep model_299).
  Fixed checkpoints per the doc: SW1_300, SW2_300, S70_299 (no re-selection). The doc's Stage 4 "Finetune" is empty, skipped.
  STD step retargeted to S70: `branch_conv2_w35_hi7`, anneal 1000 / 1200 it, beta 0.3, cap 7.0 (NOT launched).
- `train/branches/tb_sync_final.py`: step 16 = S70 (was robustmaxnew), so TensorBoard is one run S0 -> S70.
- Not bit-identical to the other PC (GPU nondeterminism; the other PC trained SW1/m5/S70 before `0913daa`; the
  wheel_max_speed event is registered earlier in `speed6_cfg.py` here -> different RNG draw order).
- Tests: 331 passed, 3 failed only because final.pt / submission / robustmaxnew ref were deleted on purpose.
- 11:43 LAUNCHED (user: "Yes, launch"): `systemd-run --user --unit=xt-S70-chain ... train/run_all.py --stop-after chain`
  (MemoryMax 40G). Logs: `logs/run_all.log`, `logs/speed6/branch_speed6_wheel_{SW1,SW2,SW2_S70}.train.log`.
  Warm start + anchor verified on SX model_399; ~2.3 s/it. Stop: `systemctl --user stop xt-S70-chain`.
- User: the std-reduction step trains up to 7.0 m/s. `STD["cap"] = 7.0` is now explicit in `run_all.py` (passed to
  `launch_conv2.sh` -> `XT_E2E_CAP`). Export clamp `EXPORT_FLAGS --vx-max` still 6.5 (separate decision).
- User 12:0x: export clamp raised to 7.0: `EXPORT_FLAGS --vx-max 7.0` (`run_all.py`), `tests/test_heading_hold.py`
  shipped-clamp assertion [7.0, 1.0, 1.5], CLAUDE.md. README still describes the old (deleted) wheel34 final.pt;
  rewrite it when the new final.pt is exported. Doc warns: S70 at cap 7.0 exceeds 26.5 N·m sustained thigh torque
  above cmd 5.5 unless conv2/finetune fixes it -> check torque_rms_probe at 5.5-7.0 before shipping.
- 12:1x TensorBoard: `tb_sync_final.py` adds Curriculum/wheel_limit/{w_lo,w_hi,frac}, recomputed per iteration from each
  run's logged `params/env.yaml` wheel event with `wheel_band_at_step` (the env never logged them live). Server:
  `systemctl --user` unit `xt-tb-final`, port 6010, logdir `logs/tensorboard` (run `curriculum`). The chain's final
  step rebuilds it S0 -> S70; the server reloads every 60 s.
- 12:1x Wheel era switch (user: "--from-zero must rebuild S0 -> SX on the wheels they were trained on"):
  `XT_WHEEL_ERA` in `dhav1w_constants.py`: default `w35` = shipped values (38.85 / 35.0 / 3.01, MJCF damping 0.0339;
  the plain literals, MJCF and deploy values stay w35); `w40` = 45 / 40 / 3.44 and get_spec() sets the wheel joint
  damping to 0.03388889 (the pre-0913daa MJCF). `run_all.py` sets w40 for the pipeline and steps 08..13, w35 for 14+
  and the std step. Test: `tests/test_wheel_era.py`. Running chain unaffected (default path identical).
- 12:29 chain DONE: SW1_300 (sha 7302cef0), SW2_300 (dc47bc2f), S70_299 (f9f0da2a) in `logs/speed6/14..16/selected/`; 0 falls
  in training; S70 last it: reward 98.1, episode 822, action std 1.84. std step NOT run (user).
- 12:29 the chain's TensorBoard rebuild wrote an empty file: `tb_sync_final.py` imported `xterra_loco` from the dhav env's
  editable install (= worktree xterra_high_speed_challenge). Fixed (REPO first on sys.path, as scripts/mjlab/train.py
  does; training was unaffected). 12:52 rebuilt: one run, cumulative it 0 -> 19610, monotonic; SW1 starts 18709,
  SW2 19010, S70 19311; wheel band 35 -> [33, 35] over SW1 it 0-300. Server xt-tb-final restarted (port 6010).
- 13:xx Self-contained folder (user): the dhav env's editable `xterra_loco` install points at worktree
  `xterra_high_speed_challenge`; 8 scripts run as `python path/x.py` (export_deploy, deploy_audit, speed_probe,
  torque_rms_probe, play, eval_speed_sweep, eval_policy, sim2sim) loaded THAT worktree's code. Training was never
  affected (scripts/mjlab/train.py already puts this repo first). Fixed in-repo (env untouched, other worktrees use
  it): a 2-line repo-root preamble in the 27 scripts that import repo code, `tests/conftest.py`, and
  `tests/test_self_contained.py` (static rule + run-from-/tmp check + no foreign paths on the submitted path).
  Probe of all scripts from /tmp: 0 wrong. Tests 338 passed, same 3 deleted-file failures.
  Caveat: evaluations made in this folder before this fix by those 8 scripts may have used the other worktree's code.
  Off-path files that still point outside the folder are listed in delete.md section 4.

## 2026-12-04 13:08 — Fine-tune (step 17) LAUNCHED on S70_299 (user: "start the fine tune on the S70 model")

Suite: robustmaxnew CDCL + PBT (`fine_tune/robustmaxnew.yaml`, method `docs/speed6/robustmaxnew.md`, prior live state
`docs/handover/ROBUSTHOPE_HANDOVER.md`). Unit `xt-robustmaxnew` (MemoryMax 28G, eval_workers 8); live per-member TB
`xt-robustmaxnew-tb` :6009; curriculum TB :6010. Hub `logs/robustmaxnew/hub` (init 13:08, code 6bfc82ebecb9, git
fed0aa1 + uncommitted; the hub snapshots the code under provenance/). ~2 h 40 min / round, up to 6 rounds.
User decisions (13:0x):
- REF = `logs/speed6/16_S70/selected/model_299.pt` (sha f9f0da2a...), cap 7.0; selection probes / torque
  also at cmd 7.0 (`robustmaxnew.hi_cmds`; at 6.0 / 6.5 the score weights are unchanged).
- `limits.torque_max: ref` = S70's own measured worst 5 s motor RMS (not 26.5): members must not be worse than S70.
- Members continue from the checkpoint their evaluation SCORED (model_300 or model_500; `common.passed_on`), not
  always model_500 (conflict found in the suite: it scored one checkpoint and continued from another).
- Search once; `train/run_all.py` step 17 records the final winner's lineage in `fine_tune/lineage_hi7.json` (commit
  it) and reproduces it: collects the search's runs, or (--from-zero, new S70) replays the segments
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
  ramp course headless. S70_299 eval (export cap 7.0) running as `xt-S70-eval`:
  `logs/speed6/eval/S70_m299/run_eval.sh` (288 flat + 288 ramps + speed/torque probes at 34 rad/s incl. 7.0).
- 13:34 S70_299 eval (35 rad/s, cap 7.0; logs/speed6/eval/S70_m299): Terrain.py 13/288 (cruise 7, stopgo 4, steer 2;
  12 front-corner); ramps 124/288 (steer4 96/96 = drives off the 12 m wide course, cruise 12, stopgo 16); speed @34
  0 kg 5.92/6.14/6.36, 10 kg 5.56/5.43/4.46 at cmd 6.0/6.5/7.0 (10 kg collapses at 7.0); torque max 25.9 N*m.
- 13:38 user: fine-tune torque_max back to 26.5 (S70 is 25.93). Stopped xt-robustmaxnew (r01/m0 ~1 min in), changed
  only fine_tune/robustmaxnew.yaml, re-stamped state + round-1 instruction code hash (6bfc82eb -> 812252b9, logged in
  PBT_LOG), resume.py archived r01/m0 and relaunched. REF evaluation kept (19/288 on REF's own screen, audit 267/307).
- 13:4x Step 18 (std reduction) PREPARED, not run: final recipe in STD_CONVERGENCE.md section 7 (conv2 in the start
  model's own env; checkpoint chosen among 1000/1100/1199 by the fine-tune's bounds vs the start model;
  `train/branches/select_std.py`, `run_all.std_env()`, `tests/test_run_all_std.py`).
- 13:38-13:40 another session changed `limits.torque_max` to 26.5 (S70 measures 25.93 N*m) and relaunched the fine-tune,
  but deleted the hub without `coordinator.py init` -> xt-robustmaxnew FAILED at 13:40, nothing training. That session was
  messaged (init + launch command). It also edited third_party/xterra_ultimate_test (CLAUDE.md: never modify), which now
  fails tests/test_pipeline.py::test_terrain_ref_pinned / test_vendored_evaluator_matches_pin.
- 13:41 user: "delete all finetune logs and restart with 26.5": removed logs/robustmaxnew + logs/him_rsl_rl/mjlab/robustmaxnew,
  `coordinator.py init` (fresh hub, code 812252b9aef9), `launch_robustmaxnew.sh`. REF = S70_299, cap 7.0, torque_max 26.5.
  (A first relaunch at 13:40 failed: init had not been run.)
- 13:41 the other session re-ran `coordinator.py init` (fresh hub, code 812252b9aef9, torque_max 26.5) and relaunched;
  xt-robustmaxnew active, REF (S70_299) evaluation running. Its third_party/xterra_ultimate_test edits (35 rad/s wheel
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
  passed. Real-run check of the new pre-check on m0's archived checkpoints, then re-init + relaunch from S70.
- 15:1x Real-run check of the new pre-check on m0 (archived): model_300 0/144 falls, 7/8 push checks (5 m/s push:
  no fall, recovery 3.06 s > 2.0 s); model_500 15/144 falls, 8/8 push. Push-first picked model_500 -> user changed the
  order: push-test FALLS, then Terrain.py falls (144), then slow push recoveries, then speed (`choose_stage_a`; a
  missing push result counts as a fall). Re-run on m0's cached results -> model_300. Tests 355 passed.
- 15:20 Fine-tune RE-LAUNCHED from S70 with the new pre-check: fresh hub (code b043ec01b749), xt-robustmaxnew active.
- 15:3x Speed fine-tune PREPARED (user: "after robustness, fine-tune for speed from the best model; import its code into
  fine_tune_speed"; "do not affect the running training"). The speedmaxnew code never existed (only the plan, branch
  m400_finetuning 906d709, now docs/speed6/speedmaxnew.md). Built `fine_tune_speed/` = copy of fine_tune/pbt with the
  speed objective (README there). User calls: cap 7.0, F_speed at 6.0/6.5/7.0 on 34 rad/s; thigh_legs / knee_wall as
  patch 01, applied only after step 17. Wired as run_all step 18 (`FTS`); std moved to 19 (`19_conv2`, from 18);
  TensorBoard stage FTS = 18, CONV2 = 19. Running robustness hash verified unchanged (b043ec01b749).
- 15:3x Old-wheel audit (user: only S0-SX may carry 40/45/3.44): code clean (only the XT_WHEEL_ERA=w40 branch used for
  pipeline + 08-13; wheel ACTION clip +-45 kept = policy I/O contract). README rewritten to the current state (no final.pt
  shipped yet; steps 14-19; 35 rad/s wheels; eval env XT_EVAL_WHEEL_WMAX), CLAUDE.md wheel section rewritten. Docs that
  describe the S0-SX era keep their values. Tests 362 passed.
- 16:2x User: evaluation workers 8 -> 12, applied at the round-1 boundary (no work lost). Unit `xt-ft-workers12` runs
  `fine_tune/ops/resume_after_round.py`: touched hub/STOP (the coordinator stops by itself right after round 1 is
  decided), then sets eval_workers 12 in fine_tune/robustmaxnew.yaml, re-syncs state.json code_hash (old -> new in
  PBT_LOG.md and hub/provenance/config_changes.json), sets round 2 and relaunches. Only `eval_workers` may change this
  way (evaluation parallelism; results are deterministic per seed). Load: 12 eval workers + 1 GPU training <= 14.
- 16:3x BUG FIXED: parallel evaluations regenerate xmls/scene_flat.xml with an in-place write; a reader could see an
  EMPTY file -> deploy_audit scenario crash ("ParseXML: empty file"). Hit: r01/m0 model_300 push_moving_3mps (counted
  as a push "fall" by the pre-check; the choice was unaffected: model_500 9/144 vs model_300 13/144 falls), and run B's
  S70 audit (onset_step_2mps -> 245/284). `scripts/_scene_builder.write_scene` is now atomic (temp + os.replace, skip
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
- 23:2x User: main reset to 5001d21 (S75_300 export) by force-with-lease (removed 08f8387, the r01/m1 export on top of
  main). final_submission keeps d0a9705 (r01/m1 final.pt). The final 4-model evaluation (xt-final-eval) was stopped at
  the user's request before any result.

## 2026-12-04 23:55 — REWIND to S70, build S75 (user, REPRODUCE_SX_TO_S75(1).md stage 4)
- Fine-tune logs moved to `logs/_discarded/finetune_20261204/` (README there): robustmaxnew hub (rounds 1-2), former
  step 17 (r01/m1), its logs/eval, lineage, final / quick / W-comparison evaluations, member raw runs.
- `train/run_all.py` CHAIN + step 17 `17_S75`: SW2.yaml, cap 7.5, 500 it, warm + KL anchor 0.25 =
  S70_299 at every command, seed 42, keeps model_300 (S75_300, the doc's selection). Later steps renumbered:
  18_finetune, 19_speedtune, 20_conv2 (--ship 18_finetune / 19_speedtune); TensorBoard S75 = stage 17.
- 23:59 LAUNCHED: unit xt-S75-chain (`run_all.py --stop-after chain`); log logs/speed6/S75.train.log.
  Verified: warm start + anchor = S70_299, beta 0.25, lin_vel_x [-1.5, 7.5], x_band_floor 7.5, wheels 38.85 no-load.
- Root final.pt / deploy.yaml / submission/ still hold the r01/m1 export (final_submission d0a9705) until S75 is exported.
- 00:20 S75 DONE (500 it, 23:59-00:20): S75_300 = logs/speed6/17_S75/selected/model_300.pt (sha 02f40d16d3cc);
  at it 300: reward 91.1, episode 832, 0 training falls, std 1.87, commands to 7.5. TensorBoard rebuilt: one run,
  cumulative 0 -> 19911, monotonic; S70 19311-19610, S75 19611-19911 (cut at 300); wheel band [33, 35] throughout.
  Not exported (user: "not yet"); nothing committed for the rewind yet.

## 2026-12-05 00:57 — robusthope fine-tune on S75_300 (step 18) LAUNCHED (user: "run the robusthope finetuning on the S75")
User calls: cap 7.5 (S75's own; speed / torque still scored at cmd 6.0 / 6.5 / 7.0), torque_max 26.5 N*m (hardware
bound; S75 measured 27.6-29.9 on the other PC), stop rule: "every member vetoed twice" stops only WITHOUT progress
(best F - P_pen of the last two all-vetoed rounds must rise by early_stop.min_gain 0.5; `coordinator.round_progress`,
both suites; test tests/test_pbt_protocol.py::TestStopOnlyWithoutProgress). fine_tune/robustmaxnew.yaml ref =
logs/speed6/17_S75/selected/model_300.pt (sha 02f40d16d3cc), iter 300. Fresh hub (code 461f3e2479c5),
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
- 02:4x User: "trained to 7.5 m/s, check up till here". Report-only probe at cmd 7.5 (34 rad/s): S75 0 kg 6.76 /
  10 kg 4.28 m/s; r1m0 6.70 / 4.10; r1m1 5.05 / 3.76 (logs/robustmaxnew/check_7p5/). Permanent change at the round-1
  boundary: unit xt-ft-cmd75 (fine_tune/ops/boundary_cmd75.py) STOPs after round 1, applies
  fine_tune/ops/cmd75_evaluator.patch (evaluator probes speed 33/34/35 rad/s and sustained torque also at cmd 7.5 when
  cap >= 7.5; robustmaxnew.hi_cmds adds 7.5 when every compared probe has it, F_speed weights spread evenly), probes
  REF S75 at 7.5 and merges it into ref/metrics.json (torque bound = worst over all commands), re-syncs the hash
  (provenance), relaunches round 2 and re-arms xt-after-search (paused meanwhile so the boundary STOP does not trigger it).
- 02:58 RESTART (user: restart with 7.5 checks from round 1): stopped xt-ft-cmd75 + the run; round 1 (judged to cmd 7.0)
  moved to logs/_discarded/finetune_hi75_r1_cmd70_20261205/ (README there). fine_tune/ops/cmd75_evaluator.patch applied
  to fine_tune/pbt (eval probes speed 33/34/35 + torque at cmd 7.5 when cap >= 7.5; hi_cmds / F_speed include 7.5);
  tests (test_speed_score_adds_cmd75_when_probed, test_evaluator_probes_up_to_the_cap); 360 passed. Fresh hub
  (code e04eb022055d), REF S75_300 cap 7.5, xt-robustmaxnew launched 02:58; xt-after-search re-armed.
  fine_tune/ops/boundary_cmd75.py is no longer needed (kept as the record of the planned boundary path).

- 2026-12-05 10:55 (user): robusthope fine-tune on S75 — **leave the fall caps (5 screen / 6 fresh) unchanged; the user picks the
  model at the end**. No config change between rounds. Status: r01, r02 decided with no winner (all vetoed; progress P_pen 49.5 -> 27.1);
  round 3 from r02/m1. Best so far r02/m1 model_300: falls 9/288 screen, 4/288 fresh (S75 38/33), 144-gate 3, push tests pass,
  audit 266 (S75 275), torque 28.26 N*m (limit 26.5), W34 0 kg 6.34/6.59/6.63/6.45, 10 kg 5.73/5.24/4.72/4.48 (cmd 6/6.5/7/7.5).
  When the search stops without a winner, after_search.sh stops; report candidates and wait for the user's pick.

- 2026-12-05 11:02 (user, this session: "Yes, apply them" — supersedes the 10:55 entry above): **new limits from round 4**.
  S75 itself exceeds 26.5 N*m at cmd >= 6.5 (worst 5 s RMS 26.5 / 27.9 / 28.5 at 6.5 / 7.0 / 7.5), screen cap 5 is
  unreachable (S75 38, best member 9), and every robust member loses 0.5-0.9 m/s at 10 kg. New: fall_cap 12, fresh_cap 12,
  torque_max ref (= S75 28.51), speed_34_tol_10kg 0.30, speed_33_tol_10kg 0.35 (0 kg tolerances, audit, push, gap, ww,
  slopes unchanged). Code: robustmaxnew.speed_tol (per-payload tolerance) + test; all in fine_tune/ops/limits_r3.patch
  (361 passed on a patched worktree; re-decision of round 2 on a hub copy gives the same actions as the live round 2).
  Unit xt-boundary-limits (fine_tune/ops/boundary_limits_r3.py --after-round 3): stopped xt-after-search, touched STOP;
  after round 3 is decided (old limits) it applies the patch, RE-DECIDES round 3 under the new limits (old files kept as
  decision_limits_r1-3.json / round_03_limits_r1-3.md), re-syncs the code hash (provenance/config_changes.json),
  resumes round 4 and re-arms xt-after-search. Under the new limits no member of rounds 1-3 passes yet (r02/m1:
  audit 266, ww_fall_after 2, W34 10 kg 5.05 < 5.08, W33 0 kg 6.32 < 6.36; P_pen 7.5).

## 2026-12-05 ~12:40 — side run: r2m1 ramp + re-acceleration fine-tune (user request), separate worktree
- Worktree `../xterra_r2m1_ramps` (branch `r2m1_ramps`); nothing in this repo / the running search is touched.
- Warm start + KL anchor (β 0.15) = r2m1 (`rounds/r02/m1/out/model_300.pt`), r2m1's own segment config + `ramp_ft`:
  real pyramid ramps up/down 0–25° (2 new columns, share 0.3), `slow_kick` (cmd > 4 m/s: speed cut to 0.3–2 m/s,
  every 4–8 s, p 0.3), `stall_penalty` (−2 when < 50 % of cmd for > 1 s). 500 it, 4096 envs, seed 4242,
  unit `xt-r2m1-ramps` (MemoryMax 16G). ~5.5 s/it with the search running (~45 min). Not evaluated yet.
- 2026-12-05 ~14:00 ramp-run check (2 workers, terrain_headless, W34, T 40 s, seeds 700+; files
  `../xterra_r2m1_ramps/fine_tune/r2m1_ramps/eval/`). Falls (ramps 12 runs + flat 12 runs): r2m1 0, ramp m300 0,
  ramp m499 6. Mean speed on flat obstacles cmd 5.5: r2m1 1.14 / m300 1.96 / m499 2.73 m/s (stop-go 1.21 / 1.78 / 2.14):
  the ramp models stall less but trip more (m499 23 trips vs r2m1 2). full9 scenario gave negative mean speed for the ramp
  models (not a usable high-speed-downhill test). Candidate: ramp m300; needs the 288 screen. Nothing shipped.
- 13:29 round 3 decided (old limits): no winner; the search's own stop rule fired ("every member vetoed in rounds
  [1, 2, 3], no progress: best F - P_pen 189.53 (r02/m1) -> 119.88"). 13:30 xt-boundary-limits applied
  limits_r3.patch (code hash e04eb022055d -> 0243b227876f), re-decided round 3 under the new limits (still no winner;
  best r03/m0 P_pen 15.2) and re-checked the stop rule: still fires (189.53 -> 140.6; r02/m1 under the new limits would
  be 209), so the search STAYS STOPPED after 3 rounds; xt-after-search re-armed and runs `coordinator.py final` (no
  round best -> only REF; no winner) and then waits for the user's pick (user: "ask me then"). Best candidates:
  r02/m1 (falls 13/576, audit 266, P_pen new 7.5), r03/m0 (26/576, 0 kg speed = S75), r03/m3 (21/576, audit 272).
- 13:20 organiser starter evaluator (scripts/eval_policy_dhav1w.py, 35 rad/s wheels, xterra2026 legs) running on
  S75, r02/m1, r03/m3, r03/m0, r02/m2 (unit xt-orgeval, 2 workers): logs/eval/organiser_starter_eval_20261205/.
- 13:40 (user): **discard everything after S75, don't delete; the curriculum ends at S75.** Stopped xt-after-search
  (final acceptance unfinished), xt-orgeval (r02/m2 unfinished), xt-robustmaxnew-tb. Code -> discarded/finetune_after_hi75_20261205/
  (fine_tune/, its 8 test files, speed6_robusthope.yaml, select_std.py, finetune_running_instruction.md, method docs);
  logs -> logs/_discarded/finetune_hi75_20261205/. train/run_all.py: FT / STD / --ship / --skip-std / --stop-after removed;
  steps = pipeline -> chain (08..17 S75) -> TensorBoard; `--export` = evaluate + export S75. tb_sync_final.py ends at
  S75 (rebuilt: 18 stages, iterations 0 -> 19911, monotonic). Tests 267 passed (2 skipped). Hardware: 14-17 trained
  on w35 (velocity_limit 38.85), pipeline + 08-13 on w40 (45.0), as designed; constants / MJCF / deploy.yaml = new values.
  OPEN: root final.pt / deploy.yaml / submission/ are still the discarded S70 fine-tune's r01/m1 export (user's call).
- 2026-12-05 ~17:00 (user): **build on the LOCAL S75** (`logs/speed6/17_S75/selected/model_300.pt`, sha
  02f40d16, run 2026-12-04_23-59-10), not origin/main's S75 (sha 282d6046, other PC run 2026-12-04_16-19-43, its
  training logs are not here). Target: REPRODUCE_SX_TO_S75(2).md stages 4B E75 (400 it, beta 0.35, cap 7.5)
  and 5 conv2 (1200 it, std -> 0.25) as steps 18 / 19, with tb_sync_final.py continuing from 19911 (logs continuous
  from S0 iteration 0). BLOCKED: E75 code + E75.yaml are on no remote branch (checked
  ls-remote: Lim_33-35 b8b36c7, main 5001d21, actionreduction ed481b2); they must be pushed / copied from the other PC.
  Local conv2 arms on S75 (logs/actionreduction): b3_m1199 vetoed (falls 88 vs 76 + 2); b03_m1199 evaluation running
  (16:36). No training launched.
- 2026-12-05 ~17:20 (user): the final model = **local S75_300 -> E75 (stage 4B, 400 it) -> conv2 on the
  selected E75 checkpoint (stage 5, 1200 it) -> export -> submission**, following REPRODUCE_SX_TO_S75(2).md, logs
  continuous (run_all steps 18 E75, 19 conv2; tb_sync_final.py from 19911). Still BLOCKED on the E75 code /
  config (not on any remote, not in ~/Downloads). Nothing trained or changed in code yet.
- 2026-12-05 ~17:05 (user: "implement this on top of S75 ... run the convergence run too"; conv2 only after the user's
  go-ahead): stage 4B implemented from REPRODUCE_SX_TO_S75(3).md 4B.1 -- self_clearance.py extra_pairs, deploy_terms.py
  (self_clearance_margin extra_pairs, loop_latency_reset exact_obs_20ms, tilt_gravity skip_cols / _xt_tilt_phi),
  speed6_terms.py (edge_reset, edge_box / edge_slope lanes, cfg fields, terrain_levels_box_mix slope rows), speed6_cfg.py
  (slope_terrain, latency, edge, extra_self_clearance), launch_speedlane.sh PYTORCH_CUDA_ALLOC_CONF default,
  configs/branches/E75.yaml, tests/test_edge_stage.py; suite 282 passed / 2 skipped; 256-env GPU
  smoke: actor 360, critic 418, 0 NaN, obs-delay share 0.50, mean latency 22.7 ms, grid 10 x 8. Note: the nominal lane
  now sets vy = wz = 0 (doc 4B.1 item 3.3); edge_box lanes turn the heading controller off for their envs.
- 17:04 LAUNCHED E75: launch_speedlane.sh E75, warm + anchor 0.35 = local
  S75_300 (02f40d16), cmd max all, 400 it, cap 7.5, seed 42, w35; log logs/speed6/E75.train.log;
  ~2.6 s/it. Terrain levels carried (10, 6) -> (10, 8). After it: WAIT for the user (no eval / selection / conv2 yet).
- 17:25 E75 (the edge stage, then "edge_v2") DONE: 400 it, model_{100,200,300,399}; run
  logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_17-05-44_E75, copied to logs/speed6/18_E75/{runs,train.log}. NOT selected
  yet; C75 waits for the user's go-ahead.
- ~17:30 (user) STAGE RENAME, all caps, everywhere: A2 -> S5A, P -> S5P, stage1 -> S6, stage2 -> S7, stage4 -> S8,
  X2 -> SX, m4 -> SW1, m5 -> SW2, hi7 -> S70 (user's pick; S7 = stage2), hi75 -> S75, edge_v2 -> E75, convergence ->
  C75; S0..S4V unchanged. Map: logs/STAGE_NAMES.md. Backups first (outside the repo, with .sha256):
  ~/interiit/backups/xterra_final_submission_tensorboard_before_rename_20261205.zip (all 110 tfevents + logs/tensorboard)
  and ~/interiit/backups/xterra_final_submission_worktree_before_rename_20261205.tar (whole worktree, 6.5 GB).
  Renamed: logs/speed6/<NN>_<STAGE>, run folders (logs/speed6/*/runs, logs/him_rsl_rl), eval folders, launcher logs,
  configs/branches/<STAGE>.yaml (S5A S5P S6 S7 S8 SX SW1 SW2 E75), tests/data SX_m399_*, run_speed6_S8.sh,
  docs/speed6/REPRODUCE_SX_TO_S75.md (+ REPRODUCE_SX_TO_C75.md = the user's spec (3), renamed); text in code, tests,
  docs, README, CLAUDE.md, report and inside logged text files (train.log, params yaml, eval logs). tfevents keep
  their old run names (binary). Off-path stage names (stage3, stage5 1000-it run, x2b, x3, m2) unchanged.
  run_all.py: CHAIN + 18_E75 (checkpoint from logs/speed6/18_E75/selection.json; the chain stops until it exists),
  STD = 19_C75 (run C75, beta 0.3, E75.yaml, 1000/1200). tb_sync_final.py tags = the new names (+ E75, C75); TensorBoard
  rebuilt (0 -> 19911, ends at S75 until E75 is selected; the run before the rename is in discarded_logs/).
  Discarded (moved, not deleted): logs/_discarded/* and logs/actionreduction -> discarded_logs/; ar_* raw runs ->
  discarded_logs/actionreduction_on_hi75_20261205/him_rsl_rl/; report/{finetune_method,robusthope}_insert.tex and the
  PBT task code of e2e_env_cfg.py / __init__.py -> discarded/finetune_after_hi75_20261205/; copy of the root r01/m1
  export -> .../submission_r01m1_hi7_finetune/ (root final.pt / submission/ still that export until C75 is exported).
  Check: all 19,215 files of the backup present at their new / moved paths; tests 282 passed, 2 skipped; run_all --dry OK.
  OPEN: logs/hw_eval_20261205/ is being written by ANOTHER session (hw_readiness_eval.py on hi75 / b3 / b03 / lim33_35,
  started 17:31); move it to discarded_logs/ when it finishes. E75 checkpoint selection and C75 launch: user's call.
- 17:59 (user: "continue working on v2 after the 400 itr"; C75 still only on the user's go-ahead): logs/hw_eval_20261205
  (other session, finished) -> discarded_logs/. E75 selection battery = train/branches/eval_e75.py (eval_actionreduction
  battery + Terrain.py broad screen at +20 ms sensor delay, XT_OBS_DELAY_TICKS=1, 288 runs); reference S75_300 (its
  0 ms battery copied from the action-std test, same sha 02f40d16); rule: eval_actionreduction vetoes without the std
  limit + (+20 ms falls <= S75 + 2), then fewest falls 0 + 20 ms, then fastest, then earliest; tests/test_e75_select.py.
  Queue logs/speed6/18_E75/eval/queue.sh (S75 +20 ms, then E75_300, 399, 200, 100; 12 workers, one at a time, ~2 h);
  writes logs/speed6/18_E75/selection.json when a checkpoint passes.
- 18:28 (user: stop it): stopped the other session's second hw_readiness_eval (b03_m1000, ~12 workers, started 18:18; with the E75 battery ~24 sims > the 14 cap); its partial output -> discarded_logs/hw_eval_20261205/. E75 battery continues (12 workers).
- 18:31 (user): PAUSED the E75 queue (E75_300 0 ms battery done, its +20 ms screen stopped part-way; E75_200 / 100 not run). Now only: E75_399 (our export, heading hold 2.0) vs Lim_33-35 submission d32af8d (other PC's edge_v2_300, final.pt sha 1e175277 as shipped; torque probe on a re-export of its final_weights.pt), same battery incl. +20 ms screen: logs/speed6/18_E75/eval/compare_lim.sh -> compare_lim.log, folders E75_399 / LIM_d32af8d.
- 19:20 (user: run convergence on both methods on the Lim_33-35 submission, better first): LAUNCHED C75_LIM_b03 = launch_conv2.sh on Lim d32af8d final_weights.pt (edge_v2_300 of the other PC), E75.yaml, cap 7.5, std -> 0.25 over 1000 it, 1200 it, beta 0.3, perturb 1.0, w35; log logs/speed6/C75_LIM_b03.train.log (~1 h). Next: C75_LIM_b3 (beta 3.0) after it.
- 19:19 (user ran it): C75_LIM_b03 = conv2 on the Lim_33-35 submission weights (d32af8d, other PC edge_v2_300; logs/speed6/18_E75/eval/LIM_d32af8d/src/final_weights.pt), E75.yaml env, beta 0.3 at current std, std 0.25 over 1000 / 1200 it, perturb 1.0, entropy 0, seed 42, w35; run logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_19-19-14_C75_LIM_b03, log logs/speed6/C75_LIM_b03.train.log. Report to the user when done.
- 19:27 COMPARE DONE (logs/speed6/18_E75/eval/{S75_300,E75_399,LIM_d32af8d}/metrics.json; same battery + seeds):
  falls screen + fresh / +20 ms: S75 36+40 / 160, E75_399 39+29 / 122, LIM 9+5 / 56. Obstacle speed cruise55/steer4/
  stopgo: S75 3.20/4.10/2.24, E75_399 2.43/3.63/1.81, LIM 1.18/2.22/1.38. Flat probe similar (0 kg @7.5: 6.85 / 7.02 /
  7.05). Audit 275 / 280 / 276; slopes 0 falls all. Organiser starter eval 10 kg step commands >= 4 m/s: S75 4.5-5.8,
  E75_399 3.6-5.6 (dip at 5.0), LIM 0.59-1.10 m/s = STALL (re-checked with our export + heading hold: 1.09 / 0.83 /
  0.68 / 0.62 at 4/5/6/7 -> the actor itself, not the wrapper). LIM's low falls come with crawling on obstacles and a
  10 kg stall. C75_LIM_b03 (user's conv2) starts from this LIM model.
- 20:12 C75_LIM_b03 DONE: 1200 it, model_{0..1100 step 100, 1199}, mean action std 0.2500 (min = max 0.25); NaN guard
  fired at 2 steps (1 env each; S75 / E75 runs: 1 step each). Quick check (logs/speed6/C75_LIM_b03_check: export cap
  7.5 + heading hold 2.0, organiser starter evaluator, flat step commands): 0 kg 3.38 / 4.94 / 5.72 / 6.31 / 7.00 / 6.99
  at 3 / 4 / 5 / 6 / 7 / 7.5 m/s; 10 kg 3.35 / 1.07 / 0.81 / 0.69 / 0.61 / 0.59 = the LIM 10 kg stall carried over.
  Not evaluated further, not exported (user's call).
- 20:46 (user: full result of the convergence by both methods): logs/speed6/18_E75/eval/c75lim_full.sh = eval_e75 battery on C75_LIM_b03 model_1199 (tag C75_LIM_m1199) + GPU selfcol_probe (S4V env, SW2.yaml, cap 7.5) on C75_LIM m1199 / LIM / E75_399 / S75_300 -> selfcol_C75LIM_LIM_E75_399_S75.json; doc's 72-run numbers = seeds 200-223 of the 288 screens.
- 20:5x (user: run method A): C75_LIM_b3 = conv2 method A on the Lim_33-35 submission weights, identical to C75_LIM_b03 except XT_ANCHOR_BETA 3.0 (E75.yaml, S4V task, cap 7.5, std 0.25 over 1000 / 1200, perturb 1.0, entropy 0, seed 42, w35); log logs/speed6/C75_LIM_b3.train.log. Note: the two final_submission methods (sub_metA = beta 3.0, sub_metB = beta 0.3, commit 0369665) are convergence methods; C75_LIM_b03 = method B.
- 21:0x (user): hw_readiness_eval.py (462 scenarios, same as feat/hw-readiness-eval-viewer) on C75_LIM_b03 model_1199 (export cap 7.5 + heading hold 2.0), --checkpoint model_1199, 8 workers, queued after c75lim_full (cap 14) -> logs/speed6/C75_LIM_b03_check/hw_eval/report/.
- 21:1x (user): hw_readiness_eval on origin/final_submission sub_metA / sub_metB (= b3_m1000 / b03_m1199 by sha, already SAFETY_FAIL in the 17:31 runs), re-run from the pushed folders, queued after conv B's hw eval -> discarded_logs/hw_eval_sub_met_20261205/.
- 21:4x (user: no stall visible in Terrain.py teleop): confirmed on C75_LIM_b03 m1199, same simulator (deploy_audit rollout), 10 kg at base (0, 0, 0.14): STEP command from standstill 4 / 5 / 6 m/s -> 1.08 / 0.80 / 0.67 m/s (stall); RAMP 0 -> v over 2 s -> 4.84 / 5.60 / 5.86 (fine); 0 kg step = ramp (4.94 / 5.73 / 6.33). The stall is the instantaneous-step-with-10-kg case (organiser starter evaluator eval_policy_dhav1w.py uses step commands); Terrain.py teleop ramps the command, so it never shows. Script: scratchpad step_vs_ramp.py (deploy_audit.run_scenario).
- 22:0x (user: quick fix for the stall?): scripts/export_deploy.py --cmd-ramp ACC = CommandRampPolicy inside final.pt ((vx, vy) slew limit ACC m/s^2, ramp from rest at episode start, history from own outputs; tests/test_command_ramp.py). C75_LIM_b03 m1199 + ramp 3.0 (logs/speed6/C75_LIM_b03_check/export_ramp3): organiser evaluator 10 kg step 3/4/5/6/7/7.5 -> 3.35/4.83/5.61/5.87/5.88/5.16 (was 3.35/1.07/0.81/0.69/0.61/0.59); 0 kg unchanged (3.38/4.94/5.70/6.29/7.02/7.02). Braking is rate limited too (7 -> 0 m/s in ~2.3 s): stop-go / braking checks need the full evaluation before shipping.
- ~21:4x (user: "fix this by adding a training stage on top of E75_399 (before the std reduction) ... nothing harmed,
  logs continuous, reproducible"). DIAGNOSIS (E75_399, deploy_audit rollout, 10 kg at the base): instant 0 -> 5 m/s step
  -> 1.2-1.4 m/s for 4-6 s then recovers (ramped: 5.5 m/s by 4 s); no slip (wheel surface speed = body speed); the
  policy commands only 13-18 rad/s on the wheels (45 under the ramp), crouches, no leg stroke = a learned creep mode.
  Cause: ACS (new forward command <= own speed + 1.0, floors 2.92 / lane 4.5 / dash 5.5) + the 1 s command ramp mean a
  command far above the robot's speed only happens after edge strikes, where impact_relax sets the speed rewards to 0
  (this file, "speed collapses when the command is far above what the robot can reach"). CHOICE: stage L75 = launch
  lane (configs/branches/L75.yaml = E75.yaml + speed6.launch {share 0.35, lo 3.0, rest_v 0.5}): robots at rest
  (|body vx| < 0.5) get, at a command resample, vx ~ U(3, cap) as an instant step, exempt from ACS and the ramp
  (Speed6VelocityCommand._speed_lanes / _acs_clip / _resample_command; launch_log curriculum logger). Rewards, terrain,
  DR, edge cases unchanged; warm + KL anchor 0.35 = E75_399, 400 it, cap 7.5, seed 42. Rejected: reward change (alters
  behaviour everywhere), deploy-side ramp (user), ACS off (what made the speed stages learn). Tests: 290 passed + new
  test_launch_stage.py / TestL75Select; GPU smoke: launches instant, above the ACS ceiling, 3.3-7.3 m/s, 0 NaN.
  run_all.py: 18_E75 selection.json = model_399 (user), CHAIN + 19_L75 (checkpoint from 19_L75/selection.json by
  train/branches/eval_l75.py: every limit vs E75_399, then the largest organiser 10 kg step gain), STD -> 20_C75 from
  19_L75 with L75.yaml; tb_sync_final + L75 tag. Launch: `train/run_all.py` (collects E75, trains L75) once method A
  (C75_LIM_b3) has left the GPU.
- 21:4x (user): convergence runs on the Lim model (C75_LIM_b03 method B, C75_LIM_b3 method A, stopped at ~it 950) have the 10 kg stall -> STOPPED and moved with their checks / evals to discarded_logs/convergence_on_lim_stall_20261205/. No convergence until the stall is fixed (L75 first).
- 21:43 L75 LAUNCHED by train/run_all.py (collected 18_E75 model_399 sha 55da373f5c82; launch_speedlane.sh L75, warm + anchor 0.35 = E75_399, 400 it, cap 7.5, seed 42; log logs/speed6/L75.train.log). Queue logs/speed6/19_L75/eval/queue.sh: after training, eval_l75 on 399/300/200/100 then select vs E75_399.
- 22:00-22:13: L75 attempt 1 trained (run_all, 400 it) -> step trace L75_399 with 10 kg: 1.33 / 1.03 / 0.92 / 0.87 m/s
  for good at 4 / 5 / 6 / 7 (worse than E75_399's 3-6 s hesitation). Diagnosis (launch_diag.py, L75 env): ~78 % of
  launches on box columns (robots at rest are stuck at obstacles; creeping is the safe answer there), flat 1-3 %; the
  blind policy generalised the creep. Eval queue stopped. User: "there is no stalling on E75_399" (correct: it
  hesitates 3-6 s at ~1.3 m/s, then reaches the command; the permanent stall was only the Lim-derived models) ->
  **L75 DROPPED (user)**. run_all.py / tb_sync_final.py / test_wheel_era.py back to S75 -> E75 (model_399) -> 19_C75
  (from 18_E75, E75.yaml); L75 config / eval_l75.py / tests -> discarded/l75_launch_lane_20261205/ (README); run, logs
  and stage folder -> discarded_logs/L75_attempt1_launch_on_all_terrain_20261205/ (README). Launch-lane code stays,
  inert (delete.md). Tests 288 passed, 2 skipped; run_all --dry: next step = C75 on E75_399 (needs the user's go).
- 22:15 (user: run C75; then: "run sequentially, the better method first, no unnecessary tests"): C75B (method B,
  beta 0.3) running alone on E75_399 (logs/speed6/C75B.train.log, ~2.5 s/it, ends ~23:05); the parallel C75A start
  (~30 s) stopped -> discarded_logs/C75A_aborted_parallel_start_20261205/. run_all.py STD arms {C75B 0.3, C75A 3.0},
  trained one after the other; after B, `train/run_all.py` trains C75A (B skipped, done) and then waits for
  logs/speed6/19_C75/selection.json {"run", "selected"}.
- 22:20 continuity / reproducibility audit (user): logs/speed6/17_S75 and 18_E75 each hold runs (tfevents + params),
  selected checkpoint + params, train.log; 18_E75/selected/model_399.pt = the raw run's model_399 (sha 55da373f5c82);
  TensorBoard logs/tensorboard/curriculum = one run, Train/* steps 0 -> 20311 (E75 = 19912-20311), monotonic.
  E75.yaml values identical to the config E75 trained with (backup tar). run_all.py CHAIN 18_E75 now fixes model_399
  (was "selection": a from-zero run would have stopped there); test updated; 288 passed. C75B was launched by
  run_all.py (command in logs/run_all.log 22:15). OPEN: all of this is uncommitted on fine_tune_merged (319 paths).
- 22:3x (user: commit): committed 80448de on fine_tune_merged (not pushed): 431 files; discarded_logs/ git-ignored except READMEs (as logs/_discarded/ was); logs/speed6 stage folders force-added as before. C75B training continues (its log not committed yet).
- 22:5x reproducibility FIX: speed6_terms._speed_lanes zeroed the nominal lane's vy / wz for every config (E75 doc rule) -> changed the SW2 / S70 / S75 / conv env; now only when the edge lanes are on (E75). Verified vs 055e690: lane / ACS commands bit-identical on 5 seeds; full SW2 env cfg (events, rewards, commands, obs, curriculum, terminations, actions, terrain, actuators) identical except new zero-share fields. C75B (E75 env) unaffected.
