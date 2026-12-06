# Wheel top speed 33–35 rad/s (wheel34) — live state

Organisers, 2026-12-03 (Discord): actual (not no-load) max wheel speed now varies between 33 and 35 rad/s;
"should only take 500 iterations or so ... decrease the max speed of the wheel per iteration by some amount".

## Path (one end-to-end run, `train/run_all.py`)

S0 → … → S4V (m3000) → s5a → P → s6 → s7 → s8 → sx (m399) → **14_wheel34** (checkpoint by
WHEEL34_RULE) → **15_wheel34_std** (action-std reduction) → evaluation on 34 rad/s wheels → export → one
continuous TensorBoard run (`train/branches/tb_sync_final.py`, Pipeline/stage 14 = wheel34, 15 = its std
reduction). Everything after sx m399 on the old 40 rad/s wheels (`sx_std`, `logs/eval`, `logs/tensorboard`,
`logs/run_all.log`) was deleted (user, 2026-12-03): the path restarts after sx m399 with new logs.

## What wheel34 does

- `configs/branches/speed6_wheel34.yaml` = sx's `speed6_sx.yaml` + `speed6.wheel_limit`
  {start 40, band [32.5, 35.5], anneal_iters 300, p_vnl 0.5}. 500 it, warm start sx m399, KL anchor 0.2 to sx at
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

## Baseline: sx m399 on 34 rad/s wheels (`logs/speed6/eval_wheel34/sx_m399/`)

| | cmd 5.5 / 6.0 / 6.5 / 7.0, 0 kg | 10 kg | Terrain.py 72 |
|---|---|---|---|
| sx @ 40 (shipped) | 5.69 / 6.11 / 6.42 / 6.66 | 5.54 / 5.79 / 5.82 / 5.34 | — |
| sx @ 34 damping | 5.74 / 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 | 1/72, cruise 2.71 m/s |
| sx @ 34 vnl | 5.75 / 5.93 / 5.84 / 5.20 | 5.12 / 4.31 / 3.96 / 3.66 | — |

(identical to the friend's report's sx @ 34: the evaluation hook is right.)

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
  (sha 1dfef01fad6d); collected; TensorBoard rebuilt (`logs/tensorboard/curriculum`, sx → W34 cut at 400).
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

- 23:2x plan rewritten for m400 + the user's goal (higher speed on slow wheels, stability of sx m399 @ 40 rad/s =
  5/288, audit 276/307). m400 @ 34: 0 kg 5.80/5.84/5.32, 10 kg 5.15/4.56/4.17/3.90 (cmd 5.5/6.0/6.5/7.0); 0/72;
  audit 279/307; gap probe retained 0.82. Main lever found: rear stroke is knee-led (knee at 1.15 of its wall, thigh
  0.32) and the stroke did not speed up for the slower wheels (≈3.0 m/s on both) → branch B (rear-thigh sweep,
  sweep-match reward).

- 23:22 final evaluation + export done (`run_all --skip-std --stop-after export`): **final.pt = wheel34 m400**
  (sha 3d726b170db3; heading hold 2.0, clamp 7.0); on 34 rad/s: Terrain.py **1/288** (sx @ 40: 5/288), slopes 0/120,
  audit 279/307, 0 self-contacts, pushes all recovered, worst thigh 5 s RMS 25.7 N·m, std 1.595.
  `logs/eval/EVALUATION.md` rewritten; TensorBoard rebuilt (sx → W34 m400).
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
| sx @ 34 | 5.94 / 5.85 / 5.21 | 5.09 / 4.35 / 3.96 / 3.68 |
| m300 @ 34 | 5.72 / 5.91 / 5.68 | 5.21 / 5.13 / 4.43 / 3.94 |
| m300 @ 33 | 5.71 / 5.73 / – | – / 4.75 / 4.09 / – |
| m300 @ 35 | 5.74 / 5.98 / – | – / 5.35 / 4.91 / – |

vnl plant = damping plant within 0.03 m/s (wheel power 240 W vs 500 W: the damping model dissipates b·w² in the joint).

## Key finding: speed collapses when the command is far above what the robot can reach

Across sx @ 40 / @ 34 and m300 @ 33 / 34 / 35 (32 probe points): when cmd − (best speed reached at any command) ≤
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

## 2026-12-04 — REPRODUCE_SX_TO_S70 (supersedes the wheel34 / A / B branch work above; those logs were deleted at 11:04)

Source: the other PC's `REPRODUCE_SX_TO_S70.md`, copied to `docs/speed6/REPRODUCE_SX_TO_S70.md`. Wheel constants already
35.0 / 38.85 / 3.01 / 0.0339 (`0913daa`, via `08f2f21`); code + sw1/sw2 configs verified identical to the doc.
- `train/run_all.py` CHAIN: + `s70` (sw2 config, cap 7.0, 300 it, warm + anchor 0.25 = sw2_300, keep model_299).
  Fixed checkpoints per the doc: sw1_300, sw2_300, s70_299 (no re-selection). The doc's Stage 4 "Finetune" is empty, skipped.
  STD step retargeted to s70: `branch_conv2_w35_s70`, anneal 1000 / 1200 it, beta 0.3, cap 7.0 (NOT launched).
- `train/branches/tb_sync_final.py`: step 16 = s70 (was robustmaxnew), so TensorBoard is one run S0 -> s70.
- Not bit-identical to the other PC (GPU nondeterminism; the other PC trained sw1/sw2/s70 before `0913daa`; the
  wheel_max_speed event is registered earlier in `speed6_cfg.py` here -> different RNG draw order).
- Tests: 331 passed, 3 failed only because final.pt / submission / robustmaxnew ref were deleted on purpose.
- 11:43 LAUNCHED (user: "Yes, launch"): `systemd-run --user --unit=xt-s70-chain ... train/run_all.py --stop-after chain`
  (MemoryMax 40G). Logs: `logs/run_all.log`, `logs/speed6/branch_speed6_{sw1,sw2,s70}.train.log`.
  Warm start + anchor verified on sx model_399; ~2.3 s/it. Stop: `systemctl --user stop xt-s70-chain`.
- User: the std-reduction step trains up to 7.0 m/s. `STD["cap"] = 7.0` is now explicit in `run_all.py` (passed to
  `launch_conv2.sh` -> `XT_E2E_CAP`). Export clamp `EXPORT_FLAGS --vx-max` still 6.5 (separate decision).
- User 12:0x: export clamp raised to 7.0: `EXPORT_FLAGS --vx-max 7.0` (`run_all.py`), `tests/test_heading_hold.py`
  shipped-clamp assertion [7.0, 1.0, 1.5], CLAUDE.md. README still describes the old (deleted) wheel34 final.pt;
  rewrite it when the new final.pt is exported. Doc warns: s70 at cap 7.0 exceeds 26.5 N·m sustained thigh torque
  above cmd 5.5 unless conv2/finetune fixes it -> check torque_rms_probe at 5.5-7.0 before shipping.
- 12:1x TensorBoard: `tb_sync_final.py` adds Curriculum/wheel_limit/{w_lo,w_hi,frac}, recomputed per iteration from each
  run's logged `params/env.yaml` wheel event with `wheel_band_at_step` (the env never logged them live). Server:
  `systemctl --user` unit `xt-tb-final`, port 6010, logdir `logs/tensorboard` (run `curriculum`). The chain's final
  step rebuilds it S0 -> s70; the server reloads every 60 s.
- 12:1x Wheel era switch (user: "--from-zero must rebuild S0 -> sx on the wheels they were trained on"):
  `XT_WHEEL_ERA` in `dhav1w_constants.py`: default `w35` = shipped values (38.85 / 35.0 / 3.01, MJCF damping 0.0339;
  the plain literals, MJCF and deploy values stay w35); `w40` = 45 / 40 / 3.44 and get_spec() sets the wheel joint
  damping to 0.03388889 (the pre-0913daa MJCF). `run_all.py` sets w40 for the pipeline and steps 08..13, w35 for 14+
  and the std step. Test: `tests/test_wheel_era.py`. Running chain unaffected (default path identical).
- 12:29 chain DONE: sw1_300 (sha 7302cef0), sw2_300 (dc47bc2f), s70_299 (f9f0da2a) in `logs/speed6/14..16/selected/`; 0 falls
  in training; s70 last it: reward 98.1, episode 822, action std 1.84. std step NOT run (user).
- 12:29 the chain's TensorBoard rebuild wrote an empty file: `tb_sync_final.py` imported `xterra_loco` from the dhav env's
  editable install (= worktree xterra_high_speed_challenge). Fixed (REPO first on sys.path, as scripts/mjlab/train.py
  does; training was unaffected). 12:52 rebuilt: one run, cumulative it 0 -> 19610, monotonic; sw1 starts 18709,
  sw2 19010, s70 19311; wheel band 35 -> [33, 35] over sw1 it 0-300. Server xt-tb-final restarted (port 6010).
- 13:xx Self-contained folder (user): the dhav env's editable `xterra_loco` install points at worktree
  `xterra_high_speed_challenge`; 8 scripts run as `python path/x.py` (export_deploy, deploy_audit, speed_probe,
  torque_rms_probe, play, eval_speed_sweep, eval_policy, sim2sim) loaded THAT worktree's code. Training was never
  affected (scripts/mjlab/train.py already puts this repo first). Fixed in-repo (env untouched, other worktrees use
  it): a 2-line repo-root preamble in the 27 scripts that import repo code, `tests/conftest.py`, and
  `tests/test_self_contained.py` (static rule + run-from-/tmp check + no foreign paths on the submitted path).
  Probe of all scripts from /tmp: 0 wrong. Tests 338 passed, same 3 deleted-file failures.
  Caveat: evaluations made in this folder before this fix by those 8 scripts may have used the other worktree's code.
  Off-path files that still point outside the folder are listed in delete.md section 4.

## 2026-12-04 13:08 — Fine-tune (step 17) LAUNCHED on s70_299 (user: "start the fine tune on the s70 model")

Suite: robustmaxnew CDCL + PBT (`fine_tune/robustmaxnew.yaml`, method `docs/speed6/robustmaxnew.md`, prior live state
`docs/handover/ROBUSTHOPE_HANDOVER.md`). Unit `xt-robustmaxnew` (MemoryMax 28G, eval_workers 8); live per-member TB
`xt-robustmaxnew-tb` :6009; curriculum TB :6010. Hub `logs/robustmaxnew/hub` (init 13:08, code 6bfc82ebecb9, git
fed0aa1 + uncommitted; the hub snapshots the code under provenance/). ~2 h 40 min / round, up to 6 rounds.
User decisions (13:0x):
- REF = `logs/speed6/s70/selected/model_299.pt` (sha f9f0da2a...), cap 7.0; selection probes / torque
  also at cmd 7.0 (`robustmaxnew.hi_cmds`; at 6.0 / 6.5 the score weights are unchanged).
- `limits.torque_max: ref` = s70's own measured worst 5 s motor RMS (not 26.5): members must not be worse than s70.
- Members continue from the checkpoint their evaluation SCORED (model_300 or model_500; `common.passed_on`), not
  always model_500 (conflict found in the suite: it scored one checkpoint and continued from another).
- Search once; `train/run_all.py` step 17 records the final winner's lineage in `fine_tune/lineage_s70.json` (commit
  it) and reproduces it: collects the search's runs, or (--from-zero, new s70) replays the segments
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
  ramp course headless. s70_299 eval (export cap 7.0) running as `xt-s70-eval`:
  `logs/speed6/eval/s70_m299/run_eval.sh` (288 flat + 288 ramps + speed/torque probes at 34 rad/s incl. 7.0).
- 13:34 s70_299 eval (35 rad/s, cap 7.0; logs/speed6/eval/s70_m299): Terrain.py 13/288 (cruise 7, stopgo 4, steer 2;
  12 front-corner); ramps 124/288 (steer4 96/96 = drives off the 12 m wide course, cruise 12, stopgo 16); speed @34
  0 kg 5.92/6.14/6.36, 10 kg 5.56/5.43/4.46 at cmd 6.0/6.5/7.0 (10 kg collapses at 7.0); torque max 25.9 N*m.
- 13:38 user: fine-tune torque_max back to 26.5 (s70 is 25.93). Stopped xt-robustmaxnew (r01/m0 ~1 min in), changed
  only fine_tune/robustmaxnew.yaml, re-stamped state + round-1 instruction code hash (6bfc82eb -> 812252b9, logged in
  PBT_LOG), resume.py archived r01/m0 and relaunched. REF evaluation kept (19/288 on REF's own screen, audit 267/307).
- 13:4x Step 18 (std reduction) PREPARED, not run: final recipe in STD_CONVERGENCE.md section 7 (conv2 in the start
  model's own env; checkpoint chosen among 1000/1100/1199 by the fine-tune's bounds vs the start model;
  `train/branches/select_std.py`, `run_all.std_env()`, `tests/test_run_all_std.py`).
- 13:38-13:40 another session changed `limits.torque_max` to 26.5 (s70 measures 25.93 N*m) and relaunched the fine-tune,
  but deleted the hub without `coordinator.py init` -> xt-robustmaxnew FAILED at 13:40, nothing training. That session was
  messaged (init + launch command). It also edited third_party/xterra_ultimate_test (CLAUDE.md: never modify), which now
  fails tests/test_pipeline.py::test_terrain_ref_pinned / test_vendored_evaluator_matches_pin.
- 13:41 user: "delete all finetune logs and restart with 26.5": removed logs/robustmaxnew + logs/him_rsl_rl/mjlab/robustmaxnew,
  `coordinator.py init` (fresh hub, code 812252b9aef9), `launch_robustmaxnew.sh`. REF = s70_299, cap 7.0, torque_max 26.5.
  (A first relaunch at 13:40 failed: init had not been run.)
- 13:41 the other session re-ran `coordinator.py init` (fresh hub, code 812252b9aef9, torque_max 26.5) and relaunched;
  xt-robustmaxnew active, REF (s70_299) evaluation running. Its third_party/xterra_ultimate_test edits (35 rad/s wheel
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
  passed. Real-run check of the new pre-check on m0's archived checkpoints, then re-init + relaunch from s70.
- 15:1x Real-run check of the new pre-check on m0 (archived): model_300 0/144 falls, 7/8 push checks (5 m/s push:
  no fall, recovery 3.06 s > 2.0 s); model_500 15/144 falls, 8/8 push. Push-first picked model_500 -> user changed the
  order: push-test FALLS, then Terrain.py falls (144), then slow push recoveries, then speed (`choose_stage_a`; a
  missing push result counts as a fall). Re-run on m0's cached results -> model_300. Tests 355 passed.
- 15:20 Fine-tune RE-LAUNCHED from s70 with the new pre-check: fresh hub (code b043ec01b749), xt-robustmaxnew active.
- 15:3x Speed fine-tune PREPARED (user: "after robustness, fine-tune for speed from the best model; import its code into
  fine_tune_speed"; "do not affect the running training"). The speedmaxnew code never existed (only the plan, branch
  m400_finetuning 906d709, now docs/speed6/speedmaxnew.md). Built `fine_tune_speed/` = copy of fine_tune/pbt with the
  speed objective (README there). User calls: cap 7.0, F_speed at 6.0/6.5/7.0 on 34 rad/s; thigh_legs / knee_wall as
  patch 01, applied only after step 17. Wired as run_all step 18 (`FTS`); std moved to 19 (`19_conv2`, from 18);
  TensorBoard stage FTS = 18, CONV2 = 19. Running robustness hash verified unchanged (b043ec01b749).
- 15:3x Old-wheel audit (user: only S0-sx may carry 40/45/3.44): code clean (only the XT_WHEEL_ERA=w40 branch used for
  pipeline + 08-13; wheel ACTION clip +-45 kept = policy I/O contract). README rewritten to the current state (no final.pt
  shipped yet; steps 14-19; 35 rad/s wheels; eval env XT_EVAL_WHEEL_WMAX), CLAUDE.md wheel section rewritten. Docs that
  describe the S0-sx era keep their values. Tests 362 passed.
- 16:2x User: evaluation workers 8 -> 12, applied at the round-1 boundary (no work lost). Unit `xt-ft-workers12` runs
  `fine_tune/ops/resume_after_round.py`: touched hub/STOP (the coordinator stops by itself right after round 1 is
  decided), then sets eval_workers 12 in fine_tune/robustmaxnew.yaml, re-syncs state.json code_hash (old -> new in
  PBT_LOG.md and hub/provenance/config_changes.json), sets round 2 and relaunches. Only `eval_workers` may change this
  way (evaluation parallelism; results are deterministic per seed). Load: 12 eval workers + 1 GPU training <= 14.
- 16:3x BUG FIXED: parallel evaluations regenerate xmls/scene_flat.xml with an in-place write; a reader could see an
  EMPTY file -> deploy_audit scenario crash ("ParseXML: empty file"). Hit: r01/m0 model_300 push_moving_3mps (counted
  as a push "fall" by the pre-check; the choice was unaffected: model_500 9/144 vs model_300 13/144 falls), and run B's
  s70 audit (onset_step_2mps -> 245/284). `scripts/_scene_builder.write_scene` is now atomic (temp + os.replace, skip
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
  "xTerra Endterm Submission Guidelines.pdf". Lineage fine_tune/lineage_s70.json (decision text inside);
  `train/run_all.py --ship 17_finetune` (new) collects step 17 (logs/speed6/17_finetune incl. its search eval),
  writes logs/eval/EVALUATION.md (std now read from the checkpoint: 1.852), exports (wheel lock -> heading hold 2.0 ->
  clamp -1.5..7.0 -> actor), copies to the root and submission/. final.pt sha 145137e03ebc. Tests 364 passed.
  NOT std-reduced (organisers asked < 0.3 on Discord 30 Nov). xt-compare-w (W 33/35 comparison) stopped for this.
- 23:2x User: main reset to 5001d21 (s75_300 export) by force-with-lease (removed 08f8387, the r01/m1 export on top of
  main). final_submission keeps d0a9705 (r01/m1 final.pt). The final 4-model evaluation (xt-final-eval) was stopped at
  the user's request before any result.

## 2026-12-04 23:55 — REWIND to s70, build s75 (user, REPRODUCE_SX_TO_S70(1).md stage 4)
- Fine-tune logs moved to `logs/_discarded/finetune_20261204/` (README there): robustmaxnew hub (rounds 1-2), former
  step 17 (r01/m1), its logs/eval, lineage, final / quick / W-comparison evaluations, member raw runs.
- `train/run_all.py` CHAIN + step 17 `s75`: speed6_sw2.yaml, cap 7.5, 500 it, warm + KL anchor 0.25 =
  s70_299 at every command, seed 42, keeps model_300 (s75_300, the doc's selection). Later steps renumbered:
  18_finetune, 19_speedtune, 20_conv2 (--ship 18_finetune / 19_speedtune); TensorBoard s75 = stage 17.
- 23:59 LAUNCHED: unit xt-s75-chain (`run_all.py --stop-after chain`); log logs/speed6/s75/train.log.
  Verified: warm start + anchor = s70_299, beta 0.25, lin_vel_x [-1.5, 7.5], x_band_floor 7.5, wheels 38.85 no-load.
- Root final.pt / deploy.yaml / submission/ still hold the r01/m1 export (final_submission d0a9705) until s75 is exported.
- 00:20 s75 DONE (500 it, 23:59-00:20): s75_300 = logs/speed6/s75/selected/model_300.pt (sha 02f40d16d3cc);
  at it 300: reward 91.1, episode 832, 0 training falls, std 1.87, commands to 7.5. TensorBoard rebuilt: one run,
  cumulative 0 -> 19911, monotonic; s70 19311-19610, s75 19611-19911 (cut at 300); wheel band [33, 35] throughout.
  Not exported (user: "not yet"); nothing committed for the rewind yet.

## 2026-12-05 00:57 — robusthope fine-tune on s75_300 (step 18) LAUNCHED (user: "run the robusthope finetuning on the s75")
User calls: cap 7.5 (s75's own; speed / torque still scored at cmd 6.0 / 6.5 / 7.0), torque_max 26.5 N*m (hardware
bound; s75 measured 27.6-29.9 on the other PC), stop rule: "every member vetoed twice" stops only WITHOUT progress
(best F - P_pen of the last two all-vetoed rounds must rise by early_stop.min_gain 0.5; `coordinator.round_progress`,
both suites; test tests/test_pbt_protocol.py::TestStopOnlyWithoutProgress). fine_tune/robustmaxnew.yaml ref =
logs/speed6/s75/selected/model_300.pt (sha 02f40d16d3cc), iter 300. Fresh hub (code 461f3e2479c5),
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
- 02:4x User: "trained to 7.5 m/s, check up till here". Report-only probe at cmd 7.5 (34 rad/s): s75 0 kg 6.76 /
  10 kg 4.28 m/s; r1m0 6.70 / 4.10; r1m1 5.05 / 3.76 (logs/robustmaxnew/check_7p5/). Permanent change at the round-1
  boundary: unit xt-ft-cmd75 (fine_tune/ops/boundary_cmd75.py) STOPs after round 1, applies
  fine_tune/ops/cmd75_evaluator.patch (evaluator probes speed 33/34/35 rad/s and sustained torque also at cmd 7.5 when
  cap >= 7.5; robustmaxnew.hi_cmds adds 7.5 when every compared probe has it, F_speed weights spread evenly), probes
  REF s75 at 7.5 and merges it into ref/metrics.json (torque bound = worst over all commands), re-syncs the hash
  (provenance), relaunches round 2 and re-arms xt-after-search (paused meanwhile so the boundary STOP does not trigger it).
- 02:58 RESTART (user: restart with 7.5 checks from round 1): stopped xt-ft-cmd75 + the run; round 1 (judged to cmd 7.0)
  moved to logs/_discarded/finetune_s75_r1_cmd70_20261205/ (README there). fine_tune/ops/cmd75_evaluator.patch applied
  to fine_tune/pbt (eval probes speed 33/34/35 + torque at cmd 7.5 when cap >= 7.5; hi_cmds / F_speed include 7.5);
  tests (test_speed_score_adds_cmd75_when_probed, test_evaluator_probes_up_to_the_cap); 360 passed. Fresh hub
  (code e04eb022055d), REF s75_300 cap 7.5, xt-robustmaxnew launched 02:58; xt-after-search re-armed.
  fine_tune/ops/boundary_cmd75.py is no longer needed (kept as the record of the planned boundary path).

- 2026-12-05 14:01-16:54 **action-std reduction test on s75_300** (user: test which method works; not on the curriculum):
  conv2 two arms, beta 3.0 (b3) and 0.3 (b03), 1200 it, std 1.874 -> 0.25 (`train/branches/launch_actionreduction.sh`).
  Battery vs s75 (`train/branches/eval_actionreduction.py`, 576 Terrain.py runs + speed probe + organiser step
  commands + audit + slopes + torque): falls s75 76, b3_m1000 82, b3_m1199 88, b03_m1000 91, b03_m1199 73 (only
  passer). 462-scenario hw-readiness suite (branch feat/hw-readiness-eval-viewer) on s75, b3_m1000, b03_m1199
  and the Lim_33-35 submission (b03_m1000 run stopped by the user): all SAFETY_FAIL; b3_m1000 closest to s75; b03_m1199 adds 25 deg downhill
  braking falls with trunk-thigh impacts; Lim_33-35 fails ramps with hip-calf impacts. Results: discarded_logs/actionreduction_on_s75_20261205/,
  discarded_logs/hw_eval_20261205/. Committed on final_submission from a clean worktree (xterra_final_submission was switched to
  fine_tune_merged by another session). Nothing exported.
  Submission candidates (user 18:50): `discarded_files/sub_metA/` = method A b3_m1000, `discarded_files/sub_metB/` = method B b03_m1199 (final.pt,
  deploy.yaml, agent.yaml, final_weights.pt, MODEL_CARD.md; exports = the evaluated ones, hashes checked). The root
  final.pt / submission/ are unchanged.

- 2026-12-06 01:2x-02:0x **Stage rename + cleanup to the S0 -> s75 run** (user): names A2 -> s5a, P -> s5p, stage1 -> s6,
  stage2 -> s7, stage4 -> s8, X2 -> sx, wheel_m4 -> sw1, wheel_m5 -> sw2, hi7 -> s70, hi75 -> s75 (S0..S4V unchanged) in
  every folder (`logs/speed6/<stage>/`, run dirs `branch_speed6_<stage>`, `logs/speed6/eval/<stage>_m<N>`), config
  (`configs/branches/speed6_<stage>.yaml`; dash_lane = s5a, stage5 = sx, sw2/s70/s75 share speed6_sw2.yaml), code,
  test, doc and text log (also inside recorded absolute paths and `.gz` console logs). `.pt` / tfevents payloads not
  rewritten (sha256s stay valid). The step-18 lineage file is now `fine_tune/lineage_s75.json`.
  Off-path moved (not deleted): `discarded_logs/` (actionreduction_on_s75_20261205, hw_eval_20261205,
  pipeline_superseded_20261130_s5_s6_GI, duplicate s75 train.log), `discarded_files/` (r01/m1 root export incl.
  final.pt / deploy.yaml / submission, sub_metA, sub_metB, delete.md code, fine_tune/scripts). No final.pt at the root
  until the s75 fine-tune (process to be given by the user); the shipped-policy tests skip meanwhile.
  `logs/tensorboard/curriculum` rebuilt by tb_sync_final.py: one run S0 it 0 -> s75 model_300 with tags s5a..s75.
  train/eval/hw_readiness/thresholds.py: repo-first sys.path (pre-existing test_self_contained failure).
  Tests 369 passed, 4 skipped. run_all --dry: S0 -> s75 done, 18/19 TODO. Not committed.

## 2026-12-06 ~02:30 — yaw-lag check (user: "removed the wrapper and now yaw works"; CPU only, nothing trained)
Yaw-step test (deploy_audit simulator, flat, cmd vx 0/2/4/5.5 then wz +-1.0 for 3 s, payload none or 10 kg at each
+-7/+-7/+14 cm corner; 5 variants x 40 + S75 x 80 rollouts; script + results: session scratchpad yaw/yawtest.py, res*.json).
C75A (e75_conv final.pt, sha 6be2a98c) = re-export "full" (lat_acc 2.943 + heading hold 2.0) = "no heading hold"
(same turn rate to 0.01): the HEADING HOLD does not cause the lag. The LATERAL-ACCELERATION ENVELOPE (ClampedPolicy
|wz| <= 2.943/|vx|) does: steady yaw rate at an ordered 1.0 rad/s, envelope on -> off: 4 m/s 0.40 -> 0.55, 5.5 m/s
0.22 -> 0.37; 0-2 m/s unaffected (0.94-1.03). Even without it the policy delivers ~55 % (4 m/s) / ~37 % (5.5 m/s) of
the ordered rate: training applies the same envelope (commands.py:564), so fast yaw at speed was never trained.
Corner payloads change the turn rate by <= 0.05 rad/s (not the cause on flat). S75_300 = C75A (E75 did not change yaw).
Heading hold off -> heading overrun after the turn up to 0.29 rad (on: 0.13): keep it. 0 falls in all 280 rollouts.
Not yet checked: falls on obstacles (Terrain.py steer4 / battery) with the envelope removed.

## 2026-12-06 ~03:00 — r75 stage implemented (not trained); wheel-side contact measured
- Contact probe (broad Terrain.py, C75A, 96 runs, reproduces the battery 96/96): per contact, falls within 2 s:
  tread 0.5 %, rim 0.7 %, side face 1.6 %, side face on floor 5.6 %; last contact before the 14 falls: side 2,
  rim 5, tread 7. Note: local main's final.pt is the old X2 std model (sha 5091fb01), not sub_metA (2/96 falls).
- User choices: gap lane (M1b), downhill braking (M2b) + slippery wheels (M2c) + E75 pyramids, moving-only
  edge-box lane (M3a). E75 code ported from e75_conv (additive); new lanes default off. Config
  configs/branches/speed6_r75.yaml; tests/test_r75_stage.py; suite 375 passed. Plan:
  docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md (sections 4, 6). Nothing launched, nothing committed.

## 2026-12-06 02:48 — r75 (step 18) LAUNCHED (user: "start training"; do-or-die run before submission)
- Pre-flight: smoke 256 x 4 it and 512 x 25 it (discarded_logs/smoke_r75_20261206/): exit 0, gap lane 2-3.5 %,
  +20 ms delay on 55 %, brake lane 0.4 % at p 0.3 -> DECISION mid_brake_p 0.5.
- Launch: `train/run_all.py --stop-after chain` (CHAIN step r75: warm + KL anchor 0.35 = s75_300, cap 7.5, 400 it,
  seed 42, w35), run 2026-12-06_02-48-33_branch_speed6_r75, log logs/speed6/branch_speed6_r75.train.log, ETA ~03:06;
  collected to logs/speed6/r75/ (model_399 provisional), then tb_sync_final.py (r75 = stage 18 of the one TB run).
- Live (it 0-211): reward 53 -> 91 -> 81, ep len ~800-870, std 1.88-1.92, anchor 0.016 -> 0.029, fell_over ~0,
  self_collision terminations 0.5-1.25 / it (s75 last-20 mean 0.58): WATCH.
- DECISION reference = s75_300 battery copied from fine_tune_merged logs/speed6/18_E75/eval/S75_300 (identical
  battery code, same seeds, sha 02f40d16; PROVENANCE.json) -> logs/speed6/r75/eval/s75_300; extras (hw subset, yaw,
  wheel contact) run here.
- Gate: fine_tune/eval_r75.py (battery + +20 ms + hw subset CMD_05 WRP_08 CMB_05 CMB_07 CMP_13 HSS_03 WFR_25 WFR_26
  ACT_13 TRQ_19 (WFR_26 report-only: unholdable) + yaw-step + wheel-contact). Queue logs/speed6/r75/eval/queue.sh:
  r75_399 then r75_300, then select vs s75_300 (~04:30).
- REORGANISED (user: "the entire code of fine tune goes to fine tune folder, the code not needed in discarded"):
  fine_tune/ = r75 only (README, eval_r75.py, eval/ probes, tests/); old PBT suite + its tests + select_std.py +
  speed6_robusthope.yaml + run_all's PBT step 18 + the package's PBT env -> discarded_files/code/ (delete.md).
  run_all: step 18 = r75 CHAIN step; step 19 = method A (beta 3.0) std reduction from r75 in r75's env, gated by
  eval_r75.py select --with-std; export cap 7.5. Tests: 287 passed (tests/ + fine_tune/tests/).

## 2026-12-06 03:06-03:15 — r75 trained; renamed; verified end to end
- 03:05:54 r75 DONE (400 it): collected logs/speed6/r75/ (runs/, selected/model_399.pt sha 8b8d1025597a provisional,
  train.log, run_all.log, eval/). Last 25-it means vs s75 at the same iterations: reward ~83 vs ~90 (harder env by
  design), fell_over ~0.005, self_collision terminations ~1.0 vs ~0.6 (judged by the gate, not in training).
- TensorBoard (tb_sync_final.py): one run, steps 0 -> 20311 monotonic, Policy/mean_std at every step; Pipeline/stage
  17 s75 = 19611-19911, 18 r75 = 19912-20311. Reward / episode-length gaps of 40-50 it at the start of EVERY stage
  (no finished episodes after a warm start) — same pattern for all 18 stages.
- RENAMED (user: "not PBT and CDCL fine tune, rename the folder"): fine_tune/ -> r75/ (README, r75.yaml = the config,
  moved from configs/branches/speed6_r75.yaml, eval_r75.py, eval/ probes, tests/). References updated: run_all CHAIN /
  STD, tests, test_self_contained ENTRY, README (organiser-facing: layout, curriculum table steps 18-19, clamp 7.5),
  CLAUDE.md, delete.md, plan doc.
- CONSISTENCY: the run's params/env.yaml carries exactly r75/r75.yaml's values (gap 0.35 / 1.5-7.5 / 2 cols, brake
  0.5 / 5 deg / 2 m/s / 0-1, edge box 0.15 moving >= 2 m/s, box_yaw_p 0, slope_yaw_p 0.7, low_mu 0.2, extra_pairs,
  latency 20 ms); r75.yaml last edited 02:48:20, launch 02:48:33. Code changes since launch: PBT env removal only
  (default off). Tests 287 passed (tests/ + r75/tests/); run_all --dry: steps 0-18 done, 19 TODO.
- Logs: logs/speed6/ holds only stage folders (the top-level console log = byte-identical duplicate ->
  discarded_logs/r75_duplicates_20261206/).
- GATE FIX: hw_readiness_eval exits 2 on its SAFETY_FAIL verdict (a result): eval_r75.hw accepts 0/1/2 and parses the
  "[FAIL] ID" lines. s75_300 subset: fails CMB_07 CMD_05 HSS_03 WFR_25 WFR_26 WRP_08 (= the 2026-12-05 suite). Queue
  restarted 03:09 (s75 extras -> r75_399 -> r75_300 -> select).

## 2026-12-06 03:15 — full gait / failure analysis started (user: "complete analysis of the gait and all points of failure; test on all parameters: ramp, turns ...")
- GPU now: logs/speed6/r75/eval/analysis/gpu_census.sh = train/eval/selfcol_probe.py (512 envs x 1000 steps, training DR,
  self-collision termination off) on s75_300 and r75_399 in s75's env (sw2, the setup of the 2026-12-05 71 / 29
  numbers) and in r75's env.
- CPU after the gate (cap): analysis/cpu_analysis.sh = full 462-scenario hw suite on the gate's choice (s75's: the
  2026-12-05 run, same checkpoint), deploy_audit --slopes --slope-yaw --brake --forces (both), Terrain.py ramp course
  10/15/20/25 deg + obstacles (XT_RAMPS, both, 72 runs).
- Report: r75/eval/analyse_r75.py --a s75_300 --b <choice> (battery, fall anatomy by scenario / corner / roll-pitch /
  speed, gait at speed, hw full diff, audit batteries, ramps, census).
- s75 findings so far (reference data): falls 32/36 with a FRONT-corner payload, >= 4 m/s, mostly roll (21/36); +20 ms
  falls 160/288 (117 roll). Gait: wheels torque-saturated always at speed, calf > 90 % of its speed 31-34 % of the time
  (knee wall), 0 kg all-wheels-off-ground 42-48 %; 10 kg @ cmd 7.5 the stroke COLLAPSES (calf amp 0.30 -> 0.12, leg power
  460 -> 284 W, all-lift 0): the policy gives up above what it can reach (the gap-lane target).

## 2026-12-06 03:35-03:42 — r75_399 battery in: speed veto expected; p75 (payload-only, gap lane only) LAUNCHED (user: "Payload-only run")
- r75_399 vs s75_300 (lat20 / hw / yaw / wheel still running): falls 27 vs 36 (screen), 17 vs 40 (fresh); flat 0 kg
  faster at every cap (7.5: 7.00 vs 6.85); BUT 10 kg flat @7.0/7.5 5.60/4.39 vs 5.91/4.82 (veto < -0.10), obstacle
  speeds cruise55/steer4/stopgo 2.66/3.84/1.98 vs 3.20/4.10/2.24 (veto < -0.15), organiser 10 kg 5.0-7.5 all 0.2-0.56
  below (veto). Audit 274 vs 275/307, slopes 0/72 both. -> r75_399 fails no-speed-loss on payload / obstacle speed.
- GPU census (512 x 1000, training DR, selfcol termination off): sw2 env s75 93 self-contacts / 19 falls vs r75 39 / 8;
  r75 env s75 210 / 39 vs r75 114 / 18 -> r75 halves self-contacts and falls.
- Why the payload fix (M1b gap lane) did not show: smoke had measured launch/share ~3.5 % of the fleet (only flat /
  random_rough columns, dash robots on flat excluded); plan arm A (gap lane alone) was never run; r75's other lanes
  (edge-box, ramps) add time inside impact_relax's zero-reward window (the E75 mechanism, plan 1).
- p75 = plan arm A: r75/p75.yaml = speed6_sw2.yaml + gap {share 0.8, flat/random_rough, 1.5-7.5} only (no latency,
  slopes, edge, brake, slippery). Smoke 512 x 12 it (discarded_logs/smoke_p75_20261206/): exit 0, launch/share
  12.5-13.7 % (~4x r75). Launch 03:37:28: launch_speedlane.sh branch_speed6_p75 r75/p75.yaml s75_300 0.35 7.5 400 7.5
  s75_300 (seed 42, w35), run 2026-12-06_03-37-28_branch_speed6_p75, console discarded_logs/p75_20261206/train.log
  (moved to logs/ only if p75 is chosen), ETA ~04:04.
- Queue: logs/speed6/r75/eval/p75_queue.sh waits for queue.sh "queue done" + p75 model_399, gates p75_399 / p75_300
  (eval_r75.py, 12 workers), then `select --cands r75_300 r75_399 p75_300 p75_399` -> select_all.log. cpu_analysis.sh
  now waits for "p75 queue done" (was queue.log) so <= 14 sim workers hold; it analyses the overall choice.
- If p75 is chosen: train/run_all.py CHAIN step 18 must point at p75 (config r75/p75.yaml, run name, used=N),
  logs/speed6/r75 -> re-collect, tb_sync_final.py; note selection.json "selected" is an iteration only (check "tag").

## 2026-12-06 03:45 — standing instruction (user)
- "keep monitoring and keep applying fixes and make it highly robust with similar speeds; the training that failed put
  its logs in discarded folder; main logs continuous, TensorBoard curves continuous; end-to-end reproducibility."
- r75_399 full gate: +20 ms falls 99 vs 160, hw fails CMP_13 (+WFR_26) vs s75's 5 (+WFR_26) -> CMP_13 new = veto;
  side-face -> fall 5.8 % vs 2.7 %. Rejected runs' run dirs + console logs go to discarded_logs/ once selection is final;
  the chosen step 18 is wired into run_all.py CHAIN, re-collected to logs/speed6/<stage>/, tb_sync_final.py rebuilt.

## 2026-12-06 ~04:00 — fix arms r75b / r75c (user: "improve robustness and speed on obstacles as r75 399 has low obstacle speed ... reduce the falls further"; std reduction only on the user's word)
- Diagnosis (plan 1): obstacle speed is lost inside impact_relax's zero-reward window (all speed terms x 0 for 1.1 s
  after an edge / side-face strike); r75's edge-box lane and ramps raise the time spent there; r75_399 side-face ->
  fall 5.8 % vs 2.7 %.
- Code: speed6_cfg.py impact_relax `scale_by_term` (per-term relax scale; absent = the single `scale`, bit-identical for
  every earlier stage). Tests: r75/tests/test_r75_stage.py +2 (default unchanged; r75b/c differ from r75 only in the
  fix); suite 287 + 2 pass.
- r75b = r75/r75.yaml + M1a (track_lin_vel_x_progress x 0.5 inside the window: pays for regaining speed, not ramming)
  + gap share 0.8 (p75's, ~13 % of fleet). r75c = r75b with edge-box lane off (box_share 0) = attribution.
  Both: warm r75_399 (keeps r75's robustness), KL anchor 0.35 = s75_300 (speed), cap 7.5, 300 it, seed 42, parallel
  on the GPU after p75 (discarded_logs/r75bc_20261206/launch.sh: smoke 256 x 4 each, then launch_speedlane.sh;
  consoles train_r75b/c.log there until one is chosen).
- Gate queue rewritten (p75_queue.sh): p75_399 -> r75b_299 -> r75c_299 (p75_300 dropped: CPU time), then
  select over r75_300 r75_399 p75_399 r75b_299 r75c_299 -> select_all.log; cpu_analysis after "p75 queue done".
- If r75b/c is chosen it becomes step 19 of run_all.py CHAIN (after r75, warm r75_399) and std reduction moves to 20.

## 2026-12-06 04:10 — deadline 14:00; gate rule change (user)
- User: "we have time till 2pm, u can run multiple tests and the best one appends to curriculum and the others go into
  discarded logs. keep improving robustness and reduce falls, self collisions and no stalls, speed with load; speed on
  obstacles can stay in 3-4 range."
- eval_r75.py: LIMITS["obstacle_floor"] = 3.0 -> an obstacle speed passes if >= start - 0.15 OR >= 3.0 (stopgo, whose
  s75 value 2.24 is below the floor, keeps the relative rule). Tests +2 (r75/tests 13 pass). Other vetoes unchanged
  (flat 10 kg cells >= s75 - 0.10, organiser 10 kg >= s75 - 0.15 and >= 0.8 x s75 = no stall, falls, +20 ms, hw).
- Budget: one full gate ~30 min at 12 workers (CPU = bottleneck), 2 training arms in parallel on the GPU.

## 2026-12-06 04:10-04:55 — gates r75_300, p75_399; round 2 launched
- select (r75_300, r75_399): CHOSEN none. r75_300: falls 42+27, +20 ms 137, hw fixes CMD_05 HSS_03 WRP_08 / new CMP_13,
  0 kg 7.28 @7.5, 10 kg org 0.15-0.3 below, audit 271, thigh 29.5 (veto > 28.9). r75_399 also vetoed on thigh 29.8.
- p75_399: falls 49+56 (veto, s75 76), +20 ms 160, hw fails HSS_03 WFR_25 WRP_08 (fixes CMB_07 CMD_05); 10 kg organiser
  = s75 (5.41/5.71/4.86 vs 5.42/5.68/4.69), flat 10 kg 5.88/4.97 vs 5.91/4.82, obstacle 3.06/4.12/2.20, thigh 27.1,
  audit 276, 0 kg @5.5 5.78 (-0.14 veto). => gap lane alone fixes payload / obstacle / heat but not robustness.
- launch.sh bug (fixed by killing the wrapper): `pgrep -f` in a script matches the starting shell's command line if
  it contains the same text; queue2.sh uses ps|grep -F instead. r75b / r75c trained 04:12-04:46 (300 it).
- Round 2 (code: speed6_cfg `self_clearance_weight` key, absent = unchanged; tests r75 + round2 weights):
  r75d = r75b + sustained_torque -3 -> -6 (thigh heat veto); r75e = r75b + self_clearance -1 -> -2 (self-contacts,
  CMP_13 / HSS_03). Warm r75_399, anchor 0.35 = s75_300, 300 it; discarded_logs/r75de_20261206/launch.sh.
- Gates: p75_queue.sh r75b_299 (04:47) -> r75c_299; queue2.sh r75d_299 -> r75e_299 -> select over 7 ->
  select_all2.log; cpu_analysis.sh now waits for "queue2 done".

## 2026-12-06 05:17-05:30 — r75b_299 gate; round 3 launched
- r75b_299: falls 28+25 (+20 ms 116) = 169 vs s75 236; hw fixes HSS_03 WFR_25, new CMP_13 (CMB_07 CMD_05 WRP_08 still
  fail); obstacle 3.01/4.18/2.16 (passes floor / -0.15); organiser 10 kg 5.0-6.5 = s75 level; side-face->fall 0 %;
  thigh 28.67 (ok); audit 277. Vetoes: flat 10 kg @7.0/7.5 -0.24/-0.24, organiser 10 kg @7.0/7.5 5.29/4.41 vs
  5.68/4.69, new hw CMP_13. Closest so far.
- Round 3 (discarded_logs/r75fg_20261206/launch.sh, after r75d/e finish): r75f = r75b.yaml continued from r75b_299
  (+300 it; 10 kg @7.5 rose 4.39 -> 4.58 over r75b); r75g = r75g.yaml (gap lo 1.5 -> 3.0: more commands at the cap)
  from r75b_299. Gates: queue3.sh (after queue2) r75f_299 -> r75g_299 -> select over 9 -> select_all3.log;
  cpu_analysis waits for "queue3 done". If r75f/g wins, the CHAIN is r75 -> r75b -> r75f/g.

## 2026-12-06 05:47-05:55 — r75c_299 gate (best so far); round 4 queued
- r75c_299 (r75b without edge-box lane): falls 36+24, +20 ms 115 = 175 (s75 236); hw fixes CMB_07 CMD_05 WFR_25 WRP_08,
  still fails HSS_03, NEW TRQ_19 (PROVISIONAL paired braking 70 % on 25 deg downhill, 10 kg corner, n=1); flat 10 kg
  7.0/7.5 = 6.04/5.28 (s75 5.91/4.82: payload at the cap FIXED), organiser 10 kg 6.5/7.0/7.5 5.82/5.66/4.95 (>= s75);
  0 kg 7.12 @7.5; obstacle 3.06/4.16/2.17; side-face->fall 0 %. Vetoes: thigh 28.881 vs limit 28.880 (by 0.001) and
  new TRQ_19. => the edge-box lane (M3a) is what cost payload speed at the cap.
- select_all (r75_300 r75_399 p75_399 r75b r75c): CHOSEN none.
- Round 4 (discarded_logs/r75hi_20261206/launch.sh, after r75f/g): r75i = r75c.yaml continued from r75c_299 (+300 it);
  r75h = r75h.yaml (r75c + sustained_torque -6) from r75c_299. queue4.sh after queue3 -> select over 11 ->
  select_all4.log; cpu_analysis waits for "queue4 done" (~08:50).

## 2026-12-06 06:15-06:55 — r75d, r75e gates; GPU census 2; round 5
- r75d (r75b + sustained_torque x2): falls 37+33, +20 ms 126 (196); thigh 29.24 (worse than r75b 28.67: doubling the
  penalty does not cool the thigh; the 5 s probe RMS rises with 10 kg speed at the cap and has ~±0.5 noise);
  10 kg 7.0/7.5 5.54/4.49; cruise55 2.96; hw fails CMB_05 CMB_07 CMD_05 WRP_08. Vetoed.
- r75e (r75b + self_clearance x2): hw fails only WRP_08 (fixes CMB_07 CMD_05 HSS_03 WFR_25, no new: best hw);
  but falls 51+57, +20 ms 138 = 246 (veto), 10 kg 7.0/7.5 5.37/4.52, thigh 29.49, audit 277. Vetoed.
- select_all2 (7): CHOSEN none.
- GPU census 2 (selfcol_probe, r75 env, 512 x 1000; s75 r75_399 b c d e f g h i): self-contacts / falls 220/44, 106/19,
  126/23, 163/23, 122/20, 130/26, 163/24, 118/18, 137/25, 158/21. r75c lineage: more same-side front-rear wheel
  contacts (r75i FR-RR 46, FL-RL 42) and hip-calf ~20 each. logs/speed6/r75/eval/analysis/selfcol2_r75env.{log,json}.
- Round 5 (discarded_logs/r75jk_20261206/launch.sh): r75j.yaml = r75c + self_clearance_weight 1.5; r75j from
  r75c_299, r75k from r75i_299; queue5.sh -> select over 13 -> select_all5.log; cpu_analysis waits "queue5 done".

## 2026-12-06 07:15-07:55 — r75f, r75g gates; census 3; round 6
- r75f (r75b +300 it): fastest (obstacle 3.41/4.12/2.35, flat 10 kg 6.06/5.71, org 10 kg 5.77/5.36, 0 kg 7.21) but
  falls 51+48 (veto), +20 ms 116, thigh 29.82, hw fails CMD_05 HSS_03 WFR_25 WRP_08. Longer training with the s75
  anchor trades the r75 robustness back for speed.
- r75g (r75b, gap lo 3.0): MOST ROBUST: falls 21+12, +20 ms 81 (114 vs s75 236), thigh 27.41, census 118/18; but
  10 kg @7.0/7.5 4.98/4.12 (org 4.80/4.00), cruise55 2.94, audit 268. Vetoed (payload at the cap, audit, obstacle).
- select_all3 (9): CHOSEN none. Census 3 (r75 env): r75j 168/31, r75k 123/26 (self-contacts / falls).
- Round 6 (discarded_logs/r75lm_20261206/launch.sh): r75l.yaml = r75g + edge-box lane off (the change that recovered
  10 kg at the cap in r75b -> r75c); r75l from r75g_299, r75m from r75c_299. queue6.sh -> select over 15 ->
  select_all6.log (~10:45); cpu_analysis waits for "queue6 done".

## 2026-12-06 08:15-08:45 — r75h, r75i gates; census 4
- r75h (r75c + sustained_torque x2): falls 47+47, +20 ms 159 (veto); thigh 29.15 (veto); cruise55 3.26, org 10 kg
  6.5/7.0 6.04/5.82 (7.5 4.65); hw fails CMD_05 CMP_13 WRP_08; audit 270. => the thermal weight does not cool the thigh
  on either base (r75d, r75h); no more thermal-weight arms.
- r75i (r75c +300 it): falls 52+42 (veto), +20 ms 129; hw fails only WFR_25 (no new); 0 kg 7.32 @7.5; 10 kg 5.96/5.16,
  org 5.59/4.84; cruise55 3.12; thigh 28.97. Same pattern as r75f: longer training = speed + hw, more Terrain.py falls.
- select_all4 (11): CHOSEN none.
- Census 4 (r75 env): r75l 146/19, r75m 124/17 (self-contacts / falls; s75 220/44, r75g 118/18).
- Plan if nothing passes by ~10:45: ask the user to choose step 18 from r75c / r75g / best of r75l-m with every check.

## 2026-12-06 09:10-10:35 — r75j, r75k, r75l, r75m gates; nothing passes the strict gate; analysis on r75l
- r75j (r75c + self_clearance 1.5): falls 38+31, +20 ms 138; 0 kg 7.30; cruise55 2.86; thigh 29.55; hw CMB_07 CMD_05 WRP_08.
- r75k (r75i + self_clearance 1.5): falls 56+60 (veto). select_all5 (13): none.
- r75l (r75g + edge-box off, from r75g_299): hw suite: ALL pass (only WFR_26, infeasible); falls 32+40, +20 ms 139 (211);
  flat 10 kg 7.0/7.5 6.13/5.65, org 10 kg 6.5/7.0/7.5 6.04/5.97/5.36 (> s75), 0 kg 7.25, obstacle 3.12/4.05/2.23,
  census 146/19. Vetoes: org 0 kg@3.0 3.01 vs 3.26 and 10 kg@3.0 2.84 vs 3.12 (s75 OVERSHOOTS a 3.0 command by 0.26;
  r75l tracks it - the gate has no tracking-error notion), audit 271 vs >= 272, thigh 29.40 vs <= 28.88.
- r75m (r75c + gap lo 3.0, edge-box off): falls 27+30, +20 ms 137 (194); but 10 kg @7.0/7.5 4.97/4.32, cruise55 2.85,
  new TRQ_19, audit 270, thigh 29.45. select_all6 (15): CHOSEN none.
- cpu_analysis.sh: SEL_OVERRIDE env added; restarted 10:33 on r75l_299 (strongest candidate) vs s75_300.
- Waiting for the user to choose step 18's continuation (r75l recommended); then CHAIN wiring + collect + TB + discard.

## 2026-12-06 10:45-11:05 — round 7 (user: "One more round"; "any more experiments to reduce falls / hw criteria")
- Gait analysis on r75l paused (CPU for gates); restart on the winner after queue7.
- r75n = r75c.yaml (gap lo 1.5) and r75o = r75l.yaml, 150 it each from r75l_299 (discarded_logs/r75no_20261206);
  queue7.sh gates r75n_149, r75o_149 (~11:30, ~12:00) -> select over 17 -> select_all7.log.
- r75p = r75l + latency p_nominal 0.3 (+20 ms on 70 %), r75q = r75l + corner_lane 0.8; 150 it from r75l_299 after
  r75n/o (discarded_logs/r75pq_20261206/launch.sh); then GPU census 5 of r75l n o p q (CPU busy) -> only an arm clearly
  better than r75l gets a CPU gate (~12:00-12:30).

## 2026-12-06 11:05 — deadlines (user): training until 14:00, std reduction until 16:00
- queue8.sh gates r75p_149 and r75q_149 after queue7 (~12:00-13:00) -> select_all8.log. Round 8 on the GPU from ~11:45
  on the best so far, gated 13:00-13:45; final step-18 choice ~13:45, wire CHAIN / collect / TB / discard, launch
  std reduction (run_all step 19) ~14:00 (~1 h train + ~30 min gate); gait analysis on the CPU while std trains.
- Std reduction: WAIT for the user's go (user 11:10), even at 14:00.

## 2026-12-06 11:20 — round 8: yaw at speed (user: "train for slightly more yaw"; "Yes, round 8")
- Diagnosis: at speed the policy almost never gets a yaw command (dash lane straight, gap lane wz 0, the only fast-turn
  lane = edge-box, off since r75c); r75l delivers ~0.20 rad/s of an ordered 1.0 at 5.5 m/s vs 0.54 allowed by the
  2.943 m/s^2 envelope. Envelope kept (main fall mode = roll with a front-corner payload).
- Code: speed6_cfg `edge.lane_cols` (terrain names for the edge lane's commands; absent = the box columns,
  bit-identical; edge_reset spawns unchanged). Test r75/tests test_yaw_lane_cols; suite 291 pass.
- r75r = r75l + edge lane 20 % on flat / random_rough (moving >= 2 m/s): turns up to the envelope, diagonals,
  compound, sprints; r75s = same at 10 %. 150 it from r75l_299 after r75p/q (discarded_logs/r75rs_20261206).
  queue9.sh (after queue8) -> select over 21 -> select_all9.log (~14:00). Keep only if the yaw-step ratio improves
  and steer4 / total falls do not rise.
- Export-only envelope test (--lat-acc 3.5, other session's proposal): CPU-only, after the gates, on the winner.

## 2026-12-06 11:15 — base switched to r75g (user: "r75g is much more stable than r75l, continue training with it instead of l")
- Stopped: r75p / r75q (just launched from r75l; run dirs + logs -> discarded_logs/r75pq_20261206/), the round-8
  launcher on r75l (r75r / r75s never trained; configs r75/r75r.yaml, r75s.yaml unused), queue7 (r75o_149 trained, not
  gated), queue8, queue9. r75n_149's gate (from r75l) finishes and is kept for the record.
- New, all 150 it from r75g_299 (discarded_logs/r75tuvw_20261206/launch.sh): r75t = r75g + latency p_nominal 0.3,
  r75u = r75g + corner_lane 0.8, r75v = r75g + edge lane also on flat / random_rough (edge.lane_cols: yaw at speed,
  box lane kept), r75w = r75g continued (control). queue10.sh gates t, u, v, w (~11:37 -> ~13:40) -> select_all10.log.

## 2026-12-06 11:37-12:10 — r75n, r75t gates; census 6
- r75n_149 (r75l + gap lo 1.5): Terrain.py falls 13+15 (lowest ever), +20 ms 106 (134 total); org 10 kg 6.5/7.0/7.5
  5.54/4.88/4.14, flat 10 kg 5.23/4.27 (veto); obstacle 3.09/4.20/2.21; new CMP_13 (veto); audit 274; thigh 29.07.
- r75t_149 (r75g + latency 70 %): hw ALL pass, audit 277, flat 10 kg 6.10/5.61, org 10 kg 5.92/5.44, obstacle
  3.37/4.05/2.32; but falls 56+42 = 98 (veto), +20 ms 147 (more delay training did NOT help), thigh 28.92 (+0.04),
  org @4.0 4.50/4.39 vs 4.67/4.54.
- Census 6 (r75 env): r75g 164/20 (census 2 gave 118/18: same checkpoint, ±40 contacts -> census only coarse),
  r75n 123/17, r75t 164/24, r75u 130/21, r75v 167/29, r75w 135/22.
- Pattern: payload at the cap vs Terrain.py falls trade off (robust end r75g / r75n; fast-payload end r75l / r75t).
- 13:01 peer session (seedha_chalan gate, 12 workers) asked main to hold after r75u; r75v's gate was already running. queue10 replaced by queue11.sh: r75v -> wait for 'seedha queue done' (10 min timeout if it never starts) -> r75w_149 -> select_all10.log (~14:10).
- 13:19 r75v_149 gate HUNG at screen288 287/288 (pool deadlock since 12:43; peer session spotted it): killed eval tree + queue11 (log kept in discarded_logs/r75tuvw_20261206/r75v_149_hung_eval.log). queue12.sh: seedha gate -> r75v_149 again (screen resumes from partial) -> r75w_149 -> select_all10.log (~14:40).
- 13:46 queue12 and the peer seedha gate died ~13:38 (no OOM; likely killed by name). Sibling worktree xterra_final_submission now runs PBT training (2 x 4096 GPU) + logs/finetune/FT2/queue.sh, which waits for 'queue10 done' in our queue11.log. Restarted as queue13.sh: r75v_149 (resume) -> r75w_149 -> select_all10.log -> marker to queue11.log (~14:45).
- 13:50 STOP (user via the seedha_chalan_master / FT2 session, 13:46: 'start this training right now, stop everything else'): that session stopped queue12, seedha_300 and queue13 (r75v_149 gate). Main relaunches nothing until the user says so. Still to gate: r75v_149 (screen288 partial 287 rows; resumes), r75w_149; then select_all10. r75l stays the recommended step 18; CHAIN / TB wiring not done yet.
- 13:55 user: 'Finish r75 after FT2'. queue14.sh waits until no FT2 queue / training / evaluation runs (2 idle checks, 60 s apart), then r75v_149 -> r75w_149 -> select_all10.log -> marker in queue11.log. Then: CHAIN / collect / TB / discard (step 18 choice to the user), std reduction on the user's go.
