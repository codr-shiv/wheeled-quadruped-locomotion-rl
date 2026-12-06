# Incidents during the run (cause → fix → recovery)

## 1. Stale code in the live orchestrator (S0, ~12:00-15:00)
- **Cause:** code fixes made after launch were not loaded, because Python had loaded the module at start.
- **Fix and recovery:** restarted at checkpoints 1800, 2400 and 4400. Resume now also restores terrain levels
  (`_restore_terrain` in `xterra_loco/mjlab/rl/runner.py`).
- **Lesson:** any code change needs a restart right after a checkpoint, logged.

## 2. Gate results dropped or duplicated (S0)
- **Cause:** the finished gate was collected only after the next gate started, so the result was lost, and the same
  gate was queued twice.
- **Fix:** collect before start, `_iter` on the thread, dedupe by iteration.

## 3. System crash 13:20 (kernel soft lockup after an iwlwifi hang)
- **Damage:** ~40 iterations lost (resumed from model_3900), and `state.json` was zero-filled.
- **Recovery:** `state.json` rebuilt from the run dirs, `gate.json` files and `pipeline.log` (the corrupt copy is kept).
- **Fix:** `save_state` writes with fsync and keeps a `.bak`, and `load_state` falls back to it. The units are
  persistent (boot-enabled, linger, Restart=on-failure).

## 4. S1 false "hard failure" twice (16:38, 17:00)
- **Cause:** the −250 fall penalty appearing in S1 raises the value loss (a rare, large return target). The detector
  treated value loss > 5× median plus a std rise as collapse, although training falls stayed low.
- **Effect:** premature S1 selection (model_500, cap 4.19) and an S2 start.
- **Fix:** `hard_failure()` now needs the recent *median* value loss > 5× the stage median AND std +25 % AND real
  degradation (falls ≥ 2× and +0.05 over the early level, or reward < 50 % of peak), or a reward collapse.
- **Recovery:**
  - archived to `logs/pipeline/_aborted_20261129_S1_false_alarm/`;
  - S2 run dir renamed `*_ABORTED-premature-S2`;
  - S1 resumed from model_900 at 17:20.

## 5. Terrain.py vanished at 19:11 (S1 gate 4500 logged "falls 0/0 → IMPROVED")
- **Cause:** someone switched the shared worktree `<xterra_ultimate_test checkout>` from `ultimate_test` to
  `constrained_test`. `Terrain.py` and `_ps_dr.py` disappeared, the Terrain screen raised `ModuleNotFoundError` in
  every worker, `summarize_terrain` returned 0 runs, and `improved()` took 0 falls as the best ever. Selection
  (fewest falls) would have picked it.
- **Fix (`train/run_pipeline.py`):**
  - `terrain_ref_dir(P)` extracts `gates.terrain_ref: 6f3d298` (the commit every earlier gate used; HEAD of that
    worktree from 2026-11-28 11:03 to 2026-11-29 19:11) via `git archive` into `.cache/terrain_ref/6f3d298a7e3c/`.
    `terrain()` sets `XT_ULTIMATE_TEST` to it.
  - `gate_valid(g)`: a gate with 0 runs or `invalid` is never improved or selected. The gate is retried 3×, then
    recorded as invalid. A cached invalid `gate.json` is renamed `gate.invalid.<ts>.json` and re-run.
  - Tests: `test_zero_run_gate_is_invalid`, `test_terrain_ref_pinned`.
- **Recovery:** restarted 19:37 after model_5000. Gate 4500 re-ran to 63/72.
- **Manual viewing** needs the same pin: `XT_ULTIMATE_TEST=$PWD/.cache/terrain_ref/6f3d298a7e3c` (see COMMANDS.md).

## 6. TensorBoard showed the bogus 0-fall point after the gate re-run
- **Cause:** `tb_sync.py` was append-only (a cursor of written gates), so the re-run gate never replaced the old point.
- **Fix:**
  - `_gate_scalars` skips 0-run or invalid gates;
  - `sync()` keeps an mtime per synced `gate.json` (`gate_sig` in `logs/tensorboard/pipeline/_cursor.json`) and
    rebuilds everything if any changed or vanished;
  - module-level `import shutil`.
- **Recovery:** rebuilt at 20:23. The old copy was first left inside the logdir as `_old_pipeline_2023`, which drew a
  second line on every chart. It was moved to `logs/tensorboard_archive/pipeline_before_gate4500_fix` (git-ignored).

## 7. S1 speed cap stalled at 4.44 (not a bug)
- The promotion rule needs a pooled top-band error < 0.20 over 3 windows. S1 sat at 0.21-0.27 from ~1250, with 2
  demotions.
- S1's exit (`cap_at_max_1500`, cap 5.5) became unreachable, so the user cut S1 to 6000.
- The S6 design then changed to 0.25 m/s steps.

## 8. Gate 1500 export overwritten by an analysis script (2026-11-29 22:36)
- **Cause:** a trace script called `terrain_headless.run_one` in-process (it sets `sys.argv` to the Terrain.py command
  line) and then wrote its JSON to `sys.argv[2]`, which had become the model path:
  `logs/pipeline/S2/gates/1500/export/final.pt`.
- **Recovery:** re-exported from `model_1500.pt` with the gate's exact command; weights and outputs identical to
  `logs/pipeline/S2/selection/exp_1500/final.pt`. The running selection used its own exports and was unaffected.
- **Lesson:** never write to `sys.argv[...]` after calling `run_one`; write outputs to explicit paths.

## 9. Branch evaluation waited for a checkpoint that never comes (2026-11-29 22:05)
- **Cause:** `--max_iterations 500` makes the trainer's last save `model_499.pt`, not `model_500.pt`; the queued
  evaluation unit waited for `model_500.pt`, then exited as failed when the trainer ended.
- **Fix:** evaluated `model_499.pt` by hand (`xt-cornertest-eval2`); noted in COMMANDS.md.

## 10. Two PC crashes during S3's selection (2026-11-30 ~01:21 and ~01:28)
- **What:** the machine went down twice; the journal ends abruptly (no OOM, no kernel panic). A CPU machine-check error
  ("mce: Hardware Error") was logged at 2026-11-29 23:06. Both crashes were at the run's highest CPU load: 12 gate +
  6 re-score simulation workers + GPU training (the re-scores ran at 18 workers with the user's OK).
- **Lost:** nothing of training (S3 had ended at 3500; all checkpoints load). Each reboot auto-resumed S3 for ~20
  iterations past the cap (segments `_r3`, `_r4`; nothing selected from them). The broad selection and the re-scores
  resumed from their `.partial.jsonl` files (only the 1-2 runs in flight were redone).
- **Fix (user):** `gates.workers` 12 -> 8; the re-scores run one at a time on 2 workers (unit `xt-broad-seq`,
  `analysis/broad_rescore/resume_sequential.sh`): <= 10 simulation workers in total. `[recovery]` and `[decision]` lines
  01:32; P2 loaded at the same restart. `lm-sensors` is not installed, so CPU temperature could not be checked.

## 11. S5 kept no latency step; S6 had no reference gate (2026-11-30 04:19, fixed 04:23)
- **What happened:** P3's first step S5_25 (latency up to 25 ms, 500 iterations from the S4 winner) was REJECTED:
  0 ms 26/288 vs the S4 winner's 9/288 (significantly worse), 40 ms 185/288 vs 157/288, cruise 3.80 vs 3.93. By the
  rule, S5 = the S4 checkpoint (latency kept at the nominal 5-20 ms; S6 trains with `loop_latency_ms` [20, 20]).
- **Bug found:** S5 then had no `winner_gate`; `run_s6` compares every S6 step with it, so every step would have been
  REJECTED as "no gate to compare" (S6 ends with nothing; P1 and the selfcol check never run). The S4 gate itself has no
  latency screens (S6 compares `lat40_falls`).
- **Fix:** `s6_reference()`: when the S5 winner has no gate with latency screens, it is gated once as an S5 gate
  (`S5/gates/1500/`, broad screen, 40 ms and 20+20 ms) and used as S6's reference. Test
  `test_s6_reference_when_s5_kept_no_step`; 149 tests pass. Orchestrator stopped right after S6_4.44 model_100,
  `[recovery]` logged, restarted.
- **For the user (not changed, needs a decision):** the S4 winner falls 157/288 (55 %) at 40 ms actuator delay on the
  broad screen; the one latency step tried made both 0 ms and 40 ms worse. Note the comparison is against a best-of-3
  winner (S4's other candidates fell 35-36/288 at 0 ms), so a single 500-iteration step is judged against a lucky draw
  ("winner's curse"); P3 may be too strict. Options for the morning: accept S5 as is; or re-run S5 with more iterations
  per step / several candidates per step. latency at 40 ms is checked again in `final`'s latency sweep.

## 12. S6 cap steps never raised the cap (found 2026-11-30 05:00, fixed 05:04 / 05:15)
- **What happened:** S6_4.44's env set `XT_E2E_CAP=4.44`, but its warm start with `XT_CARRY_CURRICULUM=1` restored
  S5's speed-curriculum state, `lin_vel_x [-1.5, 4.19]`, over it. The step trained at 4.19 for all 500 iterations
  (`lin_vel_x_max` 4.19 in all 524 windows; selection logged "cap 4.19": 42/288, cruise 4.04). P1 would have rejected it
  (no speed gain) and ended S6 with nothing; every later step would have had the same problem.
- **Fix 1 (`deploy_terms.raise_to_floor`):** when a carried / resumed curriculum is installed, the forward cap is
  never below the stage's floor (= the frozen cap from S2 on). S2-S5 (floor = the restored 4.19) and S0/S1 (floor = the
  wheel limit) unchanged. Test `test_raise_to_floor`. GPU check of the real S6_4.44 warm start: range (-1.5, 4.19)
  without the fix, (-1.5, 4.44) with it.
- **Second mistake (mine, 05:04):** I archived the bad run by renaming its dirs `*_ABORTED-cap4.19`, but
  `run_dirs()` globs `*_e2e_S6_4.44*`, so the "re-run" resumed from the aborted model_500 and ended after 21 iterations.
  **Fix 2:** `run_dirs()` ignores names containing ABORTED (test `test_run_dirs_ignore_aborted`); archives moved out of
  `logs/him_rsl_rl` into `logs/pipeline/_aborted_20261130_S6_4.44_trained_at_cap_4.19/`. (The older
  `..._ABORTED-premature-S2` dir never matched: no `_e2e_S2` in its name.)
- **Recovery:** stopped 05:02 (before the verdict) and 05:14 (during the contaminated end gate); `[recovery]` lines;
  S6_4.44 re-run fresh at 05:15 (`..._05-15-08_e2e_S6_4.44`, iteration 0, `lin_vel_x_max` 4.44 verified). S6's
  references (S5 winner gate, selfcol, top speed) are unaffected and reused. 151 tests pass. Cost: ~55 min.
