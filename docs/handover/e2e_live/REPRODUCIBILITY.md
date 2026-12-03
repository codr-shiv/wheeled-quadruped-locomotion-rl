# Is the live run reproducible? (audit 2026-11-29 21:30)

**Verdict: yes as a procedure (same code path, config, seed, data and selection rules from one command), not
bit-for-bit.** Two gaps must be closed before `final.pt` is committed (section 3).

## 1. What was checked

| check | how | result |
|---|---|---|
| Resolved training config constant within each stage | `params/env.yaml` and `params/agent.yaml` of every run dir in `state.json` `run_dirs` (S0: 5 dirs from 11:04, S1: 5, S2: 2), diffed with run-specific keys (seed / run name / resume / max_iterations / paths) removed | **0 differing lines** in every pair, including S0's first segment (11:04, before provenance existed) |
| Code between restarts | `logs/pipeline/<stage>/provenance/*/code_snapshot.tar.gz` (8 snapshots, 15:07-20:36), consecutive diffs | Only `symmetry_dhav1w.py` (docstring only), `train/run_pipeline.py`, `train/eval/tb_sync.py`, tests: orchestration, not training |
| Config between restarts | provenance `pipeline.yaml` diffs | `gates.terrain_ref` pin (evaluation), S1 `iterations` 8000 → 6000 (user decision, now in the config), `total_iterations`, `s6_caps` → `s6_steps` (user decision, S6 not reached yet) |
| Working tree vs last snapshot | file compare | `train/run_pipeline.py` (`final()` clamp variants) and `configs/pipeline.yaml` (`final.vx_clamps`): both final-stage only, not yet loaded by the live orchestrator |
| Evaluator | `gates.terrain_ref: 6f3d298` | vendored unmodified in `third_party/xterra_ultimate_test/` (since 22:40; byte-identical to the commit, test-checked; reproduces the recorded S2 gate 1500 rows exactly; opens no file outside the repo) |
| Dependencies | `requirements.txt` vs the `dhav` env | exact pins, all match (mjlab 1.5.3, mujoco 3.10.0, mujoco-warp 3.10.0.3, warp 1.15.0, rsl-rl-lib 5.4.0, torch 2.13.0) |
| Seeds | `configs/pipeline.yaml` | training seed 42; terrain generator seed 42; Terrain.py seeds 200-223 (gates), 200-295 (selection), 300-395 / 400-495 (final) |

## 2. Why it is not bit-identical (inherent, state it in the report)

- GPU (mujoco-warp, cuDNN) reductions are nondeterministic, so a re-run diverges within a few iterations.
- The run was interrupted and resumed 11 times (S0 r1-r4, S1 r1-r4, S2 r1-r2, S3 r1: stale code, the 13:20 crash, the S1
  false alarms, the evaluator pin, the S1 cut, S6 code, the 21:40 selection guard + final clamps, the 22:49 in-repo evaluator + S6 selfcol check). A resume restores weights, optimizer, curriculum and terrain levels but resets all
  environments and the RNG, so the trajectory differs from an uninterrupted run. The procedure is the same.
- S1 contains one rollback the current code would not do: the old `hard_failure()` false alarm reverted 462 → 400
  and later archived a premature S2 (`logs/pipeline/_aborted_20261129_S1_false_alarm/`). The fixed detector does
  not fire on the same data (replayed).
- Stage selection is deterministic given the checkpoints (Terrain.py is deterministic per seed), but the
  checkpoints themselves differ between runs, so a re-run selects a statistically similar, not identical, policy.

## 3. Gaps to close before `final.pt` is committed

1. **Nothing of the run is committed yet.** Last commit `071c281`; uncommitted: `train/run_pipeline.py`,
   `configs/pipeline.yaml`, `tests/test_pipeline.py`, `train/eval/tb_sync.py`, docs, and untracked
   `logs/pipeline/S1/{selected,runs,carried_ranges.json,selection/*.json}`, `logs/pipeline/S2/`. The guidelines
   require every file needed to reproduce `final.pt` in the repo: commit code + config + `logs/pipeline/` on the
   user's word.
2. **S0 iterations 0-4400 have no code snapshot** (provenance was added at 15:07). Mitigated: their resolved
   env / agent configs equal the later ones (section 1), and the changes made in that window per the handover
   (resume terrain restore, gate collection, S6 tag, freeze params, state path) are resume / orchestration code.
   Residual risk: a change inside a reward or env function body that leaves the resolved config unchanged would not
   show up. None is recorded; state the gap in the report.

## 4. Rule for any further change (keeps "one command reproduces it" true)

- Change training behaviour only **at a stage boundary**, through `configs/pipeline.yaml` (or code read by the
  stage's env), logged as a `[decision]` line. A change in the middle of a stage cannot be expressed by the config
  (it would need "0.3 until iteration N, then 0.6") and breaks the one-command reproduction.
- Hence: the corner-lane fix (S1_FALLS_DIAGNOSIS.md) and any self-collision fix go in from **S3 on**, or S2 is
  re-run from S1's selected checkpoint with the new value. They do not go into the running S2.
- Offline tests (`analysis/corner_lane_test/`, `analysis/selfcol/`) are outside the pipeline and are not part of
  `final.pt`'s lineage.

## 5. Restart of 2026-11-29 21:40 (verified)
- Stopped right after S2 `model_1600`, `[decision]` logged while stopped, resumed with `--resume true --load_run ..._e2e_S2_r1 --checkpoint model_1600.pt`; speed curriculum (cap 4.19) and terrain levels (5.77) restored.
- New run dir `..._e2e_S2_r2`: `params/env.yaml` and `agent.yaml` identical to `_r1` (0 differing lines); `stage_env.json` unchanged; provenance `S2/provenance/20261129_214008/` contains the new `run_pipeline.py` (`gave_up_speed`, `final_variants`, `final_pick`) and `configs/pipeline.yaml` (`gates.min_top_speed_0kg`, `final.vx_clamps`).
- Both changes are orchestration only (selection and final export); training is unchanged.

## 6. Restart of 2026-11-29 22:49 (verified): everything inside the repository
- Terrain.py vendored unmodified at `third_party/xterra_ultimate_test/` (git archive of `6f3d298`: `scripts/` and `xterra_loco/mjlab/assets/dhav1w/`, 57 files, 12 MB). `run_pipeline.terrain_ref_dir()` reads only `gates.terrain_dir`; every `train/eval/terrain_*.py` tool defaults to it; no code path reads `~/` or `.cache/`.
- Checks: `test_vendored_evaluator_matches_pin` (byte-identity), `test_terrain_ref_pinned` (inside the repo), `test_eval_tools_default_to_repo`; with `XT_ULTIMATE_TEST` unset the copy reproduced S2 gate 1500's recorded rows exactly (4 runs, 3 scenarios) and an audit hook saw no file opened outside the repo.
- S6 step acceptance gained the self-collision probe (`train/eval/selfcol_probe.py`, `gates.selfcol`, `ww_worse`).
- Stopped after S3 `model_100`, `[decision]` logged, resumed `--resume true --checkpoint model_100.pt`; `params/env.yaml` / `agent.yaml` identical to the first S3 segment; provenance `S3/provenance/20261129_224956/` holds the new code and config.
- Incident during the work: a trace script of mine overwrote `logs/pipeline/S2/gates/1500/export/final.pt` (22:36); restored by re-running the gate's export from `model_1500.pt` (weights and outputs identical to `S2/selection/exp_1500`); the selection itself used its own exports and was not affected.

## 7. Restart of 2026-11-30 00:40 (verified): broad screen from S3, P1
- Stopped 00:40:25 right after S3 `model_2800` (intact, no gate or selection running), `[decision]` logged while
  stopped, restarted; new run dir `..._e2e_S3_r2` resumed at 2800: `params/env.yaml` / `agent.yaml` identical to `_r1`
  (0 differing lines), `stage_env.json` unchanged, terrain levels restored (5.80), ADR ranges carried (kp 0.75-1.15,
  effort 0.85-1.15, wheel spin to 0.05). Provenance `S3/provenance/20261130_004034/`.
- Loaded: P1 (`gates.s6_speed_progress`), `gates.screen = {S0, S1, S2: pinned, default: broad}` (user 00:25: no
  retraining; S0-S2 stay as chosen by the pinned screen, recorded here so one command reproduces the run), gates record
  `screen`; S3 gates 500-2500 re-run on the broad screen with the audit / speed probe reused (pinned results kept as
  `gate.pinned.json`, `pinned.terrain.json`). Gate 500: pinned 21/72 -> broad 11/72 (cruise 3.78 -> 3.99).
- Gap to state in the report: the S0-S2 selections used the pinned screen (one corner, fixed friction); their broad
  re-score (`analysis/broad_rescore/`) is reported, not acted on.


## 8. Stages S4S / S4T / S4V and the export wheel lock (2026-12-01)
- S4S, S4T, S4V are `configs/pipeline.yaml` stages (tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4S/-S4T/-S4V`, built
  only from the config in `e2e_env_cfg.py`); S0-S4 environments are unchanged (identity test, 0 diff lines).
- The wheel lock is part of the export contract: `run_pipeline.export()` adds the flags from `export.wheel_lock`, and
  the screens' `eval_screen.sh` reads the same flags (`run_pipeline.py export-flags`), so screens, gates and selection
  judge the same file that would ship. `deploy.yaml` records `wheel_lock`.
- Slope battery in gates: `gates.slope_angles` (15 / 20 / 25).
- Screens (`branch_*`) only choose values; the pipeline then trains each stage from the frozen previous one.
- 2026-12-01 additions to the contract:
  - `slope_tilt.yaw_track` (S4T+), `speed.same_side.enabled`, `export.wheel_lock.w_eps` / `brake_k`, `gates.gate_last`,
    `gates.s4v_ww`, S4V iterations 2000 (total_iterations 30500); the pick scripts `train/branches/pick_*` hold the
    rules that chose them.
  - Tests: 229 pass.
