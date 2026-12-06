# Vendored evaluator: Terrain.py at commit 6f3d298 (team-written stress test, not an organiser script)

Exact, unmodified copy of the files Terrain.py needs from `scripts/` and `xterra_loco/mjlab/assets/dhav1w/` at commit
`6f3d298` (branch `ultimate_test`, written by this team; git authors team-8914 / team-8914), as used by every gate of the
E2E run since iteration 0. Extracted with `git archive 6f3d298 scripts xterra_loco/mjlab/assets/dhav1w`.

**Pruned 2026-11-29 23:35 (user request):** the 22 files in `REMOVED.txt` (other evaluators, teleop, URDF, a duplicate
constants file, 12 unused height maps) are not opened by any Terrain.py run (traced with `strace`, C-level opens
included, on the headless, broad and latency-sweep runners). `_rc_input.py` / `rc_calibrate.py` stay (Terrain.py
`--rc`). Check after pruning: S2 gate 1500's recorded rows (seed 200, all three scenarios) reproduced byte-identically.
Restore any file with `git show 6f3d298:<path>`.

- Why here: the run and its tests must not read files outside this repository. Before 2026-11-29 22:40 the tools
  read a shared `xterra_ultimate_test` worktree outside the repository (it that was switched to another branch at 19:11 and lost
  Terrain.py) and then a `git archive` extract in the git-ignored `.cache/terrain_ref/`.
- Used by `train/run_pipeline.py` (`gates.terrain_dir`) and every `train/eval/terrain_*.py` tool (default of
  `XT_ULTIMATE_TEST`). Our patches (headless viewer, scripted keys, actuator law, sensitivity knobs) are applied at
  run time inside the worker process by those tools; nothing in this folder is edited.
- `tests/test_pipeline.py::test_vendored_evaluator_matches_pin` checks every kept file is byte-identical to `6f3d298`
  and that only the files in `REMOVED.txt` are absent.
- Terrain.py writes `xmls/scene_terrain_gamma_hl<pid>.xml` here while it runs (git-ignored).
- The code and robot description are xTerra's (licence: `xterra_loco/mjlab/assets/dhav1w/LICENSE`); kept in this
  private repository for evaluation only.
