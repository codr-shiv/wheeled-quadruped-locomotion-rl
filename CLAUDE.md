# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Final submission branch (`final_submission`) of team 8914's DHAV-Hy (xTerra wheeled-legged quadruped) high-speed
locomotion policy. One blind RL policy, 50 Hz, 360-d input (6 x 60 proprioceptive history, layout from `deploy.yaml`)
-> 16-d output (12 leg position targets + 4 wheel velocity targets). `README.md` is the organiser-facing document;
keep it factual and in sync with the code.

## Commands

```bash
conda activate dhav                                   # python 3.12, mjlab 1.5.3, rsl_rl, torch
OMP_NUM_THREADS=1 python -m pytest -q tests/          # full CPU test suite
OMP_NUM_THREADS=1 python -m pytest -q tests/test_xt_curve.py::<name>   # one test
python runners/policy.py final.pt && python scripts/export_final.py --check final.pt   # final.pt loads, 360 -> 16
python train/run_all.py --dry                         # training plan / which steps are done
python train/branches/tb_sync_final.py                # rebuild logs/tensorboard/curriculum (one continuous run)
```

Evaluation commands (Terrain.py broad screen, deploy audit, MuJoCo viewer) are in `README.md` → Evaluation.

## Architecture

- `xterra_loco/` — the training stack (mjlab env + rsl_rl PPO). Task configs in
  `xterra_loco/mjlab/tasks/velocity/config/dhav1w/` (registry imported by every training); reward/termination terms in
  `.../velocity/mdp/` (`deploy_terms.py` holds `cg_guard`, the novelty). Robot asset + all physical constants in
  `xterra_loco/mjlab/assets/dhav1w/` (`dhav1w_constants.py`, `xt_curve_actuator.py`; separate non-Apache licence).
- `train/run_all.py` — single entry point for the whole curriculum from iteration 0: runs `train/run_pipeline.py`
  (stages S0–S4V, values in `configs/pipeline.yaml`), then the speed-6 chain and std reduction via
  `train/branches/launch_speedlane.sh` / `launch_conv2.sh` (values in `configs/branches/speed6_*.yaml`). Each stage
  warm-starts from the previous stage's *selected* checkpoint; resume skips finished steps.
- `scripts/mjlab/train.py` — the PPO launcher everything calls. `scripts/export_final.py` builds the TorchScript
  `final.pt` (zero-command wheel lock + heading hold (gain 2.0) + command clamp (vx -1.5..7.0, vy ±1.0, wz ±1.5 m/s, rad/s) + lateral-acceleration envelope + actor). `scripts/rewrap_final.py` rewraps an existing final.pt without re-exporting.
- `runners/` — deployment-side loader and 50 Hz inference loop; must load `final.pt` with no repo dependencies.
- `logs/` — only the path S0 → C75: per-stage run artefacts (`pipeline/`, `speed6/<NN>_<STAGE>/`), the continuous
  TensorBoard run, `STAGE_NAMES.md` (old → new names), and `eval/EVALUATION.md` once `run_all.py --export` has run.
  Off-path runs live in `discarded_logs/` (kept, never deleted).
- `submission/` — copies of the shipped policy; must match root `final.pt` / `deploy.yaml`.
- `third_party/xterra_ultimate_test/` — vendored Terrain.py stress test; only the 2026-12-04 wheel patch (35 rad/s, listed in its `PINNED_COMMIT`) is allowed.
- `delete.md` — files verified unused (not deleted); update it rather than deleting code.

## Invariants (enforced by tests)

- Leg motors follow the official XTerra curve (tau = min(38.71, 53.34 − 0.9759w − 0.04997w²), w ≤ 24.3 rad/s; knee
  2·tau(2w)); `deploy.yaml` always carries the new-curve numbers. Wheels: DC law, 14 N·m, 38.85 rad/s no-load,
  35 rad/s actual (3.01 m/s), damping 0.0339 (organisers 2026-12-03). The old 45 / 40 rad/s (3.44 m/s) wheels exist only
  as `XT_WHEEL_ERA=w40` for rebuilding S0 → SX; the wheel action clip stays ±45 rad/s (policy I/O contract).
- PD gains, efforts, armature, stance, action scales and the collision model are fixed
  (`tests/test_constants_consistency.py`, `tests/test_motor_law_everywhere.py`).
- Never lower the stance for stability.

## Wheels 33–35 rad/s (organisers, 2026-12-03) and the training path after SX

- `dhav1w_constants.py` / the MJCF carry the new wheels: `WHEEL_NO_LOAD_SPEED = 38.85`, `WHEEL_MAX_SPEED = 35.0`,
  `WHEEL_ROLL_LIMIT = 3.01`, damping 0.0339. `XT_WHEEL_ERA=w40` (45 / 40 / 3.44, damping 0.03388889) is set by
  `train/run_all.py` only for the pipeline S0–S4V and steps 08–13 (S5A … SX), which were trained on those wheels;
  every later step and every evaluation uses the default w35. Nothing else may carry the old values.
- Stage names (user 2026-12-05, all caps, used everywhere: folders, run names, configs, TensorBoard tags, docs):
  S0 … S4V, S5A (was A2), S5P (P), S6 (stage1), S7 (stage2), S8 (stage4), SX (X2), SW1 (m4), SW2 (m5), S70 (hi7),
  S75 (hi75), E75 (edge stage on S75), C75 (action-std convergence of E75). Map: `logs/STAGE_NAMES.md`.
- Path after SX (`train/run_all.py`, `CHAIN`): 14 SW1 (35 → [33, 35] rad/s over 300 it, mixed damping / v_nl
  plant), 15 SW2 (cap 6.5), 16 S70 (cap 7.0), 17 S75 (cap 7.5, model_300) — docs/speed6/REPRODUCE_SX_TO_S75.md;
  18 E75 (configs/branches/E75.yaml, 400 it, anchor 0.35 to S75_300; checkpoint from logs/speed6/18_E75/selection.json)
  and 19 C75 (launch_conv2.sh on E75's selected checkpoint, beta 0.3, 1200 it) — docs/speed6/REPRODUCE_SX_TO_C75.md.
  C75 is launched only on the user's go-ahead. The robustness fine-tunes (PBT suite, incl. the E2E-PBT task code that
  sat in `e2e_env_cfg.py` / `__init__.py`) and the action-std tests on S75 are off the path: code in
  `discarded/finetune_after_hi75_20261205/`, logs in `discarded_logs/` — kept, not imported by anything.
- Evaluation on the reduced wheels: `XT_EVAL_WHEEL_WMAX=34 XT_EVAL_WHEEL_MODE=damping|vnl` (`train/eval/wheel_eval_hook.py`,
  also wraps `MjSpec.compile` for payload scenes).
- Every script puts this repo first on `sys.path` (the dhav env's editable `xterra_loco` points at another worktree);
  `tests/test_self_contained.py` enforces it.

## Working rules for this repo

- Never push, and leave `main` alone unless the user says otherwise (2026-12-03); commit on `final_submission`.
- Ask before launching any training; cap simulation load (≤ ~14 sim workers total).
- Commit only on the user's word; never push without it. `main` still holds an older `final.pt` — merging
  `final_submission` into `main` is the user's decision.
- Sibling worktrees under `../` (`git worktree list`) each hold a branch's live work; `xterra_ultimate_test` is
  never touched.
- Live state of the wheel-limit work: `docs/handover/e2e_live/WHEEL34.md` (event log) and `WHEEL34_IMPROVEMENT_PLAN.md`
  (gait analysis and plan). Update them after every result, launch or decision; the user switches agents.
- Handover / history: `docs/handover/` (`e2e_live/` has the detailed state files), `docs/CURRICULUM_S0_S4V.md`,
  `docs/speed6/SPEED6_REBUILD.md`.
