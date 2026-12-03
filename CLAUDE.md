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
- `logs/` — per-stage run artefacts (`pipeline/`, `speed6/`), the continuous TensorBoard run, and `eval/EVALUATION.md`.
- `submission/` — copies of the shipped policy; must match root `final.pt` / `deploy.yaml`.
- `third_party/xterra_ultimate_test/` — vendored Terrain.py stress test; do not modify.
- `delete.md` — files verified unused (not deleted); update it rather than deleting code.

## Invariants (enforced by tests)

- Leg motors follow the official XTerra curve (tau = min(38.71, 53.34 − 0.9759w − 0.04997w²), w ≤ 24.3 rad/s; knee
  2·tau(2w)); `deploy.yaml` always carries the new-curve numbers. Wheels: DC law, 14 N·m, 45 rad/s.
- PD gains, efforts, armature, stance, action scales and the collision model are fixed
  (`tests/test_constants_consistency.py`, `tests/test_motor_law_everywhere.py`).
- Never lower the stance for stability.

## Working rules for this repo

- Ask before launching any training; cap simulation load (≤ ~14 sim workers total).
- Commit only on the user's word; never push without it. `main` still holds an older `final.pt` — merging
  `final_submission` into `main` is the user's decision.
- Handover / history: `docs/handover/` (`e2e_live/` has the detailed state files), `docs/CURRICULUM_S0_S4V.md`,
  `docs/speed6/SPEED6_REBUILD.md`.
