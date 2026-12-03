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

## Wheel top speed 33–35 rad/s (organisers, 2026-12-03)

The organisers announced that the actual (not no-load) max wheel speed is now 33–35 rad/s, to be incorporated in
~500 iterations by lowering it a little every iteration. `dhav1w_constants.py` / the MJCF are deliberately still at
`WHEEL_NO_LOAD_SPEED = 45`, `WHEEL_MAX_SPEED = 40` (3.44 m/s). `final.pt` = wheel34 model_400 (chain step
`14_wheel34`, no std reduction yet; `train/run_all.py --skip-std`). The new wheels exist only as an opt-in layer:

- Model: W is the free-spin balance `14(1 − w/v_nl) = 0.2 + b·w`. Lower W either by raising wheel damping,
  `b(W) = (14(1 − W/45) − 0.2)/W` (0.0339 at 40, 0.0948 at 34), or by lowering v_nl to `W/(1 − (0.2 + b·W)/14)`.
- Training: `configs/branches/speed6_wheel34.yaml` = X2's `speed6_stage5.yaml` + `speed6.wheel_limit`. The reset
  event `speed6_terms.wheel_limit_reset` (registered last, after `xt_adr_sample`) gives each robot W ~ U(band) and,
  at random, either the damping or the v_nl plant, both exact at W. The band goes 40 → [32.5, 35.5] over
  `anneal_iters`, then holds. In lockstep it rewrites every reward param equal to 3.44 (also signature defaults and
  params inside `slope_scaled` / `impact_speed_relax` wrapper `_kw`) and the command's `acs_floor` to W_c·0.086, and
  `v_lo` / `v_wheel_target` 3.0 → 3.0·W_c/40. Launch: `train/branches/run_wheel34.sh` (X2 warm start, KL anchor 0.2
  to X2 at every command, 500 it).
- Evaluation: `XT_WHEEL_W=34 XT_WHEEL_MODE=damping|vnl` before any eval command. `scripts/_wheel_limit.py`, installed
  on import of `scripts/_actuator.py`, wraps `MjModel.from_xml_path/from_xml_string` and `MjSpec.compile` (needed:
  payload scenes are built with MjSpec), or sets the wheel v_nl in `ActuatorModel`. Unset = the 40 rad/s plant, as
  before. `train/branches/eval_wheel34.py <ckpt> <tag>` runs export + speed probes (34 both modes, 33, 35) + Terrain.py
  + audit + torque RMS → `logs/speed6/eval_wheel34/<tag>/`.
- After the run is selected: action-std reduction (`launch_conv2.sh`, with the wheel34 config) before shipping; then
  constants, MJCF, deploy.yaml, the 45/40 invariants in `tests/test_constants_consistency.py`, README and this file
  change together.
- Reference: a friend's report on the same task (`~/Downloads/WHEEL_LIMIT_ADAPTATION_REPORT.md`): anchoring only
  cmd ≤ 2.8 led to an obstacle crawl; anchoring every command at 0.2 + mixed plant + 300-it anneal won (`m4_300`).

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
