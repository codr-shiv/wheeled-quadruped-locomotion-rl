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
python runners/policy.py final.pt && python scripts/export_final.py --check final.pt   # final.pt loads, 360 -> 16 (once exported)
python train/run_all.py --dry                         # training plan / which steps are done
OMP_NUM_THREADS=1 python -m pytest -q r75/tests/           # step 18 r75 (robustness stage) tests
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
  `final.pt` (zero-command wheel lock + heading hold (gain 2.0) + command clamp (vx -1.5..7.5, vy ±1.0, wz ±1.5 m/s, rad/s) + lateral-acceleration envelope + actor).
- `runners/` — deployment-side loader and 50 Hz inference loop; must load `final.pt` with no repo dependencies.
- `logs/` — ONLY the S0 → r75 training run: per-stage artefacts (`pipeline/S0..S4V`, `speed6/s5a..s75, r75` + `speed6/eval/`),
  the continuous TensorBoard run (`tensorboard/curriculum`, S0 it 0 → r75, stage 18 = steps 19912-20311), `run_all.log`. Everything else
  (side / failed runs, tests off the path) goes to `discarded_logs/`; unused code and old exports to
  `discarded_files/` (each with a README). Move, never delete.
- `submission/` — copies of the shipped policy; must match root `final.pt` / `deploy.yaml` (both absent until step 18 is
  exported; the shipped-policy tests skip meanwhile).
- `third_party/xterra_ultimate_test/` — vendored Terrain.py stress test; only the 2026-12-04 wheel patch (35 rad/s, listed in its `PINNED_COMMIT`) is allowed.
- `delete.md` — files verified unused, moved to `discarded_files/code/<same path>`; update it rather than deleting code.
- Stage names (2026-12-06, user): S0 … S4V, s5a, s5p, s6, s7, s8, sx, sw1, sw2, s70, s75 (formerly A2, P, stage1, stage2,
  stage4, X2, wheel_m4, wheel_m5, hi7, hi75). Use only the new names in folders, run names, configs
  (`configs/branches/speed6_<stage>.yaml`; sw2 / s70 / s75 share `speed6_sw2.yaml`) and text. `.pt` / tfevents payloads
  keep training-time strings (not rewritten, so recorded sha256s stay valid). PBT members `m0..m4` are unrelated.

## Invariants (enforced by tests)

- Leg motors follow the official XTerra curve (tau = min(38.71, 53.34 − 0.9759w − 0.04997w²), w ≤ 24.3 rad/s; knee
  2·tau(2w)); `deploy.yaml` always carries the new-curve numbers. Wheels: DC law, 14 N·m, 38.85 rad/s no-load,
  35 rad/s actual (3.01 m/s), damping 0.0339 (organisers 2026-12-03). The old 45 / 40 rad/s (3.44 m/s) wheels exist only
  as `XT_WHEEL_ERA=w40` for rebuilding S0 → sx; the wheel action clip stays ±45 rad/s (policy I/O contract).
- PD gains, efforts, armature, stance, action scales and the collision model are fixed
  (`tests/test_constants_consistency.py`, `tests/test_motor_law_everywhere.py`).
- Never lower the stance for stability.

## Wheels 33–35 rad/s (organisers, 2026-12-03) and the training path after sx

- `dhav1w_constants.py` / the MJCF carry the new wheels: `WHEEL_NO_LOAD_SPEED = 38.85`, `WHEEL_MAX_SPEED = 35.0`,
  `WHEEL_ROLL_LIMIT = 3.01`, damping 0.0339. `XT_WHEEL_ERA=w40` (45 / 40 / 3.44, damping 0.03388889) is set by
  `train/run_all.py` only for the pipeline S0–S4V and steps 08–13 (s5a … sx), which were trained on those wheels;
  every later step and every evaluation uses the default w35. Nothing else may carry the old values.
- Path after sx (`train/run_all.py`, values in `CHAIN` / `STD`): 14 sw1 (35 → [33, 35] rad/s over 300 it,
  mixed damping / v_nl plant), 15 sw2 (cap 6.5), 16 s70 (cap 7.0), 17 s75 (cap 7.5, model_300) —
  docs/speed6/REPRODUCE_SX_TO_S70.md; **18 r75 = the robustness stage** (user 2026-12-06; not a PBT / CDCL fine-tune; a CHAIN step: s75's env + E75's
  latency / clearance / ramps + gap lane, downhill braking, slippery wheels, moving-only edge-box lane; warm + KL anchor
  0.35 = s75_300, cap 7.5, 400 it); 19 action-std reduction (method A: conv2 beta 3.0, 1000 + 200 it, in r75's env,
  gated by `r75/eval_r75.py select --with-std`). All r75 code, config, evaluator and its tests are in
  `r75/` (README there; tests: `pytest tests/ r75/tests/`); the env changes it needs live in the training
  package (lanes default off, earlier stages unchanged). Plan / evidence: docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md.
  The PBT fine-tunes (robustmaxnew / speedmax) and their tests are in `discarded_files/code/` (`delete.md`).
- State on this branch (2026-12-06 ~03:15): r75 training finished at 03:05:54 (400 it; `logs/speed6/r75/selected/model_399.pt`,
  provisional until `eval_r75.py select`). Running/queued, detached (see `docs/handover/e2e_live/R75_TASKS.md`, the
  live checklist, and the `WHEEL34.md` event log for current results): the gate queue
  (`logs/speed6/r75/eval/queue.sh`: s75 extras → r75_399 → r75_300 → `select` → `logs/speed6/r75/selection.json`,
  ~04:40) and a full gait/failure analysis (GPU self-collision census, CPU hw/audit/ramps suite →
  `r75/eval/analyse_r75.py`). If the gate picks something other than model_399, `CHAIN` r75's `used` in
  `train/run_all.py` must be updated and `logs/speed6/r75/selected/` + the TensorBoard run re-collected before
  relying on either. Do not assume r75's checkpoint is selected or step 19 has started until `R75_TASKS.md` says so
  — ask the user before launching step 19. `checkpoints/` holds every r75-path export (r75_100..399, s75_300,
  sub_metA/B) for off-machine eval. Reference s75_300 battery in `logs/speed6/r75/eval/s75_300` (PROVENANCE.json).
  No `final.pt` is shipped: the former root export (r01/m1, fine-tune of s70) is in
  `discarded_files/r01m1_on_s70_export/`; the std-reduction candidates on s75 are `discarded_files/sub_metA|sub_metB/`.
- Evaluation on the reduced wheels: `XT_EVAL_WHEEL_WMAX=34 XT_EVAL_WHEEL_MODE=damping|vnl` (`train/eval/wheel_eval_hook.py`,
  also wraps `MjSpec.compile` for payload scenes); the fine-tune evaluators set it themselves.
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
