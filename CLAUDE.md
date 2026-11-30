# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Team 8914's entry to the xTerra high-speed challenge: one blind (proprioception-only) PPO policy for the DHAV-Hy /
Dhav1w wheel-legged quadruped, 50 Hz, 360-d input (6 × 60 history), 16-d output (12 leg position targets + 4 wheel
velocity targets). Built on mjlab 1.5.3 + rsl_rl. The whole policy is produced by one scripted pipeline
(`train/run_pipeline.py`) from iteration 0 to `final.pt`, run once on branch `scratch_run`.

**Before doing anything, read `docs/handover/e2e_live/README.md` and the files it lists, in its order (STATUS,
OPEN_ITEMS with the plan for falls and speed, RULES_AND_DECISIONS, PLAN_AND_CURRICULUM, REPRODUCIBILITY, the two
diagnoses, INCIDENTS, TENSORBOARD, COMMANDS).** That folder is the live run-time state and is newer
than `docs/handover/E2E_PIPELINE_HANDOVER.md` (pipeline design, file-by-file changes), which in turn is newer than
`docs/handover/HANDOVER.md`, `TRAINING_GUIDE.md` and `AUTONOMOUS_RUN_REPORT.md` (the earlier lineage that produced
`baselines/best_s2`). Where they disagree, the newer one wins.

## Binding rules (from the user; see `docs/handover/e2e_live/RULES_AND_DECISIONS.md`)

- **Ask first** before launching/restarting training, changing any config or reward, committing, or pushing. Building
  something is not permission to run it. Push: "not now" until told otherwise.
- **Diagnose before changing:** measured cause → research → offline validation → user review. Never degrade the policy.
- `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` is the **single source of truth**; no URDF/MJCF, PD gain, I/O,
  stance or posture changes (never lower the stance for stability). `tests/test_constants_consistency.py` enforces it.
- Motor: official XTerra leg curve from iteration 0, τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω),
  **flipped braking** in all quadrants; wheels on the DC law (14 N·m, 45 rad/s); **no governor** in exports.
- Fall penalty: none in S0, −250 per fall from S1 on.
- Compute: ≤ ~14 CPU sim workers total (gates already use 12 — keep extra Terrain runs to ≤ 10 while training);
  `OMP_NUM_THREADS=1`. Never stop someone else's GPU job; leave the `xt-oneshot` unit alone.
- **Everything runs from this repository.** the team's Terrain.py (our own stress test, not an organiser script) is vendored unmodified at
  `third_party/xterra_ultimate_test/` (commit `6f3d298`, `gates.terrain_dir`; byte-identity checked by
  `test_vendored_evaluator_matches_pin`); every tool defaults to it. Never read or modify `~/interiit/xterra_ultimate_test`.
- Watch cadence during a run: every 20–25 min; report gates leading with regressions; no changes without a diagnosis.
- Submission must follow `xTerra Endterm Submission Guidelines.pdf` word for word (incl. its directory layout), plus
  `XTerra Robotics Review Meet-1.pdf` and the organisers' deployability gate (stability, smoothness, no self-collision,
  tracking first; then speed and CoT).

## Commands

Python env: `PY=/home/team8914/miniconda3/envs/dhav/bin/python` (conda env `dhav`). Run from the repo root.

```bash
$PY -m pytest -q tests/                                   # ~121 CPU tests, all must pass
$PY -m pytest -q tests/test_pipeline.py -k s6             # single test / subset
$PY train/run_pipeline.py plan                            # resolved cmd + env per stage, no run
$PY train/run_pipeline.py status                          # progress (log: logs/pipeline/pipeline.log)
$PY train/run_pipeline.py gate S2 <ckpt.pt>               # gate one checkpoint by hand
$PY train/run_pipeline.py final                           # final selection + export (normally run by `run`)
train/launch.sh                                           # (re)start the pipeline as systemd user unit xt-e2e
touch logs/pipeline/STOP                                  # clean stop at the next poll; delete before resuming
systemctl --user start xt-e2e                             # resume current stage from its last checkpoint
```

Evaluation of an exported policy (pinned Terrain.py, official motor law):

```bash
$PY scripts/export_deploy.py <model.pt> --out <dir> --lat-acc 2.943 [--vx-max 3.44]
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 \
  $PY train/eval/terrain_headless.py --models <dir>/final.pt --scen cruise55 stopgo steer4 \
  --seeds 24 --seed0 200 --workers 10 --out <out>.json
$PY docs/handover/e2e_live/scripts/fall_anatomy.py <out>.json
$PY scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --out analysis/audit/final
python runners/policy.py final.pt && $PY scripts/export_final.py --check final.pt
```

`--actuator-model` / `XT_ACT_LAW`: `xterra2026` = training law (flipped braking); `xterra2026_dcbrake` = best_s2's old
law; `auto` = organisers' DC default. More copy-paste commands (curves per stage, TensorBoard rebuild, logging a
`[decision]` line) are in `docs/handover/e2e_live/COMMANDS.md`.

## Architecture

**Orchestrator** `train/run_pipeline.py` (reads only `configs/pipeline.yaml` + the constants) drives stages
S0 foundation → S1 speed → S2 corner payload → S3 motor/sensor ADR → S4 forces anywhere → S5 latency (20→40 ms) →
S6 speed polish (+0.25 m/s cap steps, first rejected step ends S6) → `final`. For each stage it:
builds `stage_env` (scrubs legacy `XT_*` vars, sets `XT_CARRY_CURRICULUM`, `XT_ANCHOR_BETA/CKPT`, `XT_E2E_CAP`,
`XT_E2E_CARRIED`), launches `scripts/mjlab/train.py` warm-started from the previous stage's selected checkpoint,
polls checkpoints every 60 s, runs a **gate** every 500 iterations in a CPU thread (export → audit → speed probe →
headless Terrain.py 24 seeds; S5+ also at 40 ms latency), decides stage exit (criterion held / 2 flat gates /
cap, never before `min`), detects hard failure (`hard_failure()`), then **selects** the top 3 gated checkpoints on
96 seeds and **freezes** the winner to `logs/pipeline/<stage>/selected/` with its cap and ADR ranges
(`carried_ranges.json`). `final()` compares the S5 winner vs accepted S6 on fresh seeds 300–395 / 400–495 against
`baselines/best_s2` (bar: 31/288 Terrain falls raw under flipped braking) and exports `final.pt`, `deploy.yaml`,
`submission/`, `logs/eval/EVALUATION.md`, `MODEL_CARD.md`.

State lives in `logs/pipeline/state.json` (fsync + `.bak`); every (re)start writes
`logs/pipeline/<stage>/provenance/<ts>/` (config, git head, code snapshot). Python loads the module at start, so **any
code change needs an orchestrator restart right after a checkpoint (save_interval 100), never during a stage-end
selection**, logged as a `[decision]`/`[recovery]` line via `rp.log(st, ...)`/`rp.save_state(st)` with it stopped.

**Environment code** stays in the organisers' package `xterra_loco/` (moving it breaks their paths):
- Stage tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0..S6`: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py`
  (base = `dhav1w_deploy_ride_env_cfg`; reward set identical to best_s2's plus `fall_penalty`).
- Reward/event/curriculum terms incl. the CG-bound novelty (`cg_guard`: `cg_circle`, `cg_rate`, `cg_outside`),
  fall penalty, latency, wide x kernel: `.../velocity/mdp/deploy_terms.py`. ADR (Akkaya, relative scoring) and sensor
  delay: `mdp/adr.py`. Forces anywhere: `mdp/forces.py`.
- Motor law: `xterra_loco/actuator_curves.py` + `assets/dhav1w/xt_curve_actuator.py`; test-side copy
  `scripts/_actuator.py`.
- PPO / symmetry / KL anchor / warm start with curriculum + terrain carry: `config/dhav1w/rl_cfg.py`,
  `xterra_loco/mjlab/rl/{runner,anchored_ppo}.py`.
- Deployment: `runners/policy.py` (MLP 360→512→256→128→16, ELU, loader), `runners/run_policy.py` (50 Hz loop, obs
  builder from `deploy.yaml`). `final.pt` = TorchScript of command clamp + lateral-acceleration envelope + actor.
- Eval tools in `train/eval/` (terrain_headless, speed_probe, tb_sync, fall_analysis, …); TensorBoard units
  `xt-e2e-tbsync` (merges all stages into one run `logs/tensorboard/pipeline`, x = cumulative iteration) and
  `xt-e2e-tb` (:6006, CUSTOM SCALARS tab).

## Gotchas

- Terrain.py workers run with cwd = the organisers' repo, which has its own `xterra_loco`; anything our eval tools need
  from our package must be **loaded by path** (see `actuator_curves.constants()`), not imported.
- A gate with 0 Terrain runs is invalid (`gate_valid()`); never treat 0 falls/0 runs as an improvement.
- `XT_ANCHOR_BETA` is read at import of `rl_cfg.py` and requires an explicit `XT_ANCHOR_CKPT`. Warm start resets
  iteration and optimizer; only `XT_CARRY_CURRICULUM=1` carries curriculum and terrain levels.
- Event and curriculum ADR `dims` must be the same dict; patch both when testing.
- `deploy_audit.py` has a scene-file race: never run two audits on the same scene at once.
- Checkpoint-to-checkpoint fall rates swing a lot; judge on fresh seeds with Wilson CIs, not on 24-seed gates.
- `final.pt`/`deploy.yaml` at the root are interim (best_s2 without governor) until the pipeline's `final` replaces
  them; never push a `final.pt` the repo cannot reproduce. Don't commit `logs/him_rsl_rl` or the root PDFs unless asked.
