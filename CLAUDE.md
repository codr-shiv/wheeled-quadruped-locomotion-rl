# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Team 8914's entry to the xTerra high-speed challenge (Inter IIT Tech Meet 15): one blind (proprioception-only) PPO
policy for the DHAV-Hy / Dhav1w wheel-legged quadruped, 50 Hz, 360-d input (6 × 60 history), 16-d output (12 leg
position targets + 4 wheel velocity targets). Built on mjlab 1.5.3 + rsl_rl. The whole policy is produced by one
scripted pipeline (`train/run_pipeline.py`) from iteration 0 to `final.pt`, run once on branch `scratch_run`.

**State (2026-12-01), branch `curriculum_till_speed`:** the curriculum S0 → S1 → S2 → S3 → S4 → S4S → S4T → S4V
(+ `final`), trained from iteration 0 by one command (`train/launch.sh` → `run_pipeline.py run`). It combines the chain
as run on `scratch_run` (S4V accepted by user override, `final.pt` = S4V winner with the zero-command wheel lock) with
this branch's improvements: every stage gates its last checkpoint (`gates.gate_last`), every stage's gates use the broad
Terrain.py screen (`gates.screen`), and S4T / S4V gates run the turning + slope-hold battery (`gates.turn_hold`, a
selection tie-break after falls). The horizontal CG guard projects COM and wheel contact points along gravity from S4S on
(`cg_contact`). Plans: `docs/handover/e2e_live/CURRICULUM_TILL_SPEED_PLAN.md`, `PLAN_AND_CURRICULUM.md`; fine-tuning
(S4F, single GPU): `fine_tune/`.

**Branch `lstm_final` (clone `/home/robotics/xterra_lstm_final_clone`, 2026-12-01):** the same S0 → S4V curriculum
and config, but the policy is the **stateful LSTM** ported from `lstm_scratch`: one 60-d frame per step
(`policy.history: 1`) → LSTM 256 → MLP 512-256-128 → 16 (`configs/pipeline.yaml` `policy:`). The memory is **never
cleared at an episode end** except for 7 % of resets (`zero_frac`), so power-on stays in distribution
(`xterra_loco/mjlab/rl/stateful_rnn.py`; `AnchoredPPO.process_env_step` draws one shared mask for actor and critic).
No symmetry augmentation (rsl_rl rejects it for recurrent models). `final.pt` = TorchScript `StatefulLSTMPolicy`
(`runners/policy.py`: h, c held inside, `reset_state(B)`, `step(obs, h, c)`, command clamp + lat-acc envelope +
zero-command wheel lock in the module). Tests that pin the MLP runs (`TestS0S4Unchanged`, best_s2 loader) are skipped.

**Before doing anything, read `docs/handover/e2e_live/AGENT_CONTEXT.md`** (the living summary: task list, what is
running, open decisions, event log; **keep it and its "Last updated" line current after every event**, the user may
switch agents at any time), then `FINDINGS_2026-11-30.md`, then `docs/handover/e2e_live/README.md` and the files it
lists in its order. That folder is newer than `docs/handover/E2E_PIPELINE_HANDOVER.md` (pipeline design, file-by-file
changes), which is newer than `docs/handover/HANDOVER.md`, `TRAINING_GUIDE.md` and `AUTONOMOUS_RUN_REPORT.md` (the
earlier lineage that produced `baselines/best_s2`). Where they disagree, the newer one wins. The root `README.md`
still says "interim / pipeline not yet run": it is stale until the user asks to update it.

## Binding rules (from the user; see `docs/handover/e2e_live/RULES_AND_DECISIONS.md`)

- **Ask first** before launching/restarting/stopping training, changing any config or reward, committing, or
  pushing. Building something is not permission to run it. Push: "not now" until told otherwise.
- **Diagnose before changing:** measured cause → research → offline validation (judge on 288 runs, not a 72-run
  screen) → user review. Never degrade the policy.
- `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` is the **single source of truth** (import it, never write
  literals like 3.44); no URDF/MJCF, PD gain, I/O, stance or posture changes (never lower the stance for stability).
  `tests/test_constants_consistency.py` enforces it.
- Motor: official XTerra leg curve from iteration 0, τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω),
  **flipped braking** in all quadrants; wheels on the DC law (14 N·m, 45 rad/s); **no governor** in exports.
- Fall penalty: none in S0, −250 per fall from S1 on.
- **Organisers' guideline: mean action std in training must be < 0.3** (ours ~1.58). The fix (std anneal, entropy 0)
  must be the **last** training step before `final`; any later PPO with entropy 0.01 re-inflates the std.
- Compute: **≤ ~10 CPU sim workers in total** (the PC crashed twice at 18), **≤ 2 GPU trainings at once** (~9 GB
  each), `OMP_NUM_THREADS=1` for sim workers. Never stop someone else's GPU job; leave the `xt-oneshot` unit alone.
- **Everything runs from this repository.** The team's own Terrain.py stress test (not an organiser script) is
  vendored unmodified at `third_party/xterra_ultimate_test/` (commit `6f3d298`, `gates.terrain_dir`; byte-identity
  checked by `test_vendored_evaluator_matches_pin`); every tool defaults to it. Never read or modify
  `~/interiit/xterra_ultimate_test`.
- Watch cadence during a run: every 20–25 min; report results leading with regressions; no changes without a diagnosis.
- Submission must follow `xTerra Endterm Submission Guidelines.pdf` word for word (incl. its directory layout), plus
  `XTerra Robotics Review Meet-1.pdf` and the organisers' deployability gate (stability, smoothness, no self-collision,
  tracking first; then speed and CoT). The organisers evaluate the latest commit; logs must include TensorBoard event
  files (or a PDF of the main curves).
- The `fine_tuning` branch predates this run (old motor law, governor, forbidden paths): never fine-tune from its code;
  see `docs/handover/e2e_live/FINE_TUNING_COMPAT.md`.

## Commands

Python env: `PY=/home/team8914/miniconda3/envs/dhav/bin/python` (conda env `dhav`). Run from the repo root.

```bash
OMP_NUM_THREADS=1 $PY -m pytest -q tests/                 # 234 CPU tests (2 skip without the offline runs), all must pass
$PY -m pytest -q tests/test_pipeline.py -k s6             # single test / subset
$PY train/run_pipeline.py plan                            # resolved cmd + env per stage, no run
$PY train/run_pipeline.py status                          # progress (log: logs/pipeline/pipeline.log)
$PY train/run_pipeline.py gate S2 <ckpt.pt>               # gate one checkpoint by hand
$PY train/run_pipeline.py final                           # final selection + export (normally run by `run`)
train/launch.sh                                           # (re)start the pipeline as systemd user unit xt-e2e
touch logs/pipeline/STOP                                  # clean stop at the next poll; delete before resuming
systemctl --user list-units --type=service --all 'xt-*'   # what runs (pipeline, branches, evals, TensorBoard)
```

Evaluation of an exported policy (pinned Terrain.py, official motor law). `terrain_broad.py` (all four payload
corners by seed, random per-wheel friction) is the screen that chooses checkpoints from S3 on; `terrain_headless.py`
is the pinned screen (10 kg always at the +7/+7 cm corner):

```bash
$PY scripts/export_deploy.py <model.pt> --out <dir> --lat-acc 2.943 [--vx-max 4.19] $($PY train/run_pipeline.py export-flags)
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 \
  $PY train/eval/terrain_broad.py --models <dir>/final.pt --scen cruise55 stopgo steer4 \
  --seeds 96 --seed0 200 --workers 8 --out <out>.json          # 288 runs; --seeds 24 = 72-run quick screen
$PY train/eval/fall_diagnosis.py "A=<out>.json"                 # falls by corner / trip / roll
$PY scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --out analysis/audit/final
python runners/policy.py final.pt && $PY scripts/export_final.py --check final.pt
```

`--actuator-model` / `XT_ACT_LAW`: `xterra2026` = training law (flipped braking); `xterra2026_dcbrake` = best_s2's old
law; `auto` = organisers' DC default.

Offline runs (run names start with `branch_` so `run_dirs()` never matches them) and adopting one as an S6 phase:

```bash
train/branches/launch_conv2.sh <run> <ckpt> <config> <task> <cap> <carried> [anneal] [iters] [beta] [perturb]  # std < 0.3
train/branches/eval_planB.sh <ckpt.pt> <tag> 8 [cap]     # export → ww_probe → 288 broad runs → speed probe
train/branches/eval_when_done.sh <run> <unit> <iters> <cap> <workers>   # wait for the last checkpoint, then eval_planB
$PY train/branches/summarize_planB.py <tags...>          # table vs references (logs/branches/eval/<tag>/)
$PY train/run_pipeline.py adopt <S6 phase> <run_dir> <train log>   # refuses unless configs / warm start / anchor match
```

`adopt` (with `train/adopt_check.py`) rebuilds the phase's env + agent configs and diffs them with the run's
`params/*.yaml`, checks warm start and anchor reference by sha256 and the anchor beta from the train log; the adopted
stage then runs through `run_stage` without a trainer (checkpoints after `iters-1` ignored, tfevents truncated in
`freeze`, `tb_sync` cuts the curves). Provenance of S6_G / S6_I: `logs/pipeline/S6_{G,I}/adopted/`.

More copy-paste commands (curves per stage, TensorBoard rebuild, logging a `[decision]` line, probes) are in
`docs/handover/e2e_live/COMMANDS.md`.

## Architecture

**Orchestrator** `train/run_pipeline.py` (reads only `configs/pipeline.yaml` + the constants) drives stages
S0 foundation → S1 speed → S2 corner payload → S3 motor/sensor ADR → S4 forces anywhere → S5 latency (20→40 ms) →
S6 speed polish (`s6_mode: fixed`: phases S6_G 601 it take_last → S6_I 700 it at cap 5.5, each with its own config
overlay via `XT_E2E_PHASE` and KL anchor to the S5 winner; `steps` = the old +0.25 m/s cap steps) → `final`. For each
stage it:
builds `stage_env` (scrubs legacy `XT_*` vars, sets `XT_CARRY_CURRICULUM`, `XT_ANCHOR_BETA/CKPT`, `XT_E2E_CAP`,
`XT_E2E_CARRIED`), launches `scripts/mjlab/train.py` warm-started from the previous stage's selected checkpoint,
polls checkpoints every 60 s, runs a **gate** every 500 iterations in a CPU thread (export → audit → speed probe →
Terrain.py screen, 8 workers; `gates.screen` picks pinned for S0–S2, broad from S3; S5+ also at 40 ms latency),
decides stage exit (criterion held / 2 flat gates / cap, never before `min`), detects hard failure
(`hard_failure()`), then **selects** the top 3 gated checkpoints on 96 seeds and **freezes** the winner to
`logs/pipeline/<stage>/selected/` with its cap and ADR ranges (`carried_ranges.json`). S6 steps are also gated on
front-rear wheel self-contacts (`gates.selfcol`) and flat top-speed progress (`gates.s6_speed_progress`). `final()`
compares the S5 winner vs accepted S6 on fresh seeds 300–395 / 400–495 against `baselines/best_s2` and exports
`final.pt`, `deploy.yaml`, `submission/`, `logs/eval/EVALUATION.md`, `MODEL_CARD.md`.

State lives in `logs/pipeline/state.json` (fsync + `.bak`); every (re)start writes
`logs/pipeline/<stage>/provenance/<ts>/` (config, git head, code snapshot). Reproducibility = same procedure from one
command, not bit-identical (GPU nondeterminism). Python loads the module at start, so **any code change needs an
orchestrator restart right after a checkpoint (save_interval 100), never during a stage-end selection**, logged as a
`[decision]`/`[recovery]` line via `rp.log(st, ...)`/`rp.save_state(st)` with it stopped; afterwards check the new run
dir's `params/env.yaml` matches the previous segment. Change training only at a stage boundary through the config.

**Environment code** stays in the organisers' package `xterra_loco/` (moving it breaks their paths):
- Stage tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0..S6`: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py`
  (base = `dhav1w_deploy_ride_env_cfg`; reward set identical to best_s2's plus `fall_penalty`; S6 phase overlays from
  `s6_fixed.phases[].overlay`: `command.acs` (adaptive command scheduling) and `reward.thigh_drive`).
- Reward/event/curriculum terms incl. the CG-bound novelty (`cg_guard`: `cg_circle`, `cg_rate`, `cg_outside`),
  fall penalty, latency, wide x kernel, `thigh_drive` (S6_I); ACS command clip in `mdp/commands.py`:
  `.../velocity/mdp/deploy_terms.py`. ADR (Akkaya, relative scoring) and sensor delay: `mdp/adr.py`. Forces anywhere:
  `mdp/forces.py`.
- Motor law: `xterra_loco/actuator_curves.py` + `assets/dhav1w/xt_curve_actuator.py`; test-side copy
  `scripts/_actuator.py`.
- PPO / symmetry / KL anchor / warm start with curriculum + terrain carry: `config/dhav1w/rl_cfg.py`,
  `xterra_loco/mjlab/rl/{runner,anchored_ppo}.py`. Std anneal: `XT_STD_ANNEAL="target,iters"` in `AnchoredPPO`
  plus `XT_ENTROPY_COEF=0`; v2 options `XT_ANCHOR_SCALE`, `XT_STD_TIMING`, `XT_ACT_PERTURB` (v1 failed: 82/288 falls).
- Deployment: `runners/policy.py` (MLP 360→512→256→128→16, ELU, loader), `runners/run_policy.py` (50 Hz loop, obs
  builder from `deploy.yaml`). `final.pt` = TorchScript of command clamp + lateral-acceleration envelope + actor.
- Eval tools in `train/eval/` (terrain_broad, terrain_headless, speed_probe, selfcol_probe, ww_probe, track_probe,
  fall_diagnosis, knee_work_probe, tb_sync, …); TensorBoard units `xt-e2e-tbsync` (merges all stages into one run
  `logs/tensorboard/pipeline`, x = cumulative iteration) and `xt-e2e-tb` (:6006, CUSTOM SCALARS tab).

## Gotchas

- Terrain.py workers run with cwd = the vendored evaluator, which has its own `xterra_loco`; anything our eval tools
  need from our package must be **loaded by path** (see `actuator_curves.constants()`), not imported.
- `terrain_headless.run_one` rewrites `sys.argv` in-process: never write outputs to `sys.argv[...]` afterwards (it
  once overwrote a gate export).
- A gate with 0 Terrain runs is invalid (`gate_valid()`); never treat 0 falls/0 runs as an improvement.
- `run_dirs()` globs `*_e2e_<TAG>*` under `logs/him_rsl_rl`: to archive a run, **move it out** of that tree (renaming
  in place once made a re-run resume from the archive).
- `--max_iterations 500` saves `model_499.pt`, not `model_500.pt`.
- `XT_ANCHOR_BETA` is read at import of `rl_cfg.py` and requires an explicit `XT_ANCHOR_CKPT`; the env builder reads
  `XT_E2E_CONFIG` once at import (tests patch `E.CONFIG_PATH`). Warm start resets iteration and optimizer; only
  `XT_CARRY_CURRICULUM=1` carries curriculum and terrain levels.
- Event and curriculum ADR `dims` must be the same dict; patch both when testing.
- `deploy_audit.py` has a scene-file race: never run two audits on the same scene at once.
- Never edit a bash script while its unit runs (bash reads it incrementally); write a new script and swap units. A
  queued script redirecting into a log file truncates a live log of the same name.
- Training-side numbers are not comparable across stages (different envs); compare policies with
  `train/eval/track_probe.py` in one fixed env, and judge falls on fresh seeds with Wilson CIs, not on 72-run gates.
- The latency sweep's "0 ms" row is zero delay (Terrain.py's own default is 1 ms), out of distribution.
- Never push a `final.pt` the repo cannot reproduce. Don't commit `logs/him_rsl_rl` or the root PDFs unless asked.
