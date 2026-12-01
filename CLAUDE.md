# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Team 8914's entry to the xTerra high-speed challenge (Inter IIT Tech Meet 15): one blind (proprioception-only) PPO
policy for the DHAV-Hy / Dhav1w wheel-legged quadruped. It is a **stateful LSTM** at 50 Hz: one 60-d observation frame
per step, 16-d output (12 leg position targets, 4 wheel velocity targets). Built on mjlab 1.5.3 + rsl_rl 5.4. The whole
policy comes from one scripted pipeline (`train/run_pipeline.py`, started by `train/launch.sh`), from iteration 0 to
`final.pt`.

**State (2026-12-01, branch `lstm_scratch`):**
- Curriculum v2, REVISED plan of 1 Dec (`docs/handover/e2e_live/CURRICULUM_V2_PLAN.md`; section 14 = how it was
  built): the other PC's slope / CG work (`scratch_run` 7f617b4) ported from S0 / S1 (long ramps, contact-point CG,
  height bound only, heading hold removed, same-side clearance floor).
- The full run runs on THIS workstation (user 2026-12-01). There is no `final.pt` yet.
- All run-1 artifacts (MLP logs, checkpoints, `baselines/best_s2`, submission) were removed: this branch starts from
  scratch.

**Read before doing anything:**
1. `docs/RUN_GUIDE.md`: the exact commands.
2. `docs/handover/e2e_live/AGENT_CONTEXT.md`: the living state file. Keep it and its "Last updated" line current after
   every event; the user may switch agents at any time.
3. `docs/handover/e2e_live/CURRICULUM_V2_PLAN.md`.

The rest of `docs/handover/` describes run 1 (360-d MLP, S6 speed branches): background only. Where it disagrees with
this file, this file wins.

## Binding rules (from the user; see `docs/handover/e2e_live/RULES_AND_DECISIONS.md`)

- **Ask first** before launching / restarting / stopping training, changing any config or reward, committing, or
  pushing. Building something is not permission to run it. Push: "not now" until told otherwise.
- **Diagnose before changing:** measured cause → research → offline validation (judge on 288 runs, not a 72-run
  screen) → user review.
- `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` is the **single source of truth**: import it, never write
  literals like 3.44. `tests/test_constants_consistency.py` enforces this in `xterra_loco`, `scripts`, `runners` and
  `train`.
- No URDF/MJCF, PD gain, I/O, stance or posture changes. Never lower the stance.
- **Motor:** official XTerra leg curve τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω), **flipped
  braking** in all quadrants. Wheels on the DC law. **No governor** in exports.
- **Fall penalty:** none in S0, −250 per fall from S1.
- **Organisers:** mean action std must end < 0.3. Stage S7 (std anneal, entropy 0) is that step and must stay the
  **last** training step.
- **Compute:**
  - ≤ 2 GPU trainings at once.
  - CPU sim workers ≤ cores − 4, never above 10 (the 32-core PC crashed at 18).
  - `OMP_NUM_THREADS=1` for sim workers.
  - Never stop someone else's GPU job or a unit you did not start.
- **Everything runs from this repository.** Terrain.py (the team's own stress test) is vendored unmodified at
  `third_party/xterra_ultimate_test/` (pin `6f3d298`, byte-identity tested): never modify it, never use another copy.
- **Submission:** follow `xTerra Endterm Submission Guidelines.pdf` word for word, plus the organisers' deployability
  gate (stability, smoothness, no self-collision, tracking; then speed and CoT). The organisers evaluate the latest
  commit; logs must include TensorBoard event files.
- **Speed target (user 2026-11-30):** train up to 7 m/s (`command.speed_cap`); at least 5.5 m/s delivered with full
  stability and the 10 kg payload (`gates.target_speed`, `target_payloads`).

## Commands

Python env: conda `dhav` (`PY=$HOME/miniconda3/envs/dhav/bin/python` on the build PC). Run from the repo root.

```bash
OMP_NUM_THREADS=1 $PY -m pytest -q tests/                 # ~250 CPU tests (~6 s), all must pass
$PY -m pytest -q tests/test_lstm_policy.py -k export      # one file / subset
$PY train/run_pipeline.py plan                            # resolved command + env per stage, no run
train/launch.sh --check-only                              # preflight (env, GPU, workers, evaluator, tests, plan)
train/launch.sh                                           # preflight + start the whole run (systemd unit xt-e2e)
$PY train/run_pipeline.py status                          # progress (log: logs/pipeline/pipeline.log)
touch logs/pipeline/STOP                                  # clean stop at the next poll; remove before resuming
$PY train/smoke_run.py --clean                            # whole pipeline at tiny scale -> logs/smoke_pipeline/
$PY train/run_pipeline.py gate S2 <ckpt.pt>               # gate one checkpoint by hand
systemctl --user list-units --type=service --all 'xt-*'   # what runs
```

Export and evaluation of a checkpoint (the official law is `xterra2026`):

```bash
$PY scripts/export_deploy.py <model.pt> --out <dir> --lat-acc 2.943 --vx-max 7.0   # final.pt + deploy.yaml
$PY runners/policy.py <dir>/final.pt && $PY scripts/export_final.py --check <dir>/final.pt
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models <dir>/final.pt \
  --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 --workers 8 --out <out>.json      # 288 runs
OMP_NUM_THREADS=1 $PY train/eval/slope_probe.py <dir>/final.pt --angles 15 25 --seeds 4 --workers 8 --out slope.json
$PY scripts/deploy_audit.py --policy <dir>/final.pt --actuator-model xterra2026 --out analysis/audit/x
```

## Architecture

**Policy (stateful LSTM):**
- Training model: `xterra_loco/mjlab/rl/stateful_rnn.py` (`StatefulRNNModel`, a subclass of rsl_rl's `RNNModel`).
  The hidden state is kept across episode ends. `AnchoredPPO.process_env_step` draws ONE zero mask per step (7 % of
  resets start from h = c = 0) and gives it to both actor and critic.
- Config: `rl_cfg.dhav1w_e2e_lstm_runner_cfg` from `configs/pipeline.yaml` `policy`. LSTM 256 → MLP 512-256-128,
  64-step rollouts, 16 mini-batches, PPO class always `AnchoredPPO`. No symmetry augmentation: rsl_rl rejects it for
  recurrent models.
- Deployed architecture: `runners/policy.py` (`StatefulLSTMPolicy`). `final.pt` is it TorchScripted, with the command
  clamp + lateral-acceleration envelope inside the module.
  - `forward(obs)` keeps h, c in the module and re-creates zeros if the batch size changes. A stateless-style
    evaluator therefore works at any batch size, and a kept memory across episodes is trained for.
  - `reset_state(B)` is power-on; `step(obs, h, c)` is the pure form.
- `runners/run_policy.py`: zeros at power-on, then a 1 s stand-still command.
- All our sim2sim / eval wrappers call `reset_state(1)` at each rollout start.

**Reward schedule** (`xterra_loco/mjlab/rl/reward_schedule.py` + `runner.py` hooks):
- At every warm start that adds or re-weights terms (versus the donor checkpoint's `xt_reward_weights`), and at the
  drift-term unlock: critic-only updates (actor frozen, no LR adaptation) for ≥ 50 iterations, until the value loss is
  ≤ 1.5× its prior level (cap 150). Then a linear 200-iteration weight ramp.
- State lives in `env._xt_speed_reward_sched`, saved in checkpoints. TensorBoard tags: `Train/critic_warmup`,
  `Train/new_term_scale/*`, `Train/drift_unlocked`, `Train/rnn_zero_state_frac`.

**Environment:** stage builder `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py`, on top of
`deploy_env_cfg.dhav1w_deploy_ride_env_cfg`. Registered tasks: `xTerra-Mjlab-Velocity-Dhav1w-E2E-{S0..S5,S7}` and the
organisers' Phase1.
- Actor history_length = 1.
- Vertical + horizontal CG bound from S0, with COM height appended LAST to the critic.
- Tiles 20 × 10 m (x = ramp fall line). Ramp columns `slope_ramp_a..c` (`mdp/ramp_terrain.py`): 25 % of robots by
  index, ≤ 15° in S0, ≤ 33° from S1, spawned ON a face (`ramp_spawn`), ramp curriculum (`ramp_tracker` +
  `terrain_levels_ramp`; other columns promote after 5 m). Slope gate from S0 (plane fit): posture relaxation,
  slope-normal `lin_vel_z`, `slope_hold`, friction ≥ tan + 0.1. Slope command mix on ramps from S1.
- CG: horizontal guard on wheel contact points projected along gravity; vertical height bound only (rate weight 0).
  `heading_drift` weight 0 (heading checked at gates); same-side clearance floor 4 cm from S1.
- From S1: forward −1.5 … 7.0 m/s fixed with ACS (`acs_delta` 1, floor = wheel limit) and a 20 % at-cap lane;
  `thigh_drive`; wide-x kernel; fall penalty. All kept through S7 (no cap freeze).
- S2 payload lane, S3 ADR (DR), S4 forces ADR, S5 latency steps (`XT_E2E_LAT_CEIL`), S7 = S5's env with latency
  frozen.
- Terms in `mdp/slope_drift_terms.py`: `slope_slip_lateral`, `lateral_drift` (latched heading; `heading_drift` exists
  at weight 0), the `drift_unlock` curriculum (sets `env._xt_speed_drift_unlock`). Slope-gated terms, contact CG and
  slope friction: `mdp/deploy_terms.py`.
  The slope command mix is in `mdp/commands.py` (`_slope_mix`).
- Other terms: `mdp/deploy_terms.py`; ADR: `mdp/adr.py`; forces: `mdp/forces.py`; motor law: `xterra_loco/actuator_curves.py`.

**Orchestrator** `train/run_pipeline.py` (reads only `configs/pipeline.yaml` + the constants):
- For each stage, it builds the stage env (scrubs legacy `XT_*`, sets `XT_CARRY_CURRICULUM`, anchor, carried ADR
  ranges, the S7 anneal vars, and `XT_FORCE_DRIFT_UNLOCK` at S2 if needed). It launches `scripts/mjlab/train.py`
  warm-started from the previous stage's selected checkpoint and polls checkpoints every 60 s.
- Every 500 iterations it runs a gate in a CPU thread: export → audit → speed probe 4/5.5/6/6.5/7 m/s at 0/10 kg →
  slope battery (`deploy_audit --slopes`) → ramp run-up (`ramp_runup_probe.py`) → torque probe → COM-height probe and
  slope replay (GPU) → broad Terrain.py screen (+ 40 ms latency in S5/S7). Battery + run-up falls count in selection.
- Stage exits: S0 ranges at max, S1 top-band error held, gates flat, ADR complete, S5 steps, S7 anneal done.
- `select` (top 3 → 288 runs, `pick_candidate`): no self-contact; falls not significantly worse than the best
  candidate; then ≥ 5.5 m/s at 0 and 10 kg; fewer slope falls; top speed.
- `final`: S7 versus the S5 winner on fresh seeds 300–495 (broad, slope battery + run-up, 40 ms, speed, std). S7 ships
  only if std < 0.3 and it is not significantly worse; otherwise the pipeline stops for the user. The shipped clamp is
  the fastest of `final.clamps` (5.5–7.0) that passes the speed probe and the broad falls bar. S6 is skipped.
- State: `logs/pipeline/state.json` (fsync + `.bak`); provenance per (re)start in `logs/pipeline/<stage>/provenance/`.

## Gotchas

- Python loads code at process start. A code change needs an orchestrator restart **right after a checkpoint**
  (`save_interval` 100), never during a stage-end selection. Log it as `[decision]` / `[recovery]` with the
  orchestrator stopped. Change training only at a stage boundary, through the config.
- A training / gate process reads code from this checkout's disk. **Never edit code here while a run from this
  checkout is live** (a gate or the next stage would load half-built code). A live ablation once ran from this folder
  on another branch.
- Terrain.py workers run with cwd = the vendored evaluator, which has its own `xterra_loco`. Anything our tools need
  from our package must be loaded by path. `terrain_headless.run_one` rewrites `sys.argv`.
- A gate with 0 Terrain runs is invalid (`gate_valid()`).
- `run_dirs()` globs `*_<prefix>_<TAG>*` under `logs/him_rsl_rl`. Archive by moving a run out of that tree, never by
  renaming in place.
- `--max_iterations N` saves `model_<N-1>.pt`.
- Env-var reads at import:
  - `XT_ANCHOR_BETA` / `XT_ENTROPY_COEF` are read at import of `rl_cfg.py` (and the PPO class);
  - `XT_E2E_CONFIG` is read once at import of the env builder (tests patch `E.CONFIG_PATH`).
- Warm start resets the iteration counter and the optimizer. Only `XT_CARRY_CURRICULUM=1` carries curriculum, ADR,
  drift-unlock and terrain levels; terrain columns always come from the new stage's proportions.
- `StatefulRNNModel.reset` zeroes in place: call it inside `torch.inference_mode` as the runner does. Recurrent
  inference: the policy stores its own hidden state; GPU probes (`com_height_probe`, `track_probe`, …) never reset it.
- Event and curriculum ADR `dims` must be the same dict. `deploy_audit.py` has a scene-file race: never run two
  audits on one scene at once.
- Training-side curves are not comparable across stages. Compare policies with the probes in one fixed env, and judge
  falls on 288 runs with Wilson CIs (fresh seeds only in `final`).
- Throughput: each iteration is 4096 × 64 = 262k transitions, dominated by simulation. The build PC's RTX A4000 runs
  ~12.8–15.7 s/it (it throttles at 95 °C). Re-benchmark on the run machine (RUN_GUIDE section 2).
