# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Start with `CONTEXT.md`: it is the hand-over from earlier work (rules, user preferences, measured facts, branch map, traps). Then `RETRAINING_PLAYBOOK.md` for the lessons to apply when training from scratch. `README.md` is the organisers' document (submission contract, robot envelope, leaderboard); `xTerra Robotics.pdf` is the problem statement.

## Non-negotiable rules

1. Never change the URDF/MJCF files or any physical constraint: masses, inertias, actuator limits and torque curves, PD gains, action scales, joint limits, wheel speed limits.
2. Actor contract (README section 8, `scripts/sim2sim_mujoco_dhav1w.py`):
   - **Output is fixed:** 16-d, per leg FL, FR, RL, RR: hip, thigh, calf, wheel.
   - **Per-frame terms are fixed:** the evaluator accepts only the 60-d frame (command 3, gyro 3 ×0.25, gravity 3, joint position 16 with wheels zeroed, joint velocity 16 ×0.05, last action 16, pose command 3) and raises an error on any other term list. A new input (an estimate, an extra sensor channel) can only be computed inside the TorchScript `final.pt` from these terms, or carried in existing slots.
   - **History length is ours to tune** (README: "Change the history length if you want; do not change the ordering"). Input width = 60 × `history_size` (currently 6, so 360). The evaluator reads the width from `deploy.yaml`; a different length is an architecture change and needs a new run, its own export and the code committed with the weights.
   - **Layout is fixed:** term-major, each term's frames contiguous, oldest first. A wrong order raises no error; the policy just behaves like noise.
3. The policy is blind: the actor sees only what the real robot measures (joint encoders, IMU). Privileged terms go to the critic only.
4. Submissions follow `README.md` section 1 exactly: `submission/` holds `final.pt` (TorchScript), `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`, all from one run, and the architecture code is committed in the same commit as its weights.
5. Git (`AGENTS.md`): commit only when asked; never push unless the user explicitly asks; identity `team-8914`; technical branch names; private repository only; no personal names or identifiers anywhere.
6. Never switch branches in this folder while a training or test job runs from it; use a separate `git worktree` with `PYTHONPATH=<worktree>`.

## Commands

The shell scripts default to `python` on PATH, so pass the conda interpreter as `PY=` on the same line (or `export` it).

```bash
export PY=/home/robotics/miniconda3/envs/dhav/bin/python
NUM_ENVS=4096 scripts/train_hs_dhav1w.sh                 # train (background nohup; FOREGROUND=1 to watch; extra args pass to scripts/mjlab/train.py)
scripts/eval_hs_dhav1w.sh <model_N.pt|final.pt>         # official evaluation -> analysis/hs_dhav1w/ (VIEWER=1, TERRAIN=1)
$PY scripts/eval_battery.py --policy <final.pt> --deploy-cfg <deploy.yaml> --vmax 7.0   # problem-statement battery, 3 time steps
$PY scripts/robust_suite.py <policy.pt> <iteration> <tb_logdir>                        # drift, stop, launch, grass ...
$PY scripts/drift_check.py --policy <final.pt> --deploy-cfg <deploy.yaml>             # drift grid, pass 5 deg / 5 m at 100 m
$PY scripts/export_final.py logs/.../<run>/model_<N>.pt --lin-vel-x-max <m/s> [--heading-hold]   # write submission/ (stock MLP actor)
$PY scripts/export_final.py --check submission/final.pt
PYTHONPATH=. $PY -m unittest tests.test_gait_task tests.test_twofold_curriculum tests.test_skate_rewards tests.test_world_frame tests.test_heading_hold tests.test_window_rnn   # unit tests (stdlib unittest; no pytest)
PYTHONPATH=. $PY -m unittest tests.test_heading_hold.<TestClass>.<test_method>          # single test
```

- Run 23 task: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait`, every value in `config/dhav1w/gait_cfg.py`. Train it with `RUN=<name> STAGES="A:1000 B:5000" PY=$PY scripts/train_gait.sh` (resumable; rerun the same command after a crash; status in `analysis/checks/<run>/train.status`; checks run alongside and report to `analysis/checks/<run>/report.md`). Logs go to `logs/him_rsl_rl/mjlab/dhav1w/gait/`. Training runs on this PC.
- gait_v2 (see `GAIT_V2_LOG.md`): the actor reads an IMU heading error from the four wheel-angle slots of its joint-position term (frame width unchanged). Only the wrapped export fills them: `$PY scripts/export_final.py <ckpt> --heading-obs --lin-vel-x-max <m/s>`; the checks measure that export (`analysis/checks/<run>/<N>/hh/`).
- Resume a run with `--resume` (keeps optimizer, iteration and curriculum); `--warm_start <ckpt>` copies weights only. The last checkpoint of a run is N−1, so use `MAX_ITER=N+1` to get `model_N.pt`.
- Runs land in `logs/him_rsl_rl/<experiment>/<run>/` with `params/deploy.yaml`; `logs/` and `analysis/` are git-ignored and shared by all branches in this folder.
- GPU is one 16 GB RTX A4000: `NUM_ENVS=4096`.

## Architecture

Stack: mjlab (MuJoCo-Warp, GPU-parallel envs) + rsl_rl PPO; evaluation replays policies in plain CPU MuJoCo.

- **Task registration:** `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` registers `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (the default `TASK` of the train script) from an env config, a PPO config and a runner class. New tasks are added here.
- **Env config:** `phase1_highspeed_env_cfg.py` builds on `phase1_env_cfg.py` / `env_cfgs.py` and wires observations, rewards, commands, the per-env speed curriculum (`speed_levels`), terrain and domain randomization. Term implementations live in `tasks/velocity/mdp/` (`rewards.py`, `observations.py`, `commands.py`, `curriculums.py`, `terminations.py`, `domain_randomization.py`).
- **Runner / network:** `xterra_loco/mjlab/rl/runner.py` (`XTerraOnPolicyRunner`) wraps the mjlab runner: warm start, curriculum state saved in checkpoints (env attributes named `_xt_speed*`), and the deploy-contract assertion. `rl_cfg.py` picks the actor; it is a plain MLP on this branch. `rl/window_rnn.py` (LSTM over the 6 frames) and `rl/heading_hold.py` (deploy-time PI heading correction) exist but are not wired in; see `test/sub1_robust` and `test/heading_hold`.
- **Deploy contract:** `xterra_loco/deploy/mjlab_writer.py` writes `deploy.yaml` next to every checkpoint (joint order, action scales and kinds, PD gains, clips, obs layout, `history_layout`, velocity limits). The evaluator reads only this file plus `final.pt`, so any change to obs or action structure must stay described there. Check its velocity limits before any submission.
- **Evaluation side:** `scripts/eval_hs_dhav1w.sh` → `eval_policy_dhav1w.py` (command sweep) → `sim2sim_mujoco_dhav1w.py` (single-rollout MuJoCo driver; its module docstring is the authoritative obs/action wire format) with `scripts/_*.py` helpers (actuator torque–speed model, scene building, contacts, analytics). `scripts/dev/` is our simulator copy with payload COM shift and grass, used by `robust_suite.py`.
- **Export:** `scripts/export_final.py` is the organisers' stock version and only exports the MLP actor; the LSTM / `--heading-hold` version is on `test/heading_hold`. Export with the checkpoint's own `params/deploy_model_N.yaml`.

## Before any submission push

1. `$PY scripts/export_final.py --check submission/final.pt`
2. `scripts/eval_hs_dhav1w.sh submission/final.pt` (ideally in a clean checkout of that exact commit)
3. Full `scripts/eval_battery.py` at all three time steps, including stairs and sideways commands (the leaderboard counts any fall or self-collision).
