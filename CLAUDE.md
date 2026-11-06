# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Non-negotiable rules

1. **Never change the URDF/MJCF files or any physical constraint we were given** (masses, inertias, actuator limits, PD gains, action scales, joint limits, wheel speed limits).
2. **Policy inputs and outputs are fixed.** Actor input stays 360-d (6 × 60-d frames), action output stays 16-d. Never change the dimensions or their order.
3. **Submissions must follow the docs exactly:** see "Submission contract" below and the README.

## Commands

**Setup:**
```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
```

**Train:**
```bash
scripts/train_hs_dhav1w.sh                        # background (nohup)
FOREGROUND=1 scripts/train_hs_dhav1w.sh           # foreground
NUM_ENVS=1024 MAX_ITER=5000 scripts/train_hs_dhav1w.sh
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 --warm_start logs/.../model_N.pt
```
Checkpoints land at `logs/him_rsl_rl/<experiment>/<run>/model_N.pt`. Each checkpoint also writes `params/deploy.yaml` and `params/agent.yaml` alongside it.

**Evaluate:**
```bash
scripts/eval_hs_dhav1w.sh <path/to/model_N.pt>
VIEWER=1 scripts/eval_hs_dhav1w.sh <ckpt.pt>     # live viewer
TERRAIN=1 scripts/eval_hs_dhav1w.sh <ckpt.pt>    # + terrain battery
```
Outputs `analysis/hs_dhav1w/runs.csv`, `summary.csv`, and PNG figures.

**Export for submission:**
```bash
python scripts/export_final.py logs/.../<run>/model_<N>.pt
python scripts/export_final.py --check submission/final.pt
```

**Monitor training:**
```bash
tensorboard --logdir logs/
```

**Inspect robot constants:**
```bash
python -m xterra_loco.mjlab.assets.dhav1w.dhav1w_constants
```

---

## Architecture

### Training stack
`scripts/train_hs_dhav1w.sh` → `scripts/mjlab/train.py` → `Dhav1wVelocityRunner` (a subclass of `XTerraOnPolicyRunner` → mjlab's `MjlabOnPolicyRunner` → rsl_rl's `OnPolicyRunner`). The runner asserts the deploy contract at startup — joint order, action term layout — so a drift between MJCF and config fails fast.

### Env / MDP
The registered task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` is built by `dhav1w_phase1_highspeed_env_cfg()`. It is a thin override of `dhav1w_phase1_env_cfg()` changing only the speed ceiling, terrain, default stance height, and divergence guard. All reward terms, the 60-d obs, the 414-d critic obs, payload DR, and H-Inf adversary are inherited from phase1.

### Observation / action contract
- **Actor obs:** 360-d = 6 frames × 60-d, laid out **term-major, oldest-first** (each term's 6 frames are contiguous). Never permute this.
- **60-d one-step obs terms:** cmd(3) · ang_vel(3) · gravity(3) · joint_pos_wheels_zeroed(16) · joint_vel(16) · last_action(16) · pose_cmd(3)
- **Action:** 16-d, interleaved per-leg: `[FL_hip, FL_thigh, FL_calf, FL_wheel, FR_..., RL_..., RR_...]`
  - Legs: position targets, PD-controlled; wheels: velocity targets, damping-controlled
  - Action scales: hip 0.125 rad, thigh/calf 0.25 rad, wheel 5.0 rad/s

### Key files by task

| Goal | File |
|---|---|
| Change rewards / reward weights | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py` |
| Write a new reward term | `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` |
| Change speed ceiling or anything about the grid curriculum | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/grid_curriculum_cfg.py` (the only file to edit) |
| Change terrain | `phase1_highspeed_env_cfg.py` → `_HIGHSPEED_TERRAIN_CFG` |
| Change PPO hyperparameters or network architecture | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` |
| Change domain randomization | `xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py` |
| Change robot masses / actuators | `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` + `xmls/dhav1w.xml` |
| Understand the obs/action wire format | `scripts/sim2sim_mujoco_dhav1w.py` (module docstring) |
| Export submission artifacts | `scripts/export_final.py` |

---

## Submission contract

`submission/` must contain (all from the **same run**):
- `final.pt` — TorchScript actor (not a bare checkpoint; we don't import your code)
- `final_weights.pt` — raw weights-only checkpoint
- `deploy.yaml` — policy contract (joint order, gains, action scales, obs layout, velocity limits)
- `agent.yaml` — runner config (must specify `activation: elu` or whatever you used)
- `MODEL_CARD.md`

**Before every push:** open `deploy.yaml` and confirm velocity limits, joint order, action scales, and PD gains match what you trained. A stale `deploy.yaml` silently degrades hardware performance. Sanity-check with `scripts/eval_hs_dhav1w.sh submission/final.pt`.

An architecture change (layer widths, activations, obs layout, history length) **must be committed in the same commit** as the checkpoint it produced. `export_final.py` only knows the stock MLP; adapt it if you change the architecture.

---

## Critical physics constraints

- **Wheel rolling ceiling: ~3.44 m/s** (`40 rad/s × 0.086 m`). Past this the wheels contribute no propulsion; legs must take over. 45 rad/s is the no-load intercept (torque = 0) — not a reachable operating point.
- **Torque falls linearly with speed** (BLDC model). Budget for near-zero torque reserve at the top of the velocity range.
- **Default stance** (hip 0.0, thigh 0.65/0.87 front/rear, calf −1.44/−1.37528) gives base height 0.44049 m. A policy that idles in a different pose lurches at the start of the hardware dash with 10 kg on top. Gate a posture penalty on near-zero command if the policy drifts off `default_joint_pos`.
- **Policy is blind.** The actor sees only proprioception (joint encoders + IMU). Privileged info (terrain height maps etc.) can only go to the critic.
- **Wheel action std cap at 4.0** in `rl_cfg.py` prevents free-entropy runaway: without it, wheel stds climb to 80+ while leg stds stay near 0.7, masking real exploration degradation in the aggregated `Policy/mean_std` TensorBoard curve. Log wheel and leg std groups separately.

## Grid curriculum

The high-speed task uses a HACL grid curriculum ([arXiv 2505.18429v2](https://arxiv.org/abs/2505.18429)). It only chooses commands, so it is independent of the 16-d action and never enters `final.pt`.

- **Tuning:** `config/dhav1w/grid_curriculum_cfg.py`, including how to read a stalled run.
- **Code:** `mdp/grid_curriculum.py` (`CommandGrid`), `mdp/commands.py` (`XTerraGridVelocityCommand`, one command per episode, scoring), `mdp/curriculums.py` (`grid_curriculum_update`).
- **Tests:** `python -m unittest tests.test_grid_curriculum`
- **Watch:** `Curriculum/grid/x_hi` (highest unlocked forward command), `frontier_vx` (speed actually reached) and `gate_x_hi` against `gate_threshold`. `Policy/std_legs` and `Policy/std_wheels` track exploration noise per actuator group.
- **Console:** a `GRID SUMMARY` block every `print_every_iters`; `grep -A12 "GRID SUMMARY"` the training log to see them all. Checkpoints save every `checkpoint_every_iters`.
- **Reward coupling:** the tracking `std_max`, `directional_progress.max_progress_rate` and `track_lin_vel_x_lin.scale` all derive from `x_limit`. Without this the tracking kernel saturates at high speed, the gradient vanishes, and standing still wins.
- **Best policy:** `<run>/best/` holds `model_best.pt`, `best_info.yaml` and its own `params/deploy.yaml` + `agent.yaml`, all from the same moment. Chosen by speed reached on top-speed commands, subject to `best_max_fall_frac`. A finished run always has one; `qualified: false` in `best_info.yaml` means nothing met the fall limit. `<run>/best_fast/` has the same layout under the looser `best_fast_max_fall_frac`, and may not exist if nothing qualifies.
- **x_hi gate:** opening needs `gate_threshold`, `gate_min_speed_ratio` and `gate_max_fall_frac` to all pass. It steps back down past `gate_retreat_score` or `gate_retreat_fall_frac`, never below `x_start`.
- **`deploy.yaml`:** `<run>/params/deploy.yaml` tracks the latest save. For a regular `model_N.pt` it may not match that checkpoint's range, so export from `best/`, whose copy is correct.
- **Submitting:** `python scripts/export_final.py <run>/best/model_best.pt`, replace `submission/MODEL_CARD.md` with your own, open `submission/deploy.yaml` and check it, then run `python scripts/export_final.py --check submission/final.pt` and `scripts/eval_hs_dhav1w.sh submission/final.pt`. The eval's default forward sweep stops at 3 m/s; append `--vx ...` to test higher.
- **Warm start vs resume:** `--warm_start` restarts the grid at its starting range; `--resume true` keeps it.
