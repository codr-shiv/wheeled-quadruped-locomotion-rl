# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Non-negotiable rules

1. **Never change the URDF/MJCF files or any physical constraint we were given**: masses, inertias, actuator limits and torque curves, PD gains, action scales, joint limits, wheel speed limits. The README calls these "characterisations, not hyperparameters".
2. **Policy inputs and outputs are fixed.** The actor takes 360-d (6 × 60-d frames) and outputs 16-d. Never change the dimensions or their order.
3. **Submissions must follow the docs exactly.** See "Submission contract" below and README §1.
4. **Git (from `AGENTS.md`):**
   - Never `git commit` without asking first, and never push.
   - Keep the user's personal identity out of commits, branch names, code and docs. Use team-generic metadata (`team-8914`) and technical branch names.
   - Everything here is Inter IIT work and stays in private repos. Never add a public remote and never publish anything.

## Commands

The conda env is `dhav`. If `python` is not on PATH, use `/home/robotics/miniconda3/envs/dhav/bin/python`, or set `PY=...` for the shell scripts.

```bash
# Train. Defaults: TASK=...-TwoFold-Skate, ACTOR_ARCH=lstm (mlp/gru also work), NUM_ENVS=1536 (use 4096 on the A4000), MAX_ITER=20000, nohup background.
scripts/train_hs_dhav1w.sh
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold FOREGROUND=1 scripts/train_hs_dhav1w.sh
scripts/train_hs_dhav1w.sh --warm_start logs/.../model_N.pt   # weights only; curriculum restarts
scripts/train_hs_dhav1w.sh --resume true ...                  # same run: optimizer, iteration, curriculum state

# Evaluate. Reads the run's own deploy.yaml. The default forward sweep stops at 3 m/s; append --vx ... to go higher.
scripts/eval_hs_dhav1w.sh <ckpt.pt>              # VIEWER=1 for live view, TERRAIN=1 for the terrain battery
python scripts/mjlab/eval_speed_sweep.py <TASK_ID> <ckpt.pt> --device cuda:0   # pinned-vx sweep (defaults to cuda:1)

# GRU/LSTM checkpoints (model_N.pt with rnn.* weights) load in export_final.py, sim2sim and eval_policy too.
# Single MuJoCo rollout / video. --analyze is required: _rollout needs probes that are only built under it.
python scripts/sim2sim_mujoco_dhav1w.py ... --analyze --analyze-dir <out>

# Analyse a run
tensorboard --logdir logs/
python scripts/mjlab/plot_training_curves.py <run_dir> [<run_dir> ...]
python scripts/deep_analysis.py <run_dir> --stdout-log <file>.stdout.log   # writes analysis/deep/<run>/

# Tests: stdlib unittest, CPU only, no simulator. pytest is not installed.
PYTHONPATH=. python -m unittest tests.test_twofold_curriculum tests.test_skate_rewards -v
PYTHONPATH=. python -m unittest tests.test_twofold_curriculum.<Class>.<test_name>

# Submission
python scripts/export_final.py <run>/model_N.pt
python scripts/export_final.py --check submission/final.pt
```

Run output goes to `logs/him_rsl_rl/<experiment>/<run>/`, with stdout at `logs/him_rsl_rl/<experiment>/<run_name>.stdout.log`. `logs/`, `analysis/`, `outputs/` and `videos/` are gitignored. `submission/` is committed on purpose.

## Architecture

### Training stack
- **Call chain:** `scripts/train_hs_dhav1w.sh` → `scripts/mjlab/train.py` → `Dhav1wVelocityRunner` (`config/dhav1w/rl_cfg.py`) → `XTerraOnPolicyRunner` (`xterra_loco/mjlab/rl/runner.py`) → mjlab's runner → rsl_rl PPO.
- **Startup check:** the runner asserts the interleaved deploy contract at startup (joint order, action layout), so a drift between the MJCF and the config fails fast.
- **Checkpoint saves:**
  - Any env attribute named `_xt_speed*` is persisted for `--resume`. Curriculum state must use that prefix to survive a resume.
  - `params/deploy.yaml` is rewritten at every save, and pinned per checkpoint as `params/deploy_model_N.yaml`. `export_final.py` prefers the pinned copy, because the curriculum widens the command range during training.

### Tasks
Tasks are registered in `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py`. Paths below are relative to `xterra_loco/mjlab/tasks/velocity/`.

- **`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`:** built by `phase1_highspeed_env_cfg.py`, which is a thin override of `phase1_env_cfg.py`. It changes the speed ceiling, terrain, stance height and divergence guard. Reward terms, observations, payload DR and the H-Inf adversary come from phase1. Its curriculum is the stock simple one.
- **`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold`:** the current work on this branch. Built by `highspeed_twofold_env_cfg.py` on top of Phase1, so the policy contract is unchanged.
  - **Single tuning file:** `config/dhav1w/twofold_curriculum_cfg.py`. Edit values there only. It holds two configs:
    - `TwoFoldCurriculumCfg`, the curriculum.
    - `CommonFixesCfg`, curriculum-agnostic environment fixes, each with an ablation flag.
  - **Fold 1, `mdp/twofold_curriculum.py`:**
    - Per-axis caps with a banded gate. The top band must track, and the slow band and standing must not regress.
    - Consecutive passes are required to expand, and the cap retreats on failure.
    - Yaw is capped by speed (rollover limit).
    - The file also holds `terrain_levels_tracking`.
    - State lives in `env._xt_speed_twofold`. Register the curriculum term **before** `terrain_levels`. Don't name state `_xt_speed_stdk_*`, because `rewards._percmd_err2` reads that prefix as a kernel width.
  - **Fold 2, `mdp/twofold_commands.py`:**
    - Commands ramp toward a target at a randomized acceleration, with an ACS leash to the measured speed.
    - Lanes: dash from standing, delayed yaw, and lateral fading with speed. Heading control is off.
    - Gate statistics count only settled steps, measured against the target.
  - **Fold 3:** robustness level `rho` widens the payload COM band, push force and friction, but only while the speed gate is healthy.
  - **Supporting modules:**
    - `mdp/common_fix_rewards.py`: speed-gated anti-lift terms above about 2.5–3.4 m/s command, progress capped to the command, cost of transport (CoT), yaw linear tracking, self-collision count.
    - `mdp/disturbances.py`: 0.1 s horizontal push impulse.
    - `mdp/nan_guard.py`: replaces non-finite observations and resets the affected env as a timeout. Without it, a single NaN kills the run inside rsl_rl's `check_nan`.
- **`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate`:** TwoFold plus leg-propulsion and obstacle rewards. Built by `dhav1w_highspeed_twofold_skate_env_cfg` in `highspeed_twofold_env_cfg.py`.
  - **Values:** `SkateCfg` in `twofold_curriculum_cfg.py`, each term with an on/off flag.
  - **Terms:** in `mdp/skate_rewards.py`, rewards only:

    | Term(s) | Source | What it does |
    |---|---|---|
    | `leg_utility_swing`, `neighbor_swing` | Bjelonic 2010.06322 | Leg utility ellipse around the default-stance axle position; neighbouring-legs rule |
    | `segment_position_goal`, `position_stall` | Chamorro 2402.06143 | Position goal = command integrated over each segment in the world frame |
    | `stance_leg_push` | Ours | Rearward stance sweep, only for commands past about 3 m/s |

  - **Supporting changes:** stall relaxation on `wheel_air_dwell`, hip deviation speed-gated, friction top capped at 1.25.
  - **Robustness before speed:** `SkateCfg.robust_first` makes `rho` (COM, push, friction) rise to the problem-statement values at ≤ 2 m/s, and holds `cap_x` at 2.0 until speed unlocks. Unlock comes at `rho ≥ 0.8`, or after 60 decisions held at the lock (about 900 iterations), whichever is first; it latches, so speed can't stall overnight. Payload mass is −1 to +12 kg from the start.
  - **Density, CoT and stability terms:** `position_progress`, `touchdown_slip`, CoT eased while skating is being learned, and a speed-scaled `ang_vel_xy`. `stance_leg_push` is gated by wheel speed. Details are in plan doc §8.4.
  - **Skate-practice lane:** 10% of moving envs get leashed 3.6–4.5 m/s straight-line targets from iteration 0, and are excluded from every gate (marked as probe envs). They practise strokes alongside robustness training. Their speed is logged as `Curriculum/twofold/skate_vx`.
  - **Run-1 fixes (plan §8.5):**
    - terrain held at row ≤ 5 until speed unlocks;
    - `rho_step` 0.025;
    - smoothness penalties × 0.5;
    - `touchdown_slip` counts only strides with ≥ 0.05 s of air, at 2–3 m/s and above;
    - new `stride_air_time` (legged_gym feet air time) for the skating regime.
  - **`diagonal_stroke`:** pays a diagonal pair airborne together for commands above 3.0–3.6 m/s.
  - **Best policy:** the runner saves `<run>/best/model_best.pt`, `params/deploy.yaml`, `agent.yaml` and `best_info.yaml`. It picks the highest `cap_x` with `rho ≥ 0.8` and top-speed falls ≤ 8%. Export from there.
  - **Dashboard:** `python scripts/tb_dashboard.py <logdir>` adds a Custom Scalars tab with only the key curves.
  - **No free-wheel stage:** above 45 rad/s the wheel motor can only brake (`dc_motor_clip`), so skating means sweeping the grounded hub back. Never disable or alter the wheel actuators for a training stage.
  - **Reasoning:** plan doc §8.
  - **Tests:** `tests/test_skate_rewards.py`.
- **Plan doc vs code:** `HIGH_SPEED_LOCOMOTION_IMPLEMENTATION_PLAN.md` is the design spec. §8 is the final, reviewed version; where §1–7 disagree with it, §8 wins. Some file names in §1–7 differ from the real ones, so trust the code. Reward functions live in:
  - `mdp/rewards.py`, for example `mechanical_power_pos`
  - `mdp/go2_parity_rewards.py`, for example `directional_progress`, `*_when_stalled`
  - `mdp/common_fix_rewards.py`

### Observation / action contract
- **Actor obs (360-d):** term-major and oldest-first. Each term's 6 frames are contiguous. A wrong order raises no error; the policy just behaves like noise.
- **One-step terms (60-d):**

  | Term | Dims |
  |---|---|
  | `cmd` | 3 |
  | `ang_vel` | 3 |
  | `gravity` | 3 |
  | `joint_pos` (wheels zeroed) | 16 |
  | `joint_vel` | 16 |
  | `last_action` | 16 |
  | `pose_cmd` | 3 |

- **Critic:** 414-d, privileged. Privileged info (terrain etc.) may only go to the critic, because the actor is blind.
- **Action (16-d):** interleaved per leg as `[FL_hip, FL_thigh, FL_calf, FL_wheel, FR_…, RL_…, RR_…]`.
  - Legs are PD position targets: scale 0.125 rad for hip, 0.25 rad for thigh and calf.
  - Wheels are velocity targets: scale 5.0 rad/s.
- **Reference:** the `scripts/sim2sim_mujoco_dhav1w.py` docstring is the canonical wire-format reference.

## Submission contract

`submission/` holds the following, all from the **same run**:
- `final.pt`: TorchScript actor. The organisers do not import our code.
- `final_weights.pt`
- `deploy.yaml`
- `agent.yaml`
- `MODEL_CARD.md`

Before any push:
1. Open `deploy.yaml` and confirm the velocity limits, joint order, action scales and PD gains match training.
2. Run `export_final.py --check`.
3. Run `scripts/eval_hs_dhav1w.sh submission/final.pt`.

Any architecture change (widths, activation, obs layout, history length) must be committed together with the checkpoint it produced. `export_final.py` only knows the stock MLP.

## Physics that shapes design

- **Wheel rolling ceiling: about 3.44 m/s** (40 rad/s × 0.086 m). Beyond it only leg strokes add speed. 45 rad/s (3.87 m/s) is the no-load intercept and is not reachable.
- **Wheel torque falls linearly with speed** (BLDC model). Little torque is left near the top of the range.
- **Leg torque follows xTerra's measured o40 curve** (dyno, 2026-11-24; `xterra_loco/mjlab/assets/dhav1w/measured_curve.py`): hip/thigh `|tau| <= min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)`, flat to 9.9 rad/s, zero at 24.3 rad/s; calf ×2 torque at ½ speed (77.42 N·m, zero at 12.15 rad/s). Braking uses the same curve (no braking data yet). `scripts/_actuator.py` applies it in every sim2sim tool, also to old checkpoints whose deploy.yaml still carries the linear 40 N·m / 19.03 rad/s descriptor; `--actuator-model dcmotor` reproduces the old law.
- **Default stance gives base height 0.44049 m:**

  | Joint | Front | Rear |
  |---|---|---|
  | hip | 0.0 | 0.0 |
  | thigh | 0.65 | 0.87 |
  | calf | −1.44 | −1.37528 |

  The hardware dash starts from this pose with at least 10 kg of payload, so the zero-command posture must match `default_joint_pos`.
- **Scored envelope:** payload COM ±7 cm in xy and +14 cm in z, 250 N × 0.1 s lateral push, about 10 cm obstacles. 70° pitch or roll counts as a fall. Self-collision is counted.
- **Wheel action std is capped at 4.0** in `rl_cfg.py`. Without the cap, wheel std runs away while leg std collapses. Read `Policy/std_legs` and `Policy/std_wheels` separately.
