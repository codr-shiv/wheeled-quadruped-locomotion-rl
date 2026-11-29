# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An RL locomotion stack for the DHAV-Hy (code name DHAV-1W) wheeled quadruped, built for the xTerra Robotics high-speed challenge at Inter IIT Tech Meet 15.0. It runs on MuJoCo through mjlab 1.5.3 (MuJoCo-Warp on GPU) with `rsl_rl` PPO. The goal is a **blind** velocity-tracking policy that drives as fast as it can without falling or self-colliding. The problem statement is `xTerra Robotics.pdf`. The full design and run history is in `DEPLOYABILITY_RESEARCH.md` (numbered sections that the task docstrings cite) and `handover/TRAINING_GUIDE.md`.

## Commands

The environment is the conda env `dhav` (`pip install -e .` then `pip install -r requirements.txt`; install torch from the PyTorch index for your CUDA version).

```bash
# Train. The wrapper defaults to the starter task; pass TASK=... for the Deploy family.
TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwDR FOREGROUND=1 scripts/train_hs_dhav1w.sh
python scripts/mjlab/train.py --task <task-id> --num_envs 4096 --headless --logger tensorboard \
    --warm_start submission/final_weights.pt   # weights only: fresh optimizer, iteration 0, fresh curriculum
#   --resume / --load_run / --checkpoint continue the same run, with its optimizer and curriculum state
tensorboard --logdir logs/

# Export a checkpoint to the submission format
python scripts/export_final.py logs/.../model_N.pt          # stock export to submission/
python scripts/export_final.py --check submission/final.pt
python scripts/export_deploy.py <ckpt.pt> --out <dir> --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5   # Deploy family: command clamp + IMU governor

# Evaluate
scripts/eval_hs_dhav1w.sh <policy.pt>                       # organisers' command sweep -> analysis/hs_dhav1w/
python scripts/deploy_audit.py --policy <policy.pt> --workers 6 --out analysis/audit/<name>   # ~300-check deployability gate

# Tests (CPU, no simulator for the first two)
python -m unittest tests/test_deploy_terms.py tests/test_deploy_audit.py tests/test_xt_curve.py
python -m unittest tests.test_deploy_terms.TestHeightDeadband      # a single test class
```

There is no linter config beyond a stray `.ruff_cache`. Run CPU-side scripts with `OMP_NUM_THREADS=1` and keep to about 14 simulation workers. More caused a freeze once.

## Architecture

**Task registry.** `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` registers each task ID with mjlab. Each ID pairs an env-cfg factory with the shared PPO cfg and a runner class. The tasks form a lineage, each one building on the last:
- the starter: `HighSpeed-Dhav1w-Phase1` (`phase1_highspeed_env_cfg.py`, built on `phase1_env_cfg.py`);
- Phase A, on the DC motor law: `Deploy` → `Deploy-Step` → `Deploy-Obstacle` → `Deploy-Speed*` → `Deploy-ObstacleFast` (run A) → `Deploy-Ride` (run B);
- Phase B, on the official leg curve: `Deploy-HwCurve` → `Deploy-HwDR` (the current submission) → `Deploy-HwForces` → `Deploy-HwSpeed`.

All Deploy-family factories live in `deploy_env_cfg.py`. Each one copies its parent's cfg and changes only what its docstring lists. Their reward terms live in `mdp/deploy_terms.py`. The older `mdp/rewards.py` and `mdp/go2_parity_rewards.py` serve the starter and phase1 tasks.

**MDP pieces** (`tasks/velocity/mdp/`):
- `commands.py` and `curriculums.py`: per-env speed curriculum with promotion and demotion hysteresis. State is kept on env attributes prefixed `_xt_speed`.
- `adr.py`: automatic domain randomisation. It widens a range only when performance at its edge passes a threshold. It paces the DC → official-curve blend, motor/sensor DR and forces.
- `domain_randomization.py`, `forces.py`, `terminations.py`, `self_clearance.py`, `nan_guard.py`: DR, pushes, terminations, the self-clearance margin, and a guard that resets an env with non-finite observations.
- `symmetry_dhav1w.py`: left/right mirror maps used by `Dhav1wSymmetryRunner`.

**Runner** (`xterra_loco/mjlab/rl/runner.py`): stock rsl_rl actor-critic with an MLP of 512-256-128 and ELU. It adds three things:
- it writes `params/deploy.yaml` at startup;
- it carries the `_xt_speed*` curriculum state through save and load;
- it handles `--warm_start`, passed in through the `XTERRA_WARM_START` env var.

`anchored_ppo.py` adds a KL-style penalty toward a frozen reference policy. It is a training loss only and does not change the exported actor. `rl_cfg.py` holds the PPO hyperparameters and runner classes.

**Env-var switches:**

| Variable | Default | Effect |
|---|---|---|
| `XT_ANCHOR_BETA` | 0 = off | strength of the anchor penalty |
| `XT_ANCHOR_CKPT` | `submission/final_weights.pt` | reference policy for the anchor |
| `XT_WARM_STD_SCALE` | unset | scales the warm-started action std |
| `XT_ACTOR_HISTORY_LEN` | 6 | actor history length |
| `XT_FORCE_SCALE` | 1.0 | push size in `deploy_audit.py` |
| `XT_ACT_LAW=xterra2026` | unset | swaps in the official curve in the test tools |

**Actuators.** Training uses mjlab's `DcMotorActuator`. Phase B tasks use `assets/dhav1w/xt_curve_actuator.py` (`XtCurveDcMotorActuator`). On the motoring side it blends the DC law with the official XTerra leg curve, `tau = min(38.71, 53.34 − 0.9759ω − 0.04997ω²)`, where the knee gets 2× the torque at ½ the speed. Braking and the wheels stay on the DC law. The curve table shared by training and the test tools is `xterra_loco/actuator_curves.py`. `scripts/_actuator.py` is the matching model on the evaluation side.

**Sim2sim and evaluation side** (`scripts/`):
- `sim2sim_mujoco_dhav1w.py` is plain MuJoCo, outside mjlab. Its module docstring defines the obs/action contract.
- `eval_policy_dhav1w.py` builds on it, and `deploy_audit.py` builds on that.
- The `_*.py` files are helpers for scenes, contacts, analytics and the chase cam.
- These scripts replay a policy through its own `deploy.yaml`.
- Generated scene files (`xmls/scene_*`) are rewritten on every run. Two audits running at once corrupt each other's `scene_flat.xml`, so give `deploy_audit.py` its own time slot.

**The deploy contract.** `xterra_loco/deploy/mjlab_writer.py` writes `deploy.yaml`, which records joint order, action scales, PD gains, clips, `default_joint_pos` and the observation layout.

## Hard constraints

- **Actor I/O is fixed: 360 inputs (6 frames × 60-d) and 16 outputs.** The observation is *term-major*: each term holds its own frames contiguously, oldest first. The command term (vx, vy, wz) comes first, and `export_deploy.py` relies on that. A wrong ordering raises no error, and the policy just behaves like noise. Joint order is FL, FR, RL, RR, each hip, thigh, calf, wheel.
- **Never modify the URDF/MJCF, masses, PD gains, action scales, torque or velocity limits, the stance (`INIT_STATE`) or the posture.** These are hardware characterisations, not hyperparameters. The wheel's joint damping in `dhav1w_constants.py` must stay consistent with `xmls/dhav1w.xml`.
- **Submission contract.** `submission/` holds `final.pt` (TorchScript, deterministic mean), `final_weights.pt`, `deploy.yaml`, `agent.yaml` and `MODEL_CARD.md`, all from the same run. The architecture in the committed code must match the weights at every commit. Before pushing, check the velocity limits and the command clamp in `deploy.yaml`, and confirm that `scripts/eval_hs_dhav1w.sh submission/final.pt` runs in a clean checkout.
- `--warm_start` needs identical obs and action widths, and loading is strict. Anything scheduled on the iteration count restarts from zero.
- Pure rolling tops out at 40 rad/s × 0.086 m = 3.44 m/s. Speed above that has to come from leg strokes. Under the DC law the knee is the limit at about 5.2–5.5 m/s.

## Working rules

These rules come from the user and from `handover/HANDOVER.md`:
- Commit or push only when asked. Do not commit `candidates/`.
- Discuss reward or curriculum changes before starting a training run, and start a run only on the user's go. Run training as a `systemd-run --user` unit so it survives the session.
- Never stop another job on the GPU. Queue behind it.
- Gate every 500 iterations: export, audit, then the Terrain.py stress test. Judge each gate against the current best on what the user sees driving: falls, cruise and top speed, speed recovery, push recovery and turn tracking. The audit check count is supporting evidence only. Lead with regressions, and give a verdict of IMPROVED, STALLED or DEGRADED. Two stalls in a row means stop and discuss. A degrade means stop, diagnose and fix.
- Never pick a checkpoint by training reward. Judge falls on fresh seeds that were never used for selection.
- The Terrain.py stress tools in `handover/tools/` expect to sit in `outputs/runc/` and need the organisers' repo at `~/xterra_ultimate_test`. Several hard-code paths from another PC, as does `watch.sh`, so fix those first. Terrain.py silently falls back to its own `submission/final.pt` when `--model` does not resolve, so always pass an absolute path.
- `logs/`, `analysis/`, `outputs/` and `MUJOCO_LOG.TXT` are git-ignored.
