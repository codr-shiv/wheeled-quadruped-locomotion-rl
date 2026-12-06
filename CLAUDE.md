# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single blind (proprioception-only) RL locomotion policy for xTerra's DHAV-Hy wheeled-legged quadruped, trained
end-to-end from iteration 0 by one command. Runs at 50 Hz: 360-d input (6 x 60 history of joint states/IMU, layout in
`deploy.yaml`), 16-d output (12 leg position targets, 4 wheel velocity targets). `final.pt` is the current submission
(TorchScript), produced by the curriculum described in [README.md](README.md).

## Setup

```bash
conda create -n dhav python=3.12 && conda activate dhav
pip install -e . && pip install -r requirements.txt      # mjlab 1.5.3, rsl_rl, torch (CUDA)
```

## Common commands

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/              # CPU tests, whole suite
OMP_NUM_THREADS=1 python -m pytest -q tests/test_motor_law_everywhere.py   # single test file
OMP_NUM_THREADS=1 python -m pytest -q tests/test_xt_curve.py::test_name   # single test

python train/run_all.py --dry          # show the plan and which steps are already done
python train/run_all.py --from-zero    # move existing outputs aside, retrain everything (~1.5 days, 1 GPU)
python train/run_all.py                # resume: finished steps are skipped
python train/run_all.py --export       # regenerate logs/eval/EVALUATION.md + final.pt / deploy.yaml / submission/

python runners/policy.py final.pt && python scripts/export_final.py --check final.pt      # sanity-load, 360 -> 16
python train/branches/eval_ft.py FT1 FT1_m300 logs/finetune/FT1/selected/model_300.pt --cap 7.0 --workers 12   # full eval battery
XT_ACT_LAW=xterra2026 python train/eval/terrain_view_xt2026.py --model $PWD/final.pt --gamma 1.0     # watch it (MuJoCo GUI)

tensorboard --logdir logs/tensorboard   # one continuous run, S0 iteration 0 -> FT1 model_300 -> C75
python train/branches/tb_sync_final.py  # rebuild that TensorBoard run after new logs
```

Training is reproducible as "same procedure from one command", not bit-identical (GPU nondeterminism).

## Architecture

**Curriculum pipeline**: `train/run_all.py` runs the whole thing — `train/run_pipeline.py` for the foundational
stages S0 through S4V, then `train/branches/launch_speedlane.sh` for the speed-lane stages S5A through S75, then
`train/branches/launch_finetune.sh` for the fine-tune stages FT1, FT2, ... (task E2E-PBT, reward-group scales from the
config's `fine_tune` block; see `docs/finetune/FT1.md`), then `train/branches/launch_conv2.sh` for the action-std
convergence stage C75 (method B on FT1_300, checkpoint chosen automatically by the eval battery + vetoes; it becomes
`final.pt` via `--export`; `docs/convergence/ACTION_STD_CONVERGENCE.md` section 9). Until C75 is trained, `final.pt`
is FT1 model_300. Every
stage warm-starts from the previous stage's checkpoint (actor + critic); command/domain-randomization curriculum and
terrain levels carry over; optimizer and iteration counter reset. From S5A on, each stage also KL-anchors to an
earlier checkpoint to bound drift. The full stage table (what each adds, iterations, KL anchors) is in
[README.md](README.md) and [logs/README.md](logs/README.md) (old -> new stage names, where every log is) — read them before touching any stage config.

Stages S0-SX train on the earlier 40 rad/s wheel model (`XT_WHEEL_ERA=w40`); SW1 onward uses the organisers' 33-35
rad/s wheels. This switch is driven by `run_all.py`, not a config flag you set by hand.

**Where the actual RL logic lives** (organizers' package structure, not reorganized — moving it breaks documented
paths; see [train/README.md](train/README.md) for the full map):

| what | where |
|---|---|
| stage task configs (`xTerra-Mjlab-Velocity-Dhav1w-E2E-S0..S6`) | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` |
| reward/event/curriculum terms (CG bound, fall penalty, latency) | `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` |
| domain randomization (Akkaya et al. 2019 ADR), sensor delay | `xterra_loco/mjlab/tasks/velocity/mdp/adr.py` |
| random forces anywhere on the body | `xterra_loco/mjlab/tasks/velocity/mdp/forces.py` |
| official leg torque curve + flipped braking | `xterra_loco/actuator_curves.py`, `xterra_loco/mjlab/assets/dhav1w/xt_curve_actuator.py` |
| robot constants — single source of truth | `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` |
| PPO / symmetry / KL anchor / warm-start-with-curriculum-carry | `config/dhav1w/rl_cfg.py`, `xterra_loco/mjlab/rl/{runner,anchored_ppo}.py` |
| training entry point (actual PPO loop) | `scripts/mjlab/train.py` |

Robot/motor constants (PD gains, efforts, armature, stance, action scales, collision model) are never changed once
set — `tests/test_constants_consistency.py` and `tests/test_motor_law_everywhere.py` enforce this everywhere the
curve is used. If you need to change a motor/leg-curve value, update
`xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` and expect both tests to need updating in lockstep.

**Per-stage gating**: every 500 iterations (see `train/README.md`), a gate runs on CPU while the GPU keeps training:
export + deployability audit (~300 checks) + speed probe (0/10 kg) + headless Terrain.py (corner payload, obstacles,
250 N shoves, friction) and, from S5 on, the same at 40 ms latency. A stage ends at its exit criterion (held), or 2
gates with no improvement after curriculum/ADR finish, or its iteration cap — never before `min` iterations. Hard
failure (value loss blowup or reward collapse) rolls back to the last good checkpoint. Top 3 gated checkpoints get a
96-seed eval; the winner is copied to `logs/pipeline/<stage>/selected/` and its forward cap / ADR ranges freeze for
later stages.

**Deployment runtime** (what actually gets exported and run on the robot):

- `runners/policy.py` — `DhavActor` (MLP 360-512-256-128-16, ELU) and `load_policy(path)`, loading either the root
  `final.pt` (TorchScript) or a raw checkpoint, with no other repo code as a dependency.
- `runners/run_policy.py` — `PolicyRunner`, the 50 Hz inference loop: builds the 6-frame term-major observation per
  `deploy.yaml`, runs the policy, returns 16 joint targets (leg positions = default + scale*action; wheel velocities
  = scale*action, clipped).
- `final.pt` itself bakes in zero-command wheel lock, heading hold (yaw integrated from gyro), command clamp to the
  trained range, and a lateral-acceleration envelope — all declared in `deploy.yaml` (`wheel_lock`, `heading_hold`,
  `command_clamp` sections), not hardcoded in the runner. The only runtime state is the heading-hold estimator, which
  self-resets on an episode-start observation.
- `deploy.yaml` is the joint/observation/action layout contract between training and the runner — treat it as the
  plant interface, not a free-form config. When a new leg curve or wheel era lands, it must carry o40 numbers
  (38.71/24.3); use `scripts/motor_curve_upgrade.py` to upgrade pre-o40 params rather than hand-editing.

**Novelty term**: `cg_guard` in `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` bounds the whole-robot COM
ground projection against the four-wheel axle rectangle (quadratic near-center penalty, linear rate penalty, hard
penalty outside the rectangle) — this is what lets strokes on driven wheels add speed above the wheels' own rolling
limit without the body swinging off its support.

**Logs layout**: `logs/pipeline/<S0..S4V>/`, `logs/speed6/<08_S5A..17_S75>/`, `logs/finetune/FT<n>/` and `logs/convergence/C75/` each hold that run's TensorBoard
events, resolved params, console log, and the checkpoint the next stage started from. `logs/tensorboard/curriculum`
is the one continuous run across the whole path. `logs/eval/` holds the eval battery output for `final.pt`.
Action-std convergence (methods A and B) is documented end to end in `docs/convergence/ACTION_STD_CONVERGENCE.md`.
`logs/README.md` maps old -> current stage names and says where every log is; runs off the path are in the untracked `discarded_logs/`.

**Tests** (`tests/`, run with `pytest`) check: robot constants match everywhere they're used
(`test_constants_consistency.py`), the motor/leg curve is applied consistently (`test_motor_law_everywhere.py`,
`test_xt_curve.py`), wheel-era switching, heading hold, command ramping, PBT protocol/core/env/resume, deploy audit
and deploy terms, convergence (`test_convergence_v2.py`), and pipeline/branch wiring. `tests/data/` holds fixture
eval results (speed probe, terrain288, torque RMS) used as regression baselines.

**Stress test**: `third_party/xterra_ultimate_test/` vendors the team's Terrain.py stress test at a pinned commit,
with one recorded patch (35 rad/s wheels). Don't edit it in place — patch via the documented mechanism and keep the
pin comment accurate.

## Conventions worth knowing before editing

- Any change to motor/leg-curve constants must keep `tests/test_constants_consistency.py` and
  `tests/test_motor_law_everywhere.py` passing — these are the actual guardrail against silently changing the
  physical plant mid-curriculum.
- Stage configs (`configs/pipeline.yaml`, `configs/branches/<STAGE>.yaml`) are the source of truth for iteration
  counts, exit criteria, and KL anchor targets — don't duplicate these values in code.
- `train/run_all.py --dry` before `--from-zero`: it's the way to see what's already done and avoid an accidental
  multi-day retrain.
- Seeds are fixed at 42 (configs and `train/run_all.py`); eval batteries use distinct seed ranges (e.g. 200-295 for
  stage selection, 300-495 for final) to keep train/selection/final-eval seeds non-overlapping.
