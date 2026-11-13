# Model card — DHAV-Hy high-speed locomotion (SprintV3-D2, iteration 7999)

A single velocity-tracking policy for the DHAV-Hy wheeled quadruped: forward
(−1 to 7.75 m/s trained), sideways (±1 m/s) and turning (±1.5 rad/s) commands,
plus a base-pose command, on one network. It rolls at low speed and switches to
leg strokes past the 3.44 m/s wheel ceiling (trot at 4–5 m/s, a faster mixed
gait above). Trained from scratch under the problem-statement randomisation:
0–12 kg payload with the whole-robot COM moved up to ±7 cm (x, y) and +14 cm
(z), pushes up to ~250 N × 0.1 s, friction 0.2–1.25, 2–10 cm obstacles, gyro
bias. Full write-up: `IMPLEMENTATION_PLAN.md` (repo root).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-SprintV3-D2-Dhav1w`
  (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/sprint_v3_env_cfg.py`, `decimation=2`)
- **Robot:** DHAV-Hy, 16 DoF — 12 leg joints (FL/FR/RL/RR × hip/thigh/calf)
  + 4 driven wheels. Robot model, masses, inertias, actuator limits and
  torque–speed curves, PD gains, action scales and joint limits are xTerra's,
  unchanged. Training enables robot-robot collisions (geom `conaffinity` 1) to
  match the evaluator's `dhav1w.xml`.
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) via `XTerraOnPolicyRunner`
  with `EstimatorPPO` (`xterra_loco/mjlab/rl/estimator.py`) and left-right
  mirror data augmentation (`tasks/velocity/mdp/symmetry.py`).
- **Architecture:** a velocity estimator MLP `[256, 128]` (360 → 3, body
  linear velocity, trained by regression on the simulator's true velocity),
  and an actor MLP `[512, 256, 128]` on the 360 observations plus the 3
  estimates (363 → 16). ELU. Critic MLP `[512, 256, 128]` on 414 privileged
  observations. `final.pt` contains estimator and actor: **360 in → 16 out**.
- **Control:** **100 Hz** (`policy_dt` 0.01, decimation 2, as in the README's
  "We use 2"). The problem statement specifies 50 Hz for hardware; see Known
  limitations. Leg joints take position targets, wheels velocity targets.
  Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first; at a reset every frame
holds the first live frame. Per frame, 60 dims:

| term | dims | scale | training noise |
|---|---|---|---|
| velocity command (vx, vy, wz) | 3 | 1 | — |
| base angular velocity (IMU gyro) | 3 | 0.25 | ±0.2 rad/s + per-episode bias ±0.01 rad/s |
| projected gravity | 3 | 1 | ±0.05 |
| joint positions (rel. to default, wheels zeroed) | 16 | 1 | ±0.01 + encoder bias ±0.015 rad |
| joint velocities | 16 | 0.05 | ±0.5 rad/s |
| last action | 16 | 1 | — |
| base-pose command (height, pitch, roll) | 3 | 1 | — |

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets (offset from
`default_joint_pos` × action scale), the fourth a wheel velocity target.

**`final.pt` is stateless and deterministic** (the action mean). It contains no
heading-hold wrapper. A gyro-integrating heading-hold wrapper is available from
`scripts/export_final.py <ckpt> --heading-hold 0.5 0.5`; it declares its state
in `deploy.yaml` and is not part of this submission until xTerra confirms a
stateful `final.pt` is acceptable.

**Commands trained against** (`deploy.yaml: twist_command`, set to the final
curriculum state; the run's own `params/deploy.yaml` was written at iteration
0 with the starting caps): forward −1.0 to 7.75 m/s, lateral ±1.0 m/s (scaled
down with forward speed: full up to 3 m/s, × 0.3 at ≥ 6 m/s), yaw ±1.5 rad/s.

The authoritative machine-readable contract is `deploy.yaml`.

## Training

- **Command:** `scripts/tmux_train_v3.sh` (task above), 4096 environments,
  8000 iterations: iterations 0–1011 in run `v3d2_scratch_20261113_000220`,
  resumed from `model_1000` (curriculum state restored) to 7999 in run
  `v3d2_resume_20261113_023831`. About 11.5 h wall clock, 4.9–5.3 s/iteration.
- **PPO:** seed 42 · num_steps_per_env 48 · LR 1e-3 adaptive-KL (desired_kl
  0.01) · epochs 5 · minibatches 8 · γ 0.995 · λ 0.975 · entropy 0.0025 · clip
  0.2 · action std capped at 2.0 · estimator Adam lr 1e-3.
- **Episodes:** 20 s with 10 s command segments; terrain 35 % flat, 45 % random
  rough (≤ 10 cm), 20 % discrete obstacles (2–10 cm); 150 m border.
- **Commands:** ramped like a radio stick; 20 % instant launches at the target,
  15 % instant jumps, 40 % dead-straight zero-yaw commands, 10 % pure turn or
  pure lateral, 10 % 3.6–4.5 m/s stroke practice, 8 % stop.
- **Curriculum (final state):** forward cap 1.0 → 7.75 m/s and yaw cap 0.5 →
  1.5 rad/s (S-Cheetah two-fold, gated on ≥ 80 % / 60 % tracking and fall
  rate < 0.08); robustness level ρ 0 → 1 (payload COM band and push widen to
  the PS range), one ramp at a time; terrain levels.
- **Randomisation at ρ = 1:** payload 0–12 kg on the 8.08 kg trunk (25 % of
  robots unloaded), trunk-COM offset ±12.8 cm x/y and −3 to +25.5 cm z
  (= whole-robot ±7 / +14 cm with 10 kg), velocity pushes ±1.0 m/s every
  1–3 s, friction 0.2–1.25, encoder bias, gyro bias, actuator delay.
- **Falls:** tilt beyond 70° terminates (the PS fall rule).
- **Rewards:** 43 terms; the full table with weights is in
  `IMPLEMENTATION_PLAN.md` §9.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.19.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.13
- **Hardware:** 1× NVIDIA GeForce RTX 5050 Laptop GPU (8 GB)

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript estimator + actor, iteration 7999, stateless | `20b1594e949f67a7f085d9008e1178d1e1321c585d2ef0550dc57a9a504c3a3a` |
| `final_weights.pt` | raw training checkpoint, iteration 7999 (incl. curriculum state) | `67796dba1f155fa5861f049b4c8cac36619e94338e292ba9b7f8eec9903e1be7` |
| `deploy.yaml` | action/observation/gain contract (100 Hz; trained command envelope) | `76be4761d449cdceccc909c996e0c29845fd314cd8be948723036421c7a9a627` |
| `agent.yaml` | runner config, incl. activation and estimator | `8eacf1679a378a679b9f4dc4dc621606f3d44a287fd04b88ffeaedf198a2097d` |

## Evaluation

xTerra's evaluator (`scripts/eval_hs_dhav1w.sh`, files identical to the
starter commit `b9a62dc`), CPU MuJoCo, no payload. Every command is applied
from standing at step 0; 8 s per run, 2.5 s transient discarded.

**README pass (flat): 41 runs, 0 falls.** `vx_err_rms` 0.081 m/s,
`yaw_err_rms` 0.102 rad/s, alive fraction 1.00.
**Terrain pass (`TERRAIN=1`): 51 runs, 0 falls** (flat, uneven, stairs).
**Forward sweep to 7 m/s** (documented `--vx` override): 45 runs, 0 falls.

**Forward, flat (m/s)**

| Command | Reached | | Command | Reached |
|---|---|---|---|---|
| −2.0 | −2.24 | | 2.0 | 1.84 |
| −1.0 | −1.13 | | 2.5 | 2.23 |
| −0.5 | −0.58 | | 3.0 | 2.61 |
| 0.0 | −0.03 | | 4.0 | 3.86 |
| 0.5 | 0.57 | | 5.0 | 4.76 |
| 1.0 | 1.07 | | 6.0 | 5.61 |
| 1.5 | 1.47 | | 7.0 | **5.77** |

**Sideways, flat (m/s):** −1.5 → −1.43, −1.0 → −1.12, −0.5 → −0.61,
0.5 → 0.63, 1.0 → 1.14, 1.5 → 1.45.

**Turning, flat (rad/s):** ±0.5 → ±0.31, ±1.0 → ±0.68/0.71, ±1.5 → ±1.03/1.06,
±2.0 → ±1.45.

**Terrain, up to 2 m/s:** flat and uneven track forward commands within
~8 % (2.0 → 1.84 / 1.85 m/s); stairs are not climbed (≤ 0.15 m/s) but no run
fell.

**Training simulator (mjlab, 128 robots, 8 s per speed, launched from
standing):**

| Condition | Speed at 7 m/s cmd | Falls (70°) | Drift, m per 10 m |
|---|---|---|---|
| flat, no payload | 7.20 | 0 % at every speed | 0.17–0.25 at 4–7 m/s |
| flat, 10 kg | 6.73 | 0 % | 0.30–0.43 at 5–7 m/s |
| flat, 10 kg, COM 7 cm left, heading loop on | 5.81 | 0 % | 0.70–1.15 at 6–7 m/s |
| rough (≤ 10 cm), no payload | 6.01 | 0–5.5 % above 3.5 m/s | 0.43–0.66 at 4–7 m/s |
| rough, 10 kg | 5.37 | 3–12 % above 3.5 m/s | 0.48–0.72 at 4–7 m/s |

## Known limitations

- **Top speed in xTerra's simulator is about 5.8 m/s** at a 7 m/s command
  (7.2 m/s in the training simulator). The cause of the gap is not isolated.
- **100 Hz.** The problem statement says the policy runs at 50 Hz; the README
  says xTerra uses decimation 2. To be confirmed for hardware.
- **Straight-line drift** without a heading loop: 0.17–0.25 m per 10 m on flat,
  0.43–0.66 on rough (no payload, mjlab), more with an offset payload. The
  actor has no heading observation; the optional wrapper above reduces this to
  0.03–0.19 m per 10 m.
- **Falls on rough ground above 3.5 m/s** in mjlab: 0–5.5 % without payload,
  3–12 % with 10 kg, up to 17 % with the 7 cm offset. Obstacles taller than
  10 cm (beyond the PS) can wedge the robot.
- **Pose commands are not tracked:** the errors equal the commanded height,
  pitch and roll offsets.
- **Zero-command stance differs from `default_joint_pos`:** base 0.453 m
  against 0.44049 m nominal; front calves 0.15 rad straighter, rear thighs
  0.17 rad more upright (MuJoCo, 8 s, no payload). It also creeps 0.21 m
  backwards in 8 s at a zero command.
- **Turning reaches about 62–72 % of the command** (0.5 → 0.31 rad/s,
  2.0 → 1.45 rad/s), more than earlier policies but short of exact.
- **Stairs are not climbed.**
- **Hardware limits at top speed not yet checked** for this policy (joint
  speed vs no-load, joint stops, self-contacts).
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
TERRAIN=1 scripts/eval_hs_dhav1w.sh submission/final.pt
scripts/eval_hs_dhav1w.sh submission/final.pt --vx -2.0 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 4.0 5.0 6.0 7.0
```

Training from scratch: `scripts/tmux_train_v3.sh`; resume with
`RESUME_RUN=<run> RESUME_CKPT=model_<N>.pt MAX_ITER=<remaining> scripts/tmux_train_v3.sh`.
Export: `python scripts/export_final.py <ckpt>` then
`python scripts/export_final.py --check submission/final.pt`.

## Provenance

Config and code: this repository (branch `kachua`). Robot description
(MJCF/STL/URDF) and evaluator: xTerra Robotics.
