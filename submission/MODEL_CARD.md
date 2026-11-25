# Model card — DHAV-Hy high-speed locomotion (run B "ride", iteration 500)

An omnidirectional velocity-tracking policy for DHAV-Hy that drives up to ~5.2 m/s on flat ground,
crosses ~10 cm obstacles, recovers from 250 N lateral pushes and holds stance height with hips near
zero. Its legs act as an active suspension: after a wheel hits an obstacle the body rides up and down
within the height deadband instead of pitching or rolling, so the slow-down governor fires rarely and
the robot keeps its speed through obstacle fields. Every design decision and experiment is in
`DEPLOYABILITY_RESEARCH.md` (sections 11.13–11.15 for this model).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride`
  (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/deploy_env_cfg.py`; terms in
  `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` and `mdp/commands.py`)
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO with symmetry data augmentation (`Dhav1wSymmetryRunner`; Mittal et al. 2403.04359);
  actor and critic MLP `[512, 256, 128]`, ELU, adaptive-KL LR schedule — the stock architecture, unchanged
- **Control:** 50 Hz; leg joints take position targets, wheels take velocity targets

## Interfaces

Unchanged from the starter contract: actor observation 360 dims (6-frame history, term-major, oldest
first), action 16 dims (FL, FR, RL, RR; hip, thigh, calf, wheel), privileged critic for training only.
`deploy.yaml` is the authoritative machine-readable contract.

`final.pt` is TorchScript with two wrappers around the raw actor:

1. **Command clamp** (`command_clamp` in `deploy.yaml`): each history frame's command is clamped to
   vx [−1.5, 5.5] m/s, vy [−1, 1] m/s, wz [−1.5, 1.5] rad/s, plus the lateral-acceleration envelope
   |wz| ≤ 2.943 / |vx|. 5.5 m/s is the trained cap.
2. **IMU slow-down governor** (`slowdown_governor`): when |roll rate| or |pitch rate| exceeds 1.5 rad/s
   the forward command is capped at 3.0 m/s for 1 s, then released at 1.5 m/s². Stateful
   (`reset_state(batch)`); it changes nothing in calm driving. With this policy it fires on 19 % of
   obstacle impacts (52–55 % for earlier policies). `final_nogov.pt` is the same policy without it.

## Training

- **Lineage:** deploy → step → obstacle → speed stages → v7 (model 5000, previous submission) →
  **run A** (obstacle exposure, model 500) → **run B** (this model, iteration 500 of 2500, warm-started from run A model 500).
- **Run A changes** (section 11.13): a 100 × 60 m terrain grid with ~70 % sharp-edged box obstacles
  (2.5–12 cm) and an off-grid time-out reset, so fast envs drive on obstacles 72 % of the time instead
  of 21 %; per-wheel friction 0.15–1.6 re-sampled every 2.5–4 s (was once per robot at startup);
  forward command fixed at −1.5..5.5 m/s.
- **Run B change** (section 11.14): a ride-quality term, weight −2.462, on
  Σ relu(|roll/pitch rate| − 0.8 rad/s)², active only for 0.6 s after a wheel hits an obstacle edge
  (contact normal tilted > 45° with > 30 N; simulator truth, used only in the reward). The weight was
  calibrated so the term costs ~12 % of the forward reward inside impact windows.
- 4096 envs, 24 steps per env, ~1.9 s per iteration on one RTX 4090. Iteration 500 was picked from
  gates every 500 iterations (audit + Terrain.py-style stress), a 12-seed run-off of the top three, and
  a 36-seed confirmation.
- **PPO:** seed 42 · LR 1e-3 adaptive-KL (`desired_kl` 0.01) · 5 epochs · 8 minibatches · γ 0.99 ·
  λ 0.95 · entropy 0.01 · clip 0.2
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.1, MuJoCo-Warp 3.10.0.3, rsl-rl-lib 5.4.0, PyTorch 2.13.0, Python 3.12

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript: clamp + governor + actor | `bf88b94aa855296cf0cc05b362e31dde3f6ce47eb15daf8a2307111279cdf7c3` |
| `final_weights.pt` | raw checkpoint, run B iteration 500 | `e42e39f6780a3d7c1790824d60f66e0f5843506f10d266d0b55cd585def75bb1` |
| `final_nogov.pt` | TorchScript: clamp + actor (governor fallback) | `4d82e09a6dff821ec9c290eb9cb48beb6754ba92544974644dbfe96e97d3ad55` |
| `deploy.yaml` | action/observation/gain contract | `73bffc87c52bc0fa93142188b99ba4b50ca14640fa60c19e24a0e6f5bead0957` |
| `agent.yaml` | runner config | `a9ca1e50832b663b1f35462a7ce9f63f08b96379fd9b5e01f1cc6ddff1953624` |

## Evaluation

**Starter eval** (`scripts/eval_hs_dhav1w.sh submission/final.pt`, flat, 31 commands): no falls;
`vx_err_rms` 0.092 m/s, `yaw_err_rms` 0.085, `track_lin_exp` 0.89, `alive_frac` 1.00.

| Command | Measured | Height (m) |
|---|---|---|
| vx −1.0 | −0.88 | 0.437 |
| vx 0 | +0.06 drift | 0.439 |
| vx +1.0 / +2.0 / +3.0 | 0.89 / 1.88 / 2.75 | 0.434 / 0.431 / 0.430 |
| vy +0.5 / +1.0 | 0.46 / 0.94 | 0.447 / 0.455 |
| wz +1.0 | yaw err RMS 0.13 | 0.438 |

**Speed sweep** (flat, no payload, mean vx): cmd 5.0 → 4.72, 5.5 → 5.22, full throttle → 5.23 m/s.

**Obstacle stress test** (Terrain.py-style course, ~10 cm obstacles, 250 N pushes, per-wheel friction
changes, 70 s runs, 36 seeds per schedule, identical seeds for every policy):

| | v6 2000 | v7 5000 | run A 500 | **this model** |
|---|---|---|---|---|
| Falls / 144 | 15 | 18 | 10 | **9** |
| fast / long / fast+yaw / random | 2 / 7 / 4 / 2 | 1 / 10 / 1 / 6 | 1 / 8 / 1 / 0 | 1 / 5 / 1 / 2 |

**Impact response** (8 long fast runs, ~150 obstacle impacts): median peak roll/pitch rate after an
impact at > 3.5 m/s 1.20 rad/s (v7 5000: 1.65; run A: 1.84); impacts that trip the governor 19 %
(v7: 55 %); mean / median speed through the course 3.65 / 3.85 m/s (v7: 3.33 / 3.13).

**Deployability audit** (`scripts/deploy_audit.py` on the clamped export): 276 of 307 checks pass.
High-friction turn in place (μ 1.6, 1 rad/s): wz error 0.25, hips p95 0.26 rad, torque > 75 % for 0.5 %
of the time, self-clearance 2.5 cm.

## Known limitations

- **Falls on obstacle fields at ≥ 4.5 m/s are reduced, not eliminated.** About 1 in 7 long fast runs
  still falls (5/36), mostly front-wheel trips on obstacles about as tall as the wheel radius
  (8.6 cm), which a blind policy can only absorb after contact. The reduction versus v7 5000
  (18 → 9 / 144) is borderline significant (p = 0.10).
- **Top speed ~5.2 m/s.** Above the 3.44 m/s wheel-rolling limit the legs supply the extra speed and run
  close to their joint-speed limits.
- **Zero-command drift ~0.06 m/s** without payload on flat ground (0.001 m/s with the 10 kg payload).
- **Body height moves more after impacts** (6.7 cm swing vs 4.7 cm for v7): the suspension trades
  attitude for vertical travel within the ±5 cm height deadband.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/deploy_audit.py --policy submission/final_nogov.pt
python scripts/export_deploy.py <run>/model_500.pt --out <dir> --vx-max 5.5 --lat-acc 2.943 --slowdown 3.0,1.0,1.5,1.5
```

Training: run A = `xTerra-Mjlab-Velocity-Dhav1w-Deploy-ObstacleFast` warm-started from v7 model 5000;
run B = `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride` warm-started from run A model 500 (both 2500 iterations,
4096 envs, `scripts/train_hs_dhav1w.sh`).

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF): xTerra Robotics.
