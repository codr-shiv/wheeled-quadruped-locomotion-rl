# Model card — DHAV-Hy high-speed locomotion (speed stage v7, iteration 5000)

An omnidirectional velocity-tracking policy for DHAV-Hy. It drives up to about
5.1 m/s on flat ground, crosses ~10 cm obstacles, and recovers from 250 N lateral
pushes. It holds stance height with hips near zero. The design and every
experiment behind it are in `DEPLOYABILITY_RESEARCH.md` (section 11 for the speed
stage).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed3`. Config:
  `xterra_loco/mjlab/tasks/velocity/config/dhav1w/deploy_env_cfg.py`; terms in
  `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` and `mdp/commands.py`.
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF. 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) and 4 driven wheels.
- **Algorithm:** `rsl_rl` PPO with symmetry data augmentation
  (`Dhav1wSymmetryRunner`; Mittal et al. 2403.04359). Actor and critic MLP
  `[512, 256, 128]`, ELU, adaptive-KL learning-rate schedule. This is the stock
  architecture, unchanged.
- **Control:** 50 Hz. Leg joints take position targets; wheels take velocity
  targets.

## Interfaces

Unchanged from the starter contract:

- **Actor observation:** 360 dims, a 6-frame history, term-major, oldest frame
  first.
- **Action:** 16 dims, ordered FL, FR, RL, RR, and within each leg hip, thigh,
  calf, wheel.
- **Critic:** privileged observations, training only.

`deploy.yaml` is the authoritative machine-readable contract.

`final.pt` is TorchScript and contains two wrappers on top of the raw actor:

1. **Command clamp** (`command_clamp` in `deploy.yaml`). Each history frame's
   command is clamped to vx [−1.5, 5.5] m/s, vy [−1, 1] m/s and wz
   [−1.5, 1.5] rad/s. It also enforces a lateral-acceleration envelope:
   |wz| ≤ 2.943 / |vx|. The policy trained up to 6.0 m/s, but at exactly 6.0
   it slows to 3.3 m/s. The 5.5 clamp makes full throttle give 5.1 m/s.
2. **IMU slow-down governor** (`slowdown_governor`). When |roll rate| or
   |pitch rate| exceeds 1.5 rad/s, the forward command is capped at 3.0 m/s for
   1 s and then released at 1.5 m/s². It is stateful (`reset_state(batch)`
   resets it) and changes nothing in calm driving. Validated over 20 seeds: at
   5 m/s it cuts obstacle-sequence falls from 10/20 to 5/40 (section 11.9).
   `final_nogov.pt` is the same policy with the clamp but without the governor.

## Training

- **Lineage:** deploy → step → obstacle stages → speed stage. Within the speed
  stage the chain is v1 → v5 (model 2000) → v6 (model 2000) → **v7 (this
  model, iteration 5000)**. v7 was warm-started from v6 model 2000.
- **v7 run:** 8000 iterations, 4096 envs, 24 steps per env, about 1.57 s per
  iteration on one RTX 3060. Iteration 5000 was chosen by a gate every 500
  iterations (audit plus obstacle stress test) and a 36-seed confirmation.
- **Speed curriculum:** pooled top-band promotion. The cap reached 6.0 m/s.
- **Command lanes:** 20 % at-cap lane, 10 % turn-in-place lane, 15 % standing
  envs, and a 1 s command ramp with 20 % step envs.
- **Rewards:** capped forward progress, the professor's CG guard (7 cm circle),
  self-clearance margin, and a speed-scaled leg-pose penalty.
- **PPO:** seed 42 · LR 1e-3 adaptive-KL (`desired_kl` 0.01) · 5 epochs ·
  8 minibatches · γ 0.99 · λ 0.95 · entropy 0.01 · clip 0.2.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.1, MuJoCo-Warp 3.10.0.3,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, Python 3.12.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript: clamp + governor + actor | `06a88ad25efda5c80db44683ba44619e7e23b5cd271704591c9f65530e92eb8d` |
| `final_weights.pt` | raw checkpoint, iteration 5000 | `9592451068c66ecf036663a592cbc17b978dd0beab3638dcf8bb14fc81c97817` |
| `final_nogov.pt` | TorchScript: clamp + actor (governor fallback) | `23121a18cb23ae2cef92d4ec331759d671e235220958e3fbd03f5dc64198ca41` |
| `deploy.yaml` | action/observation/gain contract | `73bffc87c52bc0fa93142188b99ba4b50ca14640fa60c19e24a0e6f5bead0957` |
| `agent.yaml` | runner config | `5882208e8f24159498b11fb3a8bafb9c5f2953d0b4899eff455e11578fdeda63` |

## Evaluation

**Starter eval** (`scripts/eval_hs_dhav1w.sh submission/final.pt`, flat ground,
31 commands): no falls. `vx_err_rms` 0.077 m/s, `yaw_err_rms` 0.10,
`track_lin_exp` 0.90, `alive_frac` 1.00. Commands outside the trained box are
clamped: vx −2 → −1.5, vy ±1.5 → ±1, wz ±2 → ±1.5.

| Command | Measured | Height (m) |
|---|---|---|
| vx −1.0 | −0.95 | 0.440 |
| vx 0 | +0.03 drift | 0.439 |
| vx +1.0 | 0.92 | 0.432 |
| vx +2.0 | 1.87 | 0.434 |
| vx +3.0 | 2.70 | 0.434 |
| vy ±0.5 | ±0.44 | 0.444 |
| vy ±1.0 | ±0.94 | 0.453 |
| wz ±1.0 | yaw err RMS 0.16 | 0.436 |

**Speed sweep** (flat, no payload, deploy audit rollout, mean vx):

| cmd 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 8.0 |
|---|---|---|---|---|---|
| 3.71 | 4.19 | 4.70 | 5.14 | 5.15 | 5.10 |

**Obstacle stress test** (Terrain.py-style course, ~10 cm obstacles, 250 N
pushes, 70 s runs, 36 seeds per schedule): 18 falls in 144 runs.

| Schedule | Falls |
|---|---|
| fast | 1/36 |
| fast, long | 10/36 |
| fast, with turning | 1/36 |
| random commands | 6/36 |

The previous best (v6 model 2000) had 15/144; the difference is not
significant (p = 0.71).

**Deployability audit** (`scripts/deploy_audit.py`): 281 of 307 checks pass.

## Known limitations

- **Falls at ≥ 4.5 m/s through obstacle fields.** About 1 in 4 long fast runs
  fall, almost always within 0.1 s of hitting an obstacle at a 4.5–5 m/s
  command. The governor reacts after the hit, so it cannot prevent these falls.
- **Top speed is about 5.1–5.2 m/s.** Above 3.44 m/s (the wheel rolling limit)
  the legs supply the extra speed. Above 5 m/s a leg joint runs above 75 % of
  its no-load speed 93–100 % of the time.
- **High-friction turn-in-place is slow** (yaw error RMS ~0.28 at μ 1.6).
  Lateral motion is less smooth than forward motion; the audit flags
  action-rate violations on vy commands.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/deploy_audit.py --policy submission/final_nogov.pt
python scripts/export_deploy.py <run>/model_5000.pt --out <dir> --vx-max 5.5 --lat-acc 2.943 --slowdown 3.0,1.0,1.5,1.5
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF): xTerra
Robotics.
