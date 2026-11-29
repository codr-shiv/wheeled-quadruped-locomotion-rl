# Model card: DHAV-Hy high-speed locomotion on the official XTerra leg curve (Stage 2, iteration 700)

An omnidirectional velocity-tracking policy for DHAV-Hy, trained on the organisers' **official XTerra leg-actuator
curve**. It drives up to 5.3 m/s on flat ground, carries the 10 kg corner payload, crosses ~10 cm obstacles, and
recovers from 250 N lateral pushes.

It was chosen over a faster candidate (+7–10 %, same fall rate) for three reasons:
- it passes the smoothness and self-clearance checks that candidate fails;
- it is more robust to actuator latency;
- the organisers' gate scores stability, smoothness and self-collision before speed.

The full record of every stage, test and rejected change is in `training_logs/RUN_REPORT.md`.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwDR`
  (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/deploy_env_cfg.py`; ADR in `mdp/adr.py`;
  official-curve actuator in `xterra_loco/mjlab/assets/dhav1w/xt_curve_actuator.py`)
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels.
- **Algorithm:** `rsl_rl` PPO with symmetry augmentation (`Dhav1wSymmetryRunner`).
  - Actor and critic MLP `[512, 256, 128]`, ELU: the stock architecture, unchanged.
  - Plus a KL-to-reference anchor in the PPO loss (`xterra_loco/mjlab/rl/anchored_ppo.py`, β 0.1). It is a training loss only; the exported actor is the stock MLP.
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity targets.

## Interfaces

Unchanged from the starter contract:
- actor observation 360 dims (6-frame history, term-major, oldest first);
- action 16 dims (FL, FR, RL, RR; hip, thigh, calf, wheel);
- privileged critic for training only.

`deploy.yaml` is the machine-readable contract. Its actuator block lists the DC-motor parameters (joint-side
saturation 40 / 80 / 14 N·m, no-load speeds 19.03 / 9.52 / 45 rad/s) the training plant is built from.
The motoring side of the leg joints follows the official curve:
- τ(ω) = min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²) N·m at the motor, 0 ≤ ω ≤ 24.3 rad/s;
- the knee has a 2:1 ratio;
- braking keeps the DC law.

`final.pt` is TorchScript: the raw actor (deterministic mean) behind one stateless wrapper.
- **Command clamp:** vx [−1.5, 5.5] m/s, vy [−1, 1] m/s, wz [−1.5, 1.5] rad/s, |wz| ≤ 2.943 / |vx|. It is applied to all 6 command frames. 5.5 m/s is the trained cap.
- **No slow-down governor.** The submitted `final.pt` carries no IMU governor and keeps no state between calls. Its actor weights are bit-identical to `final_weights.pt` (`actor_state_dict`, `s2_v1` iteration 700).

`final_weights.pt` is the raw checkpoint.

**Governor note.** Development used an optional IMU slow-down governor wrapper: if |roll rate| or |pitch rate| > 1.5 rad/s, cap vx at 3.0 m/s for 0.6 s, then release at 1.5 m/s². This submission does not include it. Unless a line below says "no governor", the numbers in the Evaluation section were measured with that governor in the loop. The governor is idle in calm driving. On the gamma-1 course, removing it caused no significant change: 1 / 48 falls, against 0 / 48 for the baseline (`evaluation/payload_and_robustness/sensitivity_sweep/REPORT.txt`, row `raw_nogov`).

## Training (curves and logs in `training_logs/`)

| stage | run | what changed | result |
|---|---|---|---|
| 1. fit the official leg curve | `s1_v5a`, iteration 700 | Plant switched to the official curve. Corner-payload lane: 30 % of payload draws are 8–12 kg at the ±7 cm corner. KL anchor to the previous policy (β 0.1). Warm start from run B 500. | falls 11 vs 16 / 288 (−30 %); obstacle speed +11 % |
| 2. domain randomisation | `s2_v1`, **iteration 700 = this model** | Automatic domain randomisation (Akkaya et al. 2019) over kp, kd, effort, motor noise, link mass, joint damping, wheel friction, observation noise. Terrain-invariant scoring with 10 % nominal reference robots. Anchor to Stage 1. | falls 5 vs 11 / 288; standstill yaw error −60 % |

- Both stages: 4096 envs, 24 steps per env, ~2.1 s per iteration.
- PPO: LR 1e-3 adaptive-KL, 5 epochs, 8 minibatches, γ 0.99, λ 0.95, entropy 0.01, clip 0.2.
- Selection: 96-seed Terrain.py run-off of checkpoints (`training_logs/gates/`).
- Later stages were tried and rejected, so they are not in this model; the report gives the evidence for each:
  - forces anywhere (regressed turns and obstacle speed);
  - speed (faster, but lost smoothness and self-clearance checks);
  - actuator latency (no improvement yet).
- Stack: mjlab 1.5.3, MuJoCo 3.10.1, MuJoCo-Warp 3.10.0.3, rsl-rl-lib 5.4.0, PyTorch 2.13.0, Python 3.12.

## Evaluation (details and raw files in `evaluation/`, summary in `evaluation/EVALUATION.md`)

- **Starter eval** (`scripts/eval_hs_dhav1w.sh`, flat, 31 commands):
  - 31 / 31 runs without a fall;
  - vx error RMS 0.079 m/s, yaw error RMS 0.066, `track_lin_exp` 0.90;
  - mean CoT 1.26.
- **Speed and cost of transport** (flat, official curve, mean speed / CoT = P / (m g v)):

  | command | 0 kg | 10 kg corner payload |
  |---|---|---|
  | 4.0 m/s | 3.93 m/s / 0.47 | 3.97 m/s / 0.37 |
  | 5.0 m/s | 4.89 m/s / 0.48 | 4.90 m/s / 0.38 |
  | 5.5 m/s (full throttle) | 5.34 m/s / 0.51 | 5.23 m/s / 0.41 |

- **Push recovery** (deploy audit, 250 N lateral push while driving):
  - recovered at 1 / 3 / 5 m/s in 0.02 / 0.22 / 0.32 s, no fall.
  - Force sweep with the 10 kg corner payload (wheel kicks, off-centre yaw pushes, corner-down pushes, leg kicks): no falls at 2× the base forces (200 N wheel kicks, 500 N yaw push); falls from 3×.
- **Payload and obstacles** (Terrain.py gamma 1: 10 kg corner payload, ~10 cm obstacles, 250 N shoves, per-wheel friction changes; official curve; cruise 5.5 / steer 4 / stop-go):
  - 3 / 288 falls on fresh seeds 300–395, 4 / 288 on fresh seeds 400–495;
  - pooled 7 / 576 (1.2 %);
  - obstacle cruise 3.7 m/s, steer 3.8 m/s, stop-go 2.4–2.5 m/s.
- **Robustness sweep** (48 runs per condition): no significant change for:
  - encoder bias up to ±0.05 rad;
  - sensor noise up to 2.5×;
  - IMU low-pass up to 100 ms;
  - effort down to 0.70×;
  - PD gains 0.75–1.25×;
  - contact stiffness changes.

  Loop latency is the only sensitive axis: 60 ms.
- **Actuator latency** (Terrain.py, 144 runs per cell):

  | delay | 0 ms | 20 ms | 40 ms | 60 ms |
  |---|---|---|---|---|
  | falls | 2.1 % | 2.8 % | 15.3 % | 85 % |

- **Deployability audit:** 283 / 307 checks pass.

## Known limitations

- **Top speed 5.3 m/s.** Above the 3.44 m/s wheel limit the legs supply the extra speed. The rear knees run near the official curve's zero-torque speed, which caps this gait. The clamp is 5.5 m/s; at a 6.0 m/s command with 10 kg the policy slows down, so the clamp is kept at 5.5.
- **Actuator latency ≥ 40 ms** raises falls on the gamma-1 course (15 % at 40 ms, 85 % at 60 ms).
- **Organiser-relevant audit items** still failing: turn-while-moving yaw error 0.243 rad/s at 3 m/s; nosedive at a 2 m/s step command 0.113 rad.
- **Obstacles about as tall as the wheel radius (8.6 cm)** are absorbed only after contact (blind, proprioceptive policy).
- **Not hardware-validated.** Simulation only.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript: command clamp + actor (no governor, stateless) | `d0ad5c570f9bbd9c8228e9e8954e5530d3d9192dc4f5b2c2a36001517432799d` |
| `final_weights.pt` | raw checkpoint, `s2_v1` iteration 700 | `f1e8c118dc3981c775ae4ac049232bf925f603fe397d814babbc3babb6bfb357` |
| `deploy.yaml` | action / observation / gain contract | `1f3c33aa78015394eec14672065ed79240d42d191c3c26f8255be9df02ed09cf` |
| `agent.yaml` | runner config | `3c87188f21f94016994baa30c9b5791e2439470abdd2ab9c4c1f50364462d811` |

## Reproducing

```bash
python scripts/export_final.py --check submission/final.pt
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/deploy_audit.py --policy submission/final.pt --actuator-model xterra2026
python scripts/export_deploy.py <s2_v1 run>/model_700.pt --out <dir> --vx-max 5.5 --lat-acc 2.943   # rebuilds this final.pt and deploy.yaml exactly
```

## Provenance

Config and code: this repository. Robot description (MJCF / STL / URDF) and leg-actuator curve: xTerra Robotics.
