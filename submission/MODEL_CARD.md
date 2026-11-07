# Model card: DHAV-Hy high-speed locomotion (rolling baseline)

A blind forward-rolling policy for DHAV-Hy, trained for maximum sustained speed under the problem statement's robustness conditions.

## Overview
- **Task:** `xTerra-Mjlab-Velocity-Dhav1w-B0-B1` (training code on branch `approach/baseline`)
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) and 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0); actor and critic MLP `[512, 256, 128]`, ELU (the stock architecture), adaptive-KL learning rate, left-right mirror loss
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0

## Interfaces
**Actor observation: 360 dims.** A 6-frame history, **term-major**: each term holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

**Action: 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each leg hip, thigh, calf, wheel. The first three are position targets, the fourth a wheel velocity target.

`deploy.yaml` declares `twist_command.lin_vel_x = [-0.5, 3.3]`.

## Training
- **Command:** `scripts/hpc/train_b0.sbatch` (task above), 4096 environments, 24 steps per environment per iteration, seed 1
- **Stages:** from scratch, then resumed twice; 2700 iterations in total
- **Curriculum:**
  - tracking-gated forward-speed ladder (0.5 → 3.5 m/s), with commands sampled near the current speed (ACS);
  - a performance-gated curriculum for the lateral force push and the COM offset;
  - terrain levels.
- **Randomisation:** payload, COM offset, push, friction, flat/rough/obstacle terrain, actuator delay, sensor noise, encoder bias
- **Terminations:** tilt, trunk contact, self-collision
- **Stack:** mjlab 1.5.3, rsl-rl-lib 5.4.0, Python 3.12

## Artifacts
- `final.pt`: TorchScript actor (deterministic mean); `scripts/export_final.py --check` passes
- `final_weights.pt`: the raw checkpoint (iteration 2700)
- `deploy.yaml`, `agent.yaml`: from the same run

## Evaluation
Simulation, with xTerra's evaluator (`scripts/eval_hs_dhav1w.sh`, plus our robustness tests built on it):

| Test | Result |
|---|---|
| Sustained top speed (flat) | **3.25 m/s**; 0 falls for commands up to 5 m/s |
| 100 m dash from standing | **31.3 s**, holds a straight line |
| 10 kg payload at all 8 COM corners (±7 cm, 0 / +14 cm) | 16/16 clean, 3.1–3.2 m/s |
| 250 N × 0.1 s lateral push with 10 kg (standing, 2 m/s, full speed) | all survived |
| Friction 0.2–1.0 | full speed |
| Uneven ground up to 10 cm | no falls |
| Swinging payload; 85% motor torque | no falls |
| Yaw at full speed (±0.5 rad/s command) | ~0.4 rad/s |
| Zero command, 10 s | 5 mm drift |

## Known limitations
- **250 N push while standing with no payload:** falls. With 10 kg it holds. Unloaded pushes while moving cause no fall but brief leg-on-leg contact.
- **Lateral commands are not tracked**, and yaw in place is not tracked (yaw at speed is).
- **Mid-speed commands overshoot** (e.g. 2.0 → 2.4 m/s).
- **Reverse beyond −1 m/s is not tracked.**
- **Body-pose commands are ignored.**
- **Not hardware-validated.** Simulation only.

## Reproducing
Branch `approach/baseline`, commit `73e88fe`.
1. `STAGE=B1 NUM_ENVS=4096 sbatch scripts/hpc/train_b0.sbatch 1`
2. `python scripts/export_final.py <run>/model_2700.pt --lin-vel-x-max 3.3`
3. `python scripts/export_final.py --check submission/final.pt`
4. `scripts/eval_hs_dhav1w.sh submission/final.pt`

## Provenance
Team 8914, checkpoint `model_2700.pt`, exported with `scripts/export_final.py`.
