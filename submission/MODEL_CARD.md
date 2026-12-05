# Model card: final.pt (team 8914)

- **Policy:** step 19 **C75**, `model_1000.pt` of run `logs/speed6/19_C75/runs/2026-12-05_23-06-25_C75` =
  `logs/speed6/19_C75/selected/model_1000.pt` = `submission/final_weights.pt`.
- **Lineage:** S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (model_3000) -> S5A -> S5P -> S6 (model_200) -> S7 -> S8 ->
  SX (model_399) -> SW1 (model_300) -> SW2 (model_300) -> S70 (model_299) -> S75 (model_300) -> E75 (model_399) ->
  C75 (model_1000). One command from iteration 0: `python train/run_all.py` (stage names: `logs/STAGE_NAMES.md`).
- **C75 (action-std convergence, method A):** AnchoredPPO on E75_399 in E75's environment
  (`configs/branches/E75.yaml`, cap 7.5 m/s, 35 rad/s wheels sampled at 33-35 rad/s per robot, exact +20 ms
  sensor delay on half the robots, 3D slopes <= 25 deg, extra self-clearance); std 1.864 -> 0.250
  geometric over 1000 iterations (held to 1200); KL anchor beta 3.0 to E75_399, scaled by the current std; the
  exploration noise taken from the policy is injected into the environment (`XT_ACT_PERTURB=1.0`); entropy 0; seed 42
  (`train/branches/launch_conv2.sh`). model_1000 = the end of the anneal.
- **Mean action std** of the checkpoint (`distribution.std_param`): **0.250** (every joint 0.25; organisers: < 0.3).
  `final.pt` runs the deterministic mean action.
- **Architecture:** MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; input 6 x 60 history
  (term-major, oldest first, `deploy.yaml`); output 12 leg position targets + 4 wheel velocity targets. Training-only
  critic: 418-d (+4 payload inputs); the deployed actor uses joint states and IMU only.
- **final.pt** (TorchScript, 1.4 MB) = zero-command wheel lock (cmd_eps 0.05, wheel speed < 8 rad/s, brake 0) ->
  heading hold (gain 2.0, wz limit 1.5; yaw integrated from the gyro, only while moving with a zero yaw command) ->
  command clamp vx -1.5..7.5 m/s, vy +-1.0 m/s, wz +-1.5 rad/s + lateral-acceleration envelope |wz| <= 2.943 / |vx| ->
  actor. Exported by `train/run_all.py --export` (`scripts/export_deploy.py`).
  - `final.pt` == `submission/final.pt`, sha256 `6be2a98cb75469e25464fb697641455b03b429e7288bb1f1f3815a2b91f1cf2a`
  - `submission/final_weights.pt` sha256 `2afa778e678ff632ed7a7ff02877beaa65c7c0f51f210611676bfeae9254fe07`
  - `deploy.yaml` == `submission/deploy.yaml`, sha256 `2d0e71dbf9627971cefd85e0f8a0b2a65e7f00eb536f87df0496a7841c8c6300`
- **Actuators** (`dhav1w_constants.py`, `dhav1w.xml`, `deploy.yaml`): legs = the official XTerra curve (hip / thigh
  38.71 N.m, 24.3 rad/s; calf 77.42 N.m, 12.15 rad/s; braking flipped). Wheels: DC law, 14 N.m stall, 38.85 rad/s
  no-load, friction loss 0.2, damping 0.0339 -> 35 rad/s actual top speed (3.01 m/s rolling limit); wheel action clip
  +-45 rad/s (the policy interface).

## Evaluation (simulation, 35 rad/s wheels; `logs/eval/EVALUATION.md`)

| measure | final.pt |
|---|---|
| flat speed, command 6.5 / 7.0 / 7.5 m/s, 0 kg | 6.80 / 6.94 / 7.03 m/s |
| flat speed, command 6.5 / 7.0 / 7.5 m/s, 10 kg | 6.10 / 5.98 / 5.04 m/s |
| organiser starter evaluator (step from standstill), 0 kg at 7.0 / 10 kg at 6.5 m/s | 6.94 / 5.52 m/s |
| mechanical CoT at 3 / 5 m/s | 0.319 / 0.390 |
| 250 N pushes / kicks, standing (10 kg) and moving at 1 / 3 / 5 m/s | no falls |
| lateral 1 m/s, yaw 1 rad/s (friction 0.4-1.6) | 0.77 m/s, 0.93-1.03 rad/s, no falls |
| Terrain.py broad screen, 10 kg at a corner, random per-wheel friction (288 + 288 runs) | 35 + 25 falls (123/288 with +20 ms delay) |
| slope battery 15 / 20 / 25 deg | 0 / 72 falls |
| deploy audit | 279 / 307 checks |
| worst 5 s thigh RMS torque | 29.04 N.m |

**Known limits:** most Terrain.py falls come with the 10 kg payload at a front corner (front-left 29 / 144, front-right
22 / 144, rear 9 / 288); organiser starter evaluator hesitates on 10 kg step at 5.0 m/s (3.35 m/s mean); 10 kg top speed drops at a 7.5 m/s command (5.04 m/s probe / 4.69 m/s organiser).
