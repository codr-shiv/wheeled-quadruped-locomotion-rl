# Model card: final.pt (team 8914)

- **Policy:** step 18 **C75**, `model_1000.pt` of run `logs/speed6/18_C75/runs/2026-12-05_14-01-26_C75` =
  `logs/speed6/18_C75/selected/model_1000.pt` = `submission/final_weights.pt`.
- **Lineage:** S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (model_3000) -> S5A -> S5P -> S6 (model_200) -> S7 -> S8 ->
  SX (model_399) -> SW1 (model_300) -> SW2 (model_300) -> S70 (model_299) -> S75 (model_300) -> C75 (model_1000).
  One command from iteration 0: `python train/run_all.py` (stage names: `logs/STAGE_NAMES.md`).
- **C75 (action-std convergence, method A):** AnchoredPPO on S75_300 in S75's environment
  (`configs/branches/SW2.yaml`, cap 7.5 m/s, 35 rad/s wheels sampled at 33-35 rad/s per robot); std 1.87 -> 0.25
  geometric over 1000 iterations (held to 1200); KL anchor beta 3.0 to S75_300, scaled by the current std; the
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
  - `final.pt` == `submission/final.pt`, sha256 `a997ee3525b70365dc45010524852db51685a1c673c1b307b08753189cf7f8b1`
  - `submission/final_weights.pt` sha256 `770a7757411f72bc127ccaa52390dac9327a4734b49a0323aa99608d8d8d30df`
  - `deploy.yaml` == `submission/deploy.yaml`, sha256 `5cdfce50c6555fe86a59890a47c604c8513867b95ba167e67580a29be443d37a`
- **Actuators** (`dhav1w_constants.py`, `dhav1w.xml`, `deploy.yaml`): legs = the official XTerra curve (hip / thigh
  38.71 N.m, 24.3 rad/s; calf 77.42 N.m, 12.15 rad/s; braking flipped). Wheels: DC law, 14 N.m stall, 38.85 rad/s
  no-load, friction loss 0.2, damping 0.0339 -> 35 rad/s actual top speed (3.01 m/s rolling limit); wheel action clip
  +-45 rad/s (the policy interface).

## Evaluation (simulation, 35 rad/s wheels; `logs/eval/EVALUATION.md`)

| measure | final.pt |
|---|---|
| flat speed, command 6.5 / 7.0 / 7.5 m/s, 0 kg | 6.54 / 6.72 / 6.85 m/s |
| flat speed, command 6.5 / 7.0 / 7.5 m/s, 10 kg | 5.94 / 5.85 / 4.79 m/s |
| organiser starter evaluator (step from standstill), 0 kg at 7.0 / 10 kg at 6.5 m/s | 6.72 / 5.80 m/s |
| mechanical CoT at 3 / 5 m/s | 0.324 / 0.386 |
| 250 N pushes / kicks, standing (10 kg) and moving at 1 / 3 / 5 m/s | no falls |
| lateral 1 m/s, yaw 1 rad/s (friction 0.4-1.6) | 0.81 m/s, 0.97-1.02 rad/s, no falls |
| Terrain.py broad screen, 10 kg at a corner, random per-wheel friction (288 + 288 runs) | 46 + 36 falls |
| slope battery 15 / 20 / 25 deg | 0 / 72 falls |
| deploy audit | 276 / 307 checks |
| worst 5 s thigh RMS torque | 28.3 N.m |

**Known limits:** most Terrain.py falls come with the 10 kg payload at a front corner (front-left 44 / 144, front-right
25 / 144, rear 13 / 288); 10 kg top speed drops at a 7.5 m/s command (4.79 m/s).
