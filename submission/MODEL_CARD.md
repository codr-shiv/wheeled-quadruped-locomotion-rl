# Model card: final.pt (team 8914)

- **Policy:** step 19 **C75**, `model_1000.pt` of run `logs/convergence/C75/runs/2026-12-06_13-17-41_C75`
  = `logs/convergence/C75/selected/model_1000.pt` = `submission/final_weights.pt`.
- **Lineage:** S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (model_3000) -> S5A -> S5P -> S6 (model_200) -> S7 -> S8 ->
  SX (model_399) -> SW1 (model_300) -> SW2 (model_300) -> S70 (model_299) -> S75 (model_300) -> FT1 (model_300) ->
  C75 (model_1000). One command from iteration 0: `python train/run_all.py` (stage names and log locations:
  `logs/README.md`).
- **FT1 (robustness fine-tune, `docs/finetune/FT1.md`):** warm start + KL anchor beta 0.15 (every command) = S75_300;
  task E2E-PBT = S75's environment (`configs/branches/FT1.yaml`: SW2.yaml + wheel bias 2.0) with reward group G1
  (attitude / CG terms) x1.4 and force ranges frozen at S4V's; cap 7.0 m/s; 33-35 rad/s wheels weighted toward 35;
  501 iterations, seed 3001, 4096 robots (`train/branches/launch_finetune.sh`).
- **C75 (action-std convergence, method A, `docs/convergence/C75.md`):** FT1's own environment; warm start and KL
  anchor (beta 3.0, scaled by the current std, every command) = FT1_300; every std entry geometric 1.82 -> 0.25 over
  1000 iterations, held to 1200, not learned; the removed policy noise added to the environment's actions; entropy 0;
  seed 42, 4096 robots (`train/branches/launch_convergence.sh`). model_1000 = end of the anneal.
- **Mean action std** of the checkpoint: **0.25** on every action dimension (organiser guideline < 0.3; FT1: 1.82).
  `final.pt` runs the deterministic mean action.
- **Architecture:** MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; input 6 x 60 history
  (term-major, oldest first, `deploy.yaml`); output 12 leg position targets + 4 wheel velocity targets. Training-only
  critic: 418-d (+4 payload inputs); the deployed actor uses joint states and IMU only.
- **final.pt** (TorchScript) = zero-command wheel lock (cmd_eps 0.05, wheel speed < 8 rad/s, brake 0) ->
  heading hold (gain 2.0, wz limit 1.5; yaw integrated from the gyro, only while moving with a zero yaw command) ->
  command clamp vx -1.5..7.0 m/s (FT1's and C75's trained range), vy +-1.0 m/s, wz +-1.5 rad/s + lateral-acceleration envelope
  |wz| <= 2.943 / |vx| -> actor. Exported by `train/run_all.py --export` (`scripts/export_deploy.py`).
  - `final.pt` == `submission/final.pt`, sha256 `4b486e3a29e7a701d7b5120aeec33ccc4a95a1861cf35ce3aa92359af8eae0b9`
    (saved without TorchScript debug info, which held the exporting machine's source paths; same outputs)
  - `submission/final_weights.pt` sha256 `09c14ae46d69df689589f2f1cf6d23f6447c89120d8707807df43ffb006b2c8d`
  - `deploy.yaml` == `submission/deploy.yaml`, sha256 `e9b17b8d5e825aa227a7c0d3a9e903ceb24f8739e92d3c990c60fcfd9567f52c`
- **Actuators** (`dhav1w_constants.py`, `dhav1w.xml`, `deploy.yaml`): legs = the official XTerra curve (hip / thigh
  38.71 N.m, 24.3 rad/s; calf 77.42 N.m, 12.15 rad/s; braking flipped). Wheels: DC law, 14 N.m stall, 38.85 rad/s
  no-load, friction loss 0.2, damping 0.0339 -> 35 rad/s actual top speed (3.01 m/s rolling limit); wheel action clip
  +-45 rad/s (the policy interface).

## Evaluation (simulation; `logs/eval/EVALUATION.md`, files in `logs/convergence/C75/eval/`)

Battery `train/branches/eval_ft.py` on C75 model_1000 and on its start FT1_300, same seeds and export flags.

| measure | final.pt (C75 m1000) | FT1 m300 |
|---|---|---|
| mean action std | 0.25 | 1.82 |
| Terrain.py broad screen, 10 kg at a corner, random per-wheel friction (288 + 288 fresh runs) | 17 + 15 falls | 18 + 18 falls |
| the same screen, every sensor reading 20 ms late (288 runs) | 107 falls | 110 falls |
| deploy audit | 275 / 307 checks | 275 / 307 checks |
| slope battery 15 / 20 / 25 deg | 0 / 72 falls | 0 / 72 falls |
| worst 5 s thigh RMS torque | 27.9 N.m | 27.9 N.m |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 0 kg | 6.02 / 6.41 / 6.66 m/s | |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 10 kg | 5.69 / 5.91 / 5.67 m/s | |

**Known limits:** falls concentrate on a 10 kg front corner (front-left 18, front-right 12 of 32 over 576 runs); with
every sensor reading 20 ms late about 37 % of the screen runs fall (FT1: 38 %); 10 kg top speed levels off at about
5.7 m/s.
