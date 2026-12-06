# Model card: final.pt (team 8914)

> **final.pt = step 19 C75 model_1100** (chosen automatically, 2026-12-06 18:15): action-std convergence of FT1_300,
> method B (conv2, KL anchor beta 0.3 to FT1_300 scaled by the current std, std geometric 1.815 -> 0.25 over 1000
> iterations then held to 1199, removed policy noise put into the environment, entropy 0; FT1's environment, cap 7.0,
> seed 42; `docs/convergence/ACTION_STD_CONVERGENCE.md` section 9). **Mean action std 0.25** (every dimension).
> Checkpoint `logs/convergence/C75/selected/model_1100.pt` (sha256 4a175c2c...) = `submission/final_weights.pt`,
> exported with clamp vx -1.5..7.0, lateral envelope 2.943, heading hold 2.0, wheel lock. Chosen among model_1000 /
> 1100 / 1199 by the evaluation battery's vetoes against FT1_300 (`logs/convergence/C75/eval/selection.json`): the only
> candidate passing every veto and strictly better than FT1_300 (Terrain.py 30 vs 36 falls of 576, audit 277 vs 275);
> model_1000 and model_1199 fail the 10 kg step to 5 m/s (4.40 / 4.27 vs 4.56 m/s). Results: `logs/eval/EVALUATION.md`.
> The FT1 description below is the start model.

- **Policy:** step 18 **FT1**, `model_300.pt` of run `logs/finetune/FT1/runs/2026-12-05_20-26-42_FT1` (GPU3 run
  `rm7_r01_m1`) = `logs/finetune/FT1/selected/model_300.pt` = `submission/final_weights.pt`.
- **Lineage:** S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (model_3000) -> S5A -> S5P -> S6 (model_200) -> S7 -> S8 ->
  SX (model_399) -> SW1 (model_300) -> SW2 (model_300) -> S70 (model_299) -> S75 (model_300) -> FT1 (model_300). One
  command from iteration 0: `python train/run_all.py` (stage names and log locations: `logs/README.md`).
- **FT1 (robustness fine-tune, `docs/finetune/FT1.md`):** warm start + KL anchor beta 0.15 (every command) = S75_300;
  task E2E-PBT = S75's environment (`configs/branches/FT1.yaml`: SW2.yaml + wheel bias 2.0) with reward group G1
  (attitude / CG terms) x1.4 and force ranges frozen at S4V's; cap 7.0 m/s; 33-35 rad/s wheels weighted toward 35;
  501 iterations, seed 3001, 4096 robots (`train/branches/launch_finetune.sh`). model_300 chosen over model_500 by
  the search's Stage A (3 vs 23 falls on 144 Terrain.py runs).
- **Mean action std** of the checkpoint: **1.82**. No action-std convergence stage follows FT1 (organiser guideline
  < 0.3). `final.pt` runs the deterministic mean action.
- **Architecture:** MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; input 6 x 60 history
  (term-major, oldest first, `deploy.yaml`); output 12 leg position targets + 4 wheel velocity targets. Training-only
  critic: 418-d (+4 payload inputs); the deployed actor uses joint states and IMU only.
- **final.pt** (TorchScript) = zero-command wheel lock (cmd_eps 0.05, wheel speed < 8 rad/s, brake 0) ->
  heading hold (gain 2.0, wz limit 1.5; yaw integrated from the gyro, only while moving with a zero yaw command) ->
  command clamp vx -1.5..7.0 m/s (FT1's trained range), vy +-1.0 m/s, wz +-1.5 rad/s + lateral-acceleration envelope
  |wz| <= 2.943 / |vx| -> actor. Exported by `train/run_all.py --export` (`scripts/export_deploy.py`).
  - `final.pt` == `submission/final.pt`, sha256 `d8ca3ebeeb052ac4a583a47ba0bf487c38873369c10db7c11f8952d8ad4cbda8`
  - `submission/final_weights.pt` sha256 `c0d8c0eff1c52357c154ff27591ccc4df5769340633b5c02f219bfbb1e63ae25`
  - `deploy.yaml` == `submission/deploy.yaml`, sha256 `e9b17b8d5e825aa227a7c0d3a9e903ceb24f8739e92d3c990c60fcfd9567f52c`
- **Actuators** (`dhav1w_constants.py`, `dhav1w.xml`, `deploy.yaml`): legs = the official XTerra curve (hip / thigh
  38.71 N.m, 24.3 rad/s; calf 77.42 N.m, 12.15 rad/s; braking flipped). Wheels: DC law, 14 N.m stall, 38.85 rad/s
  no-load, friction loss 0.2, damping 0.0339 -> 35 rad/s actual top speed (3.01 m/s rolling limit); wheel action clip
  +-45 rad/s (the policy interface).

## Evaluation (simulation; GPU3's search evaluation of model_300, wheels capped at 34 rad/s)

Files: `logs/finetune/FT1/gpu3_r01_m1/` (`metrics.json`, `fresh.json`, `eval/`). The submission battery
(`logs/eval/EVALUATION.md`) is written by `python train/run_all.py --export`.

| measure | final.pt |
|---|---|
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 0 kg | 6.04 / 6.41 / 6.60 m/s |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 10 kg | 5.70 / 5.77 / 5.04 m/s |
| Terrain.py broad screen, 10 kg at a corner, random per-wheel friction (288 + 288 fresh runs) | 13 + 13 falls |
| slope battery 15 / 20 / 25 deg | 0 / 72 falls, 0 self-contacts |
| deploy audit | 276 / 307 checks, 0 falls, 0 self-contacts |
| worst sustained thigh torque at 7.0 m/s | 27.3 N.m |

**Known limits:** mean action std 1.82 (above the organisers' 0.3 guideline); fresh-seed falls concentrate on a 10 kg
front corner (front-left 4, front-right 7 of 13); 10 kg top speed drops at a 7.0 m/s command (5.04 m/s).
