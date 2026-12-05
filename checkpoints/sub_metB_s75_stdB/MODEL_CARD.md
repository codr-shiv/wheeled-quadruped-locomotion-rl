# Model card: sub_metB (action-std reduction, method B)

- Policy: `b03_m1199` = `model_1199.pt` of run `2026-12-05_14-01-27_ar_b03_s75` (`discarded_logs/actionreduction_on_s75_20261205/runs/2026-12-05_14-01-27_ar_b03_s75/`), conv2 action-std reduction of **s75_300** (`logs/speed6/s75/selected/model_300.pt`, sha256 `02f40d16d3cc…`).
- Method B: AnchoredPPO, anchor to s75 with **beta 0.3** scaled by the current std, exploration noise moved into the env (k 1.0), entropy 0, std 1.874 -> 0.25 geometric over 1000 it, held to 1200; s75's env (`configs/branches/speed6_sw2.yaml`, E2E-S4V, cap 7.5, S4V carried ranges, 35 rad/s wheels, seed 42, 4096 envs). Launch: `bash train/branches/launch_actionreduction.sh b03`.
- Mean action std of `final_weights.pt` (`distribution.std_param`): **0.2500**.
- `final.pt`: TorchScript = command clamp vx -1.5..7.5 / vy ±1.0 / wz ±1.5, lateral-acceleration envelope 2.943, heading hold k 2.0, zero-command wheel lock (cmd_eps 0.05, w_eps 8.0 rad/s, brake_k 0) + actor (MLP 360-512-256-128-16, ELU, 50 Hz). `runners/policy.py` and `scripts/export_final.py --check` pass.
  - `final.pt` sha256 `ee33f24d472baeb904aeca4b273292ef783f199d8291eafe253a40c93d687bc2`
  - `final_weights.pt` sha256 `da85bc3e04b19e7587de12ac6754256075fa7f319b76a68562351c49217f7ff9`
  - `deploy.yaml` sha256 `5cdfce50c6555fe86a59890a47c604c8513867b95ba167e67580a29be443d37a`
- Plant: official XTerra leg curve (xterra2026); wheels DC law 14 N·m, 38.85 rad/s no-load, 35 rad/s actual (3.01 m/s).

## Evaluation vs s75_300 (same seeds; `discarded_logs/actionreduction_on_s75_20261205/eval/b03_m1199/`, `discarded_logs/hw_eval_20261205/b03_m1199/`)

| measure | sub_metB | s75_300 |
|---|---|---|
| mean action std (organisers < 0.3) | 0.250 | 1.874 |
| Terrain.py falls, screen + fresh (576 runs, 10 kg at a corner) | 42 + 31 = 73 | 36 + 40 = 76 |
| deploy audit | 274 / 307 | 275 / 307 |
| slope falls 15/20/25 deg | 0 / 72 | 0 / 72 |
| worst 5 s thigh RMS torque N*m | 28.54 | 28.38 |
| hw-readiness suite verdict | SAFETY_FAIL | SAFETY_FAIL |
| hw suite passed / warned / failed scenarios | 145 / 301 / 13 | 140 / 313 / 6 |
| hw suite self-collision episodes | 19 | 1 |
| hw suite falls (unrecoverable + confirmed) | 12 | 8 |
| hw suite gates failed | G_SELF_COLLISION, G_FALL_STABILITY, G_BRAKING, G4_Safety, G6_Actuators_Sustained, G9_Robustness, G12_HardGauntlet_XTerra, G13_CombinedStressGauntlet | G_SELF_COLLISION, G_FALL_STABILITY, G_BRAKING, G4_Safety, G5_TrackingDiagnostic, G9_Robustness, G13_CombinedStressGauntlet |

| speed cell (m/s) | sub_metB | s75_300 |
|---|---|---|
| probe 0kg@5.5 | 5.89 | 5.92 |
| probe 0kg@6.0 | 6.25 | 6.29 |
| probe 0kg@6.5 | 6.52 | 6.54 |
| probe 0kg@7.0 | 6.71 | 6.73 |
| probe 0kg@7.5 | 6.82 | 6.85 |
| probe 10kg@5.5 | 5.66 | 5.68 |
| probe 10kg@6.0 | 5.81 | 5.83 |
| probe 10kg@6.5 | 5.92 | 5.94 |
| probe 10kg@7.0 | 5.86 | 5.91 |
| probe 10kg@7.5 | 4.94 | 4.82 |
| step command 0kg@3.0 | 3.24 | 3.26 |
| step command 0kg@4.0 | 4.64 | 4.67 |
| step command 0kg@5.0 | 5.57 | 5.57 |
| step command 0kg@5.5 | 5.89 | 5.93 |
| step command 0kg@6.0 | 6.27 | 6.29 |
| step command 0kg@6.5 | 6.52 | 6.53 |
| step command 0kg@7.0 | 6.69 | 6.71 |
| step command 0kg@7.5 | 6.74 | 6.80 |
| step command 10kg@3.0 | 3.11 | 3.12 |
| step command 10kg@4.0 | 4.55 | 4.54 |
| step command 10kg@5.0 | 5.42 | 5.42 |
| step command 10kg@5.5 | 5.61 | 5.62 |
| step command 10kg@6.0 | 5.75 | 5.76 |
| step command 10kg@6.5 | 5.83 | 5.81 |
| step command 10kg@7.0 | 5.69 | 5.68 |
| step command 10kg@7.5 | 4.79 | 4.69 |

Note: The only candidate that passed every limit of the std-test battery (falls 73 vs 76). The 462-scenario suite shows new failures in 25 deg downhill braking (falls with trunk-thigh impacts up to ~2.1 kN) and more self-collision episodes than s75.

Simulation only; not hardware-validated.
