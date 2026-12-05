# Model card: sub_metA (action-std reduction, method A)

- Policy: `b3_m1000` = `model_1000.pt` of run `2026-12-05_14-01-26_ar_b3_s75` (`discarded_logs/actionreduction_on_s75_20261205/runs/2026-12-05_14-01-26_ar_b3_s75/`), conv2 action-std reduction of **s75_300** (`logs/speed6/s75/selected/model_300.pt`, sha256 `02f40d16d3cc…`).
- Method A: AnchoredPPO, anchor to s75 with **beta 3.0** scaled by the current std, exploration noise moved into the env (k 1.0), entropy 0, std 1.874 -> 0.25 geometric over 1000 it, held to 1200; s75's env (`configs/branches/speed6_sw2.yaml`, E2E-S4V, cap 7.5, S4V carried ranges, 35 rad/s wheels, seed 42, 4096 envs). Launch: `bash train/branches/launch_actionreduction.sh b3`.
- Mean action std of `final_weights.pt` (`distribution.std_param`): **0.2500**.
- `final.pt`: TorchScript = command clamp vx -1.5..7.5 / vy ±1.0 / wz ±1.5, lateral-acceleration envelope 2.943, heading hold k 2.0, zero-command wheel lock (cmd_eps 0.05, w_eps 8.0 rad/s, brake_k 0) + actor (MLP 360-512-256-128-16, ELU, 50 Hz). `runners/policy.py` and `scripts/export_final.py --check` pass.
  - `final.pt` sha256 `4fe26bf1fd487fd511c7337af9b44e5cfc485bd788fbb13505b09ac673fc037b`
  - `final_weights.pt` sha256 `770a7757411f72bc127ccaa52390dac9327a4734b49a0323aa99608d8d8d30df`
  - `deploy.yaml` sha256 `5cdfce50c6555fe86a59890a47c604c8513867b95ba167e67580a29be443d37a`
- Plant: official XTerra leg curve (xterra2026); wheels DC law 14 N·m, 38.85 rad/s no-load, 35 rad/s actual (3.01 m/s).

## Evaluation vs s75_300 (same seeds; `discarded_logs/actionreduction_on_s75_20261205/eval/b3_m1000/`, `discarded_logs/hw_eval_20261205/b3_m1000/`)

| measure | sub_metA | s75_300 |
|---|---|---|
| mean action std (organisers < 0.3) | 0.250 | 1.874 |
| Terrain.py falls, screen + fresh (576 runs, 10 kg at a corner) | 46 + 36 = 82 | 36 + 40 = 76 |
| deploy audit | 276 / 307 | 275 / 307 |
| slope falls 15/20/25 deg | 0 / 72 | 0 / 72 |
| worst 5 s thigh RMS torque N*m | 28.32 | 28.38 |
| hw-readiness suite verdict | SAFETY_FAIL | SAFETY_FAIL |
| hw suite passed / warned / failed scenarios | 146 / 305 / 8 | 140 / 313 / 6 |
| hw suite self-collision episodes | 7 | 1 |
| hw suite falls (unrecoverable + confirmed) | 7 | 8 |
| hw suite gates failed | G_SELF_COLLISION, G_FALL_STABILITY, G_BRAKING, G4_Safety, G5_TrackingDiagnostic, G9_Robustness, G13_CombinedStressGauntlet | G_SELF_COLLISION, G_FALL_STABILITY, G_BRAKING, G4_Safety, G5_TrackingDiagnostic, G9_Robustness, G13_CombinedStressGauntlet |

| speed cell (m/s) | sub_metA | s75_300 |
|---|---|---|
| probe 0kg@5.5 | 5.93 | 5.92 |
| probe 0kg@6.0 | 6.27 | 6.29 |
| probe 0kg@6.5 | 6.54 | 6.54 |
| probe 0kg@7.0 | 6.72 | 6.73 |
| probe 0kg@7.5 | 6.85 | 6.85 |
| probe 10kg@5.5 | 5.68 | 5.68 |
| probe 10kg@6.0 | 5.81 | 5.83 |
| probe 10kg@6.5 | 5.94 | 5.94 |
| probe 10kg@7.0 | 5.85 | 5.91 |
| probe 10kg@7.5 | 4.79 | 4.82 |
| step command 0kg@3.0 | 3.25 | 3.26 |
| step command 0kg@4.0 | 4.65 | 4.67 |
| step command 0kg@5.0 | 5.58 | 5.57 |
| step command 0kg@5.5 | 5.94 | 5.93 |
| step command 0kg@6.0 | 6.30 | 6.29 |
| step command 0kg@6.5 | 6.55 | 6.53 |
| step command 0kg@7.0 | 6.72 | 6.71 |
| step command 0kg@7.5 | 6.80 | 6.80 |
| step command 10kg@3.0 | 3.11 | 3.12 |
| step command 10kg@4.0 | 4.52 | 4.54 |
| step command 10kg@5.0 | 5.41 | 5.42 |
| step command 10kg@5.5 | 5.62 | 5.62 |
| step command 10kg@6.0 | 5.76 | 5.76 |
| step command 10kg@6.5 | 5.80 | 5.81 |
| step command 10kg@7.0 | 5.65 | 5.68 |
| step command 10kg@7.5 | 4.62 | 4.69 |

Note: Closest to s75 in every test: same failures as s75 in the 462-scenario suite plus two low-force contacts; falls 82 vs 76 (+6, within the ~±11 run-to-run noise); speeds within 0.07 m/s. Rejected by the test's strict falls limit (start + 2).

Simulation only; not hardware-validated.
