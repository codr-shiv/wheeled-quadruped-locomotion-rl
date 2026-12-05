# Model card

> **Note (2026-12-05):** this card describes the file still at the root, the r01/m1 export of the robustness fine-tune, which is now OFF the path (discarded; copy in `discarded/finetune_after_hi75_20261205/submission_r01m1_hi7_finetune/`). The curriculum continues S75 -> E75 -> C75 (`logs/STAGE_NAMES.md`); this card is replaced when C75 is exported.

- Policy: **r01/m1 model_300** of the robustness fine-tune (step 17 of `train/run_all.py`):
  `logs/speed6/17_finetune/selected/model_300.pt` (sha256 `1fe648ff677c…`). S70_299 (step 16) trained 300 more PPO
  iterations with the attitude / centre-of-gravity reward group G1 x1.4 (`fine_tune/robustmaxnew.yaml`, seed 1001,
  KL anchor 0.15 to S70 at every command, cap 7.0, wheels U(33, 35) rad/s weighted toward 35, mixed damping / no-load
  plant, force ranges frozen). Lineage: `fine_tune/lineage_hi7.json`; chosen by the user on 2026-12-04 after the
  search stopped itself in round 2 (no member met every bound, e.g. the 5/288 fall cap); r01/m1 was the search's own
  round-1 parent choice. Reports: `logs/robustmaxnew/hub/reports/round_01.md`, `round_02.md`.
- Reproduce: `python train/run_all.py --ship 17_finetune` (S0 -> S70 -> step 17 -> evaluation -> export; resumes,
  `--from-zero` replays the recorded lineage on a re-trained S70; GPU training is not bit-identical).
- Mean training action std (`distribution.std_param` of the checkpoint): **1.852** (min 0.946, max 4.002).
  **The action-std reduction (step 19, std -> 0.25) has NOT been applied**: the organisers asked (Discord, 2026-11-30)
  for a training std below 0.3. `final.pt` exports the deterministic mean action.
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history (term-major,
  oldest first). Training-only critic: 418-d (+4 payload inputs); the deployed actor's inputs / outputs are unchanged.
- `final.pt` == `submission/final.pt` (TorchScript): zero-command wheel lock (cmd_eps 0.05, w_eps 8 rad/s, brake 0)
  -> heading hold (gain 2.0, wz limit 1.5; yaw integrated from the gyro, only while moving with zero yaw command)
  -> command clamp vx -1.5..7.0 m/s, vy +-1.0 m/s, wz +-1.5 rad/s + lateral-acceleration envelope |wz| <= 2.943/|vx|
  -> actor.
  - `final.pt` / `submission/final.pt` sha256: `145137e03ebc74ca545bc89f81ee9f3c7846c373278a6f434c8e0a368b3fa053`
  - `submission/final_weights.pt` sha256: `1fe648ff677c427977c84824de47e92f9bdfea1a901572f279dcb045083e5956`
  - `deploy.yaml` / `submission/deploy.yaml` sha256 (byte-identical): `e9b17b8d5e825aa227a7c0d3a9e903ceb24f8739e92d3c990c60fcfd9567f52c`
- Actuators (`dhav1w_constants.py`, `dhav1w.xml`, `deploy.yaml`): legs = official XTerra o40 curve (hip / thigh
  38.71 N.m, 24.3 rad/s; calf 77.42 N.m, 12.15 rad/s; braking flipped). Wheels: DC law, 14 N.m stall, 38.85 rad/s
  no-load, friction loss 0.2, damping 0.0339 -> 35 rad/s actual top speed (3.01 m/s rolling limit); wheel action clip
  +-45 rad/s (unchanged policy interface).

## Evaluation (simulation; wheels 34 rad/s unless stated; `logs/eval/EVALUATION.md`, files in `logs/speed6/17_finetune/eval/`)

| measure | r01/m1 (this policy) | S70 (step 16, start of the fine-tune) |
|---|---|---|
| Terrain.py broad screen, 288 runs (seeds 200-295; 10 kg at the four corners, random friction) | **10/288** falls (cruise55 6, steer4 3, stopgo 1) | 19/288 |
| Terrain.py fresh seeds, 288 runs (seeds 800-895) | **12/288** | 12/288 |
| Deploy audit (307 checks, official leg curve) | **270/307**, 0 falls, 0 self-contacts, min self-clearance 26.5 mm | 267/307, 1.8 mm |
| 250 N pushes (standing 10 kg corner, moving 1 / 3 / 5 m/s) | all recovered: 0.18 / 0.28 / 0.02 / 0.34 s | all recovered |
| Slopes 15-33 deg, 72 runs | 0 falls, 0 self-contacts | 0 / 0 |
| Worst sustained (5 s) thigh torque RMS | **25.94 N.m** (7 m/s, 0 kg; limit 26.5) | 25.93 |
| Self-contacts, GPU probe (1024 robots x 20 s, training conditions) | 92 robots (13 fell within 1 s) | 117 (18) |
| Flat speed 0 kg, cmd 6.0 / 6.5 / 7.0 m/s | **5.99 / 6.30 / 6.57** | 5.92 / 6.14 / 6.36 |
| Flat speed 10 kg, cmd 6.0 / 6.5 / 7.0 m/s | **5.66 / 5.73 / 5.33** | 5.56 / 5.43 / 4.46 |
| 10 kg at 33 / 35 rad/s, cmd 6.0 / 6.5 / 7.0 | 5.61 / 5.55 / 4.67 ; 5.69 / 5.81 / 5.72 | 5.47 / 5.02 / 4.13 ; 5.62 / 5.61 / 4.98 |
| Top-speed ramp to 8 m/s, peak (mean) | 0 kg **6.69 (6.52)**, 10 kg **6.17 (5.57)** m/s | 6.47 (6.33), 5.68 (4.93) |
| Mechanical CoT at 4 / 5 m/s | 0.353 / 0.390 | 0.328 / 0.375 |

The evaluation ran the checkpoint through the pipeline's export (clamp + wheel lock); the shipped `final.pt` also has
the heading hold (gain 2.0), which only acts at zero yaw command. Not hardware-validated (simulation only).
