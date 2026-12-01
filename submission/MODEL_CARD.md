# Model card

- Policy: stage S4V (model_3000) of the end-to-end pipeline (`train/run_pipeline.py`, `configs/pipeline.yaml`),
  trained from iteration 0, seed 42: S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V.
  `final_weights.pt` = `logs/pipeline/S4V/selected/model_3000.pt`.
- Forward command clamp: 6.5 m/s (the stage's trained cap). Shipped immediately at the team's request (2026-12-01):
  the fresh-seed clamp comparison (5.5 / 6.0 / 6.5 vs best_s2, `train/run_pipeline.py final`) was stopped before it
  finished, so the clamp is not chosen by that rule yet.
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, term-major,
  oldest first.
- `final.pt`: TorchScript = command clamp to the trained range + lateral-acceleration envelope (2.943 m/s^2) +
  zero-command wheel lock (newest command |vx|, |vy|, |wz| < 0.05 and every wheel slower than 8 rad/s -> wheel targets
  0; `deploy.yaml` `wheel_lock`) + actor. Stateless.
- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (`dhav1w_constants.py`).
- Measured in simulation (pipeline gates and selection; `logs/pipeline/S4V/`):
  - Terrain.py broad screen (10 kg on a random corner, random wheel friction), 288 runs: 7 falls (S4T 16, S4 9).
  - Slopes 15 / 20 / 25 deg, 0 / 10 kg: 0 falls, 0 self-contacts.
  - Flat speed at cmd 5.5 / 6.0: 5.31 / 4.93 m/s at 0 kg; 5.00 / 4.47 m/s at 10 kg.
  - Deployability audit (gate 3000): 276 / 307 checks, 0 falls, 0 self-contacts.
- Known limits:
  - Same-side front-rear wheel contacts at speed: 18 vs 7 for S4T in the clearance probe. The S4V acceptance rule
    failed on this; the stage was accepted by user override (`configs/pipeline.yaml`).
  - At zero command on a 15-25 deg slope it slides slowly downhill (0.1-0.5 m/s).
  - Turning while driving on steep slopes is weak (25 deg, across the slope: about 0 of the commanded yaw rate).
  - Audit smoothness checks fail in lateral moves and fast yaws.
  - Not hardware-validated (simulation only).
- Stages and every decision: `logs/pipeline/pipeline.log`; findings: `docs/handover/e2e_live/SLOPE_ROOT_CAUSE.md`.
