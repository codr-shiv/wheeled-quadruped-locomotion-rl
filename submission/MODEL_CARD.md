# Model card

- Policy: stage S4V of the end-to-end pipeline (`train/run_pipeline.py`, `configs/pipeline.yaml`), trained from iteration 0, seed 42.
- Forward command clamp: 5.5 m/s, picked on fresh Terrain.py seeds: the fastest clamp whose fall rate is no worse than best_s2 raw (meets the bar; `logs/pipeline/final/decision.json`).
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, term-major, oldest first.
- `final.pt`: TorchScript, command clamp to the trained range + lateral-acceleration envelope + actor + zero-command wheel lock (newest command all < cmd_eps and every wheel slower than w_eps -> wheel targets 0; `export.wheel_lock`, user decision 2026-12-01). Stateless, no governor.
- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).
- Stages and every per-stage decision: `logs/pipeline/pipeline.log`; evaluation: `logs/eval/EVALUATION.md`.
- Deployability audit: 277/307 checks (training law), 278/307 (DC default).
- Not hardware-validated (simulation only).
