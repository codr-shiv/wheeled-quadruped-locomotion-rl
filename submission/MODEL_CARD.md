# Model card

- Policy: stage S5 of the end-to-end pipeline (`train/run_pipeline.py`, `configs/pipeline.yaml`), trained from iteration 0, seed 42.
- Forward command clamp: 4.19 m/s, the fastest clamp whose fresh-seed Terrain.py fall rate is no worse than best_s2 raw (`logs/pipeline/final/decision.json`).
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, term-major, oldest first.
- `final.pt`: TorchScript, command clamp to the trained range + lateral-acceleration envelope + actor. Stateless, no governor.
- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).
- Stages and every per-stage decision: `logs/pipeline/pipeline.log`; evaluation: `logs/eval/EVALUATION.md`.
- Deployability audit: 281/307 checks (training law), 281/307 (DC default).
- Not hardware-validated (simulation only).
