# Model card

- Policy: PBT fine-tune member r01/m2 (`fine_tune/`, branch `scratch_run`): 501 PPO iterations warm-started (curriculum carried) from S4V `model_3000` of the end-to-end pipeline (`train/run_pipeline.py`), reward group G2 (posture) x0.5, KL anchor beta 0.3 to S4V, seed 1002. Checkpoint sha256 c27d7327...8feb.
- Forward command clamp: 6.5 m/s (the trained cap).
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, term-major, oldest first.
- `final.pt`: TorchScript, command clamp to the trained range + lateral-acceleration envelope + actor + zero-command wheel lock (`export.wheel_lock`). Stateless, no governor.
- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).
- Evaluation (broad Terrain.py, seeds 500-547 x cruise55/stopgo/steer4 = 144 runs): 1/144 falls (S4V: 6/144); cruise 3.75 m/s (S4V 3.24); flat top speed 5.60 m/s at 0 kg, 5.29 m/s at 10 kg (S4V 5.31 / 5.00); 0 slope falls at 15/20/25 deg; deployability audit 275/307 (lost "hips near 0", accepted by the team).
- Not hardware-validated (simulation only).
