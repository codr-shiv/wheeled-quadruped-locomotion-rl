# Model card

- Policy: speed-6 stage 4, `model_399` (branch `speed6_rebuild`, `docs/speed6/SPEED6_REBUILD.md`): S4V `model_3000` of the
  end-to-end pipeline -> A2 -> P -> stage1 (m200) -> stage2 (m399) -> stage4 (400 it), configs `configs/branches/speed6_*.yaml`,
  `train/branches/launch_speedlane.sh` (KL anchor 0.3 to S4V m3000, gated at commands <= 5.5), seed 42.
- Forward command clamp: -1.5 .. 7.0 m/s (the trained cap); lateral-acceleration envelope 2.943 m/s^2.
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, term-major, oldest first.
  The critic (training only) had 4 extra payload inputs; the deployed actor's inputs and outputs are unchanged.
- `final.pt`: TorchScript, command clamp + lateral-acceleration envelope + actor + zero-command wheel lock. Stateless, no governor.
  sha256 f2dc78a0bd154b63c273c489ea86fa3588932f4d0869401704f530545aa9c44c.
- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).
- Evaluation (`train/branches/eval_speed6.py` = the pipeline's S4V gate + 288 runs, results in `logs/speed6/eval/stage4_m399/`):
  - Terrain.py broad, 288 runs (seeds 200-295, 10 kg corner payload): 22 falls (cruise 14, steer 2, stop-go 6); S4V m3000: 7.
  - Flat speed 0 / 10 kg: 5.63 / 5.49 at 5.5, 6.01 / 5.75 at 6.0, 6.23 / 5.89 at 6.5, 6.48 / 5.79 at 7.0 m/s (S4V: 4.41 / 3.83 at 6.5).
  - Deployability audit 281/307, 0 self-contacts, 0 falls; slopes 0/72 falls; wheel-wheel contacts (ww probe) 11 (S4V 20).
- Mean action std about 1.7: the organisers' std < 0.3 convergence step has not been run yet.
- Not hardware-validated (simulation only).
