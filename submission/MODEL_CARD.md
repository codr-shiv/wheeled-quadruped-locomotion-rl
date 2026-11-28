# Model card (interim, 2026-11-29)

Until `train/run_pipeline.py` finishes, `final.pt` (here and at the repository root) is the previous best policy,
`baselines/best_s2` (Stage 2, iteration 700; full card in `baselines/best_s2/MODEL_CARD.md`), exported as
**command clamp + actor only**: the IMU slow-down governor was removed (user decision 2026-11-29). It was trained on
the official leg curve with the DC law's braking limit; the new pipeline trains with the flipped-curve braking from
iteration 0 and replaces this file, the weights, `deploy.yaml`, `agent.yaml` and this card.

Contract: 360-d observation (6 x 60, term-major, oldest first) -> 16 joint targets at 50 Hz; `deploy.yaml`.
