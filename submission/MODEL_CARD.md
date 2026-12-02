# Model card

- Policy: speed-6 X2, `model_399` (branch `speed6_rebuild`, run `branch_speed6_x2_anchor399`, `docs/speed6/SPEED6_REBUILD.md`
  section 11): S4V `model_3000` of the end-to-end pipeline -> A2 -> P -> stage1 (m200) -> stage2 (m399) -> stage4 (m399) ->
  X2 = 400 iterations of the stage-5 config (`configs/branches/speed6_stage5.yaml`: tall boxes 7-12 cm on all box columns,
  75 % of box-column resets on rows 7-9, stage-4 speed recipe unchanged), warm-started from stage4 `model_399`, KL anchor
  beta 0.3 to stage4 `model_399` at every command, cap 7.0, 4096 envs, seed 42 (`train/branches/launch_speedlane.sh`).
- Forward command clamp: -1.5 .. 7.0 m/s (the trained cap); lateral-acceleration envelope 2.943 m/s^2.
- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, term-major, oldest first.
  The critic (training only) had 4 extra payload inputs; the deployed actor's inputs and outputs are unchanged.
- `final.pt`: TorchScript, command clamp + lateral-acceleration envelope + actor + zero-command wheel lock. Stateless, no governor.
  sha256 a66c80d5d95ad631efb698fccc270f1a4ec9b86d40552c1d4081f8b8aef2474c.
- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).
- Evaluation (`train/branches/eval_speed6_lite.py` = the pipeline's S4V gate + 288 runs, `logs/speed6/eval/x2_m399/`):
  - Terrain.py broad, 288 runs (seeds 200-295, 10 kg corner payload): 5 falls (cruise 3, steer 2, stop-go 0); previous
    submission (stage4 m399) 22, S4V m3000 7. Gate 144 runs: 4 falls.
  - Flat speed 0 / 10 kg: 5.69 / 5.54 at 5.5, 6.11 / 5.79 at 6.0, 6.42 / 5.82 at 6.5, 6.66 / 5.34 at 7.0 m/s.
  - Deployability audit 276/307, 0 self-contacts, 0 falls; slopes 0/72 falls, 0 self-contacts.
  - Not yet run on this checkpoint: fresh seeds, the 702-run o40 evaluation, wheel-wheel and torque probes.
- Mean action std about 1.7: the organisers' std < 0.3 convergence step has not been run yet.
- Not hardware-validated (simulation only).
