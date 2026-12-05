# GPU 3 robustness m1 / model_300

This folder is a standalone policy bundle for the GPU 3 `robustmaxnew7` run, round 1, member m1. The selected
checkpoint is `model_300.pt`; the selection record chose it over `model_500.pt`.

- `final.pt`: exported TorchScript deterministic actor (360 observations -> 16 actions). This is the actor export,
  without additional command-clamp or heading-hold wrappers.
- `final_weights.pt`: raw training checkpoint, byte-identical to the selected `model_300.pt`.
- `deploy.yaml`: required observation, joint, and actuator contract for simulation.
- `agent.yaml`: training configuration metadata.

- Checkpoint SHA-256: `c0d8c0eff1c52357c154ff27591ccc4df5769340633b5c02f219bfbb1e63ae25`
- TorchScript SHA-256: `c85290bb2a6a440ad741fe33594aa8e345b7a5100247107db3226be060c308cb`

The repository root's `final.pt` is unchanged. Use this folder's `final.pt` and `deploy.yaml` together when loading this
model. From the repository root, install the repository dependencies as described in the main README, then check the
policy interface:

```bash
python runners/policy.py submission/seedha_chalan_master/final.pt
```

To run a short, headless MuJoCo smoke test on the vendored Terrain.py environment (one 20-second `cruise55` episode):

```bash
OMP_NUM_THREADS=1 XT_EVAL_WHEEL_WMAX=34 XT_ACT_LAW=xterra2026 \
python train/eval/terrain_headless.py \
  --models submission/seedha_chalan_master/final.pt \
  --scen cruise55 --seeds 1 --seed0 200 --workers 1 --T 20 \
  --out /tmp/seedha_chalan_master_mujoco.json
```

This is a simulator smoke test, not a full robustness evaluation or hardware validation.
