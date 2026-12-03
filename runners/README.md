# runners/

- `policy.py`: the deployed architecture, `DhavActor` (360 -> 512 -> 256 -> 128 -> 16, ELU), and `load_policy(path)`,
  which loads the root `final.pt` (TorchScript) or a raw checkpoint (`model_N.pt`, `actor_state_dict`) with no other
  repository code. `python runners/policy.py final.pt` checks it.
- `run_policy.py`: `PolicyRunner`, the 50 Hz loop.
  - Builds the 6-frame, term-major, oldest-first observation exactly as `deploy.yaml` describes it.
  - Runs the policy.
  - Returns the 16 joint targets: leg positions = default + scale x action; wheel velocities = scale x action,
    clipped to deploy.yaml's limits.

`final.pt` = zero-command wheel lock + heading hold + command clamp (vx -1.5..7.0 m/s, vy ±1.0 m/s, wz ±1.5 rad/s, the
trained range; commands outside it are ignored, which the organisers allow) + lateral-acceleration envelope + actor.
The heading hold is the only state (estimated yaw, target heading, 6-frame wz ring; declared in deploy.yaml
`stateful_wrapper`). It resets on its own on an episode-start observation (all history frames equal, which
`PolicyRunner.reset()` + the first `step()` produce), so no extra call is needed.
