# runners/

- `policy.py`: the deployed architecture, `DhavActor` (360 -> 512 -> 256 -> 128 -> 16, ELU), and `load_policy(path)`,
  which loads the root `final.pt` (TorchScript) or a raw checkpoint (`model_N.pt`, `actor_state_dict`) with no other
  repository code. `python runners/policy.py final.pt` checks it.
- `run_policy.py`: `PolicyRunner`, the 50 Hz loop.
  - Builds the 6-frame, term-major, oldest-first observation exactly as `deploy.yaml` describes it.
  - Runs the policy.
  - Returns the 16 joint targets: leg positions = default + scale x action; wheel velocities = scale x action,
    clipped to deploy.yaml's limits.

`final.pt` contains the IMU slow-down governor, which is stateful: `PolicyRunner.reset()` clears it
(`reset_state(1)`). `final_nogov.pt` is the stateless fallback without it. The command clamp inside both ignores commands outside the trained range, which
the organisers allow.
