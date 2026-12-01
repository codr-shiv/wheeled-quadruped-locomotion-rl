# runners/

- `policy.py`: the deployed architecture, `DhavActor` (60 -> 512 -> 256 -> 128 -> 16, ELU; no-history ablation), and `load_policy(path)`,
  which loads the root `final.pt` (TorchScript) or a raw checkpoint (`model_N.pt`, `actor_state_dict`) with no other
  repository code. `python runners/policy.py final.pt` checks it.
- `run_policy.py`: `PolicyRunner`, the 50 Hz loop.
  - Builds the 1-frame (60-d, nohist ablation; or `history_size` from `deploy.yaml`) observation exactly as `deploy.yaml` describes it.
  - Runs the policy.
  - Returns the 16 joint targets: leg positions = default + scale x action; wheel velocities = scale x action,
    clipped to deploy.yaml's limits.

`final.pt` is stateless (no governor). The command clamp inside it ignores commands outside the trained range, which
the organisers allow.
