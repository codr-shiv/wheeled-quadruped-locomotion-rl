# runners/

- `policy.py`: the deployed architecture, `StatefulLSTMPolicy`: one 60-d observation frame per step →
  LSTM (60 → 256, 1 layer) → MLP 256 → 512 → 256 → 128 → 16 (ELU), plus the command clamp to the trained range.
  `load_policy(path)` loads the root `final.pt` (TorchScript) or a raw training checkpoint (`model_N.pt`,
  `actor_state_dict` with `rnn.rnn.*` / `mlp.*` keys) with no other repository code.
  `python runners/policy.py final.pt` checks it (shape, state advance, `reset_state`, batch change).
- `run_policy.py`: `PolicyRunner`, the 50 Hz loop.
  - Builds the 60-d frame exactly as `deploy.yaml` describes it (`history_size: 1`).
  - Power-on: LSTM memory h = c = 0, then a 1 s stand-still command before the caller's command.
  - Returns the 16 joint targets: leg positions = default + scale × action; wheel velocities = scale × action,
    clipped to deploy.yaml's limits.

## Memory (stateful policy)

`final.pt` is **stateful**: it keeps the LSTM state (h, c: 1 × B × 256) inside the module.

- `policy(obs)`: (B, 60) → (B, 16). The state starts at zeros when the file is loaded and is carried across calls.
  It is **never reset during operation, not even between episodes**. Training was done that way: 93 % of resets keep
  the memory and 7 % start from zeros, so both a stale memory and the power-on state are in distribution.
- A call with a different batch size B re-creates the state as zeros for that B. An evaluator that treats `final.pt`
  as a stateless `obs → action` module (one loaded module reused across episodes, or batch > 1) therefore works and
  never raises.
- `policy.reset_state(B)`: zeros for B robots (power-on). Optional.
- `policy.step(obs, h, c) → (action, h, c)`: a pure call with an explicit state. `policy.get_state()` returns (h, c).

The command clamp inside the module ignores commands outside the trained range (vx −1.5 … 7.0, vy ±1, yaw ±1.5),
which the organisers allow. There is no governor.
