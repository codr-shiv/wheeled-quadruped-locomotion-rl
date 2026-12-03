# Model card

- Policy: wheel-limit adapted `m4_300` (`branch_speed6_wheel_m4`, `model_300.pt`, branch `speedmaxfinetune`): warm-started and KL-anchored (`beta = 0.2`, all commands) from `X2 model_399` (`c48ebb5:submission/final_weights.pt`, `sha256: 47f9ff6c...`) with config `configs/branches/speed6_wheel_m4.yaml` and `train/branches/launch_speedlane.sh` (`mode: mixed`, `40.0 -> [33.0, 35.0] rad/s` over `300` iterations, lockstep gate shift `3.44 -> 2.924 m/s`), seed 42.
- Forward command clamp: `-1.5 .. 7.0 m/s` (the trained cap); lateral-acceleration envelope `2.943 m/s^2`.
- Architecture: MLP `360 -> 512 -> 256 -> 128 -> 16` (ELU), `runners/policy.py`; `50 Hz`; `6 x 60` history, term-major, oldest first. The critic (training only) had 4 extra payload inputs (`418-d`); the deployed actor inputs and outputs are unchanged.
- `final.pt`: TorchScript, command clamp + lateral-acceleration envelope + actor + zero-command wheel lock (`cmd_eps = 0.05`, `w_eps = 8.0 rad/s`). Stateless, no governor.
  `sha256`: `4ce8d68b4a6795fe1e0fba49cc2de61ccf3495f753d5b01b9295ba094eb8bb28`.
- Leg motor model: official XTerra `o40` curve (`xterra2026`, braking flipped); wheels DC law (`dhav1w_constants.py`), policy adapted for `33-35 rad/s` (`W_max ~ 34.0 rad/s`) wheel limits.
- Evaluation (`34.0 rad/s` wheel physics, results in `logs/speed6/eval_wheel/wheel_m4_300/`):
  - `Terrain.py` broad, `288` runs (`seeds 200-295`, `10 kg` corner/friction DR): `8/288` falls (`3/96` `cruise55` at `2.39 m/s`, `0/96` `stopgo` at `1.94 m/s`, `5/96` `steer4` at `2.99 m/s`; `-x-y 0/72`, `-x+y 0/72`, `+x-y 3/72`, `+x+y 5/72`).
  - Flat `speed_probe` `0 / 10 kg` (`damping` `34 rad/s`): `5.50 / 5.29` at `5.5`, `5.83 / 5.28` at `6.0`, `5.77 / 4.63` at `6.5`, `5.33 / 4.23` at `7.0 m/s` (`vnl` mode matches within `0.02 m/s`); peak `wheel_rad_s_max <= 35.06` (`0 kg`) and `<= 35.62 rad/s` (`10 kg` up to `6.5`).
  - Deployability audit `278/307` checks pass (`0` falls, `0` self-contacts); `--slopes` (`15-33 deg`, `120` scenarios): `0/120` falls (`290/300` checks `<= 25 deg`, `0` knee touches `<= 25 deg`); worst `10 kg @ 6.5` thigh RMS torque `23.88 N.m` (`< 26.5 N.m`).
- Mean action `std` in `final_weights.pt` is `1.5799`: the `conv2` (`std < 0.3`) convergence step has not been run yet (`final.pt` exports the deterministic mean).
- Not hardware-validated (simulation only).
