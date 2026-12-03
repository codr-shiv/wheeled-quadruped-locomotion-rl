# Model card

- Policy: wheel-limit speed polish `m5_300` (`branch_speed6_wheel_m5`, `model_300.pt`, branch `Lim_33-35`): warm-started and KL-anchored (`beta = 0.25`, all commands) from `m4_300` (`branch_speed6_wheel_m4/model_300.pt`) with config `configs/branches/speed6_wheel_m5.yaml` and `train/branches/launch_speedlane.sh` (`mode: mixed`, `[33.0, 35.0] rad/s` held from step 0 with `anneal_iters: 0`, `v0_end = 2.924`, `v_wheel_target_end = 2.20`, `thigh_drive 2.0`, `sustained_torque.frac 0.56`, `wide_x_kernel 5.0`), seed 42.
- Forward command clamp: `-1.5 .. 6.5 m/s` (the trained cap); lateral-acceleration envelope `2.943 m/s^2`.
- Architecture: MLP `360 -> 512 -> 256 -> 128 -> 16` (ELU), `runners/policy.py`; `50 Hz`; `6 x 60` history, term-major, oldest first. The critic (training only) had 4 extra payload inputs (`418-d`); the deployed actor inputs and outputs are unchanged.
- `final.pt`: TorchScript, command clamp (`[-1.5, 6.5]`) + lateral-acceleration envelope + actor + zero-command wheel lock (`cmd_eps = 0.05`, `w_eps = 8.0 rad/s`). Stateless, no governor.
  `sha256`: `a92b842d213d8bdc4f7ce29e859e1aa42e76fefc1f6a9da4567acc444bae20d1`.
- Leg motor model: official XTerra `o40` curve (`xterra2026`, braking flipped); wheels DC law (`dhav1w_constants.py`), policy adapted for `33-35 rad/s` (`W_max ~ 34.0 rad/s`) wheel limits.
- Evaluation (`34.0 rad/s` wheel physics, results in `logs/speed6/eval_wheel/wheel_m5_300/`):
  - `Terrain.py` broad, `72` runs (`seeds 200-223`, `10 kg` corner/friction DR): **`1/72` falls** (`0/24` `cruise55` at `2.35 m/s`, `0/24` `stopgo` at `1.86 m/s`, `1/24` `steer4` at `3.17 m/s`).
  - Flat `speed_probe` `0 / 10 kg` (`damping` `34 rad/s`): `5.55 / 5.36` at `5.5`, `5.90 / 5.49` at `6.0`, `6.13 / 5.46` at `6.5`, `6.13 / 5.45` at `7.0 m/s` (clamped at `6.5`); `vnl` mode matches (`5.55 / 5.35` at `5.5`, `5.91 / 5.48` at `6.0`, `6.13 / 5.43` at `6.5`); peak `wheel_rad_s_max <= 35.19` (`0 kg`) and `<= 35.50 rad/s` (`10 kg` damping; `<= 35.71` `vnl`).
  - Sustained `100 m` thigh RMS torque (`34 rad/s`): worst `10 kg @ 6.5` `23.54 N.m` full-run / `26.00 N.m` 5 s window (`<= 26.5 N.m` limit).
- Mean action `std` in `final_weights.pt` is `1.7601`: the `conv2` (`std < 0.3`) convergence step (and full `288`-run / `deploy_audit` / `--slopes` confirmation) has not been run yet (`final.pt` exports the deterministic mean).
- Not hardware-validated (simulation only).
