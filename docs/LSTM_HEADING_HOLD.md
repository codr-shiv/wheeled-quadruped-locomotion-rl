# LSTM policy with in-policy heading hold (branch `lstm_exp`)

Experiment branch, separate from the live MLP run on `scratch_run`. It keeps the same seven-stage curriculum
(`configs/pipeline_lstm.yaml` = `configs/pipeline.yaml` + `policy.arch: lstm`). It changes only:
- the policy architecture (stateful LSTM);
- the heading handling;
- what that requires in training, export and evaluation.

## Why

The MLP sees 6 frames (120 ms). It can damp yaw rate but cannot correct heading error accumulated over seconds. An LSTM
whose memory persists for the whole run can integrate the gyro since the yaw command went to zero and steer back, which
is heading hold from proprioception only (allowed: "recurrent architectures ... if they run at 50 Hz on Raspberry
Pi-class compute"). The earlier LSTM (`window_rnn.py` on `main`) was stateless by design: it re-read 6 frames every
20 ms, so its memory was effectively wiped every step. This one carries its state.

## Main changes

| # | Change | Where |
|---|---|---|
| 1 | **Actor = LSTM** (rsl_rl `RNNModel`, 1 layer x 256) + MLP head 256-128. Critic stays an MLP on the privileged observation. | `config/dhav1w/rl_cfg.py` (`dhav1w_lstm_ppo_runner_cfg`) |
| 2 | **Actor input = 1 frame (60-d)**, not the 6-frame stack: the LSTM holds the history. | `e2e_env_cfg.py` (`arch == "lstm"`) |
| 3 | **Memory persists:** the hidden state is carried step to step through each episode. It is reset only for robots whose episode ended (`dones`); rsl_rl stores it per step and replays each trajectory from its stored start state (truncated BPTT over the 24-step rollout). | rsl_rl recurrent path (unchanged) |
| 4 | **Heading lane off.** The MLP config's 50 % "heading" robots get yaw commands computed outside the policy from the true yaw. Off for the LSTM, so the policy itself must hold heading. Forward-only (20 %) and standing (15 %) lanes give the yaw-zero periods. | `e2e_env_cfg.py` |
| 5 | **Heading-hold reward:** while the yaw command is zero, exp(-e^2/sigma^2) with e = yaw - yaw at the moment the command went to zero (wrapped). The true yaw is privileged and used ONLY in the reward; the policy never sees yaw. | `mdp/deploy_terms.py` (`heading_hold`), `configs/pipeline_lstm.yaml` (`reward.heading_hold`) |
| 6 | **Gyro bias DR:** a per-episode constant bias on the actor's angular-velocity input, so the integrated heading estimate must cope with real IMU drift. | `mdp/deploy_terms.py` (`gyro_bias_reset`, `gyro_biased`) |
| 7 | **Symmetry and KL anchor with "shadow states":** rsl_rl refuses symmetry augmentation for recurrent policies, and the anchor needs a stateless reference. The actor carries two extra LSTM states, one for the mirrored observations and one for the frozen reference. rsl_rl stores and replays them like its own, so mirrored and reference sequences start from their true memory. | `rl/shadow_lstm.py`, `rl/anchored_ppo.py` |
| 8 | **Stateful export:** `final.pt` keeps (h, c) as buffers, updated on every call; `reset_state(batch)` only at robot start. No silent reset on a batch-size change (it raises). `deploy.yaml`: `stateful: true`, `history_size: 1`. | `scripts/export_lstm.py` |
| 9 | **Runner and evaluation:** `runners/` and the gate tools load the policy once per episode, reset once, then step it in order. A test checks that memory survives across calls. | `runners/run_policy.py`, tests |

## Organiser contract

`final.pt` stays TorchScript (60-d obs -> 16-d action at 50 Hz), but stateful: call it once per 20 ms in order;
call `reset_state(1)` when the robot starts. Confirm with xTerra that the hidden evaluator accepts this.

## Status

See the end of this file; it is updated as items land.

### 2026-11-29: implemented on `lstm_exp` (uncommitted, worktree `/home/team8914/interiit/xterra_lstm_exp`)

- **All nine items are in.**
  - Code: `xterra_loco/mjlab/rl/shadow_lstm.py` (new), `anchored_ppo.py` (shadow symmetry surrogate + recurrent anchor), `rl_cfg.py` (`dhav1w_lstm_ppo_runner_cfg`, `Dhav1wLstmRunner`), `config/dhav1w/__init__.py` (E2E tasks switch on `policy.arch`), `e2e_env_cfg.py` (`_apply_arch`), `mdp/deploy_terms.py` (`heading_hold`, `heading_err_log`, `gyro_bias_reset`, `gyro_biased`), `scripts/export_lstm.py` (new), `runners/run_policy.py` (history from deploy.yaml, reset once), `train/run_pipeline.py` (LSTM export; repo first on PYTHONPATH), `configs/pipeline_lstm.yaml` (new).
- **Tests:** `tests/test_lstm.py` 8/8 pass; full suite 126 pass (`PYTHONPATH=$PWD python -m pytest -q tests/`).
- **GPU smoke** (64 envs, 10 iterations): S0, then S2 warm-started with the anchor. The recurrent PPO update, stored shadow states, anchor loss (0.034), mirrored symmetry surrogate, heading-hold reward and heading-error logger all ran.
- **Run it** (from THIS checkout, after the main MLP run frees the GPU):
  `XT_E2E_CONFIG=$PWD/configs/pipeline_lstm.yaml XT_PIPE_DIR=$PWD/logs/pipeline_lstm PY=<python> python train/run_pipeline.py run`.
  Use a separate systemd unit name (not `xt-e2e`). `run_pipeline.py` puts this checkout first on PYTHONPATH; without that, the pip-installed package would import the MAIN checkout's code.
- **Not yet measured:** iteration time at 4096 envs (the LSTM update is slower than the MLP's; expect ~1.3-2x). Re-time 30 iterations once the GPU is free and adjust the budget.
- **Ask xTerra** that the hidden evaluator accepts a stateful TorchScript (`reset_state(1)` at start, one call per 20 ms).
