# CONTEXT: hand-over for a new assistant

Read this first. It carries what a previous assistant learned over runs 1–22 (6–11 November 2026), so you don't have to rediscover it. Then read, in order:
1. `README.md` (organisers' rules and submission contract).
2. `xTerra Robotics.pdf` (problem statement).
3. `RETRAINING_PLAYBOOK.md` (every lesson, as a checklist for training from scratch).
4. `ABLATION_REPORT.md` (which robustness changes cost speed).
5. `IMPLEMENTATION_GUIDE.md` (the full history; section 10 is the run-by-run story).

---

## 1. The project in one paragraph

Inter IIT Tech Meet 15.0, xTerra Robotics challenge. Train a **blind** RL policy for the **DHAV-Hy wheeled quadruped** (12 position-controlled leg joints, 4 velocity-controlled wheels, 22.9 kg) to run **as fast as possible** without falling while staying controllable.

| Part | Share | What it is |
|---|---|---|
| Real 100 m dash | 60 % | Football field, human radio driver, at least 10 kg payload, standing start, two attempts, a fall scores zero |
| Hidden simulation evaluation (leaderboard) | 25 % | Ranked only with no fall and no self-collision in any scenario, then by max forward speed |
| Report | 10 % | |
| Presentation | 5 % | |

The user's end goal is **speed**, with robustness that does not cost speed.

## 2. This branch

- **`test/2_fold/gait`**: the organisers' clean starter code (branch `test/clean`, their commit `0184237`, none of our training code), plus:
  - **Docs:** `CONTEXT.md` (this file), `RETRAINING_PLAYBOOK.md`, `ABLATION_REPORT.md`, `IMPLEMENTATION_GUIDE.md` / `.pdf`, `AGENTS.md`.
  - **Measurement tools** (all CPU, all import cleanly on this branch):
    - `scripts/speed_probe.py`: speed at 1–7 m/s commands, official evaluator.
    - `scripts/motor_probe.py`: motor speed and torque as % of limits at top speed.
    - `scripts/gait_probe.py`: cruise at 0 and 10 kg, landing position, stance per leg, torque limits.
    - `scripts/robust_suite.py` (with `scripts/dev/`, our simulator copy with payload COM shift and grass): drift, low-speed drift, stopping, launch, driver, standing pose, stick, grass, battery sag.
    - `scripts/robust_probe.py`: randomised worlds and 10 cm kerbs.
    - `scripts/eval_battery.py`: problem-statement battery at physics steps 0.0005 / 0.005 / 0.01 s, counting falls and self-collision.
    - `scripts/tb_dashboard.py`: TensorBoard Custom Scalars layout.
    - `scripts/build_guide_pdf.sh`: rebuilds the guide PDF.
  - **Not on this branch yet, bring over from `test/heading_hold`:**
    - `scripts/drift_check.py`: the drift check (playbook section 3.2). Straight runs of a `final.pt` at 2/4/7 m/s × 0 kg, 10 kg, 12 kg COM +14 cm, 10 kg COM ±7 cm sideways × time steps 0.0005 and 0.01 s; heading from the quaternion; pass at 5° and 5 m at 100 m.
    - `xterra_loco/mjlab/tasks/velocity/mdp/world_frame_rewards.py`, `WorldFrameCfg` and `tests/test_world_frame.py`: world-frame velocity tracking (section 6). They are written for the skate task, so adapt them as you port the two-fold code.
  - **Need adapting before use with a new task:** `scripts/overnight_check.py`, `overnight_watch.sh`, `health_check.py`, `run_ablations.sh`. They were written for the old skate task (curriculum tags, `XT_ABLATION`, run names).
  - **Network pieces:**
    - `xterra_loco/mjlab/rl/window_rnn.py`: the LSTM-over-6-frames actor we used. It is **not wired** into `rl_cfg.py` or `train_hs_dhav1w.sh` on this branch; see branch `test/sub1_robust` for how it was wired (`ACTOR_ARCH=lstm`).
    - `xterra_loco/mjlab/rl/heading_hold.py`: the deploy-time heading hold (section 6.2).
    - Tests: `tests/test_window_rnn.py`, `tests/test_heading_hold.py`.
- **`scripts/export_final.py` is the organisers' stock version:** it only knows an MLP actor. Branch `test/heading_hold` has the version that exports the LSTM actor and `--heading-hold`.

## 3. Hard rules (never break)

1. **Never change** the robot model (MJCF/URDF/meshes) or any physical value: masses, inertias, motor limits and torque curves, PD gains, action scales, joint limits, wheel limits.
2. **Actor is 360 in, 16 out, fixed order.**
   - Input: 6 frames × 60, term-major, oldest first: command 3, gyro 3 (scaled 0.25), gravity 3, joint position 16 (wheels zeroed), joint velocity 16 (scaled 0.05), last action 16, pose command 3.
   - Output: per leg FL, FR, RL, RR: hip, thigh, calf, wheel.
   - A wrong order raises no error; the policy just acts like noise.
3. **Submission** = `submission/final.pt` (TorchScript), `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`, all from one run. Commit architecture code in the same commit as its weights.
4. **Git** (see `AGENTS.md`):
   - Commit only when the user asks; they often say "commit as you go".
   - **Never push unless the user explicitly asks in that message.**
   - Identity `team-8914`, technical branch names only, repository private. No personal names anywhere.
   - End commit messages with the `Co-Authored-By` line the system gives you.
5. **The policy is blind:** the actor may see only what the real robot measures (joint encoders, IMU). Privileged information goes only to the critic.

## 4. How the user works (preferences)

- **Reports:**
  - Wants short status updates; for test sequences, 2–3 lines per finished test.
  - Every training report must **flag explicitly any dip** against the starting checkpoint, and say whether a restart is needed. Recommend a restart only if a dip holds over 2–3 reports.
- **Explanations:** asks for in-depth explanations when they ask "why".
- **Research:** use reliable sources (papers, articles), not guesses. Measure before tuning.
- **Robustness:**
  - Must be on **by default** in every training, and go **beyond** the problem statement through adjustable settings (e.g. 12 kg instead of 10, COM ±10 cm instead of ±7). Widen only once top speed is secure.
  - **No drift at low and high speed.** The robot should hold a line by itself, not the driver.
- **Speed:** asked for 10+ m/s. It does not fit these motors (section 5); give honest numbers.
- **Guide:** keep `IMPLEMENTATION_GUIDE.md` and its PDF updated with what was done and learned.
- **Branches:** work only on the branch named. Do not touch `main` unless asked.
- **Running jobs:** do not write extra code while a requested job is running, if the user says so. Do not leave stray watchers or jobs running.

## 5. Key facts already measured (do not re-derive)

- **Best policy so far:** run 14, iteration 10,100 (on `main`).
  - Speed: 5.78 m/s in the official evaluator. Cruise 5.92 m/s unloaded, 5.36 at 10 kg.
  - Checkpoint: `logs/him_rsl_rl/previous_runs/2026-11-08_22-49-12_skate_v14_contact/model_10100.pt`, also copied to `logs/him_rsl_rl/mjlab/overnight/highspeed/2026-11-09_start_from_10100/`.
- **Run 19 speed-only, iteration 10,400:** cruise 6.03 m/s unloaded, 5.61 at 10 kg; balanced gait, poor low-speed accuracy. `logs/him_rsl_rl/mjlab/overnight/highspeed/2026-11-09_20-04-42_skate_v19_speedonly/model_10400.pt`.
- **Physics:**
  - Wheel rolling ceiling 3.44 m/s.
  - Wheel targets sit on the ±45 rad/s cap 100 % of the time above 4 m/s.
  - Speed is about 3.3 m/s from rolling plus about 2.6 m/s of rearward leg sweep.
  - The knee runs at 104–108 % of its no-load speed.
  - Front thighs are torque-limited 72–74 % of stance.
  - Payload costs about 0.056 m/s per kg.
  - The trot gait tops out near 6.0 m/s. Realistic ceiling about 7.1–7.3 m/s unloaded; 10 m/s is not reachable with these motors.
- **Robustness one-change tests** (400 iterations each from 10,100): grass rolling drag costs about 0.26 m/s (the main cause of the speed loss in runs 20–22). Heading rewards cost about 0.1 m/s. Commands, stops, payload mix, noise and standing pose are free.
- **Drift:**
  - The policy cannot see its heading.
  - With 10 kg it turns about 2.5–3°/s at 7 m/s: 46–56° off course after 18 s; up to 150° with a side COM.
  - Measure heading from the base quaternion, not by integrating the gyro (`drift_check.py`).
  - Part of the cause is the reward: the velocity kernels were in the body frame, so a robot turning off its line was still paid in full.
  - Run 13 iteration 9,900 (the first policy submitted to `main`, 5.65 m/s) drifts more than 10,100: with 10 kg and the COM 7 cm to one side it ends 23.6° off course even with the heading hold (10,100: 3.7°).
- **Leaderboard (10 November):** `main` listed as fell = yes, 2.59 m/s.
  - The fall was on stairs (never trained), at 2 m/s forward and 1 m/s sideways into steps.
  - The low speed is most likely payload drift.
- **Drift correction** (branch `test/heading_hold`): world-frame velocity tracking in training, plus the heading hold at deploy; see section 6.

## 6. Drift correction: world-frame velocity tracking and the heading hold

Use both in the new bot (playbook sections 6.4 and 6.5).

### 6.1 World-frame velocity tracking (training)

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World` on `test/heading_hold` (commit `243258c`), resumed from run 13 iteration 9,900 by `scripts/train_world_from_9900.sh`:
- **Reference heading:** the heading at the start of the command segment, plus the integrated commanded yaw rate. Commanded turns are free.
- **Vector error:** `e = v_world − R(psi_ref) · (cmd_x, cmd_y)`, both axes in one vector.
- **Rewards:** one exp kernel on |e| (σ = clip(0.25·|cmd|, 0.3, 1.875) m/s, weight 2.5) replaces the body-frame `track_lin_vel_x` / `_y` exp kernels. A linear kernel on |e| is added (weight 1.0).
- **Yaw gate k:** the yaw-rate rewards are multiplied by k: 1 while |e| is small, linear to 0 past a threshold that grows with speed (2.05 → 4.1 m/s at a 7 m/s command), so the normal top-speed shortfall does not switch it off.
- **Status:** a 10-iteration smoke test passed. No long-run drift results yet; judge it with `drift_check.py` on the network alone.

### 6.2 Heading hold (deploy)

`xterra_loco/mjlab/rl/heading_hold.py` wraps an unchanged actor:
- **Heading estimate:** from the actor's own gyro and gravity frames, with the exact Euler rate (q sin φ + r cos φ)/cos θ.
- **Correction:** while no turn is commanded and a move is, it adds a PI correction (kp 2.0, ki 0.5, ±0.3 rad/s) to the yaw-rate command the actor sees.
- **Resets:** on any commanded turn, a stop, or a fresh (back-filled) history.

Results on 10,100:
- 10 kg drift fell from 56° to 2.7°; the worst case from 150° to 3.7°.
- The battery went from 130 to 137 of 138 gates.
- No speed loss.

It keeps state between calls, so ask the organisers whether a stateful TorchScript policy is allowed. For a new training, the playbook recommends putting the same correction in the training loop, next to the world-frame reward.

It does not rescue a more lopsided policy: on 9,900 the side-COM case still ends 23.6° off course. Training must remove most of the bias first.

## 7. Environment

- **Python:** conda env `dhav`: `/home/robotics/miniconda3/envs/dhav/bin/python` (use `PY=...` for the shell scripts). mjlab + MuJoCo-Warp + rsl_rl PPO.
- **GPU:** 1× RTX A4000, 16 GB. Use `NUM_ENVS=4096`.
- **Tests:** stdlib `unittest`, CPU only. `pytest` and `pandas` are not installed.
  - `PYTHONPATH=. python -m unittest tests.test_window_rnn tests.test_heading_hold -v`
- **Output folders:** `logs/him_rsl_rl/...` (runs), `analysis/` (check logs). Both are ignored by git and shared by every branch in this folder.
- **TensorBoard:** `tensorboard --logdir <folder> --host 0.0.0.0 --port 6006`. From another machine:
  - same network: `ssh -N -L 6006:localhost:6006 robotics@10.36.16.9`
  - Tailscale: `ssh -N -L 6006:localhost:6006 robotics@100.108.156.108`
- **Official checks before any push of a submission:**
  - `python scripts/export_final.py --check submission/final.pt`
  - `scripts/eval_hs_dhav1w.sh submission/final.pt`
  - the full `scripts/eval_battery.py` at three time steps, including stairs and sideways commands.

## 8. Branch map

| Branch | What it holds |
|---|---|
| `main` | Submission: run 14, iteration 10,100; our full skate task code (TwoFold-Skate) |
| `test/clean` | Organisers' starter code only (their latest, `0184237`) |
| **`test/2_fold/gait`** | **This branch:** clean code + docs + tools, for retraining from scratch |
| `test/sub1_robust` | Runs 20–22, robustness code (grass, commands, payload mix, margin config), the one-change tests, all check scripts, playbook |
| `test/heading_hold` | 10,100 with heading hold in `submission/final.pt`; LSTM-aware `export_final.py --heading-hold`; `scripts/drift_check.py`; the world-frame task and `scripts/train_world_from_9900.sh` |
| `test/gait_worthy` | Run 19 speed-only task |
| `test/knee_method` | Run 18 (landing window, stance balance) |
| `test/2_fold/skater`, `test/grid_curriculum` | Older experiments |

## 9. Traps that cost time before

- **Branch switches while training:** never switch branches in a folder while a training or test sequence runs from it; it trained on the wrong code once. Use a separate `git worktree` with `PYTHONPATH=<worktree>`.
- **Paths:** no absolute paths in scripts.
- **Checkpoints:** the last checkpoint of a run is N−1. Use `MAX_ITER=N+1` to get `model_N.pt`.
- **Resume:**
  - Use `--resume` (not `--warm_start`) to keep curriculum state.
  - State must be stored in env attributes named `_xt_speed*`.
- **Export:**
  - Use the checkpoint's pinned `params/deploy_model_N.yaml`.
  - The stock export needs `--lin-vel-x-max` or `--keep-deploy-range`.
- **Exploration noise:** watch it first. Rising action std is the earliest warning; lower the entropy coefficient.
- **Processes:**
  - `pkill -f <pattern>` can kill its own shell; kill by PID.
  - Heavy CPU analysis during the checks makes checks fail; run it between checks.
- **Power loss:** a PC shutdown killed a test sequence once. Make long jobs resumable, with a status file of START/DONE lines.
