# Fine-tuning runbook: run B reward search on one GPU (branch `constrained_test`)

> **SUPERSEDED in part (2026-12-01, branch `fine_tuning` brought to the `scratch_run` curriculum).** Kept for the
> design ideas only. Where this file disagrees with the following, the following wins:
> - **Motor law:** official XTerra leg curve with **flipped braking** (`xterra2026`) in training AND every evaluation;
>   never the DC law (`dc` / `auto`) or `xterra2026_dcbrake` for gates. Wheels: DC law (14 N·m, 45 rad/s).
> - **No governor** in any export (`--slowdown` is forbidden). The only output modification is the zero-command
>   wheel lock (`export.wheel_lock` in `configs/pipeline.yaml`).
> - **Task / start point:** the E2E stages (`xTerra-Mjlab-Velocity-Dhav1w-E2E-*`), warm-started from a checkpoint the
>   pipeline produced (`logs/pipeline/<stage>/selected/`), with curriculum carry. Never `Deploy-Ride` or B 500.
> - **Paths:** the vendored evaluator `third_party/xterra_ultimate_test/` and `train/eval/`; never
>   `~/xterra_ultimate_test` or `~/interiit/xterra_ultimate_test`.
> - **Reward scales:** from `configs/pipeline.yaml` (`fine_tune.scales`), applied at the end of `e2e_env_cfg()`;
>   never an environment variable (`XT_REWARD_SCALES` is scrubbed by the pipeline).
> - **Reproducible:** screens via `train/branches/launch_screen.py`; the chosen scales go into the config and the
>   pipeline trains the fine-tune stage itself. Top-speed veto = REF - 0.1 (no 5.0 floor).
> - **Compute:** <= ~10 CPU sim workers, <= 2 GPU trainings. **Std < 0.3** convergence stays the LAST training step.
> - Current procedure: `docs/handover/e2e_live/FINE_TUNE_STAGE.md`.


> **NOT FOR THE SUBMISSION (2026-11-29 18:30).** This runbook fine-tunes B 500, which the repository cannot reproduce. The endterm guidelines (§4) forbid committing a `final.pt` the repository cannot reproduce. The live plan is the from-scratch pipeline on branch `fine_tuning`, explained in [`FINE_TUNING_PLAN.md`](FINE_TUNING_PLAN.md). Kept as a record only.


Written 2026-11-29 03:30 IST against `constrained_test` HEAD `ecda6fc` ("before hardware curve"). Every path, flag
and number below was read from that commit. Everything the plan adds is in `docs/fine_tuning_kit/`, and was tested
as far as possible without the training environment (section 15 lists what was and was not run).

**This file replaces `docs/REWARD_TUNING_PLAN.md` for execution.** That file planned for 4 GPUs and contains three
errors that matter here (Appendix B). The method is the same: group multipliers, one group moved at a time, then
the winners combined.

- **Goal:** find reward weights that make B 500 fall, trip and slow down less, without losing any audit check,
  top speed or cost of transport. If none clearly does, the fallback **F** is submitted and that counts as a
  valid result.
- **Deadline:** submission due 2026-12-03. **Freeze on the evening of 1 Dec.** 2 Dec is for checks and 3 Dec is buffer.
- **Hardware:** one machine, one CUDA GPU, at least 12 CPU threads and 16 GB RAM free for the gates.

---

## Contents

1. Every decision, in one table
2. How fine-tuning works in this code
3. Setup (steps 1–4)
4. Smoke test and time budget (step 5)
5. Gating F, the baseline (step 6)
6. Round 1, the screen (step 7)
7. Scoring round 1 (step 8)
8. Round 2, combining the winners (step 9)
9. The final selection (step 10)
10. Submission (step 11)
11. Timeline
12. Monitoring, stopping, and what to do when something fails
13. How this maps to the problem statement
14. Known limits
15. What was verified before handing this over
- Appendix A: every file in the kit, in full
- Appendix B: corrections to `docs/REWARD_TUNING_PLAN.md`

---

## 1. Every decision, in one table

| # | Decision | Value | Why |
|---|---|---|---|
| D1 | What is tuned | 4 group multipliers a₁…a₄ (G1 body, G2 posture, G3 gait/obstacles, G4 effort). Tracking is the anchor (×1); the 6 constraint terms are never scaled | PPO normalises advantages, so only weights relative to tracking matter. Constraints protect exactly what the audit checks |
| D2 | Search method | parallel screen (each group moved alone from B's weights), then one combine round | chained single-seed decisions are the biggest risk; it has more fallbacks and fewer decisions that block progress (decided 2026-11-28/29) |
| D3 | Start point | `submission/final_weights.pt` = B 500 = F's weights (byte-identical to `candidates/b500_gov_hold06/final_weights.pt`) | the best policy; warm start needs identical obs/action widths (360/16) |
| D4 | What a warm start carries | **actor + critic only.** Optimizer, iteration counter, `common_step_counter` and curriculum all start fresh (`xterra_loco/mjlab/rl/runner.py`, `_WARM_START_LOAD_CFG`) | that is what the code does. It is harmless here: the Ride task's forward range is fixed at −1.5…5.5 m/s from the first step (no ratchet), and the terrain level restarts at row 0 in every run, exactly as it did for run B itself |
| D5 | Length | 500 iterations (`MAX_ITER=501`: iterations 0…500, `model_500.pt`). Checkpoints every 100 | runs A and B were both flat from ~300 iterations and best at 500; longer was worse (A: 1/48 → 6/48 falls at 1,000) |
| D6 | Checkpoint judged | 500 for everyone; 300 as well for the 2 finalists only | the plan's rule; 300 for everyone only if CTRL is clearly worse than F (section 7.4) |
| D7 | Environments | `NUM_ENVS=4096` (train.py's default, run S's setting). If the GPU cannot fit it, **every** run including the controls uses 2048 | comparisons are only fair at one fleet size |
| D8 | Seeds | seed 1 for every candidate; CTRL2 uses seed 2; the round-2 replicate uses seed 2 | the weights are then the only planned difference; CTRL vs CTRL2 measures the remaining randomness |
| D9 | PPO, env | run B's, untouched. `XT_WARM_STD_SCALE`, `XT_ENTROPY_COEF`, `XT_RIDE_WEIGHT`, `XT_GOV`, the `XT_SMOOTH_*`/`XT_*_W` and `XTERRA_LOG_BUCKET` are unset by the queue | run G showed what these overrides do |
| D10 | Scheduling | **strictly one job at a time:** train → gate → next. Gates never run next to training | your rule (training runs alone; a CPU test matrix next to training cost ~2× training speed on 2026-11-12) |
| D11 | Candidates | CTRL, CTRL2, R1-1 G1×2, R1-2 G1×0.5, R1-3 G2×2, R1-4 G2×0.5, R1-5 G3×2, R1-6 G3×0.5, R1-7 G4×0.5 | as planned; G4×2 left out because run C (harder leg rate/acc/power penalties) degraded badly (falls 2/32 → 15/32) |
| D12 | Queue order | CTRL, CTRL2, R1-5, R1-1, R1-6, R1-2, R1-7, R1-3, R1-4 | controls first (nothing can be scored without them); then G3 and G1, which target B's known failures (low-speed trips, impacts); G2 last (least evidence). If time is short, lines are cut from the bottom |
| D13 | Export for every gate | `export_deploy.py CKPT --out D/export --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5`, clamp from the checkpoint, and the gate **stops** unless the log says `forward clamp 5.5 m/s (checkpoint curriculum cap: 5.5)` | the same export as F; `export_deploy.py` silently falls back to 3.44 m/s if the curriculum state is missing |
| D14 | Audit | `deploy_audit.py --workers 1` (serial) | the audit's own scene-file race (HANDOVER §2) cannot happen with one worker; it costs ~2–4 min (the rollouts sum to ~100 s) |
| D15 | Terrain schedules | `cruise55 stopgo steer4 low2`, seeds 200–211 (12) for the screen, 200–235 (36) for the finals | `full9` is dropped: with a 5.5 m/s clamp the policy sees the same command as `cruise55`. `low2` is added because B's falls are low-speed trips (1.2–2.5 m/s). Terrain runs are deterministic per seed, so every policy meets the same 48 courses |
| D16 | Scores (continuous, ranked) | S1 governor trips/min on cruise55; S2 mean speed on cruise55; S3 median time back to speed after a trip; S4 flat top speed, mean of 0 and 10 kg (audit); S5 relative yaw tracking error (audit: `turn_3mps_0.8` and the four `yaw_*` scenarios) | they move smoothly; falls are too noisy to rank (B vs A: 9 vs 10 falls in 144, p = 1.0) |
| D17 | Vetoes | V1 an audit check LOST vs F in a yaw/sideways/push/stand scenario; V2 top speed < 5.0 m/s at 0 or 10 kg; V3 Terrain falls ≥ CTRL + 4 (of 48); V4 any self-contact; **V5 cost of transport above CTRL by more than max(5 %, 2n)** | V1–V4 as planned. V5 added from the problem statement: COT is the second judging criterion and the plan did not guard it |
| D18 | Noise | n = \|CTRL − CTRL2\| per metric, floors S1 0.5 trips/min, S2 0.05 m/s, S3 0.1 s, S4 0.05 m/s, S5 0.02, CoT 0.01 | the plan's floors; turn error and CoT added |
| D19 | Win rule | passes V1–V5, improves ≥ 2 of S1–S5 by more than 2n vs CTRL, worsens none by more than 2n | as planned |
| D20 | Round 2 | 3 runs (R2-a, R2-b, R2-c), rules in section 8 | single GPU: R2-d of the 4-GPU plan is dropped |
| D21 | Finals | 144 paired Terrain runs + audit and speed probe under both motor laws; 8 replacement rules R1–R8; your visual check | as planned, plus R7 (COT ≤ 1.05 × F) from the problem statement |
| D22 | Dropped | the correlation step (old step 5), `impact_response.py`, the hardware-curve shift track | the correlation step could only change groups after the schedule is fixed; `impact_response.py` is under `analysis/` on the old PC, which git ignores, so it is not in the repo; one GPU cannot run the shift too |
| D23 | Where outputs go | `analysis/rs/…` (gates), `logs/him_rsl_rl/mjlab/deploy/dhav1w/<date>_rs_<CAND>/` (runs), `outputs/rs/` (logs). All three are git-ignored | nothing generated gets committed by accident |

---

## 2. How fine-tuning works in this code

### 2.1 The path from command to checkpoint

```
scripts/rs/rs_queue.sh                      one job = one candidate
  └─ scripts/train_hs_dhav1w.sh             env vars → CLI flags (TASK, NUM_ENVS, MAX_ITER, RUN_NAME, EXPERIMENT, DEVICE, PY)
       └─ scripts/mjlab/train.py --task … --warm_start submission/final_weights.pt --seed 1 --logger tensorboard
            ├─ imports xterra_loco.mjlab.tasks → registers every task, building each env cfg at import time
            │     └─ dhav1w_deploy_ride_env_cfg()  ← XT_REWARD_SCALES is read here (the new hook)
            ├─ --warm_start → env XTERRA_WARM_START (the runner has no other channel)
            └─ mjlab run_train → Dhav1wSymmetryRunner (rl_cfg.py) → XTerraOnPolicyRunner.warm_start()
                  load actor + critic (strict); reset iteration and common_step_counter to 0
                  PPO loop; save model_<it>.pt every 100 iterations, plus the last one
```

- **The run directory** is built in `train.py::_launch` as `logs/him_rsl_rl/<a>/<b>/<c>/<date>_<RUN_NAME>`.
  - With `EXPERIMENT=mjlab/dhav1w/deploy` and the task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride`, that is
    `logs/him_rsl_rl/mjlab/deploy/dhav1w/2026-11-29_09-00-00_rs_R1-5/`, the same tree run S used.
  - `params/` (deploy.yaml, agent.yaml) is written there too; the export copies it.
- **PPO** (`rl_cfg.py`): 24 steps per env per iteration (98,304 transitions at 4,096 envs), 5 epochs × 8
  mini-batches, lr 1e-3 with the adaptive-KL schedule (desired KL 0.01), clip 0.2, entropy 0.01, γ 0.99, λ 0.95,
  learned scalar std. Actor and critic are MLPs [512, 256, 128], ELU. Left/right symmetry augmentation is on.
- **The policy contract** (asserted at startup): 360 inputs = 6 frames × 60, term-major and oldest first; 16
  outputs in FL, FR, RL, RR order × (hip, thigh, calf, wheel).

### 2.2 The Ride task: what every candidate trains in

`xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride` is built in `config/dhav1w/deploy_env_cfg.py` as a chain:
deploy → step → obstacle → speed → speed2 → speed3 → obstacle_fast (run A) → ride (run B). In effect:

- **Commands:** vx −1.5…5.5 m/s, vy ±1 m/s, wz ±1.5 rad/s, **all at full range from the first iteration**
  (obstacle_fast sets them directly; nothing ratchets).
  - Resampled every 10 s; 15 % standing envs; 20 % at the 5.5 cap; 1 s command ramps with 20 % instant steps.
  - 10 % turn-in-place lane; lateral-acceleration envelope |wz| ≤ 0.3 g / |vx|.
- **Terrain:** 10 rows × 6 columns of 10 × 10 m tiles: 10 % flat, 20 % rough (to 10 cm), 70 % sharp-edged boxes
  2.5–12 cm. Off-grid envs time out.
  - The terrain-level curriculum is not saved in checkpoints. So every run, B's included, starts at row 0 and
    climbs by distance driven.
- **Randomisation:** per-wheel friction 0.15–1.6, re-sampled every 2.5–4 s; payload mass/inertia; lateral pushes
  of 50–300 N for 0.08–0.12 s every 4–8 s.
  - Wheel contact is as stiff as in the organisers' MJCF. Self-collision physics is as in the evaluation MJCF.
- **Episode ends:** tilt > 70°, self-collision, off-grid (time-out), non-finite observation (time-out reset),
  and the normal episode time-out.
- **Not changed by this plan:** URDF/MJCF, PD gains, policy I/O, stance, posture, motor law (DC), the 5.5 cap.

### 2.3 The 34 reward terms and the 4 groups

Weights as built by `dhav1w_deploy_ride_env_cfg()` with no overrides (pinned by `tests/test_reward_scales.py`):

| Group | Multiplier | Terms (run B weight) |
|---|---|---|
| **Anchor** (tracking) | ×1 always | `track_lin_vel_x_exp` +2, `track_lin_vel_x_progress` +2, `track_lin_vel_y_exp` +2, `track_ang_vel_z_exp` +3 |
| **G1 body stability** | a₁ | `lin_vel_z_l2` −2, `ang_vel_xy_l2` −0.05, `flat_orientation_l2` −2, `upward` +1, `nose_down_rate` −0.4, `ride_attitude_rate` −2.462, `cg_circle` −1, `cg_rate` −1 |
| **G2 posture** | a₂ | `joint_pos_penalty` −1, `joint_deviation_hip` −0.1, `joint_mirror` −0.05, `stand_still` −2 |
| **G3 gait / obstacles** | a₃ | `feet_air_time_step` +1, `feet_air_time_variance` −1, `diagonal_pair_gait` +1.2, `stroke_headroom` +0.7, `stumble_reflex` +2 |
| **G4 effort / smoothness** | a₄ | `joint_torques_l2` −2.5e-5, `joint_acc_l2` −2.5e-7, `joint_acc_wheel_l2` −2.5e-9, `joint_power` −2e-5, `action_rate_l2` −0.01, `smoothness_legs` −0.01, `contact_forces` −1.5e-4 |
| **Constraints** | fixed | `base_height` −100, `cg_outside` −10, `joint_pos_limits` −5, `soft_torque_limit` −5, `undesired_contacts` −1, `self_clearance` −1 |

4 + 8 + 4 + 5 + 7 + 6 = 34.

Scaling a group never breaks the curriculum. `command_levels_tracking` reads only the anchor terms' weights
(`deploy_terms.py`, lines ~404 and ~451), and no other term reads another term's weight. `stumble_reflex` stays
first, which the ride gate needs (asserted).

### 2.4 How a multiplier gets in: `XT_REWARD_SCALES`

`docs/fine_tuning_kit/reward_scales.patch` adds about 55 lines to `deploy_env_cfg.py`.

- **What it adds:**
  - `REWARD_GROUPS`, `REWARD_ANCHOR` and `REWARD_FIXED` (the table above, as code);
  - `apply_reward_scales()`, a pure function that returns a copy with each group's weights multiplied, using
    `dataclasses.replace`;
  - `reward_scales_from_env()`, which reads the JSON file named by `XT_REWARD_SCALES`. It is called as the last
    line of `dhav1w_deploy_ride_env_cfg()`.
- **Behaviour:**
  - Unset, or `{}`, gives run B's weights exactly.
  - An unknown group, a single term name, or a factor ≤ 0 or non-finite raises an error. Nothing is ever
    silently ignored.
  - It prints `[XT_REWARD_SCALES] <path>: {…}` plus every final weight once. The queue **refuses to continue**
    if that line is missing from a training log.
- **Same pattern as `XT_RIDE_WEIGHT`:** the cfg is built when the tasks are imported, so the variable must be set
  before `train.py` starts. The queue does that.
- **Scope:** tasks derived from Ride (Smooth, Smooth2, Gov, Speed5) would also see the multipliers if the variable
  were set while training them. The queue only trains Ride.

### 2.5 What happens inside one 500-iteration candidate

1. **Iteration 0.** B 500's actor and critic are loaded. The optimizer is fresh, and so is its Adam state; the
   adaptive learning rate starts at 1e-3. The weights are the scaled ones.
2. **Iterations 0–~50.** The critic still predicts returns under B's weights, so the first advantages are biased.
   It refits within tens of iterations, because ×2 or ×0.5 on one group changes the return moderately.
   - **The CTRL run also has this phase** (fresh optimizer, terrain at row 0). That is why candidates are
     compared with CTRL, not with B 500 alone.
3. **Iterations ~50–300.** Behaviour moves toward the cheapest trade-off under the new prices. Example: G3×2 pays
   more for lifting and stroking, so lifting starts earlier at obstacles.
4. **Iterations 300–500.** It settles (A and B were flat from ~300). `model_500.pt` is gated; `model_300.pt` is
   kept.

### 2.6 Export: what is actually evaluated

`scripts/export_deploy.py` wraps the raw actor in TorchScript:

- **Command clamp** to vx −1.5…5.5, vy ±1, wz ±1.5, plus |wz| ≤ 2.943/|vx|. The 5.5 is read from the
  checkpoint's `xt_curriculum["_xt_speed_deploy_curr"]["ranges"]["lin_vel_x"][1]`.
- **IMU slow-down governor:** if |roll rate| or |pitch rate| > 1.5 rad/s, forward is capped at 3.0 m/s for
  **0.6 s**, then released at 1.5 m/s².
- **Files written:**
  - `final.pt`: clamp + governor + actor. This is what Terrain.py and the audit run.
  - `final_nogov.pt`: clamp + actor, used by the speed probe.
  - `final_unclamped.pt`, `final_weights.pt` (a copy of the checkpoint), `deploy.yaml` (rewritten with the clamp
    and governor), `agent.yaml`, `params/`.

### 2.7 The gate tools

| Tool | What it does | Output used |
|---|---|---|
| `scripts/deploy_audit.py` | 22 scripted scenarios (stand, push, onset, forward 1–5 m/s, top speed 0/10 kg, sideways, yaw at μ 0.4/1/1.6, turn at 3 m/s, pushes while moving, 10 cm rough); 307 checks; 10 kg payload with ±7/+14 cm COM offsets; 250 N × 0.1 s pushes; `--actuator-model auto` (DC) or `xterra2026` (official curve) | `audit_<law>/audit.json`: checks (LOST/GAIN vs F), `top_speed_mps`, `track_err_rel`, `cot_mech` |
| `handover/tools/speed_probe.py` | flat runs at 4, 5, 5.5 m/s, 0 and 10 kg; per-joint speed vs no-load and torque saturation | `speedprobe_<law>.json` (reported: knee saturation) |
| `handover/tools/terrain_headless.py` | runs the organisers' real `~/xterra_ultimate_test/scripts/Terrain.py` headless (gamma 1 scene, its own DR, shoves, friction changes), with scripted keys, 60 s per run, deterministic per seed; `XT_ACT_LAW=xterra2026` swaps in the official curve in that process only | `terrain_<law>.json` (falls per schedule and seed), `logs_<law>/*.npy` (50 Hz logs → governor trips, speed, recovery) |

Run in place from `handover/tools/`, these tools resolve the repo exactly as they did from `outputs/runc/` (both
are two levels below the repo root). So nothing needs copying, and no hard-coded `/home/robotics` path is used.

---

## 3. Setup (steps 1–4), Sunday 29 Nov, from now

Everything is typed in one terminal at the repo root of the training machine, unless the step says otherwise.

### Step 1. Check the machine (5 min)

```bash
nvidia-smi                       # one GPU, and no compute process belonging to someone else
nproc                            # >= 12 threads
free -g                          # >= 16 GB available for the gate's Terrain workers
ls ~/xterra_ultimate_test/scripts/Terrain.py     # the organisers' test repo; the Terrain gate needs it exactly here
loginctl show-user "$USER" -p Linger              # Linger=yes keeps systemd user units alive after logout
```

- **If `~/xterra_ultimate_test` is missing:** copy or clone the same organisers' repo the old PC used, to exactly
  that path (`terrain_headless.py` hard-codes `Path.home() / "xterra_ultimate_test"`).
- **If `Linger=no`** and you will log out while runs go: `loginctl enable-linger "$USER"`.
- **If someone else's job is on the GPU:** do not stop it. The queue waits for it automatically (it polls
  `nvidia-smi` every 5 min before each training).
- **If RAM < 16 GB:** use `export WORKERS=8` everywhere below; it only makes the Terrain step slower.

### Step 2. Get `constrained_test` and the environment (10 min)

```bash
cd <your repo>                   # the xterra_high_speed_challenge clone on the training machine
git status --short               # must show no modified tracked files
git switch constrained_test
git log -1 --oneline             # ecda6fc before hardware curve
export PY=$HOME/miniconda3/envs/dhav/bin/python   # the README's env (conda create -n dhav ...); adjust the path
export REPO=$(pwd)
"$PY" -c "import mjlab, mujoco, torch; print('ok', torch.cuda.is_available())"
```

- `ecda6fc` already contains the handover patch: run C/C2, G and S code, and `scripts/_actuator.py`.
  **Do not** apply `handover/code_vs_bc02cdb.patch` again.
- **Copy the kit.** If you are not on the laptop where this runbook was written, copy the folder
  `docs/fine_tuning_kit/` (and this file) to the training machine's repo first. Both are untracked files, so
  `git switch` keeps them.

### Step 3. Install the kit and run every test (10 min)

```bash
git apply --check docs/fine_tuning_kit/reward_scales.patch && git apply docs/fine_tuning_kit/reward_scales.patch
mkdir -p scripts/rs
cp -r docs/fine_tuning_kit/scripts/rs/. scripts/rs/
cp docs/fine_tuning_kit/tests/test_reward_scales.py tests/
chmod +x scripts/rs/*.sh
unset XT_RIDE_WEIGHT XT_REWARD_SCALES
"$PY" -m unittest tests/test_deploy_terms.py tests/test_deploy_audit.py tests/test_reward_scales.py
```

- **Expect 76 tests, all OK:** 59 + 11 existing, plus 6 new.
- **What the new tests prove:**
  - run B's 34 weights are exactly the table in 2.3;
  - every term is in exactly one of anchor, G1–G4 or constraints;
  - each group's multiplier changes only that group's weights;
  - `{}` changes nothing;
  - bad input raises;
  - the environment variable reaches the real task config.
- **If `test_run_b_weights_and_order` fails:** the code is not run B's. Stop and check the branch and `XT_RIDE_WEIGHT`.
- **If `dataclasses.replace` fails** (mjlab's `RewardTermCfg` not being a dataclass would show up here): stop.
  Do not train. The fix is a two-line change in `apply_reward_scales`.

### Step 4. Lock the fallback F (15 min; the commit is your call)

F = `candidates/b500_gov_hold06`: the same weights as the submitted B 500, with only the governor hold changed
from 1.0 to 0.6 s.

- **Evidence on 72 Terrain runs:** falls 2/72 vs 7/72; back to speed 2.46 vs 2.96 s; audit 276/307 with no
  check differing.

```bash
cp candidates/b500_gov_hold06/{final.pt,final_nogov.pt,final_weights.pt,deploy.yaml,agent.yaml} submission/
"$PY" scripts/export_final.py --check submission/final.pt
sha256sum submission/{final.pt,final_weights.pt,final_nogov.pt,deploy.yaml,agent.yaml}
```

**Expected SHA-256** (computed from the committed files):

| File | SHA-256 |
|---|---|
| `final.pt` | `492fb548dbab601dd601216dfb26ed4cc056d7d3def552600d5d1f1cff9bf3a5` |
| `final_weights.pt` | `e42e39f6780a3d7c1790824d60f66e0f5843506f10d266d0b55cd585def75bb1` (unchanged) |
| `final_nogov.pt` | `bdaac4d92b77ccba26284b1c2cadb88e2b71d61836b7ed87c2d4c3333a23ecfc` |
| `deploy.yaml` | `1643000bdd39252cf073ef56e0ce59fe30f7f6c9e1acaf1f4db0cf9a0bf7e0c2` |
| `agent.yaml` | `a9ca1e50832b663b1f35462a7ce9f63f08b96379fd9b5e01f1cc6ddff1953624` (unchanged) |

**Edit `submission/MODEL_CARD.md`:**
- line 32: "capped at 3.0 m/s for 1 s" → "for 0.6 s";
- line 114: `--slowdown 3.0,1.0,1.5,1.5` → `--slowdown 3.0,0.6,1.5,1.5`;
- the artifact hash table: the five hashes above.

Then, when you decide: `git add submission && git commit -m "Submit B 500 with governor hold 0.6 s (fallback F)"`
and push. The problem statement says the repo must always hold the latest `final.pt`, and the organisers' safety
check reads it.

From here on **a good submission exists, and nothing below can make it worse.**

---

## 4. Smoke test and time budget (step 5, ~10 min)

One 21-iteration run checks five things at once:
- the hook really reaches training;
- the warm start works;
- the iteration count works as assumed;
- the export reads the 5.5 cap from a warm-started run;
- the speed of your GPU.

```bash
mkdir -p outputs/rs
XT_REWARD_SCALES=$REPO/scripts/rs/scales/G3x2.json TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride NUM_ENVS=4096 \
  MAX_ITER=21 EXPERIMENT=mjlab/dhav1w/deploy RUN_NAME=rs_smoke DEVICE=cuda:0 FOREGROUND=1 PY="$PY" \
  scripts/train_hs_dhav1w.sh --warm_start submission/final_weights.pt --seed 1 2>&1 | tee outputs/rs/smoke.log
D=$(ls -td logs/him_rsl_rl/mjlab/deploy/dhav1w/*_rs_smoke | head -1); ls "$D"
grep "XT_REWARD_SCALES\] .*stumble_reflex\|warm start:" outputs/rs/smoke.log
grep -o "Iteration time: [0-9.]*" outputs/rs/smoke.log | tail -10 | awk '{s+=$3} END {printf "%.2f s/it\n", s/NR}'
"$PY" scripts/export_deploy.py "$D/model_20.pt" --out outputs/rs/smoke_export --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5 | grep "forward clamp"
```

### 4.1 Pass conditions

1. **The log contains:**
   - `[XT_REWARD_SCALES]   stumble_reflex               +4`;
   - `[XT_REWARD_SCALES]   track_lin_vel_x_exp          +2`;
   - `[INFO] warm start: actor + critic transferred; optimizer, iteration counter and curriculum start fresh`.
2. **`ls "$D"` shows `model_0.pt` and `model_20.pt`.** The last checkpoint is `MAX_ITER − 1`, which confirms
   `MAX_ITER=501` → `model_500.pt`.
   - If it shows `model_21.pt` instead, use `MAX_ITER=500` and keep `LAST=500` in every queue command below.
3. **The export prints `forward clamp 5.5 m/s (checkpoint curriculum cap: 5.5)`.**
4. **No CUDA out-of-memory.**
   - If memory runs out: `NUM_ENVS=2048` for the smoke test **and every later run**, controls included (D7).

### 4.2 Measured speed → the budget

- **Training time per candidate:** T_train ≈ 500 × (s/it) + 4 min.
  - On the old PC run A went at 1.89 s/it → ~20 min.
  - On the RTX A4000 at 4.8–7 s/it → 44–62 min.
- **Gate time per candidate:** T_gate comes from step 6. The estimate is 15–40 min, CPU-bound.
- **Round 1:** 9 × (T_train + T_gate). **Round 2:** 3 × (T_train + T_gate).

### 4.3 The cut rule

- **Round 1 must end by Mon 30 Nov 08:00 at the latest.**
- If 9 × (T_train + T_gate) does not fit between the start of round 1 and that time, delete lines from the
  bottom of `scripts/rs/round1.txt` **before** starting: R1-4 first, then R1-3.
- Never cut CTRL or CTRL2.

---

## 5. Gating F, the baseline (step 6, ~T_gate)

Every candidate is compared with F on the same 48 courses. F's checkpoint is `submission/final_weights.pt`;
exporting it with hold 0.6 gives a policy functionally identical to F (same weights, same clamp, same
governor; the TorchScript file hash may differ).

```bash
scripts/rs/rs_gate.sh submission/final_weights.pt analysis/rs/F/screen 12 dc 2>&1 | tee outputs/rs/gate_F.log
```

**Validate the machine against the old PC's numbers** (each run is deterministic per seed):

```bash
"$PY" handover/tools/compare_audit.py handover/baselines/candidate_dc_audit.json analysis/rs/F/screen/audit_dc/audit.json | head -2
"$PY" - <<'EOF'
import json
new = {(o["scen"], o["seed"]): bool(o["fell"]) for o in json.load(open("analysis/rs/F/screen/terrain_dc.json"))}
old = {(o["scen"], o["seed"]): bool(o["fell"]) for o in json.load(open("handover/baselines/govtune_dc_terrain24.json"))
       if "/v30_h06/" in o["model"] and o["seed"] < 212}
diff = [k for k in old if k in new and old[k] != new[k]]
print("F falls, new:", sorted(k for k, f in new.items() if f))
print("old PC (cruise55/stopgo/steer4, seeds 200-211): [('cruise55', 205), ('steer4', 202)]; differing runs:", diff)
EOF
```

- **Expected:**
  - checks passed `276/307  276/307`;
  - the same two falls on the three old schedules;
  - `low2` is new, so no old numbers exist for it.
- **If falls differ:** the MuJoCo/torch versions differ from the old PC.
  - That is not a blocker: every comparison in this plan is against **your own** F gate, never the old files.
  - Note it in the log and continue.
  - If the audit total differs by more than 2 checks, stop and compare package versions first.
- **Note T_gate:** the last lines of the log print `[gate] done in N min`. Recompute the budget (4.2) with it
  now.

---

## 6. Round 1, the screen (step 7)

Start it as a systemd user unit, so it survives the terminal and the app closing:

```bash
systemd-run --user --unit=xt-rs-round1 --same-dir --collect \
  --setenv=PY="$PY" --setenv=NUM_ENVS=4096 --setenv=MAX_ITER=501 --setenv=LAST=500 --setenv=SEEDS=12 \
  bash scripts/rs/rs_queue.sh scripts/rs/round1.txt
tail -f outputs/rs/queue.log
```

**What the queue does for each line** (`CAND SCALES SEED`):

1. **Skips** the candidate if `analysis/rs/<CAND>/500/terrain_dc.json` exists, so restarting the unit never
   repeats finished work.
2. **Waits** while any other compute process is on the GPU.
3. **Trains** with exactly:
   `XT_REWARD_SCALES=$REPO/<SCALES> TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride NUM_ENVS MAX_ITER EXPERIMENT=mjlab/dhav1w/deploy RUN_NAME=rs_<CAND> scripts/train_hs_dhav1w.sh --warm_start submission/final_weights.pt --seed <SEED>`.
   The log goes to `outputs/rs/train_<CAND>_a<k>.log`.
4. **Stops the whole queue** if the training log lacks the `[XT_REWARD_SCALES]` line or the warm-start line.
   Better no runs than wrong runs.
5. **Retries** training once if `model_500.pt` is missing (a crash). After two failures it skips the candidate.
6. **Gates** `model_500.pt` with `rs_gate.sh … analysis/rs/<CAND>/500 12 dc`; the log is
   `analysis/rs/<CAND>/gate_500.log`. Each gate log ends with the Terrain.py command for that checkpoint.

**While it runs:**
- `tensorboard --logdir logs/him_rsl_rl/mjlab/deploy/dhav1w` (it reads files only and costs nothing noticeable);
- `nvidia-smi` for temperature (the A4000 throttles at 93 °C);
- nothing else heavy on this machine (D10).

**When CTRL's gate is done** (after ~T_train + T_gate), look at `analysis/rs/CTRL/gate_500.log` right away for
the CTRL-vs-F rule (7.4).

---

## 7. Scoring round 1 (step 8)

```bash
"$PY" scripts/rs/rs_score.py screen --n 500 --out analysis/rs/round1.md
```

The scorecard prints one row per policy, the noise, the CTRL-vs-F check, and a verdict per candidate. Columns:
audit pass count, Terrain falls (of 48), S1–S5, CoT.

### 7.1 What each number is

| | Source | Better |
|---|---|---|
| S1 governor trips/min | `logs_dc/*__cruise55__*.npy`: governor cap engagements after t > 3 s per minute (identical to `gov_analysis.py`, cross-checked) | lower |
| S2 mean speed | same logs, mean forward speed after t > 3 s | higher |
| S3 back to speed | same logs, median time from a trip until speed is within 0.3 m/s of the pre-trip speed (capped at 5.0) and the cap is released | lower |
| S4 top speed | audit `top_speed_0kg` and `top_speed_10kg` → `top_speed_mps`, mean of the two | higher |
| S5 turn error | audit `track_err_rel.wz`, mean over `turn_3mps_0.8`, `yaw_+1_mu0.4`, `yaw_+1_mu1`, `yaw_+1_mu1.6`, `yaw_-1_mu1.6` | lower |
| CoT | audit `cot_mech` (positive mechanical power / (m g v)), mean over `fwd_3mps`, `fwd_4mps`, `fwd_5mps`, `top_speed_0kg` | lower |
| falls | `terrain_dc.json`, 48 runs (12 seeds × 4 schedules) | veto only |

### 7.2 Vetoes (any one → the candidate is out)

| | Rule |
|---|---|
| V1 | any audit check that passes for F fails for the candidate, in a scenario starting `yaw_`, `lat_`, `push_` or `stand_` |
| V2 | `top_speed_mps` < 5.0 at 0 kg or at 10 kg |
| V3 | Terrain falls ≥ CTRL's + 4 |
| V4 | any audit "no self-contact" check fails |
| V5 | CoT − CTRL's CoT > max(5 % of CTRL's, 2n), with n = max(0.01, \|CTRL − CTRL2\|) |

An audit scenario error (it shows in the vetoes column) also excludes the candidate until it is re-gated.

### 7.3 The win rule

- **Noise:** n = max(floor, |CTRL − CTRL2|) per score. The floors are trips 0.5/min, speed 0.05 m/s, recovery
  0.1 s, top speed 0.05 m/s, turn error 0.02.
- **A candidate WINS** if it has no veto, improves at least 2 of S1–S5 by more than 2n against CTRL, and worsens
  none by more than 2n.
- **Strength** = Σ (signed improvement / n) over S1–S5. Ties and orderings use it.

**How to read a group:**

| ×2 | ×0.5 | Meaning | Into round 2 |
|---|---|---|---|
| WIN | no win | the weight should go up | ×2 |
| no win | WIN | the weight should go down | ×0.5 |
| WIN | WIN | a trade-off, or the controls drew badly | only the one with the larger strength |
| no win | no win | the current weight is fine, or the group does not matter within 500 iterations | stays ×1 |

### 7.4 The CTRL-vs-F rule

The scorecard prints `CTRL CLEARLY WORSE THAN F` if CTRL has ≥ 4 more falls than F on the 48 runs, or loses any
audit check. That would mean 500 more iterations damage the policy by themselves. Then:

```bash
for C in CTRL CTRL2 R1-5 R1-1 R1-6 R1-2 R1-7 R1-3 R1-4; do
  D=$(cat analysis/rs/$C/run_dir.txt); scripts/rs/rs_gate.sh "$D/model_300.pt" analysis/rs/$C/300 12 dc > analysis/rs/$C/gate_300.log 2>&1
done
"$PY" scripts/rs/rs_score.py screen --n 300 --out analysis/rs/round1_300.md
```

Then every decision below uses checkpoint 300. That costs 9 × T_gate of CPU and needs no new training. If CTRL
and CTRL2 both collapse: stop the search, keep F.

---

## 8. Round 2, combining the winners (step 9)

Write the round-2 scale files and job file from round 1's verdicts with these rules. "Strongest" means the
largest strength. G4 has only ×0.5, so its "one step further" is ×0.25.

| Round 1 result | R2-a | R2-b | R2-c |
|---|---|---|---|
| **≥ 3 groups won** | all winning directions together | R2-a with the strongest group one step further (×4 or ×0.25) | the two strongest winners only |
| **exactly 2 groups won** | both together | both, with the stronger one step further | both together with **seed 2** (a replicate of R2-a) |
| **exactly 1 group won** | the same direction with **seed 2** (is it real?) | one step further (×4 or ×0.25) | a half step (×1.41 or ×0.71) |
| **none won** | **stop. F stays.** Skip to section 10 | | |

**Example** (if R1-5 G3×2 and R1-1 G1×2 won, G3 stronger):

```bash
printf '{"G3": 2.0, "G1": 2.0}\n' > scripts/rs/scales/R2-a.json
printf '{"G3": 4.0, "G1": 2.0}\n' > scripts/rs/scales/R2-b.json
cat > scripts/rs/round2.txt <<'EOF'
R2-a  scripts/rs/scales/R2-a.json  1
R2-b  scripts/rs/scales/R2-b.json  1
R2-c  scripts/rs/scales/R2-a.json  2
EOF
systemd-run --user --unit=xt-rs-round2 --same-dir --collect \
  --setenv=PY="$PY" --setenv=NUM_ENVS=4096 --setenv=MAX_ITER=501 --setenv=LAST=500 --setenv=SEEDS=12 \
  bash scripts/rs/rs_queue.sh scripts/rs/round2.txt
```

**Scoring round 2:** `"$PY" scripts/rs/rs_score.py screen --n 500 --out analysis/rs/round2.md`. It scores every
gated candidate, so rounds 1 and 2 together.

- Candidates are judged against CTRL (seed 1), with one exception: **a seed-2 replicate is judged against CTRL2**.
  Read its row against CTRL2 by hand (`rs_score.py` compares with CTRL).
  - Rule: it must improve the same scores by more than 2n against CTRL2.
  - If it does not, the direction it replicates is treated as noise and **cannot be a finalist**.
- **Deadline:** round 2 must be **finished by Mon 30 Nov 20:00**. If it cannot start by ~10:00 Monday, skip it:
  finalists come from round 1 only, and the freeze does not move.

---

## 9. The final selection (step 10), Mon 30 Nov evening → Tue 1 Dec 12:00

### 9.1 Finalists

The best 2 WINs of rounds 1 and 2 by strength (fewer if fewer won), excluding directions whose replicate failed.

- **Gate their `model_300.pt` too:** `rs_gate.sh <run>/model_300.pt analysis/rs/<C>/300 12 dc`. Score both
  checkpoints with `rs_score.py screen --cand <C>@300=analysis/rs/<C>/300 <C>=analysis/rs/<C>/500`, and keep
  the checkpoint with the larger strength that has no veto.
- **No WIN at all → F stays.** Go to section 10.

### 9.2 The full gate (CPU only, one job after another, overnight)

```bash
cat > scripts/rs/finals.txt <<EOF
F      submission/final_weights.pt
CTRL   $(cat analysis/rs/CTRL/run_dir.txt)/model_500.pt
<C1>   <run dir of finalist 1>/model_<300|500>.pt
<C2>   <run dir of finalist 2>/model_<300|500>.pt
EOF
systemd-run --user --unit=xt-rs-finals --same-dir --collect --setenv=PY="$PY" \
  bash scripts/rs/rs_finals.sh scripts/rs/finals.txt
```

**Per policy:**
- DC law: audit, speed probe, Terrain 36 seeds × 4 schedules = **144 paired runs**;
- official curve (`xt`): audit, speed probe, Terrain 12 seeds × 4 = 48 runs.

**Time:** about 4 × (2 × T_audit+probe + 192 × t_run). Take t_run (one Terrain run's share) from F's screen gate:
the Terrain wall time ÷ 48.

**Then:**

```bash
"$PY" scripts/rs/rs_score.py final --cand <C1>=analysis/rs/final/<C1> <C2>=analysis/rs/final/<C2> --out analysis/rs/final.md
```

### 9.3 Replace F only if every rule passes

| | Rule |
|---|---|
| R1 | Terrain falls on the 144 DC runs ≤ F's (the McNemar p-value against F is printed, paired by schedule and seed) |
| R2 | no audit check lost vs F under the DC law (any scenario) |
| R3 | no audit check lost vs F under the official curve (any scenario) |
| R4 | top speed ≥ 5.0 m/s and ≥ F − 0.1 m/s, at 0 and at 10 kg |
| R5 | governor trips/min ≤ F's |
| R6 | better than F on ≥ 2 of S1–S5 by more than 2n (n from the round-1 controls), worse on none |
| R7 | CoT ≤ 1.05 × F's (problem statement: low cost of transport) |
| R8 | no self-contact and no audit errors under either law |
| R9 | **your visual check:** the candidate and F side by side in Terrain.py, `cd ~/xterra_ultimate_test && $PY scripts/Terrain.py --model <ABS>/analysis/rs/final/<C>/export/final.pt --gamma 1.0`. This catches odd gaits the numbers miss |

- If two finalists pass, take the one with more R6 improvements, then the larger strength against F.
- **If no finalist passes all nine, F stays.** That is a valid outcome.
- Reported, not deciding: official-curve Terrain falls (48 runs), knee saturation from the speed probe.

---

## 10. Submission (step 11), Tue 1 Dec, before the evening freeze

### 10.1 If F stays

It is already in `submission/` from step 4. Make sure that commit is pushed.

### 10.2 If a finalist C replaces F

```bash
E=analysis/rs/final/<C>/export
cp $E/{final.pt,final_nogov.pt,final_weights.pt,deploy.yaml,agent.yaml} submission/
"$PY" scripts/export_final.py --check submission/final.pt
"$PY" scripts/deploy_audit.py --policy submission/final.pt --workers 1 --out analysis/rs/submission_check
sha256sum submission/*.pt submission/*.yaml
```

- **Check** that the audit total equals the finalist's `audit_dc` total.
- **Update `submission/MODEL_CARD.md`:**
  - training: warm start from B 500, task Ride, `XT_REWARD_SCALES` = the finalist's JSON, iteration 300 or 500;
  - the final-gate numbers;
  - the five hashes.
- **Commit** (when you decide) `submission/`, the hook (`deploy_env_cfg.py`), `tests/test_reward_scales.py`,
  `scripts/rs/` and this runbook. The problem statement requires the repo to reproduce the policy end to end. Push.

### 10.3 Freeze

No training and no change to `submission/` after the evening of 1 Dec.

---

## 11. Timeline

| When (IST) | GPU | CPU / you |
|---|---|---|
| **Sun 29 Nov, now → ~08:00** | smoke test (step 5) | steps 1–4; F gate (step 6); budget check; cut `round1.txt` if needed |
| **Sun 29 Nov ~08:00 → ~Sun night** | round 1 queue: 9 × (T_train + T_gate) ≈ 10–15 h at A4000 speed | glance at CTRL's gate (7.4) |
| **Sun night / Mon 30 Nov morning** | round 2 queue, 3 jobs, started right after scoring round 1 | score round 1 (`round1.md`); write `round2.txt` |
| **Mon 30 Nov, by 20:00** | idle | round 2 scored; finalists; their 300 gates |
| **Mon 30 Nov 20:00 → Tue 1 Dec 08:00** | idle | finals full gate (CPU, overnight) |
| **Tue 1 Dec 08:00–12:00** | — | `final.md`; your visual check; decision |
| **Tue 1 Dec 12:00 → evening** | — | step 11; push; **freeze** |
| **Wed 2 Dec** | — | fresh clone of the repo: `export_final.py --check submission/final.pt`, one audit of `submission/final.pt`, Terrain.py by eye |
| **Thu 3 Dec** | — | buffer; due |

**Hard cut-offs** (they protect the freeze; the freeze never moves):

| If | Then |
|---|---|
| round 1 not finished by Mon 30 Nov 08:00 | stop the queue after the current job; score what exists; skip round 2 |
| round 2 cannot start by Mon ~10:00 or finish by 20:00 | skip round 2 |
| finals not finished by Tue 1 Dec 12:00 | F stays |

---

## 12. Monitoring, stopping, and what to do when something fails

```bash
tail -f outputs/rs/queue.log                              # one line per event, with times
systemctl --user status xt-rs-round1                      # running / finished
journalctl --user -u xt-rs-round1 -f                      # the unit's own output
tail -f outputs/rs/train_<CAND>_a1.log                    # PPO progress (Iteration time, rewards)
systemctl --user stop xt-rs-round1                        # stops the queue AND its training (whole unit)
```

**Stopping and restarting** is safe at any point:
- a finished candidate (its `terrain_dc.json` exists) is skipped;
- a candidate whose training finished but whose gate did not is gated without retraining;
- a half-trained candidate is retrained from the start, in a new run directory.

To drop queued candidates: wait for a `gated` line in `queue.log`, stop the unit, delete the lines, start the
unit again.

| Symptom | Cause | Action |
|---|---|---|
| `STOP: … no [XT_REWARD_SCALES] line` | the patch is not applied in this checkout | step 3 again; restart the queue |
| `STOP: the export clamp is not 5.5 m/s …` | the checkpoint has no curriculum state, or another cap | do not use that run; check that the task is `…-Deploy-Ride`; report it |
| `training ended without model_500.pt` twice | crash (CUDA OOM, NaN, killed) | read `outputs/rs/train_<CAND>_a2.log`; OOM → `NUM_ENVS=2048` for **all** runs, which means restarting round 1 from CTRL. A one-off crash: rerun that line alone |
| `[NAN-GUARD]` lines in a training log | non-finite observations; those envs are reset as time-outs | harmless unless hundreds per iteration; then treat the candidate as failed |
| `GPU busy with another job, waiting` | someone else's process | never stop it; the queue waits |
| gate log: `~/xterra_ultimate_test/scripts/Terrain.py missing` | test repo not at that path | step 1 |
| `Terrain.py loaded … instead of …` (terrain_headless aborts) | Terrain.py fell back to its own model | check that the export path exists and is absolute; re-gate |
| audit scenario `ERROR` | rollout failure | re-gate that candidate: delete `analysis/rs/<C>/500/terrain_dc.json` and restart the queue |
| iterations slow down sharply | thermal throttling, or something else running | `nvidia-smi`; stop anything you started next to training |
| `pkill -f …` exits 144 | the pattern matched your own shell | stop units with `systemctl --user stop`; kill by PID only |

---

## 13. How this maps to the problem statement

| PS / review-meet requirement | Covered by |
|---|---|
| very fast forward velocity (main criterion) | V2, S4, R4. The 5.5 m/s cap is fixed here; reward tuning cannot pass the DC-law knee wall (run S) |
| low cost of transport; "cut unnecessary power use" | V5, R7 (new) |
| lateral and yaw tracking; yaw at speed | V1, S5, R2/R3 |
| no falls; 250 N × 0.1 s push | V3, R1; audit push scenarios use exactly 250 N × 0.1 s with the 10 kg payload at its corner offset |
| no self-collisions | V4, R8 |
| ≥ 10 kg payload, COM ±7 cm x/y, +14 cm z | audit scenarios use exactly these; V2/R4 at 10 kg |
| ~10 cm obstacles, uneven terrain | Terrain.py courses (S1–S3, falls) |
| smooth motion, no heavy leg use, derated motors | audit violation-fraction checks (joint speed, torque ≤ 75 %, target rate, joint acceleration, contact force); R2/R3 lose none |
| a policy-caused fall on hardware means no re-run | F is replaced only on 144 paired runs plus both motor laws plus your visual check |
| sim-to-real (official leg curve) | R3 plus the reported official-curve Terrain runs |

---

## 14. Known limits

1. **Reward tuning cannot raise top speed under the DC law.** The knee runs at 0.89–0.92 of no-load speed at
   5.5 m/s (run S pushed the knee harder and saturated more). Expect gains in trips, recovery and falls, not speed.
2. **The official-curve audit and Terrain runs brake with the DC law** (`scripts/_actuator.py`). The review notes
   say "for braking, flip the existing curve for now". So results under `xt` may be slightly optimistic. They are
   used for "no check lost" (R3) and reported, not as the main score.
3. **One seed per candidate.** The noise estimate rests on one control pair. That is why the floors exist, why
   the round-2 replicate is judged, and why nothing replaces F without 144 paired runs.
4. **Unmeasured on your machine until steps 5–6:** s/it, gate time, whether 4,096 envs fit, and whether the
   Terrain runs reproduce the old PC's falls bit for bit.
5. **The organisers' simulation motor law is still unknown.** The finals check both laws for exactly that reason.

---

## 15. What was verified before handing this over

**Run on the laptop (no mjlab there):**
- every path, flag, file and number above, read from `git show constrained_test:<file>`;
- `reward_scales.patch`: `git apply --check` succeeds on a clean copy of `constrained_test`; the patched file
  compiles;
- the grouping and scaling logic, executed against the 34 run-B weights with a stand-in dataclass:
  - every term in exactly one group;
  - each group scales only its own terms;
  - order is kept (`stumble_reflex` first);
  - `{}` changes nothing;
  - bad input raises;
  - the environment-variable path works;
- `rs_queue.sh`, `rs_gate.sh`, `rs_finals.sh`, driven end to end with stub trainer/export/audit/Terrain
  programs. Checked:
  - the order of steps;
  - the exact arguments each tool received;
  - skip on restart;
  - the retry and then skip after two failed trainings;
  - the clamp check;
  - `XT_ACT_LAW` for both laws;
- `rs_score.py`, run on the real baseline files in `handover/baselines/` (audit JSONs, Terrain JSONs) plus
  synthetic 50 Hz logs:
  - vetoes, win rule, finals rules and McNemar;
  - its governor numbers equal `handover/tools/gov_analysis.py` on the same logs (5.2 trips/min, 1.80 s,
    4.94 m/s);
- the expected F hashes, from the committed files.

**Not run, because this laptop has no training environment and no `~/xterra_ultimate_test`:**
- `tests/test_reward_scales.py` against the real mjlab classes (step 3 runs it);
- a real training step;
- a real gate.

Steps 3, 5 and 6 exist to prove those on the training machine before any candidate trains.

---

## Appendix A: every file in the kit, in full

The kit lives in `docs/fine_tuning_kit/`, laid out at the paths it is copied to. The listings below are generated
from those files, so they are identical to what was tested.

### `reward_scales.patch`

apply with `git apply` (step 3); adds the group table, `apply_reward_scales`, `reward_scales_from_env` and one call at the end of `dhav1w_deploy_ride_env_cfg()`.

```diff
--- a/xterra_loco/mjlab/tasks/velocity/config/dhav1w/deploy_env_cfg.py
+++ b/xterra_loco/mjlab/tasks/velocity/config/dhav1w/deploy_env_cfg.py
@@ -557,6 +557,61 @@
 RIDE_WEIGHT = float(__import__("os").environ.get("XT_RIDE_WEIGHT", "-2.462"))
 
 
+# --------------------------------------------------------------------------- #
+# Reward search (docs/FINE_TUNING_RUNBOOK.md): one multiplier per reward group.
+# XT_REWARD_SCALES=<file.json>, e.g. {"G3": 2.0}. Unset or {} = run B's weights exactly.
+# Tracking (anchor) and the constraint terms are never scaled. Every Ride term is in exactly one tuple.
+# --------------------------------------------------------------------------- #
+REWARD_GROUPS = {
+    "G1": ("lin_vel_z_l2", "ang_vel_xy_l2", "flat_orientation_l2", "upward", "nose_down_rate",
+           "ride_attitude_rate", "cg_circle", "cg_rate"),
+    "G2": ("joint_pos_penalty", "joint_deviation_hip", "joint_mirror", "stand_still"),
+    "G3": ("feet_air_time_step", "feet_air_time_variance", "diagonal_pair_gait", "stroke_headroom",
+           "stumble_reflex"),
+    "G4": ("joint_torques_l2", "joint_acc_l2", "joint_acc_wheel_l2", "joint_power", "action_rate_l2",
+           "smoothness_legs", "contact_forces"),
+}
+REWARD_ANCHOR = ("track_lin_vel_x_exp", "track_lin_vel_x_progress", "track_lin_vel_y_exp", "track_ang_vel_z_exp")
+REWARD_FIXED = ("base_height", "cg_outside", "joint_pos_limits", "soft_torque_limit", "undesired_contacts",
+                "self_clearance")
+_SCALES_SHOWN: set = set()
+
+
+def apply_reward_scales(rewards: dict, scales: dict) -> dict:
+    """Copy of ``rewards`` with every term of each named group multiplied by its factor (order kept)."""
+    out = dict(rewards)
+    for group, factor in scales.items():
+        if group not in REWARD_GROUPS:
+            raise ValueError(f"XT_REWARD_SCALES: unknown group {group!r}; allowed {sorted(REWARD_GROUPS)}")
+        factor = float(factor)
+        if not math.isfinite(factor) or factor <= 0.0:
+            raise ValueError(f"XT_REWARD_SCALES: factor for {group} must be finite and > 0, got {factor}")
+        for name in REWARD_GROUPS[group]:
+            if name not in out:
+                raise KeyError(f"XT_REWARD_SCALES: term {name!r} of {group} is not in this task's rewards")
+            out[name] = dataclasses.replace(out[name], weight=out[name].weight * factor)
+    return out
+
+
+def reward_scales_from_env(rewards: dict) -> dict:
+    """Apply XT_REWARD_SCALES (path to a JSON object) if it is set; print the resulting weights once."""
+    path = __import__("os").environ.get("XT_REWARD_SCALES", "").strip()
+    if not path:
+        return rewards
+    import json
+    with open(path) as f:
+        scales = json.load(f)
+    if not isinstance(scales, dict):
+        raise ValueError(f"XT_REWARD_SCALES: {path} must hold a JSON object such as {{\"G3\": 2.0}}")
+    out = apply_reward_scales(rewards, scales)
+    if path not in _SCALES_SHOWN:
+        _SCALES_SHOWN.add(path)
+        print(f"[XT_REWARD_SCALES] {path}: {scales}")
+        for name, term in out.items():
+            print(f"[XT_REWARD_SCALES]   {name:28s} {term.weight:+.6g}")
+    return out
+
+
 def dhav1w_deploy_ride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
     """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride`` (run B): run A plus the roll/pitch-rate excess penalty.
     Height already has a +-5 cm deadband (the suspension travel); leg-pose penalties are masked in stumble
@@ -573,6 +628,7 @@
         params={"deadband": RIDE_DEADBAND, "hold_s": 0.6, "sensor_name": "wheels_edge_contact",
                 "force_min": 30.0, "tilt_deg": 45.0})
     assert list(cfg.rewards)[0] == "stumble_reflex", "the ride gate reads this step's stumble windows"
+    cfg.rewards = reward_scales_from_env(cfg.rewards)
     return cfg
 
 
```

### `tests/test_reward_scales.py`

copy to `tests/` (step 3).

```python
"""XT_REWARD_SCALES group multipliers for the run-B reward search (docs/FINE_TUNING_RUNBOOK.md).

Run from the repo root with XT_REWARD_SCALES and XT_RIDE_WEIGHT unset:
    python -m unittest tests/test_reward_scales.py
"""
import json
import os
import tempfile
import unittest

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dec

# Run B's 34 weights (docs/FINE_TUNING_RUNBOOK.md section 2.3). A change here means the doc is stale.
RUN_B_WEIGHTS = {
    "stumble_reflex": 2.0, "track_lin_vel_x_exp": 2.0, "track_lin_vel_y_exp": 2.0, "track_ang_vel_z_exp": 3.0,
    "lin_vel_z_l2": -2.0, "ang_vel_xy_l2": -0.05, "flat_orientation_l2": -2.0, "upward": 1.0,
    "base_height": -100.0, "joint_torques_l2": -2.5e-5, "joint_acc_l2": -2.5e-7, "joint_acc_wheel_l2": -2.5e-9,
    "joint_pos_limits": -5.0, "joint_power": -2e-5, "soft_torque_limit": -5.0, "stand_still": -2.0,
    "joint_pos_penalty": -1.0, "joint_deviation_hip": -0.1, "joint_mirror": -0.05, "action_rate_l2": -0.01,
    "smoothness_legs": -0.01, "undesired_contacts": -1.0, "contact_forces": -1.5e-4, "feet_air_time_step": 1.0,
    "feet_air_time_variance": -1.0, "self_clearance": -1.0, "nose_down_rate": -0.4, "cg_circle": -1.0,
    "cg_rate": -1.0, "cg_outside": -10.0, "diagonal_pair_gait": 1.2, "stroke_headroom": 0.7,
    "track_lin_vel_x_progress": 2.0, "ride_attitude_rate": -2.462,
}


class RewardScalesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert "XT_RIDE_WEIGHT" not in os.environ, "unset XT_RIDE_WEIGHT before running this test"
        os.environ.pop("XT_REWARD_SCALES", None)
        cls.base = dec.dhav1w_deploy_ride_env_cfg().rewards

    def test_run_b_weights_and_order(self):
        self.assertEqual(list(self.base)[0], "stumble_reflex")
        self.assertEqual({k: v.weight for k, v in self.base.items()}, RUN_B_WEIGHTS)

    def test_partition_covers_every_term_once(self):
        grouped = [n for g in dec.REWARD_GROUPS.values() for n in g]
        everything = grouped + list(dec.REWARD_ANCHOR) + list(dec.REWARD_FIXED)
        self.assertEqual(len(everything), len(set(everything)))
        self.assertEqual(sorted(everything), sorted(self.base))

    def test_each_group_scales_only_its_terms(self):
        for group, members in dec.REWARD_GROUPS.items():
            for factor in (0.5, 2.0):
                out = dec.apply_reward_scales(self.base, {group: factor})
                self.assertEqual(list(out), list(self.base))
                for name, term in self.base.items():
                    want = term.weight * (factor if name in members else 1.0)
                    self.assertEqual(out[name].weight, want, (group, factor, name))
                    self.assertIs(out[name].func, term.func)
                    self.assertEqual(out[name].params, term.params)
        self.assertEqual(self.base["stumble_reflex"].weight, 2.0)  # the input dict is not modified

    def test_empty_scales_are_identity(self):
        out = dec.apply_reward_scales(self.base, {})
        self.assertEqual({k: v.weight for k, v in out.items()}, RUN_B_WEIGHTS)

    def test_bad_scales_raise(self):
        for bad in ({"G9": 2.0}, {"G1": 0.0}, {"G1": -1.0}, {"G1": float("nan")}, {"joint_power": 0.5}):
            with self.assertRaises((ValueError, KeyError)):
                dec.apply_reward_scales(self.base, bad)

    def test_env_var_reaches_the_task_config(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"G3": 2.0}, f)
        os.environ["XT_REWARD_SCALES"] = f.name
        try:
            rewards = dec.dhav1w_deploy_ride_env_cfg().rewards
        finally:
            os.environ.pop("XT_REWARD_SCALES", None)
            os.unlink(f.name)
        self.assertEqual(list(rewards)[0], "stumble_reflex")
        self.assertEqual(rewards["stumble_reflex"].weight, 4.0)
        self.assertEqual(rewards["stroke_headroom"].weight, 1.4)
        self.assertEqual(rewards["track_lin_vel_x_exp"].weight, 2.0)
        self.assertEqual(rewards["base_height"].weight, -100.0)


if __name__ == "__main__":
    unittest.main()
```

### `scripts/rs/rs_queue.sh`

train → gate, one candidate at a time (section 6).

```bash
#!/usr/bin/env bash
# Train, then gate, each reward-search candidate in turn on ONE GPU (docs/FINE_TUNING_RUNBOOK.md, section 6).
# Training runs alone; its gate runs after it, never alongside.
# usage: scripts/rs/rs_queue.sh JOBFILE
#   JOBFILE lines: CAND SCALES_JSON SEED      (blank lines and lines starting with # are skipped)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${PY:?set PY to the python of the dhav environment}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-501}"     # iterations 0..500 -> model_500.pt (section 4.4 confirms this on your machine)
LAST="${LAST:-500}"
SEEDS="${SEEDS:-12}"
ROOT=logs/him_rsl_rl/mjlab/deploy/dhav1w
# run B's PPO and reward settings: none of the run C / G overrides may leak in
unset XT_WARM_STD_SCALE XT_ENTROPY_COEF XT_RIDE_WEIGHT XT_GOV XT_SMOOTH_RATE_W XT_SMOOTH_ACC_W XT_LEG_POWER_W \
      XT_HEAVE_W XTERRA_LOG_BUCKET XT_REWARD_SCALES
mkdir -p outputs/rs analysis/rs
QLOG=outputs/rs/queue.log
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }

mapfile -t JOBS < "$1"     # read the whole list first: the trainer must not eat the job file from stdin
for line in "${JOBS[@]}"; do
  read -r CAND SCALES SEED _ <<< "$line"
  [[ -z "${CAND:-}" || "$CAND" == \#* ]] && continue
  OUTC="analysis/rs/$CAND"
  if [[ -f "$OUTC/$LAST/terrain_dc.json" ]]; then log "$CAND: already gated, skipped"; continue; fi
  [[ -f "$SCALES" && -n "${SEED:-}" ]] || { log "$CAND: bad job line '$line'"; continue; }
  mkdir -p "$OUTC"
  cp "$SCALES" "$OUTC/scales.json"
  D=$(ls -td "$ROOT"/*_rs_"$CAND" 2>/dev/null | head -n 1)
  if [[ -z "$D" || ! -f "$D/model_$LAST.pt" ]]; then
    for attempt in 1 2; do
      while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; do
        log "$CAND: GPU busy with another job, waiting 5 min"; sleep 300
      done
      TLOG="outputs/rs/train_${CAND}_a$attempt.log"
      log "$CAND: train attempt $attempt, scales $SCALES = $(tr -d '\n' < "$SCALES"), seed $SEED, $NUM_ENVS envs"
      XT_REWARD_SCALES="$REPO/$SCALES" TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride NUM_ENVS="$NUM_ENVS" \
        MAX_ITER="$MAX_ITER" EXPERIMENT=mjlab/dhav1w/deploy RUN_NAME="rs_$CAND" DEVICE=cuda:0 FOREGROUND=1 PY="$PY" \
        scripts/train_hs_dhav1w.sh --warm_start submission/final_weights.pt --seed "$SEED" < /dev/null > "$TLOG" 2>&1
      if ! grep -q "^\[XT_REWARD_SCALES\] " "$TLOG"; then
        log "STOP: $TLOG has no [XT_REWARD_SCALES] line. The reward hook is missing; nothing else is trained."
        exit 4
      fi
      if ! grep -q "warm start: actor + critic transferred" "$TLOG"; then
        log "STOP: $TLOG shows no warm start from submission/final_weights.pt"
        exit 4
      fi
      D=$(ls -td "$ROOT"/*_rs_"$CAND" 2>/dev/null | head -n 1)
      [[ -n "$D" && -f "$D/model_$LAST.pt" ]] && break
      log "$CAND: training ended without model_$LAST.pt (see $TLOG)"
    done
    [[ -n "$D" && -f "$D/model_$LAST.pt" ]] || { log "$CAND: FAILED twice, skipped"; continue; }
  fi
  echo "$D" > "$OUTC/run_dir.txt"
  log "$CAND: gate model_$LAST ($D)"
  if scripts/rs/rs_gate.sh "$D/model_$LAST.pt" "$OUTC/$LAST" "$SEEDS" dc > "$OUTC/gate_$LAST.log" 2>&1; then
    log "$CAND: gated ($(grep -o 'done in [0-9]* min' "$OUTC/gate_$LAST.log"))"
  else
    log "$CAND: gate FAILED, see $OUTC/gate_$LAST.log"
  fi
done
log "queue $1 finished"
```

### `scripts/rs/rs_gate.sh`

export, audit, speed probe, headless Terrain.py for one checkpoint (sections 5–6).

```bash
#!/usr/bin/env bash
# Gate one checkpoint for the reward search (docs/FINE_TUNING_RUNBOOK.md, section 5).
#   export (clamp from the checkpoint = 5.5, lat-acc 2.943, governor hold 0.6)
#   -> deploy_audit (serial, no scene_flat race) -> speed_probe -> headless Terrain.py
# usage: scripts/rs/rs_gate.sh CHECKPOINT OUT_DIR SEEDS [dc|xt]
#   dc = training DC-motor law (default), xt = the organisers' official leg curve (test-only model)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${PY:?set PY to the python of the dhav environment, e.g. export PY=\$HOME/miniconda3/envs/dhav/bin/python}"
CK="$1"; OUT="$2"; SEEDS="$3"; LAW="${4:-dc}"
WORKERS="${WORKERS:-12}"
SCEN=(cruise55 stopgo steer4 low2)
case "$LAW" in
  dc) AM=auto ;;
  xt) AM=xterra2026 ;;
  *) echo "[gate] LAW must be dc or xt, got $LAW"; exit 2 ;;
esac
[[ -f "$CK" ]] || { echo "[gate] no checkpoint $CK"; exit 2; }
[[ -f "$HOME/xterra_ultimate_test/scripts/Terrain.py" ]] || { echo "[gate] ~/xterra_ultimate_test/scripts/Terrain.py missing"; exit 2; }
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
OUT_ABS="$(cd "$OUT" && pwd)"
t0=$(date +%s)

if [[ ! -f "$OUT/export/final.pt" ]]; then
  echo "[gate] export $CK"
  "$PY" scripts/export_deploy.py "$CK" --out "$OUT/export" --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5 \
    > "$OUT/export.log" 2>&1
fi
grep "forward clamp" "$OUT/export.log"
if ! grep -q "forward clamp 5.5 m/s (checkpoint curriculum cap: 5.5)" "$OUT/export.log"; then
  echo "[gate] STOP: the export clamp is not 5.5 m/s from the checkpoint's own curriculum state"
  exit 3
fi

echo "[gate] audit, law=$LAW"
"$PY" scripts/deploy_audit.py --policy "$OUT/export/final.pt" --workers 1 --out "$OUT/audit_$LAW" \
  --actuator-model "$AM" > "$OUT/audit_$LAW.log" 2>&1
tail -n 1 "$OUT/audit_$LAW.log"

echo "[gate] speed probe, law=$LAW"
"$PY" handover/tools/speed_probe.py "$OUT/export/final_nogov.pt" --cmds 4 5 5.5 --payloads 0 10 \
  --workers 6 --out "$OUT/speedprobe_$LAW.json" --actuator-model "$AM" > "$OUT/speedprobe_$LAW.log" 2>&1

echo "[gate] headless Terrain.py, law=$LAW, ${SEEDS} seeds x ${#SCEN[@]} schedules, $WORKERS workers"
XT_ACT_LAW="$AM" "$PY" handover/tools/terrain_headless.py --models "$OUT/export/final.pt" --scen "${SCEN[@]}" \
  --seeds "$SEEDS" --seed0 200 --workers "$WORKERS" --out "$OUT/terrain_$LAW.json" --save-logs "$OUT/logs_$LAW" \
  > "$OUT/terrain_$LAW.log" 2>&1
grep -s5a "^== " "$OUT/terrain_$LAW.log" || true

echo "[gate] done in $(( ($(date +%s) - t0) / 60 )) min"
echo "TERRAIN: cd ~/xterra_ultimate_test && $PY scripts/Terrain.py --model $OUT_ABS/export/final.pt --gamma 1.0"
```

### `scripts/rs/rs_finals.sh`

full gate under both motor laws (section 9).

```bash
#!/usr/bin/env bash
# Full gate for the finalists, F and CTRL (docs/FINE_TUNING_RUNBOOK.md, section 9): CPU only.
#   DC law: audit + speed probe + Terrain 36 seeds x 4 schedules (144 runs)
#   official curve: audit + speed probe + Terrain 12 seeds x 4 schedules (48 runs)
# usage: scripts/rs/rs_finals.sh JOBFILE      JOBFILE lines: NAME CHECKPOINT
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${PY:?set PY to the python of the dhav environment}"
mkdir -p outputs/rs analysis/rs/final
QLOG=outputs/rs/queue.log
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }
mapfile -t JOBS < "$1"
for line in "${JOBS[@]}"; do
  read -r NAME CK _ <<< "$line"
  [[ -z "${NAME:-}" || "$NAME" == \#* ]] && continue
  O="analysis/rs/final/$NAME"
  for spec in "36 dc" "12 xt"; do
    read -r N LAW <<< "$spec"
    if [[ -f "$O/terrain_$LAW.json" ]]; then log "final $NAME $LAW: done before, skipped"; continue; fi
    log "final $NAME: $LAW gate ($N seeds) of $CK"
    scripts/rs/rs_gate.sh "$CK" "$O" "$N" "$LAW" > "$O.$LAW.log" 2>&1 \
      && log "final $NAME $LAW: $(grep -o 'done in [0-9]* min' "$O.$LAW.log")" \
      || log "final $NAME $LAW: FAILED, see $O.$LAW.log"
  done
done
log "finals $1 finished"
```

### `scripts/rs/rs_score.py`

scorecards for the screen and the finals (sections 7–9).

```python
#!/usr/bin/env python3
"""Scorecard for the run-B reward search (docs/FINE_TUNING_RUNBOOK.md, sections 7 and 9).

  screen: every analysis/rs/<CAND>/<N>/ gate against CTRL and F (vetoes V1-V5, scores S1-S5, verdict)
      python scripts/rs/rs_score.py screen [--n 500] [--cand NAME=DIR ...] [--out analysis/rs/round1.md]
  final:  finalists against F on the full gate (paired falls, both motor laws, replacement rules R1-R7)
      python scripts/rs/rs_score.py final --cand NAME=analysis/rs/final/NAME ...

Reads only files written by scripts/rs/rs_gate.sh: audit_<law>/audit.json, terrain_<law>.json,
logs_<law>/*__cruise55__*.npy. Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

RS = Path("analysis/rs")
STAND_ETC = ("yaw_", "lat_", "push_", "stand_")          # V1: yaw, sideways, push, stand scenarios
TURN = ("turn_3mps_0.8", "yaw_+1_mu0.4", "yaw_+1_mu1", "yaw_+1_mu1.6", "yaw_-1_mu1.6")
COT = ("fwd_3mps", "fwd_4mps", "fwd_5mps", "top_speed_0kg")
# key, label, sign (+1 = higher is better), noise floor
SCORES = (("trips", "S1 governor trips/min, cruise55", -1, 0.5),
          ("v_cruise", "S2 mean speed, cruise55 (m/s)", +1, 0.05),
          ("back", "S3 back to speed after a trip, median (s)", -1, 0.1),
          ("top", "S4 flat top speed, mean of 0/10 kg (m/s)", +1, 0.05),
          ("turn", "S5 yaw/turn tracking error (relative)", -1, 0.02))


def _mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def gov_metrics(files):
    """Governor trips per minute, median time back to speed, mean speed (same rules as handover/tools/gov_analysis.py)."""
    trips, backs, vmeans, total_t = 0, [], [], 0.0
    for f in files:
        L = np.load(f)
        t, vf, cap = L[:, 0], L[:, 4], L[:, 11]
        m = t > 3.0
        if m.sum() < 2:
            continue
        capped = cap < 5.49
        on = np.where(capped[1:] & ~capped[:-1])[0] + 1
        on = on[t[on] > 3.0]
        total_t += t[m][-1] - t[m][0]
        vmeans.append(float(vf[m].mean()))
        for i in on:
            pre = vf[max(0, i - 25):i].mean()
            j = i
            while j < len(t) and capped[j]:
                j += 1
            k = i
            while k < len(t) and vf[k] < min(pre, 5.0) - 0.3:
                k += 1
            k = max(k, j)
            trips += 1
            if k < len(t):
                backs.append(float(t[k] - t[i]))
    return {"trips": trips / (total_t / 60.0) if total_t > 0 else float("nan"),
            "back": float(np.median(backs)) if backs else float("nan"),
            "v_cruise": _mean(vmeans), "n_logs": len(files)}


def gate(d: Path, law: str = "dc") -> dict:
    a = json.loads((d / f"audit_{law}" / "audit.json").read_text())
    R = a["results"]
    checks = {(c["scenario"], c["rule"]): bool(c["pass"]) for c in a["checks"]}
    T = json.loads((d / f"terrain_{law}.json").read_text())
    g = {
        "dir": str(d), "checks": checks, "n_pass": sum(checks.values()), "n_checks": len(checks),
        "audit_errors": sorted(a.get("errors", {})),
        "top0": float(R.get("top_speed_0kg", {}).get("top_speed_mps") or 0.0),
        "top10": float(R.get("top_speed_10kg", {}).get("top_speed_mps") or 0.0),
        "turn": _mean([R[s].get("track_err_rel", {}).get("wz") for s in TURN if s in R]),
        "cot": _mean([R[s].get("cot_mech") for s in COT if s in R]),
        "self_contact": any(not c["pass"] for c in a["checks"] if c["rule"] == "no self-contact"),
        "fell": {(o["scen"], int(o["seed"])): bool(o["fell"]) for o in T},
    }
    g["top"] = (g["top0"] + g["top10"]) / 2.0
    g["falls"] = sum(g["fell"].values())
    g["falls_by"] = dict(Counter(s for (s, _), f in g["fell"].items() if f))
    g["runs"] = len(g["fell"])
    g.update(gov_metrics(sorted((d / f"logs_{law}").glob("*__cruise55__*.npy"))))
    return g


def noise(c1: dict, c2: dict) -> dict:
    n = {k: max(floor, abs(c1[k] - c2[k])) for k, _, _, floor in SCORES}
    n["cot"] = max(0.01, abs(c1["cot"] - c2["cot"]))
    return n


def lost(ref: dict, g: dict, prefixes=None):
    return [k for k, ok in ref["checks"].items()
            if ok and not g["checks"].get(k, False) and (prefixes is None or k[0].startswith(prefixes))]


def compare(g: dict, ref: dict, n: dict) -> dict:
    """Score deltas against ref in noise units (+ = better)."""
    out, up, down, strength = {}, [], [], 0.0
    for k, _, sign, _ in SCORES:
        d = sign * (g[k] - ref[k])
        out[k] = d
        if d != d:
            continue
        strength += d / n[k]
        if d > 2 * n[k]:
            up.append(k)
        elif d < -2 * n[k]:
            down.append(k)
    return {"delta": out, "better": up, "worse": down, "strength": strength}


def mcnemar(f_ref: dict, f_c: dict):
    """Exact two-sided McNemar on paired falls (same schedule and seed)."""
    keys = sorted(set(f_ref) & set(f_c))
    b = sum(1 for k in keys if f_ref[k] and not f_c[k])   # F fell, candidate did not
    c = sum(1 for k in keys if f_c[k] and not f_ref[k])   # candidate fell, F did not
    nn = b + c
    p = 1.0 if nn == 0 else min(1.0, 2.0 * sum(math.comb(nn, i) for i in range(min(b, c) + 1)) / 2 ** nn)
    return b, c, p, len(keys)


def fmt(x, nd=2):
    return "nan" if x is None or x != x else f"{x:.{nd}f}"


def row(name, g):
    return (f"| {name} | {g['n_pass']}/{g['n_checks']} | {g['falls']}/{g['runs']} | {fmt(g['trips'])} | {fmt(g['v_cruise'])} | "
            f"{fmt(g['back'])} | {fmt(g['top0'])}/{fmt(g['top10'])} | {fmt(g['turn'], 3)} | {fmt(g['cot'], 3)} |")


HEAD = ("| policy | audit | falls | S1 trips/min | S2 v cruise55 | S3 back (s) | S4 top 0/10 kg | S5 turn err | CoT |\n"
        "|---|---|---|---|---|---|---|---|---|")


def parse_cands(items):
    out = {}
    for it in items or []:
        name, _, d = it.partition("=")
        out[name] = Path(d)
    return out


def screen(a):
    F = gate(RS / "F" / "screen")
    C1 = gate(RS / "CTRL" / str(a.n))
    C2 = gate(RS / "CTRL2" / str(a.n))
    n = noise(C1, C2)
    cands = parse_cands(a.cand)
    if not a.cand:
        for d in sorted(RS.glob(f"*/{a.n}")):
            if d.parent.name not in ("F", "CTRL", "CTRL2", "final") and (d / "terrain_dc.json").exists():
                cands[d.parent.name] = d
    L = [f"# Reward search scorecard (checkpoint {a.n})", "", HEAD, row("F", F), row("CTRL", C1), row("CTRL2", C2)]
    G = {}
    for name, d in cands.items():
        G[name] = gate(d)
        L.append(row(name, G[name]))
    L += ["", "Noise n = |CTRL - CTRL2| with floors: " + ", ".join(f"{k} {n[k]:.3f}" for k in [s[0] for s in SCORES] + ["cot"]), ""]
    ctrl_lost = lost(F, C1)
    ctrl_bad = C1["falls"] >= F["falls"] + 4 or bool(ctrl_lost)
    L.append(f"CTRL vs F: falls {C1['falls']} vs {F['falls']}, audit checks lost {len(ctrl_lost)} -> "
             + ("CTRL CLEARLY WORSE THAN F: gate model_300 of every run (section 7.4)" if ctrl_bad else "OK"))
    L += ["", "| candidate | vetoes | better (>2n) | worse (>2n) | strength | verdict |", "|---|---|---|---|---|---|"]
    res = {}
    for name, g in G.items():
        v = []
        l1 = lost(F, g, STAND_ETC)
        if l1:
            v.append("V1 lost " + "; ".join(f"{s}:{r}" for s, r in l1))
        if g["top0"] < 5.0 or g["top10"] < 5.0:
            v.append(f"V2 top speed {g['top0']:.2f}/{g['top10']:.2f} < 5.0")
        if g["falls"] >= C1["falls"] + 4:
            v.append(f"V3 falls {g['falls']} >= CTRL {C1['falls']} + 4")
        if g["self_contact"]:
            v.append("V4 self-contact")
        if g["cot"] - C1["cot"] > max(0.05 * C1["cot"], 2 * n["cot"]):
            v.append(f"V5 CoT {g['cot']:.3f} vs CTRL {C1['cot']:.3f}")
        if g["audit_errors"]:
            v.append("audit errors " + ",".join(g["audit_errors"]))
        cmp_ = compare(g, C1, n)
        win = not v and len(cmp_["better"]) >= 2 and not cmp_["worse"]
        verdict = "WIN" if win else ("VETO" if v else "no win")
        res[name] = {"vetoes": v, **cmp_, "verdict": verdict, "falls": g["falls"]}
        L.append(f"| {name} | {'; '.join(v) or '-'} | {', '.join(cmp_['better']) or '-'} | {', '.join(cmp_['worse']) or '-'} | "
                 f"{cmp_['strength']:+.1f} | **{verdict}** |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
        Path(a.out).with_suffix(".json").write_text(json.dumps({"noise": n, "results": res}, indent=1))


def final(a):
    F = gate(RS / "final" / "F")
    Fx = gate(RS / "final" / "F", "xt")
    n = noise(gate(RS / "CTRL" / "500"), gate(RS / "CTRL2" / "500"))
    L = ["# Final selection", "", HEAD, row("F (DC)", F), row("F (official)", Fx)]
    out = {}
    for name, d in parse_cands(a.cand).items():
        g, gx = gate(d), gate(d, "xt")
        L += [row(f"{name} (DC)", g), row(f"{name} (official)", gx)]
        b, c, p, npair = mcnemar(F["fell"], g["fell"])
        cmp_ = compare(g, F, n)
        lost_dc, lost_xt = lost(F, g), lost(Fx, gx)
        rules = {
            "R1 falls <= F (DC, 144 paired)": g["falls"] <= F["falls"],
            "R2 no audit check lost vs F, DC law": not lost_dc,
            "R3 no audit check lost vs F, official curve": not lost_xt,
            "R4 top speed >= 5.0 and >= F - 0.1 (0 and 10 kg)": min(g["top0"], g["top10"]) >= 5.0
                and g["top0"] >= F["top0"] - 0.1 and g["top10"] >= F["top10"] - 0.1,
            "R5 trips/min <= F": g["trips"] <= F["trips"],
            "R6 better than F on >= 2 of S1-S5 beyond 2n, worse on none": len(cmp_["better"]) >= 2 and not cmp_["worse"],
            "R7 CoT <= 1.05 x F (PS: low cost of transport)": g["cot"] <= 1.05 * F["cot"],
            "R8 no self-contact, no audit errors": not g["self_contact"] and not gx["self_contact"]
                and not g["audit_errors"] and not gx["audit_errors"],
        }
        out[name] = {"rules": rules, "mcnemar": {"F_only": b, "cand_only": c, "p": p, "pairs": npair},
                     "lost_dc": lost_dc, "lost_xt": lost_xt, **cmp_}
        L += ["", f"## {name}", f"Paired falls vs F on {npair} runs: F fell alone {b}, {name} fell alone {c}, McNemar p = {p:.3f}",
              f"Official-curve Terrain (reported only): falls {gx['falls']}/{gx['runs']} vs F {Fx['falls']}/{Fx['runs']}"]
        for k, ok in rules.items():
            L.append(f"- {'PASS' if ok else 'FAIL'}  {k}")
        if lost_dc or lost_xt:
            L.append("- lost checks: " + "; ".join(f"{s}:{r}" for s, r in lost_dc + lost_xt))
        L.append(f"- **{'ELIGIBLE to replace F (after your visual check)' if all(rules.values()) else 'F STAYS'}**")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
        Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("screen", "final"))
    ap.add_argument("--n", type=int, default=500, help="checkpoint iteration for screen mode")
    ap.add_argument("--cand", nargs="*", help="NAME=DIR, overrides auto-discovery")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    screen(a) if a.mode == "screen" else final(a)


if __name__ == "__main__":
    main()
```

### `scripts/rs/round1.txt`

the round-1 job list in priority order (section 6).

```text
# Round 1 (docs/FINE_TUNING_RUNBOOK.md, section 6). One line = one 500-iteration fine-tune from B 500, then its gate.
# Priority order: if the time budget (section 4.5) says not everything fits, delete lines from the BOTTOM.
# CAND  SCALES                          SEED
CTRL    scripts/rs/scales/CTRL.json     1
CTRL2   scripts/rs/scales/CTRL.json     2
R1-5    scripts/rs/scales/G3x2.json     1
R1-1    scripts/rs/scales/G1x2.json     1
R1-6    scripts/rs/scales/G3x0.5.json   1
R1-2    scripts/rs/scales/G1x0.5.json   1
R1-7    scripts/rs/scales/G4x0.5.json   1
R1-3    scripts/rs/scales/G2x2.json     1
R1-4    scripts/rs/scales/G2x0.5.json   1
```

### `scripts/rs/scales/*.json`

| File | Content | Used by |
|---|---|---|
| `CTRL.json` | `{}` | CTRL (seed 1), CTRL2 (seed 2) |
| `G1x2.json` | `{"G1": 2.0}` | R1-1 |
| `G1x0.5.json` | `{"G1": 0.5}` | R1-2 |
| `G2x2.json` | `{"G2": 2.0}` | R1-3 |
| `G2x0.5.json` | `{"G2": 0.5}` | R1-4 |
| `G3x2.json` | `{"G3": 2.0}` | R1-5 and the smoke test |
| `G3x0.5.json` | `{"G3": 0.5}` | R1-6 |
| `G4x0.5.json` | `{"G4": 0.5}` | R1-7 |

---

## Appendix B: corrections to `docs/REWARD_TUNING_PLAN.md`

| Old plan said | Code / fact | Consequence here |
|---|---|---|
| "the warm start loads B 500's curriculum state, so the speed cap stays where B left it" (step 3b); HANDOVER: warm start = "actor, critic, optimizer, curriculum state" | the **file** holds all of that, but `--warm_start` loads **actor + critic only**; optimizer, iteration counter and curriculum start fresh (`runner.py`, `_WARM_START_LOAD_CFG`) | harmless for Ride (fixed −1.5…5.5 m/s range, terrain restarts at row 0 in every run); the export's clamp check (D13) guards it |
| 4 GPUs, waves of 3–4 trainings, gates queued on the CPU next to training | one GPU; your rule that training runs alone | strictly serial queue: train → gate → next (D10) |
| finals include `impact_response.py` | it lives in `analysis/audit/suspension/` on the old PC; `analysis/` is git-ignored, so it is not in the repo | dropped; governor trips per minute (S1) measure the same failure |
| copy `handover/tools/*` to `outputs/runc/` and fix hard-coded paths | `speed_probe.py` and `terrain_headless.py` find the repo as `parents[2]`, which is the same from `handover/tools/`; only `gate_watch_s.sh` / `run_s_watchdog.sh` hard-code `/home/robotics`, and they are not used | tools run in place |
| screen schedules `cruise55 stopgo steer4 full9` | with a 5.5 m/s clamp the policy sees the same command in `full9` as in `cruise55` | `full9` replaced by `low2`, the regime of B's falls (D15) |
| `deploy_audit.py --workers 6` | the audit has a scene-file race between its own workers (HANDOVER §2; gate 2500 showed 261/284) | `--workers 1`, ~2–4 min (D14) |
| step 5 correlation analysis before round 1 | it could only change the groups after the schedule is fixed | dropped (D22) |
| vetoes V1–V4 and replacement rules without cost of transport | COT is the PS's second criterion | V5 and R7 added |
| "effort ×2 not tested again" because runs C/C2 showed more effort penalty hurt | run C added new hinge terms (leg rate/acc/power + heave), not a ×2 of G4 | still not tested: run C is the closest evidence, and a slot is worth more for the controls and the round-2 replicate |
