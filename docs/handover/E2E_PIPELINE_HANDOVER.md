# Handover: end-to-end from-scratch training pipeline (branch `scratch_run`), 2026-11-29

> **Live run state, incidents, decisions and next steps:** see [`e2e_live/README.md`](e2e_live/README.md) (2026-11-29 20:55). That folder is newer than this file.

For the agent who continues this work. Read all of it before touching anything. It covers the whole conversation:
- the analysis of the earlier lineage;
- the user's decisions;
- every code change;
- every test and result;
- what is running right now;
- exactly what is left.

Repository: `/home/team8914/interiit/xterra_high_speed_challenge`. Python: `/home/team8914/miniconda3/envs/dhav/bin/python` (written `$PY` below). Organisers' evaluation repo (read-only, never modify): `~/interiit/xterra_ultimate_test`.

---

## 0. TL;DR

> **UPDATE 2026-11-29 11:04 IST: THE FULL RUN IS LIVE.**
> - **Unit:** `xt-e2e` (`train/launch.sh`, now with `Restart=on-failure`).
> - **Progress:** S0 at 2.0 s/iteration (S0 ETA ~5 h); total ~26–30 h with gates.
> - **Where to look:** `logs/pipeline/pipeline.log`, `python train/run_pipeline.py status`.
> - **Dry run:** passed S0–S5 end to end. It found and fixed an S6 tag bug (`base_stage()`, test added; 113 tests pass). It was then stopped so the real run could start.
> - **Not yet exercised end to end:** `final()` and `evaluate_final()`. Test them CPU-light on the dry state (`<scratchpad>/dry/pipe`, S0–S5 done) with ≤ 2 workers while the real run gates use 12. Do this well before the real run reaches S6 (~25 h in).

> **UPDATE 2026-11-29 11:20:**
> - **Old TensorBoards stopped** (`xt-doomsday-tb`, `xt-hwcurve-tb`, `xt-eval-tb`).
> - **New TensorBoard:** `xt-e2e-tb` on :6006 (logdir `logs/tensorboard`), fed by `xt-e2e-tbsync` (`train/eval/tb_sync.py --loop 120`). It shows one continuous run and one chart per curve (CUSTOM SCALARS tab). Gate curves appear after each gate.
> - **Dry final test found two more bugs, now fixed:**
>   1. `freeze()` did not copy `params/`, so exports of selected checkpoints failed and Terrain.py fell back to the organisers' policy.
>   2. `STATE_PATH` was static: a test redirecting `PIPE` wrote into the live `state.json`. It was overwritten back within 60 s by the live orchestrator; `state_path()` is now dynamic.
> - **Dry final rerun `xt-e2e-dryfinal2` PASSED end to end (11:30):** fresh-seed decision vs best_s2, export of `final.pt` / `deploy.yaml` / `submission/` (incl. MODEL_CARD, agent.yaml, final_weights), audit under both laws, speed probe, latency sweep 0/20/40/60 ms, starter eval and EVALUATION.md. Every orchestrator path is now exercised. 114 tests pass.
> - TensorBoard shows only the `IMPORTANT` curves (`train/eval/tb_sync.py`); NaN points are skipped (e.g. band_x_rel_err before the cap reaches 3.44).

> **UPDATE 2026-11-29 17:22: S1 FALSE-ALARM RECOVERY.**
> - S0 ended at 6000 (16:03), selected model_6000 (53/288 falls on 96 seeds; gate 1500 excluded for self-contact).
> - **What went wrong:** S1 started 16:23. The collapse detector stopped it twice (16:38, 17:00) on the expected value-loss rise when the -250 fall penalty appears (value loss spikes in windows with a fall; falls stayed ~0.01-0.06 per window, reward ~90). The orchestrator then selected S1 iteration 500 with the cap at only 4.19 and started S2.
> - **Fix:** `hard_failure` now compares the recent MEDIAN value loss with the stage median and requires real degradation (falls >= 2x AND +0.05 per window, or reward < 50 % of peak). Replayed on the S0 and S1 data it no longer fires.
> - **Undone:** S1 selection, S1 freeze and S2 are archived in `logs/pipeline/_aborted_20261129_S1_false_alarm/`; the S2 run dir is renamed `*_ABORTED-premature-S2`. S1 resumed 17:20 from model_900 (cap 4.19, terrain 5.88) toward its min 5000.
> - **Watch:** S1 falls rose 0.009 -> 0.058 per window near iteration 1000 as the cap passed 4 m/s.
> - Branch `fine_tuning` (the same commit as scratch_run) is now pushed with upstream.

> **UPDATE 2026-11-29 ~15:20 (user-approved): S0 exit rule.**
> - S0's early exit checks only forward and sideways ranges (`exit_axes: [lin_vel_x, lin_vel_y]` in configs/pipeline.yaml). Yaw never widens in S0 and is fixed at +-1.5 from S1, so S0 now ends at its `min` 6000 instead of the 9000 cap.
> - **Provenance:** every stage (re)start writes `logs/pipeline/<stage>/provenance/<time>/`: pipeline.yaml, git HEAD + status, and `code_snapshot.tar.gz` of xterra_loco / scripts / train / configs / runners / tests.
> - 118 tests pass.

> **UPDATE 2026-11-29 15:00: SYSTEM CRASH AND RECOVERY.**
> - **Crash:** 13:20 IST. Kernel soft lockups across CPUs (smp_call_function_many_cond) right after an iwlwifi "Hardware restart"; hard reset. The machine came back at 14:45 on kernel 7.0.0-44.
> - **Lost:** about 40 iterations (last checkpoint `model_3900.pt`, 13:18:52, verified intact) and about 1.5 h of downtime.
> - **`logs/pipeline/state.json` was zero-filled** (rename reached disk before data). It was rebuilt from run dirs, `gates/*/gate.json` and `pipeline.log`; the corrupt file is kept as `state.json.corrupt_20261129_crash`. `save_state` now fsyncs and keeps `state.json.bak`; `load_state` falls back to it.
> - **Services are now PERSISTENT user units:** `~/.config/systemd/user/xt-e2e{,-tbsync,-tb}.service`, enabled at boot (linger on), installed by `train/launch.sh`. After a reboot they start by themselves and the pipeline resumes from the last checkpoint. `run` exits immediately once `final` has run.
> - **Training resumed** from 3900 at 14:51 (run dir `*_e2e_S0_r3`), curriculum and terrain (5.79) restored.
> - **`xt-oneshot.service`** (old line) is enabled but fails instantly (its script is not on this branch). It cannot start a trainer. Not ours; left alone.

> **UPDATE 2026-11-29 12:12:**
> - **Yaw fix (user-approved):** in S0 the yaw command range never widened past +-1.0 (tracking ~0.58 of weight vs the 0.8 bar). From S1 on, `command.fixed_axes` [lin_vel_y, ang_vel_z] holds vy +-1 and yaw +-1.5 (`command_levels_tracking(fixed_axes=...)`), as best_s2's lineage did.
> - **Resume now restores terrain levels too** (`runner.load`).
> - **Gate-collection race fixed:** a finished gate's result was dropped when the next gate started first.
> - **The live orchestrator was restarted at model_1800 so it runs all fixes** (it had loaded the 11:04 code: S6-tag crash, freeze params, state path). The trainer resumed at 1800 with curriculum and terrain levels restored (mean 5.80).
> - On resume, `--max_iterations` counts additional iterations; the orchestrator still ends the stage at its cap by checkpoint number.
> - 116 tests pass.

### State at the earlier hand-over (2026-11-29 ~03:40 IST)

- **Code prepared, nothing committed.** Branch `scratch_run` (HEAD `221259d "Baseline"` = same commit as `constrained_test`). All changes are in the working tree: about 22 modified files, many moved or deleted, about 16 new paths.
- **Tests:** `$PY -m pytest -q tests/` gives **112 passed**.
- **The full training has NOT been launched.** The user's latest instruction was "do the entire training end to end from start to finish, as per the submission requirements". I started an **orchestrator dry run first** (tiny config) to catch bugs before the real 35k-iteration run.
  - The dry run is the systemd user unit **`xt-e2e-dry`**, output in the scratchpad (`/tmp/claude-1000/-home-team8914-interiit-xterra-high-speed-challenge/3bf04cf4-9288-47cb-8cfc-531144ea27c4/scratchpad/dry/`).
  - At hand-over it had finished S0 training (200 iterations) and was running S0's gate.
- **Next steps:**
  1. Watch the dry run through all 7 stages and the final export.
  2. Fix whatever breaks.
  3. Launch the real run with `train/launch.sh`. The user has authorised it ("do the entire training").
  4. Watch it.
  5. Finalise: `final.pt`, logs, model card, README; the report and presentation are follow-ups.
- **The user mentioned training on HPC** ("before I can put it on train on hpc"), but then said "do the entire training". No HPC details were given (scheduler, wall-time limit, GPU, cores). The current launcher is local systemd. If HPC is wanted, a SLURM script is needed (§9).

---

## 1. The user's standing rules (from memory files and this chat)

- **Commits and pushes only when the user asks.**
- **Ask before launching training.** Building a task is not permission to run it. *Exception:* the full E2E run is now authorised ("do the entire training ... end to end").
- **Simulation load ≤ ~14 workers in total.** 50 workers froze the PC once. Use memory-capped `systemd-run --user` units.
- **Never touch `~/interiit/xterra_ultimate_test`** (organisers' repo).
- **Never stop someone else's GPU job.**
- **`xt-oneshot.service`** (an older watchdog unit) is active. Leave it alone. Its stop file is `logs/him_rsl_rl/mjlab/oneshot/highspeed/STOP_WATCHDOG`. It was idle (no GPU process) during this session.
- **Training watch protocol:** check every 20–25 min. No changes unless there is a diagnosed issue. To revert: go back to the best checkpoint, analyse, plan, verify, then resume.
- **Never lower stance or posture for stability.** Never modify the URDF/MJCF, PD gains or I/O (360 in / 16 out).
- **Diagnose before any new training idea:** measured cause, research, offline validation, then user review.
- **Report outcomes faithfully.** Lead with regressions.
- **Pronouns:** use they/them for the user.

---

## 2. What was analysed first: the earlier lineage that produced `best_s2`

`best_s2` = run `s2_v1` iteration 700. It is now at `baselines/best_s2/`; it used to be `submission/final.pt`. Its lineage, about 33,400 PPO iterations along the kept path, warm-started stage to stage:

| # | run / task | from | kept | adds |
|---|---|---|---|---|
| 0 | `deploy_s1` (`Deploy`) | scratch | 6000 | 21-term reward (robot_lab / legged_gym / Lee), self-contact terminates, DR friction / payload / pushes; audit 279/307 |
| 1 | `deploy_s2` (`Deploy-Step`) | S1 6000 | 6000 | per-axis tracking, gated stepping for vy / yaw, symmetry augmentation |
| 2 | `deploy_obst` (`Deploy-Obstacle`) | Step 6000 | 8000 | sharp boxes 2.4–12 cm, stumble reflex, nose-down penalty, 2 cm self-clearance |
| 3 | `deploy_speed` v1 → v5 → v6 → v7 | obst 8000 | v7 5000 | strokes above the 3.44 m/s wheel limit, CG bound, Hound gait terms, progress term, command ramp, curriculum fixes, IMU governor in the export |
| 4 | run A `Deploy-ObstacleFast` | v7 5000 | 500 | obstacle-dense 100 × 60 m grid, per-wheel friction 0.15–1.6 re-sampled every 2.5–4 s, fixed cap 5.5 |
| 5 | run B `Deploy-Ride` | A 500 | B 500 | impact-gated attitude-rate "ride" term (active suspension); 9/144 falls |
| 6 | `s1_v5a` `Deploy-HwCurve` | B 500 | 700 | official leg curve (alpha pinned 1), corner-payload lane 30 %, **KL anchor to B 500 (β 0.1)** |
| 7 | `s2_v1` `Deploy-HwDR` | v5a 700 | **700 = best_s2** | Akkaya ADR over kp / kd / effort / motor noise / mass / damping / wheel spin+roll friction / obs noise; 5/288 falls |

Tried after best_s2, none shipped (full detail in `docs/handover/AUTONOMOUS_RUN_REPORT.md`):
- **Stage 3 forces:** rejected; it made the policy defensive (turn yaw 0.24 → 0.38, obstacle speed −16 %).
- **Stage 4 speed:**
  - "Fix 10" (a wide x kernel) worked: +10 % obstacle cruise, holds 6.0 m/s with 10 kg. But it lost 6 smoothness / clearance audit checks and was more latency-sensitive.
  - Plan B (a Lagrangian fall price) collapsed training.
  - Fix 11 (front-wheel gap) failed.
- **Stage 5 latency:** started, never accepted.

Key lessons:
- Checkpoint-to-checkpoint fall rates swing 1–4.5 %. Judge on **fresh seeds with Wilson CIs**, never on the seeds a reference was selected on.
- The **KL anchor** stopped drift.
- Fixed or Lagrangian termination prices destabilised PPO in that setup.
- Commands the robot cannot reach teach it to give up.

Docs of that lineage, now in `docs/`:
- `docs/DEPLOYABILITY_RESEARCH.md`
- `docs/handover/HANDOVER.md`
- `docs/handover/TRAINING_GUIDE.md`
- `docs/handover/AUTONOMOUS_RUN_REPORT.md` (= `baselines/best_s2/training_logs/RUN_REPORT.md`)

---

## 3. The documents the plan follows (repo root, untracked PDFs)

- **`xTerra Endterm Submission Guidelines.pdf`:**
  - final score: 25 % hidden sim, 60 % real 100 m dash, 5 % novelty presentation, 10 % report;
  - **`final.pt` at the repo root**, loadable by the runner files;
  - `runners/`, `train/`, `configs/`, `logs/` (training curves plus the team's sim eval for **speed, CoT, push recovery, payload**), `report/<team_code>_technical_report.pdf`, `presentation/<team_code>_novelty_presentation.pdf`, and a README with setup / train / eval commands;
  - every file and seed needed to reproduce `final.pt`;
  - must not commit a `final.pt` the repo cannot reproduce;
  - single blind policy, 50 Hz, 16 outputs;
  - no perception, no fixed-friction assumption, no reverse-engineering of the hidden eval;
  - don't modify the model, gains or interface;
  - 250 N × 0.1 s lateral push; ≥ 10 kg payload with COM ±7 cm x/y and +14 cm z;
  - fall = 70° pitch or roll; no re-run.
- **`XTerra Robotics Review Meet-1.pdf`:**
  - stance near nominal; no nosedive; wheels under the hips and front; hips at 0;
  - no self-collision, with a gap;
  - smooth motion; no heavy leg use when not needed;
  - vx / vy / yaw tracking incl. high-μ yaw; no zero-command drift;
  - pushes and kicks at any time while moving;
  - don't rely on peak torque (derating);
  - **"For braking, flip the existing curve for now."**
- **`xterra_sim2real_remaining_gaps-1.pdf`:** the sim-to-real audit. HIGH items:
  - actuator uncertainty;
  - PD gains;
  - link mass / damping;
  - observation latency / filter;
  - the deploy-only IMU governor.

  Medium items: wheel model; contact model; compound conditions; statistics.
- **`docs/handover/image.png`:** the official leg curve.
  - τ(ω) = min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²), 0 ≤ ω ≤ 24.3 rad/s, hip / thigh motoring side;
  - knee: ×2 torque at ½ speed;
  - "P50 mirrored to negative speed (assumed)";
  - braking side not measured.
- **`xTerra Robotics.pdf`:** the problem statement.

---

## 4. User decisions made in this chat (all binding)

1. **One end-to-end pipeline from iteration 0, ~35k iterations, run once.** Consolidate the whole earlier lineage. It must be at least as good as best_s2, ideally better.
2. **Motor:** the official XTerra leg curve **from iteration 0**; no DC law for the legs.
   - **Braking = the curve flipped:** |τ| ≤ τ_xt(|ω|) in all four quadrants.
   - Wheels stay on the DC law (constants: 14 N·m, 45 rad/s).
3. **`dhav1w_constants.py` is the single source of truth.** Conflicting values elsewhere are updated to it. For the one real conflict, the user chose to **update `FULL_COLLISION` in the constants to match the evaluation XML**: conaffinity 1, wheel condim 6, wheel friction (0.6, 0.02, 0.01), wheel solimp width 0.001. The per-task overrides were then removed.
4. **Latency:** total sensor → actuation latency **≤ 40 ms**, staged via ADR (S5).
5. **IMU governor removed entirely.** `final.pt` = command clamp + lateral-acceleration envelope + actor.
6. **Forces** at any point and in any direction: their own stage (S4).
7. **Fall penalty: −250 per fall from S1 onward; none in S0.**
   - The user's last word: "let it learn to walk first ... once it learns to roll properly then penalise falling when it starts using legs".
   - A penalty sweep (0 / 50 / 100 / 250) was started, then **stopped** by this decision.
8. **Team code `team8914`.**
9. **Keep best_s2 only as `baselines/best_s2/`.** `git rm` `best_models/` (scrapped doomsday line) and `candidates/`.
10. **Repo layout exactly as the guidelines' §2 table.**
11. **Novelty to describe:** the centre-of-gravity (CG) bound on the stroking gait.

---

## 5. Code changes (working tree, uncommitted)

### 5.1 Layout

| path | status |
|---|---|
| `final.pt`, `deploy.yaml` (root) | **interim**: best_s2 `final_nogov.pt` + its `deploy.yaml` without the governor block. **Not reproducible by this repo, so it must be replaced by the pipeline before any push.** |
| `submission/` | copies of the root files plus `final_weights.pt`, `agent.yaml`, interim `MODEL_CARD.md` (organisers' documented path, kept) |
| `runners/` | `policy.py` (`DhavActor`, `load_policy`), `run_policy.py` (`PolicyRunner`, 50 Hz obs builder from deploy.yaml), README |
| `train/` | `run_pipeline.py` (orchestrator), `launch.sh` (systemd unit `xt-e2e`), `eval/` (tracked copies of the outputs/runc tools), README |
| `configs/pipeline.yaml` | every stage setting |
| `logs/` | `README.md`; `pipeline/`, `gates/`, `eval/` are tracked; `logs/him_rsl_rl` stays ignored |
| `report/`, `presentation/` | README + report outline `report/team8914_technical_report.md`; PDFs still to write |
| `baselines/best_s2/` | moved from `submission/` (weights, governed + raw exports, yamls, MODEL_CARD, evaluation, training_logs) plus new `evaluation/rebaseline_flipped/` |
| `docs/` | `DEPLOYABILITY_RESEARCH.md`, `ORGANISERS_README.md` (old README), `handover/` (moved), this file |
| `README.md` | new team README |
| `.gitignore` | `logs/` → `logs/*` with `!logs/pipeline/ !logs/gates/ !logs/eval/ !logs/README.md` |
| removed | `best_models/`, `candidates/` (git rm) |

### 5.2 Constants and the motor law

- **`xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`:**
  - `FULL_COLLISION` updated as in §4.3, with `WHEEL_CONDIM`, `WHEEL_FRICTION`, `WHEEL_SOLIMP`;
  - new `SOFT_JOINT_POS_LIMIT_FACTOR`;
  - new `XT_PLATEAU / XT_C0 / XT_C1 / XT_C2 / XT_ZERO_SPEED / XT_BRAKING="flipped"`;
  - new `STANCE_HEIGHT = 0.44049`, `INIT_BASE_Z`, `WHEEL_ROLL_LIMIT = WHEEL_MAX_SPEED*DHAV1W_WHEEL_RADIUS` (3.44);
  - `DHAV1W_ARTICULATION_XT[_DELAYED]` uses the new `XtCurveActuatorCfg`; new `get_dhav1w_xt_robot_cfg`.
- **`xterra_loco/actuator_curves.py`:**
  - **Reads `dhav1w_constants.py` BY PATH** (AST evaluation of plain assignments) through `constants()`.
  - *Why by path:* inside the team's Terrain.py (our own stress test, not an organiser script) worker the cwd is `xterra_ultimate_test`, which has its OWN `xterra_loco` package. A package import resolves to their copy, which has no curve constants. This bug broke the first re-baseline attempts.
  - Functions: `coeffs()`, `nominal()`, `joint_ratio_nominal()`, `braking_mode()`, `motoring_np / motoring_torch`, `limits_np(..., braking="flipped"|"dc")`, `limits_torch`.
- **`xt_curve_actuator.py`:** new `XtCurveActuator(Cfg)`.
  - Torque = clamp(PD, ±τ_xt(|ω|)·force_limit/nominal); motor noise; re-clamp.
  - No α and no DC blend. It still subclasses mjlab `DcMotorActuator`, so fusing and delay buffers work.
  - The old blend class `XtCurveDcMotorActuator` is gone.
- **`scripts/_actuator.py` (test motor model):**
  - `--actuator-model xterra2026` = flipped braking (identical to training);
  - new `xterra2026_dcbrake` = best_s2's old law;
  - `auto` = the organisers' DC default;
  - loads `actuator_curves.py` by path; the fallback table comes from the constants.
- **Literals replaced by constants:**
  - `deploy_env_cfg.py`, `phase1_env_cfg.py`, `phase1_highspeed_env_cfg.py`, `commands.py` (default_height 0.38 → STANCE_HEIGHT);
  - `deploy_terms.py` (`_LEG_SAT/_LEG_VNL/_LEG_RATIO`, 3.44, 0.086, action scales);
  - `scripts/deploy_audit.py`, `scripts/export_deploy.py`, `scripts/mjlab/eval_speed_sweep.py`;
  - `scripts/sim2sim_mujoco_dhav1w.py`: fallbacks fixed (rear pose 0.87 / −1.37528, wheel kd 0.5, knee effort 80, wheel clip 45, wheel scale 5.0);
  - `scripts/eval_policy_dhav1w.py` (spawn z 0.45).
- **Robot XML/URDF not edited** (rules). Differences, listed for the report: XML keyframe "stand" (unused), XML wheel sliding friction 0.8 vs constants 0.6 (moot: friction is randomised), URDF velocity limits 6.8 / 73 (URDF unused).

### 5.3 MDP / RL

- **`deploy_env_cfg.py`:**
  - removed the conaffinity / solimp / condim overrides (now from the constants);
  - **removed the Hw* builders** (hwcurve / hwdr / hwforces / hwspeed) and their task registrations;
  - legacy DC-era tasks remain registered but unused.
- **`deploy_terms.py`:**
  - `soft_torque_limit(law="plant")` now uses the curve with flipped braking × the effort-DR scale;
  - new `fall_event` (fell_over | base_contact);
  - restored `wide_x_kernel_value / track_lin_vel_x_wide_gated` (fix 10, S6 only);
  - new `split_loop_latency`, `loop_latency_reset` (sets per-episode sensor-delay ticks and leg + wheel actuator lag), `loop_latency_log`.
- **`adr.py`:**
  - removed the α applier;
  - `_leg_acts` returns `XtCurveActuator`s;
  - new ADR dim `loop_latency_ms` (`_apply_loop_latency`);
  - restored `obs_delayed` (reads `env._xt_obs_delay_ticks`);
  - restored the `ref_all_nominal` option of `adr_sample` (used by probe tools).
- **`forces.py`:**
  - restored the cooldown defaults (the HEAD version raised KeyError);
  - new **`schedule="single"`**: one disturbance per event at the push cadence (4–8 s), channel among push / kick / pull with weights (0.5, 0.25, 0.25) over enabled channels.
- **`runner.py`:**
  - with `XT_CARRY_CURRICULUM=1`, a warm start restores the donor's `xt_curriculum` (command / ADR state) **and terrain levels**;
  - checkpoints now store `xt_terrain` (levels, types, grid shape).
- **`anchored_ppo.py`:** **no default anchor path**. `XT_ANCHOR_BETA>0` requires an existing `XT_ANCHOR_CKPT`; otherwise SystemExit.
- **`scripts/export_deploy.py`:** **governor removed** (`--slowdown` and `GovernedPolicy` deleted). Writes `deploy.yaml["actuator"]["leg_curve"]` (coefficients + braking: flipped) and drops `slowdown_governor`.

### 5.4 The E2E tasks: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py`

Tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0 … S6` are registered in `config/dhav1w/__init__.py`. They read `configs/pipeline.yaml`, or `XT_E2E_CONFIG` if set. Per-run env vars from the orchestrator:
- `XT_E2E_CAP`: frozen forward cap from S2 on;
- `XT_E2E_CARRIED`: JSON of frozen ADR ranges from earlier stages;
- `XT_CARRY_CURRICULUM`, `XT_ANCHOR_BETA/CKPT`.

Base for all stages: `dhav1w_deploy_ride_env_cfg` (run B's env: obstacle grid 10 × 6 tiles of 10 m, flat 0.1 / rough 0.2 / boxes 0.7; terminations; lanes; ramp; lateral-acceleration envelope 2.943; push 50–300 N), plus:
- actuator swap to the curve;
- soft limit law "plant";
- CG params from the config;
- command curriculum from ±1 up to 3.44;
- per-wheel friction 0.3–1.6.

**The reward set is identical to best_s2's s2_v1** (verified by a resolved diff), plus `fall_penalty` from S1.

| stage | adds |
|---|---|
| S0 | foundation (no fall penalty) |
| S1 | cap 3.44 → 5.5 hysteresis (promote < 0.20 over 3 windows, demote > 0.30, floor 3.44, step 0.25), friction 0.15–1.6, **fall penalty −250 from here** |
| S2 | cap frozen (`XT_E2E_CAP`), corner lane 0.3 |
| S3 | obs-noise wrappers + ADR over `dr_dims` (relative scoring, 10 % reference robots, t 0.80 / 0.95, p_b 0.5, m 240) |
| S4 | push_base → `omni_forces` single schedule; ADR over `force_dims` (offset 0–1, vertical 0–0.7, kick 0–100 N, pull 0–60 N); DR dims frozen |
| S5 | obs_delayed on gyro / gravity / joint pos / vel; legs delay 1–8 substeps, wheels 0–8, hold_prob 1; ADR `loop_latency_ms` 20 → 40 (Δ5); `loop_latency_reset` (p_nominal 0.3, obs_prob 0.5); DR + forces frozen |
| S6 | latency frozen; wide x kernel (std 2, w 3); cap from `XT_E2E_CAP` (5.75, then 6.0) |

### 5.5 Orchestrator: `train/run_pipeline.py`

- **Commands:** `plan | run | status | gate STAGE CKPT | final`.
- **State:** `logs/pipeline/state.json`; log `logs/pipeline/pipeline.log`; stop file `logs/pipeline/STOP`.
- **Overrides (dry run only):** `XT_E2E_CONFIG`, `XT_PIPE_DIR`, `XT_RUN_PREFIX`, `XT_EXPORT_DIR`, `XT_EVAL_OUT`.
- **Per stage:**
  - `stage_env` (scrubs legacy XT_* vars; sets carry / anchor / cap / carried);
  - `train_cmd` (`scripts/mjlab/train.py --task … --num_envs 4096 --max_iterations N --seed 42 --warm_start …`);
  - monitors checkpoints every 60 s.
- **Gate every `gates.every`** (500), in a thread on the CPU:
  - export, audit (xterra2026), speed probe, Terrain headless 24 seeds;
  - S5+ also 40 ms and 20+20 ms latency runs.
- **Exit:** criterion held / 2 flat gates after the curriculum is done / iteration cap; never before `min`.
- **Hard-failure revert:** value loss > 5× median with std +25 %, or reward < 50 % of peak.
- **S0 pilot at 1000:** command ranges widening and episode length rising.
- **Crash resume:** up to 5 times.
- **Selection:** top 3 gated checkpoints on 96 seeds (200–295).
- **`freeze`:** copies the winner to `<PIPE>/<stage>/selected/`, writes `carried_ranges.json`, records the cap, copies curated logs (params, tfevents, console.gz).
- **S4 guard** (`s4_guard`, `apply_s4_guard`): turn yaw ≤ S3 + 0.03, cruise ≥ S3 −5 %, falls not significantly worse. Otherwise use the widest passing S4 gate, else fall back to S3 with forces at nominal.
- **S6 (`run_s6`):** cap steps 5.75 → 6.0; each accepted only if no smoothness / clearance check is lost vs S5, falls are not significantly worse and 40 ms falls are not higher.
- **`final`:**
  - fresh seeds 300–395 and 400–495 (S5 winner, accepted S6, best_s2 governed + raw);
  - pick S6 unless significantly worse;
  - export to `EXPORT_ROOT/final.pt`, `deploy.yaml`, `submission/`;
  - then **`evaluate_final`**: audit (xterra2026 and auto), speed probe, latency sweep 0/20/40/60 ms, starter eval `scripts/eval_hs_dhav1w.sh`, `terrain_fresh.json`;
  - writes `logs/eval/EVALUATION.md` and `submission/MODEL_CARD.md`.
- **`train/launch.sh`:** `systemd-run --user --unit=xt-e2e -p KillMode=control-group -p MemoryMax=56G … run_pipeline.py run`.
  - *Suggestion:* add `-p Restart=on-failure` so the orchestrator itself restarts after a crash (pre-launch checklist memory: watchdog / auto-resume).

### 5.6 Tests (`tests/`, 112 pass)

- **`test_constants_consistency.py`:** every stage vs the constants (actuator class / params / delays, collision, init state, soft limit, fall penalty S0 none / S1+ −250, action scales, wheel clip); deploy.yaml files; no banned literals in code.
- **`test_xt_curve.py`:** curve table, flipped braking, training = test model, dcbrake, effort scale, noise, soft limit plant, ADR core / relative / reconcile, path-constants = imported constants.
- **`test_pipeline.py`:** config budget and chain, legacy-env scrubbing, Wilson / improved / held_since / adr_complete / hard_failure / s6_accepts / s4_guard, latency split, fall_event, wide kernel, obs delay, runner loads checkpoint = TorchScript, root = submission final.pt, guideline folders.
- **`test_deploy_terms.py`:** governor tests removed; xterra2026 braking test updated.

---

## 6. Checks run and results

1. **Resolved config diff:** S3 = best_s2's s2_v1 resolved config (rewards, weights, params, terminations, events), except `fall_penalty`.
2. **GPU smoke chain S0 → S6** (64 envs, 20 iterations each, the orchestrator's env vars): all built and trained. Warm start, anchor, curriculum / ADR / terrain carry and frozen ranges all work. Scripts are in the previous session's scratchpad (`/tmp/claude-1000/-home-team8914--claude-spares-spare-jYjfsJ/bf8d89b8-.../scratchpad/smoke/`, may be gone).
3. **Command-range carry:** S0 150 iterations → S1 warm start restored the ranges.
4. **Built-env checks:**
   - S5 latency with the range at 20–40 ms: total 5–40 ms (mean 24.5); ~25 % with a 20 ms sensor delay; wheels lagged like legs; lags held per episode; ~31 % nominal band (≈40 % once reference robots are nominal in the real S5).
   - S4 forces: 8.3 events per robot per minute, channel mix ≈ 50 / 25 / 25, never overlapping.
   - Fall penalty exactly −250 per event.
   - Leg actuators are `XtCurveActuator`.
   - Harness gotcha: the ADR curriculum term holds its own `dims` copy; patch both event and curriculum when testing.
5. **Throughput on the RTX 4090, 4096 envs:** S0 2.0 s/iteration, S5 2.25 s/iteration (3.2 s/iteration when 12 CPU sim workers run alongside). So 35k iterations ≈ 20–21 h, plus ~6 h of gates and selection.
6. **best_s2 re-baseline**, fresh seeds 300–395, 288 runs, `baselines/best_s2/evaluation/rebaseline_flipped/`:

   | best_s2 | falls | cruise / stop-go / steer m/s |
   |---|---|---|
   | raw, DC braking (`xterra2026_dcbrake`, its training law) | 4/288 (1.4 %) | 3.65 / 2.40 / 3.88 |
   | raw, **flipped braking** | **31/288 (10.8 %)** | 3.52 / 2.37 / 3.85 |
   | governed, flipped braking | 21/288 (7.3 %) | 3.51 / 2.43 / 3.68 |

   Flipped braking costs best_s2 about 8× the falls, so training on that law from iteration 0 is necessary. The bar for the new policy under the training law is 31/288 raw. The 4/288 figure is the reference under the old law.
7. **Penalty sweep:** stopped at its first run, no results; unit `xt-penalty-sweep` is stopped. Configs and scripts are in the scratchpad `penalty/`.

---

## 7. What is running at hand-over

- **`xt-e2e-dry`** (systemd user unit), the orchestrator dry run:
  - config: `<scratchpad>/dry/pipeline_dry.yaml` (512 envs; stages 200 iterations, S6 400; min 100; gates every 100 on 4 seeds; select / final / latency 4 seeds);
  - output: `<scratchpad>/dry/pipe/` (pipeline.log, state.json, per-stage dirs), export `<scratchpad>/dry/export/`, eval `<scratchpad>/dry/eval/`;
  - run names `e2edry_*` under `logs/him_rsl_rl/mjlab/e2e/dhav1w/`;
  - `<scratchpad>` = `/tmp/claude-1000/-home-team8914-interiit-xterra-high-speed-challenge/3bf04cf4-9288-47cb-8cfc-531144ea27c4/scratchpad`.
- **Status at 03:41:**
  - S0 completed: training, gate at 100, selection and freeze ("SELECTED iteration 100: 11/12 falls ... cap 1.0", as expected for an untrained 200-iteration policy).
  - S1 started, warm from `<PIPE>/S0/selected/model_100.pt`.
  - The gate and selection were very fast. **Check that `<PIPE>/S0/gates/100/` contains `audit/audit.json`, `speedprobe.json` and `terrain.json`** (an audit that failed silently would show up as missing files or `audit_error` in `gate.json`).
  - Cosmetic: the "on 96 seeds" text in the SELECTED log line is hard-coded; it uses `gates.select_seeds`.
  - Expected total ~1.5–2.5 h. Watch with `cat <scratchpad>/dry/pipe/pipeline.log` and `journalctl --user -u xt-e2e-dry`.
- **What to verify** (never executed end to end before):
  - gate thread results;
  - `select()` + `freeze()` (carried_ranges.json, cap, curated logs);
  - S1 cap read in S2;
  - S4 guard;
  - S6 sub-stages (`S6_5.75`, `S6_6.0`; note `run_s6` mutates `spec["warm"]`);
  - `final()` pick + export to `<scratchpad>/dry/export`;
  - `evaluate_final` (audit json keys: `audit.json["results"]` per scenario; check `fell`, `vx_mean`, `cot_mech` exist); starter eval with the `OUT` env;
  - `write_reports`.
- **Known caveats:**
  - At 200 iterations the command curriculum may not have widened, so S1's "cap" in state is the reached cap (could be 1.0). The dry run's S2+ then trains with a low cap; fine for a dry run.
  - **For the real run, `run_s6` reads `st["stages"]["S5"]["winner_gate"]`**, which main() sets after S5 only if the gate json exists.
- Other units: `xt-oneshot` (not ours, leave it); TensorBoard units (old).

---

## 8. Remaining work, in order

1. **Finish the dry run** and fix bugs, adding unit tests for each fix. Rerun `pytest`.
2. **Optional quick resume test:** stop the dry unit mid-stage (`touch <PIPE>/STOP` or systemctl stop), relaunch, and confirm it continues.
3. **Launch the real run:** `train/launch.sh`. Consider adding `-p Restart=on-failure`.
   - Do not leave CPU-heavy jobs running beside it beyond 14 workers; gates use 12.
   - Training runs 4096 envs; do not change the configs mid-run.
   - Clean up scratch run dirs if wanted: `logs/him_rsl_rl/mjlab/e2e/dhav1w/*_e2e_smoke_*`, `*_e2e_carry_*`, `*_e2e_speed_*`, `*_pen*`, `*_e2edry_*`. Ask before deleting. Orchestrator globs use `*_e2e_<STAGE>*`, so they don't collide.
4. **Watch** every 20–25 min (memory rule). Report gates leading with regressions. Watch for:
   - the S0 pilot at 1000;
   - the value-loss jump at the start of S1 (expected: the fall penalty appears);
   - ADR progress in S3–S5;
   - the S4 guard result.
5. **After `final`:**
   - check `final.pt` (`python runners/policy.py final.pt`, `scripts/export_final.py --check final.pt`, `scripts/eval_hs_dhav1w.sh final.pt`);
   - check `logs/eval/EVALUATION.md`;
   - update the README status line (remove "interim"), `submission/MODEL_CARD.md`, and the `licenses/` list if new sources were used.
6. **Report PDF** (`report/team8914_technical_report.pdf`) and **presentation PDF**. Outline in `report/team8914_technical_report.md`. Include the CG novelty (§10), the sim-to-real mapping, ablations from the earlier lineage, timeline and licences.
7. **Commit on `scratch_run` only when the user asks.** Never commit the untracked PDFs unless asked; never commit `logs/him_rsl_rl`.

---

## 9. If training moves to HPC

- `train/launch.sh` uses systemd, which HPC doesn't have. Write a SLURM (or PBS) script that runs `$PY train/run_pipeline.py run`, requeued or resubmitted until `state.json` shows final done.
- The orchestrator resumes mid-stage from the last checkpoint: `run_stage` detects existing run dirs and resumes with a `_rN` run name.
- Needs `XT_ULTIMATE_TEST` pointing at the organisers' repo checkout, ~12 CPU cores with the GPU, the conda env per `requirements.txt` (mjlab 1.5.3, mujoco 3.10, mujoco-warp 3.10.0.3, rsl-rl-lib 5.4.0, torch 2.13), and ~75 GB of scratch.
- Re-time 30 iterations on the HPC GPU to re-estimate the budget.
- Ask the user: scheduler, wall-time limit, GPU model, cores per node, internet on compute nodes.

---

## 10. Novelty: the centre-of-gravity bound (for report and presentation)

- **Idea** (team's professor, 2026-11-24): above the 3.44 m/s wheel limit, speed comes from leg strokes on driven wheels (no published RL controller does this). Strokes need leg freedom, which lets the mass swing off its support. Bound the whole-robot COM ground projection relative to the 4-wheel axle rectangle, and bound how fast it moves.
- **Terms** (`deploy_terms.cg_guard`, lines ~668–701):
  - `cg_circle` = (max(d − 0.07, 0)/0.07)², weight −1;
  - `cg_rate` = |d_t − d_{t−1}|/Δt, weight −1, zeroed at episode start;
  - `cg_outside` = max(−margin, 0)/0.05, weight −10.

  Here d = ‖COM_xy − rectangle centre‖, COM = `subtree_com` of the root (includes the payload), and the rectangle = the FL / FR / RR / RL axle sites.
- **Evidence:**
  - Before adoption, in-range offset p95 was 1.8–3.4 cm, shoves 5–7.7 cm, 4–5 m/s strokes 8–13 cm.
  - After adoption, the COM offset at a 5 m/s command went from 29.6 to 4.5 cm; no audit or stress falls; audit 272 → 279.
  - Active in every stage since, including best_s2 and the new pipeline from iteration 0.
- **Limits:**
  - built-in offset of ~2 cm, plus ~2 cm per axis with a 10 kg corner payload;
  - axle rectangle, not the contact polygon (0–2 wheels airborne at speed);
  - soft, so push recovery still works.
- **Report evidence without extra training:** offset distributions per stage checkpoint; the reward share of these terms (`train/eval/reward_breakdown.py`); the historical before / after.

---

## 11. Gotchas learned

- **Terrain.py workers shadow `xterra_loco`** (their repo is the cwd). Anything our test tools import must be loaded by path (see `actuator_curves.constants()` and `_actuator.py`).
- **`XT_ANCHOR_BETA`** is read at import of `rl_cfg.py`. The anchor needs an explicit `XT_ANCHOR_CKPT`.
- **Warm start** resets iteration and optimizer. Only `XT_CARRY_CURRICULUM=1` carries curriculum and terrain. ADR `reconcile` lets the new stage's cfg win (fixed dims rebuilt from the cfg / carried JSON).
- **ADR state is created by whichever term runs first** (the curriculum runs at reset before events). The event and curriculum `dims` must be the same dict (they are in `_adr_events`).
- **Gates and Terrain runs** must stay ≤ 12 workers while training. `deploy_audit.py` has a scene-file race with parallel audits; don't run two audits at once on the same scene.
- **Safety check:** `rm` with a shell-variable path is blocked by the harness safety check. Use literal paths or `"${O:?}"`.
- **The command curriculum** checks once per episode (1000 steps ≈ 42 iterations at 24 steps). Short smoke runs show `ranges None`.
- **The evaluator is pinned (since 2026-11-29 19:37).** `~/interiit/xterra_ultimate_test` is a git worktree of this repo
  that anyone can switch branches in. At 19:11 it was switched to `constrained_test`, `Terrain.py` vanished, and S1 gate 4500
  ran 0 episodes, logged as "falls 0/0 -> IMPROVED". The fix lives in `train/run_pipeline.py`:
  - `terrain_ref_dir()` extracts `gates.terrain_ref` (`6f3d298`, the commit every earlier gate used) with `git archive` into `.cache/terrain_ref/<sha>`;
  - `gate_valid()` means a 0-run gate is never "improved" or selected (retried 3x, then recorded `invalid`);
  - the cached invalid `gate.json` is renamed `gate.invalid.<ts>.json` and the gate is re-run;
  - tests: `test_zero_run_gate_is_invalid`, `test_terrain_ref_pinned`.

  The orchestrator was restarted after `model_5000` (S1 resumed from it; training config unchanged; provenance
  `logs/pipeline/S1/provenance/20261129_193707/`). For manual viewing use
  `XT_ULTIMATE_TEST=$PWD/.cache/terrain_ref/6f3d298a7e3c` in front of `train/eval/terrain_view_xt2026.py` and the other eval tools.
- **S1 diagnosis (19:33):**

  | policy (24 seeds x 3 scenarios, pinned Terrain.py) | falls | cruise |
  |---|---|---|
  | S1 `model_4000`, clamped to 3.44 m/s | 16/72 | 3.34 m/s |
  | S0 `model_6000` | 12/72 | 3.16 m/s |
  | S1 `model_4500` at its cap of 4.44 | 63/72 | 3.61 m/s |

  So the S1 policy did not degrade; the falls come from the 3.44-4.44 m/s band (stroking above the wheel limit), plus
  disturbances not trained before S3/S4. The S1 cap has stalled at 4.44 since ~iteration 1250 (band error 0.21-0.27 vs the
  0.20 promote bar), so S1 runs to its 8000 cap. Decide at the end of the run which forward clamp to export, from fresh-seed data.
- **S1 cut to 6000 (user decision 2026-11-29 20:10).** The cap plateaued at 4.44 m/s and gates 4000-5500 brought no gain.
  `configs/pipeline.yaml` S1 `iterations: 8000 -> 6000`; the orchestrator was restarted after `model_6000` (provenance
  `logs/pipeline/S1/provenance/20261129_201026/`). S2-S5 therefore train at cap 4.44.
- **S6 cap steps (user decision 2026-11-29 20:30):** `command.s6_steps: {step: 0.25, max: 6.0, iters: 500}` replaces
  `s6_caps: [5.75, 6.0]`.
  - `run_s6` uses `s6_cap_steps()`; from 4.44 that is 4.69, 4.94, 5.19, 5.44, 5.69, 5.94, 500 iterations each (3000 of S6's 3500).
  - Each step is gated against the S5 winner (`s6_accepts`), and the first rejected step ends S6.
  - **The live orchestrator still has the old `run_s6` in memory.** Restart it once (right after a checkpoint, any time before S6;
    S2 is the easy moment) so it loads the new code; the provenance of that restart then records it.
- **The organisers' `deploy.yaml` actuator block** still describes the DC law (contract for their Terrain.py default). The training law is recorded under `actuator.leg_curve`.

---

## 12. Memory

Memory files live in `/home/team8914/.claude/projects/-home-team8914-interiit-xterra-high-speed-challenge/memory/`; `e2e-pipeline-scratch-run.md` records the decisions of §4. Older memory files describe the earlier lineage and rules (§1).
