# The fine-tuning plan, explained against `fine_tuning` @ `9357cca` ("ready for fine tuning")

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


Written 2026-11-29 18:30 IST from the committed code, config and logs of `9357cca` (team-8914, 2026-11-29 16:30).
Every number, path and rule below was read from that commit. Where the code and the plan documents disagree, the
code is quoted and the difference is flagged (section 9).

**What this file is:** an explanation of what the pipeline will do from S1 to `final.pt`, why, how each mechanism
works in the code, what to watch, and what is still up to you. It changes nothing. The run is driven by
`train/run_pipeline.py` and `configs/pipeline.yaml`, and nothing here needs to be typed for it to continue.

**What this file replaces:** `docs/FINE_TUNING_RUNBOOK.md` (written earlier today for `constrained_test`). That
runbook fine-tuned B 500 with a reward search. **It is not usable for the submission**, for the reason in 1.1. It is
kept only as a record.

---

## Contents

0. Status at the commit
1. Why the plan is "from scratch, then staged fine-tuning"
2. What every fine-tuning stage inherits (the mechanism)
3. What stays fixed in every stage
4. The stages, one by one (S1 → S6)
5. The machinery: gates, exit rules, selection, freeze, guards
6. `final`: the fresh-seed decision, export and evaluation
7. Timeline and cut-offs
8. What is still up to you
9. Things found in the code that you should know
10. Where reward tuning fits now
11. Commands
12. Glossary

---

## 0. Status at the commit

| | |
|---|---|
| Branch / commit | `fine_tuning` = `origin/fine_tuning` = `9357cca`, 4 commits on top of `ecda6fc` (`07fe860` mid point → `221259d` Baseline → `3da5901` training for 6h → `9357cca` ready for fine tuning) |
| Machine | `team8914`, repo `/home/team8914/interiit/xterra_high_speed_challenge`, RTX 4090, `$PY` = `/home/team8914/miniconda3/envs/dhav/bin/python` |
| Service | `xt-e2e` (persistent systemd user unit, enabled at boot, `Restart=on-failure`), plus `xt-e2e-tbsync` and `xt-e2e-tb` (TensorBoard :6006) |
| S0 (from scratch) | **done.** 11:04 → 16:03, iterations 0 → 6000, exit "forward 3.44 and sideways 1.0 ranges held since 4400". One crash at 13:20 (resumed from `model_3900`) |
| S0 selection | top 3 gated checkpoints on 96 seeds (288 Terrain.py runs, official curve, flipped braking): **6000: 53/288 falls** (CI 14.4–23.3 %), cruise 3.14 m/s ← winner; 5500: 62/288; 5000: 106/288. Audit of 6000: 282/307, no self-contact, no audit fall |
| S0 frozen state | cap 3.44 m/s (the wheel limit), no ADR yet (`carried_ranges.json` = `{}`) |
| **S1 (first fine-tuning stage)** | **started 16:23:33**, warm from `logs/pipeline/S0/selected/model_6000.pt`, anchor off. Provenance: HEAD `3da5901` plus exactly the working-tree changes later committed as `9357cca` |
| Bar to beat | `baselines/best_s2` re-measured on fresh seeds 300–395 (288 runs) under the training law (flipped braking): **31/288 raw (10.8 %)**, 21/288 governed; under its own old DC-braking law, 4/288 |

What happened after 16:30 is on the training machine, not in this commit. Check it with
`python train/run_pipeline.py status` (section 11).

---

## 1. Why the plan is "from scratch, then staged fine-tuning"

### 1.1 The rule that decides it

From `xTerra Endterm Submission Guidelines.pdf` (repo root), §4, *Not allowed*:

> "Teams must not omit files needed to reproduce final.pt or commit a final.pt checkpoint that the repository
> cannot reproduce."

§1.2 says the xTerra team "may re-run training or evaluation from the repository to verify results".

- **best_s2** is the end of a ~33,400-iteration chain: deploy_s1 → … → run B → s1_v5a → s2_v1 700. That chain went
  through reward restructures, a motor model later corrected, and hand-set warm starts. **This repository cannot
  reproduce it.**
- So **B 500 and best_s2 cannot be the start of the shipped policy.** That includes the B 500 reward search I wrote
  earlier today. I was wrong when I said nothing required from scratch: I had read the problem statement but not
  these guidelines.

### 1.2 How the pipeline satisfies it

- **One scripted run from iteration 0** (`train/run_pipeline.py run`), seed 42, every setting in
  `configs/pipeline.yaml`, every robot constant in `dhav1w_constants.py`.
- **S0 is the only from-scratch stage.** S1–S6 are fine-tuning stages: each warm-starts from the previous stage's
  *selected* checkpoint. The repository can reproduce every link, because every link is produced by the same
  pipeline.
- **Every stage (re)start records** the config, the git HEAD plus status, and a code snapshot (`xterra_loco`,
  `scripts`, `train`, `configs`, `runners`, `tests`) in `logs/pipeline/<stage>/provenance/<time>/`. Curated training
  logs (params, tfevents, gzipped console) go to `logs/pipeline/<stage>/runs/`.

### 1.3 Why staged, rather than everything at once from iteration 0

Each stage opens one difficulty on top of a policy that already handles the previous ones. The order is the one the
earlier lineage found workable:

1. stand and roll;
2. speed above the wheel limit;
3. heavy corner payload;
4. motor and sensor randomisation;
5. forces anywhere;
6. latency;
7. speed polish.

Opening everything at once from random weights is the "cannot learn" risk the S0 pilot gate was built for. Opening
one thing at a time also lets each stage be judged and selected on its own.

---

## 2. What every fine-tuning stage inherits (the mechanism)

When stage *k* starts, the orchestrator (`run_stage` → `stage_env` → `train_cmd`) launches:

```
$PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S<k> --num_envs 4096 --device cuda:0 \
    --max_iterations <stage cap> --experiment_name mjlab/dhav1w/e2e --run_name e2e_S<k> --logger tensorboard \
    --headless --seed 42 --warm_start logs/pipeline/S<k-1>/selected/model_<N>.pt
```

with these environment variables. They are written to `logs/pipeline/S<k>/stage_env.json`. Legacy variables
(`XT_WARM_STD_SCALE`, `XT_ENTROPY_COEF`, `XT_GOV`, `XT_RIDE_WEIGHT`, …) are scrubbed first.

| Variable | Set from | Effect |
|---|---|---|
| `XT_CARRY_CURRICULUM=1` | every stage with a `warm` | the warm start loads actor + critic, **and** the donor's command/ADR curriculum state, **and** its terrain levels (`runner.py`, `_restore_curriculum` / `_restore_terrain`). No stage restarts on terrain row 0. The optimizer and the iteration counter start fresh |
| `XT_ANCHOR_BETA=0.1`, `XT_ANCHOR_CKPT=<donor>` | S2–S6 (`anchor: true`) | PPO becomes `AnchoredPPO` (rl_cfg.py switches `class_name`) |
| `XT_E2E_CAP=<cap>` | S2–S6 | the forward command range is frozen at that cap. S2–S5 use **the cap of S1's selected checkpoint**; S6 uses 5.75, then 6.0 |
| `XT_E2E_CARRIED=logs/pipeline/S<k-1>/carried_ranges.json` | S4–S6 | ADR ranges reached by earlier stages are frozen as `fixed` dims (sampled, never moved) |
| `XT_E2E_CONFIG`, `OMP_NUM_THREADS=8`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | all | config path, CPU threads, allocator |

### 2.1 The warm start

`runner.py::warm_start`:
1. Loads `actor_state_dict` and `critic_state_dict` strictly (same 360/16 widths).
2. Resets `current_learning_iteration` and `common_step_counter` to 0 (fresh optimizer).
3. With `XT_CARRY_CURRICULUM=1`, restores `xt_curriculum` (command ranges, ADR state) and `xt_terrain` (levels,
   types). The terrain is only restored if the grid shape and fleet size match.

The new stage's config still wins: command maxima come from its cfg, and ADR `reconcile()` rebuilds limits from the
cfg.

### 2.2 The KL anchor (S2 onward)

`xterra_loco/mjlab/rl/anchored_ppo.py` inserts one term into rsl_rl's own `PPO.update`:

```
loss = surrogate + value_loss_coef * value_loss - entropy_coef * entropy
       + β * mean( ((μ − μ_ref) / σ_ref)² )            β = 0.1, reference = the donor stage's selected actor (frozen)
```

- **The extra term** is twice the KL(π_ref ‖ π) of two Gaussians, evaluated on the states the current policy visits.
- **What it does:** the reward can still change behaviour where it pays enough, but drifting away from the tested
  checkpoint is never free.
- **Why it is there:** the earlier lineage showed every unanchored fine-tune drifting within ~100 iterations into a
  faster, riskier optimum that did not survive Terrain.py. It also showed checkpoint-to-checkpoint fall rates
  swinging 1–4.5 %. s1_v5a with the anchor: falls 16 → 11/288 within 700 iterations.
- **S1 runs without it on purpose:** S1 must learn leg strokes that S0 never made, and an anchor to S0 would hold
  them back.
- **Logged** as `anchor` in the PPO update output.

### 2.3 Frozen ranges

When a stage is selected, `freeze()` does four things:
- copies the winning checkpoint plus its `params/` to `logs/pipeline/<stage>/selected/`;
- records `cap` = the winner's forward range upper bound (from `xt_curriculum["_xt_speed_deploy_curr"]["ranges"]`);
- writes `carried_ranges.json` = the previous stage's carried ranges plus the winner's ADR ranges;
- copies the curated logs.

Later stages read those values through `XT_E2E_CAP` / `XT_E2E_CARRIED`.

---

## 3. What stays fixed in every stage

### 3.1 The reward: one set from iteration 0, no re-weighting between stages

The **33 terms of best_s2's s2_v1** (verified by a resolved config diff, handover §6.1), with unchanged weights:

| Group | Terms (weight) |
|---|---|
| tracking | `track_lin_vel_x_exp` (speed-scaled) 2, `track_lin_vel_x_progress` 2, `track_lin_vel_y_exp` 2, `track_ang_vel_z_exp` 3 |
| body | `lin_vel_z_l2` −2, `ang_vel_xy_l2` −0.05, `flat_orientation_l2` −2, `upward` +1, `base_height` (±5 cm deadband) −100, `nose_down_rate` −0.4, `ride_attitude_rate` −2.462 |
| CG bound (the novelty) | `cg_circle` −1 (r 7 cm), `cg_rate` −1, `cg_outside` −10 (scale 5 cm) |
| effort / limits | `joint_torques_l2` −2.5e-5, `joint_acc_l2` −2.5e-7, `joint_acc_wheel_l2` −2.5e-9, `joint_power` −2e-5, `joint_pos_limits` −5, `soft_torque_limit` −5 (75 %, **plant law**: the official curve × effort scale) |
| posture | `stand_still` −2, `joint_pos_penalty` (speed-eased) −1, `joint_deviation_hip` −0.1, `joint_mirror` −0.05 |
| smoothness / contacts | `action_rate_l2` −0.01, `smoothness_legs` −0.01, `undesired_contacts` −1, `contact_forces` −1.5e-4, `self_clearance` −1 (2 cm) |
| gait / obstacles | `stumble_reflex` +2, `feet_air_time_step` +1, `feet_air_time_variance` −1, `diagonal_pair_gait` +1.2, `stroke_headroom` +0.7 |

**Added by stage:**
- **`fall_penalty` from S1:** `dt.fall_event` = 1 on the step an episode ends by `fell_over` (70°) or `base_contact`.
  It does not fire on time-outs, self-collision, off-grid or NaN resets. Weight = −250 / step_dt, so **one fall
  costs exactly 250 reward units** (the test pins it). S0 had none ("let it learn to walk first").
- **`track_lin_vel_x_wide` in S6 only:** "fix 10", a wide forward kernel exp(−e²/2²), weight 3, active above 3.44 m/s.

The speed, gait and ride terms are gated (above 3.44 m/s, or in impact windows), so they stay silent until a stage
opens that regime. One reward set means the critic sees no reward shock at stage changes, apart from the fall
penalty appearing in S1.

### 3.2 The plant, the environment, PPO

| What | Value in every stage | Code |
|---|---|---|
| Leg motor | official XTerra curve: τ(ω) = min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²) hip/thigh, knee 2·τ(2ω), **braking = the curve flipped** (\|τ\| ≤ τ_xt(\|ω\|) in all 4 quadrants), × effort scale; motor noise then re-clamp | `xt_curve_actuator.py`, `actuator_curves.py` (reads `dhav1w_constants.py` by path) |
| Wheels | DC law from the constants (14 N·m, 45 rad/s) | constants |
| Leg delay | 5–20 ms (1–4 substeps) until S5 | constants |
| Terrain | run A's grid: 10 × 6 tiles of 10 m; flat 0.1, rough 0.2, boxes 0.7 (2.5–12 cm); terrain curriculum; off-grid time-out | `deploy_env_cfg.py` (Ride base) |
| Disturbances | base push 50–300 N × 0.08–0.12 s every 4–8 s, 70 % lateral (covers 250 N × 0.1 s); payload box (20 % zero); encoder bias ±0.015 | Ride base |
| Commands | 15 % standing, 20 % at-cap lane, 10 % turn-in-place lane, 1 s ramps with 20 % instant steps, lateral-acceleration envelope 2.943 m/s² | Ride base |
| Terminations | 70° tilt, base contact, self-collision, bad root, NaN guard, off-grid | Ride base + constants |
| PPO | 4096 envs × 24 steps, lr 1e-3 adaptive (KL 0.01), 5 epochs × 8 mini-batches, γ 0.99, λ 0.95, entropy 0.01, clip 0.2, std cap 4, symmetry augmentation, **seed 42** | `rl_cfg.py` |
| Export | clamp to the trained range + lateral-acceleration envelope + actor. **No governor anywhere** | `scripts/export_deploy.py` |

---

## 4. The stages, one by one

The orchestrator never ends a stage before its `min` and never runs past its cap. The exit rules are in section 5.3.

| Stage | Iterations: min / cap | Warm from | Anchor | Exit rule |
|---|---|---|---|---|
| S1 speed | 5,000 / 8,000 | S0 selected (6000) | off | `cap_at_max_1500`: all three ranges at target (x 5.5, y ±1, yaw ±1.5), held 1,500 iterations |
| S2 payload | 1,500 / 3,000 | S1 selected | β 0.1 → S1 | `gates_flat_2`: 2 gates in a row without improvement |
| S3 motor/sensor DR | 1,500 / 3,500 | S2 selected | β 0.1 → S2 | `adr_complete_500`: every ADR dim at both limits, held 500 |
| S4 forces | 1,500 / 3,000 | S3 selected | β 0.1 → S3 | `adr_complete_500`, then the S4 guard |
| S5 latency | 2,000 / 5,000 | S4 selected (or S3, if the guard falls back) | β 0.1 → S4 | `adr_complete_1000` |
| S6 speed polish (optional) | 2 steps of 1,750 (min 1,000 each) | S5, then S6_5.75 | β 0.1 → donor | each cap step must pass `s6_accepts` |

Total remaining: **min 13,500, max 26,000 iterations** (S6 counted with both steps).

### S1: speed above the wheel limit (running now)

- **Changes vs S0** (`e2e_env_cfg.py`, k == 1):
  - forward command curriculum from 3.44 up to **5.5 m/s** with hysteresis: step 0.25, promote when the mean pooled
    top-band error is < 0.20 over 3 windows, demote when > 0.30, floor 3.44 (`band.min_steps` 500);
  - per-wheel friction widened 0.3–1.6 → **0.15–1.6** (re-sampled every 2.5–4 s);
  - **fall penalty −250 starts**;
  - **vy ±1 and yaw ±1.5 held fixed** (`command.fixed_axes`). In S0 the legged_gym rule never widened yaw past ±1.0,
    because yaw tracking was ~0.58 of its weight against the 0.8 bar.
- **Why:** every m/s above 3.44 has to come from leg strokes on driven wheels. That is new behaviour, so S1 has no
  anchor.
- **What to expect** (TRAINING_PLAN §4, from the earlier lineage):
  - a **value-loss jump at the start** (the fall penalty appears in the returns), which is expected;
  - the cap climbing to 5.5 by ~3–4k iterations;
  - flat speed past 4.5–5 m/s within the first 1,000–1,500 iterations;
  - flat ≥ 5.2 m/s at a 5.5 command by stage end.
- **Watch:**
  - TensorBoard `Curriculum/...` forward cap, `band_x_rel_err`, `Loss/value`, `Policy/mean_std`, `Train/mean_reward`;
  - per gate: falls/72, cruise, audit, μ 1.6 turn self-clearance (S0 had one self-contact gate at 1500).
- **The one thing that matters most here (see 9.1):** S2–S5 and `final.pt` inherit **the cap of S1's *selected*
  checkpoint**. If S1 never holds 5.5, or the selection prefers an earlier checkpoint with a lower cap, everything
  after S1 trains and ships with that lower cap.

### S2: heavy corner payload

- **Changes:**
  - the payload event becomes `pseudo_inertia_corner_lane` with `corner_frac` 0.3: 30 % of payload draws are 8–12 kg
    at a ±7/±7 cm corner, 10–16 cm up (the organisers' 10 kg / ±7 / +14 cm case);
  - the forward range is frozen at S1's cap;
  - **the anchor turns on.**
- **Exit:** 2 gates without improvement after 1,500 iterations.
- **Expect:** s1_v5a's analogue: falls 16 → 11/288 and obstacle speed +11 % within 700 iterations with the anchor.

### S3: motor / body / sensor randomisation (ADR)

- **Changes:**
  - actor observation noise is wrapped by `obs_noise_scaled`;
  - **Automatic Domain Randomization** over 9 dims, each starting as a point at its nominal:

| dim | nominal | limits | step Δ |
|---|---|---|---|
| kp_scale, kd_scale | 1.0 | 0.75–1.25 | 0.05 |
| effort_scale (legs + wheels; scales the curve too) | 1.0 | 0.85–1.15 | 0.03 |
| motor_noise | 0 | 0–0.08 | 0.016 |
| link_mass_scale (leg links, mass and inertia) | 1.0 | 0.92–1.08 | 0.016 |
| joint_damping_scale | 1.0 | 0.85–1.15 | 0.03 |
| wheel_mu_spin | 0.02 | 0.003–0.05 | 0.006 |
| wheel_mu_roll | 0.01 | 0.001–0.025 | 0.003 |
| obs_noise_scale | 1.0 | 1.0–1.5 | 0.1 |

- **How ADR moves a range** (`adr.py`, Akkaya et al. 2019, Algorithm 1):
  1. At every reset, a robot becomes a **boundary evaluator** with p_b = 0.5: one dim is pinned to its low or high
     boundary, and the rest are sampled from their current ranges.
  2. 10 % of robots stay at nominal as **reference robots** (p_ref).
  3. An episode **succeeds** if it does not end in a fall or self-collision and its mean x / y / yaw tracking reach
     0.24 / 0.81 / 0.66 of the kernels.
  4. Scoring is **relative** to reference robots on the same terrain level.
  5. Each boundary keeps a buffer. At m = 240 episodes, the success rate p̄ decides: p̄ ≥ 0.95 widens the boundary by
     Δ, p̄ ≤ 0.80 narrows it, otherwise it holds.
  6. Two clips: a range always contains the nominal, and never passes its limit.
- **State** lives in `env._xt_speed_adr`, so it is saved in checkpoints.
- **Exit:** every dim at both limits for 500 iterations, never before 1,500.
- **Expect:** s2_v1, every dim at its limit by ~650; best at 700–1,100; falls 11 → 5/288; standstill yaw error −60 %.

### S4: forces anywhere (ADR), the S4 guard

- **Changes:**
  - `push_base` is replaced by `forces.omni_forces` with `schedule: single`: **one disturbance timer per robot at
    the validated push cadence** (every 4–8 s after the previous one ended);
  - each event is a push, kick or pull with weights 0.5 / 0.25 / 0.25 among the channels enabled for that robot;
  - ADR over 4 force dims;
  - S3's DR ranges are frozen (`carried`).

| dim | range | meaning |
|---|---|---|
| push_offset | 0–1 | push point anywhere in the trunk box (torque r × F) |
| push_vertical | 0–0.7 | sine of the push elevation, up or down |
| kick_force | 0–100 N | random 3-D force on a thigh / calf / wheel for 0.05–0.2 s |
| pull_force | 0–60 N | sustained horizontal base pull for 1–3 s |

- **Why one timer:** the earlier stage 3 ran three independent channels (~3× the disturbance density). The policy
  became defensive: turn yaw 0.24 → 0.38, obstacle speed −16 %.
- **Exit:** ADR complete for 500 iterations, never before 1,500.
- **The S4 guard** (`apply_s4_guard`, after selection), measured against S3's selected gate:
  - turn-while-moving yaw ≤ S3 + 0.03;
  - cruise ≥ S3 − 5 %;
  - falls not significantly worse (Wilson).

  If the winner fails, the S4 gate with the widest passing force ranges is used instead. If none passes, **S5
  continues from S3 with forces at nominal**, logged as `fallback: "S3, forces nominal"`.

### S5: latency 0–40 ms (ADR)

- **Changes:**
  - the actor observations `base_ang_vel`, `projected_gravity`, `joint_pos` and `joint_vel` are wrapped by
    `obs_delayed`;
  - actuator delay buffers: legs 1–8 substeps, **wheels 0–8**, hold 1;
  - an ADR dim `loop_latency_ms`, 20 → 40 ms (Δ 5);
  - S3 + S4 ranges frozen.
- **How latency is split** (`loop_latency_reset`, `split_loop_latency`):
  - each robot draws a total latency L per episode;
  - 30 % of non-boundary robots stay in the nominal 5–20 ms band (plus the reference robots, ≈ 40 %);
  - otherwise, with probability 0.5 (if L ≥ 25 ms), one 20 ms tick is spent on the sensor side and the rest on
    actuator lag at 5 ms substeps (capacity 8 = 40 ms).
- **Gates from S5 add** Terrain runs at 40 ms actuator delay and at 20 ms sensor + 20 ms actuator (8 seeds each).
- **Exit:** ADR complete for 1,000 iterations, never before 2,000.
- **Target:**
  - 40 ms falls ≤ 7 %. best_s2 measured 2.1 / 2.8 / 15.3 / 85 % falls at 0 / 20 / 40 / 60 ms;
  - 0 ms not worse than S4;
  - speed loss at 0 ms ≤ 3 %.

### S6: speed polish (optional; S5 ships if it fails)

- **Changes:**
  - the latency range is frozen at what S5 reached;
  - the wide forward kernel is added (std 2, weight 3);
  - the cap is set directly to **5.75** (step 1), then **6.0** (step 2), each for up to 1,750 iterations.
- **Acceptance per step** (`s6_accepts`, against S5's winner gate):
  - no lost audit check containing "smooth", "clearance", "quiet" or "self";
  - falls not significantly worse (Wilson);
  - 40 ms falls not higher.

  A rejected step ends S6, and the last accepted step (or S5) goes to `final`.
- **Why optional:** in the earlier lineage fix 10 gave +10 % obstacle cruise and held 6.0 m/s with 10 kg. But it lost
  6 smoothness / clearance audit checks and was more latency-sensitive.

---

## 5. The machinery: gates, exit rules, selection, freeze, guards

### 5.1 Gates (every 500 iterations, on CPU, while the GPU trains)

`gate()` writes everything to `logs/pipeline/<stage>/gates/<N>/`, one gate at a time, in a thread:

1. **export:** `scripts/export_deploy.py <ckpt> --out …/export --lat-acc 2.943` (clamp from the checkpoint, no
   governor);
2. **audit:** `scripts/deploy_audit.py --workers 3 --actuator-model xterra2026` (22 scenarios, 307 checks);
3. **speed probe:** `train/eval/speed_probe.py --cmds 4 5 5.5 --payloads 0 10 --actuator-model xterra2026`;
4. **Terrain.py:** `train/eval/terrain_headless.py`, gamma 1, official curve with flipped braking (`XT_ACT_LAW=xterra2026`),
   schedules cruise55 / stopgo / steer4, **24 seeds from 200 (72 runs)**, 12 workers;
5. **from S5:** two extra latency Terrain runs, 8 seeds each.

**`gate.json`** holds:
- falls / runs (Wilson CI), cruise speed on cruise55, per-schedule stats;
- audit pass / total, the list of failed checks;
- `audit_self_contact` (scenarios with self-contact ticks), `audit_falls`;
- `turn_yaw_err` (the "tracks wz" value of the turn scenario);
- latency falls (S5+).

### 5.2 "Improved" and the flat counter

A gate is **IMPROVED** if it has fewer falls than the best gate so far, or the same falls with cruise more than 2 %
faster (`improved()`).

Otherwise it counts toward `flat`, **but only once the stage's curriculum / ADR is done**. While ranges are still
widening, a non-improving gate is not counted ("let it learn").

### 5.3 How a stage ends (`run_stage`, checked every 60 s)

It ends at the first of:
1. **its exit criterion, held:** `command_ranges_at_max_1000`, `cap_at_max_1500` or `adr_complete_500/1000` must hold
   continuously for the stated number of iterations, and the stage must be past `min`;
2. **two flat gates** past `min`;
3. **the iteration cap**;
4. **a STOP file** (`logs/pipeline/STOP`): pipeline paused;
5. **a hard failure** (TensorBoard read every 5 minutes, after iteration 300). Any of:
   - a non-finite loss or reward;
   - value loss (last 50) > 5 × the stage median **and** action std up > 25 %;
   - mean reward (last 50) < 50 % of the stage peak.

   On a hard failure, gates from the last 500 iterations before the failure are dropped, and selection uses the
   earlier ones.

**If the trainer process dies**, it is resumed from the last checkpoint (`--resume`), up to 5 times. Resume restores
curriculum, ADR state and terrain levels.

### 5.4 Selection (end of every stage)

`select()`:
1. Keeps one record per checkpoint.
2. Prefers "clean" gates: **no audit self-contact and no audit fall**. Unclean ones are used only if nothing is clean.
3. Takes the **top 3 by (falls, −cruise)**.
4. Exports them and runs **96 seeds (200–295, 288 runs)** on all three together.
5. The winner has the fewest falls, then the faster cruise.

Results go to `logs/pipeline/<stage>/selection/selection.json`. S0's selection took ~20 minutes.

### 5.5 Freeze

See 2.3. After the freeze, `state.json` records `selected`, `selected_iter`, `cap` and the winner's numbers, and
`pipeline.log` gets a `SELECTED` line.

---

## 6. `final`: the fresh-seed decision, export and evaluation

`final()` runs automatically after S6, or after S5 if S6 is absent.

1. **Candidates:** the S5 winner, plus the accepted S6 step if there is one. Both are exported with their own cap.
2. **Fresh seeds, never used before:** 300–395 and 400–495 (96 each × 3 schedules), so **576 runs per policy**. The
   candidates and `baselines/best_s2` (governed `final.pt` and raw `final_nogov.pt`) run on the same seeds.
3. **Pick:** S6 unless its falls are significantly worse than S5's (S6's Wilson lower bound > S5's upper bound).
4. **Export** the pick to the repo-root `final.pt` and `deploy.yaml`, and to `submission/` (with `final_weights.pt`
   and `agent.yaml`).
5. **`evaluate_final`:**
   - audit under `xterra2026` and `auto` (the organisers' DC default);
   - speed probe at 3 / 4 / 5 / cap m/s with 0 and 10 kg;
   - actuator-latency sweep 0 / 20 / 40 / 60 ms (48 seeds × 3 schedules each);
   - the organisers' starter evaluation (`scripts/eval_hs_dhav1w.sh`);
   - `terrain_fresh.json`;
   - writes `logs/eval/EVALUATION.md` and `submission/MODEL_CARD.md`.
6. **After that,** `run` exits immediately on any restart ("pipeline already finished").

**`final` does not enforce the best_s2 bar.** It reports best_s2 next to the pick but exports the pick either way
(see 9.2 and 8.1).

---

## 7. Timeline and cut-offs

**Measured rates:**
- S0 averaged ~2.1 s/iteration, gates included.
- The handover's 4090 figures: 2.0 s/iteration (S0), 2.25 (S5), 3.2 with 12 sim workers alongside. S5 gates are
  heavier (latency runs).
- One stage boundary (last gate + selection + freeze) took ~20 minutes.

**Estimates:**
- **Remaining training:** 13,500–26,000 iterations × 2.1–2.5 s ≈ **7.9–18 h**.
- **Boundaries:** up to 7 (S1–S5, two S6 steps) × ~20–25 min ≈ 2.5–3 h.
- **`final`:** 2,304 fresh runs + a 576-run latency sweep + audits / probe / starter eval ≈ 1.3 h (scaled from S0's
  selection speed).

| From S1's start (Sun 29 Nov 16:23) | Estimate |
|---|---|
| fastest (every stage exits at its `min`) | `final.pt` ≈ **Mon 30 Nov ~04:00** |
| slowest (every stage runs to its cap) | `final.pt` ≈ **Mon 30 Nov ~13:30**; one more crash adds ~1.5 h |
| TRAINING_PLAN's own estimate | "2026-11-30 afternoon" |

The freeze is Tue 1 Dec evening, so the slowest case still leaves more than a day. These are estimates from measured
rates, not guarantees.

**Cut-offs** (recommended, not in the code):

| If | Then |
|---|---|
| S5 not selected by **Mon 30 Nov 22:00** | skip S6: when S6 starts, `touch logs/pipeline/STOP`, wait for `[S6_5.75] end: STOP file` in `pipeline.log`, then `systemctl --user stop xt-e2e` (else the unit restarts the orchestrator, see 9.4), `rm logs/pipeline/STOP`, then `$PY train/run_pipeline.py final`. `final` uses S5 only when no S6 step was accepted |
| a hard failure or pilot-style pause in S1–S5 | the pipeline pauses itself (`status: stopped`). Read `pipeline.log` and the last gates, decide, then resume with `train/launch.sh`. Changing configs mid-run breaks the "one reproducible run" claim: record any change in the provenance and the report |
| `final.pt` not exported by **Tue 1 Dec 12:00** | export the latest selected stage by hand (`scripts/export_deploy.py logs/pipeline/<S>/selected/model_<N>.pt --out <dir> --lat-acc 2.943`; copy `final.pt` and `deploy.yaml` to the root and `submission/`). It is still reproducible: the pipeline produces it when run up to that stage. Say so in the README and the report |

---

## 8. What is still up to you

### 8.1 Accept or reject the pipeline's `final.pt`

`final` exports automatically. Before you commit, compare `logs/pipeline/final/decision.json` and
`logs/eval/EVALUATION.md` with TRAINING_PLAN §5.5:

| metric | best_s2 | requirement |
|---|---|---|
| Terrain falls, pooled 576 fresh runs | 7/576 (1.2 %) under its old law; 31/288 raw under flipped braking | not significantly worse (Wilson); target lower |
| obstacle cruise / steer / stop-go | 3.66–3.70 / 3.80 / 2.44 m/s | ≥ |
| flat top speed 0 / 10 kg | 5.34 / 5.23 m/s | ≥ |
| standstill yaw error μ 0.4 / 1 / 1.6 | 0.044 / 0.092 / 0.113 | ≤ |
| turn-while-moving yaw error | 0.243 | ≤ |
| nosedive at a 2 m/s step | 0.113 rad | ≤ |
| audit | 283/307 | ≥, no lost self-clearance / hip / wheel-placement / smoothness / stand-drift check |
| 40 ms actuator-latency falls | 15.3 % | ≤ 7 % target |
| push 250 N at 1 / 3 / 5 m/s; force sweep | no fall; no fall at ×2 | same or better |
| CoT at 4 / 5 / 5.5 m/s | 0.47 / 0.48 / 0.51 | ≤ |

**Important:** best_s2 itself cannot be shipped (1.1). So "reject" does not mean "ship best_s2". It means:
- diagnose and fix within the pipeline (e.g. ship S5 instead of S6, or an earlier selected stage); or
- document the shortfall honestly in the report.

The root `final.pt` that exists right now is the **interim** best_s2 `final_nogov.pt`. **It must be replaced by the
pipeline's export before you push anything for evaluation** (README marks it "interim").

### 8.2 Things the pipeline does not do

- **Commit and push:** never automatic.
  - Commit `final.pt`, `deploy.yaml`, `submission/`, `logs/pipeline`, `logs/gates`, `logs/eval`, and the updated
    README and MODEL_CARD.
  - Never `logs/him_rsl_rl` (74 GB, ignored).
  - The guidelines evaluate "the latest commit".
- **README:** remove "interim"; the setup / train / eval commands must reproduce `final.pt`.
- **Report** (`report/team8914_technical_report.pdf`, 10 %) and **presentation**
  (`presentation/team8914_novelty_presentation.pdf`, 5 %): outline in `report/team8914_technical_report.md`. They must
  cover findings, experiments, ablations, setup, timeline, and **every public source with its licence** (guidelines
  §1.3). Write them while the run trains.
- **Check the shipped file:** `python runners/policy.py final.pt`, `scripts/export_final.py --check final.pt`,
  `scripts/eval_hs_dhav1w.sh final.pt`, plus a Terrain.py look by eye.

---

## 9. Things found in the code that you should know

These come from reading `9357cca`. None of them stops the run; each one can change what ships.

1. **The frozen cap is the cap of S1's *selected* checkpoint, not the highest cap S1 reached.**
   - `freeze()` reads the winner's own `xt_curriculum` ranges.
   - Selection ranks by falls first, so an earlier, slower S1 checkpoint can win. Then S2–S5 (`XT_E2E_CAP`) and
     `final.pt`'s clamp use that lower cap.
   - Likewise, if S1 never holds 5.5 for 1,500 iterations, it ends at 8,000 with whatever cap it has.
   - **Watch the forward cap in S1, and the `cap` in the S1 `SELECTED` line.** If it is below 5.5, decide before
     S2 runs long whether that is acceptable. Speed is the main judging criterion.
2. **`final` exports without checking the best_s2 bar** (6, 8.1). The decision is yours.
3. **The gate audit runs with `--workers 3`.** `deploy_audit.py` on this commit still writes shared scene files
   (`_scene_builder.write_scene`, no per-process name). The handover documents this race (it once produced 261/284).
   - Its self-contact / fall flags decide which checkpoints selection treats as "clean".
   - If a selection result looks odd, re-run that checkpoint's audit by hand with `--workers 1` and compare.
4. **Stopping during a stage with `Restart=on-failure`:** a STOP-file pause raises `SystemExit(<message>)` (exit code
   1). systemd then restarts the orchestrator after 60 s. It re-launches the trainer, sees STOP again within a
   minute and exits again, in a loop. **For a deliberate stop:** `touch STOP`, wait for the `end: STOP file` line,
   then `systemctl --user stop xt-e2e`. Resume: `rm logs/pipeline/STOP` and `train/launch.sh`.
5. **S6's second step anchors to S6_5.75, not to S5** (`run_s6` sets `spec["warm"] = prev`, and the anchor follows
   the warm start). TRAINING_PLAN says "anchor S5". This is a documentation mismatch; the behaviour is reasonable.
6. **Gates evaluate only the training law.** The config lists `actuator_laws: [xterra2026, xterra2026_dcbrake, auto]`,
   but `gate()` uses `xterra2026` only. `evaluate_final` adds `auto` (the organisers' DC default) for the audit, and
   `xterra2026_dcbrake` is not evaluated automatically. Since the hidden evaluator's law is unknown, run one Terrain
   and audit check of the final pick under `auto` and `xterra2026_dcbrake` by hand.
7. **Screening and selection share seeds 200–295.** Only `final` uses fresh seeds (300–495). That is by design (the
   lesson about "never judging on the seeds a reference was picked on"), but stage-level fall numbers are
   optimistic for that reason.
8. **The `anchored_ppo.py` docstring** still says the anchor defaults to `submission/final_weights.pt`. The code has
   no default and exits if `XT_ANCHOR_CKPT` is missing. This is documentation only.

---

## 10. Where reward tuning fits now

- **In this run: nowhere, by design.** One reward set from iteration 0 (best_s2's 33 terms + the fall penalty) is
  part of what makes the run reproducible and stops critic shocks at stage changes. Changing weights mid-run would:
  - make the run no longer "one config";
  - need a new provenance entry;
  - break the comparison between stages.
- **The group-multiplier search you proposed** (G1 body, G2 posture, G3 gait, G4 effort) fits **after the deadline**
  as its own reproducible pipeline configuration, e.g. a `reward_scales` block in `configs/pipeline.yaml` applied in
  `e2e_env_cfg._base()`. The candidates would be judged with the same gates and fresh seeds. Each candidate would
  then need its own run from S0, or at least from a stage whose start the repo reproduces. That is many hours per
  candidate, which is why it does not fit before 3 Dec.
- **What this run gives the report** without extra training:
  - per-stage reward breakdowns (`train/eval/reward_breakdown.py`);
  - the CG-term share per speed band;
  - the earlier lineage's ablations.

---

## 11. Commands

Run these on the training machine, from the repo root, with `PY=/home/team8914/miniconda3/envs/dhav/bin/python`.

```bash
$PY train/run_pipeline.py status          # stages, selected checkpoints, last 15 events
tail -f logs/pipeline/pipeline.log         # one line per gate / stage event
journalctl --user -u xt-e2e -f             # the service's own output
# TensorBoard: http://localhost:6006 -> CUSTOM SCALARS (all stages as one run, gate curves included)
cat logs/pipeline/S1/gates/<N>/gate.json   # one gate in full
cat logs/pipeline/S1/selection/selection.json
$PY train/run_pipeline.py gate S1 <ckpt>   # a gate by hand (48 seeds)
touch logs/pipeline/STOP                   # clean stop after the current checkpoint (then see 9.4)
train/launch.sh                            # install / resume (remove logs/pipeline/STOP first)
$PY train/run_pipeline.py final            # final decision + export, normally run automatically
```

**Simulation load:** gates use 12 workers. Do not start anything else CPU-heavy next to the run (≤ 14 workers in
total; 50 once froze the PC).

---

## 12. Glossary

| Term | Meaning here |
|---|---|
| warm start | new run from another checkpoint's actor + critic; fresh optimizer and iteration counter; with `XT_CARRY_CURRICULUM=1` also the curriculum, ADR state and terrain levels |
| selected checkpoint | the stage's winner on 96 seeds, copied to `logs/pipeline/<stage>/selected/` |
| anchor | KL-to-reference term (β 0.1) that keeps the policy near the previous stage's selected checkpoint |
| ADR | Automatic Domain Randomization: a randomisation range widens only when robots at its boundary succeed ≥ 95 % (relative to reference robots), narrows ≤ 80 % |
| carried ranges | ADR ranges reached by earlier stages, frozen (sampled but not moved) in later stages |
| cap | upper end of the forward command range; also the export clamp |
| flipped braking | braking torque limited by the same official curve as motoring (Review Meet: "for braking, flip the existing curve for now") |
| fresh seeds | Terrain.py seeds 300–495, used only for the final decision |
| best_s2 | the previous best policy (s2_v1 iteration 700); a baseline only, not reproducible by this repo |
