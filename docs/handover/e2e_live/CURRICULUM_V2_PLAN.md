# Curriculum v2: full plan for a from-scratch run on another PC (2026-11-30, nothing launched)

This document is self-contained for a second machine. It covers:
- everything run 1 taught us (29–30 Nov);
- the corrected curriculum;
- the complete reward set (all 39 terms, weights and parameters);
- the new **stateful LSTM** policy;
- slopes in every stage;
- the Discord review's asks;
- where branches G and I go.

Nothing here runs without the user's go.

---

## 0. Setup on the other PC

1. **Code.** Clone `team-8914/xterra_high_speed_challenge`, branch `scratch_run`, at the commit that contains this file.
   Everything else needed is in the repo:
   - `configs/pipeline.yaml`;
   - `xterra_loco/`;
   - `train/run_pipeline.py`;
   - the vendored evaluator `third_party/xterra_ultimate_test/` (pinned commit 6f3d298).
   
   Never use any other copy of `xterra_ultimate_test`.
2. **Environment.** Python 3.12 in a conda env with `requirements.txt` (mjlab 1.5.3, rsl_rl, torch with CUDA). Then
   `pip install -e .` and `OMP_NUM_THREADS=1 python -m pytest -q tests/`; all must pass before any training.
3. **Machine limits (scale to the PC).**
   - At most 2 GPU trainings at once (~9 GB each at 4096 envs).
   - CPU sim workers ≤ (cores − 4) and never more than 10 on a 32-core box (our PC crashed at 18).
   - `OMP_NUM_THREADS=1` for sim workers.
   - Use 4096 envs. If the GPU can't fit 4096, every run including controls uses the same smaller fleet.
4. **Persistence.** Run the pipeline as a systemd user unit (`train/launch.sh`, unit `xt-e2e`) with
   `loginctl enable-linger $USER`, so it survives logouts and reboots. A clean stop is `touch logs/pipeline/STOP`.
5. **What to copy from this PC (git-tracked).** `logs/pipeline/S0..S4/` (for the fallback), `baselines/best_s2/` (the
   final bar). Nothing from `logs/him_rsl_rl/` is needed for a fresh run.
6. **Benchmark first.** Run 50 iterations of the S0 task with the LSTM (section 3). Record seconds per iteration; the
   time budget in section 9 scales with it (our 4090 does ~2.2 s/it with the MLP).

---

## 1. What we did and what we learned

| item | result | lesson for v2 |
|---|---|---|
| S0–S4 (foundation, speed, 10 kg corner payload, motor/sensor ADR, forces anywhere) on the official leg curve with flipped braking | S4 model_1500: 9/288 broad falls, cruise 3.93 m/s, flat top 4.24/4.31 (0/10 kg) | the robustness stack works; keep S2–S4 as they are |
| **S1 speed cap (the mistake)** | the band ladder (promote only if the top-band error < 0.20) stalled at 4.44; **4.19 was then frozen for S2–S4** | the robustness stages never saw > 4.19 m/s; final.pt stops stroking above its cap (3.56 m/s at cmd 6) |
| S5 latency steps (25/30/35/40 ms) | the 25 ms step was rejected; nothing kept; final.pt falls 53 % at 40 ms | latency still open |
| S6 +0.25 m/s cap steps | 4.44 rejected (42/288 falls, more front/rear wheel contacts) | small cap steps on a frozen gait don't make speed |
| speed research | best_s2 (old lineage) does 5.87 m/s flat under OUR flipped-braking law | speed comes from the **stroke**: long and slow (3.2 Hz, thigh 0.35 rad), not short and fast (3.7 Hz, 0.22 rad) |
| **G** (cap 5.5 + ACS + anchor 0.3, 600 it from S4) | 10/288 falls, flat 4.73–4.89, cruise 3.66, wheel contacts 41 | ACS lets a high cap train without collapse, but the stroke stays short; plateau ≈ 5.0 |
| **I** (G 600 + `thigh_drive`, 700 it) | flat 5.46–5.51; **28/288 falls**; 30 % of time > half the peak thigh torque | the thigh stroke breaks 5.0 m/s, but bolted on AFTER robustness it costs stability: learn it early |
| B/B2 knee penalty, D/D+C self-contact penalty, F anchor to best_s2, H cap 5.5 alone | all failed and were removed | knee speed near its limit IS the thrust; don't anchor to non-reproducible policies |
| std convergence v1 (std 1.58→0.25, entropy 0, anchor scaled by the reference std) | 82/288 falls | anchor too weak at low std; exploration noise was part of the robustness. v2 (anchor at the current std + action perturbation) smoke-tested OK |
| Discord review (I m500 at 5.5) | 1 fall + 1 self-contact on a **25° slope at vx 5.5**; 15° vx 5.5 → only 2.45 m/s; 25° standstill creeps back 0.25 m/s; 25° vy +1 slides back 0.66 m/s; clearance, 10 kg payload and flat tracking good | **we never trained slopes**; also raise the speed range |
| vertical CG bound (S4Z, built 18:05) | COM 0.354 m at stance; S4 leaves 25–48 cm on 0.02 % of steps; weight screen started | cheap when the robot behaves, guards falls and crouches: use it from S0 |

---

## 2. Rules that do not change

- **Motor:** official XTerra leg curve τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω), flipped braking in
  all quadrants. Wheels on the DC law (14 N·m, 45 rad/s). No governor in exports.
- **Constants:** `dhav1w_constants.py` is the single source of truth (import it, no literals).
- **No changes** to URDF/MJCF, PD gains, I/O, stance or posture.
- **Fall penalty:** −250 per fall from S1 (none in S0).
- **Action std:** mean action std must end < 0.3, via the convergence stage, which is LAST.
- **Judging:** 288 broad runs with Wilson CIs, never 72; fresh seeds 300–495 only in `final`.

---

## 3. Policy: stateful LSTM (new)

| item | value |
|---|---|
| actor input | per step the 360-d stack of the last **6 frames** × 60 (as now: command 3, base ang vel 3, projected gravity 3, joint pos 16 (wheel entries zeroed), joint vel 16, last action 16, pose command 3 = 60, in `deploy.yaml` order) |
| actor | LSTM (1 layer, hidden 256) on the 360-d input → MLP 512-256-128 (ELU) → 16 actions. rsl_rl `rnn_type: lstm`, `rnn_hidden_dim: 256`, `rnn_num_layers: 1` |
| critic | same LSTM shape on the critic group (414 + `com_height` = 415-d, privileged; see section 4) |
| **memory** | **stateful, never cleared**: the hidden state is NOT reset at episode end, in training or in deployment. In rsl_rl the memory is reset on `dones` by default, so that reset has to be switched off (a flag in the runner, e.g. `XT_RNN_KEEP_STATE=1`, used in training AND export) |
| training horizon | **`num_steps_per_env` 24 → 64** (1.28 s). rsl_rl's truncated BPTT only backpropagates within one rollout, so 24 steps (0.48 s) would cap what the LSTM *learns* to remember; 64 covers payload / friction / slope identification. Keep the PPO batch the same: 4096 envs × 64 steps, `num_mini_batches` 8 → 16 (so each mini-batch stays ~same size), 5 epochs, lr 1e-3 adaptive, entropy 0.01 (0 only in S7). Hidden states are stored at rollout start and detached, as rsl_rl does |
| **zero-state starts** | memory is stateful and not cleared on reset, EXCEPT a random **7 % of resets start from h = c = 0** (`XT_RNN_ZERO_FRAC=0.07`). Reason: the robot starts from zeros at power-on (standing start of the 100 m dash); without these the zero state would be out of distribution. Additionally, the deploy runner holds a 1 s stand-still command after power-on before the dash command |
| deployment | `final.pt` = TorchScript actor with `(obs, h, c) → (action, h, c)` (command clamp + lateral-acceleration envelope kept in front); `runners/policy.py` / `run_policy.py` keep h, c across the whole run, zeros at power-on, never reset |
| warm starts | stage to stage as now (actor + critic weights; LSTM weights included) |

Consequences to handle before launch:
- the MLP-only loader in `runners/policy.py` and `scripts/export_deploy.py` must learn the LSTM path;
- the symmetry augmentation (`symmetry_dhav1w`) must mirror sequences, not single steps (or be turned off for the
  LSTM; decide after the smoke test);
- the KL anchor (`AnchoredPPO`) must evaluate the reference with the same hidden state.

Add tests: export round-trip; hidden state carried across a reset; the zero-state fraction (~7 % of resets); identical
action sequences from TorchScript and the training actor over 200 steps with the same h, c.

Expected effects (set the gates' expectations): the first ~0.5 s after a training respawn looks worse in the curves
(stale memory, by design: it trains re-adaptation); iteration time grows with the LSTM and the 64-step rollout:
measure in section 0 step 6.

---

## 4. Reward terms (complete)

These are the weights as built for stage S4Z today (`load_env_cfg('...E2E-S4Z')`), plus the v2 additions. Per-step
reward = weight × term × step_dt (0.02 s). "From" = first stage the term is active.

### 4.1 Tracking (anchor group)
| term | weight | function / parameters | from |
|---|---|---|---|
| `track_lin_vel_x_exp` | +2.0 | `track_lin_vel_x_speed_scaled`, std 0.5, scale max(1, 1 + 0.5(\|vx_cmd\| − 3.44)) | S0 |
| `track_lin_vel_x_progress` | +2.0 | capped forward progress, v_gate 1.0 | S0 |
| `track_lin_vel_y_exp` | +2.0 | std 0.5 | S0 |
| `track_ang_vel_z_exp` | +3.0 | std 0.5 | S0 |
| `track_lin_vel_x_wide` | +3.0 | wide kernel std 2.0, only for cmd > 3.44 (old S6 term) | **S1** (v2: moved up) |

### 4.2 Body stability (G1)
| term | weight | parameters | from |
|---|---|---|---|
| `lin_vel_z_l2` | −2.0 | | S0 |
| `ang_vel_xy_l2` | −0.05 | | S0 |
| `flat_orientation_l2` | −2.0 | projected gravity xy² | S0 |
| `upward` | +1.0 | | S0 |
| `nose_down_rate` | −0.4 | | S0 |
| `ride_attitude_rate` | −2.462 | deadband 0.8, hold 0.6 s, wheel-edge contact ≥ 30 N, tilt 45° | S0 |
| `cg_circle` | −1.0 | COM ground projection outside a 0.07 m circle around the wheel-rectangle centre, quadratic | S0 |
| `cg_rate` | −1.0 | rate of that offset (m/s) | S0 |
| **`com_height_bound`** (new) | **−10** (provisional; S4Z screen picks) | COM height above ground h: 0 in [0.25, 0.48]; (0.25−h)/0.05 down to 0.20, then 1 + ((0.20−h)/0.05)²; mirrored 0.48→0.53 | **S0** |
| **`com_height_rate`** (new) | **−1** (provisional; must stay below the bound's weight) | \|dh/dt\| m/s, 0 on an episode's first step | **S0** |

### 4.3 Posture (G2)
| term | weight | parameters | from |
|---|---|---|---|
| `joint_pos_penalty` | −1.0 | speed-scaled: stand-still ×5, vel threshold 0.5, cmd threshold 0.1, eased 3.0→3.44 to s_min 0.2 | S0 |
| `joint_deviation_hip` | −0.1 | L1 on hip deviation | S0 |
| `joint_mirror` | −0.05 | diagonal pairs FR↔RL, FL↔RR | S0 |
| `stand_still` | −2.0 | L1, cmd threshold 0.1 | S0 |

### 4.4 Gait / obstacles (G3)
| term | weight | parameters | from |
|---|---|---|---|
| `feet_air_time_step` | +1.0 | threshold 1/3 s, only when vx ≤ 1.0 or \|vy\| ≥ 0.2 or \|wz\| ≥ 0.3 | S0 |
| `feet_air_time_variance` | −1.0 | | S0 |
| `diagonal_pair_gait` | +1.2 | above v0 3.44 | S0 |
| `stroke_headroom` | +0.7 | wheel target 3.0 m/s, σ 0.5, above 3.44 | S0 |
| `stumble_reflex` | +2.0 | contact ≥ 30 N, ratio 2, 3 frames, 0.3 s window, lift target 0.12 m | S0 |
| **`thigh_drive`** (branch I) | **+3.0** | mean over thighs of min(\|dq\|/24.3, 0.6), only when cmd > 3.44 | **S1** (v2: moved from the end) |

### 4.5 Effort / smoothness (G4)
| term | weight | parameters | from |
|---|---|---|---|
| `joint_torques_l2` | −2.5e-5 | legs | S0 |
| `joint_acc_l2` | −2.5e-7 | legs | S0 |
| `joint_acc_wheel_l2` | −2.5e-9 | wheels | S0 |
| `joint_power` | −2e-5 | \|τ·ω\| | S0 |
| `action_rate_l2` | −0.01 | | S0 |
| `smoothness_legs` | −0.01 | 2nd-order action smoothness, leg position terms | S0 |
| `contact_forces` | −1.5e-4 | wheel contact force above 150 N | S0 |

### 4.6 Constraints (fixed weights, never scaled)
| term | weight | parameters | from |
|---|---|---|---|
| `base_height` | −100 | deadband ±0.05 around stance 0.44049 m, above terrain scan | S0 |
| `cg_outside` | −10 | COM projection outside the wheel rectangle, per 0.05 m | S0 |
| `joint_pos_limits` | −5 | | S0 |
| `soft_torque_limit` | −5 | above 75 % of the plant's available torque | S0 |
| `undesired_contacts` | −1 | leg-ground touch > 1 N | S0 |
| `self_clearance` | −1 | self-clearance margin 0.02 m | S0 |
| `fall_penalty` | −250 per fall (weight −12500 × step_dt) | 70° tilt or trunk contact | S1 |

### 4.7 Slope terms (new, active on slope tiles only)
| term | weight | definition | from |
|---|---|---|---|
| `slope_hold_drift` | −2.0 (screen 1/2/4) | \|v_body_xy\| while \|cmd\| < 0.1 on a slope tile (25° standstill creeps back) | S0 |
| `slope_slip_lateral` | −1.0 (screen 0.5/1/2) | backward/downhill drift (velocity component down the fall line) while commanded vy ≠ 0 (25° vy+1 slides back) | S1 |

Tip-over control on the steep ramp comes from `flat_orientation`, the CG terms and `fall_penalty`, now that slopes
exist in training. There is no posture/stance term (rule).

### 4.8 Heading-drift correction (new, unlocks once yaw is learned)
| term | weight | definition | from |
|---|---|---|---|
| `heading_drift` | −1.0 (screen 0.5/1/2) | while \|wz_cmd\| < 0.05: \|ψ − ψ_ref\| (rad, wrapped), where ψ_ref is the heading latched when the yaw command last went to ~0 (re-latched at every command resample and reset). Penalises slow heading drift that velocity tracking misses (tiny wz errors integrate into a curved path over 100 m) | **unlock** (below) |
| `lateral_drift` | −0.5 (screen 0.25/0.5/1) | while \|vy_cmd\| < 0.05 and \|wz_cmd\| < 0.05: \|y displacement in the latched heading frame\| per second (m/s), i.e. the robot's sideways creep off its straight line | **unlock** |

**Unlock rule (per training run, checked every curriculum update):** both terms switch on when yaw is learned:
- the yaw command range has reached ±1.5 (`max_yaw`);
- the mean `track_ang_vel_z_exp` reward ≥ 0.8 × its weight;
- both hold for 500 consecutive iterations.

The unlock iteration is stored in the curriculum state (`_xt_speed_drift_unlock`, so it survives resume and warm
start). Once unlocked, the terms stay on in every later stage. In run 1, S0's yaw stalled at ±1.0 and was then held at
±1.5 from S1 (`fixed_axes`). So in practice the unlock happens early in S1. If it hasn't happened by S1's end, it is
forced on at S2's start and logged as a `[decision]`.

The 100 m dash is a straight run where heading drift costs distance and lane. Both terms use only the robot's own
pose (privileged in training, nothing new in the actor input).

**Terminations (unchanged):** `time_out`, `base_contact`, `bad_root_state`, `fell_over` (70°), `self_collision`,
`nonfinite_obs`, `off_grid`.

---

## 4.9 Critic warm-up whenever a reward term is added (every stage, every unlock)
A new term changes the return. The warm-started critic then predicts the old return, the first advantages are biased,
and the actor gets pushed by critic error. This was the ~50-iteration transient seen at run-1 stage starts. So, at
**every stage start that adds or re-weights a term, and at every unlock (`heading_drift`, slope terms, …)**:
1. **Critic-only phase:** for `critic_warmup_iters` = **50 iterations** the actor is frozen. Collect rollouts with the
   current policy; update only the value function (no policy gradient, no std change, entropy 0, KL anchor
   irrelevant). The iteration counter, curriculum and ADR keep running.
2. **Weight ramp:** the new term's weight then ramps linearly 0 → full over **200 iterations**, while the actor trains
   normally.
3. **Logged:** `Train/critic_warmup` (1 during phase 1), `Train/new_term_scale` per ramped term, and the value loss.
   The phase is done when the value loss is back within 1.5× its pre-change level (cap 150 iterations, then go on and
   log it).

Implementation: a `CriticWarmup` hook in `AnchoredPPO.update()` (skip the surrogate loss while active), driven by the
runner from a per-term schedule in the curriculum state, so it survives resume. Config:
`training.critic_warmup: {iters: 50, max_iters: 150, value_loss_ratio: 1.5, ramp_iters: 200}`. Applies at S0 too for
the terms that start disabled. A fresh S0 critic has nothing to warm, so it is skipped at iteration 0.

## 5. Commands and speed caps (corrected)

| stage | forward range | vy / yaw | mechanism |
|---|---|---|---|
| S0 | start ±1.0 → widen to −1.5 … 3.44 (wheel limit) | start ±0.5 / ±1.0 → ±1.0 / ±1.5 | legged_gym rule (tracking > 0.8 × weight) as now |
| **S1** | **−1.5 … 5.5 from the start** | fixed ±1.0 / ±1.5 | **ACS (branch G):** a new forward command ≤ the robot's current speed + 1.0 m/s, never below 4.44; **20 % at-cap lane** |
| **S2–S5** | **−1.5 … 5.5 kept** (no freezing at the S1 band value) | ±1.0 / ±1.5 | ACS + at-cap lane kept |
| S6 (optional) | 5.5 → 6.0 if headroom | | fixed cap + ACS |

---

## 6. Terrain: ramps in every stage

- Add `HfPyramidSlopedTerrainCfg` and its inverse (already used in `phase1_highspeed_env_cfg.py`) to the E2E terrain
  generator:
  - S0: **15 % of tiles**, slope 0 → 15° by terrain level;
  - S1 onward: **20 %**, 0 → 25°.
  
  The rest stays as now (flat, rough ≤ 10 cm, boxes).
- **In every iteration a fixed share of robots practise the ramp:** the slope tiles are assigned by robot index
  (≥ 15–20 % of envs always on a slope column), not only by random spawn. That way every PPO batch contains ramp data.
- Slope command mix on those robots:
  - 30 % top-speed up/down the fall line (vx = cap; the review's fall case);
  - 25 % lateral traverse (vy ±1);
  - 25 % standstill (hold);
  - 20 % yaw ±1.5.
- The terrain curriculum (`terrain_levels`) raises the slope with level as for the other tiles.

---

## 7. Stages

| stage | adds | warm | KL anchor | exit / iterations |
|---|---|---|---|---|
| S0 | foundation, LSTM, all G1–G4 terms + CG vertical bound + COM critic input, slopes 15 % ≤ 15°, slope_hold_drift, friction 0.3–1.6 | – | – | ranges at target 1000 it; 6000–9000 |
| S1 | cap 5.5 + ACS + at-cap lane, `thigh_drive`, wide-x kernel, fall −250, slopes 20 % ≤ 25° + slope command mix, slope_slip_lateral, friction 0.15–1.6 | S0 | – | top band held 1500 it; 5000–6000 |
| S2 | 10 kg corner payload lane (30 % of draws at ±7/±7 cm) | S1 | 0.1 | 2 flat gates; 1500–3000 |
| S3 | motor/body/sensor ADR (kp, kd, effort, motor noise, mass, damping, wheel μ, obs noise) | S2 | 0.1 | ADR complete 500; 1500–3500 |
| S4 | forces anywhere (push/kick/pull ADR) | S3 | 0.1 | ADR complete 500; 1500–3000 |
| S5 | loop latency 20→40 ms in steps | S4 | 0.1 | first rejected step ends it |
| S6 (optional) | speed polish at cap 5.5–6.0 (no new stroke terms) | S5 | 0.1 | |
| **S7** | **std convergence v2**: std → 0.25 over 1000 it, entropy 0, anchor scaled by the current std, action perturbation k = 1.0 | last | 0.3 to its start | std < 0.3 + 288 runs not worse |
| final | fresh seeds 300–495 vs best_s2, slope screen, 40 ms, std check | | | |

**G and I:** G's ACS + cap 5.5 and I's `thigh_drive` enter at **S1** and stay through S2–S5, so every robustness stage
hardens the fast stroke. The run-1 G and I checkpoints are evidence only.

---

## 8. Gates and selection

Every 500 iterations:
- export;
- deploy audit (official law);
- 72-run broad screen (288 at selection);
- **slope screen** (new `train/eval/slope_probe.py`): 15° / 25° ramps × {vx 5.5, standstill, vy +1, yaw +1.5}, counting falls, self-contact, delivered speed and slip-back;
- COM-height probe (`train/eval/com_height_probe.py`);
- flat speed probe at 5.5 (0/10 kg);
- front/rear wheel self-contact probe;
- sustained thigh torque (`train/eval/torque_rms_probe.py`).

From S5, also 40 ms latency.

**Selection (organiser gate first):**
1. No self-contact.
2. Broad and slope falls not significantly worse than the previous stage (Wilson, 288 runs).
3. Then speed.
4. Then CoT.

---

## 9. Order of work and time

1. **Finish the vertical-CG weight screen** (S4Z: CTRL / A 5/0.5 / B 20/1 / C 50/3, 300 it each) and fix the weights.
2. **Build and test:**
   - LSTM stateful actor/critic and export;
   - slope tiles + per-robot ramp share + slope command mix;
   - the two slope terms;
   - CG terms in `_base` (from S0);
   - S1 config (ACS, `thigh_drive`, wide-x, cap 5.5 kept through S5);
   - S7 stage in `run_pipeline.py`;
   - `slope_probe.py`.
3. **Smoke** (50 it per stage task), then **offline checks** (300 it, from scratch S0 for the LSTM; ramp share and
   slope weights screen).
4. **User review**, then the full run. Budget with the MLP on a 4090: ~26k iterations × 2.2 s ≈ 16 h + gates. The LSTM
   is slower; take the measured s/it from step 6 of section 0. Repo freeze 1 Dec evening is unconfirmed: if it
   doesn't fit, the fallback is warm from S4 model_1500 (MLP) and skip the LSTM.

---

## 10. Implementation map (for the agent that builds this)
| change | file(s) | test |
|---|---|---|
| LSTM actor/critic, stateful, zero-state fraction, 64-step rollout | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` (rnn_type lstm, hidden 256, num_steps_per_env 64, mini-batches 16), `xterra_loco/mjlab/rl/runner.py` (skip memory reset on dones; zero 7 %), `anchored_ppo.py` (anchor reference with the same h, c) | new `tests/test_lstm_policy.py` |
| symmetry with sequences (or off) | `xterra_loco/mjlab/tasks/velocity/mdp/symmetry_dhav1w.py` | mirror test on a sequence |
| export / deploy | `scripts/export_deploy.py`, `scripts/export_final.py`, `runners/policy.py`, `runners/run_policy.py` | round-trip + `export_final.py --check` |
| CG vertical terms from S0 + COM critic input | move `_add_cg_height` from S4Z into `_base()` in `e2e_env_cfg.py` (terms already in `mdp/deploy_terms.py`) | `tests/test_com_height.py` adapted |
| `thigh_drive`, wide-x, ACS, cap 5.5 + at-cap lane from S1, kept S2–S5 | `e2e_env_cfg.py` (S1 block; `_set_cap` uses 5.5 instead of the frozen S1 cap), `configs/pipeline.yaml` (`command`, `reward`) | stage env tests |
| slope tiles, per-robot ramp share, slope command mix, slope terms | `deploy_env_cfg.py` terrain generator (`HfPyramidSlopedTerrainCfg` ×2 as in `phase1_highspeed_env_cfg.py`), new command term in `mdp/commands.py`, terms in `mdp/deploy_terms.py`, weights in `configs/pipeline.yaml` | terrain share + term value tests |
| slope screen | new `train/eval/slope_probe.py`; called from `run_pipeline.gate()` | probe smoke |
| S7 convergence stage | `configs/pipeline.yaml` stage list + `run_pipeline.py` (env `XT_STD_ANNEAL`, `XT_ENTROPY_COEF=0`, `XT_ANCHOR_SCALE=current`, `XT_STD_TIMING=after`, `XT_ACT_PERTURB=1.0`) | stage env test |
| heading / lateral drift terms + unlock rule (stored in curriculum state) | `mdp/deploy_terms.py` (terms, latched heading), `mdp/curriculums.py` (unlock check), `configs/pipeline.yaml` (`reward.drift`) | latch / wrap / unlock tests |
| critic warm-up + weight ramp on every new term / unlock / stage start | `xterra_loco/mjlab/rl/anchored_ppo.py` (actor frozen while active), `runner.py` (schedule, survives resume), `configs/pipeline.yaml` (`training.critic_warmup`) | warm-up freezes actor params; ramp values; resume keeps schedule |
| re-enable `final` (`final.enabled: true`) with the slope screen and std check | `run_pipeline.final()` | final unit tests |

Constants come only from `dhav1w_constants.py`; all weights live in `configs/pipeline.yaml`; every change has a test;
`OMP_NUM_THREADS=1 python -m pytest -q tests/` must pass before any launch, and nothing launches without the user's go.

## 11. Open decisions for the user
1. LSTM hidden size (256 proposed), and symmetry augmentation with sequences: keep or drop.
2. Ramp share (15/20 %) and max angle (25°).
3. Slope term weights after the screen; `thigh_drive` weight in S1 (3 as in I).
4. Keep S5 latency and S6 in this run.

---

## 12. Rules for the agent that builds and runs this (repo structure, logging, context)

### 12.1 Working rules (from the user, binding)
- **Ask first** before launching, restarting or stopping any training; before changing a config or reward; before
  committing or pushing. Building something is not permission to run it. Push: "not now" until told otherwise.
- **Diagnose before changing:** measured cause → research → offline validation (288 broad runs with Wilson CIs, never
  a 72-run screen) → user review. Never ship something that degrades the policy.
- **Watch** running jobs every 20–25 min. Report results leading with regressions. No changes without a diagnosis.
- **Never stop** someone else's GPU job, or a unit you did not start (`systemctl --user list-units 'xt-*'` shows them).
- **Compute:** ≤ 2 GPU trainings, ≤ ~10 sim workers (scale to the PC), `OMP_NUM_THREADS=1` for sim workers.
- **Submission:** follow `xTerra Endterm Submission Guidelines.pdf` word for word (including its directory layout),
  `XTerra Robotics Review Meet-1.pdf`, and the organisers' gate (stability, smoothness, no self-collision, tracking;
  then speed and CoT). The organisers evaluate the latest commit. Logs must include TensorBoard event files.

### 12.2 Repository structure (what lives where)
| path | what | git |
|---|---|---|
| `configs/pipeline.yaml` | the ONLY training config: stages, rewards, commands, ADR, gates | tracked |
| `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` | single source of truth for physical constants (import, never write literals such as 3.44 or 38.71; `tests/test_constants_consistency.py` enforces it) | tracked |
| `xterra_loco/` | organisers' package: env code stays here (moving it breaks their paths). Stage builder `.../config/dhav1w/e2e_env_cfg.py`, terms `.../mdp/deploy_terms.py`, ADR `mdp/adr.py`, forces `mdp/forces.py`, PPO / anchor / warm start `xterra_loco/mjlab/rl/` | tracked |
| `train/run_pipeline.py` | orchestrator: `plan`, `run`, `status`, `gate`, `final`, `adopt` | tracked |
| `train/eval/` | eval tools (terrain_broad, speed_probe, com_height_probe, selfcol/ww probes, torque_rms_probe, fall_diagnosis, tb_sync) | tracked |
| `train/branches/` | offline-run launchers / evaluators (runs named `branch_*`) | tracked |
| `third_party/xterra_ultimate_test/` | vendored Terrain.py stress test, pinned 6f3d298, **never modify**; never use any other copy | tracked |
| `logs/pipeline/` | the pipeline's curated record: `state.json`, `pipeline.log`, per stage `gates/`, `selection/`, `selected/` (frozen winner + params + `carried_ranges.json`), `runs/` (params + tfevents), `provenance/<ts>/` (config, git head, code snapshot) | **tracked** (commit it) |
| `logs/him_rsl_rl/` | raw training run dirs (checkpoints) | git-ignored, never commit |
| `logs/branches/` | offline runs' logs and evals | git-ignored |
| `logs/tensorboard/pipeline` | merged curves of all stages (`tb_sync.py`, x = cumulative iteration) | per the guidelines |
| `final.pt`, `deploy.yaml`, `submission/`, `logs/eval/EVALUATION.md`, `MODEL_CARD.md` | written ONLY by `run_pipeline.py final` | tracked |
| `docs/handover/e2e_live/` | living docs; **`AGENT_CONTEXT.md` is the state file** | tracked |
| root PDFs, `hf.npy`, `watch.sh` | don't commit PDFs unless asked; `hf.npy` / `watch.sh` are strays (ask before removing) | |

### 12.3 Logging and state (do not skip)
- **`docs/handover/e2e_live/AGENT_CONTEXT.md`:** after EVERY event (launch, result, decision, incident), append to its
  event log and bump its "Last updated" line. The user may switch agents at any time; this file must hold the whole
  state (what runs, unit names, logs, next steps, open decisions).
- **Pipeline decisions:** with the orchestrator STOPPED, run
  `python - <<'EOF' … rp.log(st, "[decision] <who, when, what, why>"); rp.save_state(st) EOF`. Use `[recovery]` for
  fixes after a crash.
- **`logs/pipeline/state.json`** is written with fsync + `.bak`. Back it up (`state.json.pre_<what>_<date>`) before any
  hand edit, and only edit it with the orchestrator stopped.
- **Archiving a stage or run:**
  - MOVE it out of `logs/him_rsl_rl/` and `logs/pipeline/<stage>/` into `logs/pipeline/_superseded_<date>_<what>/`.
  - Never rename in place: `run_dirs()` globs `*_e2e_<TAG>*` and once resumed from an archive.
  - Remove the stage's key from `state.json` and log a `[decision]`.
- **Offline runs:** run names start with `branch_` (never matched by the pipeline). Write per-run configs to
  `logs/branches/<group>/<run>/` instead of env-var overrides (env vars leak into other runs).
- **Long jobs:** run them as systemd user units (`systemd-run --user --unit xt-<name> …` or `train/launch.sh`), with
  logs in a file, so they survive the app or terminal closing. Background `until` loops are better than short polling.
- **TensorBoard:** units `xt-e2e-tbsync` (merges stage curves; restart it after changing `tb_sync.py`) and `xt-e2e-tb`
  (:6006).
- **Memory / reports:** results go to AGENT_CONTEXT plus a dated findings file. Nothing important may exist only in
  chat.

### 12.4 Code-change rules
- Python loads code at process start. A code change needs an orchestrator restart **right after a checkpoint**
  (save_interval 100), **never during a stage-end selection**. Log it. Then check the new run dir's `params/env.yaml`
  matches the previous segment.
- Change training only at a stage boundary, through `configs/pipeline.yaml`.
- **Never edit a bash script while a unit runs it** (bash reads scripts incrementally). Write a new script and swap
  units. A queued script redirecting into a log truncates a live log of the same name.
- Every change gets a test, and `OMP_NUM_THREADS=1 python -m pytest -q tests/` must pass before any launch. Tests that
  exercise the old S5/S6 orchestration use `tests/legacy_stages.py`.
- **Motor law:**
  - training law = `xterra2026` (official curve, flipped braking) everywhere, in training, gates and audits;
  - `xterra2026_dcbrake` and `auto` are for comparisons only;
  - no governor in any export.
- No URDF/MJCF, PD gain, I/O, stance or posture changes (never lower the stance for stability).
- The `fine_tuning` branch is not a code source (old law, governor, forbidden paths).

### 12.5 Known gotchas
- Terrain.py workers run with cwd = the vendored evaluator, which has its own `xterra_loco`. Anything our tools need
  from our package must be loaded by path, not imported.
- `terrain_headless.run_one` rewrites `sys.argv`: never write outputs to `sys.argv[...]` afterwards.
- A gate with 0 Terrain runs is invalid (`gate_valid()`). Never read 0 falls / 0 runs as an improvement.
- `--max_iterations N` saves `model_<N-1>.pt`.
- Env-var reads at import:
  - `XT_ANCHOR_BETA` is read at import of `rl_cfg.py` and needs `XT_ANCHOR_CKPT`;
  - `XT_E2E_CONFIG` is read once at import of the env builder (tests patch `E.CONFIG_PATH`).
- Warm start resets iteration and optimizer. Only `XT_CARRY_CURRICULUM=1` carries curriculum, ADR and terrain levels.
  Warm start is strict, except `pad_critic_input` (critic input appended LAST may be wider).
- Event and curriculum ADR `dims` must be the same dict.
- `deploy_audit.py` has a scene-file race: never run two audits on one scene at once.
- Training-side curves are not comparable across stages. Compare policies with `track_probe.py` / `com_height_probe.py`
  in one fixed env, and judge falls on 288 runs (fresh seeds only in `final`).
- The latency sweep's "0 ms" row is out of distribution (Terrain.py's default is 1 ms).
- Never push a `final.pt` the repo cannot reproduce from `run_pipeline.py run`.

### 12.6 Context the new agent needs
- **Team and task:** Team 8914, xTerra high-speed challenge (Inter IIT Tech Meet 15).
  - One blind PPO policy for the DHAV-Hy / Dhav1w wheel-legged quadruped: 50 Hz, 360-d input (6 × 60), 16-d output
    (12 leg position targets with scales hip 0.125 / thigh 0.25 / calf 0.25 rad, plus 4 wheel velocity targets with
    scale 5 and clip 45 rad/s).
  - Scoring: 25 % hidden sim, 60 % real 100 m dash (standing start, grass, 2 attempts, a fall = no re-run), 5 %
    novelty (our CG bound), 10 % report.
- **Deadline:** repo freeze 1 Dec evening (unconfirmed), submission 3 Dec.
- **Current shipped policy:** `final.pt` = S4 model_1500 with a 4.19 m/s clamp; 9/288 broad falls; mean action std
  1.58 (must end < 0.3).
- **Reference numbers to beat:** S4 model_1500 9/288 falls, cruise 3.93, flat top 4.24/4.31; best_s2 (old lineage)
  5.87 m/s flat but 31/288 falls under our law; branch I 5.5 m/s flat but 28/288 falls.
- **Read first:** this file, then `AGENT_CONTEXT.md`, `SPEED_RESEARCH.md`, `STD_CONVERGENCE.md`,
  `FINE_TUNING_COMPAT.md` (why the fine_tuning code is not used), and `CLAUDE.md` at the repo root.
