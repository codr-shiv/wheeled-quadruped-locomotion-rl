# Curriculum v2: full plan for a from-scratch stateful-LSTM run (revised 2026-12-01, nothing launched)

Self-contained for a second machine. **Revision of 1 Dec** (the original is kept as
`CURRICULUM_V2_PLAN.orig_20261201.md`). What changed:
- the target forward cap is now **7.0 m/s**;
- CG: **vertical height bound only** (no rate term), the **COM height as a critic input**, and the horizontal CG guard
  on contact points projected along gravity;
- the slope design is rebuilt from the measured root causes of the failed S4S stage;
- the 4 cm same-side wheel clearance floor;
- the convergence evidence;
- a stateful LSTM, specified exactly.

Nothing here runs without the user's go.

---

## 0. Setup on the other PC
1. **Code.**
   - Clone `team-8914/xterra_high_speed_challenge`, branch `scratch_run`, at the commit that contains this file.
   - Everything needed is in the repo: `configs/pipeline.yaml`, `xterra_loco/`, `train/run_pipeline.py`, the vendored
     evaluator `third_party/xterra_ultimate_test/` (pinned 6f3d298).
   - Never use any other copy of `xterra_ultimate_test`.
2. **Environment.** Python 3.12 conda env, `requirements.txt` (mjlab 1.5.3, rsl_rl, CUDA torch), then `pip install -e .`
   and `OMP_NUM_THREADS=1 python -m pytest -q tests/`. All tests must pass before any training.
3. **Machine limits.**
   - ≤ 2 GPU trainings at once (~9 GB each at 4096 envs). Two runs share the GPU by time-slicing: each slows ~2.3×,
     so there is no total speed-up.
   - CPU sim workers ≤ min(cores − 4, 10). `OMP_NUM_THREADS=1` for sim workers.
   - 4096 envs. If the GPU can't fit them, every run including the controls uses the same smaller fleet.
4. **Persistence.** systemd user units (`train/launch.sh` → `xt-e2e`; `loginctl enable-linger $USER`). Clean stop:
   `touch logs/pipeline/STOP`.
5. **Copy (git-tracked).** `logs/pipeline/S0..S4/` (fallback and reference), `baselines/best_s2/`.
6. **Benchmark first.** 50 iterations of the S0 task with the LSTM. Record s/it; the time budget (section 9) scales
   with it. Our 4090: MLP 2.15 s/it alone.

---

## 1. What run 1 and the 30 Nov – 1 Dec experiments taught us (measured)
| item | result | lesson for v2 |
|---|---|---|
| S0–S4 (foundation, speed, 10 kg corner payload, motor/sensor ADR, forces anywhere), official curve + flipped braking | **S4 model_1500: 9/288 broad falls, cruise 3.93, flat 4.24/4.31** (0/10 kg). S4's other checkpoints (500 / 1000): 35–36/288 | the robustness stack works; checkpoint quality varies a lot → always select on 288 runs |
| S1 speed cap | band ladder stalled at 4.44; 4.19 frozen for S2–S4 | never freeze the cap below the target; use ACS (below) from S1 |
| S5 latency steps / S6 +0.25 cap steps | both rejected (40 ms: 53 % falls; 4.44: 42/288) | latency still open; small cap steps on a frozen gait don't give speed |
| speed (best_s2 under our law) | 5.87 m/s flat with a long slow stroke (3.2 Hz, thigh 0.35 rad) | speed = stroke length, not frequency |
| G (cap 5.5 + ACS + anchor 0.3) | 10/288, flat 4.73–4.89, plateau ≈ 5.0, wheel contacts 41 | ACS trains a high cap without collapse; it alone doesn't lengthen the stroke |
| I (G + `thigh_drive` w 3) | 5.46–5.51 m/s flat; **28/288 falls**; thigh RMS 18.3 N·m (30 % of time > half peak) | the thigh stroke breaks 5.0, but bolted on after robustness it costs stability → learn it from S1 so S2–S5 harden it |
| vertical CG bound + rate (S4Z screen, 300 it) | S4 leaves 25–48 cm on only **0.02 %** of steps. **The rate term made the policy vertically stiff**: 32/72 falls vs 7/72 (trips not recovered; body dips −40 %) | **height bound only, no rate term** (it fires only at crouch / collapse) |
| S4S slopes (2000 it from S4, curriculum 0→33°, posture relaxed on slopes, `slope_hold`, friction ≥ tanθ + 0.1) | **no slope gain** (57/120 slope falls vs 57); 15/288 broad (worse); uphill curriculum stuck at ~22° | see the slope root cause, section 6 |
| slope root cause (in-training replay of S4S's exact state) | steep data: ≥ 25° = **1.7 %** of steps, uphill ≥ 25° **0.7 %**; slope-tile robots 52 % on flat. Uphill achieved/commanded: 65 % (10–15°) → 17 % (25–30°) → rolls back (> 30°). **0 falls on training slopes.** The exp tracking kernel (std 0.5) gives ~0 gradient at a 1.5 m/s shortfall | the **terrain geometry locks out steep-uphill data**: on an inverted pyramid a robot is only on the steep part if it can already climb it |
| fixes F1 (random steep rows) / F2 (wider kernel on slopes) / F3 (more standing on slope tiles), 400 it | **all failed**: robots on steep up-tiles stayed on the flat bottom (62 % of their time; 0 % > 30°) | exposure must come from **starting ON the incline**, not from choosing steeper tiles |
| physics envelope (DC wheel law 14 N·m (1 − ω/45), damping 0.5) | wheels alone climb **30° at ≤ 3.2 m/s** (2.9 with 10 kg); hold at a zero target creeps 0.35 m/s (25°) / 0.42 (30°), measured 0.40 / 0.51 | above 3.2 m/s uphill needs the stroke; holding needs a +4–5 rad/s uphill wheel-target lead (learned) |
| static tipping (FK at stance: COM 0.354 m, half track 0.198, front/rear 0.260 / 0.277) | sideways **29.1°**, nose-down 36.2°, backward 38.0°; with 10 kg high ~25° sideways | 30° traverse needs a posture change (level body over uneven legs, a little hip spread) |
| KL anchor 0.1 | with / without: identical uphill curriculum | the anchor is not what blocks slope learning |
| slope probe (tilted gravity, from rest) vs a real ramp with a run-up (`slope_view.py`) | S4 stalls at 25° / 2 m/s from rest but **climbs the 25° ramp with a run-up** | gate on both: incline from rest AND ramp with run-up |
| std convergence v2 (std 1.58 → 0.25, entropy 0, anchor at current std, action perturbation 1.0) | **11/288** (S4: 9/288), cruise 3.91 | v2 is the convergence recipe (v1: 82/288) |
| Discord review (I m500 at 5.5) | 1 fall + self-contact on 25° at vx 5.5; 15° vx 5.5 → 2.45 m/s; 25° hold creeps 0.25; 25° vy +1 slides 0.66; clearance 7.7 cm, payload and flat good | slopes + higher speed; clearance has room |

---

## 2. Rules that do not change
- **Motor:** official XTerra leg curve τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω), flipped braking in
  all quadrants. Wheels on the DC law (14 N·m, 45 rad/s). No governor in exports.
- **Constants:** `dhav1w_constants.py` only, no literals.
- **No changes** to URDF/MJCF, PD gains, I/O, stance or posture (never lower the stance).
- **Fall penalty:** −250 from S1.
- **Action std:** mean action std must end < 0.3, via the last stage (S7).
- **Judging:** 288 broad runs with Wilson CIs, never 72. Fresh seeds only in `final`.

---

## 3. Policy: stateful LSTM
| item | value |
|---|---|
| actor input | per step the 360-d stack (6 frames × 60), unchanged from today (deploy contract) |
| actor | LSTM (1 layer, hidden 256) on the 360-d input → MLP 512-256-128 (ELU) → 16 actions (rsl_rl `rnn_type: lstm`, `rnn_hidden_dim: 256`, `rnn_num_layers: 1`) |
| critic | same LSTM shape on the critic group: today's 414 + **`com_height` (1) = 415** inputs (section 4.2) |
| **memory: stateful** | h, c are **never reset on `dones`**, in training or in deployment. rsl_rl resets memory on dones by default; the runner overrides it (`XT_RNN_KEEP_STATE=1`, set by `stage_env`, recorded in `stage_env.json`, and used by the export check). Hidden states are stored at rollout start and detached (truncated BPTT, as rsl_rl does) |
| zero-state starts | **7 % of resets** start from h = c = 0 (`XT_RNN_ZERO_FRAC=0.07`): power-on starts from zeros. The deploy runner holds a 1 s stand-still command after power-on before the dash command |
| rollout | `num_steps_per_env` 24 → **64** (1.28 s of BPTT, to identify payload / friction / slope); `num_mini_batches` 8 → 16; 5 epochs; lr 1e-3 adaptive; entropy 0.01 (0 in S7) |
| deployment | `final.pt` = TorchScript `(obs, h, c) → (action, h, c)` with the command clamp + lateral-acceleration envelope in front; `runners/policy.py` / `run_policy.py` keep h, c across the whole run, zeros at power-on, never reset |
| symmetry augmentation | mirror whole sequences (with h, c from the mirrored sequence) or turn it off; decided after the LSTM smoke test (open decision 1) |
| KL anchor | the reference actor is evaluated with its own h, c over the same sequences |

**Tests:**
- export round-trip;
- h, c carried across a reset;
- zero-state share ~7 %;
- TorchScript vs training actor giving identical actions over 200 steps (same h, c);
- the critic accepting 415 inputs.

---

## 4. Reward terms (complete) and critic input
Per-step reward = weight × term × 0.02 s. "From" = the first stage the term is active. All weights live in
`configs/pipeline.yaml`.

### 4.1 Tracking (anchor group)
| term | weight | function / parameters | from |
|---|---|---|---|
| `track_lin_vel_x_exp` | +2.0 | `track_lin_vel_x_speed_scaled`, std 0.5, scale max(1, 1 + 0.5(\|vx_cmd\| − 3.44)) | S0 |
| `track_lin_vel_x_progress` | +2.0 | capped linear progress, v_gate 1.0 (the only term with a gradient at large shortfalls, measured) | S0 |
| `track_lin_vel_y_exp` | +2.0 | std 0.5 | S0 |
| `track_ang_vel_z_exp` | +3.0 | std 0.5 | S0 |
| `track_lin_vel_x_wide` | +3.0 | std 2.0, cmd > 3.44 | **S1** |

### 4.2 Centre of gravity (the novelty)
| term | weight | definition | from |
|---|---|---|---|
| `cg_circle` | −1.0 | COM projection outside a 0.07 m circle around the support-polygon centre, quadratic | S0 |
| `cg_rate` | −1.0 | rate of that horizontal offset (m/s); horizontal only, kept | S0 |
| `cg_outside` | −10 | COM projection outside the support polygon, per 0.05 m | S0 |
| **`com_height_bound`** | **−10** (provisional; 300-it screen 5 / 10 / 20 at S0's end, judged on falls + trip recovery) | COM height above ground h (terrain-scan mean): 0 in [0.25, 0.48]; (0.25 − h)/0.05 down to 0.20, then 1 + ((0.20 − h)/0.05)²; mirrored 0.48 → 0.53. COM at stance 0.354 m; fires only at crouch / collapse (0.02 % of steps in S4) | **S0** |
| ~~`com_height_rate`~~ | **none** | removed: it penalised the dips of trip recovery (32/72 vs 7/72 falls) | – |

- **Horizontal projection (from S0, all terrain):** the support polygon is the wheels' **contact points** (axle −
  r·ground normal, r = `DHAV1W_WHEEL_RADIUS`, normal from the terrain-scan plane fit). The COM and the contact points
  are projected **along gravity onto the gravity-normal plane** (`cg_guard(contact=True)`). Flat ground with vertical
  gravity gives the old values. On a 30° slope it removes a 4.3 cm downhill overestimate of the margin.
- **Critic input `com_height`** (1 value, the same h, appended LAST to the critic group, privileged): 414 → **415** from
  S0. The actor is unchanged.
- From scratch the critic is built at 415. A warm start from a 414-critic checkpoint (e.g. a fallback from S4) uses the
  zero-column pad (`pad_critic_input`: new columns zero-initialised, value function unchanged). It must be re-added to
  `runner.py`; it was removed with S4Z.

### 4.3 Body stability (G1)
| term | weight | parameters | from |
|---|---|---|---|
| `lin_vel_z_l2` | −2.0 | **along the ground normal on detected slopes** (`lin_vel_z_slope_l2`): with a level body, body-z speed while climbing is v·sinθ, which would punish climbing itself | S0 |
| `ang_vel_xy_l2` | −0.05 | | S0 |
| `flat_orientation_l2` | −2.0 | projected gravity xy² (keeps the body level = anti-tipping) | S0 |
| `upward` | +1.0 | | S0 |
| `nose_down_rate` | −0.4 | | S0 |
| `ride_attitude_rate` | −2.462 | deadband 0.8, hold 0.6 s, wheel-edge contact ≥ 30 N, tilt 45° | S0 |

### 4.4 Posture (G2): relaxed on detected slopes (× (1 − r·gate), r 0.5)
| term | weight | from |
|---|---|---|
| `joint_pos_penalty` (speed-scaled) | −1.0 | S0 |
| `joint_deviation_hip` (L1) | −0.1 | S0 |
| `joint_mirror` (diagonal pairs) | −0.05 | S0 |
| `stand_still` (L1, cmd threshold 0.1) | −2.0 | S0 |

The slope gate comes from the terrain-scan plane fit: angle ramp 4 → 8°, plane-fit RMS ≤ 0.02 m (box edges and rough
ground stay off). A level body on a slope needs uneven legs, and a 30° traverse needs a little hip spread (sideways
tip at 29.1°).

### 4.5 Gait / stroke (G3)
| term | weight | parameters | from |
|---|---|---|---|
| `feet_air_time_step` | +1.0 | threshold 1/3 s; vx ≤ 1.0 or \|vy\| ≥ 0.2 or \|wz\| ≥ 0.3 | S0 |
| `feet_air_time_variance` | −1.0 | | S0 |
| `diagonal_pair_gait` | +1.2 | above 3.44 | S0 |
| `stroke_headroom` | +0.7 | wheel target 3.0 m/s, σ 0.5, above 3.44 | S0 |
| `stumble_reflex` | +2.0 | 30 N, ratio 2, 3 frames, 0.3 s, lift 0.12 m | S0 |
| **`thigh_drive`** | **+3.0** (screen 1 / 2 / 3 in S1) | mean over thighs of min(\|dq\|/24.3, 0.6), cmd > 3.44 | **S1** |

### 4.6 Effort / smoothness (G4)
`joint_torques_l2` −2.5e-5, `joint_acc_l2` −2.5e-7, `joint_acc_wheel_l2` −2.5e-9, `joint_power` −2e-5,
`action_rate_l2` −0.01, `smoothness_legs` −0.01, `contact_forces` −1.5e-4 (> 150 N). All from S0.

### 4.7 Constraints (fixed weights)
| term | weight | from |
|---|---|---|
| `base_height` | −100, ±0.05 around 0.44049 m above the terrain scan | S0 |
| `joint_pos_limits` | −5 | S0 |
| `soft_torque_limit` | −5, above 75 % of the available torque | S0 |
| `undesired_contacts` | −1 | S0 |
| `self_clearance` | −1. Margin 0.02 m on all pairs; **from S1, the same-side front–rear group (FL↔RL, FR↔RR: wheel–wheel, wheel–calf, calf–calf) gets a 4 cm floor**: free above 5 cm, quadratic 5 → 4 cm, ×10 below 4 cm. Hips unchanged (existing hip penalty + left–right margin). Room for the longer stroke (the review: clearance 7.7 cm has room) | S0 / S1 |
| `fall_penalty` | −250 per fall | S1 |

### 4.8 Slope terms (active only where the slope gate is on)
| term | weight | definition | from |
|---|---|---|---|
| `slope_hold` | −2.0 (screen 2 / 4) | zero command on a slope: min(\|world base velocity\|, 1 m/s) | S0 |
| `slope_slip_lateral` | −1.0 (screen 0.5 / 1 / 2) | downhill drift (velocity down the fall line) while vy ≠ 0 (review: 25° vy +1 slides back 0.66) | S1 |

### 4.9 Lateral drift (heading term removed)
`lateral_drift` −0.5 (screen 0.25 / 0.5 / 1): while \|vy_cmd\| < 0.05 and \|wz_cmd\| < 0.05, the sideways creep in the
latched-heading frame (m/s). It unlocks when yaw is learned (yaw range ±1.5, mean `track_ang_vel_z_exp` ≥ 0.8 × weight
for 500 consecutive iterations), stored in the curriculum state, and is forced on at S2's start if not unlocked yet.
`heading_drift` is not used; heading drift is checked at the gates.

**Terminations (unchanged):** `time_out`, `base_contact`, `bad_root_state`, `fell_over` (70°), `self_collision`,
`nonfinite_obs`, `off_grid`.

### 4.10 Critic warm-up whenever a term is added (every stage start, every unlock)
- Actor frozen for 50 iterations, critic-only updates (cap 150, done when value loss ≤ 1.5× its pre-change level).
- Then the new term's weight ramps 0 → full over 200 iterations.
- Logged: `Train/critic_warmup`, `Train/new_term_scale`.
- Config `training.critic_warmup: {iters: 50, max_iters: 150, value_loss_ratio: 1.5, ramp_iters: 200}`.
- Implemented in `AnchoredPPO.update()` + runner schedule (survives resume). Skipped at S0 iteration 0.

---

## 5. Commands and speed caps (target 7.0 m/s)
| stage | forward range | vy / yaw | mechanism |
|---|---|---|---|
| S0 | ±1.0 → −1.5 … 3.44 (wheel limit) | ±0.5 / ±1.0 → ±1.0 / ±1.5 | legged_gym rule (tracking > 0.8 × weight) |
| **S1** | **−1.5 … 7.0 from the start** | fixed ±1.0 / ±1.5 | **ACS:** a new forward command ≤ the robot's current speed + 1.0 m/s, never below 4.44. **At-cap lane 20 %** (still under ACS). The command follows ability up to 7.0 |
| S2–S5 | −1.5 … 7.0 kept (never frozen) | ±1.0 / ±1.5 | ACS + at-cap lane |
| S7 | as S5 | | |

**Honest expectation for 7.0 m/s (measured limits):**
- Nothing on this law has gone past **5.87 m/s** (best_s2).
- Above 3.44 m/s all speed comes from the leg stroke. I's stroke at 5.5 m/s already used 30 % of the time above half
  the peak thigh torque; the organisers note actuators cannot hold peak torque for long.
- With ACS a 7.0 cap is safe: commands never get more than 1 m/s ahead of the robot.
- The **shipped clamp** is chosen in `final` on fresh seeds among 5.5 / 6.0 / 6.5 / 7.0 (fastest that passes the
  falls bar).
- Gates report the reached top speed per command (5.5 / 6.0 / 6.5 / 7.0) and the sustained thigh torque
  (`torque_rms_probe.py`), so the limit is measured, not assumed.

---

## 6. Terrain and slopes: built on the S4S root cause
**Why the S4S design failed (measured):**
- Steep slopes were 1.7 % of steps.
- On inverted pyramids the robot only reaches the steep part if it can already climb it (random steep rows: 62 % of
  their time on the flat bottom).
- Short 4 m inclines on 10 m tiles, plus "> 5 m from spawn = success", meant the robots spent the rest of each
  episode on flat tiles.

**v2 design:**
1. **Long straight ramps instead of short pyramids:**
   - a ramp sub-terrain (up and down along the tile, fall line along x);
   - **20 m tiles** for the ramp columns;
   - slope rising with the terrain level: S0 0 → 15°, S1+ 0 → **33°** (30° goal + margin).
   
   No obstacles on ramps.
   - **Implementation note:** mjlab has only pyramid slopes (`HfPyramidSlopedTerrainCfg`). Per-env gravity tilt is
     not available: `expand_model_fields` handles top-level model fields only, `opt.gravity` is not one. So a ramp
     sub-terrain is a new `SubTerrainCfg` in our package.
2. **Spawn ON the incline:**
   - on ramp tiles robots spawn at a random point along the ramp (not the bottom), at the surface height of the
     ramp's analytic profile, with a random heading;
   - this gives steep exposure regardless of current ability (the measured lock);
   - safe: no falls on training slopes, the robots roll back.
3. **Fixed share of robots on ramps:** 25 % of envs (by index) always on ramp columns, so every PPO batch has slope
   data.
   - **Target exposure,** measured with `slope_train_probe.py`: ≥ 25° ≥ 8 % of steps, uphill ≥ 25° ≥ 3 % (S4S: 1.7 % /
     0.7 %).
4. **Slope command mix on ramp robots:**
   - 30 % up / down the fall line at speed (incl. the cap: the review's fall case);
   - 25 % traverse (vy ±1, or heading across the fall line);
   - 25 % standstill (hold);
   - 20 % yaw ±1.5.
5. **Ramp curriculum:** promotion on ramps = "held or gained height" (climbed ≥ half the ramp length uphill when
   commanded up, or held position within 0.5 m when standing), not "> tile/2 from spawn". Demotion is the mirror.
6. **Friction tied to slope:** wheel friction ≥ tan(tile slope) + 0.1 on ramp tiles (no impossible tasks); elsewhere
   0.3–1.6 (S0), 0.15–1.6 (S1+).
7. The rest stays as now: flat, rough ≤ 10 cm, boxes (S0–S4 shares rescaled to the remaining 75 %).

---

## 7. Stages
| stage | adds | warm | KL anchor | exit / iterations |
|---|---|---|---|---|
| S0 | foundation, **stateful LSTM**, all G1–G4 terms, **CG: horizontal (contact points along gravity) + vertical bound + `com_height` critic input**, ramps 25 % ≤ 15° (on-incline spawn), `slope_hold`, slope-normal `lin_vel_z`, posture relaxation on slopes, friction 0.3–1.6 | – | – | ranges at target 1000 it; 6000–9000 |
| S1 | **cap 7.0 + ACS + at-cap lane**, `thigh_drive`, wide-x kernel, **same-side clearance floor 4 cm**, fall −250, ramps ≤ 33° + slope command mix, `slope_slip_lateral`, friction 0.15–1.6 | S0 | – | top speed flat for 1500 it (no 0.1 m/s gain over 3 gates); 5000–7000 |
| S2 | 10 kg corner payload lane (30 % at ±7/±7 cm) | S1 | 0.1 | 2 flat gates; 1500–3000 |
| S3 | motor / body / sensor ADR | S2 | 0.1 | ADR complete 500; 1500–3500 |
| S4 | forces anywhere (push / kick / pull ADR) | S3 | 0.1 | ADR complete 500; 1500–3000 |
| S5 | loop latency 20 → 40 ms in steps | S4 | 0.1 | first rejected step ends it |
| S6 | **fine-tuning (method from the user; placeholder)** | S5 | 0.1 | per method; accepted only if not worse on 288 + slope gates |
| **S7** | **std convergence v2**: std → 0.25 over ~700 it, entropy 0, anchor scaled by the current std, action perturbation k = 1.0, 1000 it | last | 0.3 to its start | std < 0.3 + 288 runs not significantly worse (v2 evidence: 11/288 vs 9/288) |
| final | fresh seeds 300–495 vs best_s2; clamp variants 5.5–7.0; slope gate; 40 ms; std check | | | |

G's ACS and I's `thigh_drive` enter at **S1** and stay through S2–S6, so every robustness stage hardens the fast
stroke. Run-1 G / I checkpoints are evidence only.

---

## 8. Gates and selection
Every 500 iterations:
- export;
- deploy audit (official law, incl. the exact same-side clearance `min_same_side_clear_m`);
- 72-run broad screen (288 at selection);
- **slope battery** (`scripts/deploy_audit.py --slopes`: 15–33°, 0 / 10 kg, hold, up / down 1–4.19 m/s, traverse,
  sideways);
- **ramp with a run-up** (a headless `slope_view.py` scenario: flat → ramp at 15 / 25 / 30°, commands 2 / 4 / cap);
- **in-training slope replay** (`train/eval/slope_train_probe.py`: exposure and uphill achievement by angle);
- COM-height probe (`com_height_probe.py`: re-create; it was removed with S4Z);
- flat speed probe at 5.5 / 6.0 / 6.5 / 7.0 (0 / 10 kg);
- sustained thigh torque (`torque_rms_probe.py`).

From S5, also 40 ms latency.

**Slope targets (pass):**
- 30° (0 kg) up / down at 1–3 m/s and traverse: 0 falls, 0 self-contacts;
- 25° with 10 kg: the same;
- hold roll-back < 0.05 m/s at 25 / 30°.

**Selection (organiser gate first):**
1. No self-contact (incl. the same-side gap ≥ 4 cm).
2. Broad + slope falls not significantly worse than the previous stage (Wilson, 288).
3. Then speed.
4. Then CoT.

---

## 9. Order of work and time
1. **Build + test:**
   - stateful LSTM and export;
   - the `com_height` critic input + height bound (no rate) + contact-point / gravity CG projection from S0;
   - ramp sub-terrain (20 m tiles, on-incline spawn, ramp curriculum, ramp share, slope command mix);
   - slope terms;
   - S1 speed config (cap 7.0, ACS, `thigh_drive`, wide-x, clearance floor) kept through S6;
   - S6 / S7 stages, final re-enabled;
   - critic warm-up;
   - gates.
2. **Smoke** 50 it per stage task.
3. **Offline checks (from-scratch S0, 300–500 it):**
   - LSTM vs MLP iteration time;
   - slope exposure meets section 6's targets;
   - `com_height_bound` weight screen (5 / 10 / 20).
4. **User review**, then the full run.
   - Budget (MLP): ~28k iterations × 2.2 s ≈ 17 h + gates; LSTM slower (measure).
   - If the freeze date doesn't allow it, fallback: warm from S4 model_1500 (MLP, 414 → 415 critic pad) through
     S1-style speed + ramps.

---

## 10. Implementation map
| change | file(s) | test |
|---|---|---|
| stateful LSTM actor / critic, no reset on dones, 7 % zero starts, 64-step rollout | `config/dhav1w/rl_cfg.py`, `xterra_loco/mjlab/rl/runner.py`, `anchored_ppo.py` | `tests/test_lstm_policy.py` |
| symmetry on sequences (or off) | `mdp/symmetry_dhav1w.py` | sequence mirror test |
| export / deploy with (obs, h, c) | `scripts/export_deploy.py`, `scripts/export_final.py`, `runners/policy.py`, `runners/run_policy.py` | round-trip + `--check` |
| `com_height` critic input + `com_height_bound` (no rate) from S0 | `deploy_terms.py` (`com_height_above_ground`, `com_height_obs`, `com_height_bound_value`), `e2e_env_cfg._base()` | value / shape tests (restore the deleted ones) |
| CG contact-point projection along gravity from S0 | `deploy_terms.cg_guard(contact=True)` (exists), enabled in `_base()` | flat-identity + 30° shift tests (exist) |
| `pad_critic_input` (only for the MLP fallback warm start) | `runner.py` | pad test |
| ramp sub-terrain, 20 m tiles, on-incline spawn, ramp curriculum, ramp share, slope command mix | new ramp `SubTerrainCfg`, reset event, curriculum term, `mdp/commands.py` | geometry / spawn height / share / mix tests + exposure check with `slope_train_probe.py` |
| slope gate, posture relaxation, slope-normal `lin_vel_z`, `slope_hold`, `slope_slip_lateral`, friction floor | `deploy_terms.py` (most exist from S4S), `e2e_env_cfg.py` | existing `tests/test_slope_stage.py` + new |
| speed from S1 (cap 7.0, ACS, `thigh_drive`, wide-x, at-cap lane, clearance floor) | `e2e_env_cfg.py`, `self_clearance.py` (`floor_penalty`, `same_side_mask`, exist), `configs/pipeline.yaml` | stage env tests |
| lateral drift + unlock | `deploy_terms.py`, `mdp/curriculums.py` | latch / unlock tests |
| critic warm-up + ramp | `anchored_ppo.py`, `runner.py` | freeze / ramp / resume tests |
| S6 (fine-tune placeholder), S7 convergence, final | `configs/pipeline.yaml`, `run_pipeline.py` (`hold` flag exists) | stage tests |
| gates: slope battery, ramp run-up, slope replay, COM probe, speed to 7.0, torque | `run_pipeline.gate()`, `train/eval/*` | gate smoke |

---

## 11. Open decisions for the user
1. LSTM hidden 256; symmetry on sequences or off.
2. Ramp share (25 %), tile length (20 m), max angle (33°).
3. Weights after the screens: `com_height_bound` (5 / 10 / 20), `thigh_drive` (1–3), `slope_hold`,
   `slope_slip_lateral`.
4. Keep S5 latency; the fine-tuning method for S6.
5. Whether to accept a shipped clamp below 7.0 if the measured limit is lower (expected: the stroke limit is likely
   5.5–6.5).

---

## 12. Rules for the agent that builds and runs this
Unchanged from the original plan (section 12 there: ask first, diagnose before changing, watch cadence, compute
limits, repository structure, logging to `AGENT_CONTEXT.md`, `[decision]` lines, archiving by moving out of
`logs/him_rsl_rl/`, code changes only at stage boundaries, tests before launch, motor law, gotchas).

Additions from 30 Nov – 1 Dec:
- `run_pipeline.py` stages can carry `hold: true`: `run` stops cleanly before a stage whose values are not chosen
  yet.
- Screens run through `train/branches/launch_screen.py` (the orchestrator's own `stage_env` + `train_cmd`, per-run
  config copy). Their outputs only choose config values; the pipeline then trains the stage itself.
- Measure what training actually sees before changing rewards: `slope_train_probe.py` replays a checkpoint's own
  terrain state and reports exposure, achievement and per-term reward rates. The S4S failure was diagnosed this way.
- `pkill -f <pattern>` can kill your own shell. A plane-fit slope gate is needed for anything slope-specific; never
  gate rewards on body tilt (the policy controls it).
- Tools available: `scripts/deploy_audit.py --slopes`, `train/eval/slope_summary.py`, `train/eval/slope_view.py` (GUI
  ramp with keyboard teleop, `--slope-deg`).

---

## 13. Mapping: run 1 + the S4S / S4V work → v2 stages
The current repo pipeline continues from the frozen S4 checkpoint: S0–S4 → S4S (slopes) → S4V (G-style speed) →
fine-tune → std (`docs/handover/e2e_live/SLOPE_PLAN.md`). v2 is a from-scratch LSTM run that folds those later stages
into the early ones. Where each piece goes and why:

| piece (where it was tried) | result | in v2 | why |
|---|---|---|---|
| run-1 S0 foundation | OK | **S0**, + LSTM, CG height bound + COM critic input, contact-point CG projection, ramps ≤ 15° | learn every constraint from the first iteration |
| run-1 S1 band ladder (stalled 4.44, 4.19 frozen) | the mistake | **S1 replaced** by cap 7.0 + ACS | a frozen low cap meant S2–S4 never saw speed |
| run-1 S2 / S3 / S4 (payload, motor/sensor ADR, forces) | 9/288 at S4 | **S2 / S3 / S4 unchanged** (cap kept at 7.0, not frozen) | the robustness stack works |
| G (cap 5.5 + ACS + anchor 0.3, after S4) | 10/288, plateau ~5.0 | **ACS + at-cap lane in S1**, kept S2–S6 | ACS trains a high cap without collapse |
| I (`thigh_drive` w 3, after G) | 5.5 m/s, 28/288 | **`thigh_drive` in S1** (weight screen 1–3), kept S2–S6 | the stroke breaks 5.0; learned early it gets hardened by S2–S5 |
| S4V same-side clearance floor 4 cm (planned) | not trained yet | **S1 onward** in `self_clearance` | room for the longer stroke without contacts |
| S4S slope stage (pyramids 0→33°, posture relaxation, `slope_hold`, slope friction, slope-normal `lin_vel_z`) | no slope gain; uphill locked at ~22° | **kept:** posture relaxation, `slope_hold`, slope-normal `lin_vel_z`, friction floor, plane-fit gate. **Replaced:** pyramids → long ramps (20 m tiles), on-incline spawn, fixed 25 % ramp share, ramp curriculum, slope command mix; ramps from **S0** (≤ 15°) and **S1** (≤ 33°) | the measured lock: steep uphill data only existed for robots that could already climb |
| S4S fixes F1 / F2 / F3 (random steep rows, wider kernel, more standing) | failed (exposure unchanged) | **not used** (F3's standing share is covered by the slope command mix) | measured: wrong lever |
| S4Z vertical CG (bound + rate) | rate made the policy stiff (32/72 vs 7/72) | **bound only + COM critic input, from S0** | the bound almost never fires; the rate penalised trip recovery |
| contact-point CG projection along gravity (built for S4S+) | built, tested | **S0 onward**, all terrain | correct tipping margin on slopes (4.3 cm at 30°) |
| run-1 S5 latency steps | rejected (25 ms) | **S5** (same design) | still open |
| fine-tuning (S4F in SLOPE_PLAN) | method pending | **S6** placeholder | before std, after all hardening |
| std convergence v2 | 11/288 at std 0.25 | **S7**, last | proven recipe |
| run-1 S6 +0.25 cap steps | rejected | **dropped** | speed comes from S1 + ACS |

**If v2 can't run in time,** `SLOPE_PLAN.md` stays the fallback path from S4 model_1500 (MLP). Its S4S must then use
the v2 slope design (long ramps, on-incline spawn) instead of the pyramids that failed.

---

## 14. As implemented on branch `lstm_scratch` (2026-12-01)
The other PC's slope / CG work (`scratch_run` 7f617b4) was ported onto the v2 LSTM pipeline. The S4S / S4T / S4V
stages themselves are not used; their machinery is wired from S0 / S1 as this plan says. Decisions taken while
building, with the user:

| item | plan | implemented |
|---|---|---|
| actor input | 360-d stack (section 3) | **one 60-d frame** (user, kept from the first v2 build; the LSTM is the memory) |
| S6 | fine-tune placeholder | **skipped** until its method is chosen: S5 → S7 (user) |
| `final` reference | best_s2 | **the S5 winner** (best_s2 / S4 fallback were removed from this branch) |
| ramp tiles | 20 m tiles for the ramp columns | mjlab uses one tile size per grid: **every tile is 20 × 10 m** (x = fall line). Box obstacles keep their density (60 → 120 boxes per tile); non-ramp columns promote after a fixed 5 m (= half the old 10 m tile), so the obstacle curriculum is unchanged; heightfield sub-terrains are re-laid with rows along y (`ramp_terrain.iso_hf`: mjlab's layout would stretch rough terrain 2× along x on non-square tiles) |
| ramp shape | up and down along the tile | ridge: 1 m flat apron (z = 0) at both x edges, 8.5 m face, 1 m crest; neighbouring rows meet in a 2 m flat valley (no sharp V). 3 consecutive ramp columns (one 30 m wide band, same profile per row); band-edge spawns keep to the inner side |
| ramp share / angles | 25 %; S0 ≤ 15°, S1+ ≤ 33° | as planned; on the S0 → S1 warm start the ramp levels are remapped to the same ANGLE (`runner.remap_levels_by_tan`) |
| on-incline spawn | random point, random heading | random point on a face, body tilted to the face normal, heading along the fall line (up or down, ± 15°) with p 0.6, else random |
| ramp curriculum | held or gained height | per episode (`ramp_tracker`, step event): promote if commanded ≥ 2 m uphill and drove ≥ 50 % of it (capped at a face), or stood ≥ 3 s within 0.5 m; demote if < 25 % uphill, or a stop drifted > 1 m |
| slope command mix | 30 / 25 / 25 / 20 | as planned, on ramp robots from S1 (fall line at the ACS-clipped top speed / vy ± max / standstill / yaw ± max) |
| gates | slope battery, run-up, slope replay, COM, speed to 7, torque | all: `deploy_audit --slopes`, `train/eval/ramp_runup_probe.py` (new, headless `slope_view` geometry: 15 / 25 / 30° × 2 / 4 / cap m/s), `slope_train_probe.py` (GPU, 512 robots), COM probe, speed probe 4 / 5.5 / 6 / 6.5 / 7 at 0 / 10 kg, torque. Battery + run-up falls count in gate score and selection |
| shipped clamp | fastest of 5.5–7.0 passing the falls bar | `final.clamps` [5.5, 6.0, 6.5, 7.0]: fastest whose export does not fall in the speed probe at that command (0 / 10 kg) and whose fresh-seed broad falls are not significantly worse than the full-cap export's |
| not ported | | the zero-command wheel lock (`--wheel-lock`, MLP 6-frame layout) and the tilted-gravity stage S4T |

Zero-action check on the new ramps (256 robots, no policy): no falls at 8°, robots roll and tip at ≥ 16° within ~1 s;
expected (holding needs an uphill wheel lead, plan section 1) and the reason the ramp curriculum starts at 0°.
