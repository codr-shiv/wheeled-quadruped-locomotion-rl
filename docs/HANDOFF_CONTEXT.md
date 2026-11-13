# Handoff context — DHAV-Hy high-speed locomotion (xTerra challenge, Inter IIT Tech Meet 15.0)

Written 2026-11-12 (~23:30) to hand the full working context to another Claude Code agent.
Everything below was either measured in this session or read from the named source; where
something is a belief or inference, it says so.

---

## 0. Read this first: user rules and preferences

1. **Never stop a training run, and never start a parallel one, without the user's explicit
   ask.** (Memory file `dont-stop-running-training.md`.) One training run at a time on the GPU.
2. **"Stats for a checkpoint" always means the full per-commanded-velocity table**, rough and
   flat, 0.5 → 7 m/s: achieved vx, along-track speed, tracking ratio, |vy|, |yaw rate|,
   heading drift (signed and |.|), lateral m and m/10 m, gait type, per-wheel duty, 4-down,
   airborne, step Hz, fall rate with causes, episode reward. Use `scripts/mjlab/eval_drift.py`
   with `--num-envs 128` (avoid OOM next to training) and `--payload-kg 10` (play mode drops
   the payload otherwise). (Memory file `checkpoint-stats-format.md`.)
3. **Hardware / physical parameters must stay exactly as xTerra specifies** (robot model,
   masses, inertias, motor limits/torque-speed curves, PD gains, action scales, joint limits,
   wheel limits, 360-in/16-out contract). Deliberate, user-approved exceptions are listed in §7.
4. **The final evaluation must be exactly xTerra's.** Anything different belongs in training or
   in our own diagnostics, never in the final evaluation (see §9: `scripts/official_eval.sh`).
5. **Don't hallucinate.** Cite the source (PS PDF, colleagues' guide, measurement).
6. The user prefers training **from scratch** with **4096 envs** (max that fits the 8 GB GPU).
7. The user wants **incentives rather than penalties** for skating/stepping at low speed
   ("don't tell the robot at low speed to just roll; if it skates and falls it will fear
   skating").
8. Run long jobs in **tmux** inside their own systemd scope (they survive the IDE/app closing).
9. User email (identity only): b25cs1080@iitj.ac.in. Repo origin: `git@github.com:team-8914/xterra_high_speed_challenge.git` (team 8914). Never push unless asked.

Memory dir: `~/.claude/projects/-home-akshat-sinha-Research-robotics-xTerra-challenge/memory/`
(`MEMORY.md`, `dont-stop-running-training.md`, `checkpoint-stats-format.md`).

---

## 1. Environment / machine

- Repo: `/home/akshat-sinha/Research/robotics/xTerra_challenge/xterra_high_speed_challenge`
  (git, branch `main` at `84d7f6c`, tracking `origin/main`; origin has newer commits
  `84d7f6c..9e92a55` not fetched — those are the colleagues' work).
- Python: `/home/akshat-sinha/Research/robotics/environments/robo/bin/python`
  (mjlab + mujoco_warp + rsl_rl 5.4; TensorBoard in the same env).
- GPU: 8 GB laptop GPU. 4096 envs fit (peak ~7.1 GB at 4096 × 48 steps; 8192 and 6144 OOM'd
  at 24 steps). 16 CPU cores, 22 GB RAM. Display is Wayland (`MUJOCO_GL=egl` for offscreen
  video; the in-app browser has no WebGL).
- Always prefix GPU jobs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- MuJoCo viewer: closing it on Wayland segfaults (exit 139) AFTER the run — harmless.
- Offscreen video max width 960 (framebuffer limit).

---

## 2. The challenge (from the PS PDF `~/Downloads/xTerra.pdf`, read in full)

- Train an RL policy for **high-speed blind locomotion** of DHAV-Hy (wheeled-legged quadruped):
  flat + uneven terrain, **~10 cm obstacles**; joint states + IMU only.
- **Policy expectations (judged on):** (1) very fast forward velocity (main criterion);
  (2) low **cost of transport** CoT = E/(m·g·d) = P/(m·g·v); (3) low-speed velocity tracking for
  lateral and yaw ("you can surprise us with high velocities too"); (4) must not fall, handle
  minor disturbances; (5) **no self-collisions**; (6) controllability — yaw comfortably at high
  forward speed; (7) payload ≥ 10 kg; (8) sim-to-real measures.
- **Technical criteria:** policy runs at **50 Hz**, outputs 16 dims (legs position-controlled,
  wheels velocity-controlled); input = joint states + IMU (or a history). Radio transmitter
  (Flysky/Radiomaster) gives velocity inputs. Single policy, no toggling; fall recovery not
  needed. Onboard compute ~Raspberry Pi.
- **Operating conditions:** surface friction cannot be assumed; payload mounted on top — **"the
  robot's COM could easily vary with at least ±7 cm in x & y and +14 cm in z"** (interpreted as
  the WHOLE-ROBOT COM); **lateral push 250 N for 0.1 s**; push recovery only.
- **Safety:** hardware safety triggers at **70° pitch or roll** = fall, ends the run; a fall
  from policy behaviour = no re-run.
- **Evaluation:** open ground (like a football field); **100 m dash from a standing pose**,
  driven by a team driver, timed; no yaw test in the dash but controllability counts; two
  leaderboards (sim + real); **hidden sim evaluation** (more rigorous); public scoreboard every
  4 days. **Simulation safety test (pre-deployment gate)** on `final.pt`.
- **Scoring:** hidden sim 25 %, real test 60 %, novelty presentation 5 %, technical report 10 %
  (findings, experimentation, **ablations**, training setup, timeline).
- Deliverables: private fork; reproducible; always contains latest `final.pt` + the policy
  architecture in the runner files; all files needed for reproduction.

### xTerra README points (repo `README.md`)
- Submission folder `submission/`: `final.pt` (TorchScript), `final_weights.pt`, `deploy.yaml`,
  `agent.yaml`, `MODEL_CARD.md`, all from one run. Architecture in committed code must match
  the weights. Check `deploy.yaml` (velocity limits, joint order, scales, gains) before push.
- Sanity check: in a clean checkout, `scripts/eval_hs_dhav1w.sh submission/final.pt`.
- "Keep decimation at 2 or 4. We use 2." (conflicts with the PS's 50 Hz — see §7.)
- "Too much domain randomisation hurts." "~2 hours is usually enough to see whether an idea
  works." "Warm-starting helps a lot" (but iteration-scheduled things restart).
- PD gains, action scales, torque/velocity limits, joint limits, masses, inertias are
  characterisations, not hyperparameters — ask before changing anything hardware-coupled.
- `scripts/export_final.py` docstring: final.pt contract = (B, obs_dim) in → (B, 16) out,
  deterministic, **"no side effects, no hidden state between calls unless your deploy.yaml says
  so"** (→ a stateful final.pt is allowed if declared; still confirm with xTerra).

---

## 3. Robot and physics facts (measured / from code)

- 16 joints: per leg (FL, FR, RL, RR) hip (abduction, x axis), thigh, calf (pitch), wheel.
  **Wheels cannot steer** (no hip-yaw DOF). Order everywhere: FL, FR, RL, RR × hip, thigh,
  calf, wheel.
- Motors: hip/thigh 40 N·m, no-load 19.03 rad/s; calf 80 N·m (2:1), no-load 9.52 rad/s;
  wheel 14 N·m, no-load 45 rad/s, max self-driven 40 rad/s. Wheel radius 0.086 m →
  **rolling ceiling 3.44 m/s**. Above 45 rad/s the DC-motor model can only brake
  (14·(1−ω/45) < 0) → wheels on the ground above ~3.9 m/s brake hard.
- Speed above 3.44 m/s needs **legs sweeping the wheel backward during stance** (body speed ≈
  wheel rolling + hub sweep) — "skating"/stroke gait.
- Standing pose: front thigh 0.65, calf −1.44; rear thigh 0.87, calf −1.37528; base height
  0.44049 m; standing L–R wheel width 0.395 m; same-side front–rear wheel distance 0.52 m.
- Masses: total 22.914 kg; **trunk (base body) 8.079 kg** in `dhav1w.xml`.
  `env_cfgs.PAYLOAD_ALPHA_RANGE` comment assumes a 7.312 kg trunk → its "+10 kg" was really
  +11.05 kg (the colleagues' guide states the same 7.3 kg assumption).
- IMU site is offset 8.75 mm in y (mirror symmetry not exact).
- Observations (actor, 360 = 6 frames × 60, **term-major, oldest frame first**, first frame
  back-filled at episode start): command(3) [idx 0:18; newest wz = 17], base_ang_vel(3, scale
  0.25, noise ±0.2 rad/s raw) [18:36; newest wz = 35], projected_gravity(3, ±0.05) [36:54],
  joint_pos_rel without wheel (16, ±0.01, encoder bias ±0.015) [54:150], joint_vel_rel (16,
  scale 0.05, ±0.5) [150:246], last_action (16) [246:342], pose_commands (3) [342:360].
  mjlab order: compute → noise → clip → scale → delay → history.
- Critic (414): + base_lin_vel, height_scan, foot_air_time, foot_contact, contact forces,
  foot terrain history.
- Actions: legs position offsets scale hip 0.125 / thigh 0.25 / calf 0.25; wheels velocity
  scale 5.0; raw action clip ±100; leg actuator delay 1–4 physics steps in training.
- **xTerra's TRAINING collision cfg** (`FULL_COLLISION` in `dhav1w_constants.py`): robot geoms
  `contype=1, conaffinity=0` → **robot-robot contacts never happen in mjlab training**. The
  evaluator model `dhav1w.xml` has `contype=1 conaffinity=1` → self-collisions DO happen there
  (FL_wheel|RL_wheel contacts seen at 6 m/s).

---

## 4. Colleagues' implementation guide (`~/Downloads/IMPLEMENTATION_GUIDE.pdf`, 84 pp)

Team 8914, branch `test/sub1_robust`, runs 1–22 on the same robot. Pages 61–69 (glossary,
file map, git how-to) were skimmed only. Key facts:
- Best policy run 14 it 10,100 (`main`, commit ad9784b): xTerra evaluator top speed 5.78 m/s;
  14 s cruise at 7 m/s cmd: 5.92 unloaded, 5.36 at 10 kg, 5.23 at 12 kg COM 14 cm up; sideways
  0.45 at 0.5; turning 0.26 at 0.5 rad/s; 0 falls of 12 randomized, 0 of 10 kerbs. Speed-only
  test (run 19) → gait good for ~6.0 m/s unloaded, ~5.66 at 10 kg; **10 m/s doesn't fit the
  motors; 6+ m/s with payload never demonstrated** → 7 m/s with 10 kg is very unlikely.
- Their fixes we adopted or considered: low_speed_linear; widened y/yaw kernels + linear;
  turn lane; relax leg penalties with turn/sideways cmd (run 6, not adopted); joint_stop_
  proximity (−5) + calf/hip_thigh overspeed (−2) (calf was 102–127 % no-load, pressing into its
  stop → evaluator FAIL); entropy 0.01 → 0.0025/0.0012, noise cap 2.0; speed_beyond_rolling;
  coordinated_stroke (run 12/14 form); stance_width (0.30–0.55 m, −1, legs closed in → rolled
  over); heading_hold + straight_line_bias (drift); instant full-stick starts (20 %), step
  segments, stick releases + stopping_speed; robustness ramp rho (COM ±2.5→±7 cm, +10→+14 cm,
  push 50–120 → 150–300 N, friction) with a speed lock; terrain incl. 2–10 cm discrete
  obstacles; friction kept ≤ 1.25 (grip-edge trick), low end raised to 0.25; payload 0–12 kg;
  episode 14 s / 7 s segments; terrain border 80 → 110 m so fast robots don't run off.
- Lessons: one difficulty ramp at a time; watch action noise; penalties must not dominate;
  zero-gradient kernels teach nothing; measure (official sim/MuJoCo), don't trust reward;
  resume not warm-start when curriculum advanced; measure gait before tuning; test the limit
  alone; **train the launch you test** (official evaluator commands full speed instantly);
  add difficulty gradually; don't pay for going slower; check every speed.
- Drift: never solved for offset payloads — at 100 m, nobody steering: 1.3 m unloaded, 44.5 m
  10 kg centred, 19.2 m COM fwd-left, **77 m back-right**, 70.9 m 12 kg high offset; heading
  rewards cut centred drift to 10–20 m, back-right stayed ~68 m. "An offset payload makes that
  bias worse but also tilts the body, and the policy can see tilt."
- They used an LSTM over the 6 frames (stateless per call); MLP vs LSTM was close.
- They never stated whether self-collision physics was on in training.

---

## 5. Runs and results so far

### v1 Sprint (`logs/him_rsl_rl/mjlab/sprint/sprint/…`), stopped
- Task `xTerra-Mjlab-Velocity-Sprint-Dhav1w` (two-fold curriculum after S-Cheetah arXiv
  2605.27909). Problems: drift (circling), NaN crash at it 1040 (fixed with `nan_state`
  termination + `nan_policy="warn"`), speed cap stuck at 1.75 (terrain gate), wall at 3.4 m/s.
  Sym variant `sym_20261112_013312` (mirror augmentation) also stopped.

### v2 SprintV2 from scratch — `2026-11-12_03-35-40_v2_scratch_20261112_033536` (finished, 10k its, 8 h)
Task `xTerra-Mjlab-Velocity-SprintV2-Dhav1w` (symmetry aug + velocity estimator, decimation 4).
Final checkpoint **model_9999** (current fallback / best). Curriculum ended at cap_x 5.0,
cap_yaw stuck 0.5 the whole run (yaw kernels too narrow; heading envs excluded from yaw gate).
Action noise rose 0.69 → 0.86 (entropy 0.01).

mjlab, 128 robots, **10 kg**, no heading hold (`eval_drift.py --payload-kg 10`):
- Flat: rolls perfectly to 3.5 m/s (drift ≤ 0.06 m/10 m, 0 falls); trots above 4 m/s; v_trk at
  cmd 5.0/5.5/6.0/7.0 = 4.93/5.51/5.76/**5.86**; 0 % falls; drift 1.1–1.6 m/10 m above 6 m/s.
- Rough: up to 5.42 m/s (cmd 6.5) but **21–39 % falls** at 4.5–7 m/s (almost all tipping).
- Low speed undershoot: ~0.86–0.90 at 1 m/s.
- Payload made it FASTER than unloaded in mjlab (unloaded flat max 4.93).

MuJoCo (evaluator physics), model_9999, 10 kg (`analysis/v3_suite/…model_9999/summary.md`):
- Instant launch 3 m/s ok; **5 and 7 m/s fall** (evaluator issues full speed instantly).
- Turning 0.5 rad/s: 0.10 standing, **0.03 at 3 m/s**. Sideways 0.5: 0.49 OK.
- 7 m/s dash: 5.14 m/s, drift 1.49 m/10 m. 250 N push at 5 m/s: survives.
- Hardware report at 6 m/s **FAIL**: RL calf 103 % of no-load, −38 mrad past its stop; wheel
  100 % on torque-speed bound; FL_wheel|RL_wheel self-contacts (59 steps); CoT 0.557.
- Leg geometry at speed (mjlab, 10 kg): L–R wheel width 0.40 → 0.20 (6 m/s) → 0.15 m (7);
  same-side front–rear wheel gap 0.52 → **0.09 m** at 7 m/s; hips adduct ~0.3 rad; front hip
  L/R mismatch 0.03 → 0.11 rad.
- mjlab vs MuJoCo: MuJoCo ~5.1 m/s at cmd 6–7 vs mjlab 5.86 (10 kg). Earlier model_7700
  discrepancy (MuJoCo stepping 4.8 vs mjlab rolling 3.41) was investigated: not payload, not
  timestep, not pose cmd, not command delivery; cause unresolved.
- xTerra evaluator (non-exact run, extra args) summary: flat vx_err_rms 0.56, yaw_err_rms 0.25,
  CoT 0.41, alive_frac 0.92; terrain stairs alive 0.77.

Drift study (mjlab, 10 kg, payload placement pinned, `--payload-com` = trunk-COM offset):
- No heading hold: centred +10° / 0.85 m/10 m at 7 m/s; trunk 2.5 cm left → 45° / 3.74 m/10 m;
  right → 28° / 2.31; forward/back/high barely matter; left worse (policy has a left bias).
- PS-limit (whole-robot ±7 cm = trunk ±12.8 cm): **~90° turn, speed 2.9–3.7 m/s at 7 m/s**.
- With external PI heading hold (kp 0.5, ki 0.5): worst 2.5 cm case at 7 m/s → 0.31–0.38 m/10 m,
  speed back to ~6.0. Falls on rough unchanged (20–45 %).

Videos: `videos/model_7700_flat_v3-6.mp4`, `videos/model_9999_payload10_{flat,uneven}_v0.5-7.mp4`
(labelled with MuJoCo + mjlab numbers).

### v3 SprintV3-D2 from scratch — `2026-11-12_22-39-03_v3d2_scratch_20261112_223900` (STOPPED by user at ~it 300)
- 100 Hz experiment variant, 5.25 s/it, 7.1 GB. Checkpoints model_0…model_300 kept.
- At it 273: cap_x 1.0, cap_yaw 0.5, rho 0, curriculum fall EMA **0.30** (gate needs < 0.08);
  falls almost entirely `bad_orientation` (70°). Not yet diagnosed which lanes fall (instant
  launches? skate lane? obstacles?). v2 had cap 2.0 by it 500 for comparison.
- This run used exactly the §6 task config (no task-config edits were made after launch; only
  the launcher, suite watcher, exporter and dev MuJoCo driver changed afterwards).
- Smoke tests: D2 verified (4096 envs, 7.1 GB, 5.2 s/it, deploy.yaml policy_dt 0.01). The
  decimation-4 SprintV3 smoke run was interrupted and has NOT been re-run since the final
  config changes — run a 5-iteration smoke before the first 50 Hz launch.

---

## 6. SprintV3 — current design (code is the source of truth)

Files:
- `xterra_loco/mjlab/tasks/velocity/mdp/sprint_v3.py` — command, rewards, curriculum.
- `xterra_loco/mjlab/tasks/velocity/config/dhav1w/sprint_v3_env_cfg.py` — env cfg
  `dhav1w_sprint_v3_env_cfg(play=False, decimation=4)`.
- `config/dhav1w/rl_cfg.py: dhav1w_sprint_v3_ppo_runner_cfg(decimation=4)`.
- Registered: **`xTerra-Mjlab-Velocity-SprintV3-Dhav1w`** (decimation 4, 50 Hz — per PS; any
  submission must come from this) and **`xTerra-Mjlab-Velocity-SprintV3-D2-Dhav1w`**
  (decimation 2, 100 Hz — user-chosen experiment: "do decimation 2; if promising, do 4").

Built on SprintV2 (`sprint_v2_env_cfg.py` → `sprint_env_cfg.py` → phase1_highspeed): keeps
estimator obs group `est_target`, progress slack 0.1, NaN hardening, terrain-decoupled speed
gate (falls counted on flat or rough levels ≤ 6), symmetry augmentation + EstimatorPPO.

### Timing / physics
- Episode **20 s**, command segments **10 s** (100 m dash takes ~18–20 s).
- Terrain border **150 m** (robots at 7 m/s were driving off the old 50 m border inside an
  episode → spurious high-speed "falls"). Terrain: flat 0.35, random_rough 0.45 (≤10 cm),
  **discrete obstacles 0.20** (`HfDiscreteObstaclesTerrainCfg`, fixed height 2→10 cm with
  difficulty, widths 0.3–1.2 m, 40 obstacles, platform 2 m).
- Decimation 4 (or 2 for D2). D2 differences: contact `history_length` 2, smoothness weights
  ×2, curriculum step constants ×2 (cooldown 4800, min_band 4000), PPO 48 steps, γ 0.995,
  λ 0.975, 8 mini-batches. Decimation 4: 24 steps, γ 0.99, λ 0.95, 4 mini-batches.
- **Self-collision ON**: robot collision cfg `conaffinity` 0 → 1 (matches the evaluator's
  `dhav1w.xml`; user-requested). New contact sensor `self_contact` (primary leg geoms
  `.*_hip_collision, .*_thigh_collision.*, .*_calf_collision.*, .*_wheel_collision`, secondary
  subtree of `base`). Verified 0 self-contacts at rest. Costs ~12 % throughput.
- Falls: added `bad_orientation` termination at **70°** (PS fall). Others: time_out,
  base_contact, bad_root_state, nan_state.

### Domain randomization
- Payload: `pseudo_inertia_with_zero_frac` on base, alpha from **0–12 kg on the real 8.079 kg
  trunk** (`payload_alpha_range`), zero_frac 0.25, resampled every 4–6 s.
- COM band + push ramped by curriculum term `payload_disturbance_ramp` (rho 0→1):
  trunk-COM offsets x/y ±0.025 → **±0.128 m**, z top 0.10 → **0.255 m** (low end −0.03) — i.e.
  whole-robot COM ±7 cm / +14 cm with 10 kg (verified: trunk 0.128 y → robot COM +0.070;
  trunk 0.255 z → robot COM +0.141). Push (`push_by_setting_velocity`, interval 1–3 s) x/y
  ±0.6 → ±1.0 m/s (250 N × 0.1 s ≈ 0.76 m/s on 33 kg, 1.1 on 23 kg). rho +0.05 when fall EMA
  < 0.08 and the speed cap idle for a cooldown; −0.05 when > 0.20; **one ramp at a time** —
  it stamps `term._ramp_last_step` and `sprint_two_fold` (modified in `mdp/sprint.py`) holds the
  speed cap for a cooldown after a robustness step. Probe/practice envs excluded from both gates.
- Friction 0.04–1.5 → **0.2–1.25**. Encoder bias ±0.015, obs noise as §3, actuator delay 1–4.
- **Not randomized (gap):** constant gyro bias; motor strength/PD; grass drag; battery sag.

### Command (`SprintV3Command` ← `RampedVelocityCommand` ← `XTerraVelocityCommand`)
- Ramped (accel 1.5–4, decel 2–5, yaw accel 2–6, yaw delay 0.5–2 s); lateral/yaw targets
  shrink with speed (full ≤ 3 m/s, ×0.3 at ≥ 6 m/s).
- Lanes (disjoint): standing 15 %, heading-controlled 40 % (hold-heading 50 % of those),
  at-cap 35 % (top 10 % band), low-speed 15 % (0.15–0.5 m/s), **turn lane 10 %** (pure yaw or
  pure lateral at 30–100 % of caps), **straight lane 40 %** (raw zero yaw, no command-side
  heading correction — the evaluator's dash), **skate-practice lane 10 %** (straight 3.6–4.5 m/s
  from iteration 1, marked probe → never gates curricula), **stop lane 8 %** (fast env's target
  → 0).
- Delivery: **20 % of fresh episodes launch instantly at the target**, **15 % of mid-episode
  resamples jump instantly**.
- `heading_ref`: world heading reset at episode start, moved only by the commanded yaw.
- Curriculum `sprint_two_fold`: x 1.0 → 8.0 (+0.25), yaw 0.5 → 1.5 (+0.1), x error bar 0.20,
  yaw bar 0.40, **fall bar 0.08**, terrain-gated falls (flat or level ≤ 6), probe envs excluded.

### Rewards (43 terms; weights as configured; sign in weight)
Speed / progress: **com_forward_progress +4** (whole-body COM velocity along the commanded
direction / max(|cmd|,0.5), capped at 1.1×cmd — largest positive term); low_speed_linear +3
(1 − |cmd−v|/max(1, 0.3|cmd|)); speed_beyond_rolling +2 (clamp((v−3.2)/(cmd−3.2)) for
cmd > 3.4); track_lin_vel_x +1 (per-cmd exp, std tied to cap); track_lin_vel_x_lin +0.3;
directional_progress +1 (capped at 1.1×cmd); track_avg_lin_vel_xy +0.5.
Coordination / gait: **coordinated_stroke +3** (grounded wheels' backward hub speed relative to
body, ÷3.5, × exp(−(v_z/0.8)²), mean of 4 legs, gated body 3.2→3.8 & cmd 3.4→4.0);
**stride_air_time +0.5** (per landing clamp(air−0.1, 0, 0.3) / step_dt, from cmd 1.0→1.5);
stance_width −4 (metres outside 0.30–0.55 m, front & rear pairs); wheel_clearance −4
(same-side wheel centres < 0.25 m); **self_collision −4** (lower-leg segment distance < 0.20 m,
all 6 leg pairs); **self_contact −1** (`undesired_contacts` on `self_contact` sensor, >1 N).
Anti-skating penalties **relaxed with forward command from 0.5 → 1.5 m/s** via
`speed_relaxed`: wheel_air_dwell −1 (90 %), wheel_contact_cycles −0.005 (90 %),
joint_pos_penalty −0.5 (80 %), joint_deviation_hip −0.1 (50 %),
ground_reaction_force_moving −2e-5 (50 %).
Turning / sideways: track_ang_vel_z_lin +3 (scale 1), track_ang_vel_z +1.5 (std 0.3–0.8),
track_lin_vel_y +1.5 (std 0.3–0.5), track_lin_vel_y_lin +1.2.
Drift: **heading_hold −2 (|heading_ref − heading| in rad, fully proportional, cap π, ramps in
0.3→0.6 m/s)**; straight_line_bias +2.5 (exp(−(wz_filtered/0.05)²), τ 1 s, straight cmds,
paid only at ≥ 85 % of cmd speed); com_off_direction −1 (|COM velocity ⊥ cmd|); off_direction
−0.5.
Joint limits: joint_stop_proximity −5 (rad inside last 0.1 rad), calf_overspeed −2,
hip_thigh_overspeed −2 (|qd|/no_load − 0.9).
Energy: **cost_of_transport −0.4** (Σ|τ·q̇| / (m_total·g·max(v,0.5)), cap 3, eased to 0.3×
between 3.5 and 4.5 m/s cmd).
Stability (kept): base_height −5, flat_orientation −2.5, lin_vel_z −2, ang_vel_xy −0.05,
soft_landing −0.002. Smoothness: action_rate −0.08, smoothness −0.04, wheel_action_rate
−0.01, wheel_action_smoothness −0.005 (×2 in D2); joint_torques −2e-5.
Standing: stand_still −0.5, no_command_motion −0.005, stopping_speed −1.

Sanity at a forced 6 m/s (model_9999 actor, dec 4): com_forward_progress +3.42, turning lin
+2.37, low_speed_linear +1.5; biggest penalties heading_hold −3.24 (model_9999 turns a lot;
watch this early in training), stance_width −0.54, action_rate −0.45. All finite.

### PPO (`dhav1w_sprint_v3_ppo_runner_cfg`)
EstimatorMLPModel actor (MLP 512-256-128 on [obs360, v_hat], estimator 256-128 → 3) +
EstimatorPPO (own Adam MSE vs `est_target`), mirror data augmentation (`mdp/symmetry.py
:lr_mirror_augment`), critic 512-256-128 on 414. Entropy **0.0025**, noise std cap **2.0**,
lr 1e-3 adaptive (KL 0.01), clip 0.2, 5 epochs, value coef 1, max grad norm 1.

---

## 7. Decisions & deviations (with reasons)

| Item | Decision | Why / who |
|---|---|---|
| Decimation | D2 (100 Hz) experiment first, then 4 if promising; submission must be 50 Hz | user; PS says 50 Hz, README says 2 or 4 |
| Self-collision physics | ON in training (conaffinity 1) | user; matches evaluator `dhav1w.xml`; changes one xTerra training-cfg setting — note it in the report |
| COM range | whole-robot ±7 / +14 cm (trunk ±12.8 / +25.5 cm at 10 kg) | PS wording; user flagged our first version (trunk-only) as wrong |
| Low-speed strokes | not penalized from ~1.5 m/s; incentives instead | user |
| heading_hold | fully proportional to angle, world heading | user |
| IMU frame | **policy inputs stay body-frame** (contract); world-frame used in rewards; real fix = integrated heading (wrapper) | discussed at length; user accepted "assuming you are correct" |
| Training start | from scratch, 4096 envs | user |
| Friction | 0.2–1.25 | colleagues' finding; PS says friction unknown — revisit if needed |
| smoothness ×2 (D2) | split between ×1 (noise) and ×4 (smooth signals) | my call |
| stance/clearance −4 | ours tuck to 0.15 m (theirs −1) | my call |

---

## 8. Heading-hold wrapper (stateful final.pt) — built and tested

- `python scripts/export_final.py <ckpt> --out <dir>/final.pt --heading-hold 0.5 0.5`
  → wraps the (estimator) policy in `_HeadingHold` (in `scripts/export_final.py`):
  integrates newest gyro wz (obs[35]/0.25) into a heading; while no turn is commanded adds a
  PI yaw-rate correction (kp 0.5, ki 0.5, ±1 rad/s, anti-windup) to the command the policy sees;
  rebuilds the 6-frame command history from corrected commands; **resets** when history frames
  are back-filled (run start: cmd frame0 == frame5 and joint_pos frame0 == frame5), on a turn
  command (|wz| > 0.05), or at ~zero xy command. Writes `policy_state:` block into the exported
  `deploy.yaml`. Passes `--check`; scripted == eager over stateful calls.
- The official evaluator loads `final.pt` ONCE and runs all rollouts sequentially → reset
  detection is required (implemented).
- MuJoCo test, model_9999, 10 kg, 16 s, nobody steering (`analysis/heading_hold/model_9999/`):
  3 m/s centred 0.13 → 0.01 m; 3 m/s robot-COM 7 cm left 2.50 → 0.08; right 5.46 → 0.07;
  3 m/s 250 N push 1.90 → 0.04; **7 m/s centred 12.3 → 0.03 m; 7 m/s push 20.9 → 0.10 m**;
  speed unchanged (5.14). Fails: 7 m/s with 7 cm sideways COM (policy can't turn hard enough —
  model_9999 yaw authority ~0.03 rad/s at 3 m/s); 7 cm sideways + 14 cm up → falls (outside
  model_9999's training). → SprintV3 (turning + PS COM range) + wrapper is the target.
- Not yet tested: **IMU noise and gyro bias** with the wrapper (MuJoCo runs were noise-free).
  Estimates: training-level noise (±0.2 rad/s uniform) → ~4° heading wander over 20 s; a
  constant bias 0.005 rad/s → ~6° → ~5 m over 100 m.
- The dev MuJoCo driver gained `--payload-com-xy X Y` (payload body position; whole-robot COM
  moves by payload_kg/total_mass of it: 0.23 m ≈ 7 cm, z 0.46 ≈ 14 cm with 10 kg).

---

## 9. Scripts (ours) and how to run

- `scripts/tmux_train_v3.sh` — launches session **`dhav3`** (windows train / eval / suite / tb /
  awake) inside `systemd-run --user --scope`. Defaults: TASK=SprintV3-D2 (drop `-D2` for
  50 Hz: `TASK=xTerra-Mjlab-Velocity-SprintV3-Dhav1w scripts/tmux_train_v3.sh`), 4096 envs,
  MAX_ITER 8000, EVAL_EVERY 500, SUITE_EVERY 1000, AWAKE_HOURS 12. Run name
  `v3[d2]_scratch_<date>`; checkpoints land in `logs/him_rsl_rl/mjlab/sprint/sprintv3/<ts>_<run>/`;
  stdout/eval/suite logs in `logs/him_rsl_rl/mjlab/dhav1w/sprint_v3/`.
  **Known issue:** at the last launch the eval and suite windows failed (quoting of
  `$(find …)`); I patched FIND_RUN quoting and moved the suite into
  `scripts/v3_suite_watch.sh`, but the full launcher has NOT been re-verified end-to-end —
  check all 5 windows after the next launch (if eval/suite die, start them by hand with the
  explicit run dir, as done before).
- `scripts/tmux_train_v2.sh` — v2 launcher (session `dhav`).
- `scripts/mjlab/eval_drift.py <task> <ckpt> --speeds … --num-envs 128 [--flat]
  [--payload-kg 10] [--payload-com X Y Z] [--heading-hold K --heading-ki KI]` — the full
  per-speed table (§0.2). `--payload-com` pins the TRUNK-COM offset (whole-robot shift ≈
  ×18.08/32.91 at 10 kg).
- `scripts/mjlab/eval_ckpts_to_tb.py <task> <run_dir> --every 500 --payload-kg 10 --watch` —
  per-speed TensorBoard tags.
- `scripts/v3_eval_suite.py <ckpt> --task <task> [--official]` — one report per checkpoint in
  `analysis/v3_suite/<run>/<ckpt>/summary.md`: MuJoCo (dev driver) instant launch 3/5/7, turn
  standing/at 3 m/s, sideways, 7 m/s 14 s dash drift, 250 N push, hardware report at 6 m/s;
  mjlab worst-case placements (whole-robot COM centre / ±7 / +14 cm) + rough & flat tables.
  (`--official` path inside the suite is a diagnostic, NOT the exact evaluation.)
- `scripts/v3_suite_watch.sh <run_dir> <task> [EVERY]` — runs the suite on new checkpoints.
- `scripts/official_eval.sh <ckpt>` (+ `TOP=1`, `TERRAIN=1`) — **the exact xTerra evaluation**:
  export → `--check` → `eval_hs_dhav1w.sh final.pt` from a clean git worktree
  `.xterra_clean` of origin/main; refuses to run if any evaluator file differs from xTerra's
  starter commit **b9a62dc**. Not yet run on any checkpoint.
- `scripts/export_final.py` — our exporter (estimator fold-in; `--heading-hold KP KI`).
- `scripts/dev/sim2sim_mujoco_dhav1w.py` — our MuJoCo driver (ramped `--cmd-accel`,
  `--heading-hold`, `--heading-ki`, estimator checkpoints, `--payload-com-xy`); imports helpers
  from `scripts/`. `scripts/dev/eval_hs_dhav1w_to7.sh` — eval wrapper with vx to 7 m/s.
- Pristine xTerra evaluator files (byte-identical to b9a62dc; DO NOT MODIFY):
  `scripts/eval_hs_dhav1w.sh, eval_policy_dhav1w.py, sim2sim_mujoco_dhav1w.py, _scene_load.py,
  _scene_builder.py, _actuator.py, _contacts.py, _pose_frame.py, _analytics.py`.
- TensorBoard: `--logdir logs/him_rsl_rl/mjlab/sprint --port 6006`.

Other modified tracked files: `config/dhav1w/__init__.py` (task registrations),
`config/dhav1w/rl_cfg.py`, `mdp/go2_parity_rewards.py` (directional_progress keyed on ramp
target + `command_rate_slack`), `scripts/export_final.py`. New untracked: `mdp/sprint.py,
sprint_v3.py, symmetry.py`, `rl/estimator.py`, `sprint_env_cfg.py, sprint_v2_env_cfg.py,
sprint_v3_env_cfg.py`, all scripts above. **Nothing committed.** Before any submission commit:
evaluator files must stay pristine; runner/architecture files (estimator) must be committed
with the checkpoint.

---

## 10. Open questions for xTerra (draft given to the user; not sent as far as known)

1. May `final.pt` keep internal state between calls (gyro-integrated heading)? Called once per
   control step, in order, one robot? Reset signal between rollouts in the hidden sim eval?
   (Exporter docstring suggests yes if declared in deploy.yaml.)
2. May we enable self-collision in training (conaffinity) to match `dhav1w.xml`?
3. PS says 50 Hz, README says decimation 2 — is a 100 Hz policy accepted on hardware?
4. Does the hidden sim eval measure straight-line drift without steering? What counts as a
   self-collision?
5. Does their zero-state calibration zero the gyro bias; which IMU (noise/bias specs)?

Answered from the colleagues' guide + code: the official evaluator commands full speed
instantly from standing (`eval_policy_dhav1w.py` holds a constant `cmd_vel` from step 0;
2.5 s transient discarded from stats, falls still count).

---

## 11. Pending / next steps (in the order the conversation left them)

1. **Last user question:** how IMU noise is handled → answered (§8 noise/bias gap). Offered:
   add per-episode gyro-bias randomization (±0.01 rad/s) in training, and test the wrapper with
   training-level noise and biases 0/±0.005/±0.01 in MuJoCo (add noise/bias options to the dev
   driver); maybe a slower integral term. **Awaiting user's choice** ("Yes, do both" / "Only
   test the wrapper").
2. **Restart SprintV3 training** (user stopped the D2 run at ~it 300 to build the wrapper).
   Asked "Restart D2 run" vs "Run 50 Hz instead" — no answer yet. Before/after restarting,
   diagnose the high early fall rate (0.30 at it 273, all 70° tilts): break falls down by lane
   (instant launch / skate lane / obstacles / payload) — consider fewer instant launches early,
   or keeping the skate lane but ramping it, if the cap doesn't move by ~it 1000.
3. Verify all tmux windows after launch (§9 known issue).
4. Run `scripts/official_eval.sh` on model_9999 (true xTerra-exact baseline) and on SprintV3
   candidates; also with the heading-hold export.
5. Send xTerra the questions (§10).
6. Later: speed-only ceiling test (2 h), gait probe metrics (landing position, stance time per
   leg, torque-limit time), best-checkpoint folders by measured results, grass drag, battery
   sag, Raspberry Pi timing, technical report with ablations (one change per test), MODEL_CARD.
7. Realistic target: robust 5.5–6 m/s with 10 kg; 7 m/s with 10 kg very unlikely with this
   gait/motors (colleagues' analysis + our data).

Pass targets agreed for a candidate (MuJoCo / evaluator): cruise ≥ 5.5 m/s at 10 kg (7 m/s
cmd); instant launch 3/5/7 no fall; 1/3 m/s cmds ≥ 0.95/2.85; turning ≥ 0.4 rad/s at a 0.5
command standing and at 3 m/s; worst PS payload drift ≤ 1 m/10 m at 7 m/s (no heading help);
stance ≥ 0.30 m, no self-contact; hardware report no FAIL; push/kerb/randomized 0 falls.
