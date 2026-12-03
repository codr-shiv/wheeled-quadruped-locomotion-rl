# End-to-end from-scratch training pipeline (branch `scratch_run`)

## LIVE STATUS (updated 2026-11-29 15:30 IST)

**The run is LIVE:** `xt-e2e`, a persistent user service enabled at boot. It resumes from the last checkpoint after any crash or reboot.
- **Started:** 11:04 from iteration 0.
- **Now:** S0 at iteration ~5000. **S0 ends at 6000** (~15:55), then S1 starts automatically.
- **Speed:** ~2.0 s/iteration (S5 ~2.25). Remaining ≈ 29k iterations ≈ 16–17 h training + ~5 h gates/selection, so **final.pt ≈ 2026-11-30 afternoon**.
- **Watch it:**
  - TensorBoard `http://localhost:6006` → CUSTOM SCALARS (important curves only, one chart each, gate curves included);
  - `python train/run_pipeline.py status`;
  - `logs/pipeline/pipeline.log`.
- **Stop cleanly:** `touch logs/pipeline/STOP`. **Resume:** `train/launch.sh`.

**S0 so far:** pilot check passed at 1000.
- Forward cap 3.44 m/s (since ~1100) and vy ±1.0 (since ~800); yaw widened by itself to ±1.25. Terrain level ~5.8.
- Falls rare (0.03 per window); self-collision 0.24 per window is the main failure (as in best_s2's run).
- Reward ~123, value loss 0.32, action std 1.38, all stable. No NaN.

| gate | Terrain.py falls (/72) | cruise m/s | audit /307 | audit self-contact |
|---|---|---|---|---|
| 500 | 68 | 2.38 | 258 | no |
| 1000 | 47 | 2.92 | 258 | no |
| 1500 | 37 | 3.04 | 262 | **yes** (μ 1.6 turn) |
| 2000 | 32 | 3.06 | 264 | no |
| 2500 | 68 | 3.00 | 277 | — |
| 3000 | 36 | 3.18 | 265 | — |
| 3500 | **32** | 3.18 | 277 | — |
| 4000 | 56 | 2.99 | 261 | — |
| 4500 | 34 | 3.14 | 276 | — |

These gates test the 10 kg corner payload and 250 N shoves, which S0 does not train on (the corner payload comes in S2).
- **Flat-speed "drop" from 3.8 to 3.1 m/s:** the policy stopped leg-stroking below the wheel limit and now rolls with still legs. That is intended in S0; speed above 3.44 is S1's job.
- **Bar for the final policy** (best_s2 re-baselined on fresh seeds 300–395):
  - **31/288 falls (10.8 %) raw under flipped braking** (the training law);
  - 21/288 governed;
  - 4/288 raw under its old DC-braking law.

  Flipped braking costs best_s2 about 8× the falls.

**17:22 update:**
- S0 ended at 6000; selected model_6000 (53/288 falls on 96 seeds).
- S1 was cut short twice by a false collapse alarm (fall-penalty value-loss rise). The detector is fixed, S1's premature selection and S2 are archived, and S1 resumed at 17:20 from iteration 900 (cap 4.19 → 5.5) toward its min 5000.

### Decisions and changes since the plan was approved (all reproducible from `configs/pipeline.yaml` + code)
1. **Fall penalty:** −250 per fall **from S1 on; none in S0** (learn to stand and roll first). The penalty sweep was stopped as moot.
2. **Yaw fix:** S0's curriculum never widened yaw past ±1.0. **From S1 on, vy ±1 and yaw ±1.5 are held fixed** (`command.fixed_axes`), as in best_s2's lineage.
3. **S0 exit rule:** checks forward + sideways only (`exit_axes`), so **S0 ends at its min 6000** instead of the 9000 cap (saves ~1.7 h).
4. **Selection:** prefers checkpoints with **no audit self-contact and no audit falls** (organisers' gate). S6 cap steps are rejected if they lose the no-self-contact check.
5. **No governor; TensorBoard** shows only the important curves.
6. **Provenance:** every stage (re)start saves its config, git status and a code snapshot to `logs/pipeline/<stage>/provenance/`.
7. **Bugs found by the dry runs and fixed** (each would have hit the real run, most at the end):
   - S6 cap-step names crashed the gate;
   - the selected checkpoint was copied without `params/`, so the final export failed;
   - the state path was static;
   - a gate result was dropped when the next gate started;
   - the same gate was recorded twice.
8. **System crash 13:20** (kernel soft lockup after a Wi-Fi driver hang):
   - lost ~40 iterations only (resumed from `model_3900`);
   - `state.json` was zero-filled and has been rebuilt; state writes are now fsync'd with a `.bak`;
   - the services are now persistent and boot-enabled;
   - resume restores terrain levels too.
9. **Logs:** everything is on disk. Bulky duplicates (raw console log, per-gate exports) are git-ignored; tracked `logs/pipeline` ≈ 17 MB.
10. **Tests:** 118 pass. Nothing is committed yet (commit only when you ask).

### Still to do
- Watch each stage. Key checks:
  - S1 flat speed should climb past 4.5–5 m/s within its first 1000–1500 iterations;
  - the value-loss jump at S1 start is expected (fall penalty appears);
  - μ 1.6 turn self-clearance;
  - ADR progress in S3–S5;
  - S4 guard;
  - S6 acceptance.
- After `final`: check `final.pt` and `logs/eval/EVALUATION.md`; update README (remove "interim") and the model card; write the report and presentation PDFs; commit when asked.

---

## Context

`best_s2` (`submission/final.pt`) is the end of a 33,400-iteration lineage. Along the way it went through several reward restructures, a DC-law motor model that was later corrected, rejected branches and hand-set warm starts. Its own repository cannot reproduce it. The endterm guidelines forbid exactly that ("must not commit a final.pt that the repository cannot reproduce").

The goal: **one scripted, reproducible pipeline, from iteration 0, about 35,000 iterations, run once.** It should produce a policy at least as good as best_s2, ideally better. It must:
- follow the endterm guidelines and the Review Meet word for word;
- take every robot constant from `dhav1w_constants.py`;
- use the official XTerra leg curve (`handover/image.png`) from iteration 0;
- add forces at any point in any direction, and up to 40 ms latency, stage by stage;
- answer the sim-to-real gap review (`xterra_sim2real_remaining_gaps-1.pdf`).

**User decisions (recorded):**
- **Braking** = the motoring curve flipped: |τ| ≤ τ_xt(|ω|) in all four quadrants (Review Meet: "For braking, flip the existing curve for now").
- **Latency** = total sensor → actuation latency ≤ 40 ms.
- **No IMU governor** anywhere; `final.pt` = clamp + actor.
- **About 35k iterations**, no stalls, realistic stage expectations.
- **FULL_COLLISION** in the constants file is updated to match the XML (conaffinity 1, wheel condim 6, friction (0.6, 0.02, 0.01), solimp width 0.001); the overrides are then removed.
- **Team code** `team8914`.
- **Keep best_s2 only as a baseline**; `git rm` `best_models/` and `candidates/`.

Phase 0 passed and the run was launched on your go (2026-11-29 11:04).

---

## 1. Rules the pipeline is built to satisfy (traceability)

| Source | Requirement | How the plan meets it |
|---|---|---|
| Guidelines §1.1 | `final.pt` at repo root; architecture in runner files; loads without extra code; 360-obs layout in repo order; 16 outputs at 50 Hz; one policy; blind; Pi-class | Root `final.pt` (TorchScript, stock MLP 512-256-128) plus `runners/`. 6 × 60 obs, unchanged; no perception; no switching. |
| §1.2 | every file to reproduce: scripts, env/reward, curriculum, DR, configs, **seeds**, **training logs** | `train/`, `configs/pipeline.yaml` (no hidden env vars), seed 42, `logs/` tracked (except raw checkpoints). |
| §1.3 / §1.4 | report (findings, experiments, ablations, setup, timeline, licences); novelty presentation | `report/team8914_technical_report.pdf` and `presentation/team8914_novelty_presentation.pdf`. Content is a follow-up; the folders and skeleton are created here. |
| §2 | `final.pt`, `runners/`, `train/`, `configs/`, `logs/` (incl. speed, CoT, push recovery, payload results), `report/`, `presentation/`, `README.md` | §6 below. |
| §3 / PS | 70° pitch/roll = fall; start from standing; 100 m dash on open ground | `fell_over` at 70°; standing lane 15 %; ramp from rest; per-wheel friction DR. |
| Policy expectations | fast vx (main); low CoT; vy and yaw tracking; no falls or self-collision; 250 N × 0.1 s lateral push; yaw at speed; ≥ 10 kg payload with COM ±7 cm x/y, +14 cm z; unknown friction | Every one is a gate metric (§5). Corner-payload lane; push from iteration 0; friction 0.15–1.6 per wheel, re-sampled. |
| §4 Allowed | DR of friction, mass, COM, motor strength, latency, noise; pushes; privileged critic; history | All used, and declared in the report. |
| §4 Not allowed | perception; switching; fixed friction; reverse-engineering the hidden eval; changing model, gains or interface; omitting files | No XML/URDF/gain/interface edits. Gains are only *randomised* around the nominal in DR. Only the organisers' public Terrain.py is used for evaluation, never for detecting the eval setup. |
| Review Meet | stance near nominal; no nosedive; wheels under hips and front; hips at 0; no self-collision, with a gap; smooth, no violent onset; legs quiet when not needed; vx/vy/yaw tracking incl. high-μ yaw; zero-command drift; pushes and kicks any time while moving; do not rely on peak torque (derating); cut power at speed; braking = flipped curve | Keep s2_v1's full reward set (pose L2, hips, ±5 cm height deadband, nose-down, self-clearance 2 cm, smoothness, soft torque limit at 75 %, power, stand-still), the audit gate and the yaw tests at μ 0.4/1/1.6. Forces anywhere in Stage S4. |
| Gap PDF | actuator uncertainty, gains, mass/damping, obs latency (HIGH), governor (HIGH), wheel model, contact, compound conditions, statistics | Effort/kp/kd/noise/mass/damping by ADR (S3). Latency 0–40 ms incl. sensor side and wheels (S5). Governor removed. Wheel contact condim 6 and spin/roll friction DR. Compound stress matrix and fresh-seed Wilson CIs in the gates. |

---

## 2. Motor curve from iteration 0 (no DC law for legs, ever)

From `handover/image.png`: τ(ω) = min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²), 0 ≤ ω ≤ 24.3 rad/s (hip/thigh, joint side). The knee is 2·τ(2ω). Negative speed is mirrored. Braking is the flipped curve, so **|τ| ≤ τ_xt(|ω|) in every quadrant**, times the effort scale. Wheels keep the DC law from the constants (14 N·m, 45 rad/s; "wheel curve to follow").

- `dhav1w_constants.py` gains `XT_PLATEAU = 38.71`, `XT_C0 = 53.34`, `XT_C1 = 0.9759`, `XT_C2 = 0.04997` and `XT_ZERO_SPEED = 24.3`. The knee uses `KNEE_REDUCTION`, and the nominal efforts are `EFFORT_HIP` / `EFFORT_KNEE`.
- `xterra_loco/actuator_curves.py` imports those constants and gains `limits_np` / `limits_torch(w, ratio) -> (−τ, +τ)`.
- **New `XtCurveActuator`** in `assets/dhav1w/xt_curve_actuator.py`:
  - subclasses mjlab `DcMotorActuator`, so delay buffers and fusing still work;
  - `control_law` = PD → clamp to ±τ_xt(|ω|)·(force_limit / nominal) → motor noise → re-clamp;
  - no α, no DC blend.
- `DHAV1W_ARTICULATION_XT[_DELAYED]` in the constants file uses it for the legs and `DHAV1W_WHEEL_ACTUATOR_CFG` for the wheels.
- `deploy_terms.soft_torque_limit(law="plant")` uses the same `limits_torch`. The knee ratio comes from `KNEE_REDUCTION`, replacing the `vnl < 15` heuristic at `deploy_terms.py:153`.
- **Test model:** `scripts/_actuator.py --actuator-model xterra2026` switches to flipped braking (identical to training). New `xterra2026_dcbrake` (best_s2's training law) is for comparisons. The organisers' default DC law stays available as `auto`.
- `deploy.yaml` keeps its DC actuator descriptor block, generated from the constants, so the team's Terrain.py (our own stress test, not an organiser script) default is unchanged. It adds an `actuator.leg_curve` block (coefficients + `braking: flipped`) for the report and runners.

---

## 3. Constants consistency (`dhav1w_constants.py` is the single source of truth)

1. **Update `FULL_COLLISION`** to conaffinity 1, wheel condim 6, wheel friction (0.6, 0.02, 0.01), wheel solimp (0.9, 0.95, 0.001). Then delete the overrides at `deploy_env_cfg.py:169` (conaffinity), `:310/348` (`EVAL_WHEEL_SOLIMP`) and `:804-813` (condim 6 / friction).
2. **Add** `STANCE_HEIGHT = 0.44049` and `WHEEL_ROLL_LIMIT = WHEEL_MAX_SPEED * DHAV1W_WHEEL_RADIUS` (3.44). Replace every literal 0.44049 / 3.44 / 0.086 / 40 / 80 / 19.0315 / 9.51575 / 0.125 / 0.25 / 5.0 with an import:
   - `deploy_env_cfg.py:75-76`;
   - `phase1_env_cfg.py:399`, `phase1_highspeed_env_cfg.py:55`;
   - `deploy_terms.py:33-34, 647, 711, 754, 786, 877`;
   - `commands.py:127` (the 0.38 default → `STANCE_HEIGHT`);
   - `scripts/deploy_audit.py:47, 52, 53`, `scripts/export_deploy.py:24`;
   - `scripts/_actuator.py:33-38` (fixes calf 9.5157 → 9.51575), `scripts/mjlab/eval_speed_sweep.py:49`;
   - the speed-probe tool;
   - tests (`test_xt_curve.py:28` 9.5157, `test_deploy_terms.py`).
3. **Fix the conflicting fallbacks to the constants' values:**
   - `sim2sim_mujoco_dhav1w.py:102-107` rear pose 1.0 / −1.44 → 0.87 / −1.37528;
   - `:114` wheel kd 5.0 → 0.5;
   - `:116, 286` calf effort 40 → 80;
   - `:118` wheel clip 8 → 45;
   - `:450-453` wheel scale 2.5 → 5.0;
   - `eval_policy_dhav1w.py:74, 183` spawn z 0.42 → 0.45.

   These apply only when `deploy.yaml` is missing; they become imports.
4. **Not edited (rules forbid changing the provided model), listed in the report:**
   - XML "stand" keyframe (`dhav1w.xml:325-326`, unused);
   - XML wheel sliding friction 0.8 vs constants 0.6 (moot: per-wheel friction is randomised 0.15–1.6);
   - URDF velocity limits 6.8 / 73 (the URDF is not loaded).
5. **New `tests/test_constants_consistency.py`:**
   - builds every pipeline stage's env cfg and asserts actuators (class = `XtCurveActuator` for legs, gains, efforts, armature, delays), collision, init state, action scales and wheel clip equal the constants;
   - asserts the generated `deploy.yaml` equals the constants;
   - scans `xterra_loco/`, `scripts/`, `runners/`, `train/` for the banned literals outside `dhav1w_constants.py`.

---

## 4. The pipeline: 7 stages, one task family, one reward set

### Shared design
- **New file** `config/dhav1w/e2e_env_cfg.py`, tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0 … S6`. Composed from the existing, proven term functions. The legacy `Deploy-*` tasks stay registered for provenance but are unused.
- **Reward = s2_v1's resolved 33-term set from iteration 0**, weights unchanged:
  - stumble_reflex +2; lin_vel_z −2; ang_vel_xy −0.05; flat_orientation −2; upward +1; base_height deadband −100; torques −2.5e-5; acc −2.5e-7 / −2.5e-9; pos_limits −5; power −2e-5; soft_torque_limit −5 (75 %, plant law); stand_still −2; joint_pos_penalty (speed-eased) −1; hip deviation −0.1; mirror −0.05; action_rate −0.01; smoothness −0.01; undesired_contacts −1; contact_forces −1.5e-4;
  - track x (speed-scaled) 2, y 2, yaw 3; feet_air_time_step +1; air-time variance −1; self_clearance −1; nose_down_rate −0.4; cg_circle −1 / cg_rate −1 / cg_outside −10; diagonal_pair_gait +1.2; stroke_headroom +0.7; progress 2; ride_attitude_rate −2.462.

  **Plus (user decision): a fall penalty of −250 reward units per fall event.** This is a new term `fall_penalty` = 1 on the step where `fell_over` (70°) or `base_contact` terminates the episode (not time-outs, not self-collision, not off_grid). Weight −250 / dt = −12,500, so one fall costs exactly 250 after mjlab's dt scaling. It is active from iteration 0 in every stage and is a fixed constant, not a moving multiplier.
  - The value is set in `configs/pipeline.yaml` and logged per stage (rate of fall events, value loss).
  - Caveat from the record: a fixed −60 termination penalty (fix 3) shifted yaw and power, and a moving price (plan B) collapsed training. The hard-failure auto-revert (value loss > 5× stage median with std rising) watches for this.

  Speed, gait and ride terms are gated (> 3.44 m/s or impact windows), so they are inert until a stage opens them. One reward set means no critic shock at stage changes. Fix 10 is added only in S6.
- **Fixed from iteration 0:**
  - run A terrain grid (10 × 6 tiles of 10 m; flat 0.1, rough 0.2, boxes 0.7, 2.5–12 cm) under the terrain curriculum from level 0;
  - `off_grid` time-out; terminations (70° fall, base contact, self-collision, bad root, NaN guard);
  - symmetry augmentation; 4096 envs × 24 steps; PPO exactly as s2_v1 (lr 1e-3 adaptive KL 0.01, 5 epochs, 8 minibatches, γ 0.99, λ 0.95, entropy 0.01, clip 0.2, std cap 4); **seed 42**;
  - official curve with flipped braking; leg delay 5–20 ms (constants `delay_min_lag` 1 / `delay_max_lag` 4);
  - encoder bias ±0.015; base push 50–300 N × 0.08–0.12 s every 4–8 s, 70 % lateral (covers 250 N × 0.1 s);
  - payload box (`PAYLOAD_ALPHA` / `T_XY` / `T_Z`, 20 % zero); 15 % standing, 20 % forward, heading 0.5, 10 % turn-in-place lane;
  - 1 s command ramp with 20 % step envs; lateral-acceleration envelope 2.943 m/s².
- **Stage transitions** = warm start (actor + critic) from the stage's *selected* checkpoint. New in `runner.py`: carry terrain levels and the command / ADR curriculum state across warm starts when the terrain cfg hash matches. This removes the ~400-iteration terrain-reset transient seen 6 times in the old lineage.
- **Anchor:** KL-to-reference PPO (`anchored_ppo.py`, β 0.1) from S2 onward, reference = the previous stage's selected checkpoint. This is the fix that stopped the checkpoint lottery. No anchor in S0/S1: S1 has to learn strokes S0 never saw.
- **ADR ranges reached in a stage are frozen** into `logs/pipeline/<stage>/adr_final_ranges.json` (written by the orchestrator, not by hand) and carried as `fixed` dims into later stages.
- **No stalls by construction:**
  - A stage ends at the first of: (a) exit criteria met and held, (b) 2 consecutive gates with no improvement once its curriculum/ADR is complete (the stall becomes a transition, not a stop), (c) its iteration cap.
  - Unused iterations roll over to later stages.
  - A stage never ends while its curriculum or ADR is still widening and screens are improving ("let it learn").
  - **Hard-failure auto-revert:** NaN, or value loss > 5× the stage median with action std up > 25 %, or mean reward down > 50 % (the plan B collapse signature). Then revert to the last good checkpoint, close the stage and report.

### Stage table (35,000 iterations; ~2.1 s/iteration → ~20.5 h of training)

| Stage | Iterations (cap) | Starts from | What is introduced | Exit criteria | Realistic expectation (from earlier runs) |
|---|---|---|---|---|---|
| **S0 Foundation** | 0 → 9,000 (min 6,000; now ends at 6,000, exit checks forward + sideways only) | scratch | Everything in "fixed" above. Command curriculum from ±1 m/s, ±0.5, ±1 rad/s → x −1.5…3.44, y ±1, yaw ±1.5 (widen when tracking > 0.8 × weight). Per-wheel friction 0.3–1.6, re-sampled 2.5–4 s. | Ranges at max ≥ 1,000 iterations; terrain level plateau; screens at 3.44 m/s improving / flat | The Deploy stage reached audit 279 at 6,000 on easier terrain, and the obstacle stage reached 281 at 4,000. Expect audit ≥ 270 by ~6k and in-range Terrain falls ≈ obstacle-stage level. **Pilot checkpoints at 300 / 1,000 / 2,000** (§5.4). |
| **S1 Speed** | → 17,000 (min 5,000) | S0 selected | Forward cap 3.44 → 5.5 by the Speed4 hysteresis curriculum (step 0.25, promote at mean pooled top-band error < 0.20 over 3 windows, demote > 0.30, floor 3.44); at-cap lane 0.2; friction widened to 0.15–1.6; **fall penalty −250 from here; vy ±1 / yaw ±1.5 held fixed from here** | Cap at 5.5 held ≥ 1,500 iterations with band error < 0.2 | The DC era reached 5.1 m/s at a 5.5 command after ~6k speed iterations (with curriculum bugs). The official knee has more headroom (zero torque at 12.15 rad/s). Expect the cap at 5.5 by ~3–4k and flat ≥ 5.2 m/s at 5.5 by stage end. |
| **S2 Heavy corner payload** | → 20,000 (min 1,500) | S1 selected | Corner lane 0.3 (8–12 kg at the ±7/±7 cm corner, 10–16 cm up); cap fixed 5.5; anchor β 0.1 | 2 gates without improvement after 1,500 | s1_v5a: falls 16 → 11 / 288 and obstacle speed +11 % within 700 iterations with the anchor. |
| **S3 Motor / sensor DR** | → 23,500 (min 1,500) | S2 selected | ADR (Akkaya, p_b 0.5, m 240, relative scoring, 10 % reference robots, t 0.80 / 0.95): kp/kd 0.75–1.25, effort 0.85–1.15 (legs + wheels), motor noise 0–8 %, link mass ±8 %, joint damping ±15 %, wheel spin 0.003–0.05 / roll 0.001–0.025, obs noise ×1–1.5 | All dims at limits ≥ 500 iterations; then gates | s2_v1: every dim at its limit by ~650; best at 700–1,100; falls 11 → 5 / 288; standstill yaw error −60 %. |
| **S4 Forces anywhere** | → 26,500 (min 1,500) | S3 selected | `forces.omni_forces` with **one disturbance per event at the validated push rate** (every 4–8 s, one of: off-CoM base push at any point on the trunk box, any direction incl. vertical; thigh/calf/wheel kick; sustained pull). ADR: push offset 0–1, vertical 0–0.7, kick 0–100 N, pull 0–60 N. ADR success also requires the turn-while-moving tracking minimum. | ADR complete + 2 flat gates | The old Stage 3 (separate channels, ~3× disturbance density) made the policy defensive: turn yaw 0.24 → 0.38, obstacle speed −16 %. Keeping the event rate at the validated push rate is the measured-cause fix. **Guard:** turn yaw ≤ S3 + 0.03, obstacle cruise ≥ S3 − 5 %, falls not significantly worse. **Fallback:** the S4 checkpoint with the widest ranges that passes the guard, else S3 with forces at nominal (reported). |
| **S5 Latency 0–40 ms** | → 31,500 (min 2,000) | S4 selected | Total loop latency L per robot per episode. ADR on L_max 20 → 40 ms (Δ 5 ms). L = obs delay (0 or 1 policy tick = 20 ms, on gyro / gravity / joint pos / vel; history built from delayed values) + actuator lag at 5 ms substeps (mjlab buffer capacity 8), **legs and wheels**. 40 % of robots in the nominal 5–20 ms band (incl. 10 % reference robots) so low latency is never untrained. Code restored from 07fe860 (`obs_delayed`, `actuator_lag_reset`) and extended to wheels. | L_max = 40 held ≥ 1,000 iterations + 2 flat gates | Baselines (actuator delay, Terrain gamma 1, 144 runs): best_s2 2.1 / 2.8 / 15.3 / 85 % falls at 0 / 20 / 40 / 60 ms. Target: 40 ms ≤ 7 %, 0 ms not worse than S4, speed loss at 0 ms ≤ 3 %. |
| **S6 Speed polish (optional accept)** | → 35,000 | S5 selected | Fix 10: wide x kernel exp(−e²/2²), weight 3, commands > 3.44 (restored from 07fe860). Cap raised in 0.25 m/s steps from the cap S1 reached (4.44 → 4.69 … 5.94, `command.s6_steps`, 500 iterations each; decision 2026-11-29), each kept only after a passing gate; the first rejected step ends S6. Everything else at full envelope; anchor S5. | Per-step gate | Phase 1 (fix 10) gave +10 % obstacle cruise and held 6.0 m/s with 10 kg at equal pooled falls. But it lost 6 smoothness / clearance audit checks and was more latency-sensitive. **Accepted only if** none of those checks is lost vs S5 and 40 ms falls are not worse; **otherwise S5 ships.** |

Overrun policy: S0/S1 may borrow up to 2,000 iterations from S6 if their curricula are still progressing. S6 shrinks first, then S5's consolidation tail.

---

## 5. Evaluation, gates and selection (the judge of every decision)

### 5.1 Evaluation motor law
Every evaluation uses **official curve + flipped braking** (= training), plus a check under `xterra2026_dcbrake` and the organisers' DC default. The hidden evaluator's law is unknown, so the shipped policy must not regress under any of them.

### 5.2 Gates
Every 500 iterations, run on CPU while the GPU keeps training; ≤ 14 workers, `OMP_NUM_THREADS=1`, memory-capped units.
- Export (clamp only).
- `deploy_audit.py` (22 scenarios, ~300 checks).
- `speed_probe` / clamp sweep at 0 and 10 kg.
- Terrain.py gamma 1 headless: cruise55 / stopgo / steer4, 24 seeds (48 at stage gates).
  Terrain.py is pinned to the organisers' `ultimate_test` commit `6f3d298` (`gates.terrain_ref`, extracted to `.cache/terrain_ref/`); a gate with 0 runs is invalid and never selected.
- Stage-specific: force sweep ×2–×6 (S4+), latency sweep 0/20/40/60 ms actuator + obs (S5+).
- Verdict lines lead with regressions.

### 5.3 Stage-end selection
- Top 3 screened checkpoints → 96 seeds (200–295, 288 runs) with Wilson CIs.
- **Fresh seeds 300–395 and 400–495 are reserved** for the final decision only (lesson: never judge on the seeds a reference was picked on).
- About 1 h per boundary, GPU idle (~6 h total).

### 5.4 Pilot gates in S0 (the only place a "cannot learn" risk exists)
| iteration | must hold |
|---|---|
| 300 | no NaN; episode length and tracking rising; no runaway std |
| 1,000 | command ranges widening; terrain level ≥ 1 |
| 2,000 | in-range flat audit falls 0; standing works |

On failure: stop and report with the diagnosis. Pre-agreed fallback config S0-b keeps flat/rough only for the first 2,000 iterations, then the boxes.

### 5.5 Final acceptance
Against best_s2 (governed `final.pt` **and** `final_nogov.pt`, re-measured on the same fresh seeds under both braking laws):

| metric | best_s2 | requirement |
|---|---|---|
| Terrain falls, pooled 576 fresh runs | 7 / 576 (1.2 %) | not significantly worse (Wilson); target lower |
| obstacle cruise / steer / stop-go | 3.66–3.70 / 3.80 / 2.44 m/s | ≥ |
| flat top speed 0 / 10 kg | 5.34 / 5.23 m/s | ≥ |
| standstill yaw error μ 0.4 / 1 / 1.6 | 0.044 / 0.092 / 0.113 | ≤ |
| turn-while-moving yaw error | 0.243 | ≤ (organiser item) |
| nosedive at a 2 m/s step | 0.113 rad | ≤; target passing the 0.1 check |
| audit | 283 / 307 | ≥, with no lost self-clearance / hip / wheel-placement / smoothness / stand-drift check |
| 40 ms actuator latency falls | 15.3 % | ≤ 7 % target |
| push 250 N at 1 / 3 / 5 m/s; force sweep | no fall; no fall at ×2 | same or better |
| CoT at 4 / 5 / 5.5 m/s | 0.47 / 0.48 / 0.51 | ≤ |
| real Terrain.py self-contacts | best_s2 rate | ≤ |

Plus the gap PDF's compound stress matrix: corner payload × low μ × push × 40 ms × kp/effort extremes. Reported raw, no training change.

---

## 6. Directory structure (guidelines §2)

```
final.pt                 # TorchScript: command clamp + lateral-acc envelope + actor. No governor.
deploy.yaml              # contract next to final.pt (the evaluator looks beside the policy / params/)
README.md                # setup (conda py3.12, pip -e ., requirements), one-command training, export, eval
runners/  policy.py      # actor architecture (MLP 360→512→256→128→16 ELU), load(final.pt | checkpoint)
          run_policy.py  # 50 Hz inference loop + obs builder contract (6×60, term-major, oldest first)
          README.md
train/    run_pipeline.py   # orchestrator: stages, launch (systemd-run --user, watchdog, auto-resume,
                            #   STOP file), gates, selection, ADR freezing, auto-revert
          eval/             # tracked copies of the outputs/runc tools: terrain_headless.py, speed_probe.py,
                            #   clamp_sweep.sh, fall_analysis.py, shove_test.py, terrain_selfcol_video.py, stage_monitor.sh
          README.md         # maps to the code that stays in place: xterra_loco/…, scripts/mjlab/train.py
configs/  pipeline.yaml     # every stage: task, iterations, warm/anchor, ADR dims + limits, curricula,
                            #   env vars (generated from here), seeds, gate seeds
          ppo.yaml, seeds.yaml
logs/     pipeline/<stage>/ # params/*.yaml, stage_env.json, console.log.gz, tfevents,
                            #   adr_final_ranges.json, selected model_N.pt
          gates/<stage>/    # gate and selection reports
          eval/             # speed_cot/, push_recovery/, payload/, latency/, sensitivity/, starter_eval/, terrain_fresh/
report/team8914_technical_report.pdf
presentation/team8914_novelty_presentation.pdf
baselines/best_s2/       # moved from submission/: weights, final.pt + final_nogov.pt, yamls, MODEL_CARD, evaluation, training_logs
submission/              # organisers' documented path: copies of the root final.pt, deploy.yaml, agent.yaml, MODEL_CARD.md
```

- **Code stays where it is** (moving `xterra_loco/` would break imports and the organisers' documented paths). `train/` and `configs/` are the entry points.
- **`.gitignore`:** `logs/` → `logs/*`, with `!logs/pipeline/`, `!logs/gates/`, `!logs/eval/`. The 74 GB `logs/him_rsl_rl/` stays ignored.
- **`git rm -r best_models/ candidates/`** (they remain in history). `DEPLOYABILITY_RESEARCH.md` and `handover/` move to `docs/`.
- **Reproducibility fixes:**
  - `anchored_ppo.py` no longer defaults the anchor to `submission/final_weights.pt` (explicit path required);
  - the watchdog `WARM` default is removed;
  - every env var is generated from `configs/pipeline.yaml` and recorded per stage;
  - `forces.py` cooldown `KeyError` fixed (restore the 07fe860 fallback);
  - export drops `--slowdown` and `GovernedPolicy`.
- A test asserts the root and `submission/` `final.pt` are byte-identical.

---

## 7. Execution order

**Phase 0: build and verify, no long training.** Each step has unit tests.
1. Layout moves, `.gitignore`, README skeleton, `runners/`.
2. Constants consolidation (§3) + `test_constants_consistency.py`.
3. `XtCurveActuator` with flipped braking + `_actuator.py` laws + tests:
   - bit-match training vs test model;
   - |τ| ≤ τ_xt in all quadrants;
   - effort scaling;
   - in-place params reach the fused group.
4. Restore and extend from 07fe860: obs delay, actuator lag (incl. wheels), fix 10; forces fix + one-channel scheduler; terrain/curriculum carry-over across warm starts.
5. `e2e_env_cfg.py` stages S0–S6 + `configs/pipeline.yaml` + orchestrator + gate tools in `train/eval/`.
6. Checks:
   - full test suite;
   - flattened cfg diff of S3 vs s2_v1's resolved `env.yaml` (only the intended differences may appear: actuator class / braking, collision now from the constants, carry-over);
   - 64-env × 50-iteration GPU smoke of every stage (stage switch, ADR freeze, auto-resume, STOP file, reboot-safe paths);
   - **best_s2 re-baselined under flipped braking** (audit, Terrain 96 seeds, latency sweep). This both sets the bar and shows how much the braking change alone matters.
7. Report to you, then wait for your go.

**Scope of this turn (user, 2026-11-29): prepare the repository and code only (Phase 0 steps 1–5 + unit tests + the GPU-free checks). No training and no GPU smoke runs until you say so. Repo layout exactly as the guidelines' §2 table.**

**Phase 1: the run.** `train/run_pipeline.py` as a `systemd-run --user` unit (watchdog, auto-resume, `STOP_WATCHDOG` before any deliberate stop; `KillMode=process` children are killed by PID). Checked every 20–25 min; no changes unless a diagnosed issue (standing rules).

**Phase 2: finalise.**
1. Final fresh-seed decision (S5 vs S6).
2. Export to root `final.pt` + `submission/`.
3. Populate `logs/eval/` (speed, CoT, push, payload, latency).
4. Update MODEL_CARD and README.
5. Commits on `scratch_run` only when you ask.

## 8. Novelty: the centre-of-gravity bound on the stroking gait

### 8.1 The idea
DHAV-Hy's wheels saturate at 40 rad/s × 0.086 m = 3.44 m/s. Every m/s above that has to come from **leg strokes**: a rearward sweep of a leg while its driven wheel is on the ground. No published RL controller does this on driven wheels (DEPLOYABILITY_RESEARCH §2.1, §11.2).

Strokes need leg freedom, and the pose penalty is eased above 3.0–3.44 m/s. Unconstrained, that freedom lets the body's mass swing far off its support: COM offsets of 8–13 cm were measured at 4–5 m/s, against ≤ 4.9 cm in the rolling range. That is the regime of nosedives and roll-overs.

The idea (proposed by the team's professor, 2026-11-24): **bound the horizontal projection of the robot's centre of gravity relative to the wheel support rectangle, and bound how fast it moves**, as a stability guard that lets the legs propel without letting the body leave its support. It is a learned, soft version of the classic static-stability-margin idea (support-polygon criteria for legged machines), applied here to a wheel-legged quadruped's leg-propelled gait above the rolling limit.

### 8.2 Exact formulation (as implemented, `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py:668-701`)
At every policy step (50 Hz), per robot:
- **COM** p = `subtree_com` of the root body, xy only. This is the whole-robot centre of mass, including the randomised payload (base mass and COM changes from the payload / corner-lane DR), so a heavy offset payload moves it as it would on hardware.
- **Support rectangle** = the four wheel-axle sites (`FL_axle`, `FR_axle`, `RR_axle`, `RL_axle`, taken in polygon order), xy in the world frame. Centre c = mean of the four.
- **Offset** d = ‖p − c‖.
- **Three penalties**, weights per second (mjlab scales by dt):

| term | formula | weight | calibration (DEPLOYABILITY_RESEARCH §11) |
|---|---|---|---|
| `cg_circle` | (max(d − r, 0) / r)², r = 7 cm | −1 | ≈ 0.7 per step at a 13 cm offset: the same order as the leg-pose penalty |
| `cg_rate` | \|d_t − d_{t−1}\| / Δt (m/s), zeroed on the first step of an episode | −1 | ≈ 0.2 per step at the measured p95 offset rate (15–24 cm/s) |
| `cg_outside` | max(−margin(p, rectangle), 0) / 5 cm, margin = signed distance to the nearest edge | −10 | never seen in any audit, so it dominates if it ever happens |

- The 7 cm circle comes from the professor's rule.
- The rate term penalises sway, the CG analogue of smoothness, and matches the Review Meet's "gentle body motion" and "no large height or attitude changes".
- The outside term is a near-hard barrier at the real support boundary.

### 8.3 Evidence it works (from the earlier lineage)
- **Measured before adoption** (Stage 1 model_6000, §8):
  - in the trained range the COM stays at p95 1.8–3.4 cm with a ≥ 13 cm margin;
  - 250 N shoves: 5–7.7 cm;
  - 4–5 m/s strokes: 8–13 cm.

  So a term that is silent in normal driving fires exactly in the stroking regime. That is why it was not added in the rolling-only stages and was added for speed.
- **Effect after adoption** (speed stage gate 2000, §11.3): COM offset at a 5 m/s command **29.6 → 4.5 cm**; no falls in the audit or the in-range stress test; audit 272 → 279; leg propulsion beginning (3.83 m/s at a 4 m/s command).
- It has been active in every stage since, including best_s2 (s2_v1's resolved reward set includes all three terms).

### 8.4 Known interactions and limits (stated honestly in the report)
- **Built-in offset.** At the calibrated stance the COM sits about 2 cm ahead of the rectangle centre. A 10 kg corner payload adds about 2 cm per axis. That uses part of the 7 cm circle before any dynamics, which is why the circle is quadratic and soft, not a barrier.
- **The rectangle is the axle rectangle, not the instantaneous contact polygon.** During strokes, 0–2 wheels can be airborne (Stage 4 analysis: 23 % of samples with no wheel down at 5.2 m/s), and the true support is smaller. The term is a conservative proxy, not a ZMP model. A contact-aware polygon is a possible future extension; it is **not** in this run because it has no offline validation.
- **It must not fight push recovery.** During shoves the COM *must* move relative to the wheels to recover, so the circle term is soft and the hard barrier is only at the rectangle edge.

### 8.5 Its place in the new pipeline
- **Active from iteration 0, in every stage, with unchanged weights**: the 33-term set includes it. At low speed it is near zero (in-range offsets are well inside 7 cm). It starts to matter as S1 opens strokes above 3.44 m/s. From S2 it also polices the 10 kg corner payload, and in S4 off-CoM forces.
- **Constants:** wheel positions come from the axle sites of the unmodified model; r = 7 cm and the 5 cm outside scale become named parameters in `configs/pipeline.yaml`. They are reward parameters, not robot constants, so they stay out of `dhav1w_constants.py`.
- **Gate metrics added to every gate** (the audit already logs the COM projection every tick, `deploy_audit.py`):
  - COM offset p95 / max and minimum rectangle margin per scenario: standing, 1–5 m/s, top speed 0 / 10 kg, turns, pushes, rough;
  - the same in Terrain.py runs, plus an offset-rate p95;
  - **pass rules:** the COM never leaves the rectangle in any scenario; at 4–5.5 m/s the offset p95 is no worse than best_s2's.
- **Report evidence without extra training:**
  1. offset / margin distributions per stage checkpoint (S0 → S6) and for best_s2;
  2. the share of the three terms in the reward per speed band (counterfactual reward breakdown, `reward_breakdown.py`);
  3. the historical before/after (29.6 → 4.5 cm);
  4. stroking-regime falls conditioned on offset.

  A no-CG ablation run is **not** in the 35k budget. If wanted, it is a separate, optional run after submission.

## 9. Main risks and how the plan contains them
- **From-scratch learning with boxes, the final reward and the official curve together has never been tried.** S0 pilot gates; pre-agreed S0-b fallback.
- **Flipped braking changes the stroke and braking dynamics** vs best_s2. It is trained from iteration 0, evaluated under the same law, and best_s2 is re-baselined under it.
- **Removing the governor** may add obstacle falls. best_s2 raw was 1 / 48 vs 0 / 48 in the sensitivity sweep. The policy is now trained and selected raw.
- **Forces and latency may cost speed.** ADR with reference robots, the anchor, per-stage guards and named fallbacks.
- **Checkpoint lottery.** Anchor, 96-seed selection, fresh-seed final decision with CIs.
