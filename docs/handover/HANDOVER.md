# Handover: DHAV-1W training, 2026-11-28

For the agent continuing on another PC. Read all of it before touching anything.

## 1. Rules the user has set (non-negotiable)

- **Commit / push only when the user asks.** Do not commit `candidates/` (the user said so explicitly).
- **Training monitoring rule.** Gate every 500 iterations (export, audit, Terrain test).
  - **Improves:** keep training.
  - **Stalls at 2 consecutive gates:** stop, propose changes, discuss before restarting.
  - **Degrades overall:** stop, diagnose why, find a fix with strong reasoning, then restart.
- **Judge every gate against the current best on what the user sees driving.** That means falls, cruise and top speed, speed recovery, push recovery and turn tracking. The audit check count is supporting evidence only. Lead with regressions. Verdicts: IMPROVED / STALLED / DEGRADED.
- **End every gate report with the Terrain.py command** for that checkpoint (absolute path; Terrain.py silently falls back to its own `submission/final.pt` if the path does not resolve):
  `cd ~/xterra_ultimate_test && <python> scripts/Terrain.py --model <ABS>/export/final.pt --gamma 1.0`
- **Discuss changes before starting a training run**, and start only when the user says so.
- **Do not change the URDF/MJCF, PD gains, policy I/O (360 in / 16 out), stance or posture.**
- **CPU load ≤ ~14 simulation workers** (`OMP_NUM_THREADS=1`).
- **Never stop someone else's GPU job.** Queue behind it.
- **Run training as a `systemd-run --user` unit**, so it survives the app or terminal closing.

## 2. State of the code

- Branch `constrained_test`, HEAD `bc02cdb`. **All work since then is uncommitted.** It is in `handover/code_vs_bc02cdb.patch`. Apply it with `git apply handover/code_vs_bc02cdb.patch` on a clean `bc02cdb` checkout.
- Then run `python -m unittest tests/test_deploy_terms.py tests/test_deploy_audit.py`. Expect 70 tests, all OK.
- **Contents of the patch:**

| What | Where | Status |
|---|---|---|
| Run C / C2 terms (leg rate / acceleration / power hinges, gated heave, style mask) | `mdp/deploy_terms.py`, tasks `Deploy-Smooth`, `Deploy-Smooth2` | rejected runs, kept for reproducibility |
| Run G: deployed governor in the actor's command obs (`governed_commands`, `governor_step`) | task `Deploy-Gov`; `runner.py` `XT_WARM_STD_SCALE`; `rl_cfg.py` `XT_ENTROPY_COEF` | rejected run; env vars default to off |
| Run S: run B's env with the forward cap free to rise 5.5 → 7.0 (Speed4 hysteresis) | task `Deploy-Speed5` (`dhav1w_deploy_speed5_env_cfg`) | was training on the old PC (see 4) |
| Official XTerra leg curve as a **test-only** motor model | `scripts/_actuator.py`, `--actuator-model xterra2026` | unit-tested; training does not use it |

- **Tools** (git-ignored, copy them into `outputs/runc/` on the new PC): `handover/tools/`.
  - `terrain_headless.py` runs the real `~/xterra_ultimate_test/scripts/Terrain.py` headless, with scripted keys and a fake viewer.
    - Schedules: `cruise55`, `low2`, `stopgo`, `steer4`, `full9` (command 9, clamped by the policy to its own cap).
    - `--save-logs DIR` writes 50 Hz logs (t, x, y, z, vf, yaw, roll, pitch, wx, wy, wz, governor cap).
    - Env `XT_ACT_LAW=xterra2026` swaps in the official motor curve. It patches only this process; the `xterra_ultimate_test` repo is untouched.
    - It expects to live at `<repo>/outputs/runc/` (it imports `<repo>/scripts/_actuator.py`) and `~/xterra_ultimate_test` to exist.
  - `gov_analysis.py LOGDIR SCHED`: trips per minute, push vs pitch share, time capped, time back to speed, mean speed, speed while not capped.
    - Its fall column misses falls in the last 0.5 s, so the **`terrain_headless.py` summary fall counts are the authoritative ones.**
  - `speed_probe.py POLICY.pt --cmds ... --payloads 0 10 [--actuator-model xterra2026]`: per joint, speed as a fraction of no-load and torque saturation, plus wheel contact and stride frequency, on flat ground through the audit rollout.
  - `compare_audit.py`, `trend.py` (training-log term trends), `gate_watch_s.sh` (gate template), `run_s_watchdog.sh` (auto-resume template), `xt2026_compare.sh`.
  - Hard-coded paths: `/home/robotics/xterra_high_speed_challenge`, `/home/robotics/miniconda3/envs/dhav/bin/python`. Fix them for the new PC.
  - Each tool gives every worker its own scene file (`*_hl<pid>.xml`, `*_sp<pid>.xml`), because parallel workers rewriting `scene_flat.xml` / `scene_terrain_gamma.xml` corrupt each other. **Do not run two audits that share `scene_flat.xml` at the same time.** `deploy_audit.py` itself still has that race; give it its own time slot.
- **Baselines** (metrics only): `handover/baselines/`. The Terrain logs (83 MB) are not included: every run is deterministic per seed, so regenerate them with the same `--seed0 200 --seeds 24`.

## 3. The best policy and the candidate

- **Submitted:** `submission/` = run B iteration 500 ("B 500"). The governor in its export is `--slowdown 3.0,1.0,1.5,1.5`.
- **Current best (candidate, NOT submitted):** `candidates/b500_gov_hold06/`. Same weights (`final_weights.pt` is byte-identical to `submission/final_weights.pt`); only the governor hold changes from 1.0 to 0.6 s.
  - Rebuild: `python scripts/export_deploy.py submission/final_weights.pt --out <dir> --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5`
  - Copy the `candidates/` folder over as-is (13 MB, git-ignored by the user's choice).
  - Evidence (headless Terrain, gamma 1, seeds 200–223, 3 schedules × 24): falls 2/72 vs 7/72 with hold 1.0; back to speed after a trip 2.46 vs 2.96 s; audit 276/307, identical.

**Warm-start checkpoint for the next run: `submission/final_weights.pt`** (full checkpoint: actor, critic, optimizer, curriculum state).

**Candidate baselines, same seeds:**

| | DC law (training model) | Official curve (test model) |
|---|---|---|
| Audit (governed export) | 276/307 | 276/307, no check differs |
| Flat top speed, 0 / 10 kg (5.5 clamp) | 5.22 / 5.19 m/s | 5.33 / 5.15 m/s |
| Knee at top speed, p95 of DC no-load / time saturated | 0.89–0.92 / 16–29 % | 1.04–1.12 / 0–3 % |
| Terrain falls, cruise55 + stopgo + steer4 (/72) | 3 (2 + 0 + 1) | 5 (3 + 0 + 2) |
| Full-throttle mean speed on obstacles | 3.51 m/s | 3.63 m/s |
| Governor trips per minute at full throttle | 8.2 | 7.2 |

## 4. What was tried and why it failed (do not repeat)

| Run | Change | Result | Lesson |
|---|---|---|---|
| C | leg target-rate / acceleration / power hinges + heave penalty, everywhere | DEGRADED. Terrain falls 15/32 at C 500 (B 2/32); 10 kg top speed 5.12 → 3.18 m/s at C 1000. | The penalties fought the fast knee motion B needs to absorb impacts and stroke. The heave term undid run B's suspension (vertical travel instead of rotation, which is what cut governor trips 55 % → 19 %). |
| C2 | the same terms only at ≤ 3.44 m/s and outside impacts; heave sinking-only | STALLED and stopped by the user. Not better than B on anything visible. | Masking removed the damage but gave no visible benefit. |
| Governor hold re-tune | export-only, hold 1.0 → 0.6 s | **IMPROVED** (the candidate above). v_safe 3.5 rejected: more falls. | Recovery time after a trip is set by the governor (hold + ramp), not by the policy. |
| G | deployed governor in the actor's command obs during training | DEGRADED. Flat top speed 5.23 → 3.34; it would not drive at a 5.5 command. | Exploration noise shakes the body, so the governor was capped 70–99 % of the time in training vs ~40 % deployed. High commands were rarely seen uncapped, and the policy forgot them. **Always compare training-time vs deploy-time statistics of anything put in the loop.** |
| S | run B's env with the cap free to rise 5.5 → 7.0 under hysteresis (only change) | Gate 500: STALLED (#1). Cap 5.5 → 5.75 → back to 5.5. Knee saturation 16 → 37 %. | Under the DC law the knee is the wall at ~5.2 m/s. The policy pushed the knee harder instead of moving work to the thigh. |

**Key physical finding** (`speed_probe.py`, B 500 at 5.5 m/s, DC law):
- Calf at 0.89–0.92 of no-load speed, saturated 16–29 % of the time.
- Thigh at 0.39–0.45, never saturated.
- Wheels at 40 rad/s with no torque left, off the ground 55–68 % of the time.

The calf both lifts the wheel and strokes on every stride (0.34 rad at 3.6 Hz ≈ 81 % of no-load), so under the DC law it is the limit.

**Under the official curve that wall mostly disappears.** The knee has 44.6 Nm at 8.5 rad/s (DC: 8.5 Nm) and is never saturated at 5.5 m/s. The training simulator is therefore pessimistic at speed compared with the real hardware.

## 5. The official hardware curve (organisers, 2026-11-27)

- **Hip / thigh, motoring side** (joint side, o40 actuator, G = 10, torque-sensor P50 fit):
  `tau(w) = min(38.71, 53.34 − 0.9759·w − 0.04997·w²)` for `0 ≤ w ≤ 24.3 rad/s` (plateau 38.7 Nm to the 9.9 rad/s corner, zero at 24.3).
- **Knee:** 2× the torque at half the speed, i.e. `tau_k(w) = 2·tau(2w)` (plateau 77.4 Nm, zero at 12.15 rad/s).
- **Negative speed:** mirrored (backward motoring).
- **Braking side:** NOT measured yet. Keep the DC law's braking limit (full 40 / 80 Nm) until they publish it.
- **"Ignore the physics model"** means the dashed outline in their plot. Use only the fitted line.
- **Wheels:** not covered. Keep them as they are.
- **Our current law** (mjlab `DcMotorActuator`, `dhav1w_constants.py`): linear `40·(1 − w/19.03)` hip/thigh, `80·(1 − w/9.52)` knee, braking at full effort. Implemented test-only in `scripts/_actuator.py::xt2026_motoring`; the unit tests pin the curve points.

**Open question to ask the organisers:** which curve does the *simulation* evaluation use? This decides the end distribution in Phase 2 below.

## 6. THE PLAN: shift the best policy gradually onto the hardware curve

**Goal:** fine-tune B 500 so it is at least as stable and fast on the official curve as the candidate is on the DC law, without losing anything on the DC law (the organisers' sim may still use it). Then, and only then, chase speed.

### Principle: grow a randomisation window, never jump

- Every robot gets its own blend factor `a`, re-sampled at each episode reset:
  `tau_max(w) = (1 − a)·DC(w) + a·OFFICIAL(w)` on the motoring side, per leg joint. Braking and wheels stay on the DC law.
- `a ~ U(0, a_max)`, and `a_max` starts at 0 and grows in steps of 0.1 only when the training metrics show the policy has absorbed the previous step.
- Why this shape:
  1. **The old dynamics (`a = 0`) stay in every batch**, so nothing B learned is ever trained away. No forgetting, and the policy stays valid on the DC sim.
  2. **Each step adds at most 10 % of the curve difference.** At B's working knee speed (8.5 rad/s) one step is about +3.6 Nm. At standstill the two curves differ by only 1.3 Nm (hip/thigh) and 2.6 Nm (knee), so standing, yaw and sideways barely notice.
  3. **This is Automatic Domain Randomization** (Akkaya et al., arXiv 1910.07113): a range widens only when performance at its edge passes a threshold. That is exactly a gradual, self-paced shift.
  4. **It is one change at a time.** Rewards, weights, terrain, DR, lanes and PPO settings stay run B's. The forward cap stays fixed at 5.5 during the shift (run S showed the cap and the knee interact).

### Phase 0: implement and verify (no training yet; show the user, get a go)

1. **Training actuator.** Subclass mjlab `DcMotorActuator` into `XtBlendDcMotorActuator`, with its own `Cfg`.
   - Extra per-env × joint params, following the pattern of the existing `param_names`: `xt_alpha`, plus a static per-joint gear ratio (1 hip/thigh, 2 knee) and the nominal effort (40 / 80).
   - `control_law`:
     - `torque = pd_torque(...)`; compute the DC limits exactly as `dc_motor_clip` does;
     - `xt = clip(min(38.71, 53.34 − 0.9759·m − 0.04997·m²), 0) · ratio · (force_limit / nominal)` with `m = |vel|·ratio`;
     - for `vel ≥ 0`: `hi = (1 − a)·dc_hi + a·xt`, `lo = dc_lo`;
     - for `vel < 0`: `lo = (1 − a)·dc_lo − a·xt`, `hi = dc_hi`;
     - at `vel == 0` both sides blend; then clamp.
   - Use it for hip/thigh and knee in **both** the plain and the `*_DELAYED_CFG` variants (the env uses the delayed ones). Keep the delay fields. Wheels stay `DcMotorActuator`.
   - **mjlab fuses actuators of the same type into one group whose parameter tensors are slice views.** Update `xt_alpha` in place (`tensor.copy_` / indexed assignment), never by rebinding the attribute, or the fused group keeps the old values.
2. **Sampling and curriculum.**
   - A reset event sets `xt_alpha[env_ids] = U(0, a_max)`.
   - A curriculum term owns `a_max` and stores its state on the env under an `_xt_speed...` attribute name, so the runner saves it in `xt_curriculum` and `--resume` restores it. Same mechanism as `command_levels_tracking`.
   - Log `Curriculum/xt_alpha_max` and the advance decisions.
3. **Tests (must pass before any training):**
   - `a = 0` is bit-identical to `dc_motor_clip` on random (torque, vel, force_limit) inputs;
   - `a = 1` matches `scripts/_actuator.py::ActuatorModel` with `xterra2026` on the same inputs (one shared table, so training and test models cannot drift);
   - braking and wheels unchanged; in-place update propagates to the fused tensor (check in a built env);
   - a full config diff vs `Deploy-Ride` (the pattern used for Speed5: flatten all cfg fields) shows only the actuator class / params and the new event / curriculum.
4. **Sim sanity, B 500 mean policy, 1024 envs:**
   - at `a_max = 0` the new env must reproduce the Ride env (top-band error ≈ 0.149, falls and self-collisions per robot-minute ≈ 0.07);
   - at `a_max = 1` record the same numbers. That is the size of the gap the run must close.
   - Also log the fraction of steps where `|tau|` hits the limit, per joint, at a = 0 vs 1.

### Phase 1: the shift (task e.g. `Deploy-HwShift`; warm start `submission/final_weights.pt`)

- **PPO and the rest:**
  - PPO settings are B's own: entropy 0.01, learned std; leave `XT_WARM_STD_SCALE` / `XT_ENTROPY_COEF` unset.
  - Forward cap fixed at 5.5 (ObstacleFast setting); everything else is run B's env.
- **Schedule:**
  - **Iterations 0–100 at `a_max = 0`: reference window.** Record ref = mean over 100 iterations of `fell_over`, `self_collision`, unscaled forward tracking (`_xt_trk_x_unscaled`-based, as the speed curriculum uses), `track_ang_vel_z_exp`, `track_lin_vel_y_exp`, and `band_x_rel_err`.
  - **Then levels `a_max = 0.1, 0.2, …, 1.0`.** At each level, after ≥ 150 iterations, compare the last 100 iterations against ref:
    - falls and self-collisions ≤ 1.3 × ref + 0.02;
    - each tracking term ≥ 0.95 × ref;
    - band error ≤ ref + 0.03.

    If all pass, advance 0.1. Otherwise hold. If a level is held 450 iterations, stop, report it to the user, and propose rolling back to that level's start checkpoint with 0.05 steps.
- **Expected length:** about 10 × 150–250 iterations ≈ 1,600–2,600 iterations, roughly 3–5 h at 5–7 s per iteration on an RTX A4000 (it throttles at 93 °C). Then another 300–500 iterations at `a_max = 1` to consolidate.

### Gates (every 500 iterations AND when `a_max` reaches 0.5 and 1.0)

- **Export:** `python scripts/export_deploy.py model_N.pt --out <G>/export --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5` (the clamp follows the checkpoint's cap = 5.5).
- **Evaluate under BOTH motor models** against the candidate under the SAME model (baselines in section 3 and `handover/baselines/`):
  - audit: `deploy_audit.py --policy <G>/export/final.pt` and again with `--actuator-model xterra2026`. List LOST / GAIN checks vs the candidate, as `gate_watch_s.sh` does;
  - `speed_probe.py <G>/export/final_nogov.pt --cmds 4 5 5.5 9 --payloads 0 10` (both laws): knee and thigh utilisation, top speed;
  - `terrain_headless.py --scen cruise55 stopgo steer4 --seeds 24 --seed0 200`, plain and with `XT_ACT_LAW=xterra2026`, then `gov_analysis.py` per schedule.
- **Verdict:**
  - **IMPROVED:** under the official curve it is better than the candidate on falls / speed / trips, and under the DC law it is no worse.
  - **DEGRADED:** either model clearly worse (falls, an audit check lost in yaw / sideways / push / stand, speed down).
  - **STALLED:** anything else. Then apply the user's rule.

**Phase 1 acceptance:**
- **Under the official curve:** falls ≤ the candidate's 5/72 on the same seeds; audit ≥ 276 with no lost check; flat top speed ≥ 5.33 m/s; trips per minute not up.
- **Under the DC law:** falls ≤ 3/72; audit ≥ 276 with no lost check.

### Phase 2: speed on the hardware curve (only after Phase 1 is accepted; discuss with the user first)

- Warm start Phase 1's best and add the Speed5 hysteresis cap curriculum (5.5 → 7.0, promote < 0.20 over 3 windows, demote > 0.30, floor 5.5).
- The end distribution of `a` depends on the organisers' answer:
  - **Hardware only matters:** `a ~ U(0.7, 1.0)`.
  - **Sim eval still on DC:** keep `U(0, 1)`. But then commands above ~5.5 are unreachable for low-`a` robots and pollute the band error, so the band error should be computed only from robots with `a ≥ 0.7`.
- Gates: the same as Phase 1 plus `full9`.
- Expectation (honest): with the real knee (zero torque at 12.15 rad/s vs 9.52, and 45 vs 9 Nm at B's operating point), 5.8–6.3 m/s flat is plausible. 6.5 is not guaranteed.

### Things that will bite

- **Thermal throttling:** the GPU sits at 93–94 °C and iterations go 4.8 → 7 s. Gate tests running alongside training slow it further.
- **Exit code 144 from `pkill -f <pattern>`** means the pattern matched your own shell. Kill by PID found with `ps ... | grep "[d]hav/bin/python ...pattern"`.
- **Never warm-start with `XT_WARM_STD_SCALE` / `XT_ENTROPY_COEF` set** unless deliberately reproducing run G.
- **`export_deploy.py` reads the clamp from the checkpoint's `xt_curriculum`.** Check its `forward clamp` log line at every export.
- **Terrain.py prints are noisy.** The headless driver captures stdout and verifies which model Terrain.py actually loaded; it aborts if Terrain fell back to its own default.

## 7. Where the last run stands on the old PC

Run S (`Deploy-Speed5`, unit `xterra-runs`, log `outputs/runc/train_v15.log`, run dir `logs/him_rsl_rl/mjlab/deploy/dhav1w/2026-11-27_23-13-29_deploy_speed5_v15`):
- Gate 500 was STALLED #1.
- Gate 1000 was due around 00:50 on 2026-11-28.
- It runs on the DC law, so its result says nothing about the hardware curve. The plan above starts from B 500, not from run S.
