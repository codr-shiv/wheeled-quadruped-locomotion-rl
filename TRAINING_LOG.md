# Doomsday training log

The record of the from-scratch run on branch `doomsday`: what was launched, what was checked, and every change made while it trains. The design is `CURRICULUM_PLAN.md` (CP v2.6) and `REWARD_REFERENCE.md` (RR v2.4); how the code is organised is `IMPLEMENTATION_GUIDE.md`.

**Rules for changes during the run** (user, 2026-11-27):
- Small changes only, one at a time, each with a reason and the evidence that triggered it.
- Every change is logged here before the resume that carries it, with what to watch afterwards.
- If a change makes training worse (falls, top-band error, MuJoCo top speed or stage regression held over two checks), revert it and log the revert.
- Training always continues with `scripts/train_doomsday.sh`, which resumes the newest checkpoint with the full curriculum state; never a warm start.

---

## 1. Build and verification (2026-11-27)

### 1.1 What was built
The v2 code from `cg_implementation` was ported as the base and rebuilt to the design in six work packages: environment, commands and export, rewards, model and PPO, curriculum with resume and the launcher, and the MuJoCo checks. Decisions D1-D19 (IMPLEMENTATION_GUIDE 0.4) are all implemented with their decided defaults.

### 1.2 Tests
- Unit and integration tests: **194 passed** (env incl. GPU tests on 16 robots, commands, export round trip, rewards incl. cheat policies, gates, numba vs torch, model, symmetry, PPO, curriculum logic, resume) **+ 46 passed** (MuJoCo checks), 0 failed.
- Launcher smoke run (64 robots, 6 iterations): trained and saved; relaunching **resumed from `model_5.pt`** with the optimizer, learning rate, terrain rows and CG band restored, and continued to iteration 11.
- Export: `final.pt` from the smoke checkpoint passes `export_final.py --check` (TorchScript, input 3000 → 16, two back-to-back full-stick episodes and a fresh load identical).
- MuJoCo goal suite on that checkpoint ran end to end (38 rollouts), wrote `_goal/latest.json`, the per-run ceiling and the best-speed folder. The ceiling is ignored in S1, as CP 4.3 says.
- Throughput at 4,096 robots: **11.3-11.8 s per iteration** (collection 4.9 s, learning 6.8 s), GPU memory peak **15.7 GB of 16.4 GB**. About 47 h for 15,000 iterations.

### 1.3 PS requirements against the build
| Requirement | Where it is met |
| --- | --- |
| 16-d action, 60-d frame × 50 history, term-major oldest first | env_cfg actions and actor group; deploy-contract assertion at startup; `export_final.py --check` |
| Blind actor | actor sees only the noisy 60-d frames; terrain, true velocity, CG, friction only in the critic and predictor labels |
| Max forward speed | speed terms past the measured rolling limit; forward cap grows to the MuJoCo ceiling, then frozen (CP 4, 10) |
| Payload ≥ 10 kg, COM ±7 cm xy, +14 cm z | payload child body 0-12 kg, COM up to ±10 cm xy and +18 cm at rho = 1 |
| 250 N, 0.1 s push | force pushes 50-300 N by rho, 0.08-0.12 s, 60 % on legs and wheels |
| Unknown friction | per-wheel friction 0.25-1.25 changing mid-episode, low tail 0.2, high-grip tail to 1.6 from S5a, slippery lane in S5c |
| ~10 cm obstacles, uneven terrain | kerbs 7→13 cm, blocks, step-downs, fast-obstacle runs (about 10 cm at the row cap), rough, slopes; obstacle speed cap |
| No falls (70° hardware trip) | training terminates at 52°; fall −250; stop lane; tip margins; MuJoCo fall checks in every scenario |
| No self-collision | collision physics as the evaluator's MJCF (conaffinity 1), self-contact terminates; 4 cm barrier (2 cm thigh-trunk) |
| Start from standing; radio driver | every episode from rest; dash and full-stick lanes; deploy wrapper (3 m/s² shaper, clamps) inside `final.pt`, trained in the loop |
| Yaw control at speed | speed-turn lane, yaw gate on speed rewards, friction-aware turn limit, turning feedforward head |
| Low cost of transport | `cost_of_transport` on summed joint power, rolling preferred below the rolling limit |
| Sim to real | sensor noise in raw units, gyro and encoder bias, command jitter, actuator delay, rolling resistance, xTerra's measured leg motor curve |
| Straight line over 100 m | heading hold with corrective yaw target, heading error in the wheel slots, drift battery check |

### 1.4 Calibration (`calibration/rolling.json`)
- Rolling limit with legs locked under the evaluator's physics: **3.152 m/s at 0 kg, 3.082 at 10 kg; `v_roll` = 3.082**.
- Drag coefficient **c = 0.213** matches the evaluator's locked-leg top speed within 0.022 m/s at both payloads.
- **Decision (lead, 2026-11-27):** one c cannot match top speed and coast-down together (coast-down alone fits c = 0.112; at c = 0.213 the coast-down RMSE is 0.30-0.35 m/s). c is set by **sustained top speed**, because the rolling limit, S2's target, S3's floor and the leg gates all depend on it; coast-down only shapes braking from speed, which the 3 m/s² stop profile already governs. `within_tolerance` is therefore False in the file, by design. Watch: if MuJoCo stops (goal watcher) overshoot or undershoot training stops, revisit.
- Kerb A/B at about 1.9 m/s into a 10 cm kerb with legs locked: the evaluator physics climbs and flips; training physics stalls. Reported, not tuned on (CP 6.4).

---

## 2. Launch

- **2026-11-27 ~06:15 IST**, from scratch, commit `bc628b8` + launcher tweak below, on the workstation (A4000-class 16 GB).
- Command: `TB=1 scripts/train_doomsday.sh` → `logs/doomsday/doomsday/` (4,096 robots, cuda:0, target 20,000 iterations; S5c ends the run earlier). Goal watcher on the CPU (12 workers) every 200 iterations; TensorBoard on :6006.
- Restart any time with the same command: it resumes the newest checkpoint with the full curriculum state.
- Launcher tweak before launch: the goal watcher gets `--best-root <repo>/best_models` so the best models live outside `logs/` (CP 12.2); `best_models/` is git-ignored.

**Check schedule.** Every ~2 hours: falls, stage and dials, top-band error, per-lane speeds, action noise per group, predictor gates, reward budget, flight/diagonal share, goal-watch results. A change is made only when a problem holds across two checks.

---

## 3. Checks and changes during training

Newest first. Each entry: iteration, what was seen (numbers), what was changed (file, old → new), why, what to watch, and the result at the next checks.

### Check, iteration 1,695 (2026-11-27)
- Alive, 12.8 s/it, stage S1. Falls 0.7-1 %; forward top-band error at the 1.0 m/s cap 0.08-0.11 m/s; predictor blended in (1.0); MuJoCo slow-ramp top speed 3.24 m/s (0 kg) at 1,600, ceiling 3.54.
- **Problem: rho stuck at 0.000 for 116 decisions**, so S1 cannot exit (needs rho 0.5). Cause: every decision fails the CP 6.3 healthy test on standing drift **0.66 m/s** (limit 0.15) and slow-band error **0.40 m/s** (limit 0.25); standing pose error 0.375 rad.
- **Confirmed in MuJoCo** (model_1600 exported with the wrapper): command 0 → 0.52 m/s forward; 0.3 → 0.67; 0.5 → 0.77; 1.0 → 1.13. A forward creep of about 0.5 m/s at low commands. Real behaviour, not a statistic bug.
- No change made yet: needs a diagnosis of why standing still is not paid more than creeping (low_speed_linear and track_lin_vel_x both favour standing on paper). The user is moving the run to another PC; flagged before relaunch.

### Change 1, at iteration 1,700 (2026-11-27): standing gate decided by the command
- **Evidence:** standing drift 0.66 m/s and slow-band error 0.40 m/s on every decision, rho 0.000 for 116 decisions; MuJoCo at command 0 drives 0.52 m/s forward.
- **Cause:** `gates.py` standing = [cmd < 0.1] & [|v| < 0.2]; `stance_hold` (about −16/s with the pose 0.375 rad off) applied only while standing, so creeping above 0.2 m/s escaped it for a loss of ~6/s tracking pay.
- **Change:** `mdp/gates.py` standing = [cmd < 0.1] & not inside the stop profile & not turning (was: & [|v_xy| < 0.2]); `reward_weights.py` `still_speed` removed; RR 3.2 updated (v2.5 note). Test `test_creeping_at_zero_command` fails on the old gate, passes on the new. Commit `5c11bd0`.
- **Resumed** from `model_1700.pt` with the full curriculum state.
- **Watch:** standing drift → ≤ 0.15 m/s, slow-band error → ≤ 0.25, rho starts rising, S1 exits; falls and forward top-band error must not get worse.


### Check, iteration 1,837 (2026-11-27): change 1 confirmed
- Standing drift fell 0.80 → 0.47 → 0.25 → 0.19 → **0.095 m/s** (limit 0.15) over ~120 iterations after the resume; slow-band error 0.52 → **0.18 m/s** (limit 0.25). Falls 0.2-0.3 %, forward top-band error 0.07 m/s, unchanged or better.
- **rho promoted for the first time: 0.000 → 0.025 at iteration 1,837** (healthy streak 2). S1 can now progress.
- MuJoCo at 1,800: top 3.18 m/s (0 kg), 3.14 (10 kg); falls 0; self-contact none; first checkpoint in `best_strict` and `best_no_kerbs`.
- **Tooling fix (no training change):** the TensorBoard on :6006 was a leftover from the smoke test (scratchpad folder), so the real run's TensorBoard never started; and the goal-check charts in `scripts/tb_layout.py` still used v2 tag names (all "Matches (0)"). Sections 1-2 now use the `Goal/<key>` names `goal_watch.py` writes; TensorBoard restarted on `logs/doomsday`; the launcher now picks the next free port and says so instead of failing silently.

### Check, iteration 1,961 (2026-11-27): no change
- Alive, 12.7 s/it, S1. rho rising: 0.025 (1,837) → 0.050 → **0.075 (1,954)**, at the interlock's pace (2 healthy decisions + 3-decision pause per step). Standing drift 0.056 m/s, slow-band error 0.20 m/s, falls 0.3-0.4 %, forward top-band error 0.07-0.08 m/s. Action noise: legs 0.46, wheels 0.94 (cap 1.0).
- MuJoCo (1,800): top 3.18 / 3.14 m/s (0 / 10 kg), falls 0, no self-contact.
- Expected next: S1 reaches its 2,000-iteration limit with rho ≈ 0.1 < 0.5, so the run moves on to S2 and logs a flag (CP 10, by design); rho keeps rising in S2 (limit 0.8), and the robust-first lock holds c_x ≤ 2.0 until rho 0.5 or 60 decisions.
- Watch: wheel noise near its 1.0 cap; the S1 → S2 transition (falls, c_x first promotions).

### Check, iteration 2,516 (2026-11-27) and change 2: yaw tracking pays from standstill
- **Status:** alive, 12.9 s/it, S2: c_x 1.6 (top-band error 0.23-0.25, just above the 0.21 promote bar), rho 0.150, row cap 3. Falls up to 6.5 % (from 0.3 %). Wheel action noise at its 1.0 cap; the noise watch is blocking promotions. MuJoCo at 2,400: top 3.18 / 3.16 m/s, but the 2 m/s kerb failed and one self-contact.
- **Problem held across two checks (2,200 and 2,516): the robot does not turn or step sideways.** Large-turn error 1.01 and small-turn 0.96 of the command; sideways error 0.226 on a 0.228 target; MuJoCo spot-turn and sideways ratios 0.00. S2 cannot exit (large turns within 70 % needed).
- **Diagnosis:** the turning feedforward (CmdFFHead) is intact (gain −4.2/+4.2, started at 4.5), but the rest of the actor cancels it: on a standing observation a 0.5 rad/s command moves right-minus-left wheel action by −0.05 instead of +4.5. Cause: both yaw terms pay **0 to a robot that isn't turning** — `track_ang_vel_z_lin`'s width max(0.3, 0.6|ω_c|) is smaller than |ω_c| (clamps to 0 at ω = 0), and `track_ang_vel_z` is a narrow bell (0.002 at ω = 0). No gradient toward turning until the robot already turns at ~40 % of the command; skid turns cost energy and posture, so cancelling the feedforward was optimal (v1's failure).
- **Change:** `mdp/rewards.py` `track_wz_lin_value`: f = clamp(1 − e/max(0.3, 0.6|ω_t|)) → **0.75 × that + 0.25 × clamp(1 − e/max(0.3, 1.5|ω_t|))** (the D17 pattern). At ω = 0 it now pays 0.08 and rises monotonically to 1 at the command; unchanged near the target. RR 2.4 v2.6 note; test `test_yaw_lin_has_slope_from_standstill`; hand calculation updated; 48 reward tests pass incl. cheats.
- **Not changed (one at a time):** sideways tracking has the same flaw (`track_lin_vel_y` bell width 0.08 m/s → 0.002 at standstill); next candidate if sideways stays flat after turning recovers.
- **Watch:** `xt_mon/turn/large_rel` and `small_rel` falling below 1.0, MuJoCo spot-turn ratio rising; falls and forward error must not get worse. Revert if turning hasn't moved in ~500 iterations or falls rise.
