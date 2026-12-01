# Results log

One row per run, including rejected ones. The acceptance rule is in [execution_plan.md](execution_plan.md) §3.
E-LB = leaderboard estimate (m/s, flat ground, standing start, command = `deploy.yaml` maximum). E-SW = max vx without falling in the sweep. 100m = time (s) / falls / out of bounds (of 128).

| Step | Run | Commit | Parent | Arm | Seed | Iters | E-LB | E-SW | 100m t / falls / OOB | Yaw err | σ final | Decision | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | teammate model_1798 | b206469+ | — | ref | 42 | 1798 | | | | | | reference | Baseline-E2 (stock MLP) |
| ref | teammate model_2098 | b206469+ | — | ref | 42 | 2098 | | | | | | reference | ATRos-E2 |
| R1 | r1_s1 / r1_s2 (warm start + mirror) | afa306d | model_1798 | R1 | 1, 2 | ~780 | | | | | | **cancelled** | Collapsed (s1 84% falls); mirror augmentation + asymmetric donor |
| R1b | r1b_scratch_s1 | d7d2084 | scratch | R1b | 1 | ~2110 of 4000 | | **3.21** (model_800) | | | 0.61–0.96 | **stopped** | Pure rolling, 0 falls on flat. Swinging ladder with 5 climbs and 4 collapses. Post-mortem below |

## R1b post-mortem (2026-11-06)
Sources: `hpc_results/r1b/` (full training log parsed to CSV, checkpoints 0–1800, flat speed sweeps of model_800/1200/1800).

**Speed sweep on flat ground, xTerra's CPU evaluator, 10 s per command, no falls anywhere.**

| Checkpoint | Where in the run | Highest steady vx | At 4.0 commanded | At 5.0 commanded | Gait |
|---|---|---|---|---|---|
| model_800 | top of climb 2 (cap 5.0) | **3.21** | 3.21 | 3.21 | Pure rolling: wheels at 38.3 rad/s, slip 0.09, height steady |
| model_1200 | top of climb 3 (cap 4.5) | 3.15 | 3.14 | 3.15, but progress only 1.56 (drifts off the heading) | Rolling; stands taller (0.48 m) at high commands |
| model_1800 | trough after a collapse (cap 0.5) | 2.12 | 0.37 (crouches to 0.30 m) | 0.09 (crouches to 0.25 m) | Has forgotten high speed; squats when asked to go fast |

**Training log: the five climbs**

| Climb | Iterations | Top cap | `vx_hi` median / p90 / max | Iterations with `vx_hi` > 3.08 | `air_hi` | Worst falls per log |
|---|---|---|---|---|---|---|
| 1 | 0–497 | 4.5 | 2.38 / 2.59 / 2.82 | 0 | 0.12 | 4.7 |
| 2 | 498–859 | 5.0 | 2.82 / 2.95 / 3.09 | 1 | 0.10 | 11 |
| 3 | 860–1262 | 4.5 | 2.73 / 2.93 / 3.06 | 0 | 0.12 | 30 |
| 4 | 1263–1649 | 5.5 | 2.79 / 3.11 / 3.27 | 28 | 0.15 | 54 |
| 5 | 1650–2110 | 6.0 | about 2.8 / about 3.0 / 3.03 | few | 0.15–0.17 | 59 |

**Findings**
1. **Relaxing the air penalty above 3.0–3.6 m/s made the wheels lift, but gave no leg propulsion.** `air_hi` rose from 0.10 to 0.17, while speed stayed at the rolling limit: 3.21 m/s in the evaluator, about 2.8 m/s median in training. Permission isn't a gradient.
2. **Every collapse begins *after* a demotion, at slow commands.** The cause:
   - The positive reward depends on speed: `directional_progress` gives 1.4 at high caps but 0.2 at cap 0.5.
   - The biggest penalties depend on noise, not speed: `smoothness` and `action_rate`, about −1.4 at peak noise.
   - So per-step reward turns negative at low caps (median return per 1000 steps: **−3.9 at cap ≤ 1.0**, against +8 to +11 above 2 m/s). There is no termination penalty, so falling early pays.
   - `wheel_air_dwell` was only −0.07, **not** the cause (correcting an earlier guess).
3. **The ladder lags.** The survival EMA (α 0.1) keeps demoting after the fleet has already recovered, so every collapse drops the cap from 4.5–6.0 all the way to 0.5. Each collapse then costs about 200 iterations of re-climbing, and they got worse each time (worst falls per log 4.7 → 59).
4. **Exploration noise swings with the cap.** Wheel std (× 5 rad/s per unit) goes 1.1 → 1.6, leg std 0.40 → 0.77. Both rise at high caps and fall at low ones. That's PPO's entropy bonus (0.01) at work. The logged "mean std" is dominated by the wheels.
5. **Not the cause:** physics blow-ups. Value loss stays at or below 0.49 throughout, and `bad_root_state` fires only at about 0.04, coinciding with the `vx_hi = nan` rows.
6. **Healthy:** the tracking-gated ladder works from scratch. Rolling up to about 3 m/s is learned in about 200 iterations every time, with 0 falls in the evaluator. Rolling alone clearing the 4.0 and 4.5 m/s rungs under the looser bar was predicted, and it happened.

**What the next attempt must do**
- **Remove the incentive to fall:** add a termination penalty, or clip per-step reward at ≥ 0. Run the reward-sign audit against these numbers first.
- **Stop the ladder overshooting:** a demotion floor at 3.0 m/s, and a longer demotion cooldown.
- **Limit entropy-driven noise growth,** for wheels and legs both.
- **Add an explicit propulsion incentive at high commands.** Candidates:
  - a stroke reward: hub moving backward relative to the body in stance, wheel in the air in swing;
  - a clock-free contact-pattern reward;
  - rewarding distance covered instead of exact tracking.

  One per probe run (about 500 iterations), with pass/fail criteria written down in advance.
- **Open question:** how xTerra's 5.54 m/s baseline is measured, and what gait produces it.

**Added 2026-11-07 (hypothesis, not verified):**
- E2/R1b spawned every robot at terrain row 0 (x = −228 m), facing any direction (±π), with a 50 m border. The world edge was therefore 62 m behind and 62 m to each side.
- At 4.5–5 m/s, a 14 s episode covers 63–70 m. So some of R1b's high-cap falls may have been robots driving off the world, which a blind policy can't avoid.
- That fits falls and episode-length loss rising with the cap. B0 uses a 130 m border.

## 2026-11-07: Phase 0 (scripted stride-roll) on HPC, and B1 model_500 speed check

**Phase 0** (job 581404, `scripts/stride_probe/sweep.py`, 336 settings + 6 rolling controls, at the 0.5 ms and 5 ms physics steps): **FAIL.**
- **Best no-fall stride** (worst case over the two timesteps): **3.03 m/s**, with f 3.5 Hz, A 0.7, ω 45, D 0.5, K 0.6, thigh torque at 90% of its limit. The next settings reach 3.02 / 3.02 / 2.96 / 2.96 m/s, with thigh torque 77–98%.
- **Scripted rolling control** (legs held at the stand pose): 1.75 / 2.01 / 2.27 / 2.41 / 2.67 / 2.68 m/s at ω 28 / 32 / 36 / 38 / 42 / 45. Identical at both timesteps.
- **Stride versus its own rolling control:** +0.35 m/s. Stride versus the learned roller (B1 model_500, 3.13 m/s): **−0.10 m/s**. The pass bar was 3.6 m/s.
- **Same result as the local run** at 5 ms, so it isn't a physics-step artefact.
- **The best settings sit on the grid edge** (ω at the 45 rad/s clip, f 3.5), but the thigh is already at 90–98% torque. More stroke rate or amplitude has no torque headroom.
- **Conclusion:** an open-loop trot-skate on DHAV does not beat learned rolling. Don't imitate `ref_cycle_*.npz` in G2: it would pull the policy toward a slower motion.

**B1 model_500** (job 581406, `eval_speed`, flat, forward, 10 s, 0 falls at every command):

| cmd (m/s) | 1.0 | 2.0 | 2.5 | 3.0 | 3.2 | 3.4 | 3.6 | 3.8 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vx (m/s) | 1.16 | 2.23 | 2.73 | 3.02 | 3.06 | 3.08 | 3.09 | 3.10 | 3.10 | 3.12 | 3.13 |

- **Rolling plateaus at 3.13 m/s.** That's the wheel limit (R1b model_800 reached 3.21 in xTerra's evaluator).
- **It overshoots 9–16% at 1–2.5 m/s.** Watch whether this shrinks by the end of B1.
- **Open:** the learned roller is 0.45 m/s faster than the scripted roll at the same 45 rad/s wheel command. Find out what posture or stance it uses (battery stance output or a video).

## 2026-11-07: B1 full (job 581379) stopped at iteration ~570; disturbance ramps now gated

- **The stop rule triggered.** Tilt falls went 0.71 → 1.08 → 1.71 → 2.79 at iterations 300 / 450 / 500 / 570, with episode length 929 → 720 and survival 0.78. The speed cap sat at 3.5 from iteration 300, and the reward stayed healthy (ret/1k 34–38, no warnings).
- **Cause:** the push and COM ramps ran on a fixed clock (1500 iterations). By iteration 570 they were at ~38% (push F_max ~190 N, COM ±4.4 cm), and the share of episodes ending in a fall had risen from ~16% to ~49%. The clock outran the policy.
- **Kept:** model_500 (3.13 m/s flat, 0 falls). It's a rolling submission candidate, alongside R1b model_800.
- **Fix (`b0.disturbance_gate`):** the ramps advance at most at the old rate, and only while the EMA fall share is < 0.20. They hold between 0.20 and 0.35 and back off above 0.35. It's on for B1 only (`XT_DIST_GATE=0` disables it). B1 resumes from model_500. Note that the gate restarts at f = 0 on a resume.
- **What the gate can't fix:** if the gate stalls below f ≈ 0.9, B1 can't reach the full PS disturbance (250 N, ±7 cm) at this network and reward. The battery will show that directly.

## 2026-11-07: xTerra evaluator on B1 model_500 (job 581405, `eval_hs_dhav1w.sh`, TERRAIN=1)

| Test | Result |
|---|---|
| Flat, forward | 0.5→0.58, 1.0→1.16, 1.5→1.71, 2.0→2.23, 2.5→2.73, **3.0→3.02** (the sweep stops at 3.0); reverse −2.0→−1.63. 0 falls |
| Flat, **yaw** | **±0.01 rad/s at every command from ±0.5 to ±2.0: it doesn't turn at all** |
| Flat, lateral | 0.00 at every command. DHAV's wheels can't roll sideways; only stepping could do it. Not a PS target |
| Flat, height | constant 0.46 m for commands −0.30 to +0.05 (trained only ±0.05). The pitch/roll rows of my printout showed the wrong column, so ignore them |
| Uneven, forward | 0.5→0.57, 1.0→1.10, 2.0→2.12. 0 falls |
| Stairs | can't climb (0.11 m/s at cmd 1.0); falls at cmd 1.5 and 2.0 |

- **The yaw gap is a PS failure** ("yaw at speed"). The earlier E2 policy turned weakly at speed (0.2–0.28 rad/s for commands of 0.3–0.6), so this is a long-standing weakness, and B1 is the worst case.
- **Cause:** phase1's yaw kernel std = clip(0.4|cmd|, 0.1, 0.25) pays only near-perfect turns (half a turn at cmd 1.0 earns exp(−4)). There's no gradient from "not turning" to "turning". The mirror map was checked and is correct; turn commands are sampled (±1.0, 25% redraw, 20% heading lane).
- **Fix for the B1 relaunch:** std = clip(|cmd|, 0.1, 0.5), i.e. a relative error, so half a turn pays exp(−1) at any command. Zero-yaw commands keep the tight 0.1. One reward change, plus the disturbance gate.
- **Overshoot at 1–2.5 m/s (+0.16–0.23 m/s):** probably `directional_progress`, which pays displacement up to 6.5 m/s whatever the command. Not changed in this run (one reward change at a time).

**Phase 0 follow-up (video check, 2026-11-07):**
- **The rear knees nearly touch the floor in the best stride.** The rear knee joints (calf-link origins) drop to 1.8 cm above the floor, against 5.6 cm in the plain stand pose. The rear calf collision geoms touch the ground for about 0.1% of the time.
- **Cause:** the 0.7 rad thigh sweep plus about 19° RMS body pitch, on rear legs whose knees already sit low by design.
- **The sweep never checked for this.** Its pass rule checked self-collision only, not leg-ground contact.
- **The verdict doesn't change.** It's FAIL either way, and excluding knee scrapes could only lower the best speed.
- **G2 already penalises this:** it has `leg_ground` (the Walk-These-Ways thigh/calf collision term).
- Videos are in `phase0_videos/`.
- **New hard rule (user, 2026-11-07): only the wheels may touch the floor, over the whole run.**
  - `sweep.py` now disqualifies any non-wheel ground contact, and `eval_battery.py` reports it as a `ground` column.
  - The scripted 2 s roll-up itself broke the rule: the rear calves touched at t = 1.7–2.3 s while accelerating, with the legs held still. 3 s and 4 s roll-ups still touched; 6 s doesn't, so the sweep now uses a 6 s roll-up over 16 s rollouts.
  - Local check at 0.5 ms: the old best (A 0.7, K 0.6) still scrapes during the stride; A 0.5, K 0.3 is clean at 2.99 m/s; rolling is clean at 2.68 m/s.
  - Re-run on HPC → `analysis/stride_probe_wheels_only/`.

## 2026-11-07: PS battery, B1 model_500 vs R1b model_800 (dt 0.5 ms, VMAX 3.2; old battery code, no ground-contact column)

| Test | B1 model_500 | R1b model_800 |
|---|---|---|
| Flat sweep at cmd 3.2 | 3.06 m/s | **3.20 m/s** |
| 100 m dash | **t100 33.7 s, v_mean 2.97, drift 21.6 m** | never reached 100 m forward in 40 s (drift 77 m): FAIL |
| Payload, 8 COM corners × 2 speeds | **16/16 clean**, 2.96–3.07 m/s | self-collision at 2 corners (cmd 3.0), 2.51–3.16 m/s |
| Push 250 N, standing, unloaded | fell, both directions | fell, both directions |
| Push 250 N, moving / 10 kg | self-contact once (3.2, −250 N) | self-contact twice (2.0 unloaded, 2.0 at 10 kg) |
| Friction 0.3 / 0.6 / 1.0 | 3.06 / 3.06 / 3.06 | 3.11 / 3.19 / 3.19 |
| Uneven 1.5 / rough_fast 3.0 | ok / 3.02 | ok / 3.18 |
| Stairs | fell (not a PS target) | fell |
| Yaw at 3.2, cmd ±0.5 | **0.05 rad/s (doesn't turn)** | 0.23 rad/s (half) |
| Stance error | 0.30 | 0.21 |
| Gates | **36/40** | 32/40 |

- **B1 model_500 is the better backup.** It completes the dash, holds every payload corner, and has fewer self-contacts.
- **R1b is 0.14 m/s faster and turns at half the commanded rate**, but it can't hold a straight line and collides with itself under payload.
- **Both fall to a 250 N push while standing unloaded.** b1_gate trains toward 300 N.
- Both still need a re-run with the wheels-only ground check.
- **Wheels-only re-run (job stride_w, 336 settings + 6 controls × 2 dt, 6 s roll-up): FAIL, best valid 2.95 m/s.** Setting: f 3.0, A 0.5, ω 45, D 0.5, K 0.3, thigh torque 75%.
  - The next settings reach 2.90 / 2.89 / 2.86 / 2.84 m/s.
  - Rolling controls are unchanged (2.68 at ω 45) and all are clean.
  - The best setting has 0 non-wheel contacts at both dts (checked again locally) and about 18–19° RMS pitch.
  - Videos are in `phase0_videos/wheels_only/`.
  - Gain over its own rolling control: +0.27 m/s. Against learned rolling (3.13): −0.18.
- **Video run verified directly:** 0 non-wheel contacts at both dts. The closest pass is the RR calf at **0.6 cm** (0.5 ms) and **0.3 cm** (5 ms) above the floor, at t ≈ 7.1 s, where the stride fades in. It's legal, but by millimetres.
- **The PDF's own 144-setting grid alone:** 85/144 settings touch the floor with a leg, 59 are valid, and the best valid is 2.64 m/s (f 2.5, A 0.5, ω 36, D 0.5, K 0.4). The extended grid adds ω up to 45, which gives 2.95.
- **Why it fails** (the PDF requires this before reassessing), from the best setting's measured cycle (`ref_cycle_dt0.0005.npz`):
  1. **The legs can't follow the command.** The thigh reaches only 0.52 (front) / 0.67 (rear) rad of the commanded 1.0 rad sweep, with peak thigh speed 6–7.5 rad/s. The DC-motor curve leaves ~25 N·m at those speeds, and kp 40 needs a large error to produce it. So the sweep, and with it v_sweep, is roughly halved.
  2. **The contact pattern isn't a trot.** The front wheels are on the ground for 34% of the cycle and the rear for 56% (commanded 50/50). The calf moves 0.4–0.5 rad under load (commanded lift 0.3), and the body pitches 18–19° RMS.
  3. **Rear-knee clearance:** bigger sweeps (A ≥ 0.7) scrape the rear calves (471/672 runs disqualified overall).
- **The PDF's rule for this case** ("Phase 0 fails outright (< 3.44 m/s)"): stop stride-roll; keep the rolling submission; re-examine the failure before trying a bound.

## 2026-11-07: wheels-only rule enforced in training; G2 started alongside B1
- **New `leg_ground` termination (B1 and G2):** any hip/thigh/calf touching the terrain ends the episode (sensor `leg_ground_touch`, hip included).
- **G2 now ramps push and COM through the fall gate from B1's start values** (it was full force from iteration 0), because the donor (model_500) fell to a standing 250 N push.
- **Measured with frozen legs** (test_b0, B1 env, PS payload/COM randomisation): ramping the wheels to 20 rad/s over 1 s gives 85 leg-ground endings in 64 robots, and 1 robot touches even at zero action. Hard acceleration pitches the trunk back onto the rear calves.
- **Trained R1b model_800, no payload:** 0 non-wheel contacts on standing starts at cmd 1.0 / 2.0 / 3.2 and standing still. Learned policies can avoid it, but nothing taught them to under payload, so B1 restarts with the termination.
- **Self-test:** the wheel-sign check now ramps and judges each robot's best speed before any reset. ALL PASSED locally.

## 2026-11-07: b1_gate2 (job 581428) at iteration 1490; the gate was reading the wrong falls
- **Healthy:** cap 3.5, flat at-cap survival 0.91–0.93, ret/1k 50–55 (up from 34–38), turning reward 0.33–0.36, no warnings.
- **Broken:** `fall_share` was ~0.70 with `dist_f` = 0 and push 120 N from about iteration 700 on, so the run trained without the PS push or COM band.
- **Cause:** 70% of ALL episodes end in a tilt, but flat at-cap robots survive 92%. The falls are on rough/obstacle rows, where the terrain curriculum keeps promoting robots until they fail. This probably also drove the original B1 decline that I blamed on the push ramp.
- **Fix:**
  - The gate counts flat-column falls only (`fall_share`); all-terrain falls are logged as `fall_share_all`.
  - One call advances at most 10 steps, so a `--resume` jump can't move f.
  - `XT_RAMP_ITERS` sets the fastest ramp (default 1500).
- **Plan:** resume from b1_gate2's latest checkpoint with `XT_RAMP_ITERS=1000`. This run also includes the leg_ground termination.
- **b1_gate4 (job 581450, resume from b1_gate2 model_1500, commit 73e88fe):** in the first 70 iterations, endings per log were `leg_ground` 3.8, `tilt` 2.4–2.8, `time_out` 1.8–2.0. Flat fall share 0.61, so the push is held at 120 N.
  - **The trained B1 policy touches the ground with its legs often under training conditions** (payload, COM, rough ground). The no-payload R1b check had shown 0.
  - **Watch:** `leg_ground` should fall over about 100–300 iterations, and then `dist_f` should climb.
  - The analyser now counts `leg_ground` in `ends` and has a `knee` column.
- **Knee-rule diagnosis and decision (2026-11-07):**
  - xTerra's evaluator with model_1500/1600: 0 non-wheel contacts in normal driving (all speeds, lateral, yaw, 0/10/12.7 kg, COM ±7.5 cm, pose commands, 120 N standing push). Contacts only while falling.
  - Training-condition reproduction (48 robots, 250 steps): 5 leg_ground events, all with standing commands. A standing-only run (48 robots, 300 steps): 0. No contact margins in the model.
  - Cause not found.
  - b1_gate4: the termination ran at a flat ~3.8 per log line for 1000 iterations and froze the gate at 120 N.
  - **Decision (user):** the termination is off by default (`XT_LEG_GROUND_TERM`); the rule is checked in evaluation only.

## 2026-11-07: b1_gate4 model_2700, full evaluation (best candidate so far)
| Test | model_2700 | B1 model_500 | R1b model_800 |
|---|---|---|---|
| Top sustained speed (flat) | **3.25 m/s** (reached from cmd 2.5 up, 0 falls up to cmd 5) | 3.06–3.13 | 3.20 |
| 100 m dash (cmd 3.2) | **31.3 s, v_mean 3.20, drift 7.3 m** | 33.7 s, drift 21.6 m | never reached 100 m (drift 77 m) |
| Payload 10 kg, 8 COM corners × 2 speeds | **16/16 clean**, 3.13–3.22 m/s | 16/16 | 2 self-collisions |
| Yaw at 3.2 m/s, cmd ±0.5 | **0.43 / −0.34 rad/s** | 0.05 | 0.23 |
| Yaw at standstill (xTerra eval) | **≈ 0 (doesn't turn in place)** | ≈ 0 | — |
| 250 N push, 10 kg (any speed) | 6/6 clean | 6/6 | 1 self |
| 250 N push, unloaded, standing | **fell, both directions** | fell | fell |
| 250 N push, unloaded, moving | no fall, but self-contact at +250 N (cmd 2.0 and 3.2) | 1 self | 1 self |
| Friction 0.3 / 0.6 / 1.0 | 3.27 / 3.25 / 3.24 | 3.06 | 3.11–3.19 |
| Uneven 1.5 / rough_fast 3.0 | ok / 3.25 | ok | ok |
| Tracking at mid speed | **overshoot: 2.0 → 2.40, 2.5 → 3.25** | 2.0 → 2.23 | 2.0 → 2.33 |
| Stance joint error | 0.41 | 0.30 | 0.21 |
| Non-wheel ground contact | only while falling (standing push, stairs) | — | — |
| Battery gates (dt 0.5 ms) | 35/40 | 36/40 | 32/40 |

- **Verdict:** the best submission candidate so far, on speed, the dash, payload and yaw at speed.
- **Open:** unloaded 250 N push (standing falls; self-contact while moving), yaw in place, mid-speed overshoot (probably `directional_progress` pays speed up to 6.5 m/s whatever the command), stance error.
- **Fix for the mid-speed overshoot (going into b1_gate5):** `directional_progress` (weight 1.0) paid progress up to 6.5 m/s whatever the command. At cmd 2.5, running at 3.25 earned +0.75 progress against about −0.8 of tracking (the kernel std is 40% of the command), so flat out was roughly break-even and the policy drifted there. Now it's capped at |cmd_xy| + 0.1 (`b0.progress_capped_at_command`, `XT_PROGRESS_CAP=0` to undo). Commands above the ceiling still pay up to top speed. Unit and sim tests pass.
- **Turning in place:** `no_command_motion` is not the cause (its gate includes |wz|). Still to diagnose.

## 2026-11-07: b1_gate5 robustness set (all six added, tested locally)
- **Training additions:**
  - friction 0.2–1.2 (marble);
  - a standing-start dash lane (10%: command jumps to the cap at episode start, held; `XT_DASH_FRAC`);
  - motor strength: effort limits × U(0.85, 1.0) per episode;
  - swaying payload: a horizontal force m_p·0.03·(2πf)²·sin(2πft), with m_p U(0, 5) kg and f U(0.5, 2) Hz (≤ 24 N), ramped 0.3 → 1 by the fall gate, inside `push_impulse`;
  - wheel delay 0–2 physics steps (training-only actuator copy; robot limits untouched).
  - Plus, from earlier tonight: progress capped at the command, and leg-ground checked in evaluation only.
- **New battery gates:** `track` (|vx − cmd| ≤ max(0.15, 5%) below 0.95 × top speed), μ 0.2, `sway` (5 kg + 24 N at 2 Hz, at 0 and vmax), `weak` (torque × 0.85: vmax run, and a 250 N push at 2 m/s), and `stance` drift (≤ 0.25 m, ≤ 0.2 rad over 10 s).
- **model_2700, quick battery at 5 ms:**
  - pass: μ 0.2 at 3.26 m/s, sway, weak-motor top speed 3.16, stance drift 5 mm;
  - fail: track at cmd 3.0 (3.25), unloaded 250 N push at 3.2 (self-contact), weak + push at 2.0 (self-contact).
- **Known gaps not addressed:** yaw in place; 10 cm stairs/steps (the doubt session's 30 s test includes "obstacle clearance (e.g., 10 cm obstacles)"); lateral motion.

## 2026-11-07: b1_gate5 final (model_4498), full evaluation (battery at 0.5 / 5 / 10 ms, xTerra eval, speed sweep)
- **Better than model_2700:**
  - 250 N push **standing, unloaded, now survives** (both directions, all dts); 10 kg pushes all clean; the 2 m/s unloaded push is clean;
  - marble μ 0.2: 3.12–3.14 m/s; sway, weak motors (incl. push) pass;
  - standing joint error 0.087 (was 0.41);
  - tracking 2.0 → 2.15 (was 2.40), 2.5 → 2.76 (was 3.25), reverse −2 → −1.98;
  - payload 16/16; non-wheel ground contact only on stairs.
- **Worse:**
  - top speed **3.11** (was 3.24);
  - **dash fails: 64–67 m lateral drift**, never reaches 100 m;
  - unloaded push at 3.3 m/s gives self-contact (no fall).
- **Unchanged:** yaw at 3.3 is 0.32–0.43 for ±0.5; yaw in place ≈ 0; lateral 0; height command ignored (0.45 m).
- **Gates:** 48–49/54 per dt (fails: track at 2.5, dash, push at 3.3, stairs).
- **Speed loss diagnosis (laptop, flat, 5 ms):** same wheel speed (38.2 rad/s) and torque, but slip 0.10 → 0.18 and base 3–4 cm taller from model_4000 → 4498.
- **Dash diagnosis:** a steady left yaw bias at 3.3 m/s straight: model_2700 +0.006 rad/s (3 m drift in 30 s); gate5 model_3500 +0.075 (66 m), model_4000 +0.048 (56 m), model_4498 +0.037 (38 m). It appeared early in gate5. Likely cause: per-wheel random motor strength and wheel delay make left and right unequal in training; with identical wheels in eval, the learned compensation becomes a turn.
- **b1_gate6 changes** (env vars, defaults unchanged): `XT_MIRROR_COEF=1.0` (Mittal: symmetry fixes turning imbalance), `XT_TRACK_K=0.25` (top-speed and mid-speed tracking ~4× stricter), `XT_ROLL_SLIP=1.0` (rolling slip penalty 5×); plus `XT_DIST_F0=0.65`.

## 2026-11-08 00:xx: b1_gate6 scan (laptop, flat, 5 ms; dash 30 s at cmd 3.3; standing ±250 N push, unloaded)
- model_2700 (b1_gate4): **3.24 m/s**, yaw +0.006, drift 3.3 m; **falls** to the standing push in both directions.
- b1_gate6 4100–5400: 2.93–3.09 m/s, drift 5–63 m; survives the standing push (a few self-contacts at 4100/4200/4700/5100).
- **b1_gate6 5499:** 3.07 m/s, yaw +0.005, drift 6.5 m, push clean.
- **The speed dropped immediately** (4100 = 3.05, starting from gate5 4000 = 3.23), so one of gate6's switches (`XT_TRACK_K` 0.25, `XT_ROLL_SLIP` 1.0, `XT_MIRROR_COEF` 1.0) costs speed. Prime suspect: the 5× rolling-slip penalty (the least-slip strategy is less wheel torque).
- **Decision (user):** submit the max-speed checkpoint (model_2700) unless gate6 is at par. It isn't. Risk noted: model_2700 falls to an unloaded standing 250 N push.
