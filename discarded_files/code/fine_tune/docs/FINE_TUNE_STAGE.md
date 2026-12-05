# Fine-tune stage S4F: reward-group search on the current curriculum (2026-12-01)

**User decisions (2026-12-01 ~14:20):**
- **D1:** start from S4V's winner.
- **D2:** priority slope → falls → speed → turning → CoT.
- **D3:** turning group G5 at ×1.5.
- **D4:** ×2 / ×0.5.
- **D5:** 500 iterations.
- **D6:** apply when S4V's winner is chosen.
- **D7:** no commit, no push.

**Hardware:** single GPU, so one training at a time.

This ports the old `fine_tuning` branch's reward-group idea onto the current `scratch_run` curriculum
(S0–S4 → S4S → S4T → S4V). It keeps the **mechanism** and discards everything that broke our rules
(`FINE_TUNING_COMPAT.md`).

Two things remain the user's decision:
- **when to run it** (after S4V is frozen);
- **std convergence (< 0.3)**, which must stay the LAST training step, after S4F.

## 1. Rules it follows (binding, same as every pipeline stage)
- **Motor law:** official XTerra leg curve with flipped braking (`xterra2026`) in training and every evaluation;
  wheels on the DC law. No DC-law gates and no `xterra2026_dcbrake` gates.
- **No governor.** Exports use `run_pipeline.export_flags`: the zero-command wheel lock (`export.wheel_lock`) is the
  only output change.
- **Task and start point:**
  - the task is `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4F`, which is S4V's environment, so the tilted-gravity slopes and
    `stand_hold` stay on;
  - warm start from S4V's selected checkpoint, with curriculum and terrain carry;
  - KL anchor β 0.1 to that checkpoint.
- **Reward scales come from `configs/pipeline.yaml` `fine_tune.scales` only.**
  - They are applied at the **end** of `e2e_env_cfg()`, so the CG-guard weights the builder sets are scaled too.
  - `XT_REWARD_SCALES` is scrubbed from the pipeline environment.
- **Vendored evaluator** `third_party/xterra_ultimate_test/` and `train/eval/`. ≤ 2 GPU trainings, ≤ ~10 CPU sim
  workers; audits run one at a time (scene-file race).
- **Reproducible:**
  - screens are offline `branch_ft_*` runs with per-run config copies (`launch_screen.py`);
  - the winner's scales are written into the config as a `[decision]` line;
  - the **pipeline** then trains S4F itself (`hold` removed);
  - no screen checkpoint is ever shipped.

## 2. Groups (`fine_tune.groups`; every reward term in exactly one group, checked when the env is built)
| group | terms | meaning |
|---|---|---|
| G1 | lin_vel_z_l2, ang_vel_xy_l2, flat_orientation_l2, upward, nose_down_rate, ride_attitude_rate, cg_circle, cg_rate | body stability |
| G2 | joint_pos_penalty, joint_deviation_hip, joint_mirror, stand_still, stand_hold | posture / standing |
| G3 | feet_air_time_step, feet_air_time_variance, diagonal_pair_gait, stroke_headroom, stumble_reflex, (thigh_drive) | gait / obstacles |
| G4 | joint_torques_l2, joint_acc_l2, joint_acc_wheel_l2, joint_power, action_rate_l2, smoothness_legs, contact_forces | effort / smoothness |
| G5 | track_ang_vel_z_exp | turning (user D3: screened at ×1.5 only) |
| anchor | track_lin_vel_x_exp, track_lin_vel_x_progress, track_lin_vel_y_exp, track_lin_vel_x_wide | tracking: never scaled |
| fixed | base_height, cg_outside, joint_pos_limits, soft_torque_limit, undesired_contacts, self_clearance, fall_penalty | constraints: never scaled |

These are new compared with the old kit:
- `stand_hold` goes in G2. It is the zero-command rule from S4T.
- `track_lin_vel_x_wide` is in anchor. It is a tracking kernel.
- `fall_penalty` is in fixed.
- `thigh_drive` is in G3 when it is present.

## 3. Pipeline wiring
- **Stage entry:**
  `{name: S4F, warm: S4V, anchor: true, cap_from: speed.cap, iterations: 1001, min: 500, exit: gates_flat_2,
  accept_vs: S4V, hold: true}`.
- **Gates:** the S4F gates match S4V's:
  - `gates.slope_stages`: the slope battery at 15/20/25°;
  - `gates.gate_last`: the last checkpoint is gated too;
  - `gates.speed_cmds`: the speed probe at 5.0–6.5.
- **Acceptance** (`run_pipeline.ft_accepts`, thresholds in `fine_tune.accept`): a fine-tune may not give anything
  back. Compared with S4V's winner:
  - falls on 96 seeds are not significantly worse (Wilson);
  - slope falls ≤ ref + 2;
  - same-side wheel contacts are not worse beyond Poisson noise;
  - flat top speed at 0 kg ≥ ref − 0.1;
  - audit passes ≥ ref − 3, with no audit self-contact or fall.

## 4. Screen (round 1)
```bash
train/branches/ft/run_ft_screen.sh train/branches/ft/round1.txt     # needs S4V frozen; single GPU, ~3.5 h for 10 candidates
```
- **Candidates** (`round1.txt`):
  - CTRL and CTRL2 (seed 43) estimate the noise;
  - then one group at a time ×2 / ×0.5;
  - G5 ×1.5 (turning);
  - G4 ×2 is skipped, because harder effort penalties hurt before.
- **Per candidate:** 500 iterations (`model_500`), one training at a time. `ww_probe` (GPU) runs alone right after.
  Then the evaluation, run one at a time while the next candidate trains:
  - `eval_screen.sh` at cap 6.5: slopes 15–25°, audit, broad 72, speed probe 5.0–6.5;
  - the turning / slope-hold battery (`deploy_audit --slope-yaw`).
- **Reference:** S4V's winner, evaluated once as `ft_REF`.

## 5. Scoring and decision
```bash
$PY train/branches/ft/ft_score.py          # -> logs/branches/screens/ft_round1.md / .json
```
- **Vetoes vs REF** (the ones `ft_accepts` applies, where a screen has the data):
  - audit self-contact or fall;
  - lost critical audit checks;
  - audit passes < REF − 3;
  - slope falls > REF + 2, or any new slope self-contact;
  - wheel contacts beyond Poisson noise;
  - top speed at 0 kg < REF − 0.1.
- **Also vetoed:** falls in the turning / hold battery.
- **Scores, in the user's priority (D2):**
  - slope: the worst zero-command hold on 15–25°;
  - falls: /72;
  - speed: top speed at 0 and 10 kg, cruise;
  - turning: 3 m/s turn ratio on slopes and on flat;
  - CoT: joint power per speed relative to REF;
  - then wheel contacts.
- **Ranking:** winners are ranked by the first priority group that differs by more than 2 × noise.
- **Noise:** max(|CTRL − CTRL2|, floor).
- **WIN:** no veto, at least 2 scores better than CTRL by more than 2 × noise, and none worse.
- **Before writing scales into the config:** take the winners to 288 runs (seeds 200–295) and judge them with Wilson
  intervals against REF. A combination of two winning groups may be screened once (round 2).
- **If nothing wins:** S4F is skipped and S4V stays the result.

## 6. Order
S4V → **S4F** (this) → std convergence (< 0.3, entropy 0, LAST) → `final` (fresh seeds) → commit.

## 7. What came from the old branch and what did not
- **Kept:**
  - the 4-group partition idea, with new terms placed explicitly;
  - one group at a time;
  - CTRL / CTRL2 noise;
  - vetoes before scores;
  - PBT's pure decision logic in `docs/pbt_kit/train/pbt/pbt_core.py`, with the V3 floor fixed to REF − 0.1.
- **Removed:**
  - `rs_queue` / `rs_gate` / `rs_finals` / `rs_score`: Deploy-Ride, B 500 start, DC-law gates, `--slowdown`
    governor, `~/xterra_ultimate_test`;
  - `reward_scales.patch`: Ride builder, env var;
  - `bench_*.log` and the zip.
- **The old plans** (`docs/FINE_TUNING_PLAN.md`, `FINE_TUNING_RUNBOOK.md`, `REWARD_TUNING_PLAN.md`,
  `PBT_IMPLEMENTATION_PLAN.md`) carry a banner listing the rules that override them.
