# Speed research: reproducing constrained_test's 5.8-6 m/s under the new motor law (2026-11-30 ~13:45)

User's request: in-depth research on how to reach the speed of the `constrained_test` lineage (5.8-6 m/s, high
stability), **under the new motor law** (official leg curve, flipped braking; the old DC-braking law is not allowed).
Nothing was trained or changed. One measurement was made (flat speed probe, CPU, 4 workers); results are in
`logs/pipeline/S6/speed_compare/*.json` (`train/eval/speed_probe.py`, flat ground, commands 4.5-6.0, 0 / 10 kg,
unclamped exports, no governor).

## 1. The key measurement: the old policies are just as fast under flipped braking

Flat top speed (m/s) at command 6.0, unclamped:

| policy | trained under | flipped braking (our law) 0 / 10 kg | DC braking (old law) 0 / 10 kg |
|---|---|---|---|
| The earlier baseline (s2_v1 700) | DC braking | **5.87 / 5.07** | 5.87 / 5.06 |
| p1_300 (fix 10) | DC braking | **5.75 / 5.55** | 5.75 / 5.57 |
| our final.pt (S5 winner) | flipped | 3.56 / 3.21 (gives up stroking above its 4.19 cap; best 4.55 at cmd 4.5) | - |
| control branch (plain S6, cap 4.44, 1000 it) | flipped | 4.97 / 4.73 (plateau from cmd 5.0) | - |

- **The braking law does not limit flat top speed** (identical to 0.02 m/s). The old lineage's 5.8-6 m/s is a property
  of its *trained gait*, not of the old motor law. So its speed is reproducible under our law.
- The braking law matters for **stability on obstacles**: The earlier baseline falls 4/288 under DC braking vs **31/288 under
  flipped** (the earlier baseline's flipped-braking re-evaluation); our final.pt: 9/288. The target is the earlier baseline's flat
  speed with final.pt's stability.

## 2. Why our policies are slower: a different stroke, not a weaker motor

Same probe, 0 kg (`stride_hz`, `thigh_amp` in rad, rear calf p95 speed as a fraction of the knee's zero-torque speed):

| policy, command | flat speed | stride Hz | thigh amplitude | rear knee p95 | leg power W |
|---|---|---|---|---|---|
| The earlier baseline, 5.0 | 4.89 | **3.16** | **0.35** | **0.87** | 207 |
| control, 5.0 | 4.98 | 3.74 | 0.25 | 1.11 | 210 |
| The earlier baseline, 5.5 | 5.36 | 3.30 | 0.38 | 1.06 | 286 |
| The earlier baseline, 6.0 | 5.87 | 3.59 | 0.42 | 1.43 (past the curve, 15 % torque-saturated) | 361 |
| final.pt, 4.5 | 4.55 | 3.59 | 0.22 | 1.03 | 188 |

- Speed above the wheels' ~3.44 m/s comes from leg stroke ≈ amplitude × frequency. **The earlier baseline uses a long,
  low-frequency stroke** (3.2 Hz, 0.35 rad); our policies use a short, fast one (3.6-3.7 Hz, 0.22-0.25 rad). At the
  same ~4.9 m/s, ours already drives the rear knee past its zero-torque speed (1.11) while the earlier baseline has 13 % headroom
  (0.87). **Our stride frequency hits the knee wall ~0.8 m/s earlier.** This also explains why knee *penalties*
  (branches B, B2) failed: they removed thrust without giving the policy the long-stroke alternative.
- The earlier baseline also has more thigh headroom in use (thigh p95 0.39-0.54 vs our 0.28-0.35).
- final.pt slows down when commanded above its cap (4.55 → 3.56 m/s from cmd 4.5 to 6.0): it never trained there.
  The control branch plateaus at ~4.97: 1000 iterations at cap 4.44 are not enough to discover the long stroke.

## 3. How the old lineage got that gait (from `origin/constrained_test` docs, read only)

- **Time at speed, on flat ground first:** ~20k+ iterations (Deploy → Speed v1-v7) with caps rising to 5.5-6.0; about
  half of the fast-command time on the flat border (DEPLOYABILITY_RESEARCH §11.15). Only then run A / Ride at a
  **fixed 5.5 cap** on boxes, then the official motoring curve (HwCurve, ADR on α), corner payload, DR (the earlier baseline).
- **Fixed cap + at-cap lane:** 20 % of robots commanded in [0.9·cap, cap] (`rel_atcap_envs=0.2`, `atcap_band_frac=0.1`).
- **No fall penalty** at all (a fixed −60 and a Lagrangian fall price were both rejected: training collapse).
- Same reward table, PPO and I/O as ours (our E2E base is `dhav1w_deploy_ride_env_cfg`; deploy contracts are identical
  except clamp / governor; the earlier baseline is input/output compatible with our policies).
- Our S1 instead learned speed directly on the 70 %-box grid with a promotion curriculum that stalled at 4.44
  (band error 0.21-0.27), S1's selection froze 4.19, and S2-S5 never trained above 4.19. The old lineage hit the same
  stall (its fixes 5 / 6) and escaped it with flat time and the fixed cap.
- Failed there (do not repeat): unreachable caps (6.5 / 8 m/s lanes → gave up), Lagrangian fall price, front-wheel gap
  shaping (fix 11), promotion on the fleet average.

## 4. What the literature says (web research; links checked by the research agent, not all read in full here)

- **Shin et al. 2023, KAIST Hound, arXiv 2312.17507:** actuator torque-speed envelope clipped in sim, diagonal-pair
  gait reward to spread load so no motor saturates first, command range grown to 7 m/s with a 1 s command ramp, and
  **tracking weight raised with speed** (otherwise growing torque / speed penalties make the policy abandon tracking).
  6.5 m/s treadmill, 100 m in 19.9 s, 0 falls in 9 runs. Without the envelope 4.5 m/s; without the gait reward 6.0.
- **Tao et al. 2026, BP2, arXiv 2609.13289** (4096 envs, 50 Hz like ours): refined actuator envelope, **Adaptive
  Command Scheduling** (new commands drawn within ±1 m/s of the current body speed) on a grid curriculum, and a
  **second stage that raises orientation / roll-pitch-rate penalties** to damp oscillation near saturation. ACS beat
  uniform sampling (12.4 vs 11.0 m/s sim); a fixed acceleration schedule collapsed. Their fast gait is hip-driven.
- **Margolis et al. 2022, Rapid Locomotion (arXiv 2205.02824):** grid adaptive curriculum; box curricula that sample
  infeasible fast commands hinder learning (our S1 stall).
- **Walk These Ways (Margolis & Agrawal 2022):** conditioning on gait frequency / footswing; gait frequency is a usable
  control knob.
- **CaT, Constraints as Terminations (arXiv 2403.18765):** constraint violations raise a termination probability that
  discounts future reward; a small PPO change; an alternative to both hard self-collision termination and large
  penalties.
- **Multi-critic PPO** (separate advantage normalisation per reward group; arXiv 2507.08656) keeps large stability
  penalties from swamping the speed signal.
- **Distillation** (Barkour 2305.14654; arXiv 2505.11164): specialists distilled into one generalist with comparable
  performance; the student can be RL-fine-tuned after.
- No published wheel-legged work shows legs pushing a robot well past wheel saturation (Lee, Bjelonic et al. 2024 peak
  at 5.0 m/s is wheel-limited). Our own the earlier baseline is the evidence that it is possible on this robot.

## 5. Options, ranked (each is an offline branch first; nothing runs without the user's go)

Every option keeps the official curve with flipped braking, no governor, the constants and the stance unchanged, the
−250 fall penalty, and ends with the convergence (std < 0.3) step before `final`.

1. **F: KL anchor to the earlier baseline for the stroke (teacher), from the S5 winner, fixed cap 5.5 + 20 % at-cap lane.**
   the earlier baseline is I/O compatible and is 5.87 m/s under our law; anchoring to it transfers the long, low-frequency stroke
   that our runs never discover, while the warm start keeps final.pt's recovery. Best version: a **command-gated
   anchor** (the earlier baseline as reference only when the command is above 4.19, the S5 winner below) — needs a small change in
   `anchored_ppo.py` (two references, mask by command). A first version with the existing global anchor
   (`XT_ANCHOR_CKPT` = the earlier baseline model_700, beta 0.1) is config only. Risk: The earlier baseline's flipped-law stability is worse
   (31/288), so the anchor must stay weak on obstacles. Reproducibility: The earlier baseline is a committed baseline; the report
   must state that S6 is anchored to it (user to decide whether that is acceptable).
2. **G: fixed 5.5 cap + at-cap lane + ACS-style commands, from the S5 winner, with a stronger self-anchor (beta 0.3).**
   The old lineage's recipe on our pipeline, plus BP2's command scheduling to avoid infeasible fast commands. Pure
   config + one sampler change. Risk measured already: plain S6 drifted to 122/288 falls in 1000 iterations at 4.44,
   so this needs the anchor and a 288-run judge.
3. **H: stride-frequency / stroke-amplitude shaping above the wheel limit** (reward thigh amplitude or penalise stride
   frequency above ~3.4 Hz while the command is > 3.44): directly targets the measured gait difference, positive
   (thrust kept), unlike knee penalties. Speculative weight; calibrate on the training terrain levels (B's lesson).
4. **Stability on top (after one of 1-3 shows speed):** BP2-style second stage (orientation / roll-pitch-rate weights
   up) at the reached cap; front-corner payload exposure in S6; CaT for self-collision instead of the hard termination
   (D's plain penalty degraded tracking, see AGENT_CONTEXT §0).
5. **Pipeline-level fix (largest, slowest):** re-run from S1 with a flat-first speed stage at a fixed 5.5 cap + at-cap
   lane (the old lineage's order), then S2-S5 at that cap. ~15-20 h of GPU; only realistic if the freeze date allows.

Suggested order: F (global-anchor version, config only) and G in parallel as two branches (the GPU fits two
trainings once the convergence branch ends), each 1000 iterations, judged by `eval_planB.sh <ckpt> <tag> 8 5.5` +
speed probe at 5.0 / 5.5 / 6.0: pass = flat ≥ 5.3 m/s at 0 kg AND falls/288 not worse than the S5 winner beyond noise.
Then H or the gated anchor depending on which mechanism shows speed.

## 6. Open questions for the user
1. Is anchoring S6 to the earlier baseline (a policy from the earlier lineage, trained under DC braking) acceptable for the
   submission's reproducibility story, given it is committed in `baselines/<earlier baseline>`?
2. Freeze date (Tue 1 Dec evening?): decides whether option 5 (re-run from S1) is possible at all.
3. Which pass bar for speed vs stability: e.g. accept 5.3 m/s flat at up to ~2× the S5 winner's falls?

## 7. Prepared (2026-11-30 ~13:45, user: "Prepare F and G"); NOT launched
- Launcher `train/branches/launch_speed_branch.sh <config> <run_name> <anchor_beta> <anchor_ckpt> [cap=5.5] [iters=1000]`:
  S6 env (carried S5 ranges, curriculum carry, seed 42, flipped braking), warm start S5 winner (S4 model_1500).
- **F** `configs/branches/s6_F_baseline_anchor.yaml` (= pipeline.yaml, comment header only):
  `train/branches/launch_speed_branch.sh configs/branches/s6_F_baseline_anchor.yaml branch_s6_F_baselineanchor 0.1 logs/him_rsl_rl/mjlab/deploy/dhav1w/2026-11-28_07-53-32_s2_v1/model_700.pt`
- **G** `configs/branches/s6_G_acs.yaml` (= pipeline.yaml + `command.acs: {delta: 1.0, floor: wheel_limit}`):
  `train/branches/launch_speed_branch.sh configs/branches/s6_G_acs.yaml branch_s6_G_acs 0.3 logs/pipeline/S4/selected/model_1500.pt`
- Code: `DeployRampVelocityCommand._acs_clip` (`mdp/commands.py`, off unless `acs_delta > 0`) wired in `e2e_env_cfg` S6 only
  when the config has `command.acs`; the run's config has none, so the pipeline is unchanged. Tests:
  `tests/test_speed_branches.py` (ACS clip, config wiring, cap 5.5 reaches S6, the earlier baseline actor loads strict into ours);
  162 tests pass.
- Evaluate each at model_999: `train/branches/eval_planB.sh <ckpt> <tag> 8 5.5`, plus
  `train/eval/speed_probe.py <tag>/export/final_unclamped.pt --cmds 5.0 5.5 6.0 --payloads 0 10 --actuator-model xterra2026`.
  Pass: flat >= 5.3 m/s at 0 kg AND falls/288 not clearly worse than the S5 winner's 9; then convergence before any ship.
- Run as units (e.g. `systemd-run --user --unit xt-branch-F ...`), at most 2 trainings on the GPU, at most ~10 sim
  workers in total (do not overlap two 8-worker evaluations).
- **User 2026-11-30 ~13:55: F REJECTED** (anchoring to the earlier baseline is not acceptable: The earlier baseline is not reproducible from this
  repository). Only self-anchored branches (G) remain. Time box: speed work until 16:00 today, then fine-tuning; a re-run
  from S1 (option 5) is therefore out.

## 8. Afternoon results and branch I (2026-11-30 14:50)
- G (cap 5.5 + ACS + anchor 0.3) and H (cap 5.5, anchor 0.1) both plateau at ~4.9-5.0 m/s flat (G model_300 5.03 at
  cmd 5.0, model_600 4.89; H model_200 4.94): rear knee at 1.17-1.20 of its zero-torque speed, short fast stride
  (3.6-3.9 Hz, thigh amplitude 0.22-0.26). The cap / command recipe raises speed by ~0.7 m/s but does not change the
  stroke type. G model_300 quick screen 5/72 falls (~ S5 winner's gate 5/72).
- Convergence branch (std -> 0.25): 82/288 falls vs 9/288: the std reduction as built destroys robustness.
- Branch I (launched 14:52): G model_600 + `thigh_drive` (positive thigh-swing incentive above the wheel limit,
  weight 3, cap 0.6), anchor 0.1 to the S5 winner, 700 it: tests whether a thigh-led stroke passes the knee wall.

## 9. In the curriculum (reproducibility; user 2026-11-30 ~14:55)
- `configs/pipeline.yaml` now has `s6_mode` (`steps` = the run as it happened, still the setting) and `s6_fixed`
  (cap 5.5; phases `S6_G` = branch G, 601 it -> model_600, take_last; `S6_I` = branch I, 700 it; each with its own
  overlay and anchor to the S5 winner). Branch H is written there as the one-phase alternative.
- Code: `run_pipeline.run_s6_fixed` / `s6_fixed_phases` / `s6_phase_env`, `run_stage(env_extra, take_last)`,
  `stage_env(env_extra)`; `e2e_env_cfg.phase_overlay` (XT_E2E_PHASE). Tests (`tests/test_speed_branches.py`
  TestS6FixedMode): each phase rebuilds the branch's env (rewards + weights, ACS), warm chain S5 -> S6_G -> S6_I, anchors
  0.3 / 0.1 to the S5 winner, run mode unchanged; 170 tests pass.
- To make the winner official (user's word; orchestrator stopped): pick the phases (I, or H's one phase), set
  `s6_mode: fixed`, archive `logs/pipeline/S6*` and `logs/pipeline/final` and their run dirs OUT of logs/him_rsl_rl,
  remove `S6*` / `final` from `state.json`, log a `[decision]` line, `systemctl --user start xt-e2e`: it re-runs S6 in
  fixed mode from the S5 winner and then `final` (fresh seeds vs the S5 winner). ~2.5-3 h GPU + gates / final.
  The convergence step (std < 0.3) is NOT in the curriculum (it failed: 82/288).
