# Action std < 0.3: why the convergence branch failed and how to train to it (2026-11-30 ~15:30)

> The runs this design led to (methods A and B on S75_300 and on E75_399), with commands, trajectories and results:
> `docs/convergence/ACTION_STD_CONVERGENCE.md`.

The organisers' guideline (Discord, 2026-11-30): the **mean action std in training must go under 0.3**. Ours is 1.58
(S4/S5 winner = final.pt; per dimension hip ~1.1, thigh ~0.9, calf ~0.95, wheel ~3.3). It must be the LAST training
step before `final` (any later PPO with entropy 0.01 re-inflates it). User 15:25: "it will be done in the end, so find
a way to train to that".

## 1. What failed (measured)
`branch_conv_final`: final.pt's policy in its own S4 env, cap 4.19, KL anchor 0.1 to itself, entropy 0, every std entry
geometric 1.58 -> 0.25 over 500 iterations then held (`AnchoredPPO._std_schedule_step`, `XT_STD_ANNEAL=0.25,500`),
1000 iterations. 288 broad-screen runs at model_999: **82/288 falls vs 9/288**, cruise 3.65 vs 3.93, wheel contacts 20 vs
17, flat top speed unchanged (4.25 / 4.24).

Training-side, everything looked BETTER (per 100 iterations, `logs/branches/branch_conv_final.log`):

| iterations | std | xy error | self-collision | falls | x tracking | anchor loss |
|---|---|---|---|---|---|---|
| 0-99 | 1.30 | 0.62 | 0.231 | 0.006 | 0.96 | 0.029 |
| 300-399 | 0.42 | 0.69 | 0.188 | 0.008 | 1.30 | 0.040 |
| 500-599 | 0.25 | 0.70 | 0.212 | 0.005 | 1.30 | 0.049 |
| 900-999 | 0.25 | 0.74 | 0.158 | 0.010 | 1.30 | 0.059 |

The policy became better at the training env while it became much worse on Terrain.py's payload / shove / friction
stress test, and the anchor loss kept rising (the mean drifted away from the robust policy).

## 2. Diagnosis
1. **The exploration noise WAS the robustness training.** At std 1.58 the actor's sampled actions perturb the joint
   targets every 20 ms by ~0.14 rad (hip, scale 0.125), ~0.22 rad (thigh), ~0.24 rad (calf) and ~16 rad/s on the wheel
   velocity targets (scale 5, limit 45). The policy learned to stay up under that constant random kicking, which is a
   strong disturbance randomisation; Terrain.py's shoves / 10 kg corner payload / friction rely on exactly that
   recovery. At std 0.25 the perturbation is ~6x smaller; training no longer needs the recovery, so PPO re-optimises the
   mean for tracking in a narrower state distribution and the recovery decays. (Same pattern as S6: the training env
   rarely produces the Terrain.py failures, so nothing in the reward protects them.)
2. **The anchor vanished exactly when it was needed.** The KL anchor is `mean(((mu - mu_ref) / sd_ref)^2)` with the
   REFERENCE std (1.58, wheel 3.3), while PPO's gradient on the mean scales ~1/sigma^2 of the CURRENT policy. Going
   1.58 -> 0.25 makes the PPO signal on the mean ~40x stronger and leaves the anchor's strength unchanged: relative to PPO
   the anchor became ~40x weaker. The rising anchor loss (0.029 -> 0.059, i.e. RMS mean drift ~0.38 action units) shows
   the drift. (Noted in the morning as "weak anchor because the reference has the large std".)
3. Minor: the std is changed at the start of `update()`, after the rollout was collected with the previous std; the
   per-iteration change is ~0.4 %, so the PPO ratio error is small. Not the cause, but worth fixing (set the std before
   the rollout).
4. Checkpoint screens along the anneal (section 3): the robustness broke LATE, during the hold at 0.25.

## 3. Checkpoint screens along the anneal (72-run broad screen, cap 4.19, seeds 200-223)
Same 72 runs for every checkpoint (model_999 taken from its 288-run eval, seeds 200-223):

| checkpoint | std | falls / 72 | cruise / stopgo / steer | obstacle cruise |
|---|---|---|---|---|
| S5 winner (start) | 1.58 | ~5 (gate) | | 3.93 (288) |
| model_100 | ~1.1 | 5 | 3 / 2 / 0 | 3.96 |
| model_300 | ~0.5 | 8 | 7 / 1 / 0 | 3.89 |
| model_500 | 0.25 | 12 | 6 / 5 / 1 | 3.89 |
| **model_700** | 0.25 | **6** | 2 / 2 / 2 | 3.84 |
| model_999 | 0.25 | **18** (82/288 overall) | | 3.65 (288) |

**The collapse happens late, at constant std 0.25 (700 -> 999: 6 -> 18 / 72; Wilson CIs do not overlap), while the
anchor loss keeps rising.** So the main cause is DRIFT of the mean with an anchor that is too weak at low std (cause 2),
not the low std itself; the noise-as-robustness effect (cause 1) shows as a bump around 300-500 that partly recovers.
Practical consequences: (i) keep the low-std hold short (stop ~200 iterations after reaching the target) and judge
every 100 iterations on 288 runs, (ii) a mean-space anchor that scales with the current std is the key fix, (iii)
model_700 itself may already be an acceptable std-0.25 version of final.pt: its 288-run eval was started 15:35
(unit `xt-conv700-eval`, tag `branch_conv_final_m700`, ~16:05).

## 4. Ways to reach std < 0.3 without losing robustness (ranked)

**A. Self-distillation into a low-std student (most likely to keep behaviour; cheapest).**
Teacher = the policy we would ship (final.pt or the chosen speed branch), frozen. Student = same architecture, std
fixed at 0.25 (or learned, clamped <= 0.3), mean trained by DAgger-style behaviour cloning on the student's own rollouts
in the same env (rsl_rl 5.4 ships `rsl_rl/algorithms/distillation.py`; or our AnchoredPPO with a mean-space BC loss and
no PPO term). The deterministic behaviour (the mean) is kept by construction; nothing re-optimises it for the training
env, so the robustness learned under noise is preserved. Then optionally a short PPO phase at the fixed low std with a
strong mean anchor (B) to "own" the low std in RL. Risk: the organisers may read "std in training" as RL training, so
pair it with B's short PPO phase so the logs show PPO converged at std < 0.3. Reproducible: the teacher is a pipeline
checkpoint, the student a pipeline stage.

**B. PPO convergence stage done right (fixes of the two measured causes).**
1. Anchor in MEAN space with a fixed scale: `mean(((mu - mu_ref) / s)^2)` with s = the CURRENT std (or a constant
   0.25), beta ~0.5-1; so the anchor keeps pace with the 1/sigma^2 PPO signal.
2. **Move the noise from the policy into the environment:** an action-perturbation DR term (random joint-target /
   wheel-velocity offsets with the magnitude the old exploration noise had: per-dim sigma = old std x action scale,
   resampled each step or with short holds), kept while the policy std goes down. The robustness pressure stays; only
   the policy's own entropy goes. This is the decisive change; our ADR `motor_noise` (0.08) is far too small for it.
3. Slower anneal (e.g. 1.58 -> 0.25 over 1000-1500 iterations, then 500 held), lower lr / smaller desired KL in this
   stage, entropy 0; set the std before each rollout.
4. Run it in the LAST stage's env (S5 latency env, or S6 for a speed winner), not S4.
5. Judge on 288 broad runs + 40 ms latency, like any stage; accept only if falls are not significantly worse.

**C. Bring the std down during the whole curriculum (for any future full re-run).** Lower `entropy_coef` (0.01 ->
0.002-0.005) and/or an `init_std` of ~0.5-0.7, plus a per-stage std ceiling (e.g. 1.0 in S0-S2, 0.6 in S3-S4, 0.3
in S5-S6) with the action-perturbation DR from S3 on. legged_gym / Isaac Lab locomotion policies usually end at
std ~0.3-0.6 with entropy 0.005-0.01 and init 1.0; ours grew to 1.58 over ~35k iterations because nothing capped it.
Too slow for this submission (full re-run), but the right design.

**Not acceptable:** overwriting `std_param` in the checkpoint without training (the deterministic policy would be
identical, but the training logs would not show convergence; it would misrepresent the run).

## 5. Recommended plan for the end of the run (after speed + fine-tuning)
1. One offline branch per method on the final candidate's policy, in parallel (GPU fits two), ~1000-1500 iterations:
   **B-full** (mean-space anchor beta 1 at current std + action-perturbation DR at the old noise magnitude + slower anneal
   1000 it + S5/S6 env) and **A+B** (distillation to std 0.25, 300-500 it, then 500 it of B-full).
2. Judge each against the candidate on 288 broad runs, 40 ms latency, wheel contacts, flat top speed.
3. The winner becomes the pipeline's last stage (`configs/pipeline.yaml`, like `s6_fixed`), then `final` re-runs on
   fresh seeds. Code needed: mean-space anchor option, action-perturbation DR term, std-before-rollout fix (and a
   distillation stage for A) — about 1-2 h of work + tests; the training ~1-1.5 h per branch.

## 6. Built (2026-11-30 15:45, user: "Yes, build it"); NOT run yet
- `xterra_loco/mjlab/rl/anchored_ppo.py` (all default OFF, so every earlier run is unchanged):
  - `XT_ANCHOR_SCALE` = `ref` (default, as before) | `current` (mean gap divided by the actor's CURRENT std) | number.
  - `XT_STD_TIMING` = `before` (default, as run) | `after` (anneal applied at the end of update(), so each rollout
    is sampled with the std the update then uses; the std is frozen from the first update).
  - `XT_ACT_PERTURB` = k (default 0): `act()` returns policy sample + N(0, (k*sqrt(s0^2 - s^2))^2) to the ENV; PPO
    stores the policy's own sample / log-prob. k = 1 keeps the total action noise at its start level.
    Logged as `act_perturb_sigma`; the anneal as `std_schedule_mean`.
- `train/branches/launch_conv2.sh <run> <candidate ckpt> <config> <task> <cap> <carried> [anneal 1000] [iters 1200]
  [beta 0.3] [perturb 1.0]`: anchor = the candidate itself, scale current, entropy 0, std 0.25 over `anneal`, then hold.
  Examples for branch I and for final.pt in the script header.
- Tests: `tests/test_convergence_v2.py` (anchor scales, perturbation keeps total variance, defaults); 176 tests pass.
- Next (needs the user's go): a ~50-iteration smoke run when a GPU slot is free (checks the perturbation path in the
  real runner), then the full branch on the chosen speed candidate (~1200 it, ~1 h) judged every 100 iterations on
  72 runs and at the end on 288 runs + 40 ms latency. Then it becomes the pipeline's last stage (config block, OFF until
  chosen) like `s6_fixed`.

## 7. Final recipe (2026-12-04, step 18 of train/run_all.py; user: "prepare it")
Evidence: v1 (above) 82/288 vs 9/288; conv2 on SX (`14_x2_std`, 700 + 300, SX's own config) 6/288 vs 5/288, speed
within ~0.05 m/s at cmd 6.0-7.0 x 0/10 kg; conv2_m1199 (other PC, 1000 + 200, on SW2_300) 5/288 vs 11/288, audit 284 vs 283.
- **Recipe** = conv2: `XT_ANCHOR_SCALE=current`, beta 0.3 (anchor = the start model), `XT_ACT_PERTURB=1.0`,
  `XT_ENTROPY_COEF=0`, `XT_STD_TIMING=after`, `XT_STD_ANNEAL=0.25,1000`, 1200 iterations, cap 7.0. std < 0.3 from ~it 910.
- **Env = the start model's own** (`run_all.std_env()`): the fine-tune winner's last-segment config
  (`logs/speed6/17_finetune/train_env.yaml`, task E2E-PBT: fine_tune scales, frozen forces, wheel-band bias 2.0);
  S70's env (`SW2.yaml`, E2E-S4V) only if nothing beat S70. (Before: S4V + SW2 config for any start.)
- **Checkpoint** = `train/branches/select_std.py`: start, model_1000, model_1100, model_1199 (all std 0.25) through the
  fine-tune's evaluator (cap 7.0; 288 screen + 288 fresh on seeds 2000+, audit + slopes, W 34/33/35 speed, torque at
  5.5/6.5/7.0), each passing `robustmaxnew.vetoes(candidate, start, limits)`; among passers `rank_members` (R first,
  then speed in the tie band). None passes -> step stops, nothing shipped; fallback (anneal 1500, beta 0.5) on the
  user's go. Output `logs/speed6/18_conv2/eval/selection.json`.
- Watch in training: `Policy/mean_std` -> 0.250 at it 1000, `act_perturb_sigma` rising, anchor loss FLAT in the hold.
- Tests: `tests/test_run_all_std.py`. Cost: ~100 min GPU + 4 evaluations (~3 h CPU, 8 workers), after step 17.
