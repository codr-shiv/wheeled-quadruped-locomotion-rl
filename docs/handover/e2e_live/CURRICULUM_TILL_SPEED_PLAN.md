# Branch `curriculum_till_speed` (`nohist` ablation): clean, improved curriculum S0 → S4V (2026-12-01)

> **No-History Ablation (`nohist`):** This repository is the `nohist` ablation of `curriculum_till_speed`: the actor receives
> only **1 frame (60 dims)** instead of 6 frames (360 dims) (`XT_ACTOR_HISTORY_LEN=1` default in `env_cfgs.py`,
> `runners/policy.py` `OBS_DIM=60`, `scripts/export_deploy.py` `HISTORY=1`, `scripts/sim2sim_mujoco_dhav1w.py` `HISTORY_LEN=1`),
> while the privileged critic is unchanged. Running `train/run_pipeline.py run` from iteration 0 (`S0.warm: null`) trains
> 60-d checkpoints from scratch and emits `deploy.yaml` with `history_size: 1`, `history_length: 0`. The pre-existing
> `final.pt` and `logs/pipeline/` artifacts in the tree are from the 6-frame (360-d) reference run.

**User decisions (~14:05):** T4 and J3 IN; **T1 OUT** (S4S pyramids stay in the chain, so the T1 validation is not
needed); J1/J2/J4/J5 are already in the tree. Push after S4V is frozen. Fine-tuning: single GPU; its D1-D7 stay open
(fine_tune/PLAN.md). Branch prepared in the worktree /home/team8914/interiit/xterra_curriculum_till_speed.

## What the user asked for
- A new branch `curriculum_till_speed`, pushed **after S4V is frozen**.
- A **clean improved curriculum**: `run_pipeline.py run` from iteration 0 trains the improved chain with one command.
- Fine-tuning happens on this PC's **single GPU**.

**Caveat (agreed):** this branch does NOT reproduce our existing checkpoints bit-for-bit or procedure-for-procedure.
Our checkpoints came from the chain as it actually ran: S4S pyramids, S4T v1 archived and then re-run with yaw, S4V
resumed with 2000 and then 4000 iterations, and a manual re-selection. Verifying the improved chain means a full
retrain, about 15–17 h on one GPU. The as-run results ship in the branch as the **reference**
(`logs/pipeline/`, plus a table in this doc). A from-0 run should land in the same range, not on the same numbers.

## 1. Improvements that change training (each with its evidence)
| # | change | evidence | risk |
|---|---|---|---|
| T1 | **Drop S4S (pyramid slopes); S4T warms from S4's winner** | S4S did not improve slopes on the corrected battery: 27/120 falls vs S4's 23/120, 5/9 targets each. Pyramid faces are ≤ 4 m, so robots leave the incline in 1–3 s (SLOPE_ROOT_CAUSE.md 1–6). Tilted gravity (S4T) is what fixed ≤ 25°. Saves 2000 iterations. | S4T was only ever trained from S4S. From S4 is unvalidated: S4S added downhill control and the contact-point CG guard first. A 400-iteration S4T-from-S4 check (~1 h) before pushing removes this risk. |
| T2 | **S4T as in v2:** tilt share 0.3, ≤ 25°, `stand_hold` 3, yaw kernel std 0.25 / weight 4.5, contact-point CG guard, slope-friction coupling | v2 winner: 16/288 broad (v1: 23/288); spin on slopes 0.97 of command | none new (this is what ran) |
| T3 | **S4V as run:** G recipe (ACS, wide kernel, 20 % at-cap lane), same-side floor OFF, anchor 0.3 to S4T, cap 6.5, 4000 iterations, `speed_progress` at cmd 6.0 | screens: G 1/72, top 5.34 / 5.04 m/s; the 4 cm floor gave no extra speed | none new |
| T4 | **Gate the last checkpoint in every stage** (`gate_last`: all stages, not only S4T / S4V) | S4T: the last checkpoint was missed by design; the user asked for it | earlier stages may select a different checkpoint than before (only better by the selection rule) |

## 2. Improvements that change only judging, export or tools
| # | change | why |
|---|---|---|
| J1 | Wheel lock in every export (`export.wheel_lock`, w_eps 8) | zero-command creep (a wheel bias present since S1) |
| J2 | Slope battery in gates at 15 / 20 / 25° only | user's ≤ 25° scope |
| J3 | **Turning and slope-hold tests in the gates** of S4T and S4V (`deploy_audit --slope-yaw`: spin, turn while driving, zero-command hold facing up / down / across), reported per gate and used in selection as a tie-break after falls | the uphill creep (0.46–0.66 m/s) passed the old gates unnoticed, because `rollback_mps` counted only rolling back |
| J4 | Restart after training finished → gates + selection only (no pointless resume) | found when re-selecting S4T |
| J5 | Tool fixes: `ww_probe` (xt_adr popped), screen evaluations one at a time (audit scene race), `launch_screen --stage-set`, `export-flags` | bugs met today |

## 3. Kept out (no measured cause or not validated)
- Anti-creep reward from S1 (`stand_wheel`): it did not work (exploration noise).
- Anything for the front-corner payload falls: not diagnosed yet.
- The latency stage: the user said none.
- Std convergence and `final`: out of scope for this branch (`final.enabled: false`).

## 4. Chain on the branch
S0 (9000 cap) → S1 (6000) → S2 (3000) → S3 (3500) → S4 (3000) → S4S (2000) → **S4T** (2000, warm S4S) → **S4V** (4000)
→ stop. That is 32 500 iterations, about 17 h on one GPU, plus gates. All stage values live in `configs/pipeline.yaml`.

## 5. What goes into the branch (one commit on top of scratch_run, then push)
- **Included:**
  - code, config, tests and docs;
  - `logs/pipeline/` (state, gates, provenance, selected checkpoints of the as-run chain);
  - TensorBoard event files (organisers' log rule);
  - `fine_tune/` (the S4F plan + port, adapted to 1 GPU).
- **Not included:** `logs/him_rsl_rl`, the root PDFs, the clone.
- **Docs:** README section "train from 0", CLAUDE.md state, and REPRODUCIBILITY.md "as-run vs branch curriculum".

## 6. Fine-tuning on one GPU (fine_tune/PLAN.md updated accordingly)
- **One training at a time.** The screen runner trains a single candidate, then runs `ww_probe` (GPU, alone), then
  starts the next candidate while that candidate's CPU evaluation runs.
- **Round 1:** 9 candidates × ~18 min ≈ 2.7 h of training, plus the last evaluation (~15 min).
- **Round 2 + the 288-run confirmation:** ~1.5 h.
- **S4F stage:** ~1.5 h.
- **Total:** about 6 h after S4V is frozen.

## 7. Order of work
1. **Now, during S4V:** prepare everything in a git worktree (`../xterra_curriculum_till_speed`, branch
   `curriculum_till_speed` from scratch_run). Then T1–T4 + J1–J5 + 1-GPU fine-tune; tests; `plan`; a 5-iteration
   smoke run of each changed task. This repo's running pipeline is not touched.
2. **Optional, recommended:** the 400-iteration S4T-from-S4 check (T1's risk). It needs the GPU after S4V, about 1 h.
3. **After S4V is frozen:** copy in S4V's final logs and selected checkpoint, commit, and **push
   `curriculum_till_speed`**.

## 8. Combined with scratch_run (2026-12-01 ~16:20, user: "combine what we did in curriculum till speed and scratch_run")
- Merged `scratch_run` (fd0c9c4) into this branch. It brings in the S4V acceptance override, the config-driven `final`
  (candidates [S4V], fallback S4T), `final.pt` / `submission/` = S4V m3000 at 6.5 with the wheel lock, and the ramp viewer.
- Kept from this branch: T4 `gate_last` in every stage, J3 `turn_hold` gates + `selection_key`, `fine_tune/`
  (the single-GPU version).
- **New: the broad Terrain.py screen judges every stage** (`gates.screen: {default: broad}`; the as-run chain used
  pinned in S0-S2). User: "the correct test script in the entire training".
- Unchanged in both: the horizontal CG guard projects COM and wheel contact points along gravity from S4S on
  (`cg_contact`).
- Tests: 232 pass, 2 skip.
