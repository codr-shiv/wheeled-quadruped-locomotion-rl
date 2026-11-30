# `fine_tuning` branch vs `scratch_run`: conflicts and compatibility (reviewed 2026-11-30 ~13:15)

Reviewed: every file of `origin/fine_tuning` (`35c3255`, 27 files, forked at `9357cca`) against `scratch_run` HEAD
`569f194` + the uncommitted speed-push work. Method: read every file; `git apply --check` of the reward patch;
`git merge-tree`; compared the kit's pinned reward weights with what our base task and E2E stages build. Nothing on
either branch was changed. Local `fine_tuning` is 1 commit behind `origin/fine_tuning`.

## What the branch contains
| item | what it is | usable on scratch_run? |
|---|---|---|
| `docs/FINE_TUNING_PLAN.md` | explanation of this E2E pipeline (S0-S6, final) as of 29 Nov 18:30 | read-only background; outdated on S5/S6/final (see 3) |
| `docs/FINE_TUNING_RUNBOOK.md` + `docs/fine_tuning_kit/` (`reward_scales.patch`, `scripts/rs/*`, `tests/test_reward_scales.py`, `scales/*.json`) | B 500 reward-group search, earlier lineage | the **mechanism** yes (after fixes below); the **scripts as written no** |
| `docs/REWARD_TUNING_PLAN.md` | the 4-GPU original of the runbook | superseded (the runbook lists its errors) |
| `docs/PBT_IMPLEMENTATION_PLAN.md` + `docs/pbt_kit/` (`pbt_core.py`, its test) | population-based reward-group search on 4 machines, from the S5 selected checkpoint | design yes; **only `pbt_core.py` exists** (13 of 14 planned files are unwritten); needs the fixes below |
| `bench_{1024,1536,2048,4096,16384}.log` | benchmarks from another PC (absolute paths in another user's home); 4096 / 16384 crashed with `No module named 'mjlab'` | no data; should not be merged |
| `fine_tuning_kit.zip` | zip of the kit (duplicate) | no |

Merge: `git merge-tree scratch_run origin/fine_tuning` is **clean** (the branch only adds new files). A clean merge does
not mean the content works here (below).

## 1. Blockers: things that break or ship something wrong if used as written
1. **Runbook scripts target the earlier lineage:** `rs_queue.sh` trains task `Deploy-Ride` (not our E2E stages), warm
   starts `submission/final_weights.pt` = B 500 (not ours; our final.pt's checkpoint is
   `logs/pipeline/S4/selected/model_1500.pt`), and gates on the **DC law** (`dc`, `--actuator-model auto`) by default.
   Our rule: official curve with flipped braking everywhere.
2. **Governor export:** `rs_gate.sh` exports with `--slowdown 3.0,0.6,1.5,1.5` (IMU governor) and STOPS unless the clamp
   is 5.5 from the checkpoint. Our rule: no governor; our checkpoints' cap is 4.19 -> every gate would stop with exit 3.
3. **Forbidden / missing paths:** `rs_gate.sh` requires `~/xterra_ultimate_test/scripts/Terrain.py` (forbidden folder,
   and it does not exist at `~/`); it calls `handover/tools/{speed_probe,terrain_headless}.py` (missing here: ours are
   `train/eval/` and `docs/handover/tools/`); the kit expects to live in `scripts/rs/` (it is in `docs/fine_tuning_kit/`).
4. **Not reproducible:** outputs go to git-ignored `analysis/rs`, `outputs/rs`, `logs/him_rsl_rl/mjlab/deploy/...`, run
   outside `run_pipeline.py`. A final.pt from it cannot be reproduced from the repo (guidelines section 4).
5. **PBT veto V3 would veto every member:** top-speed floor `max(5.0, REF - 0.1)`. Our REF (S5 winner = final.pt's
   policy) reaches 4.24 / 4.31 m/s, so every member is below 5.0 -> all vetoed, nothing can win. The floor must be
   `REF - 0.1` (or a stated target).
6. **PBT start point does not exist as planned:** B1 says `logs/pipeline/S5/selected/model_<N>.pt`. S5 kept no latency
   step (P3: S5_25 rejected), so `logs/pipeline/S5/` has no `selected/`; the S5 winner is
   `logs/pipeline/S4/selected/model_1500.pt` (recorded in `state.json` `stages.S5.selected`). Read it from state.json.

## 2. Silent conflicts (no error, wrong behaviour)
1. **G1 does not scale the CG-bound terms:** the patch scales rewards at the end of `dhav1w_deploy_ride_env_cfg()`,
   but our `e2e_env_cfg._base()` then **overwrites** `cg_circle` / `cg_rate` weights from `configs/pipeline.yaml`
   (`reward.cg`). A G1 multiplier would silently not reach those 2 terms (our novelty). Fix: apply the multipliers
   at the END of `e2e_env_cfg()` (as the PBT plan's G.1 says), not in the Ride builder.
2. **`XT_REWARD_SCALES` leaks into the pipeline:** it is read at task import, and `run_pipeline.stage_env()` does not
   scrub it (`LEGACY_ENV` lacks it). If it is set in the shell that launches the pipeline, every stage trains with
   scaled rewards; only the path (not the content) ends up in `stage_env.json`. Fix: drive scales from
   `configs/pipeline.yaml` (a `reward_scales` block), or add `XT_REWARD_SCALES` to `LEGACY_ENV`.
3. **Unscaled terms:** our E2E rewards are run B's 34 (identical weights, verified) + `fall_penalty` (all stages from
   S1) + `track_lin_vel_x_wide` (S6). Neither is in a kit group, so neither is scaled. Fine for `fall_penalty`
   (intended fixed); for the wide speed kernel decide explicitly (it acts like a tracking term). The kit test
   (`test_partition_covers_every_term_once`) checks only the Ride task, so it would not notice.
4. **Entropy and the std guideline:** `rs_queue.sh` explicitly `unset`s `XT_ENTROPY_COEF`, i.e. trains with entropy
   0.01. Every fine-tune pushes the mean action std up again (ours already 1.58 vs the organisers' < 0.3). The
   convergence step (`XT_STD_ANNEAL`, entropy 0) must run AFTER any fine-tune.
5. **Curriculum:** the runbook's warm start uses a fresh curriculum (terrain level row 0, no carry). Our stages carry
   curriculum and terrain levels (`XT_CARRY_CURRICULUM=1`); without it a fine-tune also resets the command ranges to
   the Ride defaults (vx up to 5.5 from step 0 with the at-cap lane) - a different experiment than intended.

## 3. Outdated assumptions in FINE_TUNING_PLAN / PBT plan (state has moved on)
- S1 ended at 6000 (not 8000); cap 4.19 (not 5.5); the S6 design is +0.25 m/s steps (not 5.75 / 6.0); S5 is latency
  STEPS (P3), and kept none; S6_4.44 was rejected (wheel contacts; and 42/288 falls); final.pt = S5@4.19 (S4 ckpt 1500).
- Gates / selection / final now use the **broad screen** (`gates.screen`; all 4 payload corners, random friction).
  PBT's evaluation (pinned Terrain.py, seeds 500-547) would not be comparable with final's numbers; use
  `train/eval/terrain_broad.py` with the same seeds for every policy.
- `gates.workers` is 8 now (PC crashed twice at 18 sim workers); max 2 trainings on the GPU at once.
- Several bugs the plans did not know were fixed on scratch_run (INCIDENTS 10-12: `end_gate_points`, `s6_reference`,
  `raise_to_floor`, `run_dirs` ignores ABORTED). Any code taken from `fine_tuning` (cut at 9357cca) lacks all of them.

## 4. Rule conflicts summary
| rule (user) | runbook kit | PBT plan |
|---|---|---|
| official curve + flipped braking | violates (DC law training and gates) | OK (xterra2026) |
| no governor | violates (`--slowdown`) | OK |
| never read `~/interiit/xterra_ultimate_test` | violates (`~/xterra_ultimate_test`) | OK |
| reproducible from the repo | violates (ignored outputs, B 500 start) | OK by design (replay.py), unwritten |
| <= ~10 sim workers, <= 2 trainings | `WORKERS=12` gates | multi-machine, desktop rule kept |
| std < 0.3 (organisers) | pushes std up | pushes std up (no convergence step) |

## 5. What I recommend if you fine-tune on top of the best speed + stability policy
1. **Start from a checkpoint the pipeline produces** (today: `logs/pipeline/S4/selected/model_1500.pt` = final.pt's
   policy, tracked in git). A speed-branch winner (D / D+C / E) is an offline branch: put its change into
   `configs/pipeline.yaml` and let the pipeline produce it first, or the fine-tune's start is not reproducible.
2. **Port only the mechanism:** group multipliers as a `reward_scales` block in `configs/pipeline.yaml`, applied at the
   end of `e2e_env_cfg()` (fixes 2.1 / 2.2), a fine-tune stage in `run_pipeline.py` warm-started with curriculum carry
   from the start checkpoint, judged by our gates (broad screen 288 runs, audit, speed probe, selfcol probe, 40 ms).
   Keep the runbook's good parts: CTRL / CTRL2 noise estimate, one group at a time, vetoes, CoT guard (with V3 fixed).
3. **Order:** (speed fix, S6/S7) -> reward-group fine-tune -> **convergence (std <= 0.25)** -> `final` (fresh seeds,
   bar best_s2) -> commit.
4. **Do not merge `fine_tuning` wholesale** (bench logs with another machine's paths, the zip); cherry-pick the docs and
   `pbt_core.py` if wanted.
5. Time: each 500-iteration candidate ~20 min alone on the 4090 (+ ~20 min evaluation on 8 workers). The repo freeze is
   Tue 1 Dec evening (per FINE_TUNING_PLAN; confirm).
