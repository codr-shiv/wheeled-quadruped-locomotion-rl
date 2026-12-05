# Code files that are not used (moved to `discarded_files/code/<same path>` on 2026-12-06; NOT deleted)

How this list was made (2026-12-03): every `.py` / `.sh` file of the branch (148, `third_party/` excluded) was checked
for references (path, file name or module name) from every other code, config, test, README and launcher file, then
transitively from the real entry points: `train/run_all.py` (the whole training), `train/run_pipeline.py` and
`train/launch.sh` (the pipeline), `runners/` (deployment), `tests/` (the test suite), `configs/`, `README.md` and the
organisers' starter tools. Dynamic imports were checked by hand (`terrain_broad.py` BASES, `importlib` uses,
`spec_from_file_location`). A file is listed only if nothing reachable from those entry points uses it.

## 1. Launchers of experiments that are not on the submitted path, or superseded by `train/run_all.py`

The speed-6 chain and sx were first launched by the `run_speed6_*` scripts; `train/run_all.py` now runs exactly the
same `launch_speedlane.sh` / `launch_conv2.sh` commands (`launch_speedlane.sh` and `launch_conv2.sh` are kept and used).

| file | what it was |
|---|---|
| `train/branches/run_speed6_chain.sh` | first speed-6 chain launcher (s5a, s5p, s6, s7, stage3), superseded |
| `train/branches/run_speed6_chain_v2.sh` | trimmed chain launcher (s6 201 it, s7), superseded |
| `train/branches/run_speed6_s8.sh` | stage 4 launcher + evaluations, superseded |
| `train/branches/run_speed6_stage5.sh` | stage 5 (not on the path: sx starts from stage 4) |
| `train/branches/run_speed6_exp3x.sh` | X1-X3 experiments (sx is reproduced by `run_all.py`; X1, X3 not on the path) |
| `train/branches/run_speed6_x2b.sh` | sx continuation experiment (not on the path) |
| `train/branches/eval_speed6_queue.sh` | evaluation queue of the first chain |
| `train/branches/eval_speed6_queue_v2.sh` | evaluation queue of the trimmed chain |
| `train/branches/eval_export_speed6.py` | evaluation of an external export (friend's submission) |
| `train/branches/tb_sync_speed6.py` | speed-6 TensorBoard view, superseded by `train/branches/tb_sync_final.py` |
| `train/branches/chain_s4t_to_s4v.sh` | S4T -> S4V screen chain (the pipeline runs S4T / S4V itself) |
| `train/branches/pick_s4v_and_launch.py` | used only by `chain_s4t_to_s4v.sh` |
| `train/branches/run_s4v_screen.sh` | S4V candidate screen; used only by the two files above |
| `train/branches/run_s4s_screen.sh` | S4S candidate screen (decided, now in `configs/pipeline.yaml`) |
| `train/branches/run_s4s_anchor_diag.sh` | S4S anchor diagnosis |
| `train/branches/run_s4t_validation.sh` | S4T T30 / T50 validation |
| `train/branches/run_yaw_validation.sh` | S4T yaw validation |
| `train/branches/after_yaw_val.sh` | follow-up of the yaw validation |
| `train/branches/pick_yaw_and_launch.py` | used only by `after_yaw_val.sh` |
| `train/branches/run_stand_wheel_validation.sh` | stand-wheel validation |
| `train/branches/run_anchor_weight_test.sh` | anchor-vs-weight test |
| `train/branches/run_fix_validation.sh` | slope fix validation |
| `train/branches/run_slope_yaw_probe.sh` | slope yaw probe |
| `train/branches/run_lock8_eval.sh` | wheel-lock 8 rad/s evaluation |
| `train/branches/run_wheel_lock_eval.sh` | wheel-lock evaluation |
| `train/branches/eval_conv2_1k_queued.sh` | evaluation of the 30 Nov convergence test |
| `train/branches/eval_when_done.sh` | waits for a run, then `eval_planB.sh` |
| `train/branches/eval_planB.sh` | used only by `eval_when_done.sh` |
| `train/branches/summarize_planB.py` | used only by `eval_when_done.sh` |
| `train/branches/eval_screen.sh` | used only by the screen / validation scripts above |
| `train/branches/launch_screen.py` | used only by the screen / validation scripts above |
| `train/branches/eval_speed6_lite.py` | lighter speed-6 evaluation; called only by the unused launchers above |

## 2. One-off diagnostic scripts (not called by training, evaluation, export or tests)

| file | what it was |
|---|---|
| `train/eval/fall_analysis.py` | fall anatomy from `terrain_headless --save-logs` |
| `train/eval/knee_work_probe.py` | knee power near the speed limit |
| `train/eval/reward_breakdown.py` | counterfactual reward test (stage 4 diagnosis) |
| `train/eval/sens_report.py` | sensitivity-sweep report |
| `train/eval/shove_test.py` | 250 N shove physics test |
| `train/eval/slope_train_probe.py` | slopes inside training (used only by `run_fix_validation.sh`) |
| `train/eval/terrain_speed_budget.py` | where Terrain.py cruise speed goes |
| `train/eval/terrain_selfcol_video.py` | self-collision video recorder |
| `train/eval/terrain_headless_cam.py` | used only by `terrain_selfcol_video.py` |
| `train/eval/tilted_gravity_feasibility.py` | tilted-gravity feasibility study |

## 3. Other

| file | what it was |
|---|---|
| `watch.sh` | viewer shortcut for old stage results (Stage 1 / 2 checkpoints that are not in this branch) |

## 4. Off the sx -> sw1 -> sw2 -> s70 -> fine-tune path (added 2026-12-04, REPRODUCE_SX_TO_S70)

The robustmaxnew fine-tune suite (`fine_tune/robustmaxnew*.yaml`, `fine_tune/pbt/`, `configs/branches/speed6_robusthope.yaml`,
`tests/test_robustmaxnew.py`, `docs/speed6/robustmaxnew.md`) is step 17 of the path (user 2026-12-04) and is NOT listed.

`train/run_all.py` reproduces S0 -> s70 (-> conv2) without any of these.

| file | what it was |
|---|---|
| `configs/branches/speed6_wheel_m2.yaml` | failed m2 run (0.057 m/s crawl); kept only as a `tests/test_wheel_limit_train.py` fixture |
| `discarded_logs/pipeline_superseded_20261130_s5_s6_GI/` | superseded S6_G / S6_I branch artefacts (not on the path) |
| `logs/robustmaxnew/_discarded/` | fine-tune round 1 stopped 2026-12-04 15:10 for the new pre-check (not on the path; step 17 uses only the winner's lineage) |
| `fine_tune/speedmax.yaml` (checkpoint in `xterra_speed6`), `fine_tune/xt-pbt-resume.service` / `xt-speedmax-resume.service` (other worktrees' folders), `watch.sh` (`xterra_high_speed_challenge`) | refer to files OUTSIDE this folder; off the path (`tests/test_self_contained.py` keeps the path itself clean) |

## Moved 2026-12-06 (user: "the entire code of fine tune goes to fine_tune/, the code not needed goes in discarded")

The fine-tune is now r75 (step 18, `r75/README.md`). Moved to `discarded_files/code/<same path>` (git mv):

| what | why unused |
|---|---|
| everything that was in `fine_tune/` (PBT suite `pbt/`, `pbt_kit/`, `ops/`, robustmaxnew / speedmax configs, launchers, rules, docs, its tests) | the robusthope / speedmax PBT fine-tunes were discarded on 2026-12-05; step 18 is r75 |
| `tests/test_pbt_v2.py`, `test_pbt_env.py`, `test_pbt_resume.py`, `test_pbt_core.py`, `test_pbt_protocol.py`, `test_robustmaxnew.py`, `test_speedmax.py`, `test_run_all_std.py` | test the moved PBT suite / the old std selector |
| `train/branches/select_std.py` | old step-19 selector (PBT hub bounds); step 19 is gated by `r75/eval_r75.py select --with-std` |
| `configs/branches/speed6_robusthope.yaml` | the discarded fine-tune's reference config |
| `train/run_all.py` step 18 PBT code (FT, search, lineage, replay, `--ship 18_finetune`) | saved as `discarded_files/code/train/run_all_pbt_finetune_steps.py` |

| PBT env of the training package (`e2e_env_cfg.py` reward groups / `pbt_env_cfg` / `_PBT_FREEZE_FORCES`, default off; the `E2E-PBT` task registration in `config/dhav1w/__init__.py`) | only the PBT search used them; saved in `discarded_files/code/xterra_loco/mjlab/tasks/velocity/config/dhav1w/pbt_env_cfg_removed.py` (files = branch e75_conv's, which removed the same code) |

## Checked and kept on purpose (not certain they are unused)

- `xterra_loco/rl/__init__.py`, `xterra_loco/tasks/__init__.py`: deprecated import paths (re-export
  `xterra_loco.mjlab.*`); nothing here imports them, but external tools of the organisers' starter may.
- `scripts/train_hs_dhav1w.sh`, `scripts/eval_hs_dhav1w.sh`, `scripts/sim2sim_mujoco_dhav1w.py`,
  `scripts/eval_policy_dhav1w.py`, `scripts/mjlab/play.py`, `scripts/mjlab/eval_speed_sweep.py`: the organisers'
  starter entry points / tools.
- `train/eval/terrain_view_xt2026.py`, `train/eval/slope_view.py`: MuJoCo viewers run by hand to watch a policy.
- `train/eval/fall_diagnosis.py`, `train/eval/track_probe.py`: analysis tools run by hand (the falls / trips table of
  the report comes from `fall_diagnosis.py`).
- `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_*_env_cfg.py`, `xterra_loco/mjlab/terrains/*`: imported when
  the task registry is loaded (every training imports it).
- Every file under `tests/`: run by `pytest tests/`.
