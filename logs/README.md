# logs/

Every log of the training path, and only that path:

S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V -> S5A -> S5P -> S6 -> S7 -> S8 -> SX -> SW1 -> SW2 -> S70 -> S75 -> **FT1**
-> **C75** (`final.pt` = C75 model_1100, chosen automatically, written by `run_all.py --export`). `python train/run_all.py` reproduces it from iteration 0; each stage warm-starts from
the checkpoint in the previous stage's `selected/` folder. Logs of runs that are not on this path are in
`../discarded_logs/` (not tracked by git; their content is in the git history).

## 1. Stage names: current name -> earlier names

Stages were renamed on 2026-12-05 (S5A..S75) and 2026-12-06 (FT1). Folders, config files, run names, TensorBoard tags
and the text inside logged files (train.log, params/*.yaml, evaluation files) use the current names. Binary
TensorBoard event files and a few raw JSON records keep the names they were written with (the "run name" column).

| step | stage | earlier names (informal / folder / run name) | log folder | config | selected checkpoint (used next) |
|---|---|---|---|---|---|
| 0 | S0 | e2e_S0 | `pipeline/S0` | `configs/pipeline.yaml` | model_6000 |
| 1 | S1 | e2e_S1 | `pipeline/S1` | `configs/pipeline.yaml` | model_500 |
| 2 | S2 | e2e_S2 | `pipeline/S2` | `configs/pipeline.yaml` | model_1500 |
| 3 | S3 | e2e_S3 | `pipeline/S3` | `configs/pipeline.yaml` | model_1500 |
| 4 | S4 | e2e_S4 | `pipeline/S4` | `configs/pipeline.yaml` | model_1500 |
| 5 | S4S | e2e_S4S | `pipeline/S4S` | `configs/pipeline.yaml` | model_1000 |
| 6 | S4T | e2e_S4T | `pipeline/S4T` | `configs/pipeline.yaml` | model_1500 |
| 7 | S4V | e2e_S4V | `pipeline/S4V` | `configs/pipeline.yaml` | model_3000 |
| 8 | S5A | A2 / `speed6/08_A2` / branch_speed6_A2 | `speed6/08_S5A` | `configs/branches/S5A.yaml` (was speed6_dash_lane.yaml) | model_399 |
| 9 | S5P | P / `speed6/09_P` / branch_speed6_P | `speed6/09_S5P` | `configs/branches/S5P.yaml` (was speed6_P.yaml) | model_399 |
| 10 | S6 | stage1 / `speed6/10_stage1` / branch_speed6_stage1 | `speed6/10_S6` | `configs/branches/S6.yaml` (was speed6_stage1.yaml) | model_200 |
| 11 | S7 | stage2 / `speed6/11_stage2` / branch_speed6_stage2 | `speed6/11_S7` | `configs/branches/S7.yaml` (was speed6_stage2.yaml) | model_399 |
| 12 | S8 | stage4 / `speed6/12_stage4` / branch_speed6_stage4 | `speed6/12_S8` | `configs/branches/S8.yaml` (was speed6_stage4.yaml) | model_399 |
| 13 | SX | X2, x2_anchor399 / `speed6/13_x2_anchor399` / branch_speed6_x2_anchor399 | `speed6/13_SX` | `configs/branches/SX.yaml` (was speed6_stage5.yaml) | model_399 |
| 14 | SW1 | m4, wheel_m4 / `speed6/14_wheel_m4` / branch_speed6_wheel_m4 | `speed6/14_SW1` | `configs/branches/SW1.yaml` (was speed6_wheel_m4.yaml) | model_300 |
| 15 | SW2 | m5, wheel_m5 / `speed6/15_wheel_m5` / branch_speed6_wheel_m5 | `speed6/15_SW2` | `configs/branches/SW2.yaml` (was speed6_wheel_m5.yaml) | model_300 |
| 16 | S70 | hi7 / `speed6/16_wheel_m5_hi7` / branch_speed6_wheel_m5_hi7 | `speed6/16_S70` | `configs/branches/SW2.yaml`, cap 7.0 | model_299 |
| 17 | S75 | hi75 / `speed6/17_wheel_m5_hi75` / branch_speed6_wheel_m5_hi75 | `speed6/17_S75` | `configs/branches/SW2.yaml`, cap 7.5 | model_300 (sha256 02f40d16...) |
| 18 | **FT1** | GPU3 robustmaxnew7 round 1 member m1, "r01/m1", "seedha_chalan_master" / `submission/seedha_chalan_master/logs/gpu3_r01_m1` / rm7_r01_m1 | `finetune/FT1` | `configs/branches/FT1.yaml` (= speed6_robusthope.yaml of commit 055e690 + the fine_tune block) | model_300 (C75's start) |
| 19 | **C75** | - (new 2026-12-06: action-std convergence of FT1_300, method B; NOT the earlier C75 = method A on E75_399, see section 3) | `convergence/C75` | `configs/branches/FT1.yaml`, cap 7.0, conv2 beta 0.3 | model_1100 = final.pt (chosen automatically among 1000 / 1100 / 1199, `eval/selection.json`) |

Evaluation folders of path checkpoints were renamed the same way: `speed6/eval/S6_m200`, `S7_m399`, `S8_m399`,
`SX_m399`, `S70_m299` (were `stage1_m200`, `stage2_m399`, `stage4_m399`, `x2_m399`, `hi7_m299`).

Wheel plant: S0 -> SX trained on the earlier 40 rad/s wheels (`XT_WHEEL_ERA=w40`, set by `run_all.py`), SW1 onwards on
the organisers' 33-35 rad/s wheels.

## 2. Where each log is

Paths inside logged files are relative to the repository root (they were written on several machines); the
Python environment, conda and cache folders are written as `<env>/`, `<conda>/`, `<cache>/`. Every
`selected/` folder holds the checkpoint used next and the `params/` of the run it came from.

### `pipeline/` - S0 .. S4V (`train/run_pipeline.py`)

| path | contents |
|---|---|
| `pipeline/pipeline.log` | every start, gate, end, selection and user decision of S0 -> S4V, in time order |
| `pipeline/state.json` | the orchestrator's state: per stage its runs, gates, selected checkpoint |
| `pipeline/<stage>/stage_env.json` | every environment variable and the seed the stage ran with |
| `pipeline/<stage>/train.log.gz` | the stage's training console log, every run and restart of the stage in order |
| `pipeline/<stage>/runs/<run>/` | TensorBoard events, `params/{env,agent,deploy}.yaml` (resolved configs) |
| `pipeline/<stage>/gates/<N>/` | the gate at iteration N: export, deploy audit, speed probe, Terrain.py screen (`gate.json`) |
| `pipeline/<stage>/selection/` | the 96-seed run-off of the top gated checkpoints |
| `pipeline/<stage>/selected/model_N.pt` | the checkpoint the next stage started from (+ its `params/`) |
| `pipeline/<stage>/carried_ranges.json` | the domain-randomisation / force ranges frozen for later stages (S4V's are used by every later stage) |

### `speed6/` - S5A .. S75 (`train/branches/launch_speedlane.sh`)

| path | contents |
|---|---|
| `speed6/<NN>_<STAGE>/runs/<run>/` | TensorBoard events, `params/{env,agent,deploy}.yaml` |
| `speed6/<NN>_<STAGE>/selected/model_N.pt` | the checkpoint the next stage started from (+ `params/`) |
| `speed6/<NN>_<STAGE>/train.log` | the training console log |
| `speed6/<STAGE>.train.log` | launcher console logs of SW1, SW2, S70, S75 (as `run_all.py` captured them) |
| `speed6/eval/<STAGE>_m<N>/` | evaluations of path checkpoints (Terrain.py 288 runs, speed probe, torque RMS, same-side wheel contacts; `S4V/gates/<N>/` = gate format) |

### `finetune/` - FT1 (`train/branches/launch_finetune.sh`, `docs/finetune/FT1.md`)

FT1 was trained on the GPU3 machine (2026-12-05 20:26-21:17). The run's own TensorBoard event file and
`params/env.yaml` did not come back from that machine; both are rebuilt here (marked below).

| path | contents |
|---|---|
| `finetune/FT1/train.log` | the training console log (501 iterations, every scalar) |
| `finetune/FT1/runs/2026-12-05_20-26-42_FT1/` | TensorBoard events **rebuilt from train.log** (`train/branches/tb_from_console.py`, every printed scalar at its printed precision) and `params/` |
| `finetune/FT1/selected/model_300.pt` | the selected checkpoint = final.pt's weights (sha256 c0d8c0ef...) |
| `finetune/FT1/selected/params/` | `agent.yaml`, `deploy.yaml`: GPU3's own; `env.yaml`: **regenerated** offline from commit 055e690's code + `configs/branches/FT1.yaml` (identical to today's code except E75 command fields that are 0 / off) |
| `finetune/FT1/gpu3_r01_m1/` | everything else GPU3 recorded: `instruction.json` (scales, seed, parent sha), `work/launch.json` (exact command + environment), `done.json`, `worker.log`, `metrics.json` + `fresh.json` (the search's evaluation of model_300), `eval/` (Terrain.py screens, speed probes at 33/34/35 rad/s, torque RMS, self-contact, wheel-wheel probe, Stage A model_300 vs model_500, gate 300 in `eval/S4V/gates/300`), `eval_m300/`, `out/console.log.gz` |

### `convergence/` - C75 (`train/branches/launch_conv2.sh`, `docs/convergence/ACTION_STD_CONVERGENCE.md`)

Step 4 of `run_all.py`: conv2 method B on FT1_300 (anchor beta 0.3 to FT1_300 scaled by the current std, std geometric
to 0.25 over 1000 iterations then held to 1199, the removed policy noise put into the environment, entropy 0) in
FT1's own environment, seed 42; then the evaluation battery on the start and every candidate and the automatic choice.

| path | contents |
|---|---|
| `convergence/C75/train.log` | the training console log (launcher header line with the start's sha256, then 1200 iterations: `std_schedule_mean`, `act_perturb_sigma`, `anchor` per iteration) |
| `convergence/C75/runs/<ts>_C75/` | TensorBoard events (`Policy/mean_std`, `Policy/std/dim_*`, `Loss/anchor`, `Loss/std_schedule_mean`, `Loss/act_perturb_sigma`, ...) and `params/` |
| `convergence/C75/eval/FT1_300/`, `eval/C75_m1000/`, `eval/C75_m1100/`, `eval/C75_m1199/` | the evaluation battery (`train/branches/eval_ft.py C75 ...`) of the start and of each candidate, same seeds and export flags (cap 7.0) |
| `convergence/C75/eval/selection.json`, `selection.log` | the vetoes of each candidate against FT1_300 and the choice (`train/branches/eval_actionreduction.py select`) |
| `convergence/C75/eval_<tag>.log` | each battery's console log |
| `convergence/C75/selected/model_N.pt` | the chosen checkpoint (+ `params/`) = final.pt's weights after `run_all.py --export` |
| (moved) | the interim final.pt of 16:11 (C75 model_1199, exported on request before the automatic choice) is not on the path: `discarded_logs/c75_b_interim_C75_m1199/` |
| `convergence/C75/export/`, `export_*/` (not tracked) | its export to final.pt / deploy.yaml (clamp vx -1.5..7.0); `export_lat3.5/` = the same with the lateral envelope 3.5 m/s^2 (teleop test) |

### Across the whole path

| path | contents |
|---|---|
| `tensorboard/curriculum/` | **one continuous TensorBoard run from S0 iteration 0 to C75 model_1100 = final.pt (iteration 21 313)**; `Pipeline/stage` = 0 .. 19 in the step order above; each stage cut at the checkpoint the next one started from; `Gate/...` = gates and path evaluations. Rebuilt by `train/branches/tb_sync_final.py`; view with `tensorboard --logdir logs/tensorboard` |
| `eval/` | `EVALUATION.md` (speed, CoT, push recovery, lateral / yaw tracking, payload of final.pt = C75 model_1100) + its evidence files, from C75's evaluation battery (`train/branches/eval_ft.py`), written by `run_all.py --export`; `metrics_FT1_300.json` = the same battery on C75's start |
| `run_all.log` | the `train/run_all.py` invocations of this path (non-dry runs that trained, selected or exported a path stage), in time order; the full history with dry runs and discarded branches is `discarded_logs/run_all_full_history.log` |
| `him_rsl_rl/` (not tracked) | raw training output folders (every checkpoint) on the team PC; `run_all.py` collects from here |
| `_tb_pipe/` (not tracked) | symlinks `tb_sync_final.py` builds; safe to delete |

## 3. Not on the path (`../discarded_logs/`)

| folder | what |
|---|---|
| `c75_path_20261206/` | E75 (edge-case stage on S75_300) and the EARLIER C75 / C75A / C75B (action-std convergence of E75_399, 2026-12-05; not today's C75 in `convergence/C75`): logs, raw runs, their evaluation (`logs/eval`), the earlier S0 -> C75 TensorBoard, and the C75 final.pt / submission files |
| `c75_b_interim_C75_m1199/` | the interim final.pt checkpoint of 2026-12-06 16:11 (C75 model_1199), superseded by the automatic choice (model_1100) |
| `run_all_full_history.log` | every `train/run_all.py` invocation including dry runs and discarded branches (E75, L75, earlier C75 / C75A / C75B) |
| `seedha_chalan_bare_actor_20261206/` | the GPU3 bundle's actor-only final.pt export and its README (superseded by the wrapped FT1 export) |
| `pipeline_superseded_20261130_s5_s6_GI/` | the rejected S5_25 / S6 branches of 2026-11-30 (their adopted configs are test fixtures in `tests/data/superseded_s5_s6_GI/`); their training console logs `S6_G/`, `S6_I/` (were `tests/data/superseded_s5_s6_GI/*/adopted/*.train.log.gz`) |
| the other folders | earlier discarded fine-tunes, action-reduction tests, hardware evaluations and pre-rename TensorBoard copies |
