# Action-std convergence: methods A and B, end to end

This file is the complete record of the team's action-std convergence runs ("conv2", methods **A** and **B**): why they
exist, the exact mechanism in code, every command and environment variable, the start checkpoints with their hashes,
the training trajectories, the evaluation batteries, the results, the decisions, and where every file is. It is written
so that another engineer or agent can re-run any of the four runs and check the result against the numbers here.

**Status on this branch (2026-12-06):** the submitted `final.pt` is **FT1 model_300** (`docs/finetune/FT1.md`,
mean action std **1.82**). The convergence runs in sections 4-5 were made on S75_300 and on E75_399 (2026-12-05); E75
and that earlier C75 (method A) are not on the current training path (their logs are in `discarded_logs/` and in git
history). **Step 19 C75 = method B on FT1_300** is the last stage of `train/run_all.py` (section 9): trained 2026-12-06
13:40-15:43, model_1100 chosen automatically, **final.pt = C75 model_1100 (std 0.25)**. In sections 4-6 "C75" means
the earlier E75-based run.

## 0. Summary

| run | method | start checkpoint | environment | beta | result (576 Terrain.py runs, 10 kg corner payload) | status |
|---|---|---|---|---|---|---|
| `ar_b3_hi75` | A | S75_300 (std 1.874) | S75's own (`SW2.yaml`, cap 7.5) | 3.0 | model_1000: 82 falls (start 76), speed within -0.07 m/s | candidate `sub_metA` |
| `ar_b03_hi75` | B | S75_300 (std 1.874) | S75's own (`SW2.yaml`, cap 7.5) | 0.3 | model_1199: 73 falls (start 76), only checkpoint passing every veto | candidate `sub_metB` |
| `C75A` (= `C75`) | A | E75_399 (std 1.864) | E75's own (`E75.yaml`, cap 7.5) | 3.0 | model_1000: 60 falls (start 68), audit 279/307, 0/72 slope falls | was final.pt 2026-12-06 01:04 -> 12:38 |
| `C75B` | B | E75_399 (std 1.864) | E75's own (`E75.yaml`, cap 7.5) | 0.3 | trained, **not evaluated** with the battery; 10 kg step to 5 m/s: 1.74 m/s (A: 3.35) | not used |

All four: std geometric to **0.25** over 1000 iterations, held to 1200 (every action dimension 0.25 at iteration 1000),
seed 42, 4096 robots, entropy 0, exploration noise moved into the environment. **A and B differ only in the anchor
strength beta.**

## 1. Why

The organisers' guideline (Discord, 2026-11-30): the mean action std in training must be **< 0.3**. Our policies end
the curriculum at 1.6-1.9 (PPO with entropy 0.01; wheel dimensions ~4.0). The first attempt (v1, 2026-11-30,
`branch_conv_final`: anchor scaled by the REFERENCE std, beta 0.1, std 1.58 -> 0.25 over 500 it, 1000 it) went from 9
to **82/288** falls on Terrain.py. Diagnosis (measured, `docs/handover/e2e_live/STD_CONVERGENCE.md`):

1. The exploration noise was itself the robustness training (every 20 ms the sampled action kicks the joint targets by
   ~0.14-0.24 rad and the wheel targets by ~16 rad/s). Remove it and PPO re-optimises the mean for a calmer world.
2. The KL anchor divided the mean gap by the reference std (1.58), while PPO's pull on the mean scales ~1/sigma^2 of
   the CURRENT std: at std 0.25 the anchor became ~40x weaker and the mean drifted (anchor loss rising; collapse late,
   during the hold).

conv2 fixes both: the anchor is scaled by the current std, and the removed policy noise is put back into the
environment as an action perturbation. Earlier conv2 evidence: on SX (`14_x2_std`, 700 + 300 it) 6/288 vs 5/288
falls; on SW2_300 (`conv2_m1199`, other PC) 5/288 vs 11/288.

## 2. Mechanism (code in this repository; unchanged since commit fed0aa1, 2026-12-04, i.e. exactly what ran)

All of it is in `xterra_loco/mjlab/rl/anchored_ppo.py` (class `AnchoredPPO`, selected by
`xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` whenever `XT_ANCHOR_BETA > 0`), switched on by environment
variables that `train/branches/launch_conv2.sh` sets.

| variable | value in conv2 | effect (code) |
|---|---|---|
| `XT_ANCHOR_BETA` | **3.0 (A) / 0.3 (B)** | loss = PPO loss + beta x anchor (`_INSERT`, inserted after rsl_rl's loss line in `PPO.update`) |
| `XT_ANCHOR_CKPT` | the start checkpoint itself | frozen reference actor (`_build_ref`) |
| `XT_ANCHOR_SCALE` | `current` | anchor = mean over batch and actions of `((mu - mu_ref) / sigma_current)^2` (`_anchor_loss`, sigma clamped >= 1e-3, detached) |
| `XT_ANCHOR_CMD_MAX` | **unset** | anchor at every command (if set, only where the newest forward command <= value) |
| `XT_STD_ANNEAL` | `0.25,1000` | every std entry set to `s0 * (0.25 / s0) ** min(k / 1000, 1)` (geometric from its first-update value s0, then held), `requires_grad=False` (`_std_schedule_step`); entries already below 0.25 are left alone |
| `XT_STD_TIMING` | `after` | the std is stepped at the END of `update()`, so each rollout is sampled with the std the next update uses (`update`) |
| `XT_ACT_PERTURB` | `1.0` | the environment receives `action + N(0, (k * sqrt(s0^2 - s^2))^2)` per dimension; PPO stores the policy's own sample and log-prob (`act`, `_update_perturb_sigma`) |
| `XT_ENTROPY_COEF` | `0.0` | entropy bonus off (`rl_cfg.py`, default 0.01) |

Unchanged PPO settings (`rl_cfg.py` `_PPO_CFG`): learning rate 1e-3 adaptive (desired KL 0.01), 5 epochs, 8
mini-batches, clip 0.2, gamma 0.99, lambda 0.95, value-loss coefficient 1.0 (clipped), max grad norm 1.0; left/right
mirror-symmetry data augmentation (Mittal et al. 2024; runner `Dhav1wSymmetryRunner`); actor MLP 360-512-256-128-16 ELU, critic 418-512-256-128-1 ELU
(+4 payload inputs, training only); 24 steps per environment per iteration; `num_envs 4096`; warm start loads actor
**and** critic plus the curriculum and terrain levels (`XT_CARRY_CURRICULUM=1`), the optimizer and iteration counter
restart.

Logged per iteration (console and TensorBoard): `Policy/mean_std` (= the schedule), `Loss/anchor`, and the console
lines `mean std_schedule_mean loss` and `mean act_perturb_sigma loss` (the environment noise, rising from 0.12 to 1.84).

The launcher (`train/branches/launch_conv2.sh`, verbatim settings):

```bash
# usage: train/branches/launch_conv2.sh <run> <start_ckpt> <config.yaml> <task> <cap> <carried.json> [anneal=1000] [iters=1200] [beta=0.3] [perturb=1.0]
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XT_E2E_CONFIG=<config.yaml> XT_CARRY_CURRICULUM=1 XT_E2E_CAP=<cap> XT_E2E_CARRIED=<carried.json>
export XT_ANCHOR_BETA=<beta> XT_ANCHOR_CKPT=<start_ckpt> XT_ANCHOR_SCALE=current
export XT_ENTROPY_COEF=0.0 XT_STD_ANNEAL=0.25,<anneal> XT_STD_TIMING=after XT_ACT_PERTURB=<perturb>
python scripts/mjlab/train.py --task <task> --num_envs 4096 --device cuda:0 --max_iterations <iters> \
  --experiment_name mjlab/dhav1w/e2e --run_name <run> --logger tensorboard --headless --seed 42 --warm_start <start_ckpt>
```

The launcher does NOT unset `XT_ANCHOR_CMD_MAX` or `XT_WHEEL_ERA`; always launch from a clean shell
(`unset XT_ANCHOR_CMD_MAX XT_WHEEL_ERA`), so the anchor applies at every command and the wheels are the organisers'
35 rad/s (`w35`, the default). It refuses to start a run whose name already exists under
`logs/him_rsl_rl/mjlab/e2e/dhav1w/`.

## 3. Prerequisites

- Environment: `conda activate dhav` (Python 3.12, mjlab 1.5.3, mujoco-warp 3.10.0.3, warp-lang 1.15.0, rsl-rl-lib
  5.4.0, torch with CUDA; `pip install -e . && pip install -r requirements.txt`). Run from the repository root.
- GPU: one CUDA GPU with ~10 GB free per run. Wall time: ~49 min per run alone on the team PC (RTX, 23 GB), ~1 h 47 min
  each when two run at once. The C75A/C75B parallel start (22:15) lost C75A after 4 iterations; run one at a time
  unless the GPU clearly has room.
- CPU for the evaluation battery: 12 workers; never more than ~14 simulation workers on the machine in total.
- Start checkpoints (sha256 checked by `sha256sum`):

| checkpoint | path | sha256 | mean std |
|---|---|---|---|
| S75_300 | `logs/speed6/17_S75/selected/model_300.pt` (tracked) | `02f40d16d3cc564e8fdccd54ec0dd5d3ec5d514768eb94240a00205d32dda133` | 1.874 |
| E75_399 | git `dcaa12d:logs/speed6/18_E75/selected/model_399.pt`; on the team PC `discarded_logs/c75_path_20261206/logs/speed6/18_E75/selected/model_399.pt` | `55da373f5c825d2ac26ca95f2e80052182da80274fbffda381368a5fbb89f8dd` | 1.864 |

  To restore E75 (checkpoint, params, console log, events) into the working tree:
  `git checkout dcaa12d -- logs/speed6/18_E75` (the exporter needs the `params/` folder next to the checkpoint).
  To re-train E75 instead (400 it, ~35 min):

  ```bash
  unset XT_ANCHOR_CMD_MAX; XT_WHEEL_ERA=w35 bash train/branches/launch_speedlane.sh E75 configs/branches/E75.yaml \
    logs/speed6/17_S75/selected/model_300.pt 0.35 "" 400 7.5 logs/speed6/17_S75/selected/model_300.pt
  # then copy model_399.pt + params/ of logs/him_rsl_rl/mjlab/e2e/dhav1w/<ts>_E75/ to logs/speed6/18_E75/selected/
  ```

## 4. Experiment 1: methods A and B on S75_300 (2026-12-05 14:01-16:54)

Question (user): which method keeps S75's robustness and speed at std 0.25. Not on the curriculum; nothing exported to
the root.

### 4.1 Runs

Both arms started 14:01 in parallel on the team GPU (1 h 47 min each). Start frozen as a copy of S75_300
(`logs/actionreduction/start/hi75_300.pt`, same sha256), environment = S75's own: config `configs/branches/SW2.yaml`
(at the time named `speed6_wheel_m5.yaml`; identical data), task `xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V`, cap 7.5,
carried ranges `logs/pipeline/S4V/carried_ranges.json`, 35 rad/s wheels sampled in [33, 35] per robot.

```bash
unset XT_ANCHOR_CMD_MAX XT_WHEEL_ERA
# method A
bash train/branches/launch_conv2.sh ar_b3_S75 logs/speed6/17_S75/selected/model_300.pt configs/branches/SW2.yaml \
  xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V 7.5 logs/pipeline/S4V/carried_ranges.json 1000 1200 3.0 1.0 > ar_b3_S75.train.log 2>&1
# method B
bash train/branches/launch_conv2.sh ar_b03_S75 logs/speed6/17_S75/selected/model_300.pt configs/branches/SW2.yaml \
  xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V 7.5 logs/pipeline/S4V/carried_ranges.json 1000 1200 0.3 1.0 > ar_b03_S75.train.log 2>&1
```

(The original runs were launched through `launch_actionreduction.sh <b3|b03>` (not in this repository), commit 0369665 on
branch `final_submission`, which froze the start copy, checked its sha256 and called exactly the line above; run names
then `ar_b3_hi75` / `ar_b03_hi75`.)

### 4.2 Training trajectories (from the console logs)

| it | std | anchor A | anchor B | reward A | reward B | episode length A / B |
|---|---|---|---|---|---|---|
| 0 | 1.870 | 0.0051 | 0.0057 | 1.3 | 1.3 | 13 / 13 (fresh reset) |
| 100 | 1.510 | 0.0045 | 0.0252 | 92.1 | 94.6 | 831 / 837 |
| 250 | 1.090 | 0.0043 | 0.0310 | 95.8 | 88.5 | 827 / 827 |
| 500 | 0.650 | 0.0054 | 0.0435 | 82.8 | 89.7 | 827 / 802 |
| 750 | 0.400 | 0.0050 | 0.0554 | 90.4 | 87.0 | 832 / 824 |
| 900 | 0.300 | 0.0049 | 0.0638 | 91.1 | 88.7 | 861 / 823 |
| 1000 | **0.250** | 0.0065 | 0.0750 | 88.3 | 93.1 | 824 / 836 |
| 1199 | 0.250 | 0.0060 | 0.0579 | 102.2 | 88.2 | 860 / 784 |

Environment noise sigma (`act_perturb_sigma`, mean over dimensions): 0.12 (it 0) -> 1.74 (500) -> 1.85 (1000, held).
**Signature: method A's anchor loss stays flat (~0.005); method B's grows ~12x (to 0.075 at it 1000)**, i.e. B lets
the mean move away from the start policy, A keeps it (A behaves as on-policy distillation of the start into a std-0.25
student).

### 4.3 Evaluation battery

`train/branches/eval_actionreduction.py` (same seeds for every checkpoint; each step skipped if its output exists):
1. export with the submission flags (`--vx-max 7.5 --lat-acc 2.943 --heading-hold 2.0 --wheel-lock --lock-cmd-eps
   0.05 --lock-w-eps 8.0 --lock-brake-k 0.0`);
2. Terrain.py broad screen, 96 seeds from 200 x 3 scenarios (cruise55, stopgo, steer4) = 288 runs, plus 288 fresh
   runs from seed 300; every run 10 kg at a corner, random per-wheel friction;
3. flat speed probe, commands 5.5-7.5 m/s at 0 / 10 kg (ramped command, mean over 5-12 s);
4. deploy audit (`scripts/deploy_audit.py`, 307 checks incl. CoT, 250 N pushes / kicks, lateral and yaw tracking);
5. slope battery 15 / 20 / 25 deg (72 runs);
6. 24 s torque RMS at 6.5 / 7.0 / 7.5 m/s, 0 / 10 kg;
7. organiser starter evaluator (`scripts/eval_policy_dhav1w.py`): step commands 3.0-7.5 m/s from standstill, 0 / 10 kg.

```bash
D=logs/convergence_repro/S75          # any folder; the original was logs/actionreduction/eval
for t in "start logs/speed6/17_S75/selected/model_300.pt" "b3_m1000 <ar_b3 run>/model_1000.pt" \
         "b3_m1199 <ar_b3 run>/model_1199.pt" "b03_m1000 <ar_b03 run>/model_1000.pt" "b03_m1199 <ar_b03 run>/model_1199.pt"; do
  python train/branches/eval_actionreduction.py --eval-dir $D eval $t --workers 12    # one after another
done
python train/branches/eval_actionreduction.py --eval-dir $D select --start start --cands b3_m1000 b3_m1199 b03_m1000 b03_m1199
```

(A run's checkpoints are in `logs/him_rsl_rl/mjlab/e2e/dhav1w/<timestamp>_<run>/`; the exporter reads `params/` next
to the checkpoint.) Selection rule (`eval_actionreduction.vetoes` / `choose`, `LIMITS`): std < 0.3; falls (screen +
fresh) <= start + 2; every speed-probe cell >= start - 0.10 m/s and their mean change >= -0.05; Terrain.py
per-scenario speed >= start - 0.15; audit passes >= start - 3 with no new audit falls or self-contacts; slope falls <=
start; worst 5 s thigh RMS <= start + 0.5 N.m; organiser cells >= start - 0.15 and no 10 kg cell < 0.8 x start. Among
passers, one strictly better than the start first, else the closest to the start.

### 4.4 Results

| | S75_300 (start) | A b3_m1000 | A b3_m1199 | B b03_m1000 | B b03_m1199 |
|---|---|---|---|---|---|
| mean action std | 1.874 | 0.250 | 0.250 | 0.250 | 0.250 |
| Terrain.py falls screen + fresh (576) | 36 + 40 = 76 | 46 + 36 = 82 | 48 + 40 = 88 | 49 + 42 = 91 | **42 + 31 = 73** |
| obstacle speed cruise55 / steer4 / stopgo | 3.20 / 4.10 / 2.24 | 3.24 / 4.08 / 2.23 | 3.20 / 4.10 / 2.22 | 3.15 / 4.11 / 2.22 | 3.30 / 4.11 / 2.26 |
| deploy audit / 307 | 275 | 276 | 277 | 273 | 274 |
| slope falls | 0/72 | 0/72 | 0/72 | 0/72 | 0/72 |
| worst 5 s thigh RMS N.m | 28.38 | 28.32 | 28.26 | 28.27 | 28.54 |
| probe 0 kg @ 6.0 / 7.0 / 7.5 | 6.29 / 6.73 / 6.85 | 6.27 / 6.72 / 6.85 | 6.29 / 6.73 / 6.84 | 6.26 / 6.70 / 6.80 | 6.25 / 6.71 / 6.82 |
| probe 10 kg @ 6.0 / 7.0 / 7.5 | 5.83 / 5.91 / 4.82 | 5.81 / 5.85 / 4.79 | 5.83 / 5.93 / 4.84 | 5.81 / 5.83 / 4.68 | 5.81 / 5.86 / 4.94 |
| organiser 0 kg @ 7.0 / 10 kg @ 6.5 | 6.71 / 5.81 | 6.72 / 5.80 | 6.73 / 5.82 | 6.67 / 5.80 | 6.69 / 5.83 |
| vetoes | - | falls 82 > 78 | falls 88 > 78 | falls; 10 kg @ 7.5 -0.15 | **none (chosen)** |

Hardware-readiness suite (462 scenarios, `hw_readiness_eval.py` (not in this repository) from branch
`feat/hw-readiness-eval-viewer`; files `discarded_logs/hw_eval_20261205/` on the team PC): every policy SAFETY_FAIL;
passed / warned / failed scenarios S75 140 / 313 / 6, A b3_m1000 146 / 305 / 8 (7 self-collision episodes, 7 falls),
B b03_m1199 145 / 301 / 13 (19 self-collision episodes, 12 falls; adds 25 deg downhill-braking falls with trunk-thigh
impacts). A is the closest to the start there.

Reading: fall counts over 576 runs have a standard deviation of ~8, so 73-91 vs 76 is mostly noise; speed is kept by
both methods (all cells within 0.15 m/s). The automatic rule chose **B b03_m1199**; the hardware suite favoured **A
b3_m1000**. Exported candidates (commit 0369665, branch `final_submission`): `sub_metA/` = A b3_m1000 (weights
sha256 `770a7757411f72bc127ccaa52390dac9327a4734b49a0323aa99608d8d8d30df`, final.pt `4fe26bf1...`) and `sub_metB/` = B
b03_m1199 (weights `da85bc3e04b19e7587de12ac6754256075fa7f319b76a68562351c49217f7ff9`, final.pt `ee33f24d...`), each
with a model card.

## 5. Experiment 2: methods A and B on E75_399 (2026-12-05 22:15 - 23:55)

E75 (S75_300 + exact +20 ms sensor delay on half the robots, extra self-clearance pairs, 3D slopes <= 25 deg, fast
multi-directional box / slope lanes; 400 it, KL anchor 0.35 to S75_300; `docs/speed6/REPRODUCE_SX_TO_C75.md` 4B) was
the stage the user chose to converge. Both arms in E75's own environment: config `configs/branches/E75.yaml`, task
`xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V`, cap 7.5, carried ranges `logs/pipeline/S4V/carried_ranges.json`.

### 5.1 Runs

```bash
unset XT_ANCHOR_CMD_MAX XT_WHEEL_ERA
# method A (logged as C75A, renamed C75)
bash train/branches/launch_conv2.sh C75A logs/speed6/18_E75/selected/model_399.pt configs/branches/E75.yaml \
  xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V 7.5 logs/pipeline/S4V/carried_ranges.json 1000 1200 3.0 1.0 > logs/speed6/C75A.train.log 2>&1
# method B
bash train/branches/launch_conv2.sh C75B logs/speed6/18_E75/selected/model_399.pt configs/branches/E75.yaml \
  xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V 7.5 logs/pipeline/S4V/carried_ranges.json 1000 1200 0.3 1.0 > logs/speed6/C75B.train.log 2>&1
```

Timeline (`logs/run_all.log`): both launched 22:15:08 by `run_all.py`. C75A stopped after 4 iterations (parallel start
on one GPU; its 4-iteration log is `discarded_logs/C75A_aborted_parallel_start_20261205/`). C75B ran 22:15-23:05
(49 min 46 s). C75A was restarted alone at 23:06 (run `2026-12-05_23-06-25_C75A`, 48 min 33 s); the relaunch is not
in run_all.log, but its log shows the same warm start (E75_399), seed 42, std schedule, environment noise and an anchor
loss at the beta-3.0 level. It was renamed C75 (run `2026-12-05_23-06-25_C75`) and its model_1000 collected.

### 5.2 Training trajectories

| it | std | anchor A | anchor B | reward A | reward B | fell_over A / B | self_collision A / B |
|---|---|---|---|---|---|---|---|
| 0 | 1.860 | 0.0082 | 0.0099 | 1.3 | 1.3 | 0 / 0 | 0.13 / 0.13 |
| 100 | 1.500 | 0.0045 | 0.0308 | 96.9 | 98.2 | 0 / 0 | 0.58 / 0.48 |
| 250 | 1.090 | 0.0042 | 0.0378 | 92.7 | 99.2 | 0 / 0 | 0.79 / 0.29 |
| 500 | 0.650 | 0.0039 | 0.0438 | 88.6 | 90.5 | 0.04 / 0 | 0.71 / 0.54 |
| 750 | 0.400 | 0.0067 | 0.0587 | 90.3 | 89.9 | 0 / 0 | 0.96 / 0.88 |
| 900 | 0.300 | 0.0072 | 0.0713 | 84.4 | 91.8 | 0 / 0 | 0.79 / 0.70 |
| 1000 | **0.250** | 0.0074 | 0.0873 | 100.2 | 90.2 | 0 / 0 | 0.88 / 1.13 |
| 1199 | 0.250 | 0.0053 | 0.0699 | 82.1 | 86.8 | 0.08 / 0 | 0.79 / 0.54 |

(Termination columns = terminations per logged episode batch, as rsl_rl prints them.) Environment noise sigma: 0.12 ->
1.73 (it 500) -> 1.84 (1000, held). Same signature as experiment 1: A's anchor flat, B's anchor ~10x higher.

### 5.3 Evaluation (method A only) and export

The battery of section 4.3 plus the Terrain.py screen with every sensor reading one control tick (+20 ms) late
(`XT_OBS_DELAY_TICKS=1`, 288 runs from seed 200), via `train/branches/eval_c75.py`:

```bash
# eval_c75.py writes to logs/speed6/19_C75/eval/<tag>/ (eval_actionreduction.EVAL_DIR)
python train/branches/eval_c75.py C75_m1000 logs/speed6/19_C75/selected/model_1000.pt --workers 12
python train/branches/eval_c75.py E75_399 logs/speed6/18_E75/selected/model_399.pt --workers 12
```

| | E75_399 (start) | C75 = A model_1000 |
|---|---|---|
| mean action std | 1.864 | **0.250** |
| Terrain.py falls screen + fresh (576) | 39 + 29 = 68 | 35 + 25 = 60 |
| +20 ms delayed screen (288) | 122 | 123 |
| obstacle speed cruise55 / steer4 / stopgo | 2.43 / 3.63 / 1.81 | 2.41 / 3.63 / 1.84 |
| deploy audit / 307 | 280 | 279 |
| slope falls | 0/72 | 0/72 |
| worst 5 s thigh RMS N.m | 29.15 | 29.04 |
| probe 0 kg @ 6.5 / 7.0 / 7.5 | 6.82 / 6.96 / 7.02 | 6.80 / 6.94 / 7.03 |
| probe 10 kg @ 6.5 / 7.0 / 7.5 | 6.10 / 5.96 / 5.00 | 6.10 / 5.98 / 5.04 |
| organiser 0 kg @ 7.0 / 10 kg @ 6.5 / 10 kg @ 5.0 | 6.94 / 5.55 / 3.64 | 6.94 / 5.52 / 3.35 |

C75B (method B) was not put through the battery. Measured afterwards (`docs/handover`, final_submission branch,
ROBUST_NO_SPEED_LOSS_PLAN.md): 10 kg instant step command to 5 m/s, mean speed S75 5.42, E75 3.64, C75A 3.35,
**C75B 1.74** m/s; the hardware suite adds a downhill-braking failure (ACT_13) for C75B. Its checkpoints: model_1000
sha256 `5e7cb3b6b64f1e53a6388e019779408915598fd902b0b5e9f640feb9785af0fa`, model_1199
`275d4225f375aad93a0e7995461799b6b31fb3e423e5d5a08d759941a1e27540`.

Export of C75 (what `run_all.py --export` ran at 01:04 on 2026-12-06):

```bash
python scripts/export_deploy.py logs/speed6/19_C75/selected/model_1000.pt --out logs/speed6/19_C75/export \
  --lat-acc 2.943 --vx-max 7.5 --heading-hold 2.0 --wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0
python runners/policy.py logs/speed6/19_C75/export/final.pt
python scripts/export_final.py --check logs/speed6/19_C75/export/final.pt
```

C75 model_1000 sha256 `2afa778e678ff632ed7a7ff02877beaa65c7c0f51f210611676bfeae9254fe07`; its final.pt sha256
`6be2a98cb75469e25464fb697641455b03b429e7288bb1f1f3815a2b91f1cf2a`.

## 6. Decisions (in order)

1. 2026-12-05 16:54: experiment 1 finished; rule chose B (b03_m1199), the hardware suite favoured A (b3_m1000).
2. 18:50 (user): both kept as submission candidates `sub_metA` / `sub_metB`.
3. 22:15: both methods launched on E75_399 (C75A / C75B).
4. 22:50 (commit 83f8db1): final.pt = method A on S75_300 (sub_metA behaviour, model_1000).
5. 2026-12-06 01:04-01:17 (commit dcaa12d): final.pt = **C75 = method A on E75_399, model_1000**; the curriculum was
   S0 -> ... -> S75 -> E75 -> C75.
6. 2026-12-06 ~12:30 (user): the path became S0 -> ... -> S75 -> FT1 (GPU3 fine-tune); E75 and C75 moved to
   `discarded_logs/`; final.pt = FT1 model_300 (std 1.82, no convergence stage yet).

Why A over B for C75: in both experiments A kept the start policy's behaviour most closely (flat anchor loss, speed and
audit within noise, closest on the hardware suite); B moved the mean further (anchor x10) and showed the worst 10 kg
step stall (1.74 m/s). B's only advantage, 73 vs 76 falls on S75_300, is inside the fall-count noise.

## 7. How to check a reproduction

Bit-identical results are not expected (GPU nondeterminism). A correct re-run shows:
- `Policy/mean_std` exactly 0.25 from iteration 1000 on (every dimension, `std min/med/max` 0.25 / 0.25 / 0.25);
- `act_perturb_sigma` 0.12 at it 0 -> ~1.74 at 500 -> ~1.84-1.85 from 1000;
- anchor loss: A flat at 0.004-0.008; B rising to 0.06-0.09 by iteration 1000;
- reward 80-105 and episode length 780-900 after the first ~50 iterations (the warm start resets every robot, so
  iteration 0 shows reward ~1.3 and episode length 13);
- battery within noise of section 4.4 / 5.3: falls within ~2 SD (+-16 of 576), speed cells within +-0.1 m/s, audit
  within +-3.

## 8. Where every file is

| what | location |
|---|---|
| code (anchor, schedule, perturbation) | `xterra_loco/mjlab/rl/anchored_ppo.py`, `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` |
| launcher | `train/branches/launch_conv2.sh` |
| batteries | `train/branches/eval_actionreduction.py` (`--eval-dir`), `train/branches/eval_c75.py` |
| tests | `tests/test_convergence_v2.py` (anchor scales, perturbation keeps the total variance, defaults off), `tests/test_actionreduction_select.py` (vetoes / choice) |
| design history | `docs/handover/e2e_live/STD_CONVERGENCE.md` (v1 failure, diagnosis, conv2 design) |
| experiment 1 logs, eval, selection, candidates | git `0369665` (branch `final_submission`): `logs/actionreduction/` (README, `ar_b3_hi75.train.log`, `ar_b03_hi75.train.log`, `eval/<tag>/`, `eval/selection.json`), `sub_metA/`, `sub_metB/` (final.pt, final_weights.pt, deploy.yaml, agent.yaml, MODEL_CARD.md), `logs/hw_eval_20261205/`. Read with `git show 0369665:<path>` or `git checkout 0369665 -- <path>` |
| experiment 1 run folders (every 100th checkpoint, events, params) | team PC only: `discarded_logs/actionreduction_on_hi75_20261205/him_rsl_rl/2026-12-05_14-0{1-26_ar_b3,1-27_ar_b03}_hi75/` |
| E75 + C75 (method A): run, model_1000, params, console log, battery | git `dcaa12d` (ancestor of this branch): `logs/speed6/18_E75/`, `logs/speed6/19_C75/` (`eval/C75_m1000`, `eval/E75_399`), `logs/eval/EVALUATION.md`, `submission/` (C75 final.pt); team PC: `discarded_logs/c75_path_20261206/` |
| C75B (method B) run folder and console log | team PC only: `discarded_logs/c75_path_20261206/logs/him_rsl_rl/mjlab/e2e/dhav1w/2026-12-05_22-15-11_C75B/` (model_0 .. model_1199 every 100, events, params), `discarded_logs/c75_path_20261206/logs/speed6/C75B.train.log` |
| S0 -> C75 TensorBoard run (C75 = stage 19) | git `dcaa12d:logs/tensorboard/curriculum/`; team PC `discarded_logs/c75_path_20261206/logs/tensorboard_S0_to_C75/` |

## 9. Step 19 C75: method B on FT1_300 (the training path's last stage; trained and selected 2026-12-06)

User 2026-12-06: the convergence stage of the path is **method B** on FT1's selected checkpoint, named **C75** (the
name of the earlier method-A run on E75_399 is reused; that run is only in `discarded_logs/` and git `dcaa12d`), its
checkpoint **chosen automatically**.

### 9.1 What runs (`python train/run_all.py`, step 4, `run_all.CONV`, `run_all.step_convergence`)

1. Training, once every FT stage is selected (skipped if `logs/him_rsl_rl/mjlab/e2e/dhav1w/*_C75/model_1199.pt` exists):

   ```bash
   bash train/branches/launch_conv2.sh C75 logs/finetune/FT1/selected/model_300.pt configs/branches/FT1.yaml \
     xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT 7 logs/pipeline/S4V/carried_ranges.json 1000 1200 0.3 1 42 \
     >> logs/convergence/C75.train.log 2>&1
   ```

   = section 2's mechanism with beta **0.3**, in FT1's own environment (task E2E-PBT: the `fine_tune` block's G1 x1.4
   reward scales, forces frozen at S4V's carried ranges, wheels 33-35 rad/s weighted toward 35), cap 7.0, 4096 robots,
   seed 42. Start = anchor = FT1_300 (sha256 `c0d8c0eff1c52357...`, mean std 1.815; per dimension hip / thigh / calf
   0.89-1.18, wheels 4.0, the std cap). The launcher now scrubs every other `XT_*` switch itself (as
   `launch_finetune.sh` does: no `XT_ANCHOR_CMD_MAX`, `XT_WHEEL_ERA` unset = w35), takes the seed as its 11th argument,
   prints a header line with the start checkpoint's sha256, and `run_all.py` passes its own Python as `XT_PYTHON`.
2. The evaluation battery (`train/branches/eval_ft.py C75 <tag> <ckpt> --cap 7.0 --workers 12`, section 4.3's battery
   + the +20 ms delayed screen) on the start `FT1_300` and on the candidates `C75_m1000`, `C75_m1100`, `C75_m1199`
   (every one at std 0.25) -> `logs/convergence/C75/eval/<tag>/`. About 45-60 min of CPU each.
3. The automatic choice: `train/branches/eval_actionreduction.py --eval-dir logs/convergence/C75/eval select --start
   FT1_300 --cands C75_m1000 C75_m1100 C75_m1199` (section 4.3's vetoes and rule; `eval/selection.json`). **No
   candidate passes -> the step stops**: nothing is collected, nothing exported, final.pt stays FT1; the vetoes in
   selection.json say why. Rerunning `run_all.py` re-runs only the choice (training and batteries are skipped).
4. The chosen checkpoint + `params/`, the run's event file and the console log are collected into
   `logs/convergence/C75/{selected, runs, train.log}`.
5. `python train/run_all.py --export`: `logs/eval/EVALUATION.md` from C75's battery (start column = FT1_300), export
   with the submission flags (clamp vx -1.5..7.0, lateral 2.943, heading hold 2.0, wheel lock) -> `final.pt`,
   `deploy.yaml`, `submission/`. `--export --export-stage FT1` exports FT1 instead.
6. `train/branches/tb_sync_final.py`: the continuous TensorBoard run S0 -> ... -> FT1 (cut at model_300) -> C75 (stage
   19, cut at the chosen checkpoint), now with `Loss/anchor`, `Loss/std_schedule_mean`, `Loss/act_perturb_sigma`,
   `Policy/std_min`, `Policy/std_max` on every stage that logged them.

Cost: ~50 min GPU (A4000 / RTX, alone on the GPU) + 4 batteries (~3-4 h CPU, 12 workers).

### 9.2 What to expect (method B signature, section 7)

`Policy/mean_std` 1.815 at it 0 -> 0.25 from it 1000 (`Policy/std_max` 4.0 -> 0.25); `act_perturb_sigma` 1.79 in the
hold (FT1's start std is slightly lower than S75's, so ~1.79, not 1.84); anchor loss rising from ~0.007 to 0.06-0.09
by it 1000 (method B lets the mean move; method A stays at ~0.005). Smoke run 2026-12-06 13:35 (4 iterations, anneal 2,
same launcher, environment and start; deleted afterwards): warm start actor + critic, the 40 `[XT_PBT_SCALES]` lines
and the frozen forces printed, `AnchoredPPO: beta=0.3 reference=.../FT1/selected/model_300.pt`, std 1.815 -> 0.64 ->
0.25, `act_perturb_sigma` 1.68 -> 1.79, every curve above in the event file.

Risk to know before running: the veto rule allows at most start + 2 falls over 576 Terrain.py runs, while the fall
count's own noise is ~+-5-8 (section 4.4). On S75_300 only one of four method-B/A checkpoints passed it. The step may
therefore stop with no candidate; the decision is then the user's (e.g. a longer anneal, or method A).

### 9.3 Results (2026-12-06)

Training: run `2026-12-06_13-40-19_C75`, 13:40-15:43 (2 h 03 min on the A4000), seed 42. Trajectory as expected for
method B: std 1.815 -> 0.25 (it 1000), environment noise 0.12 -> 1.79, anchor loss 0.007 -> 0.071 (it 1000) -> 0.057
(it 1199), fell_over 0-0.04 per batch throughout. Console: `logs/convergence/C75/train.log`; events:
`logs/convergence/C75/runs/`; the continuous TensorBoard run: stage 19, iterations 20 213-21 313.

Battery (`logs/convergence/C75/eval/`, same seeds for all; Terrain.py 288 + 288 runs, 10 kg corner):

| | FT1_300 (start) | C75_m1000 | **C75_m1100** | C75_m1199 |
|---|---|---|---|---|
| std | 1.815 | 0.25 | **0.25** | 0.25 |
| Terrain.py falls / 576 | 36 | 38 | **30** | 28 |
| +20 ms delayed screen / 288 | 110 | 96 | **100** | not run (interrupted by a reboot at 18:15; not a veto, not needed) |
| deploy audit / 307 | 275 | 273 | **277** | see metrics.json |
| slopes / 72 | 0 | 0 | **0** | 0 |
| organiser 10 kg step to 5 m/s | 4.56 | 4.40 (veto) | **4.48** | 4.27 (veto) |
| vetoes | - | 1 | **none, strictly better** | 1 |

Choice (`eval/selection.json`, 18:15): **model_1100**, the only candidate passing every veto. Exported by
`run_all.py --export` (18:19) -> final.pt sha256 c4ea14d6... (a175da88... after its TorchScript debug source ranges,
which held the exporting machine's file paths, were removed; outputs identical), weights 4a175c2c...; `logs/eval/EVALUATION.md` written
from this battery. model_1199 was exported earlier as an interim final.pt on request (`discarded_logs/c75_b_interim_C75_m1199/`, not tracked,
commit 7884721) before the choice existed.

Fix found on the way: `run_all.eval_ft` treated a battery as done once `metrics.json` existed, but that file is written
before the +20 ms screen; it now also requires `falls_lat20` (a reboot during that screen no longer skips it).

### 9.4 Files

| what | where |
|---|---|
| stage settings | `train/run_all.py` `CONV` |
| launcher | `train/branches/launch_conv2.sh` |
| battery / choice | `train/branches/eval_ft.py` (`stage_root`: C75 -> `logs/convergence/C75`), `train/branches/eval_actionreduction.py` (`vetoes`, `choose`, `select`) |
| TensorBoard | `train/branches/tb_sync_final.py` (`CHAIN` ... FT1, C75; `CONV_TAGS`) |
| tests | `tests/test_convergence_c75.py` (settings, launcher, folders, the run_all wiring end to end with the GPU / CPU work replaced, gitignore), `tests/test_finetune_stage.py` (continuous TensorBoard through FT1, and C75 once selected) |
| logs | `logs/convergence/C75/` (layout in `logs/README.md`) |
