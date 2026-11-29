# train/

`run_pipeline.py` trains the policy from iteration 0 to `final.pt`; `configs/pipeline.yaml` holds every setting.
The environment, reward, curriculum and DR code stays in the organisers' package (moving it would break their
documented paths):

| what | where |
|---|---|
| stage tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0..S6` | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` |
| reward / event / curriculum terms (incl. CG bound, fall penalty, latency, wide kernel) | `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` |
| ADR (Akkaya et al. 2019, relative scoring), sensor delay | `xterra_loco/mjlab/tasks/velocity/mdp/adr.py` |
| forces anywhere (one disturbance per event) | `xterra_loco/mjlab/tasks/velocity/mdp/forces.py` |
| official leg curve, flipped braking | `xterra_loco/actuator_curves.py`, `xterra_loco/mjlab/assets/dhav1w/xt_curve_actuator.py` |
| robot constants (single source of truth) | `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` |
| PPO, symmetry, KL anchor, warm start with curriculum + terrain carry-over | `config/dhav1w/rl_cfg.py`, `xterra_loco/mjlab/rl/{runner,anchored_ppo}.py` |
| training entry point | `scripts/mjlab/train.py` |

## How a stage runs

1. Training starts from the previous stage's selected checkpoint (actor + critic). Its command / ADR curriculum
   state and terrain levels are carried over (`XT_CARRY_CURRICULUM=1`), so no stage restarts on terrain row 0.
   From S2 on, a KL-to-reference anchor (beta 0.1) to that checkpoint makes drift away from tested behaviour cost
   something; this stopped the checkpoint-to-checkpoint swings of the earlier run.
2. Every 500 iterations, a gate runs on CPU (<= 12 workers) while the GPU trains:
   - export as it ships: IMU slow-down governor + clamp (`governor` in the config; export only, never in training),
     plus `final_nogov.pt` for the speed probe;
   - deployability audit (~300 checks);
   - speed probe at 0 / 10 kg;
   - headless Terrain.py, gamma 1: 10 kg corner payload, ~10 cm obstacles, 250 N shoves, per-wheel friction;
     official curve with flipped braking;
   - from S5 on, the same at 40 ms latency.
3. A stage ends at the first of:
   - its exit criterion, held (`exit` in the config);
   - 2 gates without improvement after its curriculum / ADR finished;
   - its iteration cap.

   It never ends before `min` iterations.
4. Hard failure ends a stage at the last good checkpoint: value loss > 5x its median with the action std up > 25 %,
   or mean reward < 50 % of the stage peak. This is the signature of the collapse seen in the earlier run.
5. The top 3 gated checkpoints get 96 seeds (200-295). The winner is copied to `logs/pipeline/<stage>/selected/`.
   Its forward cap and ADR ranges are frozen for the later stages.
6. S6 raises the cap to 5.75, then 6.0, and is kept only if no smoothness / clearance check is lost, falls are not
   significantly worse, and falls at 40 ms are not higher.
7. `final`:
   - fresh seeds 300-395 and 400-495;
   - the S5 winner vs the accepted S6 step, with `baselines/best_s2` (raw and governed) as the bar;
   - export to `./final.pt`, `./deploy.yaml` and `submission/`.

S0 has a pilot check at iteration 1000: if the command ranges are not widening or the episode length is not rising,
the pipeline pauses for diagnosis instead of burning compute.

## On an HPC cluster (SLURM)

`train/slurm_pipeline.sh` replaces `launch.sh` (no systemd on HPC). Each job queues its own successor and resumes
from `logs/pipeline/state.json`, so wall-time limits don't matter; the chain ends at `final` or when the pipeline
pauses or fails. The organisers' `xterra_ultimate_test` folder is needed by the gates (never modify it):

    cd <repo> && XT_ULTIMATE_TEST=/abs/path/xterra_ultimate_test sbatch train/slurm_pipeline.sh

## Operating rules

- `train/launch.sh` is the only way to start it: a systemd user unit, so it survives the app or terminal closing.
  Re-running it after a stop or reboot resumes from `logs/pipeline/state.json`.
- `touch logs/pipeline/STOP` before any deliberate stop. Delete the file before resuming.
- Simulation workers are capped at 12 (`gates.workers`); 50 workers once froze the PC.

## eval/

| tool | use |
|---|---|
| `terrain_headless.py` | the organisers' Terrain.py, headless and scripted (`--scen cruise55 stopgo steer4`); `XT_ACT_LAW` picks the motor law |
| `terrain_headless_sweep.py` | the same plus sensitivity knobs: `XT_ACT_DELAY_MS`, `XT_OBS_DELAY_TICKS`, `XT_KP_SCALE`, `XT_EFFORT_SCALE`, `XT_IMU_TAU`, `XT_SOLREF`, ... |
| `speed_probe.py` | flat-ground speed, joint speed / torque use, at 0 / 10 kg |
| `gate_report.py` | gate vs reference report; `terrain_stats` |
| `fall_analysis.py`, `terrain_speed_budget.py` | fall anatomy; where obstacle-course speed goes |
| `shove_test.py`, `reward_breakdown.py` | in-sim shove test; counterfactual reward test |
| `terrain_selfcol_video.py`, `terrain_view_xt2026.py` | real Terrain.py self-contacts; watch a policy on the official curve |
| `sens_report.py` | sensitivity sweep table with Wilson intervals |
