# train/

`run_all.py` trains the policy from iteration 0 to `final.pt`. Its first step, `run_pipeline.py`, trains stages
S0 -> S4V; `configs/pipeline.yaml` holds every setting of those stages.
The environment, reward, curriculum and DR code stays in the organisers' package (moving it would break their
documented paths):

| what | where |
|---|---|
| stage tasks `xTerra-Mjlab-Velocity-Dhav1w-E2E-S0` .. `E2E-S4V` (S5A -> S75 run on `E2E-S4V`, FT1 and C75 on `E2E-PBT`) | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` |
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
2. Every 500 iterations, a gate runs on CPU (`gates.workers` = 8) while the GPU trains:
   - export (clamp only);
   - deployability audit (~300 checks);
   - speed probe at 0 / 10 kg;
   - headless Terrain.py, gamma 1: 10 kg corner payload, ~10 cm obstacles, 250 N shoves, per-wheel friction;
     official curve with flipped braking.
3. A stage ends at the first of:
   - its exit criterion, held (`exit` in the config);
   - 2 gates without improvement after its curriculum / ADR finished;
   - its iteration cap.

   It never ends before `min` iterations.
4. Hard failure ends a stage at the last good checkpoint: value loss > 5x its median with the action std up > 25 %,
   or mean reward < 50 % of the stage peak. This is the signature of the collapse seen in the earlier run.
5. The top 3 gated checkpoints get 96 seeds (200-295). The winner is copied to `logs/pipeline/<stage>/selected/`.
   Its forward cap and ADR ranges are frozen for the later stages.
6. After S4V, the pipeline stops. `train/run_all.py` continues with S5A -> C75 and exports C75 to `./final.pt`,
   `./deploy.yaml` and `submission/` (`--export`).

S0 has a pilot check at iteration 1000: if the command ranges are not widening or the episode length is not rising,
the pipeline pauses for diagnosis instead of burning compute.

## Operating rules

- The whole path is `python train/run_all.py` (it runs the pipeline as its step 1). For a long unattended S0 -> S4V
  run, `train/launch.sh` installs the pipeline as a systemd user unit that survives the terminal closing and reboots;
  re-running it after a stop resumes from `logs/pipeline/state.json`.
- `touch logs/pipeline/STOP` before any deliberate stop. Delete the file before resuming.
- Simulation workers are capped at 8 (`gates.workers`); 12 gate workers plus training crashed the development PC twice.

## eval/ and branches/

| tool | use |
|---|---|
| `eval/terrain_headless.py` | the team's Terrain.py (our own stress test, not an organiser script), headless and scripted (`--scen cruise55 stopgo steer4`); `XT_ACT_LAW` picks the motor law |
| `eval/terrain_headless_sweep.py` | the same plus sensitivity knobs: `XT_ACT_DELAY_MS`, `XT_OBS_DELAY_TICKS`, `XT_KP_SCALE`, `XT_EFFORT_SCALE`, `XT_IMU_TAU`, `XT_SOLREF`, ... |
| `eval/terrain_broad.py`, `eval/terrain_ramps.py` | broad domain-randomisation Terrain.py screen used for checkpoint selection; the same with a ramp course |
| `eval/speed_probe.py`, `eval/torque_rms_probe.py` | flat-ground speed and joint speed / torque use at 0 / 10 kg; sustained (RMS) torque at speed |
| `eval/gate_report.py`, `eval/fall_diagnosis.py`, `eval/slope_summary.py` | gate vs reference report; fall anatomy from broad-screen rows; slope battery summary |
| `eval/selfcol_probe.py`, `eval/ww_probe.py`, `eval/track_probe.py` | self-collision anatomy, front-rear wheel contacts at speed, velocity tracking, in the training env (mean policy) |
| `eval/terrain_view_xt2026.py`, `eval/slope_view.py` | watch a policy in the real Terrain.py viewer on the official curve; drive one ramp with the keyboard |
| `eval/wheel_eval_hook.py` | opt-in evaluator hook for an altered wheel top speed (`XT_EVAL_WHEEL_WMAX`) |
| `eval/tb_sync.py` | TensorBoard view: all stages as ONE continuous run, gate results as curves (CUSTOM SCALARS tab); systemd units `xt-e2e-tbsync`, `xt-e2e-tb` (port 6006, logdir `logs/tensorboard`) |
| `branches/eval_ft.py` | the submission evaluation battery of an FT stage or C75 (writes `<stage folder>/eval/<tag>/metrics.json`) |
| `branches/eval_actionreduction.py` | battery building blocks, vetoes and the automatic checkpoint choice (`select`) used for C75 |
| `branches/tb_sync_final.py`, `branches/tb_from_console.py` | rebuild the continuous S0 -> C75 TensorBoard run; rebuild a run's event file from its console log (FT1) |
| `branches/eval_speed6.py`, `branches/eval_wheel_limit.py`, `branches/eval_c75.py`, `branches/evaluation_from_search.py` | evaluations of earlier stages / branches (speed-6 gates, 34 rad/s wheels, method-A C75 of E75, FT1 search report) |
