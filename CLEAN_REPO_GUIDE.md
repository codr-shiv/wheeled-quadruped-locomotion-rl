# Clean repo guide

A walk through every piece of code in the clean baseline (`cg_implementation`, commit `ea5e820`). The baseline
trains exactly like the organisers' starter. It is the same task with the same settings, reorganised so each thing
lives in one place.

Read `README.md` for the challenge rules and the submission contract, and `xTerra Robotics .pdf` for the problem
statement. This guide covers the code.

---

## 1. Quick start

```bash
# Train (background; NUM_ENVS defaults to 1536, MAX_ITER to 20000)
PY=/home/robotics/miniconda3/envs/dhav/bin/python scripts/train_hs_dhav1w.sh

# Train in the foreground, small
PY=... FOREGROUND=1 NUM_ENVS=1024 MAX_ITER=2000 scripts/train_hs_dhav1w.sh

# Watch
tensorboard --logdir logs/

# Evaluate a checkpoint in MuJoCo (command sweep on flat ground; TERRAIN=1 adds terrains, VIEWER=1 shows it)
scripts/eval_hs_dhav1w.sh logs/him_rsl_rl/mjlab/highspeed/phase1/<run>/model_N.pt

# Export a checkpoint for submission, then check it
python scripts/export_final.py logs/.../<run>/model_N.pt
python scripts/export_final.py --check submission/final.pt
```

A run's files land in `logs/him_rsl_rl/mjlab/highspeed/phase1/<date>_<time>_<run_name>/`: checkpoints
`model_N.pt`, TensorBoard events, and `params/` (`env.yaml`, `agent.yaml`, `deploy.yaml`). The background
launcher's console output goes to `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<run_name>.stdout.log`.

---

## 2. Map of the repo

```
README.md                       organisers' rules, setup, submission contract, leaderboard
CLEAN_REPO_GUIDE.md             this file
REWARD_FUNCTION_CATALOG.md      every reward function (kept and removed) with its formula
xTerra Robotics.pdf             problem statement
docs/wheel_legged_rl_research.md  organisers' reading list
pyproject.toml, requirements.txt  package and pinned versions (mjlab 1.5.3, rsl-rl-lib 5.4.0, mujoco 3.10)

xterra_loco/                    the Python package (pip install -e .)
  mjlab/
    assets/dhav1w/              the robot
      dhav1w_constants.py         actuators, gains, limits, stance: SOURCE OF TRUTH for the robot
      xmls/dhav1w.xml             MJCF the simulator loads
      urdf/dhav1w_rl.urdf         URDF (reference only; nothing in training reads it)
      meshes/                     STL meshes + heightfield PNGs used by eval scenes
    tasks/velocity/
      config/dhav1w/
        __init__.py               registers the task id
        env_cfg.py                THE environment: terrain, sensors, actions, obs, commands, DR, terminations, curricula
        reward_weights.py         THE reward table: 25 terms, each with function, weight, params
        rl_cfg.py                 PPO hyperparameters, network sizes, runner class
      mdp/
        rewards.py                THE reward functions (33: 23 used + 10 helpers)
        commands.py               velocity command (+ metrics) and base-pose command
        curriculums.py            speed ceiling that follows terrain level
        observations.py           wheel-zeroed joint positions, terrain-patch history, ray pattern helper
        terminations.py           blown-up-state termination
        domain_randomization.py   payload randomization with a no-payload fraction
    terrains/drop_terrain.py    cliff (pedestal) sub-terrain
    rl/
      runner.py                 PPO runner: stock rsl-rl + deploy.yaml + warm start + curriculum save
      logging.py                tidier console log block
  deploy/mjlab_writer.py        writes params/deploy.yaml (the policy contract)

scripts/
  train_hs_dhav1w.sh            training launcher (the one to use)
  mjlab/train.py                the trainer it calls
  mjlab/play.py                 mjlab's viewer, for a quick look at a checkpoint
  mjlab/eval_speed_sweep.py     pinned-speed sweep inside mjlab
  eval_hs_dhav1w.sh             MuJoCo evaluation launcher
  eval_policy_dhav1w.py         MuJoCo command-sweep evaluator
  sim2sim_mujoco_dhav1w.py      single MuJoCo rollout + the obs/action wire-format reference
  export_final.py               checkpoint -> TorchScript submission
  _*.py                         helpers for the MuJoCo tools (actuator model, scenes, contacts, analytics, ...)
```

Generated and gitignored: `logs/`, `analysis/`, `outputs/`, `videos/`, `MUJOCO_LOG.TXT`, and
`xmls/scene_*.xml` (eval scenes, rebuilt on demand).

---

## 3. How training runs

```
scripts/train_hs_dhav1w.sh
  -> scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 ...
       imports xterra_loco.mjlab.tasks            (registers the task)
         config/dhav1w/__init__.py
           env_cfg.dhav1w_env_cfg()               -> environment config
             reward_weights.build_rewards()       -> 25 reward terms (functions from mdp/rewards.py)
           rl_cfg.dhav1w_ppo_runner_cfg()         -> PPO config
           rl_cfg.Dhav1wVelocityRunner            -> runner class
  -> mjlab builds ManagerBasedRlEnv (MuJoCo-Warp on the GPU, N envs in parallel)
  -> Dhav1wVelocityRunner.__init__: checks the action/joint layout, writes params/deploy.yaml
  -> rsl-rl PPO loop: collect 24 steps x N envs, update, log, save model_N.pt every 100 iterations
```

Every control step (50 Hz: physics 0.005 s x decimation 4) the env: applies the 16 actions, steps physics 4 times,
computes the 25 rewards (`weight x value x 0.02 s`, summed), checks terminations, applies interval events (pushes,
payload re-draw), resamples commands when due, and builds the actor and critic observations.

---

## 4. The robot (`xterra_loco/mjlab/assets/dhav1w/`)

**`dhav1w_constants.py`** is the source of truth. Don't tune these; the README calls them "characterisations,
not hyperparameters".

| Group | Joints | Stiffness / damping (PD) | Torque limit | No-load speed | Action scale |
|---|---|---|---|---|---|
| Hip and thigh | 8 | 40 / 1.0 | 40 N·m | 19.0315 rad/s | hip 0.125 rad, thigh 0.25 rad |
| Calf (knee, 2:1 reduction) | 4 | 40 / 1.0 | 80 N·m | 9.51575 rad/s | 0.25 rad |
| Wheel (velocity control) | 4 | 0 / 0.5 | 14 N·m | 45 rad/s (not reachable) | 5.0 rad/s |

- **Motors use a DC torque-speed curve** (`DcMotorActuatorCfg`). Available torque falls linearly with speed, so near
  top speed there is little left. The wheel settles at about **40 rad/s = 3.44 m/s rolling**; faster needs the legs.
- **Wheel joint damping 0.0339 is derived**, so a free wheel balances exactly at 40 rad/s. It must match
  `xmls/dhav1w.xml`.
- **`INIT_STATE`** is the default stance: hip 0.0, thigh 0.65 front / 0.87 rear, calf −1.44 front / −1.37528 rear,
  base height 0.44049 m. At zero command the policy should stand like this.
- **Two actuator sets:** `get_dhav1w_robot_cfg(delayed=True)` adds a random 1–4 step actuator delay to the legs. Training
  uses it, play doesn't.
- **Collision:** wheels have friction 0.6, condim 3 and contact priority; all `*_collision` geoms collide.
- **`DHAV1W_ACTION_SCALE`, `DHAV1W_WHEEL_ACTION_SCALE`, `DHAV1W_WHEEL_VEL_LIMIT` (45), `DHAV1W_WHEEL_RADIUS` (0.086)**
  are re-exported by `assets/__init__.py` for the env config.

**`xmls/dhav1w.xml`** is what MuJoCo loads: body tree, inertias, joint classes (range, armature, friction),
collision primitives, the `*_axle` sites (non-spinning wheel centres, used as wheel "feet"), the `imu` site, and the
IMU sensors mjlab reads (`imu_ang_vel`, `imu_lin_vel`). Total mass 22.914 kg.

**`urdf/dhav1w_rl.urdf`** is a URDF of the same robot, with limits matching `dhav1w_constants.py`. Nothing in training
or eval reads it.

---

## 5. The environment (`config/dhav1w/env_cfg.py`)

One builder, `dhav1w_env_cfg(play=False)`, starts from mjlab's `make_velocity_env_cfg()` and sets everything once.
The tunable values are named constants at the top of the file.

| Section | What it sets |
|---|---|
| Simulation | dt 0.005 s, decimation 4 (control 50 Hz), elliptic friction cone, impratio 10, `njmax` 300 |
| Episode | `EPISODE_LENGTH_S` = 14 s |
| Robot | `get_dhav1w_robot_cfg(delayed=not play)`; viewer follows the base |
| Terrain (`TERRAIN_CFG`) | 24 m tiles, 20 difficulty rows x 5 columns: flat 20 %, random rough 30 % (0.5–10 cm), 25° slopes up 15 % and down 15 %, cliff pedestal 20 % (0.2–2 m) |
| Sensors | `wheels_ground_contact` (per-wheel force, air time), `terrain_scan` (187 height rays, critic only), `foot_terrain_patch` (3x3 patch under each wheel, critic only), `trunk_ground_touch` (for termination) |
| Actions | 8 terms in deploy order: `Pos_FL`, `Vel_FL`, `Pos_FR`, ... Legs: position targets around the default pose. Wheels: velocity targets, clipped to ±45 rad/s |
| Actor observation | 60 per frame x `ACTOR_HISTORY_LEN` (6) = 360, term-major, oldest first (table below); noise on during training |
| Critic observation | 414: the actor's newest frame without noise, true base velocity x2, height scan, wheel contacts, terrain-patch history |
| Commands | `twist`: forward range set by the speed curriculum, sideways ±1.0 m/s, yaw ±1.0 rad/s, resampled every 7 s; 15 % of robots told to stand still, 25 % pinned near the forward cap, 50 % heading-controlled. `base_pose`: height offset −0.30..+0.05 m, pitch and roll commands |
| Randomization (events) | wheel friction 0.04–1.5; pushes every 1–3 s (velocity kicks ±0.6 m/s xy, ±0.4 z, ±0.52 rad/s roll/pitch, ±1 yaw); payload (below); encoder bias ±0.015 rad (mjlab default) |
| Payload | trunk mass −1..+10 kg, COM ±2.5 cm xy and −3..+10 cm z, re-drawn every 4–6 s for the whole fleet; 20 % of robots always carry none |
| Rewards | `build_rewards()` from `reward_weights.py` |
| Terminations | time-out (14 s); trunk touching the ground; base angular velocity > 20 rad/s or linear > 12 m/s |
| Curricula | `terrain_levels` (mjlab: a robot moves up a row when it covers > 12 m in an episode, down when it covers less than half its commanded distance); `speed_levels`: forward cap from `SPEED_X_MIN` 0.5 to `SPEED_X_MAX` 1.0 m/s as the fleet's mean terrain level rises |
| Play variant | 5x5 terrain, fixed 1 m/s forward command, no pushes, payload or friction randomization, no curricula, no observation noise, no actuator delay |

**Actor frame (60 numbers):**

| Term | Size | Scale | Notes |
|---|---|---|---|
| `command` | 3 | 1 | vx, vy, yaw rate |
| `base_ang_vel` | 3 | 0.25 | IMU gyro |
| `projected_gravity` | 3 | 1 | gravity direction in the body frame |
| `joint_pos` | 16 | 1 | relative to default; wheel slots zeroed; includes encoder bias |
| `joint_vel` | 16 | 0.05 | |
| `actions` | 16 | 1 | last action |
| `pose_commands` | 3 | 1 | height offset, pitch, roll |

Every observation term is clipped to ±100.

**Critic layout (414):** `[0:60]` actor frame without noise, `[60:63]` base linear velocity x 2, `[63:250]` height
scan, `[250:270]` wheel air time 4, contact 4, contact force 12, `[270:414]` terrain patch history (3x3 per wheel x 4
frames). Privileged information goes only to the critic: the actor is blind.

---

## 6. Rewards

- **`mdp/rewards.py`** holds every reward function (33). Each returns one number per robot; penalties return a positive
  value and get a negative weight.
- **`config/dhav1w/reward_weights.py`** holds the 25 active terms: function, weight (per second) and parameters.
  Nothing else sets rewards.
- **`REWARD_FUNCTION_CATALOG.md`** gives each function's formula, including the 69 that were removed and how to
  restore one.

| Group | Terms (weight) |
|---|---|
| Velocity tracking | `track_lin_vel_x` (+1.0), `track_lin_vel_x_lin` (+0.3), `track_lin_vel_y` (+1.0), `track_lin_vel_y_lin` (+0.3), `track_avg_lin_vel_xy` (+0.5), `track_ang_vel_z` (+1.0) |
| Progress | `directional_progress` (+1.0), `off_direction` (−0.5) |
| Body motion | `lin_vel_z` (−2.0), `ang_vel_xy` (−0.05), `flat_orientation` (−2.5), `base_height` (−5.0) |
| Posture | `joint_pos_penalty` (−0.5), `joint_deviation_hip` (−0.1), `stand_still` (−0.5), `no_command_motion` (−0.005) |
| Effort and smoothness | `joint_torques` (−2e-5), `action_rate` (−0.08), `smoothness` (−0.04), `wheel_action_rate` (−0.01), `wheel_action_smoothness` (−0.005) |
| Wheel contact | `wheel_air_dwell` (−1.0), `wheel_contact_cycles` (−0.005), `soft_landing` (−0.002), `ground_reaction_force_moving` (−2e-5) |

**Adding a term:** write the function in `rewards.py` (signature `f(env, ...) -> Tensor[num_envs]`), add one
`_term(...)` row in `reward_weights.py`. It shows up in TensorBoard as `Episode_Reward/<name>`.

**One coupling to remember:** the tracking widths (`std_max`) and `directional_progress`'s `max_progress_rate` are
sized to the forward speed ceiling. When you raise `SPEED_X_MAX` in `env_cfg.py`, raise them too, or the tracking
reward goes flat at the top of the range.

---

## 7. Other task pieces (`mdp/`, `terrains/`)

- **`commands.py`**
  - `XTerraVelocityCommand(Cfg)`: mjlab's velocity command plus lanes: an "at-cap" fraction pinned near the forward
    cap (`rel_atcap_envs` 0.25 in this task). The probe and low-speed lanes exist but are switched off (0).
    It also logs tracking metrics: commanded displacement, error per speed band.
  - `upgrade_twist_command_cfg()`: swaps mjlab's twist config for this subclass.
  - `UniformBasePoseCommand(Cfg)`: the `base_pose` command (height offset, pitch, roll), with height and
    orientation error metrics.
- **`curriculums.py`**: `speed_from_terrain_level`, `cap = x_min + (x_max − x_min) · mean_level / (max_level − 1)`,
  applied to the whole fleet; logs `speed_cap_x` and `terrain_level_mean`.
- **`observations.py`**
  - `joint_pos_rel_without_wheel`: joint positions minus default, wheels zeroed, optional encoder bias.
  - `foot_terrain_height_history`: terrain patch under each wheel, relative to the mean under-wheel height, over 4
    frames (critic).
  - `ElevatedPatternCfg`: lifts ray origins 2 m so rays don't start inside raised terrain.
- **`terminations.py`**: `bad_root_state` ends episodes whose base velocity is finite but absurd (a solver blow-up),
  which a NaN check would miss.
- **`domain_randomization.py`**: `pseudo_inertia_with_zero_frac`, mjlab's `pseudo_inertia` (mass, COM and inertia
  consistent) with a fixed fraction of robots kept at nominal.
- **`terrains/drop_terrain.py`**: `HfDropPlatformTerrainCfg`, a pedestal in each tile with a vertical drop on all four
  sides, height ramped by difficulty.

---

## 8. Learning (`config/dhav1w/rl_cfg.py`, `rl/`)

**`rl_cfg.py`**

| Setting | Value |
|---|---|
| Actor and critic | MLP 512–256–128, ELU, no observation normalization |
| Action noise | Gaussian, one std per action, init 1.0, capped at 4.0 (stops wheel std running away) |
| PPO | lr 1e-3 (adaptive, target KL 0.01), 5 epochs, 8 minibatches, clip 0.2, entropy 0.01, gamma 0.99, lambda 0.95, value loss coefficient 1.0, grad norm 1.0 |
| Rollout | 24 steps per env per update; save every 100 iterations; raw actions clipped to ±100 |

`Dhav1wVelocityRunner` checks at startup that the action terms and joint order match the interleaved deploy order
(FL, FR, RL, RR x hip, thigh, calf, wheel), and fails fast if the MJCF or config drifted.

**`rl/runner.py`** (`XTerraOnPolicyRunner`) is the stock rsl-rl runner plus:
- writing `params/deploy.yaml` when the run starts;
- `--warm_start`: load actor and critic weights only (fresh optimizer, iteration count and curriculum);
- saving and restoring curriculum state (env attributes starting `_xt_speed`) across `--resume`;
- the tidier console log from `rl/logging.py` (TensorBoard tags unchanged).

**`deploy/mjlab_writer.py`** writes `deploy.yaml`: joint and action order, per-joint gains, torque-speed limits,
action scales and clips, default pose, the observation terms with scales, clips and noise, history size and layout
(`term_major_oldest_first`), policy rate, and the command ranges. The MuJoCo tools and the organisers' evaluator replay
the policy through it, so it must describe what was trained.

---

## 9. Scripts

| Script | Use |
|---|---|
| `train_hs_dhav1w.sh` | Launcher. Env vars: `PY`, `TASK`, `DEVICE` (cuda:0), `NUM_ENVS` (1536; use 4096 on the A4000), `MAX_ITER` (20000, absolute), `RUN_NAME`, `EXPERIMENT`, `FOREGROUND=1`. Extra args pass to `train.py` |
| `mjlab/train.py` | Trainer. Useful flags: `--seed`, `--num_steps_per_env`, `--learning_rate`, `--entropy_coef`, other PPO knobs, `--max_delay`, `--warm_start <ckpt>`, `--resume true --load_run <run> --checkpoint model_N.pt`, `--logger tensorboard` |
| `eval_hs_dhav1w.sh <ckpt>` | MuJoCo sweep of forward −2..3 m/s, sideways, yaw and pose commands on flat ground; `TERRAIN=1` adds uneven and stairs (the cliff only with `--terrain drop` on `eval_policy_dhav1w.py`); `VIEWER=1` shows it. Output: `analysis/hs_dhav1w/<run>/<ckpt>/` (`runs.csv`, `summary.csv`, plots) |
| `eval_policy_dhav1w.py` | The evaluator behind it, for custom sweeps: `--policy`, `--terrain`, `--axes`, `--vx/--vy/--wz` lists, `--duration`, `--out` |
| `sim2sim_mujoco_dhav1w.py` | One MuJoCo rollout of a checkpoint with the exact deploy contract; `--analyze --analyze-dir <out>` writes torque, contact and reward diagnostics. Its docstring is the reference for the obs/action wire format |
| `mjlab/eval_speed_sweep.py <task> <ckpt>` | Pins the forward command at 0.5–3.5 m/s in mjlab and reports achieved speed. Pass `--device cuda:0` (default is cuda:1) |
| `mjlab/play.py <task> --checkpoint-file <ckpt>` | mjlab's interactive viewer |
| `export_final.py <ckpt>` | Writes `submission/final.pt` (TorchScript actor: input `(B, 360)`, output `(B, 16)`, deterministic), `final_weights.pt`, and copies `deploy.yaml` and `agent.yaml`. `--check` loads it the way the organisers do. Only rebuilds the stock MLP |
| `_actuator.py` | The DC-motor torque clip, same law as mjlab, for MuJoCo rollouts |
| `_scene_builder.py`, `_scene_load.py` | Build eval scenes (flat, uneven, stairs, drop) around `dhav1w.xml`; load a model with an optional payload |
| `_contacts.py`, `_analytics.py`, `_rewards.py` | Contact probes, `--analyze` diagnostics, reward recomputation from a run's `env.yaml` |
| `_chase_cam.py`, `_replay_recorder.py`, `_pose_frame.py` | Video camera, CSV replay log, `deploy.yaml` pose-command parsing |

---

## 10. Where to change what

| I want to... | Edit |
|---|---|
| Change a reward weight or parameter | `config/dhav1w/reward_weights.py` |
| Write a new reward | `mdp/rewards.py`, then a row in `reward_weights.py` |
| Raise the speed ceiling | `env_cfg.py` `SPEED_X_MAX`, plus the tracking `std_max` and `max_progress_rate` in `reward_weights.py` |
| Change command ranges or lanes | `env_cfg.py`, commands section |
| Change terrain | `env_cfg.py` `TERRAIN_CFG`; new terrain types in `terrains/` |
| Change randomization | `env_cfg.py` events section and `PAYLOAD_*` constants |
| Change observations or history length | `env_cfg.py` (`ACTOR_HISTORY_LEN`); keep term order. Re-export and check `deploy.yaml` |
| Change PPO or network size | `rl_cfg.py` (a network change also needs `export_final.py` adapting) |
| Change robot physics | Don't, unless the organisers say so: `dhav1w_constants.py` and `xmls/dhav1w.xml` must stay together |

---

## 11. Known leftovers (harmless)

- **Log folder `logs/him_rsl_rl/`** and the experiment name `dhav1w_minimal_him_velocity` are names from an older
  "HIM estimator" setup that no longer exists. Some comments in `rl_cfg.py`, `commands.py`, `rl/` and `scripts/`
  still mention it, and `rl/logging.py` has an unused "Estimator" log section.
- **`mjlab/play.py`'s docstring** shows task ids for a legged robot (`...-Dhav1`) that isn't in this repo; use this
  task's id.
- **`scripts/` mentions** a legged `dhav1` robot and a `scripts/sim2sim_mujoco.py` that aren't here, and the URDF and
  MJCF comments point to a `NOTES.md` that isn't here.
- **`submission/` doesn't exist yet;** `export_final.py` creates it.
