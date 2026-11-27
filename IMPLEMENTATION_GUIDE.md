# DHAV-Hy implementation guide

How to turn the design into working code, step by step. It is written for two readers at once: a person on the team, and a coding agent (Claude or another) that is handed one work package at a time. Every work package says what to build, where, what to copy from earlier branches, which part of the design it implements, and how to prove it works.

Version 1.0, 2026-11-27. Branch `doomsday`. Built from `CURRICULUM_PLAN.md` v2.6 and `REWARD_REFERENCE.md` v2.4. The older `docs/IMPLEMENTATION_GUIDE.md` is the history of runs 1-22 on another branch; it is background reading, not instructions.

---

## 0. Read this first

### 0.1 The three documents and which one wins

| Document | What it is | When it wins |
| --- | --- | --- |
| `CURRICULUM_PLAN.md` | what the robot is asked to do, in what order, how training decides it is ready, how models are judged | every question about stages, dials, lanes, terrain, randomisation, checks, resume |
| `REWARD_REFERENCE.md` | the 44 reward terms, their gates, terminations and training rules | every question about a reward formula or weight |
| this guide | how to build the above: files, order, porting, tests | only for *how*, never for *what* |

If this guide and a design document disagree on a number or a rule, the design document wins; fix this guide. If the two design documents disagree with each other, stop and ask.

Section references in this guide are written `CP 7.2` (curriculum plan section 7.2) and `RR 4.1` (reward reference section 4.1).

### 0.2 Hard rules (never break these)

1. **The robot is not ours to change.** Never edit `xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` or the URDF. In `dhav1w_constants.py` only the leg actuator law changes (WP1). No randomisation of the robot's own masses, gains, motor strength, damping, contact parameters or geometry (CP 6.5).
2. **The observation and action contract is fixed.** Output 16 actions in the interleaved order `FL, FR, RL, RR × hip, thigh, calf, wheel`. Input is the 60-number frame (command 3, gyro 3, gravity 3, joint position 16 with wheel slots, joint velocity 16, last action 16, pose command 3), term-major, oldest frame first, 50 frames. Only the history length is ours to tune. Anything else the policy needs is computed **inside** `final.pt` from these inputs.
3. **The actor is blind.** It sees only the noisy 60-number frames. Terrain, true velocity, contact forces, CG and friction go to the critic and to the predictor's training labels only.
4. **Rewards read the true simulator state**, and the command before jitter (RR 0.5).
5. **Don't stop someone else's GPU job.** Before any launch: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` and `pgrep -af scripts/mjlab/train.py`. If something runs, wait. CPU tests: `OMP_NUM_THREADS=1`, at most about 18 workers.
6. **Commit only when the user asks**, on the branch they name. Never push unasked.
7. **Read other branches without leaving this one:** `git show <branch>:<path>`, `git grep <pattern> <branch>`, `git diff doomsday <branch> -- <path>`. Never `git checkout`, `git switch` or `git stash` in this folder: the working tree holds uncommitted work.
8. **Never invent a number.** Every threshold, weight, range and step comes from CP or RR. If a number you need is not there, stop and ask (section 16).

### 0.3 Environment

| Item | Value |
| --- | --- |
| Python | `/home/robotics/miniconda3/envs/dhav/bin/python` (mjlab 1.5.3, rsl-rl-lib 5.4.0, mujoco 3.10) |
| Numba kernels | `pip --target /home/robotics/numba_lib`; add it to `PYTHONPATH` and set `XT_NUMBA=1`, or the torch fallback runs silently (a `[numba]` line in the log means fallback) |
| GPU | one A4000-class card, 16 GB; a 4,096-robot run holds about 15 GB |
| Training speed | about 11 s per iteration here, about 17 s on the HPC A100 (CPU-bound) |
| Deadline | HPC account deleted Dec 15; the full run needs about 13,000-15,000 iterations |

### 0.4 Decisions D1-D19 (all decided 2026-11-27)

Every one of these is already written into CP v2.6 and RR v2.4; this table is the index. Each keeps a flag in `curriculum_cfg.py` so it can be A/B-tested, but the **default is the decided value**.

| # | Decision | Where | Flag = default |
| --- | --- | --- | --- |
| D1 | CG band recalibration = `cg_implementation`'s `cg_band_calibration` rules, off in S1, files per run | RR 4.1, CP 9.1 | `CG_BAND_RULES = "branch"` |
| D2 | Robot collision conaffinity 1 (evaluator's MJCF); self-contact terminates as a fall; barrier kept | CP 6.7, RR 9.2, 12.1 | `SELF_CONTACT_PHYSICS = True` |
| D3 | Yaw gate on `speed_beyond_rolling` and `coordinated_stroke`; `CmdFFHead` (gain 4.5) in the actor | RR 1.3-1.4, WP6 | `YAW_GATE_SPEED_REWARDS = True`, `CMD_FF_HEAD = True` |
| D4 | μ 1.0 / 1.6 spot-turn checks from the start; friction tail 1.25-1.6 from S5a | CP 6.2, 12.1 | `HIGH_GRIP_TAIL_FROM = "S5a"` |
| D5 | MuJoCo ceiling margin +0.3 | CP 4.3 | `CEILING_MARGIN = 0.3` |
| D6 | Hips relaxed in turns; wheel solimp width 0.001 (evaluator); pushes 40 % trunk / 60 % leg and wheel bodies at half force. Placement relaxation in turns: **not** taken | RR 0.4, CP 6.2, 6.7 | `HIPS_FREE_IN_TURNS = True`, `EVAL_WHEEL_SOLIMP = True`, `PUSH_ANYWHERE = True`, `PLACEMENT_AGILITY_RELAX = False` |
| D7 | LR floor 1e-4; at most one demotion per decision unless falls > 30 % | CP 3.1, 11 | `LR_FLOOR = 1e-4`, `MAX_DEMOTIONS_PER_DECISION = 1` |
| D8 | Smoothness easing kept; rate hinge added inside `action_rate` | RR 8.5 | `RATE_HINGE = True` |
| D9 | Rolling resistance by drag force (confirmed) | CP 6.4 | `ROLLING_MODEL = "drag"` |
| D10 | Governor built, exported off, A/B in MuJoCo at the end of S4 | CP 12.4 | `GOVERNOR = False` |
| D11 | The predictor (P2) also estimates $h_0$; gate < 2 cm; Layer C uses it | CP 3.3 | `H0_FROM_P2 = True` |
| D12 | No `bank_into_turn` at start; the watcher measures bank angle; revive if no bank | RR 8.1, CP 12.1 | `BANK_INTO_TURN = False` |
| D13 | Standing gate includes the turn command | RR 3.2-3.3 | `STANDING_GATE_INCLUDES_YAW = True` |
| D14 | Corrective yaw target $\omega^*$ on straights; latch after the turn ends | RR 2.5 | `YAW_TARGET_CORRECTS_HEADING = True` |
| D15 | `diagonal_gait` capped by cadence | RR 6.1 | `DIAGONAL_GAIT_RATE_CAP = True` |
| D16 | Stops track the 3 m/s² profile | RR 0.2 | `STOP_TRACKS_PROFILE = True` |
| D17 | Progress factor; wide part in `low_speed_linear` | RR 0.2, 1.2 | `PROGRESS_SCALED_TRACKING = True` |
| D18 | `kerb_lift` past the edge, once per edge, stall-gated; a single struck wheel may lift | RR 0.4, 11.1 | `KERB_LIFT_PAST_EDGE = True`, `KERB_SINGLE_WHEEL_OK = True` |
| D19 | Summed penalty of RR 4, 5, 7, 9 capped at 60/s | RR 0.2 | `PENALTY_SUM_CAP = 60.0` |

New questions go in section 16 as they come up; don't decide them in code.

---

## 1. The target layout

**As built (2026-11-27).** The code follows this plan with these file names: commands and lanes in `mdp/twofold_commands.py` (`LaneTwistCommand`, `build_twist_command_cfg`) plus `mdp/heading.py`; events in `mdp/domain_randomization.py`; the curriculum machine in `mdp/curriculum_machine.py` (`build_curriculum_terms`), CG band calibration in `mdp/curriculums.py`, terrain rows in `mdp/twofold_curriculum.py` (`terrain_levels_rowcap`); terrains in `terrains/obstacle_terrains.py`, `terrain_cfg.py`, `grid.py`; the deploy wrapper in `deploy/wrapper.py`; checks in `scripts/goal_watch.py` and `scripts/_check_sim.py`; launcher `scripts/train_doomsday.sh`. Task id `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Doomsday` (`...-Phase1` is an alias). Run log: `TRAINING_LOG.md`.

Everything lives in a small number of files, each with one job. Agents working in parallel must stay inside the files their work package names.

```
xterra_loco/
  mjlab/
    assets/dhav1w/
      dhav1w_constants.py        WP1  leg actuators -> measured curve (nothing else changes)
      measured_actuator.py       WP1  port from cg_implementation
    tasks/velocity/
      config/dhav1w/
        curriculum_cfg.py        WP3+ NEW: every number from CP, one named constant each, with its CP section
        env_cfg.py               WP3  the environment, reads curriculum_cfg
        reward_weights.py        WP5  the 44 terms: function, weight, params
        rl_cfg.py                WP6  PPO, model, noise caps, entropy schedule
      mdp/
        terrains (see below)
        events.py                WP3  payload body, per-wheel friction, force pushes, rolling drag, moving payload
        observations.py          WP3/4 noise model, heading slots, critic terms, predictor labels
        commands.py              WP4  lanes (one draw), shaping, jitter, pose command at 0
        gates.py                 WP5  G_gait, leg_need, hip_need, K_i, strike detector state
        cg_state.py              WP5  whole-system CG, h0, zones, tip ratios (port, payload-body aware)
        self_clearance.py        WP5  analytic surface gaps (port from constrained_test)
        rewards.py               WP5  the 44 reward functions, nothing else
        terminations.py          WP3  tilt 52°, ground contact, CG floor, front edge, off-grid time-out
        nan_guard.py             WP3  port; NaN resets as time-out
        symmetry.py              WP6  mirror maps for obs, actions, critic, predictor labels
        curriculum/              WP7  stage machine, dials, interlock, gates, c_obs, row cap, CG band, monitors
    terrains/                    WP3  kerb rings, scattered blocks, step-downs, fast-obstacle runs
    rl/
      cg_model.py, cg_physics.py, predictor.py, window_rnn.py   WP6  port
      runner.py                  WP8  checkpoint state, git hash and diff, per-run files
  deploy/
    wrapper.py                   WP4  ONE deploy wrapper: clamp, governor, shaper, turn limit, heading slots
    mjlab_writer.py              WP9  deploy.yaml: curve, band, wrapper state declaration
scripts/
  calibrate_rolling.py           WP2  rolling limit, drag coefficient, kerb A/B
  export_final.py                WP9  replaced by a port of export_cg.py
  goal_watch.py                  WP10 port of cg_goal_probe.py, extended
  drift_battery.py, speed_sweep.py, audit/                      WP10
  _cog_overlay.py                WP10 port from ultimate_test (fix its nominal line: CG 0.354 m, not 0.44)
  train_doomsday.sh              WP12 launcher (training + goal watcher + TensorBoard)
tests/                           every WP adds its tests here
```

**One home per number.** Dial steps, bars, lane tables, randomisation ranges and stage limits go in `curriculum_cfg.py`, each with a comment naming its CP section. Reward weights and parameters go in `reward_weights.py`. Nothing else holds tunable numbers.

**Where to copy from.** Most machinery exists in an earlier form. Port it, then change it to match CP and RR; don't port blindly.

| Branch | Holds |
| --- | --- |
| `cg_implementation` (5652d36) | v2 code: CG model and predictor, physics wrapper, export with deploy wrapper, lanes, stage curriculum, CG band calibration, symmetry, nan guard, numba kernels, kerb terrain, goal probe, TensorBoard layout, measured actuator. Same base commit as `doomsday`, so files diff cleanly. Log: `docs/ONE_SHOT_V2_LOG.md` |
| `origin/constrained_test` (bc02cdb) | 3-window hysteresis cap, edge-strike detector, analytic self-clearance, mirror maps, governor, deployability audit, `DEPLOYABILITY_RESEARCH.md` |
| `origin/ultimate_test` (fba0be0) | `scripts/Terrain.py` stress test (with the `--model` fix), `_ps_dr.py`, `_cog_overlay.py` |

---

## 2. Work packages and their order

```
WP1 actuator ─┐
WP2 calibrate ┼─> WP3 environment ─> WP4 commands + wrapper ─┐
              │                                              ├─> WP7 curriculum ─> WP8 runner ─> WP11 tests ─> WP12 launch
              └─> WP5 rewards (after WP3 sensors) ──────────┤
                  WP6 model + PPO ──────────────────────────┘
WP9 export (after WP4, WP6)     WP10 checks (after WP9)
```

WP1 and WP2 come first: WP2's measured rolling limit $v_{roll}$ feeds S2's target, S3's floor, the transition lane and three reward terms. WP5 and WP6 can run in parallel once WP3 has the sensors. WP9 and WP10 can run in parallel with WP7-WP8.

Each package below has the same parts: **Goal**, **Spec** (where the design is), **Files**, **Port from**, **Steps**, **Done when** (tests that must pass). A package is done only when its tests pass and are committed in `tests/`.

---

## 3. WP1: leg actuator curve

**Goal.** Leg motors use xTerra's measured dyno curve. **Spec:** CP 6.6, RR 0.3, RR 10.2.

**Files.** `assets/dhav1w/measured_actuator.py` (new), `assets/dhav1w/dhav1w_constants.py`, `scripts/_actuator.py`, `deploy/mjlab_writer.py`.

**Port from.** `cg_implementation`: `measured_actuator.py`, the actuator part of `dhav1w_constants.py`, `scripts/_actuator.py`, `tests/test_measured_actuator.py`.

**Steps.**
1. Copy `measured_actuator.py` as is.
2. In `dhav1w_constants.py`, take **only** the actuator changes (`MeasuredDcMotorActuatorCfg`, `EFFORT_HIP = CURVE_PLATEAU`, `HIP_NO_LOAD_SPEED = CURVE_ZERO_SPEED`, delayed variants). **Do not** take its `FULL_COLLISION` change (wheel condim 6 with rolling friction 0.01): rolling resistance comes from the drag force (WP3), and taking both counts it twice.
3. Make the MuJoCo tools' actuator model (`scripts/_actuator.py`) call the same curve.
4. Write the curve into `deploy.yaml` (a new actuator kind, with its coefficients) so the evaluator can replay it.

**Done when.** `tests/test_measured_actuator.py` passes; the simulator, `_actuator.py` and the function used by `actuator_saturation` give the same torque limit at 20 sampled joint speeds, driving and braking; the wheel actuator is unchanged; `git diff doomsday -- xterra_loco/mjlab/assets/dhav1w/xmls` is empty.

---

## 4. WP2: calibration before anything trains

**Goal.** Measure the rolling limit and calibrate the drag coefficient. **Spec:** CP 6.4, CP 16 "Measure first", RR 0.3.

**Files.** `scripts/calibrate_rolling.py` (new), result in `calibration/rolling.json` (committed).

**Steps.**
1. **Reference (MuJoCo, the evaluator's physics):** the robot from `dhav1w.xml` as is (wheel condim 6, friction 0.8 / 0.02 / 0.01), legs held at the default stance by the PD law, wheels commanded at their limit. Record the sustained top speed (mean of the last 3 s after it settles), the coast-down curve from that speed with wheels at zero torque, and a drive at 2 m/s into a 10 cm kerb. Do it at 0 kg and 10 kg.
2. **Training physics (mjlab):** the same tests with the training collision config (condim 3, friction 0.6) plus the drag force $c\,F_n$ (WP3's event; write it first as a small function this script can call).
3. Search $c$ (start 0.116) until top speed and coast-down match within 0.05 m/s at both payloads.
4. Compare the kerb outcome (pass or fall, peak pitch rate) between the two. If it differs, report it; don't tune $c$ on the kerb.
5. Write `calibration/rolling.json`: `{c, v_roll_0kg, v_roll_10kg, v_roll (the lower one), coast_down_rmse, kerb_reference, kerb_training, date, git_commit}`.

**Done when.** The json exists; `v_roll` is read from it by `curriculum_cfg.py` (never retyped); the report states the kerb A/B result.

---

## 5. WP3: the environment

**Goal.** Everything the world does to the robot. **Spec:** CP 6, CP 8, RR 0.5, RR 12.1, RR 12.2.

**Files.** `env_cfg.py`, `curriculum_cfg.py`, `mdp/events.py`, `mdp/observations.py`, `mdp/terminations.py`, `mdp/nan_guard.py`, `terrains/*`.

**Port from.** `cg_implementation`: `env_cfg.py` (sensor set, critic terms), `terrains/kerb_terrain.py`, `mdp/nan_guard.py`, `mdp/domain_randomization.py`, `mdp/observations.py`. `constrained_test`: the edge-contact sensor (`reduce="maxforce"` with normals), the off-grid time-out.

**Steps.**
1. **Simulation:** dt 0.005 s, decimation 4, episode 14 s, as now.
2. **Terrain** (CP 8.2): 7 types, 20 rows of 24 m tiles, 150 m border, shares 0.35 / 0.14 / 0.08 / 0.10 / 0.15 / 0.08 / 0.10. Remove the starter's 2 m cliff and 25° slopes. Fast-obstacle runs 4 → 16 cm. Each tile records its type, so gates can tell obstacle tiles from flat, rough and slope.
3. **Sensors:** wheel ground contact (force, air time, history 4); wheel edge contact (max force with normal) for strikes; terrain patch under each wheel; terrain height under each knee (for `knee_height`); terrain height under the trunk's front-bottom edge (for `front_trunk_height_floor`); the critic's height scan.
4. **Payload as a child body** of the trunk (CP 6.2): a box body added to the model at build time (not in the XML file), mass and position set per robot at reset; 40 % unloaded, else U(0, 12) kg; offsets follow rho; heights measured from the trunk's top surface (RR 4.1). Moving payload: 15 % of loaded episodes, one slide of up to ±5 cm over 1-2 s.
5. **Per-wheel friction** re-drawn every 2.5-4 s in half the robots (ranges by rho, CP 6.2). Each wheel's current μ is readable by rewards (RR 11.2) and the turn limit (CP 7.2).
6. **Pushes as forces** on the trunk near the CG height: every 4-8 s, 0.08-0.12 s, 70 % sideways ±30°, 20 % long and gentle; force range by rho. Expose "push active or ended < 1 s ago" for `hip_need`.
7. **Rolling drag:** on each grounded wheel a force $c F_n$ against the wheel's rolling direction ($F_n$ = normal load, never the full contact force), $c$ from `calibration/rolling.json`, on from iteration 0. Fallback ramp only if flight above 3 m/s passes 7 % (CP 6.4).
8. **Observation noise** (CP 6.1), actor only, in raw units, applied before scaling: joint position ±0.01 rad, joint velocity ±0.5 rad/s, gravity ±0.05, wheel speed ±0.5 rad/s, gyro ±0.05 rad/s in 90 % of episodes and ±0.2 in 10 % (per-episode level, so it needs a custom noise term, not mjlab's static config), gyro bias ±0.01 rad/s per episode, encoder bias ±0.015 rad per robot. Official delayed actuators (1-4 sub-steps).
9. **Pose command** fixed at 0 (CP 7.2): keep the `base_pose` term and its 3 observation slots, all zeros.
10. **Terminations** (RR 12.1): tilt > 0.9 rad; any non-wheel body on the ground; CG below the hard floor for 3 steps (not within 0.3 s of a push); trunk front edge below 0.192 m. **Time-outs** (no penalty): episode end, leaving the terrain grid, NaN or blown-up state.
11. **Critic observation:** the clean frame plus true base velocity, height scan, contacts and forces, terrain patch history, payload descriptor, CG state. Predictor labels (P2) from the true state, reading the payload body.

**Done when.** `tests/test_env_*`: a forced NaN resets as a time-out; noise added in raw units (check the scale order); the gyro noise level is per episode; the payload is a child body and the stance CG height matches RR 4.1's table (0.354 / 0.398 / 0.440 / 0.451 m within 3 mm); each wheel's friction changes mid-episode; the drag force uses the normal load; leaving the grid times out; all tile types generate and are labelled.

---

## 6. WP4: commands and the deploy wrapper

**Goal.** What the driver asks for, how it reaches the robot, and the one wrapper module used both in training and in `final.pt`. **Spec:** CP 7, CP 12.4, CP A.3.

**Files.** `mdp/commands.py`, `deploy/wrapper.py`, `mdp/observations.py` (heading slots).

**Port from.** `cg_implementation`: `mdp/twofold_commands.py` (leash, dash, full-stick, skate, delayed yaw, speed-turn), `scripts/export_cg.py` (`DeployWrapper`, heading slots), `mdp/observations.py` (`joint_pos_heading_slots`).

**Steps.**
1. **Lanes, one draw per robot** per new target from the stage's table (CP 7.1), which sums to 100 %. Not sequential "and not the previous lane" draws: those shrink later lanes. Dash and full-stick replace the first segment of an episode.
2. **Shaping** (CP 7.2): ramp, leash (75 %, 1 m/s ahead), delayed turns, turn limit $\mathrm{clip}(a_{lat}/|v_x|, 0.3, 2.0)$ with $a_{lat} = \min(3.0, 0.9\,\mu_{min} g)$ per robot, sideways fade, obstacle limit $c_{obs}$, jumps (15 %).
3. **Command jitter** (CP 6.1): ±0.05 plus ±2 %, lightly smoothed, dead band ±0.05 → exactly 0. Keep the pre-jitter command for rewards.
4. **`deploy/wrapper.py`**: one module, TorchScript-compatible, **batched with per-robot state**, so training can run it for many robots and `final.pt` for one. Order: clamp → governor (if on) → 3 m/s² shaper → turn limit. It rewrites the command in **every** history frame. It resets its state on a back-filled first observation (every frame identical).
5. **Heading slots** (CP 7.1): in every segment of every lane, the heading error from the **noisy, biased** gyro (noise sampled inside this term) and the commanded yaw rate, written into the four wheel slots of `joint_pos`: $+k e$ left, $-k e$ right, $k = 2$, $|e| \le 0.5$ rad. `final.pt` computes the same from its inputs.
6. **Wrapper in the loop:** from S2, 40 % of straight segments pass through `deploy/wrapper.py` itself (the same import the exporter uses).

**Done when.** `tests/test_commands_*`: measured lane shares over 10,000 targets within 1 point of the table; no turn command breaks its robot's limit; the dead band returns exactly 0; the stop lane snaps to 0 and `stopping_speed` reads the release time; heading slots match between training and the exported wrapper for the same gyro and command stream; the wrapper state resets on a back-filled frame and two back-to-back episodes start identically.

---

## 7. WP5: the 44 rewards

**Goal.** Every term of RR exactly as written. **Spec:** RR 0-12.

**Files.** `mdp/gates.py`, `mdp/cg_state.py`, `mdp/self_clearance.py`, `mdp/rewards.py`, `config/dhav1w/reward_weights.py`.

**Port from.** `cg_implementation`: `mdp/rewards.py` and `mdp/cg_state.py` (many terms exist in older forms: compare each formula with RR before reusing; RR's "Changed" lines list what is different), `mdp/_numba_*.py`. `constrained_test`: `mdp/self_clearance.py`.

**Steps.**
1. **Gates first** (`gates.py`, RR 0.4): $G_{gait}$ (grace only for a single wheel, timed from the last allowed set), `leg_need` (kerb + 2 s rule, speed guard, $v_{roll}$ from WP2), `hip_need`, the struck-leg exemption $K_i$ (0.3 s after a strike), the strike detector (obstacle tiles only). One computation per step, cached, shared by every term.
2. **CG state** (`cg_state.py`): whole-system CG from the subtree COM (payload included), $h$ above the mean wheel-contact plane, $h_0$ per robot at reset, $d$, zones, $r_{box}$, $e_{box}$, $e_{quad}$, $\rho_{lat}$, $\rho_{lon}$. It must read the payload body: the branch version reads the base mass and breaks with a child body.
3. **Self-clearance**: pairs from RR 9.2 including thigh-trunk; analytic distances, not `mj_geomDistance`.
4. **The 44 terms** in `rewards.py`, one function each, named as in RR. Every function returns $f \ge 0$; the sign is in the weight. Event terms divide by $\Delta t$ (RR 0.2); `soft_landing` does not (RR 6.4).
5. **`reward_weights.py`**: 44 rows, weights from RR, ramps (`wheel_placement` −0.3 → −0.5), stage switches (`straight_yaw_bias` from S2, `wheel_slip_low_mu` −0.05 from S5a and −0.1 in S5c) read from the curriculum state. D3's yaw gate sits behind its flag.
6. **Numba kernels**: if ported, update the gap kernel's pair list and `tests/test_numba_gaps.py`.

**Done when.** RR 12.5's checklist passes as tests: scripted cheat policies score worse than honest driving; $G_{gait}$ cases; true-state reading under a large gyro bias; per-robot $h_0$ and mass; pre-jitter commands; every posture and CG term about 0 at the default stance for every payload corner; joint selections; the struck-leg exemption. Plus: each term's value at three hand-built states matches a hand calculation.

---

## 8. WP6: model and PPO

**Goal.** The actor with the CG predictor, the critic, and PPO settings. **Spec:** CP 3.3, CP 11, RR 0.2.

**Files.** `rl/cg_model.py`, `rl/cg_physics.py`, `rl/predictor.py`, `rl/window_rnn.py`, `config/dhav1w/rl_cfg.py`, `mdp/symmetry.py`.

**Port from.** `cg_implementation`: all four `rl/` files, `rl_cfg.py`, `mdp/symmetry.py`, `rl/_numba_layer_a.py`.

**Steps.**
1. Port the CG actor: physics wrapper (Layer A), P1, P2 (50-frame 1-D CNN), Layer C derived features, head, `CmdFFHead` (D3 flag). The blend scales P2 and Layer C only.
2. **Predictor gates** from CP 3.3 (velocity 0.25 / 0.50 m/s, contact 92 %, force 20 %, μ 0.25, CG height 2 cm, CG xy 1.5 cm, mass 1 kg), checked per speed band; blend 0 → 1 over 300 iterations after 50 passing iterations (at least 300 iterations of warm-up); stop at 2,000 if not passed.
3. Layer C needs each robot's stance CG estimate for the band (RR 4.1's $h_{hi}$ and $h_{lo}$ are relative to $h_0$): open decision D11, default an extra P2 output with $h_0$ from WP3 as its label.
4. **PPO** (CP 11): adaptive LR with KL target 0.005, clip 0.2, 5 epochs, 8 mini-batches, γ 0.99, λ 0.95; entropy 0.005 → 0.0012 linearly by iteration 3,000; LR floor (D7).
5. **Action noise** capped and floored separately for legs and wheels (legs ≤ 2.0, wheels ≤ 1.0; floors from S4: legs ≥ 0.2, wheels ≥ 0.1); log `Policy/std_legs` and `Policy/std_wheels`.
6. **Mirror augmentation** from iteration 0: maps for the 60-d frame (including the heading slots' sign), actions, critic terms, and the predictor's labels and outputs.
7. NaN guard on the update.

**Done when.** Mirror maps are involutions (mirror twice = identity) for every tensor; a mirrored state gives the mirrored action at initialisation; std caps and floors hold per group; the entropy schedule is correct at iterations 0, 1,500 and 3,000; the predictor gates read the right speed bands.

---

## 9. WP7: the curriculum machine

**Goal.** Stages, dials, gates, interlock, terrain levels, CG band and monitors. **Spec:** CP 2-5, CP 6.3, CP 8.1, CP 9, CP 10, CP 11 (noise watch).

**Files.** `mdp/curriculum/` (stage machine, statistics, dials, interlock, obstacle gate, row cap, CG band, monitors), `curriculum_cfg.py`.

**Port from.** `cg_implementation`: `mdp/twofold_curriculum.py`, `mdp/curriculums.py` (stage gates, ceiling reader, `cg_band_calibration`). `constrained_test`: the pooled 3-window gate.

**Steps.**
1. **Statistics** collected per step with CP 4.1's filters (settled steps, error against the target, flat tiles only for tracking, probe/skate/transition excluded), per band (top, slow, standing, sideways, turns, flight share, diagonal share), per lane (achieved speed), obstacle strikes with success / stall / fall.
2. **Decision every 350 steps**: pool the last 3 valid windows per dial; promote, hold or demote by CP 4.2 / 5 / 6.3 / 8.1; clear windows after a change.
3. **Interlock** (CP 3.1): demotions always (D7 limit), at most one promotion, 3-decision pause after any change, no promotion during a ramp or a noise rise, rotating priority $c_x$, $c_{obs}$, row cap, $c_y$, rho.
4. **Stages** S1-S5 with their limits (CP 2) and exits (CP 10), including the deployability gate and the MuJoCo exit checks (read from WP10's results files).
5. **Robust-first lock** (CP 6.3), **MuJoCo ceiling** (CP 4.3: never lowers a cap), **row cap** and per-robot terrain levels (CP 8.1).
6. **CG band** (CP 9.1): starting table, $h_0$ per robot, updates every 250 iterations from S2 (D1 rules), frozen in S5; written to the run folder and the checkpoint, never a shared file.
7. **Monitors** (CP 11, CP 12.1): noise watch per action group; per-lane achieved speed; a lane dropping more than 30 % over 300 iterations flags the run.
8. **Logging**: every dial, bar, pooled error, sample count, stage, interlock state and monitor under `Curriculum/...` in TensorBoard; one `[decision]` line per decision in the log.

**Done when.** CP 16's machinery tests pass: cap logic on made-up statistics; no statistic empty at the starting caps; interlock rules; predictor-gate logging; $c_{obs}$ stays in [2.0, $c_x$]; fast-obstacle tiles excluded from tracking gates.

---

## 10. WP8: runner and resume

**Goal.** Nothing is lost on `--resume`; every run is reproducible. **Spec:** CP 14.

**Files.** `rl/runner.py`.

**Steps.**
1. Save and restore everything in CP 14's list: caps and windows, interlock state, rho, stage, row cap, every robot's terrain level, $c_{obs}$, predictor weights, optimizer, blend and streak, entropy position, adaptive LR, CG band and its calibrator state, the MuJoCo ceiling.
2. Optimizer carried over by parameter name, never a fresh optimizer.
3. At run start, write `git_commit.txt` and `git_diff.patch` into the run folder.
4. Keep the deploy-contract assertion and `deploy.yaml` writing.

**Done when.** A 64-robot run saved at iteration 3 and resumed has identical curriculum state, terrain levels and optimizer moments (`tests/test_resume.py`).

---

## 11. WP9: export and deploy contract

**Goal.** `submission/final.pt` (TorchScript) and a `deploy.yaml` that describes it fully. **Spec:** README section 1, CP 12.4.

**Files.** `scripts/export_final.py` (replace with a port of `export_cg.py`), `deploy/mjlab_writer.py`.

**Steps.**
1. `final.pt` = `deploy/wrapper.py` + the CG actor; input (B, 50 × 60) term-major oldest-first; output (B, 16), deterministic.
2. Export limits: forward = the frozen cap, sideways 0.6, yaw 2.0, 3 m/s² acceleration and braking, turn limit; governor per D10.
3. `deploy.yaml` adds: the leg actuator curve, the CG band table and $\delta_{lo}$, the wrapper's state and its reset rule, history 50.
4. `--check` loads `final.pt` the way the organisers do and runs one episode.

**Done when.** `export_final.py --check` passes; `scripts/eval_hs_dhav1w.sh submission/final.pt` runs in a clean checkout; the exported wrapper and the training wrapper give identical outputs on a recorded episode.

---

## 12. WP10: checks outside training

**Goal.** The MuJoCo tests that choose the model. **Spec:** CP 12.

**Files.** `scripts/goal_watch.py`, `scripts/drift_battery.py`, `scripts/speed_sweep.py`, `scripts/audit/`, `scripts/_cog_overlay.py`.

**Port from.** `cg_implementation`: `scripts/cg_goal_probe.py`, `tb_layout.py`, `run_stats.py`. `ultimate_test`: `scripts/Terrain.py`, `_cog_overlay.py`. `constrained_test`: `scripts/deploy_audit.py`.

**Steps.**
1. **Goal watcher** every 200 iterations on the CPU (`CUDA_VISIBLE_DEVICES=`), clean and 2× noise: slow-ramp top speed (0 and 10 kg) → ceiling; full-stick through the exported wrapper; spot turn and sideways ratios; turn at speed; kerbs at 2 m/s and at $c_{obs}$; obstacle course at $c_x$; 250 N pushes; raw probes without the wrapper; μ 1.0 and 1.6 spot turns (D4). Gzip the CSVs.
2. **Drift battery** every 400 iterations; heading from the quaternion.
3. **Time-step check**, **leaderboard battery**, **self-collision sweep**, **deployability audit** (fix the audit's hard-coded 3.44 m/s and 70°), **stress test** (Terrain.py with physics randomisation off; 36+ seeds for the final pick), **speed sweep**, **reward budget**.
4. Four best folders, copied outside `logs/` with `params/`.
5. Port the CoG overlay for watching runs (fix its grey line: stance CG 0.354 m, not the 0.44 m base height).

**Done when.** One run of every check on a smoke-run export produces its results file in the run folder, and WP7 reads the stage-exit checks from it.

---

## 13. WP11: the pre-launch test suite

All of CP 16 and RR 12.5 as automated tests under `tests/`, plus the smoke run: 64 robots × 3 iterations, export, one MuJoCo run including the full-stick test. Then a 4,096-robot run of 100 iterations to measure iteration time and memory, and recompute the time budget (CP 2).

Run: `OMP_NUM_THREADS=1 /home/robotics/miniconda3/envs/dhav/bin/python -m pytest tests -x -q`.

---

## 14. WP12: launch and watching

1. Check the GPU is free (0.2 rule 5).
2. `scripts/train_doomsday.sh`: training (4,096 robots, decimation 4, `XT_NUMBA=1`, `PYTHONPATH` with numba), the goal watcher on the CPU, TensorBoard.
3. Watch, in this order: falls; `Curriculum/` dials and stage; per-lane achieved speed (the collapse alarm); `Policy/std_legs`, `Policy/std_wheels`; predictor gates; reward budget (RR 12.4); flight and diagonal share; goal-watch results.
4. Stop rule (CP 12.2): two audits in a row without improvement → stop, find out why, resume from the best stable model.

---

### 14.1 Monitoring the run (for the agent or person watching it)

**Where to look.** Run folder `logs/doomsday/doomsday/`: `launcher.log` (starts, resumes, exits), the newest `train_*.log` (one `[decision]` line every ~15 iterations, PPO block every iteration), `goal_watch.log` and `_goal/latest.json` (MuJoCo checks every 200 iterations), TensorBoard on :6006 (Custom Scalars tab). Record every check in `TRAINING_LOG.md` section 3, even "no change".

**Quick status (copy-paste):**
```bash
cd logs/doomsday/doomsday; L=$(ls -t train_*.log | head -1)
pgrep -af "mjlab/train.py" | grep -v pgrep            # alive?
grep "Learning iteration" $L | tail -1; grep "Iteration time" $L | tail -1
grep "\[decision\]" $L | tail -3                       # stage, c_x err, c_y, c_obs, rho, row, falls, blocked
grep -E "standing/drift|slow/err|standing/pose_err|interlock/rho_streak|std_legs|std_wheels" $L | tail -6
grep "\[goal\]" goal_watch.log | tail -2               # MuJoCo top speed, falls, self-contact
```

**What healthy looks like, and what to do when it isn't:**

| Signal | Healthy | If not |
| --- | --- | --- |
| Process | one `scripts/mjlab/train.py` | relaunch the same launcher command: it resumes |
| Iteration time | 11-13 s (4,096 robots) | check GPU throttling (README 8) |
| **Standing drift** (`xt_mon/standing/drift`) | **≤ 0.15 m/s** | **known failure (fixed in `5c11bd0`):** a forward creep at zero command. If it comes back above 0.3 m/s over two checks, check in MuJoCo (`eval_policy_dhav1w.py --vx 0.0 0.3`); look for a term whose gate depends on the robot's own speed |
| Slow-band error (`xt_mon/slow/err`) | ≤ 0.25 m/s | same as above; usually the same creep |
| rho (`[decision]` line) | rises in S1 to 0.5 (+0.025 per 2 healthy decisions) | read `interlock/rho_streak` and which health test fails: falls ≤ 8 %, slow band, standing drift, zone 4 < 1 % |
| Stage | S1 exits by about 2,000 iterations | at the time limit the run moves on and the log flags it; S1 stops the run only if the predictor gates failed |
| Falls | < 8 % (S1-S4), never rising over two checks | look at which tile group and lane (`xt_mon/falls/*`) |
| Forward top-band error | ≤ 14 % of target to promote | a cap stuck at hold for 80+ decisions is the S4 end condition, not a bug |
| Action noise `Policy/std_legs`, `std_wheels` | flat or falling; caps 2.0 / 1.0 | a 15 % rise over 300 iterations pauses promotions automatically (CP 11) |
| Predictor (`P2/*`, `p2_blend`) | blend 1.0 after the gates pass | `P2GatesNotMet` stops the run (exit 3): diagnose, don't force |
| Per-lane speed (`xt_mon/lane_v/*`) | full-stick and dash rise with the cap | a 30 % drop over 300 iterations flags the run (v2's collapse alarm) |
| MuJoCo (`[goal]`) | top speed rising, falls 0, self-contact False | the ceiling follows top speed + 0.3; kerbs and drift gate stage exits |

**Changing anything.** One small change at a time, only when a problem holds across two checks; write it in `TRAINING_LOG.md` (iteration, evidence, file old → new, why, what to watch); add a test that fails without it; commit and push to `doomsday`; stop the run (supervisor first, then `train.py`), relaunch the launcher (it resumes), and check two decision windows later. Revert a change that makes falls, top-band error, MuJoCo speed or stage progress worse over two checks.

## 15. Rules for agents taking a work package

- Read the CP and RR sections the package names, and this package, before writing code.
- Work only in the package's files. If you need a change elsewhere, say so in your report instead of making it.
- Port by reading with `git show`; never check out another branch.
- Every number comes from CP, RR, `curriculum_cfg.py` or `calibration/*.json`. If it isn't there, stop and report it as an open question.
- Write the package's tests first or alongside; the package is done only when they pass.
- Report at the end: files changed, tests added and their result, anything in the design you found ambiguous or wrong, and any deviation (there should be none without a decision in section 16).
- Don't commit unless the user asked for commits in this task.

---

## 16. Decision log

Every decision that changes the design or this guide, newest first.

| Date | Decision | By | Changed |
| --- | --- | --- | --- |
| 2026-11-27 | D1-D19 decided (table 0.4) and written into CP v2.6 and RR v2.4 | user | CP, RR, this guide |
| 2026-11-27 | Reward audit, confirmed bugs and safer weights applied: bank sign flipped; gait grace for a single wheel only; `leg_need` obstacle part needs a command and π = 0 with no command; tip margins from all four wheels; CG band upper side × 0.2; `wheel_placement` to −0.5; single-wheel cost 0.5; hip free band 10°; `wheel_slip_low_mu` half weight from S5a. Other audit proposals logged as D12-D19 | user | RR v2.3, CP v2.5 |
| 2026-11-27 | Audit of `cg_implementation` and `constrained_test` applied: predictor gates at v2's measured values; turn limit with friction, no 3.75 margin; strikes on obstacle tiles; crawl stall; off-grid and NaN time-outs; raw probes and lane monitors; struck-leg exemption; knee floor in turns; self-collision pairs; resume additions | team (user approved clear-cut fixes) | CP v2.4, RR v2.2 |
| 2026-11-27 | Pose command held at 0; measured leg actuator curve; lanes drawn once from a 100 % table; rolling resistance by drag force; heading error in wheel slots in every segment, wrapper state declared | user | CP v2.3, RR v2.1 |
