# xTerra DHAV-Hy test terrains on gym-quadruped (branch `gym`)

This branch is a self-contained copy of [gym-quadruped](https://github.com/iit-DLSLab/gym-quadruped) (IIT DLS lab,
Apache-2.0, upstream commit `097a8d6`, v1.1.8). It adds:

- the DHAV-Hy / `dhav1w` robot;
- the 32 test scenes Team 8914 built or imported (obstacle courses, soft ground, stairs, the 100 m dash lane, the
  endless steering lane, the 15/20/25 deg ramp course);
- **transmitter practice** (`practice.sh`): a step-by-step transmitter check, then you drive any policy on any scene
  (keyboard fallback);
- a runner that drives **any DHAV policy `.pt`** on these scenes and prints a result table.

It shares no code with the training repository. Copy a `.pt` here (or point at it), pick scenes, run.

> **This is not the organisers' evaluator.** It is a second, independent MuJoCo test bench. Use it for sanity
> checks across many terrains, videos, and policy-vs-policy comparisons under identical conditions. Leaderboard-style
> numbers come from the training repo's `Terrain.py` / `terrain_broad.py`.

---

## 1. Quick start

```bash
# Python >= 3.10 with: mujoco >= 3.1, torch, numpy, scipy, pyyaml, gymnasium, opencv-python, noise, h5py
# (the training env `dhav` already has all of them)
cd <this repo>
export PYTHONPATH=$PWD MUJOCO_GL=egl            # egl = headless; drop it when you want --render

./run_policy.sh policies/example/final.pt flat                    # one scene
./run_policy.sh /path/to/final.pt all                             # every scene (~31 x 15 s of sim)
./run_policy.sh /path/to/final.pt flat myo_dense dash100 -- --vx 4 --duration 20 --gamma 0.5
./run_policy.sh /path/to/model_2999.pt flat -- --deploy /path/to/deploy.yaml   # raw checkpoint
python examples/dhav1w_policy.py --policy /path/to/final.pt --scenes myo_mixed --render --realtime   # watch it
```

`run_policy.sh` passes everything after `--` to `examples/dhav1w_policy.py` and writes
`results/<policy>_<timestamp>.json`. Set `PY=...` to pick the interpreter, e.g. `PY=~/.conda/envs/dhav/bin/python`.

`policies/example/` holds a reference policy: the `curriculum_till_speed` submission (`final.pt`, `deploy.yaml`,
`MODEL_CARD.md`). It is the default for `--policy`, and its `deploy.yaml` is the fallback contract for a `.pt` that
comes without one.

---

## 2. Which `.pt` files work

| File | Example | How it is loaded |
|---|---|---|
| TorchScript export, MLP, 6-frame history | `submission/final.pt` of `main`, `curriculum_till_speed`, `ablation/symcritic` | `torch.jit.load`. Input 360 = 6 x 60. The command clamp and wheel lock inside the export stay active |
| TorchScript export, 1 frame | `ablation/nohist` final.pt | Input 60 |
| TorchScript export, 50 frames | `ablation/his50` final.pt | Input 3000 |
| TorchScript export, recurrent (LSTM / GRU) | `lstm_final` final.pt | Width found by probing. `reset_state(1)` is called at every spawn if the module has it |
| Raw rsl-rl checkpoint with an MLP actor | `logs/.../model_2999.pt`, `submission/final_weights.pt` | `actor_state_dict["mlp.*"]` is rebuilt as Linear + ELU. The command is clamped here to `deploy.yaml`'s `twist_command` ranges, because a raw checkpoint has no clamp of its own |
| Raw checkpoint whose actor has an RNN / encoder | HIM / LSTM `model_N.pt` | **Refused** with a message. Export it with its own branch's `scripts/export_deploy.py`, then pass the `final.pt` |

**History length is taken from the policy, not from `deploy.yaml`.** The input width is read from the first weight
matrix, or found by trying 60 x {6, 1, 50, 2..64} for TorchScript and recurrent modules. It must be a multiple of the
60-d frame. If `deploy.yaml` disagrees, the runner prints `[policy] deploy.yaml says history_size 6, the policy takes
3000 = 50 x 60: using 50` and uses the policy's value.

**`deploy.yaml` lookup order:**
1. `--deploy`;
2. `deploy.yaml` next to the `.pt`;
3. `../deploy.yaml`;
4. `../submission/deploy.yaml`;
5. `policies/example/deploy.yaml`.

All team branches use the same 60-d frame, gains, action scales and default stance, so the bundled file is correct
for any of them, except for its `history_size`, which is overridden as above. Pass `--deploy` if a branch ever changes
gains, scales or the stance.

**What the observation frame must be.** `deploy.yaml` (schema v2) must list the terms in exactly this order:
`velocity_commands(3) base_ang_vel(3) projected_gravity(3) joint_pos_rel(16) joint_vel_rel(16) last_action(16)
pose_commands(3)`, with `history_layout: term_major_oldest_first`. A policy with a different observation set (for
example one with linear velocity or a height scan) is refused by an assertion.

---

## 3. What happens in one run

For each scene, `examples/dhav1w_policy.py`:

1. **Builds the world.** `QuadrupedEnv(robot='dhav1w', scene=<name>, sim_dt=0.0005)` includes
   `gym_quadruped/robot_model/dhav1w/xmls/dhav1w.xml` into `scene_<name>.xml`. The model file is the organisers'
   evaluation MJCF, copied unchanged. The combined file is written to `gym_quadruped/utils/mujoco/assets/dhav1w-<name>.xml`
   (generated, git-ignored).
2. **Applies difficulty `--gamma`** (section 5). If gamma > 0, the payload crate is added as a child body of `base`
   and the model is recompiled; ids are checked to be unchanged.
3. **Spawns the robot.** The robot is placed at (0, 0), facing +x, in the default stance from `deploy.yaml`. The base
   height is set to `init_pos_z` (0.45 m) above the ground directly underneath, found with a ray cast that sees only
   the terrain. The wheel friction is set to `(--friction, 0.02, 0.01)`, the same as the MJCF.
4. **Runs the policy at 50 Hz** (`policy_dt` 0.02 s = 40 physics steps of 0.5 ms):
   - **Observation:**
     - the frame is built as in the team's `sim2sim_mujoco_dhav1w.py`;
     - gyro is the body angular velocity in the base frame;
     - projected gravity is `R^T (0,0,-1)`;
     - joint positions are relative to the default stance, with the wheel positions zeroed;
     - each term is clipped and scaled per `deploy.yaml`;
     - the history is filled with the first frame at spawn, then shifted;
     - the frames are concatenated term-major, oldest first.
   - **Action, 16-d:** legs get `default_q + a * scale` as position targets; wheels get `a * scale` as velocity
     targets, clipped to +/-45 rad/s. A non-finite action is replaced with zeros.
   - **Torque at every physics step:**
     - legs `kp (q* - q) - kd dq`, wheels `kd (w* - w)`;
     - gains from `deploy.yaml`: kp 40, kd 1 on the legs, kd 0.5 on the wheels;
     - then the result is clipped by the actuator law (`--actuator`).
5. **Holds the heading.** While the commanded `wz` is about 0, `wz = clip(2.0 * yaw error, deploy wz range)`. This
   copies `HeadingHold` from Terrain.py / sim2sim. The policy has no heading input, so without it a payload offset
   or uneven friction turns into drift. Turn it off with `--no-heading-hold`.
6. **Ends the run** at the first of these:

| End | Counts as | Rule |
|---|---|---|
| `tilt NN deg` | **FELL** | Base pitch or roll above 70 deg, the scored fall criterion |
| `body contact: base, ...` | **FELL** | Anything other than legs or wheels touches the terrain (`QuadrupedEnv._check_for_invalid_contacts`) |
| `left the terrain` | ok | The base left the scene's bounds |
| `reached x = N m` | ok | `--stop-x` was reached, e.g. the end of a course |
| `time limit` | ok | `--duration` seconds of simulated time |

### Actuator laws (`--actuator`)

| Law | Legs | Wheels |
|---|---|---|
| `measured` (default) | **Official XTerra o40 curve**: hip/thigh `|tau| <= min(38.71, 53.34 - 0.9759|w| - 0.04997 w^2)`, 0 at |w| >= 24.3 rad/s; knee twice the torque at half the speed (77.42 N·m, 12.15 rad/s). The same limit applies when braking (flipped curve, the training law) | Linear DC law from `deploy.yaml` (14 N·m, 45 rad/s) |
| `trained` | mjlab `dc_motor_clip`, linear DC law with the `deploy.yaml` saturation, velocity limit and effort | Same |

---

## 4. Command-line reference (`examples/dhav1w_policy.py`)

| Flag | Default | Meaning |
|---|---|---|
| `--policy` | `policies/example/final.pt` | Any `.pt` (section 2) |
| `--deploy` | auto | `deploy.yaml` (section 2 lookup order) |
| `--scenes` | `flat` | One or more scene names (section 6), or `all` |
| `--vx --vy --wz` | 3.0 0 0 | Constant command (m/s, m/s, rad/s). Declared ranges: vx -1.5..5.5, vy +/-1, wz +/-1.5 |
| `--duration` | 15 | Simulated seconds per scene |
| `--stop-x` | none | End once the robot has gone this far along +x |
| `--gamma` | 0 | Robot-side difficulty 0..1 (section 5). The terrain does not change |
| `--seed` | 0 | Seed for gamma's random parts, and the `dash_endless` layout |
| `--density` | 1.0 | `dash_endless` obstacle density 0..1 |
| `--friction` | 0.8 | Wheel friction. Patches with their own contact priority (slippery, mj_soft, ice, mud) override it |
| `--actuator` | `measured` | `measured` or `trained` (section 3) |
| `--no-heading-hold` | off | Disable the heading hold |
| `--render` / `--realtime` | off | MuJoCo viewer, optionally paced to real time |
| `--json FILE` | none | Also write the result rows as JSON |

**Output columns:**
- `time s`: time at the end of the run;
- `dist x m`, `drift y`: displacement of the base from the spawn point;
- `yaw`: heading change in degrees;
- `mean vx`: `dist_x / time`, including the start-up;
- `vx>2s`: mean body-frame forward speed after the first 2 s, **the sustained speed**;
- `min h`: lowest base height above the terrain directly below;
- `tilt`: maximum tilt in degrees;
- `sat %`: share of physics steps in which at least one joint hit its torque limit;
- `result`: `ok` or `FELL`, with the end reason.

The JSON also records `policy_kind` (torchscript or checkpoint), `history` and the `deploy.yaml` used.

---

## 5. Difficulty `--gamma` (robot-side randomisation)

Each gamma maps to the same robot as in `Terrain.py::get_gamma_dr_params` and its run loop. A given `--seed` gives the
same robot on every scene.

| Item | At gamma g |
|---|---|
| Payload | 10 g kg crate (0.18 x 0.14 x 0.09 m), rigidly attached at (+7g, +7g, +10+4g) cm from the base origin, so the COM shifts forward and to the left |
| Wheel friction | Per wheel 0.8 + (-0.45, +0.15, -0.20, -0.55) g (FL, FR, RL, RR). Torsional and rolling x(1-0.5g). From t = 3 s, redrawn every 2.5-4 s around 0.8 + (-0.55, +0.15, -0.20, -0.50) g +/- 0.25 g, clipped to 0.15..1.25 |
| Ground patches with their own contact | mu x (1 - 0.25 g) (our addition) |
| Motor | kp, kd x(1 +/- 0.20 g); torque limit x(1 - 0..0.15 g) |
| Body | Link masses and inertias x(1 +/- 0.06 g); joint damping x(1 +/- 0.15 g) |
| Actuation delay | round(2 g) physics steps (0.5 ms each) |
| Sensors | Leg encoder bias +/-0.025 g rad; observation noise 0.5 g x the `deploy.yaml` noise |
| Pushes | 250 g N sideways (random side) for 0.1 s at t = 5 s, then every 6 s (only when g > 0.05) |

gamma 0 is the nominal robot. The line `[scene] gamma ...` printed per scene shows every drawn value.

---

## 6. The scenes (32)

All courses run along **+x from a flat start at x ≈ 0**, unless stated otherwise. Heights are above z = 0. The PS
envelope is obstacles up to about 10 cm, so scenes with taller features (stairs, steps h10-h20, the hill, the ramp)
are stress tests outside the brief. Expect a PS policy to stop or fall there.

### 6.1 Upstream gym-quadruped scenes

| Scene | What it is |
|---|---|
| `flat` | Infinite plane |
| `perlin` | Procedural Perlin-noise heightfield (fixed seed 10) |
| `random_boxes` | Randomly rotated boxes scattered on flat ground, sized from the hip height (taller than the PS 10 cm envelope) |
| `random_pyramids` | Random stepped pyramids, 8 cm+ per step (fixed seed) |
| `stairs` | Steps 5 cm high with 10 cm treads, from x = 1.1 m |
| `ramp` | Single ramp tilted about 23 deg (steep; the example policy falls) |
| `slippery` | 6 m pad at mu 0.8, then 26 m of ice at mu 0.03 (priority patch, so `--friction` does not apply), 1 m wide |

### 6.2 Contact physics: `mj_soft` (`examples/make_contact_scenes.py`)

The geometry is flat; only MuJoCo contact parameters change. Each patch has priority 2, so its own solref, solimp
and friction apply. Course along x:

| x (m) | Surface | solref | solimp | mu |
|---|---|---|---|---|
| 0-4 | Hard start | 0.02 1 | 0.9 0.95 0.001 | 0.8 |
| 4-10 | Turf | 0.02 1 | 0.8 0.95 0.01 | 0.8 |
| 10-16 | Soil | 0.05 1 | 0.5 0.95 0.03 | 0.7 |
| 16-22 | Mud | 0.1 0.5 | 0.1 0.95 0.05 | 0.4 |
| 22-28 | Rubber (bouncy) | 0.02 0.3 | 0.9 0.95 0.001 | 1.0 |
| 28-40 | 1 m checkerboard of hard and mud squares | | | |

Run it with `--stop-x 40 --duration 25`.

### 6.3 Google DeepMind terrains (`examples/import_deepmind_scenes.py`)

| Scene | Source | What it is |
|---|---|---|
| `mjflat` | MuJoCo Playground | Their flat floor |
| `mjp_rough` | MuJoCo Playground, rss2025 locomotion rough scene | 20 x 20 m noise heightfield, up to 5 cm, about 8 cm sample spacing, flat apron around it. Their floor `priority="1"` is removed so that `--friction` still governs |
| `mjpc_hill` | MuJoCo MPC quadruped "hill" | 10 x 10 m fractal heightfield up to **1 m** (far outside the PS) |

The heightmaps, textures and Apache-2.0 licences are copied to `gym_quadruped/robot_model/external/`.

### 6.4 myoassist.terrains generator (`examples/import_myoassist_scenes.py`, `make_dense_scene.py`)

These are 8 m tiles with 0.5 m flat connectors and an 8 m flat start pad. Every parameter was re-chosen for the DHAV
PS envelope.

| Scene | Content (about 34 m courses) |
|---|---|
| `myo_obstacles` | 4 tiles of boxes 2.5-10 cm tall, 0.15-0.5 m footprint, 0.4 per m² |
| `myo_boulders` | 4 tiles of half-buried ellipsoid rocks, radii 4-10 cm, 0.3 per m² |
| `myo_rough` | 4 tiles of natural rough ground (hills, pits, terraces), 10 cm peak to trough |
| `myo_stones` | Stepping-stone plates 5 / 8 / 10 / 10 cm, 0.6 m wide, jittered grid |
| `myo_slopes` | Up and down ramps of 5 / 8 / 12 / 15 deg |
| `myo_waves` | Sinusoidal ground, 5 cm amplitude, 1.5 m period, 60 x 60 m |
| `myo_mixed` | One course through everything: obstacles, boulders, rough, stones, 8 deg slope |
| `myo_dense` | `myo_mixed` at 3x density: obstacles 1.2 per m², boulders 0.9 per m². Tiles in order: dense obstacles, dense boulders, rough, 8 cm stones, 8 deg slope, dense obstacles. Used for the team's videos |

### 6.5 quadruped-robotics-stack (`examples/import_qrs_scenes.py`)

Only the terrain from the Go2 scenes is kept; the robot, sensors and options are dropped.

| Scene | What it is |
|---|---|
| `qrs_stairs` | Stairs and ledges course (easy, mid and hard stairs, with descents) |
| `qrs_steps_h03` .. `qrs_steps_h20` | Four solid steps of 3 / 4 / 5 / 10 / 15 / 20 cm, 0.30 m treads, then a long platform |
| `qrs_office` | Office room with furniture |
| `qrs_rough` | Vision-env generator baked at full difficulty: 12 x 12 m heightfield up to 0.18 m plus boxes, with a flat floor around it |
| `qrs_rough_surface` | `qrs_rough`'s heightfield alone, without the boxes |

### 6.6 Team-built steering lanes

**`dash100`** (`examples/make_dash_lane.py`) is a fixed 100 m x 4 m lane. Every feature is at most 10 cm, and the
lane has a run-out to 130 m. Two layouts force steering:
- **corridor:** a winding drivable corridor `--gap` wide (default 1.0 m; the robot is 0.58 m wide), with obstacles
  everywhere else;
- **gates:** rows of obstacles across the lane, each with one opening that shifts 0.5-1.2 m sideways every 2.5-3.5 m.

A grid search proves that a robot-wide path exists through every block.

| x (m) | Base surface | Layout | Obstacles |
|---|---|---|---|
| 0-6 | Flat start | – | – |
| 6-20 | Fine rough (Playground) | Corridor | Boulders, boxes, plates |
| 22-36 | Natural rough (myoassist) | Gates | Boxes, boulders, logs; plates between |
| 38-52 | Rolling (Perlin) | Corridor | Boxes, boulders, logs, plates (dense) |
| 54-66 | Flat | Gates | Boxes, boulders; plate field |
| 68-80 | Rough patches (qrs) | Corridor | Everything, tightest |
| 82-88 | Soil 82-85, mud 85-88 | Corridor | Boulders, boxes |
| 88-91 | Ice, mu 0.03 | Clear | None (hold straight) |
| 91-95 | Split ice (left half) | Gates | One box gate |
| 96 | 10 cm drop | | |
| 100 | Finish line | | |

Obstacle types:
- box: 6-10 cm;
- boulder: half-buried ellipsoid, 5-10 cm;
- log: lying cylinder, 8-10 cm;
- plate: 3-5 cm, drive-over.

**A straight-line command will hit obstacles on this lane.** It is a steering course: drive it with teleop or a
scheduled command, and use `--stop-x 100`.

**`dash_endless`** (`examples/endless_lane.py`) is an endless 4 m lane made of seven 25 m tiles plus the 46.5 m ramp tile `H ramps` (6.7). When a tile is 8 m
behind the robot, it jumps to the front with a **new random layout** (corridor or gates, a robot-wide path
guaranteed).

| Tile | Ground | Layout |
|---|---|---|
| A sand | Shape of `mjp_rough`, at most 4 cm | Corridor |
| B rough grass | Shape of `myo_rough` | Gates |
| C uneven grass | Perlin hills | Corridor, dense |
| D grass | Flat | Gates |
| E road | Shape of `qrs_rough_surface` | Corridor, tightest |
| F | Soil, mud, then marble ice (mu 0.03) | Ice section clear, then one gate |
| G | Concrete ramp 0 to 10 cm, plateau, 10 cm drop | Corridor |

The runner calls `EndlessLane.update()` every policy step, so the lane is live in plain runs too. `--seed` picks the
layout sequence and `--density` thins the obstacles (0 = none). Built files: `scene_dash_endless.xml`, plus `.npz`
(heightfields) and `.json` (slot table, 1113 obstacle slots).

### 6.7 Ramp course: `ramps` and the endless lane's tile `H ramps` (`examples/ramps.py`)

Up 15, 20 and 25 deg, then down 15, 20 and 25 deg. Each ramp is 4 m measured along the slope, with a 4 m flat landing
after each one. No obstacles, 4 m wide, **no side walls** (driving off the raised part is a fall).

| Local x (m) | Segment | Height (m) |
|---|---|---|
| 0-2.00 | Flat lead-in | 0 |
| 2.00-5.86 | **Up 15°** | 0 → 1.04 |
| 5.86-9.86 | Flat | 1.04 |
| 9.86-13.62 | **Up 20°** | 1.04 → 2.40 |
| 13.62-17.62 | Flat | 2.40 |
| 17.62-21.25 | **Up 25°** | 2.40 → 4.09 |
| 21.25-25.25 | Flat top | 4.09 |
| 25.25-29.11 | **Down 15°** | 4.09 → 3.06 |
| 29.11-33.11 | Flat | 3.06 |
| 33.11-36.87 | **Down 20°** | 3.06 → 1.69 |
| 36.87-40.87 | Flat | 1.69 |
| 40.87-44.50 | **Down 25°** | 1.69 → 0 |
| 44.50-46.50 | Flat | 0 |

The surface is solid boxes: blocks under the flats and a 0.4 m plank for each ramp, whose top face runs exactly from
one landing edge to the next. The only discontinuities are the changes in slope. Wheel friction 0.8 is above
tan 25° = 0.47.

- **`ramps`** (`examples/make_ramp_scene.py`): the course on its own. The robot spawns at x = 0, the first ramp starts
  at x = 2, and there is flat ground after x = 46.5. Run it with
  `--scenes ramps --vx 2 --duration 40 --stop-x 47`.
- **`dash_endless` tile `H ramps`:** the 8th tile of the endless lane, 46.5 m long (the others are 25 m). It is
  shuffled in between the other tiles like any tile, with signs "RAMPS UP 15/20/25" and "RAMPS DOWN 15/20/25". The lane
  now supports tiles of different lengths. The obstacle slots and layouts of tiles A-G are unchanged: the lane was
  rebuilt with its original `--seed 0 --gap 0.8 --density 1.3`.

Change the angles or lengths in `examples/ramps.py` (`ANGLES`, `RAMP_SLOPE_LEN`, `FLAT`), then rerun
`python examples/make_ramp_scene.py` and `python examples/endless_lane.py --seed 0 --gap 0.8 --density 1.3`.

### 6.8 Rebuilding or re-seeding scenes

The built scene files are committed, so nothing below is needed just to run.

```bash
python examples/make_dash_lane.py --seed 3 --gap 1.3 --density 0.7   # new dash100 layout
python examples/endless_lane.py --seed 1 --gap 1.0 --density 1.0      # rebuild dash_endless
python examples/make_contact_scenes.py                               # mj_soft
python examples/make_ramp_scene.py                                   # ramps
python examples/import_deepmind_scenes.py                            # needs the mujoco_playground + mujoco_mpc clones
python examples/import_myoassist_scenes.py --seed 7 --src <myoassist.terrains clone>
python examples/make_dense_scene.py                                  # needs the myoassist.terrains clone
python examples/import_qrs_scenes.py --rough-seed 3                  # needs the quadruped-robotics-stack clone
```

The import scripts default to `~/Desktop/code/xterra/<clone>`. Pass `--src` / `--qrs` or edit the `DEFAULT_*`
constant on another machine.

To add your own scene, drop a `scene_<name>.xml` (world only: geoms, lights, materials, no robot) into
`gym_quadruped/robot_model/`. `QuadrupedEnv` then finds it by name: `--scenes <name>`.

---

## 7. Practice driving with the transmitter (or keyboard)

```bash
cd <this repo>
./practice.sh <policy.pt>                    # endless lane (with the ramp tile)
./practice.sh <policy.pt> ramps              # ramp course
./practice.sh <policy.pt> myo_dense --gamma 0.5
./practice.sh <policy.pt> flat --keyboard    # no transmitter
```

`practice.sh` finds a Python that has mujoco, torch, pyyaml and pyserial (or uses `PY=...`). It runs the transmitter
check, then opens the viewer. If the check fails, it asks whether to drive with the keyboard instead.

### 7.1 The transmitter check: `python rc/rc_check.py`

The check walks the chain from the laptop outwards and **stops at the first broken link** with numbered fixes. Exit
code 0 means ready.

| Step | Checks | Typical failure → what it tells you |
|---|---|---|
| 1 | pyserial installed | `pip install pyserial` |
| 2 | USB-serial device present (CP210x / CH34x / FTDI / native) | Charge-only cable, no data; try another port, no hub |
| 3 | Permission | Not in `dialout`: `sudo usermod -aG dialout $USER`, then log out and in |
| 4 | Port free | Names the program holding it (teleop, Terrain.py, serial monitor) |
| 5 | Bytes arrive | Kernel USB errors (`status: -71`), "readiness but no data": bad cable or port, or the receiver browning out the board |
| 6 | rc_reader frames at ~100 Hz, checksums, no restarts | **Only zero bytes = the ESP32 is not running** (power, short, reset); garbage = wrong sketch or baud; restarts = power dips |
| 7 | Pulses on CH1, CH2, CH4 | All channels silent: transmitter off or receiver not bound (LED blinking); some silent: a loose signal wire |
| 8 | Calibration file, sticks at rest | Missing: `python rc/rc_calibrate.py`; off centre: trims or recalibrate |
| 9 (`--sticks`) | Guided test: each stick direction must produce its command and return to 0 | Dual-rate switch, calibration |

Other modes: `--live` shows the live command until Ctrl+C. `python rc/rc_calibrate.py` runs the full calibration, and
`--raw` shows raw pulse widths. The firmware is `rc/firmware/rc_reader.ino` (ESP32, 115200 baud, receiver CH1-CH6 on
GPIO 32, 33, 25, 26, 27, 14; receiver powered from 5 V / VIN, never 3V3, with grounds shared). The calibration lives
in `~/.config/xterra/rc_calibration.json` (or `XT_RC_CAL`), so it carries over between checkouts.

**A hot ESP32 is a wiring fault** (5 V on 3V3, a short, or a pin driven from 5 V). Unplug it at once. Test it with
USB only: it should stay cool and step 6 should pass.

### 7.2 Driving: `examples/teleop.py`

It uses the same physics and policy adapter as the runner, so any `.pt` works, and it accepts `--gamma`, `--seed`,
`--density` and `--actuator`. The camera follows the robot. The HUD shows the command source, the command, the
measured vx / vy / wz, the distance, falls and the simulation speed relative to real time.

| Input | Control |
|---|---|
| Transmitter, Mode 2 | Right stick up/down = vx; right stick left/right = vy; left stick left/right = wz. Let go of all sticks to start. The command is clipped to the policy's declared ranges |
| Keyboard (whenever the transmitter is not driving) | Up / Down: vx ±0.5. Page Up / Page Down: vy ±0.25. Left / Right: wz ±0.25. End: stop. Home: reset |

A fall (tilt > 70°) is counted and the robot resets after 2 s. While no turn is commanded, the heading hold keeps the
robot straight. On `dash_endless`, `[LANE]` lines report tiles, 100 m splits and obstacles touched.

## 8. Videos

```bash
python examples/record_video.py --policy /path/final.pt --scene myo_dense --schedule mixed --out clips/dense.mp4
python examples/record_video.py --scene flat --schedule straight --vx 5.5 --duration 18 --out clips/flat.mp4
```

The recorder uses the same physics and policy loop as the runner, at gamma 0 with the official curve. It adds an
offscreen chase camera at 1280x720 and 50 fps, an overlay (command vs measured vx, vy, wz), and an end card (OK or
FELL). Next to the MP4 it writes a JSON with per-segment tracking: the mean measured velocity, skipping the first 1 s
of each segment.

The `mixed` schedule, 31 s, every value inside the declared ranges:

| Time | Command |
|---|---|
| 0-3 s | Forward 3 |
| 3-9 s | Sideways +1 then -1 |
| 9-15 s | Spin +1.5 then -1.5 |
| 15-27 s | Arc, diagonal, then combined |
| 27-29 s | Reverse -1.5 |
| 29-31 s | Stop |

Needs `ffmpeg` on PATH.

---

## 9. Reference results (example policy, smoke run)

`./run_policy.sh policies/example/final.pt all -- --vx 3 --duration 4`, gamma 0, measured curve, 2026-12-02. This is
a 4 s smoke test to show what each scene does. It is not a benchmark.

| Scene | dist x m | vx>2s | Result | Notes |
|---|---|---|---|---|
| flat / mjflat / mj_soft / slippery | 10.9 | 2.9-3.05 | ok | |
| perlin / mjp_rough | 9.5-9.8 | 2.6-2.8 | ok | |
| myo_* (all 8) | 10.7-10.9 | 2.9-3.05 | ok | 4 s only reaches the first tile; use `--duration 20 --stop-x 38` |
| qrs_rough / qrs_rough_surface / steps h03-h05 | 9.9-10.8 | 3.0 | ok | |
| dash100 / dash_endless | 10.2-10.4 | 2.7-2.8 | ok | Obstacles start at x = 6 m |
| random_boxes | 8.7 | 2.2 | ok | Boxes taller than the PS envelope |
| qrs_stairs | 8.6 | 2.2 | ok | |
| qrs_steps_h10 | 4.4 | 1.6 | ok | Slows at the 10 cm step |
| random_pyramids / stairs / h15 / h20 / mjpc_hill / qrs_office | 0.2-7.9 | ≈0-1.5 | ok (stuck) | Outside the PS envelope |
| ramp | 5.0 | – | **FELL** (tilt 74 deg) | 23 deg ramp |

Other policy types were checked on `flat`, all loading and running:
- raw checkpoint `final_weights.pt`;
- 1-frame (60-d) and 50-frame (3000-d) checkpoints;
- a recurrent TorchScript module with `reset_state`.

---

## 10. How this relates to the team's other test tools

| | This bench | `Terrain.py` / `terrain_broad.py` (training repo) | mjlab training env |
|---|---|---|---|
| Simulator | MuJoCo, 0.5 ms, plain `mj_step` via gym-quadruped | MuJoCo, 0.5 ms (organiser-style viewer and evaluator) | mjlab / MuJoCo Warp, GPU, batched |
| Robot model | Evaluation MJCF `dhav1w.xml`, unchanged | Same MJCF | mjlab asset (`dhav1w_constants.py`) |
| Leg motor | Official curve (`measured`) or linear DC | Official curve (`XT_ACT_LAW`) | Official curve, flipped braking |
| Terrain | 31 fixed or seeded scenes listed above | Its own procedural stress terrain, gamma-scaled | Training curriculum terrains |
| Difficulty | `--gamma`: robot only, same mapping | gamma: robot + terrain | ADR |
| Heading hold | Yes (stiffness 2.0) | Yes | Heading command |
| Fall | Tilt > 70 deg or body–ground contact | Same tilt rule | Termination terms |

Known differences, so that results are not over-read:
- **No sensor delay.** Observations are fresh every 20 ms. Training and S5+ gates use 20-40 ms of latency.
- **Self-contacts are not reported.** Collisions between two robot parts are ignored by the termination check, but
  are still simulated.
- **Contact settings.** Wheel friction combines with the ground by MuJoCo's rules. The wheels have priority 1, so the
  wheel's friction governs unless a patch has priority 2.
- **Fixed procedural terrain.** `perlin`, `random_boxes` and `random_pyramids` use gym-quadruped's fixed seed 10: the
  same terrain every run.

---

## 11. File map

```
XTERRA_GYM.md                       this file
run_policy.sh                       any .pt -> scenes -> table + results/*.json
policies/example/                   reference final.pt + deploy.yaml + MODEL_CARD.md (curriculum_till_speed submission)
examples/dhav1w_policy.py           the runner: loader, observation and action adapter, actuator laws, gamma, heading hold
examples/record_video.py            MP4 recorder with command schedules and overlay
examples/teleop.py                  drive any .pt yourself: transmitter or keyboard, any scene
practice.sh                         transmitter check + teleop in one command
rc/rc_check.py                      step-by-step transmitter / ESP32 / receiver check with fixes
rc/_rc_input.py, rc/rc_calibrate.py RC reader, safety rules, calibration (copied from ultimate_test)
rc/firmware/rc_reader.ino           ESP32 firmware
examples/ramps.py                   ramp course geometry (15/20/25 deg up and down)
examples/make_ramp_scene.py         ramps
examples/endless_lane.py            dash_endless builder + EndlessLane runtime
examples/make_dash_lane.py          dash100 builder (also the shared heightfield helpers)
examples/make_contact_scenes.py     mj_soft
examples/make_dense_scene.py        myo_dense
examples/import_deepmind_scenes.py  mjflat, mjp_rough, mjpc_hill
examples/import_myoassist_scenes.py myo_*
examples/import_qrs_scenes.py       qrs_*
gym_quadruped/robot_cfgs.py         + 'dhav1w' entry: wheel collision geoms as feet, IMU names, hip height 0.44049
gym_quadruped/robot_model/dhav1w/   DHAV-Hy MJCF + meshes, unchanged copy, xTerra licence (see its LICENSE)
gym_quadruped/robot_model/scene_*.xml  the scenes above (+ .json / .npz for the lanes)
gym_quadruped/robot_model/external/ heightmaps, textures and licences of imported scenes
gym_quadruped/utils/mujoco/terrain.py  one-line numpy >= 2 fix in add_world_of_pyramid
(the rest)                          upstream gym-quadruped, unchanged
```

Changes to upstream code are limited to the `dhav1w` entry in `robot_cfgs.py` and the numpy fix in `terrain.py`.
Everything else is new files.

**Licences:**
- gym-quadruped: Apache-2.0 (upstream; its pyproject declares it).
- Imported terrains: their own Apache-2.0 licences, kept in `robot_model/external/`.
- DHAV-Hy robot description: xTerra Robotics' licence in `robot_model/dhav1w/LICENSE`, all rights reserved, for
  competition use. Keep this repository private.
