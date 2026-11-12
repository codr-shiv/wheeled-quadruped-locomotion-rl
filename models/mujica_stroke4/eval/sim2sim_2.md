# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/final.pt`
- scene: `xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml`
- cmd_vel: `[4.0, 0.0, 0.0]`
- cmd_pose: `[0.0, 0.0, 0.0]`
- has_pose_cmd: `True`
- pose_nominal_height: `0.44049`
- pose_height_is_deviation: `True`
- actuator_model: `auto`
- raw_action_clip: `100.0`
- body_mass: `22.91382075`
- robot_mass: `22.913820750000003`
- spawn: `[0.0, 0.0, 0.45]`
- spawn_yaw: `0.0`
- payload_kg: `0.0`
- payload_com_z: `0.1`
- self_contact_pairs: `{}`
- self_clearance_pair: `FL_calf_collision1 | trunk_collision`
- duration: 15.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint FL_wheel_joint spends 98.9% of the run on the torque-speed bound (peak unmet 3.2 N.m) |
| WARN | Joint speed vs no-load speed | RL_wheel_joint peaks at 43.1 rad/s = 96% of its 45.00 rad/s no-load speed |
| PASS | Joint-limit margin | RL_calf_joint comes within 491 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FR_wheel_joint peaks at 13.5 N.m = 97% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 12.6) |
| PASS | Peak contact force | RR_wheel_collision peaks at 334 N = 1.5 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.01 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| PASS | Torque spectral content | FL_wheel_joint has 3.9% of its torque power above the 25 Hz control Nyquist (dominant 3 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RR_calf_joint peaks at 30134 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| PASS | Forward-velocity tracking | commanded 4.00 m/s, achieved 3.94 m/s (mean error 0.06 m/s) |

## Totals

- peak mechanical power: 876 W
- mean mechanical power: 454 W
- mechanical energy: 6807 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 14.8 N.m | 37% | 0.0% | 1.6 rad/s | 9% | 767 mrad | 632 |
| FL_thigh_joint | 23.4 N.m | 58% | 0.0% | 7.6 rad/s | 40% | 1456 mrad | 1903 |
| FL_calf_joint | 28.2 N.m | 35% | 0.0% | 6.9 rad/s | 73% | 580 mrad | 2990 |
| FL_wheel_joint | 13.4 N.m | 96% | 98.9% | 41.0 rad/s | 91% | n/a | 71 |
| FR_hip_joint | 17.2 N.m | 43% | 0.0% | 1.6 rad/s | 8% | 721 mrad | 700 |
| FR_thigh_joint | 22.4 N.m | 56% | 0.0% | 7.1 rad/s | 37% | 1558 mrad | 2272 |
| FR_calf_joint | 32.2 N.m | 40% | 0.0% | 5.5 rad/s | 58% | 580 mrad | 2716 |
| FR_wheel_joint | 13.5 N.m | 97% | 98.8% | 42.1 rad/s | 94% | n/a | 69 |
| RL_hip_joint | 14.4 N.m | 36% | 0.0% | 1.3 rad/s | 7% | 766 mrad | 910 |
| RL_thigh_joint | 19.4 N.m | 48% | 0.0% | 3.8 rad/s | 20% | 1278 mrad | 828 |
| RL_calf_joint | 45.6 N.m | 57% | 0.0% | 5.6 rad/s | 59% | 491 mrad | 2913 |
| RL_wheel_joint | 12.4 N.m | 88% | 98.7% | 43.1 rad/s | 96% | n/a | 112 |
| RR_hip_joint | 13.3 N.m | 33% | 0.0% | 2.0 rad/s | 10% | 760 mrad | 666 |
| RR_thigh_joint | 19.8 N.m | 50% | 0.0% | 4.1 rad/s | 22% | 1312 mrad | 932 |
| RR_calf_joint | 43.9 N.m | 55% | 0.0% | 6.3 rad/s | 66% | 491 mrad | 3301 |
| RR_wheel_joint | 12.6 N.m | 90% | 98.7% | 43.0 rad/s | 95% | n/a | 111 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 286 N | 1.3 | 34% | 788.8 N.s | 151 N | 0% of stance | n/a |
| FR_wheel_collision | 251 N | 1.1 | 35% | 793.4 N.s | 124 N | 0% of stance | n/a |
| RL_wheel_collision | 281 N | 1.3 | 38% | 877.2 N.s | 136 N | 0% of stance | n/a |
| RR_wheel_collision | 334 N | 1.5 | 38% | 931.7 N.s | 152 N | 0% of stance | n/a |

- flight phase (no foot loaded): 11.0% of the run
- mean total normal force: 1.01 x body weight

## Efficiency

- distance: 59.2 m, mechanical energy 6807 J
- mechanical cost of transport: 0.512 (E / (m g d))
- specific energy: 5.02 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1283 | 286 N | 155 N | 399565 N/s |
| FR_wheel_collision | 1389 | 251 N | 165 N | 395845 N/s |
| RL_wheel_collision | 2644 | 281 N | 162 N | 502558 N/s |
| RR_wheel_collision | 3061 | 334 N | 181 N | 520943 N/s |

## Rewards

**Not recomputed:** could not read /tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml: [Errno 2] No such file or directory: '/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml'

No reward numbers are reported rather than reporting wrong ones.
