# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/final.pt`
- scene: `xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml`
- cmd_vel: `[7.0, 0.0, 0.0]`
- cmd_pose: `[0.0, 0.0, 0.0]`
- has_pose_cmd: `True`
- pose_nominal_height: `0.44049`
- pose_height_is_deviation: `True`
- actuator_model: `auto`
- raw_action_clip: `100.0`
- body_mass: `34.91382075`
- robot_mass: `34.91382075`
- spawn: `[0.0, 0.0, 0.45]`
- spawn_yaw: `0.0`
- payload_kg: `12.0`
- payload_com_z: `0.14`
- self_contact_pairs: `{}`
- self_clearance_pair: `FL_calf_collision1 | trunk_collision`
- duration: 15.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint FL_wheel_joint spends 99.1% of the run on the torque-speed bound (peak unmet 4.0 N.m) |
| WARN | Joint speed vs no-load speed | RL_wheel_joint peaks at 42.4 rad/s = 94% of its 45.00 rad/s no-load speed |
| PASS | Joint-limit margin | RR_hip_joint comes within 498 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FL_wheel_joint peaks at 14.0 N.m = 100% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 15.1) |
| PASS | Peak contact force | FR_wheel_collision peaks at 490 N = 1.4 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| PASS | Torque spectral content | RR_hip_joint has 3.0% of its torque power above the 25 Hz control Nyquist (dominant 3 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FL_calf_joint peaks at 68611 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 7.00 m/s, achieved 5.01 m/s (mean error 1.99 m/s) |

## Totals

- peak mechanical power: 1368 W
- mean mechanical power: 1017 W
- mechanical energy: 15256 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 25.9 N.m | 65% | 0.0% | 4.3 rad/s | 23% | 626 mrad | 1845 |
| FL_thigh_joint | 36.0 N.m | 90% | 14.9% | 12.6 rad/s | 66% | 1274 mrad | 6771 |
| FL_calf_joint | 57.2 N.m | 71% | 1.1% | 8.0 rad/s | 84% | 580 mrad | 9180 |
| FL_wheel_joint | 14.0 N.m | 100% | 99.1% | 40.7 rad/s | 90% | n/a | 107 |
| FR_hip_joint | 25.9 N.m | 65% | 0.0% | 3.4 rad/s | 18% | 655 mrad | 1906 |
| FR_thigh_joint | 38.0 N.m | 95% | 17.6% | 12.7 rad/s | 67% | 1274 mrad | 7214 |
| FR_calf_joint | 58.3 N.m | 73% | 1.1% | 7.9 rad/s | 83% | 580 mrad | 9922 |
| FR_wheel_joint | 14.0 N.m | 100% | 99.1% | 40.7 rad/s | 90% | n/a | 109 |
| RL_hip_joint | 22.4 N.m | 56% | 0.0% | 4.3 rad/s | 23% | 648 mrad | 1908 |
| RL_thigh_joint | 30.5 N.m | 76% | 0.0% | 10.4 rad/s | 55% | 971 mrad | 4076 |
| RL_calf_joint | 64.2 N.m | 80% | 13.6% | 8.9 rad/s | 93% | 515 mrad | 12803 |
| RL_wheel_joint | 14.0 N.m | 100% | 98.9% | 42.4 rad/s | 94% | n/a | 152 |
| RR_hip_joint | 22.3 N.m | 56% | 0.0% | 4.8 rad/s | 25% | 498 mrad | 1587 |
| RR_thigh_joint | 31.1 N.m | 78% | 0.0% | 10.2 rad/s | 54% | 1049 mrad | 4045 |
| RR_calf_joint | 67.7 N.m | 85% | 15.5% | 9.0 rad/s | 94% | 515 mrad | 12358 |
| RR_wheel_joint | 14.0 N.m | 100% | 98.9% | 42.4 rad/s | 94% | n/a | 145 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 484 N | 1.4 | 29% | 1091.2 N.s | 109 N | 0% of stance | n/a |
| FR_wheel_collision | 490 N | 1.4 | 32% | 1168.2 N.s | 107 N | 0% of stance | n/a |
| RL_wheel_collision | 488 N | 1.4 | 35% | 1474.5 N.s | 160 N | 0% of stance | n/a |
| RR_wheel_collision | 484 N | 1.4 | 34% | 1403.7 N.s | 174 N | 0% of stance | n/a |

- flight phase (no foot loaded): 17.4% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 75.1 m, mechanical energy 15256 J
- mechanical cost of transport: 0.593 (E / (m g d))
- specific energy: 5.82 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 517 | 484 N | 200 N | 704014 N/s |
| FR_wheel_collision | 520 | 490 N | 221 N | 715428 N/s |
| RL_wheel_collision | 884 | 488 N | 235 N | 806335 N/s |
| RR_wheel_collision | 901 | 484 N | 225 N | 754174 N/s |

## Rewards

**Not recomputed:** could not read /tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml: [Errno 2] No such file or directory: '/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml'

No reward numbers are reported rather than reporting wrong ones.
