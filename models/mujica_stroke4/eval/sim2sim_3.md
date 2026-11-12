# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/final.pt`
- scene: `xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml`
- cmd_vel: `[3.0, 0.0, 0.0]`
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
- self_clearance_pair: `None`
- duration: 15.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint FL_wheel_joint spends 98.3% of the run on the torque-speed bound (peak unmet 1.7 N.m) |
| WARN | Joint speed vs no-load speed | FL_wheel_joint peaks at 39.2 rad/s = 87% of its 45.00 rad/s no-load speed |
| PASS | Joint-limit margin | RL_calf_joint comes within 475 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | FR_wheel_joint peaks at 12.3 N.m = 88% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 9.8) |
| PASS | Peak contact force | RR_wheel_collision peaks at 183 N = 0.8 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | FL_wheel_joint has 16.0% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RR_calf_joint peaks at 10520 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| PASS | Forward-velocity tracking | commanded 3.00 m/s, achieved 2.88 m/s (mean error 0.12 m/s) |

## Totals

- peak mechanical power: 738 W
- mean mechanical power: 300 W
- mechanical energy: 4495 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 4.9 N.m | 12% | 0.0% | 0.5 rad/s | 2% | 776 mrad | 324 |
| FL_thigh_joint | 8.1 N.m | 20% | 0.0% | 2.3 rad/s | 12% | 1754 mrad | 503 |
| FL_calf_joint | 12.0 N.m | 15% | 0.0% | 3.7 rad/s | 38% | 580 mrad | 1918 |
| FL_wheel_joint | 12.2 N.m | 87% | 98.3% | 39.2 rad/s | 87% | n/a | 84 |
| FR_hip_joint | 4.8 N.m | 12% | 0.0% | 0.6 rad/s | 3% | 745 mrad | 173 |
| FR_thigh_joint | 8.8 N.m | 22% | 0.0% | 2.2 rad/s | 12% | 1770 mrad | 245 |
| FR_calf_joint | 14.0 N.m | 18% | 0.0% | 3.7 rad/s | 39% | 580 mrad | 891 |
| FR_wheel_joint | 12.3 N.m | 88% | 4.8% | 38.9 rad/s | 86% | n/a | 60 |
| RL_hip_joint | 9.9 N.m | 25% | 0.0% | 0.4 rad/s | 2% | 721 mrad | 104 |
| RL_thigh_joint | 17.1 N.m | 43% | 0.0% | 2.1 rad/s | 11% | 1387 mrad | 458 |
| RL_calf_joint | 28.2 N.m | 35% | 0.0% | 4.6 rad/s | 48% | 475 mrad | 514 |
| RL_wheel_joint | 11.2 N.m | 80% | 4.2% | 37.8 rad/s | 84% | n/a | 83 |
| RR_hip_joint | 8.3 N.m | 21% | 0.0% | 0.4 rad/s | 2% | 814 mrad | 316 |
| RR_thigh_joint | 18.0 N.m | 45% | 0.0% | 2.3 rad/s | 12% | 1484 mrad | 403 |
| RR_calf_joint | 29.4 N.m | 37% | 0.0% | 4.4 rad/s | 46% | 478 mrad | 411 |
| RR_wheel_joint | 11.4 N.m | 81% | 3.5% | 36.0 rad/s | 80% | n/a | 62 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 136 N | 0.6 | 65% | 1043.8 N.s | 105 N | 0% of stance | n/a |
| FR_wheel_collision | 132 N | 0.6 | 54% | 741.1 N.s | 101 N | 0% of stance | n/a |
| RL_wheel_collision | 173 N | 0.8 | 47% | 836.5 N.s | 125 N | 0% of stance | n/a |
| RR_wheel_collision | 183 N | 0.8 | 46% | 760.4 N.s | 138 N | 0% of stance | n/a |

- flight phase (no foot loaded): 4.7% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 43.2 m, mechanical energy 4495 J
- mechanical cost of transport: 0.463 (E / (m g d))
- specific energy: 4.54 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 6310 | 136 N | 112 N | 239888 N/s |
| FR_wheel_collision | 6203 | 132 N | 99 N | 227494 N/s |
| RL_wheel_collision | 6084 | 173 N | 125 N | 299727 N/s |
| RR_wheel_collision | 6090 | 183 N | 114 N | 281166 N/s |

## Rewards

**Not recomputed:** could not read /tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml: [Errno 2] No such file or directory: '/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml'

No reward numbers are reported rather than reporting wrong ones.
