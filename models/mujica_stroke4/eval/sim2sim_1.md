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
| FAIL | Actuator saturation | worst joint FL_wheel_joint spends 99.9% of the run on the torque-speed bound (peak unmet 4.1 N.m) |
| FAIL | Joint speed vs no-load speed | RR_calf_joint peaks at 10.2 rad/s = 107% of its 9.52 rad/s no-load speed |
| PASS | Joint-limit margin | RR_calf_joint comes within 507 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FL_wheel_joint peaks at 14.0 N.m = 100% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 14.9) |
| PASS | Peak contact force | RL_wheel_collision peaks at 605 N = 2.7 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| PASS | Torque spectral content | FL_calf_joint has 4.8% of its torque power above the 25 Hz control Nyquist (dominant 4 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FL_calf_joint peaks at 65571 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| WARN | Forward-velocity tracking | commanded 7.00 m/s, achieved 5.44 m/s (mean error 1.56 m/s) |

## Totals

- peak mechanical power: 1173 W
- mean mechanical power: 886 W
- mechanical energy: 13296 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 18.6 N.m | 47% | 0.0% | 4.8 rad/s | 25% | 681 mrad | 1074 |
| FL_thigh_joint | 38.7 N.m | 97% | 11.7% | 12.2 rad/s | 64% | 1344 mrad | 7298 |
| FL_calf_joint | 38.7 N.m | 48% | 16.4% | 9.0 rad/s | 94% | 580 mrad | 4815 |
| FL_wheel_joint | 14.0 N.m | 100% | 99.9% | 40.5 rad/s | 90% | n/a | 84 |
| FR_hip_joint | 19.5 N.m | 49% | 0.0% | 3.9 rad/s | 21% | 712 mrad | 1149 |
| FR_thigh_joint | 40.0 N.m | 100% | 18.1% | 12.5 rad/s | 66% | 1346 mrad | 7714 |
| FR_calf_joint | 43.7 N.m | 55% | 14.6% | 8.8 rad/s | 93% | 580 mrad | 5664 |
| FR_wheel_joint | 14.0 N.m | 100% | 99.9% | 40.7 rad/s | 90% | n/a | 86 |
| RL_hip_joint | 17.5 N.m | 44% | 0.0% | 3.1 rad/s | 16% | 721 mrad | 1263 |
| RL_thigh_joint | 25.9 N.m | 65% | 0.0% | 10.8 rad/s | 57% | 1129 mrad | 2748 |
| RL_calf_joint | 52.7 N.m | 66% | 19.1% | 10.2 rad/s | 107% | 514 mrad | 7328 |
| RL_wheel_joint | 14.0 N.m | 100% | 99.3% | 41.1 rad/s | 91% | n/a | 103 |
| RR_hip_joint | 15.7 N.m | 39% | 0.0% | 3.0 rad/s | 16% | 681 mrad | 915 |
| RR_thigh_joint | 27.1 N.m | 68% | 0.0% | 10.4 rad/s | 55% | 1161 mrad | 2831 |
| RR_calf_joint | 53.9 N.m | 67% | 20.4% | 10.2 rad/s | 107% | 507 mrad | 7047 |
| RR_wheel_joint | 14.0 N.m | 100% | 99.4% | 40.5 rad/s | 90% | n/a | 98 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 490 N | 2.2 | 20% | 686.2 N.s | 160 N | 0% of stance | n/a |
| FR_wheel_collision | 502 N | 2.2 | 23% | 768.4 N.s | 149 N | 0% of stance | n/a |
| RL_wheel_collision | 605 N | 2.7 | 23% | 987.6 N.s | 169 N | 0% of stance | n/a |
| RR_wheel_collision | 563 N | 2.5 | 22% | 924.2 N.s | 173 N | 0% of stance | n/a |

- flight phase (no foot loaded): 39.4% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 81.6 m, mechanical energy 13296 J
- mechanical cost of transport: 0.725 (E / (m g d))
- specific energy: 7.11 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 137 | 490 N | 300 N | 329542 N/s |
| FR_wheel_collision | 250 | 502 N | 222 N | 464177 N/s |
| RL_wheel_collision | 304 | 605 N | 240 N | 478383 N/s |
| RR_wheel_collision | 355 | 563 N | 206 N | 410631 N/s |

## Rewards

**Not recomputed:** could not read /tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml: [Errno 2] No such file or directory: '/tmp/claude-1000/-home-het-Documents-xTerra-xterra-high-speed-challenge/c5fa3742-6757-4be2-b5e3-6bb9fba27617/scratchpad/s4_499_export/params/env.yaml'

No reward numbers are reported rather than reporting wrong ones.
