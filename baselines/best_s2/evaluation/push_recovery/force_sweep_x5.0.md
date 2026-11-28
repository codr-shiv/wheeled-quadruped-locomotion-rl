# Deployability audit: `outputs/runc/best_s2/export/final.pt`

**Gate: FAIL**, 15/36 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| kick_wheel_3mps | no fall (70 deg tilt) | 4.720000000000104 | 1.2217304763960306 |
| kick_wheel_3mps | no self-contact | 6 | 0 |
| kick_wheel_3mps | self-clearance gap | -0.0042 | 0.02 |
| kick_wheel_3mps | no knee/base ground touch | 2 | 0 |
| kick_wheel_3mps | recovers from 250 N push | inf | 2.0 |
| kick_wheel_5mps | no fall (70 deg tilt) | 7.639999999998485 | 1.2217304763960306 |
| kick_wheel_5mps | no self-contact | 2 | 0 |
| kick_wheel_5mps | self-clearance gap | -0.0001 | 0.02 |
| kick_wheel_5mps | no knee/base ground touch | 8 | 0 |
| kick_wheel_5mps | height near stance | 0.0547 | 0.05 |
| kick_wheel_5mps | recovers from 250 N push | inf | 2.0 |
| push_corner_down_10kg | no self-contact | 7 | 0 |
| push_corner_down_10kg | self-clearance gap | -0.0248 | 0.02 |
| push_corner_down_10kg | no knee/base ground touch | 5 | 0 |
| push_yaw_3mps | no fall (70 deg tilt) | 4.959999999999971 | 1.2217304763960306 |
| push_yaw_3mps | no self-contact | 13 | 0 |
| push_yaw_3mps | self-clearance gap | -0.0162 | 0.02 |
| push_yaw_3mps | no knee/base ground touch | 28 | 0 |
| push_yaw_3mps | height near stance | 0.0792 | 0.05 |
| push_yaw_3mps | recovers from 250 N push | inf | 2.0 |
| kick_leg_stand_10kg | self-clearance gap | 0.0191 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_push_corner10kg | no | 0.02 | -0.00 | -0.00 | 0.004 | 0.021 | 0.035 | 0.0365 | 2 | - | 0.065 | 0.138 |
| kick_wheel_3mps | yes | 2.38 | -0.39 | 1.28 | 0.034 | 0.370 | 0.859 | -0.0042 | 508 | 0.57 | 0.164 | -0.072 |
| kick_wheel_5mps | yes | 1.90 | -0.22 | 1.18 | 0.055 | 0.322 | 0.848 | -0.0001 | 608 | 0.62 | 0.276 | -0.271 |
| push_corner_down_10kg | no | 0.07 | -0.02 | 0.02 | 0.007 | 0.192 | 0.237 | -0.0248 | 57 | - | 0.145 | 0.055 |
| push_yaw_3mps | yes | 2.32 | -0.31 | 1.37 | 0.079 | 0.391 | 0.710 | -0.0162 | 433 | 0.52 | 0.248 | -0.361 |
| kick_leg_stand_10kg | no | 0.10 | -0.06 | 0.28 | 0.009 | 0.063 | 0.199 | 0.0191 | 48 | 0.55 | 0.080 | 0.112 |

## Thresholds and sources

| Key | Value | Source |
|---|---|---|
| fall_tilt_rad | 1.222 | PS: 70 deg pitch or roll triggers the hardware safety (fall) |
| self_contact_ticks | 0 | PS: no self collisions; PDF: self-collision counts on actual touch |
| self_clear_m | 0.02 | PDF: 'a distance margin may be added, leave a safe gap' (no number given). 2-3 cm is the capsule-distance margin suggested in the research review; we take the lower end. derived |
| ground_touch_ticks | 0 | PDF: knees/base must not touch the ground; PS: fall |
| height_dev_m | 0.05 | Lee et al. 2405.01792: base-height deadband 0.05 m around nominal; README: stance 0.44049 m |
| height_std_m | 0.018 | derived from Lee's 0.05 m deadband: a sinusoid with std s has peak-to-peak 2*sqrt(2)*s <= 0.05 m |
| orth_vel | 0.35 | Kim et al. 2308.12517: orthogonal velocity |(v_z, w_x, w_y)|_1 / 3 <= 0.35 (average constraint) |
| tilt_rad | 0.1 | CaT 2403.18765: base orientation |(roll, pitch)| <= 0.1 rad |
| hip_rad | 0.2 | CaT 2403.18765: hip angle <= 0.2 rad; PDF: keep the hip-side joint at 0 |
| viol_frac | 0.025 | Kim et al. 2308.12517: probabilistic constraint limit 0.025 (fraction of steps violating) |
| joint_speed_frac | 0.75 | P3O 2309.15430: joint-speed constraint at ~75% of the physical limit (6 of ~8 rad/s) |
| torque_frac | 0.75 | P3O 2309.15430: torque constraint 75 of ~100 Nm; PDF: motors are derated, do not rely on peak torque |
| target_rate_frac | 0.5 | P3O 2309.15430: command smoothness, target rate <= half the joint speed limit |
| joint_acc_frac | 0.5 | P3O 2309.15430: q_dd* = q_d*/dt with q_d* = half the joint speed limit, dt = policy step |
| wheel_force_x_weight | 1 | CaT 2403.18765 (50 N, 2.5 kg Solo-12) and legged_gym (100 N, ~12 kg Go1) both cap the foot force at ~3.4-4x the static per-foot load; 4 x (m g / 4) = m g per wheel. derived |
| track_rel | 0.2 | Lee et al. 2405.01792: success = tracking error below 20% of the command |
| idle_axis | 0.05 | Lee et al. 2405.01792: |v_des| < 0.05 is the zero-command case; applied to uncommanded axes (m/s, rad/s) |
| stance_joint_rad | 0.1 | README: zero-command posture must match default_joint_pos. 0.1 rad moves the wheel ~3.5 cm on a 0.35 m leg, inside Lee's 0.05 m deadband. derived |
| front_wheel_ahead_m | 0 | PDF: front wheels at or below the COM are not accepted; keep wheels under the front of the body |
| wheel_behind_m | 0.05 | PDF: wheels must not sit behind the hips / tuck in; tolerance = Lee's 0.05 m deadband. derived |
| push_settle_s | 2 | PDF/PS: push recovery required (250 N x 0.1 s); no published settle time. derived |
| top_speed_mps | 5 | team floor (2026-11-24): top speed must stay >= 5 m/s |
