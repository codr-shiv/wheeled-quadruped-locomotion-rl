# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/1000/export/final.pt`

**Gate: FAIL**, 258/307 checks pass. Top speed: top_speed_0kg 3.22 m/s, top_speed_10kg 3.28 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.344 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.22 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| lat_+0.5mps | tracks vy | 0.773 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.07 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.665 | 0.025 |
| lat_-0.5mps | tracks vy | 0.79 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.061 | 0.05 |
| lat_+1mps | hips near 0 | 0.243 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.15 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.28 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 1.0 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.31 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.29 | 0.025 |
| lat_+1mps | tracks vy | 0.213 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.1 | 0.05 |
| yaw_+1_mu0.4 | hips near 0 | 0.252 | 0.2 |
| yaw_+1_mu0.4 | front wheels not behind hips | 0.071 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.085 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vy | 0.097 | 0.05 |
| yaw_+1_mu1 | self-clearance gap | 0.006 | 0.02 |
| yaw_+1_mu1 | height near stance | 0.0596 | 0.05 |
| yaw_+1_mu1 | no large height changes | 0.0183 | 0.018 |
| yaw_+1_mu1 | level body (tilt RMS) | 0.221 | 0.1 |
| yaw_+1_mu1 | hips near 0 | 0.691 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.058 | 0.05 |
| yaw_+1_mu1 | torque <= 75% available (derating): violation fraction | 0.69 | 0.025 |
| yaw_+1_mu1 | tracks wz | 0.752 | 0.2 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.087 | 0.05 |
| yaw_+1_mu1.6 | self-clearance gap | 0.0015 | 0.02 |
| yaw_+1_mu1.6 | height near stance | 0.0708 | 0.05 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.26 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.743 | 0.2 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.9 | 0.025 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.035 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.819 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.136 | 0.05 |
| yaw_-1_mu1.6 | self-clearance gap | 0.0153 | 0.02 |
| yaw_-1_mu1.6 | height near stance | 0.0568 | 0.05 |
| yaw_-1_mu1.6 | level body (tilt RMS) | 0.209 | 0.1 |
| yaw_-1_mu1.6 | hips near 0 | 0.595 | 0.2 |
| yaw_-1_mu1.6 | tracks wz | 0.95 | 0.2 |
| turn_3mps_0.8 | hips near 0 | 0.239 | 0.2 |
| turn_3mps_0.8 | front wheels not behind hips | 0.051 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.51 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.31 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.263 | 0.2 |
| push_moving_3mps | recovers from 250 N push | 3.1 | 2.0 |
| push_moving_5mps | recovers from 250 N push | inf | 2.0 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.04 | 0.00 | -0.00 | 0.006 | 0.005 | 0.030 | 0.0416 | 2 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.06 | 0.00 | -0.00 | 0.006 | 0.067 | 0.087 | 0.0315 | 4 | - | 0.086 | 0.116 |
| onset_step_2mps | no | 2.14 | 0.00 | 0.01 | 0.010 | 0.033 | 0.041 | 0.0352 | 207 | 0.30 | 0.071 | 0.184 |
| fwd_1mps | no | 1.11 | 0.00 | 0.01 | 0.008 | 0.013 | 0.082 | 0.0416 | 81 | 0.23 | 0.040 | 0.198 |
| fwd_2mps | no | 2.14 | 0.00 | 0.01 | 0.010 | 0.034 | 0.042 | 0.0416 | 206 | 0.30 | 0.023 | 0.198 |
| fwd_3mps | no | 3.04 | 0.00 | 0.01 | 0.025 | 0.033 | 0.084 | 0.0403 | 345 | 0.35 | 0.024 | 0.181 |
| fwd_4mps | no | 3.28 | 0.05 | -0.04 | 0.026 | 0.061 | 0.127 | 0.0347 | 370 | 0.35 | 0.034 | 0.163 |
| fwd_5mps | no | 3.28 | 0.05 | -0.04 | 0.026 | 0.061 | 0.127 | 0.0345 | 370 | 0.35 | 0.035 | 0.162 |
| top_speed_0kg | no | 3.22 | 0.02 | -0.03 | 0.002 | 0.045 | 0.154 | 0.0351 | 327 | 0.45 | 0.020 | 0.153 |
| top_speed_10kg | no | 3.28 | 0.05 | -0.04 | 0.026 | 0.061 | 0.127 | 0.0347 | 370 | 0.35 | 0.034 | 0.163 |
| lat_+0.5mps | no | -0.07 | 0.11 | -0.00 | 0.015 | 0.031 | 0.154 | 0.0338 | 23 | - | 0.053 | 0.152 |
| lat_-0.5mps | no | -0.06 | -0.10 | 0.00 | 0.015 | 0.021 | 0.158 | 0.0353 | 21 | - | 0.049 | 0.161 |
| lat_+1mps | no | -0.10 | 0.79 | -0.03 | 0.012 | 0.045 | 0.243 | 0.0322 | 144 | 0.56 | 0.055 | 0.154 |
| yaw_+1_mu0.4 | no | 0.04 | -0.10 | 0.86 | 0.016 | 0.030 | 0.252 | 0.0398 | 64 | - | 0.054 | 0.175 |
| yaw_+1_mu1 | no | 0.09 | 0.03 | 0.25 | 0.060 | 0.221 | 0.691 | 0.0060 | 27 | - | 0.064 | 0.120 |
| yaw_+1_mu1.6 | no | 0.14 | 0.02 | 0.18 | 0.071 | 0.260 | 0.743 | 0.0015 | 23 | - | 0.069 | 0.111 |
| yaw_-1_mu1.6 | no | 0.04 | -0.01 | -0.05 | 0.057 | 0.209 | 0.595 | 0.0153 | 6 | - | 0.048 | 0.138 |
| turn_3mps_0.8 | no | 3.10 | -0.01 | 0.59 | 0.024 | 0.041 | 0.239 | 0.0252 | 380 | 0.38 | 0.047 | 0.140 |
| push_moving_1mps | no | 1.10 | -0.00 | 0.03 | 0.011 | 0.077 | 0.123 | 0.0371 | 83 | 0.23 | 0.094 | 0.116 |
| push_moving_3mps | no | 3.03 | -0.00 | -0.02 | 0.026 | 0.123 | 0.157 | 0.0292 | 350 | 0.36 | 0.076 | 0.087 |
| push_moving_5mps | no | 3.27 | 0.05 | -0.02 | 0.027 | 0.167 | 0.223 | 0.0259 | 382 | 0.36 | 0.103 | 0.038 |
| rough10cm_2mps | no | 2.04 | -0.03 | 0.03 | 0.011 | 0.075 | 0.096 | 0.0379 | 251 | 0.38 | 0.062 | 0.149 |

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
