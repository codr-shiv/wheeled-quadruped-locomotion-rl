# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4T/gates/1500/export/final.pt`

**Gate: FAIL**, 278/307 checks pass. Top speed: top_speed_0kg 4.31 m/s, top_speed_10kg 4.27 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.04 | 0.025 |
| fwd_3mps | hips near 0 | 0.323 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 4.31 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| lat_+0.5mps | tracks vy | 0.265 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.071 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.67 | 0.025 |
| lat_-0.5mps | tracks vy | 0.27 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.071 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.165 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.715 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.15 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.14 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.094 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.079 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.213 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.054 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.268 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.52 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.26 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.052 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.53 | 0.025 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.111 | 0.1 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.655 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.64 | 0.025 |
| push_moving_3mps | self-clearance gap | 0.0179 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.003 | 0.006 | 0.006 | 0.0416 | 0 | - | 0.032 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.002 | 0.025 | 0.055 | 0.0335 | 1 | - | 0.080 | 0.128 |
| onset_step_2mps | no | 2.13 | -0.00 | 0.01 | 0.028 | 0.044 | 0.039 | 0.0336 | 203 | 0.29 | 0.063 | 0.173 |
| fwd_1mps | no | 1.09 | -0.00 | 0.01 | 0.025 | 0.011 | 0.053 | 0.0416 | 80 | 0.23 | 0.030 | 0.198 |
| fwd_2mps | no | 2.13 | -0.00 | 0.02 | 0.028 | 0.044 | 0.042 | 0.0386 | 203 | 0.30 | 0.034 | 0.190 |
| fwd_3mps | no | 2.97 | -0.01 | 0.05 | 0.018 | 0.047 | 0.323 | 0.0277 | 344 | 0.36 | 0.042 | 0.162 |
| fwd_4mps | no | 4.06 | 0.01 | 0.00 | 0.018 | 0.053 | 0.113 | 0.0301 | 476 | 0.36 | 0.033 | 0.140 |
| fwd_5mps | no | 4.26 | 0.00 | 0.00 | 0.018 | 0.054 | 0.127 | 0.0312 | 507 | 0.37 | 0.034 | 0.142 |
| top_speed_0kg | no | 4.28 | 0.01 | 0.00 | 0.014 | 0.044 | 0.155 | 0.0300 | 449 | 0.47 | 0.027 | 0.129 |
| top_speed_10kg | no | 4.27 | 0.00 | 0.00 | 0.018 | 0.054 | 0.127 | 0.0302 | 506 | 0.37 | 0.033 | 0.140 |
| lat_+0.5mps | no | 0.07 | 0.37 | 0.03 | 0.016 | 0.011 | 0.139 | 0.0356 | 55 | 0.46 | 0.039 | 0.167 |
| lat_-0.5mps | no | 0.07 | -0.37 | -0.03 | 0.016 | 0.009 | 0.140 | 0.0355 | 55 | 0.45 | 0.039 | 0.167 |
| lat_+1mps | no | 0.09 | 0.84 | 0.01 | 0.011 | 0.011 | 0.177 | 0.0348 | 123 | 0.45 | 0.042 | 0.168 |
| yaw_+1_mu0.4 | no | 0.08 | 0.03 | 1.01 | 0.026 | 0.024 | 0.135 | 0.0398 | 57 | - | 0.030 | 0.187 |
| yaw_+1_mu1 | no | 0.05 | 0.00 | 0.98 | 0.027 | 0.021 | 0.213 | 0.0304 | 72 | - | 0.030 | 0.161 |
| yaw_+1_mu1.6 | no | 0.04 | 0.01 | 0.96 | 0.030 | 0.025 | 0.268 | 0.0275 | 82 | - | 0.032 | 0.160 |
| yaw_-1_mu1.6 | no | 0.04 | -0.01 | -0.97 | 0.030 | 0.024 | 0.260 | 0.0281 | 84 | - | 0.031 | 0.161 |
| turn_3mps_0.8 | no | 2.90 | -0.00 | 0.68 | 0.027 | 0.111 | 0.154 | 0.0310 | 385 | 0.41 | 0.068 | 0.151 |
| push_moving_1mps | no | 1.09 | 0.00 | 0.01 | 0.026 | 0.043 | 0.070 | 0.0360 | 82 | 0.23 | 0.071 | 0.131 |
| push_moving_3mps | no | 3.03 | 0.00 | -0.02 | 0.016 | 0.049 | 0.210 | 0.0179 | 351 | 0.36 | 0.064 | 0.099 |
| push_moving_5mps | no | 4.22 | 0.07 | -0.01 | 0.022 | 0.063 | 0.145 | 0.0317 | 536 | 0.39 | 0.070 | 0.104 |
| rough10cm_2mps | no | 2.08 | 0.02 | -0.02 | 0.026 | 0.050 | 0.068 | 0.0379 | 240 | 0.36 | 0.057 | 0.150 |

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
