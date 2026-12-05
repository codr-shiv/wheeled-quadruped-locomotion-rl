# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/actionreduction/eval/start/export/final.pt`

**Gate: FAIL**, 275/307 checks pass. Top speed: top_speed_0kg 6.97 m/s, top_speed_10kg 5.15 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.04 | 0.025 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.85 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.67 | 0.025 |
| fwd_4mps | height near stance | 0.0565 | 0.05 |
| fwd_5mps | height near stance | 0.0771 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| lat_+0.5mps | tracks vy | 0.255 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| lat_-0.5mps | tracks vy | 0.239 | 0.2 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.045 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.735 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.12 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.175 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.46 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.062 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.425 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.059 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.237 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.052 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.325 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.053 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.051 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.232 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.053 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.345 | 0.025 |
| turn_3mps_0.8 | front wheels not behind hips | 0.106 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.51 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.805 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.206 | 0.2 |
| push_moving_5mps | height near stance | 0.0827 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.004 | 0.002 | 0.013 | 0.0416 | 0 | - | 0.029 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.003 | 0.027 | 0.051 | 0.0338 | 1 | - | 0.072 | 0.133 |
| onset_step_2mps | no | 2.00 | -0.00 | 0.00 | 0.033 | 0.043 | 0.076 | 0.0392 | 185 | 0.29 | 0.051 | 0.192 |
| fwd_1mps | no | 1.00 | -0.00 | -0.00 | 0.031 | 0.004 | 0.074 | 0.0416 | 70 | 0.22 | 0.027 | 0.198 |
| fwd_2mps | no | 2.00 | -0.00 | -0.00 | 0.033 | 0.043 | 0.077 | 0.0416 | 184 | 0.29 | 0.027 | 0.198 |
| fwd_3mps | no | 3.12 | -0.00 | 0.00 | 0.038 | 0.048 | 0.068 | 0.0371 | 326 | 0.32 | 0.039 | 0.179 |
| fwd_4mps | no | 4.53 | -0.01 | 0.00 | 0.057 | 0.039 | 0.081 | 0.0357 | 507 | 0.35 | 0.039 | 0.167 |
| fwd_5mps | no | 5.40 | -0.00 | 0.00 | 0.077 | 0.015 | 0.095 | 0.0357 | 675 | 0.39 | 0.045 | 0.166 |
| top_speed_0kg | no | 6.73 | 0.00 | -0.00 | 0.041 | 0.040 | 0.130 | 0.0307 | 746 | 0.49 | 0.073 | 0.148 |
| top_speed_10kg | no | 4.79 | 0.00 | 0.00 | 0.098 | 0.021 | 0.113 | 0.0366 | 554 | 0.36 | 0.046 | 0.171 |
| lat_+0.5mps | no | 0.01 | 0.37 | 0.00 | 0.024 | 0.028 | 0.168 | 0.0343 | 57 | 0.48 | 0.041 | 0.169 |
| lat_-0.5mps | no | 0.01 | -0.38 | -0.00 | 0.023 | 0.030 | 0.167 | 0.0343 | 58 | 0.47 | 0.040 | 0.169 |
| lat_+1mps | no | 0.05 | 0.81 | -0.00 | 0.018 | 0.012 | 0.200 | 0.0333 | 125 | 0.48 | 0.045 | 0.161 |
| yaw_+1_mu0.4 | no | 0.06 | -0.00 | 1.02 | 0.030 | 0.023 | 0.161 | 0.0393 | 60 | - | 0.027 | 0.193 |
| yaw_+1_mu1 | no | 0.06 | -0.01 | 0.98 | 0.032 | 0.024 | 0.190 | 0.0321 | 71 | - | 0.031 | 0.167 |
| yaw_+1_mu1.6 | no | 0.05 | -0.05 | 0.94 | 0.031 | 0.029 | 0.237 | 0.0299 | 77 | - | 0.044 | 0.160 |
| yaw_-1_mu1.6 | no | 0.05 | 0.03 | -0.94 | 0.031 | 0.032 | 0.232 | 0.0296 | 76 | - | 0.043 | 0.159 |
| turn_3mps_0.8 | no | 2.83 | 0.02 | 0.64 | 0.030 | 0.092 | 0.125 | 0.0309 | 336 | 0.37 | 0.029 | 0.153 |
| push_moving_1mps | no | 1.03 | 0.00 | -0.00 | 0.031 | 0.042 | 0.089 | 0.0370 | 76 | 0.23 | 0.070 | 0.140 |
| push_moving_3mps | no | 3.14 | 0.01 | -0.00 | 0.039 | 0.046 | 0.100 | 0.0329 | 330 | 0.33 | 0.073 | 0.116 |
| push_moving_5mps | no | 5.20 | -0.01 | 0.01 | 0.083 | 0.076 | 0.133 | 0.0343 | 671 | 0.40 | 0.117 | 0.140 |
| rough10cm_2mps | no | 1.96 | 0.01 | 0.00 | 0.032 | 0.045 | 0.106 | 0.0388 | 215 | 0.34 | 0.052 | 0.172 |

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
