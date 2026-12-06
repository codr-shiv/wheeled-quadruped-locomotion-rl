# Deployability audit: `/home/robotiucs/xterra_gym/logs/convergence/C75/eval/S4V/gates/1000/export/final.pt`

**Gate: FAIL**, 275/307 checks pass. Top speed: top_speed_0kg 6.82 m/s, top_speed_10kg 6.30 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.0405 | 0.025 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.765 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.64 | 0.025 |
| fwd_4mps | height near stance | 0.0552 | 0.05 |
| fwd_5mps | height near stance | 0.0708 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.12 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.71 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.095 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.125 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.44 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.079 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.245 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.054 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.305 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.06 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.263 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.061 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.33 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.062 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.263 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.058 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.36 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.06 | 0.05 |
| turn_3mps_0.8 | front wheels not behind hips | 0.116 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.62 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.75 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.226 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.052 | 0.05 |
| push_moving_5mps | height near stance | 0.0784 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.003 | 0.001 | 0.010 | 0.0416 | 0 | - | 0.031 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.001 | 0.030 | 0.056 | 0.0341 | 1 | - | 0.074 | 0.131 |
| onset_step_2mps | no | 2.07 | -0.00 | 0.00 | 0.039 | 0.044 | 0.121 | 0.0391 | 195 | 0.29 | 0.050 | 0.192 |
| fwd_1mps | no | 0.99 | -0.00 | 0.00 | 0.036 | 0.005 | 0.101 | 0.0416 | 70 | 0.22 | 0.030 | 0.198 |
| fwd_2mps | no | 2.07 | -0.00 | 0.00 | 0.039 | 0.044 | 0.121 | 0.0416 | 195 | 0.29 | 0.030 | 0.198 |
| fwd_3mps | no | 3.12 | -0.00 | -0.00 | 0.049 | 0.047 | 0.089 | 0.0359 | 333 | 0.33 | 0.030 | 0.175 |
| fwd_4mps | no | 4.58 | 0.00 | 0.00 | 0.055 | 0.044 | 0.127 | 0.0343 | 531 | 0.36 | 0.036 | 0.163 |
| fwd_5mps | no | 5.32 | 0.00 | 0.00 | 0.071 | 0.022 | 0.130 | 0.0347 | 696 | 0.40 | 0.041 | 0.163 |
| top_speed_0kg | no | 6.56 | -0.01 | 0.00 | 0.036 | 0.030 | 0.107 | 0.0317 | 702 | 0.48 | 0.075 | 0.148 |
| top_speed_10kg | no | 5.56 | 0.02 | -0.00 | 0.093 | 0.022 | 0.125 | 0.0344 | 702 | 0.39 | 0.098 | 0.164 |
| lat_+0.5mps | no | 0.02 | 0.41 | 0.02 | 0.024 | 0.024 | 0.149 | 0.0353 | 61 | 0.46 | 0.040 | 0.167 |
| lat_-0.5mps | no | 0.02 | -0.42 | -0.01 | 0.024 | 0.024 | 0.149 | 0.0353 | 61 | 0.45 | 0.040 | 0.167 |
| lat_+1mps | no | 0.04 | 0.82 | 0.02 | 0.020 | 0.011 | 0.190 | 0.0322 | 131 | 0.49 | 0.052 | 0.154 |
| yaw_+1_mu0.4 | no | 0.08 | 0.02 | 1.05 | 0.032 | 0.016 | 0.177 | 0.0401 | 61 | - | 0.030 | 0.196 |
| yaw_+1_mu1 | no | 0.06 | -0.04 | 0.99 | 0.035 | 0.023 | 0.245 | 0.0310 | 79 | - | 0.043 | 0.162 |
| yaw_+1_mu1.6 | no | 0.06 | -0.04 | 0.95 | 0.036 | 0.025 | 0.263 | 0.0290 | 82 | - | 0.050 | 0.155 |
| yaw_-1_mu1.6 | no | 0.06 | 0.01 | -0.95 | 0.036 | 0.024 | 0.263 | 0.0289 | 83 | - | 0.048 | 0.155 |
| turn_3mps_0.8 | no | 2.90 | 0.05 | 0.62 | 0.039 | 0.094 | 0.160 | 0.0295 | 343 | 0.37 | 0.035 | 0.158 |
| push_moving_1mps | no | 1.04 | 0.00 | -0.02 | 0.035 | 0.061 | 0.131 | 0.0374 | 78 | 0.23 | 0.076 | 0.138 |
| push_moving_3mps | no | 3.10 | 0.01 | -0.01 | 0.049 | 0.045 | 0.115 | 0.0314 | 329 | 0.33 | 0.067 | 0.131 |
| push_moving_5mps | no | 5.10 | -0.02 | 0.04 | 0.078 | 0.064 | 0.140 | 0.0336 | 671 | 0.41 | 0.104 | 0.138 |
| rough10cm_2mps | no | 2.01 | 0.00 | -0.00 | 0.037 | 0.050 | 0.145 | 0.0391 | 219 | 0.34 | 0.055 | 0.176 |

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
