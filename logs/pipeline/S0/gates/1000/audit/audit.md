# Deployability audit: `/home/robotics/xterra_high_speed_challenge/logs/pipeline/S0/gates/1000/export/final.pt`

**Gate: FAIL**, 232/307 checks pass. Top speed: top_speed_0kg 3.12 m/s, top_speed_10kg 3.08 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | stance matches default_joint_pos | 0.119 | 0.1 |
| onset_step_2mps | height near stance | 0.0684 | 0.05 |
| onset_step_2mps | tracks vx | 0.358 | 0.2 |
| onset_step_2mps | no drift on idle axis wz | 0.092 | 0.05 |
| onset_step_2mps | no wheel lift at command step (accel) | 0.0676 | 0.025 |
| fwd_1mps | height near stance | 0.058 | 0.05 |
| fwd_1mps | hips near 0 | 0.254 | 0.2 |
| fwd_1mps | smooth targets (rate): violation fraction | 0.275 | 0.025 |
| fwd_1mps | tracks vx | 0.235 | 0.2 |
| fwd_1mps | no drift on idle axis wz | 0.062 | 0.05 |
| fwd_2mps | height near stance | 0.0684 | 0.05 |
| fwd_2mps | hips near 0 | 0.306 | 0.2 |
| fwd_2mps | tracks vx | 0.303 | 0.2 |
| fwd_2mps | no drift on idle axis vy | 0.05 | 0.05 |
| fwd_2mps | no drift on idle axis wz | 0.18 | 0.05 |
| fwd_3mps | height near stance | 0.0688 | 0.05 |
| fwd_4mps | height near stance | 0.0654 | 0.05 |
| fwd_4mps | reaches the commanded speed (justifies leg use) | 0.23 | 0.2 |
| fwd_5mps | height near stance | 0.0654 | 0.05 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.383 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.12 | 5.0 |
| lat_+0.5mps | tracks vy | 1.0 | 0.2 |
| lat_-0.5mps | tracks vy | 1.0 | 0.2 |
| lat_+1mps | tracks vy | 1.0 | 0.2 |
| yaw_+1_mu0.4 | height near stance | 0.0548 | 0.05 |
| yaw_+1_mu0.4 | level body (tilt RMS) | 0.17 | 0.1 |
| yaw_+1_mu0.4 | hips near 0 | 0.647 | 0.2 |
| yaw_+1_mu0.4 | front wheels not behind hips | 0.071 | 0.05 |
| yaw_+1_mu0.4 | torque <= 75% available (derating): violation fraction | 0.125 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.355 | 0.025 |
| yaw_+1_mu0.4 | tracks wz | 0.439 | 0.2 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.113 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.458 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.059 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.545 | 0.025 |
| yaw_+1_mu1 | tracks wz | 0.752 | 0.2 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.125 | 0.05 |
| yaw_+1_mu1.6 | height near stance | 0.0549 | 0.05 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.154 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.665 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.121 | 0.05 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.07 | 0.025 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.215 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.874 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.202 | 0.05 |
| yaw_-1_mu1.6 | no self-contact | 20 | 0 |
| yaw_-1_mu1.6 | self-clearance gap | -0.0251 | 0.02 |
| yaw_-1_mu1.6 | height near stance | 0.0855 | 0.05 |
| yaw_-1_mu1.6 | no large height changes | 0.03 | 0.018 |
| yaw_-1_mu1.6 | calm body (orthogonal velocity) | 0.358 | 0.35 |
| yaw_-1_mu1.6 | level body (tilt RMS) | 0.328 | 0.1 |
| yaw_-1_mu1.6 | hips near 0 | 0.841 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.148 | 0.05 |
| yaw_-1_mu1.6 | joint speed <= 75% no-load: violation fraction | 0.055 | 0.025 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.58 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.88 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.08 | 0.025 |
| yaw_-1_mu1.6 | no large contact forces: violation fraction | 0.065 | 0.025 |
| yaw_-1_mu1.6 | tracks wz | 0.616 | 0.2 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.157 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.108 | 0.05 |
| turn_3mps_0.8 | height near stance | 0.0935 | 0.05 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.109 | 0.1 |
| turn_3mps_0.8 | hips near 0 | 0.371 | 0.2 |
| turn_3mps_0.8 | front wheels not behind hips | 0.193 | 0.05 |
| turn_3mps_0.8 | joint speed <= 75% no-load: violation fraction | 0.065 | 0.025 |
| turn_3mps_0.8 | torque <= 75% available (derating): violation fraction | 0.065 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.305 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.558 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.064 | 0.05 |
| push_moving_1mps | height near stance | 0.0536 | 0.05 |
| push_moving_3mps | height near stance | 0.0739 | 0.05 |
| push_moving_3mps | recovers from 250 N push | inf | 2.0 |
| push_moving_5mps | height near stance | 0.0725 | 0.05 |
| push_moving_5mps | recovers from 250 N push | inf | 2.0 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.017 | 0.025 | 0.028 | 0.0408 | 0 | - | 0.031 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.01 | 0.021 | 0.068 | 0.139 | 0.0352 | 5 | - | 0.085 | 0.113 |
| onset_step_2mps | no | 2.72 | 0.04 | -0.09 | 0.068 | 0.053 | 0.170 | 0.0383 | 315 | 0.36 | 0.077 | 0.192 |
| fwd_1mps | no | 1.24 | -0.01 | 0.06 | 0.058 | 0.034 | 0.254 | 0.0408 | 156 | 0.39 | 0.031 | 0.198 |
| fwd_2mps | no | 2.61 | -0.05 | 0.18 | 0.068 | 0.089 | 0.306 | 0.0388 | 281 | 0.33 | 0.055 | 0.198 |
| fwd_3mps | no | 3.09 | -0.02 | 0.02 | 0.069 | 0.083 | 0.148 | 0.0363 | 347 | 0.35 | 0.061 | 0.194 |
| fwd_4mps | no | 3.08 | -0.04 | 0.08 | 0.065 | 0.143 | 0.163 | 0.0380 | 348 | 0.35 | 0.050 | 0.188 |
| fwd_5mps | no | 3.08 | -0.04 | 0.10 | 0.065 | 0.146 | 0.163 | 0.0380 | 348 | 0.35 | 0.054 | 0.187 |
| top_speed_0kg | no | 3.11 | -0.03 | 0.11 | 0.039 | 0.191 | 0.183 | 0.0359 | 324 | 0.46 | 0.059 | 0.174 |
| top_speed_10kg | no | 3.08 | -0.03 | 0.08 | 0.065 | 0.143 | 0.163 | 0.0380 | 347 | 0.35 | 0.050 | 0.188 |
| lat_+0.5mps | no | -0.00 | -0.00 | 0.00 | 0.016 | 0.023 | 0.036 | 0.0404 | 0 | - | 0.031 | 0.197 |
| lat_-0.5mps | no | 0.00 | 0.00 | 0.00 | 0.018 | 0.037 | 0.028 | 0.0408 | 0 | - | 0.031 | 0.198 |
| lat_+1mps | no | -0.00 | -0.00 | 0.00 | 0.013 | 0.009 | 0.039 | 0.0402 | 0 | - | 0.031 | 0.193 |
| yaw_+1_mu0.4 | no | -0.11 | -0.04 | 0.56 | 0.055 | 0.170 | 0.647 | 0.0379 | 55 | - | 0.063 | 0.151 |
| yaw_+1_mu1 | no | -0.13 | -0.00 | 0.25 | 0.047 | 0.093 | 0.458 | 0.0373 | 67 | 0.74 | 0.064 | 0.179 |
| yaw_+1_mu1.6 | no | -0.20 | -0.03 | 0.13 | 0.055 | 0.154 | 0.665 | 0.0364 | 53 | 0.57 | 0.061 | 0.150 |
| yaw_-1_mu1.6 | no | 0.16 | 0.11 | -0.38 | 0.085 | 0.328 | 0.841 | -0.0251 | 152 | 1.92 | 0.174 | -0.050 |
| turn_3mps_0.8 | no | 3.17 | -0.06 | 0.35 | 0.094 | 0.109 | 0.371 | 0.0319 | 406 | 0.40 | 0.100 | 0.193 |
| push_moving_1mps | no | 1.15 | -0.02 | 0.09 | 0.054 | 0.090 | 0.253 | 0.0400 | 137 | 0.37 | 0.072 | 0.157 |
| push_moving_3mps | no | 3.07 | -0.05 | 0.08 | 0.074 | 0.233 | 0.255 | 0.0298 | 352 | 0.35 | 0.103 | 0.125 |
| push_moving_5mps | no | 3.08 | -0.04 | 0.06 | 0.073 | 0.245 | 0.265 | 0.0333 | 354 | 0.36 | 0.104 | 0.119 |
| rough10cm_2mps | no | 2.54 | -0.09 | 0.17 | 0.065 | 0.175 | 0.318 | 0.0397 | 342 | 0.42 | 0.077 | 0.165 |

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
