# Deployability audit: `/home/robotics/xterra_high_speed_challenge/logs/pipeline/S0/gates/500/export/final.pt`

**Gate: FAIL**, 256/307 checks pass. Top speed: top_speed_0kg 3.11 m/s, top_speed_10kg 3.05 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | stance matches default_joint_pos | 0.102 | 0.1 |
| onset_step_2mps | height near stance | 0.0625 | 0.05 |
| onset_step_2mps | tracks vx | 0.486 | 0.2 |
| onset_step_2mps | no wheel lift at command step (accel) | 0.2973 | 0.025 |
| onset_step_2mps | no nosedive (brake) | 0.114 | 0.1 |
| fwd_1mps | height near stance | 0.0618 | 0.05 |
| fwd_1mps | no drift on idle axis wz | 0.05 | 0.05 |
| fwd_2mps | height near stance | 0.0651 | 0.05 |
| fwd_2mps | tracks vx | 0.457 | 0.2 |
| fwd_3mps | height near stance | 0.0501 | 0.05 |
| fwd_3mps | no drift on idle axis wz | 0.052 | 0.05 |
| fwd_4mps | reaches the commanded speed (justifies leg use) | 0.24 | 0.2 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.396 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.11 | 5.0 |
| lat_+0.5mps | tracks vy | 1.0 | 0.2 |
| lat_-0.5mps | tracks vy | 1.0 | 0.2 |
| lat_+1mps | tracks vy | 1.0 | 0.2 |
| yaw_+1_mu0.4 | height near stance | 0.054 | 0.05 |
| yaw_+1_mu0.4 | hips near 0 | 0.528 | 0.2 |
| yaw_+1_mu0.4 | front wheels not behind hips | 0.077 | 0.05 |
| yaw_+1_mu0.4 | tracks wz | 0.279 | 0.2 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.121 | 0.05 |
| yaw_+1_mu1 | height near stance | 0.0555 | 0.05 |
| yaw_+1_mu1 | level body (tilt RMS) | 0.1 | 0.1 |
| yaw_+1_mu1 | hips near 0 | 0.521 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.11 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.155 | 0.025 |
| yaw_+1_mu1 | tracks wz | 0.754 | 0.2 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.092 | 0.05 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.103 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.293 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.094 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.315 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.913 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.136 | 0.05 |
| yaw_-1_mu1.6 | height near stance | 0.055 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.457 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.11 | 0.05 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.11 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.51 | 0.025 |
| yaw_-1_mu1.6 | tracks wz | 0.808 | 0.2 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.055 | 0.05 |
| turn_3mps_0.8 | height near stance | 0.0794 | 0.05 |
| turn_3mps_0.8 | hips near 0 | 0.453 | 0.2 |
| turn_3mps_0.8 | front wheels not behind hips | 0.104 | 0.05 |
| turn_3mps_0.8 | tracks wz | 0.882 | 0.2 |
| push_moving_1mps | height near stance | 0.0536 | 0.05 |
| push_moving_3mps | height near stance | 0.0606 | 0.05 |
| push_moving_3mps | recovers from 250 N push | 3.06 | 2.0 |
| push_moving_5mps | height near stance | 0.0651 | 0.05 |
| push_moving_5mps | recovers from 250 N push | 3.08 | 2.0 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.016 | 0.012 | 0.017 | 0.0415 | 0 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.04 | 0.00 | 0.01 | 0.029 | 0.059 | 0.287 | 0.0367 | 8 | - | 0.083 | 0.114 |
| onset_step_2mps | no | 2.97 | -0.01 | -0.02 | 0.062 | 0.081 | 0.142 | 0.0361 | 313 | 0.33 | 0.080 | 0.169 |
| fwd_1mps | no | 1.16 | 0.00 | -0.05 | 0.062 | 0.032 | 0.190 | 0.0416 | 92 | 0.24 | 0.034 | 0.198 |
| fwd_2mps | no | 2.91 | 0.01 | -0.04 | 0.065 | 0.081 | 0.124 | 0.0381 | 304 | 0.32 | 0.052 | 0.190 |
| fwd_3mps | no | 3.05 | -0.03 | 0.05 | 0.050 | 0.056 | 0.086 | 0.0374 | 332 | 0.34 | 0.064 | 0.187 |
| fwd_4mps | no | 3.04 | -0.03 | 0.04 | 0.046 | 0.049 | 0.087 | 0.0377 | 332 | 0.34 | 0.084 | 0.150 |
| fwd_5mps | no | 3.02 | -0.02 | 0.03 | 0.045 | 0.049 | 0.073 | 0.0365 | 328 | 0.34 | 0.093 | 0.132 |
| top_speed_0kg | no | 3.11 | -0.04 | 0.09 | 0.008 | 0.036 | 0.114 | 0.0351 | 311 | 0.45 | 0.064 | 0.159 |
| top_speed_10kg | no | 3.04 | -0.03 | 0.04 | 0.046 | 0.051 | 0.092 | 0.0377 | 332 | 0.34 | 0.084 | 0.150 |
| lat_+0.5mps | no | -0.00 | 0.00 | 0.00 | 0.015 | 0.005 | 0.013 | 0.0416 | 0 | - | 0.024 | 0.197 |
| lat_-0.5mps | no | 0.02 | -0.00 | 0.00 | 0.019 | 0.019 | 0.036 | 0.0413 | 1 | - | 0.024 | 0.198 |
| lat_+1mps | no | -0.00 | 0.00 | -0.00 | 0.014 | 0.023 | 0.010 | 0.0416 | 0 | - | 0.024 | 0.191 |
| yaw_+1_mu0.4 | no | -0.12 | 0.02 | 0.72 | 0.054 | 0.076 | 0.528 | 0.0385 | 54 | - | 0.042 | 0.140 |
| yaw_+1_mu1 | no | 0.09 | 0.03 | 0.25 | 0.055 | 0.100 | 0.521 | 0.0310 | 57 | - | 0.060 | 0.143 |
| yaw_+1_mu1.6 | no | -0.14 | -0.01 | 0.09 | 0.041 | 0.103 | 0.293 | 0.0310 | 58 | - | 0.099 | 0.152 |
| yaw_-1_mu1.6 | no | 0.06 | -0.02 | -0.19 | 0.055 | 0.076 | 0.457 | 0.0246 | 59 | - | 0.056 | 0.114 |
| turn_3mps_0.8 | no | 3.07 | -0.01 | 0.09 | 0.079 | 0.038 | 0.453 | 0.0331 | 356 | 0.36 | 0.079 | 0.198 |
| push_moving_1mps | no | 1.26 | 0.01 | -0.11 | 0.054 | 0.056 | 0.234 | 0.0333 | 119 | 0.29 | 0.070 | 0.156 |
| push_moving_3mps | no | 3.04 | -0.00 | -0.00 | 0.061 | 0.147 | 0.171 | 0.0356 | 336 | 0.34 | 0.118 | 0.106 |
| push_moving_5mps | no | 3.04 | 0.00 | -0.00 | 0.065 | 0.180 | 0.196 | 0.0368 | 339 | 0.35 | 0.122 | 0.096 |
| rough10cm_2mps | no | 2.86 | -0.01 | -0.01 | 0.064 | 0.108 | 0.160 | 0.0388 | 359 | 0.39 | 0.112 | 0.136 |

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
