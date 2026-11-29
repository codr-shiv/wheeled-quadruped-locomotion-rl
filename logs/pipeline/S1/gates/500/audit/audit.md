# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/500/export/final.pt`

**Gate: FAIL**, 258/307 checks pass. Top speed: top_speed_0kg 3.37 m/s, top_speed_10kg 4.25 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | no drift at zero command (speed) | 0.0588 | 0.05 |
| onset_step_2mps | no wheel lift at command step (brake) | 0.16 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 3.37 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.685 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| lat_+0.5mps | tracks vy | 0.336 | 0.2 |
| lat_-0.5mps | joint speed <= 75% no-load: violation fraction | 0.065 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.625 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| lat_-0.5mps | tracks vy | 0.31 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.105 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.12 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.795 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.2 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.185 | 0.025 |
| lat_+1mps | tracks vy | 0.216 | 0.2 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.225 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.071 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| yaw_+1_mu1.6 | self-clearance gap | 0.009 | 0.02 |
| yaw_+1_mu1.6 | height near stance | 0.0804 | 0.05 |
| yaw_+1_mu1.6 | no large height changes | 0.0277 | 0.018 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.291 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.801 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.051 | 0.05 |
| yaw_+1_mu1.6 | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.67 | 0.025 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.6 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.247 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.424 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.076 | 0.05 |
| yaw_-1_mu1.6 | self-clearance gap | 0.0106 | 0.02 |
| yaw_-1_mu1.6 | height near stance | 0.0695 | 0.05 |
| yaw_-1_mu1.6 | no large height changes | 0.0301 | 0.018 |
| yaw_-1_mu1.6 | level body (tilt RMS) | 0.256 | 0.1 |
| yaw_-1_mu1.6 | hips near 0 | 0.746 | 0.2 |
| yaw_-1_mu1.6 | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.535 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.655 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.364 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.089 | 0.05 |
| turn_3mps_0.8 | hips near 0 | 0.215 | 0.2 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.55 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.35 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.312 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.06 | -0.00 | -0.00 | 0.006 | 0.001 | 0.031 | 0.0416 | 3 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.07 | 0.00 | 0.00 | 0.004 | 0.035 | 0.057 | 0.0346 | 5 | - | 0.077 | 0.128 |
| onset_step_2mps | no | 2.22 | 0.00 | -0.00 | 0.032 | 0.012 | 0.138 | 0.0345 | 219 | 0.31 | 0.057 | 0.179 |
| fwd_1mps | no | 1.12 | -0.00 | 0.00 | 0.019 | 0.007 | 0.047 | 0.0416 | 82 | 0.23 | 0.024 | 0.198 |
| fwd_2mps | no | 2.22 | 0.00 | -0.00 | 0.032 | 0.013 | 0.138 | 0.0415 | 219 | 0.31 | 0.024 | 0.198 |
| fwd_3mps | no | 2.99 | -0.01 | 0.03 | 0.021 | 0.027 | 0.110 | 0.0397 | 343 | 0.36 | 0.038 | 0.194 |
| fwd_4mps | no | 4.08 | 0.01 | 0.00 | 0.026 | 0.014 | 0.097 | 0.0371 | 453 | 0.34 | 0.027 | 0.182 |
| fwd_5mps | no | 4.23 | 0.00 | -0.00 | 0.029 | 0.013 | 0.108 | 0.0350 | 486 | 0.36 | 0.024 | 0.172 |
| top_speed_0kg | no | 3.14 | 0.00 | -0.00 | 0.019 | 0.013 | 0.101 | 0.0361 | 318 | 0.45 | 0.024 | 0.165 |
| top_speed_10kg | no | 4.24 | 0.01 | 0.00 | 0.029 | 0.013 | 0.105 | 0.0371 | 480 | 0.35 | 0.027 | 0.182 |
| lat_+0.5mps | no | 0.02 | 0.33 | -0.00 | 0.016 | 0.025 | 0.160 | 0.0379 | 61 | 0.57 | 0.031 | 0.181 |
| lat_-0.5mps | no | 0.01 | -0.35 | 0.00 | 0.015 | 0.027 | 0.167 | 0.0379 | 62 | 0.56 | 0.032 | 0.179 |
| lat_+1mps | no | 0.04 | 0.78 | -0.01 | 0.011 | 0.015 | 0.179 | 0.0353 | 132 | 0.52 | 0.029 | 0.185 |
| yaw_+1_mu0.4 | no | 0.02 | -0.03 | 0.97 | 0.025 | 0.013 | 0.164 | 0.0408 | 67 | - | 0.030 | 0.197 |
| yaw_+1_mu1 | no | 0.04 | 0.03 | 0.87 | 0.032 | 0.060 | 0.225 | 0.0244 | 90 | - | 0.061 | 0.123 |
| yaw_+1_mu1.6 | no | 0.42 | 0.08 | 0.75 | 0.080 | 0.291 | 0.801 | 0.0090 | 235 | 1.64 | 0.090 | 0.094 |
| yaw_-1_mu1.6 | no | 0.36 | -0.09 | -0.80 | 0.069 | 0.256 | 0.746 | 0.0106 | 211 | 1.61 | 0.097 | 0.096 |
| turn_3mps_0.8 | no | 2.96 | 0.01 | 0.55 | 0.023 | 0.034 | 0.215 | 0.0338 | 365 | 0.38 | 0.026 | 0.179 |
| push_moving_1mps | no | 1.11 | -0.00 | 0.02 | 0.019 | 0.044 | 0.076 | 0.0351 | 83 | 0.23 | 0.070 | 0.132 |
| push_moving_3mps | no | 3.01 | -0.02 | 0.01 | 0.020 | 0.070 | 0.155 | 0.0309 | 346 | 0.36 | 0.055 | 0.143 |
| push_moving_5mps | no | 4.11 | -0.01 | 0.02 | 0.034 | 0.094 | 0.163 | 0.0350 | 500 | 0.38 | 0.102 | 0.133 |
| rough10cm_2mps | no | 2.12 | -0.05 | 0.02 | 0.028 | 0.044 | 0.173 | 0.0386 | 261 | 0.38 | 0.051 | 0.173 |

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
