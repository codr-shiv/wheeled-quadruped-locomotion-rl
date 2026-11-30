# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S6_4.44/gates/500/export/final.pt`

**Gate: FAIL**, 282/307 checks pass. Top speed: top_speed_0kg 4.54 m/s, top_speed_10kg 4.55 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | no drift at zero command (speed) | 0.0936 | 0.05 |
| onset_step_2mps | no wheel lift at command step (accel) | 0.1351 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.54 | 5.0 |
| lat_+0.5mps | torque <= 75% available (derating): violation fraction | 0.065 | 0.025 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.795 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_-0.5mps | torque <= 75% available (derating): violation fraction | 0.07 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.775 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.075 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.17 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.925 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.155 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.155 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.555 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.224 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.269 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.266 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.68 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.555 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.226 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.09 | 0.00 | -0.00 | 0.002 | 0.002 | 0.028 | 0.0416 | 5 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.11 | 0.00 | 0.00 | 0.002 | 0.021 | 0.054 | 0.0357 | 7 | - | 0.071 | 0.128 |
| onset_step_2mps | no | 2.04 | 0.01 | -0.03 | 0.022 | 0.040 | 0.077 | 0.0367 | 191 | 0.29 | 0.032 | 0.186 |
| fwd_1mps | no | 1.07 | 0.00 | -0.01 | 0.018 | 0.014 | 0.054 | 0.0416 | 77 | 0.22 | 0.023 | 0.198 |
| fwd_2mps | no | 2.04 | 0.00 | -0.03 | 0.022 | 0.040 | 0.077 | 0.0416 | 191 | 0.29 | 0.039 | 0.198 |
| fwd_3mps | no | 3.02 | -0.00 | -0.04 | 0.001 | 0.042 | 0.188 | 0.0311 | 349 | 0.36 | 0.056 | 0.163 |
| fwd_4mps | no | 3.98 | 0.02 | 0.00 | 0.015 | 0.032 | 0.080 | 0.0341 | 453 | 0.35 | 0.043 | 0.157 |
| fwd_5mps | no | 4.54 | 0.02 | 0.01 | 0.022 | 0.020 | 0.120 | 0.0318 | 566 | 0.39 | 0.042 | 0.145 |
| top_speed_0kg | no | 4.44 | 0.03 | -0.01 | 0.014 | 0.011 | 0.138 | 0.0326 | 471 | 0.47 | 0.041 | 0.132 |
| top_speed_10kg | no | 4.54 | 0.02 | 0.01 | 0.022 | 0.020 | 0.121 | 0.0339 | 567 | 0.39 | 0.044 | 0.152 |
| lat_+0.5mps | no | -0.02 | 0.42 | -0.01 | 0.016 | 0.014 | 0.180 | 0.0337 | 67 | 0.49 | 0.038 | 0.173 |
| lat_-0.5mps | no | -0.01 | -0.42 | 0.01 | 0.016 | 0.012 | 0.183 | 0.0335 | 65 | 0.48 | 0.038 | 0.172 |
| lat_+1mps | no | 0.03 | 0.89 | -0.01 | 0.008 | 0.012 | 0.175 | 0.0322 | 135 | 0.47 | 0.045 | 0.166 |
| yaw_+1_mu0.4 | no | 0.02 | 0.03 | 1.05 | 0.023 | 0.013 | 0.135 | 0.0404 | 65 | - | 0.023 | 0.177 |
| yaw_+1_mu1 | no | -0.01 | -0.00 | 0.97 | 0.025 | 0.016 | 0.224 | 0.0335 | 80 | - | 0.023 | 0.163 |
| yaw_+1_mu1.6 | no | -0.02 | 0.01 | 0.95 | 0.027 | 0.017 | 0.269 | 0.0309 | 84 | - | 0.024 | 0.160 |
| yaw_-1_mu1.6 | no | -0.02 | -0.03 | -0.95 | 0.028 | 0.017 | 0.266 | 0.0306 | 88 | - | 0.025 | 0.162 |
| turn_3mps_0.8 | no | 2.91 | 0.00 | 0.62 | 0.016 | 0.063 | 0.133 | 0.0290 | 384 | 0.41 | 0.057 | 0.155 |
| push_moving_1mps | no | 1.07 | 0.00 | -0.01 | 0.019 | 0.038 | 0.073 | 0.0355 | 79 | 0.23 | 0.069 | 0.131 |
| push_moving_3mps | no | 2.88 | -0.01 | 0.02 | 0.021 | 0.061 | 0.110 | 0.0324 | 324 | 0.35 | 0.071 | 0.107 |
| push_moving_5mps | no | 4.45 | 0.03 | 0.01 | 0.025 | 0.057 | 0.140 | 0.0329 | 582 | 0.40 | 0.078 | 0.119 |
| rough10cm_2mps | no | 2.00 | -0.02 | -0.01 | 0.021 | 0.043 | 0.099 | 0.0392 | 231 | 0.36 | 0.049 | 0.172 |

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
