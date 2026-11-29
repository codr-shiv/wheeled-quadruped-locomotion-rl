# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/2500/export/final.pt`

**Gate: FAIL**, 275/307 checks pass. Top speed: top_speed_0kg 4.39 m/s, top_speed_10kg 4.36 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.1892 | 0.025 |
| fwd_3mps | hips near 0 | 0.221 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 4.39 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.82 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_+0.5mps | tracks vy | 0.275 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.065 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.78 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_-0.5mps | tracks vy | 0.277 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.057 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.13 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.06 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.8 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.2 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.19 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.298 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.07 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.41 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.302 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.082 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.45 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.305 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.069 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.465 | 0.025 |
| turn_3mps_0.8 | hips near 0 | 0.215 | 0.2 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.52 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.44 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.219 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | 0.00 | 0.005 | 0.004 | 0.006 | 0.0416 | 0 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.02 | 0.00 | 0.00 | 0.003 | 0.033 | 0.058 | 0.0337 | 2 | - | 0.075 | 0.130 |
| onset_step_2mps | no | 2.02 | -0.00 | 0.00 | 0.028 | 0.052 | 0.015 | 0.0398 | 187 | 0.29 | 0.045 | 0.194 |
| fwd_1mps | no | 1.02 | -0.00 | 0.00 | 0.021 | 0.047 | 0.057 | 0.0416 | 73 | 0.22 | 0.024 | 0.198 |
| fwd_2mps | no | 2.02 | -0.00 | 0.00 | 0.028 | 0.052 | 0.015 | 0.0416 | 187 | 0.29 | 0.024 | 0.198 |
| fwd_3mps | no | 2.96 | 0.01 | -0.05 | 0.013 | 0.020 | 0.221 | 0.0292 | 336 | 0.35 | 0.052 | 0.166 |
| fwd_4mps | no | 3.81 | 0.01 | 0.00 | 0.014 | 0.032 | 0.088 | 0.0392 | 423 | 0.34 | 0.046 | 0.182 |
| fwd_5mps | no | 4.29 | 0.01 | 0.00 | 0.013 | 0.037 | 0.110 | 0.0383 | 510 | 0.37 | 0.036 | 0.176 |
| top_speed_0kg | no | 4.35 | 0.01 | -0.00 | 0.020 | 0.023 | 0.156 | 0.0353 | 465 | 0.48 | 0.036 | 0.159 |
| top_speed_10kg | no | 4.29 | 0.01 | 0.00 | 0.013 | 0.036 | 0.110 | 0.0392 | 510 | 0.37 | 0.047 | 0.182 |
| lat_+0.5mps | no | -0.06 | 0.36 | -0.02 | 0.011 | 0.013 | 0.149 | 0.0372 | 60 | 0.51 | 0.024 | 0.185 |
| lat_-0.5mps | no | -0.06 | -0.36 | 0.02 | 0.011 | 0.012 | 0.148 | 0.0346 | 61 | 0.52 | 0.036 | 0.164 |
| lat_+1mps | no | -0.04 | 0.81 | -0.01 | 0.008 | 0.036 | 0.193 | 0.0334 | 138 | 0.52 | 0.024 | 0.185 |
| yaw_+1_mu0.4 | no | -0.00 | -0.03 | 0.94 | 0.021 | 0.019 | 0.131 | 0.0408 | 51 | - | 0.027 | 0.167 |
| yaw_+1_mu1 | no | 0.05 | 0.01 | 0.85 | 0.024 | 0.028 | 0.298 | 0.0263 | 64 | - | 0.037 | 0.149 |
| yaw_+1_mu1.6 | no | 0.04 | 0.01 | 0.82 | 0.025 | 0.028 | 0.302 | 0.0254 | 67 | - | 0.039 | 0.132 |
| yaw_-1_mu1.6 | no | 0.02 | -0.01 | -0.83 | 0.024 | 0.026 | 0.305 | 0.0263 | 67 | - | 0.036 | 0.149 |
| turn_3mps_0.8 | no | 2.93 | 0.02 | 0.62 | 0.019 | 0.037 | 0.215 | 0.0308 | 382 | 0.40 | 0.039 | 0.158 |
| push_moving_1mps | no | 1.03 | -0.00 | 0.02 | 0.021 | 0.082 | 0.087 | 0.0350 | 75 | 0.22 | 0.071 | 0.130 |
| push_moving_3mps | no | 2.93 | 0.00 | -0.00 | 0.022 | 0.083 | 0.135 | 0.0310 | 338 | 0.36 | 0.088 | 0.077 |
| push_moving_5mps | no | 4.30 | 0.04 | 0.04 | 0.020 | 0.079 | 0.132 | 0.0370 | 532 | 0.38 | 0.085 | 0.125 |
| rough10cm_2mps | no | 1.97 | -0.00 | -0.00 | 0.025 | 0.091 | 0.097 | 0.0364 | 223 | 0.35 | 0.050 | 0.157 |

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
