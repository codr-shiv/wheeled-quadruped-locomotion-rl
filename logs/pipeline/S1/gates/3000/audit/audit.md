# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/3000/export/final.pt`

**Gate: FAIL**, 279/307 checks pass. Top speed: top_speed_0kg 4.38 m/s, top_speed_10kg 4.35 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.1216 | 0.025 |
| onset_step_2mps | no wheel lift at command step (brake) | 0.1067 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.38 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| lat_+0.5mps | tracks vy | 0.224 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| lat_-0.5mps | tracks vy | 0.227 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.07 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.235 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.785 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.21 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.21 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.425 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.2 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.515 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.209 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.054 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.505 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.052 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.214 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.053 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.52 | 0.025 |
| turn_3mps_0.8 | hips near 0 | 0.201 | 0.2 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.8 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.53 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.318 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.091 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.04 | 0.00 | 0.00 | 0.006 | 0.006 | 0.025 | 0.0416 | 2 | - | 0.025 | 0.198 |
| stand_push_corner10kg | no | 0.07 | 0.00 | 0.00 | 0.003 | 0.030 | 0.063 | 0.0354 | 5 | - | 0.071 | 0.131 |
| onset_step_2mps | no | 2.06 | -0.00 | 0.00 | 0.017 | 0.003 | 0.057 | 0.0416 | 194 | 0.29 | 0.048 | 0.198 |
| fwd_1mps | no | 1.05 | -0.00 | 0.00 | 0.014 | 0.014 | 0.075 | 0.0416 | 77 | 0.23 | 0.025 | 0.198 |
| fwd_2mps | no | 2.06 | -0.00 | 0.00 | 0.017 | 0.002 | 0.057 | 0.0416 | 194 | 0.29 | 0.029 | 0.198 |
| fwd_3mps | no | 3.00 | -0.01 | 0.01 | 0.006 | 0.036 | 0.080 | 0.0398 | 345 | 0.36 | 0.031 | 0.179 |
| fwd_4mps | no | 3.85 | 0.01 | -0.01 | 0.006 | 0.040 | 0.169 | 0.0379 | 439 | 0.35 | 0.030 | 0.164 |
| fwd_5mps | no | 4.34 | 0.00 | 0.01 | 0.006 | 0.044 | 0.171 | 0.0368 | 512 | 0.37 | 0.028 | 0.163 |
| top_speed_0kg | no | 4.37 | 0.00 | -0.00 | 0.029 | 0.027 | 0.202 | 0.0360 | 470 | 0.48 | 0.028 | 0.144 |
| top_speed_10kg | no | 4.34 | 0.00 | -0.00 | 0.006 | 0.044 | 0.170 | 0.0377 | 512 | 0.37 | 0.030 | 0.164 |
| lat_+0.5mps | no | -0.02 | 0.39 | -0.02 | 0.012 | 0.008 | 0.159 | 0.0328 | 56 | 0.45 | 0.037 | 0.178 |
| lat_-0.5mps | no | -0.02 | -0.39 | 0.02 | 0.012 | 0.009 | 0.159 | 0.0322 | 56 | 0.45 | 0.037 | 0.175 |
| lat_+1mps | no | 0.05 | 0.87 | 0.02 | 0.006 | 0.040 | 0.190 | 0.0353 | 134 | 0.48 | 0.036 | 0.181 |
| yaw_+1_mu0.4 | no | 0.03 | 0.02 | 0.91 | 0.021 | 0.021 | 0.138 | 0.0399 | 55 | - | 0.025 | 0.181 |
| yaw_+1_mu1 | no | 0.03 | -0.02 | 0.83 | 0.022 | 0.017 | 0.200 | 0.0299 | 62 | - | 0.025 | 0.155 |
| yaw_+1_mu1.6 | no | 0.05 | -0.03 | 0.83 | 0.023 | 0.022 | 0.209 | 0.0253 | 63 | - | 0.036 | 0.130 |
| yaw_-1_mu1.6 | no | 0.03 | 0.02 | -0.83 | 0.021 | 0.018 | 0.214 | 0.0253 | 64 | - | 0.034 | 0.130 |
| turn_3mps_0.8 | no | 3.01 | 0.09 | 0.55 | 0.017 | 0.045 | 0.201 | 0.0349 | 384 | 0.40 | 0.042 | 0.151 |
| push_moving_1mps | no | 1.05 | -0.00 | 0.01 | 0.015 | 0.059 | 0.103 | 0.0358 | 80 | 0.23 | 0.073 | 0.137 |
| push_moving_3mps | no | 3.00 | 0.01 | -0.03 | 0.008 | 0.067 | 0.120 | 0.0311 | 347 | 0.36 | 0.064 | 0.111 |
| push_moving_5mps | no | 4.30 | 0.04 | 0.00 | 0.015 | 0.089 | 0.194 | 0.0332 | 538 | 0.39 | 0.112 | 0.089 |
| rough10cm_2mps | no | 2.04 | -0.00 | -0.01 | 0.017 | 0.063 | 0.129 | 0.0379 | 230 | 0.35 | 0.055 | 0.170 |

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
