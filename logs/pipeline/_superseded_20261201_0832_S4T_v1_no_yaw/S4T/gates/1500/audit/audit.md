# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4T/gates/1500/export/final.pt`

**Gate: FAIL**, 274/307 checks pass. Top speed: top_speed_0kg 4.32 m/s, top_speed_10kg 4.25 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no nosedive (accel) | 0.115 | 0.1 |
| onset_step_2mps | no wheel lift at command step (accel) | 0.1081 | 0.025 |
| fwd_3mps | front wheels not behind hips | 0.052 | 0.05 |
| top_speed_0kg | top speed >= 5 m/s | 4.32 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.75 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.085 | 0.025 |
| lat_+0.5mps | no drift on idle axis vx | 0.06 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.745 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.08 | 0.025 |
| lat_-0.5mps | tracks vy | 0.208 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.062 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.115 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.815 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.195 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.18 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.665 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.081 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.775 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.067 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.237 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.75 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.061 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.249 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.745 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.05 | 0.05 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.107 | 0.1 |
| turn_3mps_0.8 | front wheels not behind hips | 0.091 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.455 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.065 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.85 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.295 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.078 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | -0.00 | 0.00 | 0.00 | 0.005 | 0.003 | 0.008 | 0.0415 | 0 | - | 0.030 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.003 | 0.025 | 0.057 | 0.0345 | 1 | - | 0.078 | 0.128 |
| onset_step_2mps | no | 2.07 | -0.00 | 0.03 | 0.029 | 0.052 | 0.101 | 0.0350 | 196 | 0.29 | 0.062 | 0.154 |
| fwd_1mps | no | 1.11 | -0.00 | 0.03 | 0.027 | 0.005 | 0.079 | 0.0415 | 81 | 0.22 | 0.030 | 0.198 |
| fwd_2mps | no | 2.07 | -0.00 | 0.02 | 0.029 | 0.052 | 0.100 | 0.0411 | 196 | 0.29 | 0.045 | 0.198 |
| fwd_3mps | no | 3.05 | -0.00 | 0.03 | 0.004 | 0.036 | 0.114 | 0.0349 | 349 | 0.35 | 0.066 | 0.169 |
| fwd_4mps | no | 4.03 | -0.01 | 0.01 | 0.014 | 0.053 | 0.105 | 0.0341 | 469 | 0.36 | 0.046 | 0.156 |
| fwd_5mps | no | 4.21 | -0.02 | 0.02 | 0.014 | 0.049 | 0.119 | 0.0329 | 500 | 0.37 | 0.075 | 0.152 |
| top_speed_0kg | no | 4.30 | -0.01 | 0.01 | 0.016 | 0.028 | 0.147 | 0.0322 | 451 | 0.47 | 0.026 | 0.128 |
| top_speed_10kg | no | 4.21 | -0.03 | 0.01 | 0.014 | 0.049 | 0.119 | 0.0341 | 502 | 0.37 | 0.046 | 0.155 |
| lat_+0.5mps | no | 0.06 | 0.40 | 0.02 | 0.016 | 0.005 | 0.165 | 0.0337 | 67 | 0.51 | 0.040 | 0.163 |
| lat_-0.5mps | no | 0.06 | -0.40 | -0.02 | 0.015 | 0.007 | 0.161 | 0.0337 | 65 | 0.50 | 0.040 | 0.163 |
| lat_+1mps | no | 0.03 | 0.85 | 0.02 | 0.010 | 0.024 | 0.177 | 0.0351 | 125 | 0.46 | 0.033 | 0.180 |
| yaw_+1_mu0.4 | no | 0.08 | 0.01 | 1.02 | 0.023 | 0.009 | 0.144 | 0.0407 | 57 | - | 0.030 | 0.188 |
| yaw_+1_mu1 | no | 0.07 | 0.01 | 1.00 | 0.025 | 0.010 | 0.185 | 0.0339 | 67 | - | 0.030 | 0.165 |
| yaw_+1_mu1.6 | no | 0.06 | 0.01 | 1.00 | 0.027 | 0.015 | 0.237 | 0.0314 | 75 | - | 0.030 | 0.163 |
| yaw_-1_mu1.6 | no | 0.05 | -0.01 | -0.99 | 0.028 | 0.016 | 0.249 | 0.0315 | 79 | - | 0.030 | 0.161 |
| turn_3mps_0.8 | no | 3.00 | 0.08 | 0.56 | 0.021 | 0.107 | 0.177 | 0.0277 | 394 | 0.41 | 0.072 | 0.134 |
| push_moving_1mps | no | 1.12 | -0.00 | 0.01 | 0.027 | 0.042 | 0.081 | 0.0354 | 82 | 0.23 | 0.069 | 0.136 |
| push_moving_3mps | no | 3.07 | 0.01 | 0.01 | 0.007 | 0.051 | 0.123 | 0.0292 | 351 | 0.35 | 0.066 | 0.098 |
| push_moving_5mps | no | 4.21 | 0.06 | 0.00 | 0.018 | 0.075 | 0.149 | 0.0334 | 531 | 0.39 | 0.078 | 0.098 |
| rough10cm_2mps | no | 2.03 | 0.02 | -0.02 | 0.024 | 0.058 | 0.077 | 0.0373 | 243 | 0.37 | 0.057 | 0.160 |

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
