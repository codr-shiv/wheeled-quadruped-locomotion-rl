# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/500/export/final.pt`

**Gate: FAIL**, 280/307 checks pass. Top speed: top_speed_0kg 4.04 m/s, top_speed_10kg 3.27 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | hips near 0 | 0.243 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 4.04 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| lat_+0.5mps | tracks vy | 0.213 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.06 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.7 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| lat_-0.5mps | tracks vy | 0.214 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.059 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.18 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.69 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.15 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.165 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.094 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.675 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.072 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.055 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.249 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.224 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.76 | 0.025 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.112 | 0.1 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.525 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.675 | 0.025 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.004 | 0.003 | 0.007 | 0.0416 | 0 | - | 0.030 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.004 | 0.024 | 0.064 | 0.0331 | 1 | - | 0.076 | 0.129 |
| onset_step_2mps | no | 2.11 | 0.00 | -0.01 | 0.027 | 0.040 | 0.031 | 0.0348 | 200 | 0.29 | 0.052 | 0.179 |
| fwd_1mps | no | 1.11 | 0.00 | -0.01 | 0.028 | 0.008 | 0.054 | 0.0416 | 82 | 0.23 | 0.029 | 0.198 |
| fwd_2mps | no | 2.11 | 0.00 | -0.01 | 0.027 | 0.040 | 0.032 | 0.0399 | 200 | 0.29 | 0.034 | 0.195 |
| fwd_3mps | no | 2.91 | 0.00 | -0.03 | 0.017 | 0.047 | 0.243 | 0.0324 | 334 | 0.36 | 0.052 | 0.163 |
| fwd_4mps | no | 3.98 | 0.01 | -0.01 | 0.016 | 0.034 | 0.131 | 0.0316 | 460 | 0.36 | 0.029 | 0.138 |
| fwd_5mps | no | 4.73 | 0.00 | -0.00 | 0.029 | 0.032 | 0.207 | 0.0321 | 647 | 0.42 | 0.031 | 0.146 |
| top_speed_0kg | no | 4.01 | 0.01 | -0.01 | 0.008 | 0.044 | 0.168 | 0.0305 | 445 | 0.49 | 0.033 | 0.124 |
| top_speed_10kg | no | 3.06 | 0.00 | -0.01 | 0.033 | 0.061 | 0.124 | 0.0315 | 327 | 0.33 | 0.034 | 0.137 |
| lat_+0.5mps | no | 0.06 | 0.39 | 0.01 | 0.016 | 0.017 | 0.143 | 0.0356 | 61 | 0.48 | 0.042 | 0.163 |
| lat_-0.5mps | no | 0.06 | -0.39 | -0.02 | 0.016 | 0.012 | 0.152 | 0.0353 | 61 | 0.47 | 0.042 | 0.163 |
| lat_+1mps | no | 0.09 | 0.84 | 0.01 | 0.010 | 0.010 | 0.192 | 0.0343 | 129 | 0.47 | 0.037 | 0.174 |
| yaw_+1_mu0.4 | no | 0.07 | 0.05 | 1.00 | 0.024 | 0.025 | 0.132 | 0.0392 | 56 | - | 0.029 | 0.188 |
| yaw_+1_mu1 | no | 0.05 | 0.03 | 0.97 | 0.026 | 0.022 | 0.171 | 0.0309 | 67 | - | 0.029 | 0.163 |
| yaw_+1_mu1.6 | no | 0.04 | 0.01 | 0.97 | 0.028 | 0.022 | 0.249 | 0.0266 | 77 | - | 0.040 | 0.149 |
| yaw_-1_mu1.6 | no | 0.05 | -0.02 | -0.97 | 0.028 | 0.019 | 0.224 | 0.0273 | 76 | - | 0.036 | 0.150 |
| turn_3mps_0.8 | no | 2.79 | -0.01 | 0.66 | 0.028 | 0.112 | 0.140 | 0.0332 | 358 | 0.40 | 0.069 | 0.147 |
| push_moving_1mps | no | 1.11 | 0.00 | -0.01 | 0.029 | 0.042 | 0.076 | 0.0355 | 84 | 0.23 | 0.067 | 0.137 |
| push_moving_3mps | no | 2.95 | 0.01 | -0.03 | 0.017 | 0.061 | 0.225 | 0.0274 | 345 | 0.36 | 0.074 | 0.093 |
| push_moving_5mps | no | 4.55 | 0.06 | -0.02 | 0.033 | 0.055 | 0.218 | 0.0311 | 631 | 0.43 | 0.069 | 0.121 |
| rough10cm_2mps | no | 2.04 | 0.01 | -0.01 | 0.023 | 0.048 | 0.075 | 0.0375 | 246 | 0.37 | 0.055 | 0.161 |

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
