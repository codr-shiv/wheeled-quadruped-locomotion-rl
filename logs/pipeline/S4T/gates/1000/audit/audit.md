# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4T/gates/1000/export/final.pt`

**Gate: FAIL**, 270/307 checks pass. Top speed: top_speed_0kg 4.43 m/s, top_speed_10kg 4.38 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.0405 | 0.025 |
| onset_step_2mps | no wheel lift at command step (brake) | 0.0667 | 0.025 |
| fwd_3mps | front wheels not behind hips | 0.083 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.105 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.43 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.815 | 0.025 |
| lat_+0.5mps | tracks vy | 0.264 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.063 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.795 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| lat_-0.5mps | tracks vy | 0.253 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.066 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.05 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.145 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.875 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.16 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.21 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.077 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.209 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.065 | 0.05 |
| yaw_+1_mu1.6 | height near stance | 0.1191 | 0.05 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.25 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.838 | 0.2 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 1.0 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.833 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.421 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.315 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.51 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.057 | 0.05 |
| turn_3mps_0.8 | front wheels not behind hips | 0.068 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.55 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.085 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.935 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.258 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.096 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.002 | 0.002 | 0.009 | 0.0416 | 0 | - | 0.032 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.001 | 0.026 | 0.044 | 0.0348 | 1 | - | 0.077 | 0.130 |
| onset_step_2mps | no | 2.15 | 0.01 | -0.02 | 0.027 | 0.036 | 0.074 | 0.0360 | 206 | 0.30 | 0.059 | 0.183 |
| fwd_1mps | no | 1.11 | 0.00 | -0.00 | 0.024 | 0.003 | 0.053 | 0.0416 | 81 | 0.22 | 0.030 | 0.198 |
| fwd_2mps | no | 2.15 | 0.01 | -0.04 | 0.027 | 0.037 | 0.087 | 0.0406 | 205 | 0.30 | 0.041 | 0.196 |
| fwd_3mps | no | 3.05 | -0.01 | -0.01 | 0.012 | 0.024 | 0.149 | 0.0325 | 349 | 0.35 | 0.052 | 0.169 |
| fwd_4mps | no | 4.15 | 0.01 | 0.00 | 0.019 | 0.037 | 0.063 | 0.0332 | 466 | 0.35 | 0.034 | 0.154 |
| fwd_5mps | no | 4.36 | 0.01 | -0.00 | 0.019 | 0.040 | 0.073 | 0.0336 | 495 | 0.35 | 0.035 | 0.160 |
| top_speed_0kg | no | 4.42 | 0.01 | -0.00 | 0.011 | 0.021 | 0.106 | 0.0328 | 432 | 0.43 | 0.039 | 0.146 |
| top_speed_10kg | no | 4.36 | 0.01 | -0.00 | 0.020 | 0.040 | 0.071 | 0.0332 | 497 | 0.35 | 0.034 | 0.154 |
| lat_+0.5mps | no | 0.06 | 0.37 | 0.01 | 0.015 | 0.008 | 0.139 | 0.0328 | 60 | 0.50 | 0.043 | 0.162 |
| lat_-0.5mps | no | 0.07 | -0.37 | -0.00 | 0.014 | 0.008 | 0.137 | 0.0345 | 60 | 0.49 | 0.040 | 0.174 |
| lat_+1mps | no | 0.03 | 0.83 | 0.00 | 0.009 | 0.021 | 0.189 | 0.0319 | 130 | 0.48 | 0.044 | 0.166 |
| yaw_+1_mu0.4 | no | 0.08 | 0.01 | 1.00 | 0.020 | 0.032 | 0.143 | 0.0392 | 60 | - | 0.030 | 0.189 |
| yaw_+1_mu1 | no | 0.07 | -0.00 | 0.97 | 0.022 | 0.026 | 0.209 | 0.0315 | 75 | - | 0.033 | 0.157 |
| yaw_+1_mu1.6 | no | 0.42 | 0.01 | 0.17 | 0.119 | 0.250 | 0.838 | 0.0206 | 90 | 0.67 | 0.033 | 0.145 |
| yaw_-1_mu1.6 | no | 0.06 | 0.02 | -0.95 | 0.024 | 0.027 | 0.315 | 0.0231 | 80 | - | 0.034 | 0.149 |
| turn_3mps_0.8 | no | 3.14 | 0.10 | 0.59 | 0.014 | 0.066 | 0.120 | 0.0319 | 398 | 0.39 | 0.037 | 0.160 |
| push_moving_1mps | no | 1.11 | 0.00 | -0.01 | 0.026 | 0.037 | 0.075 | 0.0346 | 83 | 0.23 | 0.069 | 0.136 |
| push_moving_3mps | no | 3.05 | 0.01 | -0.01 | 0.013 | 0.043 | 0.144 | 0.0280 | 351 | 0.36 | 0.071 | 0.104 |
| push_moving_5mps | no | 4.36 | 0.06 | -0.01 | 0.024 | 0.056 | 0.101 | 0.0331 | 532 | 0.38 | 0.084 | 0.106 |
| rough10cm_2mps | no | 2.07 | 0.01 | -0.03 | 0.022 | 0.046 | 0.098 | 0.0370 | 252 | 0.38 | 0.056 | 0.164 |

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
