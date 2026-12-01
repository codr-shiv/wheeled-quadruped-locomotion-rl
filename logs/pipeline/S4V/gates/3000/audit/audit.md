# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/3000/export/final.pt`

**Gate: FAIL**, 276/307 checks pass. Top speed: top_speed_0kg 4.43 m/s, top_speed_10kg 3.85 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0667 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.43 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.635 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| lat_+0.5mps | tracks vy | 0.222 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.073 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| lat_-0.5mps | tracks vy | 0.212 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.073 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.155 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.145 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.17 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.101 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.65 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.085 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.205 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.081 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.3 | 0.2 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.03 | 0.025 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.645 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.067 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.251 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.71 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.077 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.555 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.665 | 0.025 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.004 | 0.006 | 0.007 | 0.0416 | 0 | - | 0.030 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.003 | 0.028 | 0.054 | 0.0337 | 1 | - | 0.081 | 0.129 |
| onset_step_2mps | no | 2.04 | -0.00 | 0.02 | 0.027 | 0.034 | 0.052 | 0.0346 | 190 | 0.29 | 0.054 | 0.177 |
| fwd_1mps | no | 1.06 | -0.00 | -0.00 | 0.024 | 0.011 | 0.043 | 0.0416 | 76 | 0.22 | 0.029 | 0.198 |
| fwd_2mps | no | 2.04 | -0.00 | 0.02 | 0.027 | 0.034 | 0.055 | 0.0400 | 190 | 0.29 | 0.031 | 0.194 |
| fwd_3mps | no | 3.05 | 0.00 | 0.02 | 0.018 | 0.040 | 0.121 | 0.0343 | 350 | 0.36 | 0.048 | 0.168 |
| fwd_4mps | no | 4.04 | -0.01 | 0.01 | 0.021 | 0.041 | 0.095 | 0.0307 | 462 | 0.35 | 0.043 | 0.137 |
| fwd_5mps | no | 4.91 | -0.02 | 0.01 | 0.027 | 0.038 | 0.173 | 0.0325 | 661 | 0.42 | 0.048 | 0.148 |
| top_speed_0kg | no | 4.39 | -0.02 | 0.00 | 0.010 | 0.034 | 0.151 | 0.0301 | 487 | 0.49 | 0.040 | 0.127 |
| top_speed_10kg | no | 3.79 | -0.01 | -0.00 | 0.022 | 0.056 | 0.118 | 0.0309 | 447 | 0.37 | 0.043 | 0.136 |
| lat_+0.5mps | no | 0.07 | 0.39 | 0.01 | 0.015 | 0.016 | 0.132 | 0.0366 | 59 | 0.46 | 0.037 | 0.170 |
| lat_-0.5mps | no | 0.07 | -0.39 | -0.01 | 0.015 | 0.015 | 0.125 | 0.0362 | 59 | 0.45 | 0.041 | 0.165 |
| lat_+1mps | no | 0.10 | 0.84 | 0.00 | 0.010 | 0.007 | 0.174 | 0.0346 | 126 | 0.46 | 0.034 | 0.175 |
| yaw_+1_mu0.4 | no | 0.08 | 0.02 | 1.01 | 0.026 | 0.024 | 0.134 | 0.0397 | 58 | - | 0.029 | 0.192 |
| yaw_+1_mu1 | no | 0.08 | 0.02 | 0.99 | 0.029 | 0.021 | 0.205 | 0.0305 | 76 | - | 0.029 | 0.164 |
| yaw_+1_mu1.6 | no | 0.07 | 0.03 | 0.97 | 0.032 | 0.026 | 0.300 | 0.0273 | 88 | - | 0.035 | 0.156 |
| yaw_-1_mu1.6 | no | 0.08 | -0.02 | -0.98 | 0.031 | 0.020 | 0.251 | 0.0286 | 82 | - | 0.031 | 0.158 |
| turn_3mps_0.8 | no | 2.77 | -0.01 | 0.72 | 0.031 | 0.094 | 0.161 | 0.0290 | 362 | 0.41 | 0.061 | 0.138 |
| push_moving_1mps | no | 1.05 | 0.00 | -0.01 | 0.026 | 0.038 | 0.062 | 0.0354 | 78 | 0.23 | 0.072 | 0.132 |
| push_moving_3mps | no | 3.05 | -0.00 | -0.01 | 0.019 | 0.041 | 0.155 | 0.0268 | 351 | 0.36 | 0.058 | 0.110 |
| push_moving_5mps | no | 4.79 | 0.05 | 0.00 | 0.032 | 0.052 | 0.186 | 0.0322 | 648 | 0.42 | 0.078 | 0.128 |
| rough10cm_2mps | no | 2.00 | -0.01 | -0.01 | 0.025 | 0.042 | 0.094 | 0.0373 | 236 | 0.37 | 0.056 | 0.157 |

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
