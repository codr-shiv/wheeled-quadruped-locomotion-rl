# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4T/gates/1000/export/final.pt`

**Gate: FAIL**, 276/307 checks pass. Top speed: top_speed_0kg 4.30 m/s, top_speed_10kg 4.32 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.1622 | 0.025 |
| onset_step_2mps | no wheel lift at command step (brake) | 0.1067 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.3 | 5.0 |
| lat_+0.5mps | torque <= 75% available (derating): violation fraction | 0.04 | 0.025 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.805 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_+0.5mps | no drift on idle axis vx | 0.055 | 0.05 |
| lat_-0.5mps | torque <= 75% available (derating): violation fraction | 0.045 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.84 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_-0.5mps | no drift on idle axis vx | 0.052 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.06 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.16 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.825 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.145 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.165 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.249 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.051 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.248 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.059 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.53 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.252 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.058 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.54 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.39 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.765 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.311 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.004 | 0.007 | 0.007 | 0.0416 | 0 | - | 0.032 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.003 | 0.026 | 0.045 | 0.0342 | 1 | - | 0.081 | 0.129 |
| onset_step_2mps | no | 2.08 | -0.01 | 0.03 | 0.023 | 0.026 | 0.075 | 0.0349 | 195 | 0.29 | 0.044 | 0.180 |
| fwd_1mps | no | 1.08 | -0.00 | 0.01 | 0.019 | 0.004 | 0.057 | 0.0416 | 77 | 0.22 | 0.031 | 0.198 |
| fwd_2mps | no | 2.07 | -0.01 | 0.03 | 0.023 | 0.026 | 0.075 | 0.0416 | 195 | 0.29 | 0.037 | 0.198 |
| fwd_3mps | no | 3.03 | 0.00 | -0.00 | 0.004 | 0.026 | 0.017 | 0.0351 | 347 | 0.35 | 0.058 | 0.169 |
| fwd_4mps | no | 4.11 | -0.00 | -0.00 | 0.010 | 0.026 | 0.092 | 0.0338 | 462 | 0.35 | 0.031 | 0.160 |
| fwd_5mps | no | 4.31 | -0.00 | -0.01 | 0.011 | 0.024 | 0.104 | 0.0343 | 492 | 0.35 | 0.034 | 0.163 |
| top_speed_0kg | no | 4.26 | -0.00 | 0.00 | 0.021 | 0.013 | 0.132 | 0.0346 | 444 | 0.46 | 0.042 | 0.152 |
| top_speed_10kg | no | 4.31 | -0.00 | -0.01 | 0.011 | 0.024 | 0.103 | 0.0338 | 492 | 0.35 | 0.031 | 0.160 |
| lat_+0.5mps | no | 0.05 | 0.42 | 0.00 | 0.016 | 0.017 | 0.146 | 0.0359 | 64 | 0.47 | 0.040 | 0.174 |
| lat_-0.5mps | no | 0.05 | -0.42 | -0.00 | 0.016 | 0.017 | 0.144 | 0.0361 | 65 | 0.47 | 0.039 | 0.175 |
| lat_+1mps | no | 0.03 | 0.85 | -0.00 | 0.011 | 0.009 | 0.173 | 0.0328 | 137 | 0.50 | 0.051 | 0.156 |
| yaw_+1_mu0.4 | no | 0.04 | -0.00 | 1.06 | 0.024 | 0.016 | 0.152 | 0.0404 | 69 | - | 0.031 | 0.190 |
| yaw_+1_mu1 | no | 0.04 | -0.01 | 0.98 | 0.028 | 0.017 | 0.249 | 0.0348 | 85 | - | 0.031 | 0.168 |
| yaw_+1_mu1.6 | no | 0.03 | -0.01 | 0.89 | 0.031 | 0.019 | 0.248 | 0.0315 | 89 | - | 0.031 | 0.169 |
| yaw_-1_mu1.6 | no | 0.04 | 0.01 | -0.89 | 0.030 | 0.021 | 0.252 | 0.0316 | 88 | - | 0.031 | 0.173 |
| turn_3mps_0.8 | no | 2.80 | 0.04 | 0.55 | 0.020 | 0.078 | 0.168 | 0.0322 | 365 | 0.40 | 0.059 | 0.139 |
| push_moving_1mps | no | 1.09 | 0.00 | -0.01 | 0.021 | 0.052 | 0.089 | 0.0357 | 80 | 0.23 | 0.074 | 0.136 |
| push_moving_3mps | no | 3.06 | -0.01 | 0.03 | 0.005 | 0.045 | 0.105 | 0.0309 | 349 | 0.35 | 0.064 | 0.112 |
| push_moving_5mps | no | 4.27 | 0.03 | -0.02 | 0.016 | 0.056 | 0.119 | 0.0337 | 524 | 0.38 | 0.075 | 0.120 |
| rough10cm_2mps | no | 2.04 | -0.01 | -0.00 | 0.020 | 0.046 | 0.097 | 0.0375 | 244 | 0.37 | 0.057 | 0.160 |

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
