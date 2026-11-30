# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S3/gates/3000/export/final.pt`

**Gate: FAIL**, 282/307 checks pass. Top speed: top_speed_0kg 4.28 m/s, top_speed_10kg 4.21 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | front wheels not behind hips | 0.064 | 0.05 |
| top_speed_0kg | top speed >= 5 m/s | 4.28 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.715 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| lat_+0.5mps | tracks vy | 0.34 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.71 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| lat_-0.5mps | tracks vy | 0.354 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.09 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.635 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.165 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.18 | 0.025 |
| lat_+1mps | tracks vy | 0.2 | 0.2 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.233 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.495 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.273 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.52 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.268 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.55 | 0.025 |
| turn_3mps_0.8 | hips near 0 | 0.232 | 0.2 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.525 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.218 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.02 | 0.00 | 0.00 | 0.004 | 0.002 | 0.013 | 0.0416 | 1 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.04 | 0.00 | 0.00 | 0.001 | 0.025 | 0.062 | 0.0351 | 3 | - | 0.073 | 0.126 |
| onset_step_2mps | no | 2.18 | 0.00 | -0.01 | 0.033 | 0.002 | 0.104 | 0.0346 | 214 | 0.30 | 0.049 | 0.180 |
| fwd_1mps | no | 1.11 | 0.00 | 0.00 | 0.023 | 0.019 | 0.084 | 0.0416 | 80 | 0.23 | 0.024 | 0.198 |
| fwd_2mps | no | 2.18 | 0.00 | -0.00 | 0.033 | 0.001 | 0.105 | 0.0414 | 214 | 0.30 | 0.040 | 0.198 |
| fwd_3mps | no | 3.01 | -0.01 | 0.03 | 0.004 | 0.032 | 0.148 | 0.0326 | 348 | 0.36 | 0.037 | 0.161 |
| fwd_4mps | no | 4.04 | 0.01 | -0.01 | 0.020 | 0.025 | 0.064 | 0.0308 | 442 | 0.34 | 0.024 | 0.145 |
| fwd_5mps | no | 4.18 | 0.02 | -0.00 | 0.021 | 0.026 | 0.079 | 0.0312 | 484 | 0.36 | 0.031 | 0.159 |
| top_speed_0kg | no | 4.26 | 0.02 | -0.01 | 0.011 | 0.007 | 0.117 | 0.0318 | 434 | 0.45 | 0.022 | 0.141 |
| top_speed_10kg | no | 4.20 | 0.01 | -0.00 | 0.020 | 0.026 | 0.078 | 0.0308 | 478 | 0.35 | 0.026 | 0.145 |
| lat_+0.5mps | no | 0.03 | 0.33 | -0.01 | 0.017 | 0.015 | 0.145 | 0.0338 | 58 | 0.54 | 0.044 | 0.158 |
| lat_-0.5mps | no | 0.03 | -0.32 | 0.01 | 0.017 | 0.015 | 0.140 | 0.0339 | 56 | 0.53 | 0.044 | 0.157 |
| lat_+1mps | no | 0.01 | 0.80 | -0.02 | 0.012 | 0.022 | 0.181 | 0.0326 | 134 | 0.52 | 0.040 | 0.162 |
| yaw_+1_mu0.4 | no | 0.04 | 0.01 | 0.97 | 0.024 | 0.015 | 0.137 | 0.0400 | 57 | - | 0.028 | 0.183 |
| yaw_+1_mu1 | no | 0.03 | -0.01 | 0.89 | 0.027 | 0.020 | 0.233 | 0.0333 | 86 | - | 0.031 | 0.169 |
| yaw_+1_mu1.6 | no | 0.02 | 0.01 | 0.87 | 0.028 | 0.022 | 0.273 | 0.0315 | 93 | - | 0.033 | 0.161 |
| yaw_-1_mu1.6 | no | 0.02 | -0.00 | -0.88 | 0.028 | 0.022 | 0.268 | 0.0322 | 90 | - | 0.033 | 0.157 |
| turn_3mps_0.8 | no | 2.96 | 0.03 | 0.63 | 0.022 | 0.032 | 0.232 | 0.0348 | 386 | 0.40 | 0.039 | 0.165 |
| push_moving_1mps | no | 1.10 | 0.00 | 0.01 | 0.022 | 0.057 | 0.078 | 0.0376 | 82 | 0.23 | 0.069 | 0.129 |
| push_moving_3mps | no | 3.00 | -0.02 | 0.04 | 0.010 | 0.039 | 0.114 | 0.0289 | 347 | 0.36 | 0.050 | 0.127 |
| push_moving_5mps | no | 4.08 | 0.06 | 0.01 | 0.021 | 0.052 | 0.105 | 0.0315 | 489 | 0.37 | 0.089 | 0.129 |
| rough10cm_2mps | no | 2.13 | -0.03 | 0.01 | 0.031 | 0.042 | 0.133 | 0.0395 | 254 | 0.37 | 0.050 | 0.175 |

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
