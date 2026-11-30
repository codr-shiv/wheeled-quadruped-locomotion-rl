# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S2/gates/1500/export/final.pt`

**Gate: FAIL**, 281/307 checks pass. Top speed: top_speed_0kg 4.17 m/s, top_speed_10kg 4.13 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.1467 | 0.025 |
| fwd_3mps | no drift on idle axis wz | 0.058 | 0.05 |
| top_speed_0kg | top speed >= 5 m/s | 4.17 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.73 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| lat_+0.5mps | tracks vy | 0.319 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.73 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.06 | 0.025 |
| lat_-0.5mps | tracks vy | 0.318 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.11 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.04 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.815 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.19 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.195 | 0.025 |
| lat_+1mps | tracks vy | 0.228 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.051 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.67 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.228 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.49 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.535 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.425 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.205 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.01 | -0.00 | -0.00 | 0.004 | 0.003 | 0.014 | 0.0416 | 1 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.04 | 0.00 | 0.00 | 0.003 | 0.028 | 0.056 | 0.0348 | 3 | - | 0.074 | 0.128 |
| onset_step_2mps | no | 2.10 | -0.00 | 0.01 | 0.034 | 0.012 | 0.114 | 0.0338 | 200 | 0.30 | 0.042 | 0.176 |
| fwd_1mps | no | 1.03 | -0.00 | 0.00 | 0.021 | 0.023 | 0.046 | 0.0416 | 72 | 0.22 | 0.023 | 0.198 |
| fwd_2mps | no | 2.10 | -0.00 | 0.01 | 0.034 | 0.011 | 0.114 | 0.0406 | 200 | 0.29 | 0.024 | 0.197 |
| fwd_3mps | no | 2.95 | -0.02 | 0.06 | 0.031 | 0.023 | 0.125 | 0.0376 | 336 | 0.35 | 0.055 | 0.185 |
| fwd_4mps | no | 3.93 | -0.01 | 0.01 | 0.017 | 0.014 | 0.072 | 0.0333 | 447 | 0.35 | 0.035 | 0.163 |
| fwd_5mps | no | 4.13 | -0.01 | 0.01 | 0.018 | 0.014 | 0.080 | 0.0331 | 484 | 0.36 | 0.038 | 0.164 |
| top_speed_0kg | no | 4.15 | -0.00 | 0.01 | 0.019 | 0.006 | 0.111 | 0.0331 | 437 | 0.47 | 0.037 | 0.149 |
| top_speed_10kg | no | 4.12 | -0.01 | 0.00 | 0.018 | 0.015 | 0.080 | 0.0333 | 482 | 0.36 | 0.039 | 0.163 |
| lat_+0.5mps | no | 0.00 | 0.34 | -0.01 | 0.015 | 0.021 | 0.162 | 0.0337 | 59 | 0.54 | 0.040 | 0.159 |
| lat_-0.5mps | no | -0.00 | -0.34 | 0.01 | 0.015 | 0.019 | 0.156 | 0.0344 | 59 | 0.54 | 0.041 | 0.162 |
| lat_+1mps | no | 0.05 | 0.77 | -0.01 | 0.009 | 0.031 | 0.176 | 0.0330 | 127 | 0.51 | 0.031 | 0.181 |
| yaw_+1_mu0.4 | no | 0.04 | 0.02 | 0.93 | 0.024 | 0.015 | 0.113 | 0.0398 | 54 | - | 0.028 | 0.180 |
| yaw_+1_mu1 | no | 0.03 | 0.00 | 0.84 | 0.027 | 0.013 | 0.160 | 0.0339 | 67 | - | 0.028 | 0.175 |
| yaw_+1_mu1.6 | no | 0.04 | 0.01 | 0.81 | 0.030 | 0.013 | 0.228 | 0.0319 | 79 | - | 0.028 | 0.169 |
| yaw_-1_mu1.6 | no | 0.04 | -0.01 | -0.84 | 0.029 | 0.014 | 0.193 | 0.0314 | 77 | - | 0.030 | 0.166 |
| turn_3mps_0.8 | no | 2.92 | 0.00 | 0.64 | 0.017 | 0.012 | 0.198 | 0.0330 | 368 | 0.39 | 0.025 | 0.176 |
| push_moving_1mps | no | 1.02 | -0.00 | 0.03 | 0.021 | 0.050 | 0.068 | 0.0363 | 74 | 0.22 | 0.070 | 0.134 |
| push_moving_3mps | no | 2.96 | -0.01 | 0.03 | 0.028 | 0.043 | 0.133 | 0.0345 | 341 | 0.36 | 0.055 | 0.148 |
| push_moving_5mps | no | 4.06 | 0.02 | 0.01 | 0.023 | 0.056 | 0.113 | 0.0329 | 497 | 0.38 | 0.084 | 0.123 |
| rough10cm_2mps | no | 2.04 | -0.01 | 0.02 | 0.027 | 0.046 | 0.159 | 0.0379 | 254 | 0.39 | 0.050 | 0.171 |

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
