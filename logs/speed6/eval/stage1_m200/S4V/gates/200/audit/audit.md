# Deployability audit: `/home/team8914/interiit/xterra_speed6/logs/speed6/eval/stage1_m200/S4V/gates/200/export/final.pt`

**Gate: FAIL**, 280/307 checks pass. Top speed: top_speed_0kg 6.02 m/s, top_speed_10kg 4.96 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0667 | 0.025 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| lat_+0.5mps | tracks vy | 0.307 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.61 | 0.025 |
| lat_-0.5mps | tracks vy | 0.286 | 0.2 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.195 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.725 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.11 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.12 | 0.025 |
| lat_+1mps | tracks vy | 0.202 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.088 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.62 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.097 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.263 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.41 | 0.025 |
| yaw_+1_mu1 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.088 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.296 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.05 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.44 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.08 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.289 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.46 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.082 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.665 | 0.025 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.003 | 0.003 | 0.010 | 0.0416 | 0 | - | 0.028 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.002 | 0.026 | 0.054 | 0.0339 | 1 | - | 0.078 | 0.130 |
| onset_step_2mps | no | 2.02 | -0.00 | 0.03 | 0.026 | 0.017 | 0.053 | 0.0350 | 188 | 0.29 | 0.047 | 0.179 |
| fwd_1mps | no | 1.09 | -0.00 | 0.01 | 0.023 | 0.008 | 0.063 | 0.0416 | 80 | 0.23 | 0.027 | 0.198 |
| fwd_2mps | no | 2.02 | -0.01 | 0.04 | 0.026 | 0.018 | 0.056 | 0.0412 | 188 | 0.29 | 0.029 | 0.198 |
| fwd_3mps | no | 3.04 | 0.00 | -0.00 | 0.019 | 0.042 | 0.104 | 0.0337 | 348 | 0.36 | 0.048 | 0.170 |
| fwd_4mps | no | 4.05 | -0.01 | 0.01 | 0.023 | 0.035 | 0.083 | 0.0326 | 455 | 0.35 | 0.036 | 0.150 |
| fwd_5mps | no | 5.12 | -0.02 | 0.01 | 0.030 | 0.025 | 0.199 | 0.0324 | 675 | 0.41 | 0.035 | 0.151 |
| top_speed_0kg | no | 5.69 | -0.01 | 0.00 | 0.003 | 0.017 | 0.252 | 0.0303 | 668 | 0.52 | 0.048 | 0.126 |
| top_speed_10kg | no | 4.72 | -0.01 | 0.00 | 0.032 | 0.033 | 0.152 | 0.0325 | 594 | 0.39 | 0.036 | 0.149 |
| lat_+0.5mps | no | 0.05 | 0.35 | -0.00 | 0.017 | 0.014 | 0.129 | 0.0367 | 53 | 0.47 | 0.033 | 0.180 |
| lat_-0.5mps | no | 0.05 | -0.36 | 0.00 | 0.017 | 0.015 | 0.128 | 0.0358 | 53 | 0.46 | 0.040 | 0.172 |
| lat_+1mps | no | 0.09 | 0.80 | 0.01 | 0.011 | 0.009 | 0.174 | 0.0350 | 114 | 0.44 | 0.035 | 0.179 |
| yaw_+1_mu0.4 | no | 0.10 | -0.01 | 0.99 | 0.024 | 0.025 | 0.139 | 0.0396 | 56 | - | 0.027 | 0.186 |
| yaw_+1_mu1 | no | 0.09 | -0.04 | 0.95 | 0.026 | 0.018 | 0.263 | 0.0335 | 70 | - | 0.031 | 0.164 |
| yaw_+1_mu1.6 | no | 0.08 | -0.04 | 0.94 | 0.027 | 0.016 | 0.296 | 0.0311 | 75 | - | 0.035 | 0.160 |
| yaw_-1_mu1.6 | no | 0.08 | 0.03 | -0.94 | 0.027 | 0.017 | 0.289 | 0.0318 | 75 | - | 0.033 | 0.160 |
| turn_3mps_0.8 | no | 2.88 | 0.01 | 0.72 | 0.028 | 0.088 | 0.140 | 0.0281 | 382 | 0.41 | 0.054 | 0.141 |
| push_moving_1mps | no | 1.09 | 0.00 | 0.01 | 0.024 | 0.038 | 0.075 | 0.0350 | 83 | 0.23 | 0.070 | 0.133 |
| push_moving_3mps | no | 3.09 | -0.01 | 0.01 | 0.021 | 0.045 | 0.123 | 0.0305 | 351 | 0.35 | 0.058 | 0.110 |
| push_moving_5mps | no | 4.97 | 0.05 | 0.01 | 0.036 | 0.058 | 0.207 | 0.0330 | 674 | 0.42 | 0.083 | 0.118 |
| rough10cm_2mps | no | 2.00 | -0.00 | -0.02 | 0.026 | 0.034 | 0.104 | 0.0376 | 221 | 0.34 | 0.054 | 0.173 |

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
