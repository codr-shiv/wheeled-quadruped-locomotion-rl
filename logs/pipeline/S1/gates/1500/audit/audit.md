# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/1500/export/final.pt`

**Gate: FAIL**, 262/307 checks pass. Top speed: top_speed_0kg 4.38 m/s, top_speed_10kg 4.36 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0267 | 0.025 |
| fwd_3mps | hips near 0 | 0.287 | 0.2 |
| fwd_3mps | front wheels not behind hips | 0.056 | 0.05 |
| top_speed_0kg | top speed >= 5 m/s | 4.38 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.06 | 0.025 |
| lat_+0.5mps | no large contact forces: violation fraction | 0.035 | 0.025 |
| lat_+0.5mps | tracks vy | 0.24 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| lat_-0.5mps | no large contact forces: violation fraction | 0.04 | 0.025 |
| lat_-0.5mps | tracks vy | 0.241 | 0.2 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.925 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.155 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.245 | 0.025 |
| yaw_+1_mu0.4 | front wheels not behind hips | 0.05 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.32 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.069 | 0.05 |
| yaw_+1_mu1 | self-clearance gap | 0.0161 | 0.02 |
| yaw_+1_mu1 | hips near 0 | 0.288 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.068 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.118 | 0.05 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.112 | 0.05 |
| yaw_+1_mu1.6 | self-clearance gap | 0.0187 | 0.02 |
| yaw_+1_mu1.6 | hips near 0 | 0.257 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.064 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.58 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.115 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.104 | 0.05 |
| yaw_-1_mu1.6 | no self-contact | 6 | 0 |
| yaw_-1_mu1.6 | self-clearance gap | -0.0006 | 0.02 |
| yaw_-1_mu1.6 | hips near 0 | 0.364 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.064 | 0.05 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.035 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.149 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.116 | 0.05 |
| turn_3mps_0.8 | front wheels not behind hips | 0.063 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.675 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.54 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.281 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.075 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.005 | 0.005 | 0.005 | 0.0416 | 0 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.003 | 0.037 | 0.067 | 0.0341 | 2 | - | 0.073 | 0.126 |
| onset_step_2mps | no | 2.31 | -0.00 | 0.00 | 0.029 | 0.009 | 0.110 | 0.0405 | 230 | 0.31 | 0.033 | 0.196 |
| fwd_1mps | no | 1.01 | 0.00 | -0.00 | 0.017 | 0.016 | 0.068 | 0.0416 | 71 | 0.22 | 0.023 | 0.198 |
| fwd_2mps | no | 2.32 | -0.00 | 0.00 | 0.029 | 0.009 | 0.110 | 0.0416 | 229 | 0.31 | 0.023 | 0.198 |
| fwd_3mps | no | 3.01 | 0.01 | 0.00 | 0.005 | 0.036 | 0.287 | 0.0350 | 347 | 0.36 | 0.028 | 0.172 |
| fwd_4mps | no | 3.93 | 0.02 | -0.01 | 0.004 | 0.025 | 0.167 | 0.0385 | 460 | 0.36 | 0.047 | 0.173 |
| fwd_5mps | no | 4.33 | 0.03 | -0.00 | 0.007 | 0.028 | 0.184 | 0.0382 | 552 | 0.39 | 0.035 | 0.174 |
| top_speed_0kg | no | 4.37 | 0.03 | -0.01 | 0.027 | 0.010 | 0.210 | 0.0360 | 466 | 0.47 | 0.046 | 0.152 |
| top_speed_10kg | no | 4.35 | 0.03 | -0.01 | 0.007 | 0.027 | 0.186 | 0.0383 | 545 | 0.39 | 0.051 | 0.173 |
| lat_+0.5mps | no | 0.03 | 0.38 | 0.02 | 0.013 | 0.018 | 0.161 | 0.0340 | 64 | 0.52 | 0.040 | 0.156 |
| lat_-0.5mps | no | 0.01 | -0.38 | -0.03 | 0.013 | 0.016 | 0.152 | 0.0356 | 65 | 0.53 | 0.041 | 0.161 |
| lat_+1mps | no | -0.01 | 0.84 | 0.01 | 0.006 | 0.038 | 0.162 | 0.0341 | 143 | 0.53 | 0.032 | 0.177 |
| yaw_+1_mu0.4 | no | 0.07 | 0.01 | 0.93 | 0.015 | 0.036 | 0.126 | 0.0378 | 68 | - | 0.031 | 0.170 |
| yaw_+1_mu1 | no | 0.12 | 0.11 | 0.89 | 0.019 | 0.038 | 0.288 | 0.0161 | 83 | - | 0.050 | 0.121 |
| yaw_+1_mu1.6 | no | 0.11 | 0.10 | 0.84 | 0.019 | 0.038 | 0.257 | 0.0187 | 80 | - | 0.049 | 0.126 |
| yaw_-1_mu1.6 | no | 0.15 | -0.12 | -0.85 | 0.024 | 0.081 | 0.364 | -0.0006 | 96 | 1.43 | 0.113 | 0.112 |
| turn_3mps_0.8 | no | 2.99 | 0.07 | 0.58 | 0.023 | 0.059 | 0.187 | 0.0393 | 376 | 0.39 | 0.038 | 0.170 |
| push_moving_1mps | no | 1.03 | -0.00 | 0.01 | 0.016 | 0.053 | 0.086 | 0.0362 | 74 | 0.22 | 0.067 | 0.134 |
| push_moving_3mps | no | 3.01 | 0.01 | -0.02 | 0.008 | 0.093 | 0.276 | 0.0272 | 350 | 0.36 | 0.077 | 0.112 |
| push_moving_5mps | no | 4.24 | 0.07 | -0.01 | 0.014 | 0.079 | 0.222 | 0.0382 | 554 | 0.40 | 0.091 | 0.125 |
| rough10cm_2mps | no | 2.27 | 0.00 | -0.00 | 0.028 | 0.059 | 0.180 | 0.0395 | 263 | 0.36 | 0.049 | 0.174 |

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
