# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/1000/export/final.pt`

**Gate: FAIL**, 259/307 checks pass. Top speed: top_speed_0kg 4.25 m/s, top_speed_10kg 4.14 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.1333 | 0.025 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.065 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.25 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.84 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.06 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.85 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.08 | 0.025 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.13 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.195 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.875 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.2 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.21 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.56 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.057 | 0.05 |
| yaw_+1_mu1 | self-clearance gap | 0.0075 | 0.02 |
| yaw_+1_mu1 | height near stance | 0.0929 | 0.05 |
| yaw_+1_mu1 | level body (tilt RMS) | 0.188 | 0.1 |
| yaw_+1_mu1 | hips near 0 | 0.687 | 0.2 |
| yaw_+1_mu1 | torque <= 75% available (derating): violation fraction | 1.0 | 0.025 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.045 | 0.025 |
| yaw_+1_mu1 | tracks wz | 0.677 | 0.2 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.14 | 0.05 |
| yaw_+1_mu1.6 | no self-contact | 2 | 0 |
| yaw_+1_mu1.6 | self-clearance gap | -0.0002 | 0.02 |
| yaw_+1_mu1.6 | height near stance | 0.0685 | 0.05 |
| yaw_+1_mu1.6 | no large height changes | 0.0297 | 0.018 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.139 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.547 | 0.2 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.61 | 0.025 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.36 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.539 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.272 | 0.05 |
| yaw_-1_mu1.6 | no self-contact | 3 | 0 |
| yaw_-1_mu1.6 | self-clearance gap | -0.0003 | 0.02 |
| yaw_-1_mu1.6 | height near stance | 0.0638 | 0.05 |
| yaw_-1_mu1.6 | no large height changes | 0.04 | 0.018 |
| yaw_-1_mu1.6 | level body (tilt RMS) | 0.153 | 0.1 |
| yaw_-1_mu1.6 | hips near 0 | 0.585 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.055 | 0.05 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.465 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.35 | 0.025 |
| yaw_-1_mu1.6 | tracks wz | 0.442 | 0.2 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.355 | 0.05 |
| turn_3mps_0.8 | hips near 0 | 0.33 | 0.2 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.825 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.61 | 0.025 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.056 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.007 | 0.005 | 0.007 | 0.0416 | 0 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.02 | -0.00 | 0.00 | 0.007 | 0.032 | 0.050 | 0.0346 | 2 | - | 0.073 | 0.130 |
| onset_step_2mps | no | 2.21 | 0.00 | -0.00 | 0.026 | 0.018 | 0.113 | 0.0371 | 216 | 0.30 | 0.071 | 0.191 |
| fwd_1mps | no | 1.14 | 0.00 | 0.00 | 0.019 | 0.034 | 0.078 | 0.0416 | 85 | 0.23 | 0.023 | 0.198 |
| fwd_2mps | no | 2.21 | 0.00 | -0.00 | 0.026 | 0.018 | 0.113 | 0.0416 | 216 | 0.30 | 0.023 | 0.198 |
| fwd_3mps | no | 3.06 | -0.01 | 0.01 | 0.013 | 0.019 | 0.142 | 0.0416 | 352 | 0.36 | 0.030 | 0.189 |
| fwd_4mps | no | 3.94 | -0.01 | 0.01 | 0.014 | 0.007 | 0.159 | 0.0410 | 455 | 0.36 | 0.043 | 0.180 |
| fwd_5mps | no | 4.12 | -0.01 | 0.00 | 0.014 | 0.007 | 0.159 | 0.0399 | 488 | 0.37 | 0.037 | 0.176 |
| top_speed_0kg | no | 4.24 | -0.02 | 0.01 | 0.021 | 0.015 | 0.207 | 0.0415 | 438 | 0.46 | 0.029 | 0.159 |
| top_speed_10kg | no | 4.12 | -0.01 | 0.01 | 0.014 | 0.007 | 0.160 | 0.0411 | 488 | 0.37 | 0.043 | 0.181 |
| lat_+0.5mps | no | 0.02 | 0.40 | -0.00 | 0.011 | 0.030 | 0.159 | 0.0376 | 74 | 0.56 | 0.033 | 0.186 |
| lat_-0.5mps | no | 0.02 | -0.40 | 0.00 | 0.011 | 0.030 | 0.162 | 0.0373 | 74 | 0.57 | 0.033 | 0.185 |
| lat_+1mps | no | 0.01 | 0.87 | -0.01 | 0.008 | 0.017 | 0.168 | 0.0345 | 146 | 0.52 | 0.029 | 0.182 |
| yaw_+1_mu0.4 | no | 0.06 | 0.01 | 0.93 | 0.020 | 0.025 | 0.135 | 0.0394 | 64 | - | 0.034 | 0.187 |
| yaw_+1_mu1 | no | 0.14 | -0.04 | 0.32 | 0.093 | 0.188 | 0.687 | 0.0075 | 156 | - | 0.069 | 0.132 |
| yaw_+1_mu1.6 | no | 0.27 | 0.04 | 0.46 | 0.069 | 0.139 | 0.547 | -0.0002 | 185 | 1.89 | 0.093 | 0.110 |
| yaw_-1_mu1.6 | no | 0.35 | -0.01 | -0.56 | 0.064 | 0.153 | 0.585 | -0.0003 | 184 | 1.48 | 0.110 | 0.108 |
| turn_3mps_0.8 | no | 2.93 | 0.06 | 0.68 | 0.027 | 0.023 | 0.330 | 0.0379 | 385 | 0.41 | 0.033 | 0.166 |
| push_moving_1mps | no | 1.15 | -0.00 | 0.02 | 0.019 | 0.060 | 0.086 | 0.0375 | 88 | 0.23 | 0.073 | 0.135 |
| push_moving_3mps | no | 3.07 | -0.02 | 0.01 | 0.013 | 0.066 | 0.208 | 0.0394 | 353 | 0.36 | 0.072 | 0.121 |
| push_moving_5mps | no | 4.12 | 0.03 | 0.03 | 0.019 | 0.087 | 0.187 | 0.0362 | 507 | 0.38 | 0.111 | 0.111 |
| rough10cm_2mps | no | 2.13 | -0.03 | 0.01 | 0.024 | 0.058 | 0.151 | 0.0394 | 259 | 0.38 | 0.051 | 0.161 |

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
