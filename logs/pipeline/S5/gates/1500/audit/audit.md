# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S5/gates/1500/export/final.pt`

**Gate: FAIL**, 281/307 checks pass. Top speed: top_speed_0kg 4.28 m/s, top_speed_10kg 4.35 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | no drift at zero command (speed) | 0.0779 | 0.05 |
| onset_step_2mps | no wheel lift at command step (accel) | 0.0405 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.28 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.735 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_+0.5mps | tracks vy | 0.278 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.765 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| lat_-0.5mps | tracks vy | 0.25 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.065 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.21 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.67 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.175 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.18 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.205 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.685 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.28 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.53 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.245 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.665 | 0.025 |
| turn_3mps_0.8 | front wheels not behind hips | 0.059 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.665 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.475 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.239 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.08 | 0.00 | 0.00 | 0.003 | 0.003 | 0.030 | 0.0416 | 4 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.09 | 0.00 | 0.01 | 0.002 | 0.021 | 0.048 | 0.0361 | 6 | - | 0.070 | 0.130 |
| onset_step_2mps | no | 2.10 | 0.01 | -0.02 | 0.024 | 0.027 | 0.088 | 0.0347 | 199 | 0.29 | 0.032 | 0.182 |
| fwd_1mps | no | 1.10 | 0.00 | -0.00 | 0.020 | 0.006 | 0.059 | 0.0416 | 79 | 0.22 | 0.024 | 0.198 |
| fwd_2mps | no | 2.10 | 0.01 | -0.04 | 0.024 | 0.027 | 0.100 | 0.0407 | 199 | 0.29 | 0.041 | 0.198 |
| fwd_3mps | no | 3.05 | 0.01 | 0.01 | 0.013 | 0.020 | 0.069 | 0.0357 | 349 | 0.35 | 0.055 | 0.171 |
| fwd_4mps | no | 4.11 | 0.00 | 0.01 | 0.024 | 0.021 | 0.044 | 0.0339 | 472 | 0.36 | 0.024 | 0.161 |
| fwd_5mps | no | 4.32 | -0.00 | 0.00 | 0.025 | 0.022 | 0.060 | 0.0342 | 509 | 0.37 | 0.024 | 0.166 |
| top_speed_0kg | no | 4.25 | -0.00 | 0.01 | 0.010 | 0.009 | 0.084 | 0.0333 | 449 | 0.47 | 0.037 | 0.139 |
| top_speed_10kg | no | 4.31 | -0.00 | 0.00 | 0.025 | 0.022 | 0.060 | 0.0339 | 508 | 0.36 | 0.024 | 0.161 |
| lat_+0.5mps | no | 0.01 | 0.36 | -0.00 | 0.017 | 0.017 | 0.158 | 0.0356 | 60 | 0.51 | 0.034 | 0.176 |
| lat_-0.5mps | no | 0.01 | -0.38 | 0.01 | 0.017 | 0.016 | 0.166 | 0.0356 | 61 | 0.50 | 0.037 | 0.174 |
| lat_+1mps | no | 0.00 | 0.81 | 0.00 | 0.010 | 0.009 | 0.162 | 0.0328 | 130 | 0.50 | 0.037 | 0.169 |
| yaw_+1_mu0.4 | no | 0.02 | 0.02 | 1.01 | 0.023 | 0.013 | 0.133 | 0.0396 | 59 | - | 0.024 | 0.183 |
| yaw_+1_mu1 | no | 0.01 | 0.00 | 0.95 | 0.027 | 0.019 | 0.205 | 0.0344 | 72 | - | 0.024 | 0.165 |
| yaw_+1_mu1.6 | no | -0.01 | -0.00 | 0.91 | 0.029 | 0.022 | 0.280 | 0.0322 | 81 | - | 0.024 | 0.158 |
| yaw_-1_mu1.6 | no | -0.01 | -0.01 | -0.91 | 0.029 | 0.021 | 0.245 | 0.0296 | 77 | - | 0.024 | 0.163 |
| turn_3mps_0.8 | no | 3.03 | -0.01 | 0.61 | 0.018 | 0.062 | 0.114 | 0.0296 | 391 | 0.40 | 0.031 | 0.161 |
| push_moving_1mps | no | 1.10 | 0.00 | -0.00 | 0.021 | 0.044 | 0.072 | 0.0351 | 82 | 0.23 | 0.067 | 0.129 |
| push_moving_3mps | no | 3.06 | -0.00 | 0.01 | 0.014 | 0.047 | 0.100 | 0.0292 | 351 | 0.35 | 0.062 | 0.120 |
| push_moving_5mps | no | 4.24 | 0.00 | -0.01 | 0.029 | 0.058 | 0.090 | 0.0335 | 535 | 0.39 | 0.066 | 0.127 |
| rough10cm_2mps | no | 2.06 | 0.00 | -0.01 | 0.018 | 0.042 | 0.098 | 0.0349 | 253 | 0.38 | 0.050 | 0.170 |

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
