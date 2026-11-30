# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4/gates/1000/export/final.pt`

**Gate: FAIL**, 282/307 checks pass. Top speed: top_speed_0kg 4.05 m/s, top_speed_10kg 4.09 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | no drift at zero command (speed) | 0.0528 | 0.05 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.241 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 4.05 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.835 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.8 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.08 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.135 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.79 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.2 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.18 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.217 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.69 | 0.025 |
| yaw_+1_mu1.6 | self-clearance gap | 0.0139 | 0.02 |
| yaw_+1_mu1.6 | hips near 0 | 0.267 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| yaw_-1_mu1.6 | self-clearance gap | 0.0082 | 0.02 |
| yaw_-1_mu1.6 | hips near 0 | 0.283 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.52 | 0.025 |
| turn_3mps_0.8 | front wheels not behind hips | 0.053 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.555 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.375 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.305 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.05 | -0.00 | -0.00 | 0.003 | 0.002 | 0.028 | 0.0416 | 3 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.06 | 0.00 | 0.00 | 0.002 | 0.023 | 0.048 | 0.0354 | 4 | - | 0.067 | 0.133 |
| onset_step_2mps | no | 2.19 | -0.00 | 0.02 | 0.033 | 0.012 | 0.099 | 0.0335 | 217 | 0.31 | 0.039 | 0.177 |
| fwd_1mps | no | 1.12 | -0.00 | 0.00 | 0.025 | 0.013 | 0.077 | 0.0416 | 81 | 0.23 | 0.024 | 0.198 |
| fwd_2mps | no | 2.19 | -0.01 | 0.02 | 0.033 | 0.013 | 0.101 | 0.0396 | 217 | 0.31 | 0.044 | 0.194 |
| fwd_3mps | no | 2.99 | 0.03 | -0.04 | 0.018 | 0.055 | 0.095 | 0.0362 | 342 | 0.35 | 0.053 | 0.180 |
| fwd_4mps | no | 3.83 | 0.00 | 0.00 | 0.019 | 0.022 | 0.053 | 0.0341 | 412 | 0.33 | 0.029 | 0.169 |
| fwd_5mps | no | 3.79 | 0.00 | -0.00 | 0.018 | 0.024 | 0.067 | 0.0344 | 462 | 0.38 | 0.060 | 0.164 |
| top_speed_0kg | no | 4.01 | 0.01 | 0.00 | 0.012 | 0.012 | 0.084 | 0.0336 | 406 | 0.45 | 0.030 | 0.152 |
| top_speed_10kg | no | 4.07 | 0.00 | 0.00 | 0.020 | 0.026 | 0.062 | 0.0340 | 462 | 0.35 | 0.033 | 0.169 |
| lat_+0.5mps | no | 0.04 | 0.40 | 0.02 | 0.019 | 0.018 | 0.157 | 0.0345 | 73 | 0.56 | 0.043 | 0.161 |
| lat_-0.5mps | no | 0.04 | -0.41 | -0.02 | 0.019 | 0.018 | 0.156 | 0.0347 | 74 | 0.56 | 0.044 | 0.162 |
| lat_+1mps | no | 0.04 | 0.84 | -0.01 | 0.009 | 0.017 | 0.192 | 0.0346 | 144 | 0.53 | 0.036 | 0.183 |
| yaw_+1_mu0.4 | no | 0.03 | 0.02 | 1.01 | 0.025 | 0.026 | 0.157 | 0.0396 | 63 | - | 0.024 | 0.181 |
| yaw_+1_mu1 | no | 0.01 | 0.01 | 0.97 | 0.030 | 0.032 | 0.217 | 0.0292 | 78 | - | 0.027 | 0.165 |
| yaw_+1_mu1.6 | no | -0.00 | 0.02 | 0.96 | 0.032 | 0.036 | 0.267 | 0.0139 | 88 | - | 0.034 | 0.141 |
| yaw_-1_mu1.6 | no | -0.01 | -0.03 | -0.95 | 0.033 | 0.033 | 0.283 | 0.0082 | 91 | - | 0.047 | 0.137 |
| turn_3mps_0.8 | no | 3.00 | 0.02 | 0.56 | 0.025 | 0.059 | 0.195 | 0.0353 | 377 | 0.39 | 0.053 | 0.174 |
| push_moving_1mps | no | 1.12 | -0.00 | 0.03 | 0.024 | 0.042 | 0.107 | 0.0369 | 83 | 0.23 | 0.066 | 0.144 |
| push_moving_3mps | no | 3.00 | -0.02 | 0.03 | 0.018 | 0.044 | 0.076 | 0.0328 | 347 | 0.36 | 0.062 | 0.125 |
| push_moving_5mps | no | 3.86 | 0.02 | 0.02 | 0.022 | 0.063 | 0.096 | 0.0338 | 460 | 0.37 | 0.093 | 0.126 |
| rough10cm_2mps | no | 2.12 | 0.00 | 0.02 | 0.026 | 0.057 | 0.129 | 0.0387 | 276 | 0.40 | 0.050 | 0.171 |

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
