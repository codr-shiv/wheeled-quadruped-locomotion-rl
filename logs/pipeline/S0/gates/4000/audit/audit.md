# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/4000/export/final.pt`

**Gate: FAIL**, 261/307 checks pass. Top speed: top_speed_0kg 3.17 m/s, top_speed_10kg 3.31 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | no drift at zero command (speed) | 0.0714 | 0.05 |
| onset_step_2mps | hips near 0 | 0.202 | 0.2 |
| fwd_2mps | hips near 0 | 0.221 | 0.2 |
| fwd_3mps | hips near 0 | 0.204 | 0.2 |
| fwd_3mps | front wheels not behind hips | 0.066 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.05 | 0.025 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.351 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.17 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.835 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| lat_+0.5mps | tracks vy | 0.365 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.815 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| lat_-0.5mps | tracks vy | 0.354 | 0.2 |
| lat_+1mps | hips near 0 | 0.217 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.155 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.925 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.22 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.155 | 0.025 |
| lat_+1mps | tracks vy | 0.226 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.078 | 0.05 |
| lat_+1mps | no drift on idle axis wz | 0.053 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.5 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vy | 0.057 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.256 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.054 | 0.05 |
| yaw_+1_mu1 | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.435 | 0.025 |
| yaw_+1_mu1 | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| yaw_+1_mu1 | no large contact forces: violation fraction | 0.035 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.285 | 0.2 |
| yaw_+1_mu1.6 | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.335 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.105 | 0.025 |
| yaw_+1_mu1.6 | no large contact forces: violation fraction | 0.04 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.277 | 0.2 |
| yaw_-1_mu1.6 | joint speed <= 75% no-load: violation fraction | 0.04 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.3 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.085 | 0.025 |
| yaw_-1_mu1.6 | no large contact forces: violation fraction | 0.055 | 0.025 |
| turn_3mps_0.8 | hips near 0 | 0.209 | 0.2 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.475 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.71 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.243 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.081 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.07 | -0.00 | 0.00 | 0.004 | 0.003 | 0.041 | 0.0416 | 4 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.08 | 0.00 | 0.00 | 0.003 | 0.042 | 0.062 | 0.0341 | 5 | - | 0.076 | 0.132 |
| onset_step_2mps | no | 2.12 | -0.00 | 0.01 | 0.032 | 0.064 | 0.202 | 0.0381 | 205 | 0.30 | 0.053 | 0.186 |
| fwd_1mps | no | 1.03 | -0.00 | 0.01 | 0.011 | 0.010 | 0.103 | 0.0416 | 73 | 0.22 | 0.023 | 0.198 |
| fwd_2mps | no | 2.12 | -0.00 | 0.00 | 0.035 | 0.073 | 0.221 | 0.0416 | 206 | 0.30 | 0.033 | 0.198 |
| fwd_3mps | no | 3.02 | -0.00 | 0.02 | 0.024 | 0.053 | 0.204 | 0.0379 | 351 | 0.36 | 0.027 | 0.198 |
| fwd_4mps | no | 3.24 | -0.00 | 0.02 | 0.015 | 0.024 | 0.075 | 0.0407 | 360 | 0.34 | 0.026 | 0.189 |
| fwd_5mps | no | 3.24 | -0.00 | 0.02 | 0.015 | 0.024 | 0.074 | 0.0406 | 360 | 0.34 | 0.028 | 0.183 |
| top_speed_0kg | no | 3.06 | -0.00 | -0.03 | 0.013 | 0.014 | 0.074 | 0.0407 | 317 | 0.46 | 0.023 | 0.185 |
| top_speed_10kg | no | 3.24 | -0.00 | 0.02 | 0.015 | 0.024 | 0.075 | 0.0407 | 360 | 0.34 | 0.026 | 0.189 |
| lat_+0.5mps | no | -0.03 | 0.32 | -0.01 | 0.013 | 0.024 | 0.121 | 0.0394 | 50 | 0.49 | 0.032 | 0.182 |
| lat_-0.5mps | no | -0.03 | -0.32 | 0.01 | 0.013 | 0.025 | 0.127 | 0.0393 | 51 | 0.49 | 0.032 | 0.182 |
| lat_+1mps | no | 0.08 | 0.77 | -0.05 | 0.008 | 0.048 | 0.217 | 0.0353 | 127 | 0.50 | 0.033 | 0.181 |
| yaw_+1_mu0.4 | no | -0.01 | -0.06 | 0.95 | 0.017 | 0.019 | 0.121 | 0.0412 | 63 | - | 0.035 | 0.192 |
| yaw_+1_mu1 | no | 0.04 | 0.00 | 0.91 | 0.024 | 0.041 | 0.256 | 0.0286 | 88 | - | 0.042 | 0.159 |
| yaw_+1_mu1.6 | no | 0.02 | 0.03 | 0.83 | 0.030 | 0.056 | 0.285 | 0.0276 | 80 | - | 0.036 | 0.159 |
| yaw_-1_mu1.6 | no | 0.03 | -0.03 | -0.84 | 0.031 | 0.057 | 0.277 | 0.0282 | 80 | - | 0.034 | 0.161 |
| turn_3mps_0.8 | no | 3.00 | 0.08 | 0.61 | 0.033 | 0.082 | 0.209 | 0.0332 | 377 | 0.39 | 0.045 | 0.162 |
| push_moving_1mps | no | 1.04 | -0.00 | 0.01 | 0.011 | 0.050 | 0.133 | 0.0386 | 77 | 0.23 | 0.075 | 0.144 |
| push_moving_3mps | no | 3.01 | -0.01 | 0.02 | 0.023 | 0.070 | 0.229 | 0.0377 | 350 | 0.36 | 0.056 | 0.154 |
| push_moving_5mps | no | 3.29 | -0.03 | 0.00 | 0.018 | 0.057 | 0.177 | 0.0370 | 363 | 0.34 | 0.055 | 0.158 |
| rough10cm_2mps | no | 2.06 | 0.01 | 0.01 | 0.022 | 0.058 | 0.198 | 0.0389 | 258 | 0.39 | 0.052 | 0.175 |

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
