# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4T/gates/500/export/final.pt`

**Gate: FAIL**, 273/307 checks pass. Top speed: top_speed_0kg 4.27 m/s, top_speed_10kg 4.26 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.0946 | 0.025 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.125 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.27 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.775 | 0.025 |
| lat_+0.5mps | tracks vy | 0.263 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.075 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.78 | 0.025 |
| lat_-0.5mps | tracks vy | 0.254 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.072 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.03 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.045 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.865 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.15 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.175 | 0.025 |
| lat_+1mps | tracks vy | 0.211 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.06 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.625 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.086 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.206 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.74 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.086 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.236 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.06 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.515 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.084 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.054 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.229 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.065 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.475 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.09 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.39 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.61 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.331 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.003 | 0.006 | 0.010 | 0.0416 | 0 | - | 0.031 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.002 | 0.027 | 0.074 | 0.0332 | 1 | - | 0.076 | 0.130 |
| onset_step_2mps | no | 2.16 | 0.00 | -0.02 | 0.023 | 0.044 | 0.084 | 0.0368 | 207 | 0.30 | 0.049 | 0.173 |
| fwd_1mps | no | 1.18 | 0.00 | -0.00 | 0.020 | 0.010 | 0.064 | 0.0416 | 87 | 0.23 | 0.030 | 0.198 |
| fwd_2mps | no | 2.16 | 0.00 | -0.02 | 0.023 | 0.044 | 0.084 | 0.0414 | 207 | 0.30 | 0.044 | 0.198 |
| fwd_3mps | no | 3.04 | 0.03 | -0.02 | 0.009 | 0.016 | 0.195 | 0.0359 | 351 | 0.36 | 0.047 | 0.169 |
| fwd_4mps | no | 4.07 | -0.00 | -0.00 | 0.018 | 0.031 | 0.097 | 0.0332 | 477 | 0.36 | 0.030 | 0.154 |
| fwd_5mps | no | 4.25 | -0.00 | 0.00 | 0.020 | 0.027 | 0.102 | 0.0344 | 508 | 0.37 | 0.030 | 0.163 |
| top_speed_0kg | no | 4.23 | -0.00 | -0.00 | 0.012 | 0.013 | 0.135 | 0.0340 | 453 | 0.48 | 0.021 | 0.139 |
| top_speed_10kg | no | 4.25 | -0.00 | 0.00 | 0.020 | 0.027 | 0.101 | 0.0332 | 507 | 0.37 | 0.030 | 0.153 |
| lat_+0.5mps | no | 0.07 | 0.37 | 0.03 | 0.013 | 0.011 | 0.147 | 0.0348 | 59 | 0.48 | 0.041 | 0.165 |
| lat_-0.5mps | no | 0.07 | -0.37 | -0.03 | 0.013 | 0.011 | 0.145 | 0.0348 | 59 | 0.48 | 0.040 | 0.165 |
| lat_+1mps | no | 0.06 | 0.79 | 0.03 | 0.006 | 0.030 | 0.179 | 0.0348 | 120 | 0.47 | 0.039 | 0.169 |
| yaw_+1_mu0.4 | no | 0.09 | -0.01 | 1.01 | 0.020 | 0.018 | 0.144 | 0.0405 | 57 | - | 0.030 | 0.189 |
| yaw_+1_mu1 | no | 0.09 | -0.03 | 0.95 | 0.022 | 0.018 | 0.206 | 0.0341 | 71 | - | 0.030 | 0.167 |
| yaw_+1_mu1.6 | no | 0.08 | -0.05 | 0.86 | 0.023 | 0.017 | 0.236 | 0.0315 | 78 | - | 0.030 | 0.162 |
| yaw_-1_mu1.6 | no | 0.09 | 0.05 | -0.86 | 0.023 | 0.016 | 0.229 | 0.0306 | 77 | - | 0.030 | 0.158 |
| turn_3mps_0.8 | no | 2.77 | -0.02 | 0.54 | 0.029 | 0.084 | 0.139 | 0.0329 | 345 | 0.39 | 0.081 | 0.144 |
| push_moving_1mps | no | 1.17 | 0.00 | -0.01 | 0.021 | 0.051 | 0.077 | 0.0341 | 89 | 0.23 | 0.072 | 0.130 |
| push_moving_3mps | no | 3.04 | 0.04 | -0.05 | 0.011 | 0.051 | 0.138 | 0.0302 | 352 | 0.36 | 0.066 | 0.108 |
| push_moving_5mps | no | 4.18 | 0.01 | -0.01 | 0.023 | 0.062 | 0.128 | 0.0330 | 530 | 0.39 | 0.078 | 0.115 |
| rough10cm_2mps | no | 2.09 | -0.01 | -0.05 | 0.020 | 0.054 | 0.087 | 0.0385 | 242 | 0.36 | 0.056 | 0.167 |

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
