# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/5000/export/final.pt`

**Gate: FAIL**, 277/307 checks pass. Top speed: top_speed_0kg 3.35 m/s, top_speed_10kg 3.35 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.0811 | 0.025 |
| onset_step_2mps | no wheel lift at command step (brake) | 0.0267 | 0.025 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.339 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.35 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.865 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.09 | 0.025 |
| lat_+0.5mps | tracks vy | 0.244 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.835 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.075 | 0.025 |
| lat_-0.5mps | tracks vy | 0.235 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.16 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.91 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.205 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.19 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.052 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.46 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.266 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.455 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.071 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.29 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.45 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.079 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.286 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.42 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.083 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.535 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.222 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.01 | -0.00 | -0.00 | 0.002 | 0.001 | 0.015 | 0.0416 | 1 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.02 | 0.00 | 0.00 | 0.000 | 0.039 | 0.081 | 0.0331 | 2 | - | 0.070 | 0.129 |
| onset_step_2mps | no | 2.13 | 0.00 | -0.01 | 0.023 | 0.022 | 0.100 | 0.0380 | 203 | 0.30 | 0.033 | 0.183 |
| fwd_1mps | no | 1.07 | 0.00 | -0.01 | 0.016 | 0.033 | 0.088 | 0.0416 | 76 | 0.22 | 0.036 | 0.198 |
| fwd_2mps | no | 2.13 | 0.00 | -0.01 | 0.023 | 0.022 | 0.100 | 0.0416 | 203 | 0.30 | 0.039 | 0.197 |
| fwd_3mps | no | 3.05 | 0.00 | -0.01 | 0.010 | 0.030 | 0.086 | 0.0416 | 349 | 0.35 | 0.024 | 0.178 |
| fwd_4mps | no | 3.30 | 0.00 | -0.01 | 0.010 | 0.030 | 0.146 | 0.0406 | 368 | 0.34 | 0.055 | 0.168 |
| fwd_5mps | no | 3.31 | 0.00 | -0.01 | 0.009 | 0.029 | 0.147 | 0.0403 | 367 | 0.34 | 0.055 | 0.166 |
| top_speed_0kg | no | 3.27 | 0.01 | -0.00 | 0.015 | 0.024 | 0.184 | 0.0394 | 332 | 0.45 | 0.028 | 0.156 |
| top_speed_10kg | no | 3.30 | 0.00 | -0.01 | 0.010 | 0.029 | 0.146 | 0.0406 | 367 | 0.34 | 0.055 | 0.168 |
| lat_+0.5mps | no | -0.01 | 0.38 | 0.01 | 0.010 | 0.021 | 0.134 | 0.0361 | 64 | 0.52 | 0.038 | 0.175 |
| lat_-0.5mps | no | -0.01 | -0.38 | -0.02 | 0.010 | 0.021 | 0.134 | 0.0370 | 65 | 0.52 | 0.035 | 0.181 |
| lat_+1mps | no | 0.05 | 0.84 | -0.03 | 0.004 | 0.029 | 0.153 | 0.0334 | 131 | 0.48 | 0.031 | 0.179 |
| yaw_+1_mu0.4 | no | -0.01 | -0.04 | 0.91 | 0.017 | 0.037 | 0.168 | 0.0386 | 49 | - | 0.039 | 0.176 |
| yaw_+1_mu1 | no | -0.04 | -0.07 | 0.87 | 0.022 | 0.047 | 0.266 | 0.0339 | 61 | - | 0.041 | 0.167 |
| yaw_+1_mu1.6 | no | -0.04 | -0.08 | 0.87 | 0.025 | 0.050 | 0.290 | 0.0342 | 66 | - | 0.038 | 0.159 |
| yaw_-1_mu1.6 | no | -0.05 | 0.08 | -0.88 | 0.024 | 0.049 | 0.286 | 0.0351 | 64 | - | 0.039 | 0.160 |
| turn_3mps_0.8 | no | 2.95 | 0.04 | 0.62 | 0.022 | 0.047 | 0.199 | 0.0344 | 381 | 0.40 | 0.043 | 0.150 |
| push_moving_1mps | no | 1.07 | -0.00 | -0.00 | 0.016 | 0.058 | 0.115 | 0.0374 | 78 | 0.23 | 0.076 | 0.145 |
| push_moving_3mps | no | 3.05 | 0.00 | -0.04 | 0.010 | 0.075 | 0.154 | 0.0315 | 351 | 0.36 | 0.056 | 0.123 |
| push_moving_5mps | no | 3.34 | -0.00 | -0.05 | 0.010 | 0.078 | 0.188 | 0.0316 | 371 | 0.34 | 0.082 | 0.118 |
| rough10cm_2mps | no | 2.09 | 0.00 | -0.01 | 0.022 | 0.063 | 0.148 | 0.0390 | 235 | 0.35 | 0.067 | 0.173 |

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
