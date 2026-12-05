# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/actionreduction/eval/b03_m1000/export/final.pt`

**Gate: FAIL**, 273/307 checks pass. Top speed: top_speed_0kg 6.94 m/s, top_speed_10kg 4.79 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0267 | 0.025 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.84 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.695 | 0.025 |
| fwd_4mps | height near stance | 0.059 | 0.05 |
| fwd_5mps | height near stance | 0.0784 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.39 | 0.025 |
| lat_+0.5mps | tracks vy | 0.376 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.4 | 0.025 |
| lat_-0.5mps | tracks vy | 0.377 | 0.2 |
| lat_+1mps | hips near 0 | 0.201 | 0.2 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.745 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.115 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.155 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.053 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.425 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.068 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.201 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.41 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.057 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.236 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.05 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.345 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.059 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.05 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.262 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.051 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.39 | 0.025 |
| turn_3mps_0.8 | front wheels not behind hips | 0.105 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.515 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.865 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.236 | 0.2 |
| push_moving_5mps | height near stance | 0.0828 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | 0.00 | 0.004 | 0.003 | 0.013 | 0.0416 | 0 | - | 0.029 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.003 | 0.026 | 0.051 | 0.0338 | 1 | - | 0.073 | 0.132 |
| onset_step_2mps | no | 2.00 | -0.00 | 0.00 | 0.033 | 0.040 | 0.077 | 0.0393 | 185 | 0.29 | 0.051 | 0.191 |
| fwd_1mps | no | 1.00 | -0.00 | 0.00 | 0.031 | 0.003 | 0.070 | 0.0416 | 70 | 0.22 | 0.028 | 0.198 |
| fwd_2mps | no | 2.00 | -0.00 | 0.00 | 0.033 | 0.040 | 0.077 | 0.0416 | 185 | 0.29 | 0.028 | 0.198 |
| fwd_3mps | no | 3.17 | 0.00 | 0.00 | 0.040 | 0.048 | 0.070 | 0.0370 | 331 | 0.32 | 0.039 | 0.178 |
| fwd_4mps | no | 4.57 | -0.01 | -0.00 | 0.059 | 0.036 | 0.083 | 0.0357 | 506 | 0.34 | 0.046 | 0.168 |
| fwd_5mps | no | 5.41 | -0.00 | 0.00 | 0.078 | 0.014 | 0.095 | 0.0351 | 673 | 0.39 | 0.045 | 0.168 |
| top_speed_0kg | no | 6.69 | 0.00 | -0.00 | 0.043 | 0.039 | 0.128 | 0.0310 | 739 | 0.49 | 0.076 | 0.149 |
| top_speed_10kg | no | 4.57 | 0.01 | 0.01 | 0.096 | 0.018 | 0.110 | 0.0363 | 511 | 0.35 | 0.046 | 0.172 |
| lat_+0.5mps | no | -0.01 | 0.31 | 0.00 | 0.023 | 0.028 | 0.196 | 0.0338 | 47 | 0.46 | 0.051 | 0.154 |
| lat_-0.5mps | no | -0.01 | -0.31 | -0.00 | 0.023 | 0.029 | 0.197 | 0.0336 | 47 | 0.46 | 0.048 | 0.153 |
| lat_+1mps | no | 0.05 | 0.80 | 0.00 | 0.017 | 0.011 | 0.201 | 0.0335 | 124 | 0.48 | 0.045 | 0.160 |
| yaw_+1_mu0.4 | no | 0.07 | -0.00 | 1.02 | 0.029 | 0.024 | 0.159 | 0.0394 | 62 | - | 0.028 | 0.193 |
| yaw_+1_mu1 | no | 0.06 | -0.02 | 0.98 | 0.031 | 0.028 | 0.201 | 0.0318 | 73 | - | 0.042 | 0.166 |
| yaw_+1_mu1.6 | no | 0.06 | -0.05 | 0.94 | 0.031 | 0.029 | 0.236 | 0.0301 | 77 | - | 0.045 | 0.159 |
| yaw_-1_mu1.6 | no | 0.05 | 0.04 | -0.96 | 0.030 | 0.034 | 0.262 | 0.0297 | 77 | - | 0.045 | 0.159 |
| turn_3mps_0.8 | no | 2.86 | 0.02 | 0.61 | 0.031 | 0.089 | 0.134 | 0.0306 | 338 | 0.37 | 0.031 | 0.152 |
| push_moving_1mps | no | 1.03 | 0.00 | -0.00 | 0.031 | 0.043 | 0.088 | 0.0368 | 76 | 0.23 | 0.070 | 0.139 |
| push_moving_3mps | no | 3.20 | 0.01 | -0.00 | 0.040 | 0.047 | 0.101 | 0.0321 | 337 | 0.33 | 0.073 | 0.119 |
| push_moving_5mps | no | 5.19 | -0.01 | 0.01 | 0.083 | 0.077 | 0.136 | 0.0336 | 672 | 0.40 | 0.119 | 0.142 |
| rough10cm_2mps | no | 1.97 | 0.01 | 0.00 | 0.033 | 0.045 | 0.109 | 0.0392 | 216 | 0.34 | 0.053 | 0.172 |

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
