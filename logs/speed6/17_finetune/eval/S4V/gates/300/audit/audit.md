# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/robustmaxnew/hub/rounds/r01/m1/eval/S4V/gates/300/export/final.pt`

**Gate: FAIL**, 270/307 checks pass. Top speed: top_speed_0kg 6.69 m/s, top_speed_10kg 6.17 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.0811 | 0.025 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.745 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.065 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.77 | 0.025 |
| fwd_4mps | height near stance | 0.0531 | 0.05 |
| fwd_5mps | height near stance | 0.0717 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.545 | 0.025 |
| lat_+0.5mps | tracks vy | 0.206 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.059 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.54 | 0.025 |
| lat_-0.5mps | tracks vy | 0.212 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.063 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.035 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.82 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.1 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.095 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.42 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.099 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.23 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.325 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.073 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.246 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.051 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.375 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.077 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.277 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.06 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.38 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.076 | 0.05 |
| turn_3mps_0.8 | front wheels not behind hips | 0.124 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.705 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | no large contact forces: violation fraction | 0.08 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.795 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.21 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.063 | 0.05 |
| push_moving_5mps | height near stance | 0.075 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | -0.00 | 0.004 | 0.006 | 0.009 | 0.0416 | 0 | - | 0.033 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.003 | 0.026 | 0.059 | 0.0348 | 1 | - | 0.077 | 0.131 |
| onset_step_2mps | no | 2.02 | 0.01 | -0.02 | 0.034 | 0.042 | 0.072 | 0.0392 | 187 | 0.29 | 0.055 | 0.191 |
| fwd_1mps | no | 0.99 | 0.00 | 0.00 | 0.029 | 0.003 | 0.080 | 0.0416 | 69 | 0.22 | 0.031 | 0.198 |
| fwd_2mps | no | 2.02 | 0.00 | -0.01 | 0.034 | 0.041 | 0.071 | 0.0416 | 188 | 0.29 | 0.031 | 0.198 |
| fwd_3mps | no | 3.13 | -0.00 | 0.00 | 0.046 | 0.045 | 0.093 | 0.0358 | 337 | 0.33 | 0.037 | 0.174 |
| fwd_4mps | no | 4.30 | 0.01 | 0.00 | 0.053 | 0.053 | 0.072 | 0.0352 | 490 | 0.35 | 0.034 | 0.166 |
| fwd_5mps | no | 5.24 | 0.02 | -0.01 | 0.072 | 0.025 | 0.115 | 0.0328 | 661 | 0.39 | 0.045 | 0.159 |
| top_speed_0kg | no | 6.52 | 0.04 | -0.02 | 0.030 | 0.038 | 0.183 | 0.0323 | 717 | 0.49 | 0.078 | 0.145 |
| top_speed_10kg | no | 5.57 | 0.01 | -0.01 | 0.089 | 0.026 | 0.115 | 0.0353 | 700 | 0.39 | 0.099 | 0.166 |
| lat_+0.5mps | no | 0.06 | 0.40 | 0.04 | 0.024 | 0.015 | 0.178 | 0.0349 | 60 | 0.47 | 0.042 | 0.165 |
| lat_-0.5mps | no | 0.06 | -0.39 | -0.04 | 0.024 | 0.015 | 0.178 | 0.0347 | 61 | 0.47 | 0.042 | 0.165 |
| lat_+1mps | no | 0.05 | 0.83 | 0.03 | 0.019 | 0.008 | 0.185 | 0.0331 | 119 | 0.44 | 0.049 | 0.157 |
| yaw_+1_mu0.4 | no | 0.10 | 0.04 | 1.01 | 0.030 | 0.021 | 0.161 | 0.0379 | 57 | - | 0.031 | 0.192 |
| yaw_+1_mu1 | no | 0.07 | -0.00 | 0.96 | 0.032 | 0.023 | 0.230 | 0.0295 | 75 | - | 0.036 | 0.149 |
| yaw_+1_mu1.6 | no | 0.08 | -0.01 | 0.94 | 0.033 | 0.024 | 0.246 | 0.0267 | 77 | - | 0.046 | 0.138 |
| yaw_-1_mu1.6 | no | 0.08 | 0.02 | -0.96 | 0.034 | 0.028 | 0.277 | 0.0265 | 86 | - | 0.047 | 0.137 |
| turn_3mps_0.8 | no | 2.90 | 0.06 | 0.63 | 0.038 | 0.082 | 0.137 | 0.0329 | 345 | 0.37 | 0.031 | 0.162 |
| push_moving_1mps | no | 1.01 | -0.00 | -0.01 | 0.029 | 0.046 | 0.109 | 0.0366 | 73 | 0.22 | 0.072 | 0.140 |
| push_moving_3mps | no | 3.10 | -0.02 | 0.01 | 0.046 | 0.043 | 0.108 | 0.0309 | 330 | 0.33 | 0.064 | 0.125 |
| push_moving_5mps | no | 5.05 | 0.00 | 0.04 | 0.075 | 0.072 | 0.138 | 0.0331 | 667 | 0.41 | 0.082 | 0.142 |
| rough10cm_2mps | no | 1.96 | 0.00 | -0.03 | 0.030 | 0.047 | 0.092 | 0.0360 | 232 | 0.37 | 0.058 | 0.161 |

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
