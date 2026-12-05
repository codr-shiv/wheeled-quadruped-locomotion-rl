# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/speed6/18_E75/eval/E75_399/export/final.pt`

**Gate: FAIL**, 280/307 checks pass. Top speed: top_speed_0kg 7.15 m/s, top_speed_10kg 5.39 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | smooth targets (rate): violation fraction | 0.75 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.565 | 0.025 |
| fwd_5mps | height near stance | 0.063 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.56 | 0.025 |
| lat_+0.5mps | tracks vy | 0.318 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.445 | 0.025 |
| lat_-0.5mps | tracks vy | 0.428 | 0.2 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.84 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.21 | 0.025 |
| lat_+1mps | tracks vy | 0.233 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.055 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.505 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.051 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.2 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.415 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.235 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.365 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.055 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.224 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.39 | 0.025 |
| turn_3mps_0.8 | front wheels not behind hips | 0.107 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.41 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.655 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.22 | 0.2 |
| push_moving_5mps | height near stance | 0.0753 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | 0.00 | 0.003 | 0.001 | 0.016 | 0.0416 | 0 | - | 0.028 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | 0.00 | 0.002 | 0.029 | 0.052 | 0.0336 | 1 | - | 0.073 | 0.131 |
| onset_step_2mps | no | 1.96 | -0.00 | 0.00 | 0.033 | 0.027 | 0.055 | 0.0389 | 181 | 0.29 | 0.069 | 0.191 |
| fwd_1mps | no | 0.98 | 0.00 | 0.00 | 0.031 | 0.008 | 0.062 | 0.0416 | 70 | 0.22 | 0.027 | 0.198 |
| fwd_2mps | no | 1.96 | -0.00 | -0.00 | 0.033 | 0.027 | 0.054 | 0.0414 | 181 | 0.29 | 0.027 | 0.198 |
| fwd_3mps | no | 3.12 | 0.01 | -0.00 | 0.037 | 0.052 | 0.088 | 0.0362 | 320 | 0.32 | 0.027 | 0.175 |
| fwd_4mps | no | 4.65 | 0.01 | -0.00 | 0.049 | 0.066 | 0.115 | 0.0331 | 530 | 0.35 | 0.041 | 0.159 |
| fwd_5mps | no | 5.45 | 0.01 | 0.00 | 0.063 | 0.040 | 0.125 | 0.0329 | 701 | 0.40 | 0.058 | 0.163 |
| top_speed_0kg | no | 6.90 | 0.02 | -0.00 | 0.035 | 0.048 | 0.190 | 0.0306 | 809 | 0.52 | 0.075 | 0.146 |
| top_speed_10kg | no | 4.92 | 0.01 | -0.00 | 0.095 | 0.015 | 0.110 | 0.0356 | 581 | 0.37 | 0.044 | 0.166 |
| lat_+0.5mps | no | 0.02 | 0.34 | 0.01 | 0.023 | 0.025 | 0.167 | 0.0336 | 53 | 0.48 | 0.051 | 0.163 |
| lat_-0.5mps | no | -0.03 | -0.29 | -0.00 | 0.023 | 0.028 | 0.192 | 0.0326 | 47 | 0.50 | 0.049 | 0.159 |
| lat_+1mps | no | 0.05 | 0.77 | 0.00 | 0.016 | 0.021 | 0.194 | 0.0325 | 121 | 0.49 | 0.041 | 0.166 |
| yaw_+1_mu0.4 | no | 0.05 | -0.01 | 1.02 | 0.029 | 0.036 | 0.136 | 0.0397 | 61 | - | 0.027 | 0.185 |
| yaw_+1_mu1 | no | 0.05 | -0.04 | 0.97 | 0.030 | 0.040 | 0.200 | 0.0330 | 67 | - | 0.046 | 0.171 |
| yaw_+1_mu1.6 | no | 0.05 | -0.05 | 0.94 | 0.031 | 0.044 | 0.235 | 0.0317 | 68 | - | 0.049 | 0.167 |
| yaw_-1_mu1.6 | no | 0.05 | 0.05 | -0.93 | 0.031 | 0.044 | 0.224 | 0.0319 | 68 | - | 0.049 | 0.166 |
| turn_3mps_0.8 | no | 2.80 | -0.02 | 0.62 | 0.029 | 0.095 | 0.153 | 0.0279 | 339 | 0.37 | 0.037 | 0.142 |
| push_moving_1mps | no | 1.02 | -0.00 | -0.00 | 0.031 | 0.043 | 0.090 | 0.0360 | 77 | 0.23 | 0.071 | 0.137 |
| push_moving_3mps | no | 3.12 | 0.00 | -0.00 | 0.036 | 0.047 | 0.130 | 0.0316 | 325 | 0.32 | 0.076 | 0.110 |
| push_moving_5mps | no | 5.26 | 0.03 | 0.01 | 0.075 | 0.078 | 0.143 | 0.0344 | 703 | 0.41 | 0.107 | 0.133 |
| rough10cm_2mps | no | 1.93 | 0.00 | -0.00 | 0.033 | 0.036 | 0.096 | 0.0382 | 212 | 0.34 | 0.053 | 0.169 |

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
