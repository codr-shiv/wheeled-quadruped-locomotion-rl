# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/speed6/eval_wheel34/wheel34_final/export/final.pt`

**Gate: FAIL**, 279/307 checks pass. Top speed: top_speed_0kg 5.41 m/s, top_speed_10kg 3.94 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | smooth targets (rate): violation fraction | 0.875 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.125 | 0.025 |
| fwd_3mps | no large contact forces: violation fraction | 0.075 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.965 | 0.025 |
| fwd_4mps | height near stance | 0.0511 | 0.05 |
| fwd_5mps | height near stance | 0.0713 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.655 | 0.025 |
| lat_+0.5mps | no drift on idle axis vx | 0.068 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.645 | 0.025 |
| lat_-0.5mps | no drift on idle axis vx | 0.069 | 0.05 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.11 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.085 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.074 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.46 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.082 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.515 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.106 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.6 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.11 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.59 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.11 | 0.05 |
| turn_3mps_0.8 | front wheels not behind hips | 0.111 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.79 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.91 | 0.025 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.074 | 0.05 |
| push_moving_5mps | height near stance | 0.0741 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.003 | 0.005 | 0.008 | 0.0416 | 0 | - | 0.032 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.002 | 0.025 | 0.067 | 0.0333 | 1 | - | 0.075 | 0.133 |
| onset_step_2mps | no | 2.15 | -0.00 | -0.00 | 0.034 | 0.024 | 0.045 | 0.0391 | 380 | 0.55 | 0.050 | 0.191 |
| fwd_1mps | no | 1.10 | -0.00 | -0.00 | 0.031 | 0.010 | 0.056 | 0.0416 | 123 | 0.35 | 0.030 | 0.198 |
| fwd_2mps | no | 2.15 | -0.00 | -0.00 | 0.034 | 0.025 | 0.043 | 0.0403 | 379 | 0.55 | 0.034 | 0.196 |
| fwd_3mps | no | 3.35 | -0.00 | -0.00 | 0.037 | 0.032 | 0.050 | 0.0368 | 606 | 0.56 | 0.035 | 0.177 |
| fwd_4mps | no | 4.38 | 0.00 | -0.00 | 0.051 | 0.033 | 0.094 | 0.0348 | 747 | 0.53 | 0.034 | 0.165 |
| fwd_5mps | no | 4.84 | 0.00 | 0.00 | 0.071 | 0.016 | 0.119 | 0.0353 | 877 | 0.56 | 0.050 | 0.167 |
| top_speed_0kg | no | 5.27 | 0.01 | -0.01 | 0.043 | 0.024 | 0.148 | 0.0319 | 796 | 0.67 | 0.036 | 0.143 |
| top_speed_10kg | no | 3.89 | -0.01 | -0.00 | 0.085 | 0.010 | 0.103 | 0.0348 | 643 | 0.51 | 0.035 | 0.165 |
| lat_+0.5mps | no | 0.07 | 0.43 | 0.02 | 0.018 | 0.014 | 0.148 | 0.0333 | 64 | 0.46 | 0.047 | 0.154 |
| lat_-0.5mps | no | 0.07 | -0.43 | -0.02 | 0.018 | 0.015 | 0.151 | 0.0332 | 64 | 0.45 | 0.048 | 0.153 |
| lat_+1mps | no | 0.07 | 0.85 | -0.00 | 0.012 | 0.021 | 0.193 | 0.0321 | 131 | 0.48 | 0.051 | 0.157 |
| yaw_+1_mu0.4 | no | 0.08 | -0.02 | 1.02 | 0.027 | 0.020 | 0.143 | 0.0407 | 66 | - | 0.030 | 0.194 |
| yaw_+1_mu1 | no | 0.11 | -0.02 | 0.98 | 0.029 | 0.017 | 0.180 | 0.0371 | 75 | - | 0.031 | 0.178 |
| yaw_+1_mu1.6 | no | 0.11 | -0.03 | 0.97 | 0.030 | 0.017 | 0.195 | 0.0380 | 77 | - | 0.035 | 0.177 |
| yaw_-1_mu1.6 | no | 0.11 | 0.02 | -0.97 | 0.030 | 0.017 | 0.197 | 0.0375 | 76 | - | 0.035 | 0.176 |
| turn_3mps_0.8 | no | 3.10 | 0.07 | 0.67 | 0.036 | 0.079 | 0.134 | 0.0300 | 601 | 0.60 | 0.032 | 0.158 |
| push_moving_1mps | no | 1.11 | 0.00 | -0.01 | 0.032 | 0.048 | 0.078 | 0.0357 | 128 | 0.36 | 0.076 | 0.136 |
| push_moving_3mps | no | 3.36 | 0.03 | -0.02 | 0.039 | 0.029 | 0.091 | 0.0334 | 609 | 0.56 | 0.073 | 0.121 |
| push_moving_5mps | no | 4.60 | 0.03 | -0.00 | 0.074 | 0.059 | 0.132 | 0.0329 | 833 | 0.56 | 0.091 | 0.123 |
| rough10cm_2mps | no | 2.11 | -0.01 | -0.03 | 0.032 | 0.035 | 0.072 | 0.0389 | 426 | 0.62 | 0.056 | 0.157 |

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
