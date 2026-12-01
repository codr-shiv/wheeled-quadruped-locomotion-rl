# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/2000/export/final.pt`

**Gate: FAIL**, 275/307 checks pass. Top speed: top_speed_0kg 4.39 m/s, top_speed_10kg 3.50 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | hips near 0 | 0.233 | 0.2 |
| fwd_3mps | front wheels not behind hips | 0.065 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.09 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.05 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.39 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| lat_+0.5mps | tracks vy | 0.217 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.067 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| lat_-0.5mps | tracks vy | 0.222 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.065 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.13 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.82 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.165 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.15 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.1 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.089 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.61 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.068 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.25 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.058 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.243 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.705 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.054 | 0.05 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.104 | 0.1 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.635 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.57 | 0.025 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.003 | 0.005 | 0.006 | 0.0416 | 0 | - | 0.033 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.002 | 0.025 | 0.059 | 0.0338 | 1 | - | 0.078 | 0.129 |
| onset_step_2mps | no | 2.05 | 0.00 | -0.01 | 0.028 | 0.044 | 0.062 | 0.0335 | 192 | 0.29 | 0.062 | 0.170 |
| fwd_1mps | no | 1.08 | 0.00 | -0.00 | 0.025 | 0.013 | 0.051 | 0.0416 | 79 | 0.23 | 0.031 | 0.198 |
| fwd_2mps | no | 2.05 | 0.00 | -0.02 | 0.028 | 0.043 | 0.065 | 0.0393 | 192 | 0.29 | 0.031 | 0.193 |
| fwd_3mps | no | 3.03 | 0.00 | -0.02 | 0.014 | 0.032 | 0.233 | 0.0287 | 352 | 0.36 | 0.037 | 0.156 |
| fwd_4mps | no | 4.03 | 0.02 | -0.00 | 0.020 | 0.045 | 0.082 | 0.0303 | 468 | 0.36 | 0.044 | 0.142 |
| fwd_5mps | no | 4.86 | 0.03 | -0.00 | 0.026 | 0.037 | 0.186 | 0.0317 | 646 | 0.41 | 0.031 | 0.149 |
| top_speed_0kg | no | 4.37 | 0.01 | -0.00 | 0.007 | 0.035 | 0.169 | 0.0307 | 485 | 0.49 | 0.030 | 0.133 |
| top_speed_10kg | no | 3.44 | 0.01 | -0.00 | 0.029 | 0.061 | 0.117 | 0.0303 | 386 | 0.35 | 0.044 | 0.141 |
| lat_+0.5mps | no | 0.07 | 0.39 | 0.03 | 0.017 | 0.008 | 0.163 | 0.0344 | 57 | 0.45 | 0.047 | 0.163 |
| lat_-0.5mps | no | 0.07 | -0.39 | -0.03 | 0.017 | 0.007 | 0.162 | 0.0344 | 56 | 0.44 | 0.045 | 0.165 |
| lat_+1mps | no | 0.10 | 0.83 | 0.01 | 0.011 | 0.012 | 0.167 | 0.0333 | 124 | 0.46 | 0.043 | 0.167 |
| yaw_+1_mu0.4 | no | 0.09 | 0.02 | 1.02 | 0.028 | 0.028 | 0.151 | 0.0398 | 60 | - | 0.031 | 0.192 |
| yaw_+1_mu1 | no | 0.07 | 0.01 | 0.99 | 0.031 | 0.023 | 0.196 | 0.0314 | 75 | - | 0.031 | 0.170 |
| yaw_+1_mu1.6 | no | 0.06 | 0.01 | 0.98 | 0.032 | 0.023 | 0.250 | 0.0290 | 86 | - | 0.031 | 0.163 |
| yaw_-1_mu1.6 | no | 0.05 | -0.01 | -0.99 | 0.032 | 0.020 | 0.243 | 0.0292 | 85 | - | 0.031 | 0.164 |
| turn_3mps_0.8 | no | 2.85 | -0.01 | 0.74 | 0.027 | 0.104 | 0.158 | 0.0296 | 382 | 0.42 | 0.061 | 0.140 |
| push_moving_1mps | no | 1.08 | 0.00 | 0.01 | 0.026 | 0.049 | 0.073 | 0.0359 | 81 | 0.23 | 0.072 | 0.132 |
| push_moving_3mps | no | 3.05 | -0.00 | 0.00 | 0.016 | 0.055 | 0.178 | 0.0223 | 351 | 0.36 | 0.066 | 0.096 |
| push_moving_5mps | no | 4.70 | 0.08 | -0.00 | 0.030 | 0.062 | 0.204 | 0.0314 | 653 | 0.43 | 0.075 | 0.124 |
| rough10cm_2mps | no | 2.01 | -0.00 | -0.02 | 0.027 | 0.052 | 0.091 | 0.0382 | 237 | 0.37 | 0.058 | 0.155 |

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
