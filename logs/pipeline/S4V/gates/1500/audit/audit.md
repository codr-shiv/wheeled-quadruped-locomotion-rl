# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/1500/export/final.pt`

**Gate: FAIL**, 279/307 checks pass. Top speed: top_speed_0kg 4.26 m/s, top_speed_10kg 3.41 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0667 | 0.025 |
| fwd_3mps | hips near 0 | 0.227 | 0.2 |
| fwd_3mps | front wheels not behind hips | 0.08 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.08 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.055 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.26 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| lat_+0.5mps | tracks vy | 0.265 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.075 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.625 | 0.025 |
| lat_-0.5mps | tracks vy | 0.27 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.072 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.155 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.77 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.155 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.14 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.08 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.085 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.695 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.087 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.72 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.095 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.077 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.675 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.065 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.63 | 0.025 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.004 | 0.003 | 0.006 | 0.0416 | 0 | - | 0.030 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.002 | 0.026 | 0.056 | 0.0333 | 1 | - | 0.077 | 0.129 |
| onset_step_2mps | no | 2.06 | -0.01 | 0.02 | 0.026 | 0.040 | 0.057 | 0.0337 | 194 | 0.29 | 0.062 | 0.174 |
| fwd_1mps | no | 1.08 | -0.00 | 0.01 | 0.025 | 0.009 | 0.055 | 0.0416 | 78 | 0.23 | 0.029 | 0.198 |
| fwd_2mps | no | 2.06 | -0.01 | 0.03 | 0.026 | 0.040 | 0.062 | 0.0393 | 193 | 0.29 | 0.029 | 0.193 |
| fwd_3mps | no | 3.05 | -0.00 | 0.03 | 0.013 | 0.029 | 0.227 | 0.0292 | 350 | 0.36 | 0.042 | 0.163 |
| fwd_4mps | no | 4.04 | -0.01 | 0.01 | 0.019 | 0.043 | 0.108 | 0.0297 | 465 | 0.36 | 0.029 | 0.135 |
| fwd_5mps | no | 4.79 | -0.01 | 0.01 | 0.024 | 0.044 | 0.178 | 0.0309 | 641 | 0.41 | 0.034 | 0.142 |
| top_speed_0kg | no | 4.23 | 0.00 | 0.01 | 0.010 | 0.047 | 0.166 | 0.0305 | 455 | 0.48 | 0.033 | 0.135 |
| top_speed_10kg | no | 3.28 | 0.00 | 0.00 | 0.030 | 0.069 | 0.119 | 0.0297 | 359 | 0.34 | 0.035 | 0.135 |
| lat_+0.5mps | no | 0.08 | 0.37 | 0.02 | 0.017 | 0.008 | 0.144 | 0.0347 | 51 | 0.42 | 0.046 | 0.158 |
| lat_-0.5mps | no | 0.07 | -0.36 | -0.02 | 0.017 | 0.008 | 0.137 | 0.0347 | 51 | 0.42 | 0.044 | 0.160 |
| lat_+1mps | no | 0.08 | 0.83 | 0.01 | 0.013 | 0.016 | 0.183 | 0.0319 | 121 | 0.45 | 0.049 | 0.149 |
| yaw_+1_mu0.4 | no | 0.08 | 0.04 | 0.99 | 0.026 | 0.016 | 0.133 | 0.0394 | 57 | - | 0.029 | 0.190 |
| yaw_+1_mu1 | no | 0.09 | 0.03 | 0.96 | 0.026 | 0.011 | 0.162 | 0.0305 | 65 | - | 0.029 | 0.158 |
| yaw_+1_mu1.6 | no | 0.09 | 0.03 | 0.95 | 0.027 | 0.011 | 0.194 | 0.0287 | 69 | - | 0.029 | 0.157 |
| yaw_-1_mu1.6 | no | 0.08 | -0.02 | -0.95 | 0.027 | 0.012 | 0.198 | 0.0288 | 69 | - | 0.029 | 0.156 |
| turn_3mps_0.8 | no | 2.80 | -0.01 | 0.72 | 0.025 | 0.084 | 0.163 | 0.0318 | 362 | 0.40 | 0.058 | 0.155 |
| push_moving_1mps | no | 1.08 | -0.00 | 0.01 | 0.026 | 0.040 | 0.077 | 0.0360 | 81 | 0.23 | 0.070 | 0.133 |
| push_moving_3mps | no | 3.05 | -0.01 | 0.01 | 0.015 | 0.050 | 0.151 | 0.0254 | 350 | 0.36 | 0.061 | 0.108 |
| push_moving_5mps | no | 4.65 | 0.03 | 0.01 | 0.028 | 0.063 | 0.188 | 0.0315 | 641 | 0.43 | 0.072 | 0.124 |
| rough10cm_2mps | no | 2.04 | 0.01 | -0.01 | 0.026 | 0.042 | 0.105 | 0.0389 | 221 | 0.34 | 0.056 | 0.171 |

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
