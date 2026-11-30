# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S2/gates/500/export/final.pt`

**Gate: FAIL**, 276/307 checks pass. Top speed: top_speed_0kg 4.32 m/s, top_speed_10kg 4.24 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| stand_10kg | no drift at zero command (speed) | 0.0603 | 0.05 |
| top_speed_0kg | top speed >= 5 m/s | 4.32 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.74 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.07 | 0.025 |
| lat_+0.5mps | tracks vy | 0.238 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.055 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.765 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.075 | 0.025 |
| lat_-0.5mps | tracks vy | 0.229 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.055 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.105 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.055 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.865 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.165 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.185 | 0.025 |
| lat_+1mps | tracks vy | 0.215 | 0.2 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.5 | 0.025 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.081 | 0.05 |
| yaw_+1_mu1.6 | self-clearance gap | 0.0104 | 0.02 |
| yaw_+1_mu1.6 | hips near 0 | 0.246 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.05 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.56 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.086 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.232 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.65 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.078 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.44 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.222 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.06 | -0.00 | -0.00 | 0.005 | 0.004 | 0.032 | 0.0416 | 3 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.08 | 0.00 | 0.00 | 0.003 | 0.026 | 0.061 | 0.0356 | 5 | - | 0.071 | 0.130 |
| onset_step_2mps | no | 2.22 | -0.00 | 0.00 | 0.028 | 0.030 | 0.124 | 0.0347 | 218 | 0.30 | 0.040 | 0.181 |
| fwd_1mps | no | 1.13 | -0.00 | 0.00 | 0.019 | 0.001 | 0.046 | 0.0416 | 83 | 0.23 | 0.024 | 0.198 |
| fwd_2mps | no | 2.22 | -0.00 | 0.00 | 0.028 | 0.030 | 0.124 | 0.0413 | 217 | 0.30 | 0.027 | 0.198 |
| fwd_3mps | no | 3.01 | -0.00 | 0.02 | 0.015 | 0.028 | 0.088 | 0.0368 | 345 | 0.36 | 0.034 | 0.193 |
| fwd_4mps | no | 4.05 | -0.00 | 0.00 | 0.019 | 0.035 | 0.087 | 0.0382 | 450 | 0.34 | 0.050 | 0.186 |
| fwd_5mps | no | 4.23 | -0.01 | 0.01 | 0.020 | 0.042 | 0.097 | 0.0361 | 482 | 0.35 | 0.030 | 0.180 |
| top_speed_0kg | no | 4.29 | -0.01 | 0.00 | 0.017 | 0.019 | 0.140 | 0.0391 | 433 | 0.45 | 0.026 | 0.160 |
| top_speed_10kg | no | 4.23 | -0.01 | 0.01 | 0.020 | 0.042 | 0.096 | 0.0382 | 482 | 0.35 | 0.052 | 0.185 |
| lat_+0.5mps | no | 0.06 | 0.38 | -0.01 | 0.012 | 0.018 | 0.158 | 0.0368 | 62 | 0.49 | 0.036 | 0.172 |
| lat_-0.5mps | no | 0.05 | -0.39 | 0.00 | 0.012 | 0.019 | 0.156 | 0.0370 | 62 | 0.49 | 0.035 | 0.173 |
| lat_+1mps | no | 0.05 | 0.78 | 0.00 | 0.007 | 0.018 | 0.175 | 0.0351 | 127 | 0.50 | 0.030 | 0.184 |
| yaw_+1_mu0.4 | no | 0.04 | -0.04 | 0.95 | 0.024 | 0.016 | 0.137 | 0.0411 | 57 | - | 0.030 | 0.189 |
| yaw_+1_mu1 | no | 0.08 | -0.01 | 0.84 | 0.028 | 0.048 | 0.187 | 0.0305 | 77 | - | 0.035 | 0.149 |
| yaw_+1_mu1.6 | no | 0.09 | 0.01 | 0.80 | 0.032 | 0.071 | 0.246 | 0.0104 | 83 | - | 0.041 | 0.122 |
| yaw_-1_mu1.6 | no | 0.08 | -0.00 | -0.80 | 0.031 | 0.061 | 0.232 | 0.0266 | 82 | - | 0.038 | 0.149 |
| turn_3mps_0.8 | no | 2.98 | 0.02 | 0.62 | 0.025 | 0.054 | 0.197 | 0.0381 | 379 | 0.39 | 0.028 | 0.176 |
| push_moving_1mps | no | 1.12 | -0.00 | 0.02 | 0.018 | 0.038 | 0.064 | 0.0359 | 85 | 0.23 | 0.067 | 0.133 |
| push_moving_3mps | no | 3.01 | -0.01 | 0.02 | 0.014 | 0.061 | 0.131 | 0.0354 | 348 | 0.36 | 0.054 | 0.147 |
| push_moving_5mps | no | 4.18 | 0.03 | 0.01 | 0.024 | 0.059 | 0.134 | 0.0368 | 493 | 0.37 | 0.100 | 0.122 |
| rough10cm_2mps | no | 2.13 | -0.01 | 0.02 | 0.020 | 0.051 | 0.141 | 0.0389 | 273 | 0.40 | 0.050 | 0.175 |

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
