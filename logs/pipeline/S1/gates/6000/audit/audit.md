# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/6000/export/final.pt`

**Gate: FAIL**, 279/307 checks pass. Top speed: top_speed_0kg 4.30 m/s, top_speed_10kg 4.35 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0267 | 0.025 |
| fwd_3mps | no drift on idle axis wz | 0.088 | 0.05 |
| top_speed_0kg | top speed >= 5 m/s | 4.3 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.06 | 0.025 |
| lat_+0.5mps | no drift on idle axis vx | 0.05 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.085 | 0.025 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.065 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.74 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.195 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.145 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.07 | 0.05 |
| yaw_+1_mu0.4 | front wheels not behind hips | 0.061 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.39 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.245 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.069 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.375 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.268 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.067 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.38 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.261 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.069 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.35 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.51 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.06 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.875 | 0.025 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.057 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.005 | 0.001 | 0.003 | 0.0416 | 0 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | -0.00 | 0.003 | 0.031 | 0.058 | 0.0331 | 2 | - | 0.077 | 0.129 |
| onset_step_2mps | no | 2.20 | -0.00 | 0.01 | 0.018 | 0.030 | 0.022 | 0.0385 | 213 | 0.30 | 0.048 | 0.186 |
| fwd_1mps | no | 1.08 | -0.00 | 0.00 | 0.012 | 0.002 | 0.051 | 0.0416 | 79 | 0.23 | 0.038 | 0.198 |
| fwd_2mps | no | 2.20 | -0.00 | 0.01 | 0.018 | 0.030 | 0.023 | 0.0416 | 213 | 0.30 | 0.057 | 0.190 |
| fwd_3mps | no | 3.01 | -0.02 | 0.09 | 0.010 | 0.030 | 0.071 | 0.0380 | 345 | 0.36 | 0.050 | 0.184 |
| fwd_4mps | no | 3.87 | 0.01 | 0.01 | 0.011 | 0.017 | 0.119 | 0.0378 | 450 | 0.36 | 0.033 | 0.168 |
| fwd_5mps | no | 4.32 | 0.01 | 0.01 | 0.009 | 0.015 | 0.147 | 0.0366 | 524 | 0.38 | 0.036 | 0.163 |
| top_speed_0kg | no | 4.28 | -0.00 | 0.00 | 0.027 | 0.007 | 0.196 | 0.0346 | 476 | 0.49 | 0.038 | 0.148 |
| top_speed_10kg | no | 4.31 | 0.01 | 0.01 | 0.009 | 0.015 | 0.147 | 0.0374 | 525 | 0.38 | 0.034 | 0.165 |
| lat_+0.5mps | no | -0.05 | 0.42 | 0.04 | 0.014 | 0.021 | 0.161 | 0.0359 | 72 | 0.53 | 0.028 | 0.188 |
| lat_-0.5mps | no | -0.05 | -0.42 | -0.03 | 0.014 | 0.022 | 0.163 | 0.0368 | 73 | 0.54 | 0.028 | 0.187 |
| lat_+1mps | no | -0.07 | 0.90 | 0.04 | 0.009 | 0.039 | 0.182 | 0.0330 | 135 | 0.46 | 0.024 | 0.179 |
| yaw_+1_mu0.4 | no | 0.05 | 0.02 | 0.91 | 0.017 | 0.019 | 0.158 | 0.0368 | 52 | - | 0.028 | 0.169 |
| yaw_+1_mu1 | no | 0.00 | 0.01 | 0.86 | 0.021 | 0.027 | 0.245 | 0.0351 | 61 | - | 0.036 | 0.162 |
| yaw_+1_mu1.6 | no | -0.01 | -0.03 | 0.82 | 0.022 | 0.028 | 0.268 | 0.0358 | 62 | - | 0.036 | 0.159 |
| yaw_-1_mu1.6 | no | -0.01 | 0.03 | -0.81 | 0.023 | 0.033 | 0.261 | 0.0359 | 59 | - | 0.036 | 0.158 |
| turn_3mps_0.8 | no | 2.93 | 0.06 | 0.66 | 0.007 | 0.023 | 0.172 | 0.0337 | 387 | 0.41 | 0.035 | 0.173 |
| push_moving_1mps | no | 1.10 | -0.00 | 0.02 | 0.013 | 0.049 | 0.092 | 0.0346 | 84 | 0.23 | 0.072 | 0.129 |
| push_moving_3mps | no | 3.00 | -0.00 | 0.02 | 0.009 | 0.050 | 0.139 | 0.0317 | 349 | 0.36 | 0.061 | 0.104 |
| push_moving_5mps | no | 4.37 | 0.06 | 0.03 | 0.018 | 0.082 | 0.183 | 0.0337 | 561 | 0.40 | 0.089 | 0.107 |
| rough10cm_2mps | no | 2.11 | -0.04 | 0.04 | 0.016 | 0.051 | 0.108 | 0.0379 | 264 | 0.39 | 0.057 | 0.149 |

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
