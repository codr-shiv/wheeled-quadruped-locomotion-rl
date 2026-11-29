# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/5500/export/final.pt`

**Gate: FAIL**, 270/307 checks pass. Top speed: top_speed_0kg 4.23 m/s, top_speed_10kg 4.19 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.08 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.23 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.545 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| lat_+0.5mps | no large contact forces: violation fraction | 0.035 | 0.025 |
| lat_-0.5mps | torque <= 75% available (derating): violation fraction | 0.03 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.485 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_-0.5mps | no large contact forces: violation fraction | 0.05 | 0.025 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.055 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.03 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.745 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.145 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.09 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.062 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.5 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vy | 0.075 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.217 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.071 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.084 | 0.05 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.15 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.218 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.093 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.34 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.07 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.114 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.247 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.083 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.54 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.09 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.146 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.56 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.065 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.69 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.282 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.078 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.004 | 0.002 | 0.008 | 0.0416 | 0 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.002 | 0.028 | 0.056 | 0.0338 | 2 | - | 0.071 | 0.128 |
| onset_step_2mps | no | 2.13 | -0.00 | 0.00 | 0.019 | 0.001 | 0.054 | 0.0416 | 204 | 0.30 | 0.036 | 0.196 |
| fwd_1mps | no | 1.09 | -0.00 | -0.00 | 0.019 | 0.014 | 0.067 | 0.0416 | 80 | 0.23 | 0.024 | 0.198 |
| fwd_2mps | no | 2.13 | -0.00 | 0.00 | 0.019 | 0.001 | 0.054 | 0.0416 | 204 | 0.30 | 0.027 | 0.198 |
| fwd_3mps | no | 3.01 | 0.00 | -0.04 | 0.003 | 0.012 | 0.190 | 0.0409 | 346 | 0.36 | 0.034 | 0.173 |
| fwd_4mps | no | 3.72 | -0.00 | -0.01 | 0.004 | 0.023 | 0.174 | 0.0410 | 443 | 0.37 | 0.061 | 0.164 |
| fwd_5mps | no | 4.16 | -0.01 | -0.01 | 0.003 | 0.018 | 0.183 | 0.0397 | 508 | 0.38 | 0.055 | 0.168 |
| top_speed_0kg | no | 4.21 | -0.02 | -0.00 | 0.031 | 0.017 | 0.200 | 0.0367 | 481 | 0.51 | 0.048 | 0.149 |
| top_speed_10kg | no | 4.16 | -0.00 | -0.01 | 0.003 | 0.018 | 0.184 | 0.0400 | 508 | 0.38 | 0.061 | 0.161 |
| lat_+0.5mps | no | -0.01 | 0.43 | 0.01 | 0.012 | 0.025 | 0.190 | 0.0281 | 65 | 0.46 | 0.038 | 0.165 |
| lat_-0.5mps | no | -0.01 | -0.43 | -0.01 | 0.011 | 0.028 | 0.186 | 0.0287 | 67 | 0.48 | 0.036 | 0.172 |
| lat_+1mps | no | 0.06 | 0.90 | 0.00 | 0.003 | 0.040 | 0.185 | 0.0304 | 118 | 0.40 | 0.037 | 0.168 |
| yaw_+1_mu0.4 | no | 0.04 | 0.08 | 0.90 | 0.022 | 0.018 | 0.122 | 0.0391 | 55 | - | 0.037 | 0.186 |
| yaw_+1_mu1 | no | 0.08 | 0.15 | 0.92 | 0.026 | 0.037 | 0.217 | 0.0300 | 71 | - | 0.048 | 0.164 |
| yaw_+1_mu1.6 | no | 0.07 | 0.11 | 0.80 | 0.030 | 0.020 | 0.218 | 0.0276 | 81 | - | 0.052 | 0.153 |
| yaw_-1_mu1.6 | no | 0.09 | -0.15 | -0.87 | 0.031 | 0.027 | 0.247 | 0.0274 | 79 | - | 0.051 | 0.154 |
| turn_3mps_0.8 | no | 2.96 | 0.08 | 0.57 | 0.018 | 0.038 | 0.169 | 0.0368 | 384 | 0.40 | 0.029 | 0.166 |
| push_moving_1mps | no | 1.11 | 0.00 | 0.01 | 0.021 | 0.070 | 0.098 | 0.0359 | 88 | 0.24 | 0.066 | 0.126 |
| push_moving_3mps | no | 3.00 | -0.01 | 0.01 | 0.004 | 0.060 | 0.211 | 0.0323 | 348 | 0.36 | 0.067 | 0.095 |
| push_moving_5mps | no | 4.22 | 0.05 | 0.03 | 0.007 | 0.083 | 0.212 | 0.0344 | 536 | 0.39 | 0.093 | 0.107 |
| rough10cm_2mps | no | 2.07 | -0.03 | 0.00 | 0.017 | 0.062 | 0.145 | 0.0367 | 257 | 0.38 | 0.050 | 0.149 |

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
