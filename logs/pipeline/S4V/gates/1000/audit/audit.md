# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/1000/export/final.pt`

**Gate: FAIL**, 278/307 checks pass. Top speed: top_speed_0kg 4.41 m/s, top_speed_10kg 3.83 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.08 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.41 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| lat_+0.5mps | tracks vy | 0.256 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.064 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.62 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| lat_-0.5mps | tracks vy | 0.253 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.065 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.04 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.125 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.725 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.18 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.185 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.074 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.615 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.096 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.074 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.269 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.515 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.051 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.26 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.55 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.051 | 0.05 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.115 | 0.1 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.69 | 0.025 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.002 | 0.004 | 0.007 | 0.0416 | 0 | - | 0.030 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.002 | 0.024 | 0.059 | 0.0335 | 1 | - | 0.079 | 0.128 |
| onset_step_2mps | no | 2.16 | -0.00 | 0.00 | 0.031 | 0.046 | 0.017 | 0.0342 | 207 | 0.30 | 0.062 | 0.175 |
| fwd_1mps | no | 1.13 | -0.00 | 0.00 | 0.026 | 0.013 | 0.042 | 0.0416 | 84 | 0.23 | 0.028 | 0.198 |
| fwd_2mps | no | 2.16 | -0.00 | 0.01 | 0.031 | 0.046 | 0.020 | 0.0400 | 207 | 0.30 | 0.042 | 0.195 |
| fwd_3mps | no | 3.04 | 0.00 | -0.00 | 0.014 | 0.046 | 0.120 | 0.0326 | 348 | 0.35 | 0.048 | 0.159 |
| fwd_4mps | no | 4.18 | -0.01 | 0.00 | 0.019 | 0.052 | 0.134 | 0.0302 | 482 | 0.36 | 0.032 | 0.130 |
| fwd_5mps | no | 4.96 | -0.02 | 0.00 | 0.029 | 0.055 | 0.223 | 0.0316 | 691 | 0.43 | 0.042 | 0.140 |
| top_speed_0kg | no | 4.39 | 0.00 | 0.00 | 0.011 | 0.050 | 0.178 | 0.0279 | 488 | 0.50 | 0.039 | 0.112 |
| top_speed_10kg | no | 3.77 | -0.00 | 0.00 | 0.025 | 0.073 | 0.134 | 0.0304 | 441 | 0.36 | 0.033 | 0.130 |
| lat_+0.5mps | no | 0.06 | 0.37 | 0.03 | 0.019 | 0.009 | 0.174 | 0.0348 | 59 | 0.48 | 0.043 | 0.164 |
| lat_-0.5mps | no | 0.07 | -0.37 | -0.03 | 0.019 | 0.007 | 0.182 | 0.0348 | 60 | 0.49 | 0.042 | 0.164 |
| lat_+1mps | no | 0.07 | 0.83 | 0.01 | 0.013 | 0.013 | 0.188 | 0.0326 | 120 | 0.45 | 0.044 | 0.159 |
| yaw_+1_mu0.4 | no | 0.10 | 0.04 | 1.01 | 0.027 | 0.020 | 0.146 | 0.0392 | 57 | - | 0.028 | 0.193 |
| yaw_+1_mu1 | no | 0.07 | 0.02 | 0.99 | 0.030 | 0.017 | 0.195 | 0.0320 | 74 | - | 0.028 | 0.169 |
| yaw_+1_mu1.6 | no | 0.05 | 0.01 | 0.96 | 0.032 | 0.019 | 0.269 | 0.0301 | 87 | - | 0.028 | 0.164 |
| yaw_-1_mu1.6 | no | 0.05 | -0.01 | -0.97 | 0.032 | 0.017 | 0.260 | 0.0306 | 86 | - | 0.028 | 0.165 |
| turn_3mps_0.8 | no | 2.93 | 0.00 | 0.65 | 0.025 | 0.115 | 0.152 | 0.0299 | 388 | 0.41 | 0.062 | 0.151 |
| push_moving_1mps | no | 1.13 | 0.00 | 0.00 | 0.027 | 0.040 | 0.072 | 0.0357 | 86 | 0.23 | 0.070 | 0.131 |
| push_moving_3mps | no | 3.08 | 0.01 | -0.01 | 0.016 | 0.054 | 0.159 | 0.0272 | 353 | 0.35 | 0.067 | 0.088 |
| push_moving_5mps | no | 4.84 | 0.07 | 0.01 | 0.033 | 0.064 | 0.247 | 0.0307 | 677 | 0.43 | 0.073 | 0.111 |
| rough10cm_2mps | no | 2.11 | 0.01 | -0.02 | 0.027 | 0.053 | 0.070 | 0.0369 | 253 | 0.37 | 0.055 | 0.150 |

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
