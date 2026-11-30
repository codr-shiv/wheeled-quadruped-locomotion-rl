# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/500/export/final.pt`

**Gate: FAIL**, 258/307 checks pass. Top speed: top_speed_0kg 2.96 m/s, top_speed_10kg 2.90 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_4mps | reaches the commanded speed (justifies leg use) | 0.274 | 0.2 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.419 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 2.96 | 5.0 |
| lat_+0.5mps | tracks vy | 0.998 | 0.2 |
| lat_-0.5mps | tracks vy | 0.997 | 0.2 |
| lat_+1mps | hips near 0 | 0.319 | 0.2 |
| lat_+1mps | front wheels not behind hips | 0.051 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.075 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.045 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.9 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.225 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.15 | 0.025 |
| lat_+1mps | tracks vy | 0.302 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.106 | 0.05 |
| yaw_+1_mu0.4 | height near stance | 0.0834 | 0.05 |
| yaw_+1_mu0.4 | level body (tilt RMS) | 0.277 | 0.1 |
| yaw_+1_mu0.4 | hips near 0 | 0.84 | 0.2 |
| yaw_+1_mu0.4 | torque <= 75% available (derating): violation fraction | 1.0 | 0.025 |
| yaw_+1_mu0.4 | tracks wz | 0.595 | 0.2 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.222 | 0.05 |
| yaw_+1_mu1 | height near stance | 0.0682 | 0.05 |
| yaw_+1_mu1 | no large height changes | 0.0212 | 0.018 |
| yaw_+1_mu1 | level body (tilt RMS) | 0.263 | 0.1 |
| yaw_+1_mu1 | hips near 0 | 0.839 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.068 | 0.05 |
| yaw_+1_mu1 | torque <= 75% available (derating): violation fraction | 0.785 | 0.025 |
| yaw_+1_mu1 | tracks wz | 0.651 | 0.2 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.555 | 0.05 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.053 | 0.05 |
| yaw_+1_mu1.6 | no large height changes | 0.0202 | 0.018 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.195 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.838 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.071 | 0.05 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.465 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.706 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.51 | 0.05 |
| yaw_-1_mu1.6 | height near stance | 0.0602 | 0.05 |
| yaw_-1_mu1.6 | no large height changes | 0.0236 | 0.018 |
| yaw_-1_mu1.6 | level body (tilt RMS) | 0.245 | 0.1 |
| yaw_-1_mu1.6 | hips near 0 | 0.839 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.065 | 0.05 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.675 | 0.025 |
| yaw_-1_mu1.6 | tracks wz | 0.678 | 0.2 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.509 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.055 | 0.05 |
| turn_3mps_0.8 | self-clearance gap | 0.0171 | 0.02 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.103 | 0.1 |
| turn_3mps_0.8 | hips near 0 | 0.402 | 0.2 |
| turn_3mps_0.8 | tracks wz | 0.893 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.02 | -0.00 | 0.00 | 0.007 | 0.025 | 0.019 | 0.0416 | 1 | - | 0.025 | 0.198 |
| stand_push_corner10kg | no | 0.05 | 0.00 | 0.00 | 0.005 | 0.062 | 0.111 | 0.0321 | 4 | - | 0.080 | 0.119 |
| onset_step_2mps | no | 2.33 | 0.00 | -0.00 | 0.018 | 0.026 | 0.076 | 0.0416 | 232 | 0.31 | 0.071 | 0.185 |
| fwd_1mps | no | 1.11 | -0.00 | 0.02 | 0.011 | 0.021 | 0.099 | 0.0416 | 80 | 0.22 | 0.026 | 0.198 |
| fwd_2mps | no | 2.33 | 0.00 | -0.00 | 0.018 | 0.026 | 0.075 | 0.0416 | 231 | 0.31 | 0.024 | 0.198 |
| fwd_3mps | no | 2.90 | 0.00 | -0.01 | 0.024 | 0.052 | 0.113 | 0.0416 | 327 | 0.35 | 0.024 | 0.198 |
| fwd_4mps | no | 2.90 | 0.00 | -0.01 | 0.024 | 0.052 | 0.113 | 0.0416 | 327 | 0.35 | 0.024 | 0.198 |
| fwd_5mps | no | 2.90 | 0.00 | -0.01 | 0.024 | 0.052 | 0.113 | 0.0416 | 327 | 0.35 | 0.024 | 0.198 |
| top_speed_0kg | no | 2.95 | -0.00 | 0.00 | 0.003 | 0.057 | 0.044 | 0.0416 | 301 | 0.45 | 0.015 | 0.198 |
| top_speed_10kg | no | 2.90 | 0.00 | -0.01 | 0.024 | 0.052 | 0.113 | 0.0416 | 327 | 0.35 | 0.024 | 0.198 |
| lat_+0.5mps | no | -0.01 | 0.00 | -0.00 | 0.011 | 0.028 | 0.101 | 0.0365 | 3 | - | 0.045 | 0.167 |
| lat_-0.5mps | no | -0.01 | -0.00 | 0.00 | 0.011 | 0.029 | 0.100 | 0.0367 | 2 | - | 0.045 | 0.167 |
| lat_+1mps | no | 0.11 | 0.70 | 0.03 | 0.020 | 0.044 | 0.319 | 0.0242 | 117 | 0.51 | 0.054 | 0.159 |
| yaw_+1_mu0.4 | no | -0.22 | -0.05 | 0.41 | 0.083 | 0.277 | 0.840 | 0.0319 | 64 | 0.87 | 0.106 | 0.078 |
| yaw_+1_mu1 | no | -0.55 | -0.05 | 0.35 | 0.068 | 0.263 | 0.839 | 0.0271 | 63 | 0.35 | 0.109 | 0.065 |
| yaw_+1_mu1.6 | no | -0.51 | -0.05 | 0.29 | 0.045 | 0.195 | 0.838 | 0.0266 | 53 | 0.32 | 0.110 | 0.063 |
| yaw_-1_mu1.6 | no | -0.51 | 0.06 | -0.32 | 0.060 | 0.245 | 0.839 | 0.0241 | 60 | 0.36 | 0.114 | 0.053 |
| turn_3mps_0.8 | no | 2.91 | -0.03 | 0.09 | 0.039 | 0.103 | 0.402 | 0.0171 | 331 | 0.35 | 0.040 | 0.180 |
| push_moving_1mps | no | 1.12 | -0.00 | 0.01 | 0.011 | 0.065 | 0.148 | 0.0375 | 83 | 0.23 | 0.076 | 0.134 |
| push_moving_3mps | no | 2.90 | -0.02 | 0.04 | 0.025 | 0.040 | 0.141 | 0.0366 | 329 | 0.35 | 0.053 | 0.149 |
| push_moving_5mps | no | 2.90 | -0.02 | 0.04 | 0.025 | 0.040 | 0.139 | 0.0365 | 328 | 0.35 | 0.053 | 0.149 |
| rough10cm_2mps | no | 2.20 | -0.01 | 0.03 | 0.015 | 0.057 | 0.136 | 0.0387 | 279 | 0.39 | 0.053 | 0.165 |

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
