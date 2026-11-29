# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/1500/export/final.pt`

**Gate: FAIL**, 262/307 checks pass. Top speed: top_speed_0kg 3.85 m/s, top_speed_10kg 3.50 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.3 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.85 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.7 | 0.025 |
| lat_+0.5mps | tracks vy | 0.523 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.09 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| lat_-0.5mps | tracks vy | 0.517 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.075 | 0.05 |
| lat_+1mps | hips near 0 | 0.207 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.205 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.08 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.98 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.29 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.23 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.128 | 0.05 |
| yaw_+1_mu0.4 | level body (tilt RMS) | 0.116 | 0.1 |
| yaw_+1_mu0.4 | hips near 0 | 0.386 | 0.2 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.13 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.27 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.545 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.066 | 0.05 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.065 | 0.05 |
| yaw_+1_mu1.6 | self-clearance gap | 0.002 | 0.02 |
| yaw_+1_mu1.6 | height near stance | 0.0774 | 0.05 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.269 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.839 | 0.2 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.715 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.892 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.355 | 0.05 |
| yaw_-1_mu1.6 | no self-contact | 116 | 0 |
| yaw_-1_mu1.6 | self-clearance gap | -0.0004 | 0.02 |
| yaw_-1_mu1.6 | height near stance | 0.0795 | 0.05 |
| yaw_-1_mu1.6 | level body (tilt RMS) | 0.246 | 0.1 |
| yaw_-1_mu1.6 | hips near 0 | 0.84 | 0.2 |
| yaw_-1_mu1.6 | torque <= 75% available (derating): violation fraction | 1.0 | 0.025 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.1 | 0.025 |
| yaw_-1_mu1.6 | tracks wz | 0.807 | 0.2 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.302 | 0.05 |
| turn_3mps_0.8 | hips near 0 | 0.313 | 0.2 |
| turn_3mps_0.8 | joint speed <= 75% no-load: violation fraction | 0.04 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.385 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.515 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.248 | 0.2 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.052 | 0.05 |
| push_moving_5mps | recovers from 250 N push | 3.1 | 2.0 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.02 | 0.00 | -0.00 | 0.006 | 0.001 | 0.017 | 0.0416 | 1 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.02 | 0.00 | 0.00 | 0.006 | 0.059 | 0.087 | 0.0309 | 2 | - | 0.082 | 0.120 |
| onset_step_2mps | no | 2.16 | -0.00 | -0.00 | 0.016 | 0.060 | 0.156 | 0.0362 | 211 | 0.30 | 0.059 | 0.186 |
| fwd_1mps | no | 1.18 | 0.00 | -0.00 | 0.012 | 0.037 | 0.138 | 0.0416 | 89 | 0.23 | 0.024 | 0.198 |
| fwd_2mps | no | 2.17 | -0.00 | -0.00 | 0.017 | 0.062 | 0.157 | 0.0416 | 211 | 0.30 | 0.024 | 0.198 |
| fwd_3mps | no | 3.02 | 0.00 | -0.01 | 0.024 | 0.052 | 0.063 | 0.0416 | 347 | 0.36 | 0.024 | 0.198 |
| fwd_4mps | no | 3.50 | 0.01 | -0.01 | 0.034 | 0.022 | 0.095 | 0.0397 | 388 | 0.34 | 0.050 | 0.176 |
| fwd_5mps | no | 3.50 | 0.00 | -0.01 | 0.034 | 0.022 | 0.095 | 0.0395 | 388 | 0.34 | 0.051 | 0.176 |
| top_speed_0kg | no | 3.84 | -0.00 | 0.01 | 0.003 | 0.020 | 0.133 | 0.0369 | 415 | 0.48 | 0.042 | 0.159 |
| top_speed_10kg | no | 3.50 | 0.01 | -0.01 | 0.034 | 0.022 | 0.095 | 0.0397 | 388 | 0.34 | 0.050 | 0.176 |
| lat_+0.5mps | no | -0.09 | 0.24 | -0.03 | 0.018 | 0.010 | 0.193 | 0.0310 | 41 | 0.50 | 0.060 | 0.137 |
| lat_-0.5mps | no | -0.07 | -0.24 | 0.01 | 0.018 | 0.013 | 0.196 | 0.0309 | 43 | 0.52 | 0.060 | 0.137 |
| lat_+1mps | no | -0.13 | 0.82 | -0.01 | 0.014 | 0.051 | 0.207 | 0.0315 | 147 | 0.55 | 0.056 | 0.149 |
| yaw_+1_mu0.4 | no | -0.04 | -0.02 | 1.04 | 0.024 | 0.116 | 0.386 | 0.0276 | 98 | - | 0.055 | 0.137 |
| yaw_+1_mu1 | no | 0.07 | -0.07 | 0.87 | 0.021 | 0.069 | 0.270 | 0.0283 | 84 | - | 0.049 | 0.145 |
| yaw_+1_mu1.6 | no | 0.36 | 0.01 | 0.11 | 0.077 | 0.269 | 0.839 | 0.0020 | 35 | 0.30 | 0.068 | 0.135 |
| yaw_-1_mu1.6 | no | 0.30 | -0.02 | -0.19 | 0.080 | 0.246 | 0.840 | -0.0004 | 53 | 0.53 | 0.080 | 0.117 |
| turn_3mps_0.8 | no | 3.03 | 0.05 | 0.60 | 0.037 | 0.049 | 0.313 | 0.0285 | 387 | 0.40 | 0.064 | 0.147 |
| push_moving_1mps | no | 1.15 | 0.00 | 0.01 | 0.012 | 0.074 | 0.128 | 0.0366 | 87 | 0.23 | 0.080 | 0.132 |
| push_moving_3mps | no | 3.05 | -0.02 | 0.04 | 0.028 | 0.096 | 0.107 | 0.0346 | 352 | 0.36 | 0.059 | 0.131 |
| push_moving_5mps | no | 3.41 | 0.00 | 0.02 | 0.037 | 0.109 | 0.169 | 0.0313 | 388 | 0.35 | 0.070 | 0.103 |
| rough10cm_2mps | no | 2.04 | -0.03 | 0.01 | 0.011 | 0.088 | 0.157 | 0.0379 | 268 | 0.41 | 0.054 | 0.173 |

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
