# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/2500/export/final.pt`

**Gate: FAIL**, 263/288 checks pass. Top speed: top_speed_0kg 4.28 m/s, top_speed_10kg 3.29 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | smooth targets (rate): violation fraction | 0.07 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.28 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| lat_+0.5mps | tracks vy | 0.261 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.079 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.66 | 0.025 |
| lat_-0.5mps | tracks vy | 0.246 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.083 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.18 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.8 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.14 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.18 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.091 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.65 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.077 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.72 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.073 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.275 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.525 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.283 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.104 | 0.1 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.525 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.62 | 0.025 |

## Scenario errors

- stand_10kg: ValueError: ParseXML: empty file '/home/team8914/interiit/xterra_high_speed_challenge/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml'

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.001 | 0.023 | 0.055 | 0.0337 | 1 | - | 0.079 | 0.127 |
| onset_step_2mps | no | 2.11 | -0.00 | -0.01 | 0.030 | 0.049 | 0.026 | 0.0349 | 201 | 0.29 | 0.059 | 0.177 |
| fwd_1mps | no | 1.13 | 0.00 | -0.00 | 0.026 | 0.025 | 0.052 | 0.0416 | 84 | 0.23 | 0.030 | 0.198 |
| fwd_2mps | no | 2.11 | 0.00 | -0.00 | 0.030 | 0.049 | 0.027 | 0.0405 | 201 | 0.29 | 0.050 | 0.198 |
| fwd_3mps | no | 3.07 | 0.01 | -0.04 | 0.013 | 0.048 | 0.143 | 0.0332 | 352 | 0.36 | 0.054 | 0.166 |
| fwd_4mps | no | 4.09 | 0.04 | -0.01 | 0.015 | 0.052 | 0.121 | 0.0303 | 474 | 0.36 | 0.032 | 0.135 |
| fwd_5mps | no | 4.85 | 0.05 | -0.02 | 0.021 | 0.054 | 0.190 | 0.0323 | 630 | 0.40 | 0.037 | 0.148 |
| top_speed_0kg | no | 4.26 | 0.06 | -0.01 | 0.011 | 0.052 | 0.161 | 0.0305 | 483 | 0.50 | 0.033 | 0.124 |
| top_speed_10kg | no | 3.22 | 0.01 | -0.01 | 0.029 | 0.088 | 0.117 | 0.0309 | 351 | 0.34 | 0.039 | 0.138 |
| lat_+0.5mps | no | 0.08 | 0.37 | 0.02 | 0.017 | 0.016 | 0.138 | 0.0352 | 56 | 0.46 | 0.038 | 0.165 |
| lat_-0.5mps | no | 0.08 | -0.38 | -0.02 | 0.017 | 0.020 | 0.137 | 0.0357 | 55 | 0.44 | 0.040 | 0.164 |
| lat_+1mps | no | 0.09 | 0.84 | 0.01 | 0.012 | 0.014 | 0.166 | 0.0332 | 126 | 0.46 | 0.048 | 0.156 |
| yaw_+1_mu0.4 | no | 0.08 | 0.03 | 1.03 | 0.027 | 0.021 | 0.144 | 0.0394 | 62 | - | 0.030 | 0.189 |
| yaw_+1_mu1 | no | 0.07 | 0.01 | 1.01 | 0.029 | 0.015 | 0.198 | 0.0315 | 75 | - | 0.030 | 0.164 |
| yaw_+1_mu1.6 | no | 0.04 | -0.01 | 0.98 | 0.030 | 0.022 | 0.275 | 0.0296 | 86 | - | 0.035 | 0.157 |
| yaw_-1_mu1.6 | no | 0.05 | 0.01 | -0.98 | 0.031 | 0.022 | 0.283 | 0.0298 | 86 | - | 0.036 | 0.157 |
| turn_3mps_0.8 | no | 2.89 | -0.01 | 0.68 | 0.025 | 0.104 | 0.151 | 0.0292 | 387 | 0.41 | 0.070 | 0.143 |
| push_moving_1mps | no | 1.14 | 0.00 | -0.00 | 0.028 | 0.044 | 0.076 | 0.0361 | 86 | 0.23 | 0.068 | 0.133 |
| push_moving_3mps | no | 3.07 | 0.01 | -0.02 | 0.015 | 0.050 | 0.124 | 0.0302 | 354 | 0.36 | 0.063 | 0.100 |
| push_moving_5mps | no | 4.66 | 0.09 | -0.01 | 0.025 | 0.066 | 0.203 | 0.0312 | 633 | 0.42 | 0.074 | 0.111 |
| rough10cm_2mps | no | 2.07 | -0.01 | -0.03 | 0.027 | 0.052 | 0.064 | 0.0373 | 245 | 0.37 | 0.056 | 0.157 |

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
