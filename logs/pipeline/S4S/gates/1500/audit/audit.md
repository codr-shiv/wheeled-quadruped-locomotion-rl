# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4S/gates/1500/export/final.pt`

**Gate: FAIL**, 263/288 checks pass. Top speed: top_speed_0kg 4.36 m/s, top_speed_10kg 4.30 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| top_speed_0kg | top speed >= 5 m/s | 4.36 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.735 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| lat_+0.5mps | tracks vy | 0.217 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.73 | 0.025 |
| lat_-0.5mps | tracks vy | 0.233 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.05 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.18 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.805 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.225 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.175 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.69 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.06 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.2 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.78 | 0.025 |
| yaw_+1_mu1.6 | self-clearance gap | 0.0174 | 0.02 |
| yaw_+1_mu1.6 | hips near 0 | 0.363 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.59 | 0.025 |
| yaw_-1_mu1.6 | self-clearance gap | 0.0192 | 0.02 |
| yaw_-1_mu1.6 | hips near 0 | 0.42 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.545 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.555 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.299 | 0.2 |

## Scenario errors

- stand_10kg: ValueError: ParseXML: empty file '/home/team8914/interiit/xterra_high_speed_challenge/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml'

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_push_corner10kg | no | 0.09 | 0.00 | 0.00 | 0.002 | 0.025 | 0.053 | 0.0353 | 6 | - | 0.070 | 0.129 |
| onset_step_2mps | no | 2.06 | -0.00 | 0.01 | 0.029 | 0.020 | 0.113 | 0.0375 | 193 | 0.29 | 0.039 | 0.193 |
| fwd_1mps | no | 1.06 | -0.00 | 0.00 | 0.024 | 0.003 | 0.088 | 0.0416 | 76 | 0.22 | 0.025 | 0.198 |
| fwd_2mps | no | 2.06 | -0.00 | 0.01 | 0.029 | 0.020 | 0.113 | 0.0413 | 193 | 0.29 | 0.038 | 0.198 |
| fwd_3mps | no | 3.02 | 0.01 | -0.03 | 0.016 | 0.025 | 0.070 | 0.0377 | 348 | 0.36 | 0.061 | 0.190 |
| fwd_4mps | no | 4.09 | -0.01 | 0.01 | 0.023 | 0.036 | 0.055 | 0.0364 | 456 | 0.35 | 0.037 | 0.166 |
| fwd_5mps | no | 4.29 | -0.01 | 0.00 | 0.024 | 0.039 | 0.062 | 0.0362 | 483 | 0.35 | 0.035 | 0.166 |
| top_speed_0kg | no | 4.35 | -0.01 | 0.00 | 0.009 | 0.023 | 0.097 | 0.0339 | 434 | 0.44 | 0.049 | 0.155 |
| top_speed_10kg | no | 4.29 | -0.02 | 0.01 | 0.024 | 0.039 | 0.062 | 0.0365 | 485 | 0.35 | 0.037 | 0.164 |
| lat_+0.5mps | no | 0.01 | 0.39 | -0.00 | 0.018 | 0.019 | 0.170 | 0.0353 | 66 | 0.52 | 0.039 | 0.172 |
| lat_-0.5mps | no | 0.01 | -0.38 | 0.00 | 0.018 | 0.020 | 0.165 | 0.0355 | 65 | 0.52 | 0.040 | 0.173 |
| lat_+1mps | no | 0.01 | 0.83 | -0.00 | 0.011 | 0.006 | 0.158 | 0.0326 | 127 | 0.47 | 0.046 | 0.161 |
| yaw_+1_mu0.4 | no | 0.06 | 0.02 | 1.01 | 0.026 | 0.018 | 0.143 | 0.0403 | 57 | - | 0.025 | 0.187 |
| yaw_+1_mu1 | no | 0.04 | -0.02 | 0.97 | 0.029 | 0.015 | 0.200 | 0.0349 | 69 | - | 0.025 | 0.173 |
| yaw_+1_mu1.6 | no | 0.02 | 0.03 | 0.88 | 0.033 | 0.038 | 0.363 | 0.0174 | 87 | - | 0.029 | 0.144 |
| yaw_-1_mu1.6 | no | 0.04 | -0.02 | -0.91 | 0.035 | 0.045 | 0.420 | 0.0192 | 94 | - | 0.029 | 0.147 |
| turn_3mps_0.8 | no | 2.94 | -0.02 | 0.56 | 0.023 | 0.065 | 0.139 | 0.0329 | 372 | 0.39 | 0.060 | 0.167 |
| push_moving_1mps | no | 1.07 | -0.00 | 0.01 | 0.025 | 0.046 | 0.100 | 0.0353 | 79 | 0.23 | 0.067 | 0.132 |
| push_moving_3mps | no | 2.84 | 0.00 | -0.01 | 0.030 | 0.057 | 0.122 | 0.0345 | 315 | 0.34 | 0.073 | 0.121 |
| push_moving_5mps | no | 4.24 | 0.03 | -0.02 | 0.027 | 0.037 | 0.085 | 0.0342 | 509 | 0.37 | 0.070 | 0.127 |
| rough10cm_2mps | no | 2.02 | 0.03 | -0.03 | 0.027 | 0.042 | 0.114 | 0.0381 | 232 | 0.36 | 0.051 | 0.162 |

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
