# Deployability audit: `~/xterra_high_speed_challenge/logs/convergence/C75/eval/C75_m1000/export/final.pt`

**Gate: FAIL**, 273/307 checks pass. Top speed: top_speed_0kg 6.83 m/s, top_speed_10kg 6.34 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (accel) | 0.0541 | 0.025 |
| fwd_3mps | height near stance | 0.0505 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.835 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.655 | 0.025 |
| fwd_4mps | height near stance | 0.0549 | 0.05 |
| fwd_5mps | height near stance | 0.0722 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.645 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.665 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.125 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.755 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.095 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.105 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.44 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.074 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.266 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.051 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.335 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.065 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.266 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.059 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.38 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.063 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.259 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.056 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.31 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.052 | 0.05 |
| turn_3mps_0.8 | self-clearance gap | 0.0162 | 0.02 |
| turn_3mps_0.8 | front wheels not behind hips | 0.136 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.745 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.234 | 0.2 |
| push_moving_5mps | height near stance | 0.0772 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.003 | 0.000 | 0.010 | 0.0416 | 0 | - | 0.032 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.001 | 0.029 | 0.056 | 0.0340 | 1 | - | 0.074 | 0.131 |
| onset_step_2mps | no | 2.07 | -0.00 | 0.00 | 0.039 | 0.041 | 0.126 | 0.0390 | 195 | 0.29 | 0.052 | 0.192 |
| fwd_1mps | no | 1.00 | -0.00 | -0.00 | 0.036 | 0.001 | 0.098 | 0.0416 | 71 | 0.22 | 0.031 | 0.198 |
| fwd_2mps | no | 2.07 | -0.00 | -0.00 | 0.039 | 0.041 | 0.125 | 0.0416 | 195 | 0.29 | 0.031 | 0.198 |
| fwd_3mps | no | 3.17 | -0.00 | 0.00 | 0.051 | 0.047 | 0.091 | 0.0355 | 338 | 0.33 | 0.031 | 0.172 |
| fwd_4mps | no | 4.62 | 0.02 | -0.00 | 0.055 | 0.042 | 0.135 | 0.0348 | 547 | 0.37 | 0.037 | 0.164 |
| fwd_5mps | no | 5.34 | -0.00 | -0.00 | 0.072 | 0.020 | 0.127 | 0.0345 | 688 | 0.40 | 0.070 | 0.165 |
| top_speed_0kg | no | 6.63 | -0.01 | 0.00 | 0.035 | 0.029 | 0.104 | 0.0313 | 706 | 0.47 | 0.074 | 0.145 |
| top_speed_10kg | no | 5.71 | 0.00 | -0.00 | 0.091 | 0.023 | 0.121 | 0.0349 | 719 | 0.39 | 0.098 | 0.167 |
| lat_+0.5mps | no | 0.01 | 0.41 | 0.00 | 0.024 | 0.024 | 0.146 | 0.0349 | 61 | 0.46 | 0.040 | 0.166 |
| lat_-0.5mps | no | 0.01 | -0.41 | -0.00 | 0.025 | 0.024 | 0.151 | 0.0349 | 61 | 0.47 | 0.040 | 0.166 |
| lat_+1mps | no | 0.04 | 0.82 | -0.00 | 0.020 | 0.013 | 0.189 | 0.0323 | 130 | 0.49 | 0.053 | 0.153 |
| yaw_+1_mu0.4 | no | 0.07 | 0.01 | 1.04 | 0.032 | 0.017 | 0.176 | 0.0401 | 62 | - | 0.031 | 0.195 |
| yaw_+1_mu1 | no | 0.07 | -0.03 | 0.98 | 0.035 | 0.026 | 0.266 | 0.0309 | 80 | - | 0.043 | 0.161 |
| yaw_+1_mu1.6 | no | 0.06 | -0.03 | 0.95 | 0.036 | 0.029 | 0.266 | 0.0290 | 83 | - | 0.050 | 0.154 |
| yaw_-1_mu1.6 | no | 0.05 | 0.05 | -0.93 | 0.037 | 0.024 | 0.259 | 0.0287 | 81 | - | 0.048 | 0.154 |
| turn_3mps_0.8 | no | 2.93 | 0.04 | 0.61 | 0.039 | 0.091 | 0.164 | 0.0162 | 346 | 0.37 | 0.048 | 0.119 |
| push_moving_1mps | no | 1.06 | 0.00 | -0.00 | 0.035 | 0.061 | 0.120 | 0.0371 | 79 | 0.23 | 0.076 | 0.139 |
| push_moving_3mps | no | 3.15 | 0.01 | -0.00 | 0.049 | 0.046 | 0.120 | 0.0280 | 333 | 0.33 | 0.063 | 0.119 |
| push_moving_5mps | no | 5.11 | 0.03 | 0.01 | 0.077 | 0.066 | 0.145 | 0.0335 | 675 | 0.41 | 0.112 | 0.140 |
| rough10cm_2mps | no | 2.02 | 0.01 | 0.00 | 0.037 | 0.050 | 0.152 | 0.0389 | 220 | 0.34 | 0.056 | 0.176 |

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
