# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S3/gates/3500/export/final.pt`

**Gate: FAIL**, 282/301 checks pass. Top speed: top_speed_0kg 4.28 m/s, top_speed_10kg 4.23 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| top_speed_0kg | top speed >= 5 m/s | 4.28 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.785 | 0.025 |
| lat_+0.5mps | tracks vy | 0.26 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.79 | 0.025 |
| lat_-0.5mps | tracks vy | 0.254 | 0.2 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.065 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.825 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.155 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.16 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.214 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.575 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.228 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.55 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.465 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.203 | 0.2 |

## Scenario errors

- fwd_5mps: ValueError: ParseXML: empty file '/home/team8914/interiit/xterra_high_speed_challenge/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml'

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.003 | 0.001 | 0.010 | 0.0416 | 0 | - | 0.023 | 0.198 |
| stand_push_corner10kg | no | 0.02 | 0.00 | 0.00 | 0.002 | 0.026 | 0.044 | 0.0352 | 2 | - | 0.071 | 0.131 |
| onset_step_2mps | no | 2.12 | 0.00 | -0.01 | 0.033 | 0.012 | 0.113 | 0.0366 | 202 | 0.30 | 0.036 | 0.187 |
| fwd_1mps | no | 1.03 | 0.00 | -0.01 | 0.022 | 0.014 | 0.052 | 0.0416 | 73 | 0.22 | 0.023 | 0.198 |
| fwd_2mps | no | 2.12 | 0.00 | -0.01 | 0.033 | 0.012 | 0.113 | 0.0416 | 202 | 0.30 | 0.034 | 0.198 |
| fwd_3mps | no | 3.02 | -0.02 | 0.02 | 0.024 | 0.055 | 0.098 | 0.0371 | 348 | 0.36 | 0.045 | 0.179 |
| fwd_4mps | no | 4.06 | 0.04 | -0.00 | 0.020 | 0.021 | 0.106 | 0.0377 | 475 | 0.36 | 0.031 | 0.175 |
| top_speed_0kg | no | 4.28 | 0.03 | -0.01 | 0.013 | 0.018 | 0.157 | 0.0370 | 454 | 0.47 | 0.036 | 0.164 |
| top_speed_10kg | no | 4.22 | 0.03 | -0.00 | 0.020 | 0.022 | 0.114 | 0.0377 | 503 | 0.37 | 0.031 | 0.174 |
| lat_+0.5mps | no | -0.00 | 0.37 | -0.02 | 0.017 | 0.023 | 0.157 | 0.0346 | 59 | 0.50 | 0.045 | 0.166 |
| lat_-0.5mps | no | 0.00 | -0.37 | 0.01 | 0.017 | 0.023 | 0.158 | 0.0345 | 59 | 0.49 | 0.045 | 0.167 |
| lat_+1mps | no | 0.03 | 0.83 | -0.02 | 0.010 | 0.017 | 0.166 | 0.0341 | 117 | 0.44 | 0.044 | 0.171 |
| yaw_+1_mu0.4 | no | 0.00 | 0.00 | 0.99 | 0.024 | 0.036 | 0.119 | 0.0407 | 57 | - | 0.032 | 0.192 |
| yaw_+1_mu1 | no | 0.00 | -0.01 | 0.90 | 0.027 | 0.030 | 0.163 | 0.0338 | 73 | - | 0.030 | 0.169 |
| yaw_+1_mu1.6 | no | -0.01 | 0.01 | 0.89 | 0.029 | 0.028 | 0.214 | 0.0311 | 87 | - | 0.030 | 0.160 |
| yaw_-1_mu1.6 | no | -0.02 | -0.01 | -0.89 | 0.028 | 0.032 | 0.228 | 0.0312 | 87 | - | 0.031 | 0.158 |
| turn_3mps_0.8 | no | 2.93 | 0.01 | 0.64 | 0.022 | 0.031 | 0.196 | 0.0341 | 372 | 0.39 | 0.036 | 0.166 |
| push_moving_1mps | no | 1.04 | 0.00 | -0.01 | 0.022 | 0.047 | 0.081 | 0.0356 | 75 | 0.22 | 0.063 | 0.140 |
| push_moving_3mps | no | 3.02 | -0.02 | 0.02 | 0.026 | 0.033 | 0.138 | 0.0288 | 349 | 0.36 | 0.050 | 0.144 |
| push_moving_5mps | no | 4.13 | 0.06 | 0.02 | 0.025 | 0.065 | 0.142 | 0.0354 | 520 | 0.39 | 0.079 | 0.124 |
| rough10cm_2mps | no | 2.05 | -0.04 | 0.00 | 0.030 | 0.036 | 0.147 | 0.0397 | 249 | 0.38 | 0.062 | 0.176 |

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
