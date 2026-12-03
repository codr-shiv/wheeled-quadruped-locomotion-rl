# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/speed6/eval_wheel34/wheel34_m300/export/final.pt`

**Gate: FAIL**, 259/288 checks pass. Top speed: top_speed_0kg 5.85 m/s, top_speed_10kg 4.08 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | front wheels not behind hips | 0.052 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.725 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.085 | 0.025 |
| fwd_3mps | no large contact forces: violation fraction | 0.075 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.935 | 0.025 |
| fwd_5mps | height near stance | 0.0663 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.625 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.65 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| lat_+1mps | hips near 0 | 0.215 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.05 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.14 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.105 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.335 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.233 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.38 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.238 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.45 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.257 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.415 | 0.025 |
| turn_3mps_0.8 | front wheels not behind hips | 0.104 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.815 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.09 | 0.025 |
| turn_3mps_0.8 | no large contact forces: violation fraction | 0.185 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.99 | 0.025 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.056 | 0.05 |
| push_moving_5mps | height near stance | 0.0691 | 0.05 |

## Scenario errors

- stand_10kg: ValueError: ParseXML: empty file '/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml'

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_push_corner10kg | no | -0.00 | 0.00 | 0.00 | 0.003 | 0.027 | 0.045 | 0.0346 | 1 | - | 0.077 | 0.132 |
| onset_step_2mps | no | 2.04 | 0.00 | -0.02 | 0.034 | 0.052 | 0.044 | 0.0377 | 349 | 0.53 | 0.034 | 0.188 |
| fwd_1mps | no | 1.09 | 0.00 | -0.01 | 0.031 | 0.015 | 0.061 | 0.0416 | 123 | 0.35 | 0.028 | 0.198 |
| fwd_2mps | no | 2.04 | -0.00 | -0.01 | 0.034 | 0.052 | 0.040 | 0.0403 | 349 | 0.53 | 0.028 | 0.197 |
| fwd_3mps | no | 3.28 | 0.01 | 0.01 | 0.039 | 0.061 | 0.060 | 0.0372 | 601 | 0.57 | 0.028 | 0.175 |
| fwd_4mps | no | 4.30 | 0.02 | -0.01 | 0.047 | 0.060 | 0.097 | 0.0362 | 767 | 0.55 | 0.029 | 0.170 |
| fwd_5mps | no | 4.92 | 0.02 | -0.00 | 0.066 | 0.040 | 0.133 | 0.0356 | 891 | 0.56 | 0.034 | 0.169 |
| top_speed_0kg | no | 5.58 | 0.03 | -0.01 | 0.039 | 0.021 | 0.145 | 0.0331 | 861 | 0.69 | 0.068 | 0.147 |
| top_speed_10kg | no | 3.93 | 0.03 | -0.01 | 0.083 | 0.031 | 0.102 | 0.0366 | 668 | 0.53 | 0.029 | 0.172 |
| lat_+0.5mps | no | 0.02 | 0.44 | 0.01 | 0.020 | 0.012 | 0.164 | 0.0338 | 70 | 0.49 | 0.048 | 0.153 |
| lat_-0.5mps | no | 0.01 | -0.44 | -0.01 | 0.020 | 0.013 | 0.161 | 0.0339 | 70 | 0.49 | 0.047 | 0.153 |
| lat_+1mps | no | -0.00 | 0.87 | 0.00 | 0.013 | 0.023 | 0.215 | 0.0341 | 136 | 0.49 | 0.039 | 0.170 |
| yaw_+1_mu0.4 | no | 0.05 | 0.02 | 1.00 | 0.028 | 0.014 | 0.158 | 0.0376 | 66 | - | 0.028 | 0.192 |
| yaw_+1_mu1 | no | 0.04 | -0.01 | 0.98 | 0.030 | 0.009 | 0.233 | 0.0309 | 83 | - | 0.028 | 0.159 |
| yaw_+1_mu1.6 | no | 0.04 | -0.00 | 0.98 | 0.032 | 0.012 | 0.238 | 0.0308 | 86 | - | 0.028 | 0.157 |
| yaw_-1_mu1.6 | no | 0.03 | 0.02 | -0.97 | 0.032 | 0.010 | 0.257 | 0.0307 | 88 | - | 0.028 | 0.156 |
| turn_3mps_0.8 | no | 3.03 | 0.06 | 0.66 | 0.033 | 0.092 | 0.122 | 0.0290 | 622 | 0.63 | 0.030 | 0.131 |
| push_moving_1mps | no | 1.11 | 0.00 | -0.01 | 0.033 | 0.045 | 0.070 | 0.0355 | 128 | 0.36 | 0.076 | 0.132 |
| push_moving_3mps | no | 3.31 | 0.04 | -0.03 | 0.040 | 0.055 | 0.092 | 0.0345 | 614 | 0.57 | 0.070 | 0.111 |
| push_moving_5mps | no | 4.62 | 0.04 | 0.01 | 0.069 | 0.064 | 0.153 | 0.0332 | 852 | 0.57 | 0.085 | 0.122 |
| rough10cm_2mps | no | 2.01 | -0.01 | -0.03 | 0.032 | 0.047 | 0.082 | 0.0385 | 399 | 0.62 | 0.054 | 0.160 |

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
