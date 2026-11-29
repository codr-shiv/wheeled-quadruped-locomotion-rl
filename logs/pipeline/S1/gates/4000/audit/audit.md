# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S1/gates/4000/export/final.pt`

**Gate: FAIL**, 278/307 checks pass. Top speed: top_speed_0kg 4.45 m/s, top_speed_10kg 4.26 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0267 | 0.025 |
| top_speed_0kg | top speed >= 5 m/s | 4.45 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_-0.5mps | tracks vy | 0.203 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.09 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.09 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.72 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.2 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.175 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.052 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.63 | 0.025 |
| yaw_+1_mu1 | hips near 0 | 0.239 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.495 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.056 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.24 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.465 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.067 | 0.05 |
| yaw_+1_mu1.6 | no drift on idle axis vy | 0.066 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.252 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.5 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.065 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.585 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | no large contact forces: violation fraction | 0.055 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.795 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.271 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | 0.00 | 0.004 | 0.001 | 0.006 | 0.0416 | 0 | - | 0.024 | 0.198 |
| stand_push_corner10kg | no | 0.03 | 0.00 | 0.00 | 0.003 | 0.031 | 0.048 | 0.0347 | 3 | - | 0.073 | 0.130 |
| onset_step_2mps | no | 2.10 | 0.00 | -0.01 | 0.021 | 0.025 | 0.053 | 0.0381 | 200 | 0.30 | 0.055 | 0.187 |
| fwd_1mps | no | 1.02 | 0.00 | -0.00 | 0.019 | 0.032 | 0.013 | 0.0416 | 72 | 0.22 | 0.033 | 0.197 |
| fwd_2mps | no | 2.10 | 0.00 | -0.01 | 0.021 | 0.025 | 0.053 | 0.0413 | 200 | 0.29 | 0.039 | 0.188 |
| fwd_3mps | no | 3.00 | 0.00 | -0.00 | 0.001 | 0.029 | 0.140 | 0.0341 | 347 | 0.36 | 0.038 | 0.155 |
| fwd_4mps | no | 3.88 | 0.01 | -0.00 | 0.006 | 0.037 | 0.128 | 0.0341 | 468 | 0.37 | 0.036 | 0.155 |
| fwd_5mps | no | 4.26 | 0.00 | -0.01 | 0.010 | 0.029 | 0.142 | 0.0318 | 556 | 0.40 | 0.024 | 0.143 |
| top_speed_0kg | no | 4.45 | 0.00 | -0.00 | 0.026 | 0.020 | 0.181 | 0.0322 | 509 | 0.51 | 0.034 | 0.138 |
| top_speed_10kg | no | 4.26 | 0.00 | -0.01 | 0.010 | 0.029 | 0.142 | 0.0341 | 556 | 0.40 | 0.036 | 0.154 |
| lat_+0.5mps | no | -0.01 | 0.41 | 0.00 | 0.011 | 0.019 | 0.126 | 0.0349 | 64 | 0.48 | 0.030 | 0.169 |
| lat_-0.5mps | no | -0.01 | -0.40 | -0.00 | 0.011 | 0.021 | 0.124 | 0.0348 | 64 | 0.49 | 0.030 | 0.170 |
| lat_+1mps | no | -0.05 | 0.86 | -0.02 | 0.007 | 0.049 | 0.171 | 0.0334 | 146 | 0.53 | 0.030 | 0.170 |
| yaw_+1_mu0.4 | no | 0.02 | 0.01 | 0.94 | 0.019 | 0.018 | 0.119 | 0.0361 | 54 | - | 0.024 | 0.167 |
| yaw_+1_mu1 | no | 0.05 | -0.06 | 0.86 | 0.019 | 0.030 | 0.239 | 0.0350 | 53 | - | 0.024 | 0.147 |
| yaw_+1_mu1.6 | no | 0.07 | -0.07 | 0.84 | 0.020 | 0.031 | 0.240 | 0.0354 | 55 | - | 0.024 | 0.146 |
| yaw_-1_mu1.6 | no | 0.05 | 0.07 | -0.85 | 0.019 | 0.034 | 0.252 | 0.0354 | 53 | - | 0.024 | 0.147 |
| turn_3mps_0.8 | no | 2.98 | 0.04 | 0.58 | 0.004 | 0.040 | 0.171 | 0.0324 | 397 | 0.41 | 0.037 | 0.166 |
| push_moving_1mps | no | 1.04 | -0.00 | -0.00 | 0.019 | 0.077 | 0.103 | 0.0330 | 76 | 0.23 | 0.064 | 0.121 |
| push_moving_3mps | no | 3.02 | 0.01 | -0.03 | 0.001 | 0.067 | 0.201 | 0.0219 | 350 | 0.36 | 0.079 | 0.093 |
| push_moving_5mps | no | 4.39 | 0.05 | -0.00 | 0.016 | 0.079 | 0.186 | 0.0330 | 597 | 0.42 | 0.095 | 0.112 |
| rough10cm_2mps | no | 2.07 | 0.00 | -0.03 | 0.019 | 0.067 | 0.099 | 0.0349 | 237 | 0.35 | 0.055 | 0.151 |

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
