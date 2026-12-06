# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt`

**Gate: FAIL**, 268/307 checks pass. Top speed: top_speed_0kg 7.01 m/s, top_speed_10kg 5.53 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | height near stance | 0.0517 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.84 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.62 | 0.025 |
| fwd_4mps | height near stance | 0.064 | 0.05 |
| fwd_5mps | height near stance | 0.0788 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.565 | 0.025 |
| lat_+0.5mps | tracks vy | 0.25 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.595 | 0.025 |
| lat_-0.5mps | tracks vy | 0.242 | 0.2 |
| lat_+1mps | hips near 0 | 0.205 | 0.2 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.105 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.58 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.105 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.145 | 0.025 |
| lat_+1mps | tracks vy | 0.204 | 0.2 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.435 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.104 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.266 | 0.2 |
| yaw_+1_mu1 | front wheels not behind hips | 0.058 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.3 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.065 | 0.05 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.051 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.232 | 0.2 |
| yaw_+1_mu1.6 | front wheels not behind hips | 0.065 | 0.05 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.36 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.073 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.252 | 0.2 |
| yaw_-1_mu1.6 | front wheels not behind hips | 0.053 | 0.05 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.325 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.069 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.055 | 0.05 |
| turn_3mps_0.8 | hips near 0 | 0.206 | 0.2 |
| turn_3mps_0.8 | front wheels not behind hips | 0.113 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.665 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.675 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.244 | 0.2 |
| push_moving_3mps | height near stance | 0.0511 | 0.05 |
| push_moving_5mps | height near stance | 0.0855 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | -0.00 | 0.003 | 0.003 | 0.008 | 0.0416 | 0 | - | 0.031 | 0.198 |
| stand_push_corner10kg | no | 0.00 | 0.00 | 0.00 | 0.001 | 0.028 | 0.053 | 0.0342 | 1 | - | 0.075 | 0.130 |
| onset_step_2mps | no | 2.07 | 0.00 | 0.00 | 0.035 | 0.042 | 0.110 | 0.0399 | 196 | 0.29 | 0.054 | 0.193 |
| fwd_1mps | no | 1.04 | -0.00 | 0.00 | 0.033 | 0.008 | 0.085 | 0.0416 | 74 | 0.22 | 0.029 | 0.198 |
| fwd_2mps | no | 2.07 | 0.00 | 0.00 | 0.035 | 0.042 | 0.110 | 0.0414 | 196 | 0.29 | 0.029 | 0.198 |
| fwd_3mps | no | 3.19 | -0.01 | -0.00 | 0.052 | 0.037 | 0.081 | 0.0361 | 328 | 0.32 | 0.034 | 0.176 |
| fwd_4mps | no | 4.61 | -0.05 | -0.01 | 0.064 | 0.030 | 0.137 | 0.0347 | 521 | 0.35 | 0.036 | 0.162 |
| fwd_5mps | no | 5.42 | -0.00 | 0.00 | 0.079 | 0.024 | 0.106 | 0.0339 | 668 | 0.38 | 0.075 | 0.159 |
| top_speed_0kg | no | 6.71 | -0.01 | 0.00 | 0.033 | 0.033 | 0.110 | 0.0314 | 747 | 0.50 | 0.070 | 0.146 |
| top_speed_10kg | no | 5.10 | -0.00 | -0.00 | 0.094 | 0.015 | 0.131 | 0.0349 | 623 | 0.38 | 0.072 | 0.162 |
| lat_+0.5mps | no | 0.04 | 0.38 | 0.00 | 0.025 | 0.016 | 0.156 | 0.0346 | 61 | 0.50 | 0.039 | 0.165 |
| lat_-0.5mps | no | 0.03 | -0.38 | -0.00 | 0.025 | 0.018 | 0.156 | 0.0344 | 60 | 0.49 | 0.040 | 0.163 |
| lat_+1mps | no | 0.05 | 0.80 | -0.00 | 0.019 | 0.016 | 0.205 | 0.0328 | 129 | 0.50 | 0.044 | 0.159 |
| yaw_+1_mu0.4 | no | 0.10 | -0.02 | 1.04 | 0.033 | 0.013 | 0.165 | 0.0389 | 66 | - | 0.029 | 0.191 |
| yaw_+1_mu1 | no | 0.07 | -0.05 | 0.97 | 0.036 | 0.014 | 0.266 | 0.0307 | 86 | - | 0.033 | 0.160 |
| yaw_+1_mu1.6 | no | 0.07 | -0.05 | 0.93 | 0.037 | 0.014 | 0.232 | 0.0288 | 81 | - | 0.040 | 0.154 |
| yaw_-1_mu1.6 | no | 0.07 | 0.06 | -0.91 | 0.037 | 0.014 | 0.252 | 0.0284 | 84 | - | 0.038 | 0.151 |
| turn_3mps_0.8 | no | 2.94 | 0.05 | 0.60 | 0.041 | 0.090 | 0.206 | 0.0234 | 350 | 0.37 | 0.046 | 0.137 |
| push_moving_1mps | no | 1.08 | 0.00 | -0.00 | 0.032 | 0.049 | 0.109 | 0.0359 | 81 | 0.23 | 0.072 | 0.138 |
| push_moving_3mps | no | 3.18 | 0.00 | 0.00 | 0.051 | 0.039 | 0.150 | 0.0303 | 328 | 0.32 | 0.066 | 0.109 |
| push_moving_5mps | no | 5.13 | -0.02 | 0.01 | 0.085 | 0.080 | 0.139 | 0.0343 | 652 | 0.39 | 0.118 | 0.145 |
| rough10cm_2mps | no | 2.02 | -0.00 | -0.00 | 0.033 | 0.043 | 0.134 | 0.0372 | 225 | 0.35 | 0.054 | 0.176 |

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
