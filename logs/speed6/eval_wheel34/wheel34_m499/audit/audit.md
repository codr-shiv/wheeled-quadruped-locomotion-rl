# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/speed6/eval_wheel34/wheel34_m499/export/final.pt`

**Gate: FAIL**, 273/307 checks pass. Top speed: top_speed_0kg 5.85 m/s, top_speed_10kg 3.86 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | front wheels not behind hips | 0.058 | 0.05 |
| fwd_3mps | smooth targets (rate): violation fraction | 0.765 | 0.025 |
| fwd_3mps | smooth joints (acceleration): violation fraction | 0.065 | 0.025 |
| fwd_3mps | legs quiet when wheels suffice (wheel lift) | 0.745 | 0.025 |
| fwd_4mps | height near stance | 0.0575 | 0.05 |
| fwd_5mps | height near stance | 0.0761 | 0.05 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.605 | 0.025 |
| lat_+0.5mps | no drift on idle axis vx | 0.076 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.61 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| lat_-0.5mps | no drift on idle axis vx | 0.075 | 0.05 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.095 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.64 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.125 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.1 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.093 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.35 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.121 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.202 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.435 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.136 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.273 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.435 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.135 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.295 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.415 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.134 | 0.05 |
| turn_3mps_0.8 | front wheels not behind hips | 0.141 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.725 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.065 | 0.025 |
| turn_3mps_0.8 | no large contact forces: violation fraction | 0.03 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.96 | 0.025 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.068 | 0.05 |
| push_moving_5mps | height near stance | 0.0786 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | 0.00 | 0.00 | 0.005 | 0.004 | 0.011 | 0.0416 | 0 | - | 0.030 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.004 | 0.025 | 0.053 | 0.0337 | 1 | - | 0.075 | 0.134 |
| onset_step_2mps | no | 2.09 | -0.00 | 0.00 | 0.036 | 0.056 | 0.096 | 0.0391 | 361 | 0.54 | 0.035 | 0.192 |
| fwd_1mps | no | 1.09 | -0.00 | 0.00 | 0.032 | 0.012 | 0.070 | 0.0416 | 123 | 0.35 | 0.028 | 0.198 |
| fwd_2mps | no | 2.09 | -0.00 | 0.00 | 0.036 | 0.055 | 0.096 | 0.0416 | 361 | 0.54 | 0.030 | 0.198 |
| fwd_3mps | no | 3.25 | -0.01 | 0.01 | 0.040 | 0.043 | 0.028 | 0.0392 | 581 | 0.55 | 0.038 | 0.190 |
| fwd_4mps | no | 4.41 | -0.00 | 0.00 | 0.058 | 0.037 | 0.065 | 0.0384 | 732 | 0.51 | 0.037 | 0.182 |
| fwd_5mps | no | 5.00 | 0.00 | 0.00 | 0.076 | 0.024 | 0.107 | 0.0371 | 905 | 0.56 | 0.038 | 0.176 |
| top_speed_0kg | no | 5.58 | 0.00 | 0.01 | 0.046 | 0.022 | 0.131 | 0.0334 | 866 | 0.69 | 0.064 | 0.160 |
| top_speed_10kg | no | 3.80 | -0.00 | 0.01 | 0.088 | 0.008 | 0.082 | 0.0382 | 632 | 0.52 | 0.037 | 0.180 |
| lat_+0.5mps | no | 0.08 | 0.44 | 0.03 | 0.018 | 0.011 | 0.148 | 0.0388 | 69 | 0.48 | 0.031 | 0.183 |
| lat_-0.5mps | no | 0.07 | -0.44 | -0.02 | 0.018 | 0.011 | 0.149 | 0.0389 | 69 | 0.47 | 0.031 | 0.183 |
| lat_+1mps | no | 0.09 | 0.87 | 0.01 | 0.013 | 0.012 | 0.186 | 0.0344 | 146 | 0.51 | 0.030 | 0.182 |
| yaw_+1_mu0.4 | no | 0.12 | -0.02 | 1.00 | 0.029 | 0.029 | 0.158 | 0.0382 | 64 | - | 0.028 | 0.190 |
| yaw_+1_mu1 | no | 0.14 | -0.04 | 0.96 | 0.031 | 0.020 | 0.202 | 0.0322 | 72 | - | 0.028 | 0.173 |
| yaw_+1_mu1.6 | no | 0.13 | -0.05 | 0.95 | 0.033 | 0.016 | 0.273 | 0.0331 | 81 | - | 0.029 | 0.163 |
| yaw_-1_mu1.6 | no | 0.13 | 0.05 | -0.94 | 0.033 | 0.017 | 0.295 | 0.0320 | 82 | - | 0.029 | 0.159 |
| turn_3mps_0.8 | no | 3.01 | 0.07 | 0.69 | 0.037 | 0.054 | 0.107 | 0.0360 | 589 | 0.61 | 0.036 | 0.170 |
| push_moving_1mps | no | 1.09 | 0.00 | -0.01 | 0.033 | 0.035 | 0.094 | 0.0367 | 125 | 0.35 | 0.070 | 0.144 |
| push_moving_3mps | no | 3.25 | -0.02 | 0.03 | 0.041 | 0.040 | 0.075 | 0.0348 | 581 | 0.55 | 0.070 | 0.134 |
| push_moving_5mps | no | 4.72 | -0.01 | 0.02 | 0.079 | 0.060 | 0.127 | 0.0342 | 859 | 0.56 | 0.087 | 0.129 |
| rough10cm_2mps | no | 2.06 | -0.01 | -0.00 | 0.036 | 0.048 | 0.126 | 0.0385 | 394 | 0.59 | 0.055 | 0.176 |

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
