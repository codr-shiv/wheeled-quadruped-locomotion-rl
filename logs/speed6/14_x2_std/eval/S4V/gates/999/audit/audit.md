# Deployability audit: `/home/team8914/interiit/xterra_speedmax/logs/convergence/x2/eval/S4V/gates/999/export/final.pt`

**Gate: FAIL**, 279/307 checks pass. Top speed: top_speed_0kg 6.75 m/s, top_speed_10kg 6.05 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| onset_step_2mps | no wheel lift at command step (brake) | 0.0267 | 0.025 |
| fwd_5mps | height near stance | 0.0645 | 0.05 |
| top_speed_10kg | self-clearance gap | 0.0185 | 0.02 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.625 | 0.025 |
| lat_+0.5mps | no drift on idle axis vx | 0.05 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.61 | 0.025 |
| lat_-0.5mps | no drift on idle axis vx | 0.051 | 0.05 |
| lat_+1mps | hips near 0 | 0.203 | 0.2 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.14 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.635 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.08 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.15 | 0.025 |
| lat_+1mps | no drift on idle axis vx | 0.058 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.47 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.082 | 0.05 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.43 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.082 | 0.05 |
| yaw_+1_mu1.6 | hips near 0 | 0.268 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.275 | 0.025 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.064 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.231 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.42 | 0.025 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.084 | 0.05 |
| turn_3mps_0.8 | level body (tilt RMS) | 0.104 | 0.1 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.47 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.92 | 0.025 |
| push_moving_5mps | height near stance | 0.0665 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.00 | -0.00 | 0.00 | 0.004 | 0.002 | 0.009 | 0.0416 | 0 | - | 0.027 | 0.198 |
| stand_push_corner10kg | no | -0.00 | 0.00 | -0.00 | 0.003 | 0.026 | 0.058 | 0.0337 | 1 | - | 0.075 | 0.132 |
| onset_step_2mps | no | 2.03 | -0.00 | 0.01 | 0.030 | 0.053 | 0.057 | 0.0376 | 190 | 0.29 | 0.037 | 0.189 |
| fwd_1mps | no | 1.08 | -0.00 | 0.00 | 0.027 | 0.016 | 0.065 | 0.0416 | 78 | 0.23 | 0.025 | 0.198 |
| fwd_2mps | no | 2.03 | -0.00 | 0.01 | 0.030 | 0.053 | 0.057 | 0.0405 | 190 | 0.29 | 0.034 | 0.197 |
| fwd_3mps | no | 3.00 | -0.00 | -0.01 | 0.028 | 0.051 | 0.092 | 0.0361 | 346 | 0.36 | 0.051 | 0.181 |
| fwd_4mps | no | 4.30 | -0.01 | 0.00 | 0.041 | 0.034 | 0.073 | 0.0350 | 490 | 0.35 | 0.041 | 0.168 |
| fwd_5mps | no | 5.20 | 0.00 | 0.00 | 0.064 | 0.021 | 0.109 | 0.0340 | 661 | 0.39 | 0.032 | 0.163 |
| top_speed_0kg | no | 6.48 | 0.01 | -0.00 | 0.045 | 0.032 | 0.145 | 0.0326 | 731 | 0.50 | 0.079 | 0.149 |
| top_speed_10kg | no | 5.16 | 0.00 | -0.00 | 0.088 | 0.016 | 0.112 | 0.0185 | 669 | 0.40 | 0.102 | 0.165 |
| lat_+0.5mps | no | 0.05 | 0.44 | 0.02 | 0.017 | 0.006 | 0.150 | 0.0339 | 66 | 0.47 | 0.045 | 0.155 |
| lat_-0.5mps | no | 0.05 | -0.44 | -0.02 | 0.017 | 0.006 | 0.146 | 0.0338 | 67 | 0.47 | 0.045 | 0.155 |
| lat_+1mps | no | 0.06 | 0.85 | 0.01 | 0.011 | 0.027 | 0.203 | 0.0344 | 131 | 0.48 | 0.036 | 0.173 |
| yaw_+1_mu0.4 | no | 0.08 | 0.02 | 1.01 | 0.027 | 0.015 | 0.147 | 0.0386 | 58 | - | 0.025 | 0.196 |
| yaw_+1_mu1 | no | 0.08 | 0.00 | 0.97 | 0.029 | 0.010 | 0.197 | 0.0306 | 73 | - | 0.025 | 0.165 |
| yaw_+1_mu1.6 | no | 0.06 | -0.05 | 0.95 | 0.029 | 0.010 | 0.268 | 0.0305 | 85 | - | 0.026 | 0.161 |
| yaw_-1_mu1.6 | no | 0.08 | 0.01 | -0.96 | 0.030 | 0.010 | 0.231 | 0.0328 | 80 | - | 0.028 | 0.167 |
| turn_3mps_0.8 | no | 2.78 | 0.03 | 0.69 | 0.031 | 0.104 | 0.137 | 0.0315 | 363 | 0.40 | 0.055 | 0.150 |
| push_moving_1mps | no | 1.07 | 0.00 | -0.01 | 0.028 | 0.043 | 0.076 | 0.0353 | 80 | 0.23 | 0.068 | 0.134 |
| push_moving_3mps | no | 3.03 | -0.00 | -0.00 | 0.026 | 0.033 | 0.185 | 0.0226 | 350 | 0.36 | 0.056 | 0.114 |
| push_moving_5mps | no | 4.99 | -0.02 | -0.00 | 0.067 | 0.063 | 0.122 | 0.0346 | 658 | 0.41 | 0.076 | 0.134 |
| rough10cm_2mps | no | 1.98 | 0.00 | -0.03 | 0.027 | 0.050 | 0.092 | 0.0375 | 240 | 0.38 | 0.052 | 0.171 |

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
