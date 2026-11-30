# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/2000/export/final.pt`

**Gate: FAIL**, 264/307 checks pass. Top speed: top_speed_0kg 3.59 m/s, top_speed_10kg 3.40 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.331 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.59 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.85 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_+0.5mps | tracks vy | 0.381 | 0.2 |
| lat_+0.5mps | no drift on idle axis vx | 0.051 | 0.05 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.875 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.055 | 0.025 |
| lat_-0.5mps | tracks vy | 0.393 | 0.2 |
| lat_-0.5mps | no drift on idle axis vx | 0.061 | 0.05 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.225 | 0.025 |
| lat_+1mps | torque <= 75% available (derating): violation fraction | 0.15 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 1.0 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.305 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.225 | 0.025 |
| lat_+1mps | tracks vy | 0.209 | 0.2 |
| lat_+1mps | no drift on idle axis vx | 0.061 | 0.05 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.425 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vx | 0.067 | 0.05 |
| yaw_+1_mu0.4 | no drift on idle axis vy | 0.078 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.208 | 0.2 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.445 | 0.025 |
| yaw_+1_mu1 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| yaw_+1_mu1 | no drift on idle axis vx | 0.075 | 0.05 |
| yaw_+1_mu1 | no drift on idle axis vy | 0.069 | 0.05 |
| yaw_+1_mu1.6 | self-clearance gap | 0.0043 | 0.02 |
| yaw_+1_mu1.6 | height near stance | 0.0645 | 0.05 |
| yaw_+1_mu1.6 | level body (tilt RMS) | 0.225 | 0.1 |
| yaw_+1_mu1.6 | hips near 0 | 0.838 | 0.2 |
| yaw_+1_mu1.6 | torque <= 75% available (derating): violation fraction | 0.46 | 0.025 |
| yaw_+1_mu1.6 | tracks wz | 0.91 | 0.2 |
| yaw_+1_mu1.6 | no drift on idle axis vx | 0.361 | 0.05 |
| yaw_-1_mu1.6 | hips near 0 | 0.224 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.37 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.03 | 0.025 |
| yaw_-1_mu1.6 | tracks wz | 0.206 | 0.2 |
| yaw_-1_mu1.6 | no drift on idle axis vx | 0.078 | 0.05 |
| yaw_-1_mu1.6 | no drift on idle axis vy | 0.079 | 0.05 |
| turn_3mps_0.8 | hips near 0 | 0.342 | 0.2 |
| turn_3mps_0.8 | front wheels not behind hips | 0.105 | 0.05 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.675 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.055 | 0.025 |
| turn_3mps_0.8 | tracks wz | 0.353 | 0.2 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.02 | 0.00 | 0.00 | 0.006 | 0.011 | 0.016 | 0.0416 | 1 | - | 0.026 | 0.198 |
| stand_push_corner10kg | no | 0.02 | 0.00 | -0.00 | 0.006 | 0.059 | 0.116 | 0.0327 | 2 | - | 0.078 | 0.125 |
| onset_step_2mps | no | 2.12 | -0.00 | 0.03 | 0.028 | 0.048 | 0.158 | 0.0377 | 203 | 0.30 | 0.058 | 0.186 |
| fwd_1mps | no | 1.07 | -0.00 | 0.02 | 0.018 | 0.003 | 0.125 | 0.0416 | 77 | 0.22 | 0.035 | 0.198 |
| fwd_2mps | no | 2.12 | -0.01 | 0.03 | 0.028 | 0.048 | 0.159 | 0.0416 | 203 | 0.30 | 0.031 | 0.198 |
| fwd_3mps | no | 3.06 | -0.02 | 0.05 | 0.041 | 0.019 | 0.169 | 0.0401 | 353 | 0.36 | 0.025 | 0.198 |
| fwd_4mps | no | 3.34 | 0.01 | -0.00 | 0.045 | 0.013 | 0.073 | 0.0416 | 372 | 0.34 | 0.025 | 0.190 |
| fwd_5mps | no | 3.34 | 0.01 | -0.01 | 0.045 | 0.013 | 0.073 | 0.0416 | 373 | 0.35 | 0.027 | 0.188 |
| top_speed_0kg | no | 3.44 | -0.05 | 0.02 | 0.014 | 0.020 | 0.090 | 0.0409 | 340 | 0.44 | 0.025 | 0.177 |
| top_speed_10kg | no | 3.35 | 0.01 | -0.01 | 0.045 | 0.013 | 0.073 | 0.0416 | 372 | 0.34 | 0.025 | 0.190 |
| lat_+0.5mps | no | -0.05 | 0.31 | 0.03 | 0.017 | 0.021 | 0.141 | 0.0336 | 53 | 0.53 | 0.057 | 0.144 |
| lat_-0.5mps | no | -0.06 | -0.30 | -0.01 | 0.017 | 0.016 | 0.140 | 0.0306 | 53 | 0.53 | 0.056 | 0.144 |
| lat_+1mps | no | -0.06 | 0.79 | 0.01 | 0.013 | 0.038 | 0.193 | 0.0329 | 141 | 0.55 | 0.043 | 0.162 |
| yaw_+1_mu0.4 | no | 0.07 | -0.08 | 0.97 | 0.016 | 0.017 | 0.167 | 0.0385 | 66 | - | 0.032 | 0.184 |
| yaw_+1_mu1 | no | 0.07 | -0.07 | 0.89 | 0.021 | 0.018 | 0.208 | 0.0291 | 77 | - | 0.035 | 0.154 |
| yaw_+1_mu1.6 | no | 0.36 | 0.02 | 0.09 | 0.064 | 0.225 | 0.838 | 0.0043 | 42 | 0.36 | 0.049 | 0.165 |
| yaw_-1_mu1.6 | no | 0.08 | 0.08 | -0.79 | 0.023 | 0.015 | 0.224 | 0.0279 | 77 | - | 0.036 | 0.157 |
| turn_3mps_0.8 | no | 3.09 | -0.02 | 0.52 | 0.039 | 0.028 | 0.342 | 0.0259 | 388 | 0.39 | 0.049 | 0.167 |
| push_moving_1mps | no | 1.06 | -0.00 | 0.00 | 0.019 | 0.059 | 0.175 | 0.0388 | 78 | 0.23 | 0.082 | 0.148 |
| push_moving_3mps | no | 3.09 | -0.02 | 0.02 | 0.042 | 0.075 | 0.154 | 0.0342 | 355 | 0.36 | 0.060 | 0.149 |
| push_moving_5mps | no | 3.37 | -0.05 | 0.02 | 0.047 | 0.073 | 0.172 | 0.0360 | 376 | 0.35 | 0.057 | 0.152 |
| rough10cm_2mps | no | 2.04 | 0.00 | 0.04 | 0.024 | 0.075 | 0.206 | 0.0377 | 246 | 0.37 | 0.061 | 0.170 |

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
