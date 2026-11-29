# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S0/gates/2500/export/final.pt`

**Gate: FAIL**, 277/307 checks pass. Top speed: top_speed_0kg 3.74 m/s, top_speed_10kg 3.58 m/s.

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| fwd_3mps | smooth targets (rate): violation fraction | 0.295 | 0.025 |
| fwd_5mps | reaches the commanded speed (justifies leg use) | 0.286 | 0.2 |
| top_speed_0kg | top speed >= 5 m/s | 3.74 | 5.0 |
| lat_+0.5mps | smooth targets (rate): violation fraction | 0.825 | 0.025 |
| lat_+0.5mps | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| lat_+0.5mps | tracks vy | 0.254 | 0.2 |
| lat_-0.5mps | smooth targets (rate): violation fraction | 0.82 | 0.025 |
| lat_-0.5mps | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| lat_-0.5mps | tracks vy | 0.27 | 0.2 |
| lat_+1mps | hips near 0 | 0.211 | 0.2 |
| lat_+1mps | joint speed <= 75% no-load: violation fraction | 0.18 | 0.025 |
| lat_+1mps | smooth targets (rate): violation fraction | 0.935 | 0.025 |
| lat_+1mps | smooth joints (acceleration): violation fraction | 0.195 | 0.025 |
| lat_+1mps | no large contact forces: violation fraction | 0.215 | 0.025 |
| yaw_+1_mu0.4 | smooth targets (rate): violation fraction | 0.3 | 0.025 |
| yaw_+1_mu0.4 | no drift on idle axis vy | 0.069 | 0.05 |
| yaw_+1_mu1 | hips near 0 | 0.217 | 0.2 |
| yaw_+1_mu1 | joint speed <= 75% no-load: violation fraction | 0.035 | 0.025 |
| yaw_+1_mu1 | smooth targets (rate): violation fraction | 0.355 | 0.025 |
| yaw_+1_mu1 | smooth joints (acceleration): violation fraction | 0.04 | 0.025 |
| yaw_+1_mu1.6 | hips near 0 | 0.226 | 0.2 |
| yaw_+1_mu1.6 | smooth targets (rate): violation fraction | 0.38 | 0.025 |
| yaw_+1_mu1.6 | smooth joints (acceleration): violation fraction | 0.05 | 0.025 |
| yaw_-1_mu1.6 | hips near 0 | 0.228 | 0.2 |
| yaw_-1_mu1.6 | smooth targets (rate): violation fraction | 0.36 | 0.025 |
| yaw_-1_mu1.6 | smooth joints (acceleration): violation fraction | 0.045 | 0.025 |
| turn_3mps_0.8 | smooth targets (rate): violation fraction | 0.455 | 0.025 |
| turn_3mps_0.8 | smooth joints (acceleration): violation fraction | 0.035 | 0.025 |
| turn_3mps_0.8 | legs quiet when wheels suffice (wheel lift) | 0.775 | 0.025 |
| turn_3mps_0.8 | no drift on idle axis vy | 0.064 | 0.05 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand_10kg | no | 0.04 | -0.00 | -0.00 | 0.004 | 0.014 | 0.021 | 0.0416 | 2 | - | 0.025 | 0.198 |
| stand_push_corner10kg | no | 0.04 | 0.00 | 0.00 | 0.002 | 0.056 | 0.086 | 0.0324 | 3 | - | 0.079 | 0.125 |
| onset_step_2mps | no | 2.11 | -0.00 | -0.00 | 0.034 | 0.059 | 0.194 | 0.0385 | 202 | 0.30 | 0.063 | 0.188 |
| fwd_1mps | no | 1.08 | 0.00 | -0.00 | 0.019 | 0.012 | 0.120 | 0.0416 | 78 | 0.22 | 0.028 | 0.198 |
| fwd_2mps | no | 2.11 | -0.00 | -0.00 | 0.034 | 0.059 | 0.195 | 0.0416 | 202 | 0.30 | 0.025 | 0.198 |
| fwd_3mps | no | 3.12 | 0.00 | -0.00 | 0.026 | 0.003 | 0.029 | 0.0409 | 351 | 0.35 | 0.025 | 0.188 |
| fwd_4mps | no | 3.57 | 0.00 | -0.01 | 0.027 | 0.006 | 0.073 | 0.0396 | 386 | 0.34 | 0.029 | 0.171 |
| fwd_5mps | no | 3.57 | 0.00 | -0.01 | 0.027 | 0.006 | 0.073 | 0.0399 | 386 | 0.33 | 0.037 | 0.170 |
| top_speed_0kg | no | 3.63 | -0.00 | -0.00 | 0.006 | 0.011 | 0.110 | 0.0376 | 358 | 0.44 | 0.033 | 0.159 |
| top_speed_10kg | no | 3.57 | 0.00 | -0.01 | 0.027 | 0.006 | 0.073 | 0.0396 | 386 | 0.33 | 0.029 | 0.171 |
| lat_+0.5mps | no | -0.01 | 0.37 | 0.01 | 0.013 | 0.022 | 0.158 | 0.0326 | 63 | 0.53 | 0.052 | 0.147 |
| lat_-0.5mps | no | -0.02 | -0.37 | -0.01 | 0.013 | 0.020 | 0.157 | 0.0329 | 63 | 0.53 | 0.049 | 0.151 |
| lat_+1mps | no | 0.04 | 0.85 | -0.00 | 0.007 | 0.037 | 0.211 | 0.0344 | 141 | 0.51 | 0.037 | 0.167 |
| yaw_+1_mu0.4 | no | 0.02 | -0.07 | 0.96 | 0.016 | 0.015 | 0.137 | 0.0387 | 75 | - | 0.038 | 0.184 |
| yaw_+1_mu1 | no | 0.05 | -0.02 | 0.87 | 0.021 | 0.024 | 0.217 | 0.0276 | 85 | - | 0.038 | 0.148 |
| yaw_+1_mu1.6 | no | 0.02 | -0.02 | 0.82 | 0.023 | 0.017 | 0.226 | 0.0282 | 85 | - | 0.039 | 0.154 |
| yaw_-1_mu1.6 | no | 0.04 | 0.01 | -0.82 | 0.023 | 0.014 | 0.228 | 0.0271 | 85 | - | 0.038 | 0.149 |
| turn_3mps_0.8 | no | 3.05 | 0.06 | 0.65 | 0.025 | 0.045 | 0.172 | 0.0304 | 390 | 0.40 | 0.051 | 0.153 |
| push_moving_1mps | no | 1.07 | -0.00 | -0.00 | 0.019 | 0.044 | 0.171 | 0.0388 | 78 | 0.23 | 0.073 | 0.155 |
| push_moving_3mps | no | 3.12 | -0.02 | 0.00 | 0.028 | 0.066 | 0.132 | 0.0325 | 354 | 0.35 | 0.053 | 0.143 |
| push_moving_5mps | no | 3.61 | -0.02 | 0.00 | 0.030 | 0.099 | 0.149 | 0.0330 | 410 | 0.35 | 0.088 | 0.127 |
| rough10cm_2mps | no | 2.03 | 0.00 | 0.01 | 0.028 | 0.060 | 0.222 | 0.0376 | 249 | 0.38 | 0.053 | 0.165 |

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
