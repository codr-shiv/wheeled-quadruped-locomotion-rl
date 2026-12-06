# Deployability audit: `/home/robotiucs/xterra_gym/logs/convergence/C75/eval/C75_m1000/export/final.pt`

**Gate: FAIL**, 287/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.136 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.143 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.152 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.153 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0197 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.152 | 0.1 |
| slope25_latdown_1_0kg | self-clearance gap | 0.0196 | 0.02 |
| slope25_down_2_10kg | self-clearance gap | 0.016 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.158 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.0169 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.001 | 0.247 | 0.055 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.34 | -0.00 | -0.00 | 0.042 | 0.140 | 0.073 | 0.0416 | 202 | 0.67 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.05 | -0.00 | 0.00 | 0.023 | 0.138 | 0.070 | 0.0416 | 5 | 0.02 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.19 | -0.01 | 0.00 | 0.048 | 0.185 | 0.030 | 0.0404 | 373 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.77 | 0.02 | 0.00 | 0.043 | 0.043 | 0.150 | 0.0375 | 48 | 0.12 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.17 | 0.00 | 0.00 | 0.048 | 0.196 | 0.132 | 0.0373 | 557 | 0.78 | 0.083 | 0.161 |
| slope15_down_3_0kg | no | 2.57 | 0.02 | -0.00 | 0.046 | 0.035 | 0.218 | 0.0295 | 98 | 0.17 | 0.100 | 0.141 |
| slope15_up_4.19_0kg | no | 3.48 | 0.00 | 0.00 | 0.054 | 0.198 | 0.167 | 0.0356 | 634 | 0.81 | 0.083 | 0.153 |
| slope15_down_4.19_0kg | no | 3.52 | -0.00 | 0.00 | 0.020 | 0.102 | 0.210 | 0.0301 | 122 | 0.15 | 0.100 | 0.143 |
| slope15_traverse_2_0kg | no | 2.00 | -0.01 | -0.00 | 0.042 | 0.027 | 0.099 | 0.0402 | 200 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.17 | 0.76 | 0.00 | 0.016 | 0.131 | 0.170 | 0.0350 | 134 | 0.77 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.07 | -0.93 | -0.00 | 0.006 | 0.071 | 0.168 | 0.0302 | 85 | 0.41 | 0.095 | 0.092 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.238 | 0.112 | 0.0402 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.26 | -0.01 | 0.00 | 0.054 | 0.136 | 0.101 | 0.0402 | 250 | 0.62 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | -0.00 | 0.00 | 0.043 | 0.136 | 0.121 | 0.0398 | 6 | 0.02 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.26 | -0.02 | 0.00 | 0.078 | 0.168 | 0.145 | 0.0402 | 455 | 0.63 | 0.075 | 0.170 |
| slope15_down_2_10kg | no | 1.76 | 0.02 | -0.00 | 0.068 | 0.047 | 0.229 | 0.0398 | 49 | 0.09 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 3.04 | 0.08 | 0.00 | 0.094 | 0.178 | 0.202 | 0.0380 | 669 | 0.68 | 0.075 | 0.153 |
| slope15_down_3_10kg | no | 2.52 | 0.01 | 0.00 | 0.074 | 0.061 | 0.337 | 0.0223 | 125 | 0.15 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 1.22 | -0.03 | 0.00 | 0.075 | 0.116 | 0.125 | 0.0401 | 229 | 0.58 | 0.075 | 0.158 |
| slope15_down_4.19_10kg | no | 3.47 | 0.03 | -0.00 | 0.051 | 0.076 | 0.267 | 0.0243 | 96 | 0.09 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.94 | -0.02 | -0.00 | 0.061 | 0.038 | 0.112 | 0.0395 | 232 | 0.37 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.08 | 0.72 | 0.00 | 0.034 | 0.134 | 0.181 | 0.0290 | 157 | 0.67 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.03 | -0.93 | -0.00 | 0.027 | 0.069 | 0.229 | 0.0296 | 119 | 0.40 | 0.102 | 0.100 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.003 | 0.322 | 0.076 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.46 | 0.00 | 0.00 | 0.051 | 0.202 | 0.107 | 0.0415 | 287 | 0.88 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.85 | -0.00 | 0.00 | 0.042 | 0.122 | 0.014 | 0.0415 | 7 | 0.04 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | -0.00 | -0.00 | 0.057 | 0.225 | 0.102 | 0.0412 | 475 | 0.94 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.54 | 0.01 | -0.01 | 0.055 | 0.042 | 0.124 | 0.0356 | 32 | 0.09 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.73 | 0.00 | -0.00 | 0.060 | 0.245 | 0.155 | 0.0385 | 580 | 0.94 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.27 | 0.03 | -0.01 | 0.064 | 0.053 | 0.254 | 0.0281 | 82 | 0.16 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.17 | 0.01 | 0.00 | 0.054 | 0.230 | 0.168 | 0.0371 | 439 | 0.90 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.53 | -0.00 | -0.00 | 0.056 | 0.135 | 0.315 | 0.0256 | 89 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.99 | -0.05 | -0.00 | 0.059 | 0.008 | 0.099 | 0.0374 | 205 | 0.46 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.23 | 0.67 | 0.00 | 0.027 | 0.148 | 0.160 | 0.0354 | 139 | 0.87 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.15 | -0.78 | 0.00 | 0.017 | 0.070 | 0.205 | 0.0286 | 72 | 0.40 | 0.121 | 0.064 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.010 | 0.315 | 0.172 | 0.0405 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.35 | -0.01 | -0.00 | 0.065 | 0.176 | 0.133 | 0.0405 | 344 | 0.79 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.84 | 0.00 | -0.00 | 0.063 | 0.142 | 0.150 | 0.0398 | 6 | 0.02 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.28 | -0.02 | -0.00 | 0.102 | 0.213 | 0.230 | 0.0388 | 576 | 0.78 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.44 | 0.02 | -0.00 | 0.084 | 0.076 | 0.314 | 0.0264 | 61 | 0.13 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.53 | -0.02 | 0.00 | 0.073 | 0.192 | 0.103 | 0.0389 | 375 | 0.76 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.31 | 0.04 | -0.00 | 0.094 | 0.087 | 0.409 | 0.0071 | 119 | 0.16 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 1.15 | -0.05 | 0.00 | 0.082 | 0.152 | 0.124 | 0.0402 | 279 | 0.75 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.62 | 0.01 | -0.00 | 0.077 | 0.116 | 0.328 | 0.0240 | 96 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.91 | -0.04 | 0.00 | 0.077 | 0.040 | 0.094 | 0.0364 | 236 | 0.38 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.12 | 0.63 | 0.00 | 0.042 | 0.150 | 0.171 | 0.0321 | 156 | 0.75 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.03 | -0.71 | 0.00 | 0.030 | 0.065 | 0.281 | 0.0218 | 90 | 0.39 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.002 | 0.401 | 0.054 | 0.0414 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.37 | 0.00 | 0.00 | 0.076 | 0.217 | 0.130 | 0.0401 | 355 | 1.15 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.69 | -0.00 | -0.00 | 0.052 | 0.150 | 0.006 | 0.0411 | 9 | 0.06 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.01 | 0.00 | 0.00 | 0.072 | 0.281 | 0.146 | 0.0402 | 515 | 1.14 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.42 | 0.00 | -0.00 | 0.064 | 0.096 | 0.129 | 0.0356 | 24 | 0.08 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.72 | 0.00 | -0.00 | 0.060 | 0.267 | 0.120 | 0.0403 | 428 | 1.11 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.36 | -0.01 | -0.00 | 0.074 | 0.070 | 0.179 | 0.0319 | 86 | 0.16 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.69 | -0.00 | 0.00 | 0.062 | 0.272 | 0.100 | 0.0402 | 420 | 1.11 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.76 | -0.03 | -0.02 | 0.080 | 0.186 | 0.370 | 0.0197 | 56 | 0.07 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 2.05 | -0.26 | -0.00 | 0.081 | 0.023 | 0.117 | 0.0348 | 206 | 0.44 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.32 | 0.51 | 0.00 | 0.040 | 0.146 | 0.136 | 0.0338 | 141 | 1.04 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.07 | -0.62 | -0.00 | 0.022 | 0.066 | 0.292 | 0.0196 | 69 | 0.49 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | -0.00 | 0.00 | 0.014 | 0.397 | 0.134 | 0.0410 | 0 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.34 | -0.01 | -0.00 | 0.079 | 0.224 | 0.153 | 0.0404 | 422 | 0.97 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.68 | 0.00 | -0.00 | 0.079 | 0.158 | 0.100 | 0.0396 | 6 | 0.03 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.90 | -0.03 | 0.00 | 0.111 | 0.263 | 0.262 | 0.0382 | 577 | 0.94 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.31 | 0.01 | -0.00 | 0.088 | 0.107 | 0.294 | 0.0160 | 43 | 0.10 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.28 | -0.02 | 0.00 | 0.080 | 0.252 | 0.099 | 0.0405 | 398 | 0.96 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.16 | 0.04 | -0.00 | 0.102 | 0.117 | 0.425 | 0.0071 | 98 | 0.14 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.93 | -0.01 | 0.00 | 0.088 | 0.239 | 0.117 | 0.0408 | 297 | 0.99 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.67 | 0.02 | -0.01 | 0.104 | 0.197 | 0.440 | 0.0071 | 85 | 0.07 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.96 | -0.16 | -0.00 | 0.096 | 0.043 | 0.097 | 0.0318 | 244 | 0.39 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.16 | 0.49 | -0.00 | 0.054 | 0.156 | 0.231 | 0.0345 | 159 | 0.95 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | 0.01 | -0.52 | -0.00 | 0.043 | 0.059 | 0.298 | 0.0169 | 70 | 0.41 | 0.164 | 0.020 |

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
