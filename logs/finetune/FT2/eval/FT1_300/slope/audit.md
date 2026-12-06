# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT1_300/export/final.pt`

**Gate: FAIL**, 289/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.135 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.142 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.153 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.152 | 0.1 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.151 | 0.1 |
| slope25_down_2_10kg | self-clearance gap | 0.016 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0078 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.156 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.017 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.001 | 0.247 | 0.054 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.34 | -0.00 | -0.00 | 0.043 | 0.139 | 0.075 | 0.0416 | 203 | 0.67 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.04 | -0.00 | 0.00 | 0.024 | 0.138 | 0.068 | 0.0416 | 5 | 0.02 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.19 | -0.01 | 0.00 | 0.048 | 0.185 | 0.029 | 0.0405 | 373 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.77 | 0.02 | 0.00 | 0.042 | 0.043 | 0.145 | 0.0376 | 49 | 0.12 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.17 | -0.00 | 0.00 | 0.048 | 0.196 | 0.132 | 0.0373 | 557 | 0.78 | 0.083 | 0.160 |
| slope15_down_3_0kg | no | 2.60 | -0.02 | 0.00 | 0.045 | 0.026 | 0.200 | 0.0294 | 96 | 0.16 | 0.100 | 0.141 |
| slope15_up_4.19_0kg | no | 3.49 | 0.01 | 0.00 | 0.053 | 0.199 | 0.168 | 0.0357 | 636 | 0.81 | 0.083 | 0.155 |
| slope15_down_4.19_0kg | no | 3.59 | 0.00 | -0.00 | 0.019 | 0.102 | 0.210 | 0.0298 | 141 | 0.18 | 0.100 | 0.143 |
| slope15_traverse_2_0kg | no | 2.00 | -0.02 | -0.00 | 0.042 | 0.029 | 0.100 | 0.0406 | 199 | 0.44 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.17 | 0.76 | 0.00 | 0.016 | 0.131 | 0.169 | 0.0352 | 135 | 0.77 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.07 | -0.93 | 0.00 | 0.006 | 0.072 | 0.167 | 0.0287 | 86 | 0.41 | 0.095 | 0.084 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.238 | 0.112 | 0.0402 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.25 | -0.01 | 0.00 | 0.054 | 0.135 | 0.104 | 0.0402 | 251 | 0.62 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | -0.00 | 0.00 | 0.043 | 0.136 | 0.124 | 0.0398 | 6 | 0.02 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.24 | -0.02 | 0.00 | 0.078 | 0.169 | 0.141 | 0.0402 | 453 | 0.63 | 0.075 | 0.170 |
| slope15_down_2_10kg | no | 1.76 | 0.02 | -0.00 | 0.068 | 0.048 | 0.227 | 0.0398 | 49 | 0.09 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 3.03 | 0.08 | 0.00 | 0.094 | 0.177 | 0.199 | 0.0381 | 671 | 0.69 | 0.075 | 0.153 |
| slope15_down_3_10kg | no | 2.52 | 0.01 | 0.00 | 0.074 | 0.063 | 0.337 | 0.0222 | 125 | 0.15 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 1.22 | -0.03 | 0.00 | 0.075 | 0.116 | 0.122 | 0.0401 | 229 | 0.58 | 0.075 | 0.158 |
| slope15_down_4.19_10kg | no | 3.47 | 0.04 | -0.00 | 0.051 | 0.078 | 0.270 | 0.0233 | 95 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.95 | -0.02 | -0.00 | 0.061 | 0.037 | 0.115 | 0.0394 | 233 | 0.37 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.08 | 0.72 | 0.00 | 0.034 | 0.134 | 0.180 | 0.0278 | 157 | 0.67 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.03 | -0.93 | -0.00 | 0.027 | 0.069 | 0.230 | 0.0294 | 120 | 0.40 | 0.102 | 0.100 |
| slope20_hold_0kg | no | -0.17 | -0.00 | 0.00 | 0.003 | 0.323 | 0.074 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.46 | -0.00 | -0.00 | 0.051 | 0.201 | 0.107 | 0.0414 | 288 | 0.88 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.84 | 0.00 | 0.00 | 0.042 | 0.123 | 0.016 | 0.0415 | 7 | 0.04 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | -0.00 | -0.00 | 0.056 | 0.226 | 0.103 | 0.0412 | 468 | 0.92 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.54 | 0.01 | -0.01 | 0.055 | 0.043 | 0.122 | 0.0352 | 31 | 0.09 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.73 | 0.00 | 0.00 | 0.060 | 0.244 | 0.154 | 0.0385 | 580 | 0.95 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.28 | -0.03 | 0.01 | 0.064 | 0.047 | 0.262 | 0.0281 | 81 | 0.16 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.17 | -0.02 | 0.00 | 0.054 | 0.230 | 0.164 | 0.0372 | 438 | 0.90 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.54 | -0.00 | -0.00 | 0.056 | 0.136 | 0.314 | 0.0255 | 90 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 2.00 | -0.05 | -0.00 | 0.059 | 0.011 | 0.093 | 0.0375 | 206 | 0.46 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.23 | 0.67 | 0.00 | 0.026 | 0.148 | 0.171 | 0.0354 | 141 | 0.88 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.14 | -0.78 | -0.00 | 0.017 | 0.069 | 0.194 | 0.0279 | 72 | 0.40 | 0.121 | 0.064 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.010 | 0.315 | 0.173 | 0.0404 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.36 | -0.01 | -0.00 | 0.066 | 0.175 | 0.133 | 0.0404 | 344 | 0.78 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.84 | 0.00 | -0.00 | 0.063 | 0.142 | 0.153 | 0.0398 | 6 | 0.02 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.27 | -0.02 | -0.00 | 0.102 | 0.212 | 0.227 | 0.0389 | 576 | 0.78 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.43 | 0.02 | -0.00 | 0.084 | 0.076 | 0.311 | 0.0278 | 59 | 0.13 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.52 | -0.02 | 0.00 | 0.073 | 0.190 | 0.105 | 0.0389 | 369 | 0.75 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.30 | 0.04 | -0.00 | 0.094 | 0.087 | 0.409 | 0.0071 | 118 | 0.16 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 1.15 | -0.05 | -0.00 | 0.081 | 0.152 | 0.125 | 0.0401 | 279 | 0.75 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.62 | -0.00 | -0.00 | 0.077 | 0.119 | 0.320 | 0.0242 | 96 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.92 | -0.04 | -0.00 | 0.077 | 0.038 | 0.098 | 0.0364 | 234 | 0.38 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.12 | 0.62 | 0.00 | 0.042 | 0.150 | 0.174 | 0.0325 | 157 | 0.76 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.04 | -0.72 | 0.00 | 0.031 | 0.065 | 0.261 | 0.0219 | 90 | 0.38 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.003 | 0.401 | 0.056 | 0.0414 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.37 | -0.00 | 0.00 | 0.077 | 0.216 | 0.128 | 0.0401 | 355 | 1.15 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.68 | 0.00 | 0.00 | 0.052 | 0.152 | 0.007 | 0.0411 | 9 | 0.06 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.00 | -0.01 | 0.00 | 0.072 | 0.281 | 0.146 | 0.0401 | 512 | 1.14 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.35 | 0.02 | -0.01 | 0.065 | 0.088 | 0.128 | 0.0357 | 17 | 0.06 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.72 | -0.00 | -0.00 | 0.060 | 0.267 | 0.119 | 0.0406 | 428 | 1.11 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.31 | -0.01 | 0.00 | 0.074 | 0.070 | 0.206 | 0.0322 | 73 | 0.14 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.69 | -0.00 | -0.00 | 0.063 | 0.273 | 0.093 | 0.0399 | 419 | 1.10 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.75 | -0.01 | -0.01 | 0.086 | 0.184 | 0.367 | 0.0248 | 36 | 0.04 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 2.05 | -0.26 | -0.00 | 0.080 | 0.023 | 0.113 | 0.0350 | 206 | 0.44 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.32 | 0.51 | 0.00 | 0.041 | 0.145 | 0.134 | 0.0340 | 143 | 1.05 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.09 | -0.62 | -0.00 | 0.022 | 0.067 | 0.301 | 0.0208 | 68 | 0.48 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | -0.00 | 0.00 | 0.014 | 0.397 | 0.135 | 0.0410 | 0 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.33 | 0.00 | 0.01 | 0.077 | 0.238 | 0.158 | 0.0372 | 426 | 0.99 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.67 | 0.00 | -0.00 | 0.079 | 0.159 | 0.102 | 0.0395 | 6 | 0.03 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.90 | -0.03 | 0.00 | 0.111 | 0.262 | 0.257 | 0.0384 | 576 | 0.94 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.29 | 0.01 | 0.00 | 0.088 | 0.106 | 0.288 | 0.0160 | 41 | 0.10 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.29 | -0.02 | 0.00 | 0.081 | 0.252 | 0.098 | 0.0405 | 399 | 0.96 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.14 | 0.04 | -0.00 | 0.103 | 0.120 | 0.427 | 0.0071 | 96 | 0.14 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.94 | -0.01 | 0.00 | 0.089 | 0.240 | 0.115 | 0.0408 | 299 | 0.98 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.74 | 0.09 | -0.02 | 0.102 | 0.175 | 0.389 | 0.0078 | 92 | 0.08 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.96 | -0.16 | -0.00 | 0.096 | 0.042 | 0.097 | 0.0319 | 241 | 0.38 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.16 | 0.49 | -0.00 | 0.054 | 0.156 | 0.229 | 0.0333 | 159 | 0.95 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | 0.00 | -0.53 | -0.00 | 0.044 | 0.060 | 0.298 | 0.0170 | 70 | 0.41 | 0.164 | 0.020 |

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
