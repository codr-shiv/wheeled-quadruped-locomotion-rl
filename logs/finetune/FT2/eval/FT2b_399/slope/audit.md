# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt`

**Gate: FAIL**, 288/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.132 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.142 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.162 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.155 | 0.1 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.181 | 0.1 |
| slope25_down_1_10kg | no knee/base ground touch | 3 | 0 |
| slope25_down_2_10kg | no knee/base ground touch | 3 | 0 |
| slope25_down_3_10kg | self-clearance gap | 0.0162 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0195 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.164 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.0166 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.000 | 0.245 | 0.052 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.38 | 0.00 | 0.00 | 0.040 | 0.149 | 0.061 | 0.0406 | 212 | 0.68 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.00 | -0.00 | -0.00 | 0.021 | 0.131 | 0.061 | 0.0415 | 3 | 0.01 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.17 | -0.01 | 0.00 | 0.047 | 0.172 | 0.065 | 0.0393 | 373 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.91 | 0.01 | -0.00 | 0.033 | 0.062 | 0.049 | 0.0389 | 45 | 0.10 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.06 | 0.00 | 0.00 | 0.046 | 0.185 | 0.138 | 0.0371 | 547 | 0.79 | 0.083 | 0.160 |
| slope15_down_3_0kg | no | 2.74 | -0.00 | 0.00 | 0.040 | 0.023 | 0.102 | 0.0358 | 108 | 0.18 | 0.100 | 0.159 |
| slope15_up_4.19_0kg | no | 3.28 | -0.01 | 0.00 | 0.053 | 0.185 | 0.175 | 0.0362 | 591 | 0.80 | 0.083 | 0.153 |
| slope15_down_4.19_0kg | no | 3.39 | 0.00 | -0.00 | 0.026 | 0.103 | 0.225 | 0.0287 | 114 | 0.15 | 0.100 | 0.137 |
| slope15_traverse_2_0kg | no | 1.97 | 0.03 | -0.00 | 0.041 | 0.029 | 0.122 | 0.0398 | 207 | 0.47 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.15 | 0.71 | 0.00 | 0.015 | 0.126 | 0.155 | 0.0352 | 139 | 0.85 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.01 | -0.86 | -0.00 | 0.008 | 0.070 | 0.164 | 0.0313 | 83 | 0.43 | 0.093 | 0.097 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.008 | 0.235 | 0.100 | 0.0400 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.25 | -0.01 | -0.00 | 0.052 | 0.149 | 0.118 | 0.0400 | 269 | 0.67 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | 0.00 | -0.00 | 0.040 | 0.129 | 0.097 | 0.0400 | 3 | 0.01 | 0.149 | 0.111 |
| slope15_up_2_10kg | no | 2.26 | -0.03 | -0.00 | 0.074 | 0.169 | 0.113 | 0.0392 | 474 | 0.65 | 0.075 | 0.170 |
| slope15_down_2_10kg | no | 1.89 | 0.00 | -0.00 | 0.055 | 0.060 | 0.031 | 0.0400 | 50 | 0.08 | 0.149 | 0.111 |
| slope15_up_3_10kg | no | 2.94 | 0.07 | 0.00 | 0.092 | 0.172 | 0.162 | 0.0387 | 627 | 0.66 | 0.075 | 0.151 |
| slope15_down_3_10kg | no | 2.73 | 0.08 | -0.00 | 0.072 | 0.030 | 0.339 | 0.0286 | 117 | 0.13 | 0.149 | 0.111 |
| slope15_up_4.19_10kg | no | 1.28 | -0.01 | 0.00 | 0.074 | 0.128 | 0.141 | 0.0398 | 249 | 0.60 | 0.075 | 0.160 |
| slope15_down_4.19_10kg | no | 3.66 | -0.04 | -0.00 | 0.051 | 0.100 | 0.212 | 0.0284 | 95 | 0.08 | 0.149 | 0.111 |
| slope15_traverse_2_10kg | no | 1.95 | -0.01 | 0.00 | 0.060 | 0.041 | 0.091 | 0.0381 | 229 | 0.36 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.05 | 0.69 | 0.00 | 0.035 | 0.125 | 0.201 | 0.0283 | 155 | 0.69 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | 0.02 | -0.85 | 0.00 | 0.026 | 0.068 | 0.233 | 0.0279 | 107 | 0.39 | 0.098 | 0.102 |
| slope20_hold_0kg | no | -0.17 | 0.00 | 0.00 | 0.003 | 0.321 | 0.060 | 0.0414 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.53 | -0.00 | 0.00 | 0.049 | 0.208 | 0.115 | 0.0396 | 303 | 0.88 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.86 | -0.00 | -0.00 | 0.035 | 0.129 | 0.010 | 0.0412 | 5 | 0.03 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.13 | -0.02 | -0.00 | 0.058 | 0.217 | 0.113 | 0.0395 | 468 | 0.98 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.67 | 0.02 | -0.00 | 0.049 | 0.075 | 0.149 | 0.0352 | 36 | 0.10 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.58 | -0.00 | 0.00 | 0.058 | 0.240 | 0.158 | 0.0388 | 558 | 0.96 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.67 | -0.00 | -0.00 | 0.058 | 0.041 | 0.139 | 0.0342 | 83 | 0.14 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.11 | 0.01 | 0.00 | 0.054 | 0.227 | 0.173 | 0.0372 | 436 | 0.92 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.46 | -0.00 | -0.00 | 0.068 | 0.126 | 0.291 | 0.0271 | 54 | 0.07 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.97 | 0.03 | -0.00 | 0.058 | 0.012 | 0.149 | 0.0379 | 222 | 0.50 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.18 | 0.63 | 0.00 | 0.024 | 0.155 | 0.159 | 0.0349 | 150 | 1.00 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.07 | -0.67 | -0.00 | 0.021 | 0.060 | 0.172 | 0.0282 | 67 | 0.44 | 0.121 | 0.064 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.013 | 0.313 | 0.133 | 0.0402 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.39 | -0.02 | 0.00 | 0.064 | 0.191 | 0.146 | 0.0402 | 361 | 0.80 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.88 | 0.00 | -0.00 | 0.057 | 0.138 | 0.072 | 0.0400 | 4 | 0.01 | 0.183 | 0.070 |
| slope20_up_2_10kg | no | 2.17 | -0.03 | -0.00 | 0.097 | 0.216 | 0.194 | 0.0402 | 565 | 0.81 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.72 | 0.03 | -0.00 | 0.071 | 0.062 | 0.184 | 0.0380 | 51 | 0.09 | 0.183 | 0.070 |
| slope20_up_3_10kg | no | 1.88 | -0.04 | 0.00 | 0.081 | 0.219 | 0.132 | 0.0392 | 471 | 0.77 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.54 | 0.10 | -0.00 | 0.090 | 0.043 | 0.444 | 0.0071 | 122 | 0.15 | 0.183 | 0.070 |
| slope20_up_4.19_10kg | no | 1.17 | -0.04 | 0.00 | 0.079 | 0.167 | 0.110 | 0.0395 | 284 | 0.75 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.43 | 0.05 | -0.00 | 0.108 | 0.100 | 0.335 | 0.0260 | 49 | 0.04 | 0.183 | 0.070 |
| slope20_traverse_2_10kg | no | 1.96 | -0.05 | 0.00 | 0.074 | 0.035 | 0.143 | 0.0358 | 253 | 0.40 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.07 | 0.61 | 0.00 | 0.043 | 0.152 | 0.162 | 0.0342 | 163 | 0.81 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.01 | -0.66 | -0.00 | 0.036 | 0.052 | 0.222 | 0.0272 | 81 | 0.38 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | 0.00 | 0.00 | 0.008 | 0.395 | 0.050 | 0.0413 | 0 | 0.01 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.46 | -0.00 | 0.00 | 0.066 | 0.255 | 0.155 | 0.0394 | 380 | 1.16 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.65 | -0.00 | -0.00 | 0.048 | 0.147 | 0.012 | 0.0409 | 9 | 0.06 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 1.88 | -0.02 | 0.00 | 0.076 | 0.276 | 0.154 | 0.0395 | 491 | 1.16 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.35 | -0.03 | 0.01 | 0.063 | 0.111 | 0.183 | 0.0349 | 20 | 0.07 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.64 | -0.01 | -0.00 | 0.062 | 0.273 | 0.150 | 0.0396 | 452 | 1.23 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.23 | -0.09 | 0.03 | 0.075 | 0.125 | 0.302 | 0.0287 | 56 | 0.11 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.66 | -0.00 | 0.00 | 0.058 | 0.266 | 0.153 | 0.0392 | 421 | 1.12 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.78 | -0.01 | -0.00 | 0.061 | 0.185 | 0.304 | 0.0269 | 3 | 0.00 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 2.00 | -0.14 | -0.00 | 0.078 | 0.036 | 0.111 | 0.0331 | 219 | 0.49 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.17 | 0.50 | 0.00 | 0.040 | 0.170 | 0.165 | 0.0316 | 156 | 1.28 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | 0.02 | -0.55 | -0.00 | 0.029 | 0.065 | 0.250 | 0.0202 | 62 | 0.50 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.40 | 0.00 | 0.00 | 0.017 | 0.396 | 0.111 | 0.0409 | 0 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.42 | -0.01 | -0.00 | 0.079 | 0.257 | 0.195 | 0.0394 | 455 | 0.99 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.70 | 0.01 | -0.00 | 0.071 | 0.154 | 0.069 | 0.0363 | 8 | 0.04 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.84 | -0.04 | 0.00 | 0.105 | 0.269 | 0.232 | 0.0378 | 560 | 0.94 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.39 | 0.03 | -0.00 | 0.080 | 0.104 | 0.277 | 0.0338 | 33 | 0.07 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.36 | -0.02 | -0.00 | 0.085 | 0.261 | 0.133 | 0.0396 | 426 | 0.97 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.01 | 0.12 | -0.00 | 0.106 | 0.076 | 0.417 | 0.0162 | 78 | 0.12 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 1.12 | -0.01 | -0.00 | 0.089 | 0.253 | 0.117 | 0.0395 | 356 | 0.98 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.68 | -0.01 | 0.00 | 0.127 | 0.160 | 0.373 | 0.0195 | 6 | 0.00 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.98 | -0.16 | -0.00 | 0.091 | 0.028 | 0.123 | 0.0336 | 260 | 0.41 | 0.164 | 0.019 |
| slope25_latup_1_10kg | no | 0.10 | 0.46 | 0.00 | 0.053 | 0.165 | 0.226 | 0.0345 | 171 | 1.12 | 0.164 | 0.019 |
| slope25_latdown_1_10kg | no | 0.03 | -0.50 | -0.00 | 0.045 | 0.061 | 0.286 | 0.0166 | 73 | 0.45 | 0.164 | 0.019 |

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
