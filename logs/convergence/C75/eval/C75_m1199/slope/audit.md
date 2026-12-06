# Deployability audit: `~/xterra_high_speed_challenge/logs/convergence/C75/eval/C75_m1199/export/final.pt`

**Gate: FAIL**, 284/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.132 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.144 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.15 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.147 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0192 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.149 | 0.1 |
| slope25_down_1_10kg | no knee/base ground touch | 4 | 0 |
| slope25_down_2_10kg | self-clearance gap | 0.0143 | 0.02 |
| slope25_down_2_10kg | no knee/base ground touch | 3 | 0 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_3_10kg | no knee/base ground touch | 2 | 0 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0075 | 0.02 |
| slope25_down_4.19_10kg | no knee/base ground touch | 2 | 0 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.151 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.0167 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | -0.00 | -0.00 | 0.001 | 0.247 | 0.053 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.35 | 0.00 | 0.00 | 0.044 | 0.135 | 0.073 | 0.0416 | 203 | 0.67 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.05 | -0.00 | 0.00 | 0.023 | 0.139 | 0.071 | 0.0416 | 5 | 0.02 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.20 | -0.00 | -0.00 | 0.051 | 0.184 | 0.024 | 0.0410 | 374 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.80 | 0.02 | 0.00 | 0.042 | 0.032 | 0.128 | 0.0373 | 45 | 0.11 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.17 | 0.02 | 0.00 | 0.049 | 0.197 | 0.137 | 0.0372 | 555 | 0.78 | 0.083 | 0.160 |
| slope15_down_3_0kg | no | 2.61 | -0.02 | 0.00 | 0.046 | 0.023 | 0.143 | 0.0333 | 99 | 0.17 | 0.100 | 0.159 |
| slope15_up_4.19_0kg | no | 3.42 | 0.01 | 0.00 | 0.055 | 0.197 | 0.173 | 0.0358 | 622 | 0.81 | 0.083 | 0.156 |
| slope15_down_4.19_0kg | no | 3.45 | -0.00 | 0.00 | 0.017 | 0.110 | 0.167 | 0.0316 | 113 | 0.15 | 0.100 | 0.142 |
| slope15_traverse_2_0kg | no | 1.99 | 0.01 | -0.00 | 0.043 | 0.026 | 0.097 | 0.0401 | 202 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.20 | 0.74 | -0.00 | 0.016 | 0.126 | 0.175 | 0.0323 | 135 | 0.78 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.08 | -0.93 | -0.00 | 0.006 | 0.068 | 0.174 | 0.0303 | 85 | 0.40 | 0.095 | 0.092 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.239 | 0.114 | 0.0402 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.25 | -0.01 | 0.00 | 0.056 | 0.132 | 0.096 | 0.0402 | 250 | 0.62 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | 0.00 | 0.00 | 0.042 | 0.140 | 0.114 | 0.0398 | 5 | 0.02 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.30 | -0.02 | -0.00 | 0.080 | 0.170 | 0.151 | 0.0402 | 460 | 0.62 | 0.075 | 0.170 |
| slope15_down_2_10kg | no | 1.78 | 0.02 | -0.00 | 0.067 | 0.044 | 0.252 | 0.0393 | 52 | 0.09 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 2.98 | 0.08 | 0.00 | 0.095 | 0.179 | 0.197 | 0.0381 | 664 | 0.69 | 0.075 | 0.154 |
| slope15_down_3_10kg | no | 2.55 | 0.01 | 0.00 | 0.073 | 0.053 | 0.346 | 0.0261 | 126 | 0.15 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 1.19 | -0.03 | 0.00 | 0.076 | 0.115 | 0.119 | 0.0402 | 224 | 0.58 | 0.075 | 0.159 |
| slope15_down_4.19_10kg | no | 3.50 | 0.05 | 0.00 | 0.050 | 0.084 | 0.275 | 0.0273 | 94 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.94 | -0.01 | 0.00 | 0.062 | 0.039 | 0.107 | 0.0395 | 235 | 0.38 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.08 | 0.71 | -0.00 | 0.035 | 0.129 | 0.177 | 0.0240 | 153 | 0.66 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.02 | -0.93 | -0.00 | 0.027 | 0.067 | 0.234 | 0.0287 | 119 | 0.40 | 0.102 | 0.100 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.004 | 0.322 | 0.068 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.48 | -0.00 | 0.00 | 0.053 | 0.194 | 0.102 | 0.0415 | 289 | 0.87 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.83 | 0.00 | -0.00 | 0.043 | 0.116 | 0.058 | 0.0411 | 7 | 0.04 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.28 | 0.00 | 0.00 | 0.058 | 0.226 | 0.105 | 0.0412 | 483 | 0.94 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.54 | 0.01 | -0.01 | 0.056 | 0.036 | 0.137 | 0.0356 | 33 | 0.10 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.69 | 0.00 | 0.00 | 0.061 | 0.243 | 0.156 | 0.0384 | 579 | 0.96 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.28 | -0.04 | 0.01 | 0.066 | 0.045 | 0.271 | 0.0273 | 84 | 0.16 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.16 | 0.01 | 0.00 | 0.055 | 0.230 | 0.166 | 0.0373 | 437 | 0.90 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.54 | -0.00 | 0.00 | 0.054 | 0.138 | 0.308 | 0.0258 | 92 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.99 | -0.03 | -0.00 | 0.060 | 0.008 | 0.098 | 0.0368 | 206 | 0.46 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.24 | 0.65 | 0.00 | 0.026 | 0.146 | 0.149 | 0.0346 | 139 | 0.88 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.15 | -0.77 | 0.00 | 0.016 | 0.066 | 0.203 | 0.0282 | 73 | 0.41 | 0.121 | 0.062 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.011 | 0.316 | 0.177 | 0.0405 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.37 | -0.02 | -0.00 | 0.067 | 0.168 | 0.129 | 0.0405 | 346 | 0.78 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.84 | 0.01 | -0.00 | 0.063 | 0.143 | 0.129 | 0.0398 | 6 | 0.02 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.27 | -0.01 | -0.00 | 0.103 | 0.213 | 0.234 | 0.0390 | 579 | 0.79 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.44 | 0.02 | -0.00 | 0.084 | 0.070 | 0.331 | 0.0253 | 63 | 0.13 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.59 | -0.02 | 0.00 | 0.074 | 0.192 | 0.099 | 0.0391 | 395 | 0.77 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.36 | 0.04 | -0.00 | 0.092 | 0.072 | 0.404 | 0.0071 | 121 | 0.16 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 1.13 | -0.05 | -0.00 | 0.082 | 0.152 | 0.119 | 0.0404 | 273 | 0.74 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.63 | 0.01 | -0.00 | 0.076 | 0.119 | 0.318 | 0.0237 | 96 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.90 | -0.03 | -0.00 | 0.077 | 0.039 | 0.091 | 0.0366 | 239 | 0.39 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.11 | 0.62 | 0.00 | 0.042 | 0.146 | 0.164 | 0.0316 | 157 | 0.76 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.05 | -0.72 | -0.00 | 0.031 | 0.060 | 0.256 | 0.0220 | 88 | 0.38 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.005 | 0.398 | 0.055 | 0.0415 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.38 | 0.00 | 0.00 | 0.081 | 0.202 | 0.131 | 0.0400 | 357 | 1.15 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.66 | 0.00 | 0.00 | 0.052 | 0.153 | 0.016 | 0.0410 | 11 | 0.07 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.02 | 0.00 | 0.00 | 0.073 | 0.283 | 0.146 | 0.0403 | 518 | 1.14 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.36 | 0.02 | -0.01 | 0.067 | 0.083 | 0.147 | 0.0347 | 17 | 0.06 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.72 | 0.00 | -0.00 | 0.061 | 0.267 | 0.122 | 0.0407 | 429 | 1.11 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.39 | -0.01 | 0.00 | 0.078 | 0.065 | 0.172 | 0.0316 | 87 | 0.16 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.70 | -0.00 | 0.00 | 0.065 | 0.273 | 0.092 | 0.0406 | 418 | 1.09 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.89 | 0.00 | -0.02 | 0.071 | 0.217 | 0.369 | 0.0192 | 35 | 0.04 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 2.04 | -0.25 | 0.00 | 0.081 | 0.025 | 0.121 | 0.0336 | 208 | 0.45 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.32 | 0.49 | 0.00 | 0.041 | 0.145 | 0.138 | 0.0329 | 139 | 1.05 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.05 | -0.61 | -0.00 | 0.023 | 0.061 | 0.291 | 0.0209 | 66 | 0.48 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | -0.00 | 0.00 | 0.017 | 0.392 | 0.139 | 0.0412 | 0 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.35 | -0.01 | -0.00 | 0.081 | 0.213 | 0.146 | 0.0405 | 425 | 0.97 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.67 | 0.01 | -0.00 | 0.079 | 0.161 | 0.102 | 0.0400 | 6 | 0.03 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.88 | -0.02 | 0.00 | 0.112 | 0.261 | 0.262 | 0.0384 | 578 | 0.95 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.31 | 0.01 | -0.00 | 0.089 | 0.103 | 0.314 | 0.0143 | 43 | 0.10 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.34 | -0.02 | -0.00 | 0.082 | 0.250 | 0.099 | 0.0405 | 417 | 0.96 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.20 | 0.03 | 0.00 | 0.107 | 0.124 | 0.454 | 0.0071 | 94 | 0.13 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.91 | -0.01 | 0.00 | 0.090 | 0.231 | 0.121 | 0.0411 | 291 | 0.99 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.75 | 0.04 | -0.01 | 0.104 | 0.181 | 0.425 | 0.0075 | 78 | 0.06 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.95 | -0.15 | -0.00 | 0.096 | 0.042 | 0.093 | 0.0316 | 247 | 0.39 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.16 | 0.48 | -0.00 | 0.054 | 0.153 | 0.213 | 0.0340 | 161 | 0.98 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | 0.01 | -0.52 | -0.00 | 0.043 | 0.056 | 0.302 | 0.0167 | 70 | 0.42 | 0.164 | 0.020 |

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
