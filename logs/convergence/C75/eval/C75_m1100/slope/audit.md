# Deployability audit: `~/xterra_high_speed_challenge/logs/convergence/C75/eval/C75_m1100/export/final.pt`

**Gate: FAIL**, 289/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.13 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.136 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.15 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.145 | 0.1 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.148 | 0.1 |
| slope25_down_2_10kg | self-clearance gap | 0.0161 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.149 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.018 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.001 | 0.248 | 0.055 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.35 | -0.00 | -0.00 | 0.043 | 0.139 | 0.072 | 0.0416 | 202 | 0.67 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.04 | 0.00 | 0.00 | 0.023 | 0.141 | 0.072 | 0.0415 | 4 | 0.02 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.20 | -0.00 | 0.00 | 0.051 | 0.185 | 0.023 | 0.0409 | 374 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.80 | 0.01 | 0.00 | 0.041 | 0.036 | 0.127 | 0.0378 | 44 | 0.11 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.17 | -0.01 | 0.00 | 0.049 | 0.197 | 0.132 | 0.0375 | 558 | 0.78 | 0.083 | 0.161 |
| slope15_down_3_0kg | no | 2.61 | -0.02 | 0.00 | 0.045 | 0.022 | 0.152 | 0.0313 | 94 | 0.16 | 0.100 | 0.157 |
| slope15_up_4.19_0kg | no | 3.44 | 0.01 | 0.00 | 0.054 | 0.197 | 0.167 | 0.0359 | 625 | 0.81 | 0.083 | 0.153 |
| slope15_down_4.19_0kg | no | 3.78 | -0.00 | -0.00 | 0.018 | 0.113 | 0.191 | 0.0304 | 149 | 0.18 | 0.100 | 0.141 |
| slope15_traverse_2_0kg | no | 2.00 | -0.01 | -0.00 | 0.043 | 0.026 | 0.094 | 0.0403 | 203 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.19 | 0.73 | 0.00 | 0.016 | 0.126 | 0.176 | 0.0333 | 133 | 0.78 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.07 | -0.92 | -0.00 | 0.007 | 0.064 | 0.171 | 0.0310 | 84 | 0.41 | 0.095 | 0.086 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.238 | 0.114 | 0.0402 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.26 | -0.01 | 0.00 | 0.055 | 0.137 | 0.098 | 0.0402 | 250 | 0.62 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | 0.00 | 0.00 | 0.042 | 0.140 | 0.120 | 0.0398 | 5 | 0.02 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.29 | -0.02 | -0.00 | 0.081 | 0.170 | 0.152 | 0.0400 | 458 | 0.62 | 0.075 | 0.171 |
| slope15_down_2_10kg | no | 1.78 | 0.02 | -0.00 | 0.067 | 0.044 | 0.234 | 0.0398 | 47 | 0.08 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 3.00 | 0.08 | 0.00 | 0.095 | 0.178 | 0.199 | 0.0383 | 666 | 0.69 | 0.075 | 0.154 |
| slope15_down_3_10kg | no | 2.54 | 0.01 | -0.00 | 0.072 | 0.055 | 0.340 | 0.0261 | 121 | 0.15 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 1.22 | -0.03 | 0.00 | 0.076 | 0.116 | 0.125 | 0.0402 | 231 | 0.58 | 0.075 | 0.158 |
| slope15_down_4.19_10kg | no | 3.48 | 0.03 | -0.00 | 0.051 | 0.081 | 0.276 | 0.0261 | 95 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.95 | -0.01 | 0.00 | 0.062 | 0.039 | 0.101 | 0.0395 | 236 | 0.37 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.08 | 0.70 | 0.00 | 0.034 | 0.131 | 0.171 | 0.0292 | 151 | 0.66 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.02 | -0.92 | -0.00 | 0.027 | 0.063 | 0.235 | 0.0291 | 118 | 0.40 | 0.102 | 0.100 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.004 | 0.323 | 0.072 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.47 | -0.00 | 0.00 | 0.052 | 0.200 | 0.103 | 0.0415 | 288 | 0.87 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.83 | 0.00 | -0.00 | 0.041 | 0.125 | 0.014 | 0.0415 | 6 | 0.03 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.27 | 0.00 | 0.00 | 0.058 | 0.227 | 0.103 | 0.0412 | 479 | 0.94 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.55 | 0.01 | -0.01 | 0.054 | 0.044 | 0.121 | 0.0347 | 31 | 0.09 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.72 | -0.00 | -0.00 | 0.061 | 0.246 | 0.151 | 0.0384 | 583 | 0.95 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.27 | -0.03 | 0.00 | 0.065 | 0.048 | 0.259 | 0.0281 | 83 | 0.16 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.16 | -0.02 | -0.00 | 0.055 | 0.229 | 0.167 | 0.0373 | 438 | 0.90 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.54 | 0.00 | -0.00 | 0.057 | 0.132 | 0.310 | 0.0258 | 89 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 2.01 | -0.05 | -0.00 | 0.060 | 0.007 | 0.086 | 0.0372 | 208 | 0.46 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.24 | 0.64 | 0.00 | 0.025 | 0.146 | 0.165 | 0.0354 | 139 | 0.89 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.13 | -0.76 | -0.00 | 0.018 | 0.059 | 0.196 | 0.0286 | 70 | 0.40 | 0.121 | 0.063 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.011 | 0.316 | 0.172 | 0.0405 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.37 | -0.02 | -0.00 | 0.067 | 0.174 | 0.133 | 0.0405 | 345 | 0.78 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.84 | 0.01 | -0.00 | 0.062 | 0.146 | 0.144 | 0.0397 | 5 | 0.02 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.28 | -0.02 | -0.00 | 0.104 | 0.214 | 0.233 | 0.0389 | 575 | 0.78 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.45 | 0.02 | -0.00 | 0.083 | 0.074 | 0.325 | 0.0278 | 58 | 0.12 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.60 | -0.02 | 0.00 | 0.074 | 0.193 | 0.110 | 0.0388 | 392 | 0.76 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.32 | 0.04 | -0.00 | 0.092 | 0.073 | 0.408 | 0.0071 | 116 | 0.15 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 1.15 | -0.05 | -0.00 | 0.081 | 0.154 | 0.120 | 0.0401 | 277 | 0.75 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.64 | -0.00 | -0.00 | 0.077 | 0.118 | 0.331 | 0.0229 | 92 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.92 | -0.03 | 0.00 | 0.077 | 0.042 | 0.077 | 0.0367 | 240 | 0.39 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.12 | 0.61 | 0.00 | 0.042 | 0.145 | 0.165 | 0.0324 | 152 | 0.75 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.05 | -0.71 | -0.00 | 0.033 | 0.056 | 0.251 | 0.0227 | 89 | 0.38 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.005 | 0.400 | 0.053 | 0.0414 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.37 | -0.00 | 0.00 | 0.081 | 0.210 | 0.129 | 0.0400 | 356 | 1.15 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.67 | 0.00 | 0.00 | 0.051 | 0.157 | 0.009 | 0.0412 | 9 | 0.06 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.01 | -0.00 | 0.00 | 0.074 | 0.283 | 0.145 | 0.0400 | 518 | 1.15 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.39 | 0.01 | -0.01 | 0.065 | 0.084 | 0.109 | 0.0359 | 17 | 0.05 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.73 | -0.00 | -0.00 | 0.061 | 0.269 | 0.130 | 0.0406 | 430 | 1.10 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.32 | 0.01 | -0.00 | 0.075 | 0.066 | 0.179 | 0.0314 | 81 | 0.16 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.70 | -0.00 | -0.00 | 0.065 | 0.274 | 0.100 | 0.0404 | 417 | 1.09 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.72 | -0.03 | -0.00 | 0.092 | 0.184 | 0.358 | 0.0248 | 16 | 0.02 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 2.07 | -0.26 | 0.00 | 0.081 | 0.024 | 0.118 | 0.0347 | 205 | 0.44 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.35 | 0.47 | 0.00 | 0.039 | 0.143 | 0.129 | 0.0334 | 140 | 1.05 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.04 | -0.58 | -0.00 | 0.025 | 0.055 | 0.297 | 0.0211 | 65 | 0.49 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | -0.00 | 0.00 | 0.015 | 0.397 | 0.131 | 0.0411 | 1 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.34 | -0.01 | -0.00 | 0.081 | 0.218 | 0.149 | 0.0404 | 421 | 0.97 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.66 | 0.01 | 0.00 | 0.079 | 0.165 | 0.102 | 0.0399 | 5 | 0.02 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.88 | -0.03 | 0.00 | 0.113 | 0.262 | 0.260 | 0.0383 | 574 | 0.94 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.29 | 0.01 | -0.00 | 0.087 | 0.111 | 0.308 | 0.0161 | 40 | 0.10 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.40 | -0.03 | 0.00 | 0.082 | 0.256 | 0.098 | 0.0399 | 435 | 0.96 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 1.99 | 0.04 | -0.00 | 0.105 | 0.105 | 0.440 | 0.0071 | 88 | 0.14 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.96 | -0.01 | 0.00 | 0.090 | 0.238 | 0.113 | 0.0408 | 302 | 0.98 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.77 | 0.10 | -0.01 | 0.101 | 0.163 | 0.386 | 0.0071 | 93 | 0.08 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.97 | -0.16 | -0.00 | 0.097 | 0.046 | 0.097 | 0.0324 | 240 | 0.38 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.17 | 0.46 | 0.00 | 0.054 | 0.148 | 0.228 | 0.0246 | 159 | 0.99 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | 0.01 | -0.51 | -0.00 | 0.044 | 0.054 | 0.302 | 0.0180 | 67 | 0.41 | 0.164 | 0.020 |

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
