# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/speed6/18_E75/eval/E75_300/export/final.pt`

**Gate: FAIL**, 291/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.116 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.121 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.129 | 0.1 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.129 | 0.1 |
| slope20_latdown_1_10kg | self-clearance gap | 0.0191 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.125 | 0.1 |
| slope25_latdown_1_0kg | self-clearance gap | 0.0183 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.118 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.0163 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | -0.00 | -0.00 | 0.001 | 0.250 | 0.034 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.27 | -0.00 | -0.00 | 0.034 | 0.148 | 0.056 | 0.0385 | 208 | 0.73 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 0.97 | 0.00 | 0.00 | 0.029 | 0.144 | 0.061 | 0.0415 | 0 | 0.00 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.41 | -0.00 | 0.00 | 0.039 | 0.170 | 0.118 | 0.0383 | 429 | 0.79 | 0.083 | 0.167 |
| slope15_down_2_0kg | no | 1.94 | -0.02 | -0.00 | 0.043 | 0.045 | 0.057 | 0.0384 | 20 | 0.05 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.51 | -0.00 | -0.00 | 0.044 | 0.179 | 0.154 | 0.0372 | 601 | 0.76 | 0.083 | 0.156 |
| slope15_down_3_0kg | no | 2.58 | -0.04 | 0.00 | 0.042 | 0.015 | 0.221 | 0.0320 | 85 | 0.15 | 0.100 | 0.145 |
| slope15_up_4.19_0kg | no | 3.67 | 0.01 | 0.00 | 0.046 | 0.173 | 0.170 | 0.0364 | 660 | 0.80 | 0.083 | 0.155 |
| slope15_down_4.19_0kg | no | 3.46 | -0.04 | 0.00 | 0.024 | 0.081 | 0.209 | 0.0288 | 132 | 0.17 | 0.100 | 0.152 |
| slope15_traverse_2_0kg | no | 1.90 | 0.05 | 0.00 | 0.039 | 0.024 | 0.098 | 0.0390 | 196 | 0.46 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.11 | 0.73 | 0.00 | 0.012 | 0.106 | 0.126 | 0.0352 | 118 | 0.71 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.02 | -0.86 | -0.00 | 0.006 | 0.037 | 0.209 | 0.0296 | 84 | 0.44 | 0.094 | 0.096 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.008 | 0.239 | 0.064 | 0.0400 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.21 | -0.00 | -0.00 | 0.052 | 0.117 | 0.083 | 0.0400 | 251 | 0.64 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 0.99 | 0.00 | 0.00 | 0.044 | 0.154 | 0.114 | 0.0398 | 1 | 0.00 | 0.149 | 0.111 |
| slope15_up_2_10kg | no | 2.48 | -0.00 | 0.00 | 0.076 | 0.153 | 0.169 | 0.0400 | 514 | 0.64 | 0.075 | 0.171 |
| slope15_down_2_10kg | no | 1.94 | 0.01 | 0.00 | 0.065 | 0.061 | 0.085 | 0.0398 | 19 | 0.03 | 0.149 | 0.111 |
| slope15_up_3_10kg | no | 3.05 | 0.06 | 0.00 | 0.088 | 0.151 | 0.200 | 0.0386 | 642 | 0.65 | 0.075 | 0.158 |
| slope15_down_3_10kg | no | 2.58 | 0.04 | -0.00 | 0.068 | 0.026 | 0.324 | 0.0315 | 97 | 0.12 | 0.149 | 0.111 |
| slope15_up_4.19_10kg | no | 0.91 | -0.00 | -0.00 | 0.073 | 0.073 | 0.071 | 0.0400 | 172 | 0.58 | 0.075 | 0.163 |
| slope15_down_4.19_10kg | no | 3.40 | 0.03 | -0.00 | 0.052 | 0.076 | 0.280 | 0.0263 | 89 | 0.08 | 0.149 | 0.111 |
| slope15_traverse_2_10kg | no | 1.89 | -0.01 | 0.00 | 0.055 | 0.008 | 0.105 | 0.0381 | 210 | 0.34 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.04 | 0.70 | -0.00 | 0.027 | 0.109 | 0.155 | 0.0330 | 137 | 0.60 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.01 | -0.83 | -0.00 | 0.026 | 0.048 | 0.297 | 0.0262 | 116 | 0.43 | 0.098 | 0.101 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.001 | 0.329 | 0.047 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.31 | -0.01 | -0.00 | 0.049 | 0.194 | 0.100 | 0.0362 | 273 | 0.92 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.82 | 0.00 | -0.00 | 0.047 | 0.157 | 0.058 | 0.0411 | 0 | 0.00 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.42 | 0.01 | 0.00 | 0.056 | 0.220 | 0.148 | 0.0406 | 509 | 0.94 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.77 | -0.01 | 0.00 | 0.054 | 0.064 | 0.125 | 0.0379 | 17 | 0.04 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.85 | 0.00 | -0.00 | 0.062 | 0.210 | 0.186 | 0.0396 | 589 | 0.92 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.43 | -0.03 | 0.00 | 0.051 | 0.049 | 0.243 | 0.0316 | 67 | 0.12 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 1.99 | 0.00 | -0.00 | 0.046 | 0.195 | 0.145 | 0.0398 | 401 | 0.90 | 0.115 | 0.137 |
| slope20_down_4.19_0kg | no | 3.51 | 0.00 | -0.00 | 0.045 | 0.133 | 0.275 | 0.0272 | 62 | 0.08 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.90 | 0.06 | 0.00 | 0.054 | 0.012 | 0.140 | 0.0368 | 211 | 0.49 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.12 | 0.63 | -0.00 | 0.021 | 0.116 | 0.145 | 0.0359 | 127 | 0.87 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.11 | -0.68 | -0.00 | 0.018 | 0.027 | 0.224 | 0.0271 | 65 | 0.42 | 0.121 | 0.065 |
| slope20_hold_10kg | no | -0.26 | -0.00 | 0.00 | 0.011 | 0.316 | 0.104 | 0.0404 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.25 | -0.01 | 0.00 | 0.067 | 0.170 | 0.171 | 0.0375 | 326 | 0.81 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.85 | 0.01 | 0.00 | 0.062 | 0.174 | 0.175 | 0.0398 | 1 | 0.00 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.25 | -0.02 | -0.00 | 0.098 | 0.186 | 0.228 | 0.0385 | 561 | 0.77 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.67 | 0.02 | 0.00 | 0.077 | 0.096 | 0.281 | 0.0388 | 30 | 0.06 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 0.97 | 0.01 | 0.00 | 0.072 | 0.128 | 0.085 | 0.0404 | 241 | 0.77 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.42 | 0.06 | -0.00 | 0.077 | 0.079 | 0.422 | 0.0305 | 97 | 0.12 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 0.68 | 0.00 | 0.00 | 0.079 | 0.112 | 0.108 | 0.0404 | 177 | 0.81 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.61 | -0.04 | 0.01 | 0.068 | 0.134 | 0.371 | 0.0248 | 77 | 0.07 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.86 | -0.01 | -0.00 | 0.070 | 0.024 | 0.107 | 0.0360 | 219 | 0.37 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.02 | 0.59 | -0.00 | 0.036 | 0.121 | 0.155 | 0.0342 | 137 | 0.71 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.01 | -0.69 | -0.00 | 0.032 | 0.041 | 0.345 | 0.0191 | 94 | 0.42 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.002 | 0.402 | 0.055 | 0.0415 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.42 | 0.02 | -0.01 | 0.067 | 0.248 | 0.164 | 0.0333 | 380 | 1.19 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.63 | -0.00 | -0.00 | 0.062 | 0.170 | 0.045 | 0.0403 | 0 | 0.00 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.04 | 0.02 | 0.00 | 0.075 | 0.252 | 0.186 | 0.0402 | 507 | 1.11 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.49 | -0.02 | -0.00 | 0.061 | 0.121 | 0.199 | 0.0374 | 18 | 0.05 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.63 | 0.00 | -0.00 | 0.063 | 0.240 | 0.103 | 0.0412 | 408 | 1.11 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.30 | -0.03 | -0.00 | 0.057 | 0.149 | 0.273 | 0.0288 | 51 | 0.10 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.66 | -0.00 | -0.00 | 0.059 | 0.244 | 0.087 | 0.0408 | 417 | 1.12 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.88 | -0.01 | 0.00 | 0.050 | 0.202 | 0.304 | 0.0261 | 39 | 0.04 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 1.86 | -0.11 | -0.00 | 0.074 | 0.026 | 0.112 | 0.0367 | 211 | 0.51 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.10 | 0.46 | -0.00 | 0.034 | 0.107 | 0.135 | 0.0347 | 142 | 1.32 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | 0.00 | -0.53 | 0.00 | 0.024 | 0.039 | 0.303 | 0.0183 | 63 | 0.53 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.42 | -0.00 | 0.00 | 0.015 | 0.384 | 0.125 | 0.0415 | 1 | 0.01 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.31 | 0.03 | 0.00 | 0.087 | 0.220 | 0.184 | 0.0390 | 425 | 1.00 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.66 | -0.01 | 0.01 | 0.081 | 0.186 | 0.196 | 0.0398 | 1 | 0.00 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.83 | -0.02 | -0.00 | 0.106 | 0.230 | 0.264 | 0.0376 | 543 | 0.92 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.49 | 0.01 | 0.01 | 0.084 | 0.125 | 0.145 | 0.0396 | 8 | 0.02 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 0.94 | -0.00 | -0.00 | 0.086 | 0.187 | 0.102 | 0.0415 | 308 | 1.01 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.36 | 0.02 | 0.01 | 0.082 | 0.140 | 0.373 | 0.0279 | 66 | 0.09 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.63 | 0.00 | 0.00 | 0.090 | 0.170 | 0.105 | 0.0414 | 215 | 1.05 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 4.03 | 0.06 | -0.00 | 0.078 | 0.211 | 0.368 | 0.0210 | 57 | 0.04 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.84 | -0.14 | -0.00 | 0.088 | 0.040 | 0.134 | 0.0306 | 241 | 0.41 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.01 | 0.42 | 0.00 | 0.047 | 0.102 | 0.164 | 0.0323 | 144 | 1.05 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | 0.01 | -0.47 | 0.00 | 0.044 | 0.044 | 0.351 | 0.0163 | 65 | 0.43 | 0.164 | 0.020 |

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
