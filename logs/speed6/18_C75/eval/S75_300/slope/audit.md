# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/speed6/18_C75/eval/S75_300/export/final.pt`

**Gate: FAIL**, 288/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.116 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.119 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.138 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0131 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.121 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0161 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.148 | 0.1 |
| slope25_latdown_1_0kg | self-clearance gap | 0.0195 | 0.02 |
| slope25_down_2_10kg | self-clearance gap | 0.0137 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0072 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0154 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.123 | 0.1 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | -0.00 | 0.001 | 0.243 | 0.048 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.28 | -0.00 | -0.00 | 0.039 | 0.137 | 0.081 | 0.0410 | 204 | 0.71 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 0.96 | -0.00 | -0.00 | 0.029 | 0.141 | 0.053 | 0.0415 | 1 | 0.01 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.21 | 0.00 | -0.00 | 0.042 | 0.173 | 0.071 | 0.0394 | 379 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.66 | 0.02 | 0.00 | 0.041 | 0.059 | 0.242 | 0.0367 | 31 | 0.08 | 0.100 | 0.147 |
| slope15_up_3_0kg | no | 3.40 | -0.00 | 0.00 | 0.052 | 0.171 | 0.166 | 0.0385 | 599 | 0.78 | 0.083 | 0.158 |
| slope15_down_3_0kg | no | 2.31 | 0.02 | -0.00 | 0.046 | 0.033 | 0.317 | 0.0330 | 81 | 0.16 | 0.100 | 0.134 |
| slope15_up_4.19_0kg | no | 3.78 | -0.01 | -0.00 | 0.056 | 0.173 | 0.200 | 0.0376 | 689 | 0.81 | 0.083 | 0.152 |
| slope15_down_4.19_0kg | no | 3.91 | -0.00 | -0.00 | 0.010 | 0.096 | 0.215 | 0.0289 | 169 | 0.19 | 0.100 | 0.138 |
| slope15_traverse_2_0kg | no | 1.85 | 0.10 | -0.00 | 0.040 | 0.025 | 0.113 | 0.0384 | 188 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.15 | 0.76 | -0.00 | 0.015 | 0.110 | 0.145 | 0.0328 | 131 | 0.74 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.01 | -0.95 | 0.00 | 0.004 | 0.066 | 0.175 | 0.0313 | 84 | 0.39 | 0.094 | 0.099 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.233 | 0.088 | 0.0404 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.19 | -0.01 | -0.00 | 0.056 | 0.114 | 0.123 | 0.0404 | 252 | 0.65 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 0.95 | 0.00 | -0.00 | 0.044 | 0.143 | 0.098 | 0.0398 | 1 | 0.00 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.36 | -0.03 | -0.00 | 0.079 | 0.148 | 0.171 | 0.0402 | 493 | 0.65 | 0.075 | 0.170 |
| slope15_down_2_10kg | no | 1.65 | 0.01 | -0.00 | 0.065 | 0.077 | 0.287 | 0.0360 | 37 | 0.07 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 2.98 | 0.09 | 0.00 | 0.097 | 0.145 | 0.228 | 0.0387 | 643 | 0.67 | 0.075 | 0.157 |
| slope15_down_3_10kg | no | 2.34 | 0.02 | 0.00 | 0.070 | 0.041 | 0.366 | 0.0320 | 104 | 0.14 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 0.79 | 0.00 | 0.00 | 0.075 | 0.082 | 0.081 | 0.0404 | 146 | 0.57 | 0.075 | 0.168 |
| slope15_down_4.19_10kg | no | 3.70 | -0.04 | 0.00 | 0.039 | 0.088 | 0.194 | 0.0302 | 98 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.84 | 0.02 | 0.00 | 0.058 | 0.024 | 0.094 | 0.0376 | 207 | 0.35 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.03 | 0.67 | -0.00 | 0.036 | 0.096 | 0.206 | 0.0275 | 147 | 0.67 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | 0.01 | -0.93 | -0.00 | 0.026 | 0.078 | 0.239 | 0.0295 | 125 | 0.42 | 0.100 | 0.100 |
| slope20_hold_0kg | no | -0.17 | 0.00 | 0.00 | 0.001 | 0.316 | 0.067 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.38 | 0.00 | 0.01 | 0.057 | 0.184 | 0.078 | 0.0380 | 288 | 0.93 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.70 | -0.00 | -0.00 | 0.048 | 0.143 | 0.040 | 0.0408 | 1 | 0.00 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | -0.01 | -0.00 | 0.061 | 0.205 | 0.145 | 0.0398 | 486 | 0.95 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.46 | -0.01 | 0.00 | 0.054 | 0.084 | 0.216 | 0.0360 | 35 | 0.11 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.77 | -0.02 | -0.00 | 0.069 | 0.204 | 0.215 | 0.0391 | 593 | 0.95 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.13 | 0.03 | 0.00 | 0.057 | 0.089 | 0.380 | 0.0301 | 87 | 0.18 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.11 | -0.00 | 0.00 | 0.051 | 0.197 | 0.191 | 0.0386 | 438 | 0.92 | 0.113 | 0.138 |
| slope20_down_4.19_0kg | no | 3.57 | 0.01 | -0.00 | 0.035 | 0.134 | 0.268 | 0.0276 | 88 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.85 | 0.10 | -0.00 | 0.053 | 0.011 | 0.167 | 0.0363 | 196 | 0.47 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.18 | 0.66 | 0.00 | 0.023 | 0.126 | 0.159 | 0.0338 | 136 | 0.88 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.14 | -0.75 | -0.00 | 0.018 | 0.048 | 0.183 | 0.0299 | 62 | 0.36 | 0.121 | 0.055 |
| slope20_hold_10kg | no | -0.26 | 0.00 | 0.00 | 0.010 | 0.306 | 0.130 | 0.0410 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.29 | -0.00 | 0.00 | 0.070 | 0.162 | 0.138 | 0.0393 | 343 | 0.82 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.69 | 0.01 | -0.00 | 0.064 | 0.153 | 0.145 | 0.0399 | 1 | 0.00 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.20 | -0.03 | 0.00 | 0.107 | 0.175 | 0.263 | 0.0378 | 570 | 0.80 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.31 | 0.01 | -0.00 | 0.082 | 0.115 | 0.366 | 0.0230 | 38 | 0.09 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.70 | -0.01 | 0.00 | 0.070 | 0.198 | 0.077 | 0.0410 | 434 | 0.79 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.04 | 0.04 | 0.00 | 0.090 | 0.097 | 0.476 | 0.0131 | 88 | 0.13 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 0.54 | -0.00 | 0.00 | 0.080 | 0.128 | 0.101 | 0.0410 | 144 | 0.82 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.75 | -0.07 | 0.00 | 0.064 | 0.123 | 0.345 | 0.0251 | 92 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.81 | -0.02 | -0.00 | 0.073 | 0.040 | 0.133 | 0.0348 | 219 | 0.37 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.03 | 0.62 | 0.00 | 0.043 | 0.117 | 0.153 | 0.0326 | 150 | 0.74 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.05 | -0.77 | -0.00 | 0.033 | 0.070 | 0.290 | 0.0252 | 98 | 0.39 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | 0.00 | 0.00 | 0.001 | 0.390 | 0.075 | 0.0415 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.41 | 0.02 | 0.00 | 0.070 | 0.241 | 0.153 | 0.0345 | 354 | 1.12 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.44 | 0.00 | 0.00 | 0.063 | 0.158 | 0.084 | 0.0407 | 0 | 0.00 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 1.99 | -0.01 | -0.00 | 0.080 | 0.249 | 0.203 | 0.0401 | 519 | 1.16 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.07 | 0.01 | 0.01 | 0.067 | 0.149 | 0.278 | 0.0347 | 8 | 0.03 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.66 | -0.00 | 0.00 | 0.066 | 0.242 | 0.150 | 0.0399 | 440 | 1.17 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.02 | 0.03 | 0.01 | 0.070 | 0.159 | 0.338 | 0.0286 | 45 | 0.10 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.67 | 0.00 | -0.00 | 0.061 | 0.247 | 0.093 | 0.0403 | 417 | 1.11 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 4.01 | -0.01 | -0.01 | 0.043 | 0.241 | 0.405 | 0.0161 | 58 | 0.06 | 0.158 | 0.053 |
| slope25_traverse_2_0kg | no | 1.84 | -0.07 | 0.00 | 0.072 | 0.014 | 0.169 | 0.0355 | 191 | 0.46 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.23 | 0.50 | 0.00 | 0.035 | 0.131 | 0.150 | 0.0336 | 148 | 1.17 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.06 | -0.62 | -0.00 | 0.023 | 0.048 | 0.292 | 0.0195 | 70 | 0.50 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | 0.00 | 0.01 | 0.013 | 0.376 | 0.157 | 0.0414 | 1 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.33 | 0.02 | -0.02 | 0.088 | 0.213 | 0.186 | 0.0383 | 440 | 1.02 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.45 | 0.00 | 0.00 | 0.086 | 0.175 | 0.163 | 0.0399 | 1 | 0.01 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.79 | -0.04 | -0.00 | 0.118 | 0.217 | 0.297 | 0.0367 | 556 | 0.96 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.07 | -0.00 | 0.00 | 0.097 | 0.170 | 0.293 | 0.0137 | 8 | 0.02 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 0.96 | -0.03 | -0.00 | 0.087 | 0.217 | 0.099 | 0.0414 | 306 | 0.99 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 1.94 | 0.02 | 0.00 | 0.098 | 0.165 | 0.411 | 0.0072 | 55 | 0.09 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.46 | -0.01 | -0.01 | 0.091 | 0.188 | 0.122 | 0.0411 | 160 | 1.07 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 4.29 | -0.05 | -0.01 | 0.067 | 0.266 | 0.415 | 0.0154 | 70 | 0.05 | 0.215 | 0.017 |
| slope25_traverse_2_10kg | no | 1.81 | -0.14 | 0.00 | 0.090 | 0.052 | 0.160 | 0.0302 | 231 | 0.39 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.05 | 0.43 | 0.00 | 0.053 | 0.111 | 0.186 | 0.0320 | 158 | 1.12 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | -0.05 | -0.49 | 0.00 | 0.047 | 0.054 | 0.292 | 0.0203 | 62 | 0.39 | 0.164 | 0.020 |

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
