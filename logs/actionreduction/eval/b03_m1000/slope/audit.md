# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/actionreduction/eval/b03_m1000/export/final.pt`

**Gate: FAIL**, 288/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.125 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.122 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.143 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.01 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.122 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0162 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.151 | 0.1 |
| slope25_down_2_10kg | self-clearance gap | 0.0123 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0111 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.127 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.0164 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.000 | 0.240 | 0.044 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.30 | 0.00 | 0.00 | 0.038 | 0.144 | 0.083 | 0.0410 | 208 | 0.71 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 0.97 | 0.00 | -0.00 | 0.029 | 0.140 | 0.055 | 0.0414 | 1 | 0.01 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.26 | 0.00 | 0.00 | 0.042 | 0.174 | 0.065 | 0.0394 | 384 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.76 | -0.00 | 0.00 | 0.041 | 0.051 | 0.128 | 0.0374 | 32 | 0.08 | 0.100 | 0.154 |
| slope15_up_3_0kg | no | 3.39 | 0.00 | 0.00 | 0.053 | 0.171 | 0.165 | 0.0387 | 597 | 0.78 | 0.083 | 0.157 |
| slope15_down_3_0kg | no | 2.37 | -0.00 | 0.00 | 0.048 | 0.007 | 0.187 | 0.0352 | 83 | 0.16 | 0.100 | 0.153 |
| slope15_up_4.19_0kg | no | 3.78 | 0.01 | -0.00 | 0.057 | 0.173 | 0.201 | 0.0373 | 689 | 0.81 | 0.083 | 0.154 |
| slope15_down_4.19_0kg | no | 4.00 | 0.00 | -0.00 | 0.010 | 0.097 | 0.184 | 0.0300 | 172 | 0.19 | 0.100 | 0.141 |
| slope15_traverse_2_0kg | no | 1.88 | 0.10 | -0.00 | 0.040 | 0.028 | 0.111 | 0.0382 | 191 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.13 | 0.76 | 0.00 | 0.014 | 0.117 | 0.141 | 0.0331 | 132 | 0.76 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.01 | -0.95 | -0.00 | 0.004 | 0.071 | 0.173 | 0.0309 | 85 | 0.40 | 0.095 | 0.099 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.008 | 0.230 | 0.084 | 0.0403 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.20 | -0.01 | -0.00 | 0.055 | 0.115 | 0.121 | 0.0403 | 256 | 0.66 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 0.96 | 0.00 | -0.00 | 0.044 | 0.143 | 0.101 | 0.0398 | 1 | 0.00 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.36 | -0.02 | -0.00 | 0.079 | 0.150 | 0.171 | 0.0403 | 493 | 0.65 | 0.075 | 0.171 |
| slope15_down_2_10kg | no | 1.63 | 0.02 | -0.00 | 0.069 | 0.079 | 0.310 | 0.0355 | 36 | 0.07 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 2.98 | 0.08 | 0.00 | 0.096 | 0.149 | 0.226 | 0.0383 | 644 | 0.67 | 0.075 | 0.155 |
| slope15_down_3_10kg | no | 2.34 | 0.02 | 0.00 | 0.073 | 0.036 | 0.382 | 0.0316 | 107 | 0.14 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 0.80 | 0.00 | 0.00 | 0.074 | 0.088 | 0.071 | 0.0403 | 146 | 0.57 | 0.075 | 0.168 |
| slope15_down_4.19_10kg | no | 3.78 | -0.03 | -0.00 | 0.039 | 0.092 | 0.180 | 0.0300 | 101 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.86 | 0.01 | 0.00 | 0.058 | 0.026 | 0.086 | 0.0374 | 208 | 0.35 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.05 | 0.67 | 0.00 | 0.036 | 0.098 | 0.199 | 0.0281 | 144 | 0.66 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | 0.02 | -0.93 | -0.00 | 0.026 | 0.081 | 0.234 | 0.0300 | 126 | 0.42 | 0.100 | 0.100 |
| slope20_hold_0kg | no | -0.17 | -0.00 | 0.00 | 0.001 | 0.314 | 0.061 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.39 | -0.01 | 0.00 | 0.058 | 0.183 | 0.088 | 0.0376 | 294 | 0.94 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.70 | 0.00 | 0.00 | 0.048 | 0.142 | 0.053 | 0.0409 | 1 | 0.00 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | 0.00 | -0.00 | 0.060 | 0.206 | 0.138 | 0.0399 | 486 | 0.96 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.43 | -0.00 | 0.00 | 0.058 | 0.060 | 0.200 | 0.0360 | 20 | 0.06 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.77 | 0.00 | 0.00 | 0.068 | 0.208 | 0.209 | 0.0394 | 588 | 0.94 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.13 | 0.00 | 0.00 | 0.067 | 0.030 | 0.280 | 0.0324 | 55 | 0.11 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.08 | 0.00 | -0.00 | 0.050 | 0.200 | 0.185 | 0.0388 | 425 | 0.91 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.60 | 0.00 | 0.00 | 0.033 | 0.132 | 0.250 | 0.0280 | 98 | 0.12 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.88 | 0.09 | -0.00 | 0.053 | 0.012 | 0.163 | 0.0362 | 198 | 0.47 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.16 | 0.66 | 0.00 | 0.022 | 0.132 | 0.161 | 0.0343 | 137 | 0.89 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.07 | -0.76 | -0.00 | 0.016 | 0.055 | 0.202 | 0.0277 | 68 | 0.40 | 0.121 | 0.054 |
| slope20_hold_10kg | no | -0.26 | 0.00 | 0.00 | 0.010 | 0.304 | 0.127 | 0.0410 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.29 | -0.00 | 0.00 | 0.070 | 0.164 | 0.132 | 0.0389 | 344 | 0.83 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.67 | 0.01 | 0.00 | 0.065 | 0.156 | 0.140 | 0.0399 | 1 | 0.00 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.18 | -0.03 | 0.00 | 0.104 | 0.179 | 0.253 | 0.0381 | 557 | 0.79 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.30 | 0.01 | -0.00 | 0.085 | 0.115 | 0.389 | 0.0203 | 40 | 0.09 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 0.95 | -0.00 | -0.00 | 0.073 | 0.150 | 0.060 | 0.0410 | 233 | 0.76 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.01 | 0.05 | 0.00 | 0.095 | 0.098 | 0.498 | 0.0100 | 82 | 0.13 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 0.57 | -0.00 | 0.00 | 0.080 | 0.135 | 0.094 | 0.0408 | 147 | 0.79 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.65 | 0.00 | 0.00 | 0.060 | 0.126 | 0.305 | 0.0258 | 55 | 0.05 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.83 | -0.02 | -0.00 | 0.073 | 0.042 | 0.139 | 0.0346 | 222 | 0.38 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.03 | 0.62 | -0.00 | 0.042 | 0.119 | 0.152 | 0.0323 | 145 | 0.72 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.04 | -0.76 | -0.00 | 0.032 | 0.071 | 0.277 | 0.0263 | 99 | 0.40 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.000 | 0.390 | 0.066 | 0.0415 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.42 | -0.00 | 0.00 | 0.076 | 0.224 | 0.161 | 0.0390 | 391 | 1.22 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.40 | 0.00 | -0.00 | 0.063 | 0.159 | 0.097 | 0.0399 | 0 | 0.00 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 1.99 | 0.00 | 0.00 | 0.076 | 0.254 | 0.201 | 0.0394 | 510 | 1.14 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.12 | 0.00 | 0.01 | 0.068 | 0.141 | 0.302 | 0.0339 | 15 | 0.06 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.65 | -0.00 | 0.00 | 0.063 | 0.245 | 0.138 | 0.0406 | 427 | 1.15 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.02 | 0.01 | 0.01 | 0.072 | 0.132 | 0.321 | 0.0289 | 35 | 0.08 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.67 | 0.00 | -0.00 | 0.061 | 0.250 | 0.091 | 0.0398 | 417 | 1.11 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 4.07 | 0.05 | -0.01 | 0.041 | 0.238 | 0.387 | 0.0162 | 69 | 0.07 | 0.158 | 0.051 |
| slope25_traverse_2_0kg | no | 1.85 | -0.08 | 0.00 | 0.073 | 0.016 | 0.167 | 0.0353 | 191 | 0.46 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.22 | 0.50 | 0.00 | 0.033 | 0.133 | 0.153 | 0.0342 | 151 | 1.20 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.04 | -0.58 | 0.00 | 0.025 | 0.050 | 0.272 | 0.0222 | 61 | 0.46 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | 0.00 | 0.01 | 0.013 | 0.377 | 0.153 | 0.0415 | 1 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.35 | -0.02 | -0.02 | 0.087 | 0.232 | 0.201 | 0.0383 | 447 | 1.03 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.44 | -0.00 | 0.00 | 0.086 | 0.177 | 0.157 | 0.0399 | 1 | 0.01 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.79 | -0.03 | 0.00 | 0.115 | 0.221 | 0.288 | 0.0373 | 565 | 0.98 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.04 | -0.00 | 0.01 | 0.100 | 0.169 | 0.289 | 0.0123 | 5 | 0.02 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.00 | -0.03 | -0.01 | 0.086 | 0.226 | 0.105 | 0.0412 | 311 | 0.96 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.06 | -0.01 | -0.00 | 0.103 | 0.181 | 0.424 | 0.0071 | 52 | 0.08 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.49 | -0.01 | -0.01 | 0.091 | 0.196 | 0.116 | 0.0411 | 168 | 1.07 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 4.35 | -0.00 | 0.02 | 0.068 | 0.274 | 0.400 | 0.0111 | 84 | 0.06 | 0.215 | 0.006 |
| slope25_traverse_2_10kg | no | 1.83 | -0.14 | 0.00 | 0.091 | 0.058 | 0.162 | 0.0307 | 231 | 0.39 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.04 | 0.45 | 0.00 | 0.053 | 0.115 | 0.176 | 0.0308 | 154 | 1.04 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | -0.01 | -0.51 | -0.00 | 0.043 | 0.063 | 0.298 | 0.0164 | 67 | 0.40 | 0.164 | 0.020 |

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
