# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/actionreduction/eval/b3_m1000/export/final.pt`

**Gate: FAIL**, 288/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.117 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.117 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.138 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0157 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.12 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0186 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.148 | 0.1 |
| slope25_latdown_1_0kg | self-clearance gap | 0.0189 | 0.02 |
| slope25_down_2_10kg | self-clearance gap | 0.0136 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0073 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.014 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.122 | 0.1 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | -0.00 | 0.001 | 0.243 | 0.047 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.28 | 0.00 | 0.00 | 0.039 | 0.137 | 0.082 | 0.0410 | 203 | 0.71 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 0.96 | 0.00 | 0.00 | 0.029 | 0.139 | 0.052 | 0.0415 | 1 | 0.01 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.20 | -0.00 | 0.00 | 0.042 | 0.173 | 0.070 | 0.0392 | 376 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.65 | 0.02 | 0.00 | 0.041 | 0.058 | 0.254 | 0.0367 | 31 | 0.08 | 0.100 | 0.146 |
| slope15_up_3_0kg | no | 3.39 | 0.00 | 0.00 | 0.053 | 0.171 | 0.163 | 0.0385 | 595 | 0.78 | 0.083 | 0.157 |
| slope15_down_3_0kg | no | 2.31 | 0.02 | -0.00 | 0.046 | 0.032 | 0.318 | 0.0329 | 81 | 0.16 | 0.100 | 0.133 |
| slope15_up_4.19_0kg | no | 3.78 | 0.01 | 0.00 | 0.056 | 0.172 | 0.200 | 0.0375 | 691 | 0.81 | 0.083 | 0.152 |
| slope15_down_4.19_0kg | no | 3.87 | 0.00 | 0.00 | 0.010 | 0.098 | 0.229 | 0.0277 | 165 | 0.19 | 0.100 | 0.129 |
| slope15_traverse_2_0kg | no | 1.85 | 0.11 | -0.00 | 0.040 | 0.024 | 0.111 | 0.0382 | 189 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.14 | 0.76 | 0.00 | 0.015 | 0.110 | 0.144 | 0.0328 | 131 | 0.75 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.01 | -0.95 | 0.00 | 0.005 | 0.066 | 0.174 | 0.0313 | 85 | 0.40 | 0.094 | 0.099 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.232 | 0.089 | 0.0404 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.19 | -0.01 | -0.00 | 0.055 | 0.114 | 0.125 | 0.0404 | 251 | 0.65 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 0.95 | 0.00 | -0.00 | 0.044 | 0.140 | 0.100 | 0.0398 | 1 | 0.00 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.34 | -0.02 | -0.00 | 0.078 | 0.150 | 0.162 | 0.0404 | 487 | 0.64 | 0.075 | 0.169 |
| slope15_down_2_10kg | no | 1.64 | 0.01 | -0.00 | 0.066 | 0.077 | 0.282 | 0.0363 | 37 | 0.07 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 2.97 | 0.09 | 0.00 | 0.096 | 0.147 | 0.226 | 0.0385 | 642 | 0.67 | 0.075 | 0.156 |
| slope15_down_3_10kg | no | 2.34 | 0.02 | 0.00 | 0.070 | 0.041 | 0.364 | 0.0320 | 103 | 0.14 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 0.80 | 0.00 | 0.00 | 0.074 | 0.084 | 0.079 | 0.0403 | 147 | 0.57 | 0.075 | 0.168 |
| slope15_down_4.19_10kg | no | 3.67 | -0.03 | 0.00 | 0.039 | 0.088 | 0.197 | 0.0277 | 95 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.84 | 0.02 | 0.00 | 0.058 | 0.028 | 0.095 | 0.0375 | 207 | 0.35 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.03 | 0.67 | -0.00 | 0.036 | 0.095 | 0.209 | 0.0268 | 147 | 0.67 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | 0.01 | -0.93 | -0.00 | 0.027 | 0.077 | 0.240 | 0.0292 | 124 | 0.41 | 0.100 | 0.100 |
| slope20_hold_0kg | no | -0.17 | 0.00 | 0.00 | 0.001 | 0.315 | 0.065 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.39 | -0.00 | -0.01 | 0.057 | 0.183 | 0.086 | 0.0381 | 289 | 0.93 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.70 | -0.00 | 0.00 | 0.048 | 0.141 | 0.043 | 0.0409 | 1 | 0.00 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | -0.00 | -0.00 | 0.060 | 0.205 | 0.140 | 0.0396 | 482 | 0.95 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.46 | -0.01 | 0.00 | 0.055 | 0.084 | 0.224 | 0.0359 | 33 | 0.10 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.76 | -0.01 | 0.00 | 0.069 | 0.204 | 0.210 | 0.0389 | 588 | 0.95 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.14 | 0.02 | 0.00 | 0.057 | 0.089 | 0.379 | 0.0303 | 87 | 0.18 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.11 | -0.00 | -0.00 | 0.051 | 0.197 | 0.192 | 0.0385 | 437 | 0.92 | 0.113 | 0.138 |
| slope20_down_4.19_0kg | no | 3.56 | 0.00 | 0.00 | 0.035 | 0.134 | 0.264 | 0.0276 | 86 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.85 | 0.10 | 0.00 | 0.053 | 0.010 | 0.163 | 0.0362 | 195 | 0.47 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.17 | 0.65 | 0.00 | 0.023 | 0.127 | 0.160 | 0.0335 | 136 | 0.88 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.12 | -0.74 | -0.00 | 0.018 | 0.048 | 0.182 | 0.0292 | 63 | 0.37 | 0.121 | 0.053 |
| slope20_hold_10kg | no | -0.26 | 0.00 | 0.00 | 0.010 | 0.305 | 0.132 | 0.0409 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.30 | -0.00 | 0.00 | 0.071 | 0.162 | 0.139 | 0.0393 | 343 | 0.82 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.69 | 0.01 | -0.00 | 0.065 | 0.151 | 0.146 | 0.0399 | 1 | 0.00 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.19 | -0.02 | 0.00 | 0.106 | 0.177 | 0.261 | 0.0379 | 570 | 0.80 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.31 | 0.01 | -0.00 | 0.082 | 0.115 | 0.372 | 0.0222 | 38 | 0.09 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.70 | -0.01 | 0.00 | 0.070 | 0.200 | 0.079 | 0.0409 | 435 | 0.79 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.05 | 0.03 | -0.00 | 0.089 | 0.096 | 0.471 | 0.0157 | 88 | 0.13 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 0.56 | -0.00 | 0.00 | 0.080 | 0.130 | 0.099 | 0.0409 | 145 | 0.80 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.74 | -0.07 | 0.00 | 0.064 | 0.124 | 0.343 | 0.0250 | 90 | 0.07 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.81 | -0.01 | -0.00 | 0.073 | 0.043 | 0.133 | 0.0345 | 218 | 0.37 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.02 | 0.62 | 0.00 | 0.043 | 0.117 | 0.152 | 0.0325 | 155 | 0.77 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.05 | -0.77 | -0.00 | 0.033 | 0.068 | 0.291 | 0.0258 | 97 | 0.39 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | 0.00 | 0.00 | 0.001 | 0.390 | 0.072 | 0.0415 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.41 | 0.02 | 0.00 | 0.070 | 0.241 | 0.148 | 0.0351 | 354 | 1.12 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.44 | 0.00 | 0.00 | 0.062 | 0.156 | 0.083 | 0.0405 | 0 | 0.00 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 1.99 | -0.00 | -0.00 | 0.078 | 0.251 | 0.200 | 0.0398 | 515 | 1.15 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.07 | 0.01 | 0.01 | 0.067 | 0.148 | 0.280 | 0.0346 | 9 | 0.04 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.68 | -0.00 | -0.00 | 0.065 | 0.242 | 0.150 | 0.0403 | 442 | 1.17 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.01 | 0.02 | 0.01 | 0.070 | 0.158 | 0.337 | 0.0287 | 44 | 0.10 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.67 | 0.00 | -0.00 | 0.061 | 0.248 | 0.091 | 0.0399 | 417 | 1.11 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 4.03 | -0.04 | -0.02 | 0.043 | 0.241 | 0.390 | 0.0186 | 65 | 0.07 | 0.158 | 0.059 |
| slope25_traverse_2_0kg | no | 1.84 | -0.07 | 0.00 | 0.072 | 0.016 | 0.163 | 0.0354 | 191 | 0.46 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.21 | 0.50 | -0.00 | 0.035 | 0.131 | 0.147 | 0.0331 | 148 | 1.19 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.08 | -0.59 | -0.00 | 0.022 | 0.047 | 0.315 | 0.0189 | 72 | 0.53 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.42 | 0.00 | 0.01 | 0.013 | 0.375 | 0.159 | 0.0414 | 1 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.32 | 0.02 | -0.00 | 0.088 | 0.213 | 0.182 | 0.0384 | 437 | 1.02 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.44 | 0.00 | 0.00 | 0.086 | 0.173 | 0.166 | 0.0399 | 1 | 0.01 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.80 | -0.04 | 0.00 | 0.117 | 0.220 | 0.290 | 0.0369 | 558 | 0.96 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.06 | -0.00 | 0.00 | 0.097 | 0.172 | 0.293 | 0.0136 | 8 | 0.02 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 0.98 | -0.03 | -0.00 | 0.086 | 0.219 | 0.104 | 0.0414 | 311 | 0.99 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 1.93 | 0.02 | 0.00 | 0.098 | 0.168 | 0.408 | 0.0073 | 56 | 0.09 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.47 | -0.01 | -0.00 | 0.091 | 0.189 | 0.121 | 0.0411 | 160 | 1.07 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 4.24 | 0.03 | -0.00 | 0.068 | 0.252 | 0.410 | 0.0140 | 62 | 0.04 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.81 | -0.14 | -0.00 | 0.091 | 0.055 | 0.155 | 0.0302 | 230 | 0.39 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.04 | 0.43 | 0.00 | 0.053 | 0.110 | 0.190 | 0.0315 | 158 | 1.12 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | -0.03 | -0.51 | -0.00 | 0.045 | 0.057 | 0.304 | 0.0226 | 68 | 0.41 | 0.164 | 0.020 |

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
