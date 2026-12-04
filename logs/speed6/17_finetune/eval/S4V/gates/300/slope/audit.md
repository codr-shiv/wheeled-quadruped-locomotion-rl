# Deployability audit: `/home/team8914/interiit/xterra_final_submission/logs/robustmaxnew/hub/rounds/r01/m1/eval/S4V/gates/300/export/final.pt`

**Gate: FAIL**, 291/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.128 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.117 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.151 | 0.1 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.134 | 0.1 |
| slope25_traverse_2_0kg | self-clearance gap | 0.0184 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.163 | 0.1 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0177 | 0.02 |
| slope25_traverse_2_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.139 | 0.1 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.000 | 0.238 | 0.054 | 0.0415 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.20 | -0.00 | -0.00 | 0.038 | 0.132 | 0.042 | 0.0415 | 199 | 0.74 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 0.86 | 0.00 | 0.00 | 0.029 | 0.116 | 0.016 | 0.0415 | 0 | 0.00 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.28 | 0.01 | -0.00 | 0.050 | 0.165 | 0.080 | 0.0413 | 386 | 0.75 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.80 | 0.01 | -0.00 | 0.035 | 0.054 | 0.042 | 0.0393 | 25 | 0.06 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.40 | 0.03 | 0.00 | 0.048 | 0.189 | 0.164 | 0.0361 | 589 | 0.77 | 0.083 | 0.155 |
| slope15_down_3_0kg | no | 2.53 | 0.02 | -0.00 | 0.036 | 0.016 | 0.103 | 0.0360 | 71 | 0.12 | 0.100 | 0.159 |
| slope15_up_4.19_0kg | no | 3.66 | 0.04 | 0.02 | 0.050 | 0.206 | 0.153 | 0.0358 | 674 | 0.82 | 0.083 | 0.152 |
| slope15_down_4.19_0kg | no | 4.06 | -0.03 | -0.01 | 0.004 | 0.129 | 0.153 | 0.0329 | 164 | 0.18 | 0.100 | 0.150 |
| slope15_traverse_2_0kg | no | 1.76 | 0.06 | -0.11 | 0.035 | 0.026 | 0.178 | 0.0357 | 142 | 0.36 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.19 | 0.82 | 0.04 | 0.014 | 0.121 | 0.150 | 0.0331 | 133 | 0.70 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.07 | -0.90 | -0.03 | 0.007 | 0.076 | 0.170 | 0.0340 | 70 | 0.34 | 0.094 | 0.099 |
| slope15_hold_10kg | no | -0.14 | -0.00 | -0.00 | 0.008 | 0.225 | 0.111 | 0.0399 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.19 | -0.02 | -0.02 | 0.053 | 0.130 | 0.157 | 0.0399 | 236 | 0.61 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 0.85 | 0.01 | -0.01 | 0.047 | 0.115 | 0.059 | 0.0399 | 1 | 0.00 | 0.149 | 0.111 |
| slope15_up_2_10kg | no | 2.33 | 0.01 | -0.01 | 0.084 | 0.155 | 0.167 | 0.0396 | 468 | 0.62 | 0.075 | 0.171 |
| slope15_down_2_10kg | no | 1.80 | 0.01 | -0.00 | 0.056 | 0.050 | 0.072 | 0.0399 | 20 | 0.03 | 0.149 | 0.111 |
| slope15_up_3_10kg | no | 3.08 | 0.08 | 0.01 | 0.095 | 0.171 | 0.186 | 0.0386 | 645 | 0.65 | 0.075 | 0.156 |
| slope15_down_3_10kg | no | 2.58 | 0.02 | -0.00 | 0.063 | 0.014 | 0.090 | 0.0362 | 62 | 0.07 | 0.149 | 0.111 |
| slope15_up_4.19_10kg | no | 0.88 | -0.02 | 0.03 | 0.078 | 0.085 | 0.095 | 0.0399 | 163 | 0.57 | 0.075 | 0.156 |
| slope15_down_4.19_10kg | no | 4.09 | -0.05 | -0.03 | 0.038 | 0.125 | 0.112 | 0.0302 | 137 | 0.10 | 0.149 | 0.111 |
| slope15_traverse_2_10kg | no | 1.77 | 0.01 | -0.14 | 0.055 | 0.063 | 0.186 | 0.0344 | 125 | 0.22 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.10 | 0.75 | -0.02 | 0.026 | 0.114 | 0.161 | 0.0331 | 147 | 0.60 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | 0.01 | -0.86 | -0.03 | 0.027 | 0.087 | 0.263 | 0.0319 | 111 | 0.40 | 0.099 | 0.101 |
| slope20_hold_0kg | no | -0.17 | 0.00 | 0.00 | 0.003 | 0.311 | 0.091 | 0.0413 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.21 | 0.05 | 0.03 | 0.046 | 0.170 | 0.080 | 0.0413 | 253 | 0.93 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.71 | 0.00 | 0.00 | 0.050 | 0.121 | 0.010 | 0.0414 | 0 | 0.00 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.34 | 0.01 | -0.01 | 0.067 | 0.207 | 0.171 | 0.0396 | 506 | 0.96 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.64 | 0.01 | -0.01 | 0.049 | 0.067 | 0.064 | 0.0380 | 8 | 0.02 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.93 | 0.02 | -0.00 | 0.065 | 0.234 | 0.170 | 0.0389 | 614 | 0.93 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.49 | 0.03 | -0.00 | 0.049 | 0.036 | 0.128 | 0.0347 | 35 | 0.06 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 1.86 | 0.01 | 0.01 | 0.051 | 0.183 | 0.177 | 0.0384 | 384 | 0.92 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.70 | -0.04 | 0.01 | 0.014 | 0.207 | 0.373 | 0.0284 | 63 | 0.08 | 0.129 | 0.108 |
| slope20_traverse_2_0kg | no | 1.71 | 0.05 | -0.12 | 0.048 | 0.049 | 0.245 | 0.0333 | 129 | 0.33 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.21 | 0.71 | 0.03 | 0.022 | 0.143 | 0.153 | 0.0324 | 144 | 0.86 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.16 | -0.78 | -0.05 | 0.016 | 0.074 | 0.180 | 0.0288 | 53 | 0.30 | 0.121 | 0.063 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.014 | 0.297 | 0.181 | 0.0400 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.19 | -0.02 | 0.00 | 0.067 | 0.178 | 0.103 | 0.0400 | 324 | 0.84 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.68 | 0.01 | -0.02 | 0.065 | 0.153 | 0.068 | 0.0401 | 1 | 0.00 | 0.183 | 0.070 |
| slope20_up_2_10kg | no | 2.20 | 0.00 | 0.00 | 0.111 | 0.190 | 0.279 | 0.0372 | 547 | 0.77 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.60 | 0.01 | -0.00 | 0.071 | 0.074 | 0.046 | 0.0401 | 3 | 0.01 | 0.183 | 0.070 |
| slope20_up_3_10kg | no | 1.25 | -0.02 | -0.03 | 0.080 | 0.161 | 0.114 | 0.0372 | 285 | 0.70 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.41 | 0.05 | -0.00 | 0.076 | 0.034 | 0.167 | 0.0354 | 59 | 0.08 | 0.183 | 0.070 |
| slope20_up_4.19_10kg | no | 0.53 | -0.00 | 0.02 | 0.082 | 0.124 | 0.103 | 0.0393 | 140 | 0.82 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.82 | -0.07 | 0.03 | 0.036 | 0.191 | 0.327 | 0.0262 | 40 | 0.03 | 0.183 | 0.070 |
| slope20_traverse_2_10kg | no | 1.68 | -0.01 | -0.13 | 0.067 | 0.084 | 0.270 | 0.0307 | 114 | 0.21 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.12 | 0.67 | -0.03 | 0.034 | 0.133 | 0.162 | 0.0328 | 156 | 0.71 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.03 | -0.75 | -0.04 | 0.030 | 0.091 | 0.295 | 0.0239 | 91 | 0.37 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | 0.00 | 0.00 | 0.010 | 0.366 | 0.120 | 0.0413 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.27 | 0.07 | -0.01 | 0.064 | 0.223 | 0.156 | 0.0392 | 323 | 1.13 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.44 | 0.00 | -0.00 | 0.071 | 0.122 | 0.002 | 0.0405 | 0 | 0.00 | 0.158 | 0.085 |
| slope25_up_2_0kg | no | 2.01 | 0.00 | -0.01 | 0.082 | 0.264 | 0.231 | 0.0379 | 539 | 1.19 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.32 | 0.02 | -0.00 | 0.070 | 0.090 | 0.105 | 0.0358 | 0 | 0.00 | 0.158 | 0.085 |
| slope25_up_3_0kg | no | 1.89 | 0.01 | -0.01 | 0.068 | 0.259 | 0.168 | 0.0410 | 475 | 1.12 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.39 | 0.03 | 0.00 | 0.061 | 0.071 | 0.164 | 0.0329 | 10 | 0.02 | 0.158 | 0.085 |
| slope25_up_4.19_0kg | no | 1.61 | 0.03 | -0.02 | 0.063 | 0.220 | 0.140 | 0.0413 | 409 | 1.13 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 4.07 | -0.02 | -0.01 | 0.019 | 0.271 | 0.322 | 0.0234 | 36 | 0.04 | 0.158 | 0.085 |
| slope25_traverse_2_0kg | no | 1.68 | -0.04 | -0.13 | 0.064 | 0.098 | 0.258 | 0.0184 | 101 | 0.27 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.26 | 0.52 | 0.01 | 0.030 | 0.152 | 0.167 | 0.0293 | 152 | 1.15 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.12 | -0.58 | -0.06 | 0.023 | 0.088 | 0.253 | 0.0251 | 50 | 0.38 | 0.150 | 0.025 |
| slope25_hold_10kg | no | 0.61 | -0.01 | -0.01 | 0.023 | 0.351 | 0.114 | 0.0412 | 162 | 0.83 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.22 | 0.04 | 0.04 | 0.083 | 0.210 | 0.185 | 0.0399 | 403 | 1.02 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.46 | 0.01 | -0.02 | 0.085 | 0.176 | 0.119 | 0.0401 | 1 | 0.00 | 0.215 | 0.028 |
| slope25_up_2_10kg | no | 1.83 | -0.01 | 0.01 | 0.117 | 0.246 | 0.300 | 0.0359 | 555 | 0.94 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.43 | 0.02 | -0.00 | 0.083 | 0.149 | 0.300 | 0.0329 | 20 | 0.04 | 0.215 | 0.028 |
| slope25_up_3_10kg | no | 0.97 | -0.03 | 0.01 | 0.090 | 0.198 | 0.152 | 0.0362 | 308 | 0.98 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.19 | 0.07 | -0.01 | 0.094 | 0.059 | 0.173 | 0.0352 | 38 | 0.05 | 0.215 | 0.028 |
| slope25_up_4.19_10kg | no | 0.47 | -0.01 | 0.02 | 0.091 | 0.173 | 0.113 | 0.0396 | 165 | 1.08 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.84 | 0.08 | -0.03 | 0.074 | 0.260 | 0.410 | 0.0177 | 67 | 0.05 | 0.215 | 0.028 |
| slope25_traverse_2_10kg | no | 1.53 | -0.09 | -0.13 | 0.083 | 0.122 | 0.290 | 0.0071 | 90 | 0.18 | 0.175 | 0.018 |
| slope25_latup_1_10kg | no | 0.17 | 0.47 | -0.04 | 0.041 | 0.142 | 0.209 | 0.0331 | 155 | 0.94 | 0.175 | 0.018 |
| slope25_latdown_1_10kg | no | -0.09 | -0.57 | -0.08 | 0.041 | 0.116 | 0.277 | 0.0234 | 59 | 0.31 | 0.175 | 0.018 |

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
