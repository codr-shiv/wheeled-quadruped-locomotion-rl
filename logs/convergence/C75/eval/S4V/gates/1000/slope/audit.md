# Deployability audit: `/home/robotiucs/xterra_gym/logs/convergence/C75/eval/S4V/gates/1000/export/final.pt`

**Gate: FAIL**, 286/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.136 | 0.1 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.149 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.152 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_traverse_2_10kg | self-clearance gap | 0.0192 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.162 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0179 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.154 | 0.1 |
| slope25_latdown_1_0kg | no roll lean in sideways motion | 0.1 | 0.1 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0098 | 0.02 |
| slope25_traverse_2_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.159 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.0179 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.001 | 0.247 | 0.055 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.34 | -0.00 | -0.00 | 0.042 | 0.140 | 0.074 | 0.0416 | 202 | 0.67 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.05 | -0.00 | 0.00 | 0.023 | 0.138 | 0.071 | 0.0416 | 5 | 0.02 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.19 | 0.00 | -0.00 | 0.049 | 0.184 | 0.021 | 0.0410 | 372 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.80 | 0.01 | 0.01 | 0.042 | 0.036 | 0.123 | 0.0378 | 45 | 0.11 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.17 | -0.02 | -0.01 | 0.048 | 0.196 | 0.132 | 0.0374 | 556 | 0.78 | 0.083 | 0.161 |
| slope15_down_3_0kg | no | 2.62 | 0.01 | -0.01 | 0.045 | 0.018 | 0.121 | 0.0350 | 98 | 0.17 | 0.100 | 0.159 |
| slope15_up_4.19_0kg | no | 3.49 | -0.03 | -0.01 | 0.054 | 0.198 | 0.167 | 0.0357 | 636 | 0.81 | 0.083 | 0.151 |
| slope15_down_4.19_0kg | no | 3.55 | -0.00 | 0.00 | 0.019 | 0.101 | 0.206 | 0.0299 | 128 | 0.16 | 0.100 | 0.143 |
| slope15_traverse_2_0kg | no | 1.84 | -0.02 | -0.13 | 0.041 | 0.020 | 0.123 | 0.0366 | 102 | 0.25 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.18 | 0.76 | 0.02 | 0.017 | 0.130 | 0.172 | 0.0348 | 138 | 0.79 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.08 | -0.94 | -0.03 | 0.005 | 0.077 | 0.169 | 0.0303 | 81 | 0.38 | 0.095 | 0.092 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.238 | 0.112 | 0.0402 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.23 | -0.03 | -0.01 | 0.056 | 0.124 | 0.118 | 0.0402 | 253 | 0.64 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | -0.00 | 0.00 | 0.043 | 0.138 | 0.115 | 0.0398 | 5 | 0.01 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.24 | 0.02 | 0.02 | 0.077 | 0.173 | 0.122 | 0.0402 | 454 | 0.63 | 0.075 | 0.164 |
| slope15_down_2_10kg | no | 1.82 | 0.01 | 0.00 | 0.064 | 0.038 | 0.199 | 0.0398 | 46 | 0.08 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 3.05 | 0.10 | 0.04 | 0.093 | 0.181 | 0.201 | 0.0381 | 668 | 0.68 | 0.075 | 0.148 |
| slope15_down_3_10kg | no | 2.51 | 0.03 | -0.04 | 0.076 | 0.064 | 0.264 | 0.0229 | 130 | 0.16 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 1.22 | -0.04 | 0.03 | 0.075 | 0.117 | 0.124 | 0.0402 | 228 | 0.58 | 0.075 | 0.156 |
| slope15_down_4.19_10kg | no | 3.51 | 0.03 | -0.03 | 0.049 | 0.078 | 0.250 | 0.0239 | 95 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.86 | -0.02 | -0.12 | 0.063 | 0.036 | 0.076 | 0.0385 | 123 | 0.21 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.06 | 0.73 | -0.03 | 0.033 | 0.142 | 0.189 | 0.0299 | 153 | 0.65 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.02 | -0.93 | -0.03 | 0.026 | 0.072 | 0.231 | 0.0287 | 114 | 0.38 | 0.102 | 0.099 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.003 | 0.322 | 0.076 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.46 | 0.00 | 0.00 | 0.051 | 0.202 | 0.107 | 0.0415 | 287 | 0.88 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.85 | -0.00 | 0.01 | 0.042 | 0.123 | 0.017 | 0.0415 | 7 | 0.04 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | -0.00 | -0.00 | 0.057 | 0.226 | 0.103 | 0.0412 | 471 | 0.93 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.54 | 0.01 | -0.02 | 0.056 | 0.042 | 0.131 | 0.0371 | 33 | 0.10 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.72 | 0.00 | -0.00 | 0.060 | 0.244 | 0.154 | 0.0385 | 581 | 0.95 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.26 | 0.06 | -0.02 | 0.069 | 0.048 | 0.237 | 0.0300 | 83 | 0.16 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.17 | 0.02 | 0.03 | 0.053 | 0.229 | 0.169 | 0.0371 | 438 | 0.90 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.53 | 0.00 | -0.00 | 0.056 | 0.135 | 0.318 | 0.0254 | 90 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 1.74 | -0.04 | -0.13 | 0.056 | 0.060 | 0.152 | 0.0332 | 85 | 0.22 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.23 | 0.66 | 0.01 | 0.026 | 0.145 | 0.164 | 0.0349 | 141 | 0.89 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.15 | -0.78 | -0.02 | 0.016 | 0.071 | 0.196 | 0.0276 | 70 | 0.39 | 0.121 | 0.062 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.010 | 0.315 | 0.172 | 0.0405 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.35 | -0.03 | -0.02 | 0.067 | 0.173 | 0.140 | 0.0405 | 346 | 0.79 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.85 | 0.00 | -0.01 | 0.063 | 0.140 | 0.199 | 0.0398 | 6 | 0.02 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.28 | 0.00 | 0.03 | 0.101 | 0.214 | 0.218 | 0.0388 | 567 | 0.77 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.45 | 0.03 | -0.01 | 0.084 | 0.077 | 0.311 | 0.0300 | 59 | 0.13 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.59 | -0.02 | 0.03 | 0.073 | 0.194 | 0.128 | 0.0389 | 387 | 0.76 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.41 | 0.06 | -0.04 | 0.093 | 0.073 | 0.281 | 0.0071 | 125 | 0.16 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 1.12 | -0.05 | 0.03 | 0.081 | 0.154 | 0.122 | 0.0398 | 270 | 0.74 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.60 | 0.01 | -0.01 | 0.079 | 0.114 | 0.326 | 0.0242 | 94 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.77 | -0.07 | -0.12 | 0.080 | 0.052 | 0.146 | 0.0192 | 95 | 0.17 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.09 | 0.63 | -0.05 | 0.040 | 0.165 | 0.197 | 0.0333 | 159 | 0.77 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.01 | -0.68 | -0.01 | 0.028 | 0.070 | 0.307 | 0.0212 | 88 | 0.40 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.002 | 0.401 | 0.054 | 0.0414 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.37 | 0.00 | 0.00 | 0.076 | 0.217 | 0.130 | 0.0401 | 355 | 1.15 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.69 | -0.00 | 0.00 | 0.052 | 0.150 | 0.007 | 0.0411 | 9 | 0.06 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.01 | -0.00 | -0.00 | 0.072 | 0.282 | 0.145 | 0.0398 | 513 | 1.13 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.42 | 0.00 | -0.00 | 0.064 | 0.093 | 0.124 | 0.0357 | 23 | 0.07 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.72 | -0.00 | -0.01 | 0.060 | 0.268 | 0.119 | 0.0405 | 427 | 1.11 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.36 | -0.01 | -0.00 | 0.074 | 0.069 | 0.171 | 0.0318 | 87 | 0.16 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.69 | -0.00 | -0.01 | 0.062 | 0.272 | 0.099 | 0.0402 | 420 | 1.11 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.74 | 0.07 | -0.01 | 0.082 | 0.183 | 0.361 | 0.0179 | 58 | 0.07 | 0.158 | 0.086 |
| slope25_traverse_2_0kg | no | 1.69 | -0.11 | -0.15 | 0.068 | 0.122 | 0.152 | 0.0257 | 67 | 0.18 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.31 | 0.54 | -0.02 | 0.042 | 0.151 | 0.173 | 0.0325 | 141 | 1.00 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.08 | -0.62 | -0.06 | 0.018 | 0.088 | 0.294 | 0.0215 | 67 | 0.47 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | -0.00 | 0.00 | 0.014 | 0.397 | 0.134 | 0.0410 | 0 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.31 | 0.02 | 0.02 | 0.076 | 0.230 | 0.168 | 0.0400 | 417 | 0.99 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.63 | 0.00 | -0.02 | 0.081 | 0.168 | 0.152 | 0.0395 | 5 | 0.03 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.86 | 0.03 | 0.05 | 0.109 | 0.256 | 0.241 | 0.0378 | 560 | 0.93 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.29 | 0.03 | -0.00 | 0.089 | 0.118 | 0.300 | 0.0214 | 41 | 0.10 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.23 | -0.01 | 0.02 | 0.080 | 0.245 | 0.119 | 0.0408 | 378 | 0.95 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.43 | 0.11 | -0.02 | 0.104 | 0.126 | 0.313 | 0.0071 | 114 | 0.14 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.90 | -0.01 | 0.01 | 0.088 | 0.235 | 0.117 | 0.0407 | 287 | 0.99 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.73 | 0.02 | 0.01 | 0.111 | 0.182 | 0.394 | 0.0098 | 65 | 0.05 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.72 | -0.13 | -0.13 | 0.096 | 0.097 | 0.175 | 0.0071 | 79 | 0.14 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.16 | 0.51 | -0.05 | 0.050 | 0.177 | 0.237 | 0.0344 | 165 | 0.94 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | -0.03 | -0.55 | -0.06 | 0.037 | 0.081 | 0.313 | 0.0179 | 70 | 0.40 | 0.164 | 0.020 |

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
