# Deployability audit: `~/xterra_high_speed_challenge/logs/convergence/C75/eval/C75_m1000/export/final.pt`

**Gate: FAIL**, 286/300 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.132 | 0.1 |
| slope15_latup_1_10kg | self-clearance gap | 0.0141 | 0.02 |
| slope15_latup_1_10kg | no roll lean in sideways motion | 0.139 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.148 | 0.1 |
| slope20_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope20_latup_1_10kg | no roll lean in sideways motion | 0.146 | 0.1 |
| slope25_down_4.19_0kg | self-clearance gap | 0.0186 | 0.02 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.148 | 0.1 |
| slope25_latdown_1_0kg | self-clearance gap | 0.0197 | 0.02 |
| slope25_down_2_10kg | self-clearance gap | 0.0144 | 0.02 |
| slope25_down_3_10kg | self-clearance gap | 0.0071 | 0.02 |
| slope25_down_4.19_10kg | self-clearance gap | 0.0072 | 0.02 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.148 | 0.1 |
| slope25_latdown_1_10kg | self-clearance gap | 0.018 | 0.02 |

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | -0.00 | -0.00 | 0.001 | 0.247 | 0.052 | 0.0416 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.36 | -0.00 | -0.00 | 0.043 | 0.135 | 0.073 | 0.0416 | 203 | 0.66 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.05 | 0.00 | 0.00 | 0.023 | 0.141 | 0.070 | 0.0416 | 5 | 0.02 | 0.100 | 0.159 |
| slope15_up_2_0kg | no | 2.20 | 0.00 | -0.00 | 0.049 | 0.183 | 0.022 | 0.0405 | 374 | 0.76 | 0.083 | 0.176 |
| slope15_down_2_0kg | no | 1.82 | 0.01 | 0.00 | 0.042 | 0.039 | 0.133 | 0.0372 | 49 | 0.12 | 0.100 | 0.159 |
| slope15_up_3_0kg | no | 3.17 | 0.02 | 0.00 | 0.047 | 0.197 | 0.140 | 0.0372 | 557 | 0.78 | 0.083 | 0.161 |
| slope15_down_3_0kg | no | 2.68 | -0.01 | 0.00 | 0.045 | 0.013 | 0.150 | 0.0334 | 95 | 0.16 | 0.100 | 0.159 |
| slope15_up_4.19_0kg | no | 3.50 | 0.00 | 0.00 | 0.052 | 0.199 | 0.173 | 0.0358 | 638 | 0.81 | 0.083 | 0.152 |
| slope15_down_4.19_0kg | no | 3.84 | 0.00 | -0.00 | 0.017 | 0.111 | 0.189 | 0.0311 | 157 | 0.18 | 0.100 | 0.141 |
| slope15_traverse_2_0kg | no | 2.01 | -0.00 | -0.00 | 0.042 | 0.031 | 0.097 | 0.0399 | 204 | 0.45 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.19 | 0.75 | 0.00 | 0.016 | 0.127 | 0.173 | 0.0336 | 135 | 0.78 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | -0.07 | -0.92 | -0.00 | 0.006 | 0.062 | 0.176 | 0.0279 | 85 | 0.41 | 0.094 | 0.082 |
| slope15_hold_10kg | no | -0.15 | -0.00 | -0.00 | 0.007 | 0.240 | 0.113 | 0.0402 | 0 | - | 0.075 | 0.176 |
| slope15_up_1_10kg | no | 1.26 | -0.01 | 0.00 | 0.054 | 0.133 | 0.096 | 0.0402 | 250 | 0.61 | 0.075 | 0.176 |
| slope15_down_1_10kg | no | 1.01 | 0.00 | 0.00 | 0.042 | 0.141 | 0.119 | 0.0398 | 6 | 0.02 | 0.149 | 0.112 |
| slope15_up_2_10kg | no | 2.31 | -0.02 | 0.00 | 0.078 | 0.169 | 0.141 | 0.0401 | 463 | 0.62 | 0.075 | 0.169 |
| slope15_down_2_10kg | no | 1.81 | 0.02 | -0.00 | 0.067 | 0.049 | 0.232 | 0.0398 | 49 | 0.08 | 0.149 | 0.112 |
| slope15_up_3_10kg | no | 3.04 | 0.09 | 0.00 | 0.094 | 0.178 | 0.192 | 0.0381 | 673 | 0.69 | 0.075 | 0.152 |
| slope15_down_3_10kg | no | 2.60 | 0.00 | -0.00 | 0.073 | 0.055 | 0.337 | 0.0269 | 123 | 0.15 | 0.149 | 0.112 |
| slope15_up_4.19_10kg | no | 1.22 | -0.03 | 0.00 | 0.075 | 0.115 | 0.125 | 0.0402 | 232 | 0.58 | 0.075 | 0.156 |
| slope15_down_4.19_10kg | no | 3.52 | 0.05 | -0.00 | 0.049 | 0.084 | 0.273 | 0.0262 | 91 | 0.08 | 0.149 | 0.112 |
| slope15_traverse_2_10kg | no | 1.95 | -0.01 | 0.00 | 0.061 | 0.040 | 0.100 | 0.0394 | 235 | 0.37 | 0.097 | 0.102 |
| slope15_latup_1_10kg | no | 0.09 | 0.70 | 0.00 | 0.035 | 0.128 | 0.185 | 0.0141 | 153 | 0.67 | 0.097 | 0.102 |
| slope15_latdown_1_10kg | no | -0.02 | -0.93 | -0.00 | 0.027 | 0.062 | 0.235 | 0.0287 | 119 | 0.40 | 0.101 | 0.100 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.003 | 0.322 | 0.064 | 0.0415 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.46 | -0.00 | 0.00 | 0.051 | 0.198 | 0.104 | 0.0410 | 288 | 0.88 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.86 | 0.00 | 0.00 | 0.041 | 0.127 | 0.011 | 0.0416 | 7 | 0.04 | 0.129 | 0.123 |
| slope20_up_2_0kg | no | 2.26 | -0.00 | 0.00 | 0.056 | 0.227 | 0.109 | 0.0408 | 479 | 0.94 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.58 | -0.01 | 0.00 | 0.055 | 0.053 | 0.166 | 0.0339 | 37 | 0.10 | 0.129 | 0.123 |
| slope20_up_3_0kg | no | 2.72 | 0.00 | -0.00 | 0.060 | 0.245 | 0.158 | 0.0385 | 590 | 0.96 | 0.113 | 0.139 |
| slope20_down_3_0kg | no | 2.36 | -0.04 | 0.01 | 0.064 | 0.064 | 0.273 | 0.0270 | 91 | 0.17 | 0.129 | 0.123 |
| slope20_up_4.19_0kg | no | 2.18 | 0.01 | 0.00 | 0.054 | 0.230 | 0.167 | 0.0371 | 440 | 0.90 | 0.113 | 0.139 |
| slope20_down_4.19_0kg | no | 3.55 | -0.00 | -0.00 | 0.056 | 0.137 | 0.310 | 0.0257 | 87 | 0.11 | 0.129 | 0.123 |
| slope20_traverse_2_0kg | no | 2.01 | -0.05 | -0.00 | 0.059 | 0.012 | 0.096 | 0.0370 | 205 | 0.45 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.25 | 0.65 | 0.00 | 0.025 | 0.144 | 0.152 | 0.0351 | 141 | 0.90 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | -0.14 | -0.76 | 0.00 | 0.018 | 0.059 | 0.191 | 0.0286 | 70 | 0.40 | 0.121 | 0.063 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.011 | 0.317 | 0.171 | 0.0405 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.39 | -0.02 | -0.00 | 0.066 | 0.173 | 0.136 | 0.0405 | 346 | 0.77 | 0.110 | 0.144 |
| slope20_down_1_10kg | no | 0.84 | 0.01 | -0.00 | 0.062 | 0.146 | 0.136 | 0.0397 | 6 | 0.02 | 0.183 | 0.071 |
| slope20_up_2_10kg | no | 2.29 | -0.02 | -0.00 | 0.103 | 0.211 | 0.224 | 0.0389 | 580 | 0.78 | 0.110 | 0.144 |
| slope20_down_2_10kg | no | 1.48 | 0.02 | -0.00 | 0.083 | 0.075 | 0.319 | 0.0305 | 62 | 0.13 | 0.183 | 0.071 |
| slope20_up_3_10kg | no | 1.53 | -0.02 | 0.00 | 0.073 | 0.189 | 0.118 | 0.0387 | 372 | 0.75 | 0.110 | 0.144 |
| slope20_down_3_10kg | no | 2.40 | 0.04 | 0.00 | 0.092 | 0.077 | 0.403 | 0.0071 | 114 | 0.15 | 0.183 | 0.071 |
| slope20_up_4.19_10kg | no | 1.14 | -0.04 | -0.00 | 0.081 | 0.152 | 0.125 | 0.0401 | 280 | 0.76 | 0.110 | 0.144 |
| slope20_down_4.19_10kg | no | 3.65 | -0.01 | 0.00 | 0.076 | 0.121 | 0.334 | 0.0243 | 91 | 0.08 | 0.183 | 0.071 |
| slope20_traverse_2_10kg | no | 1.92 | -0.05 | 0.00 | 0.076 | 0.040 | 0.097 | 0.0364 | 236 | 0.38 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.13 | 0.61 | 0.00 | 0.042 | 0.145 | 0.163 | 0.0317 | 155 | 0.76 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | -0.05 | -0.72 | -0.00 | 0.031 | 0.058 | 0.257 | 0.0216 | 88 | 0.38 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.27 | -0.00 | -0.00 | 0.004 | 0.399 | 0.045 | 0.0414 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.37 | -0.00 | 0.00 | 0.082 | 0.201 | 0.127 | 0.0399 | 354 | 1.15 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.69 | 0.00 | 0.00 | 0.050 | 0.161 | 0.005 | 0.0411 | 11 | 0.07 | 0.158 | 0.086 |
| slope25_up_2_0kg | no | 2.02 | -0.00 | -0.00 | 0.072 | 0.283 | 0.150 | 0.0401 | 522 | 1.15 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.51 | -0.00 | -0.00 | 0.063 | 0.095 | 0.096 | 0.0363 | 29 | 0.09 | 0.158 | 0.086 |
| slope25_up_3_0kg | no | 1.73 | 0.00 | -0.00 | 0.060 | 0.265 | 0.137 | 0.0403 | 428 | 1.10 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.48 | -0.00 | -0.00 | 0.078 | 0.067 | 0.186 | 0.0316 | 84 | 0.15 | 0.158 | 0.086 |
| slope25_up_4.19_0kg | no | 1.69 | -0.00 | -0.00 | 0.062 | 0.268 | 0.113 | 0.0397 | 420 | 1.11 | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 4.00 | -0.01 | -0.02 | 0.058 | 0.239 | 0.377 | 0.0186 | 65 | 0.07 | 0.158 | 0.070 |
| slope25_traverse_2_0kg | no | 2.06 | -0.26 | 0.00 | 0.080 | 0.017 | 0.122 | 0.0346 | 204 | 0.44 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.34 | 0.48 | 0.00 | 0.039 | 0.142 | 0.129 | 0.0336 | 142 | 1.06 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | -0.10 | -0.61 | -0.00 | 0.021 | 0.061 | 0.326 | 0.0197 | 72 | 0.51 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.41 | -0.00 | 0.00 | 0.016 | 0.396 | 0.124 | 0.0410 | 0 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.34 | -0.01 | -0.00 | 0.079 | 0.220 | 0.148 | 0.0404 | 422 | 0.97 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.69 | 0.01 | -0.00 | 0.077 | 0.164 | 0.095 | 0.0400 | 7 | 0.03 | 0.215 | 0.029 |
| slope25_up_2_10kg | no | 1.89 | -0.02 | 0.00 | 0.113 | 0.258 | 0.255 | 0.0382 | 581 | 0.95 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.34 | 0.01 | -0.00 | 0.086 | 0.114 | 0.316 | 0.0144 | 45 | 0.10 | 0.215 | 0.029 |
| slope25_up_3_10kg | no | 1.28 | -0.02 | 0.00 | 0.081 | 0.249 | 0.107 | 0.0404 | 399 | 0.96 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.21 | 0.03 | 0.00 | 0.107 | 0.141 | 0.465 | 0.0071 | 91 | 0.13 | 0.215 | 0.029 |
| slope25_up_4.19_10kg | no | 0.93 | -0.01 | -0.00 | 0.089 | 0.236 | 0.120 | 0.0406 | 296 | 0.98 | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.85 | 0.08 | -0.01 | 0.108 | 0.181 | 0.395 | 0.0072 | 74 | 0.06 | 0.215 | 0.029 |
| slope25_traverse_2_10kg | no | 1.96 | -0.16 | -0.00 | 0.096 | 0.040 | 0.100 | 0.0322 | 242 | 0.38 | 0.164 | 0.020 |
| slope25_latup_1_10kg | no | 0.16 | 0.47 | 0.00 | 0.053 | 0.146 | 0.218 | 0.0328 | 161 | 1.00 | 0.164 | 0.020 |
| slope25_latdown_1_10kg | no | 0.01 | -0.53 | -0.00 | 0.042 | 0.055 | 0.312 | 0.0180 | 71 | 0.41 | 0.164 | 0.020 |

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
