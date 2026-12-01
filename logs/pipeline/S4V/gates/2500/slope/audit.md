# Deployability audit: `/home/team8914/interiit/xterra_high_speed_challenge/logs/pipeline/S4V/gates/2500/export/final.pt`

**Gate: FAIL**, 288/296 checks pass. Top speed: .

## Failed checks

| Scenario | Rule | Value | Threshold |
|---|---|---|---|
| slope15_latup_1_0kg | no roll lean in sideways motion | 0.105 | 0.1 |
| slope15_latdown_1_0kg | no roll lean in sideways motion | 0.107 | 0.1 |
| slope20_latup_1_0kg | no roll lean in sideways motion | 0.11 | 0.1 |
| slope20_latdown_1_0kg | no roll lean in sideways motion | 0.12 | 0.1 |
| slope25_latup_1_0kg | no roll lean in sideways motion | 0.114 | 0.1 |
| slope25_latdown_1_0kg | no roll lean in sideways motion | 0.115 | 0.1 |
| slope25_down_4.19_10kg | no knee/base ground touch | 1 | 0 |
| slope25_latup_1_10kg | no roll lean in sideways motion | 0.1 | 0.1 |

## Scenario errors

- slope15_up_3_0kg: ValueError: ParseXML: empty file '/home/team8914/interiit/xterra_high_speed_challenge/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml'

## Per-scenario summary

| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slope15_hold_0kg | no | -0.09 | 0.00 | 0.00 | 0.000 | 0.232 | 0.023 | 0.0412 | 0 | - | 0.083 | 0.176 |
| slope15_up_1_0kg | no | 1.50 | -0.01 | -0.00 | 0.039 | 0.161 | 0.003 | 0.0392 | 229 | 0.68 | 0.083 | 0.176 |
| slope15_down_1_0kg | no | 1.04 | 0.00 | -0.00 | 0.018 | 0.151 | 0.044 | 0.0414 | 1 | 0.00 | 0.101 | 0.157 |
| slope15_up_2_0kg | no | 2.52 | -0.00 | -0.03 | 0.021 | 0.200 | 0.109 | 0.0332 | 458 | 0.81 | 0.083 | 0.158 |
| slope15_down_2_0kg | no | 2.03 | 0.00 | -0.00 | 0.028 | 0.111 | 0.008 | 0.0407 | 22 | 0.05 | 0.101 | 0.157 |
| slope15_down_3_0kg | no | 2.92 | 0.00 | -0.01 | 0.038 | 0.091 | 0.051 | 0.0387 | 80 | 0.12 | 0.101 | 0.157 |
| slope15_up_4.19_0kg | no | 3.40 | -0.03 | -0.06 | 0.021 | 0.192 | 0.183 | 0.0332 | 642 | 0.84 | 0.087 | 0.138 |
| slope15_down_4.19_0kg | no | 3.64 | 0.01 | -0.02 | 0.017 | 0.107 | 0.294 | 0.0268 | 151 | 0.18 | 0.101 | 0.142 |
| slope15_traverse_2_0kg | no | 2.06 | -0.10 | -0.13 | 0.031 | 0.056 | 0.066 | 0.0402 | 78 | 0.17 | 0.092 | 0.099 |
| slope15_latup_1_0kg | no | 0.18 | 0.74 | 0.06 | 0.010 | 0.100 | 0.170 | 0.0332 | 135 | 0.78 | 0.092 | 0.099 |
| slope15_latdown_1_0kg | no | 0.13 | -0.88 | -0.02 | 0.000 | 0.098 | 0.169 | 0.0330 | 81 | 0.40 | 0.094 | 0.094 |
| slope15_hold_10kg | no | -0.15 | 0.00 | 0.00 | 0.008 | 0.220 | 0.051 | 0.0394 | 0 | - | 0.075 | 0.174 |
| slope15_up_1_10kg | no | 1.47 | -0.03 | -0.01 | 0.057 | 0.154 | 0.059 | 0.0392 | 289 | 0.61 | 0.080 | 0.172 |
| slope15_down_1_10kg | no | 1.04 | 0.01 | -0.02 | 0.035 | 0.148 | 0.066 | 0.0396 | 1 | 0.00 | 0.149 | 0.109 |
| slope15_up_2_10kg | no | 2.51 | 0.01 | -0.04 | 0.052 | 0.192 | 0.116 | 0.0344 | 539 | 0.66 | 0.081 | 0.145 |
| slope15_down_2_10kg | no | 2.07 | 0.02 | -0.01 | 0.043 | 0.102 | 0.060 | 0.0396 | 20 | 0.03 | 0.149 | 0.109 |
| slope15_up_3_10kg | no | 3.02 | 0.12 | 0.01 | 0.057 | 0.186 | 0.150 | 0.0312 | 686 | 0.70 | 0.083 | 0.138 |
| slope15_down_3_10kg | no | 2.94 | 0.01 | 0.00 | 0.059 | 0.085 | 0.034 | 0.0390 | 38 | 0.04 | 0.149 | 0.109 |
| slope15_up_4.19_10kg | no | 1.47 | 0.02 | 0.13 | 0.077 | 0.103 | 0.197 | 0.0358 | 283 | 0.60 | 0.094 | 0.164 |
| slope15_down_4.19_10kg | no | 3.86 | 0.11 | -0.05 | 0.018 | 0.143 | 0.226 | 0.0294 | 118 | 0.09 | 0.149 | 0.109 |
| slope15_traverse_2_10kg | no | 2.08 | -0.09 | -0.13 | 0.042 | 0.048 | 0.071 | 0.0378 | 101 | 0.15 | 0.098 | 0.102 |
| slope15_latup_1_10kg | no | 0.08 | 0.72 | 0.00 | 0.026 | 0.081 | 0.185 | 0.0322 | 162 | 0.69 | 0.098 | 0.102 |
| slope15_latdown_1_10kg | no | 0.12 | -0.83 | -0.01 | 0.022 | 0.090 | 0.275 | 0.0300 | 111 | 0.41 | 0.099 | 0.102 |
| slope20_hold_0kg | no | -0.17 | -0.00 | -0.00 | 0.001 | 0.315 | 0.029 | 0.0409 | 0 | - | 0.113 | 0.139 |
| slope20_up_1_0kg | no | 1.52 | 0.00 | -0.00 | 0.058 | 0.178 | 0.089 | 0.0391 | 298 | 0.87 | 0.113 | 0.139 |
| slope20_down_1_0kg | no | 0.86 | 0.00 | -0.00 | 0.033 | 0.186 | 0.018 | 0.0413 | 1 | 0.01 | 0.129 | 0.121 |
| slope20_up_2_0kg | no | 2.45 | -0.01 | -0.02 | 0.032 | 0.248 | 0.139 | 0.0336 | 582 | 1.06 | 0.113 | 0.139 |
| slope20_down_2_0kg | no | 1.94 | 0.01 | -0.01 | 0.040 | 0.131 | 0.027 | 0.0400 | 11 | 0.02 | 0.129 | 0.121 |
| slope20_up_3_0kg | no | 2.80 | -0.07 | -0.05 | 0.031 | 0.242 | 0.188 | 0.0324 | 660 | 1.05 | 0.113 | 0.132 |
| slope20_down_3_0kg | no | 2.91 | 0.01 | -0.01 | 0.051 | 0.118 | 0.075 | 0.0373 | 14 | 0.02 | 0.129 | 0.121 |
| slope20_up_4.19_0kg | no | 0.57 | 0.00 | -0.01 | 0.051 | 0.172 | 0.125 | 0.0352 | 138 | 1.06 | 0.137 | 0.119 |
| slope20_down_4.19_0kg | no | 3.70 | -0.01 | 0.00 | 0.078 | 0.056 | 0.181 | 0.0307 | 79 | 0.10 | 0.129 | 0.121 |
| slope20_traverse_2_0kg | no | 1.99 | -0.07 | -0.15 | 0.044 | 0.094 | 0.113 | 0.0373 | 55 | 0.12 | 0.121 | 0.065 |
| slope20_latup_1_0kg | no | 0.09 | 0.69 | 0.06 | 0.021 | 0.110 | 0.168 | 0.0315 | 162 | 1.02 | 0.121 | 0.065 |
| slope20_latdown_1_0kg | no | 0.13 | -0.72 | -0.01 | 0.011 | 0.112 | 0.171 | 0.0342 | 78 | 0.48 | 0.121 | 0.061 |
| slope20_hold_10kg | no | -0.26 | -0.00 | -0.00 | 0.011 | 0.289 | 0.116 | 0.0393 | 0 | 0.00 | 0.110 | 0.144 |
| slope20_up_1_10kg | no | 1.49 | -0.04 | -0.01 | 0.071 | 0.180 | 0.097 | 0.0390 | 366 | 0.76 | 0.111 | 0.144 |
| slope20_down_1_10kg | no | 0.92 | 0.01 | -0.01 | 0.051 | 0.188 | 0.112 | 0.0395 | 1 | 0.00 | 0.183 | 0.069 |
| slope20_up_2_10kg | no | 2.32 | 0.08 | 0.02 | 0.067 | 0.232 | 0.138 | 0.0336 | 637 | 0.85 | 0.112 | 0.137 |
| slope20_down_2_10kg | no | 1.97 | 0.04 | -0.01 | 0.057 | 0.130 | 0.086 | 0.0395 | 10 | 0.02 | 0.183 | 0.069 |
| slope20_up_3_10kg | no | 2.23 | 0.03 | -0.00 | 0.053 | 0.226 | 0.140 | 0.0350 | 608 | 0.84 | 0.121 | 0.137 |
| slope20_down_3_10kg | no | 2.94 | 0.01 | 0.01 | 0.071 | 0.113 | 0.047 | 0.0388 | 3 | 0.00 | 0.183 | 0.069 |
| slope20_up_4.19_10kg | no | 0.44 | 0.00 | 0.04 | 0.093 | 0.132 | 0.134 | 0.0375 | 141 | 0.99 | 0.115 | 0.144 |
| slope20_down_4.19_10kg | no | 3.71 | -0.11 | 0.08 | 0.076 | 0.124 | 0.375 | 0.0254 | 79 | 0.07 | 0.183 | 0.069 |
| slope20_traverse_2_10kg | no | 2.04 | -0.07 | -0.15 | 0.057 | 0.099 | 0.096 | 0.0343 | 68 | 0.10 | 0.131 | 0.061 |
| slope20_latup_1_10kg | no | 0.04 | 0.69 | 0.02 | 0.040 | 0.092 | 0.180 | 0.0331 | 196 | 0.88 | 0.131 | 0.061 |
| slope20_latdown_1_10kg | no | 0.11 | -0.72 | -0.04 | 0.030 | 0.108 | 0.270 | 0.0293 | 99 | 0.42 | 0.131 | 0.061 |
| slope25_hold_0kg | no | -0.28 | -0.00 | -0.00 | 0.000 | 0.413 | 0.005 | 0.0407 | 0 | 0.00 | 0.142 | 0.101 |
| slope25_up_1_0kg | no | 1.46 | -0.02 | -0.01 | 0.067 | 0.222 | 0.104 | 0.0404 | 356 | 1.09 | 0.142 | 0.101 |
| slope25_down_1_0kg | no | 0.67 | 0.00 | -0.00 | 0.048 | 0.232 | 0.018 | 0.0408 | 1 | 0.01 | 0.158 | 0.084 |
| slope25_up_2_0kg | no | 2.05 | -0.07 | -0.03 | 0.044 | 0.292 | 0.167 | 0.0352 | 605 | 1.31 | 0.142 | 0.101 |
| slope25_down_2_0kg | no | 1.75 | 0.02 | -0.01 | 0.054 | 0.172 | 0.074 | 0.0375 | 3 | 0.01 | 0.158 | 0.084 |
| slope25_up_3_0kg | no | 0.78 | -0.01 | 0.00 | 0.053 | 0.227 | 0.078 | 0.0371 | 213 | 1.21 | 0.142 | 0.101 |
| slope25_down_3_0kg | no | 2.77 | 0.00 | 0.00 | 0.059 | 0.151 | 0.100 | 0.0361 | 1 | 0.00 | 0.158 | 0.084 |
| slope25_up_4.19_0kg | no | 0.06 | -0.01 | -0.02 | 0.065 | 0.222 | 0.096 | 0.0356 | 92 | - | 0.142 | 0.101 |
| slope25_down_4.19_0kg | no | 3.71 | -0.01 | -0.00 | 0.099 | 0.073 | 0.288 | 0.0348 | 20 | 0.02 | 0.158 | 0.084 |
| slope25_traverse_2_0kg | no | 1.90 | -0.06 | -0.16 | 0.057 | 0.145 | 0.145 | 0.0348 | 52 | 0.12 | 0.150 | 0.029 |
| slope25_latup_1_0kg | no | 0.07 | 0.47 | 0.03 | 0.034 | 0.103 | 0.208 | 0.0303 | 197 | 1.78 | 0.150 | 0.029 |
| slope25_latdown_1_0kg | no | 0.13 | -0.61 | -0.03 | 0.025 | 0.114 | 0.168 | 0.0319 | 62 | 0.44 | 0.150 | 0.029 |
| slope25_hold_10kg | no | -0.42 | 0.00 | 0.00 | 0.012 | 0.378 | 0.080 | 0.0393 | 1 | 0.00 | 0.145 | 0.100 |
| slope25_up_1_10kg | no | 1.42 | -0.04 | -0.01 | 0.082 | 0.221 | 0.145 | 0.0393 | 438 | 0.95 | 0.145 | 0.100 |
| slope25_down_1_10kg | no | 0.72 | 0.01 | -0.01 | 0.068 | 0.251 | 0.125 | 0.0396 | 1 | 0.01 | 0.215 | 0.027 |
| slope25_up_2_10kg | no | 1.60 | -0.03 | -0.01 | 0.053 | 0.291 | 0.174 | 0.0346 | 552 | 1.07 | 0.145 | 0.100 |
| slope25_down_2_10kg | no | 1.80 | 0.04 | -0.01 | 0.070 | 0.182 | 0.070 | 0.0395 | 6 | 0.01 | 0.215 | 0.027 |
| slope25_up_3_10kg | no | 0.48 | 0.01 | 0.05 | 0.077 | 0.193 | 0.119 | 0.0374 | 185 | 1.17 | 0.145 | 0.100 |
| slope25_down_3_10kg | no | 2.83 | 0.01 | 0.00 | 0.080 | 0.147 | 0.095 | 0.0364 | 1 | 0.00 | 0.215 | 0.027 |
| slope25_up_4.19_10kg | no | 0.00 | -0.00 | 0.00 | 0.099 | 0.190 | 0.074 | 0.0387 | 66 | - | 0.145 | 0.100 |
| slope25_down_4.19_10kg | no | 3.77 | 0.05 | -0.00 | 0.125 | 0.072 | 0.461 | 0.0366 | 8 | 0.01 | 0.215 | 0.027 |
| slope25_traverse_2_10kg | no | 1.98 | -0.08 | -0.16 | 0.074 | 0.152 | 0.125 | 0.0308 | 66 | 0.10 | 0.165 | 0.020 |
| slope25_latup_1_10kg | no | 0.08 | 0.55 | 0.02 | 0.057 | 0.095 | 0.216 | 0.0316 | 219 | 1.20 | 0.165 | 0.020 |
| slope25_latdown_1_10kg | no | 0.09 | -0.62 | -0.07 | 0.040 | 0.115 | 0.280 | 0.0303 | 71 | 0.35 | 0.165 | 0.020 |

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
