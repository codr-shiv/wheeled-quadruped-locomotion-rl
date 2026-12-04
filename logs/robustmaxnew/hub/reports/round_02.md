# robustmaxnew round 2 (2026-12-04 22:47:17)

REF = hi7_299 (/home/team8914/interiit/xterra_final_submission/logs/speed6/16_wheel_m5_hi7/selected/model_299.pt, cap 7.0). W=34.0 eval + W=33/35 speed checks.

| policy | R (fall/mgn) | F_spd | P_pen | W34 10/0kg | W33 10/0kg | falls 288/fr | unrecov | audit | gap m | ww (fall) | selfcol | torque N*m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF | +0.00 (+0.0/+0.0) | +0.00 | 0.00 | 5.15/6.14 | 4.87/6.12 | 19/10 | 94 | 267/307 | 0.0018 | 8 (1) | 125 | 25.93 |
| m0 | +35.25 (+22.5/+12.8) | +4.41 | 12.52 | 5.39/6.32 | 5.15/6.31 | 8/9 | 120 | 270/307 | 0.0271 | 2 (0) | 65 | 27.26 |
| m1 | +67.67 (+54.8/+12.9) | -1.60 | 19.43 | 4.98/6.27 | 4.69/6.25 | 8/1 | 100 | 268/307 | 0.0299 | 7 (0) | 70 | 26.81 |
| m2 | +73.46 (+66.0/+7.5) | -3.40 | 9.68 | 4.86/6.25 | 4.55/6.23 | 6/7 | 66 | 267/307 | 0.0308 | 10 (0) | 116 | 25.82 |
| m3 | -48.27 (-52.2/+4.0) | +8.75 | 51.87 | 5.65/6.42 | 5.43/6.39 | 24/18 | 111 | 272/307 | 0.0241 | 1 (0) | 117 | 27.44 |
| m4 | +81.11 (+68.0/+13.1) | -6.13 | 20.37 | 4.82/5.88 | 4.55/5.83 | 5/5 | 66 | 265/307 | 0.0184 | 4 (0) | 74 | 24.87 |

Decision: best None (R -, F_speed -); rank []

- m0: vetoed: S slope falls 0 / selfc 1; S slope_targets_met 5 < REF 6; T 5 s motor RMS 27.26 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 8/288 > cap 5; F fresh falls 9/288 > 6; R screen trips/min 3.224 > 1.15 x REF 2.610; R screen unrecovered 120 > REF 94 + 8; R fresh trips/min 2.934 > 1.15 x REF 2.395 -> exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 0.64, 'G4': 1.0, 'G5': 1.562}
- m1: vetoed: A lost critical audit checks ['yaw_+1_mu1|hips near 0']; S slope falls 1 / selfc 1; S slope_targets_met 5 < REF 6; T 5 s motor RMS 26.81 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 8/288 > cap 5; V3 W34 10kg speed 4.98 < REF 5.15 - 0.10; V3 W33 10kg speed 4.69 < REF 4.87 - 0.15 -> exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 0.64, 'G4': 1.562, 'G5': 1.562}
- m2: vetoed: F screen falls 6/288 > cap 5; F fresh falls 7/288 > 6; V3 W34 10kg speed 4.86 < REF 5.15 - 0.10; V3 W33 10kg speed 4.55 < REF 4.87 - 0.15 -> exploit_soft <- r02/m2 {'G1': 1.4, 'G2': 1.562, 'G3': 0.64, 'G4': 1.562, 'G5': 1.0}
- m3: vetoed: A lost critical audit checks ['yaw_+1_mu1|hips near 0']; Y turn yaw error 0.289 > REF 0.222 + 0.03; T 5 s motor RMS 27.44 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 24/288 > cap 5; F screen falls_scen[cruise55] 19 > REF 12 + 2; F screen falls_scen[stopgo] 4 > REF 1 + 2; F fresh falls 18/288 > 6; R screen unrecovered 111 > REF 94 + 8; R fresh unrecovered 117 > REF 93 + 8 -> exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 0.64, 'G4': 1.562, 'G5': 1.0}
- m4: vetoed: A lost critical audit checks ['fwd_3mps|front wheels not behind hips', 'yaw_+1_mu1|hips near 0']; S slope falls 0 / selfc 1; S slope_targets_met 5 < REF 6; V3 W34 0kg speed 5.88 < REF 6.14 - 0.10; V3 W34 10kg speed 4.82 < REF 5.15 - 0.10; V3 W33 0kg speed 5.83 < REF 6.12 - 0.15; V3 W33 10kg speed 4.55 < REF 4.87 - 0.15 -> exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 1.0, 'G4': 1.562, 'G5': 1.0}
