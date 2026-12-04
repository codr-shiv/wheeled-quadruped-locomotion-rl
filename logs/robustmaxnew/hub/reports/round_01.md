# robustmaxnew round 1 (2026-12-04 19:31:39)

REF = hi7_299 (/home/team8914/interiit/xterra_final_submission/logs/speed6/16_wheel_m5_hi7/selected/model_299.pt, cap 7.0). W=34.0 eval + W=33/35 speed checks.

| policy | R (fall/mgn) | F_spd | P_pen | W34 10/0kg | W33 10/0kg | falls 288/fr | unrecov | audit | gap m | ww (fall) | selfcol | torque N*m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF | +0.00 (+0.0/+0.0) | +0.00 | 0.00 | 5.15/6.14 | 4.87/6.12 | 19/12 | 94 | 267/307 | 0.0018 | 8 (1) | 125 | 25.93 |
| m0 | +1.84 (+3.8/-1.9) | +2.70 | 27.05 | 5.21/6.45 | 5.12/6.36 | 12/18 | 84 | 274/307 | 0.0248 | 11 (0) | 138 | 29.02 |
| m1 | +30.44 (+19.5/+10.9) | +6.81 | 10.00 | 5.57/6.29 | 5.28/6.26 | 10/12 | 107 | 270/307 | 0.0265 | 3 (0) | 92 | 25.94 |
| m2 | +35.53 (+32.0/+3.5) | +5.05 | 11.29 | 5.41/6.37 | 5.15/6.34 | 9/8 | 113 | 271/307 | 0.0286 | 13 (2) | 115 | 28.15 |
| m3 | +31.62 (+19.0/+12.6) | -8.39 | 35.17 | 4.52/6.21 | 4.19/6.09 | 12/12 | 99 | 275/307 | 0.0303 | 14 (1) | 88 | 26.43 |
| m4 | -1.29 (-6.8/+5.5) | +0.41 | 23.77 | 5.13/6.24 | 4.79/6.18 | 15/15 | 101 | 271/307 | 0.0298 | 9 (2) | 114 | 27.38 |

Decision: best None (R -, F_speed -); rank []

- m0: vetoed: A lost critical audit checks ['push_moving_5mps|recovers from 250 N push']; T 5 s motor RMS 29.02 N*m (thigh, 7 m/s, 10 kg) > 26.5; F screen falls 12/288 > cap 5; F fresh falls 18/288 > 6 -> exploit_soft <- r01/m1 {'G1': 1.12, 'G2': 1.25, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25}
- m1: vetoed: F screen falls 10/288 > cap 5; F fresh falls 12/288 > 6; R screen unrecovered 107 > REF 94 + 8 -> exploit_soft <- r01/m1 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25}
- m2: vetoed: Y turn yaw error 0.307 > REF 0.222 + 0.03; T 5 s motor RMS 28.15 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 9/288 > cap 5; F fresh falls 8/288 > 6; R screen trips/min 3.530 > 1.15 x REF 2.610; R screen unrecovered 113 > REF 94 + 8; R fresh trips/min 3.306 > 1.15 x REF 2.400; C ww_fall_after 2 > REF 1 -> exploit_soft <- r01/m1 {'G1': 1.12, 'G2': 1.25, 'G3': 0.8, 'G4': 1.25, 'G5': 1.25}
- m3: vetoed: F screen falls 12/288 > cap 5; F screen falls_scen[steer4] 10 > REF 6 + 2; F fresh falls 12/288 > 6; V3 W34 10kg speed 4.52 < REF 5.15 - 0.10; V3 W33 10kg speed 4.19 < REF 4.87 - 0.15 -> exploit_soft <- r01/m1 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 0.8, 'G5': 1.25}
- m4: vetoed: T 5 s motor RMS 27.38 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 15/288 > cap 5; F fresh falls 15/288 > 6; R fresh unrecovered 120 > REF 100 + 8; C ww_fall_after 2 > REF 1 -> exploit_soft <- r01/m1 {'G1': 1.75, 'G2': 1.25, 'G3': 0.8, 'G4': 0.8, 'G5': 0.8}
