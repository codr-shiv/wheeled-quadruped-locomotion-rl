2026-12-04 15:20:28 [init] hub /home/team8914/interiit/xterra_final_submission/logs/robustmaxnew/hub, members ['m0', 'm1', 'm2', 'm3', 'm4'], code b043ec01b749 (git fed0aa1a)
2026-12-04 15:20:28 [ref] REF = hi7_299 /home/team8914/interiit/xterra_final_submission/logs/speed6/16_wheel_m5_hi7/selected/model_299.pt (sha f9f0da2acf3e), cap 7.0, config configs/branches/speed6_robusthope.yaml
2026-12-04 15:22:54 [ref] GPU probes run 1: ww 8 (fall after 1), selfcol {'calf_hip': 61, 'other': 8, 'thigh_trunk': 15, 'wheel_wheel_same_side': 33}
2026-12-04 15:25:14 [ref] GPU probes run 2: ww 5 (fall after 0), selfcol {'calf_hip': 62, 'other': 7, 'thigh_trunk': 22, 'wheel_wheel_same_side': 17}
2026-12-04 15:42:38 [ref] REF metrics: screen falls 19/288, 10kg 5.56/5.43, torque max 25.93 N*m, audit 267/307
2026-12-04 15:42:38 [round 1] instructions written: m0 {} <- REF, m1 {'G1': 1.4} <- REF, m2 {'G3': 1.4} <- REF, m3 {'G2': 1.3, 'G5': 1.25} <- REF, m4 {'G4': 0.8, 'G1': 1.2} <- REF
2026-12-04 15:42:38 [run] overlapping REF fresh-seed screen for round 1 (seeds 800+96)
2026-12-04 15:42:38 [worker] r01/m0: training (attempt 1) seed 1000 scales {} parent ref/model_REF.pt
2026-12-04 16:08:42 [worker] last: done, health ok
2026-12-04 16:09:08 [worker] r01/m1: training (attempt 1) seed 1001 scales {'G1': 1.4} parent ref/model_REF.pt
2026-12-04 16:29:40 [ops] STOP requested: stop after round 1, then set eval_workers=12 and resume (fine_tune/ops/resume_after_round.py)
2026-12-04 16:37:08 [worker] last: done, health ok
2026-12-04 16:37:38 [worker] r01/m2: training (attempt 1) seed 1002 scales {'G3': 1.4} parent ref/model_REF.pt
2026-12-04 17:05:47 [worker] last: done, health ok
2026-12-04 17:06:09 [worker] r01/m3: training (attempt 1) seed 1003 scales {'G2': 1.3, 'G5': 1.25} parent ref/model_REF.pt
2026-12-04 17:33:41 [worker] last: done, health ok
2026-12-04 17:34:09 [worker] r01/m4: training (attempt 1) seed 1004 scales {'G4': 0.8, 'G1': 1.2} parent ref/model_REF.pt
2026-12-04 18:01:47 [worker] last: done, health ok

### Round 1 decision (2026-12-04 19:31:39)

| member | scales | R (fall/mgn) | F_speed | P_pen | falls screen / fresh | torque N*m | gap m | vetoes |
|---|---|---|---|---|---|---|---|---|
| m0 | {} | +1.84 (+3.8/-1.9) | +2.70 | 27.05 | 12 / 18 | 29.02 | 0.0248 | A lost critical audit checks ['push_moving_5mps|recovers from 250 N push']; T 5 s motor RMS 29.02 N*m (thigh, 7 m/s, 10 kg) > 26.5; F screen falls 12/288 > cap 5; F fresh falls 18/288 > 6 |
| m1 | {'G1': 1.4} | +30.44 (+19.5/+10.9) | +6.81 | 10.00 | 10 / 12 | 25.94 | 0.0265 | F screen falls 10/288 > cap 5; F fresh falls 12/288 > 6; R screen unrecovered 107 > REF 94 + 8 |
| m2 | {'G3': 1.4} | +35.53 (+32.0/+3.5) | +5.05 | 11.29 | 9 / 8 | 28.15 | 0.0286 | Y turn yaw error 0.307 > REF 0.222 + 0.03; T 5 s motor RMS 28.15 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 9/288 > cap 5; F fresh falls 8/288 > 6; R screen trips/min 3.530 > 1.15 x REF 2.610; R screen unrecovered 113 > REF 94 + 8; R fresh trips/min 3.306 > 1.15 x REF 2.400; C ww_fall_after 2 > REF 1 |
| m3 | {'G2': 1.3, 'G5': 1.25} | +31.62 (+19.0/+12.6) | -8.39 | 35.17 | 12 / 12 | 26.43 | 0.0303 | F screen falls 12/288 > cap 5; F screen falls_scen[steer4] 10 > REF 6 + 2; F fresh falls 12/288 > 6; V3 W34 10kg speed 4.52 < REF 5.15 - 0.10; V3 W33 10kg speed 4.19 < REF 4.87 - 0.15 |
| m4 | {'G4': 0.8, 'G1': 1.2} | -1.29 (-6.8/+5.5) | +0.41 | 23.77 | 15 / 15 | 27.38 | 0.0298 | T 5 s motor RMS 27.38 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 15/288 > cap 5; F fresh falls 15/288 > 6; R fresh unrecovered 120 > REF 100 + 8; C ww_fall_after 2 > REF 1 |

rank: []; best None F None
rules active: []; trust 0.6 -> 0.6 (hits model None / random None); model active False on 5 points
actions: m0 exploit_soft <- r01/m1 {'G1': 1.12, 'G2': 1.25, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} (veto: A lost critical audit checks ['push_moving_5mps|recovers from 250 N push']; T 5 s motor RMS 29.02 N*m (thigh, 7 m/s, 10 kg) > 26.5; F screen falls 12/288 > cap 5; F fresh falls 18/288 > 6 [soft recovery <- r01/m1]); m1 exploit_soft <- r01/m1 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} (veto: F screen falls 10/288 > cap 5; F fresh falls 12/288 > 6; R screen unrecovered 107 > REF 94 + 8 [soft recovery <- r01/m1]); m2 exploit_soft <- r01/m1 {'G1': 1.12, 'G2': 1.25, 'G3': 0.8, 'G4': 1.25, 'G5': 1.25} (veto: Y turn yaw error 0.307 > REF 0.222 + 0.03; T 5 s motor RMS 28.15 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 9/288 > cap 5; F fresh falls 8/288 > 6; R screen trips/min 3.530 > 1.15 x REF 2.610; R screen unrecovered 113 > REF 94 + 8; R fresh trips/min 3.306 > 1.15 x REF 2.400; C ww_fall_after 2 > REF 1 [soft recovery <- r01/m1]); m3 exploit_soft <- r01/m1 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 0.8, 'G5': 1.25} (veto: F screen falls 12/288 > cap 5; F screen falls_scen[steer4] 10 > REF 6 + 2; F fresh falls 12/288 > 6; V3 W34 10kg speed 4.52 < REF 5.15 - 0.10; V3 W33 10kg speed 4.19 < REF 4.87 - 0.15 [soft recovery <- r01/m1]); m4 exploit_soft <- r01/m1 {'G1': 1.75, 'G2': 1.25, 'G3': 0.8, 'G4': 0.8, 'G5': 0.8} (veto: T 5 s motor RMS 27.38 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 15/288 > cap 5; F fresh falls 15/288 > 6; R fresh unrecovered 120 > REF 100 + 8; C ww_fall_after 2 > REF 1 [soft recovery <- r01/m1])

2026-12-04 19:31:39 [gate] round 1 decided AUTOMATICALLY: best None (F None); report /home/team8914/interiit/xterra_final_submission/logs/robustmaxnew/hub/reports/round_01.md
2026-12-04 19:31:39 [run] STOPPED after round 1: user STOP file. Next: `coordinator.py final`
2026-12-04 19:31:40 [ops] resumed at round 2 with eval_workers=12; code hash b043ec01b749 -> 7e8df1078351
2026-12-04 19:32:20 [round 2] instructions written: m0 {'G1': 1.12, 'G2': 1.25, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} <- member, m1 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} <- member, m2 {'G1': 1.12, 'G2': 1.25, 'G3': 0.8, 'G4': 1.25, 'G5': 1.25} <- member, m3 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 0.8, 'G5': 1.25} <- member, m4 {'G1': 1.75, 'G2': 1.25, 'G3': 0.8, 'G4': 0.8, 'G5': 0.8} <- member
2026-12-04 19:32:46 [ops] bug fix before round 2 (archive-id parents, fine_tune/pbt/coordinator.py); code hash 7e8df1078351 -> f8f2d9462b4d; relaunch
2026-12-04 19:32:46 [round 2] instructions written: m0 {'G1': 1.12, 'G2': 1.25, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} <- member, m1 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} <- member, m2 {'G1': 1.12, 'G2': 1.25, 'G3': 0.8, 'G4': 1.25, 'G5': 1.25} <- member, m3 {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 0.8, 'G5': 1.25} <- member, m4 {'G1': 1.75, 'G2': 1.25, 'G3': 0.8, 'G4': 0.8, 'G5': 0.8} <- member
2026-12-04 19:32:46 [run] overlapping REF fresh-seed screen for round 2 (seeds 900+96)
2026-12-04 19:32:46 [worker] r02/m0: training (attempt 1) seed 2000 scales {'G1': 1.12, 'G2': 1.25, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} parent rounds/r01/m1/out/model_300.pt
2026-12-04 19:33:44 [ops] NOTE: the 19:32:20 '[round 2] instructions written' line came from an offline test on a hard-linked copy of this hub (shared log file only); the real round-2 instructions are the 19:32:46 ones
2026-12-04 20:00:13 [worker] last: done, health ok
2026-12-04 20:00:16 [worker] r02/m1: training (attempt 1) seed 2001 scales {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} parent rounds/r01/m1/out/model_300.pt
2026-12-04 20:33:07 [worker] last: done, health ok
2026-12-04 20:33:17 [worker] r02/m2: training (attempt 1) seed 2002 scales {'G1': 1.12, 'G2': 1.25, 'G3': 0.8, 'G4': 1.25, 'G5': 1.25} parent rounds/r01/m1/out/model_300.pt
2026-12-04 21:05:17 [worker] last: done, health ok
2026-12-04 21:05:17 [worker] r02/m3: training (attempt 1) seed 2003 scales {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 0.8, 'G5': 1.25} parent rounds/r01/m1/out/model_300.pt
2026-12-04 21:37:18 [worker] last: done, health ok
2026-12-04 21:37:47 [worker] r02/m4: training (attempt 1) seed 2004 scales {'G1': 1.75, 'G2': 1.25, 'G3': 0.8, 'G4': 0.8, 'G5': 0.8} parent rounds/r01/m1/out/model_300.pt
2026-12-04 22:10:32 [worker] last: done, health ok

### Round 2 decision (2026-12-04 22:47:17)

| member | scales | R (fall/mgn) | F_speed | P_pen | falls screen / fresh | torque N*m | gap m | vetoes |
|---|---|---|---|---|---|---|---|---|
| m0 | {'G1': 1.12, 'G2': 1.25, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} | +35.25 (+22.5/+12.8) | +4.41 | 12.52 | 8 / 9 | 27.26 | 0.0271 | S slope falls 0 / selfc 1; S slope_targets_met 5 < REF 6; T 5 s motor RMS 27.26 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 8/288 > cap 5; F fresh falls 9/288 > 6; R screen trips/min 3.224 > 1.15 x REF 2.610; R screen unrecovered 120 > REF 94 + 8; R fresh trips/min 2.934 > 1.15 x REF 2.395 |
| m1 | {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 1.25, 'G5': 1.25} | +67.67 (+54.8/+12.9) | -1.60 | 19.43 | 8 / 1 | 26.81 | 0.0299 | A lost critical audit checks ['yaw_+1_mu1|hips near 0']; S slope falls 1 / selfc 1; S slope_targets_met 5 < REF 6; T 5 s motor RMS 26.81 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 8/288 > cap 5; V3 W34 10kg speed 4.98 < REF 5.15 - 0.10; V3 W33 10kg speed 4.69 < REF 4.87 - 0.15 |
| m2 | {'G1': 1.12, 'G2': 1.25, 'G3': 0.8, 'G4': 1.25, 'G5': 1.25} | +73.46 (+66.0/+7.5) | -3.40 | 9.68 | 6 / 7 | 25.82 | 0.0308 | F screen falls 6/288 > cap 5; F fresh falls 7/288 > 6; V3 W34 10kg speed 4.86 < REF 5.15 - 0.10; V3 W33 10kg speed 4.55 < REF 4.87 - 0.15 |
| m3 | {'G1': 1.75, 'G2': 0.8, 'G3': 1.25, 'G4': 0.8, 'G5': 1.25} | -48.27 (-52.2/+4.0) | +8.75 | 51.87 | 24 / 18 | 27.44 | 0.0241 | A lost critical audit checks ['yaw_+1_mu1|hips near 0']; Y turn yaw error 0.289 > REF 0.222 + 0.03; T 5 s motor RMS 27.44 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 24/288 > cap 5; F screen falls_scen[cruise55] 19 > REF 12 + 2; F screen falls_scen[stopgo] 4 > REF 1 + 2; F fresh falls 18/288 > 6; R screen unrecovered 111 > REF 94 + 8; R fresh unrecovered 117 > REF 93 + 8 |
| m4 | {'G1': 1.75, 'G2': 1.25, 'G3': 0.8, 'G4': 0.8, 'G5': 0.8} | +81.11 (+68.0/+13.1) | -6.13 | 20.37 | 5 / 5 | 24.87 | 0.0184 | A lost critical audit checks ['fwd_3mps|front wheels not behind hips', 'yaw_+1_mu1|hips near 0']; S slope falls 0 / selfc 1; S slope_targets_met 5 < REF 6; V3 W34 0kg speed 5.88 < REF 6.14 - 0.10; V3 W34 10kg speed 4.82 < REF 5.15 - 0.10; V3 W33 0kg speed 5.83 < REF 6.12 - 0.15; V3 W33 10kg speed 4.55 < REF 4.87 - 0.15 |

rank: []; best None F None
rules active: []; trust 0.6 -> 0.6 (hits model None / random None); model active True on 10 points
actions: m0 exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 0.64, 'G4': 1.0, 'G5': 1.562} (veto: S slope falls 0 / selfc 1; S slope_targets_met 5 < REF 6; T 5 s motor RMS 27.26 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 8/288 > cap 5; F fresh falls 9/288 > 6; R screen trips/min 3.224 > 1.15 x REF 2.610; R screen unrecovered 120 > REF 94 + 8; R fresh trips/min 2.934 > 1.15 x REF 2.395 [soft recovery <- r02/m2]); m1 exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 0.64, 'G4': 1.562, 'G5': 1.562} (veto: A lost critical audit checks ['yaw_+1_mu1|hips near 0']; S slope falls 1 / selfc 1; S slope_targets_met 5 < REF 6; T 5 s motor RMS 26.81 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 8/288 > cap 5; V3 W34 10kg speed 4.98 < REF 5.15 - 0.10; V3 W33 10kg speed 4.69 < REF 4.87 - 0.15 [soft recovery <- r02/m2]); m2 exploit_soft <- r02/m2 {'G1': 1.4, 'G2': 1.562, 'G3': 0.64, 'G4': 1.562, 'G5': 1.0} (veto: F screen falls 6/288 > cap 5; F fresh falls 7/288 > 6; V3 W34 10kg speed 4.86 < REF 5.15 - 0.10; V3 W33 10kg speed 4.55 < REF 4.87 - 0.15 [soft recovery <- r02/m2]); m3 exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 0.64, 'G4': 1.562, 'G5': 1.0} (veto: A lost critical audit checks ['yaw_+1_mu1|hips near 0']; Y turn yaw error 0.289 > REF 0.222 + 0.03; T 5 s motor RMS 27.44 N*m (thigh, 7 m/s, 0 kg) > 26.5; F screen falls 24/288 > cap 5; F screen falls_scen[cruise55] 19 > REF 12 + 2; F screen falls_scen[stopgo] 4 > REF 1 + 2; F fresh falls 18/288 > 6; R screen unrecovered 111 > REF 94 + 8; R fresh unrecovered 117 > REF 93 + 8 [soft recovery <- r02/m2]); m4 exploit_soft <- r02/m2 {'G1': 0.896, 'G2': 1.562, 'G3': 1.0, 'G4': 1.562, 'G5': 1.0} (veto: A lost critical audit checks ['fwd_3mps|front wheels not behind hips', 'yaw_+1_mu1|hips near 0']; S slope falls 0 / selfc 1; S slope_targets_met 5 < REF 6; V3 W34 0kg speed 5.88 < REF 6.14 - 0.10; V3 W34 10kg speed 4.82 < REF 5.15 - 0.10; V3 W33 0kg speed 5.83 < REF 6.12 - 0.15; V3 W33 10kg speed 4.55 < REF 4.87 - 0.15 [soft recovery <- r02/m2])

2026-12-04 22:47:17 [gate] round 2 decided AUTOMATICALLY: best None (F None); report /home/team8914/interiit/xterra_final_submission/logs/robustmaxnew/hub/reports/round_02.md
2026-12-04 22:47:17 [run] STOPPED after round 2: every member vetoed in rounds [1, 2] (restart_from_ref twice): stop and report. Next: `coordinator.py final`
