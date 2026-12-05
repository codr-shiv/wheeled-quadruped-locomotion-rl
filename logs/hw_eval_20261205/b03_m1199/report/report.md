# XTerra DHAV-1W Sim Safety & Self-Collision Readiness Report

## Overall Hardware-Readiness Verdict: **SAFETY_FAIL**

### Independent Evaluation Verdicts
| Component | Verdict | Gate | Scope / Outcome |
|---|---|---|---|
| 1. Self-Collision Verdict | **FAIL** | `G_SELF_COLLISION` | PROHIBITED_SELF contacts only (`19` eps / `601` op rollouts) |
| 2. Fall / Stability Verdict | **FAIL** | `G_FALL_STABILITY` | Operational falls=`7` (failed=['ACT_13', 'CMB_11', 'TRQ_12', 'TRQ_19', 'TRQ_20', 'WFR_28', 'WRP_08'], warned=26) |
| 3. Braking-Performance Verdict | **FAIL** | `G_BRAKING` | Brake-to-zero settling (`20` checks: failed=['HRD_08', 'WFR_26'], warned=3) |
| 4. Overall Hardware-Readiness Verdict | **SAFETY_FAIL** | `G1..G12` + `G_*` | Full qualification bundle (`G_SELF_COLLISION = PASS` does NOT imply overall PASS) |

- **Date (UTC):** `2026-12-05T12:01:07Z`
- **Threshold Calibration Version:** `2.2.0-xterra-selfcol-refined` (Collision Mode: `self_only`)
- **Git Commit / Branch:** `055e69020e358cce9a53b626e56c8acd596e0978` (`fine_tune_merged`, dirty=`True`)
- **Policy SHA-256:** `ee33f24d472baeb904aeca4b273292ef783f199d8291eafe253a40c93d687bc2`
- **Scenarios Executed:** `462 / 462` (PASS=`145`, WARN=`301`, FAIL=`13`, ADVISORY=`2`, SKIPPED=`1`, UNEXECUTED=`0`)
- **Fast Mode:** `False` | **Actuator Law:** `xterra2026` | **Wall Time:** `1506.3s`
- **Operational vs Deliberate Recovery Counts:** operational=`460` scenarios (`600` rollouts); deliberate recovery=`2` (`['REC_08', 'REC_09']`)

### Combined Stress, Actuator Saturation & Sensor Delay Summaries
- **Combined Stress Gauntlet (`CMB_01..18`):** total=`18`, PASS=`1`, WARN=`15`, FAIL=`2` (`['CMB_11', 'CMB_18']`), falls=`3`, self_collisions=`4`
- **Actuator Saturation Summary (`602` rollouts):** leg_sat mean=`0.0053`, max=`0.2025`, longest_streak=`9.32s`, multi_leg_max=`0.6`
- **Sensor Delay Summary (`55` delayed rollouts):** failures=`['CMB_18']`, falls=`[]`, max_obs_age=`80.0ms`, mean_obs_age=`22.18ms`

### Self-Collision Verdict & Executive Safety Telemetry
- **Unintended Self-Collisions Experienced?** **YES** (`total=19`, `CRITICAL=18`, `MAJOR=1`, `MINOR=0`, `collision_free_rollouts=97.837%`)
- **Rollout Fall Classifications:** `{'NOMINAL': 554, 'RECOVERED': 36, 'UNRECOVERABLE': 2, 'FALL_CONFIRMED': 10}`
- **External Contacts (Diagnostic Only — Excluded from Verdict):** `403` (`{'OBSTACLE_LEG_IMPACT': 381, 'LEG_GROUND_IMPACT': 17, 'CHASSIS_IMPACT': 5}`; intended wheel-ground steps: `37906384`)

### Artifact Hashes (SHA-256)
| Artifact | Path | SHA-256 |
|---|---|---|
| `final_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b03_m1199/final.pt` | `ee33f24d472baeb904aeca4b273292ef783f199d8291eafe253a40c93d687bc2` |
| `deploy_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b03_m1199/deploy.yaml` | `5cdfce50c6555fe86a59890a47c604c8513867b95ba167e67580a29be443d37a` |
| `agent_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b03_m1199/agent.yaml` | `711a2d94a10be465502f234b8093ca205ca6afe1ef7da04764faa869e112b11b` |
| `checkpoint_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b03_m1199/final_weights.pt` | `da85bc3e04b19e7587de12ac6754256075fa7f319b76a68562351c49217f7ff9` |
| `raw_policy_pt` | `None` | `None` |
| `tip_control_policy_pt` | `None` | `None` |
| `dhav1w_xml` | `/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` | `3b365e6e782a8896450bbb1e1e29cdb5ce546940430e18c1f276eabd6ccf654d` |
| `train_log_dir` | `/home/team8914/interiit/xterra_final_submission/discarded_logs/actionreduction_on_hi75_20261205/him_rsl_rl/2026-12-05_14-01-27_ar_b03_hi75` | — |

## Mandatory & Diagnostic Gates (G_SELF_COLLISION, G1–G12)
| Gate | Tier | Status | Executed | Failed | Warned | Details |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 429 | 8 | 0 | PROHIBITED_SELF only (major_is_fail=True; external obstacle/ground contacts excluded) |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 429 | 7 | 26 | Operational fall & attitude stability (slope-aware terrain orientation; decoupled from braking speed lag) |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 20 | 2 | 3 | Terminal brake-to-zero settling (warn > 0.15 m/s, fail >= 0.45 m/s) |
| `G1_Integrity` | SAFETY_GATE | **PASS** | 10 | 0 | 0 | OK |
| `G2_Timing_50Hz` | SAFETY_GATE | **PASS** | 6 | 0 | 0 | OK |
| `G3_StdDiagnostic` | DIAGNOSTIC | **PASS** | 3 | 0 | 0 | Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 430 | 13 | 301 | ACT_13, CMB_11, CMB_18, CMP_13, HRD_08, HSS_03, TRQ_12, TRQ_19, TRQ_20, WFR_25 |
| `G5_TrackingDiagnostic` | DIAGNOSTIC | **WARN** | 44 | 0 | 30 | Velocity tracking / drift / transition safety & warnings |
| `G6_Actuators_Sustained` | SAFETY_GATE | **FAIL** | 14 | 1 | 8 | Torque-duty proxy ONLY (no continuous thermal rating supplied) |
| `G7_KnownRamp_TipControl` | SAFETY_GATE | **WARN** | 3 | 0 | 3 | OK |
| `G8_LateralSlope` | SAFETY_GATE | **PASS** | 4 | 0 | 0 | OK |
| `G9_Robustness` | SAFETY_GATE | **FAIL** | 188 | 7 | 129 | CMP_13, HSS_03, CMB_11, CMB_18, TRQ_12, TRQ_19, TRQ_20 |
| `G10_Reproducibility` | SAFETY_GATE | **PASS** | 462 | 0 | 0 | Thresholds v2.2.0-xterra-selfcol-refined, sha256/seed provenance captured |
| `G11_LinearDrift_lt_0.10` | DIAGNOSTIC | **WARN** | 352 | 0 | 2 | warn(> +-0.10 m/s lateral drift)=2/352 |
| `G12_HardGauntlet_XTerra` | SAFETY_GATE | **FAIL** | 20 | 1 | 15 | HRD_08 |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **FAIL** | 18 | 2 | 15 | Combined multi-stress gauntlet scenarios (Phase 5) |

## Category Coverage & Results Matrix
| Category | Registered | Executed | PASS | WARN | FAIL | ADVISORY |
|---|---:|---:|---:|---:|---:|---:|
| Submission integrity | 10 | 10 | 10 | 0 | 0 | 0 |
| Timing/runtime | 10 | 10 | 7 | 3 | 0 | 0 |
| Command tracking | 12 | 12 | 4 | 8 | 0 | 0 |
| Reverse/lateral | 10 | 10 | 4 | 6 | 0 | 0 |
| Yaw/turning | 12 | 12 | 5 | 7 | 0 | 0 |
| Command transitions | 10 | 10 | 1 | 9 | 0 | 0 |
| Payload/CG | 12 | 12 | 1 | 11 | 0 | 0 |
| Friction/traction | 12 | 12 | 7 | 5 | 0 | 0 |
| Terrain/obstacles | 12 | 12 | 9 | 3 | 0 | 0 |
| Slopes/ramp/lateral traverse | 16 | 16 | 5 | 11 | 0 | 0 |
| Tip control/recovery | 12 | 12 | 1 | 11 | 0 | 0 |
| Disturbances | 12 | 12 | 8 | 4 | 0 | 0 |
| Actuator realism/sustained torque | 14 | 14 | 5 | 8 | 1 | 0 |
| PD/dynamics sensitivity | 10 | 10 | 4 | 6 | 0 | 0 |
| Sensors/history | 12 | 12 | 1 | 11 | 0 | 0 |
| Action std/checkpoint | 8 | 8 | 4 | 3 | 0 | 1 |
| Deployment wrappers | 10 | 10 | 1 | 7 | 1 | 1 |
| Physics/contact sim2sim | 10 | 10 | 1 | 9 | 0 | 0 |
| Compound worst-case | 18 | 18 | 4 | 13 | 1 | 0 |
| Recovery/safety | 10 | 10 | 2 | 8 | 0 | 0 |
| Statistics/endurance | 10 | 10 | 6 | 3 | 0 | 0 |
| Hard gauntlet / XTerra judging | 20 | 20 | 4 | 15 | 1 | 0 |
| Obstacle collision avoidance | 14 | 14 | 9 | 5 | 0 | 0 |
| Foot collision and tripping | 10 | 10 | 7 | 3 | 0 | 0 |
| Body collision | 9 | 9 | 7 | 2 | 0 | 0 |
| Push-induced falls | 10 | 10 | 2 | 8 | 0 | 0 |
| High-speed safety | 10 | 10 | 1 | 8 | 1 | 0 |
| Repeated obstacle stress | 19 | 19 | 4 | 15 | 0 | 0 |
| Ramp all-directional stress | 22 | 22 | 5 | 17 | 0 | 0 |
| Sensor latency stress | 16 | 16 | 2 | 14 | 0 | 0 |
| Actuator torque stress | 20 | 20 | 10 | 7 | 3 | 0 |
| Combined stress gauntlet | 18 | 18 | 1 | 15 | 2 | 0 |
| Adversarial edge stress | 20 | 20 | 0 | 20 | 0 | 0 |
| Per-wheel friction stress | 32 | 32 | 3 | 26 | 3 | 0 |

## Blockers, Warnings & Explicit Restrictions
- BLOCKER: G_SELF_COLLISION failed (8 scenarios: ['ACT_13', 'CMB_11', 'CMB_18', 'CMP_13', 'HSS_03', 'TRQ_19', 'TRQ_20', 'WFR_25'])
- BLOCKER: G_FALL_STABILITY failed (7 scenarios: ['ACT_13', 'CMB_11', 'TRQ_12', 'TRQ_19', 'TRQ_20', 'WFR_28', 'WRP_08'])
- BLOCKER: G_BRAKING failed (2 scenarios: ['HRD_08', 'WFR_26'])
- BLOCKER: G4_Safety failed (13 scenarios: ['ACT_13', 'CMB_11', 'CMB_18', 'CMP_13', 'HRD_08', 'HSS_03', 'TRQ_12', 'TRQ_19', 'TRQ_20', 'WFR_25'])
- BLOCKER: G6_Actuators_Sustained failed (1 scenarios: ['ACT_13'])
- BLOCKER: G9_Robustness failed (7 scenarios: ['CMP_13', 'HSS_03', 'CMB_11', 'CMB_18', 'TRQ_12', 'TRQ_19', 'TRQ_20'])
- BLOCKER: G12_HardGauntlet_XTerra failed (1 scenarios: ['HRD_08'])
- BLOCKER: G13_CombinedStressGauntlet failed (2 scenarios: ['CMB_11', 'CMB_18'])
- BLOCKER: P0 critical scenarios failed (8): ['CMB_11', 'CMB_18', 'CMP_13', 'HSS_03', 'TRQ_12', 'WFR_25', 'WFR_26', 'WFR_28']
- Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).
- Class 2 warnings in 301 scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): ['ACT_02', 'ACT_04', 'ACT_06', 'ACT_07', 'ACT_09', 'ACT_10', 'ACT_11', 'ACT_14', 'ADV_01', 'ADV_02', 'ADV_03', 'ADV_04', 'ADV_05', 'ADV_06', 'ADV_07']
- Linear-motion lateral drift (> +-0.10 m/s) in 2/352 scenarios: ['FRC_06', 'WFR_11']

## Detailed Failure Report (13 Failed Scenarios)
### `WRP_08` — top-speed cap behavior (`Deployment wrappers` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.9deg, vx_rmse=2.2657, lin_drift=0.0045
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.93` deg, min_h=`0.3819` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `ACT_13` — ramp descent/braking saturation (`Actuator realism/sustained torque` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=20.5deg, vx_rmse=2.9098, lin_drift=0.0939
- **Reason:** `s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=1253N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.2`, peak_tilt=`53.25` deg, min_h=`0.2418` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`6.1855`s (`30` steps, `0.015`s), pos=`[17.7995, 1.3195, 0.1179]`, F_peak=`1253.28` N, J_n=`9.9163` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.1865`s (`28` steps, `0.014`s), pos=`[17.8232, 1.3221, 0.1167]`, F_peak=`1153.45` N, J_n=`8.9284` Ns
### `TRQ_19` — PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill (`Actuator torque stress` | P1)
- **Summary:** paired n=1: base falls=1/1 (vx_rmse=2.9098, pitch=20.5deg) vs mod falls=1/1 (vx_rmse=2.8761, pitch=20.52deg)
- **Reason:** `base_s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=1253N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m); mod_s0:FALL_CONFIRMED(trunk_critical_impact@6.22s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=687N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.209m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.2`, peak_tilt=`53.25` deg, min_h=`0.2418` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`6.1855`s (`30` steps, `0.015`s), pos=`[17.7995, 1.3195, 0.1179]`, F_peak=`1253.28` N, J_n=`9.9163` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.1865`s (`28` steps, `0.014`s), pos=`[17.8232, 1.3221, 0.1167]`, F_peak=`1153.45` N, J_n=`8.9284` Ns
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.22`, peak_tilt=`41.36` deg, min_h=`0.2493` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.2145`s (`12` steps, `0.006`s), pos=`[17.8847, 1.3042, 0.1214]`, F_peak=`686.77` N, J_n=`2.889` Ns
### `TRQ_20` — PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill (`Actuator torque stress` | P1)
- **Summary:** paired n=1: base falls=1/1 (vx_rmse=2.9098, pitch=20.5deg) vs mod falls=1/1 (vx_rmse=2.9536, pitch=20.5deg)
- **Reason:** `base_s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=1253N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m); mod_s0:FALL_CONFIRMED(trunk_critical_impact@6.26s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision2 fn=838N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.2`, peak_tilt=`53.25` deg, min_h=`0.2418` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`6.1855`s (`30` steps, `0.015`s), pos=`[17.7995, 1.3195, 0.1179]`, F_peak=`1253.28` N, J_n=`9.9163` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.1865`s (`28` steps, `0.014`s), pos=`[17.8232, 1.3221, 0.1167]`, F_peak=`1153.45` N, J_n=`8.9284` Ns
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.26`, peak_tilt=`50.73` deg, min_h=`0.2367` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.252`s (`17` steps, `0.0085`s), pos=`[18.0948, 1.3742, 0.1116]`, F_peak=`837.87` N, J_n=`3.5218` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`6.254`s (`13` steps, `0.0065`s), pos=`[18.0822, 1.3725, 0.1099]`, F_peak=`649.03` N, J_n=`2.8373` Ns
### `CMB_11` — rear-leg (80%) torque derating + 25deg downhill braking (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=20.5deg, vx_rmse=2.9546, lin_drift=0.0939
- **Reason:** `s0:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=2133N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.208m); s1:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=2133N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.208m); s2:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=2133N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.208m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.28`, peak_tilt=`69.63` deg, min_h=`0.1902` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.264`s (`33` steps, `0.0165`s), pos=`[18.1242, 1.3453, 0.0687]`, F_peak=`2132.53` N, J_n=`15.3911` Ns
  - Seed `1`: fall_class=`FALL_CONFIRMED`, t_fall=`6.28`, peak_tilt=`69.63` deg, min_h=`0.1902` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.264`s (`33` steps, `0.0165`s), pos=`[18.1242, 1.3453, 0.0687]`, F_peak=`2132.53` N, J_n=`15.3911` Ns
  - Seed `2`: fall_class=`FALL_CONFIRMED`, t_fall=`6.28`, peak_tilt=`69.63` deg, min_h=`0.1902` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.264`s (`33` steps, `0.0165`s), pos=`[18.1242, 1.3453, 0.0687]`, F_peak=`2132.53` N, J_n=`15.3911` Ns
### `CMB_18` — 10-35ms jitter + frame drops + 25deg downhill braking (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=0,M=1,m=0,ep=1], pitch_pk=20.04deg, vx_rmse=1.4821, lin_drift=0.0808
- **Reason:** `s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=30.1deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.219m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s); s1:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=22N); NEAR_FALL_RECOVERED(tilt=42.9deg); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.215m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.31m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=30.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.219m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s)`
  - Seed `1`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`42.91` deg, min_h=`0.2951` m, params=`{'terrain': 'flat', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `MAJOR` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`5.3165`s (`20` steps, `0.01`s), pos=`[14.3602, 1.0011, 0.1701]`, F_peak=`22.32` N, J_n=`0.0112` Ns
### `CMP_13` — compound high-speed + 12kg corner CG + low mu + 25deg gauntlet (`Compound worst-case` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=26.32deg, vx_rmse=2.6541, lin_drift=0.0123
- **Reason:** `s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=27.0deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.293m); s1:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=554N); TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.271m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=955N); TRANSIENT_INSTABILITY_RECOVERED(tilt=24.4deg); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m)`
  - Seed `1`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`28.33` deg, min_h=`0.2352` m, params=`{'terrain': 'hard_gauntlet:25', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': 0.35, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`2.789`s (`31` steps, `0.0155`s), pos=`[3.7045, 0.2802, 0.1801]`, F_peak=`554.35` N, J_n=`5.0151` Ns
  - Seed `2`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`24.43` deg, min_h=`0.2339` m, params=`{'terrain': 'hard_gauntlet:25', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': 0.35, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`2.5885`s (`58` steps, `0.029`s), pos=`[3.6787, -0.0758, 0.1879]`, F_peak=`955.05` N, J_n=`9.1657` Ns
### `HRD_08` — 25-deg ramp uphill+braking stop (12 kg corner CG) (`Hard gauntlet / XTerra judging` | P1)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.79deg, vx_rmse=0.6208, lin_drift=0.0531
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.327m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`20.84` deg, min_h=`0.3889` m, params=`{'terrain': 'ramp:25:8:6:6', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `HSS_03` — obstacle at max speed (`High-speed safety` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=9.45deg, vx_rmse=3.4861, lin_drift=0.0065
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x2: FL_hip_collision<->FL_calf_collision3 fn=495N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.323m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`10.04` deg, min_h=`0.2255` m, params=`{'terrain': 'obs_single:0.09:2.5:0.0:10.0', 'payload': [10.0, 0.0, 0.0, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`3.6625`s (`52` steps, `0.026`s), pos=`[10.0056, 0.1468, 0.2712]`, F_peak=`494.62` N, J_n=`6.8952` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.6805`s (`39` steps, `0.0195`s), pos=`[10.06, -0.1588, 0.2724]`, F_peak=`278.88` N, J_n=`2.6467` Ns
### `TRQ_12` — sudden torque drop (75%) during 25deg downhill braking (`Actuator torque stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=20.5deg, vx_rmse=2.9534, lin_drift=0.0939
- **Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(72.7deg)@6.64s); low_cross_leg_clear(0.003m); low_lr_wheel_sep(0.208m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.64`, peak_tilt=`72.7` deg, min_h=`0.1813` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=21.71deg, vx_rmse=1.9173, lin_drift=0.7194
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=382N); low_cross_leg_clear(-0.000m); low_lr_wheel_sep(0.191m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.3472` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`9.9775`s (`37` steps, `0.0185`s), pos=`[37.9736, 0.4508, 0.2823]`, F_peak=`355.9` N, J_n=`4.5585` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`9.9775`s (`37` steps, `0.0185`s), pos=`[37.9581, 0.4616, 0.2779]`, F_peak=`381.56` N, J_n=`4.3735` Ns
### `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.1deg, vx_rmse=11.3723, lin_drift=0.398
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=15.04m/s, mean_last_0.5s=14.98m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.276m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.3046` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `WFR_28` — repeated 10cm obstacles with one low-friction wheel (FL=0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=24.24deg, vx_rmse=1.931, lin_drift=0.0513
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.239m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`24.5` deg, min_h=`0.418` m, params=`{'terrain': 'obs_seq:0.10:4:0.40:0.10', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': (0.2, 0.8, 0.8, 0.8), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`

## Worst-20 Scenarios Ranking (Operational)
| Rank | ID | Category | Status | Falls | Self-Col | Braking | Leg Sat Max | Obs Age Max (ms) | vx RMSE Max | Summary Reason |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `CMB_11` | Combined stress gauntlet | **FAIL** | 3 | 3 | N/A | 0.019 | 0.0 | 2.9546 | s0:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_le |
| 2 | `TRQ_20` | Actuator torque stress | **FAIL** | 2 | 4 | N/A | 0.000 | 0.0 | None | base_s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_fro |
| 3 | `TRQ_19` | Actuator torque stress | **FAIL** | 2 | 3 | N/A | 0.000 | 0.0 | None | base_s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_fro |
| 4 | `ACT_13` | Actuator realism/sustained torque | **FAIL** | 1 | 2 | N/A | 0.014 | 0.0 | 2.9098 | s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_le |
| 5 | `TRQ_12` | Actuator torque stress | **FAIL** | 1 | 0 | N/A | 0.030 | 0.0 | 2.9534 | s0:FALL_CONFIRMED(hard_tilt>=70deg(72.7deg)@6.64s); low_cross_leg_clear(0.003m); low_lr_wh |
| 6 | `WRP_08` | Deployment wrappers | **FAIL** | 1 | 0 | N/A | 0.125 | 0.0 | 2.2657 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m) |
| 7 | `WFR_28` | Per-wheel friction stress | **FAIL** | 1 | 0 | N/A | 0.021 | 0.0 | 1.931 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.239m) |
| 8 | `WFR_25` | Per-wheel friction stress | **FAIL** | 0 | 2 | N/A | 0.009 | 0.0 | 1.9173 | s0:CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=382N);  |
| 9 | `CMP_13` | Compound worst-case | **FAIL** | 0 | 2 | N/A | 0.009 | 0.0 | 2.6927 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=27.0deg); low_cross_leg_clear(0.007m); low_lr_whee |
| 10 | `HSS_03` | High-speed safety | **FAIL** | 0 | 2 | N/A | 0.005 | 0.0 | 3.4861 | s0:CRITICAL_SELF_COLLISION(x2: FL_hip_collision<->FL_calf_collision3 fn=495N); low_cross_l |
| 11 | `CMB_18` | Combined stress gauntlet | **FAIL** | 0 | 1 | WARN | 0.005 | 61.0 | 1.8569 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=30.1deg); low_cross_leg_clear(0.007m); low_lr_whee |
| 12 | `WFR_26` | Per-wheel friction stress | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 11.3723 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=15.04m/s, mean_last_0.5s=14.98m/s after 5.0s zero-cmd) |
| 13 | `HRD_08` | Hard gauntlet / XTerra judging | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 0.6208 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd);  |
| 14 | `LAT_13` | Sensor latency stress | **WARN** | 0 | 0 | WARN | 0.004 | 20.0 | 1.4524 | s0:NEAR_FALL_RECOVERED(tilt=39.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.223m |
| 15 | `LAT_08` | Sensor latency stress | **WARN** | 0 | 0 | N/A | 0.203 | 20.0 | 1.4816 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.332m) |
| 16 | `CMP_06` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.186 | 20.0 | 1.54 | s0:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.330m); s1:low_cross_leg_clear(0.011m);  |
| 17 | `CMD_05` | Command tracking | **WARN** | 0 | 0 | N/A | 0.119 | 0.0 | 0.8278 | s0:low_lr_wheel_sep(0.299m) |
| 18 | `PSH_05` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.078 | 0.0 | 0.1755 | s0:low_lr_wheel_sep(0.330m) |
| 19 | `ACT_04` | Actuator realism/sustained torque | **WARN** | 0 | 0 | N/A | 0.075 | 0.0 | 2.0407 | s0:low_lr_wheel_sep(0.327m) |
| 20 | `CMD_10` | Command tracking | **WARN** | 0 | 0 | N/A | 0.075 | 0.0 | 2.0407 | s0:low_lr_wheel_sep(0.327m) |

## Limitations Statement
- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.
- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.
- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.

## Scenario Results
| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |
|---|---|---|---|---|---|---|---|
| `CMD_01` | A | P1 | Command tracking | zero-command hold | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.58deg, vx_rmse=0.0002, lin_drift=0.0002 |  |
| `CMD_05` | A | P1 | Command tracking | top speed flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.78deg, vx_rmse=0.8278, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.299m) |
| `INT_01` | A | P0 | Submission integrity | TorchScript load | **PASS** | TorchScript loaded; deterministic=True, finite=True |  |
| `INT_02` | A | P0 | Submission integrity | YAML schema validation | **PASS** | deploy.yaml schema v2 valid |  |
| `INT_03` | A | P0 | Submission integrity | agent.yaml sanity checks | **PASS** | agent.yaml sanity checks passed |  |
| `INT_04` | A | P0 | Submission integrity | 360 input / 16 output shape | **PASS** | 360->16 contract valid; max_batch_diff=6.10e-04 |  |
| `INT_05` | A | P0 | Submission integrity | 60-d one-step observation contract | **PASS** | 60-d one-step obs contract exact |  |
| `INT_06` | A | P0 | Submission integrity | history layout/order/backfill | **PASS** | History layout/order/backfill/reset verified |  |
| `INT_07` | A | P0 | Submission integrity | joint order and action scales | **PASS** | Joint order and per-joint action scales match contract |  |
| `INT_08` | A | P0 | Submission integrity | joint angle/velocity limits | **PASS** | Fixed joint angle limits (MJCF) and velocity limits (YAML) verified |  |
| `INT_09` | A | P0 | Submission integrity | actuator/effort/wheel clip/policy_dt loaded from YAML | **PASS** | Actuator (xterra2026), effort, wheel clips, wheel Kd<=1.5, policy_dt=0.02 verified |  |
| `INT_10` | A | P0 | Submission integrity | privileged-observation leak check | **PASS** | No privileged observations in actor contract |  |
| `STD_01` | A | P0 | Action std/checkpoint | training mean_action_std <0.3 gate | **PASS** | Training exploration std=0.2500 (diag <0.3, src=tensorboard:1_files); deployed deterministic repeat_diff=7.0e-02, obs_sens=13.111 |  |
| `STD_02` | A | P0 | Action std/checkpoint | trend and duration below threshold | **PASS** | Training std start=1.8735 -> end=0.2500, slope=-4.31e-19 (diagnostic) |  |
| `STD_03` | A | P0 | Action std/checkpoint | per-action-dimension std | **PASS** | Training per-dim std: mean=0.2500, min=0.2500, max=0.2500; deployed repeat_diff=7.0e-02 |  |
| `STD_04` | A | P0 | Action std/checkpoint | deterministic deployment mode | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.4107, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.336m) |
| `STD_05` | A | P1 | Action std/checkpoint | stochastic diagnostic comparison | **ADVISORY** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.49deg, vx_rmse=0.4188, lin_drift=0.0036 | s0:low_lr_wheel_sep(0.333m) |
| `STD_06` | A | P1 | Action std/checkpoint | action clipping frequency | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.62deg, vx_rmse=3.1911, lin_drift=0.0599 | s0:low_lr_wheel_sep(0.330m) |
| `STD_07` | A | P1 | Action std/checkpoint | action-rate/discontinuity metrics | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.97deg, vx_rmse=1.066, lin_drift=0.0796 | s0:low_lr_wheel_sep(0.329m) |
| `STD_08` | A | P1 | Action std/checkpoint | checkpoint selection beyond reward | **PASS** | Checkpoint selection provenance artifacts found: 2 |  |
| `TIM_01` | A | P0 | Timing/runtime | 10-minute 50-Hz nominal run | **PASS** | 50 Hz nominal loop (30000 steps = 600s): p99=0.130 ms, max=0.403 ms |  |
| `TIM_02` | A | P0 | Timing/runtime | cycle time <=20 ms | **PASS** | Cycle time max=0.403 ms <= 20.0 ms, misses=0 |  |
| `TIM_03` | A | P0 | Timing/runtime | p50/p95/p99/max latency | **PASS** | Latency p50=0.121 / p95=0.127 / p99=0.130 / max=0.403 ms |  |
| `TIM_04` | A | P0 | Timing/runtime | cold-start and warm-up timing | **PASS** | Cold start first=5.816 ms (max=6.535 ms) vs warm p50=0.121 ms |  |
| `TIM_05` | A | P0 | Timing/runtime | CPU inference path (if supported) | **PASS** | Single-thread CPU inference p50=0.121 ms, p99=0.130 ms, max=0.403 ms |  |
| `TIM_06` | A | P1 | Timing/runtime | GPU/runtime path parity | **PASS** | CPU vs GPU parity max_abs=4.88e-04 (tol 2e-03), max_rel=2.44e-04 (tol 2e-03), rollout_match=True, GPU p99=0.979 ms |  |
| `TIM_07` | A | P2 | Timing/runtime | 30-minute memory/resource soak | **PASS** | Soak 90000 ticks (30.0 min sim): RSS delta=+0.0 MB, p99=0.150 ms, max=0.549 ms |  |
| `TIM_08` | A | P1 | Timing/runtime | single missed cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.2321, lin_drift=0.0017 | s0:low_lr_wheel_sep(0.328m) |
| `TIM_09` | A | P1 | Timing/runtime | consecutive missed-cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.2385, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.328m) |
| `TIM_10` | A | P1 | Timing/runtime | jitter and reset-state tests | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.35deg, vx_rmse=0.2371, lin_drift=0.0018 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.327m) |
| `CMD_02` | B | P1 | Command tracking | very-low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.58deg, vx_rmse=0.0327, lin_drift=0.0 |  |
| `CMD_03` | B | P1 | Command tracking | low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.13deg, vx_rmse=0.0071, lin_drift=0.0 |  |
| `CMD_04` | B | P1 | Command tracking | mid forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1099, lin_drift=0.0019 |  |
| `CMD_06` | B | P1 | Command tracking | ramp 0-to-top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.21deg, vx_rmse=2.626, lin_drift=0.01 | s0:low_lr_wheel_sep(0.321m) |
| `CMD_07` | B | P1 | Command tracking | step low-to-high | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=1.4489, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.327m) |
| `CMD_08` | B | P1 | Command tracking | step high-to-zero | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.12deg, vx_rmse=0.5759, lin_drift=0.1959 | s0:low_lr_wheel_sep(0.267m) |
| `CMD_09` | B | P1 | Command tracking | short top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.48deg, vx_rmse=2.918, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.333m) |
| `CMD_10` | B | P1 | Command tracking | long top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=2.0407, lin_drift=0.0236 | s0:low_lr_wheel_sep(0.327m) |
| `CMD_11` | B | P1 | Command tracking | repeated accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=1.8007, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.322m) |
| `CMD_12` | B | P1 | Command tracking | command clamp boundary tests | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.82deg, vx_rmse=3.6443, lin_drift=0.0153 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=11.9deg); low_lr_wheel_sep(0.244m) |
| `REV_01` | B | P1 | Reverse/lateral | low reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.62deg, vx_rmse=0.0266, lin_drift=0.0002 |  |
| `REV_02` | B | P1 | Reverse/lateral | mid reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.27deg, vx_rmse=0.0742, lin_drift=0.0001 |  |
| `REV_03` | B | P1 | Reverse/lateral | reverse acceleration | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.27deg, vx_rmse=0.0725, lin_drift=0.0003 |  |
| `REV_04` | B | P1 | Reverse/lateral | reverse-to-forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.64deg, vx_rmse=0.0213, lin_drift=0.0001 |  |
| `REV_05` | B | P1 | Reverse/lateral | forward-to-reverse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=0.0604, lin_drift=0.0001 | s0:low_lr_wheel_sep(0.307m) |
| `REV_06` | B | P1 | Reverse/lateral | pure lateral low | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.84deg, vx_rmse=0.0393 | s0:low_lr_wheel_sep(0.338m) |
| `REV_07` | B | P1 | Reverse/lateral | pure lateral medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.51deg, vx_rmse=0.0364 | s0:low_lr_wheel_sep(0.308m) |
| `REV_08` | B | P1 | Reverse/lateral | lateral accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.41deg, vx_rmse=0.0387 | s0:low_lr_wheel_sep(0.284m) |
| `REV_09` | B | P1 | Reverse/lateral | forward+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.49deg, vx_rmse=0.2241 | s0:low_lr_wheel_sep(0.321m) |
| `REV_10` | B | P1 | Reverse/lateral | reverse+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.86deg, vx_rmse=0.1338 | s0:low_lr_wheel_sep(0.329m) |
| `TRN_01` | B | P1 | Command transitions | small steps | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.1484, lin_drift=0.0002 |  |
| `TRN_02` | B | P1 | Command transitions | large in-range steps | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.1deg, vx_rmse=1.5449, lin_drift=0.0004 | s0:low_lr_wheel_sep(0.322m) |
| `TRN_03` | B | P1 | Command transitions | slow ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.33deg, vx_rmse=0.5403, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.334m) |
| `TRN_04` | B | P1 | Command transitions | fast ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.9deg, vx_rmse=0.7265, lin_drift=0.0044 | s0:low_lr_wheel_sep(0.330m) |
| `TRN_05` | B | P1 | Command transitions | abrupt cancel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.08deg, vx_rmse=0.5396, lin_drift=0.1724 | s0:low_lr_wheel_sep(0.282m) |
| `TRN_06` | B | P1 | Command transitions | brief command dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.3947, lin_drift=0.0208 | s0:low_lr_wheel_sep(0.302m) |
| `TRN_07` | B | P1 | Command transitions | extended dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.746, lin_drift=0.0043 | s0:low_lr_wheel_sep(0.302m) |
| `TRN_08` | B | P1 | Command transitions | recovery after dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.18deg, vx_rmse=1.8575 | s0:low_lr_wheel_sep(0.303m) |
| `TRN_09` | B | P1 | Command transitions | random bounded command schedule | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.46deg, vx_rmse=1.041 | s0:low_lr_wheel_sep(0.240m); s1:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.286m); s2:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.224m) |
| `TRN_10` | B | P1 | Command transitions | high-speed transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.82deg, vx_rmse=2.3384, lin_drift=0.0031 | s0:low_lr_wheel_sep(0.323m) |
| `WRP_01` | B | P1 | Deployment wrappers | exact wrappers enabled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=3.0843, lin_drift=0.0073 | s0:low_lr_wheel_sep(0.339m) |
| `WRP_02` | B | P1 | Deployment wrappers | raw actor diagnostic only | **ADVISORY** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=3.0843, lin_drift=0.0073 | s0:low_lr_wheel_sep(0.339m) |
| `WRP_03` | B | P1 | Deployment wrappers | lower command clamp | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.27deg, vx_rmse=1.9259, lin_drift=0.0003 |  |
| `WRP_04` | B | P1 | Deployment wrappers | upper command clamp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.44deg, vx_rmse=5.7687, lin_drift=0.0058 | s0:low_lr_wheel_sep(0.334m) |
| `WRP_05` | B | P1 | Deployment wrappers | yaw/lat-acc envelope edge | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.3deg, vx_rmse=3.4929 | s0:low_lr_wheel_sep(0.325m) |
| `WRP_06` | B | P1 | Deployment wrappers | roll-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.66deg, vx_rmse=0.7549, lin_drift=0.0042 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.1deg); low_lr_wheel_sep(0.326m) |
| `WRP_07` | B | P1 | Deployment wrappers | pitch-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.84deg, vx_rmse=0.6936, lin_drift=0.0009 | s0:low_lr_wheel_sep(0.326m) |
| `WRP_08` | B | P1 | Deployment wrappers | top-speed cap behavior | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.9deg, vx_rmse=2.2657, lin_drift=0.0045 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m) |
| `WRP_09` | B | P1 | Deployment wrappers | hold/release ramp behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.36deg, vx_rmse=0.8504, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.335m) |
| `WRP_10` | B | P1 | Deployment wrappers | reset/retrigger logic | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.44deg, vx_rmse=0.6805, lin_drift=0.0071 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=18.8deg); low_lr_wheel_sep(0.326m) |
| `YAW_01` | B | P1 | Yaw/turning | pure yaw low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.51deg, vx_rmse=0.0261 |  |
| `YAW_02` | B | P1 | Yaw/turning | pure yaw medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.32deg, vx_rmse=0.0725 |  |
| `YAW_03` | B | P1 | Yaw/turning | yaw at top-speed envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.22deg, vx_rmse=3.3124 | s0:low_lr_wheel_sep(0.325m) |
| `YAW_04` | B | P1 | Yaw/turning | left turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.09deg, vx_rmse=0.183 | s0:low_lr_wheel_sep(0.300m) |
| `YAW_05` | B | P1 | Yaw/turning | right turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.05deg, vx_rmse=0.1795 | s0:low_lr_wheel_sep(0.297m) |
| `YAW_06` | B | P1 | Yaw/turning | left/right symmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.183, pitch=5.09deg) vs mod falls=0/1 (vx_rmse=0.1795, pitch=5.05deg) | base_s0:low_lr_wheel_sep(0.300m); mod_s0:low_lr_wheel_sep(0.297m) |
| `YAW_07` | B | P1 | Yaw/turning | forward+yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.26deg, vx_rmse=0.101 |  |
| `YAW_08` | B | P1 | Yaw/turning | reverse+yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.73deg, vx_rmse=0.0815 |  |
| `YAW_09` | B | P1 | Yaw/turning | forward+lateral+yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.17deg, vx_rmse=0.2341 | s0:low_lr_wheel_sep(0.332m) |
| `YAW_10` | B | P1 | Yaw/turning | yaw reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=0.107 | s0:low_lr_wheel_sep(0.306m) |
| `YAW_11` | B | P1 | Yaw/turning | alternating yaw commands | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.1292 | s0:low_lr_wheel_sep(0.305m) |
| `YAW_12` | B | P1 | Yaw/turning | constant-radius circles both directions | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1491, pitch=3.98deg) vs mod falls=0/1 (vx_rmse=0.1483, pitch=3.99deg) |  |
| `BDC_01` | C | P1 | Body collision | front body overhead bounce clearance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1131, lin_drift=0.0009 |  |
| `BDC_02` | C | P1 | Body collision | rear body clearance during reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.98deg, vx_rmse=0.0504, lin_drift=0.0001 |  |
| `BDC_03` | C | P1 | Body collision | left/right side body clearance in narrow corridor | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1667, lin_drift=0.0001 |  |
| `BDC_04` | C | P1 | Body collision | right-side body offset barrier | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1661, lin_drift=0.0002 |  |
| `BDC_05` | C | P1 | Body collision | underside collision over narrow center ridge | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1661, lin_drift=0.0002 |  |
| `DST_01` | C | P1 | Disturbances | small lateral impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.16deg, vx_rmse=0.1625, lin_drift=0.0012 |  |
| `DST_02` | C | P1 | Disturbances | medium lateral impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.16deg, vx_rmse=0.1626, lin_drift=0.0015 |  |
| `DST_03` | C | P1 | Disturbances | large lateral impulse within envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1436, lin_drift=0.0163 | s0:low_lr_wheel_sep(0.314m) |
| `DST_04` | C | P1 | Disturbances | forward/back impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.37deg, vx_rmse=0.1968, lin_drift=0.004 |  |
| `DST_05` | C | P1 | Disturbances | off-center lateral push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1482, lin_drift=0.0294 |  |
| `DST_06` | C | P1 | Disturbances | off-center longitudinal push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1879, lin_drift=0.02 |  |
| `DST_07` | C | P1 | Disturbances | vertical impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.36deg, vx_rmse=0.1596, lin_drift=0.0037 |  |
| `DST_08` | C | P1 | Disturbances | leg disturbance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.16deg, vx_rmse=0.1587, lin_drift=0.0062 |  |
| `DST_09` | C | P1 | Disturbances | wheel disturbance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1458, lin_drift=0.0023 | s0:low_lr_wheel_sep(0.337m) |
| `DST_10` | C | P1 | Disturbances | sustained lateral force | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1627, lin_drift=0.0464 | s0:low_lr_wheel_sep(0.327m) |
| `DST_11` | C | P1 | Disturbances | sustained longitudinal force | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.13deg, vx_rmse=0.2129, lin_drift=0.0002 |  |
| `DST_12` | C | P1 | Disturbances | push during top speed/ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.97deg, vx_rmse=2.5162, lin_drift=0.0032 | s0:low_lr_wheel_sep(0.299m) |
| `FRC_01` | C | P1 | Friction/traction | high uniform friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.22deg, vx_rmse=0.4168, lin_drift=0.0036 | s0:low_lr_wheel_sep(0.336m) |
| `FRC_02` | C | P1 | Friction/traction | nominal friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.4107, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.336m) |
| `FRC_03` | C | P1 | Friction/traction | low friction low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.55deg, vx_rmse=0.0077, lin_drift=0.0001 |  |
| `FRC_04` | C | P1 | Friction/traction | low friction medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.29deg, vx_rmse=0.1624, lin_drift=0.0019 |  |
| `FRC_05` | C | P1 | Friction/traction | low friction high speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.32deg, vx_rmse=0.3806, lin_drift=0.0051 |  |
| `FRC_06` | C | P1 | Friction/traction | left-right asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1839, lin_drift=0.1054 | s0:low_lr_wheel_sep(0.322m); linear_drift_diag(vy=0.105m/s, wz=0.002rad/s, lat=0.44m) |
| `FRC_07` | C | P1 | Friction/traction | front-rear asymmetry | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.46deg, vx_rmse=0.2176, lin_drift=0.0051 |  |
| `FRC_08` | C | P1 | Friction/traction | single-wheel low friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1896, lin_drift=0.0539 |  |
| `FRC_09` | C | P1 | Friction/traction | diagonal pair low friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.49deg, vx_rmse=0.1664, lin_drift=0.07 |  |
| `FRC_10` | C | P1 | Friction/traction | two adjacent low-friction wheels | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=0.215, lin_drift=0.0041 |  |
| `FRC_11` | C | P1 | Friction/traction | sudden friction transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.96deg, vx_rmse=0.3914, lin_drift=0.0208 | s0:low_lr_wheel_sep(0.331m) |
| `FRC_12` | C | P1 | Friction/traction | transition during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.03deg, vx_rmse=0.3611 | s0:low_lr_wheel_sep(0.300m) |
| `FTR_01` | C | P1 | Foot collision and tripping | front-left foot/wheel obstacle impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.52deg, vx_rmse=0.1616, lin_drift=0.0027 |  |
| `FTR_02` | C | P1 | Foot collision and tripping | front-right foot/wheel obstacle impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.56deg, vx_rmse=0.1626, lin_drift=0.0029 |  |
| `FTR_03` | C | P1 | Foot collision and tripping | rear-left foot/phase-shifted impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.24, lin_drift=0.0064 |  |
| `FTR_04` | C | P1 | Foot collision and tripping | rear-right foot/phase-shifted impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.45deg, vx_rmse=0.2036, lin_drift=0.0072 | s0:low_lr_wheel_sep(0.307m) |
| `FTR_05` | C | P1 | Foot collision and tripping | foot landing on obstacle edge | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.51deg, vx_rmse=0.1851, lin_drift=0.0014 |  |
| `FTR_06` | C | P1 | Foot collision and tripping | foot landing beside raised block | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.59deg, vx_rmse=0.1715, lin_drift=0.0131 | s0:low_lr_wheel_sep(0.335m) |
| `FTR_07` | C | P1 | Foot collision and tripping | foot entering shallow depression | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.6deg, vx_rmse=0.2149, lin_drift=0.002 |  |
| `FTR_08` | C | P1 | Foot collision and tripping | foot catching vertical obstacle face | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.28deg, vx_rmse=0.0731, lin_drift=0.0037 |  |
| `OBS_01` | C | P1 | Obstacle collision avoidance | single low obstacle (5cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.11deg, vx_rmse=0.1718, lin_drift=0.0002 |  |
| `OBS_02` | C | P0 | Obstacle collision avoidance | single tall obstacle (12cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=0.2359, lin_drift=0.0019 |  |
| `OBS_03` | C | P1 | Obstacle collision avoidance | wide obstacle (9cm x 6m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1459, lin_drift=0.0081 | s0:low_lr_wheel_sep(0.333m) |
| `OBS_04` | C | P1 | Obstacle collision avoidance | narrow passage gap (0.75m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.41deg, vx_rmse=0.012, lin_drift=0.0001 |  |
| `OBS_05` | C | P0 | Obstacle collision avoidance | two obstacles with tight narrow gap (0.55m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.41deg, vx_rmse=0.012, lin_drift=0.0001 |  |
| `OBS_06` | C | P1 | Obstacle collision avoidance | staggered obstacles slalom | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.68deg, vx_rmse=0.0996, lin_drift=0.0029 |  |
| `OBS_07` | C | P1 | Obstacle collision avoidance | random obstacle placements | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.54deg, vx_rmse=0.1741, lin_drift=0.0056 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.339m); s2:low_lr_wheel_sep(0.322m) |
| `OBS_08` | C | P1 | Obstacle collision avoidance | left-side obstacle (10cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1851, lin_drift=0.0013 |  |
| `OBS_09` | C | P1 | Obstacle collision avoidance | right-side obstacle (10cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1835, lin_drift=0.0026 |  |
| `OBS_10` | C | P1 | Obstacle collision avoidance | obstacle during turning | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.66deg, vx_rmse=0.1441 |  |
| `PLD_01` | C | P1 | Payload/CG | nominal unloaded | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.46deg, vx_rmse=0.4923, lin_drift=0.0043 | s0:low_lr_wheel_sep(0.305m) |
| `PLD_02` | C | P1 | Payload/CG | centered payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.36deg, vx_rmse=0.4094, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.334m) |
| `PLD_03` | C | P1 | Payload/CG | minimum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.58deg, vx_rmse=0.4649, lin_drift=0.0009 | s0:low_lr_wheel_sep(0.309m) |
| `PLD_04` | C | P1 | Payload/CG | maximum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.29deg, vx_rmse=0.5307, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.331m) |
| `PLD_05` | C | P1 | Payload/CG | front CG extreme | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.56deg, vx_rmse=0.4859, lin_drift=0.0061 |  |
| `PLD_06` | C | P1 | Payload/CG | rear CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.08deg, vx_rmse=0.3529, lin_drift=0.0068 | s0:low_lr_wheel_sep(0.334m) |
| `PLD_07` | C | P1 | Payload/CG | left CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.29deg, vx_rmse=0.3695, lin_drift=0.0432 | s0:low_lr_wheel_sep(0.335m) |
| `PLD_08` | C | P1 | Payload/CG | right CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.27deg, vx_rmse=0.3698, lin_drift=0.0415 | s0:low_lr_wheel_sep(0.334m) |
| `PLD_09` | C | P1 | Payload/CG | diagonal CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.48deg, vx_rmse=0.3981, lin_drift=0.0402 | s0:low_lr_wheel_sep(0.334m) |
| `PLD_10` | C | P1 | Payload/CG | high vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.49deg, vx_rmse=0.3933, lin_drift=0.005 | s0:low_lr_wheel_sep(0.339m) |
| `PLD_11` | C | P1 | Payload/CG | low vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.16deg, vx_rmse=0.4293, lin_drift=0.0014 | s0:low_lr_wheel_sep(0.336m) |
| `PLD_12` | C | P1 | Payload/CG | max payload+offset CG+top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.75deg, vx_rmse=3.1176, lin_drift=0.0634 | s0:low_lr_wheel_sep(0.328m) |
| `PSH_01` | C | P1 | Push-induced falls | forward push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.29deg, vx_rmse=0.2515, lin_drift=0.0073 |  |
| `PSH_02` | C | P1 | Push-induced falls | backward push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.2017, lin_drift=0.0206 |  |
| `PSH_03` | C | P0 | Push-induced falls | left push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1303, lin_drift=0.0378 | s0:low_lr_wheel_sep(0.303m) |
| `PSH_04` | C | P0 | Push-induced falls | right push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1299, lin_drift=0.0197 | s0:low_lr_wheel_sep(0.311m) |
| `RPO_01` | C | P1 | Repeated obstacle stress | single 10cm oblique approach obstacle (20 deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.1692, lin_drift=0.0015 | s0:low_lr_wheel_sep(0.316m) |
| `RPO_02` | C | P0 | Repeated obstacle stress | two consecutive 10cm obstacles (0.10m interval) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.35deg, vx_rmse=0.1656, lin_drift=0.0023 |  |
| `RPO_03` | C | P0 | Repeated obstacle stress | three consecutive 10cm obstacles (0.20m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.81deg, vx_rmse=0.2418, lin_drift=0.003 | s0:low_lr_wheel_sep(0.339m) |
| `RPO_04` | C | P0 | Repeated obstacle stress | five consecutive 10cm obstacles (0.30m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.64deg, vx_rmse=0.3293, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.340m) |
| `TER_01` | C | P2 | Terrain/obstacles | flat baseline | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1099, lin_drift=0.0019 |  |
| `TER_02` | C | P2 | Terrain/obstacles | small roughness | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.32deg, vx_rmse=0.1123, lin_drift=0.0022 |  |
| `TER_03` | C | P2 | Terrain/obstacles | maximum training roughness | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.97deg, vx_rmse=0.1818, lin_drift=0.0025 |  |
| `TER_04` | C | P2 | Terrain/obstacles | roughness low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.47deg, vx_rmse=0.0148, lin_drift=0.0046 |  |
| `TER_05` | C | P2 | Terrain/obstacles | roughness medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.32deg, vx_rmse=0.1123, lin_drift=0.0022 |  |
| `TER_06` | C | P2 | Terrain/obstacles | roughness high speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.2deg, vx_rmse=0.491, lin_drift=0.0077 | s0:low_lr_wheel_sep(0.329m) |
| `TER_07` | C | P2 | Terrain/obstacles | small isolated obstacle | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.92deg, vx_rmse=0.1691, lin_drift=0.0002 |  |
| `TER_08` | C | P2 | Terrain/obstacles | lower obstacle bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.95deg, vx_rmse=0.1721, lin_drift=0.0003 |  |
| `TER_09` | C | P2 | Terrain/obstacles | upper obstacle bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1821, lin_drift=0.0001 |  |
| `TER_10` | C | P2 | Terrain/obstacles | oblique obstacle approach | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.9deg, vx_rmse=0.161, lin_drift=0.0026 | s0:low_lr_wheel_sep(0.315m) |
| `TER_11` | C | P2 | Terrain/obstacles | obstacle during turn | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.08deg, vx_rmse=0.1457 |  |
| `TER_12` | C | P2 | Terrain/obstacles | repeated uneven contacts | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.45deg, vx_rmse=0.1218, lin_drift=0.0024 | s0:low_lr_wheel_sep(0.313m) |
| `WFR_01` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.15 | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.6deg, vx_rmse=0.5863, lin_drift=0.0008 |  |
| `WFR_02` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.25 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.44deg, vx_rmse=0.3126, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.334m); s1:low_lr_wheel_sep(0.334m) |
| `WFR_03` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.40 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.3deg, vx_rmse=0.2758, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.330m); s1:low_lr_wheel_sep(0.330m) |
| `WFR_04` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.70 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.32deg, vx_rmse=0.2421, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.328m) |
| `WFR_05` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.00 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.34deg, vx_rmse=0.2339, lin_drift=0.0007 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.327m) |
| `WFR_06` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.30 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.34deg, vx_rmse=0.2315, lin_drift=0.0025 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.328m) |
| `WFR_07` | C | P0 | Per-wheel friction stress | FL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.18deg, vx_rmse=0.3112, lin_drift=0.0548 | s0:low_lr_wheel_sep(0.325m) |
| `WFR_08` | C | P0 | Per-wheel friction stress | FR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.19deg, vx_rmse=0.3109, lin_drift=0.0516 | s0:low_lr_wheel_sep(0.324m) |
| `WFR_09` | C | P0 | Per-wheel friction stress | RL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.19deg, vx_rmse=0.1896, lin_drift=0.0594 | s0:low_lr_wheel_sep(0.332m) |
| `WFR_10` | C | P0 | Per-wheel friction stress | RR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.21deg, vx_rmse=0.1948, lin_drift=0.0585 | s0:low_lr_wheel_sep(0.334m) |
| `WFR_11` | C | P0 | Per-wheel friction stress | both left wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.87deg, vx_rmse=0.2572, lin_drift=0.1029 | s0:low_lr_wheel_sep(0.308m); linear_drift_diag(vy=0.103m/s, wz=0.007rad/s, lat=0.06m) |
| `WFR_12` | C | P0 | Per-wheel friction stress | both right wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.87deg, vx_rmse=0.253, lin_drift=0.0979 | s0:low_lr_wheel_sep(0.309m) |
| `WFR_13` | C | P0 | Per-wheel friction stress | both front wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.43deg, vx_rmse=0.3602, lin_drift=0.0015 | s0:low_lr_wheel_sep(0.335m) |
| `WFR_14` | C | P0 | Per-wheel friction stress | both rear wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.11deg, vx_rmse=0.1556, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.334m) |
| `WFR_15` | C | P0 | Per-wheel friction stress | diagonally opposite wheels low friction (FL,RR=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.22deg, vx_rmse=0.273, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.336m) |
| `WFR_16` | C | P1 | Per-wheel friction stress | three wheels high (1.20) and one wheel low (RL=0.18) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.15deg, vx_rmse=0.1776, lin_drift=0.0673 | s0:low_lr_wheel_sep(0.330m) |
| `WFR_17` | C | P0 | Per-wheel friction stress | random independent friction across all four wheels | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.39deg, vx_rmse=0.2592, lin_drift=0.0139 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.328m); s2:low_lr_wheel_sep(0.328m) |
| `WFR_18` | C | P0 | Per-wheel friction stress | one wheel (FL) suddenly losing traction at t=2.5s | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.3159, lin_drift=0.0688 | s0:low_lr_wheel_sep(0.328m) |
| `WFR_19` | C | P1 | Per-wheel friction stress | one wheel (FR) gradually losing traction (t=2.0..5.0s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.2954, lin_drift=0.0428 | s0:low_lr_wheel_sep(0.328m) |
| `WFR_20` | C | P1 | Per-wheel friction stress | one wheel (RL) recovering traction (t=2.0..4.5s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.2193, lin_drift=0.0317 | s0:low_lr_wheel_sep(0.329m) |
| `WFR_21` | C | P0 | Per-wheel friction stress | wheel transitioning between two terrain surfaces (x=2.5m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.02deg, vx_rmse=0.1217, lin_drift=0.0003 |  |
| `WFR_22` | C | P1 | Per-wheel friction stress | front wheels on low-mu surface and rear on high-mu surface | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.0deg, vx_rmse=0.0381, lin_drift=0.0001 |  |
| `WFR_23` | C | P1 | Per-wheel friction stress | left and right wheels on surfaces with different friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.09deg, vx_rmse=0.1314, lin_drift=0.019 | s0:low_lr_wheel_sep(0.332m) |
| `RMP_01` | D | P1 | Ramp all-directional stress | 0-deg flat multi-axis baseline sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.54deg, vx_rmse=0.6706, lin_drift=0.0047 | s0:low_lr_wheel_sep(0.253m) |
| `RMP_02` | D | P1 | Ramp all-directional stress | 5-deg uphill vs downhill forward/backward | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.701, pitch=8.11deg) vs mod falls=0/1 (vx_rmse=0.737, pitch=7.43deg) | base_s0:low_lr_wheel_sep(0.299m); mod_s0:low_lr_wheel_sep(0.276m) |
| `RMP_03` | D | P1 | Ramp all-directional stress | 10-deg uphill vs downhill reverse (-1.5 m/s) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1902, pitch=8.29deg) vs mod falls=0/1 (vx_rmse=0.0625, pitch=2.05deg) |  |
| `RMP_04` | D | P1 | Ramp all-directional stress | 15-deg uphill vs downhill stationary hold (12kg corner CG) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.157, pitch=2.78deg) vs mod falls=0/1 (vx_rmse=0.1571, pitch=3.77deg) |  |
| `RMP_05` | D | P1 | Ramp all-directional stress | 20-deg uphill slow-max-reverse sweep | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.06deg, vx_rmse=4.3734, lin_drift=0.0195 |  |
| `RMP_06` | D | P0 | Ramp all-directional stress | 20-deg downhill reverse (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.48deg, vx_rmse=0.1919, lin_drift=0.0088 |  |
| `RMP_10` | D | P1 | Ramp all-directional stress | 20-deg cross-slope pure lateral both directions | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.0813, pitch=3.73deg) vs mod falls=0/1 (vx_rmse=0.0251, pitch=3.51deg) | base_s0:low_lr_wheel_sep(0.304m); mod_s0:low_lr_wheel_sep(0.313m) |
| `RMP_13` | D | P1 | Ramp all-directional stress | 20-deg uphill vs downhill forward + lateral | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2214, pitch=13.12deg) vs mod falls=0/1 (vx_rmse=0.5153, pitch=15.2deg) | base_s0:low_lr_wheel_sep(0.256m); mod_s0:low_lr_wheel_sep(0.276m) |
| `RMP_18` | D | P0 | Ramp all-directional stress | 3D ramp flat->25deg up->plateau->25deg down->flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.87deg, vx_rmse=1.2643, lin_drift=0.0115 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.249m) |
| `RMP_21` | D | P1 | Ramp all-directional stress | multi-inclination ramp transition (10deg -> 25deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.8deg, vx_rmse=0.5581, lin_drift=0.001 | s0:low_cross_leg_clear(0.009m); low_lr_wheel_sep(0.308m) |
| `SLP_01` | D | P1 | Slopes/ramp/lateral traverse | low uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.2472, lin_drift=0.0024 | s0:low_lr_wheel_sep(0.333m) |
| `SLP_02` | D | P1 | Slopes/ramp/lateral traverse | medium uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.73deg, vx_rmse=0.3413, lin_drift=0.0004 | s0:low_lr_wheel_sep(0.325m) |
| `SLP_03` | D | P1 | Slopes/ramp/lateral traverse | steep uphill low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.03deg, vx_rmse=0.1355, lin_drift=0.0386 | s0:low_lr_wheel_sep(0.318m) |
| `SLP_04` | D | P1 | Slopes/ramp/lateral traverse | steep uphill medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.61deg, vx_rmse=2.0476, lin_drift=0.0277 |  |
| `SLP_05` | D | P0 | Slopes/ramp/lateral traverse | steep ramp top-speed known-fall reproduction | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.56deg, vx_rmse=6.4381, lin_drift=0.0197 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m) |
| `SLP_06` | D | P0 | Slopes/ramp/lateral traverse | same ramp with tip-control enabled | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.56deg, vx_rmse=6.4381, lin_drift=0.0197 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m) |
| `SLP_07` | D | P1 | Slopes/ramp/lateral traverse | ramp entry transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.96deg, vx_rmse=0.4439, lin_drift=0.0027 | s0:low_lr_wheel_sep(0.258m) |
| `SLP_08` | D | P1 | Slopes/ramp/lateral traverse | crest transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.39deg, vx_rmse=0.4741, lin_drift=0.018 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.242m) |
| `SLP_09` | D | P1 | Slopes/ramp/lateral traverse | ramp exit transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.79deg, vx_rmse=0.2452, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.324m) |
| `SLP_10` | D | P1 | Slopes/ramp/lateral traverse | low downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.18deg, vx_rmse=0.1335, lin_drift=0.0003 |  |
| `SLP_11` | D | P1 | Slopes/ramp/lateral traverse | medium downhill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.5deg, vx_rmse=0.5099, lin_drift=0.036 | s0:low_lr_wheel_sep(0.320m) |
| `SLP_12` | D | P1 | Slopes/ramp/lateral traverse | steep downhill controlled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.32deg, vx_rmse=0.9676, lin_drift=0.0064 | s0:low_cross_leg_clear(0.011m) |
| `SLP_13` | D | P1 | Slopes/ramp/lateral traverse | downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.91deg, vx_rmse=0.3218, lin_drift=0.2621 | s0:low_lr_wheel_sep(0.276m); braking_slow_settling(vx_end=0.25m/s, mean_last_0.5s=0.25m/s) |
| `SLP_14` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse left-to-right | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=1.81deg, vx_rmse=0.1522, lin_drift=0.0219 |  |
| `SLP_15` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse right-to-left | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=1.87deg, vx_rmse=0.1737, lin_drift=0.063 |  |
| `SLP_16` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse with forward motion+yaw | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.5deg, vx_rmse=0.2298 |  |
| `TIP_01` | D | P1 | Tip control/recovery | pitch perturbation low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.34deg, vx_rmse=0.0106, lin_drift=0.0001 |  |
| `TIP_02` | D | P1 | Tip control/recovery | pitch perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.87deg, vx_rmse=0.1141, lin_drift=0.0018 | s0:low_lr_wheel_sep(0.334m) |
| `TIP_03` | D | P1 | Tip control/recovery | roll perturbation low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.13deg, vx_rmse=0.0089, lin_drift=0.0003 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.8deg) |
| `TIP_04` | D | P1 | Tip control/recovery | roll perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.55deg, vx_rmse=0.1094, lin_drift=0.0007 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.9deg) |
| `TIP_05` | D | P1 | Tip control/recovery | combined pitch+roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.73deg, vx_rmse=0.1394, lin_drift=0.019 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.6deg) |
| `TIP_06` | D | P1 | Tip control/recovery | top-speed pitch perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.12deg, vx_rmse=2.9196, lin_drift=0.0025 | s0:low_lr_wheel_sep(0.327m) |
| `TIP_07` | D | P1 | Tip control/recovery | top-speed roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=3.0658, lin_drift=0.0075 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.7deg); low_lr_wheel_sep(0.327m) |
| `TIP_08` | D | P0 | Tip control/recovery | known ramp fall paired baseline/modified | **WARN** | paired n=3: base falls=0/3 (vx_rmse=6.4381, pitch=11.56deg) vs mod falls=0/3 (vx_rmse=6.4381, pitch=11.56deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); base_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); base_s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m); mod_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.330m) |
| `TIP_09` | D | P1 | Tip control/recovery | near-tip safe-state recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.07deg, vx_rmse=0.7226, lin_drift=0.036 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.8deg); low_lr_wheel_sep(0.327m) |
| `TIP_10` | D | P1 | Tip control/recovery | activation threshold sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7959, pitch=10.58deg) vs mod falls=0/1 (vx_rmse=0.4922, pitch=9.4deg) | base_s0:low_lr_wheel_sep(0.326m); mod_s0:low_lr_wheel_sep(0.299m) |
| `TIP_11` | D | P1 | Tip control/recovery | hysteresis/release test | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.55deg, vx_rmse=0.8103, lin_drift=0.0078 | s0:low_lr_wheel_sep(0.319m) |
| `TIP_12` | D | P1 | Tip control/recovery | interaction with governor/history | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.72deg, vx_rmse=2.4756, lin_drift=0.452 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.2deg); low_lr_wheel_sep(0.309m) |
| `ACT_01` | E | P0 | Actuator realism/sustained torque | official torque-speed curve validation | **PASS** | Official xterra2026 curve validated (hip 0-spd=38.71 Nm, knee=77.42 Nm, flipped braking verified) |  |
| `ACT_02` | E | P0 | Actuator realism/sustained torque | brief peak torque demand | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.37deg, vx_rmse=3.1107, lin_drift=0.0011 | s0:low_lr_wheel_sep(0.336m) |
| `ACT_03` | E | P0 | Actuator realism/sustained torque | continuous demand below peak | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.111, lin_drift=0.0013 |  |
| `ACT_04` | E | P0 | Actuator realism/sustained torque | long high-knee demand | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=2.0407, lin_drift=0.0236 | s0:low_lr_wheel_sep(0.327m) |
| `ACT_05` | E | P0 | Actuator realism/sustained torque | thermal-risk proxy/continuous-limit exceedance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.12deg, vx_rmse=6.7572, lin_drift=0.0119 |  |
| `ACT_06` | E | P0 | Actuator realism/sustained torque | repeated peak bursts with recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.61deg, vx_rmse=3.4316, lin_drift=0.0019 | s0:low_lr_wheel_sep(0.288m) |
| `ACT_07` | E | P1 | Actuator realism/sustained torque | working-speed curve knee | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.5368, lin_drift=0.0002 | s0:low_lr_wheel_sep(0.328m) |
| `ACT_08` | E | P1 | Actuator realism/sustained torque | low-speed high-torque bounded test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.72deg, vx_rmse=0.2638, lin_drift=0.0379 |  |
| `ACT_09` | E | P1 | Actuator realism/sustained torque | drive/brake asymmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=2.9699, pitch=5.95deg) vs mod falls=0/1 (vx_rmse=2.9699, pitch=5.95deg) | base_s0:low_lr_wheel_sep(0.265m); mod_s0:low_lr_wheel_sep(0.265m) |
| `ACT_10` | E | P1 | Actuator realism/sustained torque | acceleration saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.84deg, vx_rmse=4.1621, lin_drift=0.0284 | s0:low_lr_wheel_sep(0.333m) |
| `ACT_11` | E | P1 | Actuator realism/sustained torque | turning saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.93deg, vx_rmse=0.1754 | s0:low_lr_wheel_sep(0.332m) |
| `ACT_12` | E | P1 | Actuator realism/sustained torque | ramp ascent saturation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.22deg, vx_rmse=2.7893, lin_drift=0.0168 |  |
| `ACT_13` | E | P1 | Actuator realism/sustained torque | ramp descent/braking saturation | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=20.5deg, vx_rmse=2.9098, lin_drift=0.0939 | s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=1253N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m) |
| `ACT_14` | E | P1 | Actuator realism/sustained torque | effort derating sensitivity | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.5251, pitch=3.28deg) vs mod falls=0/1 (vx_rmse=0.5125, pitch=3.28deg) | base_s0:low_lr_wheel_sep(0.328m); mod_s0:low_lr_wheel_sep(0.327m) |
| `TRQ_01` | E | P1 | Actuator torque stress | 100% official leg curve baseline (20deg climb, 12kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.76deg, vx_rmse=2.7369, lin_drift=0.0024 |  |
| `TRQ_02` | E | P1 | Actuator torque stress | 95% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.76deg, vx_rmse=2.7369, lin_drift=0.0024 |  |
| `TRQ_03` | E | P0 | Actuator torque stress | 90% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.93deg, vx_rmse=2.8055, lin_drift=0.0126 |  |
| `TRQ_04` | E | P0 | Actuator torque stress | 85% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.86deg, vx_rmse=2.8138, lin_drift=0.0124 |  |
| `TRQ_07` | E | P0 | Actuator torque stress | sudden step drop to 75% torque on 20deg climb | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.51deg, vx_rmse=1.3008, lin_drift=0.0138 |  |
| `TRQ_08` | E | P1 | Actuator torque stress | gradual torque ramp down to 70% over 7s | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.51deg, vx_rmse=1.2985, lin_drift=0.014 |  |
| `TRQ_14` | E | P0 | Actuator torque stress | low-speed max plateau torque demand (25deg climb + step) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.81deg, vx_rmse=0.3844, lin_drift=0.0024 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.316m) |
| `TRQ_15` | E | P0 | Actuator torque stress | high-speed near zero-torque knee stress | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.6deg, vx_rmse=3.9735 | s0:low_lr_wheel_sep(0.326m) |
| `TRQ_19` | E | P1 | Actuator torque stress | PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill | **FAIL** | paired n=1: base falls=1/1 (vx_rmse=2.9098, pitch=20.5deg) vs mod falls=1/1 (vx_rmse=2.8761, pitch=20.52deg) | base_s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=1253N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m); mod_s0:FALL_CONFIRMED(trunk_critical_impact@6.22s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=687N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.209m) |
| `TRQ_20` | E | P1 | Actuator torque stress | PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill | **FAIL** | paired n=1: base falls=1/1 (vx_rmse=2.9098, pitch=20.5deg) vs mod falls=1/1 (vx_rmse=2.9536, pitch=20.5deg) | base_s0:FALL_CONFIRMED(trunk_critical_impact@6.20s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=1253N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m); mod_s0:FALL_CONFIRMED(trunk_critical_impact@6.26s); CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision2 fn=838N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.208m) |
| `ADV_15` | F | P1 | Adversarial edge stress | single-channel IMU gyro delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.2883, lin_drift=0.0429 | s0:low_lr_wheel_sep(0.332m) |
| `ADV_16` | F | P1 | Adversarial edge stress | single-channel projected gravity delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.53deg, vx_rmse=0.4028, lin_drift=0.0416 | s0:low_lr_wheel_sep(0.328m) |
| `DYN_01` | F | P1 | PD/dynamics sensitivity | nominal gains | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.4083, lin_drift=0.0292 | s0:low_lr_wheel_sep(0.336m) |
| `DYN_02` | F | P1 | PD/dynamics sensitivity | lower gain bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.11deg, vx_rmse=0.1862, lin_drift=0.0012 |  |
| `DYN_03` | F | P1 | PD/dynamics sensitivity | upper gain bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.71deg, vx_rmse=0.545, lin_drift=0.0013 | s0:low_lr_wheel_sep(0.320m) |
| `DYN_04` | F | P1 | PD/dynamics sensitivity | Kp variation only | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.86deg, vx_rmse=0.227, lin_drift=0.0029 |  |
| `DYN_05` | F | P1 | PD/dynamics sensitivity | Kd variation only | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.459, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.334m) |
| `DYN_06` | F | P2 | PD/dynamics sensitivity | joint damping variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.4707, lin_drift=0.0089 | s0:low_lr_wheel_sep(0.334m) |
| `DYN_07` | F | P2 | PD/dynamics sensitivity | friction-loss variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.4763, lin_drift=0.0044 | s0:low_lr_wheel_sep(0.332m) |
| `DYN_08` | F | P2 | PD/dynamics sensitivity | link mass/inertia variation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.93deg, vx_rmse=0.3882, lin_drift=0.0016 |  |
| `DYN_09` | F | P2 | PD/dynamics sensitivity | bandwidth variation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=0.5255, lin_drift=0.0006 |  |
| `DYN_10` | F | P1 | PD/dynamics sensitivity | combined gain+derating+payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.04deg, vx_rmse=0.3514, lin_drift=0.0173 | s0:low_lr_wheel_sep(0.334m) |
| `LAT_01` | F | P1 | Sensor latency stress | 0 ms delay baseline | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.4083, lin_drift=0.028 | s0:low_lr_wheel_sep(0.336m) |
| `LAT_02` | F | P1 | Sensor latency stress | 10 ms sub-tick observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.47deg, vx_rmse=0.5025, lin_drift=0.0041 | s0:low_lr_wheel_sep(0.334m) |
| `LAT_03` | F | P0 | Sensor latency stress | 20 ms (1-tick) observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.26deg, vx_rmse=0.5725, lin_drift=0.0287 | s0:low_lr_wheel_sep(0.337m) |
| `LAT_04` | F | P1 | Sensor latency stress | 30 ms observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.48deg, vx_rmse=0.6579, lin_drift=0.0431 | s0:low_lr_wheel_sep(0.335m) |
| `LAT_06` | F | P0 | Sensor latency stress | variable bounded observation jitter (10..30 ms) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.2deg, vx_rmse=0.5762, lin_drift=0.0313 | s0:low_lr_wheel_sep(0.338m); s1:low_lr_wheel_sep(0.332m) |
| `LAT_07` | F | P0 | Sensor latency stress | 20 ms delay + isolated dropped & repeated frames | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.38deg, vx_rmse=0.5758, lin_drift=0.0287 | s0:low_lr_wheel_sep(0.333m); s1:low_lr_wheel_sep(0.338m) |
| `SIM_01` | F | P2 | Physics/contact sim2sim | training/eval timestep sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3953, pitch=3.95deg) vs mod falls=0/1 (vx_rmse=0.4155, pitch=3.95deg) | base_s0:low_lr_wheel_sep(0.333m); mod_s0:low_lr_wheel_sep(0.334m) |
| `SIM_02` | F | P2 | Physics/contact sim2sim | integrator comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.4119, pitch=3.89deg) vs mod falls=0/1 (vx_rmse=0.4119, pitch=3.89deg) | base_s0:low_lr_wheel_sep(0.332m); mod_s0:low_lr_wheel_sep(0.332m) |
| `SIM_03` | F | P2 | Physics/contact sim2sim | contact dimensionality comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1826, pitch=5.09deg) vs mod falls=0/1 (vx_rmse=0.1092, pitch=4.4deg) | base_s0:low_lr_wheel_sep(0.300m); mod_s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.306m) |
| `SIM_04` | F | P2 | Physics/contact sim2sim | torsional friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.03deg, vx_rmse=0.1931 | s0:low_lr_wheel_sep(0.300m) |
| `SIM_05` | F | P2 | Physics/contact sim2sim | rolling friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.22deg, vx_rmse=0.1888, lin_drift=0.0015 | s0:low_lr_wheel_sep(0.331m) |
| `SIM_06` | F | P2 | Physics/contact sim2sim | contact stiffness sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.93deg, vx_rmse=0.4457, lin_drift=0.0053 | s0:low_lr_wheel_sep(0.332m) |
| `SIM_07` | F | P2 | Physics/contact sim2sim | contact damping sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.95deg, vx_rmse=0.4277, lin_drift=0.0041 | s0:low_lr_wheel_sep(0.335m) |
| `SIM_08` | F | P2 | Physics/contact sim2sim | compliant ground model | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.08deg, vx_rmse=0.5034, lin_drift=0.0013 | s0:low_lr_wheel_sep(0.335m) |
| `SIM_09` | F | P2 | Physics/contact sim2sim | collision geometry/contact point sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.74deg, vx_rmse=0.4727, lin_drift=0.0129 | s0:low_lr_wheel_sep(0.337m) |
| `SIM_10` | F | P2 | Physics/contact sim2sim | one-factor-at-a-time model mismatch | **PASS** | OFAT sim2sim sensitivity: 9/9 passed |  |
| `SNS_01` | F | P1 | Sensors/history | clean observations | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.4107, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.336m) |
| `SNS_02` | F | P1 | Sensors/history | low gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.4043, lin_drift=0.0144 | s0:low_lr_wheel_sep(0.338m) |
| `SNS_03` | F | P1 | Sensors/history | high plausible gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.4037, lin_drift=0.0053 | s0:low_lr_wheel_sep(0.331m) |
| `SNS_04` | F | P1 | Sensors/history | orientation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.38deg, vx_rmse=0.4041, lin_drift=0.0123 | s0:low_lr_wheel_sep(0.335m) |
| `SNS_05` | F | P1 | Sensors/history | encoder noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.4054, lin_drift=0.0052 | s0:low_lr_wheel_sep(0.331m) |
| `SNS_06` | F | P1 | Sensors/history | encoder bias all joints | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.423, lin_drift=0.0276 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_07` | F | P1 | Sensors/history | single-joint bias | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.98deg, vx_rmse=0.3468, lin_drift=0.0032 | s0:low_lr_wheel_sep(0.336m) |
| `SNS_08` | F | P1 | Sensors/history | velocity-estimation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.4109, lin_drift=0.0089 | s0:low_lr_wheel_sep(0.328m) |
| `SNS_09` | F | P1 | Sensors/history | low observation delay | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.0deg, vx_rmse=0.5842, lin_drift=0.0027 |  |
| `SNS_10` | F | P1 | Sensors/history | upper plausible delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.0deg, vx_rmse=0.6075, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.326m) |
| `SNS_11` | F | P1 | Sensors/history | filter lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.3449, lin_drift=0.0061 | s0:low_lr_wheel_sep(0.331m) |
| `SNS_12` | F | P1 | Sensors/history | timestamp jitter | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.75deg, vx_rmse=0.4855, lin_drift=0.0076 | s0:low_lr_wheel_sep(0.339m) |
| `TRQ_10` | F | P1 | Actuator torque stress | seeded random bounded torque fluctuation (72%-100%) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=9.54deg, vx_rmse=1.0529, lin_drift=0.0199 | s0:low_lr_wheel_sep(0.307m); s1:low_lr_wheel_sep(0.307m); s2:low_lr_wheel_sep(0.306m) |
| `ADV_01` | G | P1 | Adversarial edge stress | lateral 250N push while climbing 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.13deg, vx_rmse=0.7136, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.271m) |
| `ADV_02` | G | P1 | Adversarial edge stress | fwd & bwd 220N pushes while descending 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.3deg, vx_rmse=1.1041, lin_drift=0.0134 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.298m) |
| `ADV_03` | G | P1 | Adversarial edge stress | 220N lateral push during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.62deg, vx_rmse=0.5234, lin_drift=0.0296 | s0:low_lr_wheel_sep(0.305m) |
| `ADV_04` | G | P1 | Adversarial edge stress | 220N push during aggressive yaw (wz=1.1) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.84deg, vx_rmse=0.0515 | s0:low_lr_wheel_sep(0.300m) |
| `ADV_05` | G | P1 | Adversarial edge stress | alternating pushes during 3-axis transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.16deg, vx_rmse=0.2906 | s0:low_lr_wheel_sep(0.265m) |
| `ADV_06` | G | P1 | Adversarial edge stress | 220N push immediately after fwd->bwd command reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.45deg, vx_rmse=1.2251, lin_drift=0.044 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.3deg); low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.226m) |
| `ADV_07` | G | P1 | Adversarial edge stress | discontinuity 0 -> max -> 0 with 12kg corner CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.64deg, vx_rmse=3.7828, lin_drift=0.0091 | s0:low_lr_wheel_sep(0.278m) |
| `ADV_08` | G | P1 | Adversarial edge stress | instantaneous fwd (5.0) -> rev (-1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.66deg, vx_rmse=1.8505, lin_drift=0.0042 | s0:low_lr_wheel_sep(0.215m) |
| `ADV_09` | G | P1 | Adversarial edge stress | instantaneous left (+1.0) -> right (-1.0) lateral reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.0727 | s0:low_lr_wheel_sep(0.271m) |
| `ADV_10` | G | P1 | Adversarial edge stress | instantaneous yaw (+1.5 -> -1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.85deg, vx_rmse=0.0446 | s0:low_lr_wheel_sep(0.304m) |
| `ADV_11` | G | P1 | Adversarial edge stress | simultaneous 3-axis step flip (vx, vy, wz) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.19deg, vx_rmse=1.3928 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.1deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.247m) |
| `ADV_12` | G | P1 | Adversarial edge stress | rear-left RL leg 65% torque derating during yaw turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.35deg, vx_rmse=0.1429 | s0:low_lr_wheel_sep(0.301m) |
| `ADV_13` | G | P1 | Adversarial edge stress | front-right FR leg 65% torque derating over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.05deg, vx_rmse=0.5015, lin_drift=0.0076 | s0:low_lr_wheel_sep(0.315m) |
| `ADV_14` | G | P1 | Adversarial edge stress | asymmetric left-side actuator delay (2 physics substeps) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.4152, lin_drift=0.0088 | s0:low_lr_wheel_sep(0.332m) |
| `ADV_17` | G | P1 | Adversarial edge stress | post-obstacle body oscillation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.63deg, vx_rmse=0.4904, lin_drift=0.0063 | s0:low_lr_wheel_sep(0.335m) |
| `ADV_18` | G | P1 | Adversarial edge stress | post-derating pulse recovery during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.17deg, vx_rmse=0.1247 | s0:low_lr_wheel_sep(0.299m) |
| `ADV_19` | G | P1 | Adversarial edge stress | recovery after transient 3-frame observation freeze + 20ms lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.27deg, vx_rmse=0.5655, lin_drift=0.0353 | s0:low_lr_wheel_sep(0.337m) |
| `ADV_20` | G | P1 | Adversarial edge stress | recovery on 20deg slope after 220N lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.36deg, vx_rmse=0.2324, lin_drift=0.0279 | s0:low_lr_wheel_sep(0.295m) |
| `BDC_06` | G | P1 | Body collision | body collision margin during climbing | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.74deg, vx_rmse=0.6706, lin_drift=0.0233 | s0:low_lr_wheel_sep(0.325m) |
| `BDC_07` | G | P1 | Body collision | body collision margin during descending | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=26.17deg, vx_rmse=0.53, lin_drift=0.0092 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_lr_wheel_sep(0.262m) |
| `BDC_08` | G | P1 | Body collision | body collision during turning | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.72deg, vx_rmse=0.0417 |  |
| `BDC_09` | G | P0 | Body collision | sustained narrow wall scraping test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.1673, lin_drift=0.0004 |  |
| `CMB_01` | G | P0 | Combined stress gauntlet | 25deg downhill + 20ms delay + 90% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.87deg, vx_rmse=1.085, lin_drift=0.0246 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.245m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.245m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.245m) |
| `CMB_02` | G | P0 | Combined stress gauntlet | 25deg downhill + backward (-1.2) + lateral (0.6) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.88deg, vx_rmse=0.6025 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m) |
| `CMB_03` | G | P0 | Combined stress gauntlet | 25deg uphill + max forward + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=17.51deg, vx_rmse=5.9895 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.257m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.257m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.257m) |
| `CMB_04` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + forward + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.26deg, vx_rmse=0.3121 | s0:low_lr_wheel_sep(0.249m); s1:low_lr_wheel_sep(0.249m); s2:low_lr_wheel_sep(0.249m) |
| `CMB_05` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.11deg, vx_rmse=1.3231, lin_drift=0.0037 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m) |
| `CMB_06` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 85% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.51deg, vx_rmse=0.417, lin_drift=0.0112 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=19.1deg); low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.324m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=19.1deg); low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.324m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=19.1deg); low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.324m) |
| `CMB_07` | G | P0 | Combined stress gauntlet | 25deg ramp transition + sudden braking + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=21.12deg, vx_rmse=0.9793, lin_drift=0.0309 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m) |
| `CMB_08` | G | P0 | Combined stress gauntlet | 20deg ramp transition + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=9.25deg, vx_rmse=0.2393 | s0:low_lr_wheel_sep(0.268m); s1:low_lr_wheel_sep(0.268m); s2:low_lr_wheel_sep(0.268m) |
| `CMB_09` | G | P0 | Combined stress gauntlet | one-leg (FL 75%) torque derating + 250N lateral push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.28deg, vx_rmse=0.1421, lin_drift=0.0405 | s0:low_lr_wheel_sep(0.303m); s1:low_lr_wheel_sep(0.303m); s2:low_lr_wheel_sep(0.303m) |
| `CMB_10` | G | P0 | Combined stress gauntlet | front-leg (80%) torque derating + repeated 10cm obstacles | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.26deg, vx_rmse=0.2536, lin_drift=0.0175 |  |
| `CMB_11` | G | P0 | Combined stress gauntlet | rear-leg (80%) torque derating + 25deg downhill braking | **FAIL** | seeds=3, falls=3/3 (CI [0.44,1.00]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=20.5deg, vx_rmse=2.9546, lin_drift=0.0939 | s0:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=2133N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.208m); s1:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=2133N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.208m); s2:FALL_CONFIRMED(trunk_critical_impact@6.28s); CRITICAL_SELF_COLLISION(x1: trunk_front_left_collision<->FL_thigh_collision2 fn=2133N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.208m) |
| `CMB_12` | G | P0 | Combined stress gauntlet | torque dip (75%) during 250N push recovery | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.13deg, vx_rmse=0.2567, lin_drift=0.0425 | s0:low_lr_wheel_sep(0.322m); s1:low_lr_wheel_sep(0.322m); s2:low_lr_wheel_sep(0.322m) |
| `CMB_13` | G | P0 | Combined stress gauntlet | 20ms delay + 85% torque + 25deg uphill traversal | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.09deg, vx_rmse=0.6762, lin_drift=0.034 | s0:low_lr_wheel_sep(0.309m); s1:low_lr_wheel_sep(0.309m); s2:low_lr_wheel_sep(0.309m) |
| `CMB_14` | G | P0 | Combined stress gauntlet | 20ms delay + repeated 10cm obstacles + fwd+lat+yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.65deg, vx_rmse=0.2282 | s0:low_lr_wheel_sep(0.241m); s1:low_lr_wheel_sep(0.241m); s2:low_lr_wheel_sep(0.241m) |
| `CMB_15` | G | P0 | Combined stress gauntlet | sudden fwd->bwd reversal on 20deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.44deg, vx_rmse=1.3083, lin_drift=0.0148 | s0:low_lr_wheel_sep(0.338m); s1:low_lr_wheel_sep(0.338m); s2:low_lr_wheel_sep(0.338m) |
| `CMB_16` | G | P0 | Combined stress gauntlet | sudden yaw reversal while moving laterally on 15deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.83deg, vx_rmse=0.1267 | s0:low_lr_wheel_sep(0.264m); s1:low_lr_wheel_sep(0.264m); s2:low_lr_wheel_sep(0.264m) |
| `CMB_17` | G | P0 | Combined stress gauntlet | obstacles->25deg ramp + 20ms delay + 85% torque + 12kg corner CG | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.59deg, vx_rmse=0.6996, lin_drift=0.007 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=13.8deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.285m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=13.8deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.285m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=13.8deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.285m) |
| `CMB_18` | G | P0 | Combined stress gauntlet | 10-35ms jitter + frame drops + 25deg downhill braking | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=0,M=1,m=0,ep=1], pitch_pk=20.04deg, vx_rmse=1.4821, lin_drift=0.0808 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=30.1deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.219m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s); s1:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=22N); NEAR_FALL_RECOVERED(tilt=42.9deg); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.215m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.31m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=30.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.219m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s) |
| `CMP_01` | G | P1 | Compound worst-case | top speed+max payload | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.18deg, vx_rmse=2.7169, lin_drift=0.0092 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.327m); s2:low_lr_wheel_sep(0.327m) |
| `CMP_02` | G | P1 | Compound worst-case | top speed+longitudinal CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.33deg, vx_rmse=3.1363, lin_drift=0.0152 | s0:low_lr_wheel_sep(0.323m); s1:low_lr_wheel_sep(0.323m); s2:low_lr_wheel_sep(0.323m) |
| `CMP_03` | G | P1 | Compound worst-case | top speed+lateral CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.59deg, vx_rmse=2.9684, lin_drift=0.0493 | s0:low_lr_wheel_sep(0.322m); s1:low_lr_wheel_sep(0.322m); s2:low_lr_wheel_sep(0.322m) |
| `CMP_04` | G | P1 | Compound worst-case | top speed+low friction | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.17deg, vx_rmse=3.2687, lin_drift=0.0007 |  |
| `CMP_05` | G | P1 | Compound worst-case | top speed+actuator derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.18deg, vx_rmse=2.7102, lin_drift=0.0064 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.327m); s2:low_lr_wheel_sep(0.327m) |
| `CMP_06` | G | P1 | Compound worst-case | top speed+observation delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.38deg, vx_rmse=1.54, lin_drift=0.015 | s0:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.330m); s1:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.330m); s2:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.330m) |
| `CMP_07` | G | P1 | Compound worst-case | top speed+gain variation | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.44deg, vx_rmse=3.7148, lin_drift=0.0085 |  |
| `CMP_08` | G | P1 | Compound worst-case | top speed+slope+CG offset | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.12deg, vx_rmse=6.756, lin_drift=0.0112 |  |
| `CMP_09` | G | P3 | Compound worst-case | steep ramp+low friction+derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.58deg, vx_rmse=4.926, lin_drift=0.0114 | s0:low_lr_wheel_sep(0.284m); s1:low_lr_wheel_sep(0.284m); s2:low_lr_wheel_sep(0.284m) |
| `CMP_10` | G | P0 | Compound worst-case | lateral slope+offset payload+friction asymmetry | **PASS** | paired n=3: base falls=0/3 (vx_rmse=0.1629, pitch=1.95deg) vs mod falls=0/3 (vx_rmse=0.1612, pitch=1.89deg) |  |
| `CMP_11` | G | P1 | Compound worst-case | turn+payload offset+actuator uncertainty | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.1deg, vx_rmse=0.0339 | s0:low_lr_wheel_sep(0.306m); s1:low_lr_wheel_sep(0.306m); s2:low_lr_wheel_sep(0.306m) |
| `CMP_12` | G | P1 | Compound worst-case | rough terrain+command transition+push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.94deg, vx_rmse=0.465, lin_drift=0.0801 | s0:low_lr_wheel_sep(0.332m); s1:low_lr_wheel_sep(0.323m); s2:low_lr_wheel_sep(0.331m) |
| `CMP_13` | G | P0 | Compound worst-case | compound high-speed + 12kg corner CG + low mu + 25deg gauntlet | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=26.32deg, vx_rmse=2.6541, lin_drift=0.0123 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=27.0deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.293m); s1:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=554N); TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.271m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=955N); TRANSIENT_INSTABILITY_RECOVERED(tilt=24.4deg); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m) |
| `CMP_14` | G | P0 | Compound worst-case | compound 12kg + uneven + 250N push + obs delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.96deg, vx_rmse=0.3277, lin_drift=0.0247 | s0:low_lr_wheel_sep(0.291m); s1:low_lr_wheel_sep(0.317m); s2:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.303m) |
| `CMP_15` | G | P0 | Compound worst-case | compound 12kg + dense 10cm obstacles + emergency brake | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=9.98deg, vx_rmse=1.6951, lin_drift=0.0188 | s0:low_lr_wheel_sep(0.337m); s1:low_lr_wheel_sep(0.327m) |
| `CMP_16` | G | P1 | Compound worst-case | held-out randomized compound obstacles + 12kg + low mu | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.91deg, vx_rmse=0.2504, lin_drift=0.0278 | s701:low_lr_wheel_sep(0.321m); s703:low_lr_wheel_sep(0.338m) |
| `CMP_17` | G | P1 | Compound worst-case | compound turn + 8cm obstacle + lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.39deg, vx_rmse=0.2004 | s0:low_lr_wheel_sep(0.329m) |
| `CMP_18` | G | P1 | Compound worst-case | compound 25deg slope + 12kg high CG + derating + push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.5deg, vx_rmse=0.6835, lin_drift=0.0185 | s0:low_lr_wheel_sep(0.308m) |
| `FTR_09` | G | P1 | Foot collision and tripping | foot entrapment narrow trench | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.03deg, vx_rmse=0.1186, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.326m) |
| `FTR_10` | G | P1 | Foot collision and tripping | repeated foot impacts across gait timing | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.6deg, vx_rmse=0.1193, lin_drift=0.0005 |  |
| `HRD_01` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (0 kg payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.17deg, vx_rmse=0.5739, lin_drift=0.0094 | s0:low_lr_wheel_sep(0.287m); s1:low_lr_wheel_sep(0.268m) |
| `HRD_02` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (4 kg payload) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.19deg, vx_rmse=0.5157, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.271m) |
| `HRD_03` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (8 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.5244, lin_drift=0.0044 | s0:low_lr_wheel_sep(0.279m) |
| `HRD_04` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.65deg, vx_rmse=0.5088, lin_drift=0.009 | s0:low_lr_wheel_sep(0.278m); s1:low_lr_wheel_sep(0.291m); s2:low_lr_wheel_sep(0.293m) |
| `HRD_05` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.21deg, vx_rmse=0.7234, lin_drift=0.0125 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.2deg); low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.139m) |
| `HRD_06` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (6 kg offset CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.87deg, vx_rmse=0.5282, lin_drift=0.0043 | s0:low_lr_wheel_sep(0.293m) |
| `HRD_07` | G | P0 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.89deg, vx_rmse=0.6132, lin_drift=0.002 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.327m); s2:low_lr_wheel_sep(0.327m) |
| `HRD_08` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp uphill+braking stop (12 kg corner CG) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.79deg, vx_rmse=0.6208, lin_drift=0.0531 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.327m) |
| `HRD_09` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.21deg, vx_rmse=0.5396, lin_drift=0.0072 | s0:low_lr_wheel_sep(0.259m) |
| `HRD_10` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (6 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.9deg, vx_rmse=0.5794, lin_drift=0.027 | s0:low_lr_wheel_sep(0.262m) |
| `HRD_11` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg centered) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.64deg, vx_rmse=0.5481, lin_drift=0.0094 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.285m); s1:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.305m); s2:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.312m) |
| `HRD_12` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg corner CG) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.47deg, vx_rmse=0.648, lin_drift=0.0108 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.275m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.299m); s2:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.294m) |
| `HRD_13` | G | P0 | Hard gauntlet / XTerra judging | 25-deg slope + 10cm obstacles (12 kg max payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.2deg, vx_rmse=1.1233, lin_drift=0.0123 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.299m) |
| `HRD_14` | G | P1 | Hard gauntlet / XTerra judging | 25-deg lateral traverse + mu=0.5 (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.42deg, vx_rmse=0.0822, lin_drift=1.5123 | s0:low_lr_wheel_sep(0.332m) |
| `HRD_15` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles + yaw turns (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.73deg, vx_rmse=0.0814 |  |
| `HRD_16` | G | P0 | Hard gauntlet / XTerra judging | 10cm obstacles + 25-deg ramp + 200N push (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.92deg, vx_rmse=0.5995, lin_drift=0.0115 | s0:low_lr_wheel_sep(0.283m) |
| `HRD_17` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=1.5 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.19deg, vx_rmse=0.0016, lin_drift=0.0001 |  |
| `HRD_18` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=3.0 m/s (12 kg corner CG) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1331, lin_drift=0.0097 |  |
| `HRD_19` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=4.5 m/s (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.502, lin_drift=0.0039 | s0:low_lr_wheel_sep(0.339m) |
| `HRD_20` | G | P1 | Hard gauntlet / XTerra judging | linear drift check reverse vx=-1.2 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.43deg, vx_rmse=0.0708, lin_drift=0.0003 |  |
| `HSS_01` | G | P1 | High-speed safety | obstacle at low speed (1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.0686, lin_drift=0.0026 |  |
| `HSS_02` | G | P1 | High-speed safety | obstacle at medium speed (3.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.3672, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.336m) |
| `HSS_03` | G | P0 | High-speed safety | obstacle at max speed | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=9.45deg, vx_rmse=3.4861, lin_drift=0.0065 | s0:CRITICAL_SELF_COLLISION(x2: FL_hip_collision<->FL_calf_collision3 fn=495N); low_cross_leg_clear(-0.006m); low_lr_wheel_sep(0.323m) |
| `HSS_04` | G | P0 | High-speed safety | emergency stop before tall obstacle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.68deg, vx_rmse=0.86, lin_drift=0.0114 | s0:low_lr_wheel_sep(0.319m) |
| `HSS_05` | G | P1 | High-speed safety | emergency stop while turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.71deg, vx_rmse=1.3664, lin_drift=0.0489 | s0:low_lr_wheel_sep(0.327m) |
| `HSS_06` | G | P1 | High-speed safety | sudden high-speed direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.24deg, vx_rmse=1.6594, lin_drift=0.005 | s0:low_lr_wheel_sep(0.197m) |
| `HSS_07` | G | P1 | High-speed safety | obstacle immediately after acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=0.9569, lin_drift=0.0111 | s0:low_lr_wheel_sep(0.318m) |
| `HSS_08` | G | P1 | High-speed safety | obstacle after downhill/ramp descent | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.09deg, vx_rmse=0.4197, lin_drift=0.0202 | s0:low_cross_leg_clear(0.012m); low_lr_wheel_sep(0.262m) |
| `HSS_09` | G | P1 | High-speed safety | rapid left-right obstacle sequence at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.66deg, vx_rmse=0.403, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.320m) |
| `HSS_10` | G | P0 | High-speed safety | dense obstacle corridor at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.25deg, vx_rmse=0.5091, lin_drift=0.0018 | s0:low_lr_wheel_sep(0.319m) |
| `LAT_05` | G | P1 | Sensor latency stress | 40 ms stress observation delay (2 ticks) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.57deg, vx_rmse=0.6994, lin_drift=0.0319 | s0:low_lr_wheel_sep(0.323m); s1:low_lr_wheel_sep(0.323m) |
| `LAT_08` | G | P0 | Sensor latency stress | 20 ms delay + high-speed flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.54deg, vx_rmse=1.4816, lin_drift=0.0865 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.332m) |
| `LAT_09` | G | P1 | Sensor latency stress | 20 ms delay + backward motion (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.27deg, vx_rmse=0.0736, lin_drift=0.0004 |  |
| `LAT_10` | G | P1 | Sensor latency stress | 20 ms delay + pure lateral motion | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.52deg, vx_rmse=0.0796 | s0:low_lr_wheel_sep(0.284m) |
| `LAT_11` | G | P1 | Sensor latency stress | 20 ms delay + aggressive yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.21deg, vx_rmse=0.0847 |  |
| `LAT_12` | G | P0 | Sensor latency stress | 20 ms delay + 25deg uphill ramp climb | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.14deg, vx_rmse=0.6744, lin_drift=0.0339 | s0:low_lr_wheel_sep(0.309m) |
| `LAT_13` | G | P0 | Sensor latency stress | 20 ms delay + 25deg downhill ramp + emergency braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=19.82deg, vx_rmse=1.4524, lin_drift=0.055 | s0:NEAR_FALL_RECOVERED(tilt=39.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.223m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s1:NEAR_FALL_RECOVERED(tilt=39.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.223m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s2:NEAR_FALL_RECOVERED(tilt=39.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.223m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `LAT_14` | G | P0 | Sensor latency stress | 20 ms delay + repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.49deg, vx_rmse=0.3957, lin_drift=0.0722 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=9.7deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.277m) |
| `LAT_15` | G | P1 | Sensor latency stress | 20 ms delay + sudden fwd-to-bwd direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.45deg, vx_rmse=1.2429, lin_drift=0.009 | s0:low_lr_wheel_sep(0.212m) |
| `LAT_16` | G | P0 | Sensor latency stress | 20 ms delay + lateral 250N push disturbance recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.95deg, vx_rmse=0.2, lin_drift=0.04 | s0:low_lr_wheel_sep(0.303m) |
| `OBS_11` | G | P1 | Obstacle collision avoidance | sudden close obstacle appearance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.07deg, vx_rmse=0.5547, lin_drift=0.02 | s0:low_lr_wheel_sep(0.333m) |
| `OBS_12` | G | P1 | Obstacle collision avoidance | obstacle during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.91deg, vx_rmse=0.9655, lin_drift=0.0063 | s0:low_lr_wheel_sep(0.315m) |
| `OBS_13` | G | P1 | Obstacle collision avoidance | obstacle during braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.57deg, vx_rmse=0.457, lin_drift=0.0255 | s0:low_lr_wheel_sep(0.335m) |
| `OBS_14` | G | P0 | Obstacle collision avoidance | dense obstacle corridor | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1125, lin_drift=0.0009 |  |
| `PSH_05` | G | P0 | Push-induced falls | push at high speed (5.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.05deg, vx_rmse=0.1755, lin_drift=0.0436 | s0:low_lr_wheel_sep(0.330m) |
| `PSH_06` | G | P1 | Push-induced falls | push during turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.5deg, vx_rmse=0.1245 | s0:low_lr_wheel_sep(0.307m) |
| `PSH_07` | G | P1 | Push-induced falls | push during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.12deg, vx_rmse=0.5779, lin_drift=0.0138 | s0:low_lr_wheel_sep(0.326m) |
| `PSH_08` | G | P1 | Push-induced falls | push during braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.33deg, vx_rmse=1.1906, lin_drift=0.0343 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=29.6deg); low_lr_wheel_sep(0.237m) |
| `PSH_09` | G | P0 | Push-induced falls | repeated alternating pushes | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1393, lin_drift=0.0145 | s0:low_lr_wheel_sep(0.317m) |
| `PSH_10` | G | P1 | Push-induced falls | push magnitude/phase sweep | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.43deg, vx_rmse=0.3777, lin_drift=0.0722 | s0:low_lr_wheel_sep(0.318m); s1:low_lr_wheel_sep(0.318m); s2:low_lr_wheel_sep(0.318m) |
| `REC_01` | G | P1 | Recovery/safety | near-fall recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1457, lin_drift=0.037 | s0:low_lr_wheel_sep(0.314m) |
| `REC_02` | G | P1 | Recovery/safety | wheel-slip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.05deg, vx_rmse=0.3734, lin_drift=0.0023 | s0:low_lr_wheel_sep(0.336m) |
| `REC_03` | G | P1 | Recovery/safety | obstacle-trip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.43deg, vx_rmse=0.3683, lin_drift=0.0372 | s0:low_lr_wheel_sep(0.329m) |
| `REC_04` | G | P1 | Recovery/safety | abrupt-stop recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.91deg, vx_rmse=0.327, lin_drift=0.0872 | s0:low_lr_wheel_sep(0.255m) |
| `REC_05` | G | P1 | Recovery/safety | governor recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.8767, lin_drift=0.0193 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.8deg); low_lr_wheel_sep(0.324m) |
| `REC_06` | G | P1 | Recovery/safety | sensor-transient recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.35deg, vx_rmse=0.3822, lin_drift=0.0041 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=19.4deg); low_lr_wheel_sep(0.298m) |
| `REC_07` | G | P1 | Recovery/safety | saturation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.09deg, vx_rmse=0.5046, lin_drift=0.0363 | s0:low_lr_wheel_sep(0.327m) |
| `REC_08` | G | P1 | Recovery/safety | fall/termination detection | **PASS** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=3.73deg, vx_rmse=0.4873, lin_drift=1.202 |  |
| `REC_09` | G | P1 | Recovery/safety | NaN/Inf fail-safe | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.41deg, vx_rmse=0.0303, lin_drift=0.0001 |  |
| `REC_10` | G | P1 | Recovery/safety | safe reset/invalid-input behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.93deg, vx_rmse=62.341, lin_drift=0.1142 | s0:low_lr_wheel_sep(0.216m) |
| `RMP_07` | G | P0 | Ramp all-directional stress | 25-deg uphill maximum permitted forward command | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.38deg, vx_rmse=7.1318, lin_drift=0.007 |  |
| `RMP_08` | G | P0 | Ramp all-directional stress | 25-deg uphill backward (-1.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.51deg, vx_rmse=0.7312, lin_drift=0.0245 | s0:low_lr_wheel_sep(0.322m) |
| `RMP_09` | G | P0 | Ramp all-directional stress | 25-deg downhill backward (-1.5 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=9.76deg, vx_rmse=0.334, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.325m); s1:low_lr_wheel_sep(0.325m) |
| `RMP_11` | G | P0 | Ramp all-directional stress | 25-deg cross-slope lateral traverse (vy=0.8 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.13deg, vx_rmse=0.0675 | s0:low_lr_wheel_sep(0.289m); s1:low_lr_wheel_sep(0.289m) |
| `RMP_12` | G | P1 | Ramp all-directional stress | 25-deg slope positive vs negative yaw (wz=+-1.2) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2743, pitch=17.26deg) vs mod falls=0/1 (vx_rmse=0.3054, pitch=16.78deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.304m) |
| `RMP_14` | G | P1 | Ramp all-directional stress | 25-deg uphill forward + yaw (deploy lat_acc clip boundary) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.36deg, vx_rmse=0.2911 | s0:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.276m) |
| `RMP_15` | G | P1 | Ramp all-directional stress | 20-deg ramp lateral + yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.68deg, vx_rmse=0.1576 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.253m) |
| `RMP_16` | G | P0 | Ramp all-directional stress | 25-deg slope simultaneous forward + lateral + yaw | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=17.02deg, vx_rmse=0.1934 | s0:low_lr_wheel_sep(0.256m); s1:low_lr_wheel_sep(0.256m) |
| `RMP_17` | G | P1 | Ramp all-directional stress | 25-deg uphill sudden stop & reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.85deg, vx_rmse=2.037, lin_drift=0.016 | s0:low_lr_wheel_sep(0.324m) |
| `RMP_19` | G | P0 | Ramp all-directional stress | 3D 25deg ramp followed by immediate 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.17deg, vx_rmse=0.9116, lin_drift=0.0024 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.218m) |
| `RMP_20` | G | P1 | Ramp all-directional stress | 10cm obstacles followed immediately by 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.3deg, vx_rmse=1.0204, lin_drift=0.0115 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=16.3deg); low_lr_wheel_sep(0.244m) |
| `RMP_22` | G | P1 | Ramp all-directional stress | lateral movement during 3D 20deg ramp entry & plateau | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.55deg, vx_rmse=0.2965 | s0:low_lr_wheel_sep(0.269m) |
| `RPO_05` | G | P1 | Repeated obstacle stress | eight consecutive 10cm obstacles (0.50m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.5652, lin_drift=0.0662 | s0:low_lr_wheel_sep(0.332m) |
| `RPO_06` | G | P1 | Repeated obstacle stress | six consecutive 10cm obstacles (0.75m interval, fast) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.32deg, vx_rmse=1.7655, lin_drift=0.0221 | s0:low_lr_wheel_sep(0.304m) |
| `RPO_07` | G | P1 | Repeated obstacle stress | long 10-obstacle 10cm sequence (1.00m interval) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.45deg, vx_rmse=0.297, lin_drift=0.0032 |  |
| `RPO_08` | G | P0 | Repeated obstacle stress | irregular alternating intervals (0.10..1.00m) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=13.51deg, vx_rmse=0.534, lin_drift=0.0207 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.301m) |
| `RPO_09` | G | P1 | Repeated obstacle stress | repeated 10cm obstacles immediately before 20deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.03deg, vx_rmse=0.7166, lin_drift=0.0207 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=11.4deg); low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.248m) |
| `RPO_10` | G | P0 | Repeated obstacle stress | 10cm repeated obstacles immediately after 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.94deg, vx_rmse=0.8125, lin_drift=0.023 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.215m) |
| `RPO_11` | G | P1 | Repeated obstacle stress | forward + yaw across 10cm sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.12deg, vx_rmse=0.1708 | s0:low_lr_wheel_sep(0.325m) |
| `RPO_12` | G | P1 | Repeated obstacle stress | pure yaw over closely spaced 10cm obstacles | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.51deg, vx_rmse=0.0766 |  |
| `RPO_13` | G | P0 | Repeated obstacle stress | sideways motion across parallel 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.35deg, vx_rmse=0.0844 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.217m) |
| `RPO_14` | G | P1 | Repeated obstacle stress | sideways + yaw across 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.35deg, vx_rmse=0.0527 | s0:low_lr_wheel_sep(0.311m) |
| `RPO_15` | G | P0 | Repeated obstacle stress | backward motion across repeated 10cm obstacles | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.47deg, vx_rmse=0.8577, lin_drift=0.0077 |  |
| `RPO_16` | G | P1 | Repeated obstacle stress | backward + yaw across repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.32deg, vx_rmse=0.0671 | s0:low_lr_wheel_sep(0.305m) |
| `RPO_17` | G | P0 | Repeated obstacle stress | simultaneous fwd + lateral + yaw over 0.30m 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.54deg, vx_rmse=0.3128 | s0:low_lr_wheel_sep(0.276m); s1:low_lr_wheel_sep(0.276m); s2:low_lr_wheel_sep(0.276m) |
| `RPO_18` | G | P1 | Repeated obstacle stress | sudden yaw reversal during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.98deg, vx_rmse=0.1096 | s0:low_lr_wheel_sep(0.292m) |
| `RPO_19` | G | P1 | Repeated obstacle stress | sudden lateral reversal between 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.65deg, vx_rmse=0.4034 | s0:low_lr_wheel_sep(0.271m) |
| `STA_01` | G | P2 | Statistics/endurance | 10-seed nominal repeat | **WARN** | seeds=10, falls=0/10 (CI [0.00,0.28]), pitch_pk=4.72deg, vx_rmse=0.3999, lin_drift=0.0343 | s100:low_lr_wheel_sep(0.338m); s102:low_lr_wheel_sep(0.317m); s103:low_lr_wheel_sep(0.326m); s104:low_lr_wheel_sep(0.335m); s106:low_lr_wheel_sep(0.331m) |
| `STA_02` | G | P1 | Statistics/endurance | 20-seed high-risk repeat where feasible | **WARN** | seeds=20, falls=0/20 (CI [0.00,0.16]), pitch_pk=4.76deg, vx_rmse=0.4769, lin_drift=0.0704 | s200:low_lr_wheel_sep(0.321m); s201:low_lr_wheel_sep(0.325m); s202:low_lr_wheel_sep(0.329m); s203:low_lr_wheel_sep(0.333m); s204:low_lr_wheel_sep(0.336m) |
| `STA_08` | G | P2 | Statistics/endurance | long-duration realistic duty cycle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.98deg, vx_rmse=0.7309, lin_drift=0.0229 | s0:low_lr_wheel_sep(0.269m) |
| `TRQ_05` | G | P0 | Actuator torque stress | 80% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.85deg, vx_rmse=2.8112, lin_drift=0.0124 |  |
| `TRQ_06` | G | P1 | Actuator torque stress | 70% severe derating sensitivity (20deg climb) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.51deg, vx_rmse=2.107, lin_drift=0.0016 |  |
| `TRQ_09` | G | P1 | Actuator torque stress | periodic torque ripple (75%-100%, 1.5Hz) over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.69deg, vx_rmse=0.7031, lin_drift=0.0031 | s0:low_lr_wheel_sep(0.325m) |
| `TRQ_11` | G | P1 | Actuator torque stress | temporary torque pulse dip (70%) + recovery on 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.96deg, vx_rmse=0.3851, lin_drift=0.0092 | s0:low_lr_wheel_sep(0.296m) |
| `TRQ_12` | G | P0 | Actuator torque stress | sudden torque drop (75%) during 25deg downhill braking | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=20.5deg, vx_rmse=2.9534, lin_drift=0.0939 | s0:FALL_CONFIRMED(hard_tilt>=70deg(72.7deg)@6.64s); low_cross_leg_clear(0.003m); low_lr_wheel_sep(0.208m) |
| `TRQ_13` | G | P0 | Actuator torque stress | temporary torque dip (75%) during 250N push recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1421, lin_drift=0.0405 | s0:low_lr_wheel_sep(0.303m) |
| `TRQ_16` | G | P1 | Actuator torque stress | single-leg FL severe derating (65% capability) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.28deg, vx_rmse=0.1311, lin_drift=0.009 |  |
| `TRQ_17` | G | P1 | Actuator torque stress | left-side vs right-side torque derating (70%) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1119, pitch=4.23deg) vs mod falls=0/1 (vx_rmse=0.1119, pitch=4.23deg) |  |
| `TRQ_18` | G | P1 | Actuator torque stress | front vs rear leg torque asymmetry (75% on 20deg climb) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2056, pitch=12.09deg) vs mod falls=0/1 (vx_rmse=0.2008, pitch=12.02deg) | base_s0:low_lr_wheel_sep(0.306m); mod_s0:low_lr_wheel_sep(0.306m) |
| `WFR_24` | G | P0 | Per-wheel friction stress | 25deg uphill with asymmetric friction (left=0.25, right=0.85) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.01deg, vx_rmse=5.7062, lin_drift=1.7638 | s0:low_lr_wheel_sep(0.268m) |
| `WFR_25` | G | P0 | Per-wheel friction stress | 25deg downhill with low rear-wheel friction (0.20) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=21.71deg, vx_rmse=1.9173, lin_drift=0.7194 | s0:CRITICAL_SELF_COLLISION(x2: trunk_front_left_collision<->FL_thigh_collision1 fn=382N); low_cross_leg_clear(-0.000m); low_lr_wheel_sep(0.191m) |
| `WFR_26` | G | P0 | Per-wheel friction stress | 25deg downhill braking with low friction (0.25) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.1deg, vx_rmse=11.3723, lin_drift=0.398 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=15.04m/s, mean_last_0.5s=14.98m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.276m) |
| `WFR_27` | G | P0 | Per-wheel friction stress | 20deg cross-slope traversal with left-right friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.04deg, vx_rmse=0.2148 | s0:low_lr_wheel_sep(0.280m) |
| `WFR_28` | G | P0 | Per-wheel friction stress | repeated 10cm obstacles with one low-friction wheel (FL=0.20) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=24.24deg, vx_rmse=1.931, lin_drift=0.0513 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.239m) |
| `WFR_29` | G | P0 | Per-wheel friction stress | forward + lateral + yaw with diagonal friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.81deg, vx_rmse=0.2691 | s0:low_lr_wheel_sep(0.303m) |
| `WFR_30` | G | P0 | Per-wheel friction stress | 20ms observation delay + sudden FL traction loss | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.98deg, vx_rmse=0.3092, lin_drift=0.0664 | s0:low_lr_wheel_sep(0.314m) |
| `WFR_31` | G | P0 | Per-wheel friction stress | 80% torque derating + asymmetric wheel friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.2701, lin_drift=0.002 | s0:low_lr_wheel_sep(0.333m) |
| `WFR_32` | G | P0 | Per-wheel friction stress | sudden command reversal (4.0->-1.5) while FR has low traction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.04deg, vx_rmse=1.7518, lin_drift=0.0167 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.4deg); low_lr_wheel_sep(0.247m) |
| `STA_03` | H | P2 | Statistics/endurance | mean/median/std/p5/p95/worst case | **PASS** | Aggregated across 602 runs: vx_rmse mean=1.0843 p95=3.964 max=62.341 |  |
| `STA_04` | H | P2 | Statistics/endurance | fall-rate uncertainty interval | **PASS** | Overall fall rate 10/602 = 0.017, Wilson 95% CI [0.009, 0.0303] |  |
| `STA_05` | H | P2 | Statistics/endurance | trip/min and recovery distribution | **PASS** | Trips/min mean=3.4128 p95=13.8418; recovery_s mean=0.0715 max=3.36 |  |
| `STA_06` | H | P2 | Statistics/endurance | actuator saturation distribution | **PASS** | Saturation mean=0.1469 p95=0.2361; calf 5s RMS max=20.841 Nm |  |
| `STA_07` | H | P2 | Statistics/endurance | scenario-specific tracking/stability results | **PASS** | Category pass summary computed across 33 simulation categories |  |
| `STA_09` | H | P0 | Statistics/endurance | post-change regression suite | **SKIPPED** | No --baseline-report provided; pass --baseline-report <prev/report.json> for structured regression diff. |  |
| `STA_10` | H | P0 | Statistics/endurance | immutable report/hashes/seeds/config | **PASS** | Immutable report bundle, SHA-256 hashes, provenance, thresholds, and seeds generated |  |
