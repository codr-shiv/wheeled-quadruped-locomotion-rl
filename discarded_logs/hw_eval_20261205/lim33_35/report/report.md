# XTerra DHAV-1W Sim Safety & Self-Collision Readiness Report

## Overall Hardware-Readiness Verdict: **SAFETY_FAIL**

### Independent Evaluation Verdicts
| Component | Verdict | Gate | Scope / Outcome |
|---|---|---|---|
| 1. Self-Collision Verdict | **FAIL** | `G_SELF_COLLISION` | PROHIBITED_SELF contacts only (`25` eps / `601` op rollouts) |
| 2. Fall / Stability Verdict | **FAIL** | `G_FALL_STABILITY` | Operational falls=`7` (failed=['BDC_07', 'CMD_05', 'HRD_12', 'RPO_13', 'SLP_06', 'TIP_08', 'WFR_25'], warned=14) |
| 3. Braking-Performance Verdict | **FAIL** | `G_BRAKING` | Brake-to-zero settling (`25` checks: failed=['HRD_08', 'WFR_26'], warned=8) |
| 4. Overall Hardware-Readiness Verdict | **SAFETY_FAIL** | `G1..G12` + `G_*` | Full qualification bundle (`G_SELF_COLLISION = PASS` does NOT imply overall PASS) |

- **Date (UTC):** `2026-12-05T12:01:07Z`
- **Threshold Calibration Version:** `2.2.0-xterra-selfcol-refined` (Collision Mode: `self_only`)
- **Git Commit / Branch:** `055e69020e358cce9a53b626e56c8acd596e0978` (`fine_tune_merged`, dirty=`True`)
- **Policy SHA-256:** `1e175277515951ebcd642da77fea16c2a054d2bc3633494dc91e4ac5975aa395`
- **Scenarios Executed:** `462 / 462` (PASS=`70`, WARN=`378`, FAIL=`11`, ADVISORY=`2`, SKIPPED=`1`, UNEXECUTED=`0`)
- **Fast Mode:** `False` | **Actuator Law:** `xterra2026` | **Wall Time:** `1467.9s`
- **Operational vs Deliberate Recovery Counts:** operational=`460` scenarios (`600` rollouts); deliberate recovery=`2` (`['REC_08', 'REC_09']`)

### Combined Stress, Actuator Saturation & Sensor Delay Summaries
- **Combined Stress Gauntlet (`CMB_01..18`):** total=`18`, PASS=`0`, WARN=`17`, FAIL=`1` (`['CMB_08']`), falls=`0`, self_collisions=`3`
- **Actuator Saturation Summary (`602` rollouts):** leg_sat mean=`0.0054`, max=`0.1782`, longest_streak=`6.56s`, multi_leg_max=`0.622`
- **Sensor Delay Summary (`55` delayed rollouts):** failures=`[]`, falls=`[]`, max_obs_age=`80.0ms`, mean_obs_age=`22.18ms`

### Self-Collision Verdict & Executive Safety Telemetry
- **Unintended Self-Collisions Experienced?** **YES** (`total=25`, `CRITICAL=25`, `MAJOR=0`, `MINOR=0`, `collision_free_rollouts=96.839%`)
- **Rollout Fall Classifications:** `{'NOMINAL': 569, 'UNRECOVERABLE': 9, 'RECOVERED': 18, 'FALL_CONFIRMED': 6}`
- **External Contacts (Diagnostic Only — Excluded from Verdict):** `233` (`{'OBSTACLE_LEG_IMPACT': 221, 'LEG_GROUND_IMPACT': 12}`; intended wheel-ground steps: `38283434`)

### Artifact Hashes (SHA-256)
| Artifact | Path | SHA-256 |
|---|---|---|
| `final_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/lim33_35/final.pt` | `1e175277515951ebcd642da77fea16c2a054d2bc3633494dc91e4ac5975aa395` |
| `deploy_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/lim33_35/deploy.yaml` | `4541266edfceb5fc8830dc1dea5dbdf65b6301e5bda2aae13c6116c835b59076` |
| `agent_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/lim33_35/agent.yaml` | `2f7691595d08260331649451e4e2992de6c9f3c59f6e9ee6d7e6e628324dad88` |
| `checkpoint_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/lim33_35/final_weights.pt` | `c1e82f4daae3c070e2ecd20a7f16cab13134de841d089bcc1998e7a62c6bd92e` |
| `raw_policy_pt` | `None` | `None` |
| `tip_control_policy_pt` | `None` | `None` |
| `dhav1w_xml` | `/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` | `3b365e6e782a8896450bbb1e1e29cdb5ce546940430e18c1f276eabd6ccf654d` |
| `train_log_dir` | `None` | — |

## Mandatory & Diagnostic Gates (G_SELF_COLLISION, G1–G12)
| Gate | Tier | Status | Executed | Failed | Warned | Details |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 429 | 7 | 0 | PROHIBITED_SELF only (major_is_fail=True; external obstacle/ground contacts excluded) |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 429 | 7 | 14 | Operational fall & attitude stability (slope-aware terrain orientation; decoupled from braking speed lag) |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 25 | 2 | 8 | Terminal brake-to-zero settling (warn > 0.15 m/s, fail >= 0.45 m/s) |
| `G1_Integrity` | SAFETY_GATE | **PASS** | 10 | 0 | 0 | OK |
| `G2_Timing_50Hz` | SAFETY_GATE | **PASS** | 6 | 0 | 0 | OK |
| `G3_StdDiagnostic` | DIAGNOSTIC | **WARN** | 3 | 0 | 3 | Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 430 | 11 | 375 | BDC_07, CMB_08, CMD_05, HRD_08, HRD_12, RPO_13, SLP_05, SLP_06, TIP_08, WFR_25 |
| `G5_TrackingDiagnostic` | DIAGNOSTIC | **FAIL** | 44 | 1 | 31 | Velocity tracking / drift / transition safety & warnings |
| `G6_Actuators_Sustained` | SAFETY_GATE | **WARN** | 14 | 0 | 10 | Torque-duty proxy ONLY (no continuous thermal rating supplied) |
| `G7_KnownRamp_TipControl` | SAFETY_GATE | **FAIL** | 3 | 3 | 0 | SLP_05, SLP_06, TIP_08 |
| `G8_LateralSlope` | SAFETY_GATE | **WARN** | 4 | 0 | 1 | OK |
| `G9_Robustness` | SAFETY_GATE | **FAIL** | 188 | 3 | 167 | BDC_07, CMB_08, RPO_13 |
| `G10_Reproducibility` | SAFETY_GATE | **PASS** | 462 | 0 | 0 | Thresholds v2.2.0-xterra-selfcol-refined, sha256/seed provenance captured |
| `G11_LinearDrift_lt_0.10` | DIAGNOSTIC | **WARN** | 352 | 0 | 2 | warn(> +-0.10 m/s lateral drift)=2/352 |
| `G12_HardGauntlet_XTerra` | SAFETY_GATE | **FAIL** | 20 | 2 | 16 | HRD_08, HRD_12 |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **FAIL** | 18 | 1 | 17 | Combined multi-stress gauntlet scenarios (Phase 5) |

## Category Coverage & Results Matrix
| Category | Registered | Executed | PASS | WARN | FAIL | ADVISORY |
|---|---:|---:|---:|---:|---:|---:|
| Submission integrity | 10 | 10 | 10 | 0 | 0 | 0 |
| Timing/runtime | 10 | 10 | 7 | 3 | 0 | 0 |
| Command tracking | 12 | 12 | 4 | 7 | 1 | 0 |
| Reverse/lateral | 10 | 10 | 4 | 6 | 0 | 0 |
| Yaw/turning | 12 | 12 | 1 | 11 | 0 | 0 |
| Command transitions | 10 | 10 | 3 | 7 | 0 | 0 |
| Payload/CG | 12 | 12 | 0 | 12 | 0 | 0 |
| Friction/traction | 12 | 12 | 1 | 11 | 0 | 0 |
| Terrain/obstacles | 12 | 12 | 0 | 12 | 0 | 0 |
| Slopes/ramp/lateral traverse | 16 | 16 | 3 | 11 | 2 | 0 |
| Tip control/recovery | 12 | 12 | 0 | 11 | 1 | 0 |
| Disturbances | 12 | 12 | 0 | 12 | 0 | 0 |
| Actuator realism/sustained torque | 14 | 14 | 4 | 10 | 0 | 0 |
| PD/dynamics sensitivity | 10 | 10 | 0 | 10 | 0 | 0 |
| Sensors/history | 12 | 12 | 0 | 12 | 0 | 0 |
| Action std/checkpoint | 8 | 8 | 1 | 6 | 0 | 1 |
| Deployment wrappers | 10 | 10 | 1 | 8 | 0 | 1 |
| Physics/contact sim2sim | 10 | 10 | 1 | 9 | 0 | 0 |
| Compound worst-case | 18 | 18 | 0 | 18 | 0 | 0 |
| Recovery/safety | 10 | 10 | 3 | 7 | 0 | 0 |
| Statistics/endurance | 10 | 10 | 6 | 3 | 0 | 0 |
| Hard gauntlet / XTerra judging | 20 | 20 | 2 | 16 | 2 | 0 |
| Obstacle collision avoidance | 14 | 14 | 1 | 13 | 0 | 0 |
| Foot collision and tripping | 10 | 10 | 0 | 10 | 0 | 0 |
| Body collision | 9 | 9 | 1 | 7 | 1 | 0 |
| Push-induced falls | 10 | 10 | 0 | 10 | 0 | 0 |
| High-speed safety | 10 | 10 | 1 | 9 | 0 | 0 |
| Repeated obstacle stress | 19 | 19 | 1 | 17 | 1 | 0 |
| Ramp all-directional stress | 22 | 22 | 7 | 15 | 0 | 0 |
| Sensor latency stress | 16 | 16 | 1 | 15 | 0 | 0 |
| Actuator torque stress | 20 | 20 | 4 | 16 | 0 | 0 |
| Combined stress gauntlet | 18 | 18 | 0 | 17 | 1 | 0 |
| Adversarial edge stress | 20 | 20 | 2 | 18 | 0 | 0 |
| Per-wheel friction stress | 32 | 32 | 1 | 29 | 2 | 0 |

## Blockers, Warnings & Explicit Restrictions
- BLOCKER: G_SELF_COLLISION failed (7 scenarios: ['CMB_08', 'HRD_12', 'RPO_13', 'SLP_05', 'SLP_06', 'TIP_08', 'WFR_25'])
- BLOCKER: G_FALL_STABILITY failed (7 scenarios: ['BDC_07', 'CMD_05', 'HRD_12', 'RPO_13', 'SLP_06', 'TIP_08', 'WFR_25'])
- BLOCKER: G_BRAKING failed (2 scenarios: ['HRD_08', 'WFR_26'])
- BLOCKER: G4_Safety failed (11 scenarios: ['BDC_07', 'CMB_08', 'CMD_05', 'HRD_08', 'HRD_12', 'RPO_13', 'SLP_05', 'SLP_06', 'TIP_08', 'WFR_25'])
- BLOCKER: G7_KnownRamp_TipControl failed (3 scenarios: ['SLP_05', 'SLP_06', 'TIP_08'])
- BLOCKER: G9_Robustness failed (3 scenarios: ['BDC_07', 'CMB_08', 'RPO_13'])
- BLOCKER: G12_HardGauntlet_XTerra failed (2 scenarios: ['HRD_08', 'HRD_12'])
- BLOCKER: G13_CombinedStressGauntlet failed (1 scenarios: ['CMB_08'])
- BLOCKER: P0 critical scenarios failed (8): ['CMB_08', 'HRD_12', 'RPO_13', 'SLP_05', 'SLP_06', 'TIP_08', 'WFR_25', 'WFR_26']
- Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).
- Class 2 warnings in 378 scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): ['ACT_03', 'ACT_04', 'ACT_05', 'ACT_06', 'ACT_07', 'ACT_10', 'ACT_11', 'ACT_12', 'ACT_13', 'ACT_14', 'ADV_01', 'ADV_02', 'ADV_03', 'ADV_04', 'ADV_05']
- Linear-motion lateral drift (> +-0.10 m/s) in 2/352 scenarios: ['FRC_06', 'LAT_08']

## Detailed Failure Report (11 Failed Scenarios)
### `CMD_05` — top speed flat (`Command tracking` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.34deg, vx_rmse=0.7468, lin_drift=0.0191
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.263m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`5.54` deg, min_h=`0.3872` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.5, 0, 0]}`
### `SLP_05` — steep ramp top-speed known-fall reproduction (`Slopes/ramp/lateral traverse` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=11.88deg, vx_rmse=6.2489, lin_drift=0.0037
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); s1:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`12.8` deg, min_h=`0.3396` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.7585`s (`47` steps, `0.0235`s), pos=`[10.2497, 0.1096, 0.2441]`, F_peak=`773.97` N, J_n=`5.2756` Ns
  - Seed `1`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`12.8` deg, min_h=`0.3396` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.7585`s (`47` steps, `0.0235`s), pos=`[10.2497, 0.1096, 0.2441]`, F_peak=`773.97` N, J_n=`5.2756` Ns
  - Seed `2`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`12.8` deg, min_h=`0.3396` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.7585`s (`47` steps, `0.0235`s), pos=`[10.2497, 0.1096, 0.2441]`, F_peak=`773.97` N, J_n=`5.2756` Ns
### `SLP_06` — same ramp with tip-control enabled (`Slopes/ramp/lateral traverse` | P0)
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=24.31deg, vx_rmse=4.9632, lin_drift=0.0247
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m); s1:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m); s2:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`26.46` deg, min_h=`0.3394` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.755`s (`69` steps, `0.0345`s), pos=`[10.241, 0.1103, 0.2421]`, F_peak=`1003.13` N, J_n=`6.594` Ns
  - Seed `1`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`26.46` deg, min_h=`0.3394` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.755`s (`69` steps, `0.0345`s), pos=`[10.241, 0.1103, 0.2421]`, F_peak=`1003.13` N, J_n=`6.594` Ns
  - Seed `2`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`26.46` deg, min_h=`0.3394` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.755`s (`69` steps, `0.0345`s), pos=`[10.241, 0.1103, 0.2421]`, F_peak=`1003.13` N, J_n=`6.594` Ns
### `TIP_08` — known ramp fall paired baseline/modified (`Tip control/recovery` | P0)
- **Summary:** paired n=3: base falls=0/3 (vx_rmse=6.2489, pitch=11.88deg) vs mod falls=3/3 (vx_rmse=4.9632, pitch=24.31deg)
- **Reason:** `base_s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); base_s1:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); base_s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); mod_s0:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m); mod_s1:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`12.8` deg, min_h=`0.3396` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.7585`s (`47` steps, `0.0235`s), pos=`[10.2497, 0.1096, 0.2441]`, F_peak=`773.97` N, J_n=`5.2756` Ns
  - Seed `1`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`12.8` deg, min_h=`0.3396` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.7585`s (`47` steps, `0.0235`s), pos=`[10.2497, 0.1096, 0.2441]`, F_peak=`773.97` N, J_n=`5.2756` Ns
  - Seed `2`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`12.8` deg, min_h=`0.3396` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.7585`s (`47` steps, `0.0235`s), pos=`[10.2497, 0.1096, 0.2441]`, F_peak=`773.97` N, J_n=`5.2756` Ns
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`26.46` deg, min_h=`0.3394` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.755`s (`69` steps, `0.0345`s), pos=`[10.241, 0.1103, 0.2421]`, F_peak=`1003.13` N, J_n=`6.594` Ns
  - Seed `1`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`26.46` deg, min_h=`0.3394` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.755`s (`69` steps, `0.0345`s), pos=`[10.241, 0.1103, 0.2421]`, F_peak=`1003.13` N, J_n=`6.594` Ns
  - Seed `2`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`26.46` deg, min_h=`0.3394` m, params=`{'terrain': 'ramp:25:8:6:10', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.755`s (`69` steps, `0.0345`s), pos=`[10.241, 0.1103, 0.2421]`, F_peak=`1003.13` N, J_n=`6.594` Ns
### `BDC_07` — body collision margin during descending (`Body collision` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=24.96deg, vx_rmse=0.1268, lin_drift=0.0116
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.270m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`25.02` deg, min_h=`0.3208` m, params=`{'terrain': 'bumps:0.09', 'payload': [10.0, 0.0, 0.0, 0.14], 'slope': [25.0, 180.0], 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `CMB_08` — 20deg ramp transition + lateral + yaw (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=28.57deg, vx_rmse=0.2613
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_RECOVERED(tilt=36.2deg); low_cross_leg_clear(-0.011m); low_lr_wheel_sep(0.262m); s1:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_RECOVERED(tilt=36.2deg); low_cross_leg_clear(-0.011m); low_lr_wheel_sep(0.262m); s2:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_RECOVERED(tilt=36.2deg); low_cross_leg_clear(-0.011m); low_lr_wheel_sep(0.262m)`
  - Seed `0`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`36.24` deg, min_h=`0.3153` m, params=`{'terrain': 'ramp:20:6:5:3', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`4.749`s (`132` steps, `0.066`s), pos=`[3.5679, 6.662, 0.126]`, F_peak=`1229.72` N, J_n=`12.8965` Ns
  - Seed `1`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`36.24` deg, min_h=`0.3153` m, params=`{'terrain': 'ramp:20:6:5:3', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`4.749`s (`132` steps, `0.066`s), pos=`[3.5679, 6.662, 0.126]`, F_peak=`1229.72` N, J_n=`12.8965` Ns
  - Seed `2`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`36.24` deg, min_h=`0.3153` m, params=`{'terrain': 'ramp:20:6:5:3', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`4.749`s (`132` steps, `0.066`s), pos=`[3.5679, 6.662, 0.126]`, F_peak=`1229.72` N, J_n=`12.8965` Ns
### `HRD_08` — 25-deg ramp uphill+braking stop (12 kg corner CG) (`Hard gauntlet / XTerra judging` | P1)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.16deg, vx_rmse=0.6636, lin_drift=0.0381
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.304m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`21.16` deg, min_h=`0.3877` m, params=`{'terrain': 'ramp:25:8:6:6', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `HRD_12` — combined 10cm obstacles + 25-deg ramp (12 kg corner CG) (`Hard gauntlet / XTerra judging` | P0)
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=69.31deg, vx_rmse=0.8047, lin_drift=0.0998
- **Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@13.54s); low_cross_leg_clear(0.003m); low_lr_wheel_sep(0.312m); s1:FALL_CONFIRMED(trunk_critical_impact@13.48s); CRITICAL_SELF_COLLISION(x1: trunk_front_right_collision<->FR_calf_collision3 fn=532N); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.210m); s2:FALL_CONFIRMED(hard_tilt>=70deg(80.4deg)@13.38s); CRITICAL_SELF_COLLISION(x1: RL_hip_collision<->RL_calf_collision3 fn=18N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.312m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`13.54`, peak_tilt=`75.58` deg, min_h=`0.376` m, params=`{'terrain': 'hard_gauntlet:25', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `1`: fall_class=`FALL_CONFIRMED`, t_fall=`13.48`, peak_tilt=`72.35` deg, min_h=`0.3766` m, params=`{'terrain': 'hard_gauntlet:25', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_right_collision` (base) <-> `FR_calf_collision3` (FR_calf_link) @ t=`13.475`s (`11` steps, `0.0055`s), pos=`[21.4404, 6.5411, 2.0148]`, F_peak=`532.03` N, J_n=`2.6637` Ns
  - Seed `2`: fall_class=`FALL_CONFIRMED`, t_fall=`13.38`, peak_tilt=`80.35` deg, min_h=`0.3782` m, params=`{'terrain': 'hard_gauntlet:25', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `RL_hip_collision` (RL_hip_link) <-> `RL_calf_collision3` (RL_calf_link) @ t=`13.2845`s (`45` steps, `0.0225`s), pos=`[21.1023, 6.4676, 2.6316]`, F_peak=`17.92` N, J_n=`0.0398` Ns
### `RPO_13` — sideways motion across parallel 10cm obstacles (`Repeated obstacle stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=18.57deg, vx_rmse=0.1822
- **Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(77.3deg)@3.58s); CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=0N); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.206m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`3.58`, peak_tilt=`77.31` deg, min_h=`0.2922` m, params=`{'terrain': 'obs_seq_y:0.30:4:0.10:0.16:3.5:1.5', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.3935`s (`21` steps, `0.0105`s), pos=`[0.2699, 1.4036, 0.5039]`, F_peak=`0.0` N, J_n=`0.0` Ns
### `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=7,M=0,m=0,ep=7], pitch_pk=36.65deg, vx_rmse=2.1056, lin_drift=1.4781
- **Reason:** `s0:FALL_CONFIRMED(trunk_critical_impact@6.46s); CRITICAL_SELF_COLLISION(x7: trunk_front_left_collision<->FL_thigh_collision1 fn=1602N); low_cross_leg_clear(-0.013m); low_lr_wheel_sep(0.231m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.46`, peak_tilt=`66.13` deg, min_h=`0.2286` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`6.4485`s (`24` steps, `0.012`s), pos=`[24.938, -0.8229, 0.2146]`, F_peak=`6930.62` N, J_n=`51.5512` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_wheel_collision` (FL_wheel) <-> `RL_wheel_collision` (RL_wheel) @ t=`6.4135`s (`94` steps, `0.047`s), pos=`[24.7832, -0.9837, 0.1746]`, F_peak=`1248.36` N, J_n=`29.3467` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision2` (FL_thigh_link) @ t=`6.0685`s (`57` steps, `0.0285`s), pos=`[22.8604, -0.7149, 0.2036]`, F_peak=`1412.1` N, J_n=`18.9956` Ns
### `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=18.97deg, vx_rmse=11.7468, lin_drift=1.4533
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=19.57m/s, mean_last_0.5s=19.09m/s after 5.0s zero-cmd); low_cross_leg_clear(0.013m); low_lr_wheel_sep(0.291m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.3179` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`

## Worst-20 Scenarios Ranking (Operational)
| Rank | ID | Category | Status | Falls | Self-Col | Braking | Leg Sat Max | Obs Age Max (ms) | vx RMSE Max | Summary Reason |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `TIP_08` | Tip control/recovery | **FAIL** | 3 | 6 | N/A | 0.000 | 0.0 | None | base_s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cr |
| 2 | `SLP_06` | Slopes/ramp/lateral traverse | **FAIL** | 3 | 3 | N/A | 0.002 | 0.0 | 4.9632 | s0:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_colli |
| 3 | `HRD_12` | Hard gauntlet / XTerra judging | **FAIL** | 3 | 2 | N/A | 0.005 | 0.0 | 0.8174 | s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@13.54s); low_cross_leg_clear(0.003m); low_lr_w |
| 4 | `WFR_25` | Per-wheel friction stress | **FAIL** | 1 | 7 | N/A | 0.022 | 0.0 | 2.1056 | s0:FALL_CONFIRMED(trunk_critical_impact@6.46s); CRITICAL_SELF_COLLISION(x7: trunk_front_le |
| 5 | `RPO_13` | Repeated obstacle stress | **FAIL** | 1 | 1 | N/A | 0.043 | 0.0 | 0.1822 | s0:FALL_CONFIRMED(hard_tilt>=70deg(77.3deg)@3.58s); CRITICAL_SELF_COLLISION(x1: FR_hip_col |
| 6 | `CMD_05` | Command tracking | **FAIL** | 1 | 0 | N/A | 0.144 | 0.0 | 0.7468 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.263m) |
| 7 | `BDC_07` | Body collision | **FAIL** | 1 | 0 | N/A | 0.000 | 0.0 | 0.1268 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.270m) |
| 8 | `CMB_08` | Combined stress gauntlet | **FAIL** | 0 | 3 | N/A | 0.002 | 0.0 | 0.2613 | s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_ |
| 9 | `SLP_05` | Slopes/ramp/lateral traverse | **FAIL** | 0 | 3 | N/A | 0.001 | 0.0 | 6.2489 | s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_l |
| 10 | `HRD_08` | Hard gauntlet / XTerra judging | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 0.6636 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd);  |
| 11 | `WFR_26` | Per-wheel friction stress | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 11.7468 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=19.57m/s, mean_last_0.5s=19.09m/s after 5.0s zero-cmd) |
| 12 | `LAT_08` | Sensor latency stress | **WARN** | 0 | 0 | N/A | 0.178 | 20.0 | 1.5567 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.288m); linear_drift_diag(vy=0.101m/s, w |
| 13 | `CMP_06` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.176 | 20.0 | 1.4607 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.277m); s1:low_cross_leg_clear(0.018m);  |
| 14 | `WRP_08` | Deployment wrappers | **WARN** | 0 | 0 | N/A | 0.145 | 0.0 | 2.1071 | s0:low_lr_wheel_sep(0.263m) |
| 15 | `PSH_05` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.072 | 0.0 | 0.3857 | s0:low_lr_wheel_sep(0.297m) |
| 16 | `STA_02` | Statistics/endurance | **WARN** | 0 | 0 | N/A | 0.059 | 0.0 | 0.6493 | s200:low_lr_wheel_sep(0.291m); s201:low_lr_wheel_sep(0.290m); s202:low_lr_wheel_sep(0.292m |
| 17 | `CMP_05` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.032 | 0.0 | 2.5627 | s0:low_lr_wheel_sep(0.285m); s1:low_lr_wheel_sep(0.285m); s2:low_lr_wheel_sep(0.285m) |
| 18 | `HRD_19` | Hard gauntlet / XTerra judging | **WARN** | 0 | 0 | N/A | 0.026 | 0.0 | 0.7372 | s0:low_lr_wheel_sep(0.297m) |
| 19 | `PSH_07` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.024 | 0.0 | 0.6772 | s0:low_lr_wheel_sep(0.295m) |
| 20 | `ACT_04` | Actuator realism/sustained torque | **WARN** | 0 | 0 | N/A | 0.024 | 0.0 | 2.383 | s0:low_lr_wheel_sep(0.283m) |

## Limitations Statement
- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.
- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.
- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.

## Scenario Results
| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |
|---|---|---|---|---|---|---|---|
| `CMD_01` | A | P1 | Command tracking | zero-command hold | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.43deg, vx_rmse=0.0002, lin_drift=0.0001 |  |
| `CMD_05` | A | P1 | Command tracking | top speed flat | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.34deg, vx_rmse=0.7468, lin_drift=0.0191 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.263m) |
| `INT_01` | A | P0 | Submission integrity | TorchScript load | **PASS** | TorchScript loaded; deterministic=True, finite=True |  |
| `INT_02` | A | P0 | Submission integrity | YAML schema validation | **PASS** | deploy.yaml schema v2 valid |  |
| `INT_03` | A | P0 | Submission integrity | agent.yaml sanity checks | **PASS** | agent.yaml sanity checks passed |  |
| `INT_04` | A | P0 | Submission integrity | 360 input / 16 output shape | **PASS** | 360->16 contract valid; max_batch_diff=3.05e-04 |  |
| `INT_05` | A | P0 | Submission integrity | 60-d one-step observation contract | **PASS** | 60-d one-step obs contract exact |  |
| `INT_06` | A | P0 | Submission integrity | history layout/order/backfill | **PASS** | History layout/order/backfill/reset verified |  |
| `INT_07` | A | P0 | Submission integrity | joint order and action scales | **PASS** | Joint order and per-joint action scales match contract |  |
| `INT_08` | A | P0 | Submission integrity | joint angle/velocity limits | **PASS** | Fixed joint angle limits (MJCF) and velocity limits (YAML) verified |  |
| `INT_09` | A | P0 | Submission integrity | actuator/effort/wheel clip/policy_dt loaded from YAML | **PASS** | Actuator (xterra2026), effort, wheel clips, wheel Kd<=1.5, policy_dt=0.02 verified |  |
| `INT_10` | A | P0 | Submission integrity | privileged-observation leak check | **PASS** | No privileged observations in actor contract |  |
| `STD_01` | A | P0 | Action std/checkpoint | training mean_action_std <0.3 gate | **WARN** | Training exploration std=1.8807 (diag <0.3, src=no_log_dir); deployed deterministic repeat_diff=0.0e+00, obs_sens=19.654 | Diagnostic: PPO training exploration std=1.8807273767888546 >= 0.3 (deterministic final.pt unaffected) |
| `STD_02` | A | P0 | Action std/checkpoint | trend and duration below threshold | **WARN** | Insufficient training log history (0 pts from no_log_dir); diagnostic only | Insufficient log points for training std trend |
| `STD_03` | A | P0 | Action std/checkpoint | per-action-dimension std | **WARN** | Training per-dim std: mean=1.8807, min=0.9882, max=4.0040; deployed repeat_diff=0.0e+00 | Diagnostic: training exploration per-dim std mean=1.8807, max=4.0040 (diagnostic only) |
| `STD_04` | A | P0 | Action std/checkpoint | deterministic deployment mode | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.7286, lin_drift=0.0143 | s0:low_lr_wheel_sep(0.284m) |
| `STD_05` | A | P1 | Action std/checkpoint | stochastic diagnostic comparison | **ADVISORY** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=6.75deg, vx_rmse=0.3108, lin_drift=0.0178 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.231m) |
| `STD_06` | A | P1 | Action std/checkpoint | action clipping frequency | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.44deg, vx_rmse=2.9561, lin_drift=0.0352 | s0:low_lr_wheel_sep(0.296m) |
| `STD_07` | A | P1 | Action std/checkpoint | action-rate/discontinuity metrics | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.96deg, vx_rmse=1.4279, lin_drift=0.0381 | s0:low_lr_wheel_sep(0.326m) |
| `STD_08` | A | P1 | Action std/checkpoint | checkpoint selection beyond reward | **PASS** | Checkpoint selection provenance artifacts found: 2 |  |
| `TIM_01` | A | P0 | Timing/runtime | 10-minute 50-Hz nominal run | **PASS** | 50 Hz nominal loop (30000 steps = 600s): p99=0.084 ms, max=0.198 ms |  |
| `TIM_02` | A | P0 | Timing/runtime | cycle time <=20 ms | **PASS** | Cycle time max=0.198 ms <= 20.0 ms, misses=0 |  |
| `TIM_03` | A | P0 | Timing/runtime | p50/p95/p99/max latency | **PASS** | Latency p50=0.078 / p95=0.082 / p99=0.084 / max=0.198 ms |  |
| `TIM_04` | A | P0 | Timing/runtime | cold-start and warm-up timing | **PASS** | Cold start first=2.571 ms (max=2.718 ms) vs warm p50=0.078 ms |  |
| `TIM_05` | A | P0 | Timing/runtime | CPU inference path (if supported) | **PASS** | Single-thread CPU inference p50=0.078 ms, p99=0.084 ms, max=0.198 ms |  |
| `TIM_06` | A | P1 | Timing/runtime | GPU/runtime path parity | **PASS** | CPU vs GPU parity max_abs=4.88e-04 (tol 2e-03), max_rel=9.59e-04 (tol 2e-03), rollout_match=True, GPU p99=0.447 ms |  |
| `TIM_07` | A | P2 | Timing/runtime | 30-minute memory/resource soak | **PASS** | Soak 90000 ticks (30.0 min sim): RSS delta=+0.0 MB, p99=0.086 ms, max=0.186 ms |  |
| `TIM_08` | A | P1 | Timing/runtime | single missed cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.79deg, vx_rmse=0.3788, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.277m) |
| `TIM_09` | A | P1 | Timing/runtime | consecutive missed-cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.79deg, vx_rmse=0.3774, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.277m) |
| `TIM_10` | A | P1 | Timing/runtime | jitter and reset-state tests | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.76deg, vx_rmse=0.3775, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.278m); s1:low_lr_wheel_sep(0.277m) |
| `CMD_02` | B | P1 | Command tracking | very-low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.52deg, vx_rmse=0.1286, lin_drift=0.0019 |  |
| `CMD_03` | B | P1 | Command tracking | low forward | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.33deg, vx_rmse=0.0088, lin_drift=0.0078 | s0:low_lr_wheel_sep(0.323m) |
| `CMD_04` | B | P1 | Command tracking | mid forward | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3477, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.287m) |
| `CMD_06` | B | P1 | Command tracking | ramp 0-to-top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.14deg, vx_rmse=2.6296, lin_drift=0.0027 | s0:low_lr_wheel_sep(0.289m) |
| `CMD_07` | B | P1 | Command tracking | step low-to-high | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.19deg, vx_rmse=3.5269, lin_drift=0.0018 | s0:low_lr_wheel_sep(0.289m) |
| `CMD_08` | B | P1 | Command tracking | step high-to-zero | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.62deg, vx_rmse=0.0127, lin_drift=0.0046 |  |
| `CMD_09` | B | P1 | Command tracking | short top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.69deg, vx_rmse=2.6845, lin_drift=0.0059 | s0:low_lr_wheel_sep(0.285m) |
| `CMD_10` | B | P1 | Command tracking | long top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=2.383, lin_drift=0.0141 | s0:low_lr_wheel_sep(0.283m) |
| `CMD_11` | B | P1 | Command tracking | repeated accel/decel | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.48deg, vx_rmse=2.6367, lin_drift=0.0011 |  |
| `CMD_12` | B | P1 | Command tracking | command clamp boundary tests | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.05deg, vx_rmse=3.6351, lin_drift=0.0094 | s0:low_lr_wheel_sep(0.229m) |
| `REV_01` | B | P1 | Reverse/lateral | low reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.66deg, vx_rmse=0.0672, lin_drift=0.0156 |  |
| `REV_02` | B | P1 | Reverse/lateral | mid reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.39deg, vx_rmse=0.0887, lin_drift=0.0084 |  |
| `REV_03` | B | P1 | Reverse/lateral | reverse acceleration | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.45deg, vx_rmse=0.0896, lin_drift=0.0083 |  |
| `REV_04` | B | P1 | Reverse/lateral | reverse-to-forward | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.75deg, vx_rmse=0.0257, lin_drift=0.0146 | s0:low_lr_wheel_sep(0.293m) |
| `REV_05` | B | P1 | Reverse/lateral | forward-to-reverse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.52deg, vx_rmse=0.0291, lin_drift=0.002 | s0:low_lr_wheel_sep(0.328m) |
| `REV_06` | B | P1 | Reverse/lateral | pure lateral low | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.65deg, vx_rmse=0.0542 |  |
| `REV_07` | B | P1 | Reverse/lateral | pure lateral medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.58deg, vx_rmse=0.0567 | s0:low_lr_wheel_sep(0.310m) |
| `REV_08` | B | P1 | Reverse/lateral | lateral accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.03deg, vx_rmse=0.0502 | s0:low_lr_wheel_sep(0.296m) |
| `REV_09` | B | P1 | Reverse/lateral | forward+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.29deg, vx_rmse=0.0571 | s0:low_lr_wheel_sep(0.320m) |
| `REV_10` | B | P1 | Reverse/lateral | reverse+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.66deg, vx_rmse=0.104 | s0:low_lr_wheel_sep(0.313m) |
| `TRN_01` | B | P1 | Command transitions | small steps | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.19deg, vx_rmse=0.1551, lin_drift=0.0104 | s0:low_lr_wheel_sep(0.289m) |
| `TRN_02` | B | P1 | Command transitions | large in-range steps | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=2.5014, lin_drift=0.0004 |  |
| `TRN_03` | B | P1 | Command transitions | slow ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.37deg, vx_rmse=0.8065, lin_drift=0.0155 | s0:low_lr_wheel_sep(0.300m) |
| `TRN_04` | B | P1 | Command transitions | fast ramp | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.51deg, vx_rmse=2.9129, lin_drift=0.0015 |  |
| `TRN_05` | B | P1 | Command transitions | abrupt cancel | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.62deg, vx_rmse=0.0135, lin_drift=0.0048 |  |
| `TRN_06` | B | P1 | Command transitions | brief command dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.6932, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.284m) |
| `TRN_07` | B | P1 | Command transitions | extended dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=2.1619, lin_drift=0.0026 | s0:low_lr_wheel_sep(0.284m) |
| `TRN_08` | B | P1 | Command transitions | recovery after dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.31deg, vx_rmse=2.9474 | s0:low_lr_wheel_sep(0.284m) |
| `TRN_09` | B | P1 | Command transitions | random bounded command schedule | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.44deg, vx_rmse=1.6339 | s0:low_lr_wheel_sep(0.243m); s1:low_lr_wheel_sep(0.268m); s2:low_lr_wheel_sep(0.291m) |
| `TRN_10` | B | P1 | Command transitions | high-speed transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.74deg, vx_rmse=3.4088, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.284m) |
| `WRP_01` | B | P1 | Deployment wrappers | exact wrappers enabled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.04deg, vx_rmse=3.279, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.282m) |
| `WRP_02` | B | P1 | Deployment wrappers | raw actor diagnostic only | **ADVISORY** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.04deg, vx_rmse=3.279, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.282m) |
| `WRP_03` | B | P1 | Deployment wrappers | lower command clamp | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.93deg, vx_rmse=1.911, lin_drift=0.0092 |  |
| `WRP_04` | B | P1 | Deployment wrappers | upper command clamp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.6deg, vx_rmse=5.5585, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.285m) |
| `WRP_05` | B | P1 | Deployment wrappers | yaw/lat-acc envelope edge | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.75deg, vx_rmse=6.83 | s0:low_lr_wheel_sep(0.310m) |
| `WRP_06` | B | P1 | Deployment wrappers | roll-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.7deg, vx_rmse=0.8321, lin_drift=0.0133 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=21.7deg); low_lr_wheel_sep(0.283m) |
| `WRP_07` | B | P1 | Deployment wrappers | pitch-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.16deg, vx_rmse=0.7441, lin_drift=0.023 | s0:low_lr_wheel_sep(0.283m) |
| `WRP_08` | B | P1 | Deployment wrappers | top-speed cap behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.68deg, vx_rmse=2.1071, lin_drift=0.0124 | s0:low_lr_wheel_sep(0.263m) |
| `WRP_09` | B | P1 | Deployment wrappers | hold/release ramp behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.24deg, vx_rmse=1.0582, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.311m) |
| `WRP_10` | B | P1 | Deployment wrappers | reset/retrigger logic | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.95deg, vx_rmse=0.818, lin_drift=0.0228 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=20.4deg); low_lr_wheel_sep(0.283m) |
| `YAW_01` | B | P1 | Yaw/turning | pure yaw low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.68deg, vx_rmse=0.0291 | s0:low_lr_wheel_sep(0.332m) |
| `YAW_02` | B | P1 | Yaw/turning | pure yaw medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.11deg, vx_rmse=0.0269 |  |
| `YAW_03` | B | P1 | Yaw/turning | yaw at top-speed envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.47deg, vx_rmse=2.9322 | s0:low_lr_wheel_sep(0.283m) |
| `YAW_04` | B | P1 | Yaw/turning | left turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.87deg, vx_rmse=0.0309 | s0:low_lr_wheel_sep(0.292m) |
| `YAW_05` | B | P1 | Yaw/turning | right turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.79deg, vx_rmse=0.0309 | s0:low_lr_wheel_sep(0.293m) |
| `YAW_06` | B | P1 | Yaw/turning | left/right symmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.0309, pitch=5.87deg) vs mod falls=0/1 (vx_rmse=0.0309, pitch=5.79deg) | base_s0:low_lr_wheel_sep(0.292m); mod_s0:low_lr_wheel_sep(0.293m) |
| `YAW_07` | B | P1 | Yaw/turning | forward+yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.62deg, vx_rmse=0.0624 | s0:low_lr_wheel_sep(0.300m) |
| `YAW_08` | B | P1 | Yaw/turning | reverse+yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.94deg, vx_rmse=0.0325 | s0:low_lr_wheel_sep(0.325m) |
| `YAW_09` | B | P1 | Yaw/turning | forward+lateral+yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.03deg, vx_rmse=0.1075 | s0:low_lr_wheel_sep(0.309m) |
| `YAW_10` | B | P1 | Yaw/turning | yaw reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.04deg, vx_rmse=0.0575 | s0:low_lr_wheel_sep(0.321m) |
| `YAW_11` | B | P1 | Yaw/turning | alternating yaw commands | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.4deg, vx_rmse=0.0863 | s0:low_lr_wheel_sep(0.309m) |
| `YAW_12` | B | P1 | Yaw/turning | constant-radius circles both directions | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.0247, pitch=5.79deg) vs mod falls=0/1 (vx_rmse=0.0271, pitch=5.71deg) | base_s0:low_lr_wheel_sep(0.297m); mod_s0:low_lr_wheel_sep(0.297m) |
| `BDC_01` | C | P1 | Body collision | front body overhead bounce clearance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3526, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.287m) |
| `BDC_02` | C | P1 | Body collision | rear body clearance during reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.9deg, vx_rmse=0.0097, lin_drift=0.005 |  |
| `BDC_03` | C | P1 | Body collision | left/right side body clearance in narrow corridor | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1055, lin_drift=0.0178 | s0:low_lr_wheel_sep(0.293m) |
| `BDC_04` | C | P1 | Body collision | right-side body offset barrier | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.0866, lin_drift=0.0107 | s0:low_lr_wheel_sep(0.293m) |
| `BDC_05` | C | P1 | Body collision | underside collision over narrow center ridge | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.0866, lin_drift=0.0107 | s0:low_lr_wheel_sep(0.293m) |
| `DST_01` | C | P1 | Disturbances | small lateral impulse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.0781, lin_drift=0.0177 | s0:low_lr_wheel_sep(0.306m) |
| `DST_02` | C | P1 | Disturbances | medium lateral impulse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.078, lin_drift=0.0209 | s0:low_lr_wheel_sep(0.306m) |
| `DST_03` | C | P1 | Disturbances | large lateral impulse within envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.3666, lin_drift=0.0129 | s0:low_lr_wheel_sep(0.298m) |
| `DST_04` | C | P1 | Disturbances | forward/back impulse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.78deg, vx_rmse=0.149, lin_drift=0.0097 | s0:low_lr_wheel_sep(0.306m) |
| `DST_05` | C | P1 | Disturbances | off-center lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.39, lin_drift=0.0163 | s0:low_lr_wheel_sep(0.298m) |
| `DST_06` | C | P1 | Disturbances | off-center longitudinal push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.4204, lin_drift=0.0183 | s0:low_lr_wheel_sep(0.298m) |
| `DST_07` | C | P1 | Disturbances | vertical impulse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.24deg, vx_rmse=0.077, lin_drift=0.0281 | s0:low_lr_wheel_sep(0.306m) |
| `DST_08` | C | P1 | Disturbances | leg disturbance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.0834, lin_drift=0.0399 | s0:low_lr_wheel_sep(0.306m) |
| `DST_09` | C | P1 | Disturbances | wheel disturbance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.3759, lin_drift=0.0082 | s0:low_lr_wheel_sep(0.298m) |
| `DST_10` | C | P1 | Disturbances | sustained lateral force | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.0941, lin_drift=0.0613 | s0:low_lr_wheel_sep(0.293m) |
| `DST_11` | C | P1 | Disturbances | sustained longitudinal force | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.27deg, vx_rmse=0.1521, lin_drift=0.0077 | s0:low_lr_wheel_sep(0.293m) |
| `DST_12` | C | P1 | Disturbances | push during top speed/ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.34deg, vx_rmse=3.4779, lin_drift=0.0285 | s0:low_lr_wheel_sep(0.298m) |
| `FRC_01` | C | P1 | Friction/traction | high uniform friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.84deg, vx_rmse=0.7174, lin_drift=0.011 | s0:low_lr_wheel_sep(0.281m) |
| `FRC_02` | C | P1 | Friction/traction | nominal friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.7286, lin_drift=0.0143 | s0:low_lr_wheel_sep(0.284m) |
| `FRC_03` | C | P1 | Friction/traction | low friction low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.03deg, vx_rmse=0.0402, lin_drift=0.0087 |  |
| `FRC_04` | C | P1 | Friction/traction | low friction medium speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.04deg, vx_rmse=0.2623, lin_drift=0.0048 | s0:low_lr_wheel_sep(0.335m) |
| `FRC_05` | C | P1 | Friction/traction | low friction high speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.28deg, vx_rmse=0.6056, lin_drift=0.0232 | s0:low_lr_wheel_sep(0.296m) |
| `FRC_06` | C | P1 | Friction/traction | left-right asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.44deg, vx_rmse=0.2803, lin_drift=0.1269 | s0:low_lr_wheel_sep(0.319m); linear_drift_diag(vy=0.127m/s, wz=0.060rad/s, lat=2.74m) |
| `FRC_07` | C | P1 | Friction/traction | front-rear asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.26deg, vx_rmse=0.4062, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.287m) |
| `FRC_08` | C | P1 | Friction/traction | single-wheel low friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.68deg, vx_rmse=0.3932, lin_drift=0.0421 | s0:low_lr_wheel_sep(0.289m) |
| `FRC_09` | C | P1 | Friction/traction | diagonal pair low friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.03deg, vx_rmse=0.2766, lin_drift=0.0587 | s0:low_lr_wheel_sep(0.328m) |
| `FRC_10` | C | P1 | Friction/traction | two adjacent low-friction wheels | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.2deg, vx_rmse=0.4003, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.289m) |
| `FRC_11` | C | P1 | Friction/traction | sudden friction transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.73deg, vx_rmse=0.6856, lin_drift=0.0235 | s0:low_lr_wheel_sep(0.282m) |
| `FRC_12` | C | P1 | Friction/traction | transition during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.09deg, vx_rmse=0.4347 | s0:low_lr_wheel_sep(0.289m) |
| `FTR_01` | C | P1 | Foot collision and tripping | front-left foot/wheel obstacle impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.0991, lin_drift=0.0159 | s0:low_lr_wheel_sep(0.293m) |
| `FTR_02` | C | P1 | Foot collision and tripping | front-right foot/wheel obstacle impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.099, lin_drift=0.0017 | s0:low_lr_wheel_sep(0.293m) |
| `FTR_03` | C | P1 | Foot collision and tripping | rear-left foot/phase-shifted impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1499, lin_drift=0.0004 | s0:low_lr_wheel_sep(0.293m) |
| `FTR_04` | C | P1 | Foot collision and tripping | rear-right foot/phase-shifted impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1522, lin_drift=0.0183 | s0:low_lr_wheel_sep(0.293m) |
| `FTR_05` | C | P1 | Foot collision and tripping | foot landing on obstacle edge | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1537, lin_drift=0.0095 | s0:low_lr_wheel_sep(0.293m) |
| `FTR_06` | C | P1 | Foot collision and tripping | foot landing beside raised block | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.0917, lin_drift=0.0159 | s0:low_lr_wheel_sep(0.293m) |
| `FTR_07` | C | P1 | Foot collision and tripping | foot entering shallow depression | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.07deg, vx_rmse=0.1741, lin_drift=0.006 | s0:low_lr_wheel_sep(0.299m) |
| `FTR_08` | C | P1 | Foot collision and tripping | foot catching vertical obstacle face | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.97deg, vx_rmse=0.0925, lin_drift=0.0138 | s0:low_lr_wheel_sep(0.303m) |
| `OBS_01` | C | P1 | Obstacle collision avoidance | single low obstacle (5cm) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.87deg, vx_rmse=0.1211, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.293m) |
| `OBS_02` | C | P0 | Obstacle collision avoidance | single tall obstacle (12cm) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.16deg, vx_rmse=0.2299, lin_drift=0.0073 | s0:low_lr_wheel_sep(0.293m) |
| `OBS_03` | C | P1 | Obstacle collision avoidance | wide obstacle (9cm x 6m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3164, lin_drift=0.0097 | s0:low_lr_wheel_sep(0.287m) |
| `OBS_04` | C | P1 | Obstacle collision avoidance | narrow passage gap (0.75m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.84deg, vx_rmse=0.0242, lin_drift=0.0189 | s0:low_lr_wheel_sep(0.303m) |
| `OBS_05` | C | P0 | Obstacle collision avoidance | two obstacles with tight narrow gap (0.55m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.06deg, vx_rmse=0.1504, lin_drift=0.0236 | s0:low_cross_leg_clear(0.017m); low_lr_wheel_sep(0.303m) |
| `OBS_06` | C | P1 | Obstacle collision avoidance | staggered obstacles slalom | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1828, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.293m) |
| `OBS_07` | C | P1 | Obstacle collision avoidance | random obstacle placements | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=7.77deg, vx_rmse=0.171, lin_drift=0.0129 | s0:low_lr_wheel_sep(0.293m); s1:low_lr_wheel_sep(0.293m); s2:low_lr_wheel_sep(0.293m) |
| `OBS_08` | C | P1 | Obstacle collision avoidance | left-side obstacle (10cm) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.173, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.293m) |
| `OBS_09` | C | P1 | Obstacle collision avoidance | right-side obstacle (10cm) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.2091, lin_drift=0.0072 | s0:low_lr_wheel_sep(0.293m) |
| `OBS_10` | C | P1 | Obstacle collision avoidance | obstacle during turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.9deg, vx_rmse=0.0271 | s0:low_lr_wheel_sep(0.296m) |
| `PLD_01` | C | P1 | Payload/CG | nominal unloaded | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.7503, lin_drift=0.0098 | s0:low_lr_wheel_sep(0.279m) |
| `PLD_02` | C | P1 | Payload/CG | centered payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.06deg, vx_rmse=0.7264, lin_drift=0.0103 | s0:low_lr_wheel_sep(0.298m) |
| `PLD_03` | C | P1 | Payload/CG | minimum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.27deg, vx_rmse=0.7504, lin_drift=0.0069 | s0:low_lr_wheel_sep(0.280m) |
| `PLD_04` | C | P1 | Payload/CG | maximum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.07deg, vx_rmse=0.7895, lin_drift=0.0091 | s0:low_lr_wheel_sep(0.291m) |
| `PLD_05` | C | P1 | Payload/CG | front CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.22deg, vx_rmse=0.7619, lin_drift=0.0047 | s0:low_lr_wheel_sep(0.300m) |
| `PLD_06` | C | P1 | Payload/CG | rear CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.88deg, vx_rmse=0.6643, lin_drift=0.0095 | s0:low_lr_wheel_sep(0.297m) |
| `PLD_07` | C | P1 | Payload/CG | left CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.03deg, vx_rmse=0.634, lin_drift=0.0484 | s0:low_lr_wheel_sep(0.302m) |
| `PLD_08` | C | P1 | Payload/CG | right CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.94deg, vx_rmse=0.6311, lin_drift=0.0421 | s0:low_lr_wheel_sep(0.301m) |
| `PLD_09` | C | P1 | Payload/CG | diagonal CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.08deg, vx_rmse=0.6813, lin_drift=0.0516 | s0:low_lr_wheel_sep(0.303m) |
| `PLD_10` | C | P1 | Payload/CG | high vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.25deg, vx_rmse=0.7292, lin_drift=0.0114 | s0:low_lr_wheel_sep(0.299m) |
| `PLD_11` | C | P1 | Payload/CG | low vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.95deg, vx_rmse=0.7153, lin_drift=0.0161 | s0:low_lr_wheel_sep(0.297m) |
| `PLD_12` | C | P1 | Payload/CG | max payload+offset CG+top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.33deg, vx_rmse=2.892, lin_drift=0.042 | s0:low_lr_wheel_sep(0.294m) |
| `PSH_01` | C | P1 | Push-induced falls | forward push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.4771, lin_drift=0.0053 | s0:low_lr_wheel_sep(0.298m) |
| `PSH_02` | C | P1 | Push-induced falls | backward push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.3943, lin_drift=0.0173 | s0:low_lr_wheel_sep(0.298m) |
| `PSH_03` | C | P0 | Push-induced falls | left push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.11deg, vx_rmse=0.3665, lin_drift=0.0299 | s0:low_lr_wheel_sep(0.294m) |
| `PSH_04` | C | P0 | Push-induced falls | right push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.11deg, vx_rmse=0.3706, lin_drift=0.0356 | s0:low_lr_wheel_sep(0.306m) |
| `RPO_01` | C | P1 | Repeated obstacle stress | single 10cm oblique approach obstacle (20 deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.1463, lin_drift=0.0355 | s0:low_lr_wheel_sep(0.306m) |
| `RPO_02` | C | P0 | Repeated obstacle stress | two consecutive 10cm obstacles (0.10m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1633, lin_drift=0.009 | s0:low_lr_wheel_sep(0.293m) |
| `RPO_03` | C | P0 | Repeated obstacle stress | three consecutive 10cm obstacles (0.20m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.57deg, vx_rmse=0.2096, lin_drift=0.0432 | s0:low_lr_wheel_sep(0.306m) |
| `RPO_04` | C | P0 | Repeated obstacle stress | five consecutive 10cm obstacles (0.30m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.32deg, vx_rmse=0.5244, lin_drift=0.0195 | s0:low_lr_wheel_sep(0.298m) |
| `TER_01` | C | P2 | Terrain/obstacles | flat baseline | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3477, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.287m) |
| `TER_02` | C | P2 | Terrain/obstacles | small roughness | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3427, lin_drift=0.0049 | s0:low_lr_wheel_sep(0.287m) |
| `TER_03` | C | P2 | Terrain/obstacles | maximum training roughness | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.2deg, vx_rmse=0.0938, lin_drift=0.023 | s0:low_lr_wheel_sep(0.306m) |
| `TER_04` | C | P2 | Terrain/obstacles | roughness low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.33deg, vx_rmse=0.0199, lin_drift=0.0132 | s0:low_lr_wheel_sep(0.323m) |
| `TER_05` | C | P2 | Terrain/obstacles | roughness medium speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3427, lin_drift=0.0049 | s0:low_lr_wheel_sep(0.287m) |
| `TER_06` | C | P2 | Terrain/obstacles | roughness high speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.07deg, vx_rmse=0.7316, lin_drift=0.0129 | s0:low_lr_wheel_sep(0.297m) |
| `TER_07` | C | P2 | Terrain/obstacles | small isolated obstacle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.86deg, vx_rmse=0.1085, lin_drift=0.0102 | s0:low_lr_wheel_sep(0.293m) |
| `TER_08` | C | P2 | Terrain/obstacles | lower obstacle bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.01deg, vx_rmse=0.1157, lin_drift=0.0108 | s0:low_lr_wheel_sep(0.293m) |
| `TER_09` | C | P2 | Terrain/obstacles | upper obstacle bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1711, lin_drift=0.0032 | s0:low_lr_wheel_sep(0.293m) |
| `TER_10` | C | P2 | Terrain/obstacles | oblique obstacle approach | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.42deg, vx_rmse=0.1034, lin_drift=0.0028 | s0:low_lr_wheel_sep(0.293m) |
| `TER_11` | C | P2 | Terrain/obstacles | obstacle during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.94deg, vx_rmse=0.0581 | s0:low_lr_wheel_sep(0.295m) |
| `TER_12` | C | P2 | Terrain/obstacles | repeated uneven contacts | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.32deg, vx_rmse=0.1492, lin_drift=0.0049 | s0:low_lr_wheel_sep(0.298m) |
| `WFR_01` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.15 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.45deg, vx_rmse=0.5749, lin_drift=0.0117 | s0:low_lr_wheel_sep(0.321m); s1:low_lr_wheel_sep(0.321m) |
| `WFR_02` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.25 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.41deg, vx_rmse=0.3447, lin_drift=0.0052 | s0:low_lr_wheel_sep(0.304m); s1:low_lr_wheel_sep(0.304m) |
| `WFR_03` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.40 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.34deg, vx_rmse=0.3599, lin_drift=0.002 | s0:low_lr_wheel_sep(0.303m); s1:low_lr_wheel_sep(0.303m) |
| `WFR_04` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.70 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.72deg, vx_rmse=0.3782, lin_drift=0.0034 | s0:low_lr_wheel_sep(0.291m); s1:low_lr_wheel_sep(0.291m) |
| `WFR_05` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.00 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.85deg, vx_rmse=0.3854, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.268m); s1:low_lr_wheel_sep(0.268m) |
| `WFR_06` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.30 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.83deg, vx_rmse=0.3819, lin_drift=0.0023 | s0:low_lr_wheel_sep(0.263m); s1:low_lr_wheel_sep(0.263m) |
| `WFR_07` | C | P0 | Per-wheel friction stress | FL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=0.4056, lin_drift=0.0418 | s0:low_lr_wheel_sep(0.279m) |
| `WFR_08` | C | P0 | Per-wheel friction stress | FR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.46deg, vx_rmse=0.4081, lin_drift=0.0361 | s0:low_lr_wheel_sep(0.279m) |
| `WFR_09` | C | P0 | Per-wheel friction stress | RL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.37deg, vx_rmse=0.302, lin_drift=0.0494 | s0:low_lr_wheel_sep(0.297m) |
| `WFR_10` | C | P0 | Per-wheel friction stress | RR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.27deg, vx_rmse=0.3099, lin_drift=0.0406 | s0:low_lr_wheel_sep(0.296m) |
| `WFR_11` | C | P0 | Per-wheel friction stress | both left wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.68deg, vx_rmse=0.3112, lin_drift=0.0955 | s0:low_lr_wheel_sep(0.290m) |
| `WFR_12` | C | P0 | Per-wheel friction stress | both right wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.58deg, vx_rmse=0.3221, lin_drift=0.0838 | s0:low_lr_wheel_sep(0.284m) |
| `WFR_13` | C | P0 | Per-wheel friction stress | both front wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.26deg, vx_rmse=0.4344, lin_drift=0.0032 | s0:low_lr_wheel_sep(0.280m) |
| `WFR_14` | C | P0 | Per-wheel friction stress | both rear wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.9deg, vx_rmse=0.2413, lin_drift=0.0094 | s0:low_lr_wheel_sep(0.303m) |
| `WFR_15` | C | P0 | Per-wheel friction stress | diagonally opposite wheels low friction (FL,RR=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.75deg, vx_rmse=0.324, lin_drift=0.0101 | s0:low_lr_wheel_sep(0.299m) |
| `WFR_16` | C | P1 | Per-wheel friction stress | three wheels high (1.20) and one wheel low (RL=0.18) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.62deg, vx_rmse=0.2924, lin_drift=0.0578 | s0:low_lr_wheel_sep(0.298m) |
| `WFR_17` | C | P0 | Per-wheel friction stress | random independent friction across all four wheels | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.17deg, vx_rmse=0.3919, lin_drift=0.013 | s0:low_lr_wheel_sep(0.266m); s1:low_lr_wheel_sep(0.279m); s2:low_lr_wheel_sep(0.293m) |
| `WFR_18` | C | P0 | Per-wheel friction stress | one wheel (FL) suddenly losing traction at t=2.5s | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.79deg, vx_rmse=0.4121, lin_drift=0.0511 | s0:low_lr_wheel_sep(0.277m) |
| `WFR_19` | C | P1 | Per-wheel friction stress | one wheel (FR) gradually losing traction (t=2.0..5.0s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.79deg, vx_rmse=0.4016, lin_drift=0.031 | s0:low_lr_wheel_sep(0.277m) |
| `WFR_20` | C | P1 | Per-wheel friction stress | one wheel (RL) recovering traction (t=2.0..4.5s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.79deg, vx_rmse=0.3433, lin_drift=0.0236 | s0:low_lr_wheel_sep(0.277m) |
| `WFR_21` | C | P0 | Per-wheel friction stress | wheel transitioning between two terrain surfaces (x=2.5m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.39deg, vx_rmse=0.1103, lin_drift=0.0103 | s0:low_lr_wheel_sep(0.282m) |
| `WFR_22` | C | P1 | Per-wheel friction stress | front wheels on low-mu surface and rear on high-mu surface | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.0318, lin_drift=0.0101 | s0:low_lr_wheel_sep(0.298m) |
| `WFR_23` | C | P1 | Per-wheel friction stress | left and right wheels on surfaces with different friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1206, lin_drift=0.0221 |  |
| `RMP_01` | D | P1 | Ramp all-directional stress | 0-deg flat multi-axis baseline sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.7562, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.229m) |
| `RMP_02` | D | P1 | Ramp all-directional stress | 5-deg uphill vs downhill forward/backward | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.7265, pitch=4.37deg) vs mod falls=0/1 (vx_rmse=0.8513, pitch=9.08deg) |  |
| `RMP_03` | D | P1 | Ramp all-directional stress | 10-deg uphill vs downhill reverse (-1.5 m/s) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1488, pitch=5.3deg) vs mod falls=0/1 (vx_rmse=0.2298, pitch=1.93deg) |  |
| `RMP_04` | D | P1 | Ramp all-directional stress | 15-deg uphill vs downhill stationary hold (12kg corner CG) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1562, pitch=2.28deg) vs mod falls=0/1 (vx_rmse=0.1591, pitch=2.94deg) |  |
| `RMP_05` | D | P1 | Ramp all-directional stress | 20-deg uphill slow-max-reverse sweep | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.19deg, vx_rmse=4.232, lin_drift=0.0323 | s0:low_lr_wheel_sep(0.308m) |
| `RMP_06` | D | P0 | Ramp all-directional stress | 20-deg downhill reverse (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.61deg, vx_rmse=0.482, lin_drift=0.0038 |  |
| `RMP_10` | D | P1 | Ramp all-directional stress | 20-deg cross-slope pure lateral both directions | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1717, pitch=4.8deg) vs mod falls=0/1 (vx_rmse=0.0894, pitch=2.74deg) | mod_s0:low_lr_wheel_sep(0.293m) |
| `RMP_13` | D | P1 | Ramp all-directional stress | 20-deg uphill vs downhill forward + lateral | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2658, pitch=12.06deg) vs mod falls=0/1 (vx_rmse=0.0659, pitch=18.27deg) | base_s0:low_lr_wheel_sep(0.251m); mod_s0:low_lr_wheel_sep(0.271m) |
| `RMP_18` | D | P0 | Ramp all-directional stress | 3D ramp flat->25deg up->plateau->25deg down->flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.75deg, vx_rmse=1.4332, lin_drift=0.0162 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.6deg); low_cross_leg_clear(0.012m); low_lr_wheel_sep(0.275m) |
| `RMP_21` | D | P1 | Ramp all-directional stress | multi-inclination ramp transition (10deg -> 25deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.19deg, vx_rmse=0.4913, lin_drift=0.0011 | s0:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.277m) |
| `SLP_01` | D | P1 | Slopes/ramp/lateral traverse | low uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.82deg, vx_rmse=0.4198, lin_drift=0.0036 | s0:low_lr_wheel_sep(0.320m) |
| `SLP_02` | D | P1 | Slopes/ramp/lateral traverse | medium uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.61deg, vx_rmse=0.3839, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.323m) |
| `SLP_03` | D | P1 | Slopes/ramp/lateral traverse | steep uphill low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.23deg, vx_rmse=0.1105, lin_drift=0.028 | s0:low_lr_wheel_sep(0.336m) |
| `SLP_04` | D | P1 | Slopes/ramp/lateral traverse | steep uphill medium speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.19deg, vx_rmse=2.0225, lin_drift=0.0245 | s0:low_lr_wheel_sep(0.331m) |
| `SLP_05` | D | P0 | Slopes/ramp/lateral traverse | steep ramp top-speed known-fall reproduction | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=11.88deg, vx_rmse=6.2489, lin_drift=0.0037 | s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); s1:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m) |
| `SLP_06` | D | P0 | Slopes/ramp/lateral traverse | same ramp with tip-control enabled | **FAIL** | seeds=3, falls=3/3 (CI [0.44,1.00]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=24.31deg, vx_rmse=4.9632, lin_drift=0.0247 | s0:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m); s1:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m); s2:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m) |
| `SLP_07` | D | P1 | Slopes/ramp/lateral traverse | ramp entry transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.48deg, vx_rmse=1.208, lin_drift=0.0048 | s0:low_lr_wheel_sep(0.287m) |
| `SLP_08` | D | P1 | Slopes/ramp/lateral traverse | crest transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.99deg, vx_rmse=0.5978, lin_drift=0.006 | s0:low_lr_wheel_sep(0.287m) |
| `SLP_09` | D | P1 | Slopes/ramp/lateral traverse | ramp exit transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.23deg, vx_rmse=0.1504, lin_drift=0.0039 | s0:low_lr_wheel_sep(0.293m) |
| `SLP_10` | D | P1 | Slopes/ramp/lateral traverse | low downhill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.3deg, vx_rmse=0.1464, lin_drift=0.0116 | s0:low_lr_wheel_sep(0.312m) |
| `SLP_11` | D | P1 | Slopes/ramp/lateral traverse | medium downhill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.56deg, vx_rmse=0.1014, lin_drift=0.0318 | s0:low_lr_wheel_sep(0.322m) |
| `SLP_12` | D | P1 | Slopes/ramp/lateral traverse | steep downhill controlled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.91deg, vx_rmse=0.1121, lin_drift=0.0384 | s0:low_lr_wheel_sep(0.293m) |
| `SLP_13` | D | P1 | Slopes/ramp/lateral traverse | downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.63deg, vx_rmse=0.2614, lin_drift=0.2607 | s0:low_lr_wheel_sep(0.306m); braking_slow_settling(vx_end=0.26m/s, mean_last_0.5s=0.26m/s) |
| `SLP_14` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse left-to-right | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.68deg, vx_rmse=0.0442, lin_drift=0.1198 |  |
| `SLP_15` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse right-to-left | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.62deg, vx_rmse=0.1064, lin_drift=0.1355 |  |
| `SLP_16` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse with forward motion+yaw | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.59deg, vx_rmse=0.2545 |  |
| `TIP_01` | D | P1 | Tip control/recovery | pitch perturbation low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.33deg, vx_rmse=0.0135, lin_drift=0.0075 | s0:low_lr_wheel_sep(0.323m) |
| `TIP_02` | D | P1 | Tip control/recovery | pitch perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3539, lin_drift=0.0006 | s0:low_lr_wheel_sep(0.287m) |
| `TIP_03` | D | P1 | Tip control/recovery | roll perturbation low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.33deg, vx_rmse=0.0081, lin_drift=0.01 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.1deg); low_lr_wheel_sep(0.323m) |
| `TIP_04` | D | P1 | Tip control/recovery | roll perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3347, lin_drift=0.007 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.5deg); low_lr_wheel_sep(0.287m) |
| `TIP_05` | D | P1 | Tip control/recovery | combined pitch+roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.376, lin_drift=0.0109 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.6deg); low_lr_wheel_sep(0.298m) |
| `TIP_06` | D | P1 | Tip control/recovery | top-speed pitch perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.83deg, vx_rmse=2.7251, lin_drift=0.0114 | s0:low_lr_wheel_sep(0.283m) |
| `TIP_07` | D | P1 | Tip control/recovery | top-speed roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=2.7952, lin_drift=0.0264 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.9deg); low_lr_wheel_sep(0.283m) |
| `TIP_08` | D | P0 | Tip control/recovery | known ramp fall paired baseline/modified | **FAIL** | paired n=3: base falls=0/3 (vx_rmse=6.2489, pitch=11.88deg) vs mod falls=3/3 (vx_rmse=4.9632, pitch=24.31deg) | base_s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); base_s1:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); base_s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=774N); low_cross_leg_clear(-0.002m); low_lr_wheel_sep(0.296m); mod_s0:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m); mod_s1:UNRECOVERABLE_INSTABILITY; CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=1003N); low_cross_leg_clear(-0.007m); low_lr_wheel_sep(0.293m) |
| `TIP_09` | D | P1 | Tip control/recovery | near-tip safe-state recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.68deg, vx_rmse=0.8664, lin_drift=0.0536 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.0deg); low_lr_wheel_sep(0.293m) |
| `TIP_10` | D | P1 | Tip control/recovery | activation threshold sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.8876, pitch=10.69deg) vs mod falls=0/1 (vx_rmse=0.611, pitch=10.58deg) | base_s0:low_lr_wheel_sep(0.294m); mod_s0:low_lr_wheel_sep(0.294m) |
| `TIP_11` | D | P1 | Tip control/recovery | hysteresis/release test | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.77deg, vx_rmse=0.8972, lin_drift=0.012 | s0:low_lr_wheel_sep(0.282m) |
| `TIP_12` | D | P1 | Tip control/recovery | interaction with governor/history | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.28deg, vx_rmse=2.9653, lin_drift=0.641 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.9deg); low_lr_wheel_sep(0.283m) |
| `ACT_01` | E | P0 | Actuator realism/sustained torque | official torque-speed curve validation | **PASS** | Official xterra2026 curve validated (hip 0-spd=38.71 Nm, knee=77.42 Nm, flipped braking verified) |  |
| `ACT_02` | E | P0 | Actuator realism/sustained torque | brief peak torque demand | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.99deg, vx_rmse=3.3859, lin_drift=0.0042 |  |
| `ACT_03` | E | P0 | Actuator realism/sustained torque | continuous demand below peak | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3509, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.287m) |
| `ACT_04` | E | P0 | Actuator realism/sustained torque | long high-knee demand | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=2.383, lin_drift=0.0141 | s0:low_lr_wheel_sep(0.283m) |
| `ACT_05` | E | P0 | Actuator realism/sustained torque | thermal-risk proxy/continuous-limit exceedance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.47deg, vx_rmse=6.7727, lin_drift=0.0116 | s0:low_lr_wheel_sep(0.326m) |
| `ACT_06` | E | P0 | Actuator realism/sustained torque | repeated peak bursts with recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.39deg, vx_rmse=4.8945, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.337m) |
| `ACT_07` | E | P1 | Actuator realism/sustained torque | working-speed curve knee | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.29deg, vx_rmse=0.806, lin_drift=0.0131 | s0:low_lr_wheel_sep(0.288m) |
| `ACT_08` | E | P1 | Actuator realism/sustained torque | low-speed high-torque bounded test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.29deg, vx_rmse=0.333, lin_drift=0.0326 |  |
| `ACT_09` | E | P1 | Actuator realism/sustained torque | drive/brake asymmetry | **PASS** | paired n=1: base falls=0/1 (vx_rmse=4.6139, pitch=2.99deg) vs mod falls=0/1 (vx_rmse=4.6139, pitch=2.99deg) |  |
| `ACT_10` | E | P1 | Actuator realism/sustained torque | acceleration saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.2deg, vx_rmse=6.2022, lin_drift=0.0173 | s0:low_lr_wheel_sep(0.304m) |
| `ACT_11` | E | P1 | Actuator realism/sustained torque | turning saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.23deg, vx_rmse=0.4078 | s0:low_lr_wheel_sep(0.297m) |
| `ACT_12` | E | P1 | Actuator realism/sustained torque | ramp ascent saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.24deg, vx_rmse=2.7812, lin_drift=0.0528 | s0:low_lr_wheel_sep(0.304m) |
| `ACT_13` | E | P1 | Actuator realism/sustained torque | ramp descent/braking saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=18.76deg, vx_rmse=1.0064, lin_drift=0.0391 | s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `ACT_14` | E | P1 | Actuator realism/sustained torque | effort derating sensitivity | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.6302, pitch=5.09deg) vs mod falls=0/1 (vx_rmse=0.6215, pitch=5.11deg) | base_s0:low_lr_wheel_sep(0.294m); mod_s0:low_lr_wheel_sep(0.295m) |
| `TRQ_01` | E | P1 | Actuator torque stress | 100% official leg curve baseline (20deg climb, 12kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.7deg, vx_rmse=2.6159, lin_drift=0.0068 |  |
| `TRQ_02` | E | P1 | Actuator torque stress | 95% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.7deg, vx_rmse=2.6159, lin_drift=0.0068 |  |
| `TRQ_03` | E | P0 | Actuator torque stress | 90% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.48deg, vx_rmse=2.581, lin_drift=0.0048 |  |
| `TRQ_04` | E | P0 | Actuator torque stress | 85% torque capability sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.89deg, vx_rmse=2.8593, lin_drift=0.0571 | s0:low_lr_wheel_sep(0.304m) |
| `TRQ_07` | E | P0 | Actuator torque stress | sudden step drop to 75% torque on 20deg climb | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.27deg, vx_rmse=1.9633, lin_drift=0.0147 | s0:low_lr_wheel_sep(0.338m) |
| `TRQ_08` | E | P1 | Actuator torque stress | gradual torque ramp down to 70% over 7s | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.27deg, vx_rmse=1.9572, lin_drift=0.0163 | s0:low_lr_wheel_sep(0.338m) |
| `TRQ_14` | E | P0 | Actuator torque stress | low-speed max plateau torque demand (25deg climb + step) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.88deg, vx_rmse=1.1524, lin_drift=0.0355 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.211m) |
| `TRQ_15` | E | P0 | Actuator torque stress | high-speed near zero-torque knee stress | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.18deg, vx_rmse=3.5683 | s0:low_lr_wheel_sep(0.290m) |
| `TRQ_19` | E | P1 | Actuator torque stress | PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.0064, pitch=18.76deg) vs mod falls=0/1 (vx_rmse=1.0064, pitch=18.76deg) | base_s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); mod_s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `TRQ_20` | E | P1 | Actuator torque stress | PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.0064, pitch=18.76deg) vs mod falls=0/1 (vx_rmse=1.0064, pitch=18.76deg) | base_s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); mod_s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `ADV_15` | F | P1 | Adversarial edge stress | single-channel IMU gyro delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.15deg, vx_rmse=0.593, lin_drift=0.091 | s0:low_lr_wheel_sep(0.292m) |
| `ADV_16` | F | P1 | Adversarial edge stress | single-channel projected gravity delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.63deg, vx_rmse=0.6827, lin_drift=0.0487 | s0:low_lr_wheel_sep(0.293m) |
| `DYN_01` | F | P1 | PD/dynamics sensitivity | nominal gains | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.7268, lin_drift=0.0147 | s0:low_lr_wheel_sep(0.284m) |
| `DYN_02` | F | P1 | PD/dynamics sensitivity | lower gain bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.9deg, vx_rmse=0.4007, lin_drift=0.0208 | s0:low_lr_wheel_sep(0.310m) |
| `DYN_03` | F | P1 | PD/dynamics sensitivity | upper gain bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.23deg, vx_rmse=0.9037, lin_drift=0.0144 | s0:low_lr_wheel_sep(0.269m) |
| `DYN_04` | F | P1 | PD/dynamics sensitivity | Kp variation only | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.45deg, vx_rmse=0.4675, lin_drift=0.0063 | s0:low_lr_wheel_sep(0.306m) |
| `DYN_05` | F | P1 | PD/dynamics sensitivity | Kd variation only | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.4deg, vx_rmse=0.7196, lin_drift=0.0071 | s0:low_lr_wheel_sep(0.282m) |
| `DYN_06` | F | P2 | PD/dynamics sensitivity | joint damping variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.48deg, vx_rmse=0.7591, lin_drift=0.0061 | s0:low_lr_wheel_sep(0.285m) |
| `DYN_07` | F | P2 | PD/dynamics sensitivity | friction-loss variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.29deg, vx_rmse=0.7667, lin_drift=0.0109 | s0:low_lr_wheel_sep(0.285m) |
| `DYN_08` | F | P2 | PD/dynamics sensitivity | link mass/inertia variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.88deg, vx_rmse=0.6729, lin_drift=0.0075 | s0:low_lr_wheel_sep(0.290m) |
| `DYN_09` | F | P2 | PD/dynamics sensitivity | bandwidth variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.99deg, vx_rmse=0.7257, lin_drift=0.0106 | s0:low_lr_wheel_sep(0.282m) |
| `DYN_10` | F | P1 | PD/dynamics sensitivity | combined gain+derating+payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.51deg, vx_rmse=0.5499, lin_drift=0.0315 | s0:low_lr_wheel_sep(0.306m) |
| `LAT_01` | F | P1 | Sensor latency stress | 0 ms delay baseline | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.7179, lin_drift=0.0147 | s0:low_lr_wheel_sep(0.284m) |
| `LAT_02` | F | P1 | Sensor latency stress | 10 ms sub-tick observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.51deg, vx_rmse=0.7498, lin_drift=0.0032 | s0:low_lr_wheel_sep(0.281m) |
| `LAT_03` | F | P0 | Sensor latency stress | 20 ms (1-tick) observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.25deg, vx_rmse=0.7248, lin_drift=0.0468 | s0:low_lr_wheel_sep(0.287m) |
| `LAT_04` | F | P1 | Sensor latency stress | 30 ms observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.25deg, vx_rmse=0.695, lin_drift=0.0708 | s0:low_lr_wheel_sep(0.290m) |
| `LAT_06` | F | P0 | Sensor latency stress | variable bounded observation jitter (10..30 ms) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=5.33deg, vx_rmse=0.7302, lin_drift=0.047 | s0:low_lr_wheel_sep(0.289m); s1:low_lr_wheel_sep(0.288m) |
| `LAT_07` | F | P0 | Sensor latency stress | 20 ms delay + isolated dropped & repeated frames | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=5.22deg, vx_rmse=0.7319, lin_drift=0.056 | s0:low_lr_wheel_sep(0.288m); s1:low_lr_wheel_sep(0.287m) |
| `SIM_01` | F | P2 | Physics/contact sim2sim | training/eval timestep sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.6986, pitch=6.28deg) vs mod falls=0/1 (vx_rmse=0.7214, pitch=6.53deg) | base_s0:low_lr_wheel_sep(0.289m); mod_s0:low_lr_wheel_sep(0.286m) |
| `SIM_02` | F | P2 | Physics/contact sim2sim | integrator comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7266, pitch=6.59deg) vs mod falls=0/1 (vx_rmse=0.7266, pitch=6.59deg) | base_s0:low_lr_wheel_sep(0.285m); mod_s0:low_lr_wheel_sep(0.285m) |
| `SIM_03` | F | P2 | Physics/contact sim2sim | contact dimensionality comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.0307, pitch=5.87deg) vs mod falls=0/1 (vx_rmse=0.0777, pitch=7.42deg) | base_s0:low_lr_wheel_sep(0.292m); mod_s0:low_lr_wheel_sep(0.286m) |
| `SIM_04` | F | P2 | Physics/contact sim2sim | torsional friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.83deg, vx_rmse=0.0315 | s0:low_lr_wheel_sep(0.293m) |
| `SIM_05` | F | P2 | Physics/contact sim2sim | rolling friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.91deg, vx_rmse=0.3617, lin_drift=0.0049 | s0:low_lr_wheel_sep(0.295m) |
| `SIM_06` | F | P2 | Physics/contact sim2sim | contact stiffness sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.29deg, vx_rmse=0.7119, lin_drift=0.0194 | s0:low_lr_wheel_sep(0.289m) |
| `SIM_07` | F | P2 | Physics/contact sim2sim | contact damping sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.14deg, vx_rmse=0.6842, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.291m) |
| `SIM_08` | F | P2 | Physics/contact sim2sim | compliant ground model | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.17deg, vx_rmse=0.8073, lin_drift=0.0085 | s0:low_lr_wheel_sep(0.283m) |
| `SIM_09` | F | P2 | Physics/contact sim2sim | collision geometry/contact point sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.7614, lin_drift=0.011 | s0:low_lr_wheel_sep(0.283m) |
| `SIM_10` | F | P2 | Physics/contact sim2sim | one-factor-at-a-time model mismatch | **PASS** | OFAT sim2sim sensitivity: 9/9 passed |  |
| `SNS_01` | F | P1 | Sensors/history | clean observations | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.7286, lin_drift=0.0143 | s0:low_lr_wheel_sep(0.284m) |
| `SNS_02` | F | P1 | Sensors/history | low gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.65deg, vx_rmse=0.7198, lin_drift=0.0028 | s0:low_lr_wheel_sep(0.282m) |
| `SNS_03` | F | P1 | Sensors/history | high plausible gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.5deg, vx_rmse=0.7133, lin_drift=0.0054 | s0:low_lr_wheel_sep(0.279m) |
| `SNS_04` | F | P1 | Sensors/history | orientation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.48deg, vx_rmse=0.7207, lin_drift=0.0088 | s0:low_lr_wheel_sep(0.283m) |
| `SNS_05` | F | P1 | Sensors/history | encoder noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.54deg, vx_rmse=0.7271, lin_drift=0.0142 | s0:low_lr_wheel_sep(0.285m) |
| `SNS_06` | F | P1 | Sensors/history | encoder bias all joints | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.58deg, vx_rmse=0.7359, lin_drift=0.0441 | s0:low_lr_wheel_sep(0.286m) |
| `SNS_07` | F | P1 | Sensors/history | single-joint bias | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.57deg, vx_rmse=0.666, lin_drift=0.0334 | s0:low_lr_wheel_sep(0.284m) |
| `SNS_08` | F | P1 | Sensors/history | velocity-estimation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.37deg, vx_rmse=0.7284, lin_drift=0.0131 | s0:low_lr_wheel_sep(0.285m) |
| `SNS_09` | F | P1 | Sensors/history | low observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.53deg, vx_rmse=0.7196, lin_drift=0.0041 | s0:low_lr_wheel_sep(0.276m) |
| `SNS_10` | F | P1 | Sensors/history | upper plausible delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.6329, lin_drift=0.0045 | s0:low_lr_wheel_sep(0.260m) |
| `SNS_11` | F | P1 | Sensors/history | filter lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.87deg, vx_rmse=0.7076, lin_drift=0.0099 | s0:low_lr_wheel_sep(0.280m) |
| `SNS_12` | F | P1 | Sensors/history | timestamp jitter | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.52deg, vx_rmse=0.7521, lin_drift=0.0076 | s0:low_lr_wheel_sep(0.278m) |
| `TRQ_10` | F | P1 | Actuator torque stress | seeded random bounded torque fluctuation (72%-100%) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=7.79deg, vx_rmse=2.3097, lin_drift=0.0533 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m); s2:low_lr_wheel_sep(0.326m) |
| `ADV_01` | G | P1 | Adversarial edge stress | lateral 250N push while climbing 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.89deg, vx_rmse=0.9892, lin_drift=0.0158 | s0:low_lr_wheel_sep(0.273m) |
| `ADV_02` | G | P1 | Adversarial edge stress | fwd & bwd 220N pushes while descending 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=23.07deg, vx_rmse=0.2325, lin_drift=0.0917 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.224m) |
| `ADV_03` | G | P1 | Adversarial edge stress | 220N lateral push during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.51deg, vx_rmse=0.5351, lin_drift=0.0213 | s0:low_lr_wheel_sep(0.306m) |
| `ADV_04` | G | P1 | Adversarial edge stress | 220N push during aggressive yaw (wz=1.1) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.83deg, vx_rmse=0.0675 | s0:low_lr_wheel_sep(0.291m) |
| `ADV_05` | G | P1 | Adversarial edge stress | alternating pushes during 3-axis transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.41deg, vx_rmse=0.2907 | s0:low_lr_wheel_sep(0.281m) |
| `ADV_06` | G | P1 | Adversarial edge stress | 220N push immediately after fwd->bwd command reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.24deg, vx_rmse=1.1978, lin_drift=0.0382 | s0:low_lr_wheel_sep(0.289m) |
| `ADV_07` | G | P1 | Adversarial edge stress | discontinuity 0 -> max -> 0 with 12kg corner CG | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.33deg, vx_rmse=4.9425, lin_drift=0.0057 |  |
| `ADV_08` | G | P1 | Adversarial edge stress | instantaneous fwd (5.0) -> rev (-1.5) step reversal | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.04deg, vx_rmse=2.262, lin_drift=0.0334 |  |
| `ADV_09` | G | P1 | Adversarial edge stress | instantaneous left (+1.0) -> right (-1.0) lateral reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.21deg, vx_rmse=0.0705 | s0:low_lr_wheel_sep(0.233m) |
| `ADV_10` | G | P1 | Adversarial edge stress | instantaneous yaw (+1.5 -> -1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.75deg, vx_rmse=0.1547 | s0:low_lr_wheel_sep(0.337m) |
| `ADV_11` | G | P1 | Adversarial edge stress | simultaneous 3-axis step flip (vx, vy, wz) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.93deg, vx_rmse=1.5781 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.252m) |
| `ADV_12` | G | P1 | Adversarial edge stress | rear-left RL leg 65% torque derating during yaw turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.37deg, vx_rmse=0.0333 | s0:low_lr_wheel_sep(0.311m) |
| `ADV_13` | G | P1 | Adversarial edge stress | front-right FR leg 65% torque derating over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.28deg, vx_rmse=0.5726, lin_drift=0.0303 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.306m) |
| `ADV_14` | G | P1 | Adversarial edge stress | asymmetric left-side actuator delay (2 physics substeps) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.61deg, vx_rmse=0.7182, lin_drift=0.0081 | s0:low_lr_wheel_sep(0.284m) |
| `ADV_17` | G | P1 | Adversarial edge stress | post-obstacle body oscillation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.49deg, vx_rmse=1.2663, lin_drift=0.0337 | s0:low_lr_wheel_sep(0.304m) |
| `ADV_18` | G | P1 | Adversarial edge stress | post-derating pulse recovery during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.51deg, vx_rmse=0.034 | s0:low_lr_wheel_sep(0.304m) |
| `ADV_19` | G | P1 | Adversarial edge stress | recovery after transient 3-frame observation freeze + 20ms lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.25deg, vx_rmse=0.7141, lin_drift=0.0437 | s0:low_lr_wheel_sep(0.287m) |
| `ADV_20` | G | P1 | Adversarial edge stress | recovery on 20deg slope after 220N lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.43deg, vx_rmse=0.3803, lin_drift=0.0081 | s0:low_lr_wheel_sep(0.296m) |
| `BDC_06` | G | P1 | Body collision | body collision margin during climbing | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.75deg, vx_rmse=0.7208, lin_drift=0.0261 | s0:low_lr_wheel_sep(0.310m) |
| `BDC_07` | G | P1 | Body collision | body collision margin during descending | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=24.96deg, vx_rmse=0.1268, lin_drift=0.0116 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.270m) |
| `BDC_08` | G | P1 | Body collision | body collision during turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.78deg, vx_rmse=0.0283 | s0:low_lr_wheel_sep(0.305m) |
| `BDC_09` | G | P0 | Body collision | sustained narrow wall scraping test | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.12deg, vx_rmse=0.1025, lin_drift=0.0162 | s0:low_lr_wheel_sep(0.293m) |
| `CMB_01` | G | P0 | Combined stress gauntlet | 25deg downhill + 20ms delay + 90% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=24.28deg, vx_rmse=0.0754, lin_drift=0.0417 | s0:low_lr_wheel_sep(0.233m); s1:low_lr_wheel_sep(0.233m); s2:low_lr_wheel_sep(0.233m) |
| `CMB_02` | G | P0 | Combined stress gauntlet | 25deg downhill + backward (-1.2) + lateral (0.6) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=9.36deg, vx_rmse=0.3662 | s0:low_lr_wheel_sep(0.237m); s1:low_lr_wheel_sep(0.237m); s2:low_lr_wheel_sep(0.237m) |
| `CMB_03` | G | P0 | Combined stress gauntlet | 25deg uphill + max forward + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=19.59deg, vx_rmse=5.6598 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.231m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.231m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.231m) |
| `CMB_04` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + forward + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.47deg, vx_rmse=0.2606 | s0:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.264m); s1:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.264m); s2:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.264m) |
| `CMB_05` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.85deg, vx_rmse=1.3968, lin_drift=0.0104 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.277m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.277m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.277m) |
| `CMB_06` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 85% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=7.69deg, vx_rmse=0.373, lin_drift=0.0567 | s0:low_lr_wheel_sep(0.309m); s1:low_lr_wheel_sep(0.309m); s2:low_lr_wheel_sep(0.309m) |
| `CMB_07` | G | P0 | Combined stress gauntlet | 25deg ramp transition + sudden braking + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=19.42deg, vx_rmse=1.0435, lin_drift=0.0435 | s0:low_lr_wheel_sep(0.305m); s1:low_lr_wheel_sep(0.305m); s2:low_lr_wheel_sep(0.305m) |
| `CMB_08` | G | P0 | Combined stress gauntlet | 20deg ramp transition + lateral + yaw | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=28.57deg, vx_rmse=0.2613 | s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_RECOVERED(tilt=36.2deg); low_cross_leg_clear(-0.011m); low_lr_wheel_sep(0.262m); s1:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_RECOVERED(tilt=36.2deg); low_cross_leg_clear(-0.011m); low_lr_wheel_sep(0.262m); s2:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=1230N); NEAR_FALL_RECOVERED(tilt=36.2deg); low_cross_leg_clear(-0.011m); low_lr_wheel_sep(0.262m) |
| `CMB_09` | G | P0 | Combined stress gauntlet | one-leg (FL 75%) torque derating + 250N lateral push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.06deg, vx_rmse=0.3774, lin_drift=0.0276 | s0:low_lr_wheel_sep(0.298m); s1:low_lr_wheel_sep(0.298m); s2:low_lr_wheel_sep(0.298m) |
| `CMB_10` | G | P0 | Combined stress gauntlet | front-leg (80%) torque derating + repeated 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.88deg, vx_rmse=0.7891, lin_drift=0.0142 | s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.289m); s1:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.289m); s2:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.289m) |
| `CMB_11` | G | P0 | Combined stress gauntlet | rear-leg (80%) torque derating + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=18.76deg, vx_rmse=1.0064, lin_drift=0.0391 | s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s1:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s2:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `CMB_12` | G | P0 | Combined stress gauntlet | torque dip (75%) during 250N push recovery | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.22deg, vx_rmse=0.5128, lin_drift=0.0484 | s0:low_lr_wheel_sep(0.298m); s1:low_lr_wheel_sep(0.298m); s2:low_lr_wheel_sep(0.298m) |
| `CMB_13` | G | P0 | Combined stress gauntlet | 20ms delay + 85% torque + 25deg uphill traversal | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.03deg, vx_rmse=0.7678, lin_drift=0.0233 | s0:low_lr_wheel_sep(0.313m); s1:low_lr_wheel_sep(0.313m); s2:low_lr_wheel_sep(0.313m) |
| `CMB_14` | G | P0 | Combined stress gauntlet | 20ms delay + repeated 10cm obstacles + fwd+lat+yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.88deg, vx_rmse=0.1832 | s0:low_lr_wheel_sep(0.284m); s1:low_lr_wheel_sep(0.284m); s2:low_lr_wheel_sep(0.284m) |
| `CMB_15` | G | P0 | Combined stress gauntlet | sudden fwd->bwd reversal on 20deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=12.11deg, vx_rmse=1.3478, lin_drift=0.0557 | s0:low_lr_wheel_sep(0.303m); s1:low_lr_wheel_sep(0.303m); s2:low_lr_wheel_sep(0.303m) |
| `CMB_16` | G | P0 | Combined stress gauntlet | sudden yaw reversal while moving laterally on 15deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=9.24deg, vx_rmse=0.1999 | s0:low_lr_wheel_sep(0.267m); s1:low_lr_wheel_sep(0.267m); s2:low_lr_wheel_sep(0.267m) |
| `CMB_17` | G | P0 | Combined stress gauntlet | obstacles->25deg ramp + 20ms delay + 85% torque + 12kg corner CG | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=16.45deg, vx_rmse=0.6201, lin_drift=0.0223 | s0:low_cross_leg_clear(0.006m); low_lr_wheel_sep(0.268m); s1:low_cross_leg_clear(0.006m); low_lr_wheel_sep(0.268m); s2:low_cross_leg_clear(0.006m); low_lr_wheel_sep(0.268m) |
| `CMB_18` | G | P0 | Combined stress gauntlet | 10-35ms jitter + frame drops + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=18.02deg, vx_rmse=1.0069, lin_drift=0.0332 | s0:low_lr_wheel_sep(0.294m); braking_slow_settling(vx_end=0.41m/s, mean_last_0.5s=0.42m/s); s1:low_lr_wheel_sep(0.293m); braking_slow_settling(vx_end=0.42m/s, mean_last_0.5s=0.42m/s); s2:low_lr_wheel_sep(0.295m); braking_slow_settling(vx_end=0.41m/s, mean_last_0.5s=0.42m/s) |
| `CMP_01` | G | P1 | Compound worst-case | top speed+max payload | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.64deg, vx_rmse=2.5407, lin_drift=0.0169 | s0:low_lr_wheel_sep(0.283m); s1:low_lr_wheel_sep(0.283m); s2:low_lr_wheel_sep(0.283m) |
| `CMP_02` | G | P1 | Compound worst-case | top speed+longitudinal CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.47deg, vx_rmse=2.7327, lin_drift=0.0019 | s0:low_lr_wheel_sep(0.292m); s1:low_lr_wheel_sep(0.292m); s2:low_lr_wheel_sep(0.292m) |
| `CMP_03` | G | P1 | Compound worst-case | top speed+lateral CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.55deg, vx_rmse=2.756, lin_drift=0.0147 | s0:low_lr_wheel_sep(0.284m); s1:low_lr_wheel_sep(0.284m); s2:low_lr_wheel_sep(0.284m) |
| `CMP_04` | G | P1 | Compound worst-case | top speed+low friction | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.98deg, vx_rmse=2.9349, lin_drift=0.044 | s0:low_lr_wheel_sep(0.313m); s1:low_lr_wheel_sep(0.313m); s2:low_lr_wheel_sep(0.313m) |
| `CMP_05` | G | P1 | Compound worst-case | top speed+actuator derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.64deg, vx_rmse=2.5627, lin_drift=0.0004 | s0:low_lr_wheel_sep(0.285m); s1:low_lr_wheel_sep(0.285m); s2:low_lr_wheel_sep(0.285m) |
| `CMP_06` | G | P1 | Compound worst-case | top speed+observation delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.81deg, vx_rmse=1.4607, lin_drift=0.0151 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.277m); s1:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.277m); s2:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.277m) |
| `CMP_07` | G | P1 | Compound worst-case | top speed+gain variation | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.0deg, vx_rmse=3.239, lin_drift=0.0009 | s0:low_lr_wheel_sep(0.296m); s1:low_lr_wheel_sep(0.296m); s2:low_lr_wheel_sep(0.296m) |
| `CMP_08` | G | P1 | Compound worst-case | top speed+slope+CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.47deg, vx_rmse=6.7712, lin_drift=0.0264 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m); s2:low_lr_wheel_sep(0.326m) |
| `CMP_09` | G | P3 | Compound worst-case | steep ramp+low friction+derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.17deg, vx_rmse=4.8893, lin_drift=0.1242 | s0:low_lr_wheel_sep(0.323m); s1:low_lr_wheel_sep(0.323m); s2:low_lr_wheel_sep(0.323m) |
| `CMP_10` | G | P0 | Compound worst-case | lateral slope+offset payload+friction asymmetry | **WARN** | paired n=3: base falls=0/3 (vx_rmse=0.1344, pitch=10.93deg) vs mod falls=0/3 (vx_rmse=0.1227, pitch=10.57deg) | base_s0:low_lr_wheel_sep(0.320m); base_s1:low_lr_wheel_sep(0.320m); base_s2:low_lr_wheel_sep(0.320m); mod_s0:low_lr_wheel_sep(0.319m); mod_s1:low_lr_wheel_sep(0.319m) |
| `CMP_11` | G | P1 | Compound worst-case | turn+payload offset+actuator uncertainty | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.68deg, vx_rmse=0.1313 | s0:low_lr_wheel_sep(0.314m); s1:low_lr_wheel_sep(0.314m); s2:low_lr_wheel_sep(0.314m) |
| `CMP_12` | G | P1 | Compound worst-case | rough terrain+command transition+push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.5deg, vx_rmse=1.343, lin_drift=0.035 | s0:low_lr_wheel_sep(0.314m); s1:low_lr_wheel_sep(0.316m); s2:low_lr_wheel_sep(0.287m) |
| `CMP_13` | G | P0 | Compound worst-case | compound high-speed + 12kg corner CG + low mu + 25deg gauntlet | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.01deg, vx_rmse=2.843, lin_drift=0.009 | s0:low_lr_wheel_sep(0.290m); s1:low_lr_wheel_sep(0.290m); s2:low_lr_wheel_sep(0.290m) |
| `CMP_14` | G | P0 | Compound worst-case | compound 12kg + uneven + 250N push + obs delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.52deg, vx_rmse=0.2809, lin_drift=0.0545 | s0:low_lr_wheel_sep(0.298m); s1:low_lr_wheel_sep(0.298m); s2:low_lr_wheel_sep(0.298m) |
| `CMP_15` | G | P0 | Compound worst-case | compound 12kg + dense 10cm obstacles + emergency brake | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=6.97deg, vx_rmse=1.836, lin_drift=0.0099 | s0:low_lr_wheel_sep(0.332m); s1:low_lr_wheel_sep(0.336m) |
| `CMP_16` | G | P1 | Compound worst-case | held-out randomized compound obstacles + 12kg + low mu | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.25deg, vx_rmse=0.3974, lin_drift=0.0616 | s701:low_lr_wheel_sep(0.323m); s702:low_lr_wheel_sep(0.319m); s703:low_lr_wheel_sep(0.309m) |
| `CMP_17` | G | P1 | Compound worst-case | compound turn + 8cm obstacle + lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.89deg, vx_rmse=0.4013 | s0:low_lr_wheel_sep(0.302m) |
| `CMP_18` | G | P1 | Compound worst-case | compound 25deg slope + 12kg high CG + derating + push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.23deg, vx_rmse=0.9984, lin_drift=0.0065 | s0:low_lr_wheel_sep(0.336m) |
| `FTR_09` | G | P1 | Foot collision and tripping | foot entrapment narrow trench | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.17deg, vx_rmse=0.0903, lin_drift=0.0167 | s0:low_lr_wheel_sep(0.310m) |
| `FTR_10` | G | P1 | Foot collision and tripping | repeated foot impacts across gait timing | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=6.12deg, vx_rmse=0.1507, lin_drift=0.0018 | s0:low_lr_wheel_sep(0.293m); s1:low_lr_wheel_sep(0.293m) |
| `HRD_01` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (0 kg payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.38deg, vx_rmse=0.6552, lin_drift=0.006 | s0:low_lr_wheel_sep(0.286m); s1:low_lr_wheel_sep(0.280m) |
| `HRD_02` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (4 kg payload) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.21deg, vx_rmse=0.6167, lin_drift=0.0042 | s0:low_lr_wheel_sep(0.284m) |
| `HRD_03` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (8 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.17deg, vx_rmse=0.6326, lin_drift=0.0144 | s0:low_lr_wheel_sep(0.295m) |
| `HRD_04` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.4deg, vx_rmse=0.6005, lin_drift=0.0193 | s0:low_lr_wheel_sep(0.298m); s1:low_lr_wheel_sep(0.288m); s2:low_lr_wheel_sep(0.294m) |
| `HRD_05` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=24.66deg, vx_rmse=1.1898, lin_drift=0.0073 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.0deg); low_lr_wheel_sep(0.241m) |
| `HRD_06` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (6 kg offset CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.7deg, vx_rmse=0.5545, lin_drift=0.0098 | s0:low_lr_wheel_sep(0.280m) |
| `HRD_07` | G | P0 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=16.18deg, vx_rmse=0.7508, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.298m); s1:low_lr_wheel_sep(0.298m); s2:low_lr_wheel_sep(0.298m) |
| `HRD_08` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp uphill+braking stop (12 kg corner CG) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.16deg, vx_rmse=0.6636, lin_drift=0.0381 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.304m) |
| `HRD_09` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.11deg, vx_rmse=0.62, lin_drift=0.0052 | s0:low_lr_wheel_sep(0.286m) |
| `HRD_10` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (6 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.6deg, vx_rmse=0.6546, lin_drift=0.0094 | s0:low_lr_wheel_sep(0.292m) |
| `HRD_11` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg centered) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=16.2deg, vx_rmse=0.7628, lin_drift=0.014 | s0:low_lr_wheel_sep(0.287m); s1:low_lr_wheel_sep(0.287m); s2:low_lr_wheel_sep(0.285m) |
| `HRD_12` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg corner CG) | **FAIL** | seeds=3, falls=3/3 (CI [0.44,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=69.31deg, vx_rmse=0.8047, lin_drift=0.0998 | s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@13.54s); low_cross_leg_clear(0.003m); low_lr_wheel_sep(0.312m); s1:FALL_CONFIRMED(trunk_critical_impact@13.48s); CRITICAL_SELF_COLLISION(x1: trunk_front_right_collision<->FR_calf_collision3 fn=532N); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.210m); s2:FALL_CONFIRMED(hard_tilt>=70deg(80.4deg)@13.38s); CRITICAL_SELF_COLLISION(x1: RL_hip_collision<->RL_calf_collision3 fn=18N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.312m) |
| `HRD_13` | G | P0 | Hard gauntlet / XTerra judging | 25-deg slope + 10cm obstacles (12 kg max payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.5deg, vx_rmse=1.1623, lin_drift=0.041 | s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.268m); s1:low_cross_leg_clear(0.013m); low_lr_wheel_sep(0.268m) |
| `HRD_14` | G | P1 | Hard gauntlet / XTerra judging | 25-deg lateral traverse + mu=0.5 (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.13deg, vx_rmse=0.5555, lin_drift=0.9747 |  |
| `HRD_15` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles + yaw turns (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.92deg, vx_rmse=0.0511 | s0:low_lr_wheel_sep(0.324m) |
| `HRD_16` | G | P0 | Hard gauntlet / XTerra judging | 10cm obstacles + 25-deg ramp + 200N push (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.59deg, vx_rmse=0.748, lin_drift=0.0145 | s0:low_lr_wheel_sep(0.292m) |
| `HRD_17` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=1.5 m/s (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.6deg, vx_rmse=0.0199, lin_drift=0.0094 | s0:low_lr_wheel_sep(0.326m) |
| `HRD_18` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=3.0 m/s (12 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.11deg, vx_rmse=0.3897, lin_drift=0.03 | s0:low_lr_wheel_sep(0.306m) |
| `HRD_19` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=4.5 m/s (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.21deg, vx_rmse=0.7372, lin_drift=0.0159 | s0:low_lr_wheel_sep(0.297m) |
| `HRD_20` | G | P1 | Hard gauntlet / XTerra judging | linear drift check reverse vx=-1.2 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.05deg, vx_rmse=0.0258, lin_drift=0.0046 |  |
| `HSS_01` | G | P1 | High-speed safety | obstacle at low speed (1.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.33deg, vx_rmse=0.0675, lin_drift=0.0088 | s0:low_lr_wheel_sep(0.323m) |
| `HSS_02` | G | P1 | High-speed safety | obstacle at medium speed (3.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.6353, lin_drift=0.0226 | s0:low_lr_wheel_sep(0.284m) |
| `HSS_03` | G | P0 | High-speed safety | obstacle at max speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=3.0489, lin_drift=0.0057 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.283m) |
| `HSS_04` | G | P0 | High-speed safety | emergency stop before tall obstacle | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.67deg, vx_rmse=1.0619, lin_drift=0.0367 |  |
| `HSS_05` | G | P1 | High-speed safety | emergency stop while turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.06deg, vx_rmse=1.6065, lin_drift=0.027 | s0:low_lr_wheel_sep(0.308m) |
| `HSS_06` | G | P1 | High-speed safety | sudden high-speed direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.4deg, vx_rmse=1.108, lin_drift=0.0338 | s0:low_lr_wheel_sep(0.339m) |
| `HSS_07` | G | P1 | High-speed safety | obstacle immediately after acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.68deg, vx_rmse=3.6043, lin_drift=0.0018 | s0:low_lr_wheel_sep(0.308m) |
| `HSS_08` | G | P1 | High-speed safety | obstacle after downhill/ramp descent | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.75deg, vx_rmse=0.4557, lin_drift=0.01 | s0:low_lr_wheel_sep(0.287m) |
| `HSS_09` | G | P1 | High-speed safety | rapid left-right obstacle sequence at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.7deg, vx_rmse=0.6025, lin_drift=0.0123 | s0:low_lr_wheel_sep(0.283m) |
| `HSS_10` | G | P0 | High-speed safety | dense obstacle corridor at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.81deg, vx_rmse=0.7544, lin_drift=0.0054 | s0:low_lr_wheel_sep(0.282m) |
| `LAT_05` | G | P1 | Sensor latency stress | 40 ms stress observation delay (2 ticks) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=5.01deg, vx_rmse=0.6664, lin_drift=0.0577 | s0:low_lr_wheel_sep(0.290m); s1:low_lr_wheel_sep(0.290m) |
| `LAT_08` | G | P0 | Sensor latency stress | 20 ms delay + high-speed flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.28deg, vx_rmse=1.5567, lin_drift=0.1013 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.288m); linear_drift_diag(vy=0.101m/s, wz=0.016rad/s, lat=1.52m) |
| `LAT_09` | G | P1 | Sensor latency stress | 20 ms delay + backward motion (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.38deg, vx_rmse=0.0883, lin_drift=0.0084 |  |
| `LAT_10` | G | P1 | Sensor latency stress | 20 ms delay + pure lateral motion | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.68deg, vx_rmse=0.0876 | s0:low_lr_wheel_sep(0.287m) |
| `LAT_11` | G | P1 | Sensor latency stress | 20 ms delay + aggressive yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.73deg, vx_rmse=0.1143 | s0:low_lr_wheel_sep(0.304m) |
| `LAT_12` | G | P0 | Sensor latency stress | 20 ms delay + 25deg uphill ramp climb | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.03deg, vx_rmse=0.7642, lin_drift=0.0235 | s0:low_lr_wheel_sep(0.312m) |
| `LAT_13` | G | P0 | Sensor latency stress | 20 ms delay + 25deg downhill ramp + emergency braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=17.81deg, vx_rmse=0.9849, lin_drift=0.0316 | s0:low_lr_wheel_sep(0.299m); braking_slow_settling(vx_end=0.42m/s, mean_last_0.5s=0.42m/s); s1:low_lr_wheel_sep(0.299m); braking_slow_settling(vx_end=0.42m/s, mean_last_0.5s=0.42m/s); s2:low_lr_wheel_sep(0.299m); braking_slow_settling(vx_end=0.42m/s, mean_last_0.5s=0.42m/s) |
| `LAT_14` | G | P0 | Sensor latency stress | 20 ms delay + repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.88deg, vx_rmse=1.0086, lin_drift=0.0206 | s0:low_cross_leg_clear(0.009m); low_lr_wheel_sep(0.289m) |
| `LAT_15` | G | P1 | Sensor latency stress | 20 ms delay + sudden fwd-to-bwd direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.53deg, vx_rmse=1.705, lin_drift=0.0211 | s0:low_lr_wheel_sep(0.299m) |
| `LAT_16` | G | P0 | Sensor latency stress | 20 ms delay + lateral 250N push disturbance recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.99deg, vx_rmse=0.332, lin_drift=0.0319 | s0:low_lr_wheel_sep(0.287m) |
| `OBS_11` | G | P1 | Obstacle collision avoidance | sudden close obstacle appearance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.28deg, vx_rmse=2.2143, lin_drift=0.0073 | s0:low_lr_wheel_sep(0.326m) |
| `OBS_12` | G | P1 | Obstacle collision avoidance | obstacle during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.48deg, vx_rmse=2.9378, lin_drift=0.0044 | s0:low_lr_wheel_sep(0.299m) |
| `OBS_13` | G | P1 | Obstacle collision avoidance | obstacle during braking | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.42deg, vx_rmse=0.5173, lin_drift=0.0423 |  |
| `OBS_14` | G | P0 | Obstacle collision avoidance | dense obstacle corridor | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.36deg, vx_rmse=0.3528, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.287m) |
| `PSH_05` | G | P0 | Push-induced falls | push at high speed (5.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.08deg, vx_rmse=0.3857, lin_drift=0.0666 | s0:low_lr_wheel_sep(0.297m) |
| `PSH_06` | G | P1 | Push-induced falls | push during turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.72deg, vx_rmse=0.2519 | s0:low_lr_wheel_sep(0.299m) |
| `PSH_07` | G | P1 | Push-induced falls | push during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.6772, lin_drift=0.0325 | s0:low_lr_wheel_sep(0.295m) |
| `PSH_08` | G | P1 | Push-induced falls | push during braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.79deg, vx_rmse=1.0288, lin_drift=0.0111 | s0:low_lr_wheel_sep(0.339m) |
| `PSH_09` | G | P0 | Push-induced falls | repeated alternating pushes | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.3566, lin_drift=0.016 | s0:low_lr_wheel_sep(0.298m) |
| `PSH_10` | G | P1 | Push-induced falls | push magnitude/phase sweep | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.25deg, vx_rmse=0.6424, lin_drift=0.0719 | s0:low_lr_wheel_sep(0.291m); s1:low_lr_wheel_sep(0.291m); s2:low_lr_wheel_sep(0.291m) |
| `REC_01` | G | P1 | Recovery/safety | near-fall recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.3841, lin_drift=0.0245 | s0:low_lr_wheel_sep(0.298m) |
| `REC_02` | G | P1 | Recovery/safety | wheel-slip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.72deg, vx_rmse=0.6656, lin_drift=0.015 | s0:low_lr_wheel_sep(0.297m) |
| `REC_03` | G | P1 | Recovery/safety | obstacle-trip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.25deg, vx_rmse=0.6312, lin_drift=0.0549 | s0:low_lr_wheel_sep(0.294m) |
| `REC_04` | G | P1 | Recovery/safety | abrupt-stop recovery | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.32deg, vx_rmse=0.0168, lin_drift=0.0025 |  |
| `REC_05` | G | P1 | Recovery/safety | governor recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.61deg, vx_rmse=0.9268, lin_drift=0.0313 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=18.2deg); low_lr_wheel_sep(0.294m) |
| `REC_06` | G | P1 | Recovery/safety | sensor-transient recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.85deg, vx_rmse=0.6541, lin_drift=0.0152 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=17.6deg); low_lr_wheel_sep(0.284m) |
| `REC_07` | G | P1 | Recovery/safety | saturation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.37deg, vx_rmse=0.6894, lin_drift=0.0466 | s0:low_lr_wheel_sep(0.293m) |
| `REC_08` | G | P1 | Recovery/safety | fall/termination detection | **PASS** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=5.99deg, vx_rmse=0.7004, lin_drift=1.192 |  |
| `REC_09` | G | P1 | Recovery/safety | NaN/Inf fail-safe | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.84deg, vx_rmse=0.0746, lin_drift=0.0157 |  |
| `REC_10` | G | P1 | Recovery/safety | safe reset/invalid-input behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.62deg, vx_rmse=62.673, lin_drift=0.0454 | s0:low_lr_wheel_sep(0.246m) |
| `RMP_07` | G | P0 | Ramp all-directional stress | 25-deg uphill maximum permitted forward command | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=15.39deg, vx_rmse=6.8328, lin_drift=0.0127 |  |
| `RMP_08` | G | P0 | Ramp all-directional stress | 25-deg uphill backward (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.06deg, vx_rmse=1.0732, lin_drift=0.0561 |  |
| `RMP_09` | G | P0 | Ramp all-directional stress | 25-deg downhill backward (-1.5 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=12.19deg, vx_rmse=0.4685, lin_drift=0.0284 | s0:low_cross_leg_clear(0.008m); s1:low_cross_leg_clear(0.008m) |
| `RMP_11` | G | P0 | Ramp all-directional stress | 25-deg cross-slope lateral traverse (vy=0.8 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=5.18deg, vx_rmse=0.1742 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m) |
| `RMP_12` | G | P1 | Ramp all-directional stress | 25-deg slope positive vs negative yaw (wz=+-1.2) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2181, pitch=13.83deg) vs mod falls=0/1 (vx_rmse=0.192, pitch=15.58deg) | base_s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.251m); mod_s0:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.296m) |
| `RMP_14` | G | P1 | Ramp all-directional stress | 25-deg uphill forward + yaw (deploy lat_acc clip boundary) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.84deg, vx_rmse=0.8708 | s0:low_cross_leg_clear(0.017m); low_lr_wheel_sep(0.267m) |
| `RMP_15` | G | P1 | Ramp all-directional stress | 20-deg ramp lateral + yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.04deg, vx_rmse=0.1623 | s0:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.269m) |
| `RMP_16` | G | P0 | Ramp all-directional stress | 25-deg slope simultaneous forward + lateral + yaw | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.46deg, vx_rmse=0.0629 | s0:low_lr_wheel_sep(0.269m); s1:low_lr_wheel_sep(0.269m) |
| `RMP_17` | G | P1 | Ramp all-directional stress | 25-deg uphill sudden stop & reversal | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.4deg, vx_rmse=2.0407, lin_drift=0.015 |  |
| `RMP_19` | G | P0 | Ramp all-directional stress | 3D 25deg ramp followed by immediate 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.16deg, vx_rmse=1.1363, lin_drift=0.0056 | s0:low_lr_wheel_sep(0.255m) |
| `RMP_20` | G | P1 | Ramp all-directional stress | 10cm obstacles followed immediately by 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.18deg, vx_rmse=1.1798, lin_drift=0.0164 | s0:low_lr_wheel_sep(0.282m) |
| `RMP_22` | G | P1 | Ramp all-directional stress | lateral movement during 3D 20deg ramp entry & plateau | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.59deg, vx_rmse=0.1083 | s0:low_lr_wheel_sep(0.270m) |
| `RPO_05` | G | P1 | Repeated obstacle stress | eight consecutive 10cm obstacles (0.50m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.17deg, vx_rmse=2.4049, lin_drift=0.021 | s0:low_lr_wheel_sep(0.284m) |
| `RPO_06` | G | P1 | Repeated obstacle stress | six consecutive 10cm obstacles (0.75m interval, fast) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.17deg, vx_rmse=3.2325, lin_drift=0.0069 | s0:low_lr_wheel_sep(0.283m) |
| `RPO_07` | G | P1 | Repeated obstacle stress | long 10-obstacle 10cm sequence (1.00m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.66deg, vx_rmse=0.9198, lin_drift=0.0109 | s0:low_lr_wheel_sep(0.291m) |
| `RPO_08` | G | P0 | Repeated obstacle stress | irregular alternating intervals (0.10..1.00m) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=8.84deg, vx_rmse=1.3337, lin_drift=0.0365 | s0:low_lr_wheel_sep(0.306m); s1:low_lr_wheel_sep(0.306m) |
| `RPO_09` | G | P1 | Repeated obstacle stress | repeated 10cm obstacles immediately before 20deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.06deg, vx_rmse=0.5755, lin_drift=0.0281 | s0:low_lr_wheel_sep(0.301m) |
| `RPO_10` | G | P0 | Repeated obstacle stress | 10cm repeated obstacles immediately after 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.04deg, vx_rmse=0.9764, lin_drift=0.025 | s0:low_lr_wheel_sep(0.263m) |
| `RPO_11` | G | P1 | Repeated obstacle stress | forward + yaw across 10cm sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.77deg, vx_rmse=0.1622 | s0:low_lr_wheel_sep(0.308m) |
| `RPO_12` | G | P1 | Repeated obstacle stress | pure yaw over closely spaced 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.18deg, vx_rmse=0.1236 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.231m) |
| `RPO_13` | G | P0 | Repeated obstacle stress | sideways motion across parallel 10cm obstacles | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=18.57deg, vx_rmse=0.1822 | s0:FALL_CONFIRMED(hard_tilt>=70deg(77.3deg)@3.58s); CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=0N); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.206m) |
| `RPO_14` | G | P1 | Repeated obstacle stress | sideways + yaw across 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.0439 | s0:low_lr_wheel_sep(0.258m) |
| `RPO_15` | G | P0 | Repeated obstacle stress | backward motion across repeated 10cm obstacles | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.75deg, vx_rmse=1.0824, lin_drift=0.0014 |  |
| `RPO_16` | G | P1 | Repeated obstacle stress | backward + yaw across repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.68deg, vx_rmse=0.0227 | s0:low_lr_wheel_sep(0.293m) |
| `RPO_17` | G | P0 | Repeated obstacle stress | simultaneous fwd + lateral + yaw over 0.30m 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.13deg, vx_rmse=0.2319 | s0:low_lr_wheel_sep(0.289m); s1:low_lr_wheel_sep(0.289m); s2:low_lr_wheel_sep(0.289m) |
| `RPO_18` | G | P1 | Repeated obstacle stress | sudden yaw reversal during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=0.0956 | s0:low_lr_wheel_sep(0.320m) |
| `RPO_19` | G | P1 | Repeated obstacle stress | sudden lateral reversal between 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.84deg, vx_rmse=0.3718 | s0:low_lr_wheel_sep(0.292m) |
| `STA_01` | G | P2 | Statistics/endurance | 10-seed nominal repeat | **WARN** | seeds=10, falls=0/10 (CI [0.00,0.28]), pitch_pk=6.78deg, vx_rmse=0.695, lin_drift=0.0447 | s100:low_lr_wheel_sep(0.284m); s101:low_lr_wheel_sep(0.283m); s102:low_lr_wheel_sep(0.282m); s103:low_lr_wheel_sep(0.287m); s104:low_lr_wheel_sep(0.281m) |
| `STA_02` | G | P1 | Statistics/endurance | 20-seed high-risk repeat where feasible | **WARN** | seeds=20, falls=0/20 (CI [0.00,0.16]), pitch_pk=5.15deg, vx_rmse=0.6042, lin_drift=0.1236 | s200:low_lr_wheel_sep(0.291m); s201:low_lr_wheel_sep(0.290m); s202:low_lr_wheel_sep(0.292m); s203:low_lr_wheel_sep(0.291m); s204:low_lr_wheel_sep(0.290m) |
| `STA_08` | G | P2 | Statistics/endurance | long-duration realistic duty cycle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.49deg, vx_rmse=0.8655, lin_drift=0.0177 | s0:low_lr_wheel_sep(0.270m) |
| `TRQ_05` | G | P0 | Actuator torque stress | 80% torque capability sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.88deg, vx_rmse=2.8594, lin_drift=0.0574 | s0:low_lr_wheel_sep(0.303m) |
| `TRQ_06` | G | P1 | Actuator torque stress | 70% severe derating sensitivity (20deg climb) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.6deg, vx_rmse=2.0007, lin_drift=0.01 |  |
| `TRQ_09` | G | P1 | Actuator torque stress | periodic torque ripple (75%-100%, 1.5Hz) over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.17deg, vx_rmse=0.7137, lin_drift=0.0093 | s0:low_lr_wheel_sep(0.301m) |
| `TRQ_11` | G | P1 | Actuator torque stress | temporary torque pulse dip (70%) + recovery on 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.52deg, vx_rmse=0.3774, lin_drift=0.0305 | s0:low_lr_wheel_sep(0.301m) |
| `TRQ_12` | G | P0 | Actuator torque stress | sudden torque drop (75%) during 25deg downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=18.76deg, vx_rmse=1.0064, lin_drift=0.0391 | s0:low_lr_wheel_sep(0.257m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `TRQ_13` | G | P0 | Actuator torque stress | temporary torque dip (75%) during 250N push recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.3774, lin_drift=0.0276 | s0:low_lr_wheel_sep(0.298m) |
| `TRQ_16` | G | P1 | Actuator torque stress | single-leg FL severe derating (65% capability) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.11deg, vx_rmse=0.391, lin_drift=0.0316 | s0:low_lr_wheel_sep(0.306m) |
| `TRQ_17` | G | P1 | Actuator torque stress | left-side vs right-side torque derating (70%) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3579, pitch=5.73deg) vs mod falls=0/1 (vx_rmse=0.355, pitch=5.73deg) | base_s0:low_lr_wheel_sep(0.291m); mod_s0:low_lr_wheel_sep(0.292m) |
| `TRQ_18` | G | P1 | Actuator torque stress | front vs rear leg torque asymmetry (75% on 20deg climb) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3208, pitch=8.76deg) vs mod falls=0/1 (vx_rmse=0.3211, pitch=8.71deg) | base_s0:low_lr_wheel_sep(0.310m); mod_s0:low_lr_wheel_sep(0.310m) |
| `WFR_24` | G | P0 | Per-wheel friction stress | 25deg uphill with asymmetric friction (left=0.25, right=0.85) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.88deg, vx_rmse=1.5306, lin_drift=1.7236 | s0:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.222m) |
| `WFR_25` | G | P0 | Per-wheel friction stress | 25deg downhill with low rear-wheel friction (0.20) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=7,M=0,m=0,ep=7], pitch_pk=36.65deg, vx_rmse=2.1056, lin_drift=1.4781 | s0:FALL_CONFIRMED(trunk_critical_impact@6.46s); CRITICAL_SELF_COLLISION(x7: trunk_front_left_collision<->FL_thigh_collision1 fn=1602N); low_cross_leg_clear(-0.013m); low_lr_wheel_sep(0.231m) |
| `WFR_26` | G | P0 | Per-wheel friction stress | 25deg downhill braking with low friction (0.25) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=18.97deg, vx_rmse=11.7468, lin_drift=1.4533 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=19.57m/s, mean_last_0.5s=19.09m/s after 5.0s zero-cmd); low_cross_leg_clear(0.013m); low_lr_wheel_sep(0.291m) |
| `WFR_27` | G | P0 | Per-wheel friction stress | 20deg cross-slope traversal with left-right friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.72deg, vx_rmse=0.3258 | s0:low_lr_wheel_sep(0.286m) |
| `WFR_28` | G | P0 | Per-wheel friction stress | repeated 10cm obstacles with one low-friction wheel (FL=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.41deg, vx_rmse=1.9988, lin_drift=0.0081 | s0:low_lr_wheel_sep(0.301m) |
| `WFR_29` | G | P0 | Per-wheel friction stress | forward + lateral + yaw with diagonal friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.18deg, vx_rmse=0.0515 | s0:low_lr_wheel_sep(0.330m) |
| `WFR_30` | G | P0 | Per-wheel friction stress | 20ms observation delay + sudden FL traction loss | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.13deg, vx_rmse=0.3158, lin_drift=0.0795 | s0:low_lr_wheel_sep(0.254m) |
| `WFR_31` | G | P0 | Per-wheel friction stress | 80% torque derating + asymmetric wheel friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.74deg, vx_rmse=0.3311, lin_drift=0.0089 | s0:low_lr_wheel_sep(0.298m) |
| `WFR_32` | G | P0 | Per-wheel friction stress | sudden command reversal (4.0->-1.5) while FR has low traction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.33deg, vx_rmse=1.9266, lin_drift=0.0087 | s0:low_lr_wheel_sep(0.267m) |
| `STA_03` | H | P2 | Statistics/endurance | mean/median/std/p5/p95/worst case | **PASS** | Aggregated across 602 runs: vx_rmse mean=1.1562 p95=4.8755 max=62.673 |  |
| `STA_04` | H | P2 | Statistics/endurance | fall-rate uncertainty interval | **PASS** | Overall fall rate 6/602 = 0.010, Wilson 95% CI [0.0046, 0.0216] |  |
| `STA_05` | H | P2 | Statistics/endurance | trip/min and recovery distribution | **PASS** | Trips/min mean=3.0429 p95=15.025; recovery_s mean=0.1194 max=6.64 |  |
| `STA_06` | H | P2 | Statistics/endurance | actuator saturation distribution | **PASS** | Saturation mean=0.1388 p95=0.253; calf 5s RMS max=19.164 Nm |  |
| `STA_07` | H | P2 | Statistics/endurance | scenario-specific tracking/stability results | **PASS** | Category pass summary computed across 33 simulation categories |  |
| `STA_09` | H | P0 | Statistics/endurance | post-change regression suite | **SKIPPED** | No --baseline-report provided; pass --baseline-report <prev/report.json> for structured regression diff. |  |
| `STA_10` | H | P0 | Statistics/endurance | immutable report/hashes/seeds/config | **PASS** | Immutable report bundle, SHA-256 hashes, provenance, thresholds, and seeds generated |  |
