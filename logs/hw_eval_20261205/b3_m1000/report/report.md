# XTerra DHAV-1W Sim Safety & Self-Collision Readiness Report

## Overall Hardware-Readiness Verdict: **SAFETY_FAIL**

### Independent Evaluation Verdicts
| Component | Verdict | Gate | Scope / Outcome |
|---|---|---|---|
| 1. Self-Collision Verdict | **FAIL** | `G_SELF_COLLISION` | PROHIBITED_SELF contacts only (`7` eps / `601` op rollouts) |
| 2. Fall / Stability Verdict | **FAIL** | `G_FALL_STABILITY` | Operational falls=`4` (failed=['CMB_07', 'CMD_05', 'WFR_25', 'WRP_08'], warned=26) |
| 3. Braking-Performance Verdict | **FAIL** | `G_BRAKING` | Brake-to-zero settling (`25` checks: failed=['CMB_07', 'WFR_26'], warned=9) |
| 4. Overall Hardware-Readiness Verdict | **SAFETY_FAIL** | `G1..G12` + `G_*` | Full qualification bundle (`G_SELF_COLLISION = PASS` does NOT imply overall PASS) |

- **Date (UTC):** `2026-12-05T12:01:07Z`
- **Threshold Calibration Version:** `2.2.0-xterra-selfcol-refined` (Collision Mode: `self_only`)
- **Git Commit / Branch:** `055e69020e358cce9a53b626e56c8acd596e0978` (`fine_tune_merged`, dirty=`True`)
- **Policy SHA-256:** `4fe26bf1fd487fd511c7337af9b44e5cfc485bd788fbb13505b09ac673fc037b`
- **Scenarios Executed:** `462 / 462` (PASS=`146`, WARN=`305`, FAIL=`8`, ADVISORY=`2`, SKIPPED=`1`, UNEXECUTED=`0`)
- **Fast Mode:** `False` | **Actuator Law:** `xterra2026` | **Wall Time:** `1501.6s`
- **Operational vs Deliberate Recovery Counts:** operational=`460` scenarios (`600` rollouts); deliberate recovery=`2` (`['REC_08', 'REC_09']`)

### Combined Stress, Actuator Saturation & Sensor Delay Summaries
- **Combined Stress Gauntlet (`CMB_01..18`):** total=`18`, PASS=`0`, WARN=`16`, FAIL=`2` (`['CMB_05', 'CMB_07']`), falls=`3`, self_collisions=`3`
- **Actuator Saturation Summary (`602` rollouts):** leg_sat mean=`0.0046`, max=`0.2033`, longest_streak=`6.7s`, multi_leg_max=`0.604`
- **Sensor Delay Summary (`55` delayed rollouts):** failures=`['CMB_05', 'CMB_05', 'CMB_05', 'CMB_07', 'CMB_07', 'CMB_07']`, falls=`[]`, max_obs_age=`80.0ms`, mean_obs_age=`22.18ms`

### Self-Collision Verdict & Executive Safety Telemetry
- **Unintended Self-Collisions Experienced?** **YES** (`total=7`, `CRITICAL=4`, `MAJOR=3`, `MINOR=0`, `collision_free_rollouts=99.002%`)
- **Rollout Fall Classifications:** `{'NOMINAL': 560, 'UNRECOVERABLE': 5, 'RECOVERED': 35, 'FALL_CONFIRMED': 2}`
- **External Contacts (Diagnostic Only — Excluded from Verdict):** `184` (`{'OBSTACLE_LEG_IMPACT': 157, 'LEG_GROUND_IMPACT': 25, 'CHASSIS_IMPACT': 2}`; intended wheel-ground steps: `38221783`)

### Artifact Hashes (SHA-256)
| Artifact | Path | SHA-256 |
|---|---|---|
| `final_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b3_m1000/final.pt` | `4fe26bf1fd487fd511c7337af9b44e5cfc485bd788fbb13505b09ac673fc037b` |
| `deploy_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b3_m1000/deploy.yaml` | `5cdfce50c6555fe86a59890a47c604c8513867b95ba167e67580a29be443d37a` |
| `agent_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b3_m1000/agent.yaml` | `1734b5e3c8a5fcf8d27a4e5fcd029daffde839948d6025e27df5ea0a5e01336d` |
| `checkpoint_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/b3_m1000/final_weights.pt` | `770a7757411f72bc127ccaa52390dac9327a4734b49a0323aa99608d8d8d30df` |
| `raw_policy_pt` | `None` | `None` |
| `tip_control_policy_pt` | `None` | `None` |
| `dhav1w_xml` | `/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` | `3b365e6e782a8896450bbb1e1e29cdb5ce546940430e18c1f276eabd6ccf654d` |
| `train_log_dir` | `/home/team8914/interiit/xterra_final_submission/discarded_logs/actionreduction_on_hi75_20261205/him_rsl_rl/2026-12-05_14-01-26_ar_b3_hi75` | — |

## Mandatory & Diagnostic Gates (G_SELF_COLLISION, G1–G12)
| Gate | Tier | Status | Executed | Failed | Warned | Details |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 429 | 4 | 0 | PROHIBITED_SELF only (major_is_fail=True; external obstacle/ground contacts excluded) |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 429 | 4 | 26 | Operational fall & attitude stability (slope-aware terrain orientation; decoupled from braking speed lag) |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 25 | 2 | 9 | Terminal brake-to-zero settling (warn > 0.15 m/s, fail >= 0.45 m/s) |
| `G1_Integrity` | SAFETY_GATE | **PASS** | 10 | 0 | 0 | OK |
| `G2_Timing_50Hz` | SAFETY_GATE | **PASS** | 6 | 0 | 0 | OK |
| `G3_StdDiagnostic` | DIAGNOSTIC | **PASS** | 3 | 0 | 0 | Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 430 | 8 | 305 | CMB_05, CMB_07, CMD_05, CMP_13, HSS_03, WFR_25, WFR_26, WRP_08 |
| `G5_TrackingDiagnostic` | DIAGNOSTIC | **FAIL** | 44 | 1 | 29 | Velocity tracking / drift / transition safety & warnings |
| `G6_Actuators_Sustained` | SAFETY_GATE | **WARN** | 14 | 0 | 8 | Torque-duty proxy ONLY (no continuous thermal rating supplied) |
| `G7_KnownRamp_TipControl` | SAFETY_GATE | **WARN** | 3 | 0 | 3 | OK |
| `G8_LateralSlope` | SAFETY_GATE | **PASS** | 4 | 0 | 0 | OK |
| `G9_Robustness` | SAFETY_GATE | **FAIL** | 188 | 4 | 133 | CMP_13, HSS_03, CMB_05, CMB_07 |
| `G10_Reproducibility` | SAFETY_GATE | **PASS** | 462 | 0 | 0 | Thresholds v2.2.0-xterra-selfcol-refined, sha256/seed provenance captured |
| `G11_LinearDrift_lt_0.10` | DIAGNOSTIC | **WARN** | 352 | 0 | 2 | warn(> +-0.10 m/s lateral drift)=2/352 |
| `G12_HardGauntlet_XTerra` | SAFETY_GATE | **WARN** | 20 | 0 | 15 | OK |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **FAIL** | 18 | 2 | 16 | Combined multi-stress gauntlet scenarios (Phase 5) |

## Category Coverage & Results Matrix
| Category | Registered | Executed | PASS | WARN | FAIL | ADVISORY |
|---|---:|---:|---:|---:|---:|---:|
| Submission integrity | 10 | 10 | 10 | 0 | 0 | 0 |
| Timing/runtime | 10 | 10 | 7 | 3 | 0 | 0 |
| Command tracking | 12 | 12 | 4 | 7 | 1 | 0 |
| Reverse/lateral | 10 | 10 | 4 | 6 | 0 | 0 |
| Yaw/turning | 12 | 12 | 5 | 7 | 0 | 0 |
| Command transitions | 10 | 10 | 1 | 9 | 0 | 0 |
| Payload/CG | 12 | 12 | 0 | 12 | 0 | 0 |
| Friction/traction | 12 | 12 | 7 | 5 | 0 | 0 |
| Terrain/obstacles | 12 | 12 | 9 | 3 | 0 | 0 |
| Slopes/ramp/lateral traverse | 16 | 16 | 5 | 11 | 0 | 0 |
| Tip control/recovery | 12 | 12 | 1 | 11 | 0 | 0 |
| Disturbances | 12 | 12 | 8 | 4 | 0 | 0 |
| Actuator realism/sustained torque | 14 | 14 | 6 | 8 | 0 | 0 |
| PD/dynamics sensitivity | 10 | 10 | 4 | 6 | 0 | 0 |
| Sensors/history | 12 | 12 | 1 | 11 | 0 | 0 |
| Action std/checkpoint | 8 | 8 | 4 | 3 | 0 | 1 |
| Deployment wrappers | 10 | 10 | 2 | 6 | 1 | 1 |
| Physics/contact sim2sim | 10 | 10 | 1 | 9 | 0 | 0 |
| Compound worst-case | 18 | 18 | 4 | 13 | 1 | 0 |
| Recovery/safety | 10 | 10 | 2 | 8 | 0 | 0 |
| Statistics/endurance | 10 | 10 | 6 | 3 | 0 | 0 |
| Hard gauntlet / XTerra judging | 20 | 20 | 5 | 15 | 0 | 0 |
| Obstacle collision avoidance | 14 | 14 | 10 | 4 | 0 | 0 |
| Foot collision and tripping | 10 | 10 | 7 | 3 | 0 | 0 |
| Body collision | 9 | 9 | 7 | 2 | 0 | 0 |
| Push-induced falls | 10 | 10 | 2 | 8 | 0 | 0 |
| High-speed safety | 10 | 10 | 1 | 8 | 1 | 0 |
| Repeated obstacle stress | 19 | 19 | 4 | 15 | 0 | 0 |
| Ramp all-directional stress | 22 | 22 | 4 | 18 | 0 | 0 |
| Sensor latency stress | 16 | 16 | 2 | 14 | 0 | 0 |
| Actuator torque stress | 20 | 20 | 10 | 10 | 0 | 0 |
| Combined stress gauntlet | 18 | 18 | 0 | 16 | 2 | 0 |
| Adversarial edge stress | 20 | 20 | 0 | 20 | 0 | 0 |
| Per-wheel friction stress | 32 | 32 | 3 | 27 | 2 | 0 |

## Blockers, Warnings & Explicit Restrictions
- BLOCKER: G_SELF_COLLISION failed (4 scenarios: ['CMB_05', 'CMP_13', 'HSS_03', 'WFR_25'])
- BLOCKER: G_FALL_STABILITY failed (4 scenarios: ['CMB_07', 'CMD_05', 'WFR_25', 'WRP_08'])
- BLOCKER: G_BRAKING failed (2 scenarios: ['CMB_07', 'WFR_26'])
- BLOCKER: G4_Safety failed (8 scenarios: ['CMB_05', 'CMB_07', 'CMD_05', 'CMP_13', 'HSS_03', 'WFR_25', 'WFR_26', 'WRP_08'])
- BLOCKER: G9_Robustness failed (4 scenarios: ['CMP_13', 'HSS_03', 'CMB_05', 'CMB_07'])
- BLOCKER: G13_CombinedStressGauntlet failed (2 scenarios: ['CMB_05', 'CMB_07'])
- BLOCKER: P0 critical scenarios failed (6): ['CMB_05', 'CMB_07', 'CMP_13', 'HSS_03', 'WFR_25', 'WFR_26']
- Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).
- Class 2 warnings in 305 scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): ['ACT_04', 'ACT_06', 'ACT_07', 'ACT_09', 'ACT_10', 'ACT_11', 'ACT_13', 'ACT_14', 'ADV_01', 'ADV_02', 'ADV_03', 'ADV_04', 'ADV_05', 'ADV_06', 'ADV_07']
- Linear-motion lateral drift (> +-0.10 m/s) in 2/352 scenarios: ['WFR_11', 'WFR_12']

## Detailed Failure Report (8 Failed Scenarios)
### `CMD_05` — top speed flat (`Command tracking` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.4deg, vx_rmse=0.7823, lin_drift=0.0043
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.300m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.62` deg, min_h=`0.3843` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.5, 0, 0]}`
### `WRP_08` — top-speed cap behavior (`Deployment wrappers` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.6deg, vx_rmse=2.2338, lin_drift=0.0169
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.72` deg, min_h=`0.3815` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `CMB_05` — repeated 10cm obstacles + 20ms delay (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=0,M=3,m=0,ep=3], pitch_pk=12.3deg, vx_rmse=0.4391, lin_drift=0.0489
- **Reason:** `s0:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTABILITY_RECOVERED(tilt=12.7deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.270m); s1:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTABILITY_RECOVERED(tilt=12.7deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.270m); s2:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTABILITY_RECOVERED(tilt=12.7deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.270m)`
  - Seed `0`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`12.74` deg, min_h=`0.3585` m, params=`{'terrain': 'obs_seq:0.35:6:0.10', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `MAJOR` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`3.1635`s (`4` steps, `0.002`s), pos=`[5.2409, -0.0845, 0.2808]`, F_peak=`23.23` N, J_n=`0.0293` Ns
  - Seed `1`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`12.74` deg, min_h=`0.3585` m, params=`{'terrain': 'obs_seq:0.35:6:0.10', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `MAJOR` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`3.1635`s (`4` steps, `0.002`s), pos=`[5.2409, -0.0845, 0.2808]`, F_peak=`23.23` N, J_n=`0.0293` Ns
  - Seed `2`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`12.74` deg, min_h=`0.3585` m, params=`{'terrain': 'obs_seq:0.35:6:0.10', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `MAJOR` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`3.1635`s (`4` steps, `0.002`s), pos=`[5.2409, -0.0845, 0.2808]`, F_peak=`23.23` N, J_n=`0.0293` Ns
### `CMB_07` — 25deg ramp transition + sudden braking + 20ms delay (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.13deg, vx_rmse=1.076, lin_drift=0.0301
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.309m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.309m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.309m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.14` deg, min_h=`0.378` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `1`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.14` deg, min_h=`0.378` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `2`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.14` deg, min_h=`0.378` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `CMP_13` — compound high-speed + 12kg corner CG + low mu + 25deg gauntlet (`Compound worst-case` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=28.56deg, vx_rmse=2.6405, lin_drift=0.0426
- **Reason:** `s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.262m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.262m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=575N); TRANSIENT_INSTABILITY_RECOVERED(tilt=31.5deg); low_cross_leg_clear(-0.003m); low_lr_wheel_sep(0.262m)`
  - Seed `2`: fall_class=`RECOVERED`, t_fall=`None`, peak_tilt=`31.54` deg, min_h=`0.2282` m, params=`{'terrain': 'hard_gauntlet:25', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': 0.35, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`7.1305`s (`43` steps, `0.0215`s), pos=`[11.7433, 0.122, 0.1676]`, F_peak=`575.37` N, J_n=`8.9089` Ns
### `HSS_03` — obstacle at max speed (`High-speed safety` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=9.71deg, vx_rmse=3.5344, lin_drift=0.0073
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x2: FR_hip_collision<->FR_calf_collision3 fn=111N); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.325m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`9.78` deg, min_h=`0.2266` m, params=`{'terrain': 'obs_single:0.09:2.5:0.0:10.0', 'payload': [10.0, 0.0, 0.0, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`3.696`s (`41` steps, `0.0205`s), pos=`[10.0446, 0.144, 0.2757]`, F_peak=`473.57` N, J_n=`5.1239` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.688`s (`37` steps, `0.0185`s), pos=`[10.0397, -0.1555, 0.2623]`, F_peak=`110.62` N, J_n=`0.9352` Ns
### `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=25.11deg, vx_rmse=1.1869, lin_drift=0.3356
- **Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(88.5deg)@7.06s); CRITICAL_SELF_COLLISION(x1: RL_hip_collision<->RL_calf_collision3 fn=211N); low_cross_leg_clear(0.003m); low_lr_wheel_sep(0.231m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`7.06`, peak_tilt=`88.52` deg, min_h=`0.2338` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `RL_hip_collision` (RL_hip_link) <-> `RL_calf_collision3` (RL_calf_link) @ t=`6.9815`s (`30` steps, `0.015`s), pos=`[21.168, 0.147, 0.1534]`, F_peak=`210.71` N, J_n=`0.3606` Ns
### `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.98deg, vx_rmse=10.2219, lin_drift=0.3982
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=15.22m/s, mean_last_0.5s=14.82m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.274m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.3104` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`

## Worst-20 Scenarios Ranking (Operational)
| Rank | ID | Category | Status | Falls | Self-Col | Braking | Leg Sat Max | Obs Age Max (ms) | vx RMSE Max | Summary Reason |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `CMB_07` | Combined stress gauntlet | **FAIL** | 3 | 0 | FAIL | 0.002 | 20.0 | 1.076 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.5 |
| 2 | `WFR_25` | Per-wheel friction stress | **FAIL** | 1 | 1 | N/A | 0.019 | 0.0 | 1.1869 | s0:FALL_CONFIRMED(hard_tilt>=70deg(88.5deg)@7.06s); CRITICAL_SELF_COLLISION(x1: RL_hip_col |
| 3 | `WRP_08` | Deployment wrappers | **FAIL** | 1 | 0 | N/A | 0.124 | 0.0 | 2.2338 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m) |
| 4 | `CMD_05` | Command tracking | **FAIL** | 1 | 0 | N/A | 0.121 | 0.0 | 0.7823 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.300m) |
| 5 | `CMB_05` | Combined stress gauntlet | **FAIL** | 0 | 3 | N/A | 0.009 | 20.0 | 0.4391 | s0:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTA |
| 6 | `HSS_03` | High-speed safety | **FAIL** | 0 | 2 | N/A | 0.004 | 0.0 | 3.5344 | s0:CRITICAL_SELF_COLLISION(x2: FR_hip_collision<->FR_calf_collision3 fn=111N); low_cross_l |
| 7 | `CMP_13` | Compound worst-case | **FAIL** | 0 | 1 | N/A | 0.017 | 0.0 | 2.66 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.262m); s1:low_cross_leg_clear(0.007m);  |
| 8 | `WFR_26` | Per-wheel friction stress | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 10.2219 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=15.22m/s, mean_last_0.5s=14.82m/s after 5.0s zero-cmd) |
| 9 | `LAT_08` | Sensor latency stress | **WARN** | 0 | 0 | N/A | 0.203 | 20.0 | 1.4942 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.326m) |
| 10 | `CMP_06` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.171 | 20.0 | 1.5341 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.331m); s1:low_cross_leg_clear(0.018m);  |
| 11 | `PSH_05` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.072 | 0.0 | 0.1931 | s0:low_lr_wheel_sep(0.320m) |
| 12 | `ACT_04` | Actuator realism/sustained torque | **WARN** | 0 | 0 | N/A | 0.058 | 0.0 | 2.2233 | s0:low_lr_wheel_sep(0.325m) |
| 13 | `CMD_10` | Command tracking | **WARN** | 0 | 0 | N/A | 0.058 | 0.0 | 2.2233 | s0:low_lr_wheel_sep(0.325m) |
| 14 | `WFR_24` | Per-wheel friction stress | **WARN** | 0 | 0 | N/A | 0.037 | 0.0 | 5.7387 | s0:low_lr_wheel_sep(0.265m) |
| 15 | `STA_02` | Statistics/endurance | **WARN** | 0 | 0 | N/A | 0.029 | 0.0 | 0.5108 | s200:low_lr_wheel_sep(0.325m); s201:low_lr_wheel_sep(0.326m); s202:low_lr_wheel_sep(0.336m |
| 16 | `HSS_10` | High-speed safety | **WARN** | 0 | 0 | N/A | 0.018 | 0.0 | 0.4889 | s0:low_lr_wheel_sep(0.323m) |
| 17 | `TER_06` | Terrain/obstacles | **WARN** | 0 | 0 | N/A | 0.018 | 0.0 | 0.4763 | s0:low_lr_wheel_sep(0.334m) |
| 18 | `PLD_04` | Payload/CG | **WARN** | 0 | 0 | N/A | 0.017 | 0.0 | 0.5096 | s0:low_lr_wheel_sep(0.331m) |
| 19 | `WFR_28` | Per-wheel friction stress | **WARN** | 0 | 0 | N/A | 0.016 | 0.0 | 1.9959 | s0:low_lr_wheel_sep(0.322m) |
| 20 | `PSH_07` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.016 | 0.0 | 0.5814 | s0:low_lr_wheel_sep(0.324m) |

## Limitations Statement
- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.
- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.
- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.

## Scenario Results
| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |
|---|---|---|---|---|---|---|---|
| `CMD_01` | A | P1 | Command tracking | zero-command hold | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.61deg, vx_rmse=0.0002, lin_drift=0.0002 |  |
| `CMD_05` | A | P1 | Command tracking | top speed flat | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.4deg, vx_rmse=0.7823, lin_drift=0.0043 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.300m) |
| `INT_01` | A | P0 | Submission integrity | TorchScript load | **PASS** | TorchScript loaded; deterministic=True, finite=True |  |
| `INT_02` | A | P0 | Submission integrity | YAML schema validation | **PASS** | deploy.yaml schema v2 valid |  |
| `INT_03` | A | P0 | Submission integrity | agent.yaml sanity checks | **PASS** | agent.yaml sanity checks passed |  |
| `INT_04` | A | P0 | Submission integrity | 360 input / 16 output shape | **PASS** | 360->16 contract valid; max_batch_diff=4.88e-04 |  |
| `INT_05` | A | P0 | Submission integrity | 60-d one-step observation contract | **PASS** | 60-d one-step obs contract exact |  |
| `INT_06` | A | P0 | Submission integrity | history layout/order/backfill | **PASS** | History layout/order/backfill/reset verified |  |
| `INT_07` | A | P0 | Submission integrity | joint order and action scales | **PASS** | Joint order and per-joint action scales match contract |  |
| `INT_08` | A | P0 | Submission integrity | joint angle/velocity limits | **PASS** | Fixed joint angle limits (MJCF) and velocity limits (YAML) verified |  |
| `INT_09` | A | P0 | Submission integrity | actuator/effort/wheel clip/policy_dt loaded from YAML | **PASS** | Actuator (xterra2026), effort, wheel clips, wheel Kd<=1.5, policy_dt=0.02 verified |  |
| `INT_10` | A | P0 | Submission integrity | privileged-observation leak check | **PASS** | No privileged observations in actor contract |  |
| `STD_01` | A | P0 | Action std/checkpoint | training mean_action_std <0.3 gate | **PASS** | Training exploration std=0.2500 (diag <0.3, src=tensorboard:1_files); deployed deterministic repeat_diff=7.3e-02, obs_sens=13.560 |  |
| `STD_02` | A | P0 | Action std/checkpoint | trend and duration below threshold | **PASS** | Training std start=1.8735 -> end=0.2500, slope=-4.31e-19 (diagnostic) |  |
| `STD_03` | A | P0 | Action std/checkpoint | per-action-dimension std | **PASS** | Training per-dim std: mean=0.2500, min=0.2500, max=0.2500; deployed repeat_diff=7.3e-02 |  |
| `STD_04` | A | P0 | Action std/checkpoint | deterministic deployment mode | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.382, lin_drift=0.0262 | s0:low_lr_wheel_sep(0.336m) |
| `STD_05` | A | P1 | Action std/checkpoint | stochastic diagnostic comparison | **ADVISORY** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.51deg, vx_rmse=0.4058, lin_drift=0.0043 | s0:low_lr_wheel_sep(0.329m) |
| `STD_06` | A | P1 | Action std/checkpoint | action clipping frequency | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.77deg, vx_rmse=3.2764, lin_drift=0.0652 | s0:low_lr_wheel_sep(0.329m) |
| `STD_07` | A | P1 | Action std/checkpoint | action-rate/discontinuity metrics | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.92deg, vx_rmse=1.0714, lin_drift=0.0815 | s0:low_lr_wheel_sep(0.329m) |
| `STD_08` | A | P1 | Action std/checkpoint | checkpoint selection beyond reward | **PASS** | Checkpoint selection provenance artifacts found: 2 |  |
| `TIM_01` | A | P0 | Timing/runtime | 10-minute 50-Hz nominal run | **PASS** | 50 Hz nominal loop (30000 steps = 600s): p99=0.161 ms, max=0.505 ms |  |
| `TIM_02` | A | P0 | Timing/runtime | cycle time <=20 ms | **PASS** | Cycle time max=0.505 ms <= 20.0 ms, misses=0 |  |
| `TIM_03` | A | P0 | Timing/runtime | p50/p95/p99/max latency | **PASS** | Latency p50=0.122 / p95=0.130 / p99=0.161 / max=0.505 ms |  |
| `TIM_04` | A | P0 | Timing/runtime | cold-start and warm-up timing | **PASS** | Cold start first=5.766 ms (max=6.684 ms) vs warm p50=0.122 ms |  |
| `TIM_05` | A | P0 | Timing/runtime | CPU inference path (if supported) | **PASS** | Single-thread CPU inference p50=0.122 ms, p99=0.161 ms, max=0.505 ms |  |
| `TIM_06` | A | P1 | Timing/runtime | GPU/runtime path parity | **PASS** | CPU vs GPU parity max_abs=4.88e-04 (tol 2e-03), max_rel=1.09e-03 (tol 2e-03), rollout_match=True, GPU p99=0.992 ms |  |
| `TIM_07` | A | P2 | Timing/runtime | 30-minute memory/resource soak | **PASS** | Soak 90000 ticks (30.0 min sim): RSS delta=+0.0 MB, p99=0.153 ms, max=0.455 ms |  |
| `TIM_08` | A | P1 | Timing/runtime | single missed cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.27deg, vx_rmse=0.2472, lin_drift=0.0003 | s0:low_lr_wheel_sep(0.331m) |
| `TIM_09` | A | P1 | Timing/runtime | consecutive missed-cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.27deg, vx_rmse=0.241, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.331m) |
| `TIM_10` | A | P1 | Timing/runtime | jitter and reset-state tests | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.27deg, vx_rmse=0.2465, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.331m); s1:low_lr_wheel_sep(0.330m) |
| `CMD_02` | B | P1 | Command tracking | very-low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.61deg, vx_rmse=0.0323, lin_drift=0.0001 |  |
| `CMD_03` | B | P1 | Command tracking | low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.14deg, vx_rmse=0.0087, lin_drift=0.0001 |  |
| `CMD_04` | B | P1 | Command tracking | mid forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1068, lin_drift=0.0016 |  |
| `CMD_06` | B | P1 | Command tracking | ramp 0-to-top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.22deg, vx_rmse=2.5781, lin_drift=0.0206 | s0:low_lr_wheel_sep(0.323m) |
| `CMD_07` | B | P1 | Command tracking | step low-to-high | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.01deg, vx_rmse=1.4877, lin_drift=0.0064 | s0:low_lr_wheel_sep(0.329m) |
| `CMD_08` | B | P1 | Command tracking | step high-to-zero | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.34deg, vx_rmse=0.575, lin_drift=0.1951 | s0:low_lr_wheel_sep(0.297m) |
| `CMD_09` | B | P1 | Command tracking | short top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.61deg, vx_rmse=3.0386, lin_drift=0.0036 | s0:low_lr_wheel_sep(0.334m) |
| `CMD_10` | B | P1 | Command tracking | long top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=2.2233, lin_drift=0.0147 | s0:low_lr_wheel_sep(0.325m) |
| `CMD_11` | B | P1 | Command tracking | repeated accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.79deg, vx_rmse=1.8305, lin_drift=0.0007 | s0:low_lr_wheel_sep(0.324m) |
| `CMD_12` | B | P1 | Command tracking | command clamp boundary tests | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.38deg, vx_rmse=3.6041, lin_drift=0.0055 | s0:low_lr_wheel_sep(0.225m) |
| `REV_01` | B | P1 | Reverse/lateral | low reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.58deg, vx_rmse=0.0199, lin_drift=0.0009 |  |
| `REV_02` | B | P1 | Reverse/lateral | mid reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.5deg, vx_rmse=0.0995, lin_drift=0.0003 |  |
| `REV_03` | B | P1 | Reverse/lateral | reverse acceleration | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.51deg, vx_rmse=0.0984, lin_drift=0.0002 |  |
| `REV_04` | B | P1 | Reverse/lateral | reverse-to-forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.54deg, vx_rmse=0.0208, lin_drift=0.0001 |  |
| `REV_05` | B | P1 | Reverse/lateral | forward-to-reverse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.73deg, vx_rmse=0.0776, lin_drift=0.0009 | s0:low_lr_wheel_sep(0.316m) |
| `REV_06` | B | P1 | Reverse/lateral | pure lateral low | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.9deg, vx_rmse=0.0385 | s0:low_lr_wheel_sep(0.335m) |
| `REV_07` | B | P1 | Reverse/lateral | pure lateral medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.55deg, vx_rmse=0.0313 | s0:low_lr_wheel_sep(0.305m) |
| `REV_08` | B | P1 | Reverse/lateral | lateral accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.0637 | s0:low_lr_wheel_sep(0.302m) |
| `REV_09` | B | P1 | Reverse/lateral | forward+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.54deg, vx_rmse=0.2372 | s0:low_lr_wheel_sep(0.321m) |
| `REV_10` | B | P1 | Reverse/lateral | reverse+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.96deg, vx_rmse=0.1251 | s0:low_lr_wheel_sep(0.328m) |
| `TRN_01` | B | P1 | Command transitions | small steps | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.0deg, vx_rmse=0.1454, lin_drift=0.0001 |  |
| `TRN_02` | B | P1 | Command transitions | large in-range steps | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.12deg, vx_rmse=1.5718, lin_drift=0.0017 | s0:low_lr_wheel_sep(0.325m) |
| `TRN_03` | B | P1 | Command transitions | slow ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.37deg, vx_rmse=0.513, lin_drift=0.0149 | s0:low_lr_wheel_sep(0.334m) |
| `TRN_04` | B | P1 | Command transitions | fast ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.81deg, vx_rmse=0.7464, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.334m) |
| `TRN_05` | B | P1 | Command transitions | abrupt cancel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.25deg, vx_rmse=0.593, lin_drift=0.1957 | s0:low_lr_wheel_sep(0.309m) |
| `TRN_06` | B | P1 | Command transitions | brief command dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.3667, lin_drift=0.0285 | s0:low_lr_wheel_sep(0.328m) |
| `TRN_07` | B | P1 | Command transitions | extended dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.7754, lin_drift=0.0182 | s0:low_lr_wheel_sep(0.328m) |
| `TRN_08` | B | P1 | Command transitions | recovery after dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=1.8851 | s0:low_lr_wheel_sep(0.320m) |
| `TRN_09` | B | P1 | Command transitions | random bounded command schedule | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.31deg, vx_rmse=1.0498 | s0:low_lr_wheel_sep(0.264m); s1:low_lr_wheel_sep(0.286m); s2:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.244m) |
| `TRN_10` | B | P1 | Command transitions | high-speed transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.05deg, vx_rmse=2.4002, lin_drift=0.0041 | s0:low_lr_wheel_sep(0.327m) |
| `WRP_01` | B | P1 | Deployment wrappers | exact wrappers enabled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=3.1466, lin_drift=0.0048 | s0:low_lr_wheel_sep(0.339m) |
| `WRP_02` | B | P1 | Deployment wrappers | raw actor diagnostic only | **ADVISORY** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=3.1466, lin_drift=0.0048 | s0:low_lr_wheel_sep(0.339m) |
| `WRP_03` | B | P1 | Deployment wrappers | lower command clamp | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.5deg, vx_rmse=1.9005, lin_drift=0.0003 |  |
| `WRP_04` | B | P1 | Deployment wrappers | upper command clamp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.59deg, vx_rmse=5.9345, lin_drift=0.0106 | s0:low_lr_wheel_sep(0.335m) |
| `WRP_05` | B | P1 | Deployment wrappers | yaw/lat-acc envelope edge | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=3.5372 | s0:low_lr_wheel_sep(0.335m) |
| `WRP_06` | B | P1 | Deployment wrappers | roll-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.76deg, vx_rmse=0.7468, lin_drift=0.0027 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.4deg); low_lr_wheel_sep(0.327m) |
| `WRP_07` | B | P1 | Deployment wrappers | pitch-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.83deg, vx_rmse=0.6877, lin_drift=0.007 | s0:low_lr_wheel_sep(0.327m) |
| `WRP_08` | B | P1 | Deployment wrappers | top-speed cap behavior | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.6deg, vx_rmse=2.2338, lin_drift=0.0169 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m) |
| `WRP_09` | B | P1 | Deployment wrappers | hold/release ramp behavior | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.46deg, vx_rmse=0.8535, lin_drift=0.0006 |  |
| `WRP_10` | B | P1 | Deployment wrappers | reset/retrigger logic | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.1deg, vx_rmse=0.6866, lin_drift=0.0089 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=20.6deg); low_lr_wheel_sep(0.327m) |
| `YAW_01` | B | P1 | Yaw/turning | pure yaw low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.48deg, vx_rmse=0.0226 |  |
| `YAW_02` | B | P1 | Yaw/turning | pure yaw medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.35deg, vx_rmse=0.071 |  |
| `YAW_03` | B | P1 | Yaw/turning | yaw at top-speed envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.28deg, vx_rmse=3.3732 | s0:low_lr_wheel_sep(0.329m) |
| `YAW_04` | B | P1 | Yaw/turning | left turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.03deg, vx_rmse=0.1773 | s0:low_lr_wheel_sep(0.312m) |
| `YAW_05` | B | P1 | Yaw/turning | right turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.09deg, vx_rmse=0.1722 | s0:low_lr_wheel_sep(0.310m) |
| `YAW_06` | B | P1 | Yaw/turning | left/right symmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1773, pitch=5.03deg) vs mod falls=0/1 (vx_rmse=0.1722, pitch=5.09deg) | base_s0:low_lr_wheel_sep(0.312m); mod_s0:low_lr_wheel_sep(0.310m) |
| `YAW_07` | B | P1 | Yaw/turning | forward+yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.0938 |  |
| `YAW_08` | B | P1 | Yaw/turning | reverse+yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.69deg, vx_rmse=0.0661 |  |
| `YAW_09` | B | P1 | Yaw/turning | forward+lateral+yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.09deg, vx_rmse=0.2436 | s0:low_lr_wheel_sep(0.332m) |
| `YAW_10` | B | P1 | Yaw/turning | yaw reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.33deg, vx_rmse=0.1075 | s0:low_lr_wheel_sep(0.317m) |
| `YAW_11` | B | P1 | Yaw/turning | alternating yaw commands | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.06deg, vx_rmse=0.1258 | s0:low_lr_wheel_sep(0.312m) |
| `YAW_12` | B | P1 | Yaw/turning | constant-radius circles both directions | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1432, pitch=4.08deg) vs mod falls=0/1 (vx_rmse=0.1454, pitch=4.1deg) |  |
| `BDC_01` | C | P1 | Body collision | front body overhead bounce clearance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1092, lin_drift=0.0017 |  |
| `BDC_02` | C | P1 | Body collision | rear body clearance during reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.09deg, vx_rmse=0.0637, lin_drift=0.0007 |  |
| `BDC_03` | C | P1 | Body collision | left/right side body clearance in narrow corridor | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1562, lin_drift=0.0002 |  |
| `BDC_04` | C | P1 | Body collision | right-side body offset barrier | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1553, lin_drift=0.0002 |  |
| `BDC_05` | C | P1 | Body collision | underside collision over narrow center ridge | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1553, lin_drift=0.0002 |  |
| `DST_01` | C | P1 | Disturbances | small lateral impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.26deg, vx_rmse=0.1494, lin_drift=0.0017 |  |
| `DST_02` | C | P1 | Disturbances | medium lateral impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.26deg, vx_rmse=0.1496, lin_drift=0.001 |  |
| `DST_03` | C | P1 | Disturbances | large lateral impulse within envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1302, lin_drift=0.0162 | s0:low_lr_wheel_sep(0.321m) |
| `DST_04` | C | P1 | Disturbances | forward/back impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.45deg, vx_rmse=0.1874, lin_drift=0.0045 |  |
| `DST_05` | C | P1 | Disturbances | off-center lateral push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1332, lin_drift=0.0267 |  |
| `DST_06` | C | P1 | Disturbances | off-center longitudinal push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1719, lin_drift=0.0183 |  |
| `DST_07` | C | P1 | Disturbances | vertical impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.6deg, vx_rmse=0.1464, lin_drift=0.0041 |  |
| `DST_08` | C | P1 | Disturbances | leg disturbance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.26deg, vx_rmse=0.146, lin_drift=0.0064 |  |
| `DST_09` | C | P1 | Disturbances | wheel disturbance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1327, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.332m) |
| `DST_10` | C | P1 | Disturbances | sustained lateral force | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1539, lin_drift=0.0473 | s0:low_lr_wheel_sep(0.335m) |
| `DST_11` | C | P1 | Disturbances | sustained longitudinal force | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.4deg, vx_rmse=0.2073, lin_drift=0.0 |  |
| `DST_12` | C | P1 | Disturbances | push during top speed/ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.31deg, vx_rmse=3.1832, lin_drift=0.0015 | s0:low_lr_wheel_sep(0.299m) |
| `FRC_01` | C | P1 | Friction/traction | high uniform friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.34deg, vx_rmse=0.3778, lin_drift=0.0104 | s0:low_lr_wheel_sep(0.333m) |
| `FRC_02` | C | P1 | Friction/traction | nominal friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.382, lin_drift=0.0262 | s0:low_lr_wheel_sep(0.336m) |
| `FRC_03` | C | P1 | Friction/traction | low friction low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.51deg, vx_rmse=0.0097, lin_drift=0.0 |  |
| `FRC_04` | C | P1 | Friction/traction | low friction medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.34deg, vx_rmse=0.1714, lin_drift=0.005 |  |
| `FRC_05` | C | P1 | Friction/traction | low friction high speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.39deg, vx_rmse=0.3773, lin_drift=0.0018 |  |
| `FRC_06` | C | P1 | Friction/traction | left-right asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.39deg, vx_rmse=0.1601, lin_drift=0.0891 | s0:low_lr_wheel_sep(0.320m) |
| `FRC_07` | C | P1 | Friction/traction | front-rear asymmetry | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.47deg, vx_rmse=0.2194, lin_drift=0.0043 |  |
| `FRC_08` | C | P1 | Friction/traction | single-wheel low friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.0deg, vx_rmse=0.1868, lin_drift=0.048 |  |
| `FRC_09` | C | P1 | Friction/traction | diagonal pair low friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.51deg, vx_rmse=0.1615, lin_drift=0.0783 |  |
| `FRC_10` | C | P1 | Friction/traction | two adjacent low-friction wheels | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=0.2183, lin_drift=0.0055 |  |
| `FRC_11` | C | P1 | Friction/traction | sudden friction transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.0deg, vx_rmse=0.385, lin_drift=0.029 | s0:low_lr_wheel_sep(0.333m) |
| `FRC_12` | C | P1 | Friction/traction | transition during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.3581 | s0:low_lr_wheel_sep(0.297m) |
| `FTR_01` | C | P1 | Foot collision and tripping | front-left foot/wheel obstacle impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.6deg, vx_rmse=0.1548, lin_drift=0.0031 |  |
| `FTR_02` | C | P1 | Foot collision and tripping | front-right foot/wheel obstacle impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=0.1543, lin_drift=0.0026 |  |
| `FTR_03` | C | P1 | Foot collision and tripping | rear-left foot/phase-shifted impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.27deg, vx_rmse=0.2068, lin_drift=0.0086 | s0:low_lr_wheel_sep(0.310m) |
| `FTR_04` | C | P1 | Foot collision and tripping | rear-right foot/phase-shifted impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.2368, lin_drift=0.005 |  |
| `FTR_05` | C | P1 | Foot collision and tripping | foot landing on obstacle edge | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.28deg, vx_rmse=0.1732, lin_drift=0.0003 |  |
| `FTR_06` | C | P1 | Foot collision and tripping | foot landing beside raised block | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.58deg, vx_rmse=0.1653, lin_drift=0.0138 | s0:low_lr_wheel_sep(0.331m) |
| `FTR_07` | C | P1 | Foot collision and tripping | foot entering shallow depression | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.1deg, vx_rmse=0.2119, lin_drift=0.0004 |  |
| `FTR_08` | C | P1 | Foot collision and tripping | foot catching vertical obstacle face | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.35deg, vx_rmse=0.0785, lin_drift=0.002 |  |
| `OBS_01` | C | P1 | Obstacle collision avoidance | single low obstacle (5cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.16deg, vx_rmse=0.1643, lin_drift=0.0003 |  |
| `OBS_02` | C | P0 | Obstacle collision avoidance | single tall obstacle (12cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.2012, lin_drift=0.0014 |  |
| `OBS_03` | C | P1 | Obstacle collision avoidance | wide obstacle (9cm x 6m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.147, lin_drift=0.0092 | s0:low_lr_wheel_sep(0.322m) |
| `OBS_04` | C | P1 | Obstacle collision avoidance | narrow passage gap (0.75m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.52deg, vx_rmse=0.0068, lin_drift=0.0003 |  |
| `OBS_05` | C | P0 | Obstacle collision avoidance | two obstacles with tight narrow gap (0.55m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.52deg, vx_rmse=0.0068, lin_drift=0.0003 |  |
| `OBS_06` | C | P1 | Obstacle collision avoidance | staggered obstacles slalom | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.73deg, vx_rmse=0.1105, lin_drift=0.003 |  |
| `OBS_07` | C | P1 | Obstacle collision avoidance | random obstacle placements | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.61deg, vx_rmse=0.178, lin_drift=0.0065 | s0:low_lr_wheel_sep(0.335m); s1:low_lr_wheel_sep(0.340m); s2:low_lr_wheel_sep(0.315m) |
| `OBS_08` | C | P1 | Obstacle collision avoidance | left-side obstacle (10cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1755, lin_drift=0.0032 |  |
| `OBS_09` | C | P1 | Obstacle collision avoidance | right-side obstacle (10cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1804, lin_drift=0.0015 |  |
| `OBS_10` | C | P1 | Obstacle collision avoidance | obstacle during turning | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.75deg, vx_rmse=0.1382 |  |
| `PLD_01` | C | P1 | Payload/CG | nominal unloaded | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.36deg, vx_rmse=0.5136, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.304m) |
| `PLD_02` | C | P1 | Payload/CG | centered payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.39deg, vx_rmse=0.3771, lin_drift=0.0359 | s0:low_lr_wheel_sep(0.333m) |
| `PLD_03` | C | P1 | Payload/CG | minimum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.51deg, vx_rmse=0.4871, lin_drift=0.0025 | s0:low_lr_wheel_sep(0.311m) |
| `PLD_04` | C | P1 | Payload/CG | maximum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.3deg, vx_rmse=0.5096, lin_drift=0.0023 | s0:low_lr_wheel_sep(0.331m) |
| `PLD_05` | C | P1 | Payload/CG | front CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.58deg, vx_rmse=0.4558, lin_drift=0.0006 | s0:low_lr_wheel_sep(0.337m) |
| `PLD_06` | C | P1 | Payload/CG | rear CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.11deg, vx_rmse=0.3315, lin_drift=0.0046 | s0:low_lr_wheel_sep(0.335m) |
| `PLD_07` | C | P1 | Payload/CG | left CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.32deg, vx_rmse=0.3633, lin_drift=0.0346 | s0:low_lr_wheel_sep(0.332m) |
| `PLD_08` | C | P1 | Payload/CG | right CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.32deg, vx_rmse=0.361, lin_drift=0.0379 | s0:low_lr_wheel_sep(0.332m) |
| `PLD_09` | C | P1 | Payload/CG | diagonal CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.55deg, vx_rmse=0.3882, lin_drift=0.0338 | s0:low_lr_wheel_sep(0.333m) |
| `PLD_10` | C | P1 | Payload/CG | high vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.51deg, vx_rmse=0.3809, lin_drift=0.0296 | s0:low_lr_wheel_sep(0.335m) |
| `PLD_11` | C | P1 | Payload/CG | low vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.2deg, vx_rmse=0.3921, lin_drift=0.0404 | s0:low_lr_wheel_sep(0.337m) |
| `PLD_12` | C | P1 | Payload/CG | max payload+offset CG+top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.84deg, vx_rmse=3.2155, lin_drift=0.0702 | s0:low_lr_wheel_sep(0.329m) |
| `PSH_01` | C | P1 | Push-induced falls | forward push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.2369, lin_drift=0.0057 |  |
| `PSH_02` | C | P1 | Push-induced falls | backward push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1909, lin_drift=0.0201 |  |
| `PSH_03` | C | P0 | Push-induced falls | left push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.36deg, vx_rmse=0.1177, lin_drift=0.0359 | s0:low_lr_wheel_sep(0.308m) |
| `PSH_04` | C | P0 | Push-induced falls | right push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.36deg, vx_rmse=0.114, lin_drift=0.0204 | s0:low_lr_wheel_sep(0.315m) |
| `RPO_01` | C | P1 | Repeated obstacle stress | single 10cm oblique approach obstacle (20 deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.58deg, vx_rmse=0.1559, lin_drift=0.0009 | s0:low_lr_wheel_sep(0.315m) |
| `RPO_02` | C | P0 | Repeated obstacle stress | two consecutive 10cm obstacles (0.10m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.31deg, vx_rmse=0.1573, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.339m) |
| `RPO_03` | C | P0 | Repeated obstacle stress | three consecutive 10cm obstacles (0.20m interval) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.37deg, vx_rmse=0.2149, lin_drift=0.0094 |  |
| `RPO_04` | C | P0 | Repeated obstacle stress | five consecutive 10cm obstacles (0.30m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.97deg, vx_rmse=0.36, lin_drift=0.013 | s0:low_lr_wheel_sep(0.335m) |
| `TER_01` | C | P2 | Terrain/obstacles | flat baseline | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1068, lin_drift=0.0016 |  |
| `TER_02` | C | P2 | Terrain/obstacles | small roughness | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.47deg, vx_rmse=0.1082, lin_drift=0.0031 |  |
| `TER_03` | C | P2 | Terrain/obstacles | maximum training roughness | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.01deg, vx_rmse=0.1677, lin_drift=0.0027 |  |
| `TER_04` | C | P2 | Terrain/obstacles | roughness low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.52deg, vx_rmse=0.0139, lin_drift=0.0037 |  |
| `TER_05` | C | P2 | Terrain/obstacles | roughness medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.47deg, vx_rmse=0.1082, lin_drift=0.0031 |  |
| `TER_06` | C | P2 | Terrain/obstacles | roughness high speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.3deg, vx_rmse=0.4763, lin_drift=0.0082 | s0:low_lr_wheel_sep(0.334m) |
| `TER_07` | C | P2 | Terrain/obstacles | small isolated obstacle | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.89deg, vx_rmse=0.1604, lin_drift=0.0002 |  |
| `TER_08` | C | P2 | Terrain/obstacles | lower obstacle bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.96deg, vx_rmse=0.1645, lin_drift=0.0005 |  |
| `TER_09` | C | P2 | Terrain/obstacles | upper obstacle bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1745, lin_drift=0.0005 |  |
| `TER_10` | C | P2 | Terrain/obstacles | oblique obstacle approach | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.72deg, vx_rmse=0.1517, lin_drift=0.0028 | s0:low_lr_wheel_sep(0.321m) |
| `TER_11` | C | P2 | Terrain/obstacles | obstacle during turn | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.93deg, vx_rmse=0.1396 |  |
| `TER_12` | C | P2 | Terrain/obstacles | repeated uneven contacts | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.47deg, vx_rmse=0.1382, lin_drift=0.0078 | s0:low_lr_wheel_sep(0.301m) |
| `WFR_01` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.15 | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.51deg, vx_rmse=0.5903, lin_drift=0.0011 |  |
| `WFR_02` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.25 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.39deg, vx_rmse=0.3263, lin_drift=0.0026 | s0:low_lr_wheel_sep(0.339m); s1:low_lr_wheel_sep(0.339m) |
| `WFR_03` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.40 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.24deg, vx_rmse=0.2796, lin_drift=0.001 | s0:low_lr_wheel_sep(0.333m); s1:low_lr_wheel_sep(0.333m) |
| `WFR_04` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.70 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.24deg, vx_rmse=0.2543, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.330m); s1:low_lr_wheel_sep(0.330m) |
| `WFR_05` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.00 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.27deg, vx_rmse=0.242, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.330m); s1:low_lr_wheel_sep(0.330m) |
| `WFR_06` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.30 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.25deg, vx_rmse=0.2373, lin_drift=0.0003 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.328m) |
| `WFR_07` | C | P0 | Per-wheel friction stress | FL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.19deg, vx_rmse=0.325, lin_drift=0.0555 | s0:low_lr_wheel_sep(0.327m) |
| `WFR_08` | C | P0 | Per-wheel friction stress | FR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.16deg, vx_rmse=0.3259, lin_drift=0.0541 | s0:low_lr_wheel_sep(0.328m) |
| `WFR_09` | C | P0 | Per-wheel friction stress | RL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.16deg, vx_rmse=0.2043, lin_drift=0.0619 | s0:low_lr_wheel_sep(0.336m) |
| `WFR_10` | C | P0 | Per-wheel friction stress | RR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.15deg, vx_rmse=0.2074, lin_drift=0.0638 | s0:low_lr_wheel_sep(0.333m) |
| `WFR_11` | C | P0 | Per-wheel friction stress | both left wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.72deg, vx_rmse=0.2698, lin_drift=0.108 | s0:low_lr_wheel_sep(0.329m); linear_drift_diag(vy=0.108m/s, wz=0.007rad/s, lat=0.03m) |
| `WFR_12` | C | P0 | Per-wheel friction stress | both right wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.88deg, vx_rmse=0.2681, lin_drift=0.104 | s0:low_lr_wheel_sep(0.327m); linear_drift_diag(vy=0.104m/s, wz=0.007rad/s, lat=0.00m) |
| `WFR_13` | C | P0 | Per-wheel friction stress | both front wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.34deg, vx_rmse=0.3809, lin_drift=0.0004 | s0:low_lr_wheel_sep(0.336m) |
| `WFR_14` | C | P0 | Per-wheel friction stress | both rear wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.07deg, vx_rmse=0.1638, lin_drift=0.0025 | s0:low_lr_wheel_sep(0.337m) |
| `WFR_15` | C | P0 | Per-wheel friction stress | diagonally opposite wheels low friction (FL,RR=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.1deg, vx_rmse=0.2809, lin_drift=0.0141 | s0:low_lr_wheel_sep(0.337m) |
| `WFR_16` | C | P1 | Per-wheel friction stress | three wheels high (1.20) and one wheel low (RL=0.18) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.1deg, vx_rmse=0.1899, lin_drift=0.0688 | s0:low_lr_wheel_sep(0.332m) |
| `WFR_17` | C | P0 | Per-wheel friction stress | random independent friction across all four wheels | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.31deg, vx_rmse=0.2739, lin_drift=0.0121 | s0:low_lr_wheel_sep(0.329m); s1:low_lr_wheel_sep(0.331m); s2:low_lr_wheel_sep(0.330m) |
| `WFR_18` | C | P0 | Per-wheel friction stress | one wheel (FL) suddenly losing traction at t=2.5s | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.27deg, vx_rmse=0.3261, lin_drift=0.0561 | s0:low_lr_wheel_sep(0.331m) |
| `WFR_19` | C | P1 | Per-wheel friction stress | one wheel (FR) gradually losing traction (t=2.0..5.0s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.27deg, vx_rmse=0.3057, lin_drift=0.0399 | s0:low_lr_wheel_sep(0.331m) |
| `WFR_20` | C | P1 | Per-wheel friction stress | one wheel (RL) recovering traction (t=2.0..4.5s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.27deg, vx_rmse=0.2293, lin_drift=0.026 | s0:low_lr_wheel_sep(0.332m) |
| `WFR_21` | C | P0 | Per-wheel friction stress | wheel transitioning between two terrain surfaces (x=2.5m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.96deg, vx_rmse=0.1103, lin_drift=0.0002 |  |
| `WFR_22` | C | P1 | Per-wheel friction stress | front wheels on low-mu surface and rear on high-mu surface | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.01deg, vx_rmse=0.0389, lin_drift=0.0002 |  |
| `WFR_23` | C | P1 | Per-wheel friction stress | left and right wheels on surfaces with different friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.1deg, vx_rmse=0.126, lin_drift=0.0178 | s0:low_lr_wheel_sep(0.337m) |
| `RMP_01` | D | P1 | Ramp all-directional stress | 0-deg flat multi-axis baseline sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.39deg, vx_rmse=0.6712, lin_drift=0.0056 | s0:low_lr_wheel_sep(0.251m) |
| `RMP_02` | D | P1 | Ramp all-directional stress | 5-deg uphill vs downhill forward/backward | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7007, pitch=7.55deg) vs mod falls=0/1 (vx_rmse=0.735, pitch=7.4deg) | base_s0:low_lr_wheel_sep(0.313m); mod_s0:low_lr_wheel_sep(0.291m) |
| `RMP_03` | D | P1 | Ramp all-directional stress | 10-deg uphill vs downhill reverse (-1.5 m/s) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.158, pitch=8.42deg) vs mod falls=0/1 (vx_rmse=0.0653, pitch=1.7deg) |  |
| `RMP_04` | D | P1 | Ramp all-directional stress | 15-deg uphill vs downhill stationary hold (12kg corner CG) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1568, pitch=2.82deg) vs mod falls=0/1 (vx_rmse=0.1571, pitch=3.94deg) |  |
| `RMP_05` | D | P1 | Ramp all-directional stress | 20-deg uphill slow-max-reverse sweep | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.28deg, vx_rmse=4.3474, lin_drift=0.018 | s0:low_lr_wheel_sep(0.332m) |
| `RMP_06` | D | P0 | Ramp all-directional stress | 20-deg downhill reverse (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.94deg, vx_rmse=0.1878, lin_drift=0.0093 |  |
| `RMP_10` | D | P1 | Ramp all-directional stress | 20-deg cross-slope pure lateral both directions | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.0775, pitch=3.93deg) vs mod falls=0/1 (vx_rmse=0.0342, pitch=3.87deg) | base_s0:low_lr_wheel_sep(0.309m); mod_s0:low_lr_wheel_sep(0.315m) |
| `RMP_13` | D | P1 | Ramp all-directional stress | 20-deg uphill vs downhill forward + lateral | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2044, pitch=12.61deg) vs mod falls=0/1 (vx_rmse=0.5056, pitch=15.4deg) | base_s0:low_lr_wheel_sep(0.262m); mod_s0:low_lr_wheel_sep(0.271m) |
| `RMP_18` | D | P0 | Ramp all-directional stress | 3D ramp flat->25deg up->plateau->25deg down->flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.72deg, vx_rmse=1.2874, lin_drift=0.0133 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.8deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.220m) |
| `RMP_21` | D | P1 | Ramp all-directional stress | multi-inclination ramp transition (10deg -> 25deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.27deg, vx_rmse=0.5652, lin_drift=0.0 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.267m) |
| `SLP_01` | D | P1 | Slopes/ramp/lateral traverse | low uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.92deg, vx_rmse=0.2155, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.336m) |
| `SLP_02` | D | P1 | Slopes/ramp/lateral traverse | medium uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.7deg, vx_rmse=0.3556, lin_drift=0.0019 | s0:low_lr_wheel_sep(0.325m) |
| `SLP_03` | D | P1 | Slopes/ramp/lateral traverse | steep uphill low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.26deg, vx_rmse=0.1687, lin_drift=0.0415 | s0:low_lr_wheel_sep(0.318m) |
| `SLP_04` | D | P1 | Slopes/ramp/lateral traverse | steep uphill medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.48deg, vx_rmse=2.0282, lin_drift=0.029 |  |
| `SLP_05` | D | P0 | Slopes/ramp/lateral traverse | steep ramp top-speed known-fall reproduction | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.81deg, vx_rmse=6.4427, lin_drift=0.0244 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m) |
| `SLP_06` | D | P0 | Slopes/ramp/lateral traverse | same ramp with tip-control enabled | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.81deg, vx_rmse=6.4427, lin_drift=0.0244 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m) |
| `SLP_07` | D | P1 | Slopes/ramp/lateral traverse | ramp entry transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.05deg, vx_rmse=0.4403, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.257m) |
| `SLP_08` | D | P1 | Slopes/ramp/lateral traverse | crest transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.14deg, vx_rmse=0.4576, lin_drift=0.0122 | s0:low_cross_leg_clear(0.009m); low_lr_wheel_sep(0.217m) |
| `SLP_09` | D | P1 | Slopes/ramp/lateral traverse | ramp exit transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.91deg, vx_rmse=0.2562, lin_drift=0.0067 | s0:low_lr_wheel_sep(0.301m) |
| `SLP_10` | D | P1 | Slopes/ramp/lateral traverse | low downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.39deg, vx_rmse=0.1432, lin_drift=0.0004 |  |
| `SLP_11` | D | P1 | Slopes/ramp/lateral traverse | medium downhill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.51deg, vx_rmse=0.5185, lin_drift=0.0391 | s0:low_lr_wheel_sep(0.324m) |
| `SLP_12` | D | P1 | Slopes/ramp/lateral traverse | steep downhill controlled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.17deg, vx_rmse=0.9177, lin_drift=0.0056 | s0:low_cross_leg_clear(0.015m) |
| `SLP_13` | D | P1 | Slopes/ramp/lateral traverse | downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.82deg, vx_rmse=0.3473, lin_drift=0.2739 | s0:low_lr_wheel_sep(0.276m); braking_slow_settling(vx_end=0.26m/s, mean_last_0.5s=0.26m/s) |
| `SLP_14` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse left-to-right | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=1.76deg, vx_rmse=0.1608, lin_drift=0.0192 |  |
| `SLP_15` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse right-to-left | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=1.84deg, vx_rmse=0.1849, lin_drift=0.0557 |  |
| `SLP_16` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse with forward motion+yaw | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.23deg, vx_rmse=0.2152 |  |
| `TIP_01` | D | P1 | Tip control/recovery | pitch perturbation low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.0125, lin_drift=0.0001 |  |
| `TIP_02` | D | P1 | Tip control/recovery | pitch perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.08deg, vx_rmse=0.1098, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.337m) |
| `TIP_03` | D | P1 | Tip control/recovery | roll perturbation low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.14deg, vx_rmse=0.0104, lin_drift=0.0004 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.9deg) |
| `TIP_04` | D | P1 | Tip control/recovery | roll perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1204, lin_drift=0.0009 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.1deg) |
| `TIP_05` | D | P1 | Tip control/recovery | combined pitch+roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.63deg, vx_rmse=0.1219, lin_drift=0.0165 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.9deg) |
| `TIP_06` | D | P1 | Tip control/recovery | top-speed pitch perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.29deg, vx_rmse=3.0458, lin_drift=0.0042 | s0:low_lr_wheel_sep(0.325m) |
| `TIP_07` | D | P1 | Tip control/recovery | top-speed roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.25deg, vx_rmse=3.1744, lin_drift=0.0067 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.5deg); low_lr_wheel_sep(0.325m) |
| `TIP_08` | D | P0 | Tip control/recovery | known ramp fall paired baseline/modified | **WARN** | paired n=3: base falls=0/3 (vx_rmse=6.4427, pitch=11.81deg) vs mod falls=0/3 (vx_rmse=6.4427, pitch=11.81deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); base_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); base_s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); mod_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m) |
| `TIP_09` | D | P1 | Tip control/recovery | near-tip safe-state recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.33deg, vx_rmse=0.7217, lin_drift=0.037 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.1deg); low_lr_wheel_sep(0.320m) |
| `TIP_10` | D | P1 | Tip control/recovery | activation threshold sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7815, pitch=10.28deg) vs mod falls=0/1 (vx_rmse=0.5009, pitch=9.35deg) | base_s0:low_lr_wheel_sep(0.321m); mod_s0:low_lr_wheel_sep(0.317m) |
| `TIP_11` | D | P1 | Tip control/recovery | hysteresis/release test | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.86deg, vx_rmse=0.8294, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.323m) |
| `TIP_12` | D | P1 | Tip control/recovery | interaction with governor/history | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.72deg, vx_rmse=2.4938, lin_drift=0.4523 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.3deg); low_lr_wheel_sep(0.314m) |
| `ACT_01` | E | P0 | Actuator realism/sustained torque | official torque-speed curve validation | **PASS** | Official xterra2026 curve validated (hip 0-spd=38.71 Nm, knee=77.42 Nm, flipped braking verified) |  |
| `ACT_02` | E | P0 | Actuator realism/sustained torque | brief peak torque demand | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.97deg, vx_rmse=3.1317, lin_drift=0.0007 |  |
| `ACT_03` | E | P0 | Actuator realism/sustained torque | continuous demand below peak | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1054, lin_drift=0.0003 |  |
| `ACT_04` | E | P0 | Actuator realism/sustained torque | long high-knee demand | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=2.2233, lin_drift=0.0147 | s0:low_lr_wheel_sep(0.325m) |
| `ACT_05` | E | P0 | Actuator realism/sustained torque | thermal-risk proxy/continuous-limit exceedance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.98deg, vx_rmse=6.7461, lin_drift=0.0132 |  |
| `ACT_06` | E | P0 | Actuator realism/sustained torque | repeated peak bursts with recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.56deg, vx_rmse=3.4821, lin_drift=0.0 | s0:low_lr_wheel_sep(0.308m) |
| `ACT_07` | E | P1 | Actuator realism/sustained torque | working-speed curve knee | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.5275, lin_drift=0.0136 | s0:low_lr_wheel_sep(0.328m) |
| `ACT_08` | E | P1 | Actuator realism/sustained torque | low-speed high-torque bounded test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.43deg, vx_rmse=0.2992, lin_drift=0.0326 |  |
| `ACT_09` | E | P1 | Actuator realism/sustained torque | drive/brake asymmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=3.0071, pitch=4.81deg) vs mod falls=0/1 (vx_rmse=3.0071, pitch=4.81deg) | base_s0:low_lr_wheel_sep(0.294m); mod_s0:low_lr_wheel_sep(0.294m) |
| `ACT_10` | E | P1 | Actuator realism/sustained torque | acceleration saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.82deg, vx_rmse=4.2523, lin_drift=0.0392 | s0:low_lr_wheel_sep(0.335m) |
| `ACT_11` | E | P1 | Actuator realism/sustained torque | turning saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.01deg, vx_rmse=0.1538 | s0:low_lr_wheel_sep(0.328m) |
| `ACT_12` | E | P1 | Actuator realism/sustained torque | ramp ascent saturation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.96deg, vx_rmse=2.7791, lin_drift=0.0176 |  |
| `ACT_13` | E | P1 | Actuator realism/sustained torque | ramp descent/braking saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.31deg, vx_rmse=1.1123, lin_drift=0.1392 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `ACT_14` | E | P1 | Actuator realism/sustained torque | effort derating sensitivity | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.5196, pitch=3.32deg) vs mod falls=0/1 (vx_rmse=0.5193, pitch=3.32deg) | base_s0:low_lr_wheel_sep(0.323m); mod_s0:low_lr_wheel_sep(0.322m) |
| `TRQ_01` | E | P1 | Actuator torque stress | 100% official leg curve baseline (20deg climb, 12kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.43deg, vx_rmse=2.7493, lin_drift=0.0009 |  |
| `TRQ_02` | E | P1 | Actuator torque stress | 95% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.43deg, vx_rmse=2.7493, lin_drift=0.0009 |  |
| `TRQ_03` | E | P0 | Actuator torque stress | 90% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.7deg, vx_rmse=2.778, lin_drift=0.0118 |  |
| `TRQ_04` | E | P0 | Actuator torque stress | 85% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.09deg, vx_rmse=2.779, lin_drift=0.0098 |  |
| `TRQ_07` | E | P0 | Actuator torque stress | sudden step drop to 75% torque on 20deg climb | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.47deg, vx_rmse=1.3007, lin_drift=0.0138 |  |
| `TRQ_08` | E | P1 | Actuator torque stress | gradual torque ramp down to 70% over 7s | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.47deg, vx_rmse=1.2977, lin_drift=0.0138 |  |
| `TRQ_14` | E | P0 | Actuator torque stress | low-speed max plateau torque demand (25deg climb + step) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.35deg, vx_rmse=0.4234, lin_drift=0.0023 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.326m) |
| `TRQ_15` | E | P0 | Actuator torque stress | high-speed near zero-torque knee stress | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.84deg, vx_rmse=3.9701 | s0:low_lr_wheel_sep(0.328m) |
| `TRQ_19` | E | P1 | Actuator torque stress | PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.1123, pitch=20.31deg) vs mod falls=0/1 (vx_rmse=1.0224, pitch=20.46deg) | base_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); mod_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.0deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.211m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `TRQ_20` | E | P1 | Actuator torque stress | PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.1123, pitch=20.31deg) vs mod falls=0/1 (vx_rmse=1.1123, pitch=20.31deg) | base_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); mod_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `ADV_15` | F | P1 | Adversarial edge stress | single-channel IMU gyro delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.34deg, vx_rmse=0.2812, lin_drift=0.0344 | s0:low_lr_wheel_sep(0.333m) |
| `ADV_16` | F | P1 | Adversarial edge stress | single-channel projected gravity delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.55deg, vx_rmse=0.3922, lin_drift=0.0337 | s0:low_lr_wheel_sep(0.331m) |
| `DYN_01` | F | P1 | PD/dynamics sensitivity | nominal gains | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.3801, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.336m) |
| `DYN_02` | F | P1 | PD/dynamics sensitivity | lower gain bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.33deg, vx_rmse=0.1734, lin_drift=0.0009 |  |
| `DYN_03` | F | P1 | PD/dynamics sensitivity | upper gain bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.62deg, vx_rmse=0.5266, lin_drift=0.0017 | s0:low_lr_wheel_sep(0.322m) |
| `DYN_04` | F | P1 | PD/dynamics sensitivity | Kp variation only | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.98deg, vx_rmse=0.201, lin_drift=0.001 |  |
| `DYN_05` | F | P1 | PD/dynamics sensitivity | Kd variation only | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.64deg, vx_rmse=0.4455, lin_drift=0.0161 | s0:low_lr_wheel_sep(0.338m) |
| `DYN_06` | F | P2 | PD/dynamics sensitivity | joint damping variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.4165, lin_drift=0.0363 | s0:low_lr_wheel_sep(0.336m) |
| `DYN_07` | F | P2 | PD/dynamics sensitivity | friction-loss variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.458, lin_drift=0.0142 | s0:low_lr_wheel_sep(0.332m) |
| `DYN_08` | F | P2 | PD/dynamics sensitivity | link mass/inertia variation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.01deg, vx_rmse=0.3687, lin_drift=0.0019 |  |
| `DYN_09` | F | P2 | PD/dynamics sensitivity | bandwidth variation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=0.5211, lin_drift=0.0021 |  |
| `DYN_10` | F | P1 | PD/dynamics sensitivity | combined gain+derating+payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.24deg, vx_rmse=0.3254, lin_drift=0.0009 | s0:low_lr_wheel_sep(0.334m) |
| `LAT_01` | F | P1 | Sensor latency stress | 0 ms delay baseline | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.3809, lin_drift=0.0267 | s0:low_lr_wheel_sep(0.336m) |
| `LAT_02` | F | P1 | Sensor latency stress | 10 ms sub-tick observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.63deg, vx_rmse=0.4729, lin_drift=0.0273 | s0:low_lr_wheel_sep(0.336m) |
| `LAT_03` | F | P0 | Sensor latency stress | 20 ms (1-tick) observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=0.5662, lin_drift=0.0214 | s0:low_lr_wheel_sep(0.339m) |
| `LAT_04` | F | P1 | Sensor latency stress | 30 ms observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.79deg, vx_rmse=0.6278, lin_drift=0.0336 | s0:low_lr_wheel_sep(0.335m) |
| `LAT_06` | F | P0 | Sensor latency stress | variable bounded observation jitter (10..30 ms) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.53deg, vx_rmse=0.5757, lin_drift=0.0268 | s0:low_lr_wheel_sep(0.339m); s1:low_lr_wheel_sep(0.332m) |
| `LAT_07` | F | P0 | Sensor latency stress | 20 ms delay + isolated dropped & repeated frames | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.72deg, vx_rmse=0.5715, lin_drift=0.0252 | s0:low_lr_wheel_sep(0.333m); s1:low_lr_wheel_sep(0.337m) |
| `SIM_01` | F | P2 | Physics/contact sim2sim | training/eval timestep sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3875, pitch=3.93deg) vs mod falls=0/1 (vx_rmse=0.385, pitch=3.98deg) | base_s0:low_lr_wheel_sep(0.334m); mod_s0:low_lr_wheel_sep(0.336m) |
| `SIM_02` | F | P2 | Physics/contact sim2sim | integrator comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3799, pitch=3.84deg) vs mod falls=0/1 (vx_rmse=0.3799, pitch=3.84deg) | base_s0:low_lr_wheel_sep(0.335m); mod_s0:low_lr_wheel_sep(0.335m) |
| `SIM_03` | F | P2 | Physics/contact sim2sim | contact dimensionality comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1767, pitch=5.03deg) vs mod falls=0/1 (vx_rmse=0.116, pitch=4.51deg) | base_s0:low_lr_wheel_sep(0.312m); mod_s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.306m) |
| `SIM_04` | F | P2 | Physics/contact sim2sim | torsional friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.85deg, vx_rmse=0.1815 | s0:low_lr_wheel_sep(0.308m) |
| `SIM_05` | F | P2 | Physics/contact sim2sim | rolling friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.1599, lin_drift=0.0039 | s0:low_lr_wheel_sep(0.333m) |
| `SIM_06` | F | P2 | Physics/contact sim2sim | contact stiffness sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.4088, lin_drift=0.0334 | s0:low_lr_wheel_sep(0.335m) |
| `SIM_07` | F | P2 | Physics/contact sim2sim | contact damping sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.97deg, vx_rmse=0.3746, lin_drift=0.0315 | s0:low_lr_wheel_sep(0.334m) |
| `SIM_08` | F | P2 | Physics/contact sim2sim | compliant ground model | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.09deg, vx_rmse=0.4703, lin_drift=0.0202 | s0:low_lr_wheel_sep(0.339m) |
| `SIM_09` | F | P2 | Physics/contact sim2sim | collision geometry/contact point sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.81deg, vx_rmse=0.4443, lin_drift=0.0063 | s0:low_lr_wheel_sep(0.331m) |
| `SIM_10` | F | P2 | Physics/contact sim2sim | one-factor-at-a-time model mismatch | **PASS** | OFAT sim2sim sensitivity: 9/9 passed |  |
| `SNS_01` | F | P1 | Sensors/history | clean observations | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.382, lin_drift=0.0262 | s0:low_lr_wheel_sep(0.336m) |
| `SNS_02` | F | P1 | Sensors/history | low gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.3715, lin_drift=0.0374 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_03` | F | P1 | Sensors/history | high plausible gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.16deg, vx_rmse=0.3824, lin_drift=0.0129 | s0:low_lr_wheel_sep(0.335m) |
| `SNS_04` | F | P1 | Sensors/history | orientation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.395, lin_drift=0.0152 | s0:low_lr_wheel_sep(0.331m) |
| `SNS_05` | F | P1 | Sensors/history | encoder noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.86deg, vx_rmse=0.3803, lin_drift=0.0283 | s0:low_lr_wheel_sep(0.334m) |
| `SNS_06` | F | P1 | Sensors/history | encoder bias all joints | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.86deg, vx_rmse=0.3883, lin_drift=0.0167 | s0:low_lr_wheel_sep(0.338m) |
| `SNS_07` | F | P1 | Sensors/history | single-joint bias | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.03deg, vx_rmse=0.3293, lin_drift=0.0097 | s0:low_lr_wheel_sep(0.331m) |
| `SNS_08` | F | P1 | Sensors/history | velocity-estimation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.93deg, vx_rmse=0.3879, lin_drift=0.0157 | s0:low_lr_wheel_sep(0.328m) |
| `SNS_09` | F | P1 | Sensors/history | low observation delay | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.26deg, vx_rmse=0.5678, lin_drift=0.0063 |  |
| `SNS_10` | F | P1 | Sensors/history | upper plausible delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.93deg, vx_rmse=0.6052, lin_drift=0.0031 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_11` | F | P1 | Sensors/history | filter lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.83deg, vx_rmse=0.331, lin_drift=0.0047 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_12` | F | P1 | Sensors/history | timestamp jitter | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.99deg, vx_rmse=0.4617, lin_drift=0.0034 | s0:low_lr_wheel_sep(0.336m) |
| `TRQ_10` | F | P1 | Actuator torque stress | seeded random bounded torque fluctuation (72%-100%) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.99deg, vx_rmse=1.1651, lin_drift=0.0111 | s0:low_lr_wheel_sep(0.309m); s1:low_lr_wheel_sep(0.309m); s2:low_lr_wheel_sep(0.309m) |
| `ADV_01` | G | P1 | Adversarial edge stress | lateral 250N push while climbing 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.27deg, vx_rmse=0.731, lin_drift=0.0084 | s0:low_lr_wheel_sep(0.269m) |
| `ADV_02` | G | P1 | Adversarial edge stress | fwd & bwd 220N pushes while descending 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.46deg, vx_rmse=1.035, lin_drift=0.0082 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.306m) |
| `ADV_03` | G | P1 | Adversarial edge stress | 220N lateral push during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.94deg, vx_rmse=0.4838, lin_drift=0.025 | s0:low_lr_wheel_sep(0.323m) |
| `ADV_04` | G | P1 | Adversarial edge stress | 220N push during aggressive yaw (wz=1.1) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.86deg, vx_rmse=0.0522 | s0:low_lr_wheel_sep(0.298m) |
| `ADV_05` | G | P1 | Adversarial edge stress | alternating pushes during 3-axis transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.43deg, vx_rmse=0.2894 | s0:low_lr_wheel_sep(0.309m) |
| `ADV_06` | G | P1 | Adversarial edge stress | 220N push immediately after fwd->bwd command reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.12deg, vx_rmse=1.221, lin_drift=0.0348 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.9deg); low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.238m) |
| `ADV_07` | G | P1 | Adversarial edge stress | discontinuity 0 -> max -> 0 with 12kg corner CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.74deg, vx_rmse=3.8155, lin_drift=0.0106 | s0:low_lr_wheel_sep(0.290m) |
| `ADV_08` | G | P1 | Adversarial edge stress | instantaneous fwd (5.0) -> rev (-1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.47deg, vx_rmse=1.9554, lin_drift=0.0066 | s0:low_lr_wheel_sep(0.261m) |
| `ADV_09` | G | P1 | Adversarial edge stress | instantaneous left (+1.0) -> right (-1.0) lateral reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.36deg, vx_rmse=0.0513 | s0:low_lr_wheel_sep(0.273m) |
| `ADV_10` | G | P1 | Adversarial edge stress | instantaneous yaw (+1.5 -> -1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.62deg, vx_rmse=0.0562 | s0:low_lr_wheel_sep(0.309m) |
| `ADV_11` | G | P1 | Adversarial edge stress | simultaneous 3-axis step flip (vx, vy, wz) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.14deg, vx_rmse=1.3972 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.0deg); low_cross_leg_clear(0.009m); low_lr_wheel_sep(0.250m) |
| `ADV_12` | G | P1 | Adversarial edge stress | rear-left RL leg 65% torque derating during yaw turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.15deg, vx_rmse=0.1277 | s0:low_lr_wheel_sep(0.296m) |
| `ADV_13` | G | P1 | Adversarial edge stress | front-right FR leg 65% torque derating over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.84deg, vx_rmse=0.4678, lin_drift=0.0162 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=9.0deg); low_lr_wheel_sep(0.321m) |
| `ADV_14` | G | P1 | Adversarial edge stress | asymmetric left-side actuator delay (2 physics substeps) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.3786, lin_drift=0.0142 | s0:low_lr_wheel_sep(0.332m) |
| `ADV_17` | G | P1 | Adversarial edge stress | post-obstacle body oscillation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.87deg, vx_rmse=0.6927, lin_drift=0.0077 | s0:low_cross_leg_clear(0.017m); low_lr_wheel_sep(0.271m) |
| `ADV_18` | G | P1 | Adversarial edge stress | post-derating pulse recovery during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.94deg, vx_rmse=0.1077 | s0:low_lr_wheel_sep(0.296m) |
| `ADV_19` | G | P1 | Adversarial edge stress | recovery after transient 3-frame observation freeze + 20ms lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=0.5575, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.339m) |
| `ADV_20` | G | P1 | Adversarial edge stress | recovery on 20deg slope after 220N lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.99deg, vx_rmse=0.2307, lin_drift=0.0311 | s0:low_lr_wheel_sep(0.293m) |
| `BDC_06` | G | P1 | Body collision | body collision margin during climbing | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.22deg, vx_rmse=0.6856, lin_drift=0.0229 | s0:low_lr_wheel_sep(0.328m) |
| `BDC_07` | G | P1 | Body collision | body collision margin during descending | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=25.9deg, vx_rmse=0.5261, lin_drift=0.0083 | s0:low_lr_wheel_sep(0.234m) |
| `BDC_08` | G | P1 | Body collision | body collision during turning | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.8deg, vx_rmse=0.0393 |  |
| `BDC_09` | G | P0 | Body collision | sustained narrow wall scraping test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.88deg, vx_rmse=0.1562, lin_drift=0.0002 |  |
| `CMB_01` | G | P0 | Combined stress gauntlet | 25deg downhill + 20ms delay + 90% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.8deg, vx_rmse=1.1116, lin_drift=0.0126 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m) |
| `CMB_02` | G | P0 | Combined stress gauntlet | 25deg downhill + backward (-1.2) + lateral (0.6) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.02deg, vx_rmse=0.5747 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.302m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.302m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.302m) |
| `CMB_03` | G | P0 | Combined stress gauntlet | 25deg uphill + max forward + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=17.32deg, vx_rmse=6.4898 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.266m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.266m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.266m) |
| `CMB_04` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + forward + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.05deg, vx_rmse=0.3111 | s0:low_lr_wheel_sep(0.255m); s1:low_lr_wheel_sep(0.255m); s2:low_lr_wheel_sep(0.255m) |
| `CMB_05` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 20ms delay | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=0,M=3,m=0,ep=3], pitch_pk=12.3deg, vx_rmse=0.4391, lin_drift=0.0489 | s0:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTABILITY_RECOVERED(tilt=12.7deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.270m); s1:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTABILITY_RECOVERED(tilt=12.7deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.270m); s2:MAJOR_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=23N); TRANSIENT_INSTABILITY_RECOVERED(tilt=12.7deg); low_cross_leg_clear(0.001m); low_lr_wheel_sep(0.270m) |
| `CMB_06` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 85% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=12.36deg, vx_rmse=0.6162, lin_drift=0.007 | s0:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.327m); s1:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.327m); s2:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.327m) |
| `CMB_07` | G | P0 | Combined stress gauntlet | 25deg ramp transition + sudden braking + 20ms delay | **FAIL** | seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.13deg, vx_rmse=1.076, lin_drift=0.0301 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.309m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.309m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.309m) |
| `CMB_08` | G | P0 | Combined stress gauntlet | 20deg ramp transition + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=7.35deg, vx_rmse=0.2357 | s0:low_lr_wheel_sep(0.261m); s1:low_lr_wheel_sep(0.261m); s2:low_lr_wheel_sep(0.261m) |
| `CMB_09` | G | P0 | Combined stress gauntlet | one-leg (FL 75%) torque derating + 250N lateral push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.32deg, vx_rmse=0.1271, lin_drift=0.0384 | s0:low_lr_wheel_sep(0.311m); s1:low_lr_wheel_sep(0.311m); s2:low_lr_wheel_sep(0.311m) |
| `CMB_10` | G | P0 | Combined stress gauntlet | front-leg (80%) torque derating + repeated 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.43deg, vx_rmse=0.6639, lin_drift=0.0019 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.306m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.306m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.306m) |
| `CMB_11` | G | P0 | Combined stress gauntlet | rear-leg (80%) torque derating + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.31deg, vx_rmse=1.1123, lin_drift=0.1392 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `CMB_12` | G | P0 | Combined stress gauntlet | torque dip (75%) during 250N push recovery | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.2deg, vx_rmse=0.2473, lin_drift=0.0385 | s0:low_lr_wheel_sep(0.323m); s1:low_lr_wheel_sep(0.323m); s2:low_lr_wheel_sep(0.323m) |
| `CMB_13` | G | P0 | Combined stress gauntlet | 20ms delay + 85% torque + 25deg uphill traversal | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.74deg, vx_rmse=0.6501, lin_drift=0.0314 | s0:low_lr_wheel_sep(0.313m); s1:low_lr_wheel_sep(0.313m); s2:low_lr_wheel_sep(0.313m) |
| `CMB_14` | G | P0 | Combined stress gauntlet | 20ms delay + repeated 10cm obstacles + fwd+lat+yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.55deg, vx_rmse=0.2499 | s0:low_lr_wheel_sep(0.241m); s1:low_lr_wheel_sep(0.241m); s2:low_lr_wheel_sep(0.241m) |
| `CMB_15` | G | P0 | Combined stress gauntlet | sudden fwd->bwd reversal on 20deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.5deg, vx_rmse=1.3009, lin_drift=0.0193 | s0:low_lr_wheel_sep(0.324m); s1:low_lr_wheel_sep(0.324m); s2:low_lr_wheel_sep(0.324m) |
| `CMB_16` | G | P0 | Combined stress gauntlet | sudden yaw reversal while moving laterally on 15deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.69deg, vx_rmse=0.1143 | s0:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.265m); s1:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.265m); s2:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.265m) |
| `CMB_17` | G | P0 | Combined stress gauntlet | obstacles->25deg ramp + 20ms delay + 85% torque + 12kg corner CG | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.84deg, vx_rmse=0.9646, lin_drift=0.0294 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.257m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.257m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.257m) |
| `CMB_18` | G | P0 | Combined stress gauntlet | 10-35ms jitter + frame drops + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.84deg, vx_rmse=1.3051, lin_drift=0.0574 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.2deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.204m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=32.8deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.227m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.40m/s); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.213m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `CMP_01` | G | P1 | Compound worst-case | top speed+max payload | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.25deg, vx_rmse=2.815, lin_drift=0.0079 | s0:low_lr_wheel_sep(0.325m); s1:low_lr_wheel_sep(0.325m); s2:low_lr_wheel_sep(0.325m) |
| `CMP_02` | G | P1 | Compound worst-case | top speed+longitudinal CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.42deg, vx_rmse=3.2472, lin_drift=0.0258 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.327m); s2:low_lr_wheel_sep(0.327m) |
| `CMP_03` | G | P1 | Compound worst-case | top speed+lateral CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.65deg, vx_rmse=3.0576, lin_drift=0.0426 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.327m); s2:low_lr_wheel_sep(0.327m) |
| `CMP_04` | G | P1 | Compound worst-case | top speed+low friction | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.21deg, vx_rmse=3.3544, lin_drift=0.0027 |  |
| `CMP_05` | G | P1 | Compound worst-case | top speed+actuator derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.25deg, vx_rmse=2.8247, lin_drift=0.0079 | s0:low_lr_wheel_sep(0.325m); s1:low_lr_wheel_sep(0.325m); s2:low_lr_wheel_sep(0.325m) |
| `CMP_06` | G | P1 | Compound worst-case | top speed+observation delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.46deg, vx_rmse=1.5341, lin_drift=0.0121 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.331m); s1:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.331m); s2:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.331m) |
| `CMP_07` | G | P1 | Compound worst-case | top speed+gain variation | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.62deg, vx_rmse=3.8064, lin_drift=0.0154 |  |
| `CMP_08` | G | P1 | Compound worst-case | top speed+slope+CG offset | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=9.95deg, vx_rmse=6.7459, lin_drift=0.012 |  |
| `CMP_09` | G | P3 | Compound worst-case | steep ramp+low friction+derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.72deg, vx_rmse=4.9491, lin_drift=0.1509 | s0:low_lr_wheel_sep(0.211m); s1:low_lr_wheel_sep(0.211m); s2:low_lr_wheel_sep(0.211m) |
| `CMP_10` | G | P0 | Compound worst-case | lateral slope+offset payload+friction asymmetry | **PASS** | paired n=3: base falls=0/3 (vx_rmse=0.1643, pitch=1.87deg) vs mod falls=0/3 (vx_rmse=0.168, pitch=1.96deg) |  |
| `CMP_11` | G | P1 | Compound worst-case | turn+payload offset+actuator uncertainty | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.07deg, vx_rmse=0.0324 | s0:low_lr_wheel_sep(0.308m); s1:low_lr_wheel_sep(0.308m); s2:low_lr_wheel_sep(0.308m) |
| `CMP_12` | G | P1 | Compound worst-case | rough terrain+command transition+push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.73deg, vx_rmse=0.4649, lin_drift=0.0703 | s0:low_lr_wheel_sep(0.329m); s1:low_lr_wheel_sep(0.327m); s2:low_lr_wheel_sep(0.330m) |
| `CMP_13` | G | P0 | Compound worst-case | compound high-speed + 12kg corner CG + low mu + 25deg gauntlet | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=28.56deg, vx_rmse=2.6405, lin_drift=0.0426 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.262m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.262m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=575N); TRANSIENT_INSTABILITY_RECOVERED(tilt=31.5deg); low_cross_leg_clear(-0.003m); low_lr_wheel_sep(0.262m) |
| `CMP_14` | G | P0 | Compound worst-case | compound 12kg + uneven + 250N push + obs delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.57deg, vx_rmse=0.3178, lin_drift=0.017 | s0:low_lr_wheel_sep(0.306m); s1:low_lr_wheel_sep(0.315m); s2:low_lr_wheel_sep(0.310m) |
| `CMP_15` | G | P0 | Compound worst-case | compound 12kg + dense 10cm obstacles + emergency brake | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=9.2deg, vx_rmse=1.701, lin_drift=0.0208 | s0:low_lr_wheel_sep(0.337m); s1:low_lr_wheel_sep(0.318m) |
| `CMP_16` | G | P1 | Compound worst-case | held-out randomized compound obstacles + 12kg + low mu | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=12.51deg, vx_rmse=0.2459, lin_drift=0.0355 | s701:low_lr_wheel_sep(0.335m); s703:low_lr_wheel_sep(0.304m) |
| `CMP_17` | G | P1 | Compound worst-case | compound turn + 8cm obstacle + lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.43deg, vx_rmse=0.1716 | s0:low_lr_wheel_sep(0.324m) |
| `CMP_18` | G | P1 | Compound worst-case | compound 25deg slope + 12kg high CG + derating + push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.47deg, vx_rmse=0.7108, lin_drift=0.0176 | s0:low_lr_wheel_sep(0.312m) |
| `FTR_09` | G | P1 | Foot collision and tripping | foot entrapment narrow trench | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.46deg, vx_rmse=0.0809, lin_drift=0.0004 | s0:low_lr_wheel_sep(0.339m) |
| `FTR_10` | G | P1 | Foot collision and tripping | repeated foot impacts across gait timing | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.57deg, vx_rmse=0.125, lin_drift=0.0004 |  |
| `HRD_01` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (0 kg payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=6.4deg, vx_rmse=0.5825, lin_drift=0.0024 | s0:low_lr_wheel_sep(0.267m); s1:low_lr_wheel_sep(0.271m) |
| `HRD_02` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (4 kg payload) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.84deg, vx_rmse=0.5402, lin_drift=0.0083 | s0:low_lr_wheel_sep(0.267m) |
| `HRD_03` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (8 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.89deg, vx_rmse=0.5251, lin_drift=0.0057 | s0:low_lr_wheel_sep(0.268m) |
| `HRD_04` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.2deg, vx_rmse=0.5066, lin_drift=0.0136 | s0:low_lr_wheel_sep(0.273m); s1:low_lr_wheel_sep(0.283m); s2:low_lr_wheel_sep(0.299m) |
| `HRD_05` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.96deg, vx_rmse=0.7041, lin_drift=0.0132 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.0deg); low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.152m) |
| `HRD_06` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (6 kg offset CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.72deg, vx_rmse=0.5238, lin_drift=0.0016 | s0:low_lr_wheel_sep(0.295m) |
| `HRD_07` | G | P0 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.27deg, vx_rmse=0.6179, lin_drift=0.0022 | s0:low_lr_wheel_sep(0.331m); s1:low_lr_wheel_sep(0.331m); s2:low_lr_wheel_sep(0.331m) |
| `HRD_08` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp uphill+braking stop (12 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.96deg, vx_rmse=0.6236, lin_drift=0.0511 | s0:low_lr_wheel_sep(0.339m); braking_slow_settling(vx_end=0.16m/s, mean_last_0.5s=0.19m/s) |
| `HRD_09` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.41deg, vx_rmse=0.5348, lin_drift=0.0132 | s0:low_lr_wheel_sep(0.283m) |
| `HRD_10` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (6 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.18deg, vx_rmse=0.5641, lin_drift=0.0032 | s0:low_lr_wheel_sep(0.269m) |
| `HRD_11` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg centered) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.98deg, vx_rmse=0.5769, lin_drift=0.0065 | s0:low_lr_wheel_sep(0.277m); s1:low_lr_wheel_sep(0.297m); s2:low_lr_wheel_sep(0.291m) |
| `HRD_12` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg corner CG) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.91deg, vx_rmse=0.6465, lin_drift=0.0111 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.276m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.272m); s2:low_lr_wheel_sep(0.270m) |
| `HRD_13` | G | P0 | Hard gauntlet / XTerra judging | 25-deg slope + 10cm obstacles (12 kg max payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=15.76deg, vx_rmse=1.1299, lin_drift=0.0079 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.291m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.291m) |
| `HRD_14` | G | P1 | Hard gauntlet / XTerra judging | 25-deg lateral traverse + mu=0.5 (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.33deg, vx_rmse=0.0844, lin_drift=1.5162 |  |
| `HRD_15` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles + yaw turns (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.73deg, vx_rmse=0.0778 |  |
| `HRD_16` | G | P0 | Hard gauntlet / XTerra judging | 10cm obstacles + 25-deg ramp + 200N push (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.29deg, vx_rmse=0.5959, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.257m) |
| `HRD_17` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=1.5 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.25deg, vx_rmse=0.0031, lin_drift=0.0001 |  |
| `HRD_18` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=3.0 m/s (12 kg corner CG) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.36deg, vx_rmse=0.1113, lin_drift=0.0085 |  |
| `HRD_19` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=4.5 m/s (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.44deg, vx_rmse=0.4796, lin_drift=0.0016 | s0:low_lr_wheel_sep(0.334m) |
| `HRD_20` | G | P1 | Hard gauntlet / XTerra judging | linear drift check reverse vx=-1.2 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.58deg, vx_rmse=0.0866, lin_drift=0.0 |  |
| `HSS_01` | G | P1 | High-speed safety | obstacle at low speed (1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.51deg, vx_rmse=0.065, lin_drift=0.0025 |  |
| `HSS_02` | G | P1 | High-speed safety | obstacle at medium speed (3.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.3673, lin_drift=0.0219 | s0:low_lr_wheel_sep(0.307m) |
| `HSS_03` | G | P0 | High-speed safety | obstacle at max speed | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=9.71deg, vx_rmse=3.5344, lin_drift=0.0073 | s0:CRITICAL_SELF_COLLISION(x2: FR_hip_collision<->FR_calf_collision3 fn=111N); low_cross_leg_clear(-0.004m); low_lr_wheel_sep(0.325m) |
| `HSS_04` | G | P0 | High-speed safety | emergency stop before tall obstacle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.66deg, vx_rmse=0.8797, lin_drift=0.0093 | s0:low_lr_wheel_sep(0.332m) |
| `HSS_05` | G | P1 | High-speed safety | emergency stop while turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.16deg, vx_rmse=1.3663, lin_drift=0.0478 | s0:low_lr_wheel_sep(0.327m) |
| `HSS_06` | G | P1 | High-speed safety | sudden high-speed direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.95deg, vx_rmse=1.6874, lin_drift=0.0058 | s0:low_lr_wheel_sep(0.236m) |
| `HSS_07` | G | P1 | High-speed safety | obstacle immediately after acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=0.9205, lin_drift=0.0157 | s0:low_lr_wheel_sep(0.312m) |
| `HSS_08` | G | P1 | High-speed safety | obstacle after downhill/ramp descent | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.09deg, vx_rmse=0.4203, lin_drift=0.0196 | s0:low_cross_leg_clear(0.012m); low_lr_wheel_sep(0.263m) |
| `HSS_09` | G | P1 | High-speed safety | rapid left-right obstacle sequence at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.76deg, vx_rmse=0.4032, lin_drift=0.0096 | s0:low_lr_wheel_sep(0.322m) |
| `HSS_10` | G | P0 | High-speed safety | dense obstacle corridor at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.4deg, vx_rmse=0.4889, lin_drift=0.0011 | s0:low_lr_wheel_sep(0.323m) |
| `LAT_05` | G | P1 | Sensor latency stress | 40 ms stress observation delay (2 ticks) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.89deg, vx_rmse=0.6791, lin_drift=0.0251 | s0:low_lr_wheel_sep(0.325m); s1:low_lr_wheel_sep(0.325m) |
| `LAT_08` | G | P0 | Sensor latency stress | 20 ms delay + high-speed flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.95deg, vx_rmse=1.4942, lin_drift=0.0781 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.326m) |
| `LAT_09` | G | P1 | Sensor latency stress | 20 ms delay + backward motion (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.51deg, vx_rmse=0.099, lin_drift=0.0002 |  |
| `LAT_10` | G | P1 | Sensor latency stress | 20 ms delay + pure lateral motion | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.58deg, vx_rmse=0.073 | s0:low_lr_wheel_sep(0.278m) |
| `LAT_11` | G | P1 | Sensor latency stress | 20 ms delay + aggressive yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.43deg, vx_rmse=0.0851 |  |
| `LAT_12` | G | P0 | Sensor latency stress | 20 ms delay + 25deg uphill ramp climb | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.74deg, vx_rmse=0.6526, lin_drift=0.0306 | s0:low_lr_wheel_sep(0.313m) |
| `LAT_13` | G | P0 | Sensor latency stress | 20 ms delay + 25deg downhill ramp + emergency braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.7deg, vx_rmse=1.1241, lin_drift=0.0321 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.213m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.213m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.213m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s) |
| `LAT_14` | G | P0 | Sensor latency stress | 20 ms delay + repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.74deg, vx_rmse=0.4479, lin_drift=0.0035 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=13.3deg); low_cross_leg_clear(0.017m); low_lr_wheel_sep(0.335m) |
| `LAT_15` | G | P1 | Sensor latency stress | 20 ms delay + sudden fwd-to-bwd direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.65deg, vx_rmse=1.2513, lin_drift=0.0083 | s0:low_lr_wheel_sep(0.249m) |
| `LAT_16` | G | P0 | Sensor latency stress | 20 ms delay + lateral 250N push disturbance recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.196, lin_drift=0.0389 | s0:low_lr_wheel_sep(0.310m) |
| `OBS_11` | G | P1 | Obstacle collision avoidance | sudden close obstacle appearance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.1deg, vx_rmse=0.5589, lin_drift=0.0327 | s0:low_lr_wheel_sep(0.333m) |
| `OBS_12` | G | P1 | Obstacle collision avoidance | obstacle during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.09deg, vx_rmse=0.7197, lin_drift=0.0167 | s0:low_lr_wheel_sep(0.332m) |
| `OBS_13` | G | P1 | Obstacle collision avoidance | obstacle during braking | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.37deg, vx_rmse=0.4534, lin_drift=0.0264 |  |
| `OBS_14` | G | P0 | Obstacle collision avoidance | dense obstacle corridor | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.1078, lin_drift=0.0012 |  |
| `PSH_05` | G | P0 | Push-induced falls | push at high speed (5.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.72deg, vx_rmse=0.1931, lin_drift=0.0462 | s0:low_lr_wheel_sep(0.320m) |
| `PSH_06` | G | P1 | Push-induced falls | push during turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.61deg, vx_rmse=0.1254 | s0:low_lr_wheel_sep(0.307m) |
| `PSH_07` | G | P1 | Push-induced falls | push during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.1deg, vx_rmse=0.5814, lin_drift=0.0069 | s0:low_lr_wheel_sep(0.324m) |
| `PSH_08` | G | P1 | Push-induced falls | push during braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.13deg, vx_rmse=1.126, lin_drift=0.038 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.8deg); low_lr_wheel_sep(0.244m) |
| `PSH_09` | G | P0 | Push-induced falls | repeated alternating pushes | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1287, lin_drift=0.0143 | s0:low_lr_wheel_sep(0.315m) |
| `PSH_10` | G | P1 | Push-induced falls | push magnitude/phase sweep | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.44deg, vx_rmse=0.3735, lin_drift=0.0638 | s0:low_lr_wheel_sep(0.322m); s1:low_lr_wheel_sep(0.322m); s2:low_lr_wheel_sep(0.322m) |
| `REC_01` | G | P1 | Recovery/safety | near-fall recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1308, lin_drift=0.0347 | s0:low_lr_wheel_sep(0.321m) |
| `REC_02` | G | P1 | Recovery/safety | wheel-slip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.3492, lin_drift=0.0174 | s0:low_lr_wheel_sep(0.338m) |
| `REC_03` | G | P1 | Recovery/safety | obstacle-trip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.44deg, vx_rmse=0.3587, lin_drift=0.028 | s0:low_lr_wheel_sep(0.333m) |
| `REC_04` | G | P1 | Recovery/safety | abrupt-stop recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.6deg, vx_rmse=0.3032, lin_drift=0.079 | s0:low_lr_wheel_sep(0.286m) |
| `REC_05` | G | P1 | Recovery/safety | governor recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.59deg, vx_rmse=0.8854, lin_drift=0.0138 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.6deg); low_lr_wheel_sep(0.321m) |
| `REC_06` | G | P1 | Recovery/safety | sensor-transient recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.07deg, vx_rmse=0.3563, lin_drift=0.0326 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=21.0deg); low_lr_wheel_sep(0.327m) |
| `REC_07` | G | P1 | Recovery/safety | saturation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.17deg, vx_rmse=0.4774, lin_drift=0.032 | s0:low_lr_wheel_sep(0.320m) |
| `REC_08` | G | P1 | Recovery/safety | fall/termination detection | **PASS** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=3.7deg, vx_rmse=0.4944, lin_drift=1.2069 |  |
| `REC_09` | G | P1 | Recovery/safety | NaN/Inf fail-safe | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.52deg, vx_rmse=0.0297, lin_drift=0.0001 |  |
| `REC_10` | G | P1 | Recovery/safety | safe reset/invalid-input behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=62.3459, lin_drift=0.1133 | s0:low_lr_wheel_sep(0.220m) |
| `RMP_07` | G | P0 | Ramp all-directional stress | 25-deg uphill maximum permitted forward command | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.12deg, vx_rmse=7.1195, lin_drift=0.007 |  |
| `RMP_08` | G | P0 | Ramp all-directional stress | 25-deg uphill backward (-1.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.58deg, vx_rmse=0.7028, lin_drift=0.0292 | s0:low_lr_wheel_sep(0.316m) |
| `RMP_09` | G | P0 | Ramp all-directional stress | 25-deg downhill backward (-1.5 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=8.91deg, vx_rmse=0.3325, lin_drift=0.0081 | s0:low_lr_wheel_sep(0.325m); s1:low_lr_wheel_sep(0.325m) |
| `RMP_11` | G | P0 | Ramp all-directional stress | 25-deg cross-slope lateral traverse (vy=0.8 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.26deg, vx_rmse=0.0662 | s0:low_lr_wheel_sep(0.288m); s1:low_lr_wheel_sep(0.288m) |
| `RMP_12` | G | P1 | Ramp all-directional stress | 25-deg slope positive vs negative yaw (wz=+-1.2) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3526, pitch=16.38deg) vs mod falls=0/1 (vx_rmse=0.4159, pitch=17.04deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.321m); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.303m) |
| `RMP_14` | G | P1 | Ramp all-directional stress | 25-deg uphill forward + yaw (deploy lat_acc clip boundary) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.53deg, vx_rmse=0.3337 | s0:low_cross_leg_clear(0.013m); low_lr_wheel_sep(0.244m) |
| `RMP_15` | G | P1 | Ramp all-directional stress | 20-deg ramp lateral + yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.28deg, vx_rmse=0.1587 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.247m) |
| `RMP_16` | G | P0 | Ramp all-directional stress | 25-deg slope simultaneous forward + lateral + yaw | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.94deg, vx_rmse=0.1789 | s0:low_lr_wheel_sep(0.246m); s1:low_lr_wheel_sep(0.246m) |
| `RMP_17` | G | P1 | Ramp all-directional stress | 25-deg uphill sudden stop & reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.56deg, vx_rmse=2.0637, lin_drift=0.0164 | s0:low_lr_wheel_sep(0.316m) |
| `RMP_19` | G | P0 | Ramp all-directional stress | 3D 25deg ramp followed by immediate 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.48deg, vx_rmse=0.9093, lin_drift=0.0045 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.220m) |
| `RMP_20` | G | P1 | Ramp all-directional stress | 10cm obstacles followed immediately by 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.88deg, vx_rmse=1.0694, lin_drift=0.0072 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.230m) |
| `RMP_22` | G | P1 | Ramp all-directional stress | lateral movement during 3D 20deg ramp entry & plateau | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.91deg, vx_rmse=0.2935 | s0:low_lr_wheel_sep(0.275m) |
| `RPO_05` | G | P1 | Repeated obstacle stress | eight consecutive 10cm obstacles (0.50m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.85deg, vx_rmse=1.8302, lin_drift=0.0142 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.295m) |
| `RPO_06` | G | P1 | Repeated obstacle stress | six consecutive 10cm obstacles (0.75m interval, fast) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.64deg, vx_rmse=1.7796, lin_drift=0.0241 | s0:low_lr_wheel_sep(0.307m) |
| `RPO_07` | G | P1 | Repeated obstacle stress | long 10-obstacle 10cm sequence (1.00m interval) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=0.3066, lin_drift=0.0041 |  |
| `RPO_08` | G | P0 | Repeated obstacle stress | irregular alternating intervals (0.10..1.00m) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=8.48deg, vx_rmse=0.5388, lin_drift=0.0125 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.306m); s1:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.306m) |
| `RPO_09` | G | P1 | Repeated obstacle stress | repeated 10cm obstacles immediately before 20deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.88deg, vx_rmse=0.7769, lin_drift=0.003 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.247m) |
| `RPO_10` | G | P0 | Repeated obstacle stress | 10cm repeated obstacles immediately after 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.05deg, vx_rmse=0.7888, lin_drift=0.0088 | s0:low_lr_wheel_sep(0.235m) |
| `RPO_11` | G | P1 | Repeated obstacle stress | forward + yaw across 10cm sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.65deg, vx_rmse=0.1784 | s0:low_lr_wheel_sep(0.328m) |
| `RPO_12` | G | P1 | Repeated obstacle stress | pure yaw over closely spaced 10cm obstacles | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.44deg, vx_rmse=0.0725 |  |
| `RPO_13` | G | P0 | Repeated obstacle stress | sideways motion across parallel 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.94deg, vx_rmse=0.0978 | s0:low_lr_wheel_sep(0.227m) |
| `RPO_14` | G | P1 | Repeated obstacle stress | sideways + yaw across 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.4deg, vx_rmse=0.0579 | s0:low_lr_wheel_sep(0.310m) |
| `RPO_15` | G | P0 | Repeated obstacle stress | backward motion across repeated 10cm obstacles | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.1deg, vx_rmse=0.7508, lin_drift=0.0085 |  |
| `RPO_16` | G | P1 | Repeated obstacle stress | backward + yaw across repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.27deg, vx_rmse=0.0584 | s0:low_lr_wheel_sep(0.326m) |
| `RPO_17` | G | P0 | Repeated obstacle stress | simultaneous fwd + lateral + yaw over 0.30m 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.06deg, vx_rmse=0.3114 | s0:low_lr_wheel_sep(0.252m); s1:low_lr_wheel_sep(0.252m); s2:low_lr_wheel_sep(0.252m) |
| `RPO_18` | G | P1 | Repeated obstacle stress | sudden yaw reversal during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.15deg, vx_rmse=0.092 | s0:low_lr_wheel_sep(0.299m) |
| `RPO_19` | G | P1 | Repeated obstacle stress | sudden lateral reversal between 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.86deg, vx_rmse=0.4048 | s0:low_lr_wheel_sep(0.275m) |
| `STA_01` | G | P2 | Statistics/endurance | 10-seed nominal repeat | **WARN** | seeds=10, falls=0/10 (CI [0.00,0.28]), pitch_pk=4.83deg, vx_rmse=0.3743, lin_drift=0.0477 | s100:low_lr_wheel_sep(0.338m); s102:low_lr_wheel_sep(0.325m); s103:low_lr_wheel_sep(0.331m); s104:low_lr_wheel_sep(0.337m); s106:low_lr_wheel_sep(0.333m) |
| `STA_02` | G | P1 | Statistics/endurance | 20-seed high-risk repeat where feasible | **WARN** | seeds=20, falls=0/20 (CI [0.00,0.16]), pitch_pk=7.5deg, vx_rmse=0.4755, lin_drift=0.0629 | s200:low_lr_wheel_sep(0.325m); s201:low_lr_wheel_sep(0.326m); s202:low_lr_wheel_sep(0.336m); s203:low_lr_wheel_sep(0.323m); s204:low_lr_wheel_sep(0.334m) |
| `STA_08` | G | P2 | Statistics/endurance | long-duration realistic duty cycle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.11deg, vx_rmse=0.7089, lin_drift=0.0059 | s0:low_lr_wheel_sep(0.246m) |
| `TRQ_05` | G | P0 | Actuator torque stress | 80% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.11deg, vx_rmse=2.7818, lin_drift=0.0098 |  |
| `TRQ_06` | G | P1 | Actuator torque stress | 70% severe derating sensitivity (20deg climb) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.68deg, vx_rmse=2.1211, lin_drift=0.0008 |  |
| `TRQ_09` | G | P1 | Actuator torque stress | periodic torque ripple (75%-100%, 1.5Hz) over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.66deg, vx_rmse=0.7379, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.328m) |
| `TRQ_11` | G | P1 | Actuator torque stress | temporary torque pulse dip (70%) + recovery on 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.86deg, vx_rmse=0.5266, lin_drift=0.005 | s0:low_cross_leg_clear(0.012m); low_lr_wheel_sep(0.306m) |
| `TRQ_12` | G | P0 | Actuator torque stress | sudden torque drop (75%) during 25deg downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.31deg, vx_rmse=1.1398, lin_drift=0.1392 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.214m); braking_slow_settling(vx_end=0.36m/s, mean_last_0.5s=0.37m/s) |
| `TRQ_13` | G | P0 | Actuator torque stress | temporary torque dip (75%) during 250N push recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.1271, lin_drift=0.0384 | s0:low_lr_wheel_sep(0.311m) |
| `TRQ_16` | G | P1 | Actuator torque stress | single-leg FL severe derating (65% capability) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.36deg, vx_rmse=0.1122, lin_drift=0.0082 |  |
| `TRQ_17` | G | P1 | Actuator torque stress | left-side vs right-side torque derating (70%) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1079, pitch=4.23deg) vs mod falls=0/1 (vx_rmse=0.1079, pitch=4.23deg) |  |
| `TRQ_18` | G | P1 | Actuator torque stress | front vs rear leg torque asymmetry (75% on 20deg climb) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2021, pitch=11.65deg) vs mod falls=0/1 (vx_rmse=0.2018, pitch=11.66deg) | base_s0:low_lr_wheel_sep(0.307m); mod_s0:low_lr_wheel_sep(0.307m) |
| `WFR_24` | G | P0 | Per-wheel friction stress | 25deg uphill with asymmetric friction (left=0.25, right=0.85) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.53deg, vx_rmse=5.7387, lin_drift=1.7065 | s0:low_lr_wheel_sep(0.265m) |
| `WFR_25` | G | P0 | Per-wheel friction stress | 25deg downhill with low rear-wheel friction (0.20) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=25.11deg, vx_rmse=1.1869, lin_drift=0.3356 | s0:FALL_CONFIRMED(hard_tilt>=70deg(88.5deg)@7.06s); CRITICAL_SELF_COLLISION(x1: RL_hip_collision<->RL_calf_collision3 fn=211N); low_cross_leg_clear(0.003m); low_lr_wheel_sep(0.231m) |
| `WFR_26` | G | P0 | Per-wheel friction stress | 25deg downhill braking with low friction (0.25) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.98deg, vx_rmse=10.2219, lin_drift=0.3982 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=15.22m/s, mean_last_0.5s=14.82m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.274m) |
| `WFR_27` | G | P0 | Per-wheel friction stress | 20deg cross-slope traversal with left-right friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.95deg, vx_rmse=0.212 | s0:low_lr_wheel_sep(0.278m) |
| `WFR_28` | G | P0 | Per-wheel friction stress | repeated 10cm obstacles with one low-friction wheel (FL=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.36deg, vx_rmse=1.9959, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.322m) |
| `WFR_29` | G | P0 | Per-wheel friction stress | forward + lateral + yaw with diagonal friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.61deg, vx_rmse=0.259 | s0:low_lr_wheel_sep(0.301m) |
| `WFR_30` | G | P0 | Per-wheel friction stress | 20ms observation delay + sudden FL traction loss | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.3186, lin_drift=0.0545 | s0:low_lr_wheel_sep(0.320m) |
| `WFR_31` | G | P0 | Per-wheel friction stress | 80% torque derating + asymmetric wheel friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.08deg, vx_rmse=0.2887, lin_drift=0.007 | s0:low_lr_wheel_sep(0.335m) |
| `WFR_32` | G | P0 | Per-wheel friction stress | sudden command reversal (4.0->-1.5) while FR has low traction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.84deg, vx_rmse=1.7955, lin_drift=0.0138 | s0:low_lr_wheel_sep(0.270m) |
| `STA_03` | H | P2 | Statistics/endurance | mean/median/std/p5/p95/worst case | **PASS** | Aggregated across 602 runs: vx_rmse mean=1.0614 p95=3.9624 max=62.3459 |  |
| `STA_04` | H | P2 | Statistics/endurance | fall-rate uncertainty interval | **PASS** | Overall fall rate 2/602 = 0.003, Wilson 95% CI [0.0009, 0.012] |  |
| `STA_05` | H | P2 | Statistics/endurance | trip/min and recovery distribution | **PASS** | Trips/min mean=3.6027 p95=12.024; recovery_s mean=0.138 max=5.88 |  |
| `STA_06` | H | P2 | Statistics/endurance | actuator saturation distribution | **PASS** | Saturation mean=0.1447 p95=0.234; calf 5s RMS max=20.908 Nm |  |
| `STA_07` | H | P2 | Statistics/endurance | scenario-specific tracking/stability results | **PASS** | Category pass summary computed across 33 simulation categories |  |
| `STA_09` | H | P0 | Statistics/endurance | post-change regression suite | **SKIPPED** | No --baseline-report provided; pass --baseline-report <prev/report.json> for structured regression diff. |  |
| `STA_10` | H | P0 | Statistics/endurance | immutable report/hashes/seeds/config | **PASS** | Immutable report bundle, SHA-256 hashes, provenance, thresholds, and seeds generated |  |
