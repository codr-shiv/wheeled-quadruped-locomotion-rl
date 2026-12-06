# XTerra DHAV-1W Sim Safety & Self-Collision Readiness Report

## Overall Hardware-Readiness Verdict: **SAFETY_FAIL**

### Independent Evaluation Verdicts
| Component | Verdict | Gate | Scope / Outcome |
|---|---|---|---|
| 1. Self-Collision Verdict | **FAIL** | `G_SELF_COLLISION` | PROHIBITED_SELF contacts only (`6` eps / `84` op rollouts) |
| 2. Fall / Stability Verdict | **FAIL** | `G_FALL_STABILITY` | Operational falls=`3` (failed=['CMD_05', 'WFR_25', 'WRP_08'], warned=6) |
| 3. Braking-Performance Verdict | **FAIL** | `G_BRAKING` | Brake-to-zero settling (`11` checks: failed=['HRD_08', 'WFR_26'], warned=8) |
| 4. Overall Hardware-Readiness Verdict | **SAFETY_FAIL** | `G1..G12` + `G_*` | Full qualification bundle (`G_SELF_COLLISION = PASS` does NOT imply overall PASS) |

- **Date (UTC):** `2026-12-06T09:41:39Z`
- **Threshold Calibration Version:** `2.2.0-xterra-selfcol-refined` (Collision Mode: `self_only`)
- **Git Commit / Branch:** `5b799198e900693efa87e807862de6c18158650a` (`seedha_chalan_master`, dirty=`True`)
- **Policy SHA-256:** `a726f604783970be3c6bb01d2b931a0983fa55541dac1e51777b452d12e7d95e`
- **Scenarios Executed:** `48 / 462` (PASS=`8`, WARN=`35`, FAIL=`5`, ADVISORY=`0`, SKIPPED=`0`, UNEXECUTED=`414`)
- **Fast Mode:** `False` | **Actuator Law:** `xterra2026` | **Wall Time:** `110.7s`
- **Operational vs Deliberate Recovery Counts:** operational=`48` scenarios (`84` rollouts); deliberate recovery=`0` (`[]`)

### Combined Stress, Actuator Saturation & Sensor Delay Summaries
- **Combined Stress Gauntlet (`CMB_01..18`):** total=`7`, PASS=`0`, WARN=`7`, FAIL=`0` (`[]`), falls=`0`, self_collisions=`0`
- **Actuator Saturation Summary (`84` rollouts):** leg_sat mean=`0.0047`, max=`0.1202`, longest_streak=`5.86s`, multi_leg_max=`0.4`
- **Sensor Delay Summary (`15` delayed rollouts):** failures=`[]`, falls=`[]`, max_obs_age=`61.0ms`, mean_obs_age=`20.56ms`

### Self-Collision Verdict & Executive Safety Telemetry
- **Unintended Self-Collisions Experienced?** **YES** (`total=6`, `CRITICAL=6`, `MAJOR=0`, `MINOR=0`, `collision_free_rollouts=98.81%`)
- **Rollout Fall Classifications:** `{'UNRECOVERABLE': 2, 'NOMINAL': 69, 'RECOVERED': 12, 'FALL_CONFIRMED': 1}`
- **External Contacts (Diagnostic Only — Excluded from Verdict):** `8426` (`{'LEG_GROUND_IMPACT': 8422, 'OBSTACLE_LEG_IMPACT': 4}`; intended wheel-ground steps: `7805793`)

### Artifact Hashes (SHA-256)
| Artifact | Path | SHA-256 |
|---|---|---|
| `final_pt` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt` | `a726f604783970be3c6bb01d2b931a0983fa55541dac1e51777b452d12e7d95e` |
| `deploy_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/deploy.yaml` | `e190c797a59e7a275a2e1b7fb3bb66419ccde56f8f46df4ac99578dab24bac49` |
| `agent_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/agent.yaml` | `e55aee2804d499ba2738b3a28e8b0183abbe72f88391ef41ff21f5309f4fff4b` |
| `checkpoint_pt` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final_weights.pt` | `bb11734c31070a769ba1b884007f7dc12ba9ec61ef2f2a1466089d12199cbcc4` |
| `raw_policy_pt` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final_unclamped.pt` | `5aa38306ff7676723802345abd1255c38450a95321e0f566a219112848b03e94` |
| `tip_control_policy_pt` | `None` | `None` |
| `dhav1w_xml` | `/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` | `3b365e6e782a8896450bbb1e1e29cdb5ce546940430e18c1f276eabd6ccf654d` |
| `train_log_dir` | `None` | — |

## Mandatory & Diagnostic Gates (G_SELF_COLLISION, G1–G12)
| Gate | Tier | Status | Executed | Failed | Warned | Details |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 48 | 1 | 0 | PROHIBITED_SELF only (major_is_fail=True; external obstacle/ground contacts excluded) |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 48 | 3 | 6 | Operational fall & attitude stability (slope-aware terrain orientation; decoupled from braking speed lag) |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 11 | 2 | 8 | Terminal brake-to-zero settling (warn > 0.15 m/s, fail >= 0.45 m/s) |
| `G1_Integrity` | SAFETY_GATE | **NOT RUN** | 0 | 0 | 0 | OK |
| `G2_Timing_50Hz` | SAFETY_GATE | **NOT RUN** | 0 | 0 | 0 | OK |
| `G3_StdDiagnostic` | DIAGNOSTIC | **NOT RUN** | 0 | 0 | 0 | Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 48 | 5 | 35 | CMD_05, HRD_08, WFR_25, WFR_26, WRP_08 |
| `G5_TrackingDiagnostic` | DIAGNOSTIC | **FAIL** | 1 | 1 | 0 | Velocity tracking / drift / transition safety & warnings |
| `G6_Actuators_Sustained` | SAFETY_GATE | **WARN** | 1 | 0 | 1 | Torque-duty proxy ONLY (no continuous thermal rating supplied) |
| `G7_KnownRamp_TipControl` | SAFETY_GATE | **WARN** | 3 | 0 | 3 | OK |
| `G8_LateralSlope` | SAFETY_GATE | **NOT RUN** | 0 | 0 | 0 | OK |
| `G9_Robustness` | SAFETY_GATE | **WARN** | 29 | 0 | 24 | OK |
| `G10_Reproducibility` | SAFETY_GATE | **PASS** | 48 | 0 | 0 | Thresholds v2.2.0-xterra-selfcol-refined, sha256/seed provenance captured |
| `G11_LinearDrift_lt_0.10` | DIAGNOSTIC | **PASS** | 38 | 0 | 0 | warn(> +-0.10 m/s lateral drift)=0/38 |
| `G12_HardGauntlet_XTerra` | SAFETY_GATE | **FAIL** | 4 | 1 | 3 | HRD_08 |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **WARN** | 7 | 0 | 7 | Combined multi-stress gauntlet scenarios (Phase 5) |

## Category Coverage & Results Matrix
| Category | Registered | Executed | PASS | WARN | FAIL | ADVISORY |
|---|---:|---:|---:|---:|---:|---:|
| Submission integrity | 10 | 0 | 0 | 0 | 0 | 0 |
| Timing/runtime | 10 | 0 | 0 | 0 | 0 | 0 |
| Command tracking | 12 | 1 | 0 | 0 | 1 | 0 |
| Reverse/lateral | 10 | 0 | 0 | 0 | 0 | 0 |
| Yaw/turning | 12 | 0 | 0 | 0 | 0 | 0 |
| Command transitions | 10 | 0 | 0 | 0 | 0 | 0 |
| Payload/CG | 12 | 0 | 0 | 0 | 0 | 0 |
| Friction/traction | 12 | 0 | 0 | 0 | 0 | 0 |
| Terrain/obstacles | 12 | 0 | 0 | 0 | 0 | 0 |
| Slopes/ramp/lateral traverse | 16 | 9 | 3 | 6 | 0 | 0 |
| Tip control/recovery | 12 | 1 | 0 | 1 | 0 | 0 |
| Disturbances | 12 | 0 | 0 | 0 | 0 | 0 |
| Actuator realism/sustained torque | 14 | 1 | 0 | 1 | 0 | 0 |
| PD/dynamics sensitivity | 10 | 0 | 0 | 0 | 0 | 0 |
| Sensors/history | 12 | 0 | 0 | 0 | 0 | 0 |
| Action std/checkpoint | 8 | 0 | 0 | 0 | 0 | 0 |
| Deployment wrappers | 10 | 1 | 0 | 0 | 1 | 0 |
| Physics/contact sim2sim | 10 | 0 | 0 | 0 | 0 | 0 |
| Compound worst-case | 18 | 1 | 0 | 1 | 0 | 0 |
| Recovery/safety | 10 | 0 | 0 | 0 | 0 | 0 |
| Statistics/endurance | 10 | 0 | 0 | 0 | 0 | 0 |
| Hard gauntlet / XTerra judging | 20 | 4 | 0 | 3 | 1 | 0 |
| Obstacle collision avoidance | 14 | 0 | 0 | 0 | 0 | 0 |
| Foot collision and tripping | 10 | 0 | 0 | 0 | 0 | 0 |
| Body collision | 9 | 2 | 0 | 2 | 0 | 0 |
| Push-induced falls | 10 | 0 | 0 | 0 | 0 | 0 |
| High-speed safety | 10 | 2 | 0 | 2 | 0 | 0 |
| Repeated obstacle stress | 19 | 1 | 0 | 1 | 0 | 0 |
| Ramp all-directional stress | 22 | 10 | 4 | 6 | 0 | 0 |
| Sensor latency stress | 16 | 1 | 0 | 1 | 0 | 0 |
| Actuator torque stress | 20 | 4 | 1 | 3 | 0 | 0 |
| Combined stress gauntlet | 18 | 7 | 0 | 7 | 0 | 0 |
| Adversarial edge stress | 20 | 1 | 0 | 1 | 0 | 0 |
| Per-wheel friction stress | 32 | 2 | 0 | 0 | 2 | 0 |

## Blockers, Warnings & Explicit Restrictions
- BLOCKER: G_SELF_COLLISION failed (1 scenarios: ['WFR_25'])
- BLOCKER: G_FALL_STABILITY failed (3 scenarios: ['CMD_05', 'WFR_25', 'WRP_08'])
- BLOCKER: G_BRAKING failed (2 scenarios: ['HRD_08', 'WFR_26'])
- BLOCKER: G4_Safety failed (5 scenarios: ['CMD_05', 'HRD_08', 'WFR_25', 'WFR_26', 'WRP_08'])
- BLOCKER: G12_HardGauntlet_XTerra failed (1 scenarios: ['HRD_08'])
- BLOCKER: P0 critical scenarios failed (2): ['WFR_25', 'WFR_26']
- Partial scenario coverage (48/462 executed); unexecuted scenarios remain open.
- Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).
- Class 2 warnings in 35 scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): ['ACT_13', 'ADV_02', 'BDC_06', 'BDC_07', 'CMB_01', 'CMB_02', 'CMB_05', 'CMB_07', 'CMB_08', 'CMB_11', 'CMB_18', 'CMP_13', 'HRD_05', 'HRD_06', 'HRD_07']

## Detailed Failure Report (5 Failed Scenarios)
### `CMD_05` — top speed flat (`Command tracking` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.41deg, vx_rmse=0.4852, lin_drift=0.0071
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.292m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.47` deg, min_h=`0.387` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.0, 0, 0]}`
### `WRP_08` — top-speed cap behavior (`Deployment wrappers` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.28deg, vx_rmse=2.2869, lin_drift=0.0043
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.288m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.35` deg, min_h=`0.3865` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `HRD_08` — 25-deg ramp uphill+braking stop (12 kg corner CG) (`Hard gauntlet / XTerra judging` | P1)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.56deg, vx_rmse=0.6568, lin_drift=0.0217
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.51m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.326m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`21.56` deg, min_h=`0.3765` m, params=`{'terrain': 'ramp:25:8:6:6', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=6,M=0,m=0,ep=6], pitch_pk=24.65deg, vx_rmse=2.103, lin_drift=0.9386
- **Reason:** `s0:FALL_CONFIRMED(trunk_critical_impact@8.46s); CRITICAL_SELF_COLLISION(x6: trunk_front_left_collision<->FL_thigh_collision1 fn=9580N); low_cross_leg_clear(-0.021m); low_lr_wheel_sep(0.221m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`8.46`, peak_tilt=`35.96` deg, min_h=`0.2102` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`8.411`s (`99` steps, `0.0495`s), pos=`[32.9734, 1.7025, 0.1272]`, F_peak=`9579.57` N, J_n=`315.7871` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_wheel_collision` (FL_wheel) <-> `RL_wheel_collision` (RL_wheel) @ t=`8.4265`s (`68` steps, `0.034`s), pos=`[33.1848, 1.5985, 0.0871]`, F_peak=`1233.73` N, J_n=`20.5768` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_thigh_collision1` (FL_thigh_link) <-> `RL_calf_collision3` (RL_calf_link) @ t=`8.423`s (`49` steps, `0.0245`s), pos=`[33.0633, 1.6876, 0.1193]`, F_peak=`813.66` N, J_n=`10.8229` Ns
### `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=24.39deg, vx_rmse=11.9448, lin_drift=0.096
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=17.20m/s, mean_last_0.5s=17.26m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.308m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.2666` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`

## Worst-20 Scenarios Ranking (Operational)
| Rank | ID | Category | Status | Falls | Self-Col | Braking | Leg Sat Max | Obs Age Max (ms) | vx RMSE Max | Summary Reason |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `WFR_25` | Per-wheel friction stress | **FAIL** | 1 | 6 | N/A | 0.010 | 0.0 | 2.103 | s0:FALL_CONFIRMED(trunk_critical_impact@8.46s); CRITICAL_SELF_COLLISION(x6: trunk_front_le |
| 2 | `WRP_08` | Deployment wrappers | **FAIL** | 1 | 0 | N/A | 0.120 | 0.0 | 2.2869 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.288m) |
| 3 | `CMD_05` | Command tracking | **FAIL** | 1 | 0 | N/A | 0.117 | 0.0 | 0.4852 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.292m) |
| 4 | `HRD_08` | Hard gauntlet / XTerra judging | **FAIL** | 0 | 0 | FAIL | 0.001 | 0.0 | 0.6568 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.51m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd);  |
| 5 | `WFR_26` | Per-wheel friction stress | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 11.9448 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=17.20m/s, mean_last_0.5s=17.26m/s after 5.0s zero-cmd) |
| 6 | `CMP_13` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.013 | 0.0 | 3.0116 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.315m); s1:low_cross_leg_clear(0.007m);  |
| 7 | `HSS_03` | High-speed safety | **WARN** | 0 | 0 | N/A | 0.009 | 0.0 | 2.7726 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.324m) |
| 8 | `CMB_05` | Combined stress gauntlet | **WARN** | 0 | 0 | N/A | 0.009 | 20.0 | 0.4689 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=18.4deg); low_cross_leg_clear(0.007m); low_lr_whee |
| 9 | `RMP_19` | Ramp all-directional stress | **WARN** | 0 | 0 | N/A | 0.004 | 0.0 | 0.9258 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.276m) |
| 10 | `HSS_08` | High-speed safety | **WARN** | 0 | 0 | N/A | 0.004 | 0.0 | 0.3708 | s0:low_lr_wheel_sep(0.292m) |
| 11 | `RMP_22` | Ramp all-directional stress | **WARN** | 0 | 0 | N/A | 0.004 | 0.0 | 0.1766 | s0:low_lr_wheel_sep(0.236m) |
| 12 | `SLP_08` | Slopes/ramp/lateral traverse | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.3477 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.266m) |
| 13 | `RPO_10` | Repeated obstacle stress | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.8005 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.2deg); low_cross_leg_clear(0.014m); low_lr_whee |
| 14 | `SLP_07` | Slopes/ramp/lateral traverse | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.4507 | s0:low_lr_wheel_sep(0.291m) |
| 15 | `CMB_18` | Combined stress gauntlet | **WARN** | 0 | 0 | WARN | 0.003 | 61.0 | 1.1572 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.223m); braking_slow_settling(vx_end=0.3 |
| 16 | `HRD_06` | Hard gauntlet / XTerra judging | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.4944 | s0:low_lr_wheel_sep(0.241m) |
| 17 | `HRD_05` | Hard gauntlet / XTerra judging | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.892 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.2deg); low_lr_wheel_sep(0.221m) |
| 18 | `LAT_13` | Sensor latency stress | **WARN** | 0 | 0 | WARN | 0.002 | 20.0 | 1.101 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.233m); braking_slow_settling(vx_end=0.3 |
| 19 | `TRQ_12` | Actuator torque stress | **WARN** | 0 | 0 | WARN | 0.002 | 0.0 | 1.1484 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.3 |
| 20 | `SLP_06` | Slopes/ramp/lateral traverse | **WARN** | 0 | 0 | N/A | 0.001 | 0.0 | 4.6308 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(0.007m); low_lr_whee |

## Limitations Statement
- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.
- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.
- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.

## Scenario Results
| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |
|---|---|---|---|---|---|---|---|
| `CMD_05` | A | P1 | Command tracking | top speed flat | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.41deg, vx_rmse=0.4852, lin_drift=0.0071 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.292m) |
| `WRP_08` | B | P1 | Deployment wrappers | top-speed cap behavior | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.28deg, vx_rmse=2.2869, lin_drift=0.0043 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.288m) |
| `RMP_02` | D | P1 | Ramp all-directional stress | 5-deg uphill vs downhill forward/backward | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7573, pitch=4.3deg) vs mod falls=0/1 (vx_rmse=0.8181, pitch=9.36deg) | mod_s0:low_lr_wheel_sep(0.333m) |
| `RMP_03` | D | P1 | Ramp all-directional stress | 10-deg uphill vs downhill reverse (-1.5 m/s) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.0879, pitch=7.28deg) vs mod falls=0/1 (vx_rmse=0.0624, pitch=1.37deg) |  |
| `RMP_04` | D | P1 | Ramp all-directional stress | 15-deg uphill vs downhill stationary hold (12kg corner CG) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1575, pitch=2.51deg) vs mod falls=0/1 (vx_rmse=0.1561, pitch=5.59deg) |  |
| `RMP_06` | D | P0 | Ramp all-directional stress | 20-deg downhill reverse (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.31deg, vx_rmse=0.1477, lin_drift=0.0066 |  |
| `RMP_13` | D | P1 | Ramp all-directional stress | 20-deg uphill vs downhill forward + lateral | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2212, pitch=11.69deg) vs mod falls=0/1 (vx_rmse=0.2759, pitch=16.78deg) | base_s0:low_lr_wheel_sep(0.269m); mod_s0:low_lr_wheel_sep(0.270m) |
| `RMP_18` | D | P0 | Ramp all-directional stress | 3D ramp flat->25deg up->plateau->25deg down->flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=25.54deg, vx_rmse=1.0987, lin_drift=0.0169 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.7deg); low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.268m) |
| `RMP_21` | D | P1 | Ramp all-directional stress | multi-inclination ramp transition (10deg -> 25deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.6deg, vx_rmse=0.5128, lin_drift=0.0078 | s0:low_cross_leg_clear(0.016m); low_lr_wheel_sep(0.260m) |
| `SLP_05` | D | P0 | Slopes/ramp/lateral traverse | steep ramp top-speed known-fall reproduction | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.35deg, vx_rmse=5.6438, lin_drift=0.02 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.327m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.327m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.327m) |
| `SLP_06` | D | P0 | Slopes/ramp/lateral traverse | same ramp with tip-control enabled | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=28.2deg, vx_rmse=4.6308, lin_drift=0.0257 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m) |
| `SLP_07` | D | P1 | Slopes/ramp/lateral traverse | ramp entry transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.71deg, vx_rmse=0.4507, lin_drift=0.0099 | s0:low_lr_wheel_sep(0.291m) |
| `SLP_08` | D | P1 | Slopes/ramp/lateral traverse | crest transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.57deg, vx_rmse=0.3477, lin_drift=0.0327 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.266m) |
| `SLP_09` | D | P1 | Slopes/ramp/lateral traverse | ramp exit transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.2deg, vx_rmse=0.1122, lin_drift=0.0054 | s0:low_lr_wheel_sep(0.313m) |
| `SLP_10` | D | P1 | Slopes/ramp/lateral traverse | low downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.2deg, vx_rmse=0.0349, lin_drift=0.0001 |  |
| `SLP_11` | D | P1 | Slopes/ramp/lateral traverse | medium downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.66deg, vx_rmse=0.1761, lin_drift=0.028 |  |
| `SLP_12` | D | P1 | Slopes/ramp/lateral traverse | steep downhill controlled | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.74deg, vx_rmse=0.6176, lin_drift=0.0256 |  |
| `SLP_13` | D | P1 | Slopes/ramp/lateral traverse | downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.95deg, vx_rmse=0.4332, lin_drift=0.308 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.241m); braking_slow_settling(vx_end=0.25m/s, mean_last_0.5s=0.25m/s) |
| `TIP_08` | D | P0 | Tip control/recovery | known ramp fall paired baseline/modified | **WARN** | paired n=3: base falls=0/3 (vx_rmse=5.6438, pitch=14.35deg) vs mod falls=0/3 (vx_rmse=4.6308, pitch=28.2deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.327m); base_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.327m); base_s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.327m); mod_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m); mod_s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m) |
| `ACT_13` | E | P1 | Actuator realism/sustained torque | ramp descent/braking saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.45deg, vx_rmse=1.1386, lin_drift=0.0922 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s) |
| `TRQ_08` | E | P1 | Actuator torque stress | gradual torque ramp down to 70% over 7s | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.65deg, vx_rmse=1.1449, lin_drift=0.0301 |  |
| `TRQ_19` | E | P1 | Actuator torque stress | PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.1386, pitch=22.45deg) vs mod falls=0/1 (vx_rmse=1.152, pitch=22.45deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.33m/s, mean_last_0.5s=0.33m/s) |
| `TRQ_20` | E | P1 | Actuator torque stress | PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.1386, pitch=22.45deg) vs mod falls=0/1 (vx_rmse=1.1386, pitch=22.45deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s) |
| `ADV_02` | G | P1 | Adversarial edge stress | fwd & bwd 220N pushes while descending 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.82deg, vx_rmse=0.7833, lin_drift=0.0636 | s0:low_lr_wheel_sep(0.271m) |
| `BDC_06` | G | P1 | Body collision | body collision margin during climbing | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.02deg, vx_rmse=0.7229, lin_drift=0.0131 | s0:low_lr_wheel_sep(0.287m) |
| `BDC_07` | G | P1 | Body collision | body collision margin during descending | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.83deg, vx_rmse=0.469, lin_drift=0.0045 | s0:low_lr_wheel_sep(0.302m) |
| `CMB_01` | G | P0 | Combined stress gauntlet | 25deg downhill + 20ms delay + 90% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.45deg, vx_rmse=0.9471, lin_drift=0.1011 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.308m); s1:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.308m); s2:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.308m) |
| `CMB_02` | G | P0 | Combined stress gauntlet | 25deg downhill + backward (-1.2) + lateral (0.6) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.86deg, vx_rmse=0.1211 | s0:low_lr_wheel_sep(0.275m); s1:low_lr_wheel_sep(0.275m); s2:low_lr_wheel_sep(0.275m) |
| `CMB_05` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=16.23deg, vx_rmse=0.4689, lin_drift=0.0323 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=18.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.334m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=18.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.334m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=18.4deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.334m) |
| `CMB_07` | G | P0 | Combined stress gauntlet | 25deg ramp transition + sudden braking + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=21.17deg, vx_rmse=1.0514, lin_drift=0.0475 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.321m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.321m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.321m) |
| `CMB_08` | G | P0 | Combined stress gauntlet | 20deg ramp transition + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=18.48deg, vx_rmse=0.1226 | s0:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.248m); s1:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.248m); s2:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.248m) |
| `CMB_11` | G | P0 | Combined stress gauntlet | rear-leg (80%) torque derating + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.45deg, vx_rmse=1.1386, lin_drift=0.0922 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s) |
| `CMB_18` | G | P0 | Combined stress gauntlet | 10-35ms jitter + frame drops + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.85deg, vx_rmse=1.1246, lin_drift=0.1173 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.223m); braking_slow_settling(vx_end=0.35m/s, mean_last_0.5s=0.35m/s); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.220m); braking_slow_settling(vx_end=0.34m/s, mean_last_0.5s=0.34m/s); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.226m); braking_slow_settling(vx_end=0.35m/s, mean_last_0.5s=0.35m/s) |
| `CMP_13` | G | P0 | Compound worst-case | compound high-speed + 12kg corner CG + low mu + 25deg gauntlet | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.23deg, vx_rmse=2.781, lin_drift=0.0292 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.315m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m) |
| `HRD_05` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=24.11deg, vx_rmse=0.892, lin_drift=0.0132 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.2deg); low_lr_wheel_sep(0.221m) |
| `HRD_06` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (6 kg offset CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=18.96deg, vx_rmse=0.4944, lin_drift=0.0093 | s0:low_lr_wheel_sep(0.241m) |
| `HRD_07` | G | P0 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=16.43deg, vx_rmse=0.7564, lin_drift=0.0031 | s0:low_lr_wheel_sep(0.270m); s1:low_lr_wheel_sep(0.270m); s2:low_lr_wheel_sep(0.270m) |
| `HRD_08` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp uphill+braking stop (12 kg corner CG) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.56deg, vx_rmse=0.6568, lin_drift=0.0217 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.51m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.326m) |
| `HSS_03` | G | P0 | High-speed safety | obstacle at max speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.6deg, vx_rmse=2.7726, lin_drift=0.0138 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.324m) |
| `HSS_08` | G | P1 | High-speed safety | obstacle after downhill/ramp descent | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.48deg, vx_rmse=0.3708, lin_drift=0.0153 | s0:low_lr_wheel_sep(0.292m) |
| `LAT_13` | G | P0 | Sensor latency stress | 20 ms delay + 25deg downhill ramp + emergency braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.58deg, vx_rmse=1.101, lin_drift=0.1205 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.233m); braking_slow_settling(vx_end=0.35m/s, mean_last_0.5s=0.35m/s); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.233m); braking_slow_settling(vx_end=0.35m/s, mean_last_0.5s=0.35m/s); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.233m); braking_slow_settling(vx_end=0.35m/s, mean_last_0.5s=0.35m/s) |
| `RMP_09` | G | P0 | Ramp all-directional stress | 25-deg downhill backward (-1.5 m/s) | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=11.02deg, vx_rmse=0.0949, lin_drift=0.0041 |  |
| `RMP_19` | G | P0 | Ramp all-directional stress | 3D 25deg ramp followed by immediate 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.72deg, vx_rmse=0.9258, lin_drift=0.0068 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.276m) |
| `RMP_22` | G | P1 | Ramp all-directional stress | lateral movement during 3D 20deg ramp entry & plateau | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.76deg, vx_rmse=0.1766 | s0:low_lr_wheel_sep(0.236m) |
| `RPO_10` | G | P0 | Repeated obstacle stress | 10cm repeated obstacles immediately after 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.15deg, vx_rmse=0.8005, lin_drift=0.0294 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.2deg); low_cross_leg_clear(0.014m); low_lr_wheel_sep(0.249m) |
| `TRQ_12` | G | P0 | Actuator torque stress | sudden torque drop (75%) during 25deg downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.45deg, vx_rmse=1.1484, lin_drift=0.0922 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.188m); braking_slow_settling(vx_end=0.33m/s, mean_last_0.5s=0.34m/s) |
| `WFR_25` | G | P0 | Per-wheel friction stress | 25deg downhill with low rear-wheel friction (0.20) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=6,M=0,m=0,ep=6], pitch_pk=24.65deg, vx_rmse=2.103, lin_drift=0.9386 | s0:FALL_CONFIRMED(trunk_critical_impact@8.46s); CRITICAL_SELF_COLLISION(x6: trunk_front_left_collision<->FL_thigh_collision1 fn=9580N); low_cross_leg_clear(-0.021m); low_lr_wheel_sep(0.221m) |
| `WFR_26` | G | P0 | Per-wheel friction stress | 25deg downhill braking with low friction (0.25) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=24.39deg, vx_rmse=11.9448, lin_drift=0.096 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=17.20m/s, mean_last_0.5s=17.26m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.308m) |
