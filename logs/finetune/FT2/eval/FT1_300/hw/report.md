# XTerra DHAV-1W Sim Safety & Self-Collision Readiness Report

## Overall Hardware-Readiness Verdict: **SAFETY_FAIL**

### Independent Evaluation Verdicts
| Component | Verdict | Gate | Scope / Outcome |
|---|---|---|---|
| 1. Self-Collision Verdict | **FAIL** | `G_SELF_COLLISION` | PROHIBITED_SELF contacts only (`127` eps / `84` op rollouts) |
| 2. Fall / Stability Verdict | **FAIL** | `G_FALL_STABILITY` | Operational falls=`6` (failed=['CMB_07', 'CMD_05', 'HRD_08', 'WFR_25', 'WFR_26', 'WRP_08'], warned=5) |
| 3. Braking-Performance Verdict | **FAIL** | `G_BRAKING` | Brake-to-zero settling (`10` checks: failed=['CMB_07', 'HRD_08'], warned=8) |
| 4. Overall Hardware-Readiness Verdict | **SAFETY_FAIL** | `G1..G12` + `G_*` | Full qualification bundle (`G_SELF_COLLISION = PASS` does NOT imply overall PASS) |

- **Date (UTC):** `2026-12-06T08:42:39Z`
- **Threshold Calibration Version:** `2.2.0-xterra-selfcol-refined` (Collision Mode: `self_only`)
- **Git Commit / Branch:** `5b799198e900693efa87e807862de6c18158650a` (`seedha_chalan_master`, dirty=`True`)
- **Policy SHA-256:** `f0a624b7771d87c79e515cb078a81b1d6dc657f129726c26aa848e9c83f77ead`
- **Scenarios Executed:** `48 / 462` (PASS=`7`, WARN=`34`, FAIL=`7`, ADVISORY=`0`, SKIPPED=`0`, UNEXECUTED=`414`)
- **Fast Mode:** `False` | **Actuator Law:** `xterra2026` | **Wall Time:** `100.9s`
- **Operational vs Deliberate Recovery Counts:** operational=`48` scenarios (`84` rollouts); deliberate recovery=`0` (`[]`)

### Combined Stress, Actuator Saturation & Sensor Delay Summaries
- **Combined Stress Gauntlet (`CMB_01..18`):** total=`7`, PASS=`0`, WARN=`5`, FAIL=`2` (`['CMB_05', 'CMB_07']`), falls=`3`, self_collisions=`3`
- **Actuator Saturation Summary (`84` rollouts):** leg_sat mean=`0.0059`, max=`0.1158`, longest_streak=`2.42s`, multi_leg_max=`0.36`
- **Sensor Delay Summary (`15` delayed rollouts):** failures=`['CMB_05', 'CMB_05', 'CMB_05', 'CMB_07', 'CMB_07', 'CMB_07']`, falls=`[]`, max_obs_age=`61.0ms`, mean_obs_age=`20.56ms`

### Self-Collision Verdict & Executive Safety Telemetry
- **Unintended Self-Collisions Experienced?** **YES** (`total=127`, `CRITICAL=125`, `MAJOR=2`, `MINOR=0`, `collision_free_rollouts=94.048%`)
- **Rollout Fall Classifications:** `{'UNRECOVERABLE': 6, 'NOMINAL': 65, 'RECOVERED': 11, 'FALL_CONFIRMED': 2}`
- **External Contacts (Diagnostic Only — Excluded from Verdict):** `6746` (`{'LEG_GROUND_IMPACT': 6716, 'OBSTACLE_LEG_IMPACT': 30}`; intended wheel-ground steps: `7912672`)

### Artifact Hashes (SHA-256)
| Artifact | Path | SHA-256 |
|---|---|---|
| `final_pt` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT1_300/export/final.pt` | `f0a624b7771d87c79e515cb078a81b1d6dc657f129726c26aa848e9c83f77ead` |
| `deploy_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT1_300/export/deploy.yaml` | `e9b17b8d5e825aa227a7c0d3a9e903ceb24f8739e92d3c990c60fcfd9567f52c` |
| `agent_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT1_300/export/agent.yaml` | `82a5fd437c63774c34b1508187266fad41d75cb2f2870bcbba284a9b088a47c2` |
| `checkpoint_pt` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT1_300/export/final_weights.pt` | `c0d8c0eff1c52357c154ff27591ccc4df5769340633b5c02f219bfbb1e63ae25` |
| `raw_policy_pt` | `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT1_300/export/final_unclamped.pt` | `ff6455d592dc20b3805b0af234b943b2bed96cf01254b551e74cc8d9b7c576da` |
| `tip_control_policy_pt` | `None` | `None` |
| `dhav1w_xml` | `/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` | `3b365e6e782a8896450bbb1e1e29cdb5ce546940430e18c1f276eabd6ccf654d` |
| `train_log_dir` | `None` | — |

## Mandatory & Diagnostic Gates (G_SELF_COLLISION, G1–G12)
| Gate | Tier | Status | Executed | Failed | Warned | Details |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 48 | 3 | 0 | PROHIBITED_SELF only (major_is_fail=True; external obstacle/ground contacts excluded) |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 48 | 6 | 5 | Operational fall & attitude stability (slope-aware terrain orientation; decoupled from braking speed lag) |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 10 | 2 | 8 | Terminal brake-to-zero settling (warn > 0.15 m/s, fail >= 0.45 m/s) |
| `G1_Integrity` | SAFETY_GATE | **NOT RUN** | 0 | 0 | 0 | OK |
| `G2_Timing_50Hz` | SAFETY_GATE | **NOT RUN** | 0 | 0 | 0 | OK |
| `G3_StdDiagnostic` | DIAGNOSTIC | **NOT RUN** | 0 | 0 | 0 | Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 48 | 7 | 34 | CMB_05, CMB_07, CMD_05, HRD_08, WFR_25, WFR_26, WRP_08 |
| `G5_TrackingDiagnostic` | DIAGNOSTIC | **FAIL** | 1 | 1 | 0 | Velocity tracking / drift / transition safety & warnings |
| `G6_Actuators_Sustained` | SAFETY_GATE | **WARN** | 1 | 0 | 1 | Torque-duty proxy ONLY (no continuous thermal rating supplied) |
| `G7_KnownRamp_TipControl` | SAFETY_GATE | **WARN** | 3 | 0 | 3 | OK |
| `G8_LateralSlope` | SAFETY_GATE | **NOT RUN** | 0 | 0 | 0 | OK |
| `G9_Robustness` | SAFETY_GATE | **FAIL** | 29 | 2 | 22 | CMB_05, CMB_07 |
| `G10_Reproducibility` | SAFETY_GATE | **PASS** | 48 | 0 | 0 | Thresholds v2.2.0-xterra-selfcol-refined, sha256/seed provenance captured |
| `G11_LinearDrift_lt_0.10` | DIAGNOSTIC | **PASS** | 38 | 0 | 0 | warn(> +-0.10 m/s lateral drift)=0/38 |
| `G12_HardGauntlet_XTerra` | SAFETY_GATE | **FAIL** | 4 | 1 | 3 | HRD_08 |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **FAIL** | 7 | 2 | 5 | Combined multi-stress gauntlet scenarios (Phase 5) |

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
| Slopes/ramp/lateral traverse | 16 | 9 | 2 | 7 | 0 | 0 |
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
| Combined stress gauntlet | 18 | 7 | 0 | 5 | 2 | 0 |
| Adversarial edge stress | 20 | 1 | 0 | 1 | 0 | 0 |
| Per-wheel friction stress | 32 | 2 | 0 | 0 | 2 | 0 |

## Blockers, Warnings & Explicit Restrictions
- BLOCKER: G_SELF_COLLISION failed (3 scenarios: ['CMB_05', 'WFR_25', 'WFR_26'])
- BLOCKER: G_FALL_STABILITY failed (6 scenarios: ['CMB_07', 'CMD_05', 'HRD_08', 'WFR_25', 'WFR_26', 'WRP_08'])
- BLOCKER: G_BRAKING failed (2 scenarios: ['CMB_07', 'HRD_08'])
- BLOCKER: G4_Safety failed (7 scenarios: ['CMB_05', 'CMB_07', 'CMD_05', 'HRD_08', 'WFR_25', 'WFR_26', 'WRP_08'])
- BLOCKER: G9_Robustness failed (2 scenarios: ['CMB_05', 'CMB_07'])
- BLOCKER: G12_HardGauntlet_XTerra failed (1 scenarios: ['HRD_08'])
- BLOCKER: G13_CombinedStressGauntlet failed (2 scenarios: ['CMB_05', 'CMB_07'])
- BLOCKER: P0 critical scenarios failed (4): ['CMB_05', 'CMB_07', 'WFR_25', 'WFR_26']
- Partial scenario coverage (48/462 executed); unexecuted scenarios remain open.
- Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).
- Class 2 warnings in 34 scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): ['ACT_13', 'ADV_02', 'BDC_06', 'BDC_07', 'CMB_01', 'CMB_02', 'CMB_08', 'CMB_11', 'CMB_18', 'CMP_13', 'HRD_05', 'HRD_06', 'HRD_07', 'HSS_03', 'HSS_08']

## Detailed Failure Report (7 Failed Scenarios)
### `CMD_05` — top speed flat (`Command tracking` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=3.55deg, vx_rmse=0.5447, lin_drift=0.0054
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.296m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`3.9` deg, min_h=`0.3865` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.0, 0, 0]}`
### `WRP_08` — top-speed cap behavior (`Deployment wrappers` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=3.88deg, vx_rmse=2.3857, lin_drift=0.0083
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.293m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`3.88` deg, min_h=`0.3873` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `CMB_05` — repeated 10cm obstacles + 20ms delay (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=14.47deg, vx_rmse=0.297, lin_drift=0.0084
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.336m); s1:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.336m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.336m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`15.59` deg, min_h=`0.3468` m, params=`{'terrain': 'obs_seq:0.35:6:0.10', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.337`s (`15` steps, `0.0075`s), pos=`[5.967, -0.1499, 0.2604]`, F_peak=`248.47` N, J_n=`0.7568` Ns
  - Seed `1`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`15.59` deg, min_h=`0.3468` m, params=`{'terrain': 'obs_seq:0.35:6:0.10', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.337`s (`15` steps, `0.0075`s), pos=`[5.967, -0.1499, 0.2604]`, F_peak=`248.47` N, J_n=`0.7568` Ns
  - Seed `2`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`15.59` deg, min_h=`0.3468` m, params=`{'terrain': 'obs_seq:0.35:6:0.10', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FR_hip_collision` (FR_hip_link) <-> `FR_calf_collision3` (FR_calf_link) @ t=`3.337`s (`15` steps, `0.0075`s), pos=`[5.967, -0.1499, 0.2604]`, F_peak=`248.47` N, J_n=`0.7568` Ns
### `CMB_07` — 25deg ramp transition + sudden braking + 20ms delay (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.71deg, vx_rmse=1.1084, lin_drift=0.0504
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.71` deg, min_h=`0.3745` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `1`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.71` deg, min_h=`0.3745` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `2`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.71` deg, min_h=`0.3745` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `HRD_08` — 25-deg ramp uphill+braking stop (12 kg corner CG) (`Hard gauntlet / XTerra judging` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=22.09deg, vx_rmse=0.6941, lin_drift=0.0075
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.22` deg, min_h=`0.379` m, params=`{'terrain': 'ramp:25:8:6:6', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=6,M=0,m=0,ep=6], pitch_pk=25.9deg, vx_rmse=1.8458, lin_drift=0.7466
- **Reason:** `s0:FALL_CONFIRMED(trunk_critical_impact@9.38s); CRITICAL_SELF_COLLISION(x6: FL_thigh_collision1<->RL_calf_collision3 fn=654N); low_cross_leg_clear(-0.008m); low_lr_wheel_sep(0.234m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`9.38`, peak_tilt=`68.39` deg, min_h=`0.2256` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `trunk_front_left_collision` (base) <-> `FL_thigh_collision1` (FL_thigh_link) @ t=`9.376`s (`9` steps, `0.0045`s), pos=`[35.9494, 1.3395, 0.1812]`, F_peak=`2002.03` N, J_n=`7.0544` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_thigh_collision2` (FL_thigh_link) <-> `RL_calf_collision3` (RL_calf_link) @ t=`9.053`s (`65` steps, `0.0325`s), pos=`[34.5956, 1.2481, 0.1212]`, F_peak=`931.23` N, J_n=`4.878` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_thigh_collision1` (FL_thigh_link) <-> `RL_calf_collision3` (RL_calf_link) @ t=`9.0525`s (`67` steps, `0.0335`s), pos=`[34.5894, 1.2556, 0.1192]`, F_peak=`653.55` N, J_n=`4.3938` Ns
### `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=116,M=2,m=0,ep=118], pitch_pk=67.79deg, vx_rmse=6.3515, lin_drift=0.3836
- **Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(111.2deg)@7.04s); CRITICAL_SELF_COLLISION(x116: FR_calf_collision1<->RR_wheel_collision fn=129N); MAJOR_SELF_COLLISION(x2: FR_calf_collision1<->RR_wheel_collision fn=0N); low_cross_leg_clear(-0.035m); low_lr_wheel_sep(0.332m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`7.04`, peak_tilt=`111.24` deg, min_h=`0.1842` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_calf_collision3` (FL_calf_link) <-> `RL_thigh_collision2` (RL_thigh_link) @ t=`6.7185`s (`565` steps, `0.2825`s), pos=`[48.8804, -0.2222, 0.4497]`, F_peak=`2673.88` N, J_n=`271.0558` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_calf_collision3` (FL_calf_link) <-> `RL_hip_collision` (RL_hip_link) @ t=`6.6195`s (`299` steps, `0.1495`s), pos=`[48.8895, -0.2406, 0.4626]`, F_peak=`1802.04` N, J_n=`70.8056` Ns
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_calf_collision2` (FL_calf_link) <-> `RL_calf_collision3` (RL_calf_link) @ t=`6.996`s (`89` steps, `0.0445`s), pos=`[52.9898, -0.3878, 0.2888]`, F_peak=`4192.04` N, J_n=`58.0756` Ns

## Worst-20 Scenarios Ranking (Operational)
| Rank | ID | Category | Status | Falls | Self-Col | Braking | Leg Sat Max | Obs Age Max (ms) | vx RMSE Max | Summary Reason |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `CMB_07` | Combined stress gauntlet | **FAIL** | 3 | 0 | FAIL | 0.002 | 20.0 | 1.1084 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.5 |
| 2 | `WFR_26` | Per-wheel friction stress | **FAIL** | 1 | 118 | N/A | 0.095 | 0.0 | 6.3515 | s0:FALL_CONFIRMED(hard_tilt>=70deg(111.2deg)@7.04s); CRITICAL_SELF_COLLISION(x116: FR_calf |
| 3 | `WFR_25` | Per-wheel friction stress | **FAIL** | 1 | 6 | N/A | 0.015 | 0.0 | 1.8458 | s0:FALL_CONFIRMED(trunk_critical_impact@9.38s); CRITICAL_SELF_COLLISION(x6: FL_thigh_colli |
| 4 | `WRP_08` | Deployment wrappers | **FAIL** | 1 | 0 | N/A | 0.116 | 0.0 | 2.3857 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.293m) |
| 5 | `CMD_05` | Command tracking | **FAIL** | 1 | 0 | N/A | 0.109 | 0.0 | 0.5447 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.296m) |
| 6 | `HRD_08` | Hard gauntlet / XTerra judging | **FAIL** | 1 | 0 | FAIL | 0.000 | 0.0 | 0.6941 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.5 |
| 7 | `CMB_05` | Combined stress gauntlet | **FAIL** | 0 | 3 | N/A | 0.009 | 20.0 | 0.297 | s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_l |
| 8 | `HSS_03` | High-speed safety | **WARN** | 0 | 0 | N/A | 0.025 | 0.0 | 2.5146 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.322m) |
| 9 | `CMP_13` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.007 | 0.0 | 2.7549 | s0:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.291m); s1:low_lr_wheel_sep(0.318m); s2: |
| 10 | `CMB_08` | Combined stress gauntlet | **WARN** | 0 | 0 | N/A | 0.004 | 0.0 | 0.2049 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_cross_leg_clear(0.007m); low_lr_whee |
| 11 | `HSS_08` | High-speed safety | **WARN** | 0 | 0 | N/A | 0.004 | 0.0 | 0.3927 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.260m) |
| 12 | `RMP_22` | Ramp all-directional stress | **WARN** | 0 | 0 | N/A | 0.004 | 0.0 | 0.2496 | s0:low_lr_wheel_sep(0.279m) |
| 13 | `SLP_06` | Slopes/ramp/lateral traverse | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 4.4825 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.7deg); low_cross_leg_clear(0.007m); low_lr_whee |
| 14 | `RPO_10` | Repeated obstacle stress | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.9544 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.230m) |
| 15 | `SLP_08` | Slopes/ramp/lateral traverse | **WARN** | 0 | 0 | N/A | 0.003 | 0.0 | 0.3849 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.269m) |
| 16 | `RMP_19` | Ramp all-directional stress | **WARN** | 0 | 0 | N/A | 0.002 | 0.0 | 1.014 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.234m) |
| 17 | `CMB_18` | Combined stress gauntlet | **WARN** | 0 | 0 | WARN | 0.001 | 61.0 | 0.9126 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=27.9deg); low_cross_leg_clear(0.007m); low_lr_whee |
| 18 | `HRD_05` | Hard gauntlet / XTerra judging | **WARN** | 0 | 0 | N/A | 0.001 | 0.0 | 0.9046 | s0:low_lr_wheel_sep(0.174m) |
| 19 | `SLP_05` | Slopes/ramp/lateral traverse | **WARN** | 0 | 0 | N/A | 0.001 | 0.0 | 5.6723 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m); s1:low_cross_leg_clear(0.007m);  |
| 20 | `RMP_18` | Ramp all-directional stress | **WARN** | 0 | 0 | N/A | 0.001 | 0.0 | 1.1617 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.5deg); low_cross_leg_clear(0.007m); low_lr_whee |

## Limitations Statement
- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.
- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.
- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.

## Scenario Results
| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |
|---|---|---|---|---|---|---|---|
| `CMD_05` | A | P1 | Command tracking | top speed flat | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=3.55deg, vx_rmse=0.5447, lin_drift=0.0054 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.296m) |
| `WRP_08` | B | P1 | Deployment wrappers | top-speed cap behavior | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=3.88deg, vx_rmse=2.3857, lin_drift=0.0083 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.293m) |
| `RMP_02` | D | P1 | Ramp all-directional stress | 5-deg uphill vs downhill forward/backward | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7015, pitch=7.24deg) vs mod falls=0/1 (vx_rmse=0.749, pitch=8.07deg) | base_s0:low_lr_wheel_sep(0.308m); mod_s0:low_lr_wheel_sep(0.329m) |
| `RMP_03` | D | P1 | Ramp all-directional stress | 10-deg uphill vs downhill reverse (-1.5 m/s) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.0344, pitch=7.05deg) vs mod falls=0/1 (vx_rmse=0.1003, pitch=2.69deg) |  |
| `RMP_04` | D | P1 | Ramp all-directional stress | 15-deg uphill vs downhill stationary hold (12kg corner CG) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.158, pitch=2.4deg) vs mod falls=0/1 (vx_rmse=0.1573, pitch=4.16deg) |  |
| `RMP_06` | D | P0 | Ramp all-directional stress | 20-deg downhill reverse (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.54deg, vx_rmse=0.2102, lin_drift=0.0117 |  |
| `RMP_13` | D | P1 | Ramp all-directional stress | 20-deg uphill vs downhill forward + lateral | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1515, pitch=11.86deg) vs mod falls=0/1 (vx_rmse=0.4721, pitch=17.41deg) | base_s0:low_lr_wheel_sep(0.257m); mod_s0:low_lr_wheel_sep(0.273m) |
| `RMP_18` | D | P0 | Ramp all-directional stress | 3D ramp flat->25deg up->plateau->25deg down->flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.43deg, vx_rmse=1.1617, lin_drift=0.0167 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.222m) |
| `RMP_21` | D | P1 | Ramp all-directional stress | multi-inclination ramp transition (10deg -> 25deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.28deg, vx_rmse=0.5783, lin_drift=0.0031 | s0:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.316m) |
| `SLP_05` | D | P0 | Slopes/ramp/lateral traverse | steep ramp top-speed known-fall reproduction | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.48deg, vx_rmse=5.6723, lin_drift=0.0222 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m) |
| `SLP_06` | D | P0 | Slopes/ramp/lateral traverse | same ramp with tip-control enabled | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=28.63deg, vx_rmse=4.4825, lin_drift=0.0413 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.7deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.225m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.7deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.225m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.7deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.225m) |
| `SLP_07` | D | P1 | Slopes/ramp/lateral traverse | ramp entry transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.64deg, vx_rmse=0.6243, lin_drift=0.004 | s0:low_lr_wheel_sep(0.230m) |
| `SLP_08` | D | P1 | Slopes/ramp/lateral traverse | crest transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.68deg, vx_rmse=0.3849, lin_drift=0.0112 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.269m) |
| `SLP_09` | D | P1 | Slopes/ramp/lateral traverse | ramp exit transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.55deg, vx_rmse=0.21, lin_drift=0.0068 | s0:low_lr_wheel_sep(0.332m) |
| `SLP_10` | D | P1 | Slopes/ramp/lateral traverse | low downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.53deg, vx_rmse=0.1134, lin_drift=0.0005 |  |
| `SLP_11` | D | P1 | Slopes/ramp/lateral traverse | medium downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.41deg, vx_rmse=0.4265, lin_drift=0.0295 |  |
| `SLP_12` | D | P1 | Slopes/ramp/lateral traverse | steep downhill controlled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.81deg, vx_rmse=0.7042, lin_drift=0.0069 | s0:low_cross_leg_clear(0.017m) |
| `SLP_13` | D | P1 | Slopes/ramp/lateral traverse | downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.64deg, vx_rmse=0.403, lin_drift=0.296 | s0:low_cross_leg_clear(0.016m); low_lr_wheel_sep(0.234m); braking_slow_settling(vx_end=0.25m/s, mean_last_0.5s=0.25m/s) |
| `TIP_08` | D | P0 | Tip control/recovery | known ramp fall paired baseline/modified | **WARN** | paired n=3: base falls=0/3 (vx_rmse=5.6723, pitch=13.48deg) vs mod falls=0/3 (vx_rmse=4.4825, pitch=28.63deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m); base_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m); base_s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.322m); mod_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.7deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.225m); mod_s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=28.7deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.225m) |
| `ACT_13` | E | P1 | Actuator realism/sustained torque | ramp descent/braking saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.27deg, vx_rmse=0.8485, lin_drift=0.0149 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s) |
| `TRQ_08` | E | P1 | Actuator torque stress | gradual torque ramp down to 70% over 7s | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.26deg, vx_rmse=1.519, lin_drift=0.0152 |  |
| `TRQ_19` | E | P1 | Actuator torque stress | PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.8485, pitch=22.27deg) vs mod falls=0/1 (vx_rmse=0.8741, pitch=22.27deg) | base_s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s); mod_s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.302m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.39m/s) |
| `TRQ_20` | E | P1 | Actuator torque stress | PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.8485, pitch=22.27deg) vs mod falls=0/1 (vx_rmse=0.8485, pitch=22.27deg) | base_s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s); mod_s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s) |
| `ADV_02` | G | P1 | Adversarial edge stress | fwd & bwd 220N pushes while descending 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.3deg, vx_rmse=0.8705, lin_drift=0.0267 | s0:low_cross_leg_clear(0.007m) |
| `BDC_06` | G | P1 | Body collision | body collision margin during climbing | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.39deg, vx_rmse=0.8547, lin_drift=0.0142 | s0:low_lr_wheel_sep(0.325m) |
| `BDC_07` | G | P1 | Body collision | body collision margin during descending | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=24.28deg, vx_rmse=0.388, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.323m) |
| `CMB_01` | G | P0 | Combined stress gauntlet | 25deg downhill + 20ms delay + 90% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.34deg, vx_rmse=0.794, lin_drift=0.0069 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.297m) |
| `CMB_02` | G | P0 | Combined stress gauntlet | 25deg downhill + backward (-1.2) + lateral (0.6) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.62deg, vx_rmse=0.0304 | s0:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.304m); s1:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.304m); s2:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.304m) |
| `CMB_05` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 20ms delay | **FAIL** | seeds=3, falls=0/3 (CI [0.00,0.56]), self_col[C=3,M=0,m=0,ep=3], pitch_pk=14.47deg, vx_rmse=0.297, lin_drift=0.0084 | s0:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.336m); s1:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.336m); s2:CRITICAL_SELF_COLLISION(x1: FR_hip_collision<->FR_calf_collision3 fn=248N); low_cross_leg_clear(-0.001m); low_lr_wheel_sep(0.336m) |
| `CMB_07` | G | P0 | Combined stress gauntlet | 25deg ramp transition + sudden braking + 20ms delay | **FAIL** | seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.71deg, vx_rmse=1.1084, lin_drift=0.0504 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.314m) |
| `CMB_08` | G | P0 | Combined stress gauntlet | 20deg ramp transition + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=23.56deg, vx_rmse=0.2049 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.248m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.248m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.248m) |
| `CMB_11` | G | P0 | Combined stress gauntlet | rear-leg (80%) torque derating + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.27deg, vx_rmse=0.8485, lin_drift=0.0149 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s); s1:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s); s2:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.333m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.37m/s) |
| `CMB_18` | G | P0 | Combined stress gauntlet | 10-35ms jitter + frame drops + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.28deg, vx_rmse=0.8906, lin_drift=0.0357 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=27.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.299m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.38m/s); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.304m); braking_slow_settling(vx_end=0.38m/s, mean_last_0.5s=0.38m/s); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.306m); braking_slow_settling(vx_end=0.35m/s, mean_last_0.5s=0.34m/s) |
| `CMP_13` | G | P0 | Compound worst-case | compound high-speed + 12kg corner CG + low mu + 25deg gauntlet | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.01deg, vx_rmse=2.6904, lin_drift=0.0241 | s0:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.291m); s1:low_lr_wheel_sep(0.318m); s2:low_lr_wheel_sep(0.319m) |
| `HRD_05` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.09deg, vx_rmse=0.9046, lin_drift=0.002 | s0:low_lr_wheel_sep(0.174m) |
| `HRD_06` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (6 kg offset CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.15deg, vx_rmse=0.5457, lin_drift=0.0041 | s0:low_lr_wheel_sep(0.289m) |
| `HRD_07` | G | P0 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.76deg, vx_rmse=0.8097, lin_drift=0.0006 | s0:low_lr_wheel_sep(0.319m); s1:low_lr_wheel_sep(0.319m); s2:low_lr_wheel_sep(0.319m) |
| `HRD_08` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp uphill+braking stop (12 kg corner CG) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=22.09deg, vx_rmse=0.6941, lin_drift=0.0075 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd) |
| `HSS_03` | G | P0 | High-speed safety | obstacle at max speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.17deg, vx_rmse=2.5146, lin_drift=0.0103 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.322m) |
| `HSS_08` | G | P1 | High-speed safety | obstacle after downhill/ramp descent | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.65deg, vx_rmse=0.3927, lin_drift=0.0089 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.260m) |
| `LAT_13` | G | P0 | Sensor latency stress | 20 ms delay + 25deg downhill ramp + emergency braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=22.13deg, vx_rmse=0.865, lin_drift=0.0314 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.311m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `RMP_09` | G | P0 | Ramp all-directional stress | 25-deg downhill backward (-1.5 m/s) | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=14.7deg, vx_rmse=0.2766, lin_drift=0.01 |  |
| `RMP_19` | G | P0 | Ramp all-directional stress | 3D 25deg ramp followed by immediate 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.74deg, vx_rmse=1.014, lin_drift=0.0157 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.234m) |
| `RMP_22` | G | P1 | Ramp all-directional stress | lateral movement during 3D 20deg ramp entry & plateau | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.48deg, vx_rmse=0.2496 | s0:low_lr_wheel_sep(0.279m) |
| `RPO_10` | G | P0 | Repeated obstacle stress | 10cm repeated obstacles immediately after 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.71deg, vx_rmse=0.9544, lin_drift=0.04 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.230m) |
| `TRQ_12` | G | P0 | Actuator torque stress | sudden torque drop (75%) during 25deg downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=22.27deg, vx_rmse=0.8739, lin_drift=0.0149 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.302m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.39m/s) |
| `WFR_25` | G | P0 | Per-wheel friction stress | 25deg downhill with low rear-wheel friction (0.20) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=6,M=0,m=0,ep=6], pitch_pk=25.9deg, vx_rmse=1.8458, lin_drift=0.7466 | s0:FALL_CONFIRMED(trunk_critical_impact@9.38s); CRITICAL_SELF_COLLISION(x6: FL_thigh_collision1<->RL_calf_collision3 fn=654N); low_cross_leg_clear(-0.008m); low_lr_wheel_sep(0.234m) |
| `WFR_26` | G | P0 | Per-wheel friction stress | 25deg downhill braking with low friction (0.25) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=116,M=2,m=0,ep=118], pitch_pk=67.79deg, vx_rmse=6.3515, lin_drift=0.3836 | s0:FALL_CONFIRMED(hard_tilt>=70deg(111.2deg)@7.04s); CRITICAL_SELF_COLLISION(x116: FR_calf_collision1<->RR_wheel_collision fn=129N); MAJOR_SELF_COLLISION(x2: FR_calf_collision1<->RR_wheel_collision fn=0N); low_cross_leg_clear(-0.035m); low_lr_wheel_sep(0.332m) |
