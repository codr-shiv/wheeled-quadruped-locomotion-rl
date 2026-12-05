# XTerra DHAV-1W Sim Safety & Self-Collision Readiness Report

## Overall Hardware-Readiness Verdict: **SAFETY_FAIL**

### Independent Evaluation Verdicts
| Component | Verdict | Gate | Scope / Outcome |
|---|---|---|---|
| 1. Self-Collision Verdict | **FAIL** | `G_SELF_COLLISION` | PROHIBITED_SELF contacts only (`1` eps / `601` op rollouts) |
| 2. Fall / Stability Verdict | **FAIL** | `G_FALL_STABILITY` | Operational falls=`4` (failed=['CMB_07', 'CMD_05', 'WFR_25', 'WRP_08'], warned=28) |
| 3. Braking-Performance Verdict | **FAIL** | `G_BRAKING` | Brake-to-zero settling (`25` checks: failed=['CMB_07', 'WFR_26'], warned=9) |
| 4. Overall Hardware-Readiness Verdict | **SAFETY_FAIL** | `G1..G12` + `G_*` | Full qualification bundle (`G_SELF_COLLISION = PASS` does NOT imply overall PASS) |

- **Date (UTC):** `2026-12-05T12:01:07Z`
- **Threshold Calibration Version:** `2.2.0-xterra-selfcol-refined` (Collision Mode: `self_only`)
- **Git Commit / Branch:** `055e69020e358cce9a53b626e56c8acd596e0978` (`fine_tune_merged`, dirty=`True`)
- **Policy SHA-256:** `004603519ac3094e06f713d7e5063d499de9914c2214b739b6c62ee6c141d8b0`
- **Scenarios Executed:** `462 / 462` (PASS=`140`, WARN=`313`, FAIL=`6`, ADVISORY=`2`, SKIPPED=`1`, UNEXECUTED=`0`)
- **Fast Mode:** `False` | **Actuator Law:** `xterra2026` | **Wall Time:** `1481.2s`
- **Operational vs Deliberate Recovery Counts:** operational=`460` scenarios (`600` rollouts); deliberate recovery=`2` (`['REC_08', 'REC_09']`)

### Combined Stress, Actuator Saturation & Sensor Delay Summaries
- **Combined Stress Gauntlet (`CMB_01..18`):** total=`18`, PASS=`0`, WARN=`17`, FAIL=`1` (`['CMB_07']`), falls=`3`, self_collisions=`0`
- **Actuator Saturation Summary (`602` rollouts):** leg_sat mean=`0.005`, max=`0.207`, longest_streak=`8.6s`, multi_leg_max=`0.62`
- **Sensor Delay Summary (`55` delayed rollouts):** failures=`['CMB_07', 'CMB_07', 'CMB_07']`, falls=`[]`, max_obs_age=`80.0ms`, mean_obs_age=`22.18ms`

### Self-Collision Verdict & Executive Safety Telemetry
- **Unintended Self-Collisions Experienced?** **YES** (`total=1`, `CRITICAL=1`, `MAJOR=0`, `MINOR=0`, `collision_free_rollouts=99.834%`)
- **Rollout Fall Classifications:** `{'NOMINAL': 552, 'UNRECOVERABLE': 6, 'RECOVERED': 42, 'FALL_CONFIRMED': 2}`
- **External Contacts (Diagnostic Only — Excluded from Verdict):** `207` (`{'OBSTACLE_LEG_IMPACT': 174, 'LEG_GROUND_IMPACT': 33}`; intended wheel-ground steps: `38022705`)

### Artifact Hashes (SHA-256)
| Artifact | Path | SHA-256 |
|---|---|---|
| `final_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt` | `004603519ac3094e06f713d7e5063d499de9914c2214b739b6c62ee6c141d8b0` |
| `deploy_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml` | `5cdfce50c6555fe86a59890a47c604c8513867b95ba167e67580a29be443d37a` |
| `agent_yaml` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/agent.yaml` | `cba784b8c4556cb0473f07606fdf1e2175914375cbc10e6ca248bd0df63293eb` |
| `checkpoint_pt` | `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final_weights.pt` | `02f40d16d3cc564e8fdccd54ec0dd5d3ec5d514768eb94240a00205d32dda133` |
| `raw_policy_pt` | `None` | `None` |
| `tip_control_policy_pt` | `None` | `None` |
| `dhav1w_xml` | `/home/team8914/interiit/xterra_final_submission/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` | `3b365e6e782a8896450bbb1e1e29cdb5ce546940430e18c1f276eabd6ccf654d` |
| `train_log_dir` | `/home/team8914/interiit/xterra_final_submission/logs/speed6/17_wheel_m5_hi75/runs/2026-12-04_23-59-10_branch_speed6_wheel_m5_hi75` | — |

## Mandatory & Diagnostic Gates (G_SELF_COLLISION, G1–G12)
| Gate | Tier | Status | Executed | Failed | Warned | Details |
|---|---|---|---:|---:|---:|---|
| `G_SELF_COLLISION` | SAFETY_GATE | **FAIL** | 429 | 1 | 0 | PROHIBITED_SELF only (major_is_fail=True; external obstacle/ground contacts excluded) |
| `G_FALL_STABILITY` | SAFETY_GATE | **FAIL** | 429 | 4 | 28 | Operational fall & attitude stability (slope-aware terrain orientation; decoupled from braking speed lag) |
| `G_BRAKING` | SAFETY_GATE | **FAIL** | 25 | 2 | 9 | Terminal brake-to-zero settling (warn > 0.15 m/s, fail >= 0.45 m/s) |
| `G1_Integrity` | SAFETY_GATE | **PASS** | 10 | 0 | 0 | OK |
| `G2_Timing_50Hz` | SAFETY_GATE | **PASS** | 6 | 0 | 0 | OK |
| `G3_StdDiagnostic` | DIAGNOSTIC | **WARN** | 3 | 0 | 3 | Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability |
| `G4_Safety` | SAFETY_GATE | **FAIL** | 430 | 6 | 310 | CMB_07, CMD_05, HSS_03, WFR_25, WFR_26, WRP_08 |
| `G5_TrackingDiagnostic` | DIAGNOSTIC | **FAIL** | 44 | 1 | 29 | Velocity tracking / drift / transition safety & warnings |
| `G6_Actuators_Sustained` | SAFETY_GATE | **WARN** | 14 | 0 | 8 | Torque-duty proxy ONLY (no continuous thermal rating supplied) |
| `G7_KnownRamp_TipControl` | SAFETY_GATE | **WARN** | 3 | 0 | 3 | OK |
| `G8_LateralSlope` | SAFETY_GATE | **PASS** | 4 | 0 | 0 | OK |
| `G9_Robustness` | SAFETY_GATE | **FAIL** | 188 | 2 | 138 | HSS_03, CMB_07 |
| `G10_Reproducibility` | SAFETY_GATE | **PASS** | 462 | 0 | 0 | Thresholds v2.2.0-xterra-selfcol-refined, sha256/seed provenance captured |
| `G11_LinearDrift_lt_0.10` | DIAGNOSTIC | **WARN** | 352 | 0 | 2 | warn(> +-0.10 m/s lateral drift)=2/352 |
| `G12_HardGauntlet_XTerra` | SAFETY_GATE | **WARN** | 20 | 0 | 15 | OK |
| `G13_CombinedStressGauntlet` | SAFETY_GATE | **FAIL** | 18 | 1 | 17 | Combined multi-stress gauntlet scenarios (Phase 5) |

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
| Tip control/recovery | 12 | 12 | 2 | 10 | 0 | 0 |
| Disturbances | 12 | 12 | 8 | 4 | 0 | 0 |
| Actuator realism/sustained torque | 14 | 14 | 6 | 8 | 0 | 0 |
| PD/dynamics sensitivity | 10 | 10 | 3 | 7 | 0 | 0 |
| Sensors/history | 12 | 12 | 1 | 11 | 0 | 0 |
| Action std/checkpoint | 8 | 8 | 1 | 6 | 0 | 1 |
| Deployment wrappers | 10 | 10 | 2 | 6 | 1 | 1 |
| Physics/contact sim2sim | 10 | 10 | 1 | 9 | 0 | 0 |
| Compound worst-case | 18 | 18 | 4 | 14 | 0 | 0 |
| Recovery/safety | 10 | 10 | 2 | 8 | 0 | 0 |
| Statistics/endurance | 10 | 10 | 6 | 3 | 0 | 0 |
| Hard gauntlet / XTerra judging | 20 | 20 | 5 | 15 | 0 | 0 |
| Obstacle collision avoidance | 14 | 14 | 10 | 4 | 0 | 0 |
| Foot collision and tripping | 10 | 10 | 6 | 4 | 0 | 0 |
| Body collision | 9 | 9 | 7 | 2 | 0 | 0 |
| Push-induced falls | 10 | 10 | 2 | 8 | 0 | 0 |
| High-speed safety | 10 | 10 | 1 | 8 | 1 | 0 |
| Repeated obstacle stress | 19 | 19 | 2 | 17 | 0 | 0 |
| Ramp all-directional stress | 22 | 22 | 4 | 18 | 0 | 0 |
| Sensor latency stress | 16 | 16 | 2 | 14 | 0 | 0 |
| Actuator torque stress | 20 | 20 | 10 | 10 | 0 | 0 |
| Combined stress gauntlet | 18 | 18 | 0 | 17 | 1 | 0 |
| Adversarial edge stress | 20 | 20 | 0 | 20 | 0 | 0 |
| Per-wheel friction stress | 32 | 32 | 3 | 27 | 2 | 0 |

## Blockers, Warnings & Explicit Restrictions
- BLOCKER: G_SELF_COLLISION failed (1 scenarios: ['HSS_03'])
- BLOCKER: G_FALL_STABILITY failed (4 scenarios: ['CMB_07', 'CMD_05', 'WFR_25', 'WRP_08'])
- BLOCKER: G_BRAKING failed (2 scenarios: ['CMB_07', 'WFR_26'])
- BLOCKER: G4_Safety failed (6 scenarios: ['CMB_07', 'CMD_05', 'HSS_03', 'WFR_25', 'WFR_26', 'WRP_08'])
- BLOCKER: G9_Robustness failed (2 scenarios: ['HSS_03', 'CMB_07'])
- BLOCKER: G13_CombinedStressGauntlet failed (1 scenarios: ['CMB_07'])
- BLOCKER: P0 critical scenarios failed (4): ['CMB_07', 'HSS_03', 'WFR_25', 'WFR_26']
- Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).
- Class 2 warnings in 313 scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): ['ACT_04', 'ACT_06', 'ACT_07', 'ACT_09', 'ACT_10', 'ACT_11', 'ACT_13', 'ACT_14', 'ADV_01', 'ADV_02', 'ADV_03', 'ADV_04', 'ADV_05', 'ADV_06', 'ADV_07']
- Linear-motion lateral drift (> +-0.10 m/s) in 2/352 scenarios: ['WFR_11', 'WFR_12']

## Detailed Failure Report (6 Failed Scenarios)
### `CMD_05` — top speed flat (`Command tracking` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.36deg, vx_rmse=0.7957, lin_drift=0.0248
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.61` deg, min_h=`0.382` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.5, 0, 0]}`
### `WRP_08` — top-speed cap behavior (`Deployment wrappers` | P1)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.55deg, vx_rmse=2.2275, lin_drift=0.0162
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.62` deg, min_h=`0.3828` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `CMB_07` — 25deg ramp transition + sudden braking + 20ms delay (`Combined stress gauntlet` | P0)
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.17deg, vx_rmse=1.0692, lin_drift=0.0349
- **Reason:** `s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m)`
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.19` deg, min_h=`0.3781` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `1`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.19` deg, min_h=`0.3781` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `2`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.19` deg, min_h=`0.3781` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `HSS_03` — obstacle at max speed (`High-speed safety` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=6.32deg, vx_rmse=3.3736, lin_drift=0.005
- **Reason:** `s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=420N); low_cross_leg_clear(-0.003m); low_lr_wheel_sep(0.326m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`10.89` deg, min_h=`0.311` m, params=`{'terrain': 'obs_single:0.09:2.5:0.0:10.0', 'payload': [10.0, 0.0, 0.0, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
    - Contact `CRITICAL` (`PROHIBITED_SELF`): `FL_hip_collision` (FL_hip_link) <-> `FL_calf_collision3` (FL_calf_link) @ t=`3.6885`s (`32` steps, `0.016`s), pos=`[10.1242, 0.1715, 0.2974]`, F_peak=`419.52` N, J_n=`3.5361` Ns
### `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=26.7deg, vx_rmse=1.0115, lin_drift=0.2604
- **Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@6.92s); low_cross_leg_clear(0.004m); low_lr_wheel_sep(0.220m)`
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.92`, peak_tilt=`75.62` deg, min_h=`0.231` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
### `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | P0)
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.92deg, vx_rmse=10.6638, lin_drift=0.4224
- **Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=13.89m/s, mean_last_0.5s=13.38m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.274m)`
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.3107` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`

## Worst-20 Scenarios Ranking (Operational)
| Rank | ID | Category | Status | Falls | Self-Col | Braking | Leg Sat Max | Obs Age Max (ms) | vx RMSE Max | Summary Reason |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `CMB_07` | Combined stress gauntlet | **FAIL** | 3 | 0 | FAIL | 0.002 | 20.0 | 1.0692 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.5 |
| 2 | `WFR_25` | Per-wheel friction stress | **FAIL** | 1 | 0 | N/A | 0.012 | 0.0 | 1.0115 | s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@6.92s); low_cross_leg_clear(0.004m); low_lr_wh |
| 3 | `WRP_08` | Deployment wrappers | **FAIL** | 1 | 0 | N/A | 0.126 | 0.0 | 2.2275 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m) |
| 4 | `CMD_05` | Command tracking | **FAIL** | 1 | 0 | N/A | 0.121 | 0.0 | 0.7957 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m) |
| 5 | `HSS_03` | High-speed safety | **FAIL** | 0 | 1 | N/A | 0.004 | 0.0 | 3.3736 | s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=420N); low_cross_l |
| 6 | `WFR_26` | Per-wheel friction stress | **FAIL** | 0 | 0 | FAIL | 0.000 | 0.0 | 10.6638 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=13.89m/s, mean_last_0.5s=13.38m/s after 5.0s zero-cmd) |
| 7 | `LAT_08` | Sensor latency stress | **WARN** | 0 | 0 | N/A | 0.207 | 20.0 | 1.4971 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.326m) |
| 8 | `CMP_06` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.181 | 20.0 | 1.5227 | s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.327m); s1:low_cross_leg_clear(0.015m);  |
| 9 | `PSH_05` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.075 | 0.0 | 0.1929 | s0:low_lr_wheel_sep(0.329m) |
| 10 | `ACT_04` | Actuator realism/sustained torque | **WARN** | 0 | 0 | N/A | 0.071 | 0.0 | 2.0837 | s0:low_lr_wheel_sep(0.326m) |
| 11 | `CMD_10` | Command tracking | **WARN** | 0 | 0 | N/A | 0.071 | 0.0 | 2.0837 | s0:low_lr_wheel_sep(0.326m) |
| 12 | `RPO_13` | Repeated obstacle stress | **WARN** | 0 | 0 | N/A | 0.044 | 0.0 | 0.0595 | s0:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.209m) |
| 13 | `WFR_24` | Per-wheel friction stress | **WARN** | 0 | 0 | N/A | 0.035 | 0.0 | 5.7255 | s0:low_lr_wheel_sep(0.271m) |
| 14 | `STA_02` | Statistics/endurance | **WARN** | 0 | 0 | N/A | 0.034 | 0.0 | 0.519 | s200:low_lr_wheel_sep(0.323m); s201:low_lr_wheel_sep(0.328m); s202:low_lr_wheel_sep(0.334m |
| 15 | `CMP_13` | Compound worst-case | **WARN** | 0 | 0 | N/A | 0.022 | 0.0 | 2.8161 | s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.293m); s1:low_cross_leg_clear(0.014m);  |
| 16 | `HSS_10` | High-speed safety | **WARN** | 0 | 0 | N/A | 0.019 | 0.0 | 0.5065 | s0:low_lr_wheel_sep(0.330m) |
| 17 | `PLD_04` | Payload/CG | **WARN** | 0 | 0 | N/A | 0.018 | 0.0 | 0.521 | s0:low_lr_wheel_sep(0.331m) |
| 18 | `TER_06` | Terrain/obstacles | **WARN** | 0 | 0 | N/A | 0.017 | 0.0 | 0.4774 | s0:low_lr_wheel_sep(0.331m) |
| 19 | `TIP_11` | Tip control/recovery | **WARN** | 0 | 0 | N/A | 0.016 | 0.0 | 0.803 | s0:low_lr_wheel_sep(0.324m) |
| 20 | `PSH_07` | Push-induced falls | **WARN** | 0 | 0 | N/A | 0.016 | 0.0 | 0.5865 | s0:low_lr_wheel_sep(0.325m) |

## Limitations Statement
- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.
- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.
- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.

## Scenario Results
| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |
|---|---|---|---|---|---|---|---|
| `CMD_01` | A | P1 | Command tracking | zero-command hold | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.61deg, vx_rmse=0.0002, lin_drift=0.0002 |  |
| `CMD_05` | A | P1 | Command tracking | top speed flat | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.36deg, vx_rmse=0.7957, lin_drift=0.0248 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m) |
| `INT_01` | A | P0 | Submission integrity | TorchScript load | **PASS** | TorchScript loaded; deterministic=True, finite=True |  |
| `INT_02` | A | P0 | Submission integrity | YAML schema validation | **PASS** | deploy.yaml schema v2 valid |  |
| `INT_03` | A | P0 | Submission integrity | agent.yaml sanity checks | **PASS** | agent.yaml sanity checks passed |  |
| `INT_04` | A | P0 | Submission integrity | 360 input / 16 output shape | **PASS** | 360->16 contract valid; max_batch_diff=3.66e-04 |  |
| `INT_05` | A | P0 | Submission integrity | 60-d one-step observation contract | **PASS** | 60-d one-step obs contract exact |  |
| `INT_06` | A | P0 | Submission integrity | history layout/order/backfill | **PASS** | History layout/order/backfill/reset verified |  |
| `INT_07` | A | P0 | Submission integrity | joint order and action scales | **PASS** | Joint order and per-joint action scales match contract |  |
| `INT_08` | A | P0 | Submission integrity | joint angle/velocity limits | **PASS** | Fixed joint angle limits (MJCF) and velocity limits (YAML) verified |  |
| `INT_09` | A | P0 | Submission integrity | actuator/effort/wheel clip/policy_dt loaded from YAML | **PASS** | Actuator (xterra2026), effort, wheel clips, wheel Kd<=1.5, policy_dt=0.02 verified |  |
| `INT_10` | A | P0 | Submission integrity | privileged-observation leak check | **PASS** | No privileged observations in actor contract |  |
| `STD_01` | A | P0 | Action std/checkpoint | training mean_action_std <0.3 gate | **WARN** | Training exploration std=1.8379 (diag <0.3, src=tensorboard:1_files); deployed deterministic repeat_diff=6.6e-02, obs_sens=10.138 | Diagnostic: PPO training exploration std=1.8379243612289429 >= 0.3 (deterministic final.pt unaffected) |
| `STD_02` | A | P0 | Action std/checkpoint | trend and duration below threshold | **WARN** | Training std start=1.8383 -> end=1.8379, slope=-2.42e-04 (diagnostic) | Diagnostic: training std trend not converged below 0.3 (end=1.8379) |
| `STD_03` | A | P0 | Action std/checkpoint | per-action-dimension std | **WARN** | Training per-dim std: mean=1.8738, min=0.9687, max=4.0018; deployed repeat_diff=6.6e-02 | Diagnostic: training exploration per-dim std mean=1.8738, max=4.0018 (diagnostic only) |
| `STD_04` | A | P0 | Action std/checkpoint | deterministic deployment mode | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.392, lin_drift=0.0351 | s0:low_lr_wheel_sep(0.332m) |
| `STD_05` | A | P1 | Action std/checkpoint | stochastic diagnostic comparison | **ADVISORY** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=6.84deg, vx_rmse=0.2071, lin_drift=0.0323 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.266m) |
| `STD_06` | A | P1 | Action std/checkpoint | action clipping frequency | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.6deg, vx_rmse=3.2498, lin_drift=0.0704 | s0:low_lr_wheel_sep(0.329m) |
| `STD_07` | A | P1 | Action std/checkpoint | action-rate/discontinuity metrics | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.0deg, vx_rmse=1.0626, lin_drift=0.0853 | s0:low_lr_wheel_sep(0.328m) |
| `STD_08` | A | P1 | Action std/checkpoint | checkpoint selection beyond reward | **PASS** | Checkpoint selection provenance artifacts found: 2 |  |
| `TIM_01` | A | P0 | Timing/runtime | 10-minute 50-Hz nominal run | **PASS** | 50 Hz nominal loop (30000 steps = 600s): p99=0.128 ms, max=0.211 ms |  |
| `TIM_02` | A | P0 | Timing/runtime | cycle time <=20 ms | **PASS** | Cycle time max=0.211 ms <= 20.0 ms, misses=0 |  |
| `TIM_03` | A | P0 | Timing/runtime | p50/p95/p99/max latency | **PASS** | Latency p50=0.121 / p95=0.126 / p99=0.128 / max=0.211 ms |  |
| `TIM_04` | A | P0 | Timing/runtime | cold-start and warm-up timing | **PASS** | Cold start first=5.699 ms (max=6.547 ms) vs warm p50=0.121 ms |  |
| `TIM_05` | A | P0 | Timing/runtime | CPU inference path (if supported) | **PASS** | Single-thread CPU inference p50=0.121 ms, p99=0.128 ms, max=0.211 ms |  |
| `TIM_06` | A | P1 | Timing/runtime | GPU/runtime path parity | **PASS** | CPU vs GPU parity max_abs=4.88e-04 (tol 2e-03), max_rel=2.71e-02 (tol 2e-03), rollout_match=True, GPU p99=0.704 ms |  |
| `TIM_07` | A | P2 | Timing/runtime | 30-minute memory/resource soak | **PASS** | Soak 90000 ticks (30.0 min sim): RSS delta=+0.0 MB, p99=0.130 ms, max=0.254 ms |  |
| `TIM_08` | A | P1 | Timing/runtime | single missed cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.2608, lin_drift=0.0013 | s0:low_lr_wheel_sep(0.330m) |
| `TIM_09` | A | P1 | Timing/runtime | consecutive missed-cycle injection | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.258, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.330m) |
| `TIM_10` | A | P1 | Timing/runtime | jitter and reset-state tests | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.23deg, vx_rmse=0.259, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.329m); s1:low_lr_wheel_sep(0.329m) |
| `CMD_02` | B | P1 | Command tracking | very-low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=0.61deg, vx_rmse=0.0313, lin_drift=0.0001 |  |
| `CMD_03` | B | P1 | Command tracking | low forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.08deg, vx_rmse=0.013, lin_drift=0.0002 |  |
| `CMD_04` | B | P1 | Command tracking | mid forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.1174, lin_drift=0.003 |  |
| `CMD_06` | B | P1 | Command tracking | ramp 0-to-top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.17deg, vx_rmse=2.479, lin_drift=0.0115 | s0:low_lr_wheel_sep(0.326m) |
| `CMD_07` | B | P1 | Command tracking | step low-to-high | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.95deg, vx_rmse=1.4712, lin_drift=0.0059 | s0:low_lr_wheel_sep(0.324m) |
| `CMD_08` | B | P1 | Command tracking | step high-to-zero | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.12deg, vx_rmse=0.5958, lin_drift=0.2043 | s0:low_lr_wheel_sep(0.305m) |
| `CMD_09` | B | P1 | Command tracking | short top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.43deg, vx_rmse=2.9778, lin_drift=0.0075 | s0:low_lr_wheel_sep(0.334m) |
| `CMD_10` | B | P1 | Command tracking | long top-speed hold | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=2.0837, lin_drift=0.0108 | s0:low_lr_wheel_sep(0.326m) |
| `CMD_11` | B | P1 | Command tracking | repeated accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.75deg, vx_rmse=1.823, lin_drift=0.0007 | s0:low_lr_wheel_sep(0.324m) |
| `CMD_12` | B | P1 | Command tracking | command clamp boundary tests | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.07deg, vx_rmse=3.6191, lin_drift=0.0117 | s0:low_lr_wheel_sep(0.249m) |
| `REV_01` | B | P1 | Reverse/lateral | low reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.57deg, vx_rmse=0.0177, lin_drift=0.0012 |  |
| `REV_02` | B | P1 | Reverse/lateral | mid reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.5deg, vx_rmse=0.1006, lin_drift=0.0008 |  |
| `REV_03` | B | P1 | Reverse/lateral | reverse acceleration | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.5deg, vx_rmse=0.0997, lin_drift=0.0008 |  |
| `REV_04` | B | P1 | Reverse/lateral | reverse-to-forward | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.45deg, vx_rmse=0.0212, lin_drift=0.0005 |  |
| `REV_05` | B | P1 | Reverse/lateral | forward-to-reverse | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=0.0794, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.313m) |
| `REV_06` | B | P1 | Reverse/lateral | pure lateral low | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.87deg, vx_rmse=0.0378 | s0:low_lr_wheel_sep(0.333m) |
| `REV_07` | B | P1 | Reverse/lateral | pure lateral medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.55deg, vx_rmse=0.0308 | s0:low_lr_wheel_sep(0.303m) |
| `REV_08` | B | P1 | Reverse/lateral | lateral accel/decel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.51deg, vx_rmse=0.0717 | s0:low_lr_wheel_sep(0.297m) |
| `REV_09` | B | P1 | Reverse/lateral | forward+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.5deg, vx_rmse=0.2351 | s0:low_lr_wheel_sep(0.319m) |
| `REV_10` | B | P1 | Reverse/lateral | reverse+lateral | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.96deg, vx_rmse=0.1234 | s0:low_lr_wheel_sep(0.330m) |
| `TRN_01` | B | P1 | Command transitions | small steps | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.96deg, vx_rmse=0.1437, lin_drift=0.0003 |  |
| `TRN_02` | B | P1 | Command transitions | large in-range steps | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.84deg, vx_rmse=1.5592, lin_drift=0.0019 | s0:low_lr_wheel_sep(0.326m) |
| `TRN_03` | B | P1 | Command transitions | slow ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.34deg, vx_rmse=0.5291, lin_drift=0.0169 | s0:low_lr_wheel_sep(0.334m) |
| `TRN_04` | B | P1 | Command transitions | fast ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.7315, lin_drift=0.0131 | s0:low_lr_wheel_sep(0.333m) |
| `TRN_05` | B | P1 | Command transitions | abrupt cancel | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.19deg, vx_rmse=0.579, lin_drift=0.19 | s0:low_lr_wheel_sep(0.301m) |
| `TRN_06` | B | P1 | Command transitions | brief command dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.3741, lin_drift=0.0307 | s0:low_lr_wheel_sep(0.332m) |
| `TRN_07` | B | P1 | Command transitions | extended dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.12deg, vx_rmse=0.7749, lin_drift=0.0243 | s0:low_lr_wheel_sep(0.332m) |
| `TRN_08` | B | P1 | Command transitions | recovery after dropout | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.23deg, vx_rmse=1.8903 | s0:low_lr_wheel_sep(0.316m) |
| `TRN_09` | B | P1 | Command transitions | random bounded command schedule | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.86deg, vx_rmse=1.0307 | s0:low_lr_wheel_sep(0.247m); s1:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.285m); s2:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.235m) |
| `TRN_10` | B | P1 | Command transitions | high-speed transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.82deg, vx_rmse=2.3396, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.328m) |
| `WRP_01` | B | P1 | Deployment wrappers | exact wrappers enabled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.49deg, vx_rmse=3.1109, lin_drift=0.0064 | s0:low_lr_wheel_sep(0.338m) |
| `WRP_02` | B | P1 | Deployment wrappers | raw actor diagnostic only | **ADVISORY** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.49deg, vx_rmse=3.1109, lin_drift=0.0064 | s0:low_lr_wheel_sep(0.338m) |
| `WRP_03` | B | P1 | Deployment wrappers | lower command clamp | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.5deg, vx_rmse=1.8992, lin_drift=0.0007 |  |
| `WRP_04` | B | P1 | Deployment wrappers | upper command clamp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.39deg, vx_rmse=5.8505, lin_drift=0.0074 | s0:low_lr_wheel_sep(0.334m) |
| `WRP_05` | B | P1 | Deployment wrappers | yaw/lat-acc envelope edge | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.43deg, vx_rmse=3.5551 | s0:low_lr_wheel_sep(0.333m) |
| `WRP_06` | B | P1 | Deployment wrappers | roll-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=0.7313, lin_drift=0.0036 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.8deg); low_lr_wheel_sep(0.327m) |
| `WRP_07` | B | P1 | Deployment wrappers | pitch-rate governor trigger | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.36deg, vx_rmse=0.6899, lin_drift=0.0027 | s0:low_lr_wheel_sep(0.327m) |
| `WRP_08` | B | P1 | Deployment wrappers | top-speed cap behavior | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.55deg, vx_rmse=2.2275, lin_drift=0.0162 | s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m) |
| `WRP_09` | B | P1 | Deployment wrappers | hold/release ramp behavior | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.36deg, vx_rmse=0.8536, lin_drift=0.0014 |  |
| `WRP_10` | B | P1 | Deployment wrappers | reset/retrigger logic | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.18deg, vx_rmse=0.6823, lin_drift=0.0017 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=20.4deg); low_lr_wheel_sep(0.327m) |
| `YAW_01` | B | P1 | Yaw/turning | pure yaw low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.48deg, vx_rmse=0.0232 |  |
| `YAW_02` | B | P1 | Yaw/turning | pure yaw medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.36deg, vx_rmse=0.0702 |  |
| `YAW_03` | B | P1 | Yaw/turning | yaw at top-speed envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.15deg, vx_rmse=3.3862 | s0:low_lr_wheel_sep(0.335m) |
| `YAW_04` | B | P1 | Yaw/turning | left turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.06deg, vx_rmse=0.1734 | s0:low_lr_wheel_sep(0.319m) |
| `YAW_05` | B | P1 | Yaw/turning | right turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.02deg, vx_rmse=0.1619 | s0:low_lr_wheel_sep(0.300m) |
| `YAW_06` | B | P1 | Yaw/turning | left/right symmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1734, pitch=5.06deg) vs mod falls=0/1 (vx_rmse=0.1619, pitch=5.02deg) | base_s0:low_lr_wheel_sep(0.319m); mod_s0:low_lr_wheel_sep(0.300m) |
| `YAW_07` | B | P1 | Yaw/turning | forward+yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.17deg, vx_rmse=0.0915 |  |
| `YAW_08` | B | P1 | Yaw/turning | reverse+yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.67deg, vx_rmse=0.068 |  |
| `YAW_09` | B | P1 | Yaw/turning | forward+lateral+yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.05deg, vx_rmse=0.2384 | s0:low_lr_wheel_sep(0.331m) |
| `YAW_10` | B | P1 | Yaw/turning | yaw reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.24deg, vx_rmse=0.1059 | s0:low_lr_wheel_sep(0.318m) |
| `YAW_11` | B | P1 | Yaw/turning | alternating yaw commands | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.97deg, vx_rmse=0.1244 | s0:low_lr_wheel_sep(0.314m) |
| `YAW_12` | B | P1 | Yaw/turning | constant-radius circles both directions | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1411, pitch=4.12deg) vs mod falls=0/1 (vx_rmse=0.1433, pitch=4.05deg) |  |
| `BDC_01` | C | P1 | Body collision | front body overhead bounce clearance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.1212, lin_drift=0.0012 |  |
| `BDC_02` | C | P1 | Body collision | rear body clearance during reverse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.1deg, vx_rmse=0.0639, lin_drift=0.0015 |  |
| `BDC_03` | C | P1 | Body collision | left/right side body clearance in narrow corridor | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1514, lin_drift=0.0006 |  |
| `BDC_04` | C | P1 | Body collision | right-side body offset barrier | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1504, lin_drift=0.0006 |  |
| `BDC_05` | C | P1 | Body collision | underside collision over narrow center ridge | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1504, lin_drift=0.0006 |  |
| `DST_01` | C | P1 | Disturbances | small lateral impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.21deg, vx_rmse=0.1442, lin_drift=0.0015 |  |
| `DST_02` | C | P1 | Disturbances | medium lateral impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.21deg, vx_rmse=0.1443, lin_drift=0.0013 |  |
| `DST_03` | C | P1 | Disturbances | large lateral impulse within envelope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1438, lin_drift=0.0149 | s0:low_lr_wheel_sep(0.322m) |
| `DST_04` | C | P1 | Disturbances | forward/back impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.46deg, vx_rmse=0.1836, lin_drift=0.0042 |  |
| `DST_05` | C | P1 | Disturbances | off-center lateral push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1443, lin_drift=0.0265 |  |
| `DST_06` | C | P1 | Disturbances | off-center longitudinal push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1866, lin_drift=0.0183 |  |
| `DST_07` | C | P1 | Disturbances | vertical impulse | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.54deg, vx_rmse=0.1412, lin_drift=0.0038 |  |
| `DST_08` | C | P1 | Disturbances | leg disturbance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.21deg, vx_rmse=0.1412, lin_drift=0.0062 |  |
| `DST_09` | C | P1 | Disturbances | wheel disturbance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.29deg, vx_rmse=0.1439, lin_drift=0.0012 | s0:low_lr_wheel_sep(0.314m) |
| `DST_10` | C | P1 | Disturbances | sustained lateral force | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1495, lin_drift=0.046 | s0:low_lr_wheel_sep(0.329m) |
| `DST_11` | C | P1 | Disturbances | sustained longitudinal force | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.39deg, vx_rmse=0.2036, lin_drift=0.0002 |  |
| `DST_12` | C | P1 | Disturbances | push during top speed/ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.43deg, vx_rmse=3.1755, lin_drift=0.0016 | s0:low_lr_wheel_sep(0.296m) |
| `FRC_01` | C | P1 | Friction/traction | high uniform friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.22deg, vx_rmse=0.3989, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.331m) |
| `FRC_02` | C | P1 | Friction/traction | nominal friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.392, lin_drift=0.0351 | s0:low_lr_wheel_sep(0.332m) |
| `FRC_03` | C | P1 | Friction/traction | low friction low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.47deg, vx_rmse=0.0136, lin_drift=0.0002 |  |
| `FRC_04` | C | P1 | Friction/traction | low friction medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.31deg, vx_rmse=0.1974, lin_drift=0.0039 |  |
| `FRC_05` | C | P1 | Friction/traction | low friction high speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.35deg, vx_rmse=0.3946, lin_drift=0.003 |  |
| `FRC_06` | C | P1 | Friction/traction | left-right asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.38deg, vx_rmse=0.1802, lin_drift=0.0933 | s0:low_lr_wheel_sep(0.319m) |
| `FRC_07` | C | P1 | Friction/traction | front-rear asymmetry | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.43deg, vx_rmse=0.2354, lin_drift=0.009 |  |
| `FRC_08` | C | P1 | Friction/traction | single-wheel low friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=0.1971, lin_drift=0.045 |  |
| `FRC_09` | C | P1 | Friction/traction | diagonal pair low friction | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.52deg, vx_rmse=0.1725, lin_drift=0.0801 |  |
| `FRC_10` | C | P1 | Friction/traction | two adjacent low-friction wheels | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.45deg, vx_rmse=0.2304, lin_drift=0.0106 |  |
| `FRC_11` | C | P1 | Friction/traction | sudden friction transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.4003, lin_drift=0.0271 | s0:low_lr_wheel_sep(0.335m) |
| `FRC_12` | C | P1 | Friction/traction | transition during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.93deg, vx_rmse=0.3575 | s0:low_lr_wheel_sep(0.292m) |
| `FTR_01` | C | P1 | Foot collision and tripping | front-left foot/wheel obstacle impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.55deg, vx_rmse=0.15, lin_drift=0.0033 |  |
| `FTR_02` | C | P1 | Foot collision and tripping | front-right foot/wheel obstacle impact | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.54deg, vx_rmse=0.1482, lin_drift=0.0021 |  |
| `FTR_03` | C | P1 | Foot collision and tripping | rear-left foot/phase-shifted impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.52deg, vx_rmse=0.1931, lin_drift=0.007 | s0:low_lr_wheel_sep(0.311m) |
| `FTR_04` | C | P1 | Foot collision and tripping | rear-right foot/phase-shifted impact | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.98deg, vx_rmse=0.2585, lin_drift=0.0051 | s0:low_lr_wheel_sep(0.306m) |
| `FTR_05` | C | P1 | Foot collision and tripping | foot landing on obstacle edge | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.38deg, vx_rmse=0.1674, lin_drift=0.0018 |  |
| `FTR_06` | C | P1 | Foot collision and tripping | foot landing beside raised block | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.61deg, vx_rmse=0.1599, lin_drift=0.0141 | s0:low_lr_wheel_sep(0.333m) |
| `FTR_07` | C | P1 | Foot collision and tripping | foot entering shallow depression | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.2019, lin_drift=0.002 |  |
| `FTR_08` | C | P1 | Foot collision and tripping | foot catching vertical obstacle face | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.37deg, vx_rmse=0.0831, lin_drift=0.0039 |  |
| `OBS_01` | C | P1 | Obstacle collision avoidance | single low obstacle (5cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.16deg, vx_rmse=0.1593, lin_drift=0.0014 |  |
| `OBS_02` | C | P0 | Obstacle collision avoidance | single tall obstacle (12cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.34deg, vx_rmse=0.2208, lin_drift=0.0046 |  |
| `OBS_03` | C | P1 | Obstacle collision avoidance | wide obstacle (9cm x 6m) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.2001, lin_drift=0.0123 | s0:low_lr_wheel_sep(0.296m) |
| `OBS_04` | C | P1 | Obstacle collision avoidance | narrow passage gap (0.75m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.44deg, vx_rmse=0.0025, lin_drift=0.0003 |  |
| `OBS_05` | C | P0 | Obstacle collision avoidance | two obstacles with tight narrow gap (0.55m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.44deg, vx_rmse=0.0025, lin_drift=0.0003 |  |
| `OBS_06` | C | P1 | Obstacle collision avoidance | staggered obstacles slalom | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.61deg, vx_rmse=0.106, lin_drift=0.0033 |  |
| `OBS_07` | C | P1 | Obstacle collision avoidance | random obstacle placements | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.62deg, vx_rmse=0.167, lin_drift=0.0063 | s0:low_lr_wheel_sep(0.336m); s1:low_lr_wheel_sep(0.340m); s2:low_lr_wheel_sep(0.321m) |
| `OBS_08` | C | P1 | Obstacle collision avoidance | left-side obstacle (10cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1743, lin_drift=0.0007 |  |
| `OBS_09` | C | P1 | Obstacle collision avoidance | right-side obstacle (10cm) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1673, lin_drift=0.0002 |  |
| `OBS_10` | C | P1 | Obstacle collision avoidance | obstacle during turning | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.69deg, vx_rmse=0.1363 |  |
| `PLD_01` | C | P1 | Payload/CG | nominal unloaded | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.5291, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.302m) |
| `PLD_02` | C | P1 | Payload/CG | centered payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.36deg, vx_rmse=0.3938, lin_drift=0.0262 | s0:low_lr_wheel_sep(0.335m) |
| `PLD_03` | C | P1 | Payload/CG | minimum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.5deg, vx_rmse=0.5032, lin_drift=0.0025 | s0:low_lr_wheel_sep(0.307m) |
| `PLD_04` | C | P1 | Payload/CG | maximum payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.26deg, vx_rmse=0.521, lin_drift=0.001 | s0:low_lr_wheel_sep(0.331m) |
| `PLD_05` | C | P1 | Payload/CG | front CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.55deg, vx_rmse=0.4716, lin_drift=0.0033 | s0:low_lr_wheel_sep(0.335m) |
| `PLD_06` | C | P1 | Payload/CG | rear CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.09deg, vx_rmse=0.344, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.337m) |
| `PLD_07` | C | P1 | Payload/CG | left CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.29deg, vx_rmse=0.3801, lin_drift=0.0335 | s0:low_lr_wheel_sep(0.333m) |
| `PLD_08` | C | P1 | Payload/CG | right CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.3deg, vx_rmse=0.3765, lin_drift=0.0392 | s0:low_lr_wheel_sep(0.332m) |
| `PLD_09` | C | P1 | Payload/CG | diagonal CG extreme | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.5deg, vx_rmse=0.4087, lin_drift=0.0303 | s0:low_lr_wheel_sep(0.334m) |
| `PLD_10` | C | P1 | Payload/CG | high vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.46deg, vx_rmse=0.3971, lin_drift=0.0341 | s0:low_lr_wheel_sep(0.333m) |
| `PLD_11` | C | P1 | Payload/CG | low vertical CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.16deg, vx_rmse=0.4097, lin_drift=0.037 | s0:low_lr_wheel_sep(0.333m) |
| `PLD_12` | C | P1 | Payload/CG | max payload+offset CG+top speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.72deg, vx_rmse=3.185, lin_drift=0.0739 | s0:low_lr_wheel_sep(0.329m) |
| `PSH_01` | C | P1 | Push-induced falls | forward push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.2476, lin_drift=0.0059 |  |
| `PSH_02` | C | P1 | Push-induced falls | backward push | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1968, lin_drift=0.0202 |  |
| `PSH_03` | C | P0 | Push-induced falls | left push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.29deg, vx_rmse=0.1324, lin_drift=0.0347 | s0:low_lr_wheel_sep(0.307m) |
| `PSH_04` | C | P0 | Push-induced falls | right push (300N + 12kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.29deg, vx_rmse=0.1295, lin_drift=0.0209 | s0:low_lr_wheel_sep(0.314m) |
| `RPO_01` | C | P1 | Repeated obstacle stress | single 10cm oblique approach obstacle (20 deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.59deg, vx_rmse=0.1628, lin_drift=0.0036 | s0:low_lr_wheel_sep(0.319m) |
| `RPO_02` | C | P0 | Repeated obstacle stress | two consecutive 10cm obstacles (0.10m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.12deg, vx_rmse=0.1501, lin_drift=0.0028 | s0:low_lr_wheel_sep(0.305m) |
| `RPO_03` | C | P0 | Repeated obstacle stress | three consecutive 10cm obstacles (0.20m interval) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.79deg, vx_rmse=0.2029, lin_drift=0.0018 |  |
| `RPO_04` | C | P0 | Repeated obstacle stress | five consecutive 10cm obstacles (0.30m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.04deg, vx_rmse=0.3931, lin_drift=0.005 | s0:low_lr_wheel_sep(0.325m) |
| `TER_01` | C | P2 | Terrain/obstacles | flat baseline | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.1174, lin_drift=0.003 |  |
| `TER_02` | C | P2 | Terrain/obstacles | small roughness | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.27deg, vx_rmse=0.1228, lin_drift=0.0046 |  |
| `TER_03` | C | P2 | Terrain/obstacles | maximum training roughness | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=0.162, lin_drift=0.0035 |  |
| `TER_04` | C | P2 | Terrain/obstacles | roughness low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.38deg, vx_rmse=0.0145, lin_drift=0.0018 |  |
| `TER_05` | C | P2 | Terrain/obstacles | roughness medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.27deg, vx_rmse=0.1228, lin_drift=0.0046 |  |
| `TER_06` | C | P2 | Terrain/obstacles | roughness high speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.21deg, vx_rmse=0.4774, lin_drift=0.0005 | s0:low_lr_wheel_sep(0.331m) |
| `TER_07` | C | P2 | Terrain/obstacles | small isolated obstacle | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.89deg, vx_rmse=0.1554, lin_drift=0.0008 |  |
| `TER_08` | C | P2 | Terrain/obstacles | lower obstacle bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.94deg, vx_rmse=0.158, lin_drift=0.0017 |  |
| `TER_09` | C | P2 | Terrain/obstacles | upper obstacle bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1885, lin_drift=0.0016 |  |
| `TER_10` | C | P2 | Terrain/obstacles | oblique obstacle approach | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.64deg, vx_rmse=0.146, lin_drift=0.0029 | s0:low_lr_wheel_sep(0.312m) |
| `TER_11` | C | P2 | Terrain/obstacles | obstacle during turn | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.83deg, vx_rmse=0.1359 |  |
| `TER_12` | C | P2 | Terrain/obstacles | repeated uneven contacts | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.95deg, vx_rmse=0.1381, lin_drift=0.0091 | s0:low_lr_wheel_sep(0.312m) |
| `WFR_01` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.15 | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.48deg, vx_rmse=0.5869, lin_drift=0.0017 |  |
| `WFR_02` | C | P0 | Per-wheel friction stress | uniform wheel friction mu=0.25 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.35deg, vx_rmse=0.334, lin_drift=0.0038 | s0:low_lr_wheel_sep(0.338m); s1:low_lr_wheel_sep(0.338m) |
| `WFR_03` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.40 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.22deg, vx_rmse=0.294, lin_drift=0.002 | s0:low_lr_wheel_sep(0.333m); s1:low_lr_wheel_sep(0.333m) |
| `WFR_04` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=0.70 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.21deg, vx_rmse=0.2642, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.328m) |
| `WFR_05` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.00 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.23deg, vx_rmse=0.25, lin_drift=0.0025 | s0:low_lr_wheel_sep(0.329m); s1:low_lr_wheel_sep(0.329m) |
| `WFR_06` | C | P1 | Per-wheel friction stress | uniform wheel friction mu=1.30 | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=3.24deg, vx_rmse=0.25, lin_drift=0.0027 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.328m) |
| `WFR_07` | C | P0 | Per-wheel friction stress | FL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.17deg, vx_rmse=0.3295, lin_drift=0.0516 | s0:low_lr_wheel_sep(0.328m) |
| `WFR_08` | C | P0 | Per-wheel friction stress | FR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.13deg, vx_rmse=0.3375, lin_drift=0.0606 | s0:low_lr_wheel_sep(0.328m) |
| `WFR_09` | C | P0 | Per-wheel friction stress | RL wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.14deg, vx_rmse=0.2203, lin_drift=0.0601 | s0:low_lr_wheel_sep(0.334m) |
| `WFR_10` | C | P0 | Per-wheel friction stress | RR wheel low friction (0.20), remaining normal (0.80) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.15deg, vx_rmse=0.216, lin_drift=0.0681 | s0:low_lr_wheel_sep(0.334m) |
| `WFR_11` | C | P0 | Per-wheel friction stress | both left wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.73deg, vx_rmse=0.2799, lin_drift=0.1026 | s0:low_lr_wheel_sep(0.331m); linear_drift_diag(vy=0.103m/s, wz=0.007rad/s, lat=0.01m) |
| `WFR_12` | C | P0 | Per-wheel friction stress | both right wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.86deg, vx_rmse=0.2802, lin_drift=0.1098 | s0:low_lr_wheel_sep(0.328m); linear_drift_diag(vy=0.110m/s, wz=0.007rad/s, lat=0.03m) |
| `WFR_13` | C | P0 | Per-wheel friction stress | both front wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.32deg, vx_rmse=0.3924, lin_drift=0.0067 | s0:low_lr_wheel_sep(0.335m) |
| `WFR_14` | C | P0 | Per-wheel friction stress | both rear wheels low friction (0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.99deg, vx_rmse=0.1742, lin_drift=0.0019 | s0:low_lr_wheel_sep(0.338m) |
| `WFR_15` | C | P0 | Per-wheel friction stress | diagonally opposite wheels low friction (FL,RR=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.14deg, vx_rmse=0.2912, lin_drift=0.0206 | s0:low_lr_wheel_sep(0.337m) |
| `WFR_16` | C | P1 | Per-wheel friction stress | three wheels high (1.20) and one wheel low (RL=0.18) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.08deg, vx_rmse=0.2039, lin_drift=0.0683 | s0:low_lr_wheel_sep(0.333m) |
| `WFR_17` | C | P0 | Per-wheel friction stress | random independent friction across all four wheels | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.29deg, vx_rmse=0.2837, lin_drift=0.0091 | s0:low_lr_wheel_sep(0.327m); s1:low_lr_wheel_sep(0.330m); s2:low_lr_wheel_sep(0.330m) |
| `WFR_18` | C | P0 | Per-wheel friction stress | one wheel (FL) suddenly losing traction at t=2.5s | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.3358, lin_drift=0.0586 | s0:low_lr_wheel_sep(0.330m) |
| `WFR_19` | C | P1 | Per-wheel friction stress | one wheel (FR) gradually losing traction (t=2.0..5.0s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.3182, lin_drift=0.0493 | s0:low_lr_wheel_sep(0.330m) |
| `WFR_20` | C | P1 | Per-wheel friction stress | one wheel (RL) recovering traction (t=2.0..4.5s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.23deg, vx_rmse=0.244, lin_drift=0.0256 | s0:low_lr_wheel_sep(0.331m) |
| `WFR_21` | C | P0 | Per-wheel friction stress | wheel transitioning between two terrain surfaces (x=2.5m) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.94deg, vx_rmse=0.1056, lin_drift=0.0007 |  |
| `WFR_22` | C | P1 | Per-wheel friction stress | front wheels on low-mu surface and rear on high-mu surface | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.01deg, vx_rmse=0.0397, lin_drift=0.0009 |  |
| `WFR_23` | C | P1 | Per-wheel friction stress | left and right wheels on surfaces with different friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.05deg, vx_rmse=0.1166, lin_drift=0.021 | s0:low_lr_wheel_sep(0.336m) |
| `RMP_01` | D | P1 | Ramp all-directional stress | 0-deg flat multi-axis baseline sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.23deg, vx_rmse=0.6697, lin_drift=0.0057 | s0:low_lr_wheel_sep(0.248m) |
| `RMP_02` | D | P1 | Ramp all-directional stress | 5-deg uphill vs downhill forward/backward | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.6958, pitch=7.71deg) vs mod falls=0/1 (vx_rmse=0.7344, pitch=7.31deg) | base_s0:low_lr_wheel_sep(0.312m); mod_s0:low_lr_wheel_sep(0.286m) |
| `RMP_03` | D | P1 | Ramp all-directional stress | 10-deg uphill vs downhill reverse (-1.5 m/s) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1558, pitch=8.41deg) vs mod falls=0/1 (vx_rmse=0.0654, pitch=1.65deg) |  |
| `RMP_04` | D | P1 | Ramp all-directional stress | 15-deg uphill vs downhill stationary hold (12kg corner CG) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1568, pitch=2.79deg) vs mod falls=0/1 (vx_rmse=0.1571, pitch=3.97deg) |  |
| `RMP_05` | D | P1 | Ramp all-directional stress | 20-deg uphill slow-max-reverse sweep | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.44deg, vx_rmse=4.3532, lin_drift=0.0195 | s0:low_lr_wheel_sep(0.336m) |
| `RMP_06` | D | P0 | Ramp all-directional stress | 20-deg downhill reverse (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.85deg, vx_rmse=0.1897, lin_drift=0.0089 |  |
| `RMP_10` | D | P1 | Ramp all-directional stress | 20-deg cross-slope pure lateral both directions | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.0747, pitch=3.95deg) vs mod falls=0/1 (vx_rmse=0.0337, pitch=4.32deg) | base_s0:low_lr_wheel_sep(0.308m); mod_s0:low_lr_wheel_sep(0.313m) |
| `RMP_13` | D | P1 | Ramp all-directional stress | 20-deg uphill vs downhill forward + lateral | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2079, pitch=12.56deg) vs mod falls=0/1 (vx_rmse=0.5154, pitch=15.09deg) | base_s0:low_lr_wheel_sep(0.259m); mod_s0:low_lr_wheel_sep(0.273m) |
| `RMP_18` | D | P0 | Ramp all-directional stress | 3D ramp flat->25deg up->plateau->25deg down->flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=23.02deg, vx_rmse=1.3178, lin_drift=0.0122 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.1deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.224m) |
| `RMP_21` | D | P1 | Ramp all-directional stress | multi-inclination ramp transition (10deg -> 25deg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.05deg, vx_rmse=0.5498, lin_drift=0.0003 | s0:low_lr_wheel_sep(0.313m) |
| `SLP_01` | D | P1 | Slopes/ramp/lateral traverse | low uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.11deg, vx_rmse=0.2601, lin_drift=0.0016 | s0:low_lr_wheel_sep(0.336m) |
| `SLP_02` | D | P1 | Slopes/ramp/lateral traverse | medium uphill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.61deg, vx_rmse=0.3595, lin_drift=0.0126 | s0:low_lr_wheel_sep(0.326m) |
| `SLP_03` | D | P1 | Slopes/ramp/lateral traverse | steep uphill low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.27deg, vx_rmse=0.1573, lin_drift=0.0412 | s0:low_lr_wheel_sep(0.319m) |
| `SLP_04` | D | P1 | Slopes/ramp/lateral traverse | steep uphill medium speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.5deg, vx_rmse=2.042, lin_drift=0.0266 |  |
| `SLP_05` | D | P0 | Slopes/ramp/lateral traverse | steep ramp top-speed known-fall reproduction | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.8deg, vx_rmse=6.4468, lin_drift=0.0231 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m) |
| `SLP_06` | D | P0 | Slopes/ramp/lateral traverse | same ramp with tip-control enabled | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.8deg, vx_rmse=6.4468, lin_drift=0.0231 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m) |
| `SLP_07` | D | P1 | Slopes/ramp/lateral traverse | ramp entry transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.97deg, vx_rmse=0.4664, lin_drift=0.0061 | s0:low_cross_leg_clear(0.011m); low_lr_wheel_sep(0.242m) |
| `SLP_08` | D | P1 | Slopes/ramp/lateral traverse | crest transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.87deg, vx_rmse=0.4538, lin_drift=0.0013 | s0:low_cross_leg_clear(0.009m); low_lr_wheel_sep(0.249m) |
| `SLP_09` | D | P1 | Slopes/ramp/lateral traverse | ramp exit transition | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.86deg, vx_rmse=0.253, lin_drift=0.0051 | s0:low_lr_wheel_sep(0.309m) |
| `SLP_10` | D | P1 | Slopes/ramp/lateral traverse | low downhill | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.34deg, vx_rmse=0.1401, lin_drift=0.001 |  |
| `SLP_11` | D | P1 | Slopes/ramp/lateral traverse | medium downhill | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.51deg, vx_rmse=0.5085, lin_drift=0.0373 | s0:low_lr_wheel_sep(0.323m) |
| `SLP_12` | D | P1 | Slopes/ramp/lateral traverse | steep downhill controlled | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.07deg, vx_rmse=0.9138, lin_drift=0.0051 | s0:low_cross_leg_clear(0.015m) |
| `SLP_13` | D | P1 | Slopes/ramp/lateral traverse | downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.78deg, vx_rmse=0.3441, lin_drift=0.2744 | s0:low_lr_wheel_sep(0.275m); braking_slow_settling(vx_end=0.25m/s, mean_last_0.5s=0.25m/s) |
| `SLP_14` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse left-to-right | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=1.7deg, vx_rmse=0.1604, lin_drift=0.0163 |  |
| `SLP_15` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse right-to-left | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=1.91deg, vx_rmse=0.1845, lin_drift=0.0559 |  |
| `SLP_16` | D | P0 | Slopes/ramp/lateral traverse | lateral traverse with forward motion+yaw | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.39deg, vx_rmse=0.2238 |  |
| `TIP_01` | D | P1 | Tip control/recovery | pitch perturbation low speed | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.37deg, vx_rmse=0.016, lin_drift=0.0002 |  |
| `TIP_02` | D | P1 | Tip control/recovery | pitch perturbation medium | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.47deg, vx_rmse=0.1214, lin_drift=0.0031 |  |
| `TIP_03` | D | P1 | Tip control/recovery | roll perturbation low speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.08deg, vx_rmse=0.0138, lin_drift=0.0001 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.0deg) |
| `TIP_04` | D | P1 | Tip control/recovery | roll perturbation medium | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.1168, lin_drift=0.0035 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=21.5deg) |
| `TIP_05` | D | P1 | Tip control/recovery | combined pitch+roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.65deg, vx_rmse=0.1372, lin_drift=0.0178 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.0deg) |
| `TIP_06` | D | P1 | Tip control/recovery | top-speed pitch perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.22deg, vx_rmse=2.9717, lin_drift=0.0048 | s0:low_lr_wheel_sep(0.315m) |
| `TIP_07` | D | P1 | Tip control/recovery | top-speed roll perturbation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.16deg, vx_rmse=3.0272, lin_drift=0.0058 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.9deg); low_lr_wheel_sep(0.326m) |
| `TIP_08` | D | P0 | Tip control/recovery | known ramp fall paired baseline/modified | **WARN** | paired n=3: base falls=0/3 (vx_rmse=6.4468, pitch=11.8deg) vs mod falls=0/3 (vx_rmse=6.4468, pitch=11.8deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); base_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); base_s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m); mod_s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.329m) |
| `TIP_09` | D | P1 | Tip control/recovery | near-tip safe-state recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.7deg, vx_rmse=0.7243, lin_drift=0.0307 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.5deg); low_lr_wheel_sep(0.322m) |
| `TIP_10` | D | P1 | Tip control/recovery | activation threshold sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.7926, pitch=10.09deg) vs mod falls=0/1 (vx_rmse=0.5112, pitch=9.09deg) | base_s0:low_lr_wheel_sep(0.322m); mod_s0:low_lr_wheel_sep(0.314m) |
| `TIP_11` | D | P1 | Tip control/recovery | hysteresis/release test | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.34deg, vx_rmse=0.803, lin_drift=0.0051 | s0:low_lr_wheel_sep(0.324m) |
| `TIP_12` | D | P1 | Tip control/recovery | interaction with governor/history | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.66deg, vx_rmse=2.4671, lin_drift=0.4505 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.6deg); low_lr_wheel_sep(0.315m) |
| `ACT_01` | E | P0 | Actuator realism/sustained torque | official torque-speed curve validation | **PASS** | Official xterra2026 curve validated (hip 0-spd=38.71 Nm, knee=77.42 Nm, flipped braking verified) |  |
| `ACT_02` | E | P0 | Actuator realism/sustained torque | brief peak torque demand | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.24deg, vx_rmse=3.1266, lin_drift=0.0012 |  |
| `ACT_03` | E | P0 | Actuator realism/sustained torque | continuous demand below peak | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.1191, lin_drift=0.003 |  |
| `ACT_04` | E | P0 | Actuator realism/sustained torque | long high-knee demand | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.5deg, vx_rmse=2.0837, lin_drift=0.0108 | s0:low_lr_wheel_sep(0.326m) |
| `ACT_05` | E | P0 | Actuator realism/sustained torque | thermal-risk proxy/continuous-limit exceedance | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.01deg, vx_rmse=6.7509, lin_drift=0.0132 |  |
| `ACT_06` | E | P0 | Actuator realism/sustained torque | repeated peak bursts with recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.53deg, vx_rmse=3.4744, lin_drift=0.0017 | s0:low_lr_wheel_sep(0.300m) |
| `ACT_07` | E | P1 | Actuator realism/sustained torque | working-speed curve knee | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.16deg, vx_rmse=0.5483, lin_drift=0.0136 | s0:low_lr_wheel_sep(0.331m) |
| `ACT_08` | E | P1 | Actuator realism/sustained torque | low-speed high-torque bounded test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.26deg, vx_rmse=0.2957, lin_drift=0.0337 |  |
| `ACT_09` | E | P1 | Actuator realism/sustained torque | drive/brake asymmetry | **WARN** | paired n=1: base falls=0/1 (vx_rmse=2.999, pitch=5.01deg) vs mod falls=0/1 (vx_rmse=2.999, pitch=5.01deg) | base_s0:low_lr_wheel_sep(0.287m); mod_s0:low_lr_wheel_sep(0.287m) |
| `ACT_10` | E | P1 | Actuator realism/sustained torque | acceleration saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.82deg, vx_rmse=4.2444, lin_drift=0.0399 | s0:low_lr_wheel_sep(0.333m) |
| `ACT_11` | E | P1 | Actuator realism/sustained torque | turning saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.97deg, vx_rmse=0.154 | s0:low_lr_wheel_sep(0.328m) |
| `ACT_12` | E | P1 | Actuator realism/sustained torque | ramp ascent saturation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.99deg, vx_rmse=2.7954, lin_drift=0.0161 |  |
| `ACT_13` | E | P1 | Actuator realism/sustained torque | ramp descent/braking saturation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.5deg, vx_rmse=1.1341, lin_drift=0.1315 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `ACT_14` | E | P1 | Actuator realism/sustained torque | effort derating sensitivity | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.5378, pitch=3.25deg) vs mod falls=0/1 (vx_rmse=0.5329, pitch=3.25deg) | base_s0:low_lr_wheel_sep(0.326m); mod_s0:low_lr_wheel_sep(0.327m) |
| `TRQ_01` | E | P1 | Actuator torque stress | 100% official leg curve baseline (20deg climb, 12kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.54deg, vx_rmse=2.7515, lin_drift=0.0008 |  |
| `TRQ_02` | E | P1 | Actuator torque stress | 95% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.54deg, vx_rmse=2.7515, lin_drift=0.0008 |  |
| `TRQ_03` | E | P0 | Actuator torque stress | 90% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.59deg, vx_rmse=2.7932, lin_drift=0.013 |  |
| `TRQ_04` | E | P0 | Actuator torque stress | 85% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.4deg, vx_rmse=2.8034, lin_drift=0.0105 |  |
| `TRQ_07` | E | P0 | Actuator torque stress | sudden step drop to 75% torque on 20deg climb | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.4deg, vx_rmse=1.3002, lin_drift=0.0125 |  |
| `TRQ_08` | E | P1 | Actuator torque stress | gradual torque ramp down to 70% over 7s | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.4deg, vx_rmse=1.2976, lin_drift=0.0125 |  |
| `TRQ_14` | E | P0 | Actuator torque stress | low-speed max plateau torque demand (25deg climb + step) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.34deg, vx_rmse=0.3369, lin_drift=0.0036 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.294m) |
| `TRQ_15` | E | P0 | Actuator torque stress | high-speed near zero-torque knee stress | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=3.9598 | s0:low_lr_wheel_sep(0.324m) |
| `TRQ_19` | E | P1 | Actuator torque stress | PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.1341, pitch=20.5deg) vs mod falls=0/1 (vx_rmse=1.1309, pitch=20.49deg) | base_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); mod_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.215m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `TRQ_20` | E | P1 | Actuator torque stress | PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill | **WARN** | paired n=1: base falls=0/1 (vx_rmse=1.1341, pitch=20.5deg) vs mod falls=0/1 (vx_rmse=1.1341, pitch=20.5deg) | base_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); mod_s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `ADV_15` | F | P1 | Adversarial edge stress | single-channel IMU gyro delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.2944, lin_drift=0.0348 | s0:low_lr_wheel_sep(0.333m) |
| `ADV_16` | F | P1 | Adversarial edge stress | single-channel projected gravity delay (30 ms) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.46deg, vx_rmse=0.4106, lin_drift=0.0327 | s0:low_lr_wheel_sep(0.331m) |
| `DYN_01` | F | P1 | PD/dynamics sensitivity | nominal gains | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.3899, lin_drift=0.0354 | s0:low_lr_wheel_sep(0.332m) |
| `DYN_02` | F | P1 | PD/dynamics sensitivity | lower gain bound | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.25deg, vx_rmse=0.1899, lin_drift=0.0048 |  |
| `DYN_03` | F | P1 | PD/dynamics sensitivity | upper gain bound | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.57deg, vx_rmse=0.5446, lin_drift=0.0014 | s0:low_lr_wheel_sep(0.320m) |
| `DYN_04` | F | P1 | PD/dynamics sensitivity | Kp variation only | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.9deg, vx_rmse=0.2175, lin_drift=0.006 |  |
| `DYN_05` | F | P1 | PD/dynamics sensitivity | Kd variation only | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.56deg, vx_rmse=0.4727, lin_drift=0.0086 | s0:low_lr_wheel_sep(0.332m) |
| `DYN_06` | F | P2 | PD/dynamics sensitivity | joint damping variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.84deg, vx_rmse=0.4613, lin_drift=0.0247 | s0:low_lr_wheel_sep(0.332m) |
| `DYN_07` | F | P2 | PD/dynamics sensitivity | friction-loss variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.83deg, vx_rmse=0.4563, lin_drift=0.0183 | s0:low_lr_wheel_sep(0.336m) |
| `DYN_08` | F | P2 | PD/dynamics sensitivity | link mass/inertia variation | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.89deg, vx_rmse=0.384, lin_drift=0.0027 | s0:low_lr_wheel_sep(0.336m) |
| `DYN_09` | F | P2 | PD/dynamics sensitivity | bandwidth variation | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.87deg, vx_rmse=0.5228, lin_drift=0.0114 |  |
| `DYN_10` | F | P1 | PD/dynamics sensitivity | combined gain+derating+payload | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.11deg, vx_rmse=0.3454, lin_drift=0.0043 | s0:low_lr_wheel_sep(0.338m) |
| `LAT_01` | F | P1 | Sensor latency stress | 0 ms delay baseline | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.3901, lin_drift=0.0325 | s0:low_lr_wheel_sep(0.332m) |
| `LAT_02` | F | P1 | Sensor latency stress | 10 ms sub-tick observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.52deg, vx_rmse=0.4877, lin_drift=0.0244 | s0:low_lr_wheel_sep(0.336m) |
| `LAT_03` | F | P0 | Sensor latency stress | 20 ms (1-tick) observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.5871, lin_drift=0.0167 | s0:low_lr_wheel_sep(0.337m) |
| `LAT_04` | F | P1 | Sensor latency stress | 30 ms observation delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.6deg, vx_rmse=0.6507, lin_drift=0.0246 | s0:low_lr_wheel_sep(0.334m) |
| `LAT_06` | F | P0 | Sensor latency stress | variable bounded observation jitter (10..30 ms) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.34deg, vx_rmse=0.592, lin_drift=0.03 | s1:low_lr_wheel_sep(0.337m) |
| `LAT_07` | F | P0 | Sensor latency stress | 20 ms delay + isolated dropped & repeated frames | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.53deg, vx_rmse=0.5877, lin_drift=0.0214 | s0:low_lr_wheel_sep(0.337m); s1:low_lr_wheel_sep(0.331m) |
| `SIM_01` | F | P2 | Physics/contact sim2sim | training/eval timestep sweep | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.4018, pitch=3.82deg) vs mod falls=0/1 (vx_rmse=0.3957, pitch=3.76deg) | base_s0:low_lr_wheel_sep(0.336m); mod_s0:low_lr_wheel_sep(0.334m) |
| `SIM_02` | F | P2 | Physics/contact sim2sim | integrator comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.3943, pitch=3.75deg) vs mod falls=0/1 (vx_rmse=0.3943, pitch=3.75deg) | base_s0:low_lr_wheel_sep(0.338m); mod_s0:low_lr_wheel_sep(0.338m) |
| `SIM_03` | F | P2 | Physics/contact sim2sim | contact dimensionality comparison | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.1735, pitch=5.06deg) vs mod falls=0/1 (vx_rmse=0.113, pitch=4.79deg) | base_s0:low_lr_wheel_sep(0.319m); mod_s0:low_cross_leg_clear(0.013m); low_lr_wheel_sep(0.290m) |
| `SIM_04` | F | P2 | Physics/contact sim2sim | torsional friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.89deg, vx_rmse=0.1774 | s0:low_lr_wheel_sep(0.316m) |
| `SIM_05` | F | P2 | Physics/contact sim2sim | rolling friction sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.15deg, vx_rmse=0.1778, lin_drift=0.0079 | s0:low_lr_wheel_sep(0.330m) |
| `SIM_06` | F | P2 | Physics/contact sim2sim | contact stiffness sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.4334, lin_drift=0.037 | s0:low_lr_wheel_sep(0.336m) |
| `SIM_07` | F | P2 | Physics/contact sim2sim | contact damping sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.83deg, vx_rmse=0.3926, lin_drift=0.0314 | s0:low_lr_wheel_sep(0.336m) |
| `SIM_08` | F | P2 | Physics/contact sim2sim | compliant ground model | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.97deg, vx_rmse=0.4849, lin_drift=0.023 | s0:low_lr_wheel_sep(0.338m) |
| `SIM_09` | F | P2 | Physics/contact sim2sim | collision geometry/contact point sensitivity | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.71deg, vx_rmse=0.4611, lin_drift=0.0185 | s0:low_lr_wheel_sep(0.331m) |
| `SIM_10` | F | P2 | Physics/contact sim2sim | one-factor-at-a-time model mismatch | **PASS** | OFAT sim2sim sensitivity: 9/9 passed |  |
| `SNS_01` | F | P1 | Sensors/history | clean observations | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.392, lin_drift=0.0351 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_02` | F | P1 | Sensors/history | low gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.85deg, vx_rmse=0.3944, lin_drift=0.021 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_03` | F | P1 | Sensors/history | high plausible gyro noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.08deg, vx_rmse=0.3876, lin_drift=0.0083 | s0:low_lr_wheel_sep(0.334m) |
| `SNS_04` | F | P1 | Sensors/history | orientation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.38deg, vx_rmse=0.4092, lin_drift=0.0075 | s0:low_lr_wheel_sep(0.337m) |
| `SNS_05` | F | P1 | Sensors/history | encoder noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.8deg, vx_rmse=0.4006, lin_drift=0.0263 | s0:low_lr_wheel_sep(0.334m) |
| `SNS_06` | F | P1 | Sensors/history | encoder bias all joints | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.75deg, vx_rmse=0.4065, lin_drift=0.0135 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_07` | F | P1 | Sensors/history | single-joint bias | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.91deg, vx_rmse=0.3406, lin_drift=0.0111 | s0:low_lr_wheel_sep(0.337m) |
| `SNS_08` | F | P1 | Sensors/history | velocity-estimation noise | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.85deg, vx_rmse=0.3937, lin_drift=0.0245 | s0:low_lr_wheel_sep(0.333m) |
| `SNS_09` | F | P1 | Sensors/history | low observation delay | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.11deg, vx_rmse=0.5813, lin_drift=0.0072 |  |
| `SNS_10` | F | P1 | Sensors/history | upper plausible delay | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.7deg, vx_rmse=0.6246, lin_drift=0.0044 | s0:low_lr_wheel_sep(0.333m) |
| `SNS_11` | F | P1 | Sensors/history | filter lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.74deg, vx_rmse=0.3433, lin_drift=0.0125 | s0:low_lr_wheel_sep(0.332m) |
| `SNS_12` | F | P1 | Sensors/history | timestamp jitter | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.87deg, vx_rmse=0.4695, lin_drift=0.0116 | s0:low_lr_wheel_sep(0.337m) |
| `TRQ_10` | F | P1 | Actuator torque stress | seeded random bounded torque fluctuation (72%-100%) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.69deg, vx_rmse=1.1676, lin_drift=0.0122 | s0:low_lr_wheel_sep(0.310m); s1:low_lr_wheel_sep(0.309m); s2:low_lr_wheel_sep(0.310m) |
| `ADV_01` | G | P1 | Adversarial edge stress | lateral 250N push while climbing 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.93deg, vx_rmse=0.7326, lin_drift=0.01 | s0:low_lr_wheel_sep(0.266m) |
| `ADV_02` | G | P1 | Adversarial edge stress | fwd & bwd 220N pushes while descending 25deg slope | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.47deg, vx_rmse=1.0276, lin_drift=0.0078 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.305m) |
| `ADV_03` | G | P1 | Adversarial edge stress | 220N lateral push during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.45deg, vx_rmse=0.4305, lin_drift=0.0348 | s0:low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.328m) |
| `ADV_04` | G | P1 | Adversarial edge stress | 220N push during aggressive yaw (wz=1.1) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.76deg, vx_rmse=0.051 | s0:low_lr_wheel_sep(0.300m) |
| `ADV_05` | G | P1 | Adversarial edge stress | alternating pushes during 3-axis transitions | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.58deg, vx_rmse=0.2923 | s0:low_lr_wheel_sep(0.309m) |
| `ADV_06` | G | P1 | Adversarial edge stress | 220N push immediately after fwd->bwd command reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.27deg, vx_rmse=1.1997, lin_drift=0.0202 | s0:low_lr_wheel_sep(0.238m) |
| `ADV_07` | G | P1 | Adversarial edge stress | discontinuity 0 -> max -> 0 with 12kg corner CG | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.34deg, vx_rmse=3.8073, lin_drift=0.0109 | s0:low_lr_wheel_sep(0.291m) |
| `ADV_08` | G | P1 | Adversarial edge stress | instantaneous fwd (5.0) -> rev (-1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.87deg, vx_rmse=1.9455, lin_drift=0.0073 | s0:low_lr_wheel_sep(0.259m) |
| `ADV_09` | G | P1 | Adversarial edge stress | instantaneous left (+1.0) -> right (-1.0) lateral reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.0565 | s0:low_lr_wheel_sep(0.255m) |
| `ADV_10` | G | P1 | Adversarial edge stress | instantaneous yaw (+1.5 -> -1.5) step reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.77deg, vx_rmse=0.0566 | s0:low_lr_wheel_sep(0.309m) |
| `ADV_11` | G | P1 | Adversarial edge stress | simultaneous 3-axis step flip (vx, vy, wz) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.1deg, vx_rmse=1.4236 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=24.6deg); low_cross_leg_clear(0.005m); low_lr_wheel_sep(0.249m) |
| `ADV_12` | G | P1 | Adversarial edge stress | rear-left RL leg 65% torque derating during yaw turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.08deg, vx_rmse=0.123 | s0:low_lr_wheel_sep(0.288m) |
| `ADV_13` | G | P1 | Adversarial edge stress | front-right FR leg 65% torque derating over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.47deg, vx_rmse=0.5042, lin_drift=0.0041 | s0:low_lr_wheel_sep(0.324m) |
| `ADV_14` | G | P1 | Adversarial edge stress | asymmetric left-side actuator delay (2 physics substeps) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.3914, lin_drift=0.0246 | s0:low_lr_wheel_sep(0.332m) |
| `ADV_17` | G | P1 | Adversarial edge stress | post-obstacle body oscillation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.91deg, vx_rmse=0.6751, lin_drift=0.0127 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.308m) |
| `ADV_18` | G | P1 | Adversarial edge stress | post-derating pulse recovery during turn | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.99deg, vx_rmse=0.1023 | s0:low_lr_wheel_sep(0.289m) |
| `ADV_19` | G | P1 | Adversarial edge stress | recovery after transient 3-frame observation freeze + 20ms lag | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.41deg, vx_rmse=0.58, lin_drift=0.0213 | s0:low_lr_wheel_sep(0.337m) |
| `ADV_20` | G | P1 | Adversarial edge stress | recovery on 20deg slope after 220N lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.84deg, vx_rmse=0.2336, lin_drift=0.026 | s0:low_lr_wheel_sep(0.294m) |
| `BDC_06` | G | P1 | Body collision | body collision margin during climbing | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.07deg, vx_rmse=0.6854, lin_drift=0.0237 | s0:low_lr_wheel_sep(0.329m) |
| `BDC_07` | G | P1 | Body collision | body collision margin during descending | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=25.72deg, vx_rmse=0.5094, lin_drift=0.002 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=25.7deg); low_lr_wheel_sep(0.226m) |
| `BDC_08` | G | P1 | Body collision | body collision during turning | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.74deg, vx_rmse=0.0375 |  |
| `BDC_09` | G | P0 | Body collision | sustained narrow wall scraping test | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.82deg, vx_rmse=0.1519, lin_drift=0.0002 |  |
| `CMB_01` | G | P0 | Combined stress gauntlet | 25deg downhill + 20ms delay + 90% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.71deg, vx_rmse=1.1216, lin_drift=0.0146 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.313m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.313m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.313m) |
| `CMB_02` | G | P0 | Combined stress gauntlet | 25deg downhill + backward (-1.2) + lateral (0.6) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.01deg, vx_rmse=0.5881 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.307m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.307m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.307m) |
| `CMB_03` | G | P0 | Combined stress gauntlet | 25deg uphill + max forward + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=17.63deg, vx_rmse=6.3361 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.268m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.268m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.268m) |
| `CMB_04` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + forward + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=8.08deg, vx_rmse=0.3213 | s0:low_lr_wheel_sep(0.240m); s1:low_lr_wheel_sep(0.240m); s2:low_lr_wheel_sep(0.240m) |
| `CMB_05` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 20ms delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=12.14deg, vx_rmse=1.0571, lin_drift=0.0032 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=17.6deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.282m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=17.6deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.282m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=17.6deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.282m) |
| `CMB_06` | G | P0 | Combined stress gauntlet | repeated 10cm obstacles + 85% torque | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.74deg, vx_rmse=0.4207, lin_drift=0.0058 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.6deg); low_lr_wheel_sep(0.324m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.6deg); low_lr_wheel_sep(0.324m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=14.6deg); low_lr_wheel_sep(0.324m) |
| `CMB_07` | G | P0 | Combined stress gauntlet | 25deg ramp transition + sudden braking + 20ms delay | **FAIL** | seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.17deg, vx_rmse=1.0692, lin_drift=0.0349 | s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m) |
| `CMB_08` | G | P0 | Combined stress gauntlet | 20deg ramp transition + lateral + yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.77deg, vx_rmse=0.2371 | s0:low_lr_wheel_sep(0.245m); s1:low_lr_wheel_sep(0.245m); s2:low_lr_wheel_sep(0.245m) |
| `CMB_09` | G | P0 | Combined stress gauntlet | one-leg (FL 75%) torque derating + 250N lateral push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.25deg, vx_rmse=0.1374, lin_drift=0.038 | s0:low_lr_wheel_sep(0.315m); s1:low_lr_wheel_sep(0.315m); s2:low_lr_wheel_sep(0.315m) |
| `CMB_10` | G | P0 | Combined stress gauntlet | front-leg (80%) torque derating + repeated 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.81deg, vx_rmse=0.5061, lin_drift=0.0062 | s0:low_lr_wheel_sep(0.310m); s1:low_lr_wheel_sep(0.310m); s2:low_lr_wheel_sep(0.310m) |
| `CMB_11` | G | P0 | Combined stress gauntlet | rear-leg (80%) torque derating + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.5deg, vx_rmse=1.1341, lin_drift=0.1315 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `CMB_12` | G | P0 | Combined stress gauntlet | torque dip (75%) during 250N push recovery | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.15deg, vx_rmse=0.259, lin_drift=0.0372 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m); s2:low_lr_wheel_sep(0.326m) |
| `CMB_13` | G | P0 | Combined stress gauntlet | 20ms delay + 85% torque + 25deg uphill traversal | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.76deg, vx_rmse=0.6525, lin_drift=0.0319 | s0:low_lr_wheel_sep(0.311m); s1:low_lr_wheel_sep(0.311m); s2:low_lr_wheel_sep(0.311m) |
| `CMB_14` | G | P0 | Combined stress gauntlet | 20ms delay + repeated 10cm obstacles + fwd+lat+yaw | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.1deg, vx_rmse=0.2364 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.225m); s1:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.225m); s2:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.225m) |
| `CMB_15` | G | P0 | Combined stress gauntlet | sudden fwd->bwd reversal on 20deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.81deg, vx_rmse=1.3076, lin_drift=0.009 | s0:low_lr_wheel_sep(0.324m); s1:low_lr_wheel_sep(0.324m); s2:low_lr_wheel_sep(0.324m) |
| `CMB_16` | G | P0 | Combined stress gauntlet | sudden yaw reversal while moving laterally on 15deg slope | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=11.05deg, vx_rmse=0.1374 | s0:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.268m); s1:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.268m); s2:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.268m) |
| `CMB_17` | G | P0 | Combined stress gauntlet | obstacles->25deg ramp + 20ms delay + 85% torque + 12kg corner CG | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.92deg, vx_rmse=0.6646, lin_drift=0.0164 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.1deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.266m); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.1deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.266m); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=15.1deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.266m) |
| `CMB_18` | G | P0 | Combined stress gauntlet | 10-35ms jitter + frame drops + 25deg downhill braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.91deg, vx_rmse=1.2953, lin_drift=0.1256 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=30.3deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.199m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=33.6deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.205m); braking_slow_settling(vx_end=0.39m/s, mean_last_0.5s=0.39m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.2deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.208m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s) |
| `CMP_01` | G | P1 | Compound worst-case | top speed+max payload | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.16deg, vx_rmse=2.7348, lin_drift=0.008 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m); s2:low_lr_wheel_sep(0.326m) |
| `CMP_02` | G | P1 | Compound worst-case | top speed+longitudinal CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.38deg, vx_rmse=3.2159, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m); s2:low_lr_wheel_sep(0.326m) |
| `CMP_03` | G | P1 | Compound worst-case | top speed+lateral CG offset | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.54deg, vx_rmse=3.0127, lin_drift=0.0439 | s0:low_lr_wheel_sep(0.328m); s1:low_lr_wheel_sep(0.328m); s2:low_lr_wheel_sep(0.328m) |
| `CMP_04` | G | P1 | Compound worst-case | top speed+low friction | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.16deg, vx_rmse=3.3225, lin_drift=0.0035 |  |
| `CMP_05` | G | P1 | Compound worst-case | top speed+actuator derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.16deg, vx_rmse=2.7352, lin_drift=0.0058 | s0:low_lr_wheel_sep(0.326m); s1:low_lr_wheel_sep(0.326m); s2:low_lr_wheel_sep(0.326m) |
| `CMP_06` | G | P1 | Compound worst-case | top speed+observation delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.66deg, vx_rmse=1.5227, lin_drift=0.0209 | s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.327m); s1:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.327m); s2:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.327m) |
| `CMP_07` | G | P1 | Compound worst-case | top speed+gain variation | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.51deg, vx_rmse=3.7799, lin_drift=0.0176 |  |
| `CMP_08` | G | P1 | Compound worst-case | top speed+slope+CG offset | **PASS** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=10.01deg, vx_rmse=6.7492, lin_drift=0.0125 |  |
| `CMP_09` | G | P3 | Compound worst-case | steep ramp+low friction+derating | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.37deg, vx_rmse=4.9397, lin_drift=0.0049 | s0:low_lr_wheel_sep(0.284m); s1:low_lr_wheel_sep(0.284m); s2:low_lr_wheel_sep(0.284m) |
| `CMP_10` | G | P0 | Compound worst-case | lateral slope+offset payload+friction asymmetry | **PASS** | paired n=3: base falls=0/3 (vx_rmse=0.162, pitch=1.79deg) vs mod falls=0/3 (vx_rmse=0.1695, pitch=1.98deg) |  |
| `CMP_11` | G | P1 | Compound worst-case | turn+payload offset+actuator uncertainty | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.27deg, vx_rmse=0.0278 | s0:low_lr_wheel_sep(0.295m); s1:low_lr_wheel_sep(0.295m); s2:low_lr_wheel_sep(0.295m) |
| `CMP_12` | G | P1 | Compound worst-case | rough terrain+command transition+push | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.62deg, vx_rmse=0.4707, lin_drift=0.0775 | s0:low_lr_wheel_sep(0.330m); s1:low_lr_wheel_sep(0.320m); s2:low_lr_wheel_sep(0.327m) |
| `CMP_13` | G | P0 | Compound worst-case | compound high-speed + 12kg corner CG + low mu + 25deg gauntlet | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=18.23deg, vx_rmse=2.7795, lin_drift=0.019 | s0:low_cross_leg_clear(0.015m); low_lr_wheel_sep(0.293m); s1:low_cross_leg_clear(0.014m); low_lr_wheel_sep(0.266m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.312m) |
| `CMP_14` | G | P0 | Compound worst-case | compound 12kg + uneven + 250N push + obs delay | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=4.39deg, vx_rmse=0.3352, lin_drift=0.0213 | s0:low_lr_wheel_sep(0.309m); s1:low_lr_wheel_sep(0.313m); s2:low_lr_wheel_sep(0.307m) |
| `CMP_15` | G | P0 | Compound worst-case | compound 12kg + dense 10cm obstacles + emergency brake | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=8.98deg, vx_rmse=1.6883, lin_drift=0.0215 | s0:low_lr_wheel_sep(0.340m); s1:low_lr_wheel_sep(0.315m) |
| `CMP_16` | G | P1 | Compound worst-case | held-out randomized compound obstacles + 12kg + low mu | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=12.93deg, vx_rmse=0.224, lin_drift=0.0332 | s701:low_lr_wheel_sep(0.302m) |
| `CMP_17` | G | P1 | Compound worst-case | compound turn + 8cm obstacle + lateral push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.1954 | s0:low_lr_wheel_sep(0.321m) |
| `CMP_18` | G | P1 | Compound worst-case | compound 25deg slope + 12kg high CG + derating + push | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.65deg, vx_rmse=0.7071, lin_drift=0.0172 | s0:low_lr_wheel_sep(0.292m) |
| `FTR_09` | G | P1 | Foot collision and tripping | foot entrapment narrow trench | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=8.85deg, vx_rmse=0.0734, lin_drift=0.0037 | s0:low_lr_wheel_sep(0.340m) |
| `FTR_10` | G | P1 | Foot collision and tripping | repeated foot impacts across gait timing | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.6deg, vx_rmse=0.1193, lin_drift=0.0003 |  |
| `HRD_01` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (0 kg payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=7.3deg, vx_rmse=0.5524, lin_drift=0.0096 | s0:low_lr_wheel_sep(0.267m); s1:low_lr_wheel_sep(0.263m) |
| `HRD_02` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (4 kg payload) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.81deg, vx_rmse=0.5281, lin_drift=0.0055 | s0:low_lr_wheel_sep(0.269m) |
| `HRD_03` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles (8 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.29deg, vx_rmse=0.5488, lin_drift=0.0028 | s0:low_lr_wheel_sep(0.267m) |
| `HRD_04` | G | P0 | Hard gauntlet / XTerra judging | dense 10cm obstacles (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=5.39deg, vx_rmse=0.4962, lin_drift=0.0079 | s0:low_lr_wheel_sep(0.285m); s1:low_lr_wheel_sep(0.294m); s2:low_lr_wheel_sep(0.285m) |
| `HRD_05` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=23.18deg, vx_rmse=0.7296, lin_drift=0.0066 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.2deg); low_cross_leg_clear(0.019m); low_lr_wheel_sep(0.154m) |
| `HRD_06` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (6 kg offset CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.68deg, vx_rmse=0.5281, lin_drift=0.0021 | s0:low_lr_wheel_sep(0.293m) |
| `HRD_07` | G | P0 | Hard gauntlet / XTerra judging | 25-deg ramp climb+crest (12 kg max payload) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=15.21deg, vx_rmse=0.6315, lin_drift=0.0014 | s0:low_lr_wheel_sep(0.329m); s1:low_lr_wheel_sep(0.329m); s2:low_lr_wheel_sep(0.329m) |
| `HRD_08` | G | P1 | Hard gauntlet / XTerra judging | 25-deg ramp uphill+braking stop (12 kg corner CG) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.95deg, vx_rmse=0.6243, lin_drift=0.0516 | s0:low_lr_wheel_sep(0.338m); braking_slow_settling(vx_end=0.16m/s, mean_last_0.5s=0.19m/s) |
| `HRD_09` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (0 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.45deg, vx_rmse=0.5221, lin_drift=0.0186 | s0:low_lr_wheel_sep(0.279m) |
| `HRD_10` | G | P1 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (6 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.92deg, vx_rmse=0.5594, lin_drift=0.0144 | s0:low_lr_wheel_sep(0.271m) |
| `HRD_11` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg centered) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=14.76deg, vx_rmse=0.5831, lin_drift=0.0113 | s0:low_cross_leg_clear(0.020m); low_lr_wheel_sep(0.279m); s1:low_cross_leg_clear(0.017m); low_lr_wheel_sep(0.292m); s2:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.291m) |
| `HRD_12` | G | P0 | Hard gauntlet / XTerra judging | combined 10cm obstacles + 25-deg ramp (12 kg corner CG) | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=13.99deg, vx_rmse=0.6565, lin_drift=0.0159 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.300m); s1:low_lr_wheel_sep(0.286m); s2:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.298m) |
| `HRD_13` | G | P0 | Hard gauntlet / XTerra judging | 25-deg slope + 10cm obstacles (12 kg max payload) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.23deg, vx_rmse=1.111, lin_drift=0.0121 | s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.295m); s1:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.299m) |
| `HRD_14` | G | P1 | Hard gauntlet / XTerra judging | 25-deg lateral traverse + mu=0.5 (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.36deg, vx_rmse=0.09, lin_drift=1.5193 |  |
| `HRD_15` | G | P1 | Hard gauntlet / XTerra judging | dense 10cm obstacles + yaw turns (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.64deg, vx_rmse=0.0777 |  |
| `HRD_16` | G | P0 | Hard gauntlet / XTerra judging | 10cm obstacles + 25-deg ramp + 200N push (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.06deg, vx_rmse=0.5902, lin_drift=0.0023 | s0:low_lr_wheel_sep(0.278m) |
| `HRD_17` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=1.5 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.19deg, vx_rmse=0.0067, lin_drift=0.0004 |  |
| `HRD_18` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=3.0 m/s (12 kg corner CG) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.29deg, vx_rmse=0.1271, lin_drift=0.0074 |  |
| `HRD_19` | G | P0 | Hard gauntlet / XTerra judging | linear drift check vx=4.5 m/s (12 kg) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.37deg, vx_rmse=0.4989, lin_drift=0.0027 | s0:low_lr_wheel_sep(0.334m) |
| `HRD_20` | G | P1 | Hard gauntlet / XTerra judging | linear drift check reverse vx=-1.2 m/s (12 kg) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.59deg, vx_rmse=0.0876, lin_drift=0.0003 |  |
| `HSS_01` | G | P1 | High-speed safety | obstacle at low speed (1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.74deg, vx_rmse=0.0655, lin_drift=0.0045 |  |
| `HSS_02` | G | P1 | High-speed safety | obstacle at medium speed (3.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.78deg, vx_rmse=0.4207, lin_drift=0.0234 | s0:low_lr_wheel_sep(0.322m) |
| `HSS_03` | G | P0 | High-speed safety | obstacle at max speed | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=6.32deg, vx_rmse=3.3736, lin_drift=0.005 | s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=420N); low_cross_leg_clear(-0.003m); low_lr_wheel_sep(0.326m) |
| `HSS_04` | G | P0 | High-speed safety | emergency stop before tall obstacle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.69deg, vx_rmse=0.8694, lin_drift=0.0097 | s0:low_lr_wheel_sep(0.326m) |
| `HSS_05` | G | P1 | High-speed safety | emergency stop while turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.18deg, vx_rmse=1.3638, lin_drift=0.0489 | s0:low_lr_wheel_sep(0.326m) |
| `HSS_06` | G | P1 | High-speed safety | sudden high-speed direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.31deg, vx_rmse=1.7482, lin_drift=0.0076 | s0:low_lr_wheel_sep(0.250m) |
| `HSS_07` | G | P1 | High-speed safety | obstacle immediately after acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.49deg, vx_rmse=1.0498, lin_drift=0.0035 | s0:low_lr_wheel_sep(0.314m) |
| `HSS_08` | G | P1 | High-speed safety | obstacle after downhill/ramp descent | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.48deg, vx_rmse=0.4141, lin_drift=0.0264 | s0:low_cross_leg_clear(0.018m); low_lr_wheel_sep(0.246m) |
| `HSS_09` | G | P1 | High-speed safety | rapid left-right obstacle sequence at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.65deg, vx_rmse=0.3946, lin_drift=0.0087 | s0:low_lr_wheel_sep(0.324m) |
| `HSS_10` | G | P0 | High-speed safety | dense obstacle corridor at speed | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.28deg, vx_rmse=0.5065, lin_drift=0.0008 | s0:low_lr_wheel_sep(0.330m) |
| `LAT_05` | G | P1 | Sensor latency stress | 40 ms stress observation delay (2 ticks) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.92deg, vx_rmse=0.6917, lin_drift=0.0187 | s0:low_lr_wheel_sep(0.323m); s1:low_lr_wheel_sep(0.323m) |
| `LAT_08` | G | P0 | Sensor latency stress | 20 ms delay + high-speed flat | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.73deg, vx_rmse=1.4971, lin_drift=0.0695 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.326m) |
| `LAT_09` | G | P1 | Sensor latency stress | 20 ms delay + backward motion (-1.5 m/s) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.5deg, vx_rmse=0.1005, lin_drift=0.0008 |  |
| `LAT_10` | G | P1 | Sensor latency stress | 20 ms delay + pure lateral motion | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.52deg, vx_rmse=0.0738 | s0:low_lr_wheel_sep(0.277m) |
| `LAT_11` | G | P1 | Sensor latency stress | 20 ms delay + aggressive yaw | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.33deg, vx_rmse=0.0806 |  |
| `LAT_12` | G | P0 | Sensor latency stress | 20 ms delay + 25deg uphill ramp climb | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.76deg, vx_rmse=0.6574, lin_drift=0.031 | s0:low_lr_wheel_sep(0.311m) |
| `LAT_13` | G | P0 | Sensor latency stress | 20 ms delay + 25deg downhill ramp + emergency braking | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=20.76deg, vx_rmse=1.1634, lin_drift=0.0966 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=31.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.197m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s); s1:TRANSIENT_INSTABILITY_RECOVERED(tilt=31.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.197m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s); s2:TRANSIENT_INSTABILITY_RECOVERED(tilt=31.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.197m); braking_slow_settling(vx_end=0.40m/s, mean_last_0.5s=0.40m/s) |
| `LAT_14` | G | P0 | Sensor latency stress | 20 ms delay + repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.45deg, vx_rmse=0.739, lin_drift=0.0156 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=12.5deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.292m) |
| `LAT_15` | G | P1 | Sensor latency stress | 20 ms delay + sudden fwd-to-bwd direction reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.99deg, vx_rmse=1.254, lin_drift=0.0064 | s0:low_lr_wheel_sep(0.239m) |
| `LAT_16` | G | P0 | Sensor latency stress | 20 ms delay + lateral 250N push disturbance recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.14deg, vx_rmse=0.2045, lin_drift=0.0364 | s0:low_lr_wheel_sep(0.304m) |
| `OBS_11` | G | P1 | Obstacle collision avoidance | sudden close obstacle appearance | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.03deg, vx_rmse=0.5498, lin_drift=0.0319 | s0:low_lr_wheel_sep(0.331m) |
| `OBS_12` | G | P1 | Obstacle collision avoidance | obstacle during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.92deg, vx_rmse=0.8425, lin_drift=0.0126 | s0:low_lr_wheel_sep(0.315m) |
| `OBS_13` | G | P1 | Obstacle collision avoidance | obstacle during braking | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.44deg, vx_rmse=0.4526, lin_drift=0.0256 |  |
| `OBS_14` | G | P0 | Obstacle collision avoidance | dense obstacle corridor | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.18deg, vx_rmse=0.1203, lin_drift=0.0016 |  |
| `PSH_05` | G | P0 | Push-induced falls | push at high speed (5.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.92deg, vx_rmse=0.1929, lin_drift=0.0453 | s0:low_lr_wheel_sep(0.329m) |
| `PSH_06` | G | P1 | Push-induced falls | push during turning | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.6deg, vx_rmse=0.1292 | s0:low_lr_wheel_sep(0.304m) |
| `PSH_07` | G | P1 | Push-induced falls | push during acceleration | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.99deg, vx_rmse=0.5865, lin_drift=0.0073 | s0:low_lr_wheel_sep(0.325m) |
| `PSH_08` | G | P1 | Push-induced falls | push during braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.52deg, vx_rmse=1.1173, lin_drift=0.0296 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=22.3deg); low_lr_wheel_sep(0.246m) |
| `PSH_09` | G | P0 | Push-induced falls | repeated alternating pushes | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1426, lin_drift=0.0127 | s0:low_lr_wheel_sep(0.311m) |
| `PSH_10` | G | P1 | Push-induced falls | push magnitude/phase sweep | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=3.34deg, vx_rmse=0.3831, lin_drift=0.0623 | s0:low_lr_wheel_sep(0.321m); s1:low_lr_wheel_sep(0.321m); s2:low_lr_wheel_sep(0.321m) |
| `REC_01` | G | P1 | Recovery/safety | near-fall recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1392, lin_drift=0.0344 | s0:low_lr_wheel_sep(0.325m) |
| `REC_02` | G | P1 | Recovery/safety | wheel-slip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.23deg, vx_rmse=0.3599, lin_drift=0.0214 | s0:low_lr_wheel_sep(0.339m) |
| `REC_03` | G | P1 | Recovery/safety | obstacle-trip recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.34deg, vx_rmse=0.3746, lin_drift=0.0217 | s0:low_lr_wheel_sep(0.331m) |
| `REC_04` | G | P1 | Recovery/safety | abrupt-stop recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.78deg, vx_rmse=0.3043, lin_drift=0.0794 | s0:low_lr_wheel_sep(0.278m) |
| `REC_05` | G | P1 | Recovery/safety | governor recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.43deg, vx_rmse=0.8814, lin_drift=0.0154 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=23.6deg); low_lr_wheel_sep(0.319m) |
| `REC_06` | G | P1 | Recovery/safety | sensor-transient recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.76deg, vx_rmse=0.3704, lin_drift=0.0133 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=20.0deg); low_lr_wheel_sep(0.302m) |
| `REC_07` | G | P1 | Recovery/safety | saturation recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.06deg, vx_rmse=0.4998, lin_drift=0.0286 | s0:low_lr_wheel_sep(0.322m) |
| `REC_08` | G | P1 | Recovery/safety | fall/termination detection | **PASS** | seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=2,M=0,m=0,ep=2], pitch_pk=3.79deg, vx_rmse=0.5033, lin_drift=1.208 |  |
| `REC_09` | G | P1 | Recovery/safety | NaN/Inf fail-safe | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.44deg, vx_rmse=0.0294, lin_drift=0.0002 |  |
| `REC_10` | G | P1 | Recovery/safety | safe reset/invalid-input behavior | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.95deg, vx_rmse=62.3317, lin_drift=0.1181 | s0:low_lr_wheel_sep(0.211m) |
| `RMP_07` | G | P0 | Ramp all-directional stress | 25-deg uphill maximum permitted forward command | **PASS** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.16deg, vx_rmse=7.1365, lin_drift=0.0065 |  |
| `RMP_08` | G | P0 | Ramp all-directional stress | 25-deg uphill backward (-1.5 m/s) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.54deg, vx_rmse=0.6976, lin_drift=0.0282 | s0:low_lr_wheel_sep(0.316m) |
| `RMP_09` | G | P0 | Ramp all-directional stress | 25-deg downhill backward (-1.5 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=9.1deg, vx_rmse=0.3348, lin_drift=0.0097 | s0:low_lr_wheel_sep(0.324m); s1:low_lr_wheel_sep(0.324m) |
| `RMP_11` | G | P0 | Ramp all-directional stress | 25-deg cross-slope lateral traverse (vy=0.8 m/s) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=4.28deg, vx_rmse=0.0644 | s0:low_lr_wheel_sep(0.290m); s1:low_lr_wheel_sep(0.290m) |
| `RMP_12` | G | P1 | Ramp all-directional stress | 25-deg slope positive vs negative yaw (wz=+-1.2) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.4125, pitch=16.56deg) vs mod falls=0/1 (vx_rmse=0.2567, pitch=17.86deg) | base_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.294m); mod_s0:low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.336m) |
| `RMP_14` | G | P1 | Ramp all-directional stress | 25-deg uphill forward + yaw (deploy lat_acc clip boundary) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.7deg, vx_rmse=0.4342 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=31.7deg); low_cross_leg_clear(0.004m); low_lr_wheel_sep(0.169m) |
| `RMP_15` | G | P1 | Ramp all-directional stress | 20-deg ramp lateral + yaw | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.84deg, vx_rmse=0.161 | s0:low_lr_wheel_sep(0.251m) |
| `RMP_16` | G | P0 | Ramp all-directional stress | 25-deg slope simultaneous forward + lateral + yaw | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=16.75deg, vx_rmse=0.1784 | s0:low_lr_wheel_sep(0.248m); s1:low_lr_wheel_sep(0.248m) |
| `RMP_17` | G | P1 | Ramp all-directional stress | 25-deg uphill sudden stop & reversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.54deg, vx_rmse=2.0658, lin_drift=0.0159 | s0:low_lr_wheel_sep(0.317m) |
| `RMP_19` | G | P0 | Ramp all-directional stress | 3D 25deg ramp followed by immediate 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=16.52deg, vx_rmse=0.8901, lin_drift=0.0069 | s0:low_cross_leg_clear(0.008m); low_lr_wheel_sep(0.214m) |
| `RMP_20` | G | P1 | Ramp all-directional stress | 10cm obstacles followed immediately by 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=15.85deg, vx_rmse=0.9084, lin_drift=0.0101 | s0:low_lr_wheel_sep(0.230m) |
| `RMP_22` | G | P1 | Ramp all-directional stress | lateral movement during 3D 20deg ramp entry & plateau | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.75deg, vx_rmse=0.2942 | s0:low_lr_wheel_sep(0.275m) |
| `RPO_05` | G | P1 | Repeated obstacle stress | eight consecutive 10cm obstacles (0.50m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.54deg, vx_rmse=1.8374, lin_drift=0.0167 | s0:low_lr_wheel_sep(0.327m) |
| `RPO_06` | G | P1 | Repeated obstacle stress | six consecutive 10cm obstacles (0.75m interval, fast) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=5.66deg, vx_rmse=1.7924, lin_drift=0.0228 | s0:low_lr_wheel_sep(0.315m) |
| `RPO_07` | G | P1 | Repeated obstacle stress | long 10-obstacle 10cm sequence (1.00m interval) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.62deg, vx_rmse=0.3523, lin_drift=0.0108 | s0:low_cross_leg_clear(0.015m) |
| `RPO_08` | G | P0 | Repeated obstacle stress | irregular alternating intervals (0.10..1.00m) | **WARN** | seeds=2, falls=0/2 (CI [0.00,0.66]), pitch_pk=10.56deg, vx_rmse=0.4859, lin_drift=0.0095 | s0:low_lr_wheel_sep(0.331m); s1:low_lr_wheel_sep(0.331m) |
| `RPO_09` | G | P1 | Repeated obstacle stress | repeated 10cm obstacles immediately before 20deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=11.03deg, vx_rmse=0.5557, lin_drift=0.0021 | s0:low_cross_leg_clear(0.014m); low_lr_wheel_sep(0.265m) |
| `RPO_10` | G | P0 | Repeated obstacle stress | 10cm repeated obstacles immediately after 25deg ramp | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=17.25deg, vx_rmse=0.7889, lin_drift=0.0086 | s0:low_lr_wheel_sep(0.236m) |
| `RPO_11` | G | P1 | Repeated obstacle stress | forward + yaw across 10cm sequence | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.0deg, vx_rmse=0.1678 | s0:low_lr_wheel_sep(0.318m) |
| `RPO_12` | G | P1 | Repeated obstacle stress | pure yaw over closely spaced 10cm obstacles | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.36deg, vx_rmse=0.0746 |  |
| `RPO_13` | G | P0 | Repeated obstacle stress | sideways motion across parallel 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.94deg, vx_rmse=0.0595 | s0:low_cross_leg_clear(0.010m); low_lr_wheel_sep(0.209m) |
| `RPO_14` | G | P1 | Repeated obstacle stress | sideways + yaw across 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=1.38deg, vx_rmse=0.0565 | s0:low_lr_wheel_sep(0.310m) |
| `RPO_15` | G | P0 | Repeated obstacle stress | backward motion across repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.65deg, vx_rmse=0.7819, lin_drift=0.0114 | s0:low_lr_wheel_sep(0.338m) |
| `RPO_16` | G | P1 | Repeated obstacle stress | backward + yaw across repeated 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.25deg, vx_rmse=0.0585 | s0:low_lr_wheel_sep(0.328m) |
| `RPO_17` | G | P0 | Repeated obstacle stress | simultaneous fwd + lateral + yaw over 0.30m 10cm obstacles | **WARN** | seeds=3, falls=0/3 (CI [0.00,0.56]), pitch_pk=6.32deg, vx_rmse=0.3158 | s0:low_lr_wheel_sep(0.263m); s1:low_lr_wheel_sep(0.263m); s2:low_lr_wheel_sep(0.263m) |
| `RPO_18` | G | P1 | Repeated obstacle stress | sudden yaw reversal during 10cm obstacle traversal | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.65deg, vx_rmse=0.1048 | s0:low_lr_wheel_sep(0.300m) |
| `RPO_19` | G | P1 | Repeated obstacle stress | sudden lateral reversal between 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=7.56deg, vx_rmse=0.3892 | s0:low_lr_wheel_sep(0.274m) |
| `STA_01` | G | P2 | Statistics/endurance | 10-seed nominal repeat | **WARN** | seeds=10, falls=0/10 (CI [0.00,0.28]), pitch_pk=4.84deg, vx_rmse=0.3904, lin_drift=0.0393 | s100:low_lr_wheel_sep(0.339m); s101:low_lr_wheel_sep(0.337m); s102:low_lr_wheel_sep(0.324m); s103:low_lr_wheel_sep(0.330m); s104:low_lr_wheel_sep(0.337m) |
| `STA_02` | G | P1 | Statistics/endurance | 20-seed high-risk repeat where feasible | **WARN** | seeds=20, falls=0/20 (CI [0.00,0.16]), pitch_pk=6.73deg, vx_rmse=0.4859, lin_drift=0.062 | s200:low_lr_wheel_sep(0.323m); s201:low_lr_wheel_sep(0.328m); s202:low_lr_wheel_sep(0.334m); s203:low_lr_wheel_sep(0.335m); s204:low_lr_wheel_sep(0.336m) |
| `STA_08` | G | P2 | Statistics/endurance | long-duration realistic duty cycle | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.24deg, vx_rmse=0.7107, lin_drift=0.0097 | s0:low_lr_wheel_sep(0.239m) |
| `TRQ_05` | G | P0 | Actuator torque stress | 80% torque capability sensitivity | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=14.42deg, vx_rmse=2.8035, lin_drift=0.0105 |  |
| `TRQ_06` | G | P1 | Actuator torque stress | 70% severe derating sensitivity (20deg climb) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=12.78deg, vx_rmse=2.1367, lin_drift=0.0011 |  |
| `TRQ_09` | G | P1 | Actuator torque stress | periodic torque ripple (75%-100%, 1.5Hz) over 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=10.44deg, vx_rmse=0.7053, lin_drift=0.0083 | s0:low_lr_wheel_sep(0.316m) |
| `TRQ_11` | G | P1 | Actuator torque stress | temporary torque pulse dip (70%) + recovery on 10cm obstacles | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=9.04deg, vx_rmse=0.5253, lin_drift=0.0208 | s0:low_lr_wheel_sep(0.320m) |
| `TRQ_12` | G | P0 | Actuator torque stress | sudden torque drop (75%) during 25deg downhill braking | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=20.5deg, vx_rmse=1.1581, lin_drift=0.1315 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=26.9deg); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.210m); braking_slow_settling(vx_end=0.37m/s, mean_last_0.5s=0.37m/s) |
| `TRQ_13` | G | P0 | Actuator torque stress | temporary torque dip (75%) during 250N push recovery | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.25deg, vx_rmse=0.1374, lin_drift=0.038 | s0:low_lr_wheel_sep(0.315m) |
| `TRQ_16` | G | P1 | Actuator torque stress | single-leg FL severe derating (65% capability) | **PASS** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.29deg, vx_rmse=0.1311, lin_drift=0.0062 |  |
| `TRQ_17` | G | P1 | Actuator torque stress | left-side vs right-side torque derating (70%) | **PASS** | paired n=1: base falls=0/1 (vx_rmse=0.1197, pitch=4.18deg) vs mod falls=0/1 (vx_rmse=0.1197, pitch=4.18deg) |  |
| `TRQ_18` | G | P1 | Actuator torque stress | front vs rear leg torque asymmetry (75% on 20deg climb) | **WARN** | paired n=1: base falls=0/1 (vx_rmse=0.2027, pitch=11.78deg) vs mod falls=0/1 (vx_rmse=0.2001, pitch=11.81deg) | base_s0:low_lr_wheel_sep(0.306m); mod_s0:low_lr_wheel_sep(0.306m) |
| `WFR_24` | G | P0 | Per-wheel friction stress | 25deg uphill with asymmetric friction (left=0.25, right=0.85) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=13.54deg, vx_rmse=5.7255, lin_drift=1.6865 | s0:low_lr_wheel_sep(0.271m) |
| `WFR_25` | G | P0 | Per-wheel friction stress | 25deg downhill with low rear-wheel friction (0.20) | **FAIL** | seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=26.7deg, vx_rmse=1.0115, lin_drift=0.2604 | s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@6.92s); low_cross_leg_clear(0.004m); low_lr_wheel_sep(0.220m) |
| `WFR_26` | G | P0 | Per-wheel friction stress | 25deg downhill braking with low friction (0.25) | **FAIL** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.92deg, vx_rmse=10.6638, lin_drift=0.4224 | s0:BRAKING_RESIDUAL_VELOCITY(vx_end=13.89m/s, mean_last_0.5s=13.38m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.274m) |
| `WFR_27` | G | P0 | Per-wheel friction stress | 20deg cross-slope traversal with left-right friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=2.77deg, vx_rmse=0.2075 | s0:low_lr_wheel_sep(0.279m) |
| `WFR_28` | G | P0 | Per-wheel friction stress | repeated 10cm obstacles with one low-friction wheel (FL=0.20) | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=6.63deg, vx_rmse=1.9972, lin_drift=0.0108 | s0:low_lr_wheel_sep(0.335m) |
| `WFR_29` | G | P0 | Per-wheel friction stress | forward + lateral + yaw with diagonal friction asymmetry | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.57deg, vx_rmse=0.2575 | s0:low_lr_wheel_sep(0.301m) |
| `WFR_30` | G | P0 | Per-wheel friction stress | 20ms observation delay + sudden FL traction loss | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=4.06deg, vx_rmse=0.3291, lin_drift=0.0523 | s0:low_lr_wheel_sep(0.321m) |
| `WFR_31` | G | P0 | Per-wheel friction stress | 80% torque derating + asymmetric wheel friction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.13deg, vx_rmse=0.2922, lin_drift=0.0139 | s0:low_lr_wheel_sep(0.335m) |
| `WFR_32` | G | P0 | Per-wheel friction stress | sudden command reversal (4.0->-1.5) while FR has low traction | **WARN** | seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=3.52deg, vx_rmse=1.7628, lin_drift=0.0141 | s0:TRANSIENT_INSTABILITY_RECOVERED(tilt=13.2deg); low_lr_wheel_sep(0.265m) |
| `STA_03` | H | P2 | Statistics/endurance | mean/median/std/p5/p95/worst case | **PASS** | Aggregated across 602 runs: vx_rmse mean=1.0624 p95=3.9522 max=62.3317 |  |
| `STA_04` | H | P2 | Statistics/endurance | fall-rate uncertainty interval | **PASS** | Overall fall rate 2/602 = 0.003, Wilson 95% CI [0.0009, 0.012] |  |
| `STA_05` | H | P2 | Statistics/endurance | trip/min and recovery distribution | **PASS** | Trips/min mean=3.5093 p95=12.024; recovery_s mean=0.109 max=4.94 |  |
| `STA_06` | H | P2 | Statistics/endurance | actuator saturation distribution | **PASS** | Saturation mean=0.1462 p95=0.2359; calf 5s RMS max=20.788 Nm |  |
| `STA_07` | H | P2 | Statistics/endurance | scenario-specific tracking/stability results | **PASS** | Category pass summary computed across 33 simulation categories |  |
| `STA_09` | H | P0 | Statistics/endurance | post-change regression suite | **SKIPPED** | No --baseline-report provided; pass --baseline-report <prev/report.json> for structured regression diff. |  |
| `STA_10` | H | P0 | Statistics/endurance | immutable report/hashes/seeds/config | **PASS** | Immutable report bundle, SHA-256 hashes, provenance, thresholds, and seeds generated |  |
