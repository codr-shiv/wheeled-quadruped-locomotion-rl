# XTerra DHAV-1W Self-Collision Evaluation Report

## Core Question: Does DHAV-1W experience unintended self-collisions during tested operating conditions? **YES**

### Independent Verdicts (Self-Collision PASS != Overall Hardware Readiness PASS)
1. **Self-Collision Verdict (`G_SELF_COLLISION`):** **FAIL**
2. **Fall / Stability Verdict (`G_FALL_STABILITY`):** **FAIL**
3. **Braking-Performance Verdict (`G_BRAKING`):** **FAIL** (failed=`['CMB_07', 'HRD_08']`, warned=`['ACT_13', 'CMB_11', 'CMB_18', 'LAT_13', 'SLP_13', 'TRQ_12', 'TRQ_19', 'TRQ_20']`)
4. **Overall Hardware-Readiness Verdict:** **SAFETY_FAIL**

- **Note:** `Self-collision PASS checks PROHIBITED_SELF only; overall readiness requires all safety, stability, braking, actuator, and integrity gates.`
- **Gate `G_SELF_COLLISION`:** `FAIL`
- **Operational Rollouts Evaluated (excluding deliberate knockover `REC_08`):** `84`
- **Collision-Free Operational Rollout Percentage:** `94.048%` (`5` rollouts had self-collisions)
- **Total Prohibited Self-Collision Episodes:** `127` (`CRITICAL=125`, `MAJOR=2`, `MINOR=0`)
- **Self-Collision-Induced Falls:** `103`
- **Max Force / Max Impulse / Longest Duration:** `4739.32 N` / `271.0558 Ns` / `0.2825 s`
- **Scenarios with Operational Self-Collisions:** `['CMB_05', 'WFR_25', 'WFR_26']`
- **Repeated-Contact Cases (`repeat >= 2`):** `106`
- **Deliberate Knockover Test (`REC_08`) Self-Contacts (reported separately):** `0`
- **External Contacts Excluded from Verdict (Diagnostic Only):** `6746` (`{'LEG_GROUND_IMPACT': 6716, 'OBSTACLE_LEG_IMPACT': 30}`)

### Most Frequent Self-Collision Geometry Pairs
| Pair | Sub-Category | Count | Max Force (N) | Max Impulse (Ns) |
|---|---|---:|---:|---:|
| `FL_wheel_collision <-> RL_wheel_collision` | `SELF_WHEEL_WHEEL` | 43 | 1260.29 | 28.3896 |
| `FR_wheel_collision <-> RR_wheel_collision` | `SELF_WHEEL_WHEEL` | 39 | 850.05 | 16.3207 |
| `FR_calf_collision2 <-> RR_wheel_collision` | `SELF_CROSS_LEG_FR` | 15 | 748.46 | 2.1910 |
| `FR_calf_collision1 <-> RR_wheel_collision` | `SELF_CROSS_LEG_FR` | 9 | 712.84 | 2.4998 |
| `RR_hip_collision <-> RR_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 3 | 431.06 | 4.6821 |
| `FR_hip_collision <-> FR_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 3 | 248.47 | 0.7568 |
| `FL_calf_collision1 <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 2 | 4739.32 | 47.4360 |
| `FR_thigh_collision1 <-> RR_calf_collision3` | `SELF_CROSS_LEG_FR` | 2 | 4614.97 | 20.2088 |
| `FR_calf_collision1 <-> RR_calf_collision3` | `SELF_CROSS_LEG_FR` | 2 | 1180.44 | 4.6743 |
| `FL_calf_collision2 <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 1 | 4192.04 | 58.0756 |
| `FL_calf_collision3 <-> RL_thigh_collision2` | `SELF_CROSS_LEG_FR` | 1 | 2673.88 | 271.0558 |
| `trunk_front_left_collision <-> FL_thigh_collision1` | `SELF_TRUNK_LEG` | 1 | 2002.03 | 7.0544 |
| `FL_calf_collision3 <-> RL_hip_collision` | `SELF_CROSS_LEG_FR` | 1 | 1802.04 | 70.8056 |
| `FL_calf_collision2 <-> RL_calf_collision2` | `SELF_CROSS_LEG_FR` | 1 | 1476.65 | 16.5961 |
| `FL_thigh_collision2 <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 1 | 931.23 | 4.8780 |
| `FL_thigh_collision1 <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 1 | 653.55 | 4.3938 |
| `FL_thigh_collision1 <-> RL_calf_collision2` | `SELF_CROSS_LEG_FR` | 1 | 594.82 | 3.8485 |
| `FL_thigh_collision1 <-> RL_wheel_collision` | `SELF_CROSS_LEG_FR` | 1 | 418.23 | 3.8310 |
