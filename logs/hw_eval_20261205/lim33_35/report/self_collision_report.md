# XTerra DHAV-1W Self-Collision Evaluation Report

## Core Question: Does DHAV-1W experience unintended self-collisions during tested operating conditions? **YES**

### Independent Verdicts (Self-Collision PASS != Overall Hardware Readiness PASS)
1. **Self-Collision Verdict (`G_SELF_COLLISION`):** **FAIL**
2. **Fall / Stability Verdict (`G_FALL_STABILITY`):** **FAIL**
3. **Braking-Performance Verdict (`G_BRAKING`):** **FAIL** (failed=`['HRD_08', 'WFR_26']`, warned=`['ACT_13', 'CMB_11', 'CMB_18', 'LAT_13', 'SLP_13', 'TRQ_12', 'TRQ_19', 'TRQ_20']`)
4. **Overall Hardware-Readiness Verdict:** **SAFETY_FAIL**

- **Note:** `Self-collision PASS checks PROHIBITED_SELF only; overall readiness requires all safety, stability, braking, actuator, and integrity gates.`
- **Gate `G_SELF_COLLISION`:** `FAIL`
- **Operational Rollouts Evaluated (excluding deliberate knockover `REC_08`):** `601`
- **Collision-Free Operational Rollout Percentage:** `96.839%` (`19` rollouts had self-collisions)
- **Total Prohibited Self-Collision Episodes:** `25` (`CRITICAL=25`, `MAJOR=0`, `MINOR=0`)
- **Self-Collision-Induced Falls:** `10`
- **Max Force / Max Impulse / Longest Duration:** `6930.62 N` / `51.5512 Ns` / `0.066 s`
- **Scenarios with Operational Self-Collisions:** `['SLP_05', 'SLP_06', 'TIP_08', 'CMB_08', 'HRD_12', 'RPO_13', 'WFR_25']`
- **Repeated-Contact Cases (`repeat >= 2`):** `3`
- **Deliberate Knockover Test (`REC_08`) Self-Contacts (reported separately):** `2`
- **External Contacts Excluded from Verdict (Diagnostic Only):** `233` (`{'OBSTACLE_LEG_IMPACT': 221, 'LEG_GROUND_IMPACT': 12}`)

### Most Frequent Self-Collision Geometry Pairs
| Pair | Sub-Category | Count | Max Force (N) | Max Impulse (Ns) |
|---|---|---:|---:|---:|
| `FR_hip_collision <-> FR_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 13 | 1003.13 | 6.5940 |
| `FL_hip_collision <-> FL_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 3 | 1229.72 | 12.8965 |
| `trunk_front_left_collision <-> FL_thigh_collision1` | `SELF_TRUNK_LEG` | 2 | 6930.62 | 51.5512 |
| `trunk_front_left_collision <-> FL_thigh_collision2` | `SELF_TRUNK_LEG` | 2 | 1597.19 | 18.9956 |
| `FL_wheel_collision <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 2 | 1114.50 | 13.8194 |
| `FL_wheel_collision <-> RL_wheel_collision` | `SELF_WHEEL_WHEEL` | 1 | 1248.36 | 29.3467 |
| `trunk_front_right_collision <-> FR_calf_collision3` | `SELF_TRUNK_LEG` | 1 | 532.03 | 2.6637 |
| `RL_hip_collision <-> RL_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 1 | 17.92 | 0.0398 |
