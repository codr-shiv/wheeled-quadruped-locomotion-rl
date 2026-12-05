# XTerra DHAV-1W Self-Collision Evaluation Report

## Core Question: Does DHAV-1W experience unintended self-collisions during tested operating conditions? **YES**

### Independent Verdicts (Self-Collision PASS != Overall Hardware Readiness PASS)
1. **Self-Collision Verdict (`G_SELF_COLLISION`):** **FAIL**
2. **Fall / Stability Verdict (`G_FALL_STABILITY`):** **FAIL**
3. **Braking-Performance Verdict (`G_BRAKING`):** **FAIL** (failed=`['HRD_08', 'WFR_26']`, warned=`['CMB_18', 'LAT_13', 'SLP_13']`)
4. **Overall Hardware-Readiness Verdict:** **SAFETY_FAIL**

- **Note:** `Self-collision PASS checks PROHIBITED_SELF only; overall readiness requires all safety, stability, braking, actuator, and integrity gates.`
- **Gate `G_SELF_COLLISION`:** `FAIL`
- **Operational Rollouts Evaluated (excluding deliberate knockover `REC_08`):** `601`
- **Collision-Free Operational Rollout Percentage:** `97.837%` (`13` rollouts had self-collisions)
- **Total Prohibited Self-Collision Episodes:** `19` (`CRITICAL=18`, `MAJOR=1`, `MINOR=0`)
- **Self-Collision-Induced Falls:** `12`
- **Max Force / Max Impulse / Longest Duration:** `2132.53 N` / `15.3911 Ns` / `0.029 s`
- **Scenarios with Operational Self-Collisions:** `['ACT_13', 'TRQ_19', 'TRQ_20', 'CMB_11', 'CMB_18', 'CMP_13', 'HSS_03', 'WFR_25']`
- **Repeated-Contact Cases (`repeat >= 2`):** `0`
- **Deliberate Knockover Test (`REC_08`) Self-Contacts (reported separately):** `2`
- **External Contacts Excluded from Verdict (Diagnostic Only):** `403` (`{'OBSTACLE_LEG_IMPACT': 381, 'LEG_GROUND_IMPACT': 17, 'CHASSIS_IMPACT': 5}`)

### Most Frequent Self-Collision Geometry Pairs
| Pair | Sub-Category | Count | Max Force (N) | Max Impulse (Ns) |
|---|---|---:|---:|---:|
| `trunk_front_left_collision <-> FL_thigh_collision2` | `SELF_TRUNK_LEG` | 9 | 2132.53 | 15.3911 |
| `trunk_front_left_collision <-> FL_thigh_collision1` | `SELF_TRUNK_LEG` | 5 | 1253.28 | 9.9163 |
| `FL_hip_collision <-> FL_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 3 | 554.35 | 6.8952 |
| `FR_hip_collision <-> FR_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 2 | 955.05 | 9.1657 |
