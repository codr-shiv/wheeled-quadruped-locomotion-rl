# XTerra DHAV-1W Self-Collision Evaluation Report

## Core Question: Does DHAV-1W experience unintended self-collisions during tested operating conditions? **YES**

### Independent Verdicts (Self-Collision PASS != Overall Hardware Readiness PASS)
1. **Self-Collision Verdict (`G_SELF_COLLISION`):** **FAIL**
2. **Fall / Stability Verdict (`G_FALL_STABILITY`):** **FAIL**
3. **Braking-Performance Verdict (`G_BRAKING`):** **FAIL** (failed=`['CMB_07', 'WFR_26']`, warned=`['ACT_13', 'CMB_11', 'CMB_18', 'HRD_08', 'LAT_13', 'SLP_13', 'TRQ_12', 'TRQ_19', 'TRQ_20']`)
4. **Overall Hardware-Readiness Verdict:** **SAFETY_FAIL**

- **Note:** `Self-collision PASS checks PROHIBITED_SELF only; overall readiness requires all safety, stability, braking, actuator, and integrity gates.`
- **Gate `G_SELF_COLLISION`:** `FAIL`
- **Operational Rollouts Evaluated (excluding deliberate knockover `REC_08`):** `601`
- **Collision-Free Operational Rollout Percentage:** `99.002%` (`6` rollouts had self-collisions)
- **Total Prohibited Self-Collision Episodes:** `7` (`CRITICAL=4`, `MAJOR=3`, `MINOR=0`)
- **Self-Collision-Induced Falls:** `1`
- **Max Force / Max Impulse / Longest Duration:** `575.37 N` / `8.9089 Ns` / `0.0215 s`
- **Scenarios with Operational Self-Collisions:** `['CMB_05', 'CMP_13', 'HSS_03', 'WFR_25']`
- **Repeated-Contact Cases (`repeat >= 2`):** `0`
- **Deliberate Knockover Test (`REC_08`) Self-Contacts (reported separately):** `2`
- **External Contacts Excluded from Verdict (Diagnostic Only):** `184` (`{'OBSTACLE_LEG_IMPACT': 157, 'LEG_GROUND_IMPACT': 25, 'CHASSIS_IMPACT': 2}`)

### Most Frequent Self-Collision Geometry Pairs
| Pair | Sub-Category | Count | Max Force (N) | Max Impulse (Ns) |
|---|---|---:|---:|---:|
| `FL_hip_collision <-> FL_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 4 | 473.57 | 5.1239 |
| `FR_hip_collision <-> FR_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 2 | 575.37 | 8.9089 |
| `RL_hip_collision <-> RL_calf_collision3` | `SELF_SAME_LEG_HIP_CALF` | 1 | 210.71 | 0.3606 |
