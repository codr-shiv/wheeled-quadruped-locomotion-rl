# XTerra DHAV-1W Self-Collision Evaluation Report

## Core Question: Does DHAV-1W experience unintended self-collisions during tested operating conditions? **YES**

### Independent Verdicts (Self-Collision PASS != Overall Hardware Readiness PASS)
1. **Self-Collision Verdict (`G_SELF_COLLISION`):** **FAIL**
2. **Fall / Stability Verdict (`G_FALL_STABILITY`):** **FAIL**
3. **Braking-Performance Verdict (`G_BRAKING`):** **FAIL** (failed=`['HRD_08', 'WFR_26']`, warned=`['ACT_13', 'CMB_11', 'CMB_18', 'LAT_13', 'SLP_13', 'TRQ_12', 'TRQ_19', 'TRQ_20']`)
4. **Overall Hardware-Readiness Verdict:** **SAFETY_FAIL**

- **Note:** `Self-collision PASS checks PROHIBITED_SELF only; overall readiness requires all safety, stability, braking, actuator, and integrity gates.`
- **Gate `G_SELF_COLLISION`:** `FAIL`
- **Operational Rollouts Evaluated (excluding deliberate knockover `REC_08`):** `84`
- **Collision-Free Operational Rollout Percentage:** `98.81%` (`1` rollouts had self-collisions)
- **Total Prohibited Self-Collision Episodes:** `6` (`CRITICAL=6`, `MAJOR=0`, `MINOR=0`)
- **Self-Collision-Induced Falls:** `6`
- **Max Force / Max Impulse / Longest Duration:** `9579.57 N` / `315.7871 Ns` / `0.0495 s`
- **Scenarios with Operational Self-Collisions:** `['WFR_25']`
- **Repeated-Contact Cases (`repeat >= 2`):** `0`
- **Deliberate Knockover Test (`REC_08`) Self-Contacts (reported separately):** `0`
- **External Contacts Excluded from Verdict (Diagnostic Only):** `8426` (`{'LEG_GROUND_IMPACT': 8422, 'OBSTACLE_LEG_IMPACT': 4}`)

### Most Frequent Self-Collision Geometry Pairs
| Pair | Sub-Category | Count | Max Force (N) | Max Impulse (Ns) |
|---|---|---:|---:|---:|
| `trunk_front_left_collision <-> FL_thigh_collision1` | `SELF_TRUNK_LEG` | 1 | 9579.57 | 315.7871 |
| `FL_wheel_collision <-> RL_wheel_collision` | `SELF_WHEEL_WHEEL` | 1 | 1233.73 | 20.5768 |
| `FL_thigh_collision1 <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 1 | 813.66 | 10.8229 |
| `FL_thigh_collision1 <-> RL_calf_collision2` | `SELF_CROSS_LEG_FR` | 1 | 650.50 | 2.3125 |
| `FL_thigh_collision2 <-> RL_calf_collision3` | `SELF_CROSS_LEG_FR` | 1 | 580.85 | 4.8469 |
| `FL_thigh_collision2 <-> RL_calf_collision2` | `SELF_CROSS_LEG_FR` | 1 | 177.95 | 1.4349 |
