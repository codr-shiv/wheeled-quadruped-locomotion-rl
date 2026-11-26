# The CG plan for DHAV-Hy: how training keeps the centre of gravity under control

*One-shot v2 run, branch `cg_implementation`, as of iteration 8,500 (2026-11-25).
The numbers come from the robot model (`dhav1w.xml`) and the training code. The file references are in section 10.*

---

## 1. Summary

The policy is trained to keep the robot's **whole-body centre of gravity (CG)** close to the **trunk centre** whenever it can. The CG here includes the payload. Being close is rewarded and drifting away is penalised step by step. Speed rewards pay only while the CG stays within 8 cm. The payload is random in mass (0–12 kg) and in position (up to ±6.3 cm off-centre). So the payload sets where the CG starts, and the policy corrects for it with leg posture and by avoiding motions that throw the CG outward.

Because the 23 kg robot dilutes the payload's offset, a payload on its own never moves the CG more than **5.7 cm** from the trunk centre. Only posture and motion can take it past the 8 cm bound. At iteration 8,500 the CG is inside 8 cm **99.3 %** of the time.

---

## 2. What the CG is and why it matters

The **centre of gravity** is the mass-weighted average position of every part of the robot. Gravity acts as if the robot's whole weight pulled down at that single point.

For balance, what counts is where that point lands on the ground, straight below it:

- The **support area** is the rectangle between the four wheel contacts. If the CG's ground point is inside it, the wheels carry the weight and the robot stays up.
- If the ground point leaves the support area, gravity rotates the robot over the nearest edge and it **tips**.
- The **margin** is the distance from the ground point to the nearest edge. Braking, accelerating, turning and pushes act like a temporary shift of the ground point. The bigger the margin, the bigger the disturbance the robot survives.

A CG near the middle, kept low and steady, is the basis of a robust robot. That's why the professor's guidance (meeting on 2026-11-14) builds the reward design around it.

---

## 3. The robot's mass budget

| Part | Mass |
|---|---|
| Trunk (`base`) | 8.08 kg |
| One leg: hip 0.95 + thigh 1.46 + calf 0.74 + wheel 0.56 | 3.71 kg |
| All four legs | 14.83 kg (65 % of the robot) |
| **Robot total** | **22.91 kg** |
| With the largest training payload (12 kg) | 34.9 kg |

Geometry in the normal stance, measured from the trunk centre:

| Quantity | Value |
|---|---|
| Front wheel contacts | 22.9 cm ahead, ±19.8 cm to the side |
| Rear wheel contacts | 30.8 cm behind, ±19.8 cm to the side |
| Centre of the wheel support area | 3.95 cm behind the trunk centre |
| Unloaded whole-body CG | **3.06 cm behind** the trunk centre, 8.6 cm below it |
| Trunk collision box | 35.6 × 20.0 × 11.4 cm |

The unloaded CG sits behind the trunk centre because the rear legs reach further back than the front legs. It's 0.9 cm ahead of the centre of the wheel area.

---

## 4. The CG rules in the reward

### 4.1 The reference point
Each control step (50 Hz), the training code reads the true whole-body CG from the simulator, payload included. It then takes **d**, the horizontal distance from the CG to the trunk centre, measured perpendicular to gravity.

The reference is the **trunk centre** rather than the centre of the wheel contacts. That was decided on 2026-11-24 and follows the professor's description.

### 4.2 The four zones (professor's change 4)

![Top view of the robot with CG zones and example CG positions](cg_plan_zones.png)

| Zone | Condition | Reward per second (weight × value) |
|---|---|---|
| 1 | d ≤ 5 cm | **+2** (`cg_zone_reward`, weight 2.0; was 1.0 until iteration 7,700) |
| 2 | 5 cm < d ≤ 8 cm | 0 rising linearly to **−3** at 8 cm (`cg_zone_penalty`, weight −3.0) |
| 3 | d > 8 cm | −3 × (1 + ((d − 8 cm)/2 cm)²): **−6 at 10 cm, −15 at 12 cm, −30 at 14 cm** |
| 4 | CG outside the wheel support area by e | extra −30 × (1 + (e/2 cm)²) on top, total capped at −180 |

The zones are graded on purpose. A CG a little outside 5 cm costs almost nothing, while one near the support edge costs a lot. That leaves room for an off-centre payload or a stride without the penalty dominating.

### 4.3 The 8 cm speed gate (2026-11-25, iteration 7,700)
Every speed reward is multiplied by a **CG gate**: 1 while d ≤ 8 cm, falling linearly to 0 at d = 10 cm. The gated rewards are forward tracking, low-speed tracking, speed above rolling and coordinated stroke. The robot earns nothing for going fast with its CG thrown out.

### 4.4 Steady height (professor's change 2)

| Term | Weight | What it penalises |
|---|---|---|
| `cg_vertical` | −4.0 | The CG moving up and down: its rate, and its distance from a 1 s running average (2 cm band). Halved while a diagonal step is in the air, since a stride lifts the body slightly. |
| `cg_height_limits` | −10.0 | While moving: CG more than 5 cm below or 4 cm above the stance height. At any time: below half the stance height. Above the speed-dependent safe-height curve. Stance height is recomputed every step for the current payload. |

### 4.5 Tipping margins

| Term | Weight | What it penalises |
|---|---|---|
| `tip_margin_lateral` | −3.0 | Ratio of cornering acceleration × CG height to g × half-track. 1 means the outer wheels lift. Penalised above 0.5. |
| `tip_margin_longitudinal` | −1.5 | The same ratio for braking/accelerating over the front or rear axle (nose-dive or wheelie). Penalised above 0.5. |

### 4.6 Related posture rules
- **Hip rule (professor's change 3).** Soft cost for hip angles above 10°. Hard penalty past θ/2 = 24°, which is always on. The soft cost switches off when the CG passes 8 cm, during a push, and during sideways moves and turns. Then the hips can be used to bring the CG back.
- **Banking.** `bank_into_turn` (+1.5) and `bank_error` (−0.2). The body leans into turns so the combined gravity and cornering force stays between the wheels.

---

## 5. The payload model

| Setting | Value | Source |
|---|---|---|
| Payload mass | 0–12 kg (competition needs ≥ 10 kg; 12 gives margin) | `PAYLOAD_KG` |
| Robots with no payload | 30 % (a fixed set, so unloaded top speed stays trained) | `PAYLOAD_ZERO_FRAC` |
| Re-drawn | every 4–6 s, the whole fleet together | `PAYLOAD_RESAMPLE_S` |
| Payload CG offset, forward-back and sideways | ±2.5 cm at robustness 0, ±7 cm at robustness 1 (**±6.3 cm now**, with rho held at 0.85) | `com_xy_range` |
| Payload CG height | −3 cm to +10…14 cm above the trunk centre, also scaled by robustness | `com_z_max_range` |

In the simulator, the payload is modelled by changing the trunk body's mass and mass centre.

### 5.1 How far a payload alone moves the CG

The whole-body CG is the mass-weighted mix of the loaded trunk and the four legs (normal stance, rho 0.85, offset 6.3 cm):

| Case | CG forward/back | CG sideways | d | Zone |
|---|---|---|---|---|
| No payload | −3.06 cm | 0 | 3.1 cm | 1 |
| 12 kg, payload pushed forward | +1.63 cm | 0 | 1.6 cm | 1 |
| 12 kg, payload pushed sideways | −2.01 cm | 3.64 cm | 4.2 cm | 1 |
| 12 kg, payload pushed back | −5.65 cm | 0 | 5.6 cm | 2 |
| 12 kg, back and sideways (worst corner) | −5.65 cm | 3.64 cm | 6.7 cm | 2 |

At full robustness (7 cm offset) the backward case is 6.0 cm and the worst corner about 7.3 cm. Both are still under 8 cm.

**A payload alone never pushes the CG out of zone 2.** It reaches zone 3 only through posture and motion: legs swinging out, a leg lifted, body tilt, hard strokes.

---

## 6. How the robot keeps the CG centred

**1. Mass dilution (passive).** The payload's offset is shared with 23 kg of robot, so it moves the CG at most about 5.7 cm (section 5.1).

**2. Shifting the legs (the main tool).** The legs are 14.8 kg. Moving their combined mass centre by a distance s moves the whole CG by s × 14.83 / (robot + payload mass).

Worked example: 12 kg pushed back gives d = 5.65 cm. Getting back inside 5 cm needs only 0.65 cm of CG shift. That means moving the legs' mass centre about 1.5 cm forward, through the thigh and calf joints. Bringing it all the way to 0 would need about 13 cm of leg shift, which the knee and wheel-placement rules don't allow.

So the realistic target is the policy chooses where in zone 1/zone 2 it sits for each load, not that it always reaches zero. Zone 2 is only mildly penalised (−0.65 per second at 5.65 cm) to allow exactly this.

**3. Leaning the body (a small effect).** Tilting the trunk moves the CG's ground point only if the CG sits well above or below the trunk centre. Unloaded it's 8.6 cm below. With a high 12 kg payload it rises to about trunk-centre height, so leaning barely changes d. Leaning matters for turns (banking), not for payload correction.

**4. Wheel placement (true stability).** Zone 4 and the tip margins look at the wheels, not the trunk. Keeping the wheels spread around the CG keeps the real tipping margin large even when d can't be zero. Moving the wheels does not reduce d, though, because d is measured from the trunk (section 8).

**5. Sensing the payload while blind.** The policy has no camera and no load sensor. It sees 60 numbers per frame (joint states, gyro, gravity direction, command, last action) for the last **50 frames, i.e. 1 s**. An off-centre or heavy load shows up over a few strides as steady tilt, uneven leg settling and extra pitch when accelerating. The 1 s history length was chosen for this. The **P2 predictor** in the network is trained on true CG labels to estimate the CG from that history. Once its accuracy checks pass, its estimate is blended into the policy input.

---

## 7. Results so far (iteration 8,500)

| Measure | Value |
|---|---|
| Time with CG inside 8 cm (training) | 99.3 % |
| MuJoCo flat top speed | 4.38 m/s; peak 4.88 at 5,800–6,000, 4.73 at 7,400 |
| Top speed with 10 kg | 3.96 m/s |
| Banking in turns | Present (4.6° against a 7.1° target at 8,000) |
| 10 cm kerb at 2 m/s with 10 kg | Still falls (front wheel hits, rear legs extend, nose drops) |

Top speed has slid since 7,400. Over the same period the centre reward was doubled (×2) and the 8 cm speed gate was added at 7,700. Speed needs strong leg strokes, which move leg mass and hence the CG. Several other changes landed in the same window (banking penalty, kerb speed cap, kerb package, yaw-cap gates), so the slide can't yet be blamed on the CG terms alone.

---

## 8. Open questions and limits

1. **Trunk centre vs wheel area.** The trunk centre is the professor's reference, but tipping is decided by the wheel area, whose centre is 3.95 cm further back. A heavy rear payload is fine for balance but still counts against d. Option: measure d from a blend of the trunk centre and the wheel-area centre.
2. **A rear payload starts in zone 2.** It's a small, constant cost the policy can't fully remove. Watch whether heavy-rear-payload robots fall more or score lower.
3. **CG-centre strength vs speed.** If top speed is still falling at 9,000, the first thing to try is the centre reward 2 → 1. That reverses an earlier request, so it needs agreement first.
4. **Kerbs.** A kerb strike throws the CG forward faster than any posture change can fix. The kerb package (lift after a strike, damping body shake) is the current answer. Its MuJoCo result isn't in yet.
5. **Predictor blend.** How much the P2 estimate actually helps with an unknown payload hasn't been measured on its own.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| CG | Centre of gravity of the whole robot including payload |
| d | Horizontal distance from the CG to the trunk centre |
| Support area | Rectangle between the four wheel contacts |
| Zone 1–4 | The bands of d (5 cm, 8 cm) plus "outside the wheels" |
| Speed gate | Multiplier on speed rewards: 1 inside 8 cm, 0 at 10 cm |
| rho | Robustness level 0–1; scales payload offset, pushes, friction; held at 0.85 |
| θ/2 | Hip limit, half the hip range = 24° |
| P2 predictor | Network head estimating CG, contacts and friction from the 1 s history |
| Stance height | CG height in the default standing pose, recomputed for the current payload |

---

## 10. Where it is in the code

| What | File |
|---|---|
| True CG, support margin, stance height | `xterra_loco/mjlab/tasks/velocity/mdp/cg_state.py` (`cg_state`, `whole_body_com_state`, `stance_cg_height`) |
| CG reward functions | `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (`cg_zone_reward`, `cg_zone_penalty`, `cg_speed_gate`, `cg_gated`, `cg_vertical`, `cg_height_limits`, `tip_margin_*`) |
| Weights | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/reward_weights.py` |
| Payload settings | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfg.py` (`PAYLOAD_*`, `base_inertia` event) |
| Payload offset vs robustness | `xterra_loco/mjlab/tasks/velocity/mdp/twofold_curriculum.py` (`com_xy_range`, `com_z_max_range`) |
| Payload randomisation | `xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py` (`pseudo_inertia_with_zero_frac`) |
| Support-polygon geometry | `xterra_loco/mjlab/rl/cg_physics.py` (`support_margin`) |
| Plan and run log | `docs/ONE_SHOT_V2_PLAN.md`, `docs/ONE_SHOT_V2_LOG.md` |
