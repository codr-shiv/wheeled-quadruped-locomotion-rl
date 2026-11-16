# SPEED PLAN — whole-leg coordination for maximum forward speed

**Branch:** `speed` (folder `xterra_high_speed_challenge`, based on xTerra's `a1e4d1b`)
**Status:** plan only — **revision 5**. Revision 4 followed an independent end-to-end audit (Appendix C lists every correction). **All 27 decisions were resolved by the user on 2026-11-14 (§14).** No code is written. Claude runs no git commands; the user runs them (D14).

**Objective, in priority order:**
1. **Be ranked.** The organisers' leaderboard ranks only policies with *no fall and no self-collision in any evaluation scenario* (README). Team 8914's 6.01 m/s entry is unranked because it fell on stairs.
2. **Maximise "max vx" as the organisers measure it** (§1.12). The ranked leader is at **8.43 m/s** and the next is 6.38 m/s.
3. Meet the problem statement's (PS) robustness conditions at the lowest possible speed cost.

**Scope:**
- joint learning: how each leg uses its hip, thigh, knee and wheel; stance height; inter-leg coordination; leg separation;
- the rewards and penalties that drive it;
- the command space it must cover;
- a baseline domain-randomisation (DR) plan.

Architecture and submission mechanics are out of scope except where listed in §14.

**Sources:**
- implementation A (`../xterra_high_speed_challenge_A`, branch `kachua`);
- implementation B (`../xterra_high_speed_challenge_B`, branch `upcomming_leaderboard`, with runs 20–22 on `origin/test/sub1_robust`);
- xTerra's official robot files, evaluator and README;
- the PS PDF.

*Derived* numbers come from the official geometry, checked in MuJoCo 3.10 on the untouched MJCF (Appendix A). *Hypothesis* items must be confirmed in Stage 0.

---

## 0. Non-negotiables

### 0.1 The robot's physical parameters are frozen

xTerra's official robot description must never be changed — not in training, not in evaluation, not in any tool. "Official" means `xterra_loco/mjlab/assets/dhav1w/` as of xTerra's last robot commit **`b206469`**, git tree **`0856d00`** (MJCF, URDF, meshes, `dhav1w_constants.py`). All three local folders are byte-identical to it.

That covers every value in those files:
- masses, inertias, geometry and collision geoms;
- joint limits;
- motor limits and curves;
- PD gains, armature, damping and friction loss;
- action scales and wheel limits;
- the training collision configuration `FULL_COLLISION` (contype/conaffinity, wheel μ 0.6, condim 3, solimp (0.9, 0.95, 0.023), wheel priority 1).

Rules:
- **R0.1 Editing the files.** No edits under `assets/dhav1w/`.
- **R0.2 Run-time overrides.** No run-time override of any robot value: no `dataclasses.replace` on actuator or collision configs, no spec edits of existing robot elements, and no randomisation of the robot's own masses, inertias, gains, motor strength, damping, geom sizes or contact parameters.
  - Both teams flip `conaffinity` 0 → 1, which is forbidden.
  - The §6 inflation is virtual (reward and metric computations only).
- **R0.3 Hard-coded copies.** Every number a reward needs is read from the model or the constants at start-up. Examples to avoid: B's hard-coded 7.312 kg trunk (the real value is 8.079 kg), A's duplicated 19.0315 rad/s.
- **R0.4 Evaluation on the current model, with no physics changes.**
  - A's `official_eval.sh` runs on the pre-update `b9a62dc` model, so all of A's "official" numbers are on old physics.
  - B's `_ps_dr.py` randomises Kp/Kd ±20–25 %, effort and joint damping ±15 %, and link mass and inertia ±5–8 %, and inflates noise 4–20×. **It is forbidden as an evaluator.**
- **R0.5 Automatic guard.** Every train or eval entry point checks a **SHA-256 manifest of every file under `assets/dhav1w/`**, and refuses on any mismatch.
  - The manifest is generated once from the verified official content (git tree `0856d00`).
  - The check is pure file hashing at run time, with no git calls (D14).
  - It also asserts that `deploy.yaml`'s stiffness, damping, effort, saturation and velocity limits equal the constants.
- **R0.6 Never alter the wheel actuators.**
- **R0.7 Environment, not robot.** DR may vary only the environment:
  - an added payload body, external forces, terrain, sensor noise and bias, command shaping;
  - the official delayed-actuator configuration as shipped.

  Three PS-driven items sit on the rule boundary — friction, payload and the evaluator's rolling resistance (§1.2). §8 handles each explicitly, and the friction mechanism is a decision (D16).

### 0.2 Contract constraints that shape the joint design

- **Policy rate: 50 Hz** (decimation 4; PS; D3). At 50 Hz a high-speed stance lasts only 2–4 policy steps, so strokes must come from a learned feed-forward pattern.
- **Observation: 6-frame history, 360-d** (D4); term-major, oldest first; 16 outputs; no phase clock.
- **`final.pt` = actor + a declared stateless command clamp + A's stateful heading-hold wrapper** (D23, D27; §5.3, §7). Both are declared in `deploy.yaml` (`policy_state:` block), as the starter exporter's contract allows ("no hidden state … unless your deploy.yaml says so").
- **Leg actions are PD targets** (Kp 40, Kd 1, velocity target 0). At 10 rad/s, producing 13 N·m needs a target lead of about 0.58 rad (2.3 action units). Leg smoothness penalties therefore directly cap stroke speed (§10).
- **Zero-command stance = `default_joint_pos`** (base 0.44049 m); the dash starts from it with 10 kg on top.
- **Spawn** must mirror the evaluator: init z 0.45, back-filled history, command live from t = 0.

---

## 1. The physics, derived from the official files (audited)

### 1.1 Official numbers used

| Quantity | Value | Source |
|---|---|---|
| Thigh length (hip pitch → knee) | 0.25 m | MJCF |
| Knee → wheel axle | 0.22088 m | MJCF |
| Lateral offsets | hip axis y ±0.0535, +0.09815, +0.04597 → wheel centre y ±0.1976; track 0.395 m; outer tread edge y ±0.2246 | MJCF |
| Wheel collision | cylinder r 0.086, half-width 0.027 | MJCF |
| Calf / thigh / hip collision | calf 3 cylinders (r 0.015); thigh 2 boxes; hip cylinder (r 0.046) | MJCF |
| Trunk collision | box half-sizes 0.178 × 0.10 × 0.057 (full 0.356 × 0.20 × 0.114) + 4 corner boxes; lowest point 0.107 m below base | MJCF |
| Joint ranges | hip ±0.8378; thigh −1.7169 … 2.5758; knee −2.80 … −0.86 rad. **−0.86 is a hard stop with the knee still bent 49°**: maximum hip-to-hub length 0.428 m, so the base can be at most about 0.514 m with the hub under the hip | MJCF |
| Soft joint limits (rewards and resets only; targets are not clipped) | `soft_joint_pos_limit_factor` 0.9 → knee −2.703 … −0.957; thigh −1.502 … 2.361; hip ±0.754 | constants, mjlab |
| Motors (DC droop) | hip/thigh 40 N·m, 19.0315 rad/s; knee 80 N·m, 9.516 rad/s; wheel 14 N·m, 45 rad/s no-load, free-spin 40 rad/s | constants + MJCF |
| Passive joint terms | legs: damping 0.1 + friction loss 0.2; wheel: damping 0.03389 + friction loss 0.2 (used as is by mjlab) | MJCF |
| PD gains | Kp 40, Kd 1 | constants |
| Mass | total 22.914 kg; trunk 8.079 kg | MJCF = URDF |
| Standing pose | thigh 0.65 / 0.87, knee −1.44 / −1.37528, base 0.44049 m | constants |
| Standing geometry | hub 0.3545 m below hip; **front hub 0.6 cm ahead of its hip, rear hub 8.4 cm behind** (wheelbase 0.537 m); whole-robot COM z 0.354 m, x −0.031 m (behind the base origin); front/rear static load 51.6 / 48.4 % | *derived* |
| **Training contact (mjlab)** | `FULL_COLLISION`: wheel μ 0.6, **condim 3 (no rolling friction)**, solimp (0.9, 0.95, 0.023), priority 1 (the wheel's values win); impratio 10; 5 ms implicit-fast; decimation 4; leg actuator delay 1–4 substeps | constants, `env_cfgs.py`, mjlab |
| **Evaluator contact (MuJoCo, raw MJCF)** | wheel μ 0.8, **condim 6, torsional 0.02, rolling 0.01**, solimp width 0.001; impratio 100; 0.5 ms RK4; no actuator delay; **leg–leg collision on** | `dhav1w.xml:24, 129`, `sim2sim` |
| Evaluator payload | rigid child body of `base` (box, contype 0); flags `--payload-kg`, `--payload-com-z` (default z 0.10 → +5.7 cm COM rise at 10 kg) | `_scene_load.py` |

### 1.2 Thrust: the leg is a gearbox, the wheel is the engine — and the evaluator adds rolling drag

Horizontal force passes only through the wheel–ground tangential force, which is set by the wheel motor's net torque. Wheel motor torque follows the DC droop on the **wheel joint speed** (relative to the calf).

Net force per grounded wheel:

| Wheel joint speed (rad/s) | 20 | 30 | 35 | 37 | 38 | 40 | > 45 |
|---|---|---|---|---|---|---|---|
| **Training** (no rolling friction), N | 80 | 40 | 20 | 12 | 8 | 0 | brakes |
| **Evaluator**, unloaded two-leg stance (about 13 N roll drag per wheel), N | 67 | 27 | 7 | ≈ 0 (zero-thrust ≈ 36.8) | −5 | −13 | brakes |

- **The evaluator's rolling friction (0.01 m on condim 6) acts as a drag of about 0.116 × normal load**: about 26 N on the unloaded robot and about 37 N with 10 kg.
- Legs-locked top rolling speed: **3.07 m/s in the evaluator against 3.43 m/s in training** (MuJoCo-measured).
- **This is a primary candidate for the unexplained mjlab-vs-evaluator gap** (A: 7.2 vs 5.77 m/s).
- Contact parameters are official on both sides and must not be edited. The plan instead:
  - (i) uses the **evaluator's** numbers for every threshold and target;
  - (ii) trains with an environment-side rolling-drag force calibrated to the evaluator (**D17**);
  - (iii) gates only on evaluator results.

**Design rule:** in stance, the leg must sweep the hub back fast enough to keep the grounded wheel's *joint* speed at about **25–35 rad/s** (where the evaluator still gives thrust). A grounded wheel above about 37 rad/s is a net loss in the evaluator.

### 1.3 Joint levers: hub sweep versus body speed

| Joint | Hub sweep relative to body, per rad/s | **Body-speed lever** per rad/s (contact-point Jacobian, includes the wheel spin carried by the rotation) | Role |
|---|---|---|---|
| Thigh | 0.354 m | **0.4405 m (= H + r)** | the propulsive sweep |
| Knee | 0.155 front / 0.193 rear | **0.2415 front / 0.279 rear** | leg length, support; the slowest joint (9.5 rad/s) |
| Hip | ≈ 0 | ≈ 0 | width, roll, clearance (§6) |
| Body pitch rate (nose-down positive) | — | **+0.4405 m** | pitching the trunk forward over a planted wheel adds speed |

A tail of 0.4405·q̇_thigh means **4 m/s of body speed needs only about 9.1 rad/s of thigh (48 % of no-load)**. That is more achievable than the plan's earlier figure.

Team data: B run 7 at 6 m/s — calf 102–127 % of no-load, thigh 39–70 %. B final — calf about 108 %. A v2 — calf 103 %, past its stop. A v3 was never measured.

### 1.4 Stroke placement (*derived*)

Rates per 1 m/s of backward hub sweep at constant height:

| Hub x (+ = ahead of hip) | +0.20 | +0.10 | 0 | −0.10 | −0.20 |
|---|---|---|---|---|---|
| Thigh rate | 4.05 | 3.45 | 2.82 | 1.78 | 0.23 |
| Knee rate | **−4.16 (opposes)** | −1.86 (opposes) | 0 | +1.86 (helps) | +4.16 (helps) |

B measured front wheels landing about 20 cm ahead of the hip (B run 21 made it 23 cm), with front knees opposing the thigh for 57–74 % of stance (54–72 % after run 10). **H1:** placement ahead of the hip causes the antagonism and the calf over-speed.

### 1.5 Flat sweep versus knee-locked arc

A ±10 cm thigh arc lifts the hub 1.44 cm. The `coordinated_stroke` hub-v_z discount exp(−(v_z/0.8)²) in A and B pays this arc 30 % at a 3 m/s sweep, 12 % at 4 m/s and 3 % at 5 m/s. **H2:** this discount pushes stroke work onto the slow knee.

### 1.6 Stance load budget

- Thigh torque = H·F_x + x·F_z. The thrust term adds about 7 N·m.
- Knee torque in two-leg stance: about 18 N·m unloaded; about 41 N·m with 10 kg at ×1.5 peak.
- Usable loaded stance stays within about ±5–10 cm of under the hip.

### 1.7 Swing return limits stride frequency; flight is inherent (*derived*; new)

The leg's pitch inertia about the hip is **0.168–0.175 kg·m² with the knee held** and 0.092 kg·m² fully tucked.

A minimum-time return swing inside the DC envelope (an optimistic LP: no gravity, no delay, no Kd loss) for a 0.15 m stroke at about 3.7 m/s hub sweep allows only:
- **≤ 3.5 Hz at a duty of 0.14** with the leg held extended;
- **≤ 5.25 Hz at a duty of 0.21** fully tucked. Full tuck is unreachable because the knee would need more than its 9.5 rad/s.

A measured 3.7–3.8 Hz at a duty of 0.22–0.24, which is already at this bound. Consequences:
- **Per-leg duty at top speed is about 0.14–0.22.** In a trot the robot is therefore airborne for roughly 40–60 % of the stride. B's 53 % is close to the physical value, not just a reward bug.
  - Flight itself costs nothing horizontally (ballistic).
  - What costs speed is too little thrust impulse per stride and lossy landings.
- **Levers for more speed:**
  - **partial knee tuck in swing**: lower inertia, so faster return and higher stride frequency;
  - **more thrust per contact**: wheel kept in the evaluator thrust band, force-weighted sweeps;
  - **body-pitch contribution** (§1.3);
  - **gaits with overlapping stances** (rotary or transverse gallop), which spread ground time over four separate footfalls instead of two pairs.

  Which gait the 8.43 m/s leader uses is unknown. **Gait family is an experiment, not an assumption** (§12 S2).

### 1.8 Where speed is lost, and the real ceiling

- **Losses:**
  - rolling drag (evaluator);
  - grounded wheels above about 37 rad/s;
  - touchdown slip;
  - negative and antagonistic joint work;
  - swing kinetic energy;
  - landing impacts;
  - thin thrust contact.
- **Ceiling:** the earlier "torque-limited about 7–7.5 m/s" estimate came from a static two-leg trot model. **A ranked team reached 8.43 m/s in the organisers' evaluator**, so that model is not a ceiling. The plan finds the real one empirically with an **unconstrained ceiling probe** (§12 S2).
- **Targets:**
  - **ranked** plus max vx **≥ 6.5 m/s** (above every ranked team except the leader) as the minimum;
  - **≥ 7.0 m/s** as the goal;
  - **≥ 8.5 m/s** as the stretch.

### 1.9 Lateral geometry (*derived*, corrected)

**Rollover.** About the outer tread edge, with 10 kg and the COM +14 cm, the static tip threshold is about 4.48 m/s² at the standing track (≈ 14 % above the simpler wheel-centre estimate).

| Track (m) | Tip threshold, wheel-centre pivot (m/s², conservative) | Tip energy (J) | Push roll energy (J) |
|---|---|---|---|
| 0.30 | 2.98 | 7.2 | 8.7 |
| 0.34 | 3.37 | 9.2 | 8.5 |
| 0.395 | 3.92 | 12.3 | 8.2 |

With the PS worst-case 7 cm lateral COM offset, even the standing track is passively marginal, so active recovery is needed.

**Hip abduction torque** ≈ F_z × (track/2 − 0.0535). With 10 kg in two-leg stance at ×1.5 peak: **23 / 35 / 41 N·m at 0.30 / 0.395 / 0.45 m** (40 N·m stall). Narrowing still lowers hip load and simplifies diagonal balance, but the standing track sits within the hip's capacity.

**Self-collision.** Training has no robot–robot contacts; the evaluator collides legs. Legs move 8–12 cm relative to each other per policy step at speed.
- At the default stance, **front thigh–trunk clearance is only 4.16 cm**.
- In a deep swing tuck (thigh 1.6, knee −2.75) a wheel comes within 7 mm of its own hip.

### 1.10 Stance height (*derived*; corrected — a hypothesis to sweep, not a derived optimum)

| Base height (m) | Stance knee (rad) | Body-speed thigh lever H + r (m) | Knee load torque, 10 kg × 1.5 with thrust (N·m) | Hard-stop knee margin left (rad) | COM height, no / 10 kg (m) |
|---|---|---|---|---|---|
| 0.40 | −1.69 | 0.400 | ≈ 45 | 0.83 | 0.321 / 0.461 |
| **0.44049** | −1.44 | 0.4405 | ≈ 40.6 | 0.58 | 0.352 / 0.492 |
| 0.46 | −1.31 | 0.460 | ≈ 37.5 | 0.45 | 0.367 / 0.507 |
| 0.48 | −1.16 | 0.480 | ≈ 34 | 0.30 | 0.382 / 0.522 |
| 0.51 (A at 1–5 m/s) | ≈ −0.92 | 0.510 | ≈ 29 | **0.06** (at the soft limit) | 0.405 / 0.545 |

What the audit established:
- A taller stance lengthens the thigh lever and lightens the knee, but raises the COM and eats the knee's margin to its hard stop.
- **The earlier evidence was misread.** A sits at 0.509 m already at 1 m/s *while rolling*. That is the effect of its 80 % `joint_pos_penalty` relaxation over 0.5–1.5 m/s plus a weak, unclamped −5 height term, not a speed optimum.
- B's height at speed was never measured.
- `base_height` in the starter, A and B uses **world z**, not terrain-relative height.

**So the stance-height band (0.43–0.47 m) is a hypothesis.** S0 measures height versus speed for A and B, and S3 sweeps the band centre.

### 1.11 Velocity decomposition (*derived*; corrected identity)

For a grounded leg with no slip:

```
v_x = 0.086·ω_wheel_joint + 0.4405·q̇_thigh + (0.2415 | 0.279)·q̇_knee + 0.4405·ω_pitch(nose-down +)
```

Measured per stance step.

**Budget at 7 m/s, unloaded, evaluator physics:**

| Component | Contribution | Share |
|---|---|---|
| Wheel joint, about 32 rad/s | 2.75 m/s | ≈ 39 % |
| Thigh, about 9.5 rad/s (≈ 50 % of no-load) | 4.2 m/s | ≈ 60 % |
| Knee | ≤ 0.4 m/s | ≤ 6 % |
| Pitch | about 0 for a trot; positive for bound or gallop (measured, not constrained) | |

- **Operational meaning of "using every joint to the full hardware limits":** each motor near its power-optimal band (40–70 % of no-load for thigh and wheel); the knee as the support and length joint; the hip for width, roll and clearance.
- A diagnostic and acceptance item, **not a reward**.

### 1.12 How the organisers measure (*from their evaluator*)

- **Speed.**
  - `eval_hs_dhav1w.sh` commands each value **instantly from spawn** (init z 0.45, back-filled history), runs **8 s**, discards the first **2.5 s**, and reports `vx_mean` (body-frame base velocity at 50 Hz, unaffected by yaw drift).
  - The stock forward sweep stops at 3 m/s.
  - "Max vx" on the leaderboard is most plausibly the maximum over commanded vx of `vx_mean`. For B's entry the leaderboard showed 6.01 against B's own 5.78, so the hidden protocol may command higher or measure differently.
  - **Plan metric — robust to the hidden definition (O3: xTerra will not disclose it).** Every candidate is scored on a family of plausible definitions, all from the official evaluator on the official model.
    - **M1 (primary):** the official protocol (instant command from spawn, 8 s, discard 2.5 s), swept over commanded vx 3 … cap in 0.5 steps; max `vx_mean`.
    - **M2:** the same with a long run (20 s, discard 6 s), i.e. sustained cruise over a 100 m-dash-length window.
    - **M3:** the best 1 s moving average of body vx within any run (peak-style "max vx").
    - **M4:** distance covered in the first 8 s from standing (launch plus cruise).
    - **M5:** time to 95 % of target.
  - **Acceptance:** the §12 speed targets apply to M1. A candidate is preferred only if it **does not lose on any of M2–M4** beyond the S0 noise floor. That way no metric definition can turn a "better" policy into a worse leaderboard result.
  - Evidence that the definition matters: B's entry scored 6.01 on the leaderboard against 5.78 in B's own M1-style test.
- **Falls.**
  - `eval_policy_dhav1w.py`: `fell` if the tilt exceeds about **64°** (|g_xy| ≥ 0.9) for more than 5 % of samples, or mean height < 0.1 m.
  - `sim2sim` analytics: |roll| or |pitch| > **1 rad (57°) sustained for 0.2 s**.
  - Both are stricter than the 70° both teams trained with.
- **Self-collision.** Only `sim2sim`'s `SelfContactProbe` (`_contacts.py`) counts it: any robot–robot contact on any physics step, settle included, for every pair MuJoCo does not filter as parent–child. `eval_policy_dhav1w.py` does not detect it.
- **Battery** (all scenarios must have no fall and no self-collision to be ranked):
  - **flat:** vx −2 … 3; vy ±1.5; wz ±2; **pose sweeps at zero velocity** (height −0.30 … +0.05, pitch ±0.3, roll ±0.2);
  - **terrain pass:** flat, uneven (6 cm) and **stairs (8 cm by default; 12 cm in the script header)**, with vx −1.5 … 2, vy ±1, wz ±1.5. The robot is auto-yawed so it also meets stairs backwards and sideways.
- **Not scored at speed:** height, pose and track width. Only tilt and self-contact matter there.
- **CoT:** Σ|τ·q̇| / (m·g·v), with m including payload. Negative work counts.
- **Deploy contract:** the evaluator reads `deploy.yaml`, including `twist_command` ranges and the actuator envelope. The starter writes the *starting* command box, not the trained one (`mjlab_writer.py`; B's runner fixes this, A's doesn't).

---

## 2. What A and B taught us (audited)

### 2.1 Keep

| # | Lesson | Source / evidence |
|---|---|---|
| K1 | Pay the hub's real sweep from all joints together | B run 10 (5.03 → 5.12); A |
| K2 | Gate the stroke reward on body speed past rolling, not on wheel speed | B run 12 |
| K3 | Average the stroke reward over all four legs | B run 14 (bundled with three other changes, so the 5.78 is not attributable to it alone) |
| K4 | Linear speed credit past rolling (`speed_beyond_rolling`) | A, B |
| K5 | Whole-body COM progress | A |
| K6 | Joint-stop and over-speed penalties | B run 8; A. Calf time near its stop fell to 3 % (B run 11), **but B's final calf is still about 108 % of no-load**, so the penalties alone are insufficient |
| K7 | Explicit width constraint | B runs 3–4; A v2 |
| K8 | Geometric self-collision gradient | A |
| K9 | Same-side front–rear clearance | A v2: FL/RL wheel contacts, 59 steps |
| K10 | Ease leg smoothness at high commands | B run 13 (bundled with a stroke-weight change) |
| K11 | Ease CoT per robot by its own command | B run 6; A |
| K12 | Mirror augmentation | A |
| K13 | Skate-practice lane | A, B |
| K14 | Train the instant launch | A; B lesson 9 |
| K15 | Process: measure first; test the limit alone; one change at a time; judge in the evaluator; watch action std | B lessons; A |
| K17 | Force-based pushes | B (`horizontal_push_impulse`; 0.1 m above the trunk COM) |
| K18 | Speed gates ignore hard-world and practice episodes | A, B |
| K19 | One difficulty ramp at a time | A, B lessons |
| K20 | Unloaded share | A: 25 %, a *fixed* env subset; B run 21: 40 % |
| K21 | Friction ≤ 1.25 | Chamorro via B; A |
| K22 | Gyro bias per episode | A. Encoder bias is a startup event, i.e. per run |
| **K23** | **Speed-gate tolerance 12–14 % of target** | B run 10b: at 20 % the cap raced to 6.6–6.8 and squeezed other skills |
| **K24** | **Turn/lateral lane at 10 %** | B run 7: 20 % cost 4.92 → 4.7 m/s |
| **K25** | **Resume, don't warm-start, once the curriculum has advanced** | B lesson 6: about 1,000 iterations lost |
| **K26** | **Heading terms for drift** (`heading_hold` against a world reference, `straight_line_bias` paid only at ≥ 85 % of the command), plus a deploy-side heading loop | A §10; B §10 and heading doc. Offset payloads caused 19–77 m of drift per 100 m (B) and a 90° turn at 7 m/s (A v2) |
| **K27** | **Never pay for what slowing down earns** | B lesson 11 |

### 2.2 Avoid

| # | What | Source |
|---|---|---|
| X1 | Single-joint reward (`thigh_stroke`) | B run 9 |
| X2 | Wheel-gated push (`stance_leg_push`, still +0.3 in B's final config) | B |
| X3 | Hub-relative vertical discount | A, B; H2 |
| X4 | Air-time rewards at speed | A, B |
| X5 | Leg utility at speed | B |
| X6 | Landing windows; stance-time balance | B run 21: landing worsened 19.6 → 23.1 cm; kerb falls up |
| X7 | Several reward changes per resume | B |
| X8 | Speed-relaxed posture with nothing holding the width | A, B |
| X9 | `conaffinity` flip; contact-count penalties | A, B |
| X10 | Base-frame wheel-centre width | A, B |
| X11 | One segment threshold for all pairs | A |
| X12 | Distance checked once per policy step | A |
| X13 | Weak separation weights | B (−1) |
| X14 | Distance proxies never validated against true geometry | A, B. Both did record real contacts: A v2 59 steps; B 0.8–2.5 % of kerb time and 30 % strict-contact runs, the latter from a noise-inflated tester |
| X16 | Trusting training-sim speed | A: 7.2 vs 5.77 m/s; §1.2 rolling drag |
| X17 | Point height target with no clamp (A: −5, uncapped, so 0.51 m from 1 m/s); world-z height | A; starter |
| X18 | Payload as trunk pseudo-inertia | starter, A, B |
| X19 | Velocity-setting pushes every 1–3 s including z and angular kicks | **starter** (A only ramps x/y) |
| X20 | Mid-episode payload re-draw | starter, A, B |
| X21 | Several robustness changes in one step | B run 20: −0.4 m/s for the bundle |
| X22 | Wheel `solref` soft ground | B sub1 |
| X24 | Physics-changing evaluators | B `_ps_dr.py` |
| X25 | Friction to 0.04 | starter |
| **X26** | **Excluding stairs without a no-fall gate** | B's submission fell 2/17 on evaluator stairs → unranked |
| **X27** | **Training fall limit 70° while the evaluator fails at 57–64°** | A, B |
| **X28** | **Gait priors as defaults** (diagonal pairs, flight caps) | They cap gait families; the leader's gait is unknown |
| **X29** | **Gate decisions from one seed and one rollout, or ablations under ~1,500 iterations** | B and A practice; gait reorganisation is slow; ±0.1 m/s is inside the noise |
| **X30** | **Leaving `deploy.yaml` `twist_command` at the starting box** | starter / A |

### 2.3 Missed or corrected facts now in the plan

- A ranked team reached 8.43 m/s (§1.8).
- Decimation 2 is officially allowed (D3).
- Payload costs about 0.056 m/s per kg (B guide). B measured 5.36 m/s at 10 kg against 5.92 unloaded cruise.
- Battery sag (about 0.33 m/s per 5 %) is not simulated. That is a hardware risk, noted but out of scope.
- xTerra's default gyro noise ±0.2 rad/s is about 100× a real IMU (B sub1 cut it to ±0.05) (D24).
- Obstacles taller than trained (15 cm) wedge a blind policy that keeps pushing (A).
- The zero-command stance under payload needed a stronger standing term (B sub1: `stand_still_scale` 3 → 15). A's stance creeps 0.21 m in 8 s.
- A ignores pose commands, which costs pose metrics.

---

## 3. Design thesis

1. **Ranked first, then fast.** Every candidate passes a ranked-gate suite that is a superset of the organisers' battery (§11.2) before its speed counts.
2. **Pay for gearing in the evaluator's physics.**
   - A force-weighted, no-slip sweep reward.
   - A penalty on grounded wheel joint speed above the evaluator's zero-thrust point (about 37 rad/s).
   - Rolling drag trained in (D17).
3. **The thigh drives, the knee holds length and tucks in swing, the hip holds width and roll.** Get there through antagonism, over-speed, slip and joint-envelope penalties, never single-joint rewards.
4. **Find the ceiling before shaping the gait.** An unconstrained speed probe first; gait priors (pair sync, flight shaping, height band, pitch share) are ablations to justify, not defaults.
5. **Safe separation without breaking the default stance or pose sweeps:** a ground-plane track band, and a per-pair inflated clearance referenced to each pair's clearance at the default and pose-sweep postures.
6. **Stay below the evaluator's fall bars:** tilt termination and penalty below 57°.
7. **Cover the full scored command space** (vx −2 … ≥ 9, vy ±1.5, wz ±2, pose sweeps), plus yaw control at speed and heading hold.
8. **Robust to the PS, speed first:** environment-only DR in evaluator-like physics, one factor at a time, with per-factor and total speed-cost budgets.

---

## 4. Per-leg reward and penalty set (revised)

Notation:
- g_i = leg grounded, defined by **normal force F_z,i > 0.1·m·g/4** (not mere contact).
- v_rel,i = hub velocity relative to the body, in the **gravity-levelled heading frame**.
- ω_i = wheel *joint* speed.
- c_x = forward command.
- G_cmd = ramp(c_x; 3.4, 4.0); G_body = ramp(v_x; 2.5, 3.5) (softened so the launch gets leg credit).
- Weights per second, starting values; §12 tunes them.

### 4.1 J1 `leg_sweep` (+3) — force-weighted and no-slip

- **Formula:** Σ_i w_i · clamp(−v_rel,x,i, 0, v_max)/v_max · G_cmd · G_body, where:
  - w_i = clamp(F_z,i / (m·g), 0, 0.5) · exp(−(slip_i / 0.3)²);
  - slip_i = |ω_ground,i·r − v_hub,ground,x,i|;
  - v_max = 5.
- **Fixes the audit's loopholes:**
  - light-contact or skidding sweeps pay nothing;
  - the force weighting rewards ground time where the load actually is;
  - heading frame, so body pitch doesn't pay;
  - no wheel-speed gate (K2), no vertical discount (X3).

### 4.2 J2 `grounded_wheel_overspin` (−1.0)

- **Formula:** mean_i g_i · clamp((|ω_i| − ω_0)/5, 0, 2) · G_body.
- **ω_0 = 37 rad/s**, the evaluator's zero-thrust point, not 40 (§1.2). It is re-measured in S0 under the trained drag model.

### 4.3 J3 `stance_antagonism` (−0.5) — replaces "negative work"

- **Formula:** per stance leg, min(|P_thigh|, |P_knee|)/50 W when the two powers have **opposite sign**, gated by G_cmd.
- **Excluded:**
  - the first 0.05 s after touchdown (landing absorption is legitimate);
  - 0.3 s after a push;
  - wheels.
- Targets exactly the knee-fighting-thigh pattern (H1) without taxing landing, braking or push recovery (audit).

### 4.4 J4 joint envelope (keep; read from the constants)

- `joint_stop_proximity` −5 (last 0.1 rad, consistent with the soft limits) and `joint_overspeed` −2 (above 90 % of no-load).
- **Targets:** thigh p95 stance speed 40–75 % of no-load; knee p95 ≤ 85 %; hip p95 torque ≤ 85 % of stall; < 2 % of steps at ≥ 90 % of no-load.

### 4.5 J5 `wheel_ground_matching` — strengthened

- **Formula:** touchdown and stance slip, each **weighted by F_z share**.
- **Weight:** chosen in the §10 budget check so that a skidding sweep is net-negative (J1 + J5 < 0 at slip ≥ 0.5 m/s). Expect about −0.3 to −0.6.

### 4.6 J6 `swing_tuck_clearance` (optional, D9)

- An airborne hub must stay ≥ 3 cm above the ground at speed.
- **No penalty may block the knee tuck in swing** (§1.7). `joint_pos_penalty` stays relaxed at speed for the knee.

### 4.7 J7 `envelope_headroom` (default **off**; ablation only)

- **Formula:** realised |τ| / τ_avail(q̇), dead-band 0.9, knee only.
- The earlier version used the PD demand, which taxes the target lead that fast strokes need — a direct speed brake (audit). Enabled only if S0 shows one leg saturating while others idle.

### 4.8 J8 `stance_height_schedule` (default on at rest; band at speed is an ablation)

**At rest and low speed (|c_xy| ≤ 1 m/s):**
- track 0.44049 m + pose-command offset, **terrain-relative** (privileged height scan; fixes world-z), −15;
- at zero command a standing-pose term at `stand_still_scale` 15 (B sub1). Required for the dash start and the README.

**At speed:**
- the point target is released;
- the band hypothesis (0.43–0.47 m, terrain-relative, low-passed over 0.3 s, suspended for 1 s after a command step, soft k1 = 10, k2 = 100) is **tested in S3**, not assumed;
- the knee's soft limit (−0.957) and J4 stop A's on-the-stop 0.51 m stance either way.

**Pose commands (D25):** the evaluator sweeps height −0.30 … +0.05, pitch ±0.3 and roll ±0.2 at zero velocity. They are tracked at rest and low speed (the B approach), and must cause no fall and no self-contact (§6).

### 4.9 J9 `tilt_safety` (new; required for ranking)

- **Termination at 0.9 rad (52°)** of roll or pitch, below the evaluator's 57° (sustained) and 64° (5 %) bars. A and B terminate at 70°.
- **Penalty** −2 × relu(tilt − 0.6 rad).

### 4.10 Body terms (keep)

`lin_vel_z` −2; `ang_vel_xy` −0.05 (×3 from 2 → 5 m/s); `flat_orientation`; `com_forward_progress` +4 (A); `speed_beyond_rolling` +2.

---

## 5. Inter-leg coordination and gait-level optimisation (revised)

### 5.1 Gait family is an experiment

The candidates are trot, bound, and rotary or transverse gallop. Both teams converged on trot or mixed gaits *under trot-biased rewards*; the leader's gait is unknown. **S2 runs without gait priors.** Priors (C1, C3) are added only if they improve evaluator speed or stability.

### 5.2 C1 `pair_contact_sync` (ablation only)

- If used, an **XOR** form: pay only when exactly one diagonal pair is grounded (force-defined), gate c_x ≥ 3.6.
- Its earlier agreement form paid all-four-grounded (rolling) and all-four-airborne.
- For a bound, use the lateral pairs.

### 5.3 Heading hold, course hold and yaw at speed (replaces C2 `lr_sweep_balance`; D27 resolved)

- **C2 is deleted.** With a lateral COM offset, or roll drag proportional to load, equal left/right impulse is *not* yaw-neutral, so it would fight heading control (audit).
- **Turn lane 10 %** (K24), including **wz ±1 at 5–7 m/s** (PS: yaw controllability at high speed). Yaw-rate tracking at speed (`track_ang_vel_z` + linear) is kept.

**The held reference (privileged, world frame, rewards only).**
- `heading_ref` is set at episode start and moved only by the commanded yaw rate (A's `SprintV3Command`).
- A **held line** is anchored at the COM whenever a straight command begins: episode start, or the end of a commanded turn or sidestep (|wz| > 0.05 or |vy| > 0.05).
- Both persist across command segments while the command stays straight, so slow drift accumulates and is charged.

**Three penalties, on straight commands (|vy|, |wz| ≤ 0.05) once moving (ramp over |c_xy| 0.3 → 0.6 m/s):**

| Term | Measures | Form | Start weight | Why |
|---|---|---|---|---|
| H1 `heading_hold` (A) | body-yaw error to `heading_ref` | \|wrap(ψ_ref − ψ)\|, capped at π | −2.0 | the body must face the held direction |
| H2 `course_hold` (new) | angle between the whole-body COM horizontal velocity and the held direction | \|atan2(v_⊥, v_∥)\|, capped at π/2; **paid only while v_∥ ≥ 0.85·c_x** | −1.5 | "not going in the direction of the heading hold": catches crabbing at the correct heading. The speed gate stops it rewarding slowing down (B lesson 11) |
| H3 `cross_track` (new) | lateral distance of the COM from the held line | min(\|d\|, 2 m) | −0.5 | removes accumulated sideways offset (after a push or an offset payload), which neither yaw correction nor H1/H2 restore |

- `straight_line_bias` (+2.5, paid at ≥ 85 % of the command) is kept as a positive counterpart.
- A's `com_off_direction` is superseded by H2.

**The wrapper inside `final.pt` (A's `_HeadingHold`, D27):**
- Integrates the newest gyro yaw rate (obs[35] / 0.25) at `policy_dt` 0.02 s into a heading estimate.
- While the incoming yaw command is ≤ 0.05 rad/s, it adds a PI yaw-rate correction (kp 0.5, ki 0.5, output ±1 rad/s, anti-windup) and rebuilds the 6-frame command history from the corrected commands.
- **Resets** on a back-filled first frame (episode start), on a turn command (|wz| > 0.05) and at near-zero xy command (< 0.1 m/s).
- State is declared in `deploy.yaml` (`policy_state:` with kp, ki, max rate, thresholds, dt and gyro scale — completing what A's exporter omitted).
- Addition to A's design: a **standstill gyro-bias estimate.** While the command is zero and the joint velocities are near zero (the robot standing before the dash), the wrapper averages the gyro yaw rate and subtracts it from later integration. A proposed this (§10.4 of A's plan); it matters because §8.2 trains with per-episode bias plus drift.

**Train with the wrapper in the loop.**
- In **40 % of straight-lane envs**, the commanded yaw rate is the wrapper's output, computed by **the same code module that is exported**, from the actor's own noisy and biased gyro observation.
- Without this, wrapper corrections are out of distribution: B's wrapper was justified by a training-time heading controller that its task had switched off (B's `rel_heading_envs` = 0).
- The other 60 % of straight-lane envs see a raw zero yaw command, so the bare policy also holds a line on its own.

**Gates:**
- heading drift ≤ 1 m per 10 m unloaded and ≤ 1.5 m per 10 m with the PS worst-case payload, no steering, wrapper on;
- wrapper-on and wrapper-off speeds within 0.05 m/s;
- commanded turns bit-identical between wrapper-on and wrapper-off.

### 5.4 C3 `landing_impact` (replaces the flight cap; ablation)

- Flight is inherent (§1.7), so penalise touchdown impact instead: vertical hub speed at touchdown × load share, at speed.
- The earlier flight cap (0.06 s) would have penalised every feasible high-speed trot.

### 5.5 Roll support

Body terms plus §6, with hip torque monitored.

### 5.6 Gait-level targets (re-derived; diagnostics and acceptance, not rewards)

| Quantity | Target at top speed | Basis |
|---|---|---|
| Stride frequency | 3.5–4.5 Hz (higher only with a swing tuck) | §1.7 swing-inertia limit; A 3.7–3.8 |
| Per-wheel duty | 0.14–0.22 (trot); gallop may differ | §1.7 |
| Thrust impulse per stride | rising across checkpoints; no target value | §1.7 |
| Grounded wheel joint speed | 25–35 rad/s for most of stance | §1.2 evaluator band |
| Loaded stance mid-point | −0.05 … +0.03 m about the hip; touchdown ≤ +0.08 m | §1.4 |
| Velocity budget | thigh ≥ 50 % of v_x; knee ≤ 6 % | §1.11 |
| Swing knee tuck | present (knee flexes ≥ 0.4 rad in swing) | §1.7 |
| Load distribution | front/rear shift ±13 % at ±7 cm COM; equal **headroom**, not equal impulse | §1.1 |
| Stride regularity | period CV ≤ 10 % | |
| Track | ≥ 0.36 m (ground plane) | §6 |

**Checkpoint selection (scorecard):**
1. **Gates:** the ranked-gate suite (§11.2) at 100 %.
2. **Primary:** M1 max vx (§1.12), unloaded and with 10 kg weighted 0.6 / 0.4, **with no loss on M2–M4** beyond the noise floor.
3. **Tie-breakers:** time to 95 %, CoT, joint headroom, slip.

---

## 6. Leg separation and inflated safety margins (revised)

### 6.1 Goals

No narrowing of the front or rear pair in the ground plane; no self-collision anywhere (every pair the evaluator checks, including **intra-leg non-adjacent pairs**); fall prevention; strictly virtual.

### 6.2 S1 `pair_track_band`

- **Measured quantity:** the horizontal (levelled heading frame) lateral distance between the **wheel-centre projections**, defined at all times including flight (the audit found contact points undefined in flight), for the front pair and the rear pair.
- **Band:**
  - lower bound w_lo 0.34 m + δ_w 0.02 m (effective 0.36 m);
  - upper bound w_hi 0.46 m;
  - standing track 0.395 m, inside the band.
- **Cost:** Σ (10·e + 200·e²).
- **Relaxed** under |vy| > 0.5 m/s commands (sidestepping to ±1.5 m/s is scored) and for 0.5 s after a push (wide recovery steps).
- **Never relaxed by forward speed.**

### 6.3 S2 `inflated_self_clearance`

- **Pair list** is generated at start-up from the official MJCF's own collision filter: every robot geom pair MuJoCo would collide (not parent–child, contype/conaffinity as in the MJCF). That includes leg–leg, leg–trunk and intra-leg non-adjacent pairs (wheel–own hip, wheel–own thigh, calf–own hip). This is the same set as the evaluator's `SelfContactProbe`.
- **Distances:** conservative capsules, validated against `mj_geomDistance`.
- **Per-pair reference clearance.**
  - At start-up, compute each pair's clearance d_ref over the default stance, every evaluator pose-sweep posture, and a library of feasible swing-tuck postures.
  - The barrier for that pair starts at d_on = min(b + 2δ_s, 0.8·d_ref), so **the penalty is exactly zero at the default stance and at every pose-sweep posture.**
  - Example: the default front thigh–trunk clearance is only 4.16 cm, and the earlier design would have penalised it permanently and pushed the hips off default.
- **Inflation and look-ahead:**
  - inflation δ_s 0.02 m per primitive;
  - look-ahead d_pred = d − 2δ_s + min(ḋ, 0)·0.04 s;
  - barrier band b 0.05 m;
  - weight −4;
  - a virtual-contact event (d − 2δ_s ≤ 0 below d_on) costs −1. Penalty only by default (D5).

### 6.4 S3 fall prevention

- The lower track bound with δ_w.
- J9 tilt safety.
- Optional ground clearance for non-wheel geoms (D9).

### 6.5 Validation

- Distances conservative against `mj_geomDistance` on the untouched MJCF.
- Mirror symmetry.
- Zero penalty at the default and pose-sweep postures.
- No missed crossings at 5 ms.
- **Zero `SelfContactProbe` contacts across the ranked-gate suite.**

---

## 7. Command space and evaluator alignment (new)

- **Training command box** (B's TwoFold generator with A's lanes):
  - **vx −2 … cap**, with the cap growing to **≥ 9 m/s** (above achievable, so the top end keeps pushing) under a 12–14 % gate (K23);
  - **vy ±1.5**; **wz ±2** at low speed and **±1 at 5–7 m/s**.
  - Lanes: 20 % instant launch; 15 % jumps; 8 % stick release; 10 % turn/lateral; skate lane.
- **Pose commands:** the full evaluator range at rest (§4.8).
- **`deploy.yaml`:** `twist_command` written from the trained ranges at every checkpoint (B's runner), never the starting box (X30). Actuator values are checked by R0.5.
- **Command clamp in `final.pt` (D23 resolved: the trained curriculum cap).**
  - Stateless clamp applied to the incoming command slots of all 6 history frames, before the heading wrapper:
    - vx → [−2.0, cap_x];
    - vy → [−1.5, 1.5];
    - wz → [−2.0, 2.0], with the speed-dependent yaw cap used in training.
  - cap_x is the curriculum's final forward cap, read from the checkpoint's saved curriculum state (`_xt_speed_*`) at export, not typed by hand.
  - The same ranges are written to `deploy.yaml` `twist_command`, so the clamp, the contract and training agree.
  - The cap grows to ≥ 9 m/s in training, so the clamp normally sits above anything the hidden eval commands. If the eval asks more, the policy sees its highest trained command.
- **Command jitter (D21 resolved: everywhere, with a centre deadband).**
  - On every episode and every axis: ±0.05 m/s (vx, vy) and ±0.05 rad/s (wz), plus ±2 % of the command value, resampled each step with light smoothing (stick noise is not white).
  - A stick inside the deadband (|cmd| < 0.05) outputs exactly 0, as a real radio does, so the zero-command stance and the dash start stay clean.
  - Jitter is applied *before* the clamp and the wrapper in training, matching the deployed order.
- **Spawn:** mirror the evaluator (init z 0.45, back-filled history, command live at t = 0).

---

## 8. Baseline domain randomisation (revised; PS robustness, speed first)

### 8.1 Principles

1. **Environment only** (R0.7).
2. **PS core plus thin tails** (80/20).
3. **Speed design first, DR second.**
4. **One factor at a time, with a speed-cost budget:**
   - **≤ 0.15 m/s per factor and ≤ 0.5 m/s total** (official-protocol max vx, unloaded);
   - B measured about 0.4 m/s per *bundle*, so the budget is tight on purpose.
   - A factor over budget is reshaped, never silently dropped.
5. **Speed gates ignore tail and hard episodes.**
6. **Unloaded share 25 %.**
7. **Physics realism (rolling drag) is not robustness DR.** It is on from DR-0.

### 8.2 The baseline table

| Factor | PS | A | B | **Baseline** | Mechanism |
|---|---|---|---|---|---|
| **Rolling drag (evaluator realism)** | — | none | none (grass drag only on sub1) | from DR-0: per grounded wheel, a backward force c·F_z with c calibrated so the legs-locked rolling curve matches the evaluator (≈ 0.116 nominal; DR ±20 %) | **External force** on the wheel bodies, proportional to wheel load (as B's sub1 `rolling_drag_force`). No robot or contact value is edited (**D17**; alternative: explicit wheel–terrain pairs copying MJCF values, which replaces `FULL_COLLISION` in training) |
| **Payload mass** | ≥ 10 kg | 0–12 kg trunk pseudo-inertia, fixed 25 % unloaded subset, 4–6 s re-draw | −1.1 … +13.3 kg actual, 10 % unloaded | 25 % 0 kg; 75 % U(0, 12); **per episode** | **Payload child body on `base`**, as the evaluator does it, added via `spec_fn` (no joint, so nq/nv unchanged). mjlab 1.5.3 `dr.pseudo_inertia` / `body_mass` / `body_pos` applied to *that* body only. Trunk untouched (D15; feasibility confirmed in principle by the audit) |
| **Payload COM** | whole-robot ±7 cm x, y; +14 cm z | trunk ±12.8 / +25.5 cm | trunk ±7 / +14 | Payload body box **centred on the robot COM (x ≈ −0.031 m)**: x, y ∈ ±0.23 m; z ∈ 0.06 … 0.38 m above the base. At 10 kg the whole-robot COM rises +4.4 … +14.2 cm (a crate resting on the trunk already gives about +5.9 cm), with ±7 cm x/y. Tail: 20 % at the corners | Child-body pose per env |
| **Push** | 250 N lateral, 0.1 s | velocity kicks (starter) | 150–300 N force at ρ = 1, 0.08–0.12 s, every 4–8 s, 70 % lateral | Core 150–275 N, tail to 325 N; 0.08–0.12 s; every 4–8 s; 70 % lateral ±30°; applied at the payload-aware whole-robot COM height + U(0, 0.1) m | External wrench |
| **Friction** | unknown | 0.2–1.25 (wheel geom, startup) | 0.3–1.2 → 0.15–1.25 (wheel geom, reset) | Core μ U(0.35, 1.25); tail 15 % U(0.2, 0.35); ≤ 1.25 | **D16**. Option (a): explicit wheel–terrain contact pairs (an explicit pair **replaces** the dynamic contact, so no `<exclude>` is needed) that **copy `FULL_COLLISION`'s condim 3, solref and solimp exactly**, with only μ randomised via mjlab `dr.pair_friction`; cross-entity feasibility to verify in S0. Option (b): the starter's wheel-geom `foot_friction` (edits a robot value). Option (c): none |
| **Terrain** | flat and uneven, ≈ 10 cm obstacles | 35/45/20 | 25/30/10+10/15/10 | Flat 35 / rough ≤ 10 cm 30 / discrete 2–10 cm 20 / slopes ≤ 10° 10 / **stairs 5 % (8–12 cm rise, approached at ≤ 2 m/s commands and from all headings; goal: never fall, climbing optional)**; border ≥ 150 m | Terrain generator. Stairs added because B's submission fell on evaluator stairs (X26). Throughput impact is measured (B run 15 halved it at a larger share) — D26 |
| **Sensors** | real IMU, encoders | defaults + encoder bias + gyro bias ±0.01 | defaults (sub1: gyro ±0.05) | **Gyro: realistic IMU model (D24 resolved)**, per axis — see the model below. **Other terms:** xTerra defaults for gravity (±0.05), joint position (±0.01), joint velocity (±0.5); encoder bias ±0.015 rad (per run) | Observation corruption of the actor's `base_ang_vel` term (the critic keeps true values); applied in mjlab's order: compute → corruption → clip → scale → history |
| **Latency** | real motors | official delayed config | same | Official `*_DELAYED_CFG` (1–4 substeps). The evaluator has none | Official configuration |
| **Commands** | radio stick, standing start | ramps, launches | ramps, leash, dash | §7; **jitter on every episode with a centre deadband** (D21) | Command generator |
| **Spawn** | standing | ±0.5 m, random yaw | similar | Evaluator-mirrored (§7) + random yaw | Reset |
| Robot masses, gains, strength, damping, contact parameters | — | not randomised | randomised **only** in `_ps_dr.py` evals (forbidden) | **Never** | R0.2 |
| Grass drag (beyond rolling drag), soft ground | — | — | sub1 | Not in the baseline | X22; budget |

**Gyro model (D24, realistic IMU):**

```
ω_meas = (1 + s) · R(ε) · ω_true + b + b_rw(t) + n(t),   then a first-order low-pass with time constant τ_f
```

| Parameter | Distribution | Drawn |
|---|---|---|
| s (scale factor) | U(±2 %) | per episode |
| ε (axis misalignment) | U(±1°) | per episode |
| b (constant bias, as A) | U(±0.01 rad/s) | per episode |
| b_rw (bias drift; Gauss–Markov, τ ≈ 60 s) | σ_drift ≈ 0.002 rad/s/√s | evolves within the episode |
| n (white noise) | N(0, σ²), σ = 0.02 + k·\|impact acceleration\| rad/s | each step; vibration and impacts at speed raise it; k calibrated so σ ≈ 0.05 at top-speed landings |
| τ_f (onboard filter) | U(0, 5 ms) | per episode |
| Tail | xTerra's uniform ±0.2 rad/s white noise | 10 % of episodes |

- The heading wrapper integrates this signal, so bias and drift — not white noise — set its heading error. They are what the wrapper's standstill bias estimate (§5.3) must absorb.
- **No real IMU data is available** (O4). The parameters are datasheet-class for a consumer MEMS gyro, with deliberate margin:
  - white noise is about 10× typical noise density;
  - bias ±0.01 rad/s ≈ 0.6 °/s, above typical post-calibration offsets;
  - plus the 10 % xTerra-default tail.
- Robustness to a mis-modelled IMU is checked instead of assumed: the S5 sensor ablation sweeps σ ×0.5 / ×2 and bias ×2. The ranked-gate suite must pass and wrapper drift must stay within its §5.3 gate at the ×2 settings.

### 8.3 Schedule

1. **DR-0:** speed design. Rolling drag on; centred payload body 0–10 kg; friction core; flat + rough; no pushes. **Command jitter (with deadband) and the gyro core model on from DR-0**: they are realism, cheap, and needed by the heading wrapper.
2. **DR-1 … DR-6:** one factor per step:
   1. payload COM box;
   2. pushes;
   3. friction tail;
   4. obstacles, slopes and stairs;
   5. gyro tail (xTerra ±0.2) plus encoder bias;
   6. wrapper-in-the-loop share raised to its full 40 % (if staged).
   - **≥ 1,500 iterations each** (X29).
   - Each factor's range ramps through ρ, interlocked with the speed cap (A's one-ramp interlock).
3. **After each step:** run the ranked-gate suite and the official-protocol max vx (≥ 3 seeds or paired multi-command evaluation); accept only within budget.

---

## 9. Terms retired or changed

| Term | Action | Reason |
|---|---|---|
| `thigh_stroke` (B) | never port | X1 |
| `stance_leg_push` (B) | remove | X2 |
| `coordinated_stroke` (A, B) | becomes J1 (force-weighted, no-slip, heading frame, no vertical discount) | X3, audit |
| `stride_air_time` at speed; `diagonal_stroke` | zero above 3.6 m/s; replace with C1-XOR (ablation) | X4 |
| `leg_utility_swing`, `neighbor_swing` | below 3 m/s only | X5 |
| `touchdown_slip` (B) | J5 (force-weighted, stronger) | |
| `landing_window`, `stance_balance` | never | X6 |
| `stance_width` (A, B) | S1 | X10, X13 |
| `self_collision_proximity`, `wheel_clearance` (A) | S2 (model-filter pairs, per-pair reference) | X11, X12 |
| `self_collision_count`, `self_contact`, `conaffinity` flip | never | X9 |
| `base_height` world-z point target | J8: terrain-relative at rest; at speed only via the S3 ablation | X17 |
| Earlier J3 "negative work" | J3 antagonism-only | audit |
| Earlier J7 (PD-demand headroom) | J7 realised-torque, off by default | audit |
| Earlier C2 `lr_sweep_balance` | deleted; heading and yaw terms (§5.3) | audit |
| Earlier C3 flight cap | C3 landing impact (ablation) | §1.7 |
| 70° fall termination | J9 at 0.9 rad | X27 |
| Trunk pseudo-inertia payload; velocity pushes; mid-episode re-draw | payload child body; force pushes; per episode | X18–X20 |

---

## 10. Smoothness, exploration and the reward-budget check

- **Smoothness:** leg action rate and smoothness at full price below 4 m/s, 40 % at ≥ 5.5 m/s; wheel smoothness at full price.
- **Exploration:** noise cap 2.0; entropy 0.0012–0.0025; leg and wheel std monitored separately.
- **Budget check before every launch:**
  - forced 4, 6 and 7 m/s rollouts on the A and B baselines;
  - tabulate **every** term, including leg action rate and smoothness, which scale with the square of the target lead and may outweigh J1;
  - new terms ≤ about 30 % of the positive speed terms on compliant states;
  - no new term may be the largest;
  - J5 must make skidding net-negative;
  - S2 = 0 at the default and pose postures.

---

## 11. Measurement: the probe (S0) and the ranked-gate suite

### 11.1 Probe

Run in **evaluator physics on the official MJCF** (mirrored in mjlab to quantify the gap). Flat ground, no payload and 10 kg; official-protocol commands at 4–10 m/s; plus a 250 N push at speed (`--push-start-s ≥ 4`, duration ≥ 8).

- **Per joint:** p50/p95 |q̇| as % of no-load; % of time on the torque–speed limit; RMS and p95 torque; power shares; % of time near a stop.
- **Per leg, in stance:** duty; stroke placement; sweep; thigh/knee contributions; antagonism fraction; hub v_z; wheel joint ω histogram; slip; F_z.
- **Swing:** knee tuck amplitude; return time.
- **Velocity decomposition:** the corrected identity of §1.11.
- **Posture:** terrain-relative base height and stance knee angle against speed and payload; zero-command stance error and creep.
- **Between legs:** phases; gait family; stride frequency and CV; flight; heading drift per 10 m.
- **Separation:** track p5/p50/p95; per-pair clearance p1; `SelfContactProbe` contacts with pair identities.
- **Outcome:** official-protocol max vx; time to 95 %; CoT; both fall definitions; mjlab-vs-evaluator gap, with the rolling-drag share isolated (rerun the probe with and without the drag model in mjlab).
- **Noise floor:** seed-to-seed and spawn-yaw variance of max vx. This sets the minimum detectable effect for every keep/drop rule.

**Hypotheses:**

| Hypothesis | Probe prediction |
|---|---|
| H1 — placement ahead of the hip causes antagonism | Front touchdown at about +0.15–0.20 m; antagonism > 50 % |
| H2 — the vertical discount loads the knee | Low hub v_z with high knee rates |
| H3 — duty is swing-limited | Duty ≈ 0.14–0.24 at top speed; return time near the §1.7 bound |
| H4 — grounded wheels sit outside the evaluator thrust band | Stance ω ≥ 37 rad/s for a large share |
| H6 / H7 — narrowing at speed, and its hip-torque trade | Track and hip torque against speed |
| H8 — which pairs touch | Contact-pair identities |
| H9 — A's 0.51 m stance sits at the knee soft limit | Knee p05 ≈ −0.92 and rough-ground falls |
| H10 — the knee carries sweep today | Knee share > 6 % |
| **H11 — rolling drag explains most of the mjlab–evaluator gap** | Gap shrinks when drag is modelled |
| User's observation | A knee-heavy vs B thigh-heavier: confirmed or corrected |

### 11.2 Ranked-gate suite (a superset of the official battery; no physics changes)

Run on evaluator rollouts with `SelfContactProbe` attached and **both** fall definitions (64°/5 %, 57°/0.2 s):

1. Flat: vx −2 … 10 (official protocol); vy ±1.5; wz ±2; pose sweeps (height −0.30 … +0.05, pitch ±0.3, roll ±0.2).
2. Terrain `all` (flat, uneven 6 cm, **stairs 8 cm and 12 cm**) at the official terrain commands, auto-yawed, so the robot also meets stairs backwards and sideways.
3. Payload 10 kg at `--payload-com-z` 0.10 and 0.38 (+14 cm), using the official flag. x/y offsets via a local copy of the evaluator's own `load_model` that only moves the payload child body — no robot physics change.
4. 250 N × 0.1 s lateral pushes at 0, 3 and 6 m/s (official push flags).
5. Robustness variants: spawn yaw ×4, spawn z ±1 cm, commands ±0.25 around each battery value.
6. Friction 0.35 / 0.6 / 1.0 via the D16 wheel–terrain pair mechanism, applied to a local copy of the evaluator scene. The pairs copy the MJCF wheel contact's own condim, solref and solimp; only μ changes; robot files are untouched.
7. **Heading:** 20 s straight runs at 3 / 5 / 7 m/s, unloaded and with the PS worst-case payload, wrapper on and off. Gates per §5.3.
8. **Clamp:** commands above cap_x (cap + 1, + 3 m/s) must behave exactly as a command at cap_x: 0 falls and identical speed.
9. **Jitter:** the full battery repeated with D21 jitter on the command stream: 0 falls and 0 self-contacts.

**Pass:** 0 falls and 0 self-contacts in every run.

---

## 12. Staged experiments (revised)

Rules:
- one change per run;
- **≥ 3 seeds, or paired multi-command evaluation, for every keep/drop decision**, with effects compared against the S0 noise floor;
- **gait-changing terms get ≥ 1,500 iterations**;
- 4,096 environments at 50 Hz (D3);
- judged on the official protocol and the ranked-gate suite;
- each run's code state is recorded. **The user commits; Claude supplies the exact git commands and never runs them** (D14).

| Stage | What | Pass gate |
|---|---|---|
| **S0 (blocker)** | R0.5 guard. Probe on A and B in evaluator physics. Noise floor. **Mjlab–evaluator gap decomposition** (rolling drag, impratio, timestep, delay). Feasibility of the payload child body, the drag force and D16 pairs in mjlab. Reward-budget check | Reproduces B's 5.78 ± 0.1; H1–H11 settled; drag model calibrated so mjlab legs-locked rolling matches the evaluator within 0.05 m/s; mechanisms verified or decisions escalated |
| **S1** | Unit tests: sign, gating, magnitude, mirror. S2 per-pair references (zero at default and pose postures). Distances against `mj_geomDistance`. J1 force/slip weighting. J9 termination | All pass |
| **S2 — ceiling probe** | **Unconstrained:** speed terms (J1, J2, `speed_beyond_rolling`, COM progress) + J4 + J9 + S2 + rolling drag + evaluator-mirrored spawn and instant launches. No gait priors, no height band, no J3/J7/C1/C3. Flat, no payload, straight commands to ≥ 9 m/s. 50 Hz, 6 frames (D3, D4). Built on B's TwoFold generator (D1), from scratch (D2) | Establishes the achievable official-protocol max vx and the emergent gait family; ranked-gate items 1–2 pass at 0 self-contacts |
| **S3 — ablation ladder** (from the S2 checkpoint, one at a time, ≥ 1,500 iterations, ≥ 3 seeds) | (1) J3 antagonism; (2) J5 strength; (3) S1; (4) J8 at-speed band (centre 0.44 / 0.455 / 0.47); (5) heading terms (§5.3); (6) C1-XOR; (7) C3 landing impact; (8) J7; (9) swing-tuck clearance (J6). Plus the S1/S2 separation sweeps | Keep a term only if max vx doesn't fall beyond the noise floor **or** it is required for a ranked gate (S1, S2, J9, J8-at-rest, heading). Safety terms may cost ≤ 0.2 m/s |
| **S4** | Weight sweeps of the survivors; command space (§7) and turn lane widened | Scorecard (§5.6) |
| **S5** | Baseline DR (§8.3): DR-1 … DR-6 | Each factor within budget; the ranked-gate suite stays at 100 % |
| **S6** | Hand-off (full curriculum, report) | out of scope |

**Acceptance (official protocol, current model):**
- **Ranked-gate suite: 100 %** (0 falls under both definitions, 0 self-contacts), before and after DR.
- **Max vx unloaded:**
  - **≥ 6.5 m/s** minimum (above every ranked team but the leader);
  - **≥ 7.0** goal;
  - **≥ 8.5** stretch.
  - After full DR: ≥ 6.4 minimum.
- **With 10 kg:** ≥ 5.8 m/s (B measured 5.36; about 0.056 m/s per kg).
- **Joints and posture:** §1.11 budget; J4 targets; zero-command stance error < 5 mm, creep < 5 cm in 8 s.
- **Gait:** §5.6 targets reported; heading drift ≤ 1 m per 10 m, unloaded, with no steering.

---

## 13. Risk register

| Risk | Signal | Mitigation |
|---|---|---|
| Gains only in mjlab | Gap persists after the drag model | S0 gap decomposition; evaluator-only gates |
| Drag model mis-calibrated | Legs-locked curves differ | Calibrate in S0; DR ±20 % |
| J1 exploited by light or skidding contact | High J1 with high slip | Force and slip weighting; J5 budget rule |
| J3 too broad | Landing or push recovery suffers | Antagonism-only with exclusions |
| Gait priors cap speed | Lower max vx with C1/C3 | Ablation only (X28) |
| Swing inertia caps stride | Duty and frequency stuck at the §1.7 bound | Allow and verify the knee tuck; S2 tuck library |
| S2 penalises legitimate postures | Non-zero S2 at default or pose | Per-pair references (§6.3) |
| S2 misses a pair | `SelfContactProbe` > 0 | Pairs from the model filter; validation |
| S1 hurts sidestepping or push recovery | vy tracking or push-fall regressions | Relaxations (§6.2) |
| Tilt termination too strict | Falls in training rise and speed drops | Tune 0.85–1.0 rad, keeping < 57° |
| Stairs share hurts throughput or speed | it/s down, speed cost | 5 % at low commands; D26 |
| Out-of-range hidden commands | Behaviour above the trained cap | Train to ≥ 9; clamp at cap_x (D23); gate item 8 |
| **The hidden eval runs `final.pt` in a way that breaks wrapper state** (stateful use is accepted, O1, but call order and resets are unknown) | Drift or odd yaw in a fresh rollout | Wrapper resets on the back-filled first frame, on batch-size or device change, on turns and at standstill (A's logic). Test with sequential rollouts in one loaded `final.pt`, as the official evaluator loads it once. The bare actor still holds a line through H1–H3 and the 60 % raw-zero-yaw lane |
| **The wrapper's standstill bias estimate is wrong** (e.g. a moving start) | Heading error right after the launch | Estimate only while the command is zero and joint velocities are near zero for ≥ 0.5 s; fall back to zero bias otherwise |
| **H3 cross-track fights commanded sidesteps** | vy tracking regressions | Off whenever \|vy\| > 0.05 or \|wz\| > 0.05; the line re-anchors when the command straightens |
| **The gyro model is too harsh or too mild** (no real IMU data, O4) | Speed tax in DR ablation, or wrapper drift | The S5 sensor sweep (σ ×0.5 / ×2, bias ×2) must pass the gates; the 10 % tail keeps the default as margin |
| **The hidden "max vx" uses a different window** (O3) | Leaderboard differs from M1 | Score and gate on the M1–M4 family (§1.12) |
| Payload body / pair features infeasible in mjlab | S0 fails | Escalate D15/D16, no silent fallback |
| DR over budget | Cumulative cost > 0.5 m/s | Reshape factors |
| Noise mistaken for an effect | Seed variance ≥ effect | ≥ 3 seeds; noise floor |
| Physical-parameter drift | Hash mismatch | R0.5 |

---

## 14. Decisions (resolved by the user, 2026-11-14)

"Okay" answers adopted the recommendation. These are binding for implementation.

| # | Decision | Resolution | Where applied |
|---|---|---|---|
| **D1** | Base implementation | **B's TwoFold** command generator and curriculum, plus A's mirror augmentation, lanes and heading terms. Neither team's `conaffinity` change nor B's 7.312 kg payload maths is ported | §7, §12 |
| **D2** | Start point | **From scratch** | §12 S2 |
| **D3** | Policy rate | **50 Hz** (decimation 4) | §0.2 |
| **D4** | History | **6 frames** (360-d) | §0.2 |
| **D5** | Virtual self-collision | **Penalty only** (no termination) | §6.3 |
| **D6** | Separation numbers | **w_lo 0.34, δ_w 0.02 (effective 0.36), w_hi 0.46, δ_s 0.02, T_look 0.04 s**; refined only by the S3 sweep | §6 |
| **D7** | S1 relaxations | **Relax under \|vy\| > 0.5 and for 0.5 s after a push** | §6.2 |
| **D8** | J7 headroom | **Off; ablation only** | §4.7 |
| **D9** | J6 swing clearance and non-wheel ground clearance | **Off unless S0 links them to falls** | §4.6, §6.4 |
| **D10** | Payload-COM interpretation | **Whole robot** (±7 cm x/y, +14 cm z) | §8.2 |
| **D11** | Low-speed stepping incentive | **Allowed**: `stride_air_time` kept below 3 m/s, zero above 3.6 m/s | §9 |
| **D12** | Mjlab–evaluator gap | **S0 blocker study** (diagnostics only) | §11.1, §12 S0 |
| **D13** | Targets | **Ranked; max vx ≥ 6.5 minimum / 7.0 goal / 8.5 stretch; ≥ 6.4 after DR; ≥ 5.8 with 10 kg** | §12 |
| **D14** | Git | **Claude runs no git commands at all** (including read-only). It gives the user the exact command to run. The R0.5 guard uses file hashes, not git | §0.1, §12 |
| **D15** | Payload | **Child body on `base`** (evaluator-style); trunk untouched | §8.2 |
| **D16** | Friction DR | **Explicit wheel–terrain contact pairs copying `FULL_COLLISION`'s condim, solref and solimp exactly; only μ randomised.** Feasibility verified in S0; if infeasible, escalate to the user (no silent fallback) | §8.2, §11.2 |
| **D17** | Rolling-drag realism | **External drag force ∝ wheel load, calibrated to the evaluator** (no robot or contact value changed) | §1.2, §8.2 |
| **D18** | Payload re-draw | **Per episode** | §8.2 |
| **D19** | At-speed stance-height band | **Test** in S3 (centres 0.44 / 0.455 / 0.47) | §4.8, §12 S3 |
| **D20** | DR tails and budget | **20 % tails; ≤ 0.15 m/s per factor; ≤ 0.5 m/s total** | §8.1 |
| **D21** | Command jitter | **Everywhere, every episode, with a centre deadband** (±0.05 + 2 % of the command; \|cmd\| < 0.05 → exactly 0); on from DR-0. No observation delay; no grass drag | §7, §8 |
| **D22** | Tilt termination | **0.9 rad (52°)** plus penalty above 0.6 rad | §4.9 |
| **D23** | Command clamp in `final.pt` | **Clamp at the trained curriculum cap** (vx ≤ cap_x from the checkpoint's curriculum state; vy ±1.5; wz ±2 with the speed-dependent cap); the same ranges go into `deploy.yaml` | §7, §11.2 item 8 |
| **D24** | Gyro noise | **Realistic IMU model**: scale ±2 %, misalignment ±1°, per-episode bias ±0.01 rad/s, Gauss–Markov drift, vibration-dependent white noise σ 0.02 + k·\|impact\|, 0–5 ms low-pass; xTerra's ±0.2 uniform as a 10 % tail. No real IMU data (O4): datasheet-class with margin, plus the S5 robustness sweep | §8.2 |
| **D25** | Pose commands | **Tracked at rest**, fall- and contact-free across the evaluator's sweeps | §4.8, §6.3 |
| **D26** | Stairs | **5 % stair tiles (8–12 cm) at ≤ 2 m/s commands**, approached from all headings | §8.2 |
| **D27** | Heading hold | **A's wrapper in `final.pt`** (PI kp 0.5, ki 0.5, ±1 rad/s, A's resets, plus a standstill bias estimate), declared in `deploy.yaml`, emulated in 40 % of straight-lane training envs. **Training penalties H1 heading, H2 course (velocity direction, gated at ≥ 85 % of the command), H3 cross-track** | §5.3 |

**Organiser answers (received 2026-11-14):**

| # | Question | Answer | Consequence for the plan |
|---|---|---|---|
| O1 | Is a stateful `final.pt` (heading wrapper) accepted? | **Yes** | D27 wrapper ships in `final.pt`, declared in `deploy.yaml` |
| O2 | Does the hardware run the policy at 50 Hz? | **Yes, 50 Hz** | Confirms D3; all timing (`policy_dt` 0.02 in the wrapper, decimation 4) is fixed |
| O3 | How exactly is "max vx" measured? | **Unknown — part of the hidden eval** | The speed metric must be robust to the definition (§1.12 metric family) |
| O4 | Can xTerra share IMU data? | **No** | D24 parameters stay datasheet-class, with margin (§8.2); no refit is planned |

## Appendix A. How the derived numbers were computed

- **Sagittal geometry:** planar two-link leg (0.25 / 0.22088 m); constant-height sweep rates from the 2×2 Jacobian; arc heave L − √(L² − x²).
- **Body-speed levers:** contact-point Jacobian `mj_jac` in MuJoCo 3.10 on the untouched MJCF (0.4405 thigh; 0.2415 / 0.279 knee; 0.4405 pitch).
- **Wheel force:** the official DC droop on the joint speed. Evaluator rolling drag ≈ 0.01·F_z / r per wheel. Legs-locked rolling measured in MuJoCo with the raw MJCF contact (3.07 m/s) against training-style contact (3.43 m/s).
- **Swing return:** leg pitch inertia from MuJoCo (0.168–0.175 kg·m² with the knee held, 0.092 tucked); an LP minimum-time profile inside the DC envelope (optimistic).
- **Lateral:** static tip g·s/h (wheel-centre pivot, conservative; outer-tread pivot ≈ 14 % higher); tip energy m·g·(√(h² + s²) − h); push energy from 25 N·s; hip lever track/2 − 0.0535 with ×1.5 peak.
- **Stance height:** hub under the hip at H = h_b − 0.086; knee torque from the Jacobian transpose with 20 N thrust; COM from official masses and inertial positions.
- **Payload:** whole-robot COM shift = m_p·d / (M + m_p), relative to the robot COM at x −0.031, z 0.354.
- **Scripts:** this session's scratchpad (`leg_kin.py`, `stance_stab.py`, `com_height.py`) and the auditor's `verify_physics/` (MuJoCo, read-only). None modified any repository file.

## Appendix B. Evidence index

| Claim | Where |
|---|---|
| Calf 102–127 %, thigh 39–70 %, wheel 89–95 % at 6 m/s | B guide §9 "Why run 8" (`:560-566`) |
| Front knee opposes the thigh 57–74 % (54–72 % after run 10) | B guide `:627`, `:641` |
| Wheel gate, σ, gearbox, 35–39 rad/s | B guide §9 run 12 (`:688-691`) |
| 53 % no wheel down at 7 m/s | B guide `:725` |
| Landing about 20 cm ahead (23.1 after run 21) | B guide `:1015`; sub1 cfg `:548` |
| Speed-only about 6.0 m/s (5.96 in the evaluator) | B guide `:788`, `:801` |
| A v2 track 0.40 → 0.15 m, front–rear gap 0.52 → 0.09, FL/RL contacts 59 steps, calf 103 % | A handoff `:188-190`; A plan `:879` |
| A heights 0.494 at 0.5, 0.509–0.512 at 1–5, 0.500 / 0.504 at 6 / 7, 0.453 at 0; rolling at 1–2.5 m/s | A plan `:480-490`, `:271-276` |
| A `joint_pos_penalty` relaxed 80 % over 0.5–1.5 m/s | A `sprint_v3_env_cfg.py:168-177` |
| `base_height` uses world z | `phase1_env_cfg.py:215`, `:398` |
| Leaderboard: leader 8.43 m/s ranked; team 8914 6.01 fell, unranked | `README.md:27`, `:52` |
| B fell 2/17 on evaluator stairs | B `submission/MODEL_CARD.md` |
| "Keep decimation at 2 or 4. We use 2." | `README.md:344` |
| Evaluator fall rules | `eval_policy_dhav1w.py:683-685`; `_analytics.py:917-936` |
| Self-contact detection only in `sim2sim` | `_contacts.py:116-205`; `sim2sim_mujoco_dhav1w.py` |
| Official battery (flat, terrain, stairs 8 cm, pose sweeps) | `eval_hs_dhav1w.sh:50-79`; `eval_policy_dhav1w.py:1114` |
| Evaluator wheel contact condim 6, μ 0.8/0.02/0.01, impratio 100, 0.5 ms RK4; training impratio 10 | `dhav1w.xml:24`, `:129`; `env_cfgs.py:109` |
| Explicit pairs replace dynamic contacts; mjlab `dr.pair_friction`, `body_*`, `pseudo_inertia` | Audit (MuJoCo 3.10, mujoco_warp `io.py:616`; mjlab 1.5.3 `envs/mdp/dr/`) |
| B `_ps_dr.py`: Kp/Kd ±20/25 %, effort and damping ±15 %, mass and inertia ±5/8 %, noise 4–20× | `_ps_dr.py:628-674`, `:755-756`, `:807-817` |
| Payload ≈ 0.056 m/s per kg; battery sag ≈ 0.33 m/s per 5 % | B guide `:1014`, `:1016` |
| Speed-gate tolerance 20 % → 12–14 %; turn lane 20 % → 10 % | B guide runs 10b and 7 |
| `deploy.yaml` `twist_command` written at runner construction | `mjlab_writer.py:277-284`; starter `runner.py:76-88` |

## Appendix C. Verification log (independent audit, 2026-11-14)

Three independent reviewers, given no access to the plan's reasoning, re-derived the physics in MuJoCo, fact-checked every A/B claim against code and docs, and red-teamed the plan against the PS, README and evaluator.

| # | Finding | Severity | Resolution in rev 4 |
|---|---|---|---|
| 1 | Evaluator wheel contact has rolling friction (condim 6, 0.01): about −10 % rolling speed; zero-thrust about 37 rad/s, not 40 | Critical | §1.2 both tables; J2 ω_0 37; D17 drag model; S0 gap study |
| 2 | Leaderboard leader 8.43 m/s; the "7–7.5 ceiling" was not a ceiling | Critical | §1.8 targets; S2 ceiling probe; gait priors demoted |
| 3 | Swing-return inertia makes 4.5–5.5 Hz at duty 0.25–0.35 infeasible; flight is inherent | Critical | §1.7; §5.6 re-derived; flight cap replaced |
| 4 | Velocity identity wrong (thigh body lever H + r = 0.44, knee 0.24/0.28, pitch sign) | High | §1.3, §1.11 |
| 5 | Stairs, pose sweeps, vy ±1.5, wz ±2, vx −2 are scored; B unranked from stair falls | Critical | §1.12; §7; §8 stairs; §11.2 suite |
| 6 | Evaluator falls at 57°/0.2 s or 64°/5 %; training used 70° | High | J9 |
| 7 | S2 would penalise the default stance (thigh–trunk 4.16 cm); intra-leg pairs missing | High | §6.3 per-pair references, model-filter pairs |
| 8 | Height evidence misread (A at 0.509 m while rolling at 1 m/s; B unmeasured; world-z height) | High | §1.10; J8 made a hypothesis with terrain-relative height |
| 9 | Reward loopholes (J1 light or skid contact; J3 taxes landing; J7 taxes PD lead; C1 pays rolling and pronking; C2 not yaw-neutral with an offset COM; C3 penalises feasible gaits; S1 undefined in flight) | High | §4, §5, §6 rewritten; C2 deleted |
| 10 | D16 premise wrong (pairs replace dynamic contacts; must copy `FULL_COLLISION` condim and solimp) | Medium | D16 rewritten |
| 11 | Asset hash 0856d00 (5b0f48b is the parent folder) | Medium | R0.5 |
| 12 | `_ps_dr.py` also randomises effort and damping | Low | R0.4 |
| 13 | Payload box not centred on the COM; z lower bound already +4.4 cm; load split ±13 % (wheelbase 0.537 m) | Medium | §8.2, §5.6 |
| 14 | Hip-torque table used an unstated ×2; tip thresholds conservative | Low | §1.9 |
| 15 | Over-attributions (K3, K6, K10, X23, stand_still 15, "900 iterations") | Low | §2 corrected |
| 16 | Missed lessons: drift and heading, gate tolerance, turn-lane share, resume vs warm-start, payload cost per kg, gyro noise, 15 cm wedging, standing under payload | Medium | K23–K27, §2.3, §5.3 |
| 17 | `deploy.yaml` `twist_command` stale; out-of-range hidden commands | Medium | §7, R0.5, D23 |
| 18 | Single-seed gates; 400-iteration ablations | High | §12 rules |
| 19 | DR budget of 0.4 m/s total unrealistic | Medium | ≤ 0.15 per factor, ≤ 0.5 total |
| 20 | Decimation 2 allowed by README; history length tunable | Medium | D3, D4 |
