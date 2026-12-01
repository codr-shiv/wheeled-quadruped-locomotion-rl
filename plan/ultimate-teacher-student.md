# Ultimate teacher-student plan for the xTerra PS (DHAV-Hy)

An end-to-end plan to train a teacher-student policy from scratch. It's built around the xTerra problem statement (PS), the doubt-session answers, and the README of the xTerra repo.

**What we are building:** a privileged **teacher** and a blind **student**, trained together in one PPO run with the **CTS** design (arXiv 2405.10830). At export only the student is kept. It ships as one TorchScript `final.pt` that maps the standard observation to the 16-d action.

**Contents**
1. The PS requirements this plan must meet
2. Hard rules from the PS, the doubt session and the README
3. Lessons from our own runs that this plan must not repeat
4. The papers
5. The architecture
6. The training environment
7. Rewards
8. The training algorithm, step by step
9. Training schedule, from scratch
10. What to change in the repo
11. What to watch during training
12. Evaluation gates before any submission
13. Submission checklist
14. Ablations for the technical report
15. Risks and fallbacks

---

## 1. The PS requirements this plan must meet

Every row below is a requirement from the PS or the doubt session. The right-hand columns show where this plan handles it and how we check it.

| # | Requirement (PS / doubt session) | How this plan meets it | How we check it |
|---|---|---|---|
| R1 | "The robot should achieve a very fast forward velocity (main criteria you will be judged on)" | A tracking-gated speed ladder up to 6 m/s and beyond; a leg-stroke gait above the 3.44 m/s wheel limit (§6.4, §7) | Sustained speed at the declared max: xTerra evaluator, and a 26 s run at 0.5 ms physics (§12) |
| R2 | "Scoring is heavily weighted toward peak/instantaneous velocity and Cost of Transport (COT)" | Speed reward, plus a mechanical-power (CoT) penalty that is eased only while the gait is being learned | Best 1 s and best 5 s speed; CoT = Σ\|τ·q̇\|·dt / (m·g·d) |
| R3 | "The robot will begin the 100m dash from a standing pose" | A dash-from-standing lane in the command sampler; zero-command stance = `default_joint_pos` | Time to reach 90% of top speed from standing; time over 100 m |
| R4 | "Velocity tracking for other low speed motions (lateral and yaw motion)" | Tracking rewards across the whole command box, with low-speed, reverse, lateral and yaw lanes (§6.4) | Tracking error per command band (the whole range, not the best point) |
| R5 | "The robot must be able to yaw comfortably even at its high speed forward velocity" | Combined vx + wz commands at speed; a yaw-at-speed lane | Yaw-rate tracking at vx ≥ 4 m/s |
| R6 | "The policy must not fall during operation and should handle minor disturbances" | Fall termination plus penalty; push curriculum; payload, COM and friction randomisation | 0 falls across the whole battery |
| R7 | "No self collisions" | Self-collision **simulated and terminated in training** (§3, lesson L3) | 0 self-contact steps in every evaluation run |
| R8 | "Able to carry a payload of at least 10 kgs"; hardware tests use 0 / 2 / 5 kg, "asymmetric or actively moving" | Payload −1 to +12 kg (teacher up to 15), COM ±7.5 cm x/y and up to +15 cm z, a swinging payload | 10 kg at COM +14 cm z, at top speed and at low speed |
| R9 | "The lateral push will be of 250N for 0.1 seconds" | Push curriculum up to 300 N for 0.1 s | 250 N × 0.1 s, both sides, standing and at speed |
| R10 | "Surface friction cannot be assumed"; rain moves the event onto "low-friction marble tiles" | Friction 0.2–1.2 (teacher 0.15–1.5) | Top speed and falls at friction 0.2, 0.4 and 1.0 |
| R11 | "Flat + uneven terrain, upto ~10 cm obstacles" | Flat terrain, rough terrain and a bump field up to ~10 cm. **No stairs:** the user confirmed there are no steps in the tests | xTerra terrain pass (uneven ground); bumps at 2 and 6 cm |
| R12 | "Measures for some sim to real transferability" | Actuator delay 0–20 ms (the hardware has latency, the sim doesn't), motor-strength sag, PD-gain variation, sensor noise, encoder bias | Eval at 0.5 / 5 / 10 ms physics; delay and noise probes |
| R13 | "The locomotion must be blind" | The student sees only joint states and the IMU. Privileged data goes to the **teacher encoder and the critic only** | Export check: `final.pt` takes the standard observation only |
| R14 | "Policy will run at 50Hz, outputting joint positions (16 dim)"; "16 action outputs, formulated as the difference from the robot's nominal stance" | 50 Hz, 16-d action, unchanged contract | `export_final.py --check` |
| R15 | "A single end-to-end policy… mode-switching mid-run is strictly prohibited" | One student network for every speed. The speed-banded rewards exist only in training | One `final.pt` |
| R16 | "Recurrent architectures like GRUs and Transformers are permitted" | The student encoder may be an MLP or a stateless LSTM/GRU over the frame window (§5.3) | TorchScript loads in xTerra's evaluator |
| R17 | "Onboard compute will be equivalent to a Raspberry Pi" | Student about 0.5–1 M parameters; no large Transformer | CPU inference time per step, measured |
| R18 | Actuator limits: wheel "14 Nm… 40 rad/s"; hip/thigh "40 Nm, 19 rad/s"; knee "80 Nm, 9 to 9.5 rad/s" | Never changed. The BLDC torque droop stays on | Read `dhav1w_constants.py` before every run |
| R19 | "Domain randomization fails at boundary extremes (e.g., commanding 70 rad/s when the physical wheel caps at 40 rad/s)" | Bounded wheel action, and **clipped last-action feedback** (§3, lesson L1) | Clipped-feedback probe (`tm_probe.py --set 5`) |
| R20 | Stability failures include "drifting at zero velocity or jumping in place" | A standing lane (10%) with a stance reward and a drift penalty | Base drift < 0.05 m/s at zero command over 10 s |
| R21 | "The hardware safety will trigger when the robot hits a 70 degree pitch or roll angle" | Training terminates on tilt; the evaluator counts a fall past 57° for 0.2 s (stricter) | Fall column in every evaluation |
| R22 | "Results should be reproducible via the repo… final.pt and the architecture of the policy being used in the runner files" | The CTS model lives in `xterra_loco/mjlab/rl/` and is committed together with the checkpoint | A clean-checkout evaluation (§13) |
| R23 | Technical report (10%): "findings, experimentations, ablations, training setup, timeline" | The ablations in §14 are planned from the start | Each ablation is its own logged run |

**Also our own rule:** only the four wheels may touch the ground. This is an **evaluation check, not a training termination**. The user decided this on 2026-11-07, after the termination in b1_gate4 slowed training.

---

## 2. Hard rules from the PS, the doubt session and the README

### 2.1 Interface (PS and README)
- **Observation per frame (60-d), in this order:**

  | Term | Dims |
  |---|---|
  | velocity command | 3 |
  | base angular velocity | 3 |
  | projected gravity | 3 |
  | joint positions (relative, wheels zeroed) | 16 |
  | joint velocities | 16 |
  | last action | 16 |
  | base-pose command | 3 |

- **Layout:** term-major, oldest first. README §8: "Change the history length if you want; do not change the ordering… A wrong ordering raises no error at all — it just produces a policy that behaves like noise."
- **History length is allowed to change:** 6 frames (360-d) is the default. More frames give more previous actions too, because `last_action` is in every frame. A different length must be written into `deploy.yaml`. Our `CLAUDE.md` says "360-d fixed", but the official README allows a different length. **The team must agree before we change it.**
- **No new per-frame terms.** Nothing in the PS or README says the hidden evaluator can build a frame with extra terms.
- **Action (16-d):** interleaved per leg as FL, FR, RL, RR, each hip, thigh, calf, wheel.
  - Legs are position targets: scale 0.125 rad (hip) and 0.25 rad (thigh, calf).
  - Wheels are velocity targets: scale 5.0 rad/s.
- **Control:** 50 Hz policy. "Keep decimation at 2 or 4. We use 2." (README §6). The low-level loop on hardware runs at 200 Hz.

### 2.2 Physics (README §5; never change)
- **Wheel limit:** 40 rad/s, so rolling alone gives 40 × 0.086 = **3.44 m/s**. "Past that point the wheels contribute no propulsion and the legs have to." 45 rad/s is the no-load intercept, "a trap".
- **Torque droop:** torque falls linearly with speed. "A flat cap lets the policy believe in acceleration it cannot have."
- **Zero-command stance:** the policy must hold `default_joint_pos` at zero command:
  - hip 0.0;
  - thigh 0.65 front / 0.87 rear;
  - calf −1.44 front / −1.37528 rear;
  - base at 0.44049 m.
- **Never edit:** the URDF/MJCF, masses, actuator limits, PD gains, action scales, joint limits or wheel speed limits ("characterisations, not hyperparameters").

### 2.3 Submission (README §1)
- **`submission/` holds** `final.pt` (TorchScript), `final_weights.pt`, `deploy.yaml`, `agent.yaml` and `MODEL_CARD.md`, **all from the same run**.
- **Architecture:** "The architecture in your committed code must match the weights in your final.pt, at every commit." A new architecture must be committed **together with** its checkpoint.
- **Export:** `export_final.py` "only knows the stock MLP actor", so it has to be adapted for the CTS student (§10).
- **Check `deploy.yaml` before every push:** velocity limits, joint order, action scales, PD gains and clips.
- **Clean-checkout test:** run `scripts/eval_hs_dhav1w.sh submission/final.pt`.

### 2.4 Leaderboard and hidden evaluation
- **Ranked** means "No fall and no self-collision in any evaluation scenario". One failing scenario un-ranks the team.
- **The hidden evaluation tests inside the ranges declared in `deploy.yaml`.** We inferred this from our 432-run battery on the barebones policy. It also reports a **steady speed at the declared max**, not a peak. So we declare only what passes **every** test.

### 2.5 README training guidance we follow
- **Papers:** the README's advice to prefer work from 2023 onward is a hint, not a rule. We use any paper that solves a problem we have, whatever its year. Where a newer paper supersedes an older one on the same point, we read the newer one first.
- **"Too much domain randomisation hurts."** The teacher's wider ranges are reached only through gates (§6.3).
- **"~2 hours is usually enough to see whether an idea works."** Every stage has a go/no-go check in that window.
- **Warm-starting:** "observation and action widths must be unchanged between stages."
- **"Tune PPO when you make big changes — a new architecture, for instance."**
- **Evaluation:** "Evaluate the whole command range, not your best point."

### 2.6 Team rules
- **Git and HPC:** the user runs every git and HPC command. Nothing gets pushed without the user's decision.
- **Identity:** team identity only (`team-8914`), no personal identifiers, and no AI co-author lines.

---

## 3. Lessons from our own runs that this plan must not repeat

| # | What happened | Rule for this plan |
|---|---|---|
| **L1** | **Clipped last-action feedback:** the teammate's policy (5.78 on xTerra's evaluator) scored **2.59** on the leaderboard. Its raw wheel output was about 113 rad/s on average, past the ±45 clip, and training fed back the **raw** action as `last_action`. When the feedback is clipped, it slows to about 2.2 m/s. Our bg2_sc model_2499 has the same weakness (5.33 drops to about 3.25); bg2_cmd holds about 5. | Feed back **clip(a)**, the action actually applied, as `last_action` in **both** groups. Keep the wheel output in range, either with a penalty when \|a_wheel\| > 8 (8 × 5 = 40 rad/s) or with tanh-squashed wheel outputs. Wheel std cap ≤ 2. Gate: `tm_probe.py --set 5`. |
| **L2** | **Command-blind policy:** model_2499 drives at about 3.3 m/s for any command between 0.5 and 4. | Train with low-speed, reverse, lateral and standing lanes, and gate the speed ladder on tracking in **every** band (bg2_cmd's fix, `acs_frac`, `lowspeed_range`). |
| **L3** | **Self-collision:** bg2_full self-collided in tests (62 battery runs failed on self-collision alone). Switching self-collision on in training fixed it **and** made the robot faster (5.33). | Self-collision **on from iteration 0**, as a termination plus a penalty. |
| **L4** | **Undeclared failures:** the leaderboard tests every declared range. The teammate fell on stairs, under a long push, and on stairs with a lateral command. | Declare only the ranges that pass the whole battery (§12). |
| **L5** | **Wheels-only ground contact as a termination** stalled the push gate in b1_gate4. | Count it in evaluation only. |
| **L6** | **Physics step:** xTerra's evaluator runs at 0.5 ms (RK4); we trained at 10 ms with 2 substeps. | Train at a step that is fast enough; **always evaluate at 0.5 ms**. |
| **L7** | **A stroke gait emerges** (diagonal pairs, the wheels keep rolling) once the rolling-regime penalties fade out above about 3.3 m/s and a leg-stroke reward pays only above rim speed (G2). | Keep the G2 reward structure (§7). |

---

## 4. The papers

All of these are usable sources. They're split by year only to show which newer work builds on which older work.

### 4.1 From 2023 onward

| ID | Paper | What we take |
|---|---|---|
| **2405.10830** | **CTS: Concurrent Teacher-Student RL for Legged Locomotion** (IEEE RA-L 2024) | **The training design.** Teacher and student are trained **concurrently** in one PPO run, with the environments split **3:1** (teacher:student). One shared policy network [512, 256, 128] and one shared critic, both MLP with ELU. A privileged encoder (MLP [512, 256]) and a proprioceptive encoder (MLP [512, 256], over the observation history) output L2-normalised latents. The student encoder learns by **reconstruction loss** to the teacher's latent; the policy learns by PPO on data from **both** groups. Result: up to 20% lower velocity-tracking error than two-stage teacher-student, and better than ROA. |
| **2405.01792** | **Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots** (Science Robotics 2024) | **The closest robot and task.** A privileged teacher MLP (contacts, contact forces, terrain normals, base velocity) and a GRU student. **5.0 m/s on a wheeled ANYmal** against its 6.3 m/s wheel limit. Shows a teacher-student design works for wheeled-legged robots at speed. |
| **2412.09149** | **Student-Informed Teacher Training** (ICLR 2025) | **A teacher the student can copy:** a penalty on the action difference between teacher and student goes into the teacher's reward, plus an alignment step. Tested on mazes, quadrotor flight and manipulation, **not on legged robots**, so it's an ablation for us (§14). |
| **2402.06783** | **Learn to Teach (L2T)** (2024) | One-stage joint training with shared samples, tested on a real humanoid. An alternative if CTS stalls. |
| **2503.20839** | **TAR: Teacher-Aligned Representations** (2025) | Contrastive alignment of the latents instead of an L2 regression; the authors report 2× faster training. A possible replacement for the reconstruction loss. |
| **2309.14341** | **Extreme Parkour** (2023) | ROA, regularised online adaptation in a single stage; a baseline that CTS beats. |
| **2301.10602** | **DreamWaQ** (2023) | Asymmetric actor-critic with an estimator and no teacher. The "no teacher" baseline. |
| **2406.04835** | **SLR: locomotion without privileged information** (2024) | A counterpoint: it claims to beat privileged methods without privileged information. The fallback if the teacher doesn't pay off. |
| **2405.14853** | **Scaffolder: privileged sensing scaffolds RL** (ICLR 2024) | Use privileged data in the critic and other training-only parts, which we already do. |
| **2312.17507** | **Hound: actuator-constrained RL for high-speed quadrupeds** (2023) | **Not teacher-student.** 6.5 m/s once the motor limits were modelled, plus a reward that spreads torque across legs. Supports keeping the BLDC droop and a load-spreading term. |
| **2403.04359** | **Symmetry for task-symmetric robot policies** (2024) | Left-right mirror loss; fixes turning imbalance and drift at speed. |
| **2403.10723** | **Gait structure and symmetry** (2024) | Diagonal-pair symmetry for a trot, if the stroke gait needs shaping. |
| **2602.00678** | **MoE-based robust quadrupedal locomotion / RoboGauge** (2026) | Mixture-of-experts proprioceptive policy, 4 m/s on a Go2. RoboGauge scores CTS above DreamWaQ and HIM, which supports picking CTS. |

### 4.2 Before 2023 (used directly where they are the right source)

| ID | Paper | What we take |
|---|---|---|
| 2010.11251 | Lee et al. 2020, *Learning quadrupedal locomotion over challenging terrain* | The original privileged-teacher → blind-student recipe. Also the source of local terrain under each foot as teacher input, and of noise on the teacher's height samples (§5.2) |
| 2107.04034 | RMA (2021) | Mass, COM and friction squeezed into a small latent that the student estimates from history. This is our payload case (§5.2) |
| 2202.05481 | Ji et al. 2022, concurrent state estimator | **Base linear velocity is the most valuable privileged signal**. It's the first item in the teacher's input (§5.2) and ablation A8 |
| 2210.10044 | ROA / Deep Whole-Body Control (2022) | Regularised online adaptation; the fallback if the reconstruction loss stalls |
| 2111.01674 | Fu et al. 2021, gaits from energy minimisation | A gait emerges once the penalties allow it; basis of the speed-regime fade-out (§7) |
| 2010.06322 | Bjelonic et al. 2020 | Legs step only when needed, gated by speed (§7) |
| 2005.09220 | Privileged-information dropout | Hide the privileged block in 10% of teacher episodes (§6.3) |
| 2212.03238 | Walk These Ways (2022) | Gait clock and contact-schedule rewards, if the stroke gait needs a fixed pattern (teacher-only clock) |

---

## 5. The architecture

### 5.1 Overview

```
                        ┌─────────────────────────────┐
 privileged state s_t ─►│ privileged encoder E_t      │─► z_t (16, L2-norm) ─┐
 (teacher group only)   │ MLP [512, 256] ELU          │                      │
                        └─────────────────────────────┘                      │
                                                                             ▼
                        ┌─────────────────────────────┐            ┌──────────────────┐
 obs history o_{t-H:t} ►│ proprioceptive encoder E_s  │─► ẑ_t ────►│ policy π (shared)│─► 16-d action
 (both groups)          │ MLP [512, 256] or LSTM-win  │            │ input [o_t, z]   │   (mean; Gaussian
                        └─────────────────────────────┘            │ MLP [512,256,128]│    in training)
                                 ▲  L_rec = ‖ẑ_t − sg(z_t)‖²       └──────────────────┘
                                 └── trained by reconstruction only

 critic V (shared): input [s_t, z]  MLP [512, 256, 128] ELU
```

- **Teacher group (75% of environments):** the policy is fed `z_t = E_t(s_t)`.
- **Student group (25%):** the policy is fed `ẑ_t = E_s(o_{t-H:t})`.
- **Deployed:** `E_s` plus `π` only, exported as one TorchScript `obs → action` function.

### 5.2 Privileged state `s_t` (teacher encoder and critic only)

All of this is simulator truth, with small noise on the teacher's copy (±5%).

| Block | Dims | Why |
|---|---|---|
| Base linear velocity (body frame) | 3 | The most valuable signal (Ji 2022). A blind robot at 5+ m/s has to infer it |
| Payload mass, COM offset (x, y, z) | 4 | PS payload ≥ 10 kg, COM ±7 / +14 cm (the RMA factor) |
| Friction coefficient | 1 | PS: "friction cannot be assumed"; marble |
| Motor strength scale (legs, wheels) | 2 | Battery sag ("7S battery… voltage sag") |
| External force on the base, current step | 3 | Push recovery (250 N × 0.1 s) |
| Wheel contact flags and contact forces | 4 + 4 | Gait timing, slip |
| Wheel slip speed (wheel rim speed − ground speed) | 4 | Above 3.44 m/s, this is what the stroke works against |
| Wheel air time | 4 | Stroke gait |
| Terrain height under each wheel (4 × 3 × 3 rays) | 36 | Uneven ground. **Local only:** the blind student can't infer terrain ahead, so no look-ahead (imitation gap) |
| **Total** | **≈ 65** | |

The critic gets `s_t`, the latent `z` and the student-visible observation (asymmetric actor-critic).

### 5.3 Student encoder `E_s`

- **Default:** MLP [512, 256] over the 6-frame window, the 360-d standard observation. This keeps the contract unchanged.
- **Variant A (ablation):** a stateless LSTM over the frames, the same idea as the teammate's `window_rnn.py`, already accepted by the evaluator. The doubt session permits recurrent models.
- **Variant B (ablation, needs team approval):** 10 frames (600-d). The README allows it, `deploy.yaml` must record it, and warm-starting from a 6-frame run isn't possible.
- **Size:** under 1 M parameters in total (R17).

### 5.4 Action head and output bounding (lesson L1)
- **Distribution:** Gaussian in training, the mean at deployment.
- **Wheels:**
  - penalise `|a_wheel| > 8` (8 units × 5 rad/s = 40 rad/s, the physical limit);
  - **or** tanh-squash the wheel outputs to ±9 units (45 rad/s, the deploy clip);
  - cap the wheel std at 2.0 (`rl_cfg.py`'s current cap is 4.0).
- **Last-action feedback:** the environment feeds back the **clipped** action. Implement it in the action/observation term, so both groups and the export behave the same way.

---

## 6. The training environment

### 6.1 Simulator
- mjlab 1.5.3, rsl-rl 5.4.0, 4096 environments, 24 steps per environment per iteration.
- 50 Hz policy, decimation 2 (README).
- Physics: keep the training step we validated (10 ms with 2 substeps worked for bg2). **Every evaluation runs at 0.5 ms**, which is xTerra's evaluator default (L6).
- BLDC torque droop on, from `dhav1w_constants.py`; never altered.

### 6.2 Terminations
- Tilt past 70° (PS); trunk contact; **self-collision** (L3); time-out at 20 s.
- **Not a termination:** wheels-only ground contact (L5); it's counted in evaluation.
- A one-time fall penalty, as in bg2 (`XT_FALL_PENALTY=400`).

### 6.3 Domain randomisation (PS values; the teacher's wider ends are reached only through gates)

| Quantity | PS / doubt session | Student-visible range (gate start) | Gated wide end |
|---|---|---|---|
| Payload mass | ≥ 10 kg; hardware 0 / 2 / 5 kg | −1 to +12 kg | +15 kg |
| COM offset | ±7 cm x/y, +14 cm z | ±7.5 cm, 0 to +15 cm | ±10 cm, +18 cm |
| Swinging payload | "asymmetric or actively moving" | ≤ 5 kg equivalent | ≈ 8 kg |
| Lateral push | 250 N × 0.1 s | 0 → 300 N (gated) | 350 N |
| Friction | unknown; marble when it rains | 0.2–1.2 | 0.15–1.5 |
| Motor strength | battery sag | 0.85–1.0 | 0.75–1.05 |
| Leg PD gains | unit variation | × 0.9–1.1 | × 0.85–1.15 |
| Actuator delay | sim has none; hardware does | 0–20 ms | 0–20 ms |
| Sensor noise and encoder bias | "filtered IMU data, joint states" | repo defaults | repo defaults |
| Terrain | flat + uneven, ~10 cm obstacles, **no stairs** | flat, rough, bumps ≤ 6 cm | bumps ≤ 10 cm |

**Privileged dropout:** in 10% of teacher episodes the privileged block is replaced by zeros for the whole episode (2005.09220), so the shared policy also works when `z` carries little information. This is done in the environment, not the network, so PPO's likelihood ratios stay consistent.

**"Too much domain randomisation hurts":** the wide end opens only once the speed gate is healthy, Fold 3 style (`rho`).

### 6.4 Commands (R1, R3, R4, R5, R20)

| Lane | Share of envs | Command | Purpose |
|---|---|---|---|
| Speed ladder (ACS) | 50% | vx sampled near the current measured speed; ladder top rises 3.5 → 6 m/s and beyond, gated on top-band tracking and fall rate | R1 |
| Dash from standing | 10% | 0 → top command, step or ramp | R3 |
| Low-speed and reverse | 15% | vx in [−0.5, 2.5], vy ±1, wz ±1 | R4, L2 |
| Yaw at speed | 10% | vx ≥ 3, wz ±1 | R5 |
| Standing | 10% | zero command | R20 |
| Rolling-keep | 5% | 2.5–3.4 m/s straight line | Rolling doesn't regress |

- **Combined commands** (vx with vy or wz) are sampled in every lane except standing.
- **Gates** count only settled steps, measured against the target (Fold 2).

---

## 7. Rewards

Start from the bg2 reward table, which already produced a 5.3–5.5 m/s trot-skate gait.

| Group | Terms | Notes |
|---|---|---|
| Tracking | linear vx/vy exp-kernel; yaw-rate exp-kernel; velocity projection v_cmd·v (capped at the command) | Must hold in **every** band (L2) |
| Speed regime (above ~3.0–3.3 m/s command) | posture, height, flat orientation, lin_vel_z, ang_vel_xy, GRF and air-time penalties **fade out**; action rate × 0.25; orientation penalised only past 25°, height only outside ±8 cm | G1 regime |
| Leg stroke | stroke reward paid only while the body moves faster than the wheels alone could go; strong grounded-wheel slip penalty in the gait band | G2: this is what makes the legs push |
| CoT | mechanical power Σ\|τ·q̇\|, weight eased while the stroke forms, then restored | R2; doubt-session CoT formula |
| Stance | at zero command: distance to `default_joint_pos`, base drift | R3, R20 |
| Safety | self-collision count; joint limits; torque margin; one-time fall penalty | R6, R7 |
| Smoothness | action rate, joint acceleration | Low σ = smooth hardware motion (README §7) |
| Wheel bound | penalty for \|a_wheel\| > 8 | L1 |
| Symmetry | mirror loss in PPO (2403.04359), on the student/shared policy | Drift at speed. Needs a mirror map for the privileged block too (contacts, COM y and push y flip sign) |

**Optional, ablation only:** a student-informed teacher penalty (2412.09149). The teacher's reward gets `−λ‖π(o, z_t) − π(o, ẑ_t)‖²`, with λ = 0.1 to start.

---

## 8. The training algorithm, step by step

Per PPO iteration:
1. **Roll out.** All 4096 environments act with the shared policy π:
   - teacher environments (75%) use `z = E_t(s)`;
   - student environments (25%) use `ẑ = E_s(o_hist)`;
   - both use the clipped last action in their observations (L1).
2. **Compute advantages.** GAE uses the shared critic `V([s, z])` on trajectories from both groups.
3. **PPO loss.**
   - `L = L_ppo,teacher + L_ppo,student + c_v · L_value − c_e · H + c_mirror · L_mirror`.
   - Gradients flow into π, the critic and the **teacher encoder** E_t.
   - In the student group, ẑ is detached for the PPO loss, so E_s is trained only by reconstruction (as CTS does).
4. **Reconstruction loss.** `L_rec = ‖E_s(o_hist) − sg(E_t(s))‖²`, computed over **both groups'** samples. E_s gets its own optimiser step (CTS Algorithm 1).
5. **Learning rate:** adaptive KL, as in the current `rl_cfg.py`. Retune PPO for the new architecture (README): try an entropy coefficient of 0.005 and 0.01, and 5 learning epochs.
6. **Logging:** both groups' rewards, speeds and fall rates separately. The **student's numbers are the ones that count**.

---

## 9. Training schedule, from scratch

Each stage warm-starts from the previous one (widths unchanged). Each has a go/no-go check about 2 hours in (README).

| Stage | Iterations (approx.) | What changes | Go / no-go |
|---|---|---|---|
| **S0: smoke** | 50 | 1024 environments; all logs present; export works | `export_final.py --check` passes for the CTS student; evaluator loads it |
| **S1: robust rolling** | 0–2500 | Ladder top 3.5 m/s; robustness ranges rise to PS values at ≤ 2 m/s (`robust_first`); all lanes on; self-collision on | Student: 0 falls on the PS envelope at ≤ 3 m/s; tracking error < 0.3 m/s in every band; latent reconstruction loss falling |
| **S2: speed** | 2500–6000 | Ladder opens to 6 m/s; gait-regime rewards on; leg stroke | Student sustained speed > 4.5 m/s at a 6 m/s command, with stroke diagnostics rising (`leg_contrib_mps` > 0.5) |
| **S3: robustness at speed** | 6000–8000 | Gated wide DR ends; pushes and payload at speed; CoT weight restored | Student passes the §12 battery with the declared ranges |
| **S4: polish (optional)** | 8000+ | Student-only PPO fine-tune with the privileged critic (CTS's student group at 100%) | Only if the student is still more than 5% behind the teacher at the top speed |

**Compute:** 2 GPUs shared with the teammate (fatqos limit). Run the main CTS run on one GPU and an ablation on the other.

---

## 10. What to change in the repo

Paths are in the team repo. The README table says where each kind of change belongs.

| File | Change |
|---|---|
| `xterra_loco/mjlab/rl/cts_model.py` (new) | `CTSActorCritic`: E_t, E_s, shared π and critic; `act(obs, priv, group_mask)`; `reconstruction_loss()`; `as_jit()` returns `TorchCTSStudent` (E_s + π, mean action), the same pattern as `window_rnn.py`'s `TorchWindowRNNActor` |
| `xterra_loco/mjlab/rl/runner.py` | Group mask per environment (fixed 3:1 split); the extra E_s optimiser step; separate logging per group |
| `tasks/velocity/config/dhav1w/rl_cfg.py` | New policy class; wheel std cap 2.0; PPO retune |
| `tasks/velocity/mdp/observations.py` (or the env cfg) | `privileged` observation group (§5.2), fed to the teacher encoder and the critic only |
| `tasks/velocity/mdp/actions.py` / last-action term | **Feed back clip(a)**, the applied action (L1) |
| `tasks/velocity/mdp/rewards.py` | Wheel-bound penalty; the optional SIT penalty |
| `scripts/export_final.py` | Export the CTS student; `--check` must run the 360-d → 16-d forward pass on TorchScript |
| `deploy.yaml` writer | Unchanged unless the history length changes (then `history_length`) |
| `tests/` | Unit tests: export shape, observation order, clipped feedback, group split |

---

## 11. What to watch during training

| Signal | Healthy | Action if not |
|---|---|---|
| `student/vx_top` vs `teacher/vx_top` | gap < 10% by S3 | Raise the student share to 1:1, try TAR's contrastive loss, or the SIT penalty |
| `L_rec` (reconstruction) | falls, then flattens | If it flattens high, the privileged block holds things the student can't infer: remove them |
| `Policy/std_wheels`, `std_legs` | wheel std ≤ 2, both falling | Lower the cap |
| `wheel_raw_max` (\|a_wheel\| × 5) | ≤ 45 rad/s | Raise the wheel-bound penalty (L1) |
| Tracking error per band | < 0.3 m/s low bands; < 10% top | Raise the lane share or tracking weight (L2) |
| Self-contact terminations | → 0 | Check the arm/leg collision pairs |
| Fall rate (gait regime) | < 8% at the ladder top | Ladder retreats automatically |
| `leg_contrib_mps` | > 0.5 above 4 m/s | Check the slip penalty and the stroke gate |

---

## 12. Evaluation gates before any submission

Run on the **exported student `final.pt`**, never on the training checkpoint only.

| # | Test | Tool | Pass |
|---|---|---|---|
| G1 | xTerra evaluator, flat + terrain, with `--vx` up to the declared max | `TERRAIN=1 scripts/eval_hs_dhav1w.sh` | 0 falls, 0 self-collision |
| G2 | **Clipped last-action feedback**, at 45 and at 40 rad/s | `bb_eval/tm_probe.py --set 5` | Speed drop < 5%, no fall |
| G3 | 432-run limit battery + extras + hidden-condition set | `bb_eval/` (`bb_extra.py --set extra`, `--set hidden`) | 0 falls and 0 self-collision inside the declared ranges |
| G4 | Sustained run at the declared max, 26 s, at 0.5 / 5 / 10 ms | `gait_video.py` / dash run | Settled speed recorded; 0 non-wheel ground contacts |
| G5 | 10 kg at COM +14 cm z, at top speed and at 1 m/s | battery payload group | No fall |
| G6 | 250 N × 0.1 s lateral push, both sides, standing and at speed | battery push group | No fall, no self-collision |
| G7 | Friction 0.2 / 0.4 / 1.0 at top speed | battery | No fall; speed recorded |
| G8 | Yaw ±1 rad/s at vx ≥ 4 | battery turn group | Yaw-rate error < 0.3 rad/s |
| G9 | Zero command, 10 s | battery smoke | Drift < 0.05 m/s; stance matches `default_joint_pos` |
| G10 | CoT over 100 m | dash run | Recorded and compared with the previous submission |
| G11 | Actuator delay 0–20 ms, sensor noise | `tm_probe.py --set 1` | No fall |
| G12 | Whole command range, not just the best point (README §7) | evaluator sweep | Tracking table for every band |

**Declaring `deploy.yaml`:** `lin_vel_x` max = the fastest command that passes **all** of G1–G9. Lateral and yaw ranges are declared only as wide as they pass.

---

## 13. Submission checklist (README §1)

1. Export: `python scripts/export_final.py <run>/model_N.pt --lin-vel-x-max <declared>`.
2. `python scripts/export_final.py --check submission/final.pt`.
3. Open `deploy.yaml`: velocity limits, joint order, action scales, PD gains, clips, history layout.
4. Write `MODEL_CARD.md`: architecture, training stages and commits, evaluation table, known limitations.
5. In a **clean checkout of the exact commit**, run `scripts/eval_hs_dhav1w.sh submission/final.pt`.
6. The CTS model code (`cts_model.py`, runner changes) goes into the **same commit** as the checkpoint.
7. The user decides whether to submit and runs every git command. Team identity only; no AI co-author lines.

---

## 14. Ablations for the technical report

Each ablation is its own logged run, with the same seed and the same evaluation (§12).

| # | Compare | Question |
|---|---|---|
| A1 | CTS vs asymmetric actor-critic without a teacher (DreamWaQ-style) | Does the teacher help? |
| A2 | CTS vs two-stage teacher → DAgger student | Does concurrent training beat two stages here (CTS: up to 20% better)? |
| A3 | Reconstruction L2 vs TAR contrastive | A better latent alignment? |
| A4 | With and without the SIT penalty | Does a student-informed teacher close the gap? |
| A5 | Student MLP vs stateless LSTM over the window | Does the encoder type matter? |
| A6 | 6 vs 10 frames (if the team approves) | Does more history help at speed? |
| A7 | Raw vs clipped last-action feedback | How large is L1's effect? |
| A8 | Privileged block without vs with base velocity | Ji's finding on our robot |

---

## 15. Risks and fallbacks

| Risk | Sign | Fallback |
|---|---|---|
| The student can't match the teacher's stroke gait | Gap > 10% at the top speed after S2 | Raise the student share; add the SIT penalty; the S4 student-only fine-tune |
| The teacher exploits privileged information (e.g. pushes it knows are coming) | Low teacher falls, high student falls under push | The force term is the **current** force only, never the schedule ahead; add privileged dropout |
| Training slower than the plain MLP | Iterations per hour drop by more than 30% | Smaller encoders [256, 128] |
| Too much DR, slow policy | Ladder top stalls | Gate the wide end later (README: "too much domain randomisation hurts") |
| The new architecture doesn't load in the hidden evaluator | `--check` or the clean-checkout evaluation fails | The student is pure TorchScript `obs → action`; test it like `window_rnn.py` |
| No speed gain over bg2_cmd | Student sustained speed ≤ 5.1 | Keep bg2_cmd as the candidate; report the teacher-student run as an ablation |
