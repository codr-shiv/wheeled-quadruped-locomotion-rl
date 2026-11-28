# Deployability research (2026-11-24)

Trigger: organisers' review PDF ("XTerra Robotics Review Meet"). A policy must pass a **deployability gate** in sim, meaning stable posture, no self-collision, smooth motion and good command tracking. Only then do top speed and COT rank it. This document collects the literature and turns it into a plan. Nothing is implemented yet.

## 1. Where we stand

The current task (CG-V2-FT) has **66 reward terms and 7 terminations**. Measured against the PDF:

| PDF item | Our setup | Status |
|---|---|---|
| Heavy leg use or large contact forces when not needed | `stance_leg_push`, `diagonal_stroke`, `coordinated_stroke` (+5), `rear_thigh_drive` (+5), `stride_air_time`, `speed_beyond_rolling` (+2) all *pay* for leg strokes | **against the gate** |
| Large height changes; nosedive | `base_height` speed-gated (relax 0.7); `lin_vel_z` relaxed 0.6 at 4–5.5 m/s | **relaxed at speed** |
| Jerky joints | `action_rate` and `smoothness` relaxed 0.6 at speed | **relaxed at speed** |
| Hips spreading, keep hip at 0 | `joint_deviation_hip` gated 2.5–3.4 m/s, relax 0.5 | **relaxed at speed** |
| Yaw tested at high friction | friction DR capped at 1.25 on purpose; ±3 rad/s skid deadzone; spin-out at top speed | **untested regime** |
| vy tracking | vy05 0.92 and vy03_10kg 0.80 (35,400), below 34,900 | weak |
| Self-collision with a gap | barrier, termination, knee-trunk barrier; 23 mm min clearance at 35,400 | good, keep |
| Stance and CG | CG band, h/2 lower bound, CG over contacts | good, keep |
| Pushes and payload | 50–300 N × 0.1 s every 4–8 s; COM band; −1 to +12 kg | good, check while moving fast |
| Zero-command drift | `stand_still`, `joint_pos_penalty` ×15, `no_command_motion` | present, unmeasured |

**Conclusion:** the stability terms were deliberately relaxed at speed, and the speed terms pay for exactly the behaviour the organisers reject. Tuning weights will not get us out of this. The reward needs restructuring.

## 2. Literature findings

### 2.1 How wheeled-legged RL controllers move (consensus)
- **They drive with the legs held near the default pose at all speeds** and use the legs as suspension only. Sources:
  - ETH ANYmal-W (Lee et al., Sci. Robotics 2024, arXiv 2405.01792): 5 m/s on wheels only, mechanical COT about 0.01 when driving.
  - Unitree Go2-W / B2-W in robot_lab (github.com/fan-ziqi/robot_lab, `config/wheeled/unitree_go2w`): **the same action scales as ours** (hip 0.125, thigh/calf 0.25, wheel 5.0).
- robot_lab's key term is `joint_pos_penalty`: L2 distance of the legs from the default pose, **always on**, ×5 at zero command (weight −1.0).
- **vy comes from stepping** (lateral foot placement, trot-like). No published policy skates sideways. In arXiv 2601.10723 an end-to-end baseline *failed to learn vy*; a gait prior fixed it.
- **Yaw comes from skid steer plus stepping at high rates.** Skid steer saturates at high μ, because the long wheelbase scrubs. That explains our high-friction yaw risk (2601.10723, 2507.22345, 2010.06322).
- **No RL work uses leg strokes on driven wheels to exceed the rolling limit.** Our 6 m/s bound/skate is off the published path, and it is the behaviour the PDF flags.
- Height is held with a deadband (±5 cm, Lee), v_z² −1.25…−2, roll/pitch rate −0.05…−0.4, orientation −1…−2.

### 2.2 Enforcing hard rules without weight tuning (constrained RL)

| Method | Mechanism | Evidence | Effort | Pitfalls |
|---|---|---|---|---|
| **CaT**, Constraints as Terminations (arXiv 2403.18765) | per step δ = maxᵢ pᵢᵐᵃˣ·clip(cᵢ⁺/cᵢᵐᵃˣ,0,1); rewards ×(1−δ), δ used as a soft done. Hard rules p=1; soft p 0.05→0.25 ramped to about 60% of training | Solo-12 sim2real; more than 60 constraints; 0.5% torque violation vs 8% for N-P3O | about 1 day. With our LSTM, keep real `dones` for hidden-state resets and add a separate float δ buffer in GAE | rewards must be **positive** (a negative penalty × (1−δ) rewards violation), so our negative terms would have to go; a constraint violated from the start blocks learning |
| **N-P3O** (arXiv 2309.15430, ETH, wheeled-legged ANYmal) | penalised PPO with cost critic(s) on indicator costs, normalised so κ≈1 | **the only wheeled-legged constrained-RL sim2real result**; joint-speed violations 533 → 0.49 per episode | about 2 days (cost critic, normalisation, κ schedule) | κ annealing details inconsistent in the paper |
| PID-Lagrangian (arXiv 2007.03964) | λ from PID on J_C − d | Safety Gym; on legged robots it needed 5 tuning rounds | about 1.5 days on top of cost critics | λ blow-up when ε = 0 |
| CBF / safety filter (arXiv 2510.14959) | projection during training only | humanoid sim2real | geometric constraints only | organisers run the raw policy, so transfer is partial |

Literature thresholds:
- joint speed and torque ≤ 75% of physical (P3O);
- |hip ab/ad| ≤ 0.2 rad (CaT);
- base roll/pitch ≤ 0.1 rad (CaT);
- action rate ≤ half the joint speed limit (P3O);
- foot force ≤ about 2× the static per-foot load (CaT; the scaling is inferred);
- probabilistic constraint limit 0.025 (Kim et al., arXiv 2308.12517).

### 2.3 Smoothness and deployability techniques
- **First- and second-order action smoothness on leg targets.** legged_gym −0.01; walk-these-ways −0.1 each on scaled targets; Hound, a 6.5 m/s quadruped (arXiv 2312.17507), −2.5 / −0.8. Plus joint acceleration −2.5e-7.
- **Lipschitz gradient penalty (LCP)** (arXiv 2410.11825): λ·E‖∇ₛ log π‖² over the full history, λ = 0.002. It gives the best jitter/return trade-off in its Table I, better than low-pass filters or smoothness rewards alone. The L2C2-v2 follow-up on Go2 stays upright under abrupt command changes. The change is a few lines in the PPO loss and leaves the contract alone.
- **Zero command:** Spot/robot_lab pose penalty ×5 at zero command; wheel-velocity penalty at zero command; 10–15% exactly-zero commands, with pushes applied to them.
- **Command onset:** keep the ramp, but put about 20% of envs on unramped step commands so a joystick step doesn't jolt the robot. Penalise base acceleration.
- **Derating:** soft torque limit Σ clip(|τ| − 0.75 τ_lim, 0), or a CaT torque constraint. This is not an actuator change.
- **COT:** positive mechanical power plus an I²R (τ²) term, which tracks battery draw better than |τq̇| alone (arXiv 2509.06342), eased in over training.
- **Pushes while moving:** impulses at all speeds, plus a continuous random force of ±30–50 N (HIMLoco).
- **Symmetry augmentation** (Mittal et al., arXiv 2403.04359) beats a mirror loss and makes the policy more predictable. The LSTM needs whole mirrored sequences.
- **Size cap:** an MLP over short history (HIMLoco uses 6 frames) is the standard. Distil later if needed.

## 3. Proposed plan (for discussion)

**Stage 0: deployability audit (about half a day).** Turn every PDF item into a MuJoCo metric: height mean and deviation, height-rate RMS, hip |q|, wheel x vs hip and COM, roll during vy, pitch during acceleration and braking, minimum self-clearance, joint acceleration and jerk, action rate, leg contact force, leg power at each speed, zero-command drift (position and yaw over 10 s, with and without a push), yaw drift on pure vx, vx/vy/yaw tracking error at μ = 0.4 / 1.0 / 1.6, command-onset jolt (peak base acceleration in the first 0.5 s), and pushes while rolling at 1/2/3 m/s with 10 kg. Each metric gets a pass threshold and the results combine into one score. This becomes the checkpoint selector. Run it on 34,900 and 35,400 first.

**Stage 1: clean "Deploy" task (about 1 day to build, plus overnight training).**
- Start from Phase1 rather than the skate stack, so about 20 terms instead of 66.
- Base rewards:
  - robot_lab Go2-W style, legs held near the default pose at all speeds;
  - height deadband;
  - orientation and roll during vy;
  - first- and second-order smoothness and joint acceleration;
  - stand-still package;
  - contact force above a threshold;
  - soft torque limit at 0.75;
  - power plus τ².
- Keep from our work: the self-collision barrier and termination, the knee-trunk barrier, the CG band and h/2 bound, CG over contacts, payload, pushes and the NaN guard.
- Commands: vx up to the wheel ceiling (about 3.4 m/s) first, vy about 0.7 m/s with stepping allowed only when vy or yaw dominates, yaw about 1.5 rad/s.
- Friction DR 0.3–1.6, oversampling high μ on yaw commands.
- Pushes at all speeds; 20% unramped step commands.
- Optionally add the LCP gradient penalty.

**Stage 2: hard constraints.** If the audit still shows violations (self-contact, hip, height, torque), move those items to CaT, after converting the remaining penalties to positive form, or to N-P3O indicator costs.

**Stage 3: speed beyond the wheel ceiling, only after the gate passes.** Leg strokes only above about 3.4 m/s, and only where they actually reach the commanded speed (the PDF flags "5 m/s without reaching it"). The PDF tolerates slightly erratic motion at very high speed.

Open questions:
- Deadline.
- Whether a top speed of about 3.4 m/s with low COT is an acceptable first target.
- Scratch training vs a warm start. A warm start carries the bounding habit; robot_lab-style policies train from scratch in a few thousand iterations.
- Organisers' pending observation doc and policy-size cap: history length may change, and so may the actor architecture (MLP vs LSTM).

## 4. Stage 0 result: the deployability audit (built 2026-11-24)

`scripts/deploy_audit.py` (tests: `tests/test_deploy_audit.py`). It runs 22 MuJoCo scenarios through the organisers' sim2sim contract: `eval_policy_dhav1w.rollout`, the policy's own `deploy.yaml`, the DC-motor curve and the evaluation MJCF. It then applies about 290 gate checks and writes `audit.md` / `audit.json`. One policy takes about 2 min with 6 workers.

```bash
taskset -c 16-31 python scripts/deploy_audit.py --policy <final.pt or model_N.pt> --workers 6 --out analysis/audit/<name>
```

**Scenarios.** 10 kg payloads at +14 cm, corner payloads at (±7, ±7, +14) cm, pushes of 250 N for 0.1 s (PS):

| Group | Contents |
|---|---|
| Standing | 8 s at zero command; standing with a corner payload and two lateral pushes |
| Command step | unramped 0 → 2 → 0 m/s, measuring nosedive and wheel lift during acceleration and braking |
| Forward | 1, 2, 3, 4 and 5 m/s, ramped over 1 s (Hound) |
| Top speed | 0 kg and 10 kg |
| Lateral | vy = ±0.5 and +1.0 m/s |
| Yaw | wz = ±1 rad/s at wheel friction μ = 0.4, 1.0 and 1.6 (PDF: yaw is tested at high friction) |
| Turning | 3 m/s with 0.8 rad/s |
| Pushes while moving | at 1, 3 and 5 m/s, corner payload |
| Rough | 10 cm rough ground at 2 m/s (PS: obstacles up to ~10 cm) |

**Checks.** Every threshold carries its source in the `THRESH` table, printed in each report:
- **Problem statement:** 70° = fall; no self-contact.
- **Papers:**
  - Lee et al.: height deadband ±5 cm, 20 % tracking success, 0.05 zero-command threshold.
  - CaT: tilt 0.1 rad, hip 0.2 rad.
  - Kim et al.: orthogonal velocity 0.35, violation fraction 2.5 %.
  - P3O: 75 % of joint-speed and torque limits, target rate and joint acceleration at half the speed limit.
- **Derived** (marked as such): a 2 cm self-clearance gap; a per-wheel force cap of m·g, from CaT and legged_gym scaled to our robot; height std 1.8 cm, from the deadband; a 2 s push-settle time; a stance tolerance of 0.1 rad.
- **Rules that depend on speed** (from the PDF):
  - Up to the wheel limit (3.44 m/s), all style checks apply and wheels must stay grounded: the legs are quiet.
  - Above it, leg use passes only if the robot actually reaches the commanded speed.
  - Rough ground gets only the hard checks, as CaT does.

**Validation found a simulator pitfall.** MuJoCo 3.10's `mj_geomDistance` returns 0, or minus the true gap, for some box-box poses (trunk vs thigh). In a 734-case comparison against exact point-to-box ground truth, it was wrong by more than 2 mm in 45 cases. The audit re-evaluates non-positive results under 1e-4 rad perturbations and with the argument order swapped, and that gave 0 errors. A real penetration stays negative and is also counted through MuJoCo contacts.

**Geometry fact that matters for design.** At the calibrated stance, the front thigh is only **4.2 cm** from the trunk box, the closest pair on the robot. Any rearward swing of the front thigh eats into the 2 cm gate. This independently supports the literature's "legs near the default pose".

**Calibration.** The organisers' example `submission/final.pt` on `test/clean` (undertrained, forward only) scores **FAIL, 179/293**. It falls in 11 of 22 scenarios, and its hips, wheel placement, posture, torque use and yaw tracking all fail. So the gate separates bad from good as intended. 34,900 and 35,400 were not audited: they need their custom command wrapper, and we chose not to build on them.

## 5. Stage 1 design (draft, every value sourced)

Built fresh on `test/clean`'s Phase1 task: the organisers' scene, actuator and observation contract (6 × 60 → 16).

| Part | Choice | Source |
|---|---|---|
| Actor | MLP 512-256-128 ELU over 6 frames (stock) | HIMLoco 6-frame MLP; robot_lab; easy to distil under the size cap |
| Tracking | exp kernels on xy velocity (w 3.0) and yaw (w 1.5), σ 0.5 | robot_lab Go2-W |
| Posture | leg L2 to the default pose, always on, w −1.0, ×5 at zero command | robot_lab `joint_pos_penalty`, Spot |
| Height | penalty outside ±0.05 m of 0.44049 m | Lee 2405.01792 |
| Body motion | v_z² −2.0, ω_xy² −0.05, orientation g_xy² −2.0 | robot_lab, 2601.10723 |
| Smoothness | action rate −0.01, 2nd difference −0.01, leg joint acceleration −2.5e-7, wheel acceleration −2.5e-9 | legged_gym, HIMLoco, robot_lab |
| Effort / COT | torque² −2.5e-5, joint power −2e-5 | robot_lab |
| Derating | soft torque limit at 0.75·τ_avail | legged_gym `soft_torque_limit`, P3O |
| Contacts | wheel force above m·g penalised; undesired contacts −1 | robot_lab, CaT (scaled) |
| Zero command | stand_still −2.0, wheel velocity penalty, 15 % zero commands with pushes | robot_lab, Spot |
| Symmetry | diagonal `joint_mirror` −0.05 | robot_lab |
| Safety | self-contact and knee/base contact terminate the episode | PS, PDF, CaT hard constraints |
| Commands | start ±1 m/s and ±1 rad/s; widen when tracking error < 20 %; vy up to 1 m/s, stepping allowed | robot_lab, Lee, 2601.10723 |
| DR | friction 0.3–1.6; payload −1…+12 kg, COM ±7/+14 cm; 250 N × 0.1 s pushes every 4–8 s at all speeds; random force ±30 N; 20 % unramped step commands | PS, robot_lab, HIMLoco, research review |
| Terrain | flat plus rough up to 10 cm, no stairs | PS |
| Selection | the deployability audit, not training reward | Stage 0 |

**Speed.** Every published wheeled-legged RL controller propels itself with the wheels alone, with ETH reaching 5 m/s on larger wheels. **No published work uses leg strokes on driven wheels to go beyond the rolling limit.** Our rolling limit is 3.44 m/s, so the team's ≥ 5 m/s floor requires leg propulsion that research cannot specify. Proposal: Stage 1 passes the gate up to the wheel limit, using research only. Stage 3 then adds strokes above 3.44 m/s under the audit's rule that leg use is allowed only when the robot actually reaches the commanded speed.

## 6. Stage 1 as built (2026-11-24)

Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy`, defined in `config/dhav1w/deploy_env_cfg.py` with terms in `mdp/deploy_terms.py`. It is built on the organisers' Phase1 environment on `test/clean`, so the contract is unchanged: 6 × 60 = 360 actor inputs, 414 critic inputs, 16 interleaved actions, a 512-256-128 ELU MLP, and stock PPO with the wheel std capped at 4. It has **21 reward terms**; the old task had 66.

Every value comes from §5's table. The robot_lab weights were checked against the source file (`unitree_go2w/rough_env_cfg.py`), not just the summary. Two things differ from §5:
- **Self-collision physics.** The starter's collision config is `contype=1, conaffinity=0`, which means the training sim never generates contacts between two robot parts. The evaluation MJCF uses 1/1, so the Deploy task sets conaffinity to 1 to match it. A smoke test shows the leg-into-trunk and hips-inward poses now raise `self_contact` in 40–50 % of steps, and they terminate the episode.
- **Commands are step changes** (mjlab's default), not ramps. Training on steps covers the harder case the PDF flags (sudden commands); a ramp is a slowly varying step.

Checks: 20 CPU unit tests (`tests/test_deploy_terms.py`, `tests/test_deploy_audit.py`), and a GPU smoke run with 64 envs and 300 steps (no NaN; reward sizes are in robot_lab's proportions).

**Selection.** `scripts/deploy_audit.py` runs on exported checkpoints. The best checkpoint is the one with the most gate checks passed.

**Watch criteria.** Each check is 20–25 min apart:
- `Curriculum/command_levels/lin_vel_x_max` rises towards 3.44.
- Terrain level rises.
- Tracking reward is above 0.8 × its weight.
- `self_collision` and `fell_over` termination rates fall.
- Leg std falls.

**Stop rule.** If the curriculum or tracking stalls across two checks, stop, diagnose and revise the plan before resuming.

## 7. Stage 2 plan: structured stepping for sideways and turning (2026-11-24)

**Why this before curbs or speed** (agreed with the user, then checked against evidence). vx, vy and yaw tracking is part of the gate in every scenario. The PDF calls weak vy a stability risk after kicks, and yaw that works only on low friction a flat fail. Curbs and speed attempts will be tested while following commands too.

**Evidence that wheels alone are not enough:**
- **Physics.** A Coulomb-friction model of the stance geometry, with 33 kg (10 kg payload), was used to check an in-place yaw of 1 rad/s with all wheels grounded. It needs wheel surface speed 0.61 m/s, against 0.20 m/s for pure rolling, and 0.5 m/s of scrub slip per wheel. On μ 1.6 that takes **11.1 Nm of the 14 Nm wheel torque (79 %, above the 75 % derating limit)** and **259 W of scrubbing**. Skid-steer is feasible, but it fails the torque rule and is expensive in COT. This is why yaw tracking gets worse as friction rises.
- **Audits 2800 → 4000.**
  - Turning improves slowly: 0.47 → 0.63 rad/s on μ 1.6 for a 1 rad/s command.
  - It is asymmetric: −1 rad/s on μ 1.6 went from 0.62 to 0.48.
  - Turning at 3 m/s regressed: 0.56 → 0.41.
  - The policy already lifts wheels during yaw (17–23 % of steps) and sideways motion (64–88 %), but unstructured: 41–72 % of steps break the target-rate limit.
  - Sideways tracks within 10–22 % but is jerky.
  - So the policy is discovering stepping without structure, and with a left/right bias.

**Design**, every item sourced:
1. **Per-axis tracking**, as in arXiv 2601.10723 (wheeled Go1, omnidirectional): exp(−4e²) per axis with weights **vx 2, vy 2, yaw 3**. Our combined xy kernel lets the vx error mask vy, and yaw was weighted at only 1.5.
2. **Stepping only where the paper's gait library steps.** 2601.10723 drives for straight and stationary commands and trots for yaw and vy. Gate: |vx_cmd| < 1.0 m/s and (|vy_cmd| ≥ 0.2 or |wz_cmd| ≥ 0.3).
   - Inside the gate: legged_gym `feet_air_time` (weight 1.0), with the threshold at **0.33 s = the paper's trot swing time** (duty 0.4 at 1.2 Hz).
   - robot_lab Go2 `feet_air_time_variance` (−1.0) on the diagonal pairs, which pushes the steps towards a trot.
   - Outside the gate nothing rewards lifting, so the legs stay quiet.
3. **Left/right symmetry** (Mittal et al. 2403.04359, built into rsl_rl 5.4 `Symmetry`). It fixes the measured ±yaw asymmetry and should balance left and right sideways motion. Planned as a separate step 2b, because its observation and action mirror maps need their own tests. The actor-only mirror loss goes first, since it needs only the 360-d actor map.
4. **Warm start** from the best Stage 1 checkpoint; the contract is unchanged.

**Success test.** The audit's yaw cases at μ 0.4, 1.0 and 1.6 track within 20 % in both directions, torque stays within 75 %, sideways targets are smooth, there is no wheel lift on pure vx, and every Stage 1 pass is kept.

**Stage 2 as built (not yet trained).** Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Step` (`dhav1w_deploy_step_env_cfg`, runner `Dhav1wSymmetryRunner`):
- Per-axis tracking: vx 2, vy 2, yaw 3.
- Gated `feet_air_time_step` (1.0, 0.33 s) plus `feet_air_time_variance` (−1.0).
- The curriculum widens vy on its own tracking term.
- **Symmetry data augmentation** (Mittal et al.; the paper recommends augmentation and gives no fixed mirror-loss weight). Only the actor observation is mirrored. The mirror maps in `mdp/symmetry_dhav1w.py` were verified against MuJoCo (`outputs/diag/check_symmetry.py`): mirroring a random physical state reproduces the mirrored observation with error 0.0 over 200 states, and every leg geom lands at its reflected position and velocity, wheels included.

Checks:
- 16 CPU unit tests.
- A GPU smoke run (rewards and observations finite).
- A 4-iteration training smoke run: symmetry loss is logged, and the warm start from Stage 1 model_4000 transfers actor and critic (std 1.24 carried over).

**Stage 1 result and handover (12:37).**
- Audits: 2800 → 261, 4000 → 268, 6000 → 279, 8000 → 279, 10000 → 272.
- The run was stopped after two audits without improvement. Best checkpoint: **model_6000**, 279/307.
- At model_6000, all falls, self-contact, clearance and knee-touch checks pass in every scenario. Standing, forward 1–3 m/s, pushes and rough ground pass. Yaw drift on pure vx is within its limit.
- Still failing at model_6000:
  - in-place turning on μ ≥ 1.0 (26–41 % error);
  - jerky sideways leg targets (70–93 % of steps over the rate limit);
  - hips spreading during turns.

Stage 2 was launched from model_6000 at 12:37 (10,000 iterations).

## 8. Professor's CG proposal: evaluated against measurements (2026-11-24)

**Proposal.** Keep the COM ground projection within about 7 cm of the wheel-rectangle centre: a quadratic penalty outside 7 cm, a linear penalty on sudden changes, and a very large penalty outside the 4-wheel rectangle.

**Measured.** The audit now logs the COM projection against the 4-wheel rectangle every tick, as information only. Results for Stage 1 model_6000 (`analysis/audit/cg_check/s1_6000`):

| Regime | COM offset p95 / max | min margin to rectangle edge | offset rate p95 |
|---|---|---|---|
| standing, 1–3 m/s, turning, sideways (trained range) | 1.8–3.4 / ≤ 4.9 cm | ≥ 13 cm | 0.3–21 cm/s |
| 250 N pushes (standing, 1 and 3 m/s; corner 10 kg) | 5.0–5.6 / 6.8–7.7 cm | ≥ 11.8 cm | 7–10 cm/s |
| 10 cm rough ground | 6.2 / 7.8 cm | 14.7 cm | 22 cm/s |
| above the trained range (4–5 m/s, top speed) | 7.9–11.2 / 8.5–12.9 cm | ≥ 10.5 cm | 14–24 cm/s |

- **The COM never left the wheel rectangle** in any scenario. The closest it came was 10.5 cm from an edge, in a push at 5 m/s. So the very-large penalty would never fire.
- **Inside the trained range it already stays well inside 7 cm**, except for brief peaks of 7–8 cm during 250 N shoves and on rough ground.
- **Built-in offset.** At the calibrated stance the COM sits about 2 cm ahead of the rectangle centre (COM x −0.034 m, centre −0.055 m), and a 10 kg corner payload adds about 2 cm per axis. That leaves only about 2–3 cm of the 7 cm circle for dynamics.

**Decision: don't add it as a training penalty now. Monitor it in every audit instead.**
1. In the regime we train it is already satisfied, so the term would add nothing.
2. Where it would fire, it would fight behaviour we need. During shoves the COM *must* move relative to the wheels for the robot to recover. Re-centring a corner payload within 7 cm needs the legs to shift or abduct, which conflicts with the PDF's "hips at 0, near stance". Diagonal stepping (Stage 2) also moves the COM relative to the wheels on purpose.
3. **The regime where it is clearly violated is above 3.44 m/s (8–13 cm), with leg strokes. That is Stage 3**, so the proposal is most valuable there, as a stability constraint on stroking.

Planned use: take it up in Stage 3, and re-check whenever an audit shows the trained-range offset rising above 7 cm or the margin falling below about 10 cm.

## 9. Terrain.py stress test: deployability failures the audit missed (2026-11-24 15:45)

`outputs/diag/terrain_stress.py` is a headless replica of `xterra_ultimate_test/scripts/Terrain.py`. It uses the same scene, gamma DR, delay, shoves, heading hold and obstacle streaming, and the same fall test (70°, trunk contact, body < 0.14 m), with scripted commands. It ran 7 schedules × 5 seeds at gamma 1. Results are in `analysis/terrain_stress/*.json`.

| schedule (all commands in the trained range unless marked) | Stage 1 model_6000 falls | Stage 2 model_6000 falls |
|---|---|---|
| forward 1→3.4 m/s with heading changes | **5/5** | **5/5** |
| turn in place ±1–1.4 rad/s, heading steps ±90–135° | 0/5 | 0/5 |
| sideways ±0.5–1 m/s | 2/5 | 1/5 |
| mixed vx / vy / yaw | 4/5 | 0/5 |
| out of range: 5 m/s + steering, 6–9 m/s, 3 m/s sideways | 15/15 | 12/15 |

**Root causes:**
1. **Discrete obstacles.** Every in-range fall happened 0.00–0.26 s after a wheel hit one of Terrain.py's boxes (2.5–10 cm) or speed bumps, at 2–3.4 m/s. Our training terrain has only heightfield noise (no discrete edges), and the audit's rough case uses smooth spheres at 2 m/s, so neither trained nor tested this. The PS requires obstacles of about 10 cm.
2. **Self-collision on rough ground.** It happens in almost every moving run, even in range: Stage 1 front thigh against the trunk front blocks; Stage 2 front wheel against the rear calf or wheel on the same side. The flat-ground audit never triggers it.
3. **Out-of-range commands** always fail. The fix is a deploy-side command clamp (the PDF allows ignoring out-of-range commands).
4. **"Keeps moving while flipped"** is Terrain.py itself. It flags "BODY FELL" but never stops the simulation; the hardware safety cuts out at 70°. The policy is not expected to recover from falls (PS).

**Consequences:**
- Neither policy is deployable yet. Stability is good for driving, turning, sideways motion and pushes on flat or rough ground, but **not on discrete obstacles at speed**, and there is self-contact on rough ground.
- The gate must include this test, in-range schedules only.
- Discrete obstacles (boxes, curbs, bumps of 2.5–12 cm) must enter training next.

## 10. Obstacle stage: evidence and design (2026-11-24 16:20)

**Fall mode** (`analysis/terrain_stress/s2_6000_inrange_detail.json`). All 10 in-range falls are **forward nosedives**: pitch 70° with small roll, 1.1–2.7 m/s, on obstacles 2.5–9.5 cm tall, within 0.13 s of a wheel touching the obstacle. The PDF names this failure ("avoid nosedive… the front hits the ground").

**Physics vs policy** (`outputs/diag/passive_step.py`). Legs PD-held at stance (deploy gains), wheels at a constant speed target, 10 kg payload, a sharp box:

| box | 1 m/s | 2 m/s | 3 m/s |
|---|---|---|---|
| 2.5 cm | climbs | climbs | climbs |
| 5 cm | climbs | climbs | climbs |
| 7.5 cm | stalls | stalls | climbs |
| 10 cm | stalls | stalls | **flips** |

**The flips at 2.5–9.5 cm and 1–2.7 m/s are policy-induced.** A passive robot survives there. Only 10 cm at 3 m/s is a physical limit, matching the research estimate (tripped-tipover model, critical speed 3.1–3.3 m/s at 10 cm). An edge above the 8.6 cm wheel radius cannot be rolled over at any speed, so the robot must lift a leg or stop.

**Research summary** (agent report, sources inline):
- **Discrete-obstacle curriculum is necessary but probably not sufficient** (legged_gym 2109.11978, Isaac Lab rough boxes 5–20 cm, Lee et al. 2020 2010.11251).
- **Blind policies on steps succeed with an active leg response**, learned via privileged critics and memory (Lee 2020: history matters most on steps, 2 s TCN; a foot-trapping reflex emerged), or via stall/stumble-triggered leg lifting (CTBC 2509.02986: lift on more than about 30 N horizontal wheel force for 3 frames, clearance bonus; Chamorro 2402.06143: stall penalty, step reflexes by bumping, Ascento 15 cm).
- **Anti-nosedive shaping:** pitch rate −0.4·|ω_y| (wheeled ANYmal 2405.01792 scale). A one-sided version avoids suppressing leg-lift nose-up.
- **Posture:** crouching 5 cm or moving the front wheels 5 cm forward raises the 10 cm flip speed from about 3.2 to about 3.8–3.9 m/s. This conflicts with the PDF's "near stance", so it is not used.

**Design: obstacle stage v2.** Warm start from Stage 2 model_6000.
1. Terrain: 50 % sharp boxes 2.4→12 cm (`BoxRandomSpreadTerrainCfg`, random yaw, 0.15–2.5 m) under the terrain curriculum, plus 30 % rough and 20 % flat. *Built.*
2. Stumble-triggered leg response:
   - Detect when a wheel's horizontal contact force exceeds max(30 N, 1.5 × vertical) for 3 consecutive steps (CTBC trigger, legged_gym stumble ratio).
   - For the next 0.3 s, that leg is exempt from the leg-pose penalties and earns a clearance bonus (CTBC).
   - Without this, `joint_pos_penalty` (always on) punishes exactly the reflex needed.
3. One-sided nose-down pitch-rate penalty, −0.4·relu(nose-down pitch rate), at the wheeled ANYmal scale.
4. 2 cm self-clearance margin, validated analytic geometry, −1 per pair. *Built.*
5. Positive-only stepping reward for yaw and lateral commands (fixes the Stage 2 finding). *Built.*
6. Deploy-side command clamp to the trained range (the PDF allows ignoring out-of-range commands).
7. Gate: the Terrain.py stress test (in-range schedules) joins the audit.

**Decision for the user.** Memory. The actor sees 6 frames (0.12 s). That is enough to detect an impact, but not to remember the front impact until the rear wheels reach the obstacle (0.17 s at 3 m/s, 0.5 s at 1 m/s). Lee 2020 shows history matters most on steps. A longer history (25–50 frames) or an LSTM changes the actor input dimension (360 → 1500–3000), which the team rule fixes at 360. The README allows changing history length.

**Obstacle stage as built (not launched).** Task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Obstacle`, 27 terms, symmetry runner, 6-frame actor (user decision). Items 1–7 above are implemented:
- **Stumble reflex** (`stumble_reflex`, CTBC trigger at horizontal > max(30 N, 2 × vertical) for 3 frames, 0.3 s window, lift bonus 2.0) plus `joint_pos_penalty_masked`. Smoke test with the Stage 2 policy: the reflex is active 0.2 % of the time on flat or rough ground and 0.5 % on boxes.
- `nose_down_rate` −0.4.
- `self_clearance` −1 at a 2 cm margin.
- Positive-only stepping.
- **Clamped export** (`scripts/export_deploy.py`). Stress test with 3 m/s sideways commands: 0/5 falls, against 2/5 unclamped. Forward commands still fall at the clamped 3.44 m/s, because those are the obstacle nosedives.
- The watchdog with `STRESS=1` exports each audited checkpoint and runs the in-range Terrain stress test (gate part 2).

Checks: 20 CPU unit tests; GPU smoke runs (env, reflex triggers, 5 warm-started training iterations).

**Open decision: contact stiffness.** The training wheel contact uses solimp width 0.023 m (`dhav1w_constants.FULL_COLLISION`). The organisers' evaluation MJCF uses 0.001 m, and Terrain.py is stiffer still (solref 0.002). Obstacle impacts are therefore gentler in training than in either evaluator. Both settings come from the organisers' starter, so this is not changed without the user.

## 11. Speed stage plan (prepared 2026-11-24 16:40; launched only via the gate procedure)

**Goal.** Reach at least 5 m/s without losing the stability the earlier stages earned. Warm-start from the best stable obstacle-stage checkpoint. Wheels top out at 3.44 m/s, so the legs must add propulsion above that. No published RL controller does this on driven wheels (section 2.1), so the stage is built to let the policy *discover* leg propulsion only where it is needed, with the professor's CG constraint as the stability guard.

| Item | Design | Source |
|---|---|---|
| Command range | widen vx up to 5.5 m/s with the same legged_gym curriculum (step 0.5, tracking > 0.8 × weight) | legged_gym; team floor 5 m/s |
| Speed practice | 20 % of moving envs pinned near the current forward cap (the organisers' `rel_atcap_envs` lane) | organisers' command class |
| Leg freedom above the wheel limit | leg-pose penalty scaled by s(vx_cmd) = 1 up to 3.0 m/s, falling linearly to 0.2 at 3.44 m/s and above; hips, smoothness and every safety term unchanged | wheeled-legged research review (section 2.1): legs at the default pose below the rolling limit, free only above it |
| Stability guard | the professor's CG rule on the COM ground projection against the 4-wheel rectangle: quadratic penalty outside a 7 cm circle around the centre, linear penalty on its rate, very high penalty outside the rectangle | professor (2026-11-24), section 8: at 4–5 m/s the COM moves 8–13 cm off centre; in range it stays at 7 cm or less |
| Everything else | obstacle stage unchanged: reflex, anti-nosedive, self-clearance, symmetry, eval-stiff contacts, NaN guard | sections 7–10 |
| Gate | audit, plus the Terrain stress test with the clamp raised to the new trained maximum, plus a new in-range high-speed schedule | section 9 |

**CG guard weights, calibrated on measured magnitudes** (section 8, model_6000 at 4–5 m/s: offset 8–13 cm, rate p95 15–24 cm/s):
- quadratic: −1 × (excess / 7 cm)², about 0.7 per step at a 13 cm offset, the same order as the leg-pose penalty;
- rate: −1 per m/s of offset rate, about 0.2 per step at the measured p95;
- outside the rectangle: −10 per 5 cm of violation. This was never seen in any audit, so it dominates when it does happen.

### 11.1 Stroke physics on a driven wheel (2026-11-24 20:10)

With no-slip contact, a stance wheel's hub moves over the ground at the wheel surface speed, at most 3.44 m/s at 40 rad/s. So body speed = 3.44 m/s + the rearward hub sweep speed relative to the body.

| body speed | stance sweep needed | thigh speed (hub 0.354 m/s per rad/s) | thigh torque left |
|---|---|---|---|
| 4 m/s | 0.56 m/s | 1.6 rad/s (8 % of no-load) | 37 Nm |
| **5 m/s** | 1.56 m/s | 4.4 rad/s (23 %) | 31 Nm |
| 6 m/s | 2.56 m/s | 7.2 rad/s (38 %) | 25 Nm |

- **Motor limits are not the obstacle to 5 m/s.** The stroke must come from the **thighs**: the calf maxes out at about 9.5 × 0.156 ≈ 1.5 m/s of sweep.
- The **front thighs** have little rearward room (4.2 cm to the trunk at stance; the self-clearance margin polices it), so **rear-leg strokes** should dominate. This is a physical argument for the user's earlier rear-drive idea.
- At 5 m/s, a 0.25 m stroke gives about 0.16 s of stance and about 0.12 s of recovery in the air: duty about 0.57, stride about 3.6 Hz.
- The hard part is producing this gait stably (air phases, obstacles, pitch).

### 11.2 Speed-stage refinements from the high-speed and skating research (2026-11-24 20:30)

**Findings:**
- **No published driven-wheel robot strokes beyond its rolling limit.** Every reported wheeled-legged top speed is below its own wheel limit (ETH 5.0 against 6.3 m/s, Go2-W, B2-W). Leg strokes on wheels exist only for passive wheels or skates at 2 m/s or less (Bjelonic IROS 2018, 0.34 m/s; inline-skating humanoid 2606.31807, 2 m/s; SKATER 2601.04948; quadruped skating 2603.18408).
- **Corrected stroke physics** (skating report, from our MJCF). At 3.44 m/s the wheel has zero net torque, so a stroke must *slow the wheel* into its torque region: hub ground speed 2.4–3.0 m/s (28–35 rad/s), thigh sweep 2.0–2.6 m/s (6–7 rad/s, 31–38 % of no-load), 30–48 N of wheel force. Any wheel left rolling at 5 m/s drags at about 25 N, so at speed every grounded wheel must stroke or be lifted. Same-side wheels limit excursion to about 0.28 m (±0.4 rad thigh); the self-clearance margin polices it.
- **Stable high-speed legged RL:**
  - Margolis 2205.02824: 3.9 m/s, grid curriculum that keeps unlocked cells, so low-speed skill is rehearsed.
  - Hound 2312.17507: 6.5 m/s, 9 out of 9 100 m runs without a fall. Diagonal-pair gait term +1.2 (hardware 6.0 → 6.5 m/s); tracking weights raised gradually or the robot gives up on high commands.
  - Spot 2504.17857: 5.2 m/s, tracking × max(1, 1 + 0.5(|v| − 1)).

**Added to the Deploy-Speed task**, all gated to vx_cmd > 3.44 m/s so the stable regime is untouched:
1. Forward tracking × max(1, 1 + 0.5(|vx_cmd| − 3.44)) (Spot / Hound).
2. Hound's diagonal-pair gait term, +1.2.
3. **Stroke headroom**, +0.7 (about 1/3 of tracking). For each grounded wheel, exp(−(e − e*)² / 0.5²), with e = v_body − ω·r (the sweep the leg supplies) and e* = vx_cmd − 3.0 m/s. This is the driven-wheel analogue of the inline-skating rolling reward, without which that robot shuffled instead of skating.
4. Speed curriculum step 0.25 m/s above 3.44 m/s (both reports), against 0.5 below it.

**Kept, not used:**
- AMP (no reference motions without a phase input, and synthesising stroke data would take days).
- KL or behaviour-cloning regularisation to the previous policy (2402.02868): held in reserve, used only if the gates show low-speed skills being forgotten.
- Clock-based gaits: no phase input is allowed.

Checks: 28 unit tests, GPU training smoke run (all terms live).

### 11.3 Speed-stage gate 2000: result and curriculum fix (22:15)

**Result.** No falls anywhere: the audit, the four old in-range stress schedules, and the new 4–5 m/s `in_fast` run (4/4 falls at the start). Audit 279/307, up from 272. The COM offset at a 5 m/s command fell from 29.6 to 4.5 cm (CG guard). At a 4 m/s command it reaches 3.83 m/s, above the wheel limit, so leg propulsion is starting.

**Bug, with evidence.** The forward cap reached 5.5 m/s by iteration 1000 while the per-second forward tracking stayed at 1.1–1.2 of its weight 2.0, i.e. 55–60 %, below the 0.8 bar. The speed-scaled tracking term (section 11.2) multiplies the reward by up to ×2 at 5.5 m/s, and `command_levels_tracking` compares those inflated episode sums with 0.8 × weight. So the curriculum widened before speed was learned. Symptom: at a 5 m/s command the robot does 2.78 m/s, slower than at 4 m/s. This is the "give up on high commands" failure Hound warns about.

**Fix.** The speed-scaled term also accumulates its *unscaled* kernel per env and episode, and the curriculum reads that, so promotion follows real tracking. The reward stays scaled.

**Relaunch** from speed model_2000 (the best gate: 0 falls). Weights are kept; the curriculum restarts and re-climbs to 3.44 m/s quickly, then advances in 0.25 m/s steps only when real tracking is above 80 %.

### 11.4 v2 interrupted at iteration 1588; second curriculum flaw fixed (23:30)

- **Interruption.** At 22:59:44 the desktop/X session ended ("X connection to :1 broken"), and the session teardown killed the trainer *and* its watchdog. User linger is off, so processes do not outlive the session. The last checkpoint is model_1500; no gate was reached after the relaunch.
- **Flaw, with evidence.** Even with unscaled tracking, the forward cap rose 3.0 → 5.25 m/s by iteration 1500, while v1 model_2000 tracked 5 m/s at only 2.78 m/s. The legged_gym rule promotes on *fleet-average* tracking, and most envs get easy sub-3.44 commands, so the average passes even when the top speeds are not tracked.
- **Fix.** Above the wheel limit, forward promotion uses the **top-band relative error**: the error of envs commanded at 0.75 × cap or more, from the organisers' `XTerraVelocityCommand` band metrics. Promote if it is below 20 % with at least 500 band samples. The 20 % is the Lee et al. 2405.01792 success criterion; Margolis 2205.02824 likewise promotes per command cell. Below 3.44 m/s the average rule is unchanged. The band error is logged as `Curriculum/command_levels/band_x_rel_err`.
- **Continue.** Warm start from v2 model_1500 (`deploy_speed_v3`, 8500 iterations). The curriculum restarts, climbs to 3.44 on the average rule, then opens only as the top band is tracked.

### 11.5 v3 restarted from the best stable checkpoint (23:45)

- The v3 start gate (= v2 model_1500) showed **8 in-range Terrain falls**: fwd+steer 3/4, mixed 2/4, in_fast 3/4. v1 model_2000 had 0. The flawed curriculum (section 11.4) had pushed v2 into untracked 5–5.25 m/s commands and cost stability. By rule C, the stage restarts from the best stable checkpoint, **v1 model_2000**, as `deploy_speed_v4` with both curriculum fixes (unscaled tracking, top-band promotion).
- **Process isolation.** The 22:59 kill happened because training ran inside the Claude desktop app's cgroup scope (`app-com.anthropic.Claude-*.scope`), which systemd tears down when the app exits. Trainer, watchdog and TensorBoard now run as their own transient user units (`systemd-run --user`, `xt-*.service`), and user lingering is enabled (user approval), so they survive the app and the session ending.

### 11.6 Stall at obstacles under high commands: command ramp (2026-11-25 00:00)

**Evidence.** The user saw it in Terrain.py, and the new stall timer in `terrain_stress.py` confirms it on v1 model_2000 (4 seeds). Stall means commanded above 0.5 m/s while moving below 0.3 m/s.
- Under 4–5 m/s commands the robot is stuck **6.2 s per 40 s run on average (max 17.8 s), 4.5 s of it right after an obstacle contact**.
- At commands up to 3.4 m/s: ≤ 1.1 s (≈ 0 at obstacles).
- It restarts when the command drops (the schedule switches to 3 m/s), so restarting from a standstill straight into a high command is the weak spot.

**Source.** KAIST Hound (2312.17507, 6.5 m/s): 75 % of episodes start from rest and the command ramps up over the first second; "without the ramp the robot learns to stand still".

**Fix.** `DeployRampVelocityCommand` (`mdp/commands.py`), used only by the speed stage:
- After every resample, vx and vy ramp linearly to the new value over 1 s. The ramp starts from 0 at an episode start and from the previous command otherwise.
- 20 % of envs per resample keep instantaneous steps, so sudden joystick changes stay trained (research review, section 2.3).
- Yaw, heading control, standing envs, the at-cap and probe lanes, rewards and the curriculum are unchanged. The lanes set the ramp target, and the band metrics see the ramped command.

**Verified:**
- unit test: reaches the target in exactly 1 s, no overshoot;
- GPU env check, 256 envs: ramping envs change at most 0.12 m/s per tick with no jumps, step envs still jump, standing envs stay at 0;
- play mode unchanged.

The gate now logs stall time per stress schedule.

**Restart.** `deploy_speed_v5` from v1 model_2000, the best stable checkpoint. It combines both curriculum fixes with the ramp.

### 11.7 v5 gate 2000: the crawl, the fast-turn flip and the third curriculum flaw (2026-11-25 01:45)

**Evidence.** The user's Terrain.py session on v5 model_2000 showed long crawls at about 1 m/s under 4.5–5 m/s commands, and a flip at 5.5 m/s during a hard right turn. Both were reproduced headless (`terrain_stress.py`, new schedules `in_fast_long`, `in_fast_hardturn`, `in_fast_yaw`, `in_fast_wz`, 6–8 seeds; outputs in `analysis/audit/deploy_speed_v5/diag_terrain_0125/`).

1. **The gate missed the crawl.** The stall timer only counts motion below 0.3 m/s, so a 0.7 m/s crawl under a 5 m/s command counted as moving. New crawl metric: forward command above 1 m/s, held for at least 2 s, with forward body speed below half of it.
   - Crawl seconds, v5 2000 against v1 2000: in_fast 19.1 vs 17.5 per 40 s; in_fast_long 42.1 vs 29.3 per 75 s; in_fast_hardturn 15.9 vs 11.0. The ramp did not fix it.
2. **The crawl is a deliberate policy state, not a blockage.** Comparing samples with a command of at least 3.9 m/s, crawling against tracking:

   | | crawling | tracking |
   |---|---|---|
   | body speed | 0.70 m/s | 4.16 m/s |
   | wheel speed | 8 rad/s (≈ 0.7 m/s at the rim, so no slip) | 38 rad/s |
   | thigh speed | 0.7 rad/s (legs nearly still) | 2.5 rad/s |
   | height | 0.420 m (tall stance) | 0.391 m |
   | touching an obstacle within the last 0.1 s | 62 % of samples | 12–16 % |

   Terrain.py at gamma 1 places obstacle bands every 0.9 m, so once it crawls it keeps touching obstacles and keeps crawling. Training shows the same: `band_x_rel_err` is 0.89–0.97. Robots commanded above 3.44 m/s move at about 10 % of the command.
3. **Why the policy crawls: the reward has no slope back to speed.**
   - Forward tracking is `exp(-err^2 / 0.25)`: 0.018 at 1 m/s error, about 0 beyond. `stroke_headroom` (sigma 0.5) and `diagonal_pair_gait` are also about 0 in the crawl.
   - The obstacle, CG and smoothness penalties are all lower at low speed.
   - So once a disturbance (turn, shove, impact) drops the speed by more than about 1 m/s, nothing pays to re-accelerate: a local optimum.
4. **The flip: the commanded turn exceeds the robot's physical turn limit.**
   - Wheel half-track t = 0.198 m. CoM height h = 0.354 m (22.9 kg, default pose, computed in MuJoCo).
   - Static rollover at a lateral acceleration of g·t/h = **5.47 m/s^2** (static stability factor, NHTSA). With Terrain.py's 10 kg payload at +14 cm, about 4.9 m/s^2.
   - Friction circle: a_lat ≤ μg, which is 2.9 m/s^2 at the training floor μ = 0.3.
   - The user's flip: 5.5 m/s × 1.01 rad/s = 5.6 m/s^2, past both limits; no policy can follow that command.
   - Training samples vx up to 5.5 and wz up to ±1.5 independently, so it asks for such turns too (up to 8.25 m/s^2).
   - Reproduced at gamma 1: 1/8 falls in `in_fast_yaw` (hit an obstacle 0.09 s before, at 4.5 m/s), 0/8 with the governor below. Small sample: the crawl keeps the robot below the 4 m/s trigger most of the time.
5. **Third curriculum flaw.** The top-band check reads only `env_ids`, the handful of envs resetting on the check step. Every promotion (3.75 → 5.5) came from a check reading 0.005–0.18, while the fleet value is about 0.9.

**Fixes (only the speed stage; physics, MJCF and the obs/action contract unchanged):**
- **A. Capped linear forward progress.** Extreme Parkour (Cheng et al., arXiv 2309.14341, Eq. 2) tracks speed with `min(<v, d>, v_cmd)`, linear up to the command and capped, so moving faster always pays until the command is met.
  - Body-frame form, normalised to [0, 1]: `clamp(v_x, 0, vx_cmd) / vx_cmd`, paid when `vx_cmd > 1 m/s`. Weight 2.0, the forward exp term's weight.
  - Crawling at 0.7 of 5 m/s then earns 0.28 against 2.0 for tracking. The exp term keeps precision near the target.
- **B. Lateral-acceleration command envelope** (friction circle plus static stability), `|wz| ≤ a_lat_max / |vx|`, with a_lat_max = 2.94 m/s^2 = 0.3·g. That is the training friction floor, and about 0.6 of the worst-payload rollover limit.
  - It binds only above |vx| = 1.96 m/s, so turning in place and low-speed yaw are unchanged. At 3.44 / 4.5 / 5.5 m/s the yaw limit is 0.85 / 0.65 / 0.53 rad/s.
  - Applied to the training command after the ramp (every env, heading envs included).
  - Applied in the exported policy's command clamp, so an infeasible command from the deploy stack is reduced to the feasible turn instead of being attempted.
- **C. Curriculum: pool the top-band statistics** of every env reset since the last check, not just the envs resetting on the check step. Promotion needs the pooled relative error below 0.2 (Lee et al. criterion, unchanged).
- **D. Gate:** the stress test reports crawl seconds. The speed-stage gate adds `in_fast_long` and `in_fast_yaw`. Rule A now also needs crawl in in_fast / in_fast_long not to grow.

**Restart.** From v5 model_2000, the best checkpoint: 0 in-range falls and 4.54 m/s at a 5 m/s command on flat ground. The curriculum restarts with fix C.

**Verified before the restart:**
- 41/41 unit tests pass, 4 of them new. The progress values are linear and capped. The envelope clips only fast frames. The exported policy applies the envelope per history frame and leaves slow frames untouched. With pooling, a single lucky check (5 % error) no longer promotes against a 90 %-error window; the legacy rule would have promoted.
- GPU env, 256 envs: the largest |vx·wz| over 250 ticks is 2.943 m/s^2, exactly at the envelope. The progress reward is live and the observations are finite.

**Launched 01:30** as `deploy_speed_v6`, 6000 iterations, ≈ 2.75 h.
- Units: `xt-speed-v6` and `xt-watchdog-v6` (`outputs/diag/run_watchdog_v6.sh`: export with `--lat-acc 2.943`, stress adds `in_fast_long` and `in_fast_yaw`).
- v5 stopped at iteration ~2880. The gate-0 row of v6 is v5 model_2000 with the export envelope, so it isolates what the envelope alone does.

### 11.8 Flip hunt inside the trained range, and the user's priorities (2026-11-25 02:00)

**User direction.**
- The 5.5 m/s hard-turn flip was a deliberate extreme; such commands will not be sent on hardware.
- Flip fixes must be minimal. Never lower the stance or height for stability: an earlier attempt did and the trunk touched the ground. Do not touch the robustness, speed or stability already achieved.
- **The priority is the stall/crawl**: around obstacles the robot must keep the commanded speed.

**Flip hunt.** New `in_random` schedule in `terrain_stress.py`: 60 s of random joystick-like commands inside the trained range at gamma 1. Every 1.5–5 s it picks forward, forward+yaw, lateral, turn-in-place, heading steps, stop or mixed; vx up to 5.5.
- v5 model_2000 with the export envelope: **0/36 falls**, max tilt 32.5°.
- The same without the envelope: **0/36 falls**, max tilt 18.7°.
- So inside the commands we will actually send, there is no flip to fix, and nothing posture-related changes. The export envelope is optional; the training-command envelope stays, because it only removes physically impossible samples.

**Crawl by commanded speed** (24 traced random runs, v5 model_2000; fraction of time below half the command, 2 s after a change):

| command | crawl |
|---|---|
| 1–2 m/s | 0.1 % |
| 2–3 m/s | 8.2 % |
| 3–3.44 m/s | 22.5 % |
| 3.44–4.5 m/s | 50.5 % |
| 4.5–5.5 m/s | 80.7 % |

The crawl grows with commanded speed and is already present at 3 m/s.

**v6 watch.** At iteration ~850, self-collision terminations run at about twice v5's rate at the same stage (1.1–1.6 against 0.4–0.8 per log window), and episodes are shorter (≈ 850 vs 950 steps). This is judged at gate 2000 (audit self-contact checks plus stress self-collision). If it persists there, rule C applies.

### 11.9 Falls on obstacle sequences; the user's "slow down, then catch up" idea (2026-11-25 03:35)

**Fixed-speed straight runs.** 60 s at gamma 1, 8 seeds per speed (`in_speed_<v>` in `terrain_stress.py`; outputs in `analysis/audit/deploy_speed_v6/slowdown/`). Falls per 8 runs, with mean actual speed:

| command (m/s) | 2 | 3 | 3.44 | 4 | 4.5 | 5 | 5.5 |
|---|---|---|---|---|---|---|---|
| gate 0 (v5 2000, crawls) | 0 @1.80 | 1 @2.67 | 1 @3.04 | 2 @2.54 | 1 @1.24 | 0 @0.67 | |
| v6 2000 (no crawl) | 0 @1.77 | 1 @2.62 | 3 @2.95 | 1 @3.44 | 2 @3.80 | 1 @3.93 | 4 @3.41 |

- Long obstacle runs were already a weakness at 3–4 m/s before the stall fix: gate 0 had 4/24 falls at 3–4 m/s, v6 has 5/24.
- Falls follow bursts of contacts: 5–13 obstacle contacts in the 2 s before most falls.

**Test of the idea: command-level emulation on the same seeds, at 3.44 / 4 / 4.5 / 5 m/s (32 runs per row).**

| trigger | falls | mean actual speed (m/s) | triggers per min |
|---|---|---|---|
| none (v6 2000) | 7 | 2.95–3.93 | – |
| any obstacle contact (oracle), cap 2.0 m/s for 1 s, ramp back 1.5 m/s^2 | 1 | 1.83 (always slow: Terrain.py obstacles every ~0.9 m) | 14 |
| IMU pitch/roll rate > 2.0 rad/s, cap 3.0 for 1 s | 5 | 2.90–3.42 | 12 |
| IMU pitch/roll rate > 1.5 rad/s, cap 3.0 for 1 s | 1 | 2.84–3.07 | 26 |

- **IMU separability:** in normal fast driving the rate exceeds 1.5 rad/s only 5.6 % of the time, and 2.0 rad/s only 2.2 %. Every fall was preceded by a 1.5 rad/s jolt 0.36–1.42 s earlier.
- **Caveats:**
  - n = 8 per speed. 7/32 against 1/32 is p ≈ 0.05.
  - The 1.5 rad/s variant holds about 3 m/s most of the time, so it may be no better than simply commanding about 3 m/s.
  - A 20-seed confirmation is running: baseline vs the IMU slow-down at 4 and 5 m/s, against a fixed 3 m/s command.

**20-seed confirmation (03:36).** Seeds 0–7 reproduce the 8-seed runs exactly.

| condition | falls | mean actual speed (m/s) |
|---|---|---|
| baseline, 4 m/s command | 3/20 | 3.44 |
| baseline, 5 m/s command | **10/20** | 3.89 |
| IMU slow-down (pitch/roll rate > 1.5 rad/s → cap 3.0 m/s for 1 s, release 1.5 m/s^2), 4 m/s command | 2/20 | 2.99 |
| IMU slow-down, 5 m/s command | **0/20** | 3.08 |
| plain 3 m/s command | 2/20 | 2.62 |

- At 5 m/s, 10/20 against 0/20 (Fisher p < 0.001).
- Against the plain 3 m/s command, the slow-down is as safe or safer at 14–18 % more speed.
- **The user's idea is validated as a command-level governor on v6 model_2000.** It is not applied; that waits for the user's decision.

### 11.10 v6 gate 4000: high-friction yaw regression; v6 stopped (2026-11-25 03:40)

- Audit 274 → 254. Lost: the turn-in-place at 1 rad/s checks on mu 1.0 and 1.6, the organisers' explicit high-friction yaw test. Torque over 75 % for 70–74 % of the time, tilt RMS 0.18, vx drift 0.33–0.38 m/s, self-clearance 1.0–1.2 cm, height changes.
- Gained: top speed 4.48 m/s, fwd 5 m/s 4.75. Crawl stays about 0.
- Rule C: stopped; best = v6 model_2000. The cause is to be found with evidence before any relaunch.

### 11.11 v7 plan: IMU slow-down in the export, 6 m/s cap, turn-in-place lane (2026-11-25 05:50)

The user approved (2026-11-25 ~05:20): apply the slow-down, push the cap to 6 m/s without losing stability/robustness, and keep the 2000-iteration gate procedure running overnight.

**1. IMU slow-down governor, deploy side** (`scripts/export_deploy.py --slowdown 3.0,1.0,1.5,1.5`, class `GovernedPolicy`).
- Evidence: 11.9 emulation on v6 2000, 20 seeds. At 5 m/s, falls went 10/20 → 0/20 (Fisher p < 0.001), mean speed 3.89 → 3.08 m/s. A plain 3 m/s command gave 2/20 at 2.62 m/s.
- What it does: when the newest |roll rate| or |pitch rate| in the policy's own observation exceeds 1.5 rad/s, cap vx at 3.0 m/s. Hold for 1 s after the last trigger, then release at 1.5 m/s². The cap of each step is remembered, so every history frame carries the command applied at that time. Reverse, vy and wz are untouched.
- Contract: 360-d in, 16-d out is unchanged. `final_nogov.pt` is saved alongside as the fallback. `deploy.yaml` records `slowdown_governor`.
- Equivalence: same seeds as the emulation give identical trigger, hold and cap. Trajectories only drift apart 5–7 s in (float32 vs float64 rounding during the release ramp, 0.01 m/s).
- Tests: `TestSpeed3AndGovernor`, 44/44 pass.
- It addresses the CG sway at obstacles: the robot reaches the second and third obstacle of a sequence at ≤ 3 m/s.

**2. Gate 4000 regression evidence (v6).**

| μ 1.6 turn-in-place | v6 2000 | v6 4000 |
|---|---|---|
| hips near 0 | 0.34 | 0.84 rad |
| torque > 75 % fraction | 0 | 0.73 |
| height error | 2.8 cm | 7.5 cm |
| self-clearance | 3.2 cm | 1.0 cm |

- The command envelope was constant from iteration 1000 (x cap 5.5, wz 1.5, per TensorBoard), so this was not a curriculum change. It is forgetting of a rarely sampled skill.
- Turn-in-place with |wz| > 0.5 at μ > 1 is about 2 % of samples (|vx| < 0.25 is about 7 % of the uniform x range).

**3. Task `Deploy-Speed3`** (= Speed2 plus two changes).
- (a) Forward cap 6.0 m/s, through the same pooled top-band curriculum (a 0.25 m/s step opens only when pooled relative error < 0.2).
- (b) Turn-in-place rehearsal lane: 10 % of free envs per resample get vx = vy = 0 and |wz| ~ U[0.5, yaw cap]. This is rehearsal of the forgotten skill, the same idea as legged_gym's standing envs.
- No reward, physics, posture or observation change.

**4. Launch.**
- Warm start from v6 model_2000, 8000 iterations (≈ 3.7 h).
- Persistent user unit `xt-watchdog-v7` (`outputs/diag/run_watchdog_v7.sh`):
  - starts or resumes the trainer by run name, so it also recovers after a reboot;
  - at every 2000-multiple: audit, governed export, and stress (`in_` + `in_fast_long`, `in_fast_yaw`, `in_random`);
  - load capped at 6 + 8 workers, run in sequence. The 05:00 freeze came from about 50 simulation processes at once; that is now forbidden.
- Gate rules as before, plus a turn-in-place watch on μ 1.0/1.6: hips, torque and self-clearance must not fall below v6 2000.

#### 11.11a Exported-governor validation (v6 2000, 20 seeds, low load)

| 60 s fixed command | no governor | governor (export) | governor (emulation, 11.9) |
|---|---|---|---|
| 5 m/s: falls | 10/20 | 5/20 | 0/20 |
| 5 m/s: mean speed | 3.85 | 3.06 | 3.08 |
| 4 m/s: falls | 3/20 | 3/20 | 2/20 |
| 4 m/s: mean speed | 3.36 | 2.96 | 2.93 |

- The export and the emulation are the same logic (11.11 equivalence check). The 0/20 vs 5/20 difference is sampling luck, not a defect.
- Pooled over both: at 5 m/s, governed 5/40 vs 10/20 (Fisher p ≈ 0.003). At 4 m/s there is no benefit (5/40 vs 3/20).
- Claim, corrected: the governor cuts falls at 5 m/s commands by about 3×. It does not remove them, and it does not help at 4 m/s.
- Self-contact (robot-robot pairs only, see below), runs that did not fall: 6/27 runs (366 ticks) without the governor vs 1/32 runs (3 ticks) with it. A fixed 3 m/s command: 0/18. The governor also cuts obstacle-strike self-contact.
- In-range flip hunt with the governor: 2/24 (v6 2000 without it: 1/24). Within noise.
- **Metric bug fixed** in `outputs/diag/terrain_stress.py`: `self_collision_ticks` counted wheel contacts with the moving (mocap, body ≠ 0) obstacles as self-collision. Every run showed 300–800 "self-collision" ticks.
  - It now counts robot-robot pairs only, the same filter that `self_collision_pairs` already used.
  - Earlier gate "self-col n/4" columns are inflated. Use `self_collision_pairs` for them.

#### 11.11b Turn-in-place onset in v6 (turn-only audits on 2000/2500/3000/3500/4000; `analysis/audit/yaw_onset/`)

| μ 1.6, wz +1 | 2000 | 2500 | 3000 | 3500 | 4000 |
|---|---|---|---|---|---|
| hips (rad) | 0.34 | 0.84 | 0.55 | 0.47 | 0.84 |
| torque > 75 % fraction | 0 | 0.53 | 0.21 | 0.01 | 0.74 |
| wz error | 0.40 | 0.53 | 0.16 | 0.19 | 0.27 |
| self-clearance | 3.2 cm | 0.9 cm | 1.5 cm | 1.5 cm | 1.1 cm |

wz −1 at μ 1.6: 2500 is fine, 3000 is bad, 3500 is fine, 4000 is bad.

- **Not gradual forgetting.** The high-friction turn switches between two modes from checkpoint to checkpoint:
  - (i) wheel skid-steer, hips ≈ 0.34, slow (wz error 0.4, the v6 2000 behaviour);
  - (ii) leg-assisted turn, hips 0.5–0.84, high torque, clearance < 2 cm, usually faster (error 0.16–0.27).
- At μ 1.6 the wheels' scrub resistance limits a skid-steer turn, so the yaw-tracking reward pulls toward mode (ii). Better wz tracking generally comes with more hip use (2500 is the exception).
- **Consequence:** the 10 % turn-in-place lane (11.11, 3b) adds more high-friction yaw-tracking reward. By this evidence it would push toward mode (ii), not protect mode (i).
- The lane hypothesis ("rarely sampled → forgotten") is not supported. Decision depends on v7 500/1000 (same audit).

#### 11.11c Body sway in the first 1 s after an obstacle contact (v6 2000, 20 seeds, runs that did not fall)

| Command | no governor | governor |
|---|---|---|
| 5 m/s: pitch / roll RMS | 4.2° / 4.6° | 3.5° / 4.0° |
| 5 m/s: gyro p95 | 1.86 rad/s | 1.44 rad/s |
| 5 m/s: height std | 3.7 cm | 3.3 cm |
| 4 m/s: pitch / roll RMS | 3.7° / 4.7° | 3.4° / 4.1° |
| 4 m/s: gyro p95 | 1.58 rad/s | 1.43 rad/s |

- The governor reduces the sway by 10–22 %. Most of it remains: the sway is mostly roll from single-wheel strikes, which a speed cap does not remove.
- Training-side alternatives for later, not applied: train on Terrain.py-density obstacle bands at speed, or an orientation-rate penalty gated to obstacle contact.

#### 11.11d v7 gate 2000 and checkpoint swings (06:40)

Table: `analysis/audit/deploy_speed_v7/summary.md`, from `summary.py`. Stress here is the governed export, 4 seeds × 8 schedules, robot-robot self-contact only.

| ckpt | audit | stress falls | non-fall self-contact runs | top speed | stand drift | μ 1.6 hips | μ 1.6 wz err |
|---|---|---|---|---|---|---|---|
| v6 2000 | 274 | 2/32 | 1 | 3.90 | 0.0006 | 0.36 | 0.40 |
| v7 1500 | 270 | 2/32 | 0 | 4.02 | 0.066 | 0.30 | 0.28 |
| v7 2000 | 266 | 1/32 | 0 | 3.26 | 0.001 | 0.49 | 0.23 |

- **Verdict at gate 2000: B** (no gate better than the best yet). The stress results are equivalent. The audit is lower and the items it loses change from checkpoint to checkpoint: forward hips, stand drift, idle-axis drift, 4–5 m/s height.
- Same swing pattern as v6 (11.11b). Each checkpoint fixes some items and breaks others.
- **Candidate mechanism, not yet tested:** exploration noise on the legs is large. Leg action std is 0.95–1.45, about 0.24–0.36 rad at the 0.25 position scale. rl_cfg's own note says leg dims once sat at 0.42–0.85. It has not decreased in v6 or v7.
- With entropy_coef 0.01 and adaptive learning rate ~2e-4 (desired_kl 0.01), the deterministic mean is weakly constrained around posture details. Candidate fixes for a later decision:
  - (a) lower entropy_coef for fine-tuning;
  - (b) desired_kl 0.005 (smaller steps);
  - (c) select checkpoints at 500-iteration granularity (now running: `xt-watch500-v7`).
- Before any change, the swings will be compared against the std and KL per checkpoint.

#### 11.11e 12-seed confirmation and the speed curriculum ratchet (07:35)

12 seeds each on in_fast, in_fast_long, in_fast_yaw and in_random, governed exports (`analysis/audit/deploy_speed_v7/confirm/`):

| ckpt | falls / 48 | non-fall real self-contact runs | audit |
|---|---|---|---|
| v6 2000 | 9 | 2 | 274 |
| v7 3000 | 7 | 3 | 276 |
| v7 3500 | **15** | 2 | 279 |
| v7 4000 | 6 | 1 | 272 |

- v7 3000 and 4000 are not significantly different from v6 2000 (Fisher p > 0.4).
- v7 3500 is worse, despite having the best audit score. The audit alone cannot pick a checkpoint; stress at ≥ 12 seeds is needed.
- **No v7 checkpoint is a proven improvement yet. v6 2000 stays the reference best.** v7 turns better at high friction, but its top speed is lower: 3.4–3.6 vs 3.9 m/s.

**Speed curriculum ratchet (measured).**
- `lin_vel_x_max` reached 6.0 by iteration 2000. The pooled top-band relative error was then 0.27–0.29, above the 0.2 promotion bar.
- Mechanism:
  - each check pools about one episode length of resets, so its error is noisy around 0.2–0.29;
  - any check that lands below 0.2 promotes by 0.25 m/s;
  - there is no demotion.

  So noise ratchets the cap up to the maximum.
- Result: 20 % at-cap envs are commanded 5.4–6.0 m/s, while the policy reaches about 3.6–4.3 m/s. The same happened in v6 (5.5 by iteration 1000).
- Candidate fixes for the user's decision (not applied overnight):
  - demotion with hysteresis (promote below 0.2, demote above 0.3);
  - or a longer pooling window so a single noisy check cannot promote.
- With either, the cap would sit where the policy can actually track. That may also reduce the posture swings, since the policy would stop chasing unreachable commands.

#### 11.11f 36-seed decider: v6 2000 vs v7 5000 (08:45)

Governed exports, 36 seeds × in_fast, in_fast_long, in_fast_yaw, in_random (144 runs each):

| | v6 2000 | v7 5000 |
|---|---|---|
| falls | 15/144 (10.4 %) | 18/144 (12.5 %) |
| non-fall real self-contact | 6 | 4 |
| mean speed, in_fast_long | 3.35 | 3.27 |
| audit | 274 | 281 |
| top speed | 3.90 | 3.42 |
| μ 1.6 turn: hips | 0.36 | 0.35 |
| μ 1.6 turn: wz error | 0.40 | 0.28 |

- Fisher p = 0.71. **The robustness is equal.** The 12-seed advantage (4 vs 9 / 48) was sampling noise; 12 seeds is not enough to separate checkpoints whose fall rates are around 10 %.
- v7 5000 passes 7 more audit checks: zero-command and idle-axis drift, 5 m/s tracking, high-friction turn tracking. It is 0.5 m/s slower at top speed.
- Neither checkpoint dominates the other.
- Rule for picking: robustness first (equal), then the organisers' deployability gate (v7 5000), then speed (v6 2000).

#### 11.11g v7 finished (09:12): final table and conclusions

- The full per-checkpoint table is in `analysis/audit/deploy_speed_v7/summary.md`.
- Late checkpoints:

  | ckpt | audit | falls / 32 | top speed |
  |---|---|---|---|
  | 6500 | 250 | 3 | 3.64 |
  | 7000 | 260 | 2 | 3.89 |
  | 7500 | 268 | 2 | 3.71 |
  | 7999 | 273 | 4 | 4.03 |

- **The high-friction turn still flips into the leg-assisted mode in v7.** At 6500 and 7000 on μ 1.6:
  - hips 0.84 rad;
  - torque > 75 % for 66–88 % of the time;
  - self-clearance −0.1 / 0.6 cm (actual leg contact at 6500).

  So the turn-in-place lane does not prevent the flip. It is not a sampling problem. The cause is the yaw-tracking reward at high friction versus posture (11.11b).
- **Conclusions:**
  1. Best checkpoints: v6 2000 (faster) and v7 5000 (better deployability audit and turning). Robustness is equal (36 seeds). Backups: `outputs/exports/deploy_speed_v6_2000/` and `outputs/exports/deploy_speed_v7_5000/`. Both exports carry the IMU slow-down; `final_nogov.pt` is beside each.
  2. No speed gain from v7. The cap reached 6.0 by noise ratcheting (11.11e), while the policy stays at 3.4–4.0 m/s.
  3. Checkpoint quality swings within a few hundred iterations. Selection needs 500-iteration gates plus a ≥ 36-seed stress test.
  4. Proposed next steps, for the user to decide:
     - (a) curriculum demotion with hysteresis;
     - (b) the high-friction turn: bound the yaw-tracking target by what skid-steer can deliver at high μ, or add a posture-conditioned term;
     - (c) lower leg exploration noise or KL for fine-tuning.

### 11.12 Speed ceiling and the curriculum fix (2026-11-25, after v7)

#### 11.12a Evidence: the "top speed" number was measuring the wrong thing

- The audit's `top_speed_0kg` ramps the command to **8 m/s** and runs the raw checkpoint, with no clamp. 8 m/s is outside every trained range, so the 3.4–4.0 m/s in the tables (11.11g) is out-of-distribution behaviour, not the deployed top speed.
- Speed-vs-command sweep, flat ground, no payload (`analysis/audit/speed_ceiling/sweep.json`; mean vx over 4–12 s / best 1 s average):

  | policy | cmd 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 8.0 |
  |---|---|---|---|---|---|---|
  | v6 2000 raw (cap 5.5) | 3.71 | 4.14 | 4.60 | 5.08 | 5.19 | 3.33 |
  | v6 2000 export (clamp 5.5) | 3.71 | 4.14 | 4.60 | 5.08 | 5.07 | **5.10** |
  | v7 5000 raw (cap 6.0) | 3.71 | 4.19 | 4.70 | 5.14 | **3.32** | 2.92 |
  | v7 5000 export (clamp 6.0) | 3.71 | 4.19 | 4.70 | 5.14 | **3.32** | **3.29** |
  | v7 7999 raw (cap 6.0) | 3.77 | 4.20 | 4.71 | 5.13 | 5.47 | 3.04 |

- Findings:
  1. **The deployed v6 2000 reaches 5.1 m/s** at full throttle, not 3.9.
  2. **v7 5000 gives up at its own cap.** Commanded exactly 6.0 (inside its trained range) it drops to 3.3 m/s. Its export clamps at 6.0, so full throttle makes it *slower* than v6 2000. v7 7999 tracks 6.0 → 5.47. The top of the range flips between checkpoints.
  3. **The physical ceiling is near 5.5 m/s.** Above 3.44 m/s (wheel limit 40 rad/s × 0.086 m) the extra speed comes from the legs. At 5.1–5.5 m/s a leg joint is above 75 % of its no-load speed 93–100 % of the time, and torque is above 75 % of its available limit 68–91 % of the time. 6 m/s is at or beyond what these actuators can deliver with any margin.
- Cause of finding 2: the curriculum has no demotion. The cap reached 6.0 while the pooled top-band error stayed at 0.25–0.33 (v7 5000's last window: 0.328). Commands at the cap were unreachable on training terrain, so the policy learned a low-effort "give up" mode there. The 20 % at-cap lane makes that region heavily trained, so the mode is real, not noise.

#### 11.12b Plan

1. **Curriculum demotion with hysteresis.** Above the wheel limit, judge each cap level on the mean pooled band error over at least `k = 3` check windows at that level (~125 iterations), not one window.
   - Promote one fine step (0.25) when the mean is below 0.20 (unchanged bar).
   - Demote one fine step when the mean is above 0.30.
   - Between 0.20 and 0.30, hold.
   - Floor 5.0 m/s (the team's top-speed floor), so demotion can never take away speed v6 already has.
   - After any level change the window list restarts.

   Sources: Margolis 2205.02824 (grid curriculum demotes failing cells); legged_gym promotes and demotes terrain levels symmetrically. The goal is that the cap tracks what the policy can actually do, so no unreachable "give up" region forms at the top.
2. **Export clamp = the checkpoint's own curriculum cap** (read from `xt_curriculum` in the checkpoint when `--vx-max` is not given), so the deployed clamp never exceeds what was trained.
3. **Measure the deployed top speed.** The gate audits the clamped export (`final_nogov.pt`: clamp, no governor, so the other 300 checks stay comparable). The gate also runs the speed sweep and flags any checkpoint where commanding more gives less speed.
4. **Immediate deploy fix, no training:** re-export v7 5000 with a 5.5 clamp, so full throttle gives 5.14 m/s instead of 3.3.

Expected result of a run with (1): a cap that settles where the band error stays below 0.30 (about 5.5–5.75), no give-up mode, and a deployed top speed of about 5.1–5.5 m/s. Expectation stated plainly: (1) will **not** reach 6 m/s. Per 11.12a(3), the actuators don't allow it with margin.

#### 11.12c Implemented and checked (2026-11-25 11:20)

- **Curriculum hysteresis.**
  - Added `band_level_decision` and the `x_band_demote_err`, `x_band_min_windows` and `x_band_floor` parameters of `command_levels_tracking`.
  - New task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed4` = Speed3 + (0.30, 3 windows, floor 5.0).
  - Unit tests:
    - one lucky window does not promote;
    - promotion on the 3-window mean;
    - demotion above 0.30, never below 5.0;
    - hold in 0.20–0.30;
    - a simulated v7 error trace does not sit at 6.0.

    50/50 tests pass.
  - A 330-iteration smoke run (256 envs) ran cleanly. The level windows are saved in the checkpoint's `xt_curriculum` state, so a resume keeps them.
- **Export clamp.** `export_deploy.py` now defaults `--vx-max` to the checkpoint's own curriculum cap and warns if a larger clamp is asked for.
- **v7 5000 re-exported with a 5.5 clamp** (`outputs/exports/deploy_speed_v7_5000_clamp55/export/`).
  - Sweep: 4.0 → 3.71, 5.0 → 4.70, 5.5 → 5.14, 6.0 → 5.15, 8.0 → **5.10 m/s** (was 3.29). No give-up.
  - 36-seed stress: identical to the 6.0-clamp export (18/144 falls), because the stress schedules command at most 5.5. Robustness is unchanged.
  - Also, the stress test never commanded the 6.0 corner, which is why it never saw the give-up mode.
- **v8 watchdog** (`outputs/diag/run_watchdog_v8.sh`, unit `xt-watchdog-v8`, written, not started). Every 500 iterations it runs:
  - export (clamp = checkpoint cap);
  - an audit of the clamped export;
  - the speed sweep, flagged when more command gives < 0.9× the speed;
  - a 4-seed stress test.

  Decision gates stay at 2000.

### 11.13 Falls on obstacles at speed: evidence and plan (2026-11-25, proposed; nothing trained yet)

#### 11.13a How the robot falls (36-seed stress test, `analysis/audit/deploy_speed_v7/confirm/*_s36.json`)

| Mechanism | v7 5000 (18 falls) | v6 2000 (15 falls) | Signature |
|---|---|---|---|
| A. Front trip on an obstacle | 10 | 13 | Pitch reaches 70°. A front wheel (later the hip) is on an obstacle with its top at 5–10 cm, within 0.1 s before the fall. The command was 4.5–5 m/s, but speed had already dropped to 1–2 m/s. There were 1–9 impacts in the 2 s before. |
| B. Roll over an obstacle under a rear wheel | 2 | 0 | Roll reaches 70°; an RL/RR wheel was on an obstacle 0.01–0.09 s before. |
| C. Roll after a push, no obstacle nearby | 6 | 2 | Roll reaches 70°, 0.25–1.4 s after a 250 N push, at 1.4–3.6 m/s, often while turning. |

Physics of A: the obstacle tops (5–10 cm) are about the wheel radius (8.6 cm). A wheel can't roll up a step that high, so a wheel strike at speed acts like hitting a wall, and the body pitches forward over that wheel. The actor is blind (proprioception only), so it can react only after contact. At 5 m/s the rear wheels reach the same obstacle ~0.1 s (5 policy steps) after the front wheels.

#### 11.13b Why training doesn't teach this: three gaps between training and Terrain.py

1. **Exposure.**
   - Terrain.py streams obstacles ahead of the robot forever. At a 5 m/s command that is about 76 obstacle contacts per minute (70 s runs, 125–224 m driven).
   - Training uses static 8 × 8 m tiles: a 10 × 3 grid, 80 × 24 m, half of it boxes, with a 25 m flat border.
   - A 5 m/s episode covers ~100 m in 20 s, so after the first 1–2 s it is mostly on other tiles or on the flat border.
   - Training falls are rare (`fell_over` ≈ 0.04–0.09 per logging window).

   Estimate, not yet measured: most high-speed training time is spent off the obstacle tiles.
2. **Friction.**
   - Terrain.py (γ = 1) re-samples each wheel's friction every 2.5–4 s, in 0.15–1.25 with split μ across wheels.
   - Training samples 0.3–1.6 once per episode.

   Mechanism C (roll after a push at speed) is the case where one side slides.
3. **Obstacle height.** Box heights are scaled by terrain level. The mean level is ~6, so most boxes are ≤ 8 cm; Terrain.py has up to ~10 cm.

#### 11.13c Plan, one step at a time

0. **Measure the exposure** (no training, ~15 min). Instrument a play rollout of the training env and log obstacle contacts per minute, binned by commanded speed and by on-tile vs border. The rest of the plan depends on this number. If high-speed envs already see ~70 contacts per minute, gap 1 is wrong and I come back to you.
1. **An obstacle field that matches Terrain.py at speed** (the main change, targets A and B).
   - Grid large enough that a 5 m/s episode stays inside it.
   - Boxes on most tiles, heights up to 12 cm reaching the top rows.
   - Target exposure: ≥ 60 contacts per minute at ≥ 4 m/s.
   - The obstacles and rewards are unchanged; only how often the policy meets them at speed changes.

   Source: legged_gym and the wheeled ANYmal (2405.01792) learn obstacle negotiation purely from exposure under a terrain curriculum, with no obstacle reward. It failed here only because exposure collapses at speed.
2. **Per-wheel friction re-sampled every 2.5–4 s, 0.15–1.6** (interval event, targets C). This is plain domain randomization to cover the evaluation distribution.
3. **Training forward cap fixed at 5.5 m/s = the deployed clamp.** No speed curriculum, so the cap can't ratchet and confound the result.
4. **Warm start from the submitted v7 5000.** 4000 iterations (~1.75 h), gated every 500 iterations by the existing gate: audit, speed sweep, 4-seed stress. A 36-seed stress test confirms the best checkpoint.

Success criteria against v7 5000:
- long fast runs ≤ 4/36 falls (was 10/36);
- total ≤ 9/144 (was 18/144; Fisher test);
- audit ≥ 274 checks;
- deployed top speed ≥ 5.0 m/s;
- no posture change: stance height and hips stay where they are.

Expected result, stated plainly: fewer A and C falls at 4.5–5 m/s, but not zero. A blind policy can't avoid a wheel-radius-high obstacle; it can only learn to absorb the strike (front leg folds back under the impact, rear legs brace) instead of pitching over.

### 11.14 The user's idea: legs as an active suspension to keep the CG steady (2026-11-25, analysis only)

**Idea (user).** Around obstacles the CG swings wildly, which also trips the slow-down. If the legs worked as a suspension, absorbing each impact without much change in speed or CG height, the body would stay steady and speed could be pushed higher.

#### 11.14a Measured (v7 5000 clamp 5.5, 8 traced long fast runs, 151 obstacle contacts; `analysis/audit/suspension/impact_response.py`)

| | No obstacle (1 s windows) | Within 1 s after a contact |
|---|---|---|
| Body height swing, speed ≤ 3.5 m/s | 2.1 cm | 5.3 cm |
| Body height swing, speed > 3.5 m/s | 2.1 cm | 4.7 cm |
| Peak roll/pitch rate, ≤ 3.5 m/s | 0.93 rad/s | 1.52 rad/s |
| Peak roll/pitch rate, > 3.5 m/s | 1.19 rad/s | 1.65 rad/s |
| Calf motion, ≤ 3.5 m/s | 0.09 rad | 0.41 rad |
| Calf motion, > 3.5 m/s | 0.55 rad | 0.64 rad |

- **The user's observation is right.** A contact raises the body's height swing about 2.5× and its attitude rate about 40–60 %.
  - 83 of 151 contacts push the attitude rate above 1.5 rad/s, so they trip the governor and cost speed.
  - The robot spends 56 % of the time within 0.5 s after a contact.
- **The legs already act as a partial suspension at rolling speed.** At ≤ 3.5 m/s the calves give 0.41 rad on impact, versus 0.09 rad on flat ground. But that doesn't keep the body steady.
- **Above 3.5 m/s the legs are the engine.** The calves move 0.55 rad even with no obstacle (the stroking gait), and at 5 m/s leg joints are above 75 % of their no-load speed 93–100 % of the time (11.12a). There is little spare leg motion left for suspension at top speed.

#### 11.14b Reasoning

- **Physically favourable.**
  - Per corner, the mass below the knee (calf + wheel) is 1.3 kg, against ~28 kg of body with the 10 kg payload: about 1:20. A typical car is about 1:10.
  - A compliant leg passes only a small share of a wheel strike to the body.
  - The legs are already springs: PD stiffness 40 N·m/rad with damping only 1 N·m·s/rad, a lightly damped spring. The missing part is the **damping and the setpoint motion**, which only the policy can supply. That is the active-suspension / "sky-hook" damper idea from vehicle dynamics (Karnopp et al., 1974): damp the body's motion against an inertial reference, not against the road.
- **What "stable CG" must mean.** Every fall is a rotation: pitch or roll reaches 70°. None is a height drop by itself. So the target is **body attitude (pitch/roll rate) together with height**, not height alone. The horizontal CG position is already rewarded (`cg_circle`, `cg_rate`).
- **Limits.**
  1. The tallest obstacles (8–10 cm) are about the wheel radius (8.6 cm). Such a strike is mostly *horizontal*, so a vertical-only suspension can't absorb it; the leg must yield backward and up (hip/knee).
  2. The policy is blind and runs at 50 Hz, so it reacts 1–2 ticks after contact: 0.1–0.2 m of travel at 5 m/s. The passive spring takes the first milliseconds.
  3. At ≥ 4.5 m/s, suspension motion competes with propulsion for the same joints.
- **Expected benefit.** Smaller attitude peaks at impacts mean:
  - fewer governor triggers, so speed is kept through obstacles;
  - less carried-over motion when the next contact arrives, so fewer type A and C falls (11.13a).

  This helps most up to ~4–4.5 m/s. By itself it cannot raise the actuator-limited top speed (~5.5 m/s).
- **How not to do it.** A hand-written suspension wrapper in the exported policy that edits leg targets after the actor would feed actions back into the actor's `last_action` input that it never saw in training. That is out of distribution, and unlike the governor it changes the action, not just the command. Rejected.

#### 11.14c How to implement it (learned)

1. **Prerequisite: exposure (11.13c step 1).** A reward can only shape the response to impacts the policy actually meets at speed.
2. **Ride-quality term, sky-hook style.**
   - Penalise squared body roll/pitch rate and vertical velocity relative to the ground under the robot.
   - Today `ang_vel_xy_l2` is −0.05, which is negligible, and `nose_down_rate` (−0.4) covers pitch-down only.
   - Proposed: a roll/pitch-rate penalty with its weight set so it is ~10–15 % of the tracking reward in impact windows (to be calibrated from the logs, not guessed).
   - Keep the base-height ±5 cm deadband: that 5 cm is the suspension travel.
   - Joint-pose penalties are already masked during stumble windows, so the legs are free to fold.
3. **No reward on leg motion itself.** It would invite flailing; the body-side objective is enough.
4. **Measure with the same tool.** Targets for impact windows:
   - median height swing ≤ 3.5 cm (from 5.0);
   - median peak attitude rate < 1.5 rad/s (from ~1.6), so the governor fires on far fewer than 83/151 contacts.

   Then the 36-seed falls, the audit, and the speed sweep.

**Order:** run 1 = exposure + friction (11.13c), measured with this tool. Run 2 = the ride term, warm-started from run 1's best, if impact peaks are still high. One change per run, so each effect can be attributed.

#### 11.14d Ride-term gating and calibration (measured before run B)

- **Ungated, the term mostly penalised exploration noise.**
  - Deterministic v7 5000 in the run-B env: −1.5 × mean excess = 3 % of the forward reward.
  - Training smoke run (stochastic leg actions): the term equalled the forward-tracking reward.
- **`stumble_reflex` windows are too rare to gate on.** They need 3 frames of horizontal > 2× vertical force and were open only 1.9 % of steps. At speed a strike lasts 1–2 frames. The reflex reward itself logged 0.0000.
- **Gate used instead: edge strike** (`dt.edge_strike`, new sensor `wheels_edge_contact`, `reduce=maxforce` with normals). A wheel's strongest terrain contact pushes > 30 N along a normal tilted > 45° from vertical. That marks a box edge, not traction, whose normal stays vertical.
  - Gate open fraction with v7 5000: flat tiles 2.7 %, rough heightfield 26.6 % (steep 10 cm bumps), box tiles 40.9 %. It discriminates.
  - The window is held 0.6 s, the measured settling time.
- **Weight**, calibrated at run-B launch on run A's selected checkpoint (`calibrate_ride.py`): weight = −0.12 × gate fraction × forward reward / gated excess, clipped to [−3, −0.2].
  - So inside impact windows the term costs ~12 % of the forward reward.
  - On v7 5000 this gives −3.0.
  - In a training smoke run at −3.0 the gated term was 19 % of the forward reward (stochastic actions), no longer dominant.

### 11.15 Runs A and B (launched 2026-11-25 13:38, user-approved)

**Exposure check before launch** (`analysis/audit/suspension/exposure.py`, v7 5000 policy, 512 envs, 20 s; commands ≥ 4.5 m/s):

| | on obstacle tiles | other tiles | flat border |
|---|---|---|---|
| Speed3 env (v7's training) | 21.5 % | 29.7 % | 48.7 % |
| Run A env | **71.6 %** | 27.0 % | **1.3 %** |

**Run A** — `xTerra-Mjlab-Velocity-Dhav1w-Deploy-ObstacleFast`:
- 100 × 60 m grid, 4 of 6 columns boxes (same density and 2.5–12 cm heights), off-grid time-out reset;
- per-wheel friction 0.15–1.6 re-sampled every 2.5–4 s (was once at startup, shared by all wheels);
- command fixed at −1.5..5.5 m/s;
- warm start v7 5000, 2501 iterations at 1.89 s/iteration (≈ 79 min).

**Run B** — `…-Deploy-Ride`: run A + the gated ride term. Warm-started from run A's selected checkpoint, 2501 iterations.

**Chain** (`outputs/diag/run_chain_v9.sh`, unit `xt-chain-v9`, reboot-safe):
1. Run A with gates every 500 iterations.
2. `select_best.py`: rank by 4-seed falls, then audit, excluding give-up or top speed < 5.0. The top 3 get a 12-seed stress test; fewest falls wins.
3. Calibrate the ride weight.
4. Run B, then the same selection.
5. 36-seed stress on both winners, comparable with v7 5000's 18/144 and v6 2000's 15/144.

Outputs: `analysis/audit/obstacle_v9/`, `analysis/audit/ride_v10/`.

#### 11.15a Run A result (15:22)

- Training curves were flat from ~iteration 300. The 12-seed selection picked **iteration 500** (1/48; iterations 1000 and 1500: 6/48 and 5/48).
- **36 seeds: 10/144 falls**, against 18/144 for v7 5000 (p = 0.16) and 15/144 for v6 2000.
  - Paired on identical seeds: v7 fell and A survived 16 times; the reverse 8 times.
- **By mechanism** (11.13a):

  | Mechanism | v7 5000 | Run A (iteration 500) | Reading |
  |---|---|---|---|
  | C, push-roll | 6 | **0** | p = 0.03. The per-wheel friction change worked. |
  | A, front trips | 10 | 9 | Unchanged. Exposure alone did not teach the robot to absorb a wheel-radius strike. |
  | B, rear rolls | 2 | 1 | |

  The remaining trips are exactly what run B's ride term targets.
- Deployed top speed 5.37 m/s (v7 5000: 5.15). Audit 278/307 on the clamped export.
- Run B launched 15:13 from iteration 500, calibrated ride weight −2.46: gate open 35 % of steps (flat 3.9 %, rough 30 %, boxes 42 %).

#### 11.15b Run B result and the impact response (19:35)

- **Interruption.** The PC rebooted at 16:06. The chain resumed run B from checkpoint 1600 and it finished.
  - The reboot cleared `/tmp/claude-1000`, so the stress test's lock file failed: gates 1500–2500, B's selection and B's 36-seed run all failed.
  - Fixed: `terrain_stress.py` now creates the directory and imports `os` at module level. Re-run at 19:08–19:32.
  - Separately, one audit scenario at gate 2500 read `scene_flat.xml` while another worker was rewriting it (a pre-existing race); that is why it shows 261/284.
- **Selection:** iteration 500 (12 seeds: 2/48; 2500: 3/48; 1500: 4/48).
- **36 seeds**, same seeds for all:

  | | v6 2000 | v7 5000 | A 500 | **B 500** |
  |---|---|---|---|---|
  | Falls / 144 | 15 | 18 | 10 | **9** |
  | Trips | 5 | 8 | 9 | **6** |
  | Push rolls | 4 | 7 | 0 | 2 |
  | Rear rolls | 6 | 3 | 1 | 1 |
  | Flat top speed (m/s) | 5.10 | 5.15 | 5.37 | 5.23 |
  | Audit (clamped export) | — | — | 278 | 276 |

  - B vs A: p = 1.0 (9 vs 8 discordant seeds).
  - B vs v7: p = 0.10 (14 vs 5 discordant seeds).
- **Impact response** (8 traced long fast runs each; `impact_response.py`):

  | | v7 5000 | A 500 | **B 500** |
  |---|---|---|---|
  | Peak roll/pitch rate after an impact at > 3.5 m/s (median / p90) | 1.65 / 2.90 | 1.84 / 2.29 | **1.20 / 1.72** |
  | Impacts tripping the governor (> 1.5 rad/s) | 55 % | 52 % | **19 %** |
  | Time above 1.5 rad/s | 3.8 % | 2.6 % | **0.6 %** |
  | Peak rate with no obstacle | 1.19 | 1.17 | **0.75** |
  | Body height swing after an impact | 4.7 cm | 5.7 cm | 6.7 cm |
  | Mean / median speed through the course | 3.33 / 3.13 | 3.35 / 3.22 | **3.65 / 3.85** |

- **Reading.** The ride term did what the user's suspension idea predicted. The body's attitude is much steadier at impacts, and the policy lets the body ride up and down within the ±5 cm height deadband instead of rotating. That is a suspension trading attitude for travel. The governor fires on 19 % of impacts instead of 52–55 %, so the robot keeps ~0.3 m/s more mean speed (+0.6 m/s median) through the obstacle course.
- Falls are at A's level (9 vs 10; trips 6 vs 9), not yet lower than A in a statistically clear way. The overall gain over v7 5000 (18 → 9) is borderline (p = 0.10).
- **Best model now: B 500** (`analysis/audit/ride_v10/500/export/final.pt`).

### 11.16 Smoothness, power, CG height and low-speed trips: analysis of the submitted B 500 (2026-11-25, proposal; nothing trained)

**User priorities.** The organisers ask for the least power and the least jerky motion in every case. Also: the CG-height swings, and low-speed trips in unstable states that trigger frequent slow-downs.

#### 11.16a Measurements (`analysis/audit/smoothness/jerk_source.py`, audit of the clamped export)

1. **Steady wheel rolling (≤ 3 m/s forward) is already smooth.**
   - Leg-target rate violations 0–4 %.
   - Height std 0.10–0.19 cm, against the 1.8 cm limit.
   - Leg power 3–8 W.
2. **Jerk appears wherever the legs do the work:**
   - sideways 0.5–1 m/s: 65–73 % violations;
   - turning at 3 m/s: 88 %;
   - turning in place: 27–36 %;
   - leg-driven speed 4–5 m/s: 85–100 %.
3. **It is not chatter.**
   - Only 4–15 % of the step-to-step target change reverses sign on the next step.
   - Only 1–6 % of the target power is above 8 Hz.
   - The dominant frequency is 2.5–3.8 Hz everywhere: the stepping or stroking rhythm itself.

   So action filters, Lipschitz-constrained policies (2410.11825) or CAPS temporal and spatial smoothness losses (Mysore et al., ICRA 2021) would remove at most that small share. They would also add lag to the impact reactions. Not chosen.
4. **The knee is the bottleneck.**
   - The calf motor's no-load speed is 9.5 rad/s, half the hip and thigh's 19 rad/s.
   - Mean calf target rate as a share of the P3O limit (0.5 × no-load speed):

     | Scenario | Calf rate / limit |
     |---|---|
     | Sideways | 91–140 % |
     | Turning at 3 m/s | 104–122 % |
     | 4–5 m/s | 136–222 % |

   - The hip and thigh stay well inside their limits.
   - Commanding the knee faster than its motor can follow saturates the PD loop: torque spikes, wasted power, jerk.
5. **Power has no real weight in training.** `joint_power` earns −0.004 per second, about 0.1 % of the forward reward. `action_rate_l2` (−0.8 per second) is dominated by exploration noise.
6. **CG height.** Steady driving is fine. After an obstacle impact the body swings 6.7 cm (v7: 4.7 cm). The ride term damped pitch and roll, and the policy moved the disturbance into heave.
7. **The leg-lift reflex never fired.** `stumble_reflex` (weight +2.0) earned 0.001–0.002 per second in v7 and v10. Its detector (3 frames of horizontal force > 2× vertical) almost never triggers (11.14d).
8. **The remaining "high-speed" trips are not high-speed impacts.**
   - In all 7 of B's obstacle falls the speed *at the fall* was 1.2–2.5 m/s, with 4–10 impacts in the previous 2 s (one at 1.45 m/s had none logged in that window).
   - The front wheel was against a 7–9.7 cm obstacle (≈ the 8.6 cm wheel radius) while the command was still 4.5–5.5 m/s.
   - So it is a low-speed trip in a disturbed state: the rear wheels keep driving into a blocked front wheel and the body pitches over it.
   - A single wheel-radius strike at 5 m/s is indeed beyond a blind policy's reaction. These are not that.

#### 11.16b Proposed changes (warm start from B 500; every term is zero in the regime that already works)

- **Run C — smoothness, power, heave:**
  1. **Joint-specific rate hinge** on leg targets: Σ relu(|Δtarget|/dt − 0.5 × v_nl,joint)² with per-joint v_nl (calf 9.52, hip/thigh 19.03). It is the audit's P3O constraint as a soft penalty: zero below the limit, so rolling is untouched, and it pushes knee work onto the thigh, which has 2× headroom. Same form for joint acceleration.
  2. **Leg mechanical power penalty** Σ relu(τ·q̇) over leg joints, calibrated to ~5 % of the forward reward. Wheels are excluded: they are the efficient propulsion path.
  3. **Heave added to the gated ride term:** relu(|v_z| − 0.15 m/s)² in the same impact window, to stop the attitude-for-heave trade.
- **Run D — trips:** re-trigger `stumble_reflex` with the validated edge-strike detector, so lifting a blocked front leg pays at 1–2.5 m/s. At 1.5 m/s a 0.1 s lift covers 15 cm of travel, which is feasible.

**Acceptance for each run** (12-seed run-off, then 36 seeds, against B 500):
- falls ≤ B;
- impact governor trips ≤ B;
- flat top speed ≥ 5.0 m/s;
- smoothness and power improved in the audit.

**Known tension.** At 4–5 m/s the knee strokes run 1.4–2.2× the limit. Full compliance there may cost top speed unless the policy moves propulsion to the thigh. The hinge is soft, the 5.0 m/s floor is enforced at selection, and the trade-off will be measured, not assumed.

## 12. Roadmap after B 500: hardware curve → motor/sensor DR → forces anywhere → speed (2026-11-28, proposal; nothing trained)

Four stages, in this order. Each stage:
- makes one change;
- warm-starts from the previous stage's accepted best;
- keeps every randomisation from earlier stages switched on;
- is gated every 500 iterations under the user's IMPROVED / STALLED / DEGRADED rule.

New difficulty is always introduced through one mechanism, described in 12.2, with an anchor lane of robots that never see it. Hardware: RTX 4090, run B took about 1.9 s per iteration with 4096 envs × 24 steps, so 1,000 iterations ≈ 32 min.

### 12.1 What the official curve changes (measured from `handover/baselines/`, B 500 / candidate)

**The curves** (joint side, motoring; DC = training law):

| joint speed | hip/thigh DC → official | knee speed | knee DC → official |
|---|---|---|---|
| 0 rad/s | 40.0 → 38.7 N·m (−3 %) | 0 | 80.0 → 77.4 (−3 %) |
| 4 | 31.6 → 38.7 (1.2×) | 2 | 63.2 → 77.4 (1.2×) |
| 8 | 23.2 → 38.7 (1.7×) | 4 | 46.4 → 77.4 (1.7×) |
| 12 | 14.8 → 34.4 (2.3×) | 6 | 29.6 → 68.9 (2.3×) |
| 16 | 6.4 → 24.9 (3.9×) | 8.5 | 8.5 → 44.6 (5.2×) |
| 19.0 / 24.3 | 0 / 16.8, 0 | 9.5 / 12.15 | 0 / 33.5, 0 |

- The official curve is weaker only below 0.6 rad/s (hip/thigh) or 0.3 rad/s (knee), by at most 3 %.
- Peak mechanical power is 419 W vs 190 W per joint. **This is not a small perturbation at speed.**

**Where it matters:**
- **Audit:** every scenario at ≤ 3 m/s, lateral, yaw and turn gives the same value under both laws.
- **All 31 checks the candidate fails are in that low-speed regime**, so the curve neither causes nor fixes them.
- Only fwd_4/5, top speed and push_moving_5mps change.

**What changes at speed** (audit, candidate, DC → official):

| scenario | vx (m/s) | leg power (W) |
|---|---|---|
| fwd_5mps | 4.76 → 4.72 | 245 → 276 |
| top speed, 0 kg | 5.23 → 5.31 | 269 → 308 |
| top speed, 10 kg | 5.12 → 5.09 | 301 → 358 |
| push_moving_5mps | 4.31 → 4.66 | (better) |

Speed probe at 5.5 m/s (DC → official):
- calf speed p95: 0.89 → 1.04 of DC no-load at 0 kg, 0.92 → 1.12 at 10 kg;
- calf power: 192 → 234 W at 0 kg, 195 → 263 W at 10 kg;
- torque saturation: 16–29 % → 0–3 %.

**Diagnosis: B 500 over-drives its legs on the real motor.**
- It was trained on a motor that could not follow its knee targets, so it learned exaggerated targets.
- On the official curve the joints follow them: +13–34 % leg power for ±0.1 m/s.
- On hardware that means more violent leg motion (the PDF's "heavy leg use") and worse COT.
- **This, not speed, is the first reason to fit the curve.**

**The next wall:**
- On the official curve the calf at 5.5 m/s already runs at 9.9–10.7 rad/s, which is 0.81–0.88 of the official no-load speed (12.15).
- That is the same utilisation the DC calf had at about 5.0 m/s.
- With today's gait the knee wall moves to roughly 6 m/s, not beyond, which agrees with the handover's 5.8–6.3 m/s estimate.

**Terrain** (24 seeds × 3 schedules):
- falls 3/72 on DC (2 + 0 + 1) vs 5/72 on the official curve (3 + 0 + 2);
- mean full-throttle speed 3.51 vs 3.63 m/s;
- **the seeds that fall are entirely different under the two laws.**

At about 5 % fall probability, 72 runs cannot separate 3 from 5 (rough 95 % interval for 5/72 is 1–11). Fall gates therefore use 48 seeds per schedule, and continuous metrics lead (trips/min, time back to speed, minimum height).

**Code that assumes the DC law:**
1. `soft_torque_limit` reward (weight −5, 0.75 × available torque) uses hard-coded DC sat/v_nl (`mdp/deploy_terms.py:33`). Decision in 12.3.
2. `deploy_audit.py` joint-speed, target-rate and joint-acceleration thresholds scale with the DC v_nl. Keep them: on the official curve they are stricter than necessary, so passing them is conservative.
3. `deploy.yaml` actuator block (`mjlab_writer.py`): must still describe the DC law, so `Terrain.py`'s default stays unchanged. Phase 0 checks this.
4. `Terrain.py` in `xterra_ultimate_test` still has only the DC law (no xterra2026 option). The evaluation-side law is still the open question.

### 12.2 One mechanism for every new difficulty: anchored, edge-tested ADR

The handover's Phase 1 compares a 100-iteration reference window (iterations 0–100) against later windows. That comparison is confounded:
- **Terrain ramp.** A warm start (and also `--resume`: terrain levels are not in `_xt_speed*`) restarts every robot at terrain level 0. Robots climb at most one row per 20 s episode (≈ 42 iterations), so reaching the 10th row takes ≥ 400 iterations. The reference window is measured on easy terrain, and later windows on harder terrain, at the same time as `a` rises.
- **Policy drift.** The policy keeps changing during fine-tuning independently of `a`.
- **Diluted edge.** A fleet average over U(0, a_max) dilutes the edge that ADR (Akkaya et al. 1910.07113) is meant to test.

**Fix: concurrent control instead of a historical reference.**
- **Anchor lane:** 20 % of robots, re-drawn at each reset, always get the stage's difficulty parameter at 0 (`a = 0`, DR severity 0, no extra forces). This also guarantees the old dynamics stay in every batch.
- **Edge bin:** robots with parameter in [p_max − 0.1, p_max].
- **Advance p_max by 0.1** when, over the last 100 iterations, the edge bin vs the anchor lane shows:
  - falls and self-collisions ≤ 1.3 × anchor + 0.02;
  - each tracking term ≥ 0.95 × anchor;
  - band error ≤ anchor + 0.03.

  Otherwise hold. Minimum 100 iterations per level (≈ 3 min). If a level is held 400 iterations: stop, report, and propose rolling back to that level's start checkpoint with 0.05 steps.
- **Persistence:** the state lives under `_xt_speed_*` so `--resume` keeps it. Logged per bin as `Curriculum/<stage>_pmax`, `.../edge_*`, `.../anchor_*`.
- **Episode statistics per bin** are read in the curriculum term from the reward manager's episode sums and the termination flags of the resetting envs. This is the same pattern as `command_levels_tracking`.

### 12.3 Stage 1: fit the official leg curve (task `Deploy-HwShift`, warm start `submission/final_weights.pt`)

- **Actuator:** `XtBlendDcMotorActuator`, as specified in handover §6 Phase 0:
  - motoring-side limit (1 − a)·DC + a·official, with the official curve scaled by force_limit / nominal;
  - braking and wheels stay DC;
  - `xt_alpha` is a `param_name`, updated in place, so the fused hip+knee group (same delay config) sees it.
- **Sampling:** at every reset, a ~ U(0, a_max) for 80 % of robots and a = 0 for the anchor 20 %. 12.2 controls a_max. The forward cap stays fixed at 5.5. Rewards, terrain, DR, lanes and PPO are run B's (entropy 0.01; `XT_WARM_STD_SCALE` / `XT_ENTROPY_COEF` unset).
- **Decision needed: `soft_torque_limit` under the blend.**
  - **Option A, keep DC.** It is a strict "one change". But for an a = 1 robot at 8.5 rad/s it penalises everything above 6.4 N·m that the motor can legally give (44.6 N·m). It acts as a hidden power regulator that would also block Stage 4 speed.
  - **Option B, recommended:** the soft limit follows each robot's blended curve. The PDF's derating rule is about the real motor (75 % of what it can give). The power concern is handled explicitly instead: a gate criterion now, and a calibrated power term later if the gate shows power rising.
  - Phase 0 measures both on B 500 at a = 1: share of total reward, leg power.
- **Phase 0 (no training):**
  - unit tests: a = 0 is bit-identical to `dc_motor_clip`; a = 1 equals `scripts/_actuator.py` xterra2026 from one shared table; braking and wheels unchanged; in-place update reaches the fused tensor in a built env; `deploy.yaml` is identical to Ride's;
  - flattened cfg diff vs `Deploy-Ride`;
  - 1024-env sanity with B 500 at a_max = 0 and 1: falls, tracking, band error, per-joint torque-limit hit fraction, leg power;
  - copy the gate tools into `outputs/runc/` with this PC's paths.
- **Gates** (every 500 iterations and at a_max = 0.5 and 1.0): the handover gate under both laws, plus:
  - **leg power** at fwd_5mps / top speed 0 kg / top speed 10 kg under the official curve must not exceed the candidate's 276 / 308 / 358 W. Target: back toward the DC figures (245 / 269 / 301 W) at equal or better speed;
  - **calf speed p95** at 5.5 m/s under the official curve reported (over-drive indicator; 1.04 / 1.12 today).
- **Acceptance:**
  - **official curve:** falls ≤ candidate on the same 48 seeds; audit ≥ 276 with no lost check; flat top speed ≥ 5.33 m/s; trips/min not up; leg power as above;
  - **DC law:** falls ≤ candidate, audit ≥ 276, no lost check.
- **Length:** ~10 levels × 100–250 iterations + 300–500 consolidation ≈ 1,300–3,000 iterations ≈ 0.7–1.6 h.
- **End distribution:** U(0, 1) plus anchor until the organisers say which curve their simulation uses. If hardware only: U(0.7, 1) with a 10 % anchor.

### 12.4 Stage 2: motor and sensor randomisation (task `Deploy-HwDR`, warm start Stage 1 best)

The gap between training and `Terrain.py`'s own DR (`xterra_ultimate_test/scripts/_ps_dr.py`, modes ps / extreme):

| parameter | training now | Terrain.py ps / extreme | proposal (range at severity s = 1) |
|---|---|---|---|
| leg kp, kd | none | ±20 % / ±25 % | × U(0.75, 1.25), per robot, kp and kd independent |
| effort (legs + wheels) | none | ±10 % / ±15 % | × U(0.85, 1.15); scales the blended curve too (force_limit / nominal) |
| motor torque noise ("motor noise") | none | none | per-step multiplicative N(0, σ), σ = 5 %, plus ±0.5 N·m bias per episode. **Assumption until the organisers' sweep scatter (P5–P95) is known.** |
| link mass / inertia | payload only | ±5 % / ±8 % | × U(0.92, 1.08) on robot links |
| joint damping (legs, wheels) | none | ±10 % / ±15 % | × U(0.85, 1.15) |
| wheel torsional / rolling friction | **none: training forces wheel condim 3** (`FULL_COLLISION`) | eval MJCF condim 6 (0.02 / 0.01); Terrain spin 0.003–0.05, roll 0.001–0.025 | condim 6 with Terrain's extreme ranges. Phase 0 first measures the cost per iteration and B's wheel top speed under it. |
| observation noise | 1× | 1× / 1.5× | scale × U(1, 1.5) |
| encoder bias | yes | 0.02 / 0.03 rad | widen to 0.03 if below |
| actuation delay | 1–4 physics steps (5–20 ms) | 0–2 ms, +20 ms on 25 % | already covered; unchanged |

- **One scalar severity s ∈ [0, 1]** scales every width above, the same idea as Terrain's gamma. It grows by 12.2 with a 20 % anchor at s = 0.
- **Gates:** the Stage 1 gates, plus `Terrain.py` at gamma 1 in its extreme DR mode (48 seeds), plus the audit under the extremes (kp/kd 0.75 and 1.25, effort 0.85).
- **Acceptance:** no regression vs Stage 1 at s = 0 (anchor bin, nominal audit); fewer falls than Stage 1 under the extreme DR.

### 12.5 Stage 3: forces in any direction at any point, wheels included (task `Deploy-Forces`, warm start Stage 2 best)

- **Today:**
  - one event (`lateral_push_impulse`): base only, horizontal only, applied at the CoM (no torque);
  - 50–300 N × 0.08–0.12 s every 4–8 s; 70 % lateral.
  - `foot_impulse` (sphere-uniform direction on chosen bodies, CoM only) exists in `domain_randomization.py` but no deploy task uses it.
- **Proposal: a new event that keeps the current push and adds three more channels.**
  - **(a) Base, 3-D, off-CoM.** Direction uniform on the sphere (vertical included). Application point uniform on the trunk box; torque r × F is applied through `write_external_wrench_to_sim`, so roll, pitch and yaw kicks appear. Same 50–300 N × 0.08–0.12 s.
  - **(b) Legs and wheels.** A random body among thigh / calf / wheel, sphere-uniform direction, 0–F_leg N, 0.05–0.2 s, off-CoM point on the body. Wheel kicks while rolling included. F_leg up to 100 N at s = 1 (static wheel load ≈ 56 N). **The magnitude needs the user's or the organisers' target.**
  - **(c) Sustained base force:** 20–60 N for 1–3 s (drag or tether), any horizontal direction.
- **Introduction:** the 12.2 ADR on a force-severity scalar with a 20 % anchor (only the old push).
- **Interaction to watch:** the governor triggers on roll/pitch rate > 1.5 rad/s, and off-CoM pushes will trigger it more. Trips/min is gated.
- **Audit (test-only additions to `deploy_audit.py`):**
  - wheel kick sideways at 3 and 5 m/s;
  - downward push on a corner;
  - yaw-torque push;
  - leg kick while standing with 10 kg.

  Each scenario checks: no fall, no self-collision, back to command within N s.
- **Acceptance:** the new scenarios pass; nothing lost elsewhere; Terrain falls not up.

### 12.6 Stage 4: speed without losing yaw, stability or robustness (task `Deploy-HwSpeed`, warm start Stage 3 best; discuss before starting)

- **Cap:** the Speed5 hysteresis cap curriculum, 5.5 → 7.0 m/s, promote < 0.20 over 3 windows, demote > 0.30, floor 5.5. Every Stage 1–3 randomisation stays on.
- **If the organisers say hardware only:** band error is computed only from robots with a ≥ 0.7.
- **Yaw protection:**
  - turn-in-place lane (10 %) and lateral-acceleration envelope kept;
  - **any lost audit check in yaw (μ 0.4 / 1 / 1.6), turn_3mps, sideways, push or stand is DEGRADED**, whatever the speed gain.
- **Expected:** about 6 m/s flat with the current gait (12.1, knee at 0.81–0.88 of official no-load at 5.5 m/s).
  - Going beyond means moving work from knee to thigh. The thigh is at 0.40–0.44 of DC no-load, about 0.33 of official.
  - That is a reward change; measure first, propose separately.
- **Speed probe** under the official curve, at 0 / 10 kg, at every gate.

### 12.7 Open questions

1. Organisers: which leg curve does the simulation evaluation use? It decides the end distribution of `a` (12.3) and Stage 4's band statistics.
2. User: `soft_torque_limit` under the blend: A (DC) or B (blended, recommended)?
3. Organisers: scatter of the torque-sensor sweep (P5–P95), to size the motor noise (12.4). The braking-side curve is still unpublished.
4. User / organisers: target forces for legs and wheels (12.5b). The problem statement only specifies 250 N × 0.1 s on the base.

### 12.8 Stage 1 Phase 0 results (2026-11-28 01:50; no training yet)

The approved plan (Akkaya ADR, official curve as the plant, handover §1 rules) replaces 12.2's anchor lane: ADR follows the paper's Algorithm 1 (`mdp/adr.py`, p_b 0.5, m 240, range starts as a point at the calibrated value, boundary episodes also train the policy).

**Built:**
- `xterra_loco/actuator_curves.py`: the single curve table, shared by the test tools and training.
- `assets/dhav1w/xt_curve_actuator.py`: blended motoring side, braking stays DC.
- `mdp/adr.py`.
- `soft_torque_limit(law="plant")`.
- task `xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwCurve`.
- `tests/test_xt_curve.py`. All 85 tests pass, including bit-identity with mjlab's DC law at α = 0 and equality with the xterra2026 test model at α = 1.

**Flattened cfg diff vs Deploy-Ride:** only the two leg actuator classes (every field equal), the ADR event and curriculum, and `soft_torque_limit` law = plant. `deploy.yaml` is identical to `submission/`'s, apart from the export-only governor and clamp blocks.

**B 500, 1024 envs × 60 s, this env** (`outputs/runc/sanity/`):

| | Ride | α = 0 | α = 1 | α = 1, sampled actions |
|---|---|---|---|---|
| falls / robot-min | 0.0098 | 0.0098 | 0.0068 | 0.0078 |
| self-collisions / robot-min | 0.059 | 0.055 | 0.058 | 0.082 |
| top-band rel. error | 0.150 | 0.155 | 0.153 | 0.202 |
| x / y / yaw tracking kernel | 0.84 / 0.93 / 0.90 | same | 0.85 / 0.93 / 0.90 | 0.79 / – / – |
| torque at limit (fraction) | 0.010 | 0.010 | 0.002 | – |
| soft_torque_limit reward / step | −0.063 | −0.062 | −0.026 (plant law); −0.115 with the DC law | – |

- α = 0 reproduces Ride (top-band error 0.150 vs 0.149 in the handover).
- At α = 1 torque beyond the DC limit appears (0.010 vs 0.002), so the official curve reaches the physics through mjlab's fused actuator group.
- **The DC-law soft limit would charge 4.5× more on the real motor**, for legal torque. This confirms `law = plant`.

**ADR calibration** (sampled actions, as in training):
- B 500 succeeds in 0.854 (α = 0) and 0.853 (α = 1) of episodes, with tracking minima x 0.24, y 0.81, yaw 0.66 (5th percentiles).
- Therefore t_H = 0.81 and t_L = 0.68.
- A first calibration on the mean policy (minima 0.35 / 0.85 / 0.75) gave only 0.57 with sampled actions and was discarded.

**Smoke runs:**
- About 1.93 s per iteration; no NaN-guard hits.
- ADR holds α at 0 for ~40 iterations: until the first full 20 s episodes end, only early failures report.
- It then widens 0.1 per buffer at boundary success 0.82–0.85 and reaches α = 1 by about iteration 90.
- The checkpoint carries `_xt_speed_adr`, and `--resume` restores it.

**So the shift itself is short.** B 500 already performs at the α = 1 boundary in training, and nearly the whole run is training on the official curve.

**Current best on the official curve, 48 seeds** (`outputs/runc/best/`; candidate B 500 + hold 0.6):

| measure | value |
|---|---|
| audit | 276/307 |
| top speed, 0 / 10 kg | 5.33 / 5.15 m/s |
| calf power at 5.5 m/s, 0 / 10 kg | 234 / 263 W |
| calf speed p95 at 5.5 m/s, 0 / 10 kg | 1.04 / 1.12 of DC no-load |

| Terrain schedule | falls | mean speed | trips / min | back to speed after a trip (median) |
|---|---|---|---|---|
| cruise55 | 4/48 | 3.55 m/s | 3.6 | 3.4 s |
| stopgo | 0/48 | 2.36 m/s | – | – |
| steer4 | 2/48 | 3.61 m/s | 0.6 | 1.8 s |
