# Paper notes: what we can take for DHAV-Hy

One section per paper: link, what it does, what fits our rules, what to test, what to leave. The source is `PAPER_NOTES.md`; rebuild the PDF with `scripts/build_guide_pdf.sh PAPER_NOTES.md PAPER_NOTES.pdf "DHAV-Hy Paper Notes"`.

Every idea is checked against the fixed rules first:

- One blind policy. The driver gives only velocity commands and cannot switch policies or modes (problem statement: "a single policy is expected").
- The actor takes 360 inputs (6 frames × 60, fixed order) and outputs 16. Privileged information goes to the critic only.
- No change to the robot model or any physical value (masses, limits, gains, action scales).

Measured facts the notes refer to (`CONTEXT.md` section 5):

- The trot tops out near 6.0 m/s.
- The knee runs at 104–108 % of its no-load speed.
- The front thighs are torque-limited for 72–74 % of stance.
- The realistic ceiling is about 7.1–7.3 m/s unloaded.

| # | Paper | Verdict |
|---|---|---|
| 1 | CaT: Constraints as Terminations (arXiv 2403.18765) | Use for self-collision and body contact; style terms off on stairs |
| 2 | Symmetry-guided gait transitions (arXiv 2403.10723) | Method breaks our rules; only reward ideas, as a one-change test |
| 3 | Actuator-constrained RL, KAIST Hound (arXiv 2312.17507) | Main idea already in our simulator; take running starts, the in-network estimator and its benchmarks |
| 4 | Mixture of experts for a blind wheeled-legged quadruped (IEEE 10680005) | Method is policy switching, not allowed; nothing to implement, two small supporting points |
| 5 | AttnWalk: attention and reward-predicted curriculum (IEEE 11695297) | Stairs method, not a speed method. Attention needs more history than our 6 frames; curriculum only as a simplified test; second paper backing the in-network velocity estimator |
| 6 | Jumping control via NMPC and DE optimisation (arXiv 2602.21612) | Not RL (model-based control); nothing to implement, one supporting point on motor limits |
| 7 | MUJICA: multi-skill blind control, Unitree Go2-W (arXiv 2605.13058) | <mark>**Best match for the estimator: same 6-frame history as ours**</mark>. Motor-limit constraint matters for the real run. Not a speed paper; its skill switching is not allowed |
| 8 | Control of wheeled-legged quadrupeds using deep RL, ETH (Springer, CLAWAR 2022) | Abstract only (paywalled). One policy that drives and walks; nothing concrete to take until the full text is read |
| 9 | Hybrid motion control for a wheeled quadruped, Pegasus (IEEE CASE 2025) | Not RL (model-predictive control) at 0.1–0.2 m/s with a driver-set mode; nothing to implement, one supporting point on cost of transport |
| 10 | Search for ways to raise thigh use (Tao et al. arXiv 2609.13289, kickstarting arXiv 1803.03835, APEX arXiv 2505.10022, Rapid Locomotion arXiv 2205.02824) | Commands must stay within reach of the robot: our cap had run 0.7-1.0 m/s ahead. Teacher and action-prior methods tested in MuJoCo and rejected |

**Highest-value items so far**

- <mark>**Velocity estimator inside the actor**</mark>: backed by three papers (3, 5, 7); paper 7 uses the same 6-frame history we have. First architecture change to try after run 23.
- **Hard constraints for self-collision and body contact** (paper 1), matching how the leaderboard scores.
- **Motor-limit use on the real robot** (papers 3, 6, 7): measure it before the dash.

---

## 1. CaT: Constraints as Terminations for Legged Locomotion RL

- **Link:** <https://arxiv.org/abs/2403.18765> (project page: <https://constraints-as-terminations.github.io>)
- **Authors:** Chane-Sane, Leziart, Flayols, Stasse, Souères, Mansard (LAAS-CNRS), 2024.
- **Robot:** Solo-12, legs only, about 1 m/s. Isaac Gym, PPO, 4096 envs, 50 Hz policy.

### What it does

- Each constraint violation `c_i > 0` becomes a termination probability. Constraints include torque, joint velocity, joint acceleration, action rate, body contact and style.
- `δ = max_i p_i^max · clip(c_i⁺ / c_i^max, 0, 1)`. Here `c_i^max` is a moving average of the largest violation in each batch.
- PPO then trains on `reward · (1 − δ)` with `done = δ`: a violation cuts all future return by `δ`. No extra critic and no Lagrange multipliers.
- **Hard constraints** (body or knee contact) use `p^max = 1`. **Soft constraints** ramp `p^max` from 0.05 to 0.25 during training.
- **Results:**
    - **Simulation, flat ground:** torque violations 0.5 % with CaT against 8 % with N-P3O, with higher reward.
    - **Real stairs and obstacles:** success went from 34 % with style terms always on to 79 % (CaT with tracking rewards) and 91 % (CaT with tracking constraints).
    - Hard constraints alone, or plain early termination (ET-MDP), failed to learn at all.

### Useful for us

1. **Self-collision and body contact as hard constraints.**
    - Today they are −2 penalties (`w_self_collision`, `w_body_contact`, `gait_env_cfg.py:133`), which the policy can trade for speed.
    - Any self-collision or fall rules us out of the leaderboard. A hard CaT constraint matches that scoring.
    - It does not limit how fast the legs move, so the expected speed cost is small. That still needs measuring.
2. **Style terms off on the stairs and obstacle terrains.**
    - This is the paper's 34 % → 79 % result.
    - Run 23 still applies `w_hip_dev`, `w_base_height`, `w_stance_width` and the smoothness terms on stairs. Our leaderboard fall was on stairs.
3. **Motor limits as soft constraints (later, careful).**
    - Candidates: `joint_stop_proximity` and the overspeed terms.
    - Thresholds must sit at the actuator model's real limits, not at `overspeed_frac = 0.9`. The knee already runs past no-load speed at top speed, so a tight constraint would take speed away.

### Implementation notes (checked in our code)

- rsl_rl stores `dones` as bytes (`rollout_storage.py`, `.byte()`), so a fractional `δ` would silently become 0. Storage needs float dones; GAE already uses `1 − dones` in float.
- Give the CaT dones to PPO only. The logger and curriculum need the real dones, or the fall and episode statistics break.
- Keep the `c_max` averages and the `p_max` schedule in `_xt_speed*` env attributes so `--resume` restores them.
- The paper's decay rate for the `c_max` average is not given in its HTML text; check the PDF.

### Leave out

- Tracking as a constraint: it bounds the speed error, and we want the highest forward speed.
- Hard-only CaT and ET-MDP: both failed to learn in the paper.
- Its PPO settings: about the same as ours.

### Test plan

- One change: CaT on self-collision and body contact only.
- 400 iterations from the same start checkpoint.
- Judge with the `eval_battery.py` self-collision and fall counts and with `speed_probe.py`.
- Style terms off on stairs is a separate one-change test.

---

## 2. Symmetry-guided RL: free gait transitions at varying speeds

- **Link:** <https://arxiv.org/abs/2403.10723> (read: <https://arxiv.org/html/2403.10723v4>)
- **Authors:** Ding, Chen, Katz, Gan (Syracuse University); v4, February 2026.
- **Robot:** Unitree Go2, 12 joints, legs only. Isaac Gym, PPO, 50 Hz.
- **Speeds tested:** hardware 0.8 m/s only; simulation ±2 m/s.

### What it does

- **One MLP** ([512, 256, 128], ELU) produces trot, bound, half-bound and gallop.
- **The gait is a command.** The actor gets 52 inputs: proprioception, a per-leg clock `sin 2πφ_i`, four gait phase offsets and the stance ratio `[β, 1−β]`. The joystick picks the gait.
- **Gait period and duty factor from speed:** `T = a_T(1 + b_T δ |v*|) e^(−c_T |v*|)` and the same form for `β`, with `v* = v_x / √(g l)`.
- **Rewards:** all of the form `−w(1 − e^(−kx))`, summed as `max(0, 1 + ...)`:
    - **Temporal:** no foot force in swing and no foot speed in stance, following the clock.
    - **Morphological:** legs with equal phase offsets should have equal joint angles.
    - **Time reversal:** the clock is flipped for backward commands.
- **Results:**
    - Gait changes within about 0.5 s; velocity converges within about 1 s.
    - Without the morphological term, cost of transport rose 30–50 % (2.86 → 4.15 at 0.2 m/s) and contact-timing error went from about 0.2 to 0.4.
    - No top speed per gait, no transition speeds, and no high-speed data.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| One network for all gaits | Yes | A single policy |
| Gait chosen by the driver | **No** | The driver gives velocity only; choosing a gait is toggling modes |
| Clock and gait offsets as actor inputs | **No** | Changes the fixed 360-d input; the hidden evaluator only knows our `deploy.yaml` layout |
| Clock generated inside `final.pt` | Grey area | Internal state, not sensor data. Needs the organisers' written OK (same question as the heading hold) |
| Gait picked from speed inside the wrapper | Avoid | Hand-coded mode switching; could be judged policy switching |
| Gait rewards, phase given to the critic only | Yes | The actor stays 360-d; the gait has to emerge from proprioception |

### Useful for us

1. **A speed-dependent gait from rewards only, without a clock.**
    - The trot tops out near 6.0 m/s, with the knee past no-load speed and the front thighs torque-limited.
    - A bound or half-bound above about 5 m/s might share the stroke differently between legs. It may also hit the same motor limits; the paper has no evidence either way.
    - Test:
        - Above a command threshold, pay the front pair, and the rear pair, for touching down together.
        - Fade out `w_diagonal_stroke` there, since it pushes for a trot.
        - Add duty-factor and air-time targets that depend on speed, adapted from the paper's formula.
    - **Risk:** a bound pitches the body more with 10 kg on top, and one fall on the real dash scores zero.
    - **Evidence against:** paper 3 (KAIST Hound) reached 6.5 m/s with a diagonal-pair gait reward and only 6.0 m/s without it. Run this test after the paper 3 items.
2. **The morphological term, against drift.**
    - Pay left/right mirror legs for matching joint angles, to reduce the left-right bias behind our drift.
    - Pair only mirror legs. Front and rear legs may not be geometrically equal.
    - It overlaps with the mirror augmentation already on, so the expected gain is small.

### Leave out

- The clock input, time reversal (needs the clock), and driver-chosen gaits.
- Its PPO and randomisation settings: ours are already wider.

### Test plan

- One change at a time, 400 iterations from 10,100.
- Judge with `speed_probe.py`, `gait_probe.py` (stance per leg, landing position) and cruise at 0 and 10 kg.
- Before keeping any change, run `eval_battery.py` for falls.

---

## 3. Actuator-constrained RL for high-speed quadrupedal locomotion (KAIST Hound)

- **Link:** <https://arxiv.org/abs/2312.17507> (read: <https://arxiv.org/html/2312.17507>)
- **Authors:** Shin, Song, Ji, Park (KAIST), December 2023.
- **Journal version:** IEEE Robotics and Automation Magazine 32(2), 49–59, June 2025, titled "Reinforcement Learning for High-Speed Quadrupedal Locomotion With Motor Operating Region Constraints": <https://pure.kaist.ac.kr/en/publications/reinforcement-learning-for-high-speed-quadrupedal-locomotion-with/> (DOI 10.1109/MRA.2024.3487322).
- **Source read:** the arXiv preprint and the full journal article (PDF supplied by the user). Where they differ, these notes follow the journal.
- **Robot:** KAIST Hound, 45 kg, 12 leg joints, no wheels. RaiSim, policy trained at 100 Hz, 400 parallel robots, about 6 hours of training.
- **Speeds reached:**
    - **Treadmill:** 6.5 m/s, held for 35 s; 7 m/s failed.
    - **Outdoor track:** 100 m from a standing start in 19.87 s, peak 5.9 m/s, nine runs with no fall. This needed the policy to be run at 1 kHz (see results).
    - **Power:** 838 W at 6.5 m/s (cost of transport 0.29 in the preprint).
    - **Stride at top speed:** one cycle is 0.25 s; the foot is on the ground for about 0.07 s of it (read from its Figure 8).

### What it does

- **Motor operating region in training.** Each motor's torque is clipped to its voltage-limited torque-speed region: `−V_bus ≤ (R/K_t)·τ + (1/K_v)·ω ≤ V_bus`.
- **One policy** ([256, 128, 64]) with a state estimator trained at the same time ([256, 128], Ji et al.). The estimator outputs body linear velocity, foot height and contact probability, which are fed to the actor with the raw observations.
- **Rewards** (weights from its Table I):
    - **Gait (+1.2):** paid when one diagonal pair is in stance and the other pair is in swing (a trot). The reason given: without it, motor power was biased to one side and the robot's speed was limited by one saturated motor.
    - **Total reward:** `r = r_positive · exp(0.2 · r_negative)`, so penalties scale the positive reward down and never make it negative.
    - **Foot clearance (−10):** swing-foot height error, weighted by foot speed.
    - **Contact velocity (−6.0):** foot vertical speed squared, in the step just before touchdown.
    - **Smoothness:** action rate (−2.5) and action second difference (−0.8). Without them the real robot vibrated.
    - **Tracking weights** (linear 6.0, angular 3.0) are raised gradually during training.
- **Curriculum:**
    - Commands start at U(−0.3, 1.5) m/s and widen to U(−1.4, 7.0) m/s.
    - 75 % of episodes start from a stop, with the command ramped over the first second.
    - 25 % start from the previous episode's final state, with the command at most 2 m/s away from the previous one.
- **Randomisation:** body mass, inertia and centre of mass (ranges not given).
- **Ablation** (its Table II, best treadmill speed):

| Variant | Best speed (m/s) |
|---|---|
| Full method | 6.5 |
| Without gait reward | 6.0 |
| Without the light foot | 5.5 |
| Trained with the flat (box) torque and speed limits | 4.5 |

- All four variants reached 6.5 m/s in simulation. On the real robot, the one trained with flat limits fell at 5 m/s. Below 4 m/s the torque stays inside the real motor region, so there is no difference; the gap to reality grows above about 3.5 m/s.
- **Soft ground and control rate (journal only):**
    - On the polyurethane athletics track, the policy run at its training rate of 100 Hz stalled or fell. The authors put this down to the softer, deforming surface.
    - The same network run at 1 kHz, with no retraining, finished the 100 m nine times out of nine.
    - On the treadmill, running the 100 Hz network at 200 Hz or 1 kHz raised the reward at high speed and made no difference at low speed.
- **Violations during training (journal only):** the share of torque commands outside the motor region rises as the command range widens, then settles at a low level. The second-difference smoothness term also pushes the policy to stay inside the region.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| Torque-speed limit in training | Already there | `DcMotorActuatorCfg` in `dhav1w_constants.py` (linear droop), read by training and evaluation |
| Estimator inside the network, fed from the 360-d input | Yes | Input stays 360, output 16, no state between calls. It is an architecture change: commit it with its weights and adapt `export_final.py` |
| Estimator outputs as extra actor observations | **No** | Changes the 360-d input |
| 100 Hz policy | **No** | The problem statement fixes 50 Hz |
| Changing or randomising the torque curve | **No** | Our rule 1: actuator limits and torque curves stay as given |

### Useful for us

1. **Running starts for part of the episodes.**
    - Run 23 starts every episode from rest (`twist.init_velocity_prob = 0.0`, `gait_env_cfg.py:226`).
    - The paper starts 25 % of episodes from the previous final state. Those robots spend the whole episode at speed, so the top band gets more samples.
    - Test: `init_velocity_prob` about 0.25, keeping the 20 % instant full-stick starts from rest (playbook rule 13).
2. **Estimator inside the actor.**
    - A small head predicts base linear velocity and foot contact from the 360-d history, trained against simulator truth, and feeds the actor layers.
    - Our policy has no velocity measurement, and tracking at speed and drift both depend on knowing it.
    - Medium effort: new actor class, export support, same-commit rule. Not for run 23, which uses the stock MLP.
3. **Warning for the real dash: do not live on the edge of the torque curve.**
    - The paper's policy without the motor region ran 6.5 m/s in simulation and fell at 5 m/s on hardware.
    - The README says our curve's endpoints are real but the line between them is an approximation. Our knee runs at 104–108 % of no-load speed at top speed.
    - Keep `w_joint_overspeed` and `w_joint_stop` on. Before the real run, report the share of time each motor spends near its limit (`motor_probe.py`).
4. **Benchmarks to compare against.**
    - Hound's stride cycle at top speed is 0.25 s. Compare with ours in `gait_probe.py`.
    - 100 m in 19.87 s from standing, peaking at 5.9 m/s, is a reference for the dash time we can expect at similar top speed.
5. **Keep the diagonal gait reward, and check our load balance.**
    - Removing the gait reward cost the paper 0.5 m/s. This supports `w_diagonal_stroke` and weakens the case for the bound test in paper 2.
    - The paper's reason is our situation: its speed was capped by one saturated motor. Ours has the front thighs torque-limited for 72–74 % of stance while other joints have margin.
    - Check with `motor_probe.py` and `gait_probe.py` whether load is uneven between front and rear legs. If it is, a term that evens out thigh torque across the four legs is a candidate speed gain.
6. **Soft ground is a risk for the real dash.**
    - Their policy worked on a treadmill and failed on a soft track at its training rate. Our dash is on a football field, and our policy is fixed at 50 Hz, so the 1 kHz fix is not open to us.
    - Keep `soft_ground` randomisation on (contact time constant 0.02–0.08 s) and keep the grass test in `robust_suite.py` as a gate before the real run.

### Already in run 23

- Torque-speed model in training and evaluation.
- Landing: `soft_landing` (peak impact force) and `touchdown_slip`. The paper's contact velocity term targets the same thing; add it only if `gait_probe.py` shows hard landings.
- Action rate and second-difference smoothness terms.
- Command curriculum to 7.5 m/s with ramps and a leash; payload and COM randomisation.

### Leave out

- Its reward weights: tuned for a 45 kg legged robot at 100 Hz.
- The light foot: hardware, not ours to change.

### Test plan

- **Running starts:** one change, 400 iterations from 10,100. Judge top speed with `speed_probe.py` and the standing start with the launch test in `robust_suite.py`, since fewer starts from rest could hurt the launch.
- **Estimator:** a separate branch and run, compared with the stock MLP at equal iterations on speed and `drift_check.py`.

---

## 4. Deep RL in a mixture of experts control system for blind wheeled-legged quadrupedal locomotion

- **Link:** <https://ieeexplore.ieee.org/document/10680005>
- **Authors:** William Zhang, Ke Wang; IEEE conference paper, 2024.
- **Robot:** "Wheely", a low-cost blind wheeled-legged quadruped (leg joints position-controlled, wheels velocity-controlled, like ours). Isaac Gym, rsl_rl PPO, 2048 robots.
- **Evidence:** simulation only; the authors state it was not tested on a real robot. The reward table and terrain table did not come through in the page text, so reward weights are not recorded here.

### What it does

- **Separate expert policies,** one per terrain type: stairs, smooth slopes, rough slopes, flat ground.
- **A selector network** reads the last 5 s of robot state, predicts the terrain type, and switches to that terrain's policy. It is trained separately by supervised learning.
- **Position-based task** (after Rudin et al.): reach a target point within a 60 s episode, with proximity, arrival and heading rewards. The actor sees base inertial data, joint states, a reached-target flag and the heading error to the target.
- **Curriculum by position:** a robot that reaches the target moves up one difficulty level; one that covers less than half the distance moves down.
- **Results:**
    - **Stairs:** 10 cm steps (33 % of body height) with 67 % success, 90 % at 8 cm. Each step is 1 m long.
    - **Slopes:** up to 30°, where success drops to near zero.
    - **Speed:** maximum 3.37 m/s, average 1.57 m/s.
    - On 10 cm steps the robot bounds forward on its hind legs.
- The text gives no numbers comparing the experts against a single all-terrain policy.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| Several policies with a selector | **No** | The problem statement expects a single policy; this is policy switching, even though the selector is automatic |
| Heading error to a target as an actor input | **No** | Not measured by the robot, and it changes the 360-d input |
| 5 s of history for the selector | **No** | Our actor input is fixed at 6 frames |
| Position-based reward and curriculum | Yes | Training-side only |

### Useful for us

1. **Blind stairs at 10 cm are hard even for a specialist.**
    - A policy trained only on stairs reached 67 % at 10 cm and 90 % at 8 cm, on 1 m long steps.
    - Our stairs go to 12 cm (`stairs_step_m`), and the leaderboard counts any fall. Do not expect a clean pass on the stairs gates from run 23 without checking; keep stairs commands low, as now (`stairs_cmd_vx`).
2. **Terrain specialisation costs are real, which supports what we already do.**
    - The paper's premise is that one policy for all terrains gets worse on each.
    - We measured the same: grass drag cost 0.26 m/s. Our answer within the rules is already in place: stairs excluded from the speed gates, grass drag off until a late test.

### Already in run 23

- Position goal and progress rewards (`w_position_goal`, `w_position_progress`).
- A stairs column with its own low command range, excluded from every curriculum gate.

### Leave out

- The expert policies and the selector.
- Its speed results: 3.37 m/s is below our rolling ceiling.

### Test plan

- Nothing to test from this paper.

---

## 5. AttnWalk: attention-enhanced RL with reward-predicted curriculum for wheel-legged robots

- **Link:** <https://ieeexplore.ieee.org/document/11695297> (DOI 10.1109/TIE.2026.3722976)
- **Authors:** Zhang, Ding, Zhang, Xu, Zhou, Ye, Gao, Deng; IEEE Transactions on Industrial Electronics, early access, 2026.
- **Robot:** Elspider-Air-W, a hexapod with a wheel on each leg (24 joints: legs position-controlled, wheels velocity-controlled). Proprioception only. Isaac Gym, PPO, asymmetric actor-critic.
- **Source read:** the full paper (PDF supplied by the user). Not given in the paper: history length, attention sizes, network sizes, PPO settings, randomisation ranges, and the numbers behind the curriculum comparison (figure only).

### What it does

- **Actor input:** orientation, gyro, command, joint positions (wheel angles left out), joint velocities, last action. The critic also gets base velocity, joint accelerations and torques, wheel contact states and a 35-point height scan.
- **Velocity estimator:** a small MLP predicts the 3-D base velocity from the current observation, trained with an MSE loss together with the policy. Its output is joined to the observation inside the actor, which outputs a nominal action.
- **Attention modulation:**
    - The recent observations are embedded; the current one is the query, the history gives the keys and values (multi-head attention).
    - The result passes through a small network that outputs one scale per joint, limited to [0.5, 1.5] with a Softsign.
    - Final action = scale × nominal action. On flat ground the wheel scales sit near the maximum; at a step the leg scales rise and the wheel scales fall.
- **Reward-prediction curriculum:**
    - Task units are cells of (forward command, sideways command, yaw command, terrain difficulty), cut 15 × 5 × 5 × 10. Command ranges: forward 0–3.0 m/s, sideways 0–1.0 m/s, yaw 0–1.5 rad/s.
    - A recurrent network reads (cell, episode return) pairs and predicts each cell's return `r̂(b)`.
    - Cell weight: `w(b) ← clip(w(b) + 0.2·r̂(b), 0, 1)`. Sampling probability is `(w + ε)` normalised over all cells, so no cell drops to zero.
    - Effect: sampling moves to cells the policy can do or nearly do, and away from infeasible ones such as high speed on the hardest terrain.
- **Rewards** (weights as extracted from its Table I, each × dt): linear velocity tracking 5.0, angular velocity tracking 4.0, base height −2.0, vertical base velocity −0.8, orientation −1.0, and −0.01 each for stand still, contact force, joint velocity, joint torque and cost of transport. Tracking kernel `exp(−x²/0.25)`.
- **Terrain at the hardest level:** stairs 0.20 m high with 0.30 m treads, rough ground 0.08 m, obstacles 0.20 m.

### Results

| Test (simulation, 0.8 m/s, 50 trials) | Plain end-to-end | RMA | DreamWaQ | AttnWalk |
|---|---|---|---|---|
| 14 cm stairs, success | 0 % | 80 % | 92 % | 100 % |
| 14 cm stairs, contact-to-lift time | – | 0.456 s | 0.381 s | 0.299 s |
| 10 cm one-side obstacle, success | 0 % | 100 % | 100 % | 100 % |
| 10 cm one-side obstacle, contact-to-lift time | – | 0.398 s | 0.335 s | 0.262 s |

- **Masking test:** with the single most-attended history step masked, stairs success fell to 92 % and the time rose from 5.68 s to 8.76 s. With the top five masked, success was 0 %.
- **Curriculum:** after 10,000 iterations it gave a higher top speed at every terrain difficulty than a fixed curriculum, and passed harder terrain. The paper shows this in a figure without numbers.
- **Hardware:** 2.5 m/s on flat ground with the wheel motors near maximum power; continuous 13 cm steps.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| Velocity estimator inside the actor | Yes | Input stays 360, output 16, no state between calls. Architecture change: commit with its weights and adapt `export_final.py` |
| Attention over the history, per-joint action scales | Yes, within 6 frames | Computed inside the network from the 360-d input; `deploy.yaml` action scales stay as they are |
| A longer history window | Not under our rule | Our rule fixes 6 frames. The organisers' README does allow changing the history length (section 8), so this is a team decision, not an organiser ban |
| Sampling curriculum over command and terrain cells | Yes | Training-side only |
| Height scan for the critic | Yes | Privileged information may go to the critic |

### Useful for us

1. **The in-network velocity estimator, now backed by two papers** (this one and paper 3).
    - Same design in both: an MLP head trained against simulator velocity, feeding the actor.
    - Keep it as the first architecture change to try after run 23.
2. **Attention modulation is a stairs tool, and our history is too short for it.**
    - It targets our leaderboard failure: a plain policy scored 0 % on 14 cm stairs in the paper, and attention 100 %.
    - The robot needs about 0.3 s from contact to lift, and the policy keeps attending to the contact step during that time. Our 6 frames cover 0.12 s, so the contact cue leaves the window before the lift is finished.
    - It would need a longer history, which changes the 360-d input. That is allowed by the README but not by our own rule 2, so it is a decision for the team.
    - The paper measures no speed gain on flat ground from attention.
3. **Reward-prediction curriculum, in a simpler form.**
    - It does what run 23 does by hand: it stops sampling high speed on hard terrain (ours: low `stairs_cmd_vx`, stairs out of the gates).
    - A light version without the recurrent predictor: keep a running average of the return per (speed band, terrain row) cell and use the same weight rule.
    - The gain is unproven for us: the paper's range ends at 3.0 m/s and gives no numbers. Our gate-based cap already holds speed back until tracking passes.
    - We have an older grid curriculum on `test/grid_curriculum`; check why it was dropped first.
4. **Stairs reference numbers.**
    - Its hardest stairs are 0.20 m with 0.30 m treads; hardware passed 13 cm steps at low speed. Our 12 cm maximum is in a range a blind wheel-legged robot can do, given the right reaction.

### Leave out

- The reward weights: tuned for a hexapod at up to 3 m/s.
- Its speed results: 2.5 m/s is below our rolling ceiling.

### Test plan

- **Estimator:** a separate branch and run, as in paper 3.
- **Light cell curriculum:** only if run 23 shows speed bands or terrain rows starved of samples in `Curriculum/twofold/*`. One change, same start checkpoint, judged with `speed_probe.py` and the stairs gates of `eval_battery.py`.
- **Attention:** not before the team decides on the history length.

### Open decision: a longer history (checked 12 November)

It is possible. What was checked in the repo:

- **Allowed by the organisers:** README section 8 says "Change the history length if you want; do not change the ordering." The problem statement says the input is joint states and IMU data "or a history of".
- **Already supported by the starter code:** the actor's frame count is one setting, `history_length=int(os.environ.get("XT_ACTOR_HISTORY_LEN", 6))` in `env_cfgs.py:240`. `deploy.yaml` records it as `history_size`, and the official simulator (`sim2sim_mujoco_dhav1w.py`) works out the frame count from the policy's input width.
- **Our own code that assumes 6 frames or 360 inputs:** `scripts/health_check.py`, the `--check` in `scripts/export_final.py` (tries 360, 270 and 60 only), `rl/window_rnn.py` (default 6), the heading hold (default 6, already a parameter), and the unit tests. The mirror augmentation already takes the frame count.
- **Not tested yet:** no config was built or trained with another length.

What it costs:

- **A new run from scratch.** A policy with a different input width cannot warm-start from 10,100 or from `gait_v1`.
- **Input width:** 15 frames (0.30 s) is 900 inputs; 25 frames (0.50 s) is 1500. Compute is not a problem on the GPU or on a Raspberry Pi class computer.
- **A plain MLP uses a long flat history poorly.** Pair it with a window encoder (the GRU in `window_rnn.py`, or attention as in this paper), run from a zero state each call.
- **One unknown:** whether the hidden evaluator and the pre-deployment safety test accept an input other than 360. The public simulator does; ask the organisers to confirm before a submission depends on it.

What it could give: a reaction to steps and obstacles (this paper), and a better velocity estimate for tracking and drift. No paper in these notes shows a top-speed gain from a longer history.

Suggested order: finish run 23 on 6 frames; then one separate run with 15 frames, a window encoder and the velocity estimator, compared with run 23 on speed, drift and the stairs gates.

---

## 6. Jumping control for a quadrupedal wheeled-legged robot via NMPC and DE optimisation

- **Link:** <https://arxiv.org/abs/2602.21612> (read: <https://arxiv.org/html/2602.21612>)
- **Authors:** Zeng, Zhang, Yue, Song, Zhang, Zhang, Liu (Chinese University of Hong Kong), February 2026.
- **Robot:** a wheeled-legged quadruped close to ours in size: about 22.5 kg, 12 leg joints and 4 wheels, wheel radius 0.085 m, joint motors 42 N·m and 40 rad/s.
- **Method type:** model-based control, no learning. There is no policy, reward, curriculum or training to compare with ours.

### What it does

- **Locomotion:** a nonlinear model-predictive controller (centroidal dynamics, OCS2) at 50 Hz with a 1 s horizon. It outputs ground forces and joint velocities; inverse dynamics and a PD loop turn them into torques.
- **Jumps:** a differential-evolution optimiser plans the take-off (ground-force profile and timing) under torque, joint-speed and friction limits, in under 1 s.
- **Results:**
    - **Hardware:** a forward jump over a 0.12 m obstacle (lightly touching it) and a vertical jump of about 0.5 m. Knee peaks: 30 N·m and about 14 rad/s.
    - **Simulation (Gazebo):** a jump over a 0.25 m wall from 3 m/s, with the knee at its 42 N·m peak; blind walking over 0.1 m stairs with rolling and trotting.
    - **Backflip:** found in simulation only. It needs 57 N·m at the knee, above the motor limit. The authors put the gap between simulation and hardware down to the motor's torque-speed trade-off, citing the KAIST paper (paper 3).
- No speeds, cost of transport or ablations are reported.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| Model-predictive controller in place of the policy | **No** | The task is an RL policy submitted as one TorchScript network |
| Its wheel and joint control laws | **No** | Our PD gains and action scales are fixed |
| Jump trajectories as references for RL | Possible | Training-side only, but see below |

### Useful for us

1. **One more warning on motor limits.**
    - A second team with a robot of our size found that moves which work in simulation fail on hardware because torque falls with speed.
    - Same conclusion as paper 3: keep the overspeed and joint-stop penalties, and check motor use with `motor_probe.py` before the real run.
2. **Jumping obstacles is not a path for us.**
    - Clearing 0.12 m took 30 N·m at the knee unloaded. With 10 kg on top the margin shrinks, a fall scores zero, and the problem statement asks for no fall, not for jumps.
    - Do not add jump rewards or jump references; stepping over 10 cm obstacles at low speed is the safer behaviour.

### Leave out

- The controller, the optimiser and the jump trajectories.

### Test plan

- Nothing to test from this paper.

---

## 7. MUJICA: multi-skill unified control for wheeled-legged robots

- **Link:** <https://arxiv.org/abs/2605.13058> (read: <https://arxiv.org/html/2605.13058>; project page <https://hyzenthlayer.github.io/mujica/>)
- **Authors:** Li, Zhang, Wei, Qian, Zhai, He, Yu, Zhang (Fudan University, Power China Huadong), May 2026.
- **Robot:** Unitree Go2-W, a wheeled-legged quadruped with 12 leg joints and 4 wheels, as ours. Blind. IsaacLab, 4096 robots, 50 Hz policy, 200 Hz physics, 30,000 iterations.
- **What it is not:** a speed paper. The only speed quoted is a 1 m/s tracking test. It reports no top speed, gait or cost of transport, and no reward weights or PPO settings.

### What it does

- **Three skills in one blind policy:** driving in any direction, climbing high platforms, and fall recovery.
    - The actor gets a skill indicator as an extra input.
    - A second network, the skill selector, reads the last 6 observations and picks the skill.
- **Estimator from 6 frames of history** (GRU after fully connected layers). It predicts:
    - base linear velocity,
    - collision probabilities for body parts,
    - wheel-to-ground distance,
    - a latent vector, trained with a contrastive loss against an encoding of the next observation.
    - The actor takes these outputs together with the current observation.
- **Critic** gets base velocity, body-part collisions and wheel-to-ground distance.
- **Motor constraint:** the torque limit is flat at low speed and falls linearly at high speed (from the Unitree motor manual). Each step counts the joints whose torque reaches the limit; this is a cost in P3O, a constrained version of PPO.
- **Collision constraint:** counts thigh and calf contacts, so the robot touches the world with its wheels.
- **Terrain curriculum:** 20 levels; stairs 0.3 m wide and up to 0.23 m high, slopes to 50 %, bumps to 0.22 m. A robot moves down a level when it covers far less than the commanded distance.
- **Randomisation:** friction 0.6–1.0, base mass −1 to +3 kg, pushes up to 1 m/s, motor gains ×0.8–1.2. Ours is wider.

### Results

- **Motor constraint:** without it, over 90 % of samples lie outside the feasible motor region, the rear thighs hit their joint limits, and the real robot's motors fault. With it, violations fall below 3.5 % and motor protection never triggers on hardware.
- **Estimator ablation** (figure only, no numbers): removing any estimator output lowers success; removing the velocity estimate hurts most on the driving and climbing tasks.
- **Skill selector** (its Table III, 100 episodes):

| Method | Stair recovery | Stair climbing | High platform |
|---|---|---|---|
| No indicator, shared reward | fails | fails | fails |
| No indicator, separate rewards | 72 % | 72 % | 38 % |
| With skill selector | 95 % | 95 % | 91 % |

- **Hardware:** 20 cm stairs, platforms of 0.8–1.0 m, recovery from upside-down on 30° stairs.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| Estimator over the 6 frames, run from a zero state each call | Yes | Input stays 360, output 16, nothing kept between calls. Architecture change: commit with its weights and adapt `export_final.py` |
| GRU state carried between calls | Grey area | Stateful TorchScript; same open question to the organisers as the heading hold |
| Skill indicator as an actor input | **No** | Changes the 360-d input |
| Skill selector choosing between behaviours | Avoid | One network on paper, but it is mode switching inside the policy; the problem statement expects a single policy and no fall recovery |
| Motor-limit and collision costs | Yes | Training-side only; no physical value changes |
| More privileged inputs for the critic | Yes | The critic may see more than the actor |

### Useful for us

1. <mark>**Velocity estimator from the same 6-frame history we already have.**</mark>
    - **This is the most directly usable architecture idea in these notes:** it needs no change to the 360-d input.
    - Three papers now use it (3, 5, 7), and this one reports that removing the velocity estimate is the most damaging ablation for driving.
    - Build: a head over the six 60-d frames, trained against simulator base velocity (and optionally contact), feeding the actor layers. Start each call from a zero state so `final.pt` stays stateless.
    - What it could give us: better tracking at speed and less drift, since the policy currently has no velocity measurement. The paper gives no evidence for top speed.
    - A new run with a new actor class and export; not for run 23.
2. **Motor-limit use is a real-run risk for us.**
    - The paper's unconstrained policy ran in simulation with over 90 % of samples past the motor limit, and the real motors faulted.
    - Ours: front thighs torque-limited for 72–74 % of stance, and the knee past its no-load speed. That is a large share by this paper's measure.
    - Pressing harder on the limits would cost speed, so do not constrain blindly. First measure the violation share with `motor_probe.py`, and ask the organisers what the DHAV-Hy drives do when a motor sits at its limit (fault, or just saturate).
    - If a constraint is needed, use the soft CaT form from paper 1 with thresholds at the real curve.
3. **Thigh and calf contact as a constraint.**
    - Same conclusion as paper 1; run 23 has these as −2 penalties (`w_body_contact`, `w_self_collision`).
4. **Two cheap critic inputs.**
    - Wheel-to-ground distance and per-part collision flags for the critic. Check whether our 414-d critic already has them.

### Leave out

- The skill indicator, the skill selector and fall recovery.
- Wheel-to-ground distance used to stop leg lifting on flat ground: our speed above 3.4 m/s comes from the leg stroke.
- Its randomisation ranges: narrower than ours.

### Test plan

- **Estimator:** a separate branch. Compare with the stock MLP at equal iterations on `speed_probe.py`, `drift_check.py` and the low-speed accuracy gates.
- **Motor use:** a measurement, not a training change: `motor_probe.py` on the current best policy at 0 and 10 kg, reporting the share of steps at the torque limit per joint.

---

## 8. Control of wheeled-legged quadrupeds using deep reinforcement learning

- **Link:** <https://link.springer.com/chapter/10.1007/978-3-031-15226-9_14> (DOI 10.1007/978-3-031-15226-9_14)
- **Authors:** Joonho Lee, Marko Bjelonic, Marco Hutter (Robotic Systems Lab, ETH Zürich); CLAWAR 2022, Lecture Notes in Networks and Systems vol. 530.
- **Source read:** the abstract and the reference list only. The chapter is behind the Springer paywall, there is no arXiv copy, and the ETH repository holds metadata only. No observations, rewards, speeds or results are known.

### What it does (from the abstract)

- A model-free RL controller for a wheeled-legged quadruped, trained in simulation with the full dynamics and random external disturbances, then run on the real robot.
- **One policy** learns to switch between driving and walking in response to the user command and the terrain. No hand-made contact sequence.
- The authors call the results preliminary.

### Hints from the reference list (not confirmed by the text)

- It cites DAgger (Ross et al.) and the group's teacher-student locomotion papers, so the policy is probably trained by privileged learning: a teacher that sees the terrain, then a blind student.
- It cites the Pacejka tyre model, so wheel-ground friction may be modelled beyond plain Coulomb friction.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| One policy that drives and walks by itself | Yes | A single policy; the mode comes from the network, not from the driver |
| Teacher-student training, if that is what it uses | Yes | The teacher is training-side only; the submitted student stays blind with the 360-d input |

### Useful for us

- Nothing concrete at abstract level. It confirms the direction we already follow: one blind policy that rolls and steps as the command and the terrain require.
- If the full text confirms teacher-student training, that would be a candidate for the stairs problem: a teacher with a height scan, distilled into our blind actor.

### Follow-up by the same group, open access

- Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots", Science Robotics 2024: <https://arxiv.org/abs/2405.01792>.
- Its abstract describes the same kind of locomotion controller (model-free RL with privileged learning, smooth transitions between walking and driving). Not read yet; it is the better source for the method details.

### Test plan

- Nothing to test until the chapter or the follow-up is read.

---

## 9. Hybrid motion control for a novel wheeled quadruped robot (Pegasus)

- **Link:** DOI 10.1109/CASE58245.2025.11164116 (IEEE CASE 2025; PDF supplied by the user)
- **Authors:** Zhang, Li, Zhang, Khan, Pan, Zhao, Li, Zhou, Shang (Fudan University and others).
- **Robot:** Pegasus, a wheeled quadruped with an extra steering ankle joint on each leg, driven by linear actuators. Our robot has no such joint.
- **Method type:** model-based control, no learning. Tests ran at 0.1–0.2 m/s.

### What it does

- **Two models at once:** a 12-joint quadruped model for the legs (trot gait, model-predictive control with a 0.5 s horizon) and a "telescopic vehicle" model for the ankles and wheels.
- **Hybrid velocity allocation:** a mode factor μ between 0 and 1, set by the user, splits the commanded speed and turn rate between the trot and the wheels. μ = 0 is pure rolling, μ = 1 is pure trotting with locked wheels.
- **Results:**
    - Tracking errors below 2.5 cm/s and 0.05 rad/s.
    - Cost of transport: 1.13 with the ankles against 1.42 without on a sharp turn (20 % better); 0.16 for pure rolling against 1.63 for the same path with trotting; below 0.4 on a slope in pure rolling, below 3 in hybrid mode.

### Rule check

| Part of the paper | Allowed? | Why |
|---|---|---|
| Model-predictive controller | **No** | The task is one RL policy as a TorchScript network |
| Mode factor set by the driver | **No** | The driver gives velocity commands only; this is mode toggling |
| Steering ankles | **No** | Hardware we do not have |

### Useful for us

1. **Rolling is several times cheaper than stepping.**
    - Pure rolling cost 0.16–0.4; the same robot trotting cost 1.1–3.
    - Cost of transport is judged in our task. Below the 3.4 m/s rolling ceiling the policy should roll and keep its legs quiet; run 23 already pushes this with `w_cot` and the nominal wheel velocity term, which fades out above 3.0–3.6 m/s.
    - Check in `gait_probe.py` that the legs are not stepping at commands below about 3 m/s on flat ground.
2. **The speed split matches our own measurement.**
    - The paper adds a rolling speed and a leg speed. Our top speed is the same sum: about 3.3 m/s from rolling plus about 2.6 m/s from the leg sweep. No new term follows from this.

### Leave out

- The controller, the allocation rule and the ankle steering.

### Test plan

- Nothing to test from this paper beyond the low-speed leg check above.

---

## 10. Search for ways to raise thigh use (stage 3 of `gait_v2`)

Not a paper sent for review: a search done on 12 Nov 2026 when `gait_v2b` stopped gaining speed near 4.8 m/s. Measurements are in `GAIT_V2_LOG.md` section 5.

- **Links:**
    - Tao et al., "Extending the Speed Limit of Quadrupedal Locomotion via Refined Actuator Modeling and Adaptive Command Scheduling": <https://arxiv.org/abs/2609.13289>
    - Schmitt et al., "Kickstarting Deep Reinforcement Learning": <https://arxiv.org/abs/1803.03835>
    - APEX, action priors that fade out: <https://arxiv.org/abs/2505.10022>
    - Margolis et al., "Rapid Locomotion via Reinforcement Learning": <https://arxiv.org/abs/2205.02824>
    - Bellegarda and Nguyen, "Robust High-speed Running for Quadruped Robots via Deep RL": <https://arxiv.org/abs/2103.06484>
- **Source read:** the Tao et al. HTML page in full; the others from abstracts and search summaries only.

### What they say

- **Tao et al. (13.2 m/s treadmill, 11.65 m/s outdoors, 36.5 kg robot):**
    - The next command is drawn within 1 m/s of the robot's current speed. Ablation in simulation: 12.4 m/s with it, 11.0 m/s with uniform sampling; a fixed acceleration schedule collapsed.
    - Two stages: commands to 6 m/s first, then to 12 m/s with stronger posture terms (orientation -5 -> -100, base height -10 -> -20, roll and pitch rate -0.02 -> -0.5).
    - Top speed is set by the hip (thigh) actuators, the hind legs most. No stride length, duty factor or gait numbers are given.
    - Too much randomisation is named as a limit on the ceiling; no measurement.
- **Rapid Locomotion:** if most commanded tasks are out of reach, the agent collects little reward and training stalls; its curriculum only widens the command range where tracking is good.
- **Kickstarting and APEX:** a teacher's actions, or a prior added to the actions, guide early learning and fade out.

### Rule check

| Idea | Allowed? | Why |
|---|---|---|
| Commands within reach of the robot | Already there in part | The leash (75 % of robots, 1 m/s). The cap-pinned lane (35 %) had run ahead of the robot |
| Teacher term from our 5.9 m/s policy | Yes | Training-side only; the actor stays 360-in, 16-out |
| Action prior added to the policy output | Yes in training | Must be zero by the end, since the submission is the policy alone |
| Foot positions as actions (Bellegarda) | **No** | Changes what the 16 outputs mean |

### Useful for us

1. **Keep the cap at what the robot can track.** In `gait_v2b` the cap sat at 5.5-5.75 m/s with the top band at 4.3-4.4 m/s. Fix: retreat rule at 25 %, three passes to expand, and a cap reset to 4.75 (`scripts/set_curriculum.py`).
2. **Nothing to add for the thigh itself.** `scripts/stroke_probe.py` shows the thigh already gives 60-90 % of the stance stroke, with the same split as the 5.9 m/s policy at equal speed.

### Leave out

- **Teacher term and action prior from the 5.9 m/s policy.** `scripts/blend_probe.py`: mixing the two policies' actions gives 4.98, 4.93, 5.01, 2.37, 1.67, 5.92 m/s at 0, 20, 40, 60, 80, 100 % teacher. The two strokes cancel in between.
- **Stage-II posture weights:** tuned for a legged robot at 12 m/s; run 17 found no gain from changing these terms at speed.

### Test plan

- Launch stage 3 (`gait_v2c`) from iteration 3200 with the cap reset; judge top speed at 400 and 800 iterations against 4.8 m/s, and the `STROKE` line at every full check.
