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
