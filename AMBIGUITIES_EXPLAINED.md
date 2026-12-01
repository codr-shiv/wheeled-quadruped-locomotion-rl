# Ambiguities explained

Answers to the nine points in `clarify`, written against the final plans: `ULTIMATE_REWARD_REFERENCE.md` v2.0 and `CURRICULUM_PLAN.md` v2.2. Where the answer changed since you first asked (for example rolling friction), the final version is given and the old wording is noted.

Version 1.0, 2026-11-27.

---

## 1. The kerb gate, the stall timer and the speed guard

**Background.** `leg_need` (reward reference 0.4) is a number from 0 to 1 that says whether the legs may be used. Rewards that pay for leg use (`diagonal_gait`, `kerb_lift`, `coordinated_stroke`, `speed_beyond_rolling`) are multiplied by it, and `wheel_air_dwell` is relaxed by it. When it is 0, the robot should just roll. It has four triggers; two are explained here.

**The obstacle trigger: `[kerb]` and the stall timer.**

- The terrain height scan looks at a ±10 cm patch around each wheel. If it sees a step of at least 6 cm, there is a kerb at that wheel.
- The legs are then allowed for **at most 2 s**. That is the stall timer. A robot that sits at a kerb can't keep stepping forever and collecting leg pay.
- The 2 s budget refills once the robot makes forward progress again (it got over, or moved on).

**The speed trigger and its guard.**

$$
\mathrm{clamp}\Big(\frac{v^c_x - v_{roll}}{0.4},0,1\Big)\,[v_x \ge v_{roll} - 0.5]
$$

- $v_{roll}$ is the **rolling limit**: the top speed the robot holds with its legs locked, under the evaluator's rolling resistance. It is measured before training (about 3.0 m/s expected). The draft said a fixed 3.0 and 2.5; the final version uses the measured value.
- The trigger reads the **commanded** speed. A command above $v_{roll}$ means the wheels alone can't deliver it, so the legs are needed.
- The **guard** $[v_x \ge v_{roll} - 0.5]$ also requires the robot to actually be moving fast. Without it, a robot standing still under a 5 m/s command would count as "needing its legs" and could earn `diagonal_gait` by stepping in place.

**Correction to the earlier wording.** The step-in-place hack that actually happened (v2 run 1) came from the old stall rule: "forward command but no progress = legs needed", anywhere. The kerb + 2 s rule fixed it. The speed guard closes the same hole in the speed trigger, so it can't come back that way. The guard did not fix the original hack.

---

## 2. `track_lin_vel_x`, weight +2

**What it is.** A bell curve around the commanded forward speed:

$$
f = \exp\!\Big(-\frac{(v_x - v^c_x)^2}{\sigma_x^2}\Big),\qquad \sigma_x = \mathrm{clamp}(0.25\,|v^c_x|,\ 0.1,\ 2.5)
$$

The bell widens with the command, so a fast command that is well off target still has a slope.

| Command | Actual | `track_lin_vel_x` pays | `low_speed_linear` pays |
| --- | --- | --- | --- |
| 2 m/s | 1.8 | 0.85 | 0.60 |
| 6 m/s | 5.0 | 0.64 | 0.44 |
| 6 m/s | 5.5 | 0.89 | 0.72 |

**Why +2.** A bell curve is flat near its peak, so being a little slow costs almost nothing. The main pull toward the command is `low_speed_linear` (+4), a straight line with the same slope everywhere. `track_lin_vel_x` adds precision near the target. +2 is the live value (raised from +1). It was never tested on its own, so it is not a tuned optimum.

**What matters instead of its exact value.** The forward-speed group as a whole: `track_lin_vel_x` +2, `low_speed_linear` +4, `speed_beyond_rolling` +2 and `coordinated_stroke` +5, up to +13/s together. Budget rule 1 (reward reference 12.4) says this group must stay the largest positive group for robots at the speed cap. In one earlier run it fell to +1.5 per episode against +7 for everything else, and speed stalled at 5 m/s.

Changing this weight doesn't move the curriculum: the gates read tracking errors, not rewards (curriculum plan rule 1).

---

## 3. `straight_yaw_bias`, weight +2.5 ("new form")

**The problem it solves.** The robot drifts off a straight line. The team measured why: a small steady yaw rate, about 0.04 rad/s. Over a 100 m dash at 6 m/s (17 s) that turns the robot about 39°. 10 kg of payload gave 2.5°/s at 7 m/s; a payload shifted sideways gave 6.6°/s.

**The formula.**

$$
f = \exp\!\Big(-\Big(\frac{\mathrm{LPF}_{1s}(\omega_z)}{0.05}\Big)^2\Big)\ [|\omega^c_z| < 0.05]\ [|v^c_x| \ge 0.5]\ \mathrm{clamp}\Big(\frac{v_x/v^c_x - 0.7}{0.15},0,1\Big)
$$

| Part | What it does |
| --- | --- |
| $\mathrm{LPF}_{1s}(\omega_z)$ | yaw rate averaged over 1 s, so the wobble within each stride cancels and only the steady bias remains |
| narrow kernel, 0.05 rad/s | a 0.02 rad/s bias still pays 0.85; 0.05 rad/s pays 0.37 |
| $[\lvert \omega^c_z\rvert  < 0.05]$, $[\lvert v^c_x\rvert  \ge 0.5]$ | only on straight driving |
| speed factor | full pay above 85 % of the commanded speed, zero below 70 %, so slowing down can't earn it |

**Why "new form".** It replaces two older terms. `straight_line_bias` paid only on fast straight commands. `straight_yaw_rate` paid from half the commanded speed, so going slow earned it.

**Honest caveat.** The "only 2 % charged" evidence came from older, wider yaw kernels. In the final set, `track_ang_vel_z` at zero command has σ = 0.1, which already charges a 0.04 rad/s bias about 15 %. `heading_hold` also penalises the accumulated heading error. So this term may overlap more than the evidence assumed. If the reward budget is tight, it is the first to drop.

---

## 4. Should `coordinated_stroke` go above +5? Its link to flight and galloping

**What it pays.** A grounded wheel hub sweeping backwards, driven by the leg joints: the thrust stroke that lets the body go faster than the wheels can roll.

$$
f = \frac{1}{4}\sum_i c_i\, m_i\ \frac{\mathrm{clamp}(-u_{i,x},0,3.5)}{3.5}\ \exp\!\Big(-\Big(\frac{u_{i,z}}{0.8}\Big)^2\Big)\ \mathrm{ramp}(v^c_x;\,v_{roll}{+}0.4,\,v_{roll}{+}1.0)\ \mathrm{ramp}(v_x;\,v_{roll},\,v_{roll}{+}0.6)\ G_{gait}
$$

$c_i$ = wheel $i$ on the ground; $m_i$ = 1 for rear legs, and for front legs only while the front wheel is inside its placement window.

**How it drove galloping before.** Stroke pay at +5, plus other rear-stroke terms, shaped the banned 35,400 rear-drive bound (6.12-6.22 m/s). With the draft's flight gate ($n_{air} \le 2$), a bound with the front pair in the air still paid:

| | Per second |
| --- | --- |
| rear-leg stroke (2 of 4 legs × 5) | up to +2.5 |
| `speed_beyond_rolling` | up to +2 |
| non-diagonal penalty for front pair up | −3 |
| **net** | **about +1.5** |

**What the final version changed.** The gate is now $G_{gait}$: leg pay only with no wheel, or exactly one diagonal pair, in the air (after a 0.06 s grace). A bound, pace, one-leg step or flight now earns **no** stroke or speed pay and pays the non-diagonal penalty. So the main reason not to raise the weight is gone.

**Should it go up? Not yet.**

- It is already the largest single positive weight.
- It is unproven in this exact form: front legs limited by placement, gait-gated, ramps tied to the measured rolling limit.
- Raise it only if the budget check (reward reference 12.4) shows the forward-speed group is no longer the largest at the speed cap, flight stays under 2 % and the diagonal share holds.
- Then go in a small step (5 → 6) as a one-change test: 3 seeds, at least 1,500 iterations, judged in MuJoCo on top speed, flight, diagonal share and falls.
- Use the second GPU for this (curriculum plan section 13), not the main run.

---

## 5. What the five terms mean

### `tip_margin_lateral` (−3)

$$
\rho_{lat} = \frac{|v_x\,\omega_z|\ h}{g\ d_{out}},\qquad f = \mathrm{clamp}\Big(\frac{\rho_{lat} - 0.5}{0.5},0,2\Big)^2
$$

- $v_x\omega_z$ is the sideways (centripetal) acceleration in a turn; $h$ the true CG height; $d_{out}$ the sideways distance from the CG's ground point to the line through the outer wheels.
- $\rho_{lat} = 1$ means the robot is on the point of rolling over. The penalty starts at 0.5 and grows quadratically.
- **Example:** 5 m/s at 0.6 rad/s is 3 m/s². With $h$ = 0.40 m and, for illustration, $d_{out}$ = 0.2 m, $\rho_{lat}$ ≈ 0.61: a small penalty.
- Leaning into the turn (`flat_orientation`'s bank target) moves the CG inward, increases $d_{out}$ and lowers $\rho_{lat}$. This term covers turns harder than the 3 m/s² the CG band was measured at.

### `tip_margin_longitudinal` (−1.5)

- The same ratio fore-aft: forward acceleration (averaged over 0.1 s) × CG height, divided by g × the distance to the front wheels (when braking) or rear wheels (when accelerating).
- **Example:** braking at 3 m/s² with about 0.27 m to the front wheels gives ρ ≈ 0.45, free; at 5 m/s², 0.76, charged.
- Front wheels tucked under the body shorten that distance, which is why it is tied to `wheel_placement`.

### `action_rate` (−0.3, legs)

- Sum over the 12 leg joints of (this step's action − last step's)². Eased by up to 60 % at commands above 4 m/s, where strokes need fast changes.
- Real motors can't follow jumpy targets. Raising it from −0.06 to −0.3 cut spot-turn leg jitter from 6.7° to 4.6° RMS.

### `wheel_action_rate` (−0.01)

- The same for the 4 wheel speed targets, capped at 3.
- Much lighter because wheel targets legitimately change a lot (a skid turn needs ±20 rad/s). It only stops wheel command noise running away: without it, wheel noise rose from 0.9 to 1.38.

### `joint_stop_proximity` (−5)

$$
f = \sum_j \mathrm{relu}\big(0.1 - \mathrm{dist}(q_j, \text{hard stop}_j)\big)
$$

- For every joint, how far inside 0.1 rad of its mechanical stop it is.
- Hitting a stop is an impact that damages hardware. At speed the knees sat on their straight-leg stop 12-20 % of the time; this term cut it to 3 %.

---

## 6. The self-collision radius: confirm it, reduce it, or make it angular?

**What the final reward says** (reward reference 9.2). Two non-adjacent parts of the robot count as too close when their surfaces are within **$r$ = 4 cm** of each other. That is the same as inflating every part by 2 cm. The penalty grows quadratically from 0 at a 4 cm gap to full at contact, plus a fixed cost per actual contact:

$$
f = \sum_{(A,B)} \min\Big(\Big(\frac{\mathrm{relu}(r - \text{gap}_{AB})}{r}\Big)^2,\ 4\Big) + 0.5\sum_{(A,B)} [\text{gap}_{AB} \le 0]
$$

The draft said "inflated by 4 cm", which would have meant an 8 cm margin. The final text fixes that.

**Is 4 cm right? Unverified.** It came from your "inflation radius" point. For comparison, the live barrier used 5 cm on leg capsules only, and earlier calf barriers used 10-19 cm. The risk of too large a value: parts that are naturally close (calves near the trunk in a crouch) would pay all the time and fight the CG band's request to lower the body.

**How to choose it (now a pre-launch check).** Measure the gap of every pair at the default stance and over poses recorded from the v2 run. Use the largest $r$ for which under 1 % of normal-driving steps pay anything. Expect 2-4 cm, so a reduction is likely.

**Angular instead?**

| Pair | Angular limit works? | Why |
| --- | --- | --- |
| a leg against the trunk | yes | one leg's joint angles decide the gap. Already mostly covered by joint limits, `front_knee_limit` and `front_thigh_above_parallel` |
| leg against leg (calf-calf, wheel-wheel) | no | the gap depends on two legs' joints and the body's pose together. A per-joint angle limit would have to be very conservative and would block useful poses |

So: keep the distance check between legs, use angles only where one leg decides the gap. Whatever is used, it must be a geometric distance check: the stock training model has `conaffinity=0`, which hides robot-robot contacts from the physics.

---

## 7. How much to increase `kerb_lift`

**What it pays** (reward reference 11.1). After a wheel strikes an edge (contact pushing more than 45° from vertical, more than 30 N), it pays the best axle rise in the strike window, up to 12 cm: once per wheel per strike, front wheels ×1, rear ×0.5. In the final version it pays only when the lift is part of a diagonal pair, and only with the gait gate.

**Why the weight is probably not the bottleneck.**

- A failed kerb ends in a fall at −250. Lifting pays at most +2 per front wheel. Failing is already far more expensive than lifting is rewarding.
- Kerb success fell as speed rose: about 95 % of kerb tiles without a fall at iteration 500 (slow) to 55 % at 2,000 (3 m/s). That points at approach speed and landing, not lift pay.
- The final curriculum attacks speed directly: the **obstacle speed cap** $c_{obs}$ starts at 2.5 m/s and only rises 0.25 m/s at a time while at least 90 % of crossings succeed (curriculum plan section 5). That is the "gradually increase kerb velocity limit" you asked for.
- `soft_landing` was 50× too strong in the draft (a 500 N landing cost −3, more than the lift paid). The final version fixes it to −0.06, which removes a hidden reason not to lift.

**Diagonal-only lifting.** Kerbs must now be crossed with a diagonal pair: the front wheel lifts with its diagonal rear partner. That is new for this robot; single-front-wheel lifts were the old way over kerbs. Watch kerb success after the first run.

**If it still needs raising, first measure what failing robots do:**

| What you see | What to do |
| --- | --- |
| they don't lift 12 cm | test 2 → 4 as a one-change run (400 iterations against a control). It is paid once per wheel per strike, so a bigger weight can't be farmed. Watch rear-wheel lifts and flight share |
| they lift but fall afterwards | the problem is landing or the CG, not this term |
| they lift with one wheel only | the diagonal requirement is the issue; check `non_diagonal_gait`'s share at kerbs |

---

## 8. `wheel_slip_low_mu`: does it apply a counter-torque or override the command?

**No.** It is only a penalty. It doesn't touch the motors or the command.

$$
f = [\mu < 0.35]\ \sum_{i\ \text{grounded}} \min\big(|v_{hub,i,x} - \dot q_{w,i}\,r_w|,\ 3\big)
$$

On ground with friction below 0.35, each grounded wheel is charged for **slip**: the difference between how fast its hub moves over the ground and how fast its tyre surface moves (wheel speed × radius).

**How the policy can avoid it:**

| Behaviour | Slip | Charged? |
| --- | --- | --- |
| wheel spun to match its ground speed (gentle traction) | ≈ 0 | no |
| wheel stopped while its hub is stopped too (locked and planted while the legs step) | 0 | no |
| locked wheel dragged along by a moving body | = body speed | yes, fully |
| wheel spinning faster than the body moves (wheelspin) | large | yes |

So "wheel locking" (the professor's point) emerges only if lock-and-step is the cheapest way to make progress on slippery ground. Nothing forces it.

**Details:**

- It runs only in S5c, in a slippery lane (friction 0.1-0.35).
- The reward reads the true friction; the policy has to infer slippery ground from its own wheel-speed versus body-speed history.
- On the real robot nothing intervenes. An explicit mechanism (traction control that cuts wheel torque when it detects slip) would be a deploy-side controller, not a reward.

---

## 9. Rolling friction

**The draft wording** was: "eval model has 0.01; ramp it in only after every $G_{air}$ gate is in". **The final plan is different:** rolling resistance is on from iteration 0, at full strength (curriculum plan 6.4).

**What rolling friction is (not the same as the friction randomisation).** MuJoCo gives every contact three friction numbers:

| | What it resists | In training before | In the evaluator |
| --- | --- | --- | --- |
| **sliding** (μ, the "grip") | the tyre skidding along the ground | randomised 0.25-1.25 (the terrain friction randomisation) | set by its terrain |
| **torsional** | the contact patch twisting about the vertical (skid turns) | ignored | 0.02 |
| **rolling** | the wheel simply rolling: a constant braking torque on every grounded wheel | **ignored** | 0.01 |

Training ignored the last two because its wheel contacts use `condim 3`, which only models sliding. The evaluator's model uses `condim 6`, which turns them on. So however you randomised μ, the training robot had never felt rolling resistance.

**How big it is.** Torque ≈ 0.01 m × the wheel's normal load. Unloaded, about 56 N per wheel, so about 0.56 N·m, which is about 6.5 N of drag per wheel (÷ 0.086 m radius) and about 26 N in total. That is about 0.12 × the robot's weight, far more than a real tyre (about 0.01-0.02).

**Why it caused flight (5 % → 19 %).** The drag acts only on grounded wheels. Switched on suddenly, rolling got expensive and lifting wheels got relatively cheaper, while lift and stroke pay could still be earned with wheels in the air. The wheels' sustained top speed also dropped, so the legs were "needed" more often.

**What the final plan does:**

- **The gait gate is in from iteration 0.** Flight, bounds and one-leg steps earn nothing, so there is no reward for lifting wheels to escape the drag.
- **Rolling resistance is on from iteration 0** as an external backward force $c\,F_z$ on each grounded wheel ($F_z$ = its normal load), with $c$ calibrated so that the training robot's locked-legs top speed and coast-down match the evaluator's (expected $c$ ≈ 0.116). This leaves the robot's official contact settings untouched. The alternative, using the evaluator's own contact model (`condim 6`), is a question for xTerra, because it edits the official training collision settings.
- **Fallback:** if flight above 3 m/s still passes 7 %, switch to a ramp: hold it above 7 % flight, step back above 12 % (the live code's thresholds).
- **The rolling limit $v_{roll}$** (the speed the wheels reach on their own under this drag) is measured before launch and used everywhere a term needs "how fast the wheels can go alone".
- **Gap to check:** the external force doesn't model torsional friction, which affects skid turns. Check spot turns in MuJoCo at the S1 exit.
