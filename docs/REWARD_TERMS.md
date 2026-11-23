# Reward terms of the CG task: what each one does, why it exists, and whether you need it

This file covers the **66 reward terms** in `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch`, as trained
on `gallop_experiment` (November 2026). It is meant for choosing terms by hand for a fresh start. For exact
formulas and `file:line` links, see section 21 of `IMPLEMENTATION_GUIDE.md`.

## How to read this

**How a reward works.** Every control step (every 0.02 s), each term computes a number from the robot's state. The
robot's reward for that step is the sum over terms of `weight × number`. A positive weight means "do more of this",
a negative weight means "do less of this". PPO learns whatever gets the most total reward. So every term competes
with every other term, and a term that is too strong makes the robot give up on everything else to satisfy it.

**The verdicts.**

| Verdict | Meaning |
|---|---|
| **Essential** | The robot won't learn the task, or will be unsafe, without it. |
| **Keep** | Clearly useful and pulls its weight. |
| **Optional** | Helps a little, or does something another term already does. Fine to drop for a simpler first run. |
| **Drop** | Does nearly nothing, or has been replaced by a better term. |

**The "share" numbers.** These are each term's average contribution per episode at iteration 37,100 of the last
healthy run, out of a total mean reward of about 84. They are measured, not guessed.

Read them with care:
- **A large positive share** means the term is driving behaviour.
- **A near-zero positive reward** means the robot almost never earns it, so it isn't shaping anything.
- **A near-zero penalty is different.** It can mean the robot has learned never to do the bad thing. Self-collision
  and knee contact are like that: the term works as a guard rail. Removing it may bring the problem back.

**The big picture first.** The current task has **12 terms that reward forward speed** in slightly different ways,
**4 standing/posture terms** that overlap, and **6 gait-hint terms** that mostly earn nothing. A fresh start can be
far simpler. A suggested minimal set is at the end.

---

## 1. Going where you are told (velocity and command tracking)

These tell the robot what "good driving" means. Without them it has no reason to move.

### `track_lin_vel_x`, weight +1.0
- **What it does:** pays up to 1 per step for matching the forward speed command. The score is a bell curve around
  the target, and the curve gets wider as the command gets faster.
- **Why it was added:** it's the standard main reward in every legged-robot setup. It widens with speed because a
  fixed-width bell gives zero reward, and so no direction to improve, once the robot is more than about 0.5 m/s off.
  At a 5 m/s command that's almost always.
- **Share:** +0.52.
- **Verdict: Essential.** Use it, or the linear version below, as the core forward reward. Keep at least one.

### `track_lin_vel_x_lin`, weight +0.3
- **What it does:** the same idea, but a straight-line score (1 at the target, falling evenly) instead of a bell
  curve. Every bit of error costs the same.
- **Why it was added:** the bell curve is flat far from the target. An early mini-task also drove 1.9 m/s at a
  0.5 m/s command, because nothing pushed it back down precisely.
- **Share:** +0.24.
- **Verdict: Drop.** `low_speed_linear` (weight 4.0) does the same job at every speed and is 13× stronger. This one
  is a weak duplicate.

### `track_lin_vel_x_filtered`, weight +0.5
- **What it does:** forward speed tracking on a smoothed speed (a running average over roughly the last 10 steps).
- **Why it was added:** when the robot strides, its speed surges and dips within each stroke. Tracking the raw speed
  punishes that natural wobble; the smoothed speed ignores it. The idea comes from a roller-skating robot paper.
- **Share:** +0.33.
- **Verdict: Optional.** It's a good idea for a striding gait, but `track_avg_lin_vel_xy` does nearly the same thing.
  Keep one of the two.

### `track_avg_lin_vel_xy`, weight +0.5
- **What it does:** forward and sideways tracking on the speed averaged over the last 1 second.
- **Why it was added:** same reason as `track_lin_vel_x_filtered`, pay the average speed of a stride. It was
  xTerra's original version; it was later fixed so the average doesn't restart every step.
- **Share:** +0.18.
- **Verdict: Optional.** It duplicates `track_lin_vel_x_filtered`. If you keep one, keep the filtered one; it earns
  more and is simpler.

### `track_lin_vel_y_lin`, weight +1.2, and `track_lin_vel_y`, weight +1.5
- **What they do:** sideways speed tracking, one linear and one bell-shaped, both kept narrow because the sideways
  range is only ±0.5 m/s.
- **Why they were added:** the wheels can't steer, so moving sideways means stepping. That's hard to learn. Early runs
  stayed at 0 m/s sideways, and two terms were used to make sideways matter.
- **Share:** +1.04 and +1.06.
- **Verdict:** **Keep one, Optional for the other.** Sideways tracking is required (it's scored). Two terms for one
  axis is redundant. Keep `track_lin_vel_y` (the bell) for precision, or the linear one if sideways never starts.

### `track_ang_vel_z`, weight +1.5
- **What it does:** bell-curve reward for matching the commanded turn rate.
- **Why it was added:** standard turning reward. It has its own width in rad/s; the old code had wrongly reused the
  m/s width.
- **Share:** +0.94.
- **Verdict: Optional.** The linear version below does the real work.

### `track_ang_vel_z_lin`, weight +3.0
- **What it does:** straight-line reward for matching the turn rate, so there's always a push toward the right turn
  rate.
- **Why it was added:** with only a narrow bell curve the robot didn't turn at all: any turn was too far off to earn
  anything. This term alone took turning from 0 to ±0.98 rad/s at a ±1 rad/s command.
- **Share:** +2.13, the largest single reward.
- **Verdict: Essential.**

### `low_speed_precision`, weight +0.5
- **What it does:** a very narrow bell curve (±0.15 m/s) that pays only for near-exact tracking at commands up to
  3 m/s.
- **Why it was added:** the wide forward curves let the robot run 14 % slow at 1–3 m/s and still collect almost full
  reward.
- **Share:** +0.04, nearly nothing.
- **Verdict: Drop.** It's too narrow to earn anything in practice, and `low_speed_linear` fixed the same problem.

### `low_speed_linear`, weight +4.0
- **What it does:** a straight-line tracking score at every speed. The tolerance grows with the command, so a fast
  command that's well off target still has a slope.
- **Why it was added:** the robot settled about 13 % slow at every command from 1 to 5 m/s. The bell curves are flat
  near the target, so being a bit slow cost almost nothing. A straight line makes every 0.1 m/s of shortfall cost
  the same.
- **Share:** +1.73, one of the top three.
- **Verdict: Essential.** This is the real workhorse for accurate speed. It could replace `track_lin_vel_x_lin` and
  `low_speed_precision` outright.

### `speed_beyond_rolling`, weight +2.0
- **What it does:** for commands above 3.2 m/s (about the wheels' top rolling speed), pays for how much of the gap
  between 3.2 m/s and the command the robot has closed. Nothing beyond the command.
- **Why it was added:** at high commands the bell curves are nearly flat, so going from 4.8 to 5.0 m/s earned almost
  nothing. This pays linearly for each step of extra speed.
- **Share:** +0.44.
- **Verdict: Keep, if top speed is a goal.** It's the term most directly aimed at speeds above the wheel limit.
  `low_speed_linear` overlaps with it somewhat.

### `directional_progress`, weight +1.0
- **What it does:** pays for real ground covered in the commanded direction (measured in the world, not the body),
  at most the commanded speed.
- **Why it was added:** instantaneous velocity can be gamed by wobbling; distance actually gained can't. It's capped
  because an early run earned more for overspeeding than for tracking.
- **Share:** +2.07, the second largest.
- **Verdict: Optional (redundant).** It does the same job as `com_forward_progress`, and both are large. Keep one.

### `off_direction`, weight −0.5
- **What it does:** penalises world-frame motion that isn't along the command, with a small dead zone.
- **Why it was added:** `directional_progress` only rewards progress and never punishes going backwards. Robots were
  turning around and wandering off while still looking fine in the body frame.
- **Share:** −0.11.
- **Verdict: Keep if you keep `directional_progress`.** If you use `com_forward_progress` instead, use
  `com_off_direction`. Keep one pair.

### `com_forward_progress`, weight +2.0
- **What it does:** pays the speed of the whole robot's centre of mass (including payload) along the command, capped
  just above the command.
- **Why it was added:** with strides, the trunk surges forward on each stroke while the legs lag, so trunk speed
  overstates progress. The true centre of mass can't be fooled that way.
- **Share:** +1.26.
- **Verdict: Keep, as the one "progress" term.** It's more honest than `directional_progress`. Pick one of the two.

### `com_off_direction`, weight −0.5
- **What it does:** penalises the centre of mass moving sideways to the command.
- **Why it was added:** it's the partner to `com_forward_progress`.
- **Share:** −0.07.
- **Verdict: Keep** with `com_forward_progress`. Drop it if you use the other progress pair.

### `segment_position_goal`, weight +2.0
- **What it does:** imagines where the robot should be if it had followed the command exactly since the command
  started. In the last 2 s of each command, it pays for being close to that point.
- **Why it was added:** speed rewards forgive lost time: a stall followed by tracking still scores well. A position
  goal forces the robot to make up lost ground. It comes from a 2024 paper (Chamorro et al.).
- **Share:** +0.08, nearly nothing.
- **Verdict: Drop.** It hardly earns anything, and the progress terms already reward ground covered.

### `position_progress`, weight +0.5
- **What it does:** each step, pays for getting closer to the same imagined goal point and charges for falling
  behind.
- **Why it was added:** it spreads the position goal over every step instead of only the last 2 seconds. This kind
  of term (potential-based shaping) mathematically can't change which behaviour is best; it only speeds up learning.
- **Share:** −0.17, so the robot is slowly falling behind.
- **Verdict: Drop** with `segment_position_goal`.

### `position_stall`, weight −1.0
- **What it does:** penalty while motion is commanded but the robot is almost stopped and more than 0.5 m behind its
  goal.
- **Why it was added:** to break the "stand still and just collect the survival bonus" trap, which happens early in
  training and on obstacles.
- **Share:** −0.002, which means the robot doesn't stall.
- **Verdict: Optional.** It's a cheap guard rail and useful in early training from scratch, when stalling is common.

### `straight_line_bias`, weight +4.0
- **What it does:** on fast straight commands, pays for having no steady drift in turn rate or sideways speed
  (both averaged over 0.5 s, so the wobble within a stroke doesn't count).
- **Why it was added:** a tiny steady drift of 0.1 rad/s turns the robot 69° in 12 s, and an off-centre payload makes
  it worse. It came from run 14.
- **Share:** +0.58.
- **Verdict: Optional.** `heading_hold` does the same job more directly, and covers every speed instead of only
  straight fast runs.

### `heading_hold`, weight −5.0
- **What it does:** penalises the difference between where the robot is facing and where it should be facing (the
  start heading plus the turn the command asked for), capped at 0.5 rad.
- **Why it was added:** drift at any speed, and spot turns that fall short. It goes with the deploy wrapper, which
  feeds this same heading error to the policy, so the policy learns to correct it.
- **Share:** −0.89.
- **Verdict: Essential** while the deploy wrapper uses heading slots. That's the case for the current submission
  format.

---

## 2. Staying upright and holding a sensible posture

### `alive`, weight +0.5
- **What it does:** +0.5 every step the episode hasn't ended.
- **Why it was added:** standard small survival bonus.
- **Share:** +0.46.
- **Verdict: Optional.** With a −250 fall penalty, survival is already strongly rewarded. A survival bonus can also
  teach "stand still and survive" early on. Harmless at this size.

### `fall`, weight −250
- **What it does:** a one-off −250 when an episode ends for any reason except running out of time (falling over, knee
  or trunk touching the ground, CG too low, and so on).
- **Why it was added:** this is what makes the termination rules hard limits.
- **Verdict: Essential.**

### `lin_vel_z`, weight −2.0
- **What it does:** penalises the body moving up and down. It's eased off (by 60 %) at commands above 4–5.5 m/s.
- **Why it was added:** stops bouncing. It was eased at high speed because a longer flying stride naturally moves the
  body up and down.
- **Share:** −0.16.
- **Verdict: Keep.** Cheap and standard.

### `ang_vel_xy`, weight −0.05
- **What it does:** penalises rolling and pitching motion, three times harder at high speed.
- **Why it was added:** standard. Wobble at speed is what leads to falls.
- **Share:** −0.20.
- **Verdict: Keep.**

### `flat_orientation`, weight −2.5
- **What it does:** keeps the body level, except it asks the robot to lean into turns like a cyclist. The faster the
  turn, the more lean, up to 0.3 rad.
- **Why it was added:** a robot that stays perfectly level in a fast turn is the one that rolls over. Leaning inward
  moves the weight to the safe side.
- **Share:** −0.08.
- **Verdict: Essential** for turning at speed.

### `base_height`, weight −15.0
- **What it does:** penalises body height away from 0.44 m. It's eased 70 % above 1–3 m/s, so the CG terms decide
  the height at speed.
- **Why it was added:** standard ride-height control.
- **Share:** −0.21.
- **Verdict: Keep.**

### `joint_pos_penalty`, weight −0.5
- **What it does:** pulls the hip joints toward their default angle, 15× harder when standing. It's relaxed at speed
  and when stepping sideways or turning. On this task it only looks at the hips; thighs and knees were freed for leg
  strokes.
- **Why it was added:** default pose at rest. The README requires the zero-command pose to match the default pose.
- **Share:** −0.09.
- **Verdict: Optional (overlap).** Three terms do almost the same thing: this one, `joint_deviation_hip` and
  `stand_still`. Use one hip-posture term plus one standing-pose term (`thigh_calf_hold`).

### `joint_deviation_hip`, weight −0.4
- **What it does:** penalises the hip (sideways leg) joints moving away from zero, relaxed at speed and for sidesteps
  and turns.
- **Why it was added:** keeps the legs under the body sideways, so the robot doesn't splay out.
- **Share:** −0.09.
- **Verdict: Keep, as the one hip-posture term.**

### `stand_still`, weight −0.5
- **What it does:** penalises any joint away from default when the command is zero, the body is still and upright.
- **Why it was added:** standard "hold the default pose when idle" term, taken from a Go2 robot setup.
- **Share:** −0.004.
- **Verdict: Drop.** `thigh_calf_hold` does this better: it also covers the first moments after the episode starts,
  and it's what actually fixed the sagging stance.

### `no_command_motion`, weight −0.005
- **What it does:** at zero command, penalises any body motion and wheel spinning.
- **Why it was added:** the bell-curve rewards still give nearly full marks for a slow creep at zero command, so
  nothing made a wheeled robot come to a dead stop.
- **Share:** −0.04.
- **Verdict: Keep.** It's tiny but it is the only thing that pins the wheels.

---

## 3. Smooth and efficient movement

### `joint_torques`, weight −0.00002
- **What it does:** penalises the sum of squared motor torques.
- **Why it was added:** standard effort term, taken from the Go2 setup.
- **Share:** −0.035.
- **Verdict: Optional.** `cost_of_transport` already measures energy in the way that's actually judged.

### `action_rate`, weight −0.06
- **What it does:** penalises leg targets changing a lot from one step to the next. It's eased 60 % at very high
  commands, because fast strokes need fast changes.
- **Why it was added:** standard anti-jitter term. Real motors can't follow jumpy commands.
- **Share:** −0.37.
- **Verdict: Essential** for the real robot. Unsmooth policies don't transfer.

### `smoothness`, weight −0.03
- **What it does:** penalises the leg targets' acceleration (jerk). It catches back-and-forth buzzing, which can have
  a low average change but violent jerk.
- **Why it was added:** `action_rate` alone missed fast buzzing.
- **Share:** −0.32.
- **Verdict: Keep.**

### `wheel_action_rate`, weight −0.0075, and `wheel_action_smoothness`, weight −0.00375
- **What they do:** the same two penalties, but only on the 4 wheel commands, and much lighter.
- **Why they were added:** the leg-strength penalty on the wheels fought wheel-speed tracking. With no penalty at all,
  the wheels' exploration noise ran away (a known issue: the wheel noise had to be capped). Light separate terms
  solve both.
- **Share:** −0.08 and −0.10.
- **Verdict: Keep both.**

### `cost_of_transport`, weight −0.4
- **What it does:** penalises motor power divided by (weight × speed). That's energy per metre, the efficiency metric
  the organisers judge. It's eased while the robot is learning to skate.
- **Why it was added:** it's a scored metric. It's per metre, not per second, so it doesn't fight speed.
- **Share:** −0.26.
- **Verdict: Keep** (it's scored). Consider leaving it out for the first few thousand iterations of a fresh start, so
  it doesn't discourage exploring leg strokes.

### `ground_reaction_force_moving`, weight −0.00002
- **What it does:** while moving, penalises any wheel load above 100 N, i.e. stomping.
- **Why it was added:** the first version penalised all load, which was a constant and did nothing. This one prices
  only overload.
- **Share:** −0.09.
- **Verdict: Optional.** `soft_landing` and `touchdown_impact` target the same thing, hard landings, more directly.

---

## 4. Wheel contact and the shape of the gait

These terms try to teach a stride on wheels: when to lift a leg, which legs, and how to push. They're the most
hand-tuned part of the reward. The measurements show several of them earn almost nothing.

### `wheel_air_dwell`, weight −1.0
- **What it does:** penalises any wheel staying off the ground longer than 0.05 s. It's relaxed at high speed, for
  sideways and turn commands, and when stuck.
- **Why it was added:** a wheeled robot should drive on its wheels. Without it, legged policies hop or hold a wheel
  1 mm off the ground. It's relaxed exactly where steps are genuinely needed.
- **Share:** −0.04.
- **Verdict: Essential.** It's what makes this a wheeled robot rather than a walker.

### `wheel_contact_cycles`, weight −0.005
- **What it does:** a small charge for every wheel touchdown, relaxed at speed and for sideways and turn commands.
- **Why it was added:** closes a loophole in `wheel_air_dwell`. The robot could do tiny rapid hops, each shorter than
  the 0.05 s grace time, and never be charged.
- **Share:** −0.04.
- **Verdict: Keep** while `wheel_air_dwell` is used. They're a pair.

### `soft_landing`, weight −0.006
- **What it does:** at each wheel touchdown, penalises the peak impact force (capped at 500 N).
- **Why it was added:** hard landings damage hardware and cause bounces. It was tripled on `gallop_experiment` so
  the robot would land softly instead of tucking its front wheels under its body.
- **Share:** −0.68, one of the larger penalties.
- **Verdict: Keep.** Use either this or `touchdown_impact`; this one is more established.

### `touchdown_slip`, weight −0.02
- **What it does:** after a real stride (at least 0.05 s in the air), penalises a wheel that lands spinning at the
  wrong speed for the ground speed, i.e. skidding.
- **Why it was added:** a skidding landing wastes speed and scrubs the tyre.
- **Share:** −0.07.
- **Verdict: Optional.** It's a fine-tuning term; a fresh run doesn't need it.

### `leg_utility_swing`, weight +0.5
- **What it does:** for each leg, works out how close the wheel is to the edge of its comfortable reach. It rewards
  lifting a leg that's near the edge and putting it back near the centre. It penalises lifting a leg needlessly, and
  dragging one beyond its reach.
- **Why it was added:** it comes from a published wheeled-legged gait method (Bjelonic et al. 2020): steps should
  have a reason.
- **Share:** +0.04, nearly nothing.
- **Verdict: Drop.** It's complex and inert here.

### `neighbor_swing`, weight −0.5
- **What it does:** counts pairs of neighbouring legs (front pair, rear pair, or the two legs on one side) in the air
  at the same time.
- **Why it was added:** same paper: two neighbouring legs off the ground at once leaves a support base too narrow to
  balance on.
- **Share:** −0.40, so it's actively shaping the gait.
- **Verdict: Keep.** It's a simple, physically sound safety rule for strides.

### `diagonal_stroke`, weight +0.4
- **What it does:** pays 1 when exactly one diagonal pair (front-left with rear-right, or the other two) is in the air
  at high speed.
- **Why it was added:** to point the robot toward the stable trotting pattern faster.
- **Share:** +0.014, essentially nothing.
- **Verdict: Drop.** The robot doesn't earn it, so it isn't teaching anything.

### `stance_leg_push`, weight +0.6
- **What it does:** pays for sweeping a grounded wheel backwards while the wheel motor is near its speed limit
  (34–40 rad/s).
- **Why it was added:** above about 40 rad/s the wheel motor has no torque left, so pushing back with the leg is the
  only way to go faster.
- **Share:** +0.019, essentially nothing.
- **Verdict: Drop.** `coordinated_stroke` replaced it, and the docstring of that term explains why this one's wheel
  speed gate was wrong.

### `coordinated_stroke`, weight +5.0
- **What it does:** above rolling speed, pays for a flat, backward sweep of each grounded wheel hub, made by the hip
  and knee joints working together (the body's own rotation is removed).
- **Why it was added:** it's the actual thrust stroke. Near top speed the wheel motor has almost no torque left, and
  sweeping the hub back makes the body outrun the wheel. It's a rework of `stance_leg_push` from run 12.
- **Share:** +0.14. Small, but it only applies at high commands.
- **Verdict: Keep, if top speed above about 3.5 m/s matters.** It's the most physically grounded stroke term.

### `stride_air_time`, weight +1.0
- **What it does:** at high speed, pays for how long each wheel was in the air (0.1–0.4 s counts) when it lands.
- **Why it was added:** the classic "feet air time" reward from legged_gym. In the 11,000 analysis, speed followed
  stroke length, and longer flight means a longer stroke.
- **Share:** +0.31.
- **Verdict: Keep** for a striding gait at speed.

---

## 5. Safety limits and leg geometry

Most of these show near-zero numbers because they work: the robot has learned not to break the rule. Removing one
risks bringing the problem back.

### `self_collision`, weight −1.0
- **What it does:** counts leg bodies touching another part of the robot.
- **Why it was added:** self-collision is counted in scoring.
- **Share:** −0.003.
- **Verdict: Essential** (it's scored).

### `self_collision_barrier`, weight −2.0
- **What it does:** penalises the lower legs getting within 19 cm (same side) or 10 cm (left/right) of each other,
  before they actually touch.
- **Why it was added:** an early warning is much easier to learn from than an actual collision, which is rare.
- **Share:** −0.002.
- **Verdict: Keep.** With this in place, `self_collision` alone is almost never triggered.

### `stance_width`, weight −1.0
- **What it does:** penalises the left and right wheels getting closer than 0.22 m or further than 0.55 m apart.
- **Why it was added:** in run 3, with hip penalties relaxed at speed, the legs closed in until the robot rolled over.
- **Share:** −0.07.
- **Verdict: Keep.**

### `knee_clearance`, weight −3.0
- **What it does:** penalises any knee getting within 12 cm of the ground; the closer, the more it costs.
- **Why it was added:** knees near the ground at speed come right before a knee strike, which ends the episode.
- **Share:** −0.005.
- **Verdict: Keep** (guard rail).

### `joint_stop_proximity`, weight −5.0
- **What it does:** penalises any joint within 0.1 rad of its hard stop.
- **Why it was added:** in run 7 the knees sat on their straight-leg stop 12–20 % of the time at speed, banging into
  it. The joint limits themselves are unchanged.
- **Share:** −0.07.
- **Verdict: Keep.** It protects the hardware.

### `hip_thigh_overspeed`, weight −2.0, and `calf_overspeed`, weight −2.0
- **What they do:** penalise a joint moving faster than 90 % of its motor's no-load speed.
- **Why they were added:** a DC motor gives no torque at its no-load speed; beyond it, the ground is dragging the
  joint. Knees reached 127 % of no-load speed in run 7.
- **Share:** 0.000 and −0.02.
- **Verdict:**
  - **`calf_overspeed`: Keep.** The knees are the slow motors and do approach their limit.
  - **`hip_thigh_overspeed`: Optional.** It was exactly zero: those motors are never near their limit.

### `hip_excess`, weight −2.0
- **What it does:** penalises any actual hip angle beyond ±0.419 rad.
- **Why it was added:** the policy's hip command is clipped at ±0.419, but under turns and pushes the hip was still
  being pushed out to 0.73 rad. Clipping the command doesn't stop the joint being forced.
- **Share:** −0.11.
- **Verdict: Keep.**

---

## 6. The CG terms (centre-of-gravity safety)

These use the true centre of gravity (robot plus payload) from the simulator. Only the critic sees it; the actor
estimates it from its own sensors.

### `cg_band_inside`, weight +0.5
- **What it does:** +0.5 while the CG height is inside its safe band (above 0.28 m, below about 0.48–0.51 m depending
  on speed).
- **Why it was added:** a positive reward for staying in the measured safe height band.
- **Share:** +0.39, but the robot is inside the band 98 % of the time.
- **Verdict: Drop.** A reward you get almost always is just a second survival bonus. `cg_band_violation` and the
  CG-floor termination do the real enforcing.

### `cg_band_violation`, weight −1.0
- **What it does:** penalises the CG going above the safe band (easy to tip) or below the 0.28 m floor (crouched,
  with knees near the ground). Below the floor is charged 4× more at low speed.
- **Why it was added:** too high and the robot tips in turns; too low and the knees strike the ground. The scratch run
  crouched to 0.26 m at speed with knees within 5 cm of the ground.
- **Share:** −0.012, small because the robot stays inside.
- **Verdict: Keep** (guard rail).

### `tip_margin_lateral`, weight −3.0
- **What it does:** computes how close the robot is to tipping sideways in a turn. The ratio is turn force × CG
  height ÷ (gravity × distance to the outer wheels), where 1 means on the edge. It penalises the ratio going above
  0.5.
- **Why it was added:** it's the physics of rollover. It gives the robot a direct signal before it actually tips.
- **Share:** −0.09.
- **Verdict: Keep.** It's the most important CG term for fast turning.

### `tip_margin_longitudinal`, weight −1.5
- **What it does:** the same tipping ratio forward and backward, for hard braking and acceleration.
- **Why it was added:** to stop pitching over on hard stops.
- **Share:** −0.05.
- **Verdict: Optional.** Pitch-over is rare compared with sideways tipping, and the command slew limit in the deploy
  wrapper already limits acceleration.

### `load_transfer`, weight −1.0
- **What it does:** penalises when most of the weight shifts to one side's wheels (above 60 % imbalance).
- **Why it was added:** a side going light is the first sign of tipping.
- **Share:** −0.14.
- **Verdict: Optional.** It measures the same danger as `tip_margin_lateral`, through a different symptom. Keep one.

### `friction_use`, weight −0.5
- **What it does:** penalises any wheel using more than 80 % of its available grip (sideways and forward force
  compared with grip × load).
- **Why it was added:** a wheel at its grip limit is about to slip. It matters most on low-grip ground and with
  uneven grip per wheel, which is in the evaluator's terrain test.
- **Share:** −0.22.
- **Verdict: Keep.** It's well grounded and matters for the slippery-ground test.

---

## 7. Terms added on `gallop_experiment`

### `thigh_calf_hold`, weight −0.5
- **What it does:** while standing (near-zero command) and during the first 0.4 s of each episode, penalises the
  thigh and knee joints being away from their default angles.
- **Why it was added:** with 10 kg on board at zero command, the old policy sagged: front knee down to 0.198 m (it
  should be 0.241), body down to 0.384 m (should be 0.44). The robot must start the dash from the default pose with
  at least 10 kg. Thighs and knees had no standing-pose term at all.
- **Share:** −1.26, the largest penalty. The robot is still working against it.
- **Verdict: Essential.** It fixed the stance (knee back to 0.24–0.30 m) and it's a hard requirement of the dash.
  Consider weight −0.3 so it costs less.

### `base_height_standing`, weight −0.5
- **What it does:** while standing, penalises the body sagging below 0.44 m.
- **Why it was added:** same sag problem as `thigh_calf_hold`.
- **Share:** −0.009, nearly nothing.
- **Verdict: Drop.** If the joints are at their default angles, the height is automatically right, so
  `thigh_calf_hold` already covers it.

### `wheel_fore_aft_range`, weight −0.6
- **What it does:** penalises any wheel going too far forward or backward relative to its hip. Front wheels must
  stay between 6 cm behind and 15 cm ahead of the hip; rear wheels between 20 cm behind and 4 cm ahead.
- **Why it was added:** at 6 m/s the old policy ran its front wheels 20 cm behind the front hips, right under the CG.
  That leaves almost no support in front, so a push from above or in front could tip it over.
- **Share:** −0.39.
- **Verdict: Keep, but weigh it carefully.** It answers a real stability risk. At full strength it outweighed all the
  forward-speed rewards, and top speed fell from 6 to about 4.3 m/s. It's a direct trade of speed for stability:
  start it weak and raise it.

### `wheelbase_min`, weight −0.6
- **What it does:** penalises the front-to-rear wheel distance on either side dropping below 0.43 m (default
  0.537 m).
- **Why it was added:** same problem: the wheelbase shrank to 0.23 m at speed.
- **Share:** −0.41.
- **Verdict: Optional.** It mostly duplicates `wheel_fore_aft_range`; front wheels in their window already keep the
  wheelbase long. Keep one of the two.

### `touchdown_impact`, weight −0.5
- **What it does:** at each wheel touchdown, penalises the wheel hitting the ground faster than 0.3 m/s downward.
- **Why it was added:** the idea was to fix landing impacts by landing softly with the knee giving way, instead of
  tucking the front legs back.
- **Share:** −0.03.
- **Verdict: Optional.** `soft_landing` measures the same thing (impact force rather than impact speed) and is
  established. Keep one.

---

## 8. Summary: a suggested set for a fresh start

### Scorecard

| Verdict | Count | Terms |
|---|---|---|
| **Essential** | 12 | `track_lin_vel_x`, `track_ang_vel_z_lin`, `low_speed_linear`, `heading_hold`, `fall`, `flat_orientation`, `action_rate`, `wheel_air_dwell`, `self_collision`, `thigh_calf_hold`, plus one sideways term (`track_lin_vel_y`) and one progress term (`com_forward_progress`) |
| **Keep** | 27 | `speed_beyond_rolling`, `com_off_direction`, `lin_vel_z`, `ang_vel_xy`, `base_height`, `joint_deviation_hip`, `no_command_motion`, `smoothness`, `wheel_action_rate`, `wheel_action_smoothness`, `cost_of_transport`, `wheel_contact_cycles`, `soft_landing`, `neighbor_swing`, `coordinated_stroke`, `stride_air_time`, `self_collision_barrier`, `stance_width`, `knee_clearance`, `joint_stop_proximity`, `calf_overspeed`, `hip_excess`, `cg_band_violation`, `tip_margin_lateral`, `friction_use`, `wheel_fore_aft_range`, and `off_direction` only if you choose the `directional_progress` pair |
| **Optional** | 17 | `track_lin_vel_x_filtered`, `track_avg_lin_vel_xy`, `track_lin_vel_y_lin`, `track_ang_vel_z`, `directional_progress`, `position_stall`, `straight_line_bias`, `alive`, `joint_pos_penalty`, `joint_torques`, `ground_reaction_force_moving`, `touchdown_slip`, `hip_thigh_overspeed`, `tip_margin_longitudinal`, `load_transfer`, `wheelbase_min`, `touchdown_impact` |
| **Drop** | 10 | `track_lin_vel_x_lin`, `low_speed_precision`, `segment_position_goal`, `position_progress`, `stand_still`, `leg_utility_swing`, `diagonal_stroke`, `stance_leg_push`, `cg_band_inside`, `base_height_standing` |

### The main redundancies

| Purpose | Terms doing it now | Keep |
|---|---|---|
| Forward speed | 12 | `track_lin_vel_x` + `low_speed_linear` + `com_forward_progress` (+ `speed_beyond_rolling` for top speed) |
| Smoothed speed for strides | 2 | `track_lin_vel_x_filtered` |
| Sideways | 2 | `track_lin_vel_y` |
| Turning | 2 | `track_ang_vel_z_lin` |
| Drift / heading | 2 | `heading_hold` |
| Progress in the right direction | 2 pairs | `com_forward_progress` + `com_off_direction` |
| Posture | 4 | `joint_deviation_hip` + `thigh_calf_hold` |
| Landing impact | 3 | `soft_landing` |
| Tipping sideways | 2 | `tip_margin_lateral` |
| Wheel spacing | 2 | `wheel_fore_aft_range` |

### Suggested set: 39 terms instead of 66

1. **Tracking:** `track_lin_vel_x`, `low_speed_linear`, `speed_beyond_rolling`, `track_lin_vel_x_filtered`,
   `track_lin_vel_y`, `track_ang_vel_z_lin`, `heading_hold`, `com_forward_progress`, `com_off_direction`.
2. **Upright and posture:** `fall`, `lin_vel_z`, `ang_vel_xy`, `flat_orientation`, `base_height`,
   `joint_deviation_hip`, `thigh_calf_hold`, `no_command_motion`.
3. **Smoothness and energy:** `action_rate`, `smoothness`, `wheel_action_rate`, `wheel_action_smoothness`,
   `cost_of_transport`.
4. **Wheels and gait:** `wheel_air_dwell`, `wheel_contact_cycles`, `soft_landing`, `neighbor_swing`,
   `coordinated_stroke`, `stride_air_time`.
5. **Safety:** `self_collision`, `self_collision_barrier`, `stance_width`, `knee_clearance`, `joint_stop_proximity`,
   `calf_overspeed`, `hip_excess`.
6. **CG:** `cg_band_violation`, `tip_margin_lateral`, `friction_use`.
7. **Your stability asks:** `wheel_fore_aft_range`, started weak (for example −0.1) and raised once speed is stable.

That is all 12 Essential terms plus all 27 Keep terms. To go smaller, the first to leave are
`track_lin_vel_x_filtered`, `speed_beyond_rolling` (only if top speed doesn't matter), `friction_use`,
`wheel_contact_cycles` and `cost_of_transport` (add it back once the gait is learned).

### Three cautions for the fresh start

1. **Weigh penalties against the speed rewards.** On this run the forward-speed terms together paid about 6–7 per
   episode-second. Any single penalty that can reach that size will win, and the robot will give up speed for it.
   That's what happened with the wheel window.
2. **Stroke terms only make sense once rolling works.** `coordinated_stroke` and `stride_air_time` are gated to
   high commands. That's right: in early training the robot should learn to drive on its wheels first.
3. **Guard-rail penalties look useless in the logs because they work.** Don't drop `self_collision_barrier`,
   `knee_clearance`, `cg_band_violation` or `hip_excess` just because their numbers are near zero.
