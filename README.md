# DHAV-Hy — High-Speed Locomotion

Starter code for **Inter IIT Tech Meet 15.0 — High speed locomotion policy for a
wheeled quadruped** (xTerra Robotics).

Your job: train a blind RL locomotion policy that drives DHAV-Hy as fast as it can, without falling, while staying controllable. This repo
gives you a working train → evaluate loop so you don't start from zero. The
interesting work — architecture, reward design, curriculum, training
methodology — is yours.

Read `xTerra Robotics.pdf` in this repo for the full problem statement. The
short version:

| | |
|---|---|
| **Main criterion** | peak forward velocity |
| **Also judged** | cost of transport, lateral/yaw tracking, no falls, no self-collisions, yaw control *at speed*, ≥10 kg payload, sim-to-real measures |
| **Sensing** | blind — joint states + IMU only. No cameras, no LiDAR, no height scans |
| **Control** | 50 Hz, 16 outputs: 12 leg joints position-controlled, 4 wheels velocity-controlled |
| **Fall** | 70° pitch or roll ends your run |
| **Scoring** | 60% real run · 25% hidden sim eval · 10% technical report · 5% novelty presentation |

---

## 1. Submission contract — read this first

**The architecture in your committed code must match the weights in your
`final.pt`, at every commit.**

We reconstruct your policy from the runner/model files in your repo and load
your checkpoint into it. If the code at that commit builds a different network
than the one your weights were trained in, the load fails or — worse — silently
succeeds with the wrong shape and your policy behaves like noise. Either way we
cannot score you.

### What you submit: the `submission/` folder

Your current policy and its contract live in `submission/`, always up to date:

```
submission/
  final.pt        your latest policy checkpoint
  deploy.yaml     its contract — written next to the checkpoint by the trainer
  agent.yaml      the runner config it trained under
  MODEL_CARD.md   what the policy is, how it was trained, what it cannot do
```

`MODEL_CARD.md` ships filled in for the example policy; keep its structure and
replace the content. Write the **Known limitations** section honestly — we
will find the gaps by running your policy, and a card that admits them reads
as competence, not weakness. It also does most of the work of your technical
report, which is separately worth 10%.

Copy all three out of the run directory together, from the **same run**:

```bash
cp logs/.../<run>/model_<N>.pt      submission/final.pt
cp logs/.../<run>/params/deploy.yaml submission/
cp logs/.../<run>/params/agent.yaml  submission/
```

`deploy.yaml` is the contract we and the evaluator read your policy through —
joint order, action scales, PD gains, per-joint clips, observation layout,
velocity limits. `agent.yaml` carries things the weights cannot encode, the
activation function most of all: a ReLU-trained network rebuilt as ELU keeps
every weight and computes a different function, and nothing about the
checkpoint reveals the mistake. Ship them from the same run as the checkpoint
or they describe a policy you are not submitting.

The folder ships with an example so you can see the shape. Replace it.

Practically:

- Commit the architecture change **in the same commit** as the checkpoint it
  produced. Never push a `final.pt` from an architecture you have since edited.
- If you add layers, change widths, change the observation layout, change the
  history length, or swap the activation — that is an architecture change.
- Anything needed to reproduce your result end-to-end belongs in the repo.

**Check `deploy.yaml` before every push.** Open it and confirm the **velocity
limits** are what you actually trained against, along with the joint order,
action scales, PD gains and per-joint clips. A stale or wrong velocity limit
means your policy is replayed against a different actuator envelope than it
learned in, and it will underperform for reasons that have nothing to do with
your policy. Cheap check, expensive class of mistake.

Sanity check before you push: in a clean checkout of that exact commit, run

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

If that works, we can score it.

---

## 2. Licensing — one carve-out to know about

The code is Apache-2.0. **The robot description is not.**

`xterra_loco/mjlab/assets/dhav1w/` — the MJCF, STL meshes and URDF — is
derived from xTerra's CAD for commercial hardware and carries its own licence
(`xterra_loco/mjlab/assets/dhav1w/LICENSE`). You may use, modify and
redistribute it for this competition and for non-commercial research, inside a
fork of this repository. Commercial use, manufacturing hardware from it, and
redistributing it elsewhere are reserved.

Nothing here restricts what you need to do: train, modify the model, evaluate,
and submit. See `NOTICE` and `licenses/`.

## 3. Setup

```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions we develop against — a known-good
set rather than a hard floor. Install **torch from the PyTorch index** for your
own CUDA version rather than from that file; ours is a CUDA 12.8 build.

Verify:

```bash
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
```

Everything runs on MuJoCo via [mjlab](https://github.com/mujocolab/mjlab) with
`rsl_rl` PPO. No Isaac Sim required. We are not limiting you to mjlab though, feel free to try isaaclab

---

## 4. Quick start

**Train:**

```bash
scripts/train_hs_dhav1w.sh                        # background, nohup
FOREGROUND=1 scripts/train_hs_dhav1w.sh           # watch it
NUM_ENVS=1024 MAX_ITER=5000 scripts/train_hs_dhav1w.sh
scripts/train_hs_dhav1w.sh --seed 7               # extra args pass through
```

Checkpoints and `params/deploy.yaml` land under
`logs/him_rsl_rl/<experiment>/<run>/`.

**Watch training with TensorBoard.** Every run logs there by default:

```bash
tensorboard --logdir logs/
```

Then open <http://localhost:6006>. Point `--logdir` at `logs/` rather than a
single run and you get every run overlaid on the same axes, which is how you
compare two ideas. The curves worth watching first are the episode reward, the
per-term reward breakdown (which term is actually paying, and which is just
noise), episode length (are episodes ending early because the robot is
falling?), the action-noise standard deviation, and your curriculum level. A
run that has gone flat on all of them is finished — see the training guidance
below.

**Warm-start from an earlier policy** to train in stages:

```bash
python scripts/mjlab/train.py --task <task> --warm_start logs/.../model_500.pt
```

That transfers the actor and critic weights only; the optimizer, iteration
counter and curriculum all start fresh, so the new stage runs its full
schedule against an already-competent policy. It is different from `--resume`,
which continues the *same* run and restores the optimizer and iteration count
as well. The donor must have the same observation and action widths — loading
is strict, so a mismatch fails immediately rather than half-loading.

**Evaluate:**

```bash
scripts/eval_hs_dhav1w.sh <path/to/model_N.pt>
VIEWER=1 scripts/eval_hs_dhav1w.sh <ckpt.pt>      # watch it live
TERRAIN=1 scripts/eval_hs_dhav1w.sh <ckpt.pt>     # + terrain pass
```

This sweeps the command box and writes `runs.csv`, `summary.csv` and figures
under `analysis/hs_dhav1w/`. It reads the run's own `deploy.yaml`, so it
replays your policy with exactly the gains, action scales, joint order and
clips it trained with.

**Look at the robot:**

```bash
python -m xterra_loco.mjlab.assets.dhav1w.dhav1w_constants
```

---

## 5. Layout

```
scripts/
  train_hs_dhav1w.sh            training entry point (ignoreable)
  eval_hs_dhav1w.sh             evaluation entry point
  mjlab/train.py                the trainer the wrapper calls
  eval_policy_dhav1w.py         command-sweep evaluator
  sim2sim_mujoco_dhav1w.py      single-rollout MuJoCo driver + obs/action contract
  _*.py                         helpers: actuator model, scenes, contacts, analytics

xterra_loco/mjlab/
  assets/dhav1w/                MJCF, meshes, robot constants
  rl/                           the runner (architecture lives here)
  tasks/velocity/
    config/dhav1w/              env + PPO configs for the task
    mdp/                        rewards, curricula, observations, terminations,
                                domain randomization
  terrains/                     terrain generators
  deploy/                       writes deploy.yaml (the policy contract)
```

The two files you will spend most of your time in are
`tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py` (env, rewards,
curriculum, terrain) and `tasks/velocity/mdp/rewards.py` (reward
implementations).

---

## 6. Know the robot before you tune rewards

Most wasted weeks on this problem come from fighting a limit that is in the
hardware, not the reward table.

**Rolling alone tops out at ~3.44 m/s — the robot does not.** The wheels
cannot spin faster than 40 rad/s, so the speed you can get from rolling is
`40 × 0.086 m = 3.44 m/s`. That is a wheel limit, not a robot limit: this is a
*wheeled quadruped*, and the legs can propel it too. Going faster than rolling
allows is possible, and it is a legs problem rather than a wheels problem.

In simulation the wheel limit emerges rather than being clamped: the motor's
available torque falls as the wheel spins up, and free-spin is where what is
left exactly cancels the joint's own friction and damping:

```
available  14 N·m × (1 − ω/45)        losses  0.2 + 0.0339·ω
equal at   ω = 40 rad/s  →  40 × 0.086 m  =  3.44 m/s
```

Note 45 rad/s is the **no-load intercept**, not a reachable wheel speed — the
motor makes zero torque there. Multiplying 45 × 0.086 = 3.87 m/s is a trap;
that rolling speed does not exist.

What this means in practice: as the wheels approach 40 rad/s their propulsive
contribution goes to zero, so any speed beyond that has to come from somewhere
else. Below ~3.44 m/s you can treat this as a wheeled robot. Above it, you
cannot — the wheels are along for the ride and the legs are doing the work.
Whether you go there, and how, is the interesting part of this problem.

What matters more than the rolling ceiling is **surplus torque at the speed
you command**. Per wheel:

| wheel speed | robot speed | net propulsive torque |
|---|---|---|
| 0 rad/s | 0.00 m/s | 13.80 N·m |
| 20 | 1.72 | 6.90 |
| 30 | 2.58 | 3.45 |
| 34.9 | 3.00 | 1.77 |
| 40 | 3.44 | 0.00 |

At 3.0 m/s there is 1.77 N·m per wheel — about 82 N of thrust on a ~23 kg
robot, 3.6 m/s² of acceleration. Enough on flat ground, not much left for
slopes. Budget accordingly.

**Legs:** hip and thigh are 40 N·m with a 19.03 rad/s no-load speed; the knee is
the same motor behind a 2:1 reduction, so 80 N·m at 9.52 rad/s. The knee's
torque-speed curve is 4× steeper than the hip's — gearing enters the slope as
*n²* — but peak power is identical (190 W), and at the same fraction of its own
free-spin speed the knee always has exactly 2× the torque. In practice the leg
curves never bind: at a realistic 2 rad/s a leg still has 89% of stall torque.
The wheel curve is the one that bites.

### Know that actuators have limits, and that those limits depend on speed

If you take one thing from this section, take this: **a motor's available
torque is not a constant. It falls as the joint spins faster.** Every number
above follows from that. A policy that assumes it can have full torque at full
speed is writing cheques the hardware will not cash, and the failure shows up
at exactly the moment you care about — at the top of the dash, where there is
least margin.

**The endpoints are real. The curve between them is an approximation.** Max
torque and max speed per joint — 40 N·m / 19.03 rad/s for hip and thigh,
80 N·m / 9.52 rad/s for the knee, 14 N·m / 40 rad/s for the wheels — are
correct and you should respect them. What the simulator draws *between* those
two points is a linear droop from stall torque to no-load speed. That is the
standard first-order brushless-DC model and a sound approximation, but it is
not a measured characterisation of this hardware, and we may refine it.

So you do not need a perfect curve, and you should not chase one. You do need
*something BLDC-shaped* — torque high at low speed, falling roughly linearly,
reaching zero near the no-load speed. Anything in that family will teach your
policy the right lesson. What will hurt you is modelling no curve at all: a
flat torque cap lets the policy believe in acceleration it cannot have, and
that belief is unlearnable on hardware.

Design against the endpoints and against the shape of the family, not against
the precise slope. A solution that only works because of the exact
interpolation will move when we refine the model, and will move again on the
real robot — which is not a straight line either.

**Put your torque-speed curve in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`.**
That is where every actuator parameter lives, and the actuator configs there
are what the simulator and `deploy.yaml` both read — so a change made there
reaches training and evaluation together, and nothing else needs editing. The
fields that define the curve:

| | |
|---|---|
| `saturation_effort` | stall torque — the torque at zero speed |
| `velocity_limit` | the no-load speed, where available torque reaches zero |
| `effort_limit` | a flat cap applied on top of the curve |

Between them, a linear droop from `saturation_effort` at rest to zero at
`velocity_limit`. Wheels are `DHAV1W_WHEEL_ACTUATOR_CFG`, legs are
`DHAV1W_HIP_ACTUATOR_CFG` and `DHAV1W_KNEE_ACTUATOR_CFG`.

If you model the curve differently, do it there rather than clamping speed
somewhere downstream. Note the wheel's joint damping is *derived* from the two
wheel speeds so the free-spin balance lands where it should, and it has to
stay consistent with the `damping` on the `wheel` joint class in
`xmls/dhav1w.xml` — the comments in that file say which numbers depend on
which.

**Operating envelope**, from the problem statement:

- payload ≥10 kg, mounted on top; COM can shift ±7 cm in x/y and +14 cm in z
- lateral push of 250 N for 0.1 s
- surface friction is unknown — it is part of the sim-to-real gap
- obstacles up to ~10 cm, uneven terrain
- 70° pitch/roll = fall = run over

### At zero command, stand in the robot's actual stance

**When the velocity command is zero, your policy should settle into the
robot's real default stance — the same joint angles the hardware is
calibrated to.** That pose is `INIT_STATE` in
`assets/dhav1w/dhav1w_constants.py`, and it is what `deploy.yaml` records as
`default_joint_pos`:

```
hip    0.0  all four
thigh  0.65 front,  0.87 rear
calf  -1.44 front, -1.37528 rear
→ base sits at 0.44049 m, all four wheels level
```

Nothing stops a policy drifting away from this. A reward table that pays for
forward progress and says little about posture will happily converge on a
crouch, a splay, or a nose-down lean that happens to be convenient in
simulation, and it will hold that pose at zero command because nothing
penalises it.

That costs you on the day, for a concrete reason: **we zero-calibrate the
robot and hand it to you in its standing pose, and the 100 m dash starts from
standing.** If your policy's idea of "at rest" is 5 cm lower and splayed, the
very first thing it does on hardware is lurch from the real stance into its
own — unprompted, before the run has started, with a 10 kg payload on top.
That transient is where policies fall over, and it is entirely avoidable.

So check it explicitly rather than assuming: command zero velocity, let it
settle, and compare the joint angles against `default_joint_pos`. They should
match closely. If they do not, you want a posture term — a penalty on
deviation from the default pose, gated on the command being near zero — and
it is much cheaper to add that early than to discover the mismatch at the
finals.

### These numbers may change

We are still developing DHAV-Hy. Masses, inertias, actuator parameters and the
MJCF may be updated during the problem statement period, and we will tell you
when they are.

Do not panic when that happens, and do not build a solution that depends on the
third decimal place of any of these. Chasing high speed is mostly about reward
shaping, curriculum and training methodology — none of which should be
sensitive to a 5% mass change. If a model update breaks your policy outright,
that is a signal your policy was overfitted to the characterisation, which is
also exactly what will fail you on real hardware.

---

### Don't over-think the hardware-coupled constants — ask us

PD gains (`kp`, `kd`), action scales, torque and velocity limits, joint limits,
masses and inertias are **characterisations of a real robot**, not free
hyperparameters. They are set to what the hardware actually does. Tuning them
to make your simulated policy faster does not make the real robot faster; it
makes your simulation a worse model of it, and the gap shows up on the day.

So: leave them alone by default, and do not spend time sweeping them. If you
have a specific reason to believe one should change — you can show the current
value is inconsistent, or your approach genuinely needs a different control
interface — **ask us before changing it.** We will either confirm the value, give
you the right one, or explain the constraint behind it. That conversation takes
minutes and is much cheaper than discovering at the finals that your policy was
trained against a robot that does not exist.

The same goes for anything else that looks like it was measured rather than
chosen. If you are unsure which category a number is in, ask.

## 7. Training guidance

**Any time your GPU is not training a policy is wasted GPU time.** You have a
fixed number of GPU-hours before the deadline and they do not roll over. An
idle card while you read logs, argue about a reward term, or write your report
is throughput you never get back. Queue the next experiment *before* you start
analysing the last one. Decide what you would run next while the current run is
still going, so there is never a gap between one run ending and the next
starting. Treat an idle GPU as a bug.

**Warm-start. It is the highest-leverage trick available to you.** Training a
fast policy from random initialisation, on rough terrain, under a heavy
payload, against a wide command range is asking the optimiser to solve four
problems at once — and it will usually solve them by standing still. Instead,
build up:

1. Train a policy that simply walks and tracks reliably at modest speed, on
   easy terrain, with light randomisation. This converges fast.
2. Warm-start from those weights and raise *one* thing — the command ceiling,
   or the terrain difficulty, or the payload band.
3. Repeat.

Each stage starts from a policy that already knows how to stand, balance and
roll, so it spends its gradient on the new difficulty instead of rediscovering
locomotion. In practice a warm-started chain reaches a speed that a
from-scratch run at the same final settings never reaches at all — and it gets
there in a fraction of the wall-clock, which matters given the point above
about GPU hours.

Two things to watch. A warm start is only valid if the observation and action
layout are unchanged between stages — different widths mean the weights do not
transfer, and a partially-loaded network is worse than a fresh one. And
anything in your setup that schedules on iteration count restarts from zero
when you warm-start, because the iteration counter does not carry over; check
that any such schedule is where you think it is at the start of each stage.

**Give up on a run that has converged.** The other half of the same coin: if
your reward curve and your curriculum have both plateaued and you are still
training in the hope that something shakes loose, you are burning those hours
for nothing. Kill it and change something. As a rule of thumb, **~2 hours of
training is enough to see whether an idea works.** A good idea looks good
early. Use that to run more experiments, not longer ones.

**Tune PPO in big steps.** Changing learning rate from 1e-3 to 9e-4 tells you
nothing — the run-to-run noise is larger than the effect. Move things by 2×, 5×,
10×, or change them structurally. Same for reward weights: if a term is not
changing behaviour, it is probably 10× too small, not 10% too small.

**Keep decimation at 2 or 4.** We run 2. Decimation is physics steps per control
step, and the control rate is fixed at 50 Hz by the hardware, so decimation sets
your physics timestep. Too high and contact dynamics get mushy and your sim
stops predicting the real robot; too low and you pay simulation time you do not
need.

**Domain randomization has an optimum, and more is not better.** Randomize too
hard and the policy stops solving your problem and starts solving the average of
every world you showed it — which means hedging, which means slow and
conservative. You want enough randomization that the policy is not brittle, and
not so much that it gives up speed to survive worlds it will never see. If
adding randomization makes your training speed drop and never recover, you
overdid it.

**Watch the reward economics.** Add up what the policy earns from tracking
against what it pays in penalties at the speed you want. If the penalties are
larger, standing still is optimal and the policy will discover that — it shows
up as a run that looks stable and goes nowhere. This is the single most common
way a high-speed run fails.

**Watch the tracking kernel at high command.** Exponential tracking rewards of
the form `exp(−e²/σ²)` go flat when σ is small relative to the command. At a
3 m/s command with σ = 0.25, a 1 m/s error pays `exp(−16) ≈ 1e-7` — and so does
its gradient. The tracking term is then invisible to the optimizer, only the
penalties have slope, and the policy stands still. If you use a per-command
kernel, scale σ with the command.

**Curriculum design will be vital.** What ships here is deliberately simple
and we expect you to replace it.

**Check that your curriculum can actually promote.** Know whether its lower
bound is a starting value or a hard floor — if commands are clamped at a floor
the policy cannot yet track, every environment is being graded on something
impossible and the curriculum never moves.

**Before blaming the reward table, check the plant.** Compare your command
ceiling against §6. Then check the net torque at that command. Then look at the
reward table.

---

## 8. Evaluation guidance

**Know the physics numbers behind any evaluation you run.** A policy's measured
top speed is a function of the ground it was measured on. Foot/wheel friction is
the big one: evaluate at μ = 1.0 and you will get a number you cannot reproduce
on a real field. Also check payload, terrain, and spawn height. When you compare
two policies, make sure you are comparing them on the same world — most
surprising regressions turn out to be a changed eval setting.

**Low policy standard deviation means smooth motion.** The action-noise σ your
policy settles at is a usable diagnostic. A policy that has converged to
confident, smooth, repeatable motion drives σ down. A policy still thrashing, or
one being pushed by a reward it cannot satisfy, keeps σ high — and high σ at
deploy time is visible as jitter on the real robot. Watch it as a training
signal, not just a hyperparameter.

**Evaluate across the whole command range, not at your best point.** Good mean
tracking can hide a failing high-command tail. `eval_hs_dhav1w.sh` sweeps the box
for exactly this reason. A policy that tracks 1 m/s beautifully and freezes above
2.5 m/s will look fine on average and score badly in the dash.

**Remember what is actually scored.** Speed is the main criterion, but cost of
transport, yaw control at speed, push recovery and not falling all count, and
the real run is 60% of your score. A policy that hits a great top speed and
falls once has scored zero on that run.

---

## 9. Things that will cost you time if you don't know them

- **The policy is blind.** No terrain information reaches the actor. If you add
  a privileged observation, it can only go to the critic — anything the actor
  sees must exist on the real robot from joint encoders and the IMU.
- **The critic may see more than the actor.** That asymmetry is free and useful.
- **The robot starts the dash from a standing pose.** Acceleration off the line
  is part of your time.
- **Only two attempts on hardware**, best counted. No re-run if the policy falls
  through its own fault.
- **`deploy.yaml` is the contract.** The trainer writes it next to every
  checkpoint — joint order, action scales, PD gains, per-joint clips, observation
  layout. The evaluator reads it. If you change the action or observation
  structure, make sure that file still describes it, or your eval silently grades
  something other than what you trained.
- **Observation ordering is not arbitrary.** The actor observation packs a
  multi-frame history. If you rebuild that vector anywhere yourself, match the
  layout exactly — a wrong ordering produces no error at all, just a policy that
  behaves like noise.
- **Check your GPU is not throttling.** If iterations are slower than you expect,
  look at clocks and memory before optimizing code.
- **Keep checkpoints you care about.** Copy a good `model_N.pt` somewhere safe,
  along with its `params/` directory — the architecture and activation cannot
  always be recovered from the weights alone.

---

## 10. Where to look in the code

| I want to... | File |
|---|---|
| change rewards / weights | `tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py` |
| write a new reward term | `tasks/velocity/mdp/rewards.py` |
| change the command range or curriculum | `..._env_cfg.py` → `speed_levels` |
| change terrain | `..._env_cfg.py` → terrain config, `mjlab/terrains/` |
| change domain randomization | `tasks/velocity/mdp/domain_randomization.py` |
| change PPO hyperparameters | `tasks/velocity/config/dhav1w/rl_cfg.py` |
| change the network architecture | `xterra_loco/mjlab/rl/` and `rl_cfg.py` |
| change robot masses / actuators | `assets/dhav1w/dhav1w_constants.py`, `assets/dhav1w/xmls/dhav1w.xml` |
| understand the obs/action contract | `scripts/sim2sim_mujoco_dhav1w.py` (module docstring) |

## 11. Read the papers — recent ones

Blind high-speed locomotion is a fast-moving area, and the published work on
velocity curricula, history encoders, state estimation from proprioception and
terrain-robust reward design applies almost directly to this problem.

**Restrict yourself to work from 2023 onward, and prefer the newest.** The
field moved substantially after 2023, and a 2020-era paper will send you down
an approach that has since been superseded — you will spend a week
reimplementing something that a later paper shows is unnecessary. If you find
two papers solving the same problem, read the more recent one first and work
backwards through its references only if you need the background.

When you read, look for what the authors did about the things you are stuck
on: how they scheduled command difficulty, what went into the actor versus the
critic, how they kept a blind policy stable at speed, and what they randomized
and by how much. Those details are usually in the appendix, not the abstract.

Good luck.
