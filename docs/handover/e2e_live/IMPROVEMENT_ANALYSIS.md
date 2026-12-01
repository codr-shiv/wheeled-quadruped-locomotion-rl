# Improvement analysis after S4V (2026-12-01)

Basis: everything measured today; references are SLOPE_ROOT_CAUSE.md sections and pipeline gates. No new runs.

The policy is the S4V winner (m3000), accepted by user override. Ranked by the organisers' order: the deployability
gate first (stability, smoothness, no self-collision, tracking), then speed and CoT.

## 1. Where the policy stands

| area | measured | verdict |
|---|---|---|
| falls, obstacles + 10 kg corner payload + random friction | 7 / 288 (S4T 16, S4 9) | good |
| slopes 15-25 deg, 0 / 10 kg | 0 falls, 0 self-contacts | good |
| flat top speed, 0 kg | 5.31 m/s at cmd 5.5; 4.93 at cmd 6.0 | close to 5.5; 6 not reached |
| flat top speed, 10 kg | 5.00 at cmd 5.5; 4.47 at cmd 6.0 | meets 5.0 |
| same-side wheel contacts (ww_probe) | 18 (S4T 7) | **weakest point for the "no self-collision" gate** |
| zero command on 15-25 deg | slides 0.1-0.5 m/s downhill | weak |
| yaw while driving | flat 0.76-0.85 of command; 25 deg across: ~0 | weak; the guidelines ask to "yaw comfortably at high forward speed" |
| audit smoothness | target-rate / joint-acc fails in lateral moves, fast yaw, 3 m/s gait (276 / 307) | weak for the smoothness gate |
| exploration std | ~1.6 (organisers' guideline < 0.3) | **not met** |
| latency | trained at S4's 20 ms only | untested at 40 ms on this policy |

## 2. Improvements, in priority order

Each item has the measured cause, the proposed change and how to judge it. Everything is the same procedure as
today: an offline screen first, then a pipeline stage from the config, judged on 288 runs.

### P1. Std < 0.3 (organisers' guideline; required)
- **Cause:** PPO with entropy 0.01; the std stays ~1.6.
- **Change:** the std-convergence step, last before final: `XT_STD_ANNEAL` to 0.25, entropy 0, KL anchor to the S4V
  winner. Recipe v2 (`train/branches/launch_conv2.sh`) on S4 gave std 0.25 with 11/288 falls; v1 failed (82/288).
- **Judge:** falls (288) not significantly worse, slopes, audit, speed at cmd 5.5 / 6.0.
- **Side benefit:** training then sees almost the deployed (mean) policy. That may cut the checkpoint-to-checkpoint
  swings (2-25 / 72) and may let small rewards act on the mean (see P4).
- **Cost:** ~1000 iterations (~40 min) + evaluation (~1 h).

### P2. Same-side wheel contacts (no-self-collision gate)
- **Cause:** S4V's faster, leg-driven stride brings the front and rear wheels together at ~4 m/s. The contacts happen at
  the same command and speed as in S4T, so the gait causes them, not the exposure (SLOPE_ROOT_CAUSE 20).
- **Change:** fine-tune from S4V with the 4 cm same-side floor ON (`speed.same_side.enabled: true`). It penalises
  gaps below 5 cm, where today only gaps below 2 cm are penalised. In the 400-iteration screen it did not raise
  contacts (15 vs G's 14) but fell more (5/72). Screen it longer (1000 iterations) from S4V's winner, with the anchor
  holding speed.
- **Judge:** ww_probe contacts back within noise of S4T (<= ~14), falls and speed not worse.

### P3. Yaw while driving (controllability; "yaw comfortably at high forward speed")
- **Cause, measured:** spin in place is fine (0.97 on 25 deg); turning at 3 m/s reaches only 0.76-0.85 on flat and
  ~0 across steep slopes. The tighter yaw kernel (std 0.25) fixed spinning, not turning while driving.
- **Likely reasons (to test, not proven):**
  - turning while driving needs differential wheel speed near the wheel limit, so there is little headroom at 3-4 m/s;
  - across a slope, gravity pulls the robot downhill and the yaw command competes with holding the line;
  - turning commands at speed are rare in training: half the robots get heading commands, and those commands are
    clipped by the lateral-acceleration envelope at export only.
- **Next measurements:**
  - yaw ratio vs forward speed (1-5 m/s) on flat;
  - wheel speed headroom during the turn;
  - how often training samples |wz| > 0.5 together with vx > 3.
- **Possible changes, after the measurement:**
  - a command lane of combined (vx high, wz) commands;
  - yaw tracking scaled with speed;
  - the lateral-acceleration envelope (2.943 m/s^2) applied in training too, so training only asks for turns the
    export allows.

### P4. Holding still on slopes
- **Cause:** the wheel velocity loop gain is 0.5 N m s/rad, so a zero target slides ~0.3 m/s on 25 deg. The wrapper
  cannot fix it: a brake gain oscillates because of the observation delay (section 18). Training-side penalties are
  drowned by the exploration noise (~19 rad/s on the wheel target, section 15).
- **Change:** re-test `stand_hold` / `stand_wheel` during or after P1, when the std is low and the penalties can act
  on the mean. Alternatively a loss on the actor's mean wheel output at zero command (std-independent, built like the
  KL anchor).
- **Judge:** `deploy_audit --slope-yaw` hold rows < 0.05 m/s.

### P5. Smoothness checks (smoothness gate)
- **Cause:** only small generic penalties are active (action rate -0.01, leg smoothness -0.01, joint acc -2.5e-7).
  The hinge terms that target the audit's own limits (`leg_target_rate_excess`, `leg_joint_acc_excess` in
  deploy_terms.py) are written but not used.
- **Change:** switch them on in a fine-tuning stage.
- **Judge:** audit smoothness checks (lateral, yaw, 3 m/s); falls and speed not worse.

### P6. Latency robustness (sim-to-real)
- **Cause:** the chain trains at 20 ms only (S5 set aside); the real loop may be up to 40 ms.
- **Change:** first measure: the Terrain.py latency sweep (0 / 20 / 40 / 60 ms; `final` writes it to `logs/eval/`).
  Only if 40 ms is clearly worse, a latency stage (the old S5 recipe, ADR 20 -> 40 ms).

### P7. Top speed beyond ~5.3-5.5 m/s
- **Cause, measured:**
  - the wheels are at ~39 of 45 rad/s with their torque saturated, giving ~3.35 m/s;
  - the legs add ~1.5 m/s by stroking at 3.45 Hz;
  - the calf is near its no-load speed (the knee gear ratio).
  - 6 m/s needs the legs to add ~2.65 m/s.
- **Levers:**
  - a longer stroke (clearance relaxation, P2 is the same knob);
  - a validated stroke reward. Branch I reached 5.5 m/s but fell 28/288; the light version cost speed and added
    contacts.
- **Expectation:** 5.4-5.6 is plausible, 6 is unlikely without losing stability. Do it after P1-P3, judged by the
  same stability-first rules.
- **Shipped clamp:** chosen by `final` on fresh seeds (5.5 / 6.0 / 6.5). A lower clamp gives a steadier obstacle
  cruise.

## 3. Process improvements
- **Judging on one checkpoint:** single-checkpoint screens are noisy (gate falls swung 2-25 / 72 between neighbouring
  checkpoints). Judge screens on 2 checkpoints or on 288 runs.
- **Hold metric:** the hold metric counted only roll-back and missed the uphill creep. `hold_speed_mps` (any movement)
  should become the gate metric for slope holds.
- **Gate audits crashing:** gate audits occasionally crash one scenario (stand_10kg, fwd_1mps), probably the
  deploy_audit scene-file race. Retry a crashed scenario once inside the gate.
- **Dashboard comparability:** dashboard curves mix commands and caps across stages (S4V probes up to 6.5, earlier
  stages up to 5.5 at the 4.19 clamp). Add fixed-command curves (cmd 5.0 / 5.5 / 6.0).

## 4. Suggested order
Before fine-tuning (no training):
1. Finish `final` (running): clamp choice and evaluation.
2. P6 latency check, from logs/eval.
3. P3 measurement: yaw ratio vs speed, wheel headroom, how often training samples fast turns.
4. P4 / P1 check: whether low std makes the hold penalty work, on the existing conv2 (std 0.25) checkpoint.

Fine-tuning (screens, then pipeline stages, all warm from the S4V winner):
5. P2 same-side contacts (4 cm floor, 1000 it) and P5 smoothness hinges, screened in parallel.
6. The P3 yaw change, once its cause is measured.
7. P7 more speed, only if 1-6 leave stability to spare.

Last:
8. P1 std convergence (< 0.3, entropy 0), then `final` again. It must be the very last training step, because any later
   PPO with entropy re-inflates the std.
