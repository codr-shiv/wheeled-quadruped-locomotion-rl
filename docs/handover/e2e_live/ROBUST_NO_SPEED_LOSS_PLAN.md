# Robustness without speed loss on S75 — methods (2026-12-06, draft for the user's review; nothing trained)

Scope: the failures seen in every fine-tune of S75 (robusthope PBT, E75, L75, C75A/B) plus the user's observation
"when the side of a wheel touches an obstacle, the bot falls". Each item: what is measured, the mechanism (verified in
code or data, or marked HYPOTHESIS), the method, and the gate that proves it worked. Evidence files: this session's
scratchpad yaw/ (yawtest.py, contact_probe.py, res*.json), logs/speed6/18_E75/eval/*/metrics.json on
fine_tune_merged, discarded_logs/hw_eval_20261205/.

## 0. Why earlier attempts bought robustness with speed

- Every fall reduction came with slower obstacle running: E75 cruise55 3.20 -> 2.43 m/s, LIM 1.18, robusthope crawl.
  Falls on the Terrain.py screen reward caution; no gate compared falls at matched speed.
- Fall counts of 576 runs have a SD of ~8; S75 76 vs sub_metA 82 vs C75A 60 is largely noise. Real effects: +20 ms
  falls 160 -> 122, GPU self-contacts 71 -> 29, the 10 kg step stalls.
- Stages bundled several changes (E75: four) -> no attribution; the stall was "fixed" (L75) before its mechanism was
  known and got worse.

## 1. Stall + poor speed with payload — one mechanism (VERIFIED in code)

- `impact_speed_relax` (speed6_terms.py:505): after a wheel contact > 30 N with a normal tilted > 45 deg (any box edge,
  and a wheel SIDE face against a box), all three forward-speed rewards x `scale` for `hold_s`, while cmd > ~3 m/s.
  S7 .. E75: scale 0.0, hold 1.1-1.5 s -> speed earns nothing right after impacts.
- `_acs_clip` (commands.py:510): a new forward command is <= own speed + 1 m/s, so a big command gap otherwise never
  occurs. Gap states exist only inside the zero-reward window -> the policy learns "big gap -> creep".
- Measured: 10 kg instant step to 5 m/s: S75 5.42, E75 3.64, C75A 3.35, C75B 1.74, LIM 0.8; 10 kg ramp probe
  S75 5.94 @ cmd 6.5 but 4.82 @ cmd 7.5 (a higher command gives lower speed = the same out-of-distribution gap).
- Why each fine-tune made it worse: E75's edge-box lane, robusthope's attitude rewards and L75's at-rest launches on
  boxes all raised the share of time inside the zero-reward window.

Methods
- M1a recovery-shaped relax: inside the impact window keep `track_lin_vel_x_progress` at scale 0.5 (exp / wide
  kernels stay 0). It pays for regaining speed but not for ramming at full command. Code: per-term scale in
  speed6_cfg.py:213-225 (config `impact_relax.scale_by_term`), default = today's behaviour (bit-identical check).
- M1b gap lane: robots already MOVING (|vx| >= 2.5 m/s) on flat / random_rough only, share 0.25: command
  min(cap, v + U(1.5, 4.5)), exempt from ACS, ramp kept, payload as sampled (corner lane 0.6 -> 10 kg present).
  Generalise the inert launch-lane code (speed6_terms.py:305) to a speed window + column filter. Never at rest on
  boxes (the L75 failure).
- Safety net at export only if training misses: CommandRampPolicy (--cmd-ramp 3.0, tested).
- Gate: organiser 10 kg step at 4 .. 7.5 m/s every cell >= S75 - 0.15 and >= 0.8 x S75; ramp probe 10 kg at cmd 7.5
  >= value at cmd 6.5 - 0.2 (no collapse); 0 kg cells >= S75 - 0.10.

## 2. Downhill falls and self-collisions (VERIFIED in the hw suite and config)

- S75 / sub_metA fail CMB_07 (25 deg ramp transition + braking + 20 ms, 12 kg corner: 0.5 m/s residual creep, legs
  7 mm from crossing), WFR_25 (25 deg downhill, rear mu 0.20: fall), HSS_03 / CMP_13 / CMB_05 (same-leg hip-calf
  self-collision 111-575 N). C75B adds ACT_13 (downhill braking, trunk-thigh 1253 N).
- Training slopes since S4T = tilted gravity, 30 % of robots, 0-25 deg (an infinite plane: no flat->ramp
  transitions); E75 adds real pyramids (10 %). `slope_friction` keeps every wheel >= tan(theta) + 0.1 on inclines,
  so one slippery wheel on a slope is never trained (WFR_25 is out of distribution). No braking-at-speed lane exists
  (`mid_brake_p` raises if set).
- Same-leg hip-calf is already a self_clearance pair (self_clearance.py:111): the collisions are forced by impacts /
  braking load, not by a missing pair.
- WFR_26 (25 deg at mu 0.25 < tan 25 = 0.47) is physically unholdable: excluded from every gate.

Methods
- M2a real ramps with transitions: E75's slope_terrain (pyramids <= 25 deg, slope_down_share 0.07), robots moving
  (no at-rest random-yaw spawns).
- M2b downhill braking lane: robots descending (tilted or on slope_down tiles) at >= 2 m/s get a step to 0 or 1 m/s,
  p 0.3 per resample; implement `mid_brake_p` (today a ValueError).
- M2c one-slippery-wheel draws: 20 % of incline robots get one or two wheels at mu ~ U(0.2, tan(theta)), the rest
  >= tan(theta) + 0.1 (holdable overall).
- Gate: hw subset CMB_07, WFR_25, ACT_13, TRQ_19, HSS_03, CMP_13, CMB_05: no scenario worse than S75 and >= 2 fixed;
  slope battery 0 falls; GPU self-contacts <= S75.

## 3. Falls when yawing into an obstacle (yaw part MEASURED; obstacle part HYPOTHESIS)

- Yaw-step test (this session): the policy delivers 0.94-1.03 of an ordered 1.0 rad/s at 0-2 m/s, but 0.40 (4 m/s)
  and 0.22 (5.5 m/s) in the shipped final.pt; the export envelope |wz| <= 2.943/|vx| causes part (0.55 / 0.37
  without it); training uses the same envelope (commands.py:564), so fast turns at speed were never practised.
  Heading hold is not the cause and must stay (overrun 0.13 vs 0.29 rad without it). S75 = C75A.
- The envelope is a physical choice (0.3 g, friction / rollover): raising it is not proposed. The fixable gap is
  tracking INSIDE the envelope (0.22 of 0.54 allowed at 5.5 m/s).
- Methods: M3a yaw-at-speed lane on box columns: 20 % of box-column robots at 3-6 m/s get |wz| ~ U(0.5, 1.0) x
  envelope or 15-30 deg heading steps (steer4-like), so turning while striking edges is trained. M3b keep the export
  envelope = training envelope.
- Gate: yaw-step ratio within the envelope at 4 / 5.5 m/s >= 0.7 (S75 0.54 / 0.41); Terrain.py steer4 falls <= S75
  (paired seeds).

## 4. Wheel side face touching an obstacle -> fall (MEASURED, C75A = e75_conv final.pt)

Probe: the broad Terrain.py screen (terrain_broad.run_one, unchanged) with a 50 Hz wheel-contact logger; each wheel
contact >= 50 N classified by its normal vs the wheel axle: side face (|n.axle| > 0.7), tread (< 0.3), rim (between).
cruise55 / stopgo / steer4 x seeds 200-231. Reproduces the stored battery run by run (96/96 same outcome, 14 falls).

| contact (obstacle unless noted) | onsets | fall within 2 s | rate |
|---|---|---|---|
| tread | 12243 | 61 | 0.5 % |
| rim | 670 | 5 | 0.7 % |
| side face | 129 | 2 | 1.6 % |
| side face on the floor (wheel tipped) | 36 | 2 | 5.6 % |

Last obstacle contact before each of the 14 falls: side face 2, rim 5, tread 7. So a side-face hit is ~3x riskier per
contact than a tread hit, but rare: side + rim precede half the falls. Small sample (14 falls).
Mechanism (code): a side-face hit has a near-horizontal normal, so it counts as an edge strike and zeroes the speed
rewards for 1.1 s (impact_relax); training has oblique box approaches only from E75's at-rest random-yaw spawns.
Method: oblique strikes at speed come from M3a (edge-box lane: diagonal / turning / compound commands on boxes,
moving robots only); no new contact penalty (risk of avoidance by slowing). Gate: this probe's side + rim -> fall
rate <= s75's.

## 6. Chosen (user 2026-12-06: "1 suggest the best, 2 m2b, 3 ok") and implemented (not trained)

- 1: M1b gap lane (flat + random_rough, at rest and moving); M1a NOT applied (changes the post-impact behaviour
  impact_relax exists to suppress; impact_relax unchanged). Export ramp only as a fallback.
- 2: M2b downhill braking lane (main), plus M2c slippery-wheel draws (only method for WFR_25) and M2a E75 pyramids.
- 3: M3a = E75's edge-box lane gated to moving robots (box_min_v 2.0, box_yaw_p 0).
- Code (this branch; since 03:10 all r75 code in r75/, README there; renamed from fine_tune/ by the user: not a PBT / CDCL fine-tune): E75 port (speed6_terms / speed6_cfg / deploy_terms / self_clearance from e75_conv, additive,
  defaults = earlier behaviour) + gap lane, downhill brake lane, edge_box_min_v (speed6_terms), low_mu_frac
  (deploy_terms.tilt_gravity). Config r75/r75.yaml = speed6_sw2.yaml + blocks.
  Tests tests/test_r75_stage.py; suite 375 passed.
- Launch (NOT started; needs the user's go): `train/branches/launch_speedlane.sh branch_speed6_r75
  r75/r75.yaml logs/speed6/s75/selected/model_300.pt 0.35 7.5 400 7.5
  logs/speed6/s75/selected/model_300.pt` (~20-25 min). Before it: a 256-env smoke (lanes fire, no NaN).
- Still to do: port train/branches/eval_e75.py (battery + 20 ms) and add the yaw-step, contact-probe and hw-subset
  checks to the gate; run_all.py step 18 entry once r75 is accepted.

## 5. Protocol (applies to every arm)

- Base S75_300 (no learned creep, cleanest step response), warm start + KL anchor 0.35 to S75_300, cap 7.5, w35,
  seed 42. E75's proven parts (+20 ms on half the robots, extra self-clearance pairs) are included.
- Two arms in parallel (2 x 2048 envs, ~45 min): A = M1 only; B = M1 + M2 + M3 + M4. B is taken only if it matches A
  on the M1 gate and beats it on the others.
- Selection vs S75_300 on the same seeds, frozen before launch: no-speed-loss vetoes (flat 0 / 10 kg cells >= -0.10,
  obstacle speeds >= -0.15, organiser cells >= -0.15, no stall); robustness must improve (paired falls, +20 ms
  falls, hw subset, self-contacts, side-contact -> fall rate, yaw ratio). Then method-A std reduction with the same gate.
