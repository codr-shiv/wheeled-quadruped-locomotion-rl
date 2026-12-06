# FT2: robustness fine-tune of FT1_300 with the r75 recipe (planned; not trained)

Goal (user 2026-12-06): starting from the submitted policy FT1 model_300 (`docs/finetune/FT1.md`),
1. fewer falls and fewer self-collisions;
2. fewer falls after a wheel's side face (or rim) touches an obstacle;
3. no falls going downhill;
and no stall or any other regression (user: "ensure that stalls and other problems don't come up"). Method: the r75 fine-tune of the `final_submission` branch (`r75/`, notes
`docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md` and `WHEEL34.md` there), which ran 20+ arms on S75_300 on
2026-12-06. r75's own targets (payload speed at the cap, 10 kg step stall, yaw at speed) are not FT2's; FT2 takes
the arm that measured best on falls / self-contacts / side contacts and judges only on those plus no speed loss.

## Evidence from r75 (S75_300 start, same battery and seeds)

| arm | change | falls screen + fresh (576) | +20 ms falls (288) | GPU self-contacts / falls | side + rim -> fall |
|---|---|---|---|---|---|
| S75_300 | start | 36 + 40 | 160 | 220 / 44 | 17 / 837 = 2.0 % |
| r75b | E75 parts + ramps / slippery wheels / downhill brake / moving-only edge-box lane + gap lane 0.8 + M1a | 28 + 25 | 116 | 126 / 23 | 10 / 788 = 1.3 % (side 0 %) |
| **r75g** | r75b + gap lane lo 3.0 | **21 + 12** | **81** | 118 / 18 (repeat 164 / 20) | **4 / 845 = 0.5 %** |
| r75l | r75g without the edge-box lane | 32 + 40 | 139 | 146 / 19 | 8 / 1000 = 0.8 % |
| r75e | r75b + self_clearance weight x2 | 51 + 57 | 138 | 130 / 26 | - |
| r75d / r75h | sustained-torque weight x2 | 37 + 33 / 47 + 47 | 126 / 159 | - | - |

Read: r75g's recipe gave the fewest falls (0 ms and +20 ms) and the lowest side + rim contact -> fall rate. Raising
the self-clearance or thermal weights did not reduce falls (r75e, r75d, r75h). The extra self-clearance pairs, not a
larger weight, are what cut GPU self-contacts (E75: 71 -> 29). The side-face -> fall rate fell to 0 % in r75b / r75c,
the arms that added M1a (after an edge or side-face strike the progress reward keeps paying for regaining speed,
instead of all speed rewards being zero for 1.1 s).

## Downhill falls of FT1 (measured 2026-12-06 13:32-13:38, `logs/finetune/FT2/diagnosis/FT1_downhill/`)

All 43 descent / 3D-ramp / incline-braking scenarios of the hardware suite on FT1's export (cap 7.0): 4 falls.

| scenario | situation | FT1 | mechanism (suite report) |
|---|---|---|---|
| CMB_07 | 25 deg 3D ramp transition + sudden braking + 20 ms delay, 12 kg corner | fell 3/3 | after the stop command it creeps on at 0.50 m/s for 6.5 s, legs 7 mm from crossing, left-right wheels drawn in -> tips |
| HRD_08 | 25 deg ramp + braking stop, 12 kg corner | fell 1/1 | braking-to-zero on the ramp not settled |
| WFR_25 | 25 deg downhill, rear wheels mu 0.20 | fell 1/1 | rear slides, 6 self-contacts |
| WFR_26 | 25 deg downhill braking at mu 0.25 < tan 25 = 0.47 | fell | physically unholdable (excluded) |

Plain descents (10-25 deg, up to the cap), crests, transitions, reverse / lateral on slopes, pushes while descending:
no fall (warnings only: pitch peaks ~22 deg on 25 deg slopes). So the downhill falls are braking / holding on steep
descents and low grip, the same as S75's (final_submission ROBUST_NO_SPEED_LOSS_PLAN.md 2). FT2 trains exactly
these: the downhill braking lane, slippery-wheel draws on inclines and 3D ramps with transitions. In r75 the arms
without the edge-box lane (r75c, r75l ~ FT2b) fixed CMB_07 and WFR_25; r75g (with it ~ FT2a) did not.

## The two arms

Both = FT1's own environment (`configs/branches/FT1.yaml`: task `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT`, reward group
G1 x1.4, forces frozen at S4V's carried ranges, wheels 33-35 rad/s weighted toward 35, cap 7.0) + r75g's blocks,
data identical to r75g (`tests/test_ft2_stage.py`):

| block | setting | targets |
|---|---|---|
| `extra_self_clearance` | left-right calf / wheel-calf, same-side wheel-hip pairs in the self-clearance reward | self-collisions |
| `latency` | exact +20 ms sensor delay on half the robots | falls under delay |
| `slope_terrain` | 3D pyramid ramps <= 25 deg (10 % of tiles), 20 % of tilted robots get one or both rear wheels slippery | falls on ramps / transitions |
| `edge` | edge-box lane 15 %: fast diagonal / turning / compound commands on box columns, robots moving >= 2 m/s only; downhill braking lane p 0.5 | **wheel side / rim strikes at speed**, braking falls, trunk-thigh contacts |
| `brake` | facing downhill >= 5 deg at >= 2 m/s -> instant step to U(0, 1) m/s | as above |
| `gap` | 80 % of eligible flat / random_rough robots get an instant command min(cap, v + U(3.0, 7.5)) | (part of r75g's measured robustness) |
| `impact_relax.scale_by_term` | `track_lin_vel_x_progress` x 0.5 inside the 1.1 s post-strike window (others 0) | **falls after a side-face strike** |

- **FT2a** = `configs/branches/FT2a.yaml` (the above).
- **FT2b** = `configs/branches/FT2b.yaml` = FT2a with the edge-box lane off (`box_share 0`): measures whether
  training oblique box strikes at speed helps or hurts side contacts and falls.

Training (each arm): warm start + KL anchor beta 0.35 = FT1_300 at every command (r75's anchor to its start: keeps
speed), cap 7.0, 400 iterations, seed 42, 4096 robots, 35 rad/s wheels; candidates model_300 and model_399. Two arms
in parallel on the GPU took ~35-45 min in r75 (300-400 it each).

```bash
unset XT_ANCHOR_CMD_MAX XT_WHEEL_ERA
FT1=logs/finetune/FT1/selected/model_300.pt
bash train/branches/launch_finetune.sh FT2a configs/branches/FT2a.yaml $FT1 0.35 400 7 $FT1 42 > logs/finetune/FT2a.train.log 2>&1 &
bash train/branches/launch_finetune.sh FT2b configs/branches/FT2b.yaml $FT1 0.35 400 7 $FT1 42 > logs/finetune/FT2b.train.log 2>&1 &
```

Before the full runs: a smoke of each arm, 512 robots x 25 iterations (the brake lane fires on ~0.4 % of the fleet and
was still 0 after 4 iterations in r75's smokes), checked with `train/branches/check_training.py <log> --lanes`:
no non-finite values, every lane fires (`Curriculum/launch/share`, `launch/brake_share`,
`loop_latency/obs_delay_share`), plus the warm-start / anchor / frozen-force lines in the console:

```bash
XT_NUM_ENVS=512 bash train/branches/launch_finetune.sh smoke_FT2a configs/branches/FT2a.yaml $FT1 0.35 25 7 $FT1 42 > smoke_FT2a.log 2>&1
python train/branches/check_training.py smoke_FT2a.log --lanes
```

During and after training (every ~20 min and at the end), the same checker on the run's console log: HARD (stop and
diagnose) = non-finite values, value-loss blow-up with the std rising, mean reward < 50 % or episode length < 70 % of
iterations 50-99, fell_over > 3 x early; WARN = self-collision terminations up 1.5 x, anchor loss up 4 x, forward
tracking < 80 % (a training-side speed loss or stall), std drift > 10 %. Calibrated on S70, S75, FT1, r75b and r75c
(all OK; their 1-2 non-finite-observation terminations per run are normal and only warned).

## Gate (`train/branches/eval_robust.py`; same seeds and export flags for every checkpoint, start included)

```bash
G="python train/branches/eval_robust.py"
$G eval FT2 FT1_300 logs/finetune/FT1/selected/model_300.pt --census    # the start, measured the same way
$G eval FT2 FT2a_300 logs/him_rsl_rl/mjlab/e2e/dhav1w/<ts>_FT2a/model_300.pt --census
$G eval FT2 FT2a_399 logs/him_rsl_rl/mjlab/e2e/dhav1w/<ts>_FT2a/model_399.pt --census
$G eval FT2 FT2b_300 ... ; $G eval FT2 FT2b_399 ...                       # one at a time, 12 CPU workers
$G select FT2 --start FT1_300 --cands FT2a_300 FT2a_399 FT2b_300 FT2b_399
```

Battery: Terrain.py 288 + 288 fresh (10 kg at a corner, random per-wheel friction), +20 ms screen 288, flat speed
probe, deploy audit (self-contact scenarios, pushes, CoT), slopes, torque RMS, organiser step commands, hardware
suite: all 43 descent / 3D-ramp / incline-braking scenarios (`HW_DOWNHILL`) + r75's self-collision / payload subset, wheel-contact probe
(side / rim / tread contact -> fall within 2 s), yaw step, GPU self-collision census in FT2's env. ~45 min CPU per
checkpoint at 12 workers (never more than ~14 simulation workers on the PC in total).

Selection vetoes (each vs FT1_300; every problem the r75 rounds ran into is one):

| problem (where r75 hit it) | veto |
|---|---|
| stall: 10 kg step from standstill (C75B 1.74 m/s at a 5 m/s command), 10 kg at the cap (r75g 4.98 / 4.12 m/s at 7.0 / 7.5) | any 10 kg organiser cell < 0.8 x start; any flat-probe or organiser cell the robot fell in |
| speed loss | flat-probe cell < start - 0.10, organiser cell < start - 0.15, mean flat change < -0.05, obstacle speed < min(start - 0.15, 3.0); a cell that tracks min(command, cap) at least as closely as the start is not a loss (r75l was wrongly vetoed: the start overshot a 3.0 command) |
| thermal (r75 thigh vetoes) | worst 5 s thigh RMS > start + 0.5 N.m |
| deploy audit, slopes | audit passes < start - 3, a new audit fall / self-contact scenario, slope falls > start |
| hardware suite (CMP_13 / TRQ_19 appeared in r75 arms) | any newly failed scenario (WFR_26: physically unholdable, report only) |
| +20 ms delay | +20 ms falls > start + 2 |
| yaw at speed | yaw-step ratio at 4 or 5.5 m/s < start - 0.05; a yaw-probe fall |
| wheel tipped onto its side face | floor side-face onsets > 1.3 x start + 5 |
| self-collisions (GPU census) | census self-contacts or falls > 1.3 x start (repeat noise +-40) |

Targets (all required): falls (0 ms + 20 ms) strictly below FT1_300's; side + rim contact -> fall rate <= FT1_300's;
downhill / ramp hardware scenarios failed strictly fewer than FT1_300's (when it fails any). Ranking among passers:
fewest falls, most hardware scenarios fixed, lowest side + rim rate, fewest census self-contacts.

## After selection

The chosen arm becomes `FT2` in `train/run_all.py` (`FT` row: config, cap 7.0, 400 it, used = the chosen checkpoint,
warm / anchor FT1, beta 0.35, seed 42), its run is collected to `logs/finetune/FT2/`, TensorBoard rebuilt
(`tb_sync_final.py`, stage 19), the other arm's logs go to `discarded_logs/`, and `run_all.py --export` re-exports
final.pt. If neither passes, nothing changes and the vetoes are reported.
