# robustmax_method: CDCL + PBT fine-tune of the speed-6 policy, robustness first (proposal, 2026-12-02)

Status: **saved for later, NOT approved, nothing implemented.** User 2026-12-02: "Save this method for later as
robustmax_method". Goal (user): speed may drop a little, down to a stable 6.5 m/s on flat ground with no payload;
within that limit, maximise robustness. If two directions gain the same robustness, the faster one ranks higher.

## 1. Starting point (REF) and where it runs
- REF = the best speed-6 checkpoint (at the time: stage 4 / stage 5; since then X2 `branch_speed6_x2_anchor399` m399,
  5/288 falls, flat 6.42 / 6.66 m/s at cmd 6.5 / 7.0), replacing S4V model_3000.
- Training env = the speed-6 stage config (dash episodes, speed lane, payload critic, tall boxes, stage-4 rewards).
- Folder `xterra_speed6`, branch `speed6_rebuild`. Port the PBT code (`fine_tune/pbt/` + its tests, uncommitted in the
  main checkout) and commit it. New hub; the S4V search archive stays untouched.

## 2. Network
Actor unchanged (360 -> 16, same export). Critic 418 inputs (payload_critic): the PBT task must build the same critic.

## 3. Reward groups
- G1 posture/CG, G2 joint pose, G3 gait/reflex, G4 effort/smoothness: unchanged, scaled x0.25 .. x4.
- FIXED (never scaled): `sustained_torque` (motor protection, like `soft_torque_limit`), `thigh_drive` (drives speed),
  `self_clearance` with the same-side floor, the fall penalty.
- The 6 impact_relax-wrapped terms keep their groups; the relaxation still applies on top.

## 4. KL anchor
To the new REF, beta 0.3, at every command (no `XT_ANCHOR_CMD_MAX` gating), so the sprint is protected too.
(X2 used exactly this and gave 5/288.)

## 5. Members, seeds, budget (unchanged from search v2)
5 members/round, 501-iteration segments, max 8 rounds. 288 runs per member: search screen seeds from 500, fresh check
seeds 800 + 100 x (round - 1), REF on the same fresh seeds each round; final [600, 700] x 96. Force DR frozen at REF's
ranges. decision_seed 42; segment seed 1000 x round + member. ~1h40 training + ~1h eval per round.

## 6. Score: robustness first, speed breaks ties
1. Speed gate (veto): flat, 0 kg, cmd 7.0 -> mean speed >= 6.5 m/s, no fall, over a few repeated runs.
2. Robustness score, each paired vs REF on the same seeds: falls (highest weight), unrecovered trips, front-corner
   payload falls (main failure mode), wheel-to-wheel contacts.
3. Ranking is lexicographic: most robust wins; members within noise of it (~ +/-2-3 falls' worth, calibrated in step
   10.3) are tied and the faster ranks higher. A clearly more robust member always beats a faster one.
4. Yaw tracking becomes a gate (tolerance 0.03 rad/s), not a score term.
5. The speed term is removed from F (old F = 2 z_falls + z_speed + 0.5 z_yaw let the search trade falls for speed).
6. The same ranking is used for best pick, exploit (replace worst), backjump (only on clearly worse robustness) and the
   direction model (predicts robustness, ties broken by predicted speed).

## 7. Audit critical checks
New scenarios `fwd_6mps`, `fwd_6.5mps` (0 and 10 kg; audit stopped at 5 m/s), with self-clearance gap and front-wheel
position as critical checks. Existing margins kept (5 mm gap, 1 cm wheel position, 0.05 rad hips/stance).

## 8. CDCL memory
Mechanism kept (archive, backjump, tabu/no exact repeats, ridge direction model, earned trust). Reset for the new REF:
empty archive, trust 0.6, direction model only after 8 scored snapshots. Rule R1 (block G2 <= 0.5 with G1 <= 1.0) was
learned on S4V: not carried over unless re-approved.

## 9. Reproducibility (unchanged)
Every decision stores its inputs and recomputes byte for byte; code snapshot per round; recipe per segment; lineage
and replay.

## 10. Order of work, on approval
1. Port PBT code into `xterra_speed6`, apply group + anchor changes, tests, commit.
2. Build the new score and the new audit scenarios.
3. Calibrate: replay the new ranking on the 23 snapshots of the old S4V search (which robustness weights predict
   unseen-seed falls; width of "within noise"); show the would-be rankings for review.
4. Choose REF, check it passes the 6.5 m/s gate.
5. Show the round-1 plan, then launch (ask first).

## Open decisions
- 6.5 m/s floor: no checkpoint passed it at the time (stage4 m200 6.42; X2 m399 6.42 at cmd 6.5 / 6.66 at cmd 7.0 ->
  passes the cmd-7.0 gate as written). Otherwise set the floor at REF's own speed or let early rounds win back speed.
- R1: re-approve or drop.
- Fixed terms: confirm `sustained_torque` and `thigh_drive` fixed, nothing else moved out of G3/G4.
