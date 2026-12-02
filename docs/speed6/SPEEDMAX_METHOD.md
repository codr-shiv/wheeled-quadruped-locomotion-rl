# speedmax_method: CDCL + PBT fine-tune of the speed-6 policy, speed first, robustness bounded (proposal, 2026-12-02)

Status: **saved for later, NOT approved, nothing implemented.** Mirror of `ROBUSTMAX_METHOD.md` with the roles of
speed and robustness swapped. User 2026-12-02: "increase speed through finetuning without losing robustness much";
then clarified (final): REF falls 1.7%; after speedmax falls must stay **<= 6/288** on the same screen (user 2026-12-02: "the fall can be maximum 6/288"), and **every other robustness
parameter must not get worse** than REF.

**Branch:** speedmax runs on its own branch `speedmaxfinetune` (to be created from `speed6_rebuild` when approved),
not on `speed6_rebuild` or `main`.

**Fallback submission:** X2 `model_399` (`branch_speed6_x2_anchor399`, sha256 47f9ff6c...7cdbd4) is the current
submission on `main` (commit c48ebb5, pushed). A read-only copy is kept at
`logs/speed6/keep/x2_anchor399_model_399.pt`. If no speedmax member beats it under the rules below, X2 m399 stays the
submission; `main` is only changed if a speedmax winner is accepted and the user approves.

Everything not listed here is as in `ROBUSTMAX_METHOD.md` (REF, folder, network, groups with `sustained_torque` and
`thigh_drive` FIXED, KL anchor 0.3 to REF on all commands, members/seeds/budget, CDCL memory reset, reproducibility,
new audit scenarios `fwd_6mps` / `fwd_6.5mps`).

## Measurement limit (why the 2% is not checked on falls alone)
1.7% vs 2.0% of 288 runs = 5 vs ~6 falls. Telling them apart needs ~25 000 runs; 864 runs pin the rate to ~+/-1%.
A falls-only "<= 2%" gate would be mostly noise.

## Score
1. Objective (ranks members): mean flat speed at cmd 6.5 and 7.0, 0 and 10 kg, repeated runs (+/-0.02 m/s).
2. Robustness bounds (veto), paired vs REF on the same seeds:
   - EVERY other robustness measure: not worse than X2, strictly, no noise allowance (user 2026-12-02: "all other
     forms of robustness should not be compromised at any cost"): unrecovered trips, trip -> fall chance, trips/min,
     front-corner and per-corner falls, per-scenario falls, gate falls /144, 72-run subset, slope battery, self-contact
     / wheel contacts, audit critical checks, 10 kg payload behaviour;
   - falls: on the same 288-run screen as X2 (eval_speed6.py, seeds 200-295; X2 = 5/288 = 1.7%): max 6/288 (2.1%);
   - yaw tracking gate 0.03 rad/s, wheel contacts not above REF, audit critical checks (incl. 6 / 6.5 m/s).
   - collision limits (strict, X2 values 2026-12-02, logs/speed6/eval/x2_m399):
     * ww_probe (S4V env, cap 6.5, 1024 envs x 1500 steps): same-side wheel-wheel contacts <= 16, contacts followed by
       a fall within 1 s <= 1; close-approach shares not above X2's per command band (wheel-centre distance < 0.20 m:
       0.0000% / 0.0030% / 0.0160% / 0.0166% for -1.5..2 / 2..3.44 / 3.44..4 / 4..6.5 m/s; < 0.25 m: 0.0011% /
       0.0200% / 0.0374% / 0.0708%);
     * slope battery self-contacts = 0 (X2 0/72);
     * audit self-clearance gap: no scenario below X2 (X2 fails top_speed_10kg at 0.0199 m vs 0.02 by 0.1 mm), plus
       the new fwd_6mps / fwd_6.5mps clearance checks;
     * gap: the 288-run Terrain.py screen records no self-contact; add a separate selfcol_probe run at 6 / 6.5 / 7 m/s
       (0 / 10 kg) instead of changing the screen.
3. Same ranking for best pick, exploit, backjump (on a bound violation) and the direction model (predicts speed,
   constrained by predicted bounds).
4. Final acceptance: winner and REF on 864 fresh-seed runs (same seeds); accept only if, on the same 288-run screen as
   X2 (seeds 200-295): falls <= 6/288, and every other row of X2's table not worse (gate falls <= 4/144,
   72-run subset <= 3, falls per scenario and per payload corner, trip -> fall chance at >= 4.5 m/s <= 2%, trips/min
   <= 1.71, wheel contacts, audit), and speed is higher; same check repeated on fresh seeds to rule out luck; otherwise keep REF (worst case = no change).
5. Expectation: with strict no-loss bounds many members are vetoed; gains likely +0.1 to +0.3 m/s over a few rounds.

## Relation to the other methods
- Old search v2: F = 2 z_falls + z_speed + 0.5 z_yaw, a weighted blend (speed can outvote noisy falls, no hard bound).
- robustmax: rank by robustness, speed = gate (>= 6.5 m/s) + tie-break.
- speedmax: rank by speed, robustness = bounds. Robustness measured on trips, not falls alone.

## Open decisions
Noise band width (from calibration), speed objective weights (0 vs 10 kg, cmd 6.5 vs 7.0), R1.

## Run procedure (finalised 2026-12-02 ~23:15; launch only on the user's explicit go)
1. Branch `speedmaxfinetune` from `speed6_rebuild` (worktree `xterra_speed6`); commit the uncommitted stage-5 / X2 /
   method docs on `speed6_rebuild` first so the branch point is reproducible.
2. Port `fine_tune/pbt/` (+ pbt.yaml, pbt_rules.yaml, tests) from the main checkout; task on the speed-6 stage-5
   config with the 418-d critic; REF = X2 model_399 (read-only copy logs/speed6/keep/), anchor 0.3 all commands;
   `sustained_torque`, `thigh_drive`, self_clearance, fall penalty FIXED; new hub logs/pbt_speedmax/hub; R1 off.
3. Score: veto on every bound above (falls <= 6/288 on seeds 200-295 + fresh seeds, all other measures and collision
   limits <= X2), rank survivors by speed (cmd 6.5 / 7.0, 0 / 10 kg); add audit fwd_6mps / fwd_6.5mps and a
   selfcol probe at 6 / 6.5 / 7 m/s. Tests; full suite green; commit on `speedmaxfinetune`.
4. X2 through the same scorer first (must pass its own bounds; gives the reference row).
5. Launch: 5 members x 501 it, one GPU training at a time (<= 2 GPU jobs in total), 8 eval workers (<= ~10 CPU total),
   ~2h40 per round, max 8 rounds, stall rule on. Report each round; final 864-run paired check; X2 stays the
   submission unless a winner passes and the user approves.

## Groups (decided 2026-12-02 ~23:30, user)
- New group **G5 = {thigh_drive}**, scale range x0.5 .. x2 (own speed lever, not coupled to stumble_reflex in G3).
- FIXED: `self_clearance` (incl. same-side floor), fall penalty (user), `sustained_torque` (no check measures motor
  heating; re-open only with a torque-RMS <= X2 bound).
- G1-G4 unchanged (x0.25 .. x4).
- Initial members: m0 {} (X2 recipe), m1 {G5: 1.5}, m2 {G1: 2.0}, m3 {G3: 2.0}, m4 {G4: 0.5}. (S4V search's m2
  {G2: 0.5} dropped: R1 territory and was the weakest direction there.)
