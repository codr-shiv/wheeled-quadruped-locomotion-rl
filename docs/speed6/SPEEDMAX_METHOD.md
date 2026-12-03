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

## Implementation (branch `speedmaxfinetune`, worktree `/home/team8914/interiit/xterra_speedmax`, 2026-12-02 ~23:50)

Built on the user's go ("Yes, start building while we tell you which model to start from ... keep logging every
process ... make sure every thing is reproducible ... keep the torque max to be 26.12 instead of 27.2").

| file | what |
|---|---|
| `fine_tune/speedmax.yaml` | the whole method as config (`mode: speedmax`): REF block (set by the user), limits, seeds, groups, hub `logs/speedmax/hub`, unit `xt-speedmax` |
| `fine_tune/pbt/speedmax.py` | pure scorer: measures (= fall_diagnosis.py formulas; reproduce the X2 table), F = speed z (0.05 m/s units), every veto |
| `fine_tune/pbt/eval_speedmax.py` | CPU evaluation = train/branches/eval_speed6.py's procedure (how X2's numbers were made) + `--fresh` screen |
| `fine_tune/pbt/pbt_sm.py` | decision = search v2's mechanism (archive, backjump, rules, repeat block, ridge direction model, trust) on 5 groups, speed objective, vetoes |
| `fine_tune/pbt/{worker,coordinator,archive,common,resume}.py` | search v2 code ported from the main checkout, + speedmax branches (REF from config, GPU probes, fresh 288 per round, final 864) |
| `fine_tune/pbt/report_sm.py` | per-round report: every member vs REF on every bound |
| `e2e_env_cfg.py` | `SPEEDMAX_GROUPS` (G5 = thigh_drive), `SPEEDMAX_FIXED` (+ sustained_torque), partition check, `fine_tune.mode` |
| `tests/test_speedmax.py` + `tests/data/x2_m399_*` | 16 tests; X2 table reproduced exactly from X2's own evaluation files |

Decisions taken while building (each logged here, each changeable in the config before `init`):
1. **No new audit scenarios.** deploy_audit already has `top_speed_0kg` / `top_speed_10kg` (ramp to 8 m/s) with the
   self-clearance check (the one X2 misses by 0.1 mm); adding fwd_6 / fwd_6.5 would change the 307-check audit and
   break comparability with every earlier gate. High-speed self-contact is covered by `selfcol_probe` at cap 7.0.
2. **Fall breakdowns may exceed REF's by (cap - REF falls) = 1** (per scenario, per corner, gate 144, 72-run subset,
   fast-trip falls): the one extra fall the user allows has to land somewhere. Totals: screen <= 6/288; fresh <=
   REF_fresh + 1.
3. **Every other measure strictly <= REF** (no noise allowance), on the screen AND on the round's fresh seeds:
   trips/min, unrecovered trips, audit checks REF passes, audit falls / self-contact, global min self-clearance gap,
   turn yaw error (+0.03), slope falls / self-contact / targets, ww events / falls after / near-miss shares (< 0.20,
   < 0.25 m per command band), selfcol counts per kind.
4. **GPU probes (ww, selfcol) are not bit-deterministic**: REF runs them twice, its bound is the max of the two.
5. **Torque <= 26.12 N*m** (worst 5 s motor-side RMS, 5.5 / 6.5 / 7.0 m/s x 0 / 10 kg). X2 itself is 27.24 (thigh,
   6.5 m/s, 10 kg): REF does not pass this bound, so m0 (X2's recipe) likely fails it; levers that lower it: G4
   (torque / power penalties) up, G5 (thigh_drive) down.
6. **Gate 144 / 72-run subset are read from the 288 screen** (seeds 200-247 / 200-223): checked identical for X2
   (144/144 runs identical); eval_speedmax refuses to continue if a gate ever disagrees.
7. Force ranges frozen at S4V's carried ranges (`freeze_forces`, as search v2; X2 started from these).
8. Seeds never reused: screen 200-295, fresh rounds 800-1595, final 600-695 / 700-795 / 1700-1795 (test).

Procedure (all from `/home/team8914/interiit/xterra_speedmax`, `PY=/home/team8914/miniconda3/envs/dhav/bin/python`):
```
# 1. user picks REF: fill ref.label / ref.ckpt / ref.sha256 (and ref.config if REF was not trained with stage 5)
$PY fine_tune/pbt/coordinator.py --config fine_tune/speedmax.yaml init
$PY fine_tune/pbt/coordinator.py --config fine_tune/speedmax.yaml ref      # REF GPU probes x2 + evaluation (~40 min)
bash fine_tune/launch_speedmax.sh                                          # unit xt-speedmax (ask first)
$PY fine_tune/pbt/coordinator.py --config fine_tune/speedmax.yaml status
$PY fine_tune/pbt/coordinator.py --config fine_tune/speedmax.yaml redecide R --check   # reproducibility check
$PY fine_tune/pbt/coordinator.py --config fine_tune/speedmax.yaml final    # 864-run acceptance, ships nothing
```
Logs: `logs/speedmax/hub/PBT_LOG.md` (every event), `rounds/rRR/decision_inputs.json` + `decision.json` (every
decision, recomputable), `reports/round_RR.md`, `provenance/<code hash>/` (code snapshot), per member `instruction.json`,
`work/{pipeline.yaml,launch.json}`, `train.log`, `out/` (checkpoint, params, tfevents), `eval/`, `metrics.json`,
`fresh.json`. Clean stop: `touch logs/speedmax/hub/NO_AUTORESUME logs/speedmax/hub/STOP`.

### Branch base and calibration (2026-12-03 ~00:05)
- `speedmaxfinetune` sits on `origin/speed6_rebuild` cbb9e1e (o40 leg motor numbers everywhere, as `main` and the
  submission), not on the local `speed6_rebuild` 6c8ebbc (pre-o40; the local branch had already diverged from the
  remote before this work). Training torque is identical under o40; the audit's speed thresholds changed, so REF's
  audit is re-measured in the hub (`coordinator.py ref`) and every member is compared with that, never with X2's old
  276/307. Expected: REF's 288-run screen reproduces 5/288 (Terrain.py uses the same curve).
- Tests: 319 pass; 1 pre-existing failure (`test_root_and_submission_final_identical`: root final.pt != submission/
  final.pt on the speed6 lineage since 6e59524 / 4c67fbe; not touched).
- How strict the bounds are, measured on the 15 speed-6 checkpoints already evaluated (288-run screen part only, vs
  X2): **none passes**. Closest: stage5 m800 (2/288 falls) fails only trips/min 1.756 > 1.706; friend's stage 4
  (6/288) fails fast-trip falls 5 > 3, cruise falls 5 > 4, front-right 4 > 3. Within one run the falls swing widely
  (X2 m200 29/288 -> m399 5/288), so X2's 5/288 may itself be partly luck: REF's fresh-seed screen each round shows
  its own spread, and members are compared with REF on the same fresh seeds.
- X2 fails the torque bound itself (27.24 > 26.12 N*m).
- 2026-12-03: user confirmed the hard torque limit "use torque limit 26.12" (after being told X2 itself is 27.24 and fails it, and that a hard limit lowers the chance of any winner).
- 2026-12-03: user chose option D, "keep everything as is" (hard torque 26.12, strict checks, falls <= 6/288) after being told the likely outcome is no speed gain and X2 staying; options A (torque <= REF), B (noise allowance on trip counts), C (both) declined.
- 2026-12-03: torque limit changed to 26.5 N*m (user: "26.5 instead of 26.12"); X2 (27.24) still above it.
