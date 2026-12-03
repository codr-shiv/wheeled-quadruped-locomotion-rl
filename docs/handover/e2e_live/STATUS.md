> **Historical (29 Nov - 1 Dec).** Current state: [STATE_2026-12-03.md](STATE_2026-12-03.md).

# Live status (2026-11-30 07:50 IST): PIPELINE FINISHED, final.pt exported

`xt-e2e` ended with `success` at 07:43 (`[final] picked S5@4.19`). It is boot-enabled; on a reboot `run` sees
`state.final` and does nothing. `xt-e2e-tbsync` / `xt-e2e-tb` still run (TensorBoard :6006). Nothing is committed.

## Result (fresh seeds 300-395 + 400-495, cruise55 / stopgo / steer4, broad screen, training motor law)
| policy | falls / 576 (95 % CI) | obstacle cruise (m/s) |
|---|---|---|
| **final.pt = S5@4.19** (S4 checkpoint 1500, forward clamp 4.19) | **16 (1.7-4.5 %)** | **3.89** |
| S5@3.80 | 20 (2.3-5.3 %) | 3.70 |
| S5@3.44 | 6 (0.5-2.3 %) | 3.39 |
| best_s2 raw (the bar) | 26 (3.1-6.5 %) | 3.51 |
| best_s2 governed | 24 (2.8-6.1 %) | 3.53 |

- Audit 281/307 under both motor laws (best_s2: 283/307); no fall in any audit scenario incl. 10 kg corner payload and
  pushes at 1 / 3 / 5 m/s; flat top speed 4.25 m/s (0 kg) / 4.31 m/s (10 kg); CoT 0.36-0.47 at speed.
- Organisers' starter evaluation (flat command sweep): 31 rollouts, 0 falls.
- Latency (Terrain.py, 48 seeds x 3, actuator delay): 20 ms 24/144, **40 ms 77/144 (53 %)**, 60 ms 101/144. The "0 ms" row
  (15/144) is ZERO delay: Terrain.py's own default is 1 ms (2 substeps), which the sweep replaces; at 1 ms the runs are
  identical to the main evaluation (verified on cruise55 seed 313). Zero delay is below training's 5 ms minimum leg
  lag, so the 0 ms row is out of distribution, not a regression.
- `final.pt` == `logs/pipeline/final/exp_S5_4.19/final.pt` == `submission/final.pt` (byte-identical);
  `runners/policy.py final.pt` and `scripts/export_final.py --check final.pt` OK; 151 tests pass.

## Stage winners (broad screen from S3; S0-S2 picked on the pinned screen, re-score in analysis/broad_rescore/)
S0 6000 · S1 500 (cap 4.19) · S2 1500 · S3 1500 (24/288) · S4 1500 (9/288, guard passed) · S5 = S4's checkpoint
(S5_25 rejected) · S6: S6_4.44 rejected (front-rear wheel self-contacts 15 vs 4; it was 0.33 m/s faster).

## Overnight incidents (INCIDENTS.md 10-12), all fixed reproducibly ([recovery] lines, tests)
- Two PC crashes at 18 sim workers -> 8 gate workers, sequential re-scores.
- S5 kept no step -> S6 had no reference gate (`s6_reference`).
- S6 cap steps trained at 4.19 because the carried curriculum overrode the cap (`raise_to_floor`); my first re-run
  resumed from the archived dir (`run_dirs` ignores ABORTED; archives moved out of logs/him_rsl_rl).
