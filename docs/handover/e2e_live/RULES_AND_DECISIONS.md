# Rules and decisions

## The user's standing rules (binding)

1. **Ask before** launching or restarting training, changing any config or reward, committing or pushing. Building
   something does not give permission to run it.
2. **Diagnose before changing anything:** a measured cause, research, offline validation, then the user's review.
   Never degrade the policy; speed is gained in phases.
3. **Constants:** `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` is the single source of truth. Conflicting
   values elsewhere are updated to match it. No URDF/MJCF/gain/IO/stance/posture changes. Never lower the stance for
   stability.
4. **Motor:** the official XTerra leg curve from iteration 0 (`docs/handover/image.png`):
   - τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω);
   - flipped braking |τ| ≤ τ(|ω|) in all quadrants;
   - never the DC curve for the legs;
   - wheels on the DC law;
   - no governor wrapper. **Single exception (user 2026-12-01):** the zero-command wheel lock in `final.pt`
     (`export.wheel_lock`: newest command all < 0.05 and every wheel < 2 rad/s -> wheel actions 0; SLOPE_ROOT_CAUSE.md
     16). Nothing else may alter the policy's outputs.
5. **Rules of the submission:**
   - the "xTerra Endterm Submission Guidelines" PDF, word for word, including its directory layout;
   - "XTerra Robotics Review Meet-1.pdf";
   - `xterra_sim2real_remaining_gaps-1.pdf` as reference;
   - the organisers' deployability gate: stability, smoothness, no self-collision and tracking first, then speed and
     CoT.
6. **Compute:**
   - ≤ ~14 CPU simulation workers in total (50 froze the PC on 2026-11-25);
   - never stop someone else's GPU job;
   - leave the `xt-oneshot` unit alone.
7. **Never modify `~/interiit/xterra_ultimate_test`.** It is a git worktree of this repo; read only.
8. **Commit only when asked.** End commit messages with the `Co-Authored-By` line the harness gives. The user's email
   address is private.
9. **Watch cadence:** check every 20-25 minutes; make no changes unless an issue is diagnosed.
10. **Fall penalty:** none in S0, −250 from S1 on ("let it learn to walk first").

## Decisions taken during the run (all in `configs/pipeline.yaml` or the code, and logged in `pipeline.log`)

| when | decision | where |
|---|---|---|
| plan | braking flipped; total loop latency ≤ 40 ms; governor removed; collision constants updated to the XML; ~35k iterations; best_s2 kept as baseline only | plan, constants |
| plan | CG-bound novelty: `cg_circle` −1 (r 7 cm), `cg_rate` −1, `cg_outside` −10 | `reward.cg` |
| 11:04 | launch from iteration 0 | `train/launch.sh` |
| early | yaw fix: vy ±1 and yaw ±1.5 held fixed from S1 (`command.fixed_axes`); S0's legged_gym rule never widened yaw past ±1 | `command.fixed_axes_from: S1` |
| early | S0 exit on the x and y axes only (`exit_axes`), so S0 ends at its min 6000 | stage S0 |
| early | selection prefers audit-clean checkpoints (no self-contact, no audit falls) | `select()` |
| 13:20 | crash recovery: state written with fsync and `.bak`; persistent units | `save_state`, `launch.sh` |
| 17:20 | hard-failure detector made robust (median value loss + real degradation required) after 2 false alarms | `hard_failure()` |
| 19:37 | Terrain.py pinned to `6f3d298` (`gates.terrain_ref`); 0-run gates invalid | `terrain_ref_dir()`, `gate_valid()` |
| 20:10 | **S1 cut 8000 → 6000** (cap plateaued at 4.44, no gate gain since 4000); budget 33000 | stage S1 |
| 20:30 | **S6: +0.25 m/s cap steps from S1's cap up to 6.0, 500 iterations each**, replacing the 5.75/6.0 jumps; orchestrator restarted after S2 model_100 to load it | `command.s6_steps`, `run_s6`, `s6_cap_steps()` |
| 20:31 | the user kept S1's selection rule; the selection chose model_500 (cap 4.19) | — |
| 21:40 | no rewind; selection skips checkpoints that stop stroking at 0 kg; `final()` clamp variants | `gates.min_top_speed_0kg`, `final.vx_clamps` |
| 22:12 | corner lane 0.6 rejected by the offline branch (33/72 vs 22/72); stays 0.3 | `analysis/corner_lane_test/README.md` |
| 22:49 | Terrain.py vendored in the repo; S6 steps also gated on front-rear wheel self-contacts | `gates.terrain_dir`, `gates.selfcol` |
| 23:00 | keep the run (S2 from S1 `model_500`, cap 4.19); no rewind to S1 `model_6000` (cap 4.44): S6's first step recovers the cap | — |
| ~23:25 | Terrain.py found to be team-written (git: team-8914 / team-8914), not an organiser script; docs corrected. One broad screen (`terrain_broad.py`, `gates.screen`) drafted to choose models through the whole curriculum; S0-S2 candidates being re-scored before any switch | `analysis/broad_rescore/` |
| ~23:10 | **P1 approved:** an S6 step must beat the previous accepted step's flat top speed at its cap at 0 and 10 kg (fail-closed if the probe is missing); coded, loaded at the next restart | `gates.s6_speed_progress`, `speed_progress`, `top_speed`, `run_s6` |
| — | push: **not now** | — |

## Reproducibility contract

- **One command:** `train/run_pipeline.py run` with `configs/pipeline.yaml` reproduces the whole run. Every stage
  (re)start writes `logs/pipeline/<stage>/provenance/<ts>/` (`pipeline.yaml`, `git_head.txt` + status,
  `code_snapshot.tar.gz`) and `stage_env.json`.
- **Not bit-identical:** GPU nondeterminism means a re-run is not bit-identical. It is the same procedure with the
  same seed.
- **Logged changes:** every live change gets a `[decision]` or `[recovery]` line in `pipeline.log` (written with the
  orchestrator stopped).
- **Restarts:** S0 at 1800, 2400 and 4400 (stale code) and after the 13:20 crash (model_3900). S1 at 17:20 (from 900,
  after the false alarm), 19:37 (5000, gate fix) and 20:10 (6000, cut). S2 at 20:36 (100, S6 code). Each is in the
  provenance folders.
