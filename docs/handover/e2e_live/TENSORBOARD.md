# TensorBoard: how the curves are built and how to read them

- **URL:** `http://localhost:6006`, then the **CUSTOM SCALARS** tab: one chart per important curve, with speed
  categories first. Only the run `pipeline` should be listed, plus `_layout`.
- **Builder:** `train/eval/tb_sync.py`, run by the `xt-e2e-tbsync` unit every 120 s.
  - It merges every stage's run dirs (from `state.json` `run_dirs`) into ONE continuous run,
    `logs/tensorboard/pipeline`.
  - **x-axis = cumulative iteration:** S0 0-6000, S1 starts at ~6020 (offset = previous stage's last iteration + 1),
    S2 at ~12020, and so on.
  - Gate scalars (`Gate/...`, from each `logs/pipeline/<stage>/gates/<n>/gate.json`, `speedprobe.json` and
    `audit/audit.json`) are written at offset + n.
  - Only the tags in `IMPORTANT` are written.
  - Hints in the titles: UP or DOWN, and the best_s2 bars.
  - Since 20:23: 0-run or invalid gates are skipped. If any synced `gate.json` changes, the whole logdir is rebuilt
    (see INCIDENTS §6).

## Reading the Gate charts the user screenshotted ("these curves are still going wrong")

- **The data is correct.** Checked 20:24: `Gate/terrain_falls_total` steps 6520 … 12020 = 18, 42, 61, 56, 50, 31, 47,
  42, 63, 39, 65, 39, matching the gate.json files.
- **The bold line is smoothed** (TensorBoard default 0.6). Gate values jump ±20 between checkpoints, so the smoothed
  line wanders and the peaks and troughs are shifted. **Set Smoothing to 0** to see the true points.
- **The rise in falls from ~6k on is real:** it is S1 at higher speed (see S1_FALLS_DIAGNOSIS.md), not a plotting bug.
  `audit_pass` and `min_self_clearance` dip at S0's start and S1's start because each stage changes the gait.
- **Still open:** the user may want the charts to show stage boundaries, raw rather than smoothed values, or
  selection results (96-seed) instead of the noisy 24-seed gates. Ask what exactly looks wrong before changing
  anything. Possible improvements:
  - add `Pipeline/stage` markers to every Gate chart;
  - add a `Gate/selection_falls_288` series per stage;
  - add a 3-gate rolling median series.

## 2026-11-29 23:45: the user's "curves don't hold" (reward, episode length, twist errors) — diagnosed
1. **Vertical lines to the axis = restart artefact, fixed.** Every resume / stage start resets all environments, so
   the per-episode statistics restart from very short episodes (episode length 13.7, 37, 60 ... ~736 at +40
   iterations; reward 1.8 ... 112) at 1800, 2400, 3900, 4400, 6020, 6420, 6920, 11020, 12020, 13645. `tb_sync.py` now
   skips the first `SEGMENT_WARMUP = 50` iterations of every segment for episode statistics (not Loss / Policy / Perf /
   Curriculum / Gate; not the first S0 segment). Logdir rebuilt 23:38 (old copy in `logs/tensorboard_archive/`).
2. **The level shift at 6k (error_vel_xy 0.44 -> 0.71, reward 124 -> 100, episode length 816 -> 774) is the
   environment, not the policy.** S1 adds the -250 fall penalty (inside the reward), vy +-1 / yaw +-1.5 held, forward
   commands to 4.19-4.44 (above the 3.44 wheel limit), friction down to 0.15. Measured with
   `train/eval/track_probe.py` (all four stage winners in ONE env: E2E-S2 task, cap 4.19, seed 7, 1024 robots x 1500
   steps, deterministic; `analysis/track_probe/`):

   | winner | err_xy all | err_yaw all | vx cmd 3.0-3.44: err / speed | vx cmd 3.44-4.19: err / speed |
   |---|---|---|---|---|
   | S0 model_6000 | 0.210 | 0.118 | 0.32 / 2.99 | 0.58 / 3.43 |
   | S1 model_500 | 0.222 | 0.135 | 0.28 / 3.08 | 0.54 / 3.55 |
   | S2 model_1500 | 0.205 | 0.134 | 0.35 / 2.96 | 0.48 / 3.56 |
   | S3 model_1000 | 0.212 | 0.133 | 0.34 / 2.97 | 0.49 / 3.52 |

   Same environment: tracking is flat across stages (S2 best overall), the top band improves S0 -> S2. Yaw error rose
   0.118 -> 0.133 at S1 (yaw range widened to +-1.5) and stayed. (Probe falls are 0 because self-collision ends the
   episode under its own term; falls are judged on Terrain.py, not here.)
3. **Curriculum/command_levels/band_x_rel_err** (0.11 in S0 at cap 3.44; 0.21-0.28 in S1; ~0.19 end of S2; 0.26 in S3):
   the cap is frozen at 4.19 from S2 to S5 by design (`XT_E2E_CAP`; only S6 raises it), so this curve no longer moves
   the cap. Its rise in S3 is the motor ADR (effort down to 0.85x, kp to 0.75x: a weaker robot cannot hold 4.19) —
   the probe above shows S3 model_1000 at nominal motors is as fast as S2.
4. Still missing on the dashboard: a fixed-environment tracking series per gate (the training curves cannot be
   compared across stages). Candidate: run `track_probe.py` at each gate (GPU, ~3 min) and plot it; not done.
