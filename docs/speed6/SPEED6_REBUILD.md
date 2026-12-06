# Speed-6 curriculum, rebuilt from `s4v_high_speed.md` (2026-12-02)

> Today these stages run through `train/run_all.py` + `train/branches/launch_speedlane.sh` (stage names: `logs/README.md`). The original chain runners named below (`run_speed6_chain.sh`, `tb_sync_speed6.py`, `run_speed6_S8.sh`, `run_speed6_exp3x.sh`, `eval_speed6_queue.sh`, `eval_speed6_lite.py`) are not in this repository.

User 2026-12-02: "Rebuild from doc" (the friend's code was never pushed), in a separate folder holding the logs up to
S4V, with the test and eval scripts left identical to S4V's so the result stays comparable and reproducible.

## 1. Folder

`<speed6 worktree>` = git worktree, branch `speed6_rebuild`, cut from `scratch_run` commit `7f6b93a`
(S4V accepted and exported; no PBT work). `logs/pipeline/{S0..S4V,final,pipeline.log,state.json}` copied from the main
checkout. Nothing is committed.

## 2. What changed vs S4V (the whole diff)

Existing files (default behaviour byte-for-byte the same; the 229 existing tests pass unchanged):

| file | change | off when |
|---|---|---|
| `e2e_env_cfg.py` | `_add_speed` calls `speed6_cfg.apply_speed6` | config has no `speed6: {enabled: true}` (pipeline.yaml has none) |
| `rl/anchored_ppo.py` | `XT_ANCHOR_CMD_MAX`: anchor only on samples with newest forward command (actor obs index 15) <= value | env var unset |
| `rl/runner.py` | warm start pads a NARROWER critic first layer with zero columns (payload_critic) | shapes equal (before: error) |

New files: `mdp/speed6_terms.py`, `config/dhav1w/speed6_cfg.py`, `configs/branches/speed6_*.yaml` (= pipeline.yaml +
a `speed6` block; stage 1-3 also switch `speed.same_side` on), `train/branches/{launch_speedlane.sh,
run_speed6_chain.sh, eval_speed6.py, eval_speed6_queue.sh}`, `tests/test_speed6.py`.

## 3. Doc item -> implementation, and my interpretations (doc silent or ambiguous)

| doc | implementation | interpretation |
|---|---|---|
| dash_reset p 0.8 on the flat column | reset event after tilt_gravity: robots on the `flat` column (100 x 10 m strip) start 3 m in, yaw U(-0.1, 0.1), level 0, gravity untilted; whole episode marked dash | heading 0 held by the existing heading controller; vy = wz = 0 |
| vx ~ U(dash_lo, cap), ACS floor dash_lo | `Speed6VelocityCommand._acs_clip`: per-env floor (dash / lane / base 3.44), ceiling max(v, floor) + 1 | dash lo = lane lo in S5A (5.0) and stage 1 (4.0); stage 2-3 dash_lane_lo 5.5 |
| speed lane share / lo | free envs (not standing, world, dash, turn-in-place) with prob `share` get vx ~ U(lo, cap) | y / yaw keep their sampled values (lat-acc envelope still applies) |
| gated KL anchor <= 5.5 | masked mean over samples with cmd <= 5.5 | anchor ref = S4V m3000 for every stage (doc commands) |
| payload_critic | critic term `payload` = [d_mass/10, (com-com0)*10] of the trunk, appended (414 -> 418) | nominal from mj_model; 0 until the payload DR first fires (interval 4-6 s, as in S4V) |
| obstacle_mix | boxes_c / boxes_d heights [0.07, 0.12] (x (0.2 + 0.8 d) as before); row_mix 0.5 -> rows 7-9 | mixed rows applied to ALL four box columns (doc: "box-column resets") |
| corner_lane 0.6 | base_inertia corner_frac 0.6 | |
| stumble_reflex frames 1 + rear_anticipation | subclass: front trigger also opens the same-side rear window | weight 2.0 unchanged |
| impact_speed_relax | wraps listed terms: x scale for hold_s after an edge strike (wheels_edge_contact, > 30 N, normal > 45 deg) while cmd > 3.44 | one shared timer per env |
| thigh_drive | existing `dt.thigh_drive` | |
| sustained_torque_rms | EMA (time constant 5 s) of (tau_motor)^2, calves / 2; sum relu(rms - frac x 38.71)/38.71 | EMA reset to tau^2 at episode start |
| same_side | existing S4V `speed.same_side` floor term | |

Not rebuilt: arm A (dash only; the doc's chain goes straight to S5A) and A3 (rejected in the doc).

## 4. Chain (`train/branches/run_speed6_chain.sh`, 400 iterations each, 4096 envs, seed 42)

S5A (S4V m3000, cap 6.5) -> S5P (S5A m399) -> S6 (S5P m399) -> S7 (S6 m200, cap 7.0) -> stage3 (S7 m200,
cap 7.0). The m200 picks are the doc's (taken on its 72-run screens); kept fixed so the chain is one command.

## 5. Evaluation (`train/branches/eval_speed6.py`, S4V m3000 through the same procedure as reference)

run_pipeline's own S4V gate (wheel-lock export, deploy_audit, speed probe, broad Terrain.py 144 runs, slope battery),
outputs to `logs/speed6/eval/<tag>/`; plus 288-run selection screen (seeds 200-295; first 24 seeds = the doc's 72-run
screen), speed probe 5.5-7.0 m/s, ww_probe in S4V's env at cap 6.5, torque RMS probe.

## 6. TensorBoard (one continuous run, S0 -> speed-6 stage 3)

`logs/him_rsl_rl/mjlab/e2e/dhav1w/` holds copies of the 26 S0-S4V run dirs (state.json's `run_dirs`, event files and
checkpoints). `train/branches/tb_sync_speed6.py` (unit `xt-speed6-tbsync`, every 120 s) runs the pipeline's own
`train/eval/tb_sync.py` unchanged with its inputs extended: S0-S4V from the copies, then S5A, S5P, S6, S7, stage3
(`Pipeline/stage` 8-12) on the same continuous x axis; speed-6 gates (logs/speed6/eval) become the same `Gate/...`
curves. Output `logs/tensorboard/pipeline`; served by unit `xt-speed6-tb` on port 6007 (6006 = the main checkout).
Checked 2026-12-02 15:05: S0-S4V points identical to the main checkout's view (e.g. Train/mean_reward 26105/26105).
As in the pipeline's view, every stage's curve runs to its last trained iteration and the next stage starts after it
(S4V's curve ends at its iteration 4006; the speed-6 chain warm-starts from S4V model_3000, as S4V did from S4T m1500).

## 7. Chain trimmed to the parts that reached 6.5+ m/s (user 2026-12-02 ~15:15)

"Just run the parts of curriculum that actually matter and achieved speed 6.5+"; "A and A3 are redundant" (never run
here). Now: S5A -> S5P -> S6 for 200 iterations (only its model_200 is used; nothing in training depends on the
total iteration count) -> S7 400 iterations (model_399 = the doc's 6.55 m/s). Stage 3 dropped (doc: unfinished,
flat 5.75 / 5.26 m/s). Units: `xt-speed6` (first chain) stops after P via logs/speed6/STOP; `xt-speed6-v2`
(`run_speed6_chain_v2.sh`, stop file STOP2) waits for it and runs S6 / S7; `xt-speed6-eval-v2`
(`eval_speed6_queue_v2.sh`) evaluates S6 m200, S7 m200, S7 m399. S5A / S5P evaluations dropped (partial S5A
m200 eval in logs/speed6/_dropped/). TensorBoard: S4V cut at its selected model_3000 (user "Yes, cut at 3000").

Reference S4V m3000 through eval_speed6.py (2026-12-02 15:11) reproduces the doc's baseline: 72-run screen 0/72
(doc 0/72), flat speed 5.31 / 4.99 at 5.5, 4.92 / 4.47 at 6.0, 4.41 / 3.83 at 6.5 (doc 5.31/5.00, 4.93/4.47,
4.42/3.84); 288 runs 7/288 (= the pipeline's selection), gate 3/144, audit 276/307, slopes 0/72.

## 8. Results of S5A -> S5P -> S6 -> S7 (288 runs, seeds 200-295; flat speed 0 / 10 kg at cmd 6.5)

| checkpoint | falls /288 | 72-run subset | flat 6.5 0 kg / 10 kg | ww contacts | audit |
|---|---|---|---|---|---|
| S4V m3000 | 7 | 0 | 4.41 / 3.83 | 20 | 276/307 |
| S6 m200 | 33 | 8 | 5.75 / 4.80 | 16 | 280/307 |
| S7 m200 | 46 | 10 | 6.36 / 5.70 | 31 | 281/307 |
| S7 m399 | 24 | 4 | 6.04 / 5.29 | 7 | 278/307 |

## 9. Stage 4 appended (user 2026-12-02 ~17:05, updated s4v_high_speed.md)

The friend's updated doc adds stage 4 (warm from S7 m399; stage 3 = ablation, not on the path) and their code
arrived (a read-only download of the `super_speed` branch). `configs/branches/S8.yaml` = our
stage 3 config with thigh_drive 0.75 and sustained_torque -3.0 / frac 0.48, matching every value of their
`S8.yaml` (same_side 0.045/0.06/12, 6-term impact_relax hold 1.5 scale 0, lane 0.35 / 4.0, dash 0.8 /
5.5, payload_critic, corner_lane 0.6, tall boxes c/d, row mix on all box columns as in their e2e_env_cfg). Unit
`xt-speed6-s4` (`train/branches/run_speed6_S8.sh`, stop file STOP4): 400 it, cap 7.0, then evals S8 m200 /
m399. TensorBoard: stage 4 = Pipeline/stage 12 (S8).

## 10. Stage 5: robustness on tall obstacles (user 2026-12-02 ~17:25)

"After the training ends, train for 1k more iterations on high obstacles so that exposure to it increases and
stability also increases, just as we did in stage 1 ... focusing more on robustness while maintaining the speed."
`configs/branches/SX.yaml` = stage 4 unchanged (rewards, dash 0.8 / 5.5-7.0, lane 0.35 / 4.0, payload lane
0.6, same_side, impact_relax, thigh_drive, sustained_torque: the speed recipe stays) + stronger stage-1 obstacle
exposure: tall boxes [0.07, 0.12] on ALL four box columns (stage 1/4: boxes_c, boxes_d) and row_mix 0.75 (was 0.5) of
box-column resets on rows 7-9. Warm S8 model_399, 1000 iterations, cap 7.0, anchor as every stage. Unit
`xt-speed6-s5` (`run_speed6_stage5.sh`, stop file STOP5): train, then (after stage 4's evals) evaluate m500 / m800 /
m999. TensorBoard: Pipeline/stage 13 (V6S5). Interpretation: "high length obstacles" read as tall boxes.

## 11. Stability-without-speed-loss experiments (user 2026-12-02 ~20:00, "Yes, start all three")

`train/branches/run_speed6_exp3x.sh` (unit `xt-speed6-x`); evaluations with `eval_speed6_lite.py` (= eval_speed6.py
without the ww and torque probes). Results (288 runs, seeds 200-295; flat speed 0 / 10 kg):

| run | what | falls /288 | 6.5 m/s | 7.0 m/s |
|---|---|---|---|---|
| X1 stage5 m600 / m700 | evaluation only | 36 / 22 | - | - |
| SX `SX` m399 | stage5 config, warm S8 m399, 400 it, KL anchor 0.3 to S8 m399 at every command (`XT_ANCHOR_CMD_MAX` empty) | **5** | 6.42 / 5.82 | 6.66 / 5.34 |
| SX m200 | same run, iteration 200 | 29 | - | - |
| X3 `branch_speed6_x3_recover` m299 | S8 config, warm stage5 m800, 300 it, anchor S4V <= 5.5 | 23 | 6.34 / 3.66 | 3.78 / 3.37 |

SX m399 = submitted on main (2026-12-02). Reproduce: `bash train/branches/launch_speedlane.sh SX
configs/branches/SX.yaml <S8 model_399> 0.3 "" 400 7.0 <S8 model_399>`.
