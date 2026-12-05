# `robustmaxnew`: Aligned Robustness-First CDCL + PBT Plan (`robusthope` / `Lim_33-35`)

**Branch:** `robusthope` (branched from `origin/Lim_33-35` `0913daa`)  
**Starting `REF`:** `Lim_33-35 sw2_300` (`submission/final_weights.pt`, `sha256: 204687cdc94a4749c6f453d1474baf553daa0d266e5c4983737df215cb0e034a`, `cap = 6.5`)  
**Goal:** Maximize deployed robustness across rough/payload terrain, slopes, pushes, self-clearance, and motor thermal limits on the **`33–35 rad/s` wheel band (weighted toward `35 rad/s`)**, breaking robustness ties by `10 kg` & `0 kg` speed (`cmd 6.0 / 6.5`), followed by action-std convergence (`< 0.3`).

---

## 1. Alignment to `Lim_33-35` (`0913daa`) Physics & Hardware

Compared to the earlier `2026-12-02` `ROBUSTMAX_METHOD.md` draft (`sx m399`, `40 rad/s` wheels, `cmd 7.0 >= 6.5` gate):
1. **Wheel Constants & Dual Plant:** `0913daa` already sets `WHEEL_MAX_SPEED = 35.0`, `WHEEL_NO_LOAD_SPEED = 38.85`, `WHEEL_ROLL_LIMIT = 3.01` across constants, MJCF, `deploy.yaml`, exporters, and tests, and fixes `adr_scale` compounding in `wheel_max_speed_reset`. On top of this, `robusthope` adds `w_bias = 2.0` (`[33.0, 35.0]` linear PDF weighted toward `35`, mean `34.33 rad/s`, `75%` in `[34, 35]`), enables `wheel_max_speed` in `play=True`, adapts `ww_probe.py` `BANDS` via `XT_EVAL_WHEEL_WMAX`, and scrubs `XT_EVAL_WHEEL_*` in `fine_tune/pbt/common.py`.
2. **Baseline `REF = sw2_300` (`submission/final_weights.pt`):** `1/72` `Terrain.py` falls (`34 rad/s`), `0 kg: 5.55 / 5.90 / 6.13` and `10 kg: 5.36 / 5.49 / 5.46 m/s` at `cmd 5.5 / 6.0 / 6.5`, and worst 5 s motor RMS `26.00 N·m <= 26.5 N·m` (`std = 1.7601`, `o40` leg curve with flipped braking).
3. **Config & Reward Partition (`fine_tune/robustmaxnew.yaml`, `configs/branches/speed6_robusthope.yaml`):**
   - `anchor_beta: 0.15` to `REF` at all commands (`XT_ANCHOR_CMD_MAX=""`), `freeze_forces: true`, `cap = 6.5`.
   - `5` multiplicative reward groups (`G1` attitude/CG, `G2` joint pose/stance, `G3` gait/reflex/headroom, `G4` effort/smoothness, `G5 = thigh_drive` `[0.5, 2.5]`), with `sustained_torque`, `self_clearance`, `fall_penalty`, `cg_outside`, `joint_pos_limits`, `soft_torque_limit`, `undesired_contacts`, `base_height` `FIXED` and tracking terms in `ANCHOR`.
4. **Two-Stage Overlapped Evaluation (`eval_robustmaxnew.py`, `W = 34.0` + `W = 33 / 35` speed checks):**
   - Stage A compares `m300` vs `m500` on `72` runs + `speed_probe` (`W = 34.0`) to pick the safer/faster checkpoint.
   - Stage B runs `288` screen + `288` fresh runs + `deploy_audit` + `--slopes` + `torque_rms_probe` (`5.5 / 6.5` × `0 / 10 kg`) under `XT_EVAL_WHEEL_WMAX=34.0`, plus `speed_probe` checks at `34.0`, `33.0` (lower-band guard), and `35.0`.
5. **Continuous Robustness Index, Aligned Vetoes & Penalized Surrogate (`robustmaxnew.py`, `pbt_rm_new.py`):**
   - **Vetoes:** hard fail (`V0`/`V6`/`audit_falls > 0`/`audit_selfc > 0`/`gap_min < 0.015`/`slope_falls > 0`/`slope_selfc > 0`), `yaw_tol <= 0.03`, `torque_5s_rms <= 26.5 N·m`, `screen_falls <= 5/288`, `fresh_falls <= min(6, REF_fresh + 2)`, `W=34` speed >= `REF - 0.10`, `W=33` speed >= `REF - 0.15` (`0` falls), no `cmd 7.0 >= 6.5` veto or `1e-5` `ww_share` traps.
   - **Score:** $R = R_{\text{fall}} + R_{\text{margin}}$ paired vs `REF`; candidates within tie-band $\varepsilon_R = 2.5$ break ties by $F_{\text{speed}}$ (`70%` `10 kg` / `30%` `0 kg` at `cmd 6.0 / 6.5`, units of `0.05 m/s`).
   - **Surrogate:** dual ridge fit (`coef_R`, `coef_S`, `MODEL_MIN_POINTS = 6`) on all finished segments using continuous excess penalty $P_{\text{pen}} \ge 0$, with soft recovery (`P_pen <= 4.0`, `0` safety fails) before `restart_from_ref`.

## 2. Execution (`robusthope`)
1. Verify all unit tests (`pytest -q tests/`).
2. Run `coordinator.py --config fine_tune/robustmaxnew.yaml init` and `... ref` (evaluates `sw2_300` REF baseline on GPU probes + `W=34/33/35` CPU battery).
3. Launch `bash fine_tune/launch_robustmaxnew.sh` (`xt-robustmaxnew`, `10` CPU workers, `~2h 40m/round`).
4. Final `864`-seed check (`coordinator.py ... final`), `conv2` (`std < 0.3`), export, and report.
