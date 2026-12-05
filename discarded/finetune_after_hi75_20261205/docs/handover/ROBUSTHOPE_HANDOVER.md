# `robusthope` Live Handover (`robustmaxnew` Fine-Tuning)

**Last updated:** `2026-12-04 11:05 IST`  
**Branch:** `final_submission` (`origin/final_submission` `f502616` & `main` untouched)  
**Sibling docs:** [docs/speed6/robustmaxnew.md](../speed6/robustmaxnew.md) · [docs/speed6/speedmaxnew.md](../speed6/speedmaxnew.md) (`m400_finetuning`)

---

## 0. 2026-12-04 13:08: RUNNING again on hi7_299 (cap 7.0) as step 17 of train/run_all.py

See `docs/handover/e2e_live/WHEEL34.md` (13:08 entry) for the REF, limits and the scored-checkpoint change. Everything
below describes the earlier m5_300 run (its logs were deleted at 11:04).

## 1. Current Run State (historical) (`Clean Idle at X2 — Ready for New Base Model`)

- **Services:** **Nothing running** (`xt-robustmaxnew.service` stopped at `10:45 IST`; `xt-m4m5-chain.service` stopped at `11:01 IST`).
- **Post-`X2` cleanup complete (per user confirmation):**
  - Removed `logs/eval/`, `logs/_archive_robusthope_20261204/`, the 3-minute interrupted `branch_speed6_wheel_m4` run, `logs/_tb_pipe/`, empty `logs/robustmaxnew/`, and the stale `wheel34` exports (`final.pt`, `deploy.yaml`, `submission/`).
  - Kept continuous logs & models cleanly up to `X2`: `logs/pipeline/S0..S4V`, `logs/speed6/08_A2..13_x2_anchor399`, `logs/speed6/eval/{S4V_m3000,stage1_m200,stage2_m399,stage4_m399,x2_m399}`, and `logs/tensorboard/curriculum` (synced through `X2 model_399`, cumulative step `18,708`).
  - `fine_tune/` contains the full `robustmaxnew` fine-tuning suite (`robustmaxnew.yaml`, `robustmaxnew_rules.yaml`, `pbt/`, `launch_robustmaxnew.sh`, `run_robustmaxnew.sh`), idle and ready for the user's new base checkpoint (`ref.ckpt` + `ref.sha256` to be updated before starting).
- **Previous `r01` reference (`robusthope`, metrics recorded before archive removal):**
  - `REF` (`Lim_33-35 m5_300` = `204687cd...`, `cap = 6.5`): `11/288` screen, `7/288` fresh, `26.17 N·m`
  - `r01/m0` (`{}`): `11/288` screen, `14/288` fresh, `27.31 N·m`, `gap_min 0.0086 m` — vetoed
  - **`r01/m1` (`G1: 1.4`)**: `4/288` screen falls, `273/307` audit, `0/72` slopes, `26.20 N·m`, `W34 10 kg 5.84 / 5.98`, `W33 5.83 / 5.91`, `0` probe33 falls, `6` ww events / `0` fall after

---

## 2. Measured Baseline & Round-1 Results So Far (`W = 34.0 rad/s` + `33/35`)

| Snapshot | Scales | Stage A (`72` falls / `v`) | Screen `288` | Fresh `288` | Audit | Gap min | Slopes (`72`) | Torque 5s RMS | `W34` `10 kg 6.0/6.5` | `W33` `10 kg 6.0/6.5` | `R` / `F_speed` | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`REF` (`m5_300`)** | `baseline` | `—` | `11/288` (`9 cr, 1 st, 1 sg`, `5 FL, 5 FR, 1 RR`) | `7/288` (`5 FL, 2 FR`) | `283/307` (`0` bad) | `0.0500 m` | `0/71` (`6/7`) | `26.17 N·m` | `5.62 / 5.83` | `5.62 / 5.77` | `0.00 / 0.00` | baseline |
| **`r01/m0`** | `{}` (`bias=2.0`) | `last` (`4/72` vs `m300 5/72`) | `11/288` | `14/288` | `279/307` (`0` bad) | `0.0086 m` | `0/72` (`6/7`) | `27.31 N·m` | `5.70 / 5.90` | `5.69 / 5.83` | `-16.18 / +0.49` | vetoed (`tq`, `gap`, `fresh`) |
| **`r01/m1`** | `{'G1': 1.4}` | `last` (`2/72`, `5.95` vs `m300 2/72`, `5.83`) | **`4/288`** (`2 cr, 2 st, 0 sg`) | *stopped* | `273/307` (`0` bad) | `>0.02 m` | `0/72` (`6/6`) | `26.20 N·m` | **`5.84 / 5.98`** | **`5.83 / 5.91`** | *Stage B* | paused for continuous chain |

**Key takeaway from `REF` & `m0`:** `m5_300` already has fast `10 kg` speed even at `33 rad/s`, **but falls `11/288` on screen (`9/96` `cruise55` front corners)**; `m0` (`{}`) with `bias: 2.0` + `anchor_beta: 0.15` sped up (`+0.49`) at the expense of `27.31 N·m` torque & `0.0086 m` clearance. Increasing attitude/CG stability (`m1`, `G1: 1.4`) immediately halved `Stage A` falls (`4/72 -> 2/72`).

---

## 3. Configuration & Code Decisions

- **Physics (`Lim_33-35` `0913daa` + `speed6_robusthope.yaml`):**
  - `WHEEL_MAX_SPEED = 35.0`, `WHEEL_NO_LOAD_SPEED = 38.85`, `WHEEL_ROLL_LIMIT = 3.01 m/s`, `o40` leg curves (`XT_PLATEAU = 38.71`, `XT_ZERO_SPEED = 24.3`, `KNEE_REDUCTION = 2.0`, `flipped` braking), `cap = 6.5`.
  - `wheel_adapt`: `mixed` (`damping` / `vnl` 50/50), `[33.0, 35.0]` from step `0` (`anneal_iters: 0`), `w_bias: 2.0` (linear PDF toward `35`, mean `34.33 rad/s`, `75%` in `[34, 35]`). Registered in both train and `play=True` (`speed6_cfg.py`, `speed6_terms.py`).
  - `anchor_beta: 0.15` to `REF` at all commands (`XT_ANCHOR_CMD_MAX=""`); force DR frozen (`freeze_forces: true`).
- **Scoring & Selection (`robustmaxnew.py`, `pbt_rm_new.py`, `eval_robustmaxnew.py`):**
  - **5 groups (`SPEEDMAX_GROUPS`):** `G1` attitude/CG, `G2` pose/mirror, `G3` gait/headroom/reflex, `G4` effort/smoothness, `G5 = thigh_drive` (`[0.5, 2.5]`). `sustained_torque`, `self_clearance`, `fall_penalty`, `cg_outside` `FIXED`.
  - **Continuous Robustness Index $R = R_{\text{fall}} + R_{\text{margin}}$** + speed tie-break $F_{\text{speed}}$ within calibrated noise band $\varepsilon_R = 2.5$.
  - **Penalized dual ridge surrogate:** fits `coef_R` ($R - P_{\text{pen}}$) and `coef_S` ($F_{\text{speed}} - 0.5 P_{\text{pen}}$) on all finished segments (`MODEL_MIN_POINTS = 6`), with soft recovery (`soft_parent` allows improving vetoed members while climbing down from `REF`'s `11/288` falls).
  - **Overlapped per-member eval:** `REF_fresh` runs behind `m0` GPU training; every member runs `Stage A + Stage B + fresh288` inside one CPU `evaler` job behind the next member's GPU training (`eval_workers: 8`, `W=34.0` + `W=33/35` speed checks).

---

## 4. Incident & Sync Log

1. **`2026-12-04 05:07` (`m400_finetuning` `906d709` -> `origin/m400_finetuning`):** archived [speedmaxnew.md](../speed6/speedmaxnew.md) and [robustmaxnew.md](../speed6/robustmaxnew.md) on GitHub before switching to `Lim_33-35`.
2. **`2026-12-04 05:16` (`robusthope` `9a49c82` -> `origin/robusthope`):** pulled `origin/Lim_33-35` (`0913daa`), implemented `robustmaxnew`, ran `pytest` (**`330 passed, 2 skipped, 3 subtests passed`**), initialized hub, launched `xt-robustmaxnew`.
3. **`2026-12-04 05:36–05:38` (`8409b95`, `2b15a18` -> `origin/robusthope`):** moved `fresh288` + `REF_fresh` into overlapped CPU jobs and widened `soft_parent` for `11/288` REF climbing.
4. **`2026-12-04 06:46` System reboot/crash during `14`-worker eval + `r01/m2` training:**
   - `r01/m2` hit `4.45 s/it` under `14` workers + `OMP_NUM_THREADS=8` before rebooting (matching earlier `12`-worker crash history in `configs/pipeline.yaml`).
   - **Recovery at `10:12–10:14` (`b55dc07` -> `origin/robusthope`):** cleaned 1 truncated line in `r01/m1/eval/stage_a/m300/terrain72.json.partial.jsonl`, archived interrupted `r01/m2` via `resume.py` to `logs/robustmaxnew/hub/_discarded/r01_m2_interrupted_2026-12-04_10-13-40`, reduced `eval_workers: 8`, `OMP_NUM_THREADS=4`, `MemoryMax=28G` (GPU training dropped back to `2.21–2.34 s/it`), synced `code_hash` (`d146f5a8e760`), and restarted `xt-robustmaxnew`.
5. **`2026-12-04 10:45–10:56` Switch to `final_submission` & Continuous Chain Setup (`08f2f21`):**
   - Stopped `xt-robustmaxnew.service` cleanly (`r01/m1` already showed `4/288` falls vs `11/288` REF and `5.84/5.98` at `10 kg`), archived pre-continuous artifacts to `logs/_archive_robusthope_20261204/`.
   - Checked out `final_submission`, deleted old `wheel34` fine-tuning files (`speed6_wheel34*.yaml`, `*wheel34*`, `_wheel_limit.py`, `rewrap_final.py`, `gap_probe.py`, `test_wheel_limit.py`, old `14_wheel34` / `eval_wheel34` logs), ported `Lim_33-35` + `robustmaxnew` (`fine_tune/`, `xterra_loco/`, `configs/`, `train/`, `tests/`, `docs/`), preserved `HeadingHoldPolicy` (`scripts/export_deploy.py`, `tests/test_heading_hold.py`) and `S0..S4V -> 08_A2..13_x2_anchor399` continuous logs, and updated `train/branches/tb_sync_final.py` + `train/run_all.py` (`332 passed, 2 skipped, 2 deselected`).
6. **`2026-12-04 11:01–11:05` Stopped `xt-m4m5-chain` & Cleaned Post-`X2` Artifacts:**
   - Stopped `xt-m4m5-chain.service` and cancelled monitor timer (`task-853`) after user reported finding a better base model for fine-tuning.
   - Removed post-`X2` logs/exports (`logs/eval/`, `logs/_archive_robusthope_20261204/`, the 3-minute interrupted `branch_speed6_wheel_m4` run, `logs/_tb_pipe/`, empty `logs/robustmaxnew/`, old `wheel34` `final.pt` / `deploy.yaml` / `submission/*`), restored `logs/run_all.log`, and left `final_submission` cleanly at `X2` (`S0..S4V -> 08_A2..13_x2_anchor399` + `logs/tensorboard/curriculum` + `fine_tune/`) with zero running jobs.

---

## 5. Operator & Monitoring Commands

```bash
# Live hub / round / GPU status
systemctl --user status xt-robustmaxnew xt-robustmaxnew-tb
python fine_tune/pbt/coordinator.py --config fine_tune/robustmaxnew.yaml status
nvidia-smi
tail -f logs/robustmaxnew/run.log logs/robustmaxnew/hub/PBT_LOG.md

# Clean stop (prevents auto-resume) vs safe crash recovery
touch logs/robustmaxnew/hub/NO_AUTORESUME logs/robustmaxnew/hub/STOP
/home/team8914/miniconda3/envs/dhav/bin/python fine_tune/pbt/resume.py --config fine_tune/robustmaxnew.yaml
```
