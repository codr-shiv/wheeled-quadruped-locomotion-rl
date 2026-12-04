# `robusthope` Live Handover (`robustmaxnew` Fine-Tuning)

**Last updated:** `2026-12-04 10:17 IST`  
**Branch:** `robusthope` (branched from `origin/Lim_33-35` `0913daa`; synced on `origin/robusthope`)  
**Sibling docs:** [docs/speed6/robustmaxnew.md](../speed6/robustmaxnew.md) · [docs/speed6/speedmaxnew.md](../speed6/speedmaxnew.md) (`m400_finetuning`)

---

## 1. Current Run State (`xt-robustmaxnew`)

- **Services:** `xt-robustmaxnew.service` (`active`, `MemoryMax=28G`), `xt-robustmaxnew-tb.service` (`active`, port `6009`, `--logdir logs/him_rsl_rl/mjlab/robustmaxnew`)
- **Hub:** `logs/robustmaxnew/hub` (`code_hash d146f5a8e760`, `eval_workers: 8`, `OMP_NUM_THREADS: 4`)
- **Active phase:** **Round 1 (`r01`)**
  - `REF` (`Lim_33-35 m5_300` = `submission/final_weights.pt`, `cap = 6.5`): **done**
  - `r01/REF_fresh` (`seeds 800..895`, `288` runs): **done**
  - `r01/m0` (`{}`): **done + evaluated** (`Stage A + Stage B + fresh288`)
  - `r01/m1` (`G1: 1.4`): **training done** (`2.85 s/it`, `Stage A`: `last` `2/72` & `v_score 5.95` beat `m300` `2/72` & `5.83`); **Stage B + `fresh288` running on CPU**
  - `r01/m2` (`G3: 1.4`): **training on GPU** (`2.34 s/it`, ETA `~18 min`)
  - `r01/m3` (`G2: 1.3, G5: 1.25`) & `r01/m4` (`G4: 0.8, G1: 1.2`): **queued**
- **Round 1 expected completion:** `~12:00 – 12:15 IST` (and subsequent rounds `~2h 45m` each, up to `rounds_max: 6` or `early_stop`).

---

## 2. Measured Baseline & Round-1 Results So Far (`W = 34.0 rad/s` + `33/35`)

| Snapshot | Scales | Stage A (`72` falls / `v`) | Screen `288` | Fresh `288` | Audit | Gap min | Slopes (`72`) | Torque 5s RMS | `W34` `10 kg 6.0/6.5` | `W33` `10 kg 6.0/6.5` | `R` / `F_speed` | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`REF` (`m5_300`)** | `baseline` | `—` | `11/288` (`9 cr, 1 st, 1 sg`, `5 FL, 5 FR, 1 RR`) | `7/288` (`5 FL, 2 FR`) | `283/307` (`0` bad) | `0.0500 m` | `0/71` (`6/7`) | `26.17 N·m` | `5.62 / 5.83` | `5.62 / 5.77` | `0.00 / 0.00` | baseline |
| **`r01/m0`** | `{}` (`bias=2.0`) | `last` (`4/72` vs `m300 5/72`) | `11/288` | `14/288` | `279/307` (`0` bad) | `0.0086 m` | `0/72` (`6/7`) | `27.31 N·m` | `5.70 / 5.90` | `5.69 / 5.83` | `-16.18 / +0.49` | vetoed (`tq`, `gap`, `fresh`) |
| **`r01/m1`** | `{'G1': 1.4}` | `last` (`2/72`, `5.95` vs `m300 2/72`, `5.83`) | *running* | *queued* | *queued* | *queued* | *queued* | *queued* | *queued* | *queued* | *running* | Stage B in progress |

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
