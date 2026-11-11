# Potential Root Causes & Diagnostic Observations (`submission/final.pt`, Team `8914`)

> **Policy analyzed:** `submission/final.pt` (commit `ad9784b`, *"Submission: run 14 iteration 10,100"*, SHA256 `6b3b8e3a72c46613da7fa53c0c80ae7a80d88c80059833338ae5db22660be833`), unchanged on `origin/main` (`215f6f2`).  
> **Scope:** Cross-comparison of the two `2026-11-10` xTerra leaderboard updates, repository training/eval configs, and CPU MuJoCo ablations.

---

## 1. Leaderboard Shift (`2026-11-10`): Rule Change, Not a Speed Drop

| Snapshot | Ranked Criterion | `8914` Status | `8914` Fell | `8914` Self-Collision | `8914` Max `vx` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Update 1** (`05:14:59 UTC` / `10:44 IST`, `README.md` at `1ca76fd`) | *Fastest forward speed reached without falling* (speed scenario only) | Ranked (12 of 16) | `no` | `no` | **`2.59 m/s`** |
| **Update 2** (`~12:54 IST`) | **Ranked:** *No fall and no self-collision in any evaluation scenario*<br>**Not ranked:** *Fell or self-collided in at least one evaluation scenario* | **Not ranked** | **`yes`** | **`no`** | **`2.59 m/s`** |

Key takeaways from comparing both tables:
1. **`Max vx` stayed unchanged across the entire field** (`8914: 2.59 -> 2.59`, `5709: 2.99 -> 2.98`, `4389: 0.53 -> 0.54`, while `IIT_8511` at `6.87`, `1960` at `6.21`, `xTerra baseline` at `5.54`, etc. kept identical speeds).
2. **Only `6` entries survived the strict all-scenario `Ranked` bar** (`1960: 6.21`, `xTerra baseline: 5.54`, plus four `~0.5 m/s` slow policies). Twelve of the 14 faster policies in `Not ranked` flagged `Self-collision: yes`.
3. **Only `8914` (`2.59`) and `6621` (`5.63`) are `Fell: yes | Self-collision: no`**, proving our submitted policy survives the forward speed scenario upright (`Fell: no` in Update 1), keeps leg self-collisions clean across the tested scenarios, **but falls in at least one non-speed scenario without self-colliding**.

---

## 2. Our Mistakes in Simple Words

There is **no broken TorchScript export, wrong `deploy.yaml` contract, or unpushed-checkpoint bug**. The leaderboard result comes from three concrete gaps in how we trained and validated Run 14:

1. **We built a "fair-weather sprinter" instead of an all-scenario policy.**  
   Training (`twofold_curriculum_cfg.py`) concentrated on high-speed straight dashes (`atcap_frac = 0.35`, `turn_lane_frac = 0.10`), while leaving `y_limit = 1.0 m/s`, never unlocking yaw past `±0.5 rad/s` (`submission/deploy.yaml`), and excluding stairs completely (`highspeed_twofold_env_cfg.py`). Under `10 kg` payload + sideways commands (`vy = +1.5` flat, `vy = ±1.0/+1.5` on `0.10 m` rough) or `0.08 m` stairs (`vy = +1.0`), the robot tips over (`Fell: yes`).
2. **The blind policy cannot keep a straight line when `10 kg` sits off-center.**  
   With `10 kg` shifted `7 cm` laterally (`cy = -0.07 m`), the policy still achieves `5.1–5.2 m/s` along its own body nose, **but curves `~92°–97°` sideways within `12 s`**, dropping world `+X` velocity to **`2.41–2.59 m/s`** (matching the leaderboard's `2.59 m/s`).
3. **Our pre-submission evaluation didn't test the real failure combinations.**  
   As recorded in `submission/MODEL_CARD.md`, we ran the command-sweep benchmark unloaded (`0 kg`), only checked `10 kg` off-center on 4 straight `5.5 m/s` runs (already drifting `11.4–18.6 m` sideways in `12 s` without treating it as a blocker), and accepted `2/17` falls on stairs.

---

## 3. Root Causes Backed by MuJoCo Evidence

### A. Ruled-Out Hypotheses (`Max vx = 2.59`)
- **Stale commit / unpushed weights:** `ad9784b` was already on `origin/main` ~18 hours before the `1ca76fd` leaderboard update; only `README.md` and `reward_functions.md` changed afterward.
- **Export / contract / actuator mismatch:** `scripts/export_final.py --check submission/final.pt` passes, TorchScript batch-vs-single parity is `9.54e-6`, and `eval_policy_dhav1w.py` with `submission/deploy.yaml` (`dc_motor` model) reaches **`5.78–5.84 m/s`** steady state (`6.26–6.28 m/s` peak) on unloaded flat ground (`submission/MODEL_CARD.md`, `analysis/hs_dhav1w/submission/final/flat/runs.csv`).

### B. Why `Fell` Became `yes` (Reproduced Zero-Self-Collision Falls)
Because `8914` passed Update 1 with `Fell: no`, the fall occurs in non-speed scenarios. In CPU MuJoCo (`dt = 0.005`), `submission/final.pt` falls with **`self_n = 0`** in all of the following:

| Scenario | Condition | Alive Frac | Fell | Self-Contacts (`self_n`) | Ground Contacts (`gnd_n`) | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Flat + `10 kg` centered `(0, 0, +0.10)` | `vy = +1.5 m/s` | `0.4975` (`0.735` w/ probe) | `True` | **`0`** | `2,439` | `analysis/hs_dhav1w/submission/final/flat/runs.csv` (L22) |
| Flat + `10 kg` corner `(+0.07, +0.07, +0.14)` | `vy = +1.5 m/s` | `0.455` | `True` | **`0`** | `7,146` | MuJoCo sweep (`diag_update4.py`) |
| `uneven:0.10` + `10 kg (-0.07, -0.07, +0.14)`, `mu = 0.5` | `vy = +1.5 m/s` | `0.200` (max tilt `174.7°`) | `True` | **`0`** | `9,089` | MuJoCo sweep (`diag_update5.py`) |
| `uneven:0.10` + `10 kg (-0.07, -0.07, +0.14)`, `mu = 0.5` | `vy = -1.0 m/s` *(inside `deploy.yaml`)* | `0.603` (max tilt `179.0°`) | `True` | `373` | `5,008` | MuJoCo sweep (`diag_update5.py`) |
| `stairs` (`0.08 m`, `auto_orient`) | `vy = +1.0 m/s` *(inside `deploy.yaml`)* | `0.193–0.257` | `True` | **`0`** | `5,233` | `submission/MODEL_CARD.md` (L137) & MuJoCo sweep |

Notes on **asymmetry & ruled-out falls**:
- **Strong `+vy` vs `-vy` asymmetry:** On flat `10 kg`, `vy = -1.5 m/s` stays upright (`alive_frac = 1.000`, `self = 0`), whereas `vy = +1.5 m/s` flips.
- **Unloaded lateral / yaw / pose sweeps (`0 kg` flat):** All `21/21` runs stay upright (`alive_frac = 1.000`).
- **Pushes, low friction, and smooth slopes:** `250 N × 0.1 s` lateral pushes (with `10 kg` corners on flat & `uneven:0.10`), `mu = 0.3–1.2`, and smooth `±15°/±25°` slopes all pass with `alive_frac = 1.000` and `self = 0`.
- **Blind `2.0 m` cliff `drop`:** Always crashes onto the floor (`alive_frac = 0.28–0.35`, `self ~ 28,838–29,148`). Because `1960`, `xTerra baseline`, `6621`, and `8914` all remain `Self-collision: no`, a blind `2 m` drop crash is unlikely to be in the graded pass/fail suite.

### C. Why `Max vx` Is `2.59 m/s`
1. **Primary cause — Uncommanded yaw curl under off-center `10 kg` payload (`±7 cm` xy, `+14 cm` z):**  
   The actor has no heading observation and learns asymmetric leg strokes at high speed. Shifting `10 kg` to the right (`cy = -0.07 m`, `cz = +0.14 m`) at `cmd_vx = 7.2 m/s` produces `-91.7°` to `-97.3°` heading rotation over `12 s`:
   - Body-frame `vx_b` remains **`5.11–5.22 m/s`** (`fell = False`, `self = 0`),
   - Lateral excursion crosses `±3 m` at `3.2 s` (reaching `|y|_max = 40.3–41.8 m` by `12 s`),
   - **World `+X` speed `vx_w` drops directly to `2.59 m/s` (`(+0.07, -0.07, +0.14)`) and `2.41 m/s` (`(-0.07, -0.07, +0.14)`)** (`dx/T = 2.54–2.66 m/s`). By `15 s`, minimum corner `vx_w` drops to `1.45–1.72 m/s`, and by `20 s`, `dx/T` collapses to `0.32–0.62 m/s`.
   - Even **unloaded** straight commands at `cmd_vx = 1.5, 2.0, 5.0, 5.5` drift `4.3–5.9 m` laterally over `8–10 s` (`yaw = +16°` to `+42°`).
2. **Secondary / compounding factors:**
   - **Very low friction (`mu <= 0.30`):** Both unloaded and `10 kg`-loaded high-speed runs spin out and cap around `vx_b = 1.68–1.76 m/s` (`vx_w = 0.70–0.88 m/s`); traction recovers cleanly at `mu >= 0.40` (`vx_b = 5.42+ m/s`).
   - **Steep speed ramp / composite scoring:** Slow acceleration on slippery segments pulls short-window distance/speed averages down.

### D. Why `Self-collision` Stayed `no` (and Where Latent Self-Collisions Still Hide)
- **Why other teams failed:** In `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` (`FULL_COLLISION`), `conaffinity=0` disables self-collision during stock mjlab training, so many policies collide heavily when replayed in CPU MuJoCo (`dhav1w.xml`). Our TwoFold config (`highspeed_twofold_env_cfg.py`) enabled `conaffinity=1` plus a `w_self_collision = -1.0` penalty (`base` subtree vs legs).
- **Why `8914` passed `Self-collision: no`:**
  - Across straight flat runs (`vx <= 2.90` and `vx >= 3.10..7.20`), lateral `vy ∈ [-1.5, +1.5]`, yaw `wz ∈ [-2.0, +1.5]`, all 7 pose sweeps, `uneven:0.10`, `250 N` pushes, `mu = 0.3–1.2`, and all straight `10 kg` runs (`vx = 2.95..7.20`), **`self_n = 0`**.
  - On unloaded flat ground, a single narrow transition band at **`cmd = 2.95–3.05 m/s`** lightly grazes `FR_thigh_collision1/trunk_front_right_collision`, with penetration of only **`0.08–0.18 mm`** at `dt = 0.005 s` (`fN = 129–140 N`) and **`0.0046 mm` (`4.6 µm`)** at `dt = 0.0005 s` (`2 kHz`) — and **disappears completely (`self_n = 0`) under a `10 kg` payload**.
- **Latent self-collision pockets to clean up before next push (outside normal range or on specific terrains):**
  - **Combined high-speed turns:** `flat vx = 6, wz = ±1.5` (`2,374–3,008` contacts, up to `5,577 N`), `10 kg corner vx = 6, wz = +1.5` (`1,826` contacts, `3,118 N`), and extreme yaw `wz = +2.0` (`132–332` contacts).
  - **`uneven:0.10 + 10 kg` corner `vy = -1.0`:** `373` contacts during rollover.
  - **`uneven` (`0.06 m`) transition `cmd = 2.6–2.8`:** `70–88` light contacts (`153–491 N`).
  - **`stairs` (`0.08 m` `cmd = 1.5` over `8 s`: `563` contacts; `stairs:0.10` `cmd = 2.0`: `1,269` contacts, `-2.67 mm`, `10,796 N`)**.

---

## 4. Training Config Root Causes (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/`)

Inspecting `twofold_curriculum_cfg.py` and `highspeed_twofold_env_cfg.py` shows why the policy ended up here:
1. **`y_limit = 1.0` & `yaw_start = 0.5` stalled (`submission/deploy.yaml`):** Lateral commands never trained past `±1.0 m/s`, and the yaw gate never opened `ang_vel_z` past `±0.5 rad/s`.
2. **`turn_lane_frac = 0.10` vs `atcap_frac = 0.35`:** Only `10%` of moving environments practiced pure lateral/yaw motion while `35%` stayed at the high-speed cap.
3. **`rho` curriculum gating (`rho_first`):** Robustness parameters widen gradually (`com_xy` from `±2.5 cm` to `±7 cm`, push `120 N` to `300 N`, friction `(0.3, 1.2)` to `(0.15, 1.5)`), unlocking past `rho = 0.8` or 60 held decisions on easier rows (`gate_max_terrain_row = 9`, excluding `drop` and `obstacles`) — leaving hard combinations (`10 kg` full COM offset + `0.10 m` rough + sideways) under-exposed.
4. **No stair geometry in `_terrain()`:** Terrain shares (`flat` `25%`, `random_rough` `30%`, slopes `20%`, `obstacles` `15%`, `drop` `10%`) never expose the policy to contiguous stair risers.
5. **Training-only straight-line rewards (`heading_hold`, `straight_line_bias`) without correcting actuator/COM asymmetry:** Penalties in training don't give the blind LSTM/MLP enough incentive or COM-estimation robustness when `10 kg` sits `±7 cm` off-center in `y`.

---

## 5. Action Checklist Before Next Submission

1. **Fix `10 kg` lateral/rough stability (top priority for moving back to `Ranked`):**
   - Expand `y_limit` to `1.5 m/s`, fix yaw progression past `0.5 rad/s` (`±1.5` to `±2.0 rad/s`), increase lateral/yaw training share (`turn_lane_frac`), and train lateral/yaw commands explicitly under `±7 cm xy / +14 cm z` `10 kg` payload on `random_rough` (`0.10 m`).
   - Enforce left/right symmetry (symmetric mirror augmentation or balanced sampling) to remove the `+vy` vs `-vy` tip-over bias.
   - Add stair-step geometry (`0.08–0.10 m` steps) if stair survival is checked by the hidden safety gate.
2. **Eliminate off-center `10 kg` yaw curl:**
   - Ensure full-severity (`rho = 1.0`) `10 kg` corner COM offsets stay active during high-speed straight dashes (`3.5–7.2 m/s`) on both flat and rough terrain, penalizing world `+Y` corridor exit and heading drift across full `14–20 s` episodes.
3. **Keep `Self-collision: no` airtight while clearing remaining pockets:**
   - Keep `conaffinity=1` active in training and verify `cmd = 2.95–3.05`, `uneven`, and high-speed turns (`vx` + `wz`) produce `0` self-contacts in CPU MuJoCo.
4. **Upgrade pre-push evaluation gate (`eval_policy_dhav1w.py` / stress script):**
   - Never judge a checkpoint on `0 kg` flat `vx_b` alone; gate every candidate submission on **both `fell == False` and `self_contacts == 0`**, **plus world `+X` velocity / max `|y|` drift**, across:
     - `0 kg` & `10 kg` (`(0,0,+0.14)` and corners `(±0.07, ±0.07, +0.14)`)
     - `flat`, `uneven:0.10`, `stairs`, slopes
     - Full `vx` (`-2..7`), `vy` (`±1.5`), `wz` (`±1.5..2.0`), combined `vx + wz`, `mu = 0.3–1.2`, and `250 N × 0.1 s` lateral pushes.
