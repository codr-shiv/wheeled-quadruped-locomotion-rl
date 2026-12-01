# B0 runbook: from code to a validated policy, step by step

Implements `MASTER_PLAN.md` §6. **You run every command; nothing here runs by itself.** Each block says where it runs:
- **[laptop]**
- **[login]**: the HPC login node, `interiit_ps1@172.25.0.81`

**One GPU job at a time** unless you decide otherwise. CPU jobs (`small` partition) never use a GPU.

Paths used below:
```
WS   = /scratch/data/interiit_ps1/ws_hs2
REPO = $WS/xterra_high_speed_challenge
LOGS = $WS/logs                  # slurm logs: <job-name>_<jobid>.log
RUNS = $REPO/logs/him_rsl_rl     # checkpoints: mjlab/<b1|g2>/dhav1w/<date>_<run-name>/model_N.pt
```

---

## Step 0: commit and upload the code
**B1 probe 2 (job 581349) crashed on NaN observations at iteration 321, after training well. Fixed in v8:**
- observations sanitised;
- NaN-safe ladder totals.

Commit and upload again, run the self-test, then start the full B1 run directly. Its first 500 iterations are the probe (same config and seed), judged by the Step 2 criteria at iteration about 300 and about 500.

**B1 probe 1 (job 581319) failed. The v7 fixes need a new commit, upload, self-test and probe 2:**
- force-based push
- wheel std cap 1.0
- 1500-iteration ramps
- analyser termination columns

**If you uploaded before the 2026-11-07 review, upload again.** The review fixes (v5 and v6) are in the code:
- world border 130 m
- forward lane
- windowed survival
- battery payload height
- mirror weight
- COM ramp
- rough-tile speed cap 3.0 m/s, and the uneven-at-speed battery gate

**[laptop]** Commit on a generic branch with the team identity (your rules: no personal identifiers). Suggested (use `git checkout approach/b0_baseline` instead of `-b` if the branch already exists):
```bash
cd ~/Desktop/code/xterra/xterra_high_speed_challenge
git checkout -b approach/b0_baseline
git add xterra_loco/mjlab/tasks/velocity/mdp/b0.py xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py \
        xterra_loco/mjlab/tasks/velocity/config/dhav1w/b0_env_cfg.py xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py \
        scripts/test_b0.py scripts/eval_battery.py scripts/analyze_log.py scripts/export_final.py \
        scripts/hpc/test_b0.sbatch scripts/hpc/train_b0.sbatch scripts/hpc/eval_battery.sbatch scripts/hpc/eval_speed.sbatch
git commit -m "B0: PS-complete task (B1 rolling baseline, G2 gait stage), battery, tests, export fix"
git rev-parse --short HEAD > .commit
cd ..
rsync -avP --exclude .git/ --exclude logs/ --exclude analysis/ --exclude outputs/ \
  --exclude videos/ --exclude __pycache__/ \
  xterra_high_speed_challenge interiit_ps1@172.25.0.81:/scratch/data/interiit_ps1/ws_hs2/
```
The commit hash in `.commit` becomes part of every run name, so you always know which code produced a checkpoint.

## Step 1: self-test on the cluster (CPU, about 10–20 min)
**[login]**
```bash
cd /scratch/data/interiit_ps1/ws_hs2/xterra_high_speed_challenge
R1B=logs/him_rsl_rl/mjlab/r1b/baseline/2026-11-06_18-47-23_r1b_scratch_s1_d7d2084_1106_1847/model_800.pt
sbatch --job-name=test_b0 scripts/hpc/test_b0.sbatch $R1B
squeue -u $USER
```
When it disappears from `squeue`:
```bash
tail -n 40 /scratch/data/interiit_ps1/ws_hs2/logs/test_b0_*.log
```
- **Must show:**
  - `mjlab 1.5.3 rsl-rl-lib 5.4.0`
  - the mirror self-test passing
  - every line `ok`
  - **`ALL PASSED`**
- **Any `FAIL`:** stop and paste me the tail. Don't train.

## Step 2: B1 probe (GPU, about 30–60 min)
**[login]**
```bash
cd /scratch/data/interiit_ps1/ws_hs2/xterra_high_speed_challenge
STAGE=B1 NUM_ENVS=4096 MAX_ITER=500 sbatch --job-name=b1_probe scripts/hpc/train_b0.sbatch 1
```
**Check progress** whenever you like. It only reads files; the analyser is plain python, no GPU.
```bash
squeue -u $USER
L=$(ls -t /scratch/data/interiit_ps1/ws_hs2/logs/b1_probe_*.log | head -1)
grep -a -m1 "B0Runner" $L                     # hooks active
grep -a "ETA" $L | tail -1                     # time left
source /iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh && conda activate dhav_cu124   # once per login
python scripts/analyze_log.py "$L" --every 50 | tail -25
```
**Probe passes if, at the end:**
- `warnings:` shows none of FALLING PAYS, LADDER SWING or SURVIVAL SLIDE;
- `cap` has reached **≥ 3.0**;
- `surv` ≥ 0.85 in the last rows;
- `ret/1k` (return per 1000 steps) is **positive in every cap band** of the "return per 1000 steps by cap band" table. `neg` (negative-step fraction) is information only: single steps go negative during pushes and hard acceleration without falling paying;
- `ends` (all non-time-out endings: `trunk` + `tilt` + `self` + `bad`) is not rising, and you know which column dominates;
- `mean symmetry loss` (in the raw log) stays below about 0.05, or falls. If it keeps climbing while the reward stalls, the mirror term is fighting learning: re-probe with `XT_MIRROR_COEF=0.1`.

**Kill it early** (`scancel <jobid>`) if any collapse warning appears, or if `cap` is still below 2.0 at iteration 300. Then paste me the analyser output.

Note `Steps per second` and the per-iteration time from the log. You'll need them for Step 3.

## Step 3: B1 full run (GPU)
Measured in the probe: **7.0 s per iteration at 4096 robots** (6.5 s simulation + 0.5 s learning). B0's terrain and contacts make simulation the bottleneck, so 8192 robots would be about 12 s per iteration and wouldn't fit 2500 iterations into the 8 h limit. Run the full B1 at **4096 robots × 3000 iterations, about 5.9 h**. 4096 × 24 steps is Rudin et al.'s standard batch (2109.11978).
```bash
STAGE=B1 NUM_ENVS=4096 MAX_ITER=3000 sbatch --job-name=b1_full scripts/hpc/train_b0.sbatch 1
```
**Watch** `surv` while the pushes and COM shifts ramp (iterations 0–1000). If it sinks below about 0.80 and `tilt` dominates `ends`, the ramp is too fast. Stop the run and tell me; the fix is a longer ramp (failure mode F2).

Check it with the same commands as Step 2 (`b1_full_*.log`), every hour or so.

**Optional, if both GPUs are free and you allow two jobs:** start seed 2 at the same time (`... --job-name=b1_full_s2 ... 2`). Emergent behaviour varies by seed (R1: one seed collapsed, the other didn't). The battery then picks the better one.

**Kill rule:** any collapse warning, or the cap falling and staying below 3.0 for more than 300 iterations.

Checkpoints: every 100 iterations, at
`logs/him_rsl_rl/mjlab/b1/dhav1w/<date>_b1_full_s1_<commit>_<stamp>/model_N.pt`.

**If the run is still improving at its last iteration** (cap or return still rising, tilt still falling), continue the **same** run rather than starting over. `MAX_ITER` is the number of iterations to **add**:
```bash
RUN=$(ls -d logs/him_rsl_rl/mjlab/b1/dhav1w/*b1_full_s1_* | tail -1); ls $RUN | sort -V | tail -1     # last model_N.pt
STAGE=B1 NUM_ENVS=4096 MAX_ITER=3000 RESUME_RUN=$(basename $RUN) RESUME_CKPT=model_<N>.pt \
  sbatch --job-name=b1_full_part2 scripts/hpc/train_b0.sbatch 1
```
Resume restores the optimizer, the iteration counter and the curriculum. The entropy schedule and the ramps continue from where they were.

## Step 4: B1 battery (CPU; 3 jobs, one per physics timestep)
Pick **two candidates**: the last checkpoint, and the one 300 iterations before it.

**[login]**
```bash
RUN=$(ls -d logs/him_rsl_rl/mjlab/b1/dhav1w/*b1_full_s1_* | tail -1); ls $RUN | sort -V | tail -3
for N in <last> <last-300>; do for dt in 0.0005 0.005 0.01; do
  VMAX=3.5 DT=$dt sbatch --job-name=bat_b1_${N}_${dt} scripts/hpc/eval_battery.sbatch $RUN/model_$N.pt
done; done
```
**Also run xTerra's own evaluator** on each candidate. It's the command sweep plus terrain pass that README §1 tells teams to run, and it cross-checks our battery with xTerra's script:
```bash
for N in <last> <last-300>; do sbatch --job-name=xt_eval_b1_${N} scripts/hpc/eval_xterra.sbatch $RUN/model_$N.pt; done
```
Its results land under `analysis/hs_dhav1w/` (`runs.csv`, `summary.csv`, figures). Sustained forward speed and falls there should agree with our battery's `sweep` rows at 0.5 ms (its default timestep). A disagreement means our battery is measuring something different, so tell me before trusting either.

When they finish, each log ends with a gate summary:
```bash
for f in /scratch/data/interiit_ps1/ws_hs2/logs/bat_b1_*.log; do echo "== $f"; grep -a -E "gates:|FAILED|best sustained" $f; done
```
**Gate B1 (all three timesteps):**
- every gate passed;
- best sustained flat speed **≥ 3.1 m/s**;
- the dash reaches 100 m (`t100` is not `nan`), with `drift` (lateral, m) recorded;
- stance `err_max` < 0.05 rad. Training adds ±0.015 rad encoder bias, so a tighter bar would only measure noise.
- **If only the 10 ms runs fail,** that's MuJoCo at a coarse step, not the policy. Report it, and keep the checkpoint as a candidate.

Bring the CSVs down **[laptop]**:
```bash
rsync -avP interiit_ps1@172.25.0.81:/scratch/data/interiit_ps1/ws_hs2/xterra_high_speed_challenge/analysis/battery/ ~/Desktop/code/xterra/hpc_results/battery/
```
**→ A passing checkpoint is our first submittable baseline.** Exporting and submitting is your decision (Step 8).

## Step 4b: BG2 probe (GPU, wheel-cap curriculum; MASTER_PLAN Phase 2 v10.3)
**The main line now.** Donor = `submission/final_weights.pt`, which is byte-identical to b1_gate4 `model_2700`.

**[login]**
```bash
cd /scratch/data/interiit_ps1/ws_hs2/xterra_high_speed_challenge
export CONDA_ROOT=/iitjhome/interiit_ps1/miniconda3        # once per login
cat .commit                                                  # must be the BG2 commit
STAGE=BG2 NUM_ENVS=4096 MAX_ITER=800 DONOR=submission/final_weights.pt XT_MIRROR_COEF=1.0 \
  sbatch --job-name=bg2_probe scripts/hpc/train_b0.sbatch 1
squeue -u $USER
```
**Check the log head for:**
- `ALL PASSED` (the unit tests run first);
- `warm start: leg std floored at 0.6`;
- `critic warm-up 50 it`;
- `env: XT_MIRROR_COEF=1.0`.

**Progress** (any time; it only reads files):
```bash
L=$(ls -t /scratch/data/interiit_ps1/ws_hs2/logs/bg2_probe_*.log | head -1)
grep -a "\[BG2\] wheel cap" $L                               # every cap promotion
python scripts/analyze_log.py "$L" --every 50 | tail -40     # BG2 table + warnings + verdict at it 800
```
**Probe passes if:**
- the verdict at iteration 800 says `PASS on the log criteria`. It checks all of:
  - cap ≥ 20 rad/s;
  - window sweep ≥ 0.4;
  - capped survival `w_surv` ≥ its bar `w_bar` (= rolling-lane survival − 0.05, floor 0.65; the push gate keeps survival at 0.65–0.80 by design, so there's no absolute 0.85);
  - rolling lane within 0.1 m/s of its iteration-50–150 baseline;
  - `dist_f` not backed off;
  - no `BG2 KILL` and no FALLING PAYS.
- **Then the deterministic, uncapped check on the last checkpoint** (CPU, xTerra's evaluator through our battery; 5 ms is enough here):
  ```bash
  RUN=$(ls -d logs/him_rsl_rl/mjlab/bg2/dhav1w/*bg2_probe_s1_* | tail -1); ls $RUN | sort -V | tail -1
  VMAX=3.3 DT=0.005 sbatch --job-name=bat_bg2probe scripts/hpc/eval_battery.sbatch $RUN/model_<N>.pt
  grep -a -E "gates:|FAILED|best sustained|dash" /scratch/data/interiit_ps1/ws_hs2/logs/bat_bg2probe_*.log
  ```
  It needs sustained speed ≥ 3.15 m/s (rolling kept) and a straight dash (drift ≤ 15 m over the 100 m).

**Kill early** (`scancel <jobid>`) on any `BG2 KILL` line:
- cap still 12 at iteration 600 with sweep < 0.2;
- rolling lane more than 0.1 m/s below its early baseline;
- knees down (leg-ground rate rising);
- sweep rising while vx stays at the wheels-only speed.

Then paste me the analyser output.

**If it passes:** continue the **same** run until the cap is off and the ladder is flat (`MAX_ITER` = iterations to add):
```bash
RUN=$(ls -d logs/him_rsl_rl/mjlab/bg2/dhav1w/*bg2_probe_s1_* | tail -1); ls $RUN | sort -V | tail -1
STAGE=BG2 NUM_ENVS=4096 MAX_ITER=3000 RESUME_RUN=$(basename $RUN) RESUME_CKPT=model_<N>.pt XT_MIRROR_COEF=1.0 \
  sbatch --job-name=bg2_full scripts/hpc/train_b0.sbatch 1
```
The resume restores the cap step, the rolling-keep lane and the ladder, along with the optimizer and the iteration counter. The log prints `restored speed-curriculum state` with the `_xt_cap_*` keys.

## Step 5: G2 probe (GPU, about 1 h per seed)
Use the best passing B1 checkpoint as the donor:
```bash
DONOR=$RUN/model_<best>.pt
STAGE=G2 NUM_ENVS=4096 MAX_ITER=800 DONOR=$DONOR sbatch --job-name=g2_probe_s1 scripts/hpc/train_b0.sbatch 1
# after it ends (or on the second GPU, only if you allow two jobs):
STAGE=G2 NUM_ENVS=4096 MAX_ITER=800 DONOR=$DONOR sbatch --job-name=g2_probe_s2 scripts/hpc/train_b0.sbatch 2
```
**Check the log for:**
- `warm start: leg std floored at 0.6`
- `critic warm-up 50 it`

Then the analyser, as in Step 2.

**G2 probe passes if:**
- `vx_hi` 90th percentile in the last climb **> 3.4**;
- `sweep` rises **together with** `vx_hi`;
- no collapse warnings;
- **no STROKE FARMING or LIFT WITHOUT SPEED.**

Then run the battery on its last checkpoint. **VMAX = the highest rung the ladder held** (the `cap` column), at the 3 timesteps:
- sustained **≥ 3.5 m/s** at some command, with 0 falls;
- the rolling band (1–3 m/s) within 5% of B1;
- every other gate passed.

**Kill rule:** LIFT WITHOUT SPEED, STROKE FARMING, or any collapse warning → stop and send me the analyser output. The next step is the diagnosis plan (G0/G1), then the teacher (Phase 3).

## Step 6: G2 full run (GPU, about 4 h)
Only if a G2 probe passed. Use the same donor and the better seed:
```bash
STAGE=G2 NUM_ENVS=4096 MAX_ITER=1500 DONOR=$DONOR sbatch --job-name=g2_full scripts/hpc/train_b0.sbatch <seed>
```
Then the battery as in Step 4, with `VMAX` = the highest command that holds. **The deploy speed is the highest VMAX at which every gate passes at all three timesteps.**

## Step 7: always bring results down **[laptop]**
```bash
rsync -avP "interiit_ps1@172.25.0.81:/scratch/data/interiit_ps1/ws_hs2/logs/*b1_*" "interiit_ps1@172.25.0.81:/scratch/data/interiit_ps1/ws_hs2/logs/*g2_*" ~/Desktop/code/xterra/hpc_results/b0/
rsync -avP --include='*/' --include='*b1_*/**' --include='*g2_*/**' --exclude='*' \
  interiit_ps1@172.25.0.81:/scratch/data/interiit_ps1/ws_hs2/xterra_high_speed_challenge/logs/ ~/Desktop/code/xterra/hpc_results/b0/run/
```
Then tell me. I'll add the run to `plan/results.md`.

## Step 8: export (only when you decide to submit)
**[laptop or login]**, on the chosen checkpoint, with the validated deploy speed:
```bash
python scripts/export_final.py <model_N.pt> --lin-vel-x-max <validated m/s>
python scripts/export_final.py --check submission/final.pt
scripts/eval_hs_dhav1w.sh submission/final.pt      # in a clean checkout of that exact commit
```
Commit `submission/` **together with** the code commit that trained it (README §1). Pushing and merging are yours.

## Real-run plan (Phase 5)
- **Same `final.pt` for both attempts.**
- **Attempt 1:** stick to about 3.1 m/s, the rolling band, to bank a clean run.
- **Attempt 2:** the validated top speed, only if G2 passed the full battery.

## Optional overrides (set them in front of `sbatch`, like `STAGE=`)
| Variable | Default | Use it when |
|---|---|---|
| `XT_MIRROR_COEF` | 0.5 | the symmetry loss fights learning (try 0.1), or the dash drifts a lot (try 1.0) |
| `XT_STD_CAP_LEG` / `XT_STD_CAP_WHEEL` | 0.8 / 1.0 | G2 shows leg std pinned at the cap with no sweep growth (try `XT_STD_CAP_LEG=1.0`) |
| `XT_CLIP_REWARD` | 0 | `neg` stays above 0.05 (set 1) |
| `LEG_STD` (G2 only) | 0.6 | the warm-started gait explores too little |
| `XT_CRITIC_WARMUP` (G2 only) | 50 | rarely; 0 disables |
| `XT_DIST_GATE` (B1 only) | 1 | push and COM ramps advance only while the fall share stays low; 0 restores the fixed clock of job 581379 |
| `XT_DIST_ADV` / `XT_DIST_RET` | 0.20 / 0.35 | the gate advances below the first fall share and backs off above the second; hold in between. Columns `push_N`, `dist_f`, `fall%` in the analyser |

Example: `XT_MIRROR_COEF=0.1 STAGE=B1 NUM_ENVS=4096 MAX_ITER=500 sbatch --job-name=b1_probe_m01 scripts/hpc/train_b0.sbatch 1`.
The run's own log prints the values in force (`B0Runner:` line; the mirror weight in `params/agent.yaml`).

## If something breaks
| Symptom | Do |
|---|---|
| `STOP: wrong xterra_loco` | the rsync went to the wrong folder; redo Step 0 |
| test_b0 `FAIL` | paste me the tail; no training |
| job pending for long (`squeue` shows PD) | the other GPU user; wait, or `sinfo -p dgx` |
| CUDA out of memory | rerun with `NUM_ENVS=6144` |
| an analyser warning | `scancel`, paste me the analyser output |
