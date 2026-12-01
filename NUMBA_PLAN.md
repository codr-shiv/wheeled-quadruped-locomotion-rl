# Plan: Numba speed-ups on the latest `cg_implementation`

Goal: bring the three verified Numba kernels onto the newest `cg_implementation`, prove they still match
the PyTorch code on the GPU, measure the gain, then extend only where profiling says it pays.

**What exists today** (local clone `cg_latest/xterra_high_speed_challenge`, branch `cg_implementation` at
`cd904aa`, uncommitted; HPC copy `ws_cg2`):

| Kernel | File (new) | Hooked into | Measured on A100 (job 600753) |
|---|---|---|---|
| Self-collision gaps (70 per robot) | `xterra_loco/mjlab/tasks/velocity/mdp/_numba_gaps.py` | `cg_state._self_gaps` | about −0.58 s / iteration |
| `cg_state` geometry | `xterra_loco/mjlab/tasks/velocity/mdp/_numba_geom.py` | `cg_state.cg_state` (torch moved to `_geom_torch`) | no measurable gain |
| Layer A per-frame physics | `xterra_loco/mjlab/rl/_numba_layer_a.py` | `PhysicsWrapper.frame_features` (`cg_physics.py`) | about −0.27 s / iteration (learning) |
| Tests | `tests/test_numba_gaps.py` | — | 8/8 pass on CPU and A100 |

Total: **6.81 → 6.08 s per iteration (−10.7 %)**, 4,096 robots, `OMP_NUM_THREADS=1`, identical maths.
Switch: `XT_NUMBA=1` (default off). `final.pt` (TorchScript) always keeps the torch code.

---

## Phase 0 — Get the latest branch and see what changed (laptop, ~15 min)

1. Save the current patched clone so nothing is lost:
   ```bash
   cd ~/Desktop/code/xterra/cg_latest
   cp -r xterra_high_speed_challenge xterra_high_speed_challenge_numba_cd904aa
   ```
2. Update a clean copy of the branch (you run git):
   ```bash
   cd ~/Desktop/code/xterra/cg_latest/xterra_high_speed_challenge
   git stash push -u -m "numba + multi-gpu patches (cd904aa)"
   git pull                       # on cg_implementation
   git log --oneline -1           # note the new commit
   ```
3. Check whether the files we hook into changed since `cd904aa`:
   ```bash
   git diff --stat cd904aa HEAD -- \
     xterra_loco/mjlab/tasks/velocity/mdp/cg_state.py \
     xterra_loco/mjlab/rl/cg_physics.py \
     xterra_loco/mjlab/rl/cg_model.py \
     xterra_loco/mjlab/assets/dhav1w/measured_actuator.py \
     scripts/mjlab/train.py
   ```
   * **No changes** → Phase 1A (re-apply as is).
   * **Changes** → Phase 1B (re-derive the kernels from the new code).

## Phase 1A — Re-apply when the hooked files are unchanged (~10 min)

```bash
git stash pop          # restores the kernels, hooks and tests (resolve conflicts if git reports any)
```
Then go to Phase 2.

## Phase 1B — Re-apply when the hooked files changed (~1–3 h)

The kernels are copies of the torch formulas, so every formula change must be mirrored. For each file:

| If this changed | Check / update | Kernel |
|---|---|---|
| `cg_state._self_gaps`, capsule radii, `TRUNK_HALF` | pair list, order, radii | `_numba_gaps._SRC` |
| `cg_state.cg_state` geometry part, `WHEEL_PAIRS`, `support_margin`/`QUAD_ORDER` | outputs, order, formulas; keep `_geom_torch` = the new torch code | `_numba_geom._SRC`, `KEYS` |
| `PhysicsWrapper.frame_features`, `TERM_DIMS`, `DEFAULT_Q`, `ACTION_SCALE`, feature layout `F_*`, `HIP_CLIP` | every line of the frame stage; the 57-feature layout | `_numba_layer_a._SRC` |
| `measured_actuator.measured_torque_limit_t` (curve constants) | plateau / c0 / c1 / c2 / w0 | `measured_clip` in `_numba_layer_a._SRC` |
| `dc_motor_clip` | formula | `dc_clip` in `_numba_layer_a._SRC` |

Steps:
1. Copy the three kernel files and the test file from `..._numba_cd904aa` into the updated tree.
2. Re-add the three hooks by hand, exactly as in the saved copy:
   * `cg_state._self_gaps`: `fused = _numba_gaps.try_self_gaps(...)`; return it if not None.
   * `cg_state.cg_state`: move the geometry block into `_geom_torch(...)`; call
     `_numba_geom.try_geometry(...)` first, `_geom_torch` as fallback.
   * `cg_physics.PhysicsWrapper`: `@torch.jit.unused def _numba_frame_features`, called from
     `frame_features` under `if not torch.jit.is_scripting():`; add `from typing import Optional, Tuple`.
3. Update the kernel formulas for every change found in the table.

### Kernel-writing rules (learned on the HPC — keep them)
* Build the source with `exec` into a fresh namespace per target (CPU `numba.njit`, GPU
  `cuda.jit(device=True)`), so every helper is a module-level name (closures broke the CUDA compiler).
* Give **every** device helper an explicit signature (float64 maths, float32 arrays).
* **No Python builtins** inside kernels: no `max`, `min`, `abs`, two-argument `range`, `math.atan2`;
  use the `fmax/fmin/fabs/clamp/atan2_` helpers and one-argument `range` (job 600703: `max(a, b)`
  mis-typed on the HPC's mixed numba + numba-cuda install).
* Index with `cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`, not `cuda.grid(1)`.
* Always fall back to torch on any kernel error and print one `[numba]` line.

## Phase 2 — Verify locally (laptop, ~20 min, no GPU needed)

Numba lives outside your venv (scratch install, nothing system-wide):
```bash
N=/tmp/numba_lib; mkdir -p $N
~/Desktop/code/xterra/archive/experimental/venv/bin/python -m pip install --no-deps --target $N numba llvmlite numba-cuda
cd ~/Desktop/code/xterra/cg_latest/xterra_high_speed_challenge
PYTHONPATH=.:$N ~/Desktop/code/xterra/archive/experimental/venv/bin/python -m unittest tests.test_numba_gaps -v
```
Expected: all CPU tests `ok`, CUDA tests skipped (no GPU), TorchScript test `ok`.

GPU code path on the CPU (Numba's simulator; slow, catches indexing / namespace bugs):
```bash
NUMBA_ENABLE_CUDASIM=1 PYTHONPATH=.:$N ~/Desktop/code/xterra/archive/experimental/venv/bin/python -m unittest tests.test_numba_gaps -v
```
Also confirm the export still compiles: `python scripts/export_cg.py <some model_N.pt> --out /tmp/x`.

## Phase 3 — Verify and time on the HPC (~30 min incl. queue)

1. Laptop → HPC (new workspace if a job is using `ws_cg2`):
   ```bash
   rsync -av --exclude=.git --exclude=logs --exclude=analysis --exclude=outputs --exclude=videos --exclude=__pycache__ \
     ~/Desktop/code/xterra/cg_latest/xterra_high_speed_challenge iitj-hpc:/scratch/data/interiit_ps1/ws_cg2/
   ```
2. Numba is already in `ws_cg2/pylib` (numba 0.68.1, numba-cuda; not in the shared env).
3. Submit the existing check-and-time job: `sbatch jobs/numba_test.sbatch`. It
   * runs all tests on the A100 (stops before timing if any fails),
   * trains 20 iterations with `XT_NUMBA=0`, then with `XT_NUMBA=1` (4,096 robots, thread cap 1).
4. Read:
   ```bash
   J=$(ls -t logs/numba_test_*.log | head -1); JID=$(basename $J .log | grep -o '[0-9]*$')
   grep -E "^test_|^OK|FAILED" $J
   for n in 0 1; do grep -h "Collection / learning\|Iteration time" logs/numba_run_${n}_$JID.log | tail -6; done
   grep -h "\[numba\]" logs/numba_run_1_$JID.log      # must be empty
   ```
   Pass criteria: 8/8 tests `ok`; no `[numba]` fallback; `XT_NUMBA=1` faster than `=0` by ~0.6–0.8 s.

## Phase 4 — Use it in training

Add to the training job (and keep `OMP_NUM_THREADS=1`):
```bash
export XT_NUMBA=1 PYTHONPATH=$PYTHONPATH:/scratch/data/interiit_ps1/ws_cg2/pylib
```
Watch the first log lines for `[numba]` (a fallback); the run must behave like the torch run (same reward
curves within noise for the first few hundred iterations). On team8914 / other machines: install numba
into that machine's env (`pip install numba numba-cuda`), then the same `XT_NUMBA=1`.

## Phase 5 — Extend only where profiling says it pays (~1 h profiling, then per target)

Lesson from `_numba_geom`: converting code that is already batched over the 4 wheels gained nothing.
Convert only **loop-shaped** code (Python loops over legs / pairs / steps issuing tiny ops).

1. Profile 8 iterations on the HPC (`python -m cProfile -o prof.pstats scripts/mjlab/train.py ...
   --max_iterations 8`, then print the top 40 by cumulative and own time) — the `profile.sbatch` from
   earlier in this project does exactly this.
2. Rank candidates; expected order:

| Candidate | Where | Why it may pay |
|---|---|---|
| `CgPPO._phys_rollout` loop | `rl/cg_model.py` | 24 per-step slices, `bool(bad.any())` syncs, packing each learning phase |
| Layer A `window_stage` | `rl/cg_physics.py` | every step + learning precompute |
| Reward terms with Python loops over legs / pairs | `mdp/rewards.py`, `common_fix_rewards.py` | like `_self_gaps` was |
| Batched reward terms, observations, terminations, curriculum | various | expected ≈ 0 — skip unless the profile disagrees |

3. For each chosen target: torch function stays as reference → kernel in `_numba_*.py` with the rules
   above → CPU test + simulator test + HPC GPU test against the reference → time with `numba_test.sbatch`.
   Keep it only if it saves ≥ 0.1 s per iteration.

## Phase 6 — Commit (you, with the team identity)

* One commit with: the three kernel files, the hooks, `tests/test_numba_gaps.py`. Message: what, why,
  measured gain, `XT_NUMBA=1` switch, TorchScript unaffected. No AI attribution, no cluster paths.
* Optional: mention `numba`/`numba-cuda` as optional dependencies in `requirements.txt`
  (the code runs without them).

## Risks and how they are covered

| Risk | Mitigation |
|---|---|
| Kernel drifts from the torch formula after a future change | every kernel has a test against the torch reference; run it after each pull |
| HPC numba install differs (mixed numba + numba-cuda) | kernel-writing rules above; GPU tests on the A100 before any timing |
| Export breaks | `@torch.jit.unused` + `is_scripting()` guard; `test_torchscript_keeps_torch` |
| Silent fallback hides the speed-up | one `[numba]` line on fallback; grep for it in every run |
| Numerical differences | float64 kernels vs float32 torch: ≤ 1e-4 relative in all tests (3×3 force solve) |
