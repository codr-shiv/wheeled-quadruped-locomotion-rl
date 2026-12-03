# fine_tune/: everything needed for the S4F reward-group fine-tune (copied 2026-12-01 from the clone)

**Source:** `/home/team8914/interiit/xterra_fine_tuning`, branch `fine_tuning`, local commits not pushed:
- `ad73873`: the branch brought to the scratch_run curriculum;
- `6c3f550`: everything that broke our rules removed;
- `cfee32c`: the S4F port.

Start with `docs/FINE_TUNE_STAGE.md`.

**Nothing here is wired into this repo yet.** S4V was training while it was copied, and a code change during a
stage needs an orchestrator restart. The code changes are in `s4f_port.patch`, to apply at a stage boundary on your
go.

| path | what |
|---|---|
| `docs/FINE_TUNE_STAGE.md` | the procedure: rules, groups, wiring, screen, scoring, order |
| `docs/FINE_TUNING_COMPAT.md` | why the old kit was not usable as written (blockers, silent conflicts) |
| `docs/old_plans/*.md` | the old plans (FINE_TUNING_PLAN, RUNBOOK, REWARD_TUNING_PLAN, PBT plan), each with a banner listing the rules that override it |
| `s4f_port.patch` | code + config + tests: `fine_tune` block and S4F stage in `configs/pipeline.yaml`, `apply_reward_scales` / `reward_partition` / S4F in `e2e_env_cfg.py`, `ft_accepts` in `run_pipeline.py`, `train/branches/ft/*`, `tests/test_fine_tune.py`, `tests/test_ft_score.py`, stage-list test updates |
| `scripts/` | copies of `train/branches/ft/`: `run_ft_screen.sh`, `round1.txt`, `ft_score.py` (the patch puts them in place) |
| `tests/` | copies of the two new test files (also in the patch) |
| `pbt_kit/` | PBT decision logic `pbt_core.py` (V3 floor fixed to REF − 0.1) + its test; design only, no runner |

## Applying the patch (user D6: once S4V's winner is chosen; orchestrator stopped; D7: no commit, no push)
```bash
git apply fine_tune/s4f_port.patch          # regenerated 2026-12-01 ~14:40 against this repo: applies cleanly
OMP_NUM_THREADS=1 $PY -m pytest -q tests/    # all must pass (the S4F identity test runs once S4V is frozen)
$PY train/run_pipeline.py plan               # S4F: warm S4V, anchor 0.1, cap 6.5
```
- **Contents of the patch:**
  - the `fine_tune` block with groups G1–G4 + G5 (turning, user D3), the D2 priority and acceptance thresholds;
  - the S4F stage (held); `total_iterations` + 1001;
  - `apply_reward_scales` / `reward_partition` in `e2e_env_cfg.py`;
  - `ft_accepts`;
  - the single-GPU screen runner and the scorer;
  - tests.
- **If the patch no longer applies** (other edits after 14:40), regenerate it from the clone. Never copy the clone's
  files over this repo's.
- **Log a `[decision]` line.**

## Running the screen (after S4V is frozen)
```bash
train/branches/ft/run_ft_screen.sh train/branches/ft/round1.txt   # 10 candidates, ONE training at a time (single GPU), ~3.5 h
$PY train/branches/ft/ft_score.py                                  # -> logs/branches/screens/ft_round1.md
```
- **Pick:** the winners (no veto, ≥ 2 scores better than CTRL by > 2 × noise, none worse) go to 288 runs.
- **Then:** write the chosen `fine_tune.scales` into the config, remove S4F's `hold`, and the pipeline trains S4F.
- **Std convergence (< 0.3)** comes after S4F, as the last step.
