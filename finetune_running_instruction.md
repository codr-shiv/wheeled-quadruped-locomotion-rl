# Running the robustness fine-tune ("robusthope") on another GPU

The robustness fine-tune is step 18 of `train/run_all.py`: a population search (5 members per round, up to 6 rounds)
over reward-group scales, starting from **hi75_300** (step 17). Each member trains 500 PPO iterations on the GPU, then
is judged on the CPU. The main search runs on the team PC with `fine_tune/robustmaxnew.yaml`. A second GPU runs an
**independent** search with `fine_tune/robustmaxnew_gpu2.yaml`:

- **The same:** start model, reward groups, limits, pre-check and evaluation seeds. The two searches' results are
  directly comparable.
- **Different:** training seeds (3000+ instead of 1000+), decision seed, run names (`rm2_…`), folder
  (`logs/robustmaxnew2/`) and service name (`xt-robustmaxnew2`). The two searches explore different candidates and
  never overwrite each other.

Method details: `docs/speed6/robustmaxnew.md`; live notes: `docs/handover/e2e_live/WHEEL34.md`.

## 1. What the machine needs

| item | requirement |
|---|---|
| GPU | NVIDIA, CUDA, about 10 GB free (4096 parallel robots per training) |
| CPU / RAM | 12 evaluation workers plus 1 training, about 28 GB RAM. Never more than about 14 simulation workers in total (more froze a PC) |
| Software | conda env `dhav`: Python 3.12, mjlab 1.5.3, rsl_rl, torch with CUDA (`requirements.txt`), plus `nvidia-smi` and `systemd --user` (otherwise the launcher falls back to `nohup`) |
| Time | about 3 h per round; 6 rounds at most (about 18 h), usually fewer |

## 2. Get the code and the start model

```bash
git clone https://github.com/team-8914/xterra_high_speed_challenge.git
cd xterra_high_speed_challenge
git checkout final_submission && git pull
conda activate dhav
pip install -r requirements.txt            # first time only
```

The start model is in the repository: `logs/speed6/17_wheel_m5_hi75/selected/model_300.pt`. Check it and the
environment before anything trains:

```bash
sha256sum logs/speed6/17_wheel_m5_hi75/selected/model_300.pt
# expected: 02f40d16d3cc564e8fdccd54ec0dd5d3ec5d514768eb94240a00205d32dda133 (= ref.sha256 in the config)
OMP_NUM_THREADS=1 python -m pytest -q tests/      # all must pass
nvidia-smi                                         # the GPU you will use must be idle
```

Every script puts this repository first on the Python path, so an editable `xterra_loco` installed from another
checkout is not used.

## 3. Start the search

### A. On a different machine

```bash
python fine_tune/pbt/coordinator.py --config fine_tune/robustmaxnew_gpu2.yaml init   # once: creates logs/robustmaxnew2/hub
bash fine_tune/launch_robustmaxnew_gpu2.sh
```

### B. On a second GPU of the same machine as the main search

Pin it to the second GPU, give its live TensorBoard another port, and halve both searches' CPU load. Before `init`,
set `eval_workers: 6` in `fine_tune/robustmaxnew_gpu2.yaml`. The main search cannot be changed while it runs (see 6),
so start B only when the CPU has room, or accept that evaluations take longer.

```bash
python fine_tune/pbt/coordinator.py --config fine_tune/robustmaxnew_gpu2.yaml init
CUDA_VISIBLE_DEVICES=1 TB_PORT=6012 bash fine_tune/launch_robustmaxnew_gpu2.sh
```

The launcher starts the user service `xt-robustmaxnew2` (and `xt-robustmaxnew2-tb`). It first evaluates hi75 (about
20 min), then runs rounds. `PY=/path/to/dhav/bin/python` selects the interpreter if `python` on the PATH is not the
dhav env.

## 4. Watch it

```bash
systemctl --user status xt-robustmaxnew2
python fine_tune/pbt/coordinator.py --config fine_tune/robustmaxnew_gpu2.yaml status
tail -f logs/robustmaxnew2/hub/PBT_LOG.md          # every training, evaluation and round decision
cat logs/robustmaxnew2/hub/reports/round_01.md     # the round tables (falls, audit, speed up to 7.5, torque, scores)
```

Live training curves: TensorBoard at http://localhost:6009 (or the `TB_PORT` you chose).

## 5. Stop, resume, finish

- **Clean stop after the current round:** `touch logs/robustmaxnew2/hub/STOP`.
- **Immediate stop:**
  ```bash
  touch logs/robustmaxnew2/hub/NO_AUTORESUME && systemctl --user stop xt-robustmaxnew2
  ```
  The training segment in progress is archived and repeated on resume.
- **Resume** (after a crash or reboot, or after removing `STOP` / `STOPPED` / `NO_AUTORESUME`):
  `python fine_tune/pbt/resume.py --config fine_tune/robustmaxnew_gpu2.yaml`.
- **The search ends by itself:**
  - after round 6;
  - when a round with accepted members brings no gain;
  - when every member is rejected in two rounds **and** the rejected members stopped improving.

  Then run the acceptance step, which re-tests each round's best and hi75 on never-used seeds:
  ```bash
  python fine_tune/pbt/coordinator.py --config fine_tune/robustmaxnew_gpu2.yaml final
  cat logs/robustmaxnew2/hub/final/decision.json
  ```
- **Bring the results back** to the team PC for comparison with the main search: copy
  `logs/robustmaxnew2/hub/` and `logs/him_rsl_rl/mjlab/robustmaxnew2/` to the same paths in the team checkout. The
  hub holds every member's checkpoint, metrics and lineage. Do not commit `logs/` folders other than the ones the
  team adds.

## 6. Rules

- **Never edit files that a running search hashes:** `fine_tune/pbt/*.py`, its config,
  `configs/branches/speed6_robusthope.yaml`, `configs/pipeline.yaml`, the speed6 / e2e environment files,
  `anchored_ppo.py` and the probes. Every member checks the hash and the search stops on a mismatch. Change things
  only between rounds; `fine_tune/ops/resume_after_round.py` shows how.
- **Wheels:** the 33-35 rad/s wheels (35 rad/s actual, `dhav1w_constants.py`) are the only plant; do not set
  `XT_WHEEL_ERA`.
- **Keep the settings:** cap 7.5 and the 26.5 N·m sustained-torque limit, as in the config.
- **CPU load:** at most about 14 simulation workers on one machine, counting both searches.
