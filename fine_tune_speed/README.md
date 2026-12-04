# fine_tune_speed: the speed fine-tune (step 18 of `train/run_all.py`)

Plan: [docs/speed6/speedmaxnew.md](../docs/speed6/speedmaxnew.md) (written for wheel34 m400, branch `m400_finetuning`;
its code was never written there). Adapted 2026-12-04 (user):

- **Start (REF)** = the robustness fine-tune's winner (step 17, `logs/speed6/17_finetune/selected`), filled into
  `speedmaxnew.yaml` by `prepare_ref.py` (checkpoint, sha256, iteration, its own reward scales G1..G4).
- **Objective = speed**: F_speed at cmd 6.0 / 6.5 / 7.0 x 0 / 10 kg (70 % 10 kg) on 34 rad/s wheels, cap 7.0;
  robustness R only breaks speed ties (`pbt/speedmaxnew.py::rank_members`, `pbt/pbt_sm_new.py`).
- **Robustness floor**: every bound of `fine_tune/robustmaxnew.yaml` (falls <= 5/288, fresh, audit drop <= 3, critical
  audit checks incl. 250 N pushes, slopes, torque <= 26.5 N.m, self-contacts, 33 rad/s guard) vs REF.
- **Search space G1..G6**: G1..G4 as step 17; G5 = the thigh_drive slot, now `thigh_legs` (per-leg thigh speed, rear
  x2, base weight 1.5); G6 = `knee_wall` weight (calf speed past 0.9 x its wall, base 1.0).
- **Checkpoint per member**: the step-17 pre-check (push-test falls, then Terrain.py falls on 144 runs, then slow push
  recoveries, then speed), then the full battery; members continue from the checkpoint that was scored.

Layout: `pbt/` is a copy of `fine_tune/pbt/` (so a running robustness search, which hashes its own code, is never
touched), renamed `speedmaxnew.py`, `pbt_sm_new.py`, `eval_speedmaxnew.py`, `report_sm_new.py`, mode `speedmaxnew`.
`patches/01_thigh_legs_knee_wall.patch` adds `thigh_legs` / `knee_wall` to `xterra_loco` (speed6_terms, speed6_cfg,
e2e_env_cfg's fixed terms); `train/run_all.py` applies it only after step 17 finished. Base env:
`configs/branches/speed6_speedmaxnew.yaml` (= speed6_robusthope.yaml + thigh_legs + knee_wall, thigh_drive 0).

Run (after step 17 is collected; training needs the user's go):

```bash
python train/run_all.py --stop-after speedtune        # applies patch 01 + prepare_ref.py, then says "search not finished"
python fine_tune_speed/pbt/coordinator.py --config fine_tune_speed/speedmaxnew.yaml init
bash fine_tune_speed/launch_speedmaxnew.sh             # unit xt-speedmaxnew, live TensorBoard :6011
python fine_tune_speed/pbt/coordinator.py --config fine_tune_speed/speedmaxnew.yaml final
python train/run_all.py --stop-after speedtune        # records fine_tune_speed/lineage_speed.json, collects step 18
```
Seeds: training 2000 + member, fresh screens 4000 + 100 (r - 1), final 4600 / 4700 / 5700 (disjoint from step 17).
Tests: `tests/test_speedmaxnew.py`.
