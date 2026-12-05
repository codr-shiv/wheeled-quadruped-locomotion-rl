# discarded/

Code taken off the training path, kept for the record (not imported by anything on the path; its tests are not run by
`pytest tests/`).

- `finetune_after_hi75_20261205/` (user 2026-12-05: "discard everything after hi75 but don't delete it"): the
  robustness fine-tune ("robustmaxnew" / "robusthope") PBT suite as it ran on hi7 (2026-12-04) and hi75 (2026-12-05),
  with the limit change applied after round 3 (`fine_tune/ops/limits_r3.patch`, `boundary_limits_r3.py`), its tests,
  `configs/branches/speed6_robusthope.yaml`, `train/branches/select_std.py` (std-step checkpoint choice),
  `finetune_running_instruction.md` and the method docs. Paths inside mirror the repository root.
  Logs: `logs/_discarded/finetune_20261204/` (hi7 search, r01/m1 = the root final.pt), `finetune_hi75_r1_cmd70_20261205/`,
  `finetune_hi75_20261205/` (hi75 search: 3 rounds, no winner; organiser-evaluator comparison).
