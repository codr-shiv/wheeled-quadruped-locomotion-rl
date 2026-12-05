# discarded_files/ (not on the S0 -> s75 path; moved 2026-12-06, nothing deleted)

| folder | what it was |
|---|---|
| `r01m1_on_s70_export/` | the root `final.pt`, `deploy.yaml`, `submission/` until 2026-12-06: r01/m1 model_300, a robustness fine-tune of s70 (off the path since the rewind to s70 -> s75) |
| `sub_metA/`, `sub_metB/` | submission candidates from the std-reduction test on s75 (method A b3_m1000, method B b03_m1199); logs in `../discarded_logs/actionreduction_on_s75_20261205/` |
| `code/` | code listed in `../delete.md` (unused by `train/run_all.py`, `runners/`, the tests and the export), at its original path; plus `fine_tune/scripts/` (S4F-era screen scripts that depend on those launchers) and two systemd unit files of other worktrees |
