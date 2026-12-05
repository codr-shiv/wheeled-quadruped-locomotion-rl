# logs/

Only the training run S0 -> s75 lives here (every stage warm-starts from the previous stage's `selected/`
checkpoint). Anything else is in `../discarded_logs/`.

- `pipeline/<stage>/` (S0, S1, S2, S3, S4, S4S, S4T, S4V): per stage of `train/run_pipeline.py`: `stage_env.json`
  (every environment variable and the seed the stage ran with), `runs/<run>/` (`_rN` = resumed segments of the same
  stage, in order; `params/{env,agent,deploy}.yaml` resolved configs, TensorBoard events, `console.log.gz`),
  `selected/model_N.pt` (the checkpoint carried forward), `carried_ranges.json` (ADR ranges frozen for later stages),
  `gates/<N>/` (gate results), `selection/` (96-seed run-off).
- `pipeline/pipeline.log`, `pipeline/state.json`: the orchestrator's decisions, in order.
- `speed6/<stage>/` (s5a, s5p, s6, s7, s8, sx, sw1, sw2, s70, s75): `runs/<date>_branch_speed6_<stage>/` (TensorBoard
  events, `params/`), `train.log`, `selected/model_N.pt` (+ `params/`) = the checkpoint the next stage started from.
- `speed6/eval/<stage>_m<N>/`: the S4V evaluation gate of s6 m200, s7 m399, s8 m399, sx m399 (and S4V m3000).
- `tensorboard/curriculum/`: one continuous TensorBoard run, S0 iteration 0 -> s75 model_300, each stage cut at its
  selected checkpoint (`python train/branches/tb_sync_final.py` rebuilds it).
- `run_all.log`: `train/run_all.py`'s decisions.
- Raw training directories (`logs/him_rsl_rl/`, every checkpoint) stay local (git-ignored).

## Stage names and checksums

The stages after S4V were renamed on 2026-12-06, after training: A2 -> s5a, P -> s5p, stage1 -> s6, stage2 -> s7,
stage4 -> s8, X2 -> sx, wheel_m4 -> sw1, wheel_m5 -> sw2, hi7 -> s70, hi75 -> s75 (S0 ... S4V unchanged). The rename
changed folder names, run names, config file names and text files (logs, configs, docs) only.

The binary files were NOT modified: every `.pt` checkpoint and every TensorBoard `events.out.tfevents.*` file is
byte-identical to the file written during training. Their sha256 hashes are therefore the original training hashes,
and strings stored inside them (e.g. the run name or output path recorded at training time) still carry the old
names. Checkpoints carried from one stage to the next (`sha256sum logs/*/*/selected/model_*.pt`):

| stage | checkpoint | sha256 |
|---|---|---|
| S0 | `logs/pipeline/S0/selected/model_6000.pt` | `099b0bf77eac05ad3ce3fce04ab810ce4cb8bf76245405d68e6d7613e591d4d8` |
| S1 | `logs/pipeline/S1/selected/model_500.pt` | `7462e138c7c502594dddb0c102d9e347c9a43a634d0cc7f1ef9033542d037704` |
| S2 | `logs/pipeline/S2/selected/model_1500.pt` | `9fc2e14afb2ec7142b3ef2022061183bd49630eeaf1acb493747ea852d16fd9c` |
| S3 | `logs/pipeline/S3/selected/model_1500.pt` | `10b28bd12a09246a4274b3025a3f2a9502ee634ff25af3856dbb6761fcfc17f0` |
| S4 | `logs/pipeline/S4/selected/model_1500.pt` | `ff3164e1c632df6439a6f4e3b62de0d95033271696d7c1c611afcdcbfa32ebef` |
| S4S | `logs/pipeline/S4S/selected/model_1000.pt` | `dfccedfcbc8cd1c4b17c9de300195dd92f9229787922e28c106a5b450170e152` |
| S4T | `logs/pipeline/S4T/selected/model_1500.pt` | `f4f1d6bdceefa1075e6b94e9c2be5eade582dd61b7aa8011bb76ecc31b9a9e3c` |
| S4V | `logs/pipeline/S4V/selected/model_3000.pt` | `7c1cca3a75ba0c02b45aa6b061505633faa4a9c094424b254ae5e963a1381717` |
| s5a | `logs/speed6/s5a/selected/model_399.pt` | `c1271e167242fe436e70f8db7856767abbbd32d7a1d7bd7db33b1b014bd354ae` |
| s5p | `logs/speed6/s5p/selected/model_399.pt` | `b90704053d9bfeccedf62f48a2597c456a7adc0b36e96e3b44ea373dcb67218e` |
| s6 | `logs/speed6/s6/selected/model_200.pt` | `1aa91fa5b6f76adba84bd89cb607a227c5f57a583003fff593380df949ddaa6c` |
| s7 | `logs/speed6/s7/selected/model_399.pt` | `4a3a7be4fcd239cffe8de27e2a05d21e8166a07cbc658c2df6ebe1b4e8130dc2` |
| s8 | `logs/speed6/s8/selected/model_399.pt` | `122f90b3aac62d8b95f39df6c8505019a64d95c61be18357fbfb4af23b2cffb3` |
| sx | `logs/speed6/sx/selected/model_399.pt` | `47f9ff6c7cbf6a5545dbca1bb6217d5311360fd77a9926eab7f4d7b7676cdbd4` |
| sw1 | `logs/speed6/sw1/selected/model_300.pt` | `7302cef06cf7172df919c1ddbb0f845c283a7ab1defceda2cf5b8bb21bc9d451` |
| sw2 | `logs/speed6/sw2/selected/model_300.pt` | `dc47bc2f1c4c67b5fb3f479b4e20fe0a0cdb2a674049997b803959e2a37440eb` |
| s70 | `logs/speed6/s70/selected/model_299.pt` | `f9f0da2acf3ef82556d8aa2f2bc7f9d831075b08e2ca087c70c6391983aa6068` |
| s75 | `logs/speed6/s75/selected/model_300.pt` | `02f40d16d3cc564e8fdccd54ec0dd5d3ec5d514768eb94240a00205d32dda133` |
