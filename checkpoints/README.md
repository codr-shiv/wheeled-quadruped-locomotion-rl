# checkpoints/ — every exported policy for evaluation on another PC (2026-12-06)

Each folder = a drop-in export: `final.pt` (TorchScript, wrapper chain inside) + `deploy.yaml` beside it (Terrain.py /
deploy_audit read it from the same folder), `agent.yaml`, `final_weights.pt`, `params/`. Copies only; the originals stay in
logs/ and discarded_files/.

Export flags (all except sub_met*): `scripts/export_deploy.py <ckpt> --vx-max 7.5 --lat-acc 2.943 --heading-hold 2.0
--wheel-lock --lock-cmd-eps 0.05 --lock-w-eps 8.0 --lock-brake-k 0.0`.

| folder | source checkpoint | action std | final.pt sha256 (12) |
|---|---|---|---|
| r75_100 | step 18 r75 run 2026-12-06_02-48-33, model_100 | ~1.9 | 4b015d88d9fb |
| r75_200 | step 18 r75 run 2026-12-06_02-48-33, model_200 | ~1.9 | 71feaaba4932 |
| r75_300 | step 18 r75 run 2026-12-06_02-48-33, model_300 | ~1.9 | 5048f7095f14 |
| r75_399 | step 18 r75 run 2026-12-06_02-48-33, model_399 | ~1.9 | 594b242cb38a |
| s75_300 | step 17 s75 model_300 (sha 02f40d16), r75 gate reference | 1.87 | 004603519ac3 |
| sub_metA_s75_stdA | s75_300 + std reduction method A (b3_m1000) | 0.25 | 4fe26bf1fd48 |
| sub_metB_s75_stdB | s75_300 + std reduction method B (b03_m1199) | 0.25 | ee33f24d472b |

r75_399 = provisional step-18 pick (gate running: logs/speed6/r75/eval/). Not std-reduced: r75_* and s75_300 have std ~1.9
(organisers require < 0.3; step 19 does that).

Example (other PC, repo checked out, `conda activate dhav`):
```bash
XT_EVAL_WHEEL_WMAX=34 XT_ACT_LAW=xterra2026 python train/eval/terrain_broad.py --models checkpoints/r75_399/final.pt \
    --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 --workers 8 --out broad.json
python r75/eval_r75.py eval <tag> <raw model_N.pt>   # full gate (needs the raw checkpoint; uses logs/speed6/r75/eval/)
python scripts/deploy_audit.py --policy checkpoints/r75_399/final.pt --actuator-model xterra2026 --out audit/
```
