# scripts/dev: our own copies, for viewing only

`sim2sim_dr.py` and `_scene_load.py` are our extended copies of xTerra's
`scripts/sim2sim_mujoco_dhav1w.py` and `scripts/_scene_load.py`. They add raw
LSTM checkpoints, keyboard control, wheel friction and payload COM offsets.

`scripts/view_best.sh` uses these. The official files in `scripts/` stay
identical to `main`, so nothing here affects the submission or xTerra's evaluator.
