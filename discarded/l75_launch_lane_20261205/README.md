# L75 launch lane (2026-12-05), dropped by the user

Goal: remove E75_399's 3-6 s hesitation after an instant 0 -> 4-7 m/s step command with 10 kg (it creeps at ~1.3 m/s,
then accelerates fully; organiser evaluator 10 kg cell at cmd 5.0: 3.64 m/s vs S75_300 5.42). Attempt 1 (launch lane
on every terrain) made it a permanent stall (~1 m/s); see discarded_logs/L75_attempt1_launch_on_all_terrain_20261205/
README.md for the diagnosis (launches happened mostly on box columns, where creeping is the safe answer). The user
dropped the stage (E75_399 does not stall; C75 builds on E75_399).

Moved here: configs/L75.yaml (E75.yaml + speed6.launch), train/eval_l75.py (selection vs E75_399), tests/
test_launch_stage.py and test_l75_select.py. The launch-lane code itself stays in xterra_loco (speed6_terms.py:
Speed6VelocityCommand launch_* fields, _speed_lanes / _acs_clip / _resample_command, launch_log; speed6_cfg.py
`speed6.launch`): inert unless a config has `speed6: {launch: {enabled: true}}` (no config on the path does).
