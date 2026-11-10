# CLAUDE.md

Start with `CONTEXT.md`: it is the hand-over from earlier work (rules, user preferences, measured facts, branch map, traps). Then `RETRAINING_PLAYBOOK.md` for the lessons to apply when training from scratch.

## Non-negotiable rules

1. Never change the URDF/MJCF files or any physical constraint: masses, inertias, actuator limits and torque curves, PD gains, action scales, joint limits, wheel speed limits.
2. The actor takes 360-d (6 × 60-d frames, term-major, oldest first) and outputs 16-d (per leg FL, FR, RL, RR: hip, thigh, calf, wheel). Never change the dimensions or their order.
3. Submissions follow `README.md` section 1 exactly.
4. Git (`AGENTS.md`): commit only when asked; never push unless the user explicitly asks; identity `team-8914`; technical branch names; private repository only.

## Commands

```bash
PY=/home/robotics/miniconda3/envs/dhav/bin/python
NUM_ENVS=4096 scripts/train_hs_dhav1w.sh               # organisers' training script (default task on this branch)
scripts/eval_hs_dhav1w.sh <ckpt_or_final.pt>          # official evaluation
$PY scripts/eval_battery.py --policy <final.pt> --deploy-cfg <deploy.yaml> --vmax 7.0   # problem-statement battery
$PY scripts/robust_suite.py <policy.pt> <iteration> <tb_logdir>                        # drift, stop, launch, grass ...
$PY scripts/drift_check.py --policy <final.pt> --deploy-cfg <deploy.yaml>             # drift check (port it from test/heading_hold first)
PYTHONPATH=. $PY -m unittest tests.test_window_rnn tests.test_heading_hold -v          # unit tests (no pytest)
python scripts/export_final.py --check submission/final.pt
```
