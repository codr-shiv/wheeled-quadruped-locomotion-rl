# r75/ — step 18 r75: robustness without speed loss on s75_300 (a curriculum stage, not a PBT / CDCL fine-tune)

The fine-tune of this submission (user, 2026-12-06). Plan, measurements and decisions:
`docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md`; event log: `docs/handover/e2e_live/WHEEL34.md`.
The earlier PBT / CDCL fine-tune (robustmaxnew / speedmax, discarded 2026-12-05) is in `discarded_files/code/fine_tune/`.

| file | what |
|---|---|
| `r75.yaml` | stage config = `configs/branches/speed6_sw2.yaml` (s75's own env) + the r75 blocks at the end of `speed6:` |
| `eval_r75.py` | gate: battery (`train/branches/eval_actionreduction.py`) + +20 ms screen + hw-readiness subset + yaw-step + wheel-contact probes; `select` picks the checkpoint (step 18) or, with `--with-std`, the std-reduced one (step 19) |
| `eval/yaw_step_probe.py` | ordered 1 rad/s at 0 / 2 / 4 / 5.5 m/s, payload corners -> steady yaw ratio, overrun |
| `eval/wheel_contact_probe.py` | broad Terrain.py screen with a wheel-contact logger -> side / rim / tread contact -> fall rate |
| `tests/` | config = sw2 + blocks, lanes off by default, helpers, gate vetoes / choice, step-19 recipe |

What r75 changes (all off by default, so every earlier stage builds unchanged; code in the training package
`xterra_loco/mjlab/tasks/velocity/`, which every stage imports):

- E75's measured gains: exact +20 ms sensor delay on half the robots, extra self-clearance pairs, 3D pyramid slopes
  <= 25 deg (ported from branch e75_conv: `mdp/speed6_terms.py`, `config/dhav1w/speed6_cfg.py`,
  `mdp/deploy_terms.py`, `mdp/self_clearance.py`).
- Gap lane (stall / payload speed): on flat + random_rough, robots at rest or moving get an instant command
  min(7.5, v + U(1.5, 7.5)), exempt from ACS and the ramp (`Speed6VelocityCommand._speed_lanes`, `gap_command`).
- Downhill braking lane: facing downhill >= 5 deg at >= 2 m/s -> instant step to U(0, 1) m/s, p 0.5 per resample
  (`_downhill_brake`, `downhill_brake_mask`).
- Slippery wheels on inclines: 20 % of tilted robots get both rear wheels or one wheel at mu ~ U(0.2, tan theta)
  (`deploy_terms.tilt_gravity` low_mu_frac, `slippery_wheel_mask`).
- Edge-box lane (fast turns / diagonals on boxes) only for robots already moving >= 2 m/s, no at-rest random-yaw
  spawns on boxes (`edge_box_min_v`, `edge.box_yaw_p: 0`).

Run (step 18 of `train/run_all.py`, a CHAIN step): warm start + KL anchor 0.35 = s75_300 at every command, cap 7.5,
400 it, seed 42, w35 wheels -> `logs/speed6/r75/` (run, selected checkpoint, train.log, eval/).

```bash
python train/run_all.py --stop-after chain                    # trains / collects r75, rebuilds TensorBoard
python r75/eval_r75.py eval r75_399 logs/him_rsl_rl/mjlab/e2e/dhav1w/<run>/model_399.pt
python r75/eval_r75.py select --start s75_300 --cands r75_300 r75_399
OMP_NUM_THREADS=1 python -m pytest -q tests/ r75/tests/
```

Step 19 (`train/run_all.py` STD): method-A action-std reduction (conv2, beta 3.0, std -> 0.25 over 1000 it, 1200 it)
from r75's selected checkpoint in `r75/r75.yaml`, gated by `eval_r75.py select --with-std`.
