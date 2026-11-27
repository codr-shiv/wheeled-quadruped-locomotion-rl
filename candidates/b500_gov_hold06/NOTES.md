# Candidate: B 500 with governor hold 0.6 s (saved 2026-11-27, not submitted)

Same policy as `submission/` (run B iteration 500); only the IMU slow-down governor differs:
`--slowdown 3.0,0.6,1.5,1.5` (v_safe 3.0 m/s, hold 0.6 s, release 1.5 m/s^2, trigger 1.5 rad/s) instead of `3.0,1.0,1.5,1.5`.

Rebuild: `python scripts/export_deploy.py submission/final_weights.pt --out <dir> --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5`

Evidence (headless Terrain.py, gamma 1, seeds 200-223, 3 schedules x 24 seeds x 60 s):

| | current (hold 1.0) | this (hold 0.6) |
|---|---|---|
| falls / 72 | 7 | 2 |
| back to speed after a trip, full throttle (median) | 2.96 s | 2.46 s |
| time capped, full throttle | 41 % | 39 % |
| mean speed, full throttle | 3.51 m/s | 3.57 m/s |
| audit (governed export) | 276/307 | 276/307, no check differs |

Rejected in the same test: cap 3.5 m/s (6/72 falls with hold 0.6, 11/72 with hold 1.0).
Trip rate is unchanged (~7-8/min at full throttle); only the slowdown is shorter.

To submit: copy final.pt, final_nogov.pt, final_weights.pt, deploy.yaml, agent.yaml into submission/,
update MODEL_CARD.md, run `python scripts/export_final.py --check submission/final.pt`.

Visual check: `cd ~/xterra_ultimate_test && python scripts/Terrain.py --model <abs path>/candidates/b500_gov_hold06/final.pt --gamma 1.0`
