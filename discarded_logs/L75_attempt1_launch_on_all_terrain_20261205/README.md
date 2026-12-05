# L75 attempt 1 (2026-12-05 21:43-22:00), off the path

Launch lane on every terrain (share 0.35 of robots at rest, instant step vx ~ U(3, cap), no ACS / ramp), warm + KL
anchor 0.35 = E75_399, 400 it. Result: the 10 kg step-command creep got WORSE (deploy_audit rollout, 10 kg at the
base, instant step 4 / 5 / 6 / 7 m/s -> 1.33 / 1.03 / 0.92 / 0.87 m/s for the whole run; E75_399 4.41 / 3.96 / 5.61 /
5.72). Diagnosis (launch outcomes in the L75 env, scratch launch_diag.py): ~78 % of launches happened on box columns
(robots at rest are mostly stuck at obstacles), where creeping is the safe answer; flat launches were 1-3 %. The
blind policy cannot tell flat from boxes at rest, so it learned "at rest + big command -> creep" everywhere.
Fix in attempt 2: launch lane only on flat / random_rough + instant-step dash starts. Contents: the run, its console
logs, the partial L75_399 evaluation, the attempt-1 config.
