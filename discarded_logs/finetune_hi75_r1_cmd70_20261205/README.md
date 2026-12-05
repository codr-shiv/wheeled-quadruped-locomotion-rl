# Discarded 2026-12-05 ~03:00: robusthope fine-tune on hi75, round 1 judged with speed / torque checks only up to cmd 7.0

User: restart from round 1 with checks up to cmd 7.5 (the policy trains to 7.5). Kept for reference:
- hub/: REF hi75_300 (38/288 screen, 30/288 fresh, torque 27.90 N*m), round 1: m0 (13 + 18 falls), m1 (14 + 5 falls,
  too slow), m2 trained, m3 interrupted while training.
- check_7p5/: report-only speed probes at cmd 7.0 / 7.5 for hi75, m0, m1.
- member_runs/: the members' raw training runs.
