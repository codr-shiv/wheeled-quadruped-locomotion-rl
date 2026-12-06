# Compilation of Failed Scenarios

- **Total Failed Scenarios:** `5 / 48`
- **Policy:** `/home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt`

## `CMD_05` — top speed flat (`Command tracking` | `P1`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/deploy.yaml --scenarios CMD_05 --actuator-model xterra2026`
- **Failure Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.292m)`
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.41deg, vx_rmse=0.4852, lin_drift=0.0071
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.47` deg, min_h=`0.387` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.0, 0, 0]}`
  - Timeline (seed `0`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 4.2, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['ang_rate>=3.0']}]`
## `WRP_08` — top-speed cap behavior (`Deployment wrappers` | `P1`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/deploy.yaml --scenarios WRP_08 --actuator-model xterra2026`
- **Failure Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.288m)`
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.28deg, vx_rmse=2.2869, lin_drift=0.0043
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.35` deg, min_h=`0.3865` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 5.0, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['ang_rate>=3.0']}]`
## `HRD_08` — 25-deg ramp uphill+braking stop (12 kg corner CG) (`Hard gauntlet / XTerra judging` | `P1`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/deploy.yaml --scenarios HRD_08 --actuator-model xterra2026`
- **Failure Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=0.51m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd); low_lr_wheel_sep(0.326m)`
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=21.56deg, vx_rmse=0.6568, lin_drift=0.0217
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`21.56` deg, min_h=`0.3765` m, params=`{'terrain': 'ramp:25:8:6:6', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `BRAKING_FAILURE`): `[{'t_s': 6.52, 'kind': 'braking', 'label': 'FAIL', 'detail': 'BRAKING_RESIDUAL_VELOCITY(vx_end=0.51m/s, mean_last_0.5s=0.50m/s after 5.5s zero-cmd)'}]`
## `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | `P0`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/deploy.yaml --scenarios WFR_25 --actuator-model xterra2026`
- **Failure Reason:** `s0:FALL_CONFIRMED(trunk_critical_impact@8.46s); CRITICAL_SELF_COLLISION(x6: trunk_front_left_collision<->FL_thigh_collision1 fn=9580N); low_cross_leg_clear(-0.021m); low_lr_wheel_sep(0.221m)`
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), self_col[C=6,M=0,m=0,ep=6], pitch_pk=24.65deg, vx_rmse=2.103, lin_drift=0.9386
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`8.46`, peak_tilt=`35.96` deg, min_h=`0.2102` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `HARD_SAFETY_FAIL`): `[{'t_s': 8.16, 'kind': 'fall_detector', 'label': 'FALL_CONFIRMED', 'detail': ['trunk_critical_impact']}, {'t_s': 8.411, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'trunk_front_left_collision<->FL_thigh_collision1 9579.57N'}, {'t_s': 8.423, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'FL_thigh_collision1<->RL_calf_collision3 813.66N'}, {'t_s': 8.4235, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'FL_thigh_collision2<->RL_calf_collision3 580.85N'}, {'t_s': 8.4245, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'FL_thigh_collision2<->RL_calf_collision2 177.95N'}, {'t_s': 8.4265, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'FL_thigh_collision1<->RL_calf_collision2 650.5N'}, {'t_s': 8.4265, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'FL_wheel_collision<->RL_wheel_collision 1233.73N'}]`
## `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | `P0`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/finetune/FT2/eval/FT2b_399/export/deploy.yaml --scenarios WFR_26 --actuator-model xterra2026`
- **Failure Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=17.20m/s, mean_last_0.5s=17.26m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.308m)`
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=24.39deg, vx_rmse=11.9448, lin_drift=0.096
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.2666` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `BRAKING_FAILURE`): `[{'t_s': 5.02, 'kind': 'braking', 'label': 'FAIL', 'detail': 'BRAKING_RESIDUAL_VELOCITY(vx_end=17.20m/s, mean_last_0.5s=17.26m/s after 5.0s zero-cmd)'}]`
