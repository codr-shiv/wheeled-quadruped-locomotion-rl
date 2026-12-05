# Compilation of Failed Scenarios

- **Total Failed Scenarios:** `6 / 462`
- **Policy:** `/home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt`

## `CMD_05` — top speed flat (`Command tracking` | `P1`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml --scenarios CMD_05 --actuator-model xterra2026`
- **Failure Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.299m)`
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.36deg, vx_rmse=0.7957, lin_drift=0.0248
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.61` deg, min_h=`0.382` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [7.5, 0, 0]}`
  - Timeline (seed `0`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 4.44, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['ang_rate>=3.0']}]`
## `WRP_08` — top-speed cap behavior (`Deployment wrappers` | `P1`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml --scenarios WRP_08 --actuator-model xterra2026`
- **Failure Reason:** `s0:UNRECOVERABLE_INSTABILITY; low_lr_wheel_sep(0.297m)`
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=4.55deg, vx_rmse=2.2275, lin_drift=0.0162
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`4.62` deg, min_h=`0.3828` m, params=`{'terrain': 'flat', 'payload': [0.0, 0.0, 0.0, 0.0], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 9.8, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['ang_rate>=3.0']}]`
## `CMB_07` — 25deg ramp transition + sudden braking + 20ms delay (`Combined stress gauntlet` | `P0`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml --scenarios CMB_07 --actuator-model xterra2026`
- **Failure Reason:** `s0:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m); s1:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m); s2:UNRECOVERABLE_INSTABILITY; BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.318m)`
- **Summary:** seeds=3, falls=3/3 (CI [0.44,1.00]), pitch_pk=22.17deg, vx_rmse=1.0692, lin_drift=0.0349
  - Seed `0`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.19` deg, min_h=`0.3781` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `1`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.19` deg, min_h=`0.3781` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Seed `2`: fall_class=`UNRECOVERABLE`, t_fall=`None`, peak_tilt=`22.19` deg, min_h=`0.3781` m, params=`{'terrain': 'ramp:25:6:4:4', 'payload': [12.0, 0.07, 0.07, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 6.52, 'kind': 'braking', 'label': 'FAIL', 'detail': 'BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd)'}, {'t_s': 7.08, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['tilt>=22deg']}]`
  - Timeline (seed `1`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 6.52, 'kind': 'braking', 'label': 'FAIL', 'detail': 'BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd)'}, {'t_s': 7.08, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['tilt>=22deg']}]`
  - Timeline (seed `2`, `UNRECOVERABLE_INSTABILITY`): `[{'t_s': 6.52, 'kind': 'braking', 'label': 'FAIL', 'detail': 'BRAKING_RESIDUAL_VELOCITY(vx_end=0.50m/s, mean_last_0.5s=0.50m/s after 6.5s zero-cmd)'}, {'t_s': 7.08, 'kind': 'fall_detector', 'label': 'UNRECOVERABLE', 'detail': ['tilt>=22deg']}]`
## `HSS_03` — obstacle at max speed (`High-speed safety` | `P0`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml --scenarios HSS_03 --actuator-model xterra2026`
- **Failure Reason:** `s0:CRITICAL_SELF_COLLISION(x1: FL_hip_collision<->FL_calf_collision3 fn=420N); low_cross_leg_clear(-0.003m); low_lr_wheel_sep(0.326m)`
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), self_col[C=1,M=0,m=0,ep=1], pitch_pk=6.32deg, vx_rmse=3.3736, lin_drift=0.005
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`10.89` deg, min_h=`0.311` m, params=`{'terrain': 'obs_single:0.09:2.5:0.0:10.0', 'payload': [10.0, 0.0, 0.0, 0.14], 'slope': None, 'mu': None, 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `PROHIBITED_SELF_COLLISION`): `[{'t_s': 3.6885, 'kind': 'self_collision', 'label': 'CRITICAL', 'detail': 'FL_hip_collision<->FL_calf_collision3 419.52N'}]`
## `WFR_25` — 25deg downhill with low rear-wheel friction (0.20) (`Per-wheel friction stress` | `P0`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml --scenarios WFR_25 --actuator-model xterra2026`
- **Failure Reason:** `s0:FALL_CONFIRMED(hard_tilt>=70deg(75.6deg)@6.92s); low_cross_leg_clear(0.004m); low_lr_wheel_sep(0.220m)`
- **Summary:** seeds=1, falls=1/1 (CI [0.21,1.00]), pitch_pk=26.7deg, vx_rmse=1.0115, lin_drift=0.2604
  - Seed `0`: fall_class=`FALL_CONFIRMED`, t_fall=`6.92`, peak_tilt=`75.62` deg, min_h=`0.231` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': (0.85, 0.85, 0.2, 0.2), 'cmd_kind': 'ramp', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `HARD_SAFETY_FAIL`): `[{'t_s': 6.56, 'kind': 'fall_detector', 'label': 'FALL_CONFIRMED', 'detail': ['hard_tilt>=70deg(75.6deg)']}]`
## `WFR_26` — 25deg downhill braking with low friction (0.25) (`Per-wheel friction stress` | `P0`)
- **Exact CLI Reproduce:** `python train/eval/hw_readiness_eval.py --policy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/final.pt --deploy /home/team8914/interiit/xterra_final_submission/logs/hw_eval_20261205/hi75/deploy.yaml --scenarios WFR_26 --actuator-model xterra2026`
- **Failure Reason:** `s0:BRAKING_RESIDUAL_VELOCITY(vx_end=13.89m/s, mean_last_0.5s=13.38m/s after 5.0s zero-cmd); low_cross_leg_clear(0.007m); low_lr_wheel_sep(0.274m)`
- **Summary:** seeds=1, falls=0/1 (CI [0.00,0.79]), pitch_pk=19.92deg, vx_rmse=10.6638, lin_drift=0.4224
  - Seed `0`: fall_class=`NOMINAL`, t_fall=`None`, peak_tilt=`25.0` deg, min_h=`0.3107` m, params=`{'terrain': 'flat', 'payload': [10.0, 0.07, 0.07, 0.14], 'slope': [25.0, 180.0], 'mu': 0.25, 'cmd_kind': 'steps', 'cmd_ref': [0.0, 0.0, 0.0]}`
  - Timeline (seed `0`, `BRAKING_FAILURE`): `[{'t_s': 5.02, 'kind': 'braking', 'label': 'FAIL', 'detail': 'BRAKING_RESIDUAL_VELOCITY(vx_end=13.89m/s, mean_last_0.5s=13.38m/s after 5.0s zero-cmd)'}]`
