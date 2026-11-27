#!/usr/bin/env bash
# Run S training with auto-resume (keeps curriculum). Launch via systemd-run --user.
set -u
REPO=/home/robotics/xterra_high_speed_challenge; cd "$REPO"
unset XT_WARM_STD_SCALE XT_ENTROPY_COEF XT_GOV   # run B PPO settings (no run-G overrides)
export PY=/home/robotics/miniconda3/envs/dhav/bin/python TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed5 NUM_ENVS=4096 \
       MAX_ITER=3001 EXPERIMENT=mjlab/dhav1w/deploy FOREGROUND=1
ROOT=logs/him_rsl_rl/mjlab/deploy/dhav1w
LOG=outputs/runc/watchdog_v15.log
RUN_NAME=deploy_speed5_v15 scripts/train_hs_dhav1w.sh --warm_start submission/final_weights.pt >> outputs/runc/train_v15.log 2>&1
for k in 1 2 3 4 5; do
  D=$(ls -td $ROOT/*deploy_speed5_v15* 2>/dev/null | head -1)
  LAST=$(ls $D/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  [[ -z "$LAST" ]] && { echo "$(date) no checkpoint to resume; giving up" >> $LOG; exit 1; }
  (( LAST >= 3000 )) && { echo "$(date) finished at $LAST" >> $LOG; exit 0; }
  echo "$(date) crash: resume $k from $D model_$LAST" >> $LOG
  sleep 30
  RUN_NAME=deploy_speed5_v15_resume$k scripts/train_hs_dhav1w.sh --resume true --load_run "$(basename $D)" \
     --checkpoint model_$LAST.pt >> outputs/runc/train_v15.log 2>&1
done
