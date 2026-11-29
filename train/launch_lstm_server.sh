#!/usr/bin/env bash
# Start (or resume) one LSTM pipeline run on the 2 x L40S server as PERSISTENT systemd user services
# (survive logout and reboot; resume from logs/pipeline/state.json + the last checkpoint).
#
#   train/launch_lstm_server.sh A     # run A: GPU 0, seed 42, configs/pipeline_lstm_a.yaml, TensorBoard :6006
#   train/launch_lstm_server.sh B     # run B: GPU 1, seed 43, configs/pipeline_lstm_b.yaml, TensorBoard :6007
#   train/launch_lstm_server.sh ONE   # a single run using both halves of the CPU budget: GPU 0, configs/pipeline_lstm.yaml
#
# Run A and run B from TWO SEPARATE CLONES (e.g. ~/xt_lstm_A and ~/xt_lstm_B): each clone keeps its own
# logs/pipeline, final.pt and STOP file. Needs: conda env active (or PY=...), XT_ULTIMATE_TEST exported,
# `loginctl enable-linger $USER` once.
set -euo pipefail
RUN="${1:?usage: $0 A|B|ONE}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$(command -v python)}"
: "${XT_ULTIMATE_TEST:?export XT_ULTIMATE_TEST=/path/to/xterra_ultimate_test first}"
case "$RUN" in
  A)   GPU=0; CFG=configs/pipeline_lstm_a.yaml; PORT=6006; U=xt-lstm-a ;;
  B)   GPU=1; CFG=configs/pipeline_lstm_b.yaml; PORT=6007; U=xt-lstm-b ;;
  ONE) GPU=0; CFG=configs/pipeline_lstm.yaml;   PORT=6006; U=xt-lstm ;;
  *) echo "usage: $0 A|B|ONE" >&2; exit 2 ;;
esac
[[ -d "$XT_ULTIMATE_TEST/scripts" ]] || { echo "XT_ULTIMATE_TEST=$XT_ULTIMATE_TEST has no scripts/ (Terrain.py repo)" >&2; exit 2; }
mkdir -p "$REPO/logs/pipeline" "$HOME/.config/systemd/user"
D="$HOME/.config/systemd/user"
unit() {  # name, description, ExecStart, extra lines
  cat > "$D/$1.service" <<UNIT
[Unit]
Description=$2

[Service]
WorkingDirectory=$REPO
Environment=PY=$PY
Environment=XT_E2E_CONFIG=$REPO/$CFG
Environment=XT_ULTIMATE_TEST=$XT_ULTIMATE_TEST
Environment=CUDA_VISIBLE_DEVICES=$GPU
Environment=PYTHONPATH=$REPO
ExecStart=$3
Restart=on-failure
RestartSec=60
$4

[Install]
WantedBy=default.target
UNIT
}
unit "$U" "XTerra LSTM pipeline run $RUN (GPU $GPU, $CFG)" "$PY $REPO/train/run_pipeline.py run" $'KillMode=control-group\nMemoryMax=96G'
unit "$U-tbsync" "XTerra LSTM run $RUN TensorBoard sync" "$PY $REPO/train/eval/tb_sync.py --loop 120" $'CPUWeight=20\nMemoryMax=4G'
unit "$U-tb" "XTerra LSTM run $RUN TensorBoard :$PORT" "$(dirname "$PY")/tensorboard --logdir $REPO/logs/tensorboard --host 0.0.0.0 --port $PORT --reload_interval 60" $'CPUWeight=20\nMemoryMax=4G'
systemctl --user daemon-reload
systemctl --user enable --now "$U" "$U-tbsync" "$U-tb"
echo "[launch] run $RUN: unit $U on GPU $GPU with $CFG (enabled at boot)"
echo "         follow: journalctl --user -u $U -f   |   tail -f $REPO/logs/pipeline/pipeline.log   |   TensorBoard :$PORT"
echo "         stop:   touch $REPO/logs/pipeline/STOP   (remove it, then rerun this script to resume)"
