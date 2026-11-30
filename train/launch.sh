#!/usr/bin/env bash
# Start (or resume) the end-to-end pipeline as a PERSISTENT systemd user service: it survives the terminal / app
# closing AND reboots (enabled at boot; user lingering must be on: `loginctl enable-linger $USER`), and resumes from
# logs/pipeline/state.json and the last checkpoint. Also installs the TensorBoard sync + server services.
#   train/launch.sh            install + start
#   touch logs/pipeline/STOP   clean stop after the current checkpoint (remove it before resuming)
#   systemctl --user stop xt-e2e   /   journalctl --user -u xt-e2e -f   /   python train/run_pipeline.py status
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$(command -v python)}"
U="$HOME/.config/systemd/user"; mkdir -p "$U" "$REPO/logs/pipeline"
unit() {  # name, description, ExecStart, extra
  cat > "$U/$1.service" <<UNIT
[Unit]
Description=$2

[Service]
WorkingDirectory=$REPO
Environment=PY=$PY
ExecStart=$3
Restart=on-failure
RestartSec=60
$4

[Install]
WantedBy=default.target
UNIT
}
unit xt-e2e "XTerra E2E training pipeline" "$PY $REPO/train/run_pipeline.py run" $'KillMode=control-group\nMemoryMax=56G'
unit xt-e2e-tbsync "XTerra E2E TensorBoard sync" "$PY $REPO/train/eval/tb_sync.py --loop 120" $'CPUWeight=20\nMemoryMax=4G'
unit xt-e2e-tb "XTerra E2E TensorBoard :6006" "$(dirname "$PY")/tensorboard --logdir $REPO/logs/tensorboard --host 0.0.0.0 --port 6006 --reload_interval 60" $'CPUWeight=20\nMemoryMax=4G'
systemctl --user daemon-reload
systemctl --user enable --now xt-e2e xt-e2e-tbsync xt-e2e-tb
echo "[launch] xt-e2e running (enabled at boot); follow: journalctl --user -u xt-e2e -f"
