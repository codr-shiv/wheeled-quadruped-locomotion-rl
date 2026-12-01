#!/usr/bin/env bash
# THE single entry point of the curriculum-v2 run (docs/RUN_GUIDE.md): preflight checks, then the whole pipeline
# (S0 -> S1 -> S2 -> S3 -> S4 -> S5 -> S7 -> final) as a PERSISTENT systemd user service. It survives the terminal / app
# closing and reboots (enabled at boot; needs `loginctl enable-linger $USER`) and resumes from logs/pipeline/state.json
# and the last checkpoint. Also installs the TensorBoard sync + server services (:6006).
#
#   train/launch.sh                 preflight (env, GPU, evaluator, full test suite, plan) + install + start
#   train/launch.sh --check-only    preflight only, start nothing
#   train/launch.sh --skip-tests    skip the test suite (only for a resume after a reboot / crash)
#   touch logs/pipeline/STOP        clean stop at the next poll (remove it before starting again)
#   systemctl --user status xt-e2e  /  journalctl --user -u xt-e2e -f  /  $PY train/run_pipeline.py status
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_ONLY=0; SKIP_TESTS=0
for a in "$@"; do
  case "$a" in
    --check-only) CHECK_ONLY=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
if [ -z "${PY:-}" ]; then
  for c in "$HOME/miniconda3/envs/dhav/bin/python" "$HOME/anaconda3/envs/dhav/bin/python" "$(command -v python || true)"; do
    if [ -n "$c" ] && [ -x "$c" ]; then PY="$c"; break; fi
  done
fi
cd "$REPO"
say() { echo "[launch] $*"; }
fail() { echo "[launch] FAIL: $*" >&2; exit 1; }

say "repo $REPO, branch $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?'), commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
say "python $PY"
[ -f configs/pipeline.yaml ] || fail "configs/pipeline.yaml missing"
[ -f third_party/xterra_ultimate_test/scripts/Terrain.py ] || fail "vendored evaluator third_party/xterra_ultimate_test missing"
[ -e logs/pipeline/STOP ] && fail "logs/pipeline/STOP exists: remove it to start / resume (rm logs/pipeline/STOP)"

"$PY" - <<'EOF' || fail "python environment incomplete (see docs/RUN_GUIDE.md section 1)"
import mjlab, rsl_rl, torch, yaml  # noqa: F401
from importlib.metadata import version
print(f"[launch] mjlab {version('mjlab')}, rsl-rl-lib {version('rsl-rl-lib')}, torch {torch.__version__}, "
      f"CUDA {'yes: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO'}")
assert torch.cuda.is_available(), "no CUDA device"
EOF

if command -v nvidia-smi >/dev/null; then
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  say "GPU free memory ${free} MiB (4096 envs need ~9-10 GB with the LSTM)"
  [ "$free" -ge 10000 ] || say "WARNING: under 10 GB free; another job is on the GPU (never stop someone else's job)"
fi
cores=$(nproc); workers=$("$PY" -c "import yaml;print(yaml.safe_load(open('configs/pipeline.yaml'))['gates']['workers'])")
say "CPU cores ${cores}, gate workers ${workers} (rule: <= cores - 4 and never more than 10)"
if [ "$workers" -gt 10 ] || [ "$workers" -gt $((cores - 4)) ]; then
  fail "gates.workers=${workers} too high for this PC: lower it in configs/pipeline.yaml"
fi

if [ "$SKIP_TESTS" = 0 ]; then
  say "test suite (OMP_NUM_THREADS=1 pytest -q tests/) ..."
  OMP_NUM_THREADS=1 "$PY" -m pytest -q tests/ -p no:cacheprovider || fail "tests failed: nothing launched"
fi
"$PY" train/run_pipeline.py plan | tail -n 4
if loginctl show-user "$USER" 2>/dev/null | grep -q '^Linger=yes'; then
  say "user lingering on (the run survives logout / reboot)"
else
  say "WARNING: user lingering is off: run  loginctl enable-linger $USER  so the service survives logout / reboot"
fi
if [ "$CHECK_ONLY" = 1 ]; then say "preflight OK (--check-only: nothing started)"; exit 0; fi

U="$HOME/.config/systemd/user"; mkdir -p "$U" "$REPO/logs/pipeline"
unit() {  # name, description, ExecStart, extra
  cat > "$U/$1.service" <<UNIT
[Unit]
Description=$2

[Service]
WorkingDirectory=$REPO
Environment=PY=$PY
Environment=OMP_NUM_THREADS=8
# every subprocess imports THIS checkout's xterra_loco (the editable pip install may point at another folder)
Environment=PYTHONPATH=$REPO
ExecStart=$3
Restart=on-failure
RestartSec=60
$4

[Install]
WantedBy=default.target
UNIT
}
unit xt-e2e "XTerra curriculum-v2 training pipeline" "$PY $REPO/train/run_pipeline.py run" $'KillMode=control-group\nMemoryMax=56G'
unit xt-e2e-tbsync "XTerra E2E TensorBoard sync" "$PY $REPO/train/eval/tb_sync.py --loop 120" $'CPUWeight=20\nMemoryMax=4G'
unit xt-e2e-tb "XTerra E2E TensorBoard :6006" "$(dirname "$PY")/tensorboard --logdir $REPO/logs/tensorboard --host 0.0.0.0 --port 6006 --reload_interval 60" $'CPUWeight=20\nMemoryMax=4G'
systemctl --user daemon-reload
systemctl --user enable --now xt-e2e xt-e2e-tbsync xt-e2e-tb
say "xt-e2e running (enabled at boot); follow: journalctl --user -u xt-e2e -f   or   tail -f logs/pipeline/pipeline.log"
