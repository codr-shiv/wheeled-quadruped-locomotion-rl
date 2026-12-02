#!/usr/bin/env bash
# Practice driving any policy on our terrains with the FlySky transmitter (keyboard fallback).
#   ./practice.sh <policy.pt> [scene] [extra teleop.py flags]
#   ./practice.sh policies/example/final.pt                    # endless lane (default)
#   ./practice.sh ~/main_final.pt ramps                        # ramp course
#   ./practice.sh my.pt myo_dense --gamma 0.5
#   ./practice.sh my.pt dash_endless --keyboard                # skip the transmitter
# Steps: 1) transmitter check (rc/rc_check.py), 2) the viewer (examples/teleop.py).
# If the check fails you can still drive with the keyboard.
set -uo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n '2,9p' "$0"; exit 1; }
POLICY=$(realpath "$1"); shift
SCENE=dash_endless
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then SCENE=$1; shift; fi
for c in "${PY:-}" python3 python ~/.conda/envs/dhav/bin/python; do
  [ -n "$c" ] && "$c" -c "import mujoco, torch, yaml, serial" 2>/dev/null && { PY=$c; break; }
done
[ -n "${PY:-}" ] || { echo "No python with mujoco, torch, pyyaml, pyserial. Set PY=/path/to/python"; exit 1; }
export PYTHONPATH="$PWD:$PWD/examples${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1
[ -f "$POLICY" ] || { echo "policy not found: $POLICY"; exit 1; }
echo "python: $PY   policy: $POLICY   scene: $SCENE"
if [[ " $* " != *" --keyboard "* ]]; then
  if ! "$PY" rc/rc_check.py; then
    read -r -p $'\nTransmitter not ready. Drive with the KEYBOARD instead? [y/N] ' a
    [[ "$a" == [yY]* ]] || exit 1
    set -- "$@" --keyboard
  fi
fi
exec "$PY" examples/teleop.py --policy "$POLICY" --scene "$SCENE" "$@"
