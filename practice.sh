#!/usr/bin/env bash
# Practice driving any policy on our terrains with the FlySky transmitter (keyboard fallback).
# Engine: the team's Terrain.py viewer (terrain_tool/, copied unchanged from the ultimate_test branch).
#   ./practice.sh <policy.pt> [scene] [Terrain.py flags]
#   ./practice.sh ~/main/submission/final.pt                    # endless lane with the ramp tile (default)
#   ./practice.sh ~/main/submission/final.pt ramps              # ramp course 15/20/25 deg up and down
#   ./practice.sh my.pt myo_dense --gamma 0                     # nominal robot (Terrain.py default gamma is 1.0)
#   ./practice.sh my.pt dash_endless --keyboard                 # skip the transmitter
#   ENGINE=gym ./practice.sh my.pt ramps                        # the gym-quadruped viewer (examples/teleop.py)
# Steps: 1) transmitter check (rc/rc_check.py), 2) the viewer. If the check fails you can drive with the keyboard.
set -uo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n '2,11p' "$0"; exit 1; }
POLICY=$(realpath "$1"); shift
SCENE=dash_endless
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then SCENE=$1; shift; fi
for c in "${PY:-}" python3 python ~/.conda/envs/dhav/bin/python; do
  [ -n "$c" ] && "$c" -c "import mujoco, torch, yaml, serial" 2>/dev/null && { PY=$c; break; }
done
[ -n "${PY:-}" ] || { echo "No python with mujoco, torch, pyyaml, pyserial. Set PY=/path/to/python"; exit 1; }
[ -f "$POLICY" ] || { echo "policy not found: $POLICY"; exit 1; }
export PYTHONPATH="$PWD:$PWD/examples${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1
echo "python: $PY   policy: $POLICY   scene: $SCENE   engine: ${ENGINE:-terrain}"

# The simulator runs on ONE CPU core: battery power-saving (CPU capped at ~2 GHz) makes it run in slow motion.
PROFILE=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null || true)
AC=$(cat /sys/class/power_supply/A{C,DP}*/online 2>/dev/null | sort -r | head -1)
if [ "$PROFILE" = "low-power" ] || [ "${AC:-1}" = "0" ]; then
  CH=connected; [ "${AC:-1}" = "0" ] && CH="NOT connected"
  echo -e "\n\033[33m[!] Power: profile '${PROFILE:-?}', charger $CH. The CPU is throttled and the robot will"
  echo -e "    move in slow motion. Plug in the charger and run:  powerprofilesctl set performance\033[0m\n"
fi

RC=1; ARGS=()
for a in "$@"; do if [ "$a" = "--keyboard" ]; then RC=0; else ARGS+=("$a"); fi; done
if [ $RC = 1 ] && ! "$PY" rc/rc_check.py; then
  read -r -p $'\nTransmitter not ready. Drive with the KEYBOARD instead? [y/N] ' a
  [[ "$a" == [yY]* ]] || exit 1
  RC=0
fi
if [ "${ENGINE:-terrain}" = gym ]; then
  [ $RC = 1 ] || ARGS+=(--keyboard)
  exec "$PY" examples/teleop.py --policy "$POLICY" --scene "$SCENE" "${ARGS[@]}"
fi
[ $RC = 1 ] && ARGS+=(--rc)
exec "$PY" terrain_tool/scripts/teleop_scene.py --model "$POLICY" --scene "$SCENE" "${ARGS[@]}"
