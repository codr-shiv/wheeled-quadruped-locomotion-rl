#!/usr/bin/env bash
# Records the 4 clips of the main-branch submission (official XTerra leg curve), then a reel and INDEX.md.
#   bash make_videos.sh
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=../gym-quadruped:../gym-quadruped/examples MUJOCO_GL=egl
PY=~/.conda/envs/dhav/bin/python
mkdir -p clips logs
rec() { local name=$1; shift; $PY record_gq.py "$@" --out "clips/$name.mp4" > "logs/$name.log" 2>&1 && echo "done $name" || echo "FAILED $name (logs/$name.log)"; }
rec 1_flat_straight      --scene flat          --schedule straight --vx 5.5 --duration 18 &
rec 2_obstacles_straight --scene myo_dense --schedule straight --vx 5.5 --duration 20 --stop-x 54 &
rec 3_flat_mixed         --scene flat          --schedule mixed &
rec 4_obstacles_mixed    --scene myo_dense --schedule mixed --spawn-x 5 --spawn-y -3.5 &
wait
rm -f clips/smoke.*
ls "$PWD"/clips/[1-4]_*.mp4 | sed "s|^|file '|; s|$|'|" > logs/concat.txt
ffmpeg -v error -y -f concat -safe 0 -i logs/concat.txt -c copy reel.mp4 && echo "reel.mp4 written"
$PY - <<'PY' > INDEX.md
import json, glob
print("# Videos of the main-branch submission (official XTerra leg curve)\n")
for f in sorted(glob.glob("clips/[1-4]_*.json")):
    r = json.load(open(f))
    print(f"## {r['video']}\nscene `{r['scene']}`, schedule `{r['schedule']}`: **{'FELL' if r['fell'] else 'OK'}** ({r['end']}), "
          f"{r['t']} s, {r['dist_x']} m along x, mean vx after 2 s {r['vx_after_2s']} m/s\n")
    print("| segment | command vx vy wz | measured vx vy wz (mean, after 1 s) |\n|---|---|---|")
    for s in r["segments"]:
        print(f"| {s['segment']} | {s['cmd']} | {s['mean']} |")
    print()
print(f"policy sha256 `{r['policy_sha256']}`")
PY
cat INDEX.md
