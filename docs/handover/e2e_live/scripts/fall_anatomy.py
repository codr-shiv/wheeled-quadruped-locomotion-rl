"""Fall anatomy of Terrain.py gate runs (terrain.json from train/eval/terrain_headless.py).

Usage:
  python fall_anatomy.py <terrain.json> [...]      # one or more files
  python fall_anatomy.py --all                     # every gate of logs/pipeline/S*/gates/*

Per file: falls, speed 1 s before the fall, how it went down (pitch forward/back, roll, low height or trunk), max
|yaw rate| in the last second, falls preceded by a trip. Then the trip -> fall conversion by speed at the trip,
pooled per stage. tail columns: t, x, y, z, v_fwd, yaw, roll, pitch, wx, wy, wz, cap (terrain_headless.py line ~90).
"""
import glob
import json
import math
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def anatomy(rows):
    F = [x for x in rows if x["fell"] and x["tail"]]
    v1, wz, trip = [], [], 0
    kinds = {"pitch_fwd": 0, "pitch_back": 0, "roll": 0, "low_z/trunk": 0}
    for x in F:
        T = x["tail"]
        pre = [s for s in T if s[0] <= T[-1][0] - 1.0]
        v1.append(pre[-1][4] if pre else T[0][4])
        roll, pitch = T[-1][6], T[-1][7]
        if max(abs(roll), abs(pitch)) > math.radians(65):
            kinds["roll" if abs(roll) > abs(pitch) else ("pitch_fwd" if pitch > 0 else "pitch_back")] += 1
        else:
            kinds["low_z/trunk"] += 1
        wz.append(max(abs(s[10]) for s in T[-50:]))
        trip += 1 if x["trips"] else 0
    return {"falls": len(F), "runs": len(rows), "v_1s_before": S.median(v1) if v1 else None, **kinds,
            "max_abs_yaw_rate": S.median(wz) if wz else None, "falls_with_trip": trip}


def trip_conversion(rows):
    bins = {}
    for x in rows:
        ts = x["trip_speeds"]
        for i, v in enumerate(ts):
            b = min(int(v * 2) / 2, 5.0)
            d = bins.setdefault(b, [0, 0])
            d[0] += 1
            d[1] += 1 if (x["fell"] and i == len(ts) - 1) else 0
    return bins


def main():
    args = sys.argv[1:]
    if args == ["--all"]:
        files = sorted(glob.glob(str(REPO / "logs/pipeline/S*/gates/*/terrain.json")),
                       key=lambda p: (p.split("/")[-4], int(p.split("/")[-2])))
    else:
        files = args
    pooled = {}
    for f in files:
        rows = json.load(open(f))
        a = anatomy(rows)
        tag = "/".join(Path(f).parts[-4:-1]) if "gates" in f else f
        print(tag, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.items()}))
        stage = Path(f).parts[-4] if "gates" in f else "files"
        pooled.setdefault(stage, []).extend(rows)
    for stage, rows in pooled.items():
        b = trip_conversion(rows)
        n = sum(v[0] for v in b.values())
        print(f"\n{stage}: {len(rows)} runs, trips/run {n / max(1, len(rows)):.2f}")
        for k in sorted(b):
            print(f"  trip at {k:.1f}-{k + .5:.1f} m/s: {b[k][0]:4d} trips, {b[k][1]:3d} -> fall ({100 * b[k][1] / b[k][0]:.0f} %)")


if __name__ == "__main__":
    main()
