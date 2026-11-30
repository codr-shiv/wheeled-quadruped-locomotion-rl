"""Why do faster policies fall more? Side-by-side fall diagnosis from broad-screen Terrain.py rows (terrain_broad.py).

Speed-push plan (docs/handover/e2e_live/SPEED_PUSH_PLAN.md, 2026-11-30): plain S6 at cap 4.44 for 1000 iterations
reached 4.98 m/s flat but fell 122/288 vs the S5 winner's 9/288. Per policy: falls by scenario and payload corner,
trips per run, trip -> fall conversion by speed at the trip, how it went down (from the 100-sample tail), speed 1 s
before the fall, time of the fall.

usage: fall_diagnosis.py LABEL=FILE[:MODEL_SUBSTRING] [...]
"""
import json
import math
import statistics as S
import sys
from collections import Counter, defaultdict

BANDS = [(0, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 4.5), (4.5, 9.0)]


def corner(r):
    sx, sy = r["dr"]["corner"]
    return ("front" if sx > 0 else "rear") + ("-left" if sy > 0 else "-right")


def kind(tail):
    roll, pitch = tail[-1][6], tail[-1][7]
    if max(abs(roll), abs(pitch)) > math.radians(65):
        if abs(pitch) >= abs(roll):
            return "pitch_fwd" if pitch > 0 else "pitch_back"
        return "roll"
    return "low_z/trunk"


def report(label, rows):
    F = [r for r in rows if r["fell"]]
    n = len(rows)
    print(f"\n=== {label}: {len(F)}/{n} falls ({len(F) / n:.1%}), cruise55 v_mean "
          f"{S.mean(r['v_mean'] for r in rows if r['scen'] == 'cruise55'):.2f} m/s")
    by_s = Counter(r["scen"] for r in F); tot_s = Counter(r["scen"] for r in rows)
    print("  by scenario: " + ", ".join(f"{s} {by_s[s]}/{tot_s[s]}" for s in sorted(tot_s)))
    by_c = Counter(corner(r) for r in F); tot_c = Counter(corner(r) for r in rows)
    print("  by payload corner: " + ", ".join(f"{c} {by_c[c]}/{tot_c[c]}" for c in sorted(tot_c)))
    trips = sum(r["trips"] for r in rows)
    mins = sum(r["dur"] for r in rows) / 60.0
    conv = defaultdict(lambda: [0, 0])
    fell_after_trip = 0
    for r in rows:
        sp = r.get("trip_speeds") or []
        for i, v in enumerate(sp):
            b = next(k for k, (lo, hi) in enumerate(BANDS) if lo <= v < hi)
            conv[b][0] += 1
            if r["fell"] and i == len(sp) - 1:           # the last trip of a fallen run counts as the fall's trip
                conv[b][1] += 1
        if r["fell"] and sp:
            fell_after_trip += 1
    print(f"  trips: {trips} ({trips / n:.2f} per run, {trips / mins:.2f} per minute driven); "
          f"falls preceded by a trip {fell_after_trip}/{len(F)}")
    print("  trip -> fall by speed at the trip: " + ", ".join(
        f"{lo}-{hi if hi < 9 else '+'}: {conv[b][1]}/{conv[b][0]} ({conv[b][1] / max(1, conv[b][0]):.0%})"
        for b, (lo, hi) in enumerate(BANDS) if conv[b][0]))
    T = [r for r in F if r.get("tail")]
    if T:
        k = Counter(kind(r["tail"]) for r in T)
        v1 = []
        for r in T:
            pre = [s for s in r["tail"] if s[0] <= r["tail"][-1][0] - 1.0]
            v1.append(pre[-1][4] if pre else r["tail"][0][4])
        tf = [r["fell"] for r in T]
        print(f"  how it went down: {dict(k)}; speed 1 s before: median {S.median(v1):.2f} m/s; "
              f"fall time: median {S.median(tf):.1f} s, before 10 s {sum(1 for t in tf if t < 10)}/{len(tf)}")


def main():
    for arg in sys.argv[1:]:
        label, rest = arg.split("=", 1)
        f, _, sub = rest.partition(":")
        rows = json.load(open(f))
        if sub:
            rows = [r for r in rows if sub in r["model"]]
        report(label, rows)


if __name__ == "__main__":
    main()
