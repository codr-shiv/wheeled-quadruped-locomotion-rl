#!/usr/bin/env python3
"""Parse a training console log (rsl_rl + mjlab) and flag known failure modes.

    python scripts/analyze_log.py <train.log> [--csv out.csv] [--every 100]

Runs locally on a log rsync'd from the cluster; touches nothing else. Prints a
progress table, a per-climb summary of the speed ladder, the reward per step
at each cap band, and a list of warnings. Every warning is a pattern seen in
R1b (plan/results.md, "R1b post-mortem"):

* FALLING PAYS -- return per step < 0 at some cap band. With no termination
  penalty, an episode that ends early then scores better than one that
  survives, and the fleet learns to fall (R1b collapses at caps <= 1.0).
* LIFT WITHOUT SPEED -- high-command air time rising while high-command speed
  stays at the rolling limit (R1b: air_hi 0.10 -> 0.17, vx_hi ~2.8).
* NOISE GROWTH -- the entropy bonus pushing the action std up while commands
  are hard (R1b: wheel 1.1 -> 1.6, leg 0.40 -> 0.77, every climb).
* LADDER SWING -- the cap repeatedly falling from >= 4 m/s back to <= 1 m/s.
* SURVIVAL SLIDE -- the survival EMA trending down over the last window.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ITER = re.compile(r"Learning iteration (\d+)/")
_KV = re.compile(r"\s*([A-Za-z0-9_/ .\-]+?):\s+(-?[\d.e+\-]+|nan)\s*$")
_STD = re.compile(r"\s*action std min/med/max:\s+([\d.]+) / ([\d.]+) / ([\d.]+)")

ROLL_LIMIT = 3.08  # pure-rolling top speed in MuJoCo (teammate audit E3)
CAP, SURV = "speed_levels/speed_cap_x", "speed_levels/surv_ema"
VX_HI, AIR_HI = "r1_diag/vx_hi", "r1_diag/air_frac_hi"
HI_SHARE, AIR_LO = "r1_diag/hi_cmd_share", "r1_diag/air_frac_lo"
NEG, SWEEP, SLIP = "b0_diag/neg_step_frac", "b0_diag/sweep_gait", "b0_diag/slip_gait"


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else math.nan


def parse(path: str) -> list[dict]:
    rows, cur = [], None
    with open(path, errors="ignore") as fh:
        for raw in fh:
            line = _ANSI.sub("", raw)
            m = _ITER.search(line)
            if m:
                if cur:
                    rows.append(cur)
                cur = {"it": int(m.group(1))}
                continue
            if cur is None:
                continue
            m = _STD.match(line)
            if m:
                cur["std_min"], cur["std_med"], cur["std_max"] = map(float, m.groups())
                continue
            m = _KV.match(line)
            if m:
                try:
                    cur[m.group(1).strip().replace(" ", "_")] = float(m.group(2))
                except ValueError:
                    pass
    if cur:
        rows.append(cur)
    return rows


def g(r: dict, k: str) -> float:
    return r.get(k, math.nan)


def per_step(r: dict) -> float:
    n = g(r, "mean_episode_length")
    return g(r, "mean_reward") / n * 1000.0 if n and n > 0 else math.nan


def climbs(rows: list[dict]) -> list[list[dict]]:
    """Split the run at every trough (cap <= 1.0 after having been above 3.5)."""
    out, cur = [], []
    for r in rows:
        if g(r, CAP) <= 1.0 and cur and max(g(x, CAP) for x in cur) > 3.5:
            out.append(cur)
            cur = []
        cur.append(r)
    out.append(cur)
    return out


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(x for x in xs if not math.isnan(x))
    return xs[min(int(q * len(xs)), len(xs) - 1)] if xs else math.nan


def report(rows: list[dict], every: int) -> list[str]:
    for r in rows:  # every non-time-out ending, not just trunk contact (B0 adds tilt/self-contact)
        r["_ends"] = sum(g(r, k) for k in ("base_contact", "tilt", "self_contact", "bad_root_state", "leg_ground")
                         if not math.isnan(g(r, k)))
    cols = [("cap", CAP), ("surv", SURV), ("ends", "_ends"), ("trunk", "base_contact"),
            ("tilt", "tilt"), ("self", "self_contact"), ("knee", "leg_ground"), ("bad", "bad_root_state"),
            ("ret/1k", None), ("len", "mean_episode_length"), ("std", "mean_action_std"),
            ("std_max", "std_max"), ("air_hi", AIR_HI), ("air_lo", AIR_LO), ("vx_hi", VX_HI),
            ("neg", NEG), ("sweep", SWEEP), ("slip", SLIP),
            ("push_N", "push_ramp/force_y_max"), ("dist_f", "dist_gate/f"), ("fall%", "dist_gate/fall_share"),
            ("fall%all", "dist_gate/fall_share_all")]
    print("it    " + " ".join(f"{c:>7}" for c, _ in cols))
    for r in rows:
        if r["it"] % every == 0 or r is rows[-1]:
            vals = [per_step(r) if k is None else g(r, k) for _, k in cols]
            print(f"{r['it']:5d} " + " ".join(f"{v:7.3f}" for v in vals))

    print("\nclimbs (split at cap troughs):")
    cs = climbs(rows)
    for c in cs:
        hi = [r for r in c if g(r, HI_SHARE) > 0.15]
        vx = [g(r, VX_HI) for r in hi]
        print(f"  it {c[0]['it']:5d}-{c[-1]['it']:5d}  top cap {max(g(r, CAP) for r in c):.1f}"
              f"  vx_hi p50/p90/max {_pct(vx, .5):.2f}/{_pct(vx, .9):.2f}/{_pct(vx, 1):.2f}"
              f"  >{ROLL_LIMIT}: {sum(v > ROLL_LIMIT for v in vx if not math.isnan(v)):3d} it"
              f"  air_hi {_mean([g(r, AIR_HI) for r in hi]) if hi else math.nan:.3f}"
              f"  worst non-timeout ends {max(g(r, '_ends') for r in c):.1f}")

    print("\nreturn per 1000 steps by cap band (median):")
    bands = ((0.0, 1.01), (1.9, 3.1), (3.4, 4.6), (4.9, 7.1))
    band_ps = {}
    for lo, hi_ in bands:
        ps = [per_step(r) for r in rows if lo <= g(r, CAP) <= hi_]
        ps = [p for p in ps if not math.isnan(p)]
        band_ps[(lo, hi_)] = statistics.median(ps) if ps else math.nan
        print(f"  cap {lo:.1f}-{hi_:.1f}: {band_ps[(lo, hi_)]:7.2f}  ({len(ps)} it)")

    warn = []
    for (lo, hi_), p in band_ps.items():
        if p < 0:
            warn.append(f"FALLING PAYS: median return per step < 0 at cap {lo:.1f}-{hi_:.1f} "
                        f"({p:.2f}/1k). Add a termination cost or clip reward >= 0.")
    if len(cs) >= 3:
        early = [g(r, AIR_HI) for r in cs[0] if g(r, HI_SHARE) > 0.15]
        late = [g(r, AIR_HI) for r in cs[-1] if g(r, HI_SHARE) > 0.15]
        vx_late = _pct([g(r, VX_HI) for r in cs[-1] if g(r, HI_SHARE) > 0.15], .9)
        if early and late and _mean(late) > _mean(early) + 0.02 \
                and vx_late < ROLL_LIMIT + 0.1:
            warn.append(f"LIFT WITHOUT SPEED: air_hi {_mean(early):.3f} -> "
                        f"{_mean(late):.3f} but vx_hi p90 {vx_late:.2f} "
                        f"(rolling limit {ROLL_LIMIT}).")
        warn.append(f"LADDER SWING: {len(cs) - 1} collapses from >= 3.5 m/s back to <= 1.0.")
    # Negative STEPS are normal (pushes, hard acceleration); falling only pays when
    # the per-step return of a band is negative (checked above). As a secondary
    # alarm: many negative steps AND non-timeout endings rising together.
    recent = rows[-100:]
    negs = [g(r, NEG) for r in recent if not math.isnan(g(r, NEG))]
    ends = [g(r, "_ends") for r in recent]
    if len(negs) > 50 and _mean(negs) > 0.30 and _mean(ends[-25:]) > 1.5 * max(_mean(ends[:25]), 0.5):
        warn.append(f"FALLING PAYS (secondary): {100 * _mean(negs):.0f}% negative steps while "
                    "episode endings rise. Raise the alive bonus or set XT_CLIP_REWARD=1.")
    sw = [(g(r, SWEEP), g(r, VX_HI)) for r in rows if g(r, HI_SHARE) > 0.15 and not math.isnan(g(r, SWEEP))]
    if len(sw) > 100:
        a0, a1 = sw[: len(sw) // 3], sw[-len(sw) // 3:]
        d_sweep = _mean(x for x, _ in a1) - _mean(x for x, _ in a0)
        d_vx = _mean(v for _, v in a1) - _mean(v for _, v in a0)
        if d_sweep > 0.3 and d_vx < 0.1:
            warn.append(f"STROKE FARMING: gait-band sweep +{d_sweep:.2f} m/s but vx_hi only {d_vx:+.2f} m/s.")
    stds = [g(r, "mean_action_std") for r in rows[-200:] if r["it"] >= 100]  # skip the init transient
    if stds and max(stds) - min(stds) > 0.25:
        warn.append(f"NOISE GROWTH: mean action std swung {min(stds):.2f} -> {max(stds):.2f} "
                    "in the last 200 it.")
    tail = [g(r, SURV) for r in rows[-100:] if not math.isnan(g(r, SURV))]
    if len(tail) > 20 and _mean(tail[-20:]) < _mean(tail[:20]) - 0.05:
        last = rows[-1]
        cause = max(("trunk", g(last, "base_contact")), ("tilt", g(last, "tilt")),
                    ("self", g(last, "self_contact")), ("bad_root", g(last, "bad_root_state")),
                    key=lambda kv: -1 if math.isnan(kv[1]) else kv[1])
        warn.append(f"SURVIVAL SLIDE: surv_ema {_mean(tail[:20]):.2f} -> "
                    f"{_mean(tail[-20:]):.2f} over the last 100 it (largest ending now: {cause[0]}).")
    print("\nwarnings:" if warn else "\nwarnings: none")
    for w in warn:
        print("  - " + w)
    return warn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--csv", default=None, help="Also write every parsed metric, one row per iteration.")
    ap.add_argument("--every", type=int, default=100)
    args = ap.parse_args()
    rows = parse(args.log)
    if not rows:
        print("no 'Learning iteration' blocks found")
        return 1
    print(f"{args.log}: {len(rows)} iterations ({rows[0]['it']}-{rows[-1]['it']})\n")
    if args.csv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "it", k))
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    report(rows, args.every)
    return 0


if __name__ == "__main__":
    sys.exit(main())
