"""Summarise the barebones limit battery: per-sweep limits, the "Max vx" statistic
match against the leaderboard's 0.51, and what that bounds about the hidden eval.

    python bb_report.py --out results            # writes results/REPORT.md, all_results.csv, limits.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

LB = 0.51                 # leaderboard Max vx for the barebones policy
LB_LO, LB_HI = 0.505, 0.515   # what rounds to 0.51
DECLARED = 0.5
STATS = ("vx_mean_all", "vx_mean_trace", "vx_after1s", "vx_after2s", "vx_after2p5s", "vx_last2s",
         "vx_best1s", "vx_peak", "progress_speed")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def reason(r):
    if not r.get("ok"):
        return "ERROR"
    bits = []
    if r.get("fell_57deg_0p2s"):
        bits.append(f"fell@{r.get('fell_at_s')}s")
    if (r.get("selfcol_steps_frac") or 0) > 0:
        bits.append(f"selfcol{100 * r['selfcol_steps_frac']:.1f}%")
    if r.get("fell_70deg_any") and not r.get("fell_57deg_0p2s"):
        bits.append(">70deg")
    return "+".join(bits) or "ok"


def fmt(v, d=3):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("runs/*/result.json"))]
    if not rows:
        print(f"no results under {out}/runs"); return 1
    keys = sorted({k for r in rows for k in r})
    with open(out / "all_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    L = []
    P = L.append
    P("# Barebones (xTerra 346c1db) limit battery\n")
    prov = out / "PROVENANCE.txt"
    if prov.exists():
        P("```\n" + prov.read_text().strip() + "\n```\n")
    n_ok = sum(1 for r in rows if r.get("ok"))
    errs = [r for r in rows if not r.get("ok")]
    P(f"**{len(rows)} runs**: {n_ok} completed, {len(errs)} errored; "
      f"{sum(1 for r in rows if r.get('passed'))} passed (no 57 deg/0.2 s fall, no self-collision).\n")
    P("Fall rules recorded per run: `fell` = the clean analytics rule (|roll| or |pitch| > 1 rad for 0.2 s); "
      "`>70deg` = the PS hardware cut-off reached at any instant; tilt_max is the largest roll/pitch.\n")

    # ---------- 1. Max vx statistic
    P("## 1. Which statistic gives the leaderboard's 0.51?\n")
    P("Command 0.5 m/s (= the declared lin_vel_x max) on flat ground, by run length. "
      f"Cells in **bold** round to {LB}.\n")
    st_rows = sorted([r for r in rows if r.get("series") == "stat_cmd0.5_dur" and r.get("ok")], key=lambda r: num(r["x"]))
    st_rows += [r for r in rows if r.get("series") == "fwd" and num(r.get("x")) == 0.5 and r.get("ok")]
    P("| run | " + " | ".join(STATS) + " |")
    P("|---|" + "---|" * len(STATS))
    hits = defaultdict(int)
    for r in st_rows:
        cells = []
        for s in STATS:
            v = num(r.get(s))
            hit = v is not None and LB_LO <= v < LB_HI
            hits[s] += hit
            cells.append(f"**{fmt(v)}**" if hit else fmt(v))
        label = (f"{r['dur']:g} s run" if r["series"] == "stat_cmd0.5_dur" else f"forward sweep, {r['dur']:g} s run")
        P(f"| {label} | " + " | ".join(cells) + " |")
    best = [s for s, n in hits.items() if n == len(st_rows) and n]
    some = [s for s, n in hits.items() if 0 < n < len(st_rows)]
    P("")
    P(f"- Statistics matching 0.51 at **every** run length: {best or 'none'}")
    P(f"- Matching at some run lengths only: {some or 'none'}\n")

    # ---------- 2. forward command
    P("## 2. Forward command: where does the barebones policy stop tracking or fall?\n")
    fw = sorted([r for r in rows if r.get("series") in ("fwd", "fwd_fine", "stand")], key=lambda r: num(r["x"]))
    P("| cmd | vx after 2.5 s | peak | best 1 s | fell / self-col | tilt max deg |")
    P("|---|---|---|---|---|---|")
    for r in fw:
        P(f"| {r['x']} | {fmt(num(r.get('vx_after2p5s')))} | {fmt(num(r.get('vx_peak')))} | "
          f"{fmt(num(r.get('vx_best1s')))} | {reason(r)} | {r.get('tilt_max_deg')} |")
    clean = [r for r in fw if r.get("passed")]
    faster = [r for r in clean if (num(r.get("vx_after2p5s")) or 0) >= LB_HI]
    P("")
    if clean:
        top = max(clean, key=lambda r: num(r.get("vx_after2p5s")) or -9)
        P(f"- Fastest steady speed WITHOUT a fall: {fmt(num(top.get('vx_after2p5s')))} m/s at cmd {top['x']}.")
    if faster:
        P(f"- It runs faster than {LB} m/s without falling at commands {[r['x'] for r in faster]}. "
          f"The leaderboard reported only {LB} as its fastest no-fall speed, so **the hidden eval did not "
          f"command it above ~{DECLARED} m/s**: consistent with the eval stopping at deploy.yaml's declared "
          f"lin_vel_x max ({DECLARED}).")
    else:
        P(f"- It never exceeds {LB} m/s cleanly, so the 0.51 is its physical/learned ceiling, not a command cap.")
    P("")

    # ---------- 3. every sweep: limit
    P("## 3. Limits per sweep\n")
    P("A sweep's **limit** is the largest |x| that passes before the first failure, in increasing |x|. "
      "The hidden eval reported no fall and no self-collision, so any condition it applies must lie inside these limits "
      "(for the conditions it uses at all).\n")
    P("| group | series | limit (last pass) | first failure | failure reason | sweep (x: result) |")
    P("|---|---|---|---|---|---|")
    lim_rows = []
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["series"])].append(r)
    for (g, s), rs in sorted(by.items()):
        if g == "smoke":
            continue
        # Harder = larger |x|, except friction, where harder = lower mu.
        hard_low = "friction" in s
        rs = sorted(rs, key=lambda r: (abs(num(r["x"])) if num(r["x"]) is not None else 0.0),
                    reverse=hard_low)
        last_pass, first_fail, why = None, None, ""
        for r in rs:
            if r.get("passed"):
                if first_fail is None:
                    last_pass = r["x"]
            elif first_fail is None:
                first_fail, why = r["x"], reason(r)
        sweep = ", ".join(f"{r['x']}:{'✓' if r.get('passed') else reason(r)}" for r in rs)
        P(f"| {g} | {s} | {last_pass if last_pass is not None else 'none'} | "
          f"{first_fail if first_fail is not None else 'none (all pass)'} | {why} | {sweep} |")
        lim_rows.append({"group": g, "series": s, "last_pass": last_pass, "first_fail": first_fail, "reason": why})
    with open(out / "limits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lim_rows[0])); w.writeheader(); w.writerows(lim_rows)
    P("")

    # ---------- 4. headline numbers
    def lim(series):
        for r in lim_rows:
            if r["series"] == series:
                return r
        return None
    P("## 4. What the hidden eval can include (bounded by the barebones policy passing it)\n")
    items = [
        ("lat+y_cmd0.0", "lateral push, standing (+y), N x 0.1 s"), ("lat-y_cmd0.0", "lateral push, standing (-y)"),
        ("lat+y_cmd0.5", "lateral push at 0.5 m/s (+y)"), ("lat-y_cmd0.5", "lateral push at 0.5 m/s (-y)"),
        ("fwd+x_cmd0.5", "fore push at 0.5 m/s"), ("back-x_cmd0.5", "aft push at 0.5 m/s"),
        ("kick+y_cmd0.0", "lateral velocity kick, standing, m/s"),
        ("mass_z0.1_cmd0.0", "payload standing, COM +10 cm, kg"), ("mass_z0.14_cmd0.5", "payload at 0.5 m/s, COM +14 cm, kg"),
        ("mass_z0.2_cmd0.5", "payload at 0.5 m/s, COM +20 cm, kg"),
        ("uneven_cmd0.5", "uneven ground at 0.5 m/s, m"), ("stairs_cmd0.5", "stairs riser at 0.5 m/s, m"),
        ("drop_cmd0.5", "drop at 0.5 m/s, m"), ("friction_cmd0.5", "friction mu at 0.5 m/s (lowest passing = limit)"),
        ("lat+", "lateral command, m/s"), ("yaw+", "yaw command, rad/s"), ("vx0.5_yaw+", "yaw at 0.5 m/s, rad/s"),
        ("timestep_cmd0.5", "physics timestep, s"),
    ]
    P("| condition | barebones survives up to | breaks at |")
    P("|---|---|---|")
    for s, label in items:
        r = lim(s)
        if r:
            P(f"| {label} | {r['last_pass']} | {r['first_fail'] if r['first_fail'] is not None else 'never (in range)'} {r['reason']} |")
    P("")
    corners = [r for r in rows if r.get("series", "").startswith("corner10kg")]
    if corners:
        P(f"- PS payload corners (10 kg, x/y +-7 cm): {sum(r.get('passed', False) for r in corners)}/{len(corners)} pass "
          f"({', '.join(sorted({r['series'] + ' ' + str(r['x']) + ':' + reason(r) for r in corners if not r.get('passed')})) or 'all clean'}).")
    ps = [r for r in rows if "push250" in r.get("series", "")]
    if ps:
        P(f"- Payload + 250 N push: {sum(r.get('passed', False) for r in ps)}/{len(ps)} pass.")
    dash = [r for r in rows if r.get("series") == "dash100m_cmd0.5"]
    for r in dash:
        P(f"- 100 m dash at 0.5 m/s: {reason(r)}, t_100m {r.get('t_100m_s')} s, lateral/heading drift "
          f"{fmt(num(r.get('xy_displacement_m')), 1)} m total / {fmt(num(r.get('heading_drift_rad')), 3)} rad, CoT {r.get('cot_mech')}.")
    stand = [r for r in rows if r.get("series") == "long_stand"]
    for r in stand:
        P(f"- 60 s zero command: displacement {fmt(num(r.get('xy_displacement_m')), 3)} m, {reason(r)}.")
    P("")
    if errs:
        P("## Errors\n")
        for r in errs[:40]:
            P(f"- `{r['id']}`: {r.get('error', '')}")
    text = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
