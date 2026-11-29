#!/usr/bin/env python3
"""Scorecard for the run-B reward search (docs/FINE_TUNING_RUNBOOK.md, sections 7 and 9).

  screen: every analysis/rs/<CAND>/<N>/ gate against CTRL and F (vetoes V1-V5, scores S1-S5, verdict)
      python scripts/rs/rs_score.py screen [--n 500] [--cand NAME=DIR ...] [--out analysis/rs/round1.md]
  final:  finalists against F on the full gate (paired falls, both motor laws, replacement rules R1-R7)
      python scripts/rs/rs_score.py final --cand NAME=analysis/rs/final/NAME ...

Reads only files written by scripts/rs/rs_gate.sh: audit_<law>/audit.json, terrain_<law>.json,
logs_<law>/*__cruise55__*.npy. Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

RS = Path("analysis/rs")
STAND_ETC = ("yaw_", "lat_", "push_", "stand_")          # V1: yaw, sideways, push, stand scenarios
TURN = ("turn_3mps_0.8", "yaw_+1_mu0.4", "yaw_+1_mu1", "yaw_+1_mu1.6", "yaw_-1_mu1.6")
COT = ("fwd_3mps", "fwd_4mps", "fwd_5mps", "top_speed_0kg")
# key, label, sign (+1 = higher is better), noise floor
SCORES = (("trips", "S1 governor trips/min, cruise55", -1, 0.5),
          ("v_cruise", "S2 mean speed, cruise55 (m/s)", +1, 0.05),
          ("back", "S3 back to speed after a trip, median (s)", -1, 0.1),
          ("top", "S4 flat top speed, mean of 0/10 kg (m/s)", +1, 0.05),
          ("turn", "S5 yaw/turn tracking error (relative)", -1, 0.02))


def _mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def gov_metrics(files):
    """Governor trips per minute, median time back to speed, mean speed (same rules as handover/tools/gov_analysis.py)."""
    trips, backs, vmeans, total_t = 0, [], [], 0.0
    for f in files:
        L = np.load(f)
        t, vf, cap = L[:, 0], L[:, 4], L[:, 11]
        m = t > 3.0
        if m.sum() < 2:
            continue
        capped = cap < 5.49
        on = np.where(capped[1:] & ~capped[:-1])[0] + 1
        on = on[t[on] > 3.0]
        total_t += t[m][-1] - t[m][0]
        vmeans.append(float(vf[m].mean()))
        for i in on:
            pre = vf[max(0, i - 25):i].mean()
            j = i
            while j < len(t) and capped[j]:
                j += 1
            k = i
            while k < len(t) and vf[k] < min(pre, 5.0) - 0.3:
                k += 1
            k = max(k, j)
            trips += 1
            if k < len(t):
                backs.append(float(t[k] - t[i]))
    return {"trips": trips / (total_t / 60.0) if total_t > 0 else float("nan"),
            "back": float(np.median(backs)) if backs else float("nan"),
            "v_cruise": _mean(vmeans), "n_logs": len(files)}


def gate(d: Path, law: str = "dc") -> dict:
    a = json.loads((d / f"audit_{law}" / "audit.json").read_text())
    R = a["results"]
    checks = {(c["scenario"], c["rule"]): bool(c["pass"]) for c in a["checks"]}
    T = json.loads((d / f"terrain_{law}.json").read_text())
    g = {
        "dir": str(d), "checks": checks, "n_pass": sum(checks.values()), "n_checks": len(checks),
        "audit_errors": sorted(a.get("errors", {})),
        "top0": float(R.get("top_speed_0kg", {}).get("top_speed_mps") or 0.0),
        "top10": float(R.get("top_speed_10kg", {}).get("top_speed_mps") or 0.0),
        "turn": _mean([R[s].get("track_err_rel", {}).get("wz") for s in TURN if s in R]),
        "cot": _mean([R[s].get("cot_mech") for s in COT if s in R]),
        "self_contact": any(not c["pass"] for c in a["checks"] if c["rule"] == "no self-contact"),
        "fell": {(o["scen"], int(o["seed"])): bool(o["fell"]) for o in T},
    }
    g["top"] = (g["top0"] + g["top10"]) / 2.0
    g["falls"] = sum(g["fell"].values())
    g["falls_by"] = dict(Counter(s for (s, _), f in g["fell"].items() if f))
    g["runs"] = len(g["fell"])
    g.update(gov_metrics(sorted((d / f"logs_{law}").glob("*__cruise55__*.npy"))))
    return g


def noise(c1: dict, c2: dict) -> dict:
    n = {k: max(floor, abs(c1[k] - c2[k])) for k, _, _, floor in SCORES}
    n["cot"] = max(0.01, abs(c1["cot"] - c2["cot"]))
    return n


def lost(ref: dict, g: dict, prefixes=None):
    return [k for k, ok in ref["checks"].items()
            if ok and not g["checks"].get(k, False) and (prefixes is None or k[0].startswith(prefixes))]


def compare(g: dict, ref: dict, n: dict) -> dict:
    """Score deltas against ref in noise units (+ = better)."""
    out, up, down, strength = {}, [], [], 0.0
    for k, _, sign, _ in SCORES:
        d = sign * (g[k] - ref[k])
        out[k] = d
        if d != d:
            continue
        strength += d / n[k]
        if d > 2 * n[k]:
            up.append(k)
        elif d < -2 * n[k]:
            down.append(k)
    return {"delta": out, "better": up, "worse": down, "strength": strength}


def mcnemar(f_ref: dict, f_c: dict):
    """Exact two-sided McNemar on paired falls (same schedule and seed)."""
    keys = sorted(set(f_ref) & set(f_c))
    b = sum(1 for k in keys if f_ref[k] and not f_c[k])   # F fell, candidate did not
    c = sum(1 for k in keys if f_c[k] and not f_ref[k])   # candidate fell, F did not
    nn = b + c
    p = 1.0 if nn == 0 else min(1.0, 2.0 * sum(math.comb(nn, i) for i in range(min(b, c) + 1)) / 2 ** nn)
    return b, c, p, len(keys)


def fmt(x, nd=2):
    return "nan" if x is None or x != x else f"{x:.{nd}f}"


def row(name, g):
    return (f"| {name} | {g['n_pass']}/{g['n_checks']} | {g['falls']}/{g['runs']} | {fmt(g['trips'])} | {fmt(g['v_cruise'])} | "
            f"{fmt(g['back'])} | {fmt(g['top0'])}/{fmt(g['top10'])} | {fmt(g['turn'], 3)} | {fmt(g['cot'], 3)} |")


HEAD = ("| policy | audit | falls | S1 trips/min | S2 v cruise55 | S3 back (s) | S4 top 0/10 kg | S5 turn err | CoT |\n"
        "|---|---|---|---|---|---|---|---|---|")


def parse_cands(items):
    out = {}
    for it in items or []:
        name, _, d = it.partition("=")
        out[name] = Path(d)
    return out


def screen(a):
    F = gate(RS / "F" / "screen")
    C1 = gate(RS / "CTRL" / str(a.n))
    C2 = gate(RS / "CTRL2" / str(a.n))
    n = noise(C1, C2)
    cands = parse_cands(a.cand)
    if not a.cand:
        for d in sorted(RS.glob(f"*/{a.n}")):
            if d.parent.name not in ("F", "CTRL", "CTRL2", "final") and (d / "terrain_dc.json").exists():
                cands[d.parent.name] = d
    L = [f"# Reward search scorecard (checkpoint {a.n})", "", HEAD, row("F", F), row("CTRL", C1), row("CTRL2", C2)]
    G = {}
    for name, d in cands.items():
        G[name] = gate(d)
        L.append(row(name, G[name]))
    L += ["", "Noise n = |CTRL - CTRL2| with floors: " + ", ".join(f"{k} {n[k]:.3f}" for k in [s[0] for s in SCORES] + ["cot"]), ""]
    ctrl_lost = lost(F, C1)
    ctrl_bad = C1["falls"] >= F["falls"] + 4 or bool(ctrl_lost)
    L.append(f"CTRL vs F: falls {C1['falls']} vs {F['falls']}, audit checks lost {len(ctrl_lost)} -> "
             + ("CTRL CLEARLY WORSE THAN F: gate model_300 of every run (section 7.4)" if ctrl_bad else "OK"))
    L += ["", "| candidate | vetoes | better (>2n) | worse (>2n) | strength | verdict |", "|---|---|---|---|---|---|"]
    res = {}
    for name, g in G.items():
        v = []
        l1 = lost(F, g, STAND_ETC)
        if l1:
            v.append("V1 lost " + "; ".join(f"{s}:{r}" for s, r in l1))
        if g["top0"] < 5.0 or g["top10"] < 5.0:
            v.append(f"V2 top speed {g['top0']:.2f}/{g['top10']:.2f} < 5.0")
        if g["falls"] >= C1["falls"] + 4:
            v.append(f"V3 falls {g['falls']} >= CTRL {C1['falls']} + 4")
        if g["self_contact"]:
            v.append("V4 self-contact")
        if g["cot"] - C1["cot"] > max(0.05 * C1["cot"], 2 * n["cot"]):
            v.append(f"V5 CoT {g['cot']:.3f} vs CTRL {C1['cot']:.3f}")
        if g["audit_errors"]:
            v.append("audit errors " + ",".join(g["audit_errors"]))
        cmp_ = compare(g, C1, n)
        win = not v and len(cmp_["better"]) >= 2 and not cmp_["worse"]
        verdict = "WIN" if win else ("VETO" if v else "no win")
        res[name] = {"vetoes": v, **cmp_, "verdict": verdict, "falls": g["falls"]}
        L.append(f"| {name} | {'; '.join(v) or '-'} | {', '.join(cmp_['better']) or '-'} | {', '.join(cmp_['worse']) or '-'} | "
                 f"{cmp_['strength']:+.1f} | **{verdict}** |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
        Path(a.out).with_suffix(".json").write_text(json.dumps({"noise": n, "results": res}, indent=1))


def final(a):
    F = gate(RS / "final" / "F")
    Fx = gate(RS / "final" / "F", "xt")
    n = noise(gate(RS / "CTRL" / "500"), gate(RS / "CTRL2" / "500"))
    L = ["# Final selection", "", HEAD, row("F (DC)", F), row("F (official)", Fx)]
    out = {}
    for name, d in parse_cands(a.cand).items():
        g, gx = gate(d), gate(d, "xt")
        L += [row(f"{name} (DC)", g), row(f"{name} (official)", gx)]
        b, c, p, npair = mcnemar(F["fell"], g["fell"])
        cmp_ = compare(g, F, n)
        lost_dc, lost_xt = lost(F, g), lost(Fx, gx)
        rules = {
            "R1 falls <= F (DC, 144 paired)": g["falls"] <= F["falls"],
            "R2 no audit check lost vs F, DC law": not lost_dc,
            "R3 no audit check lost vs F, official curve": not lost_xt,
            "R4 top speed >= 5.0 and >= F - 0.1 (0 and 10 kg)": min(g["top0"], g["top10"]) >= 5.0
                and g["top0"] >= F["top0"] - 0.1 and g["top10"] >= F["top10"] - 0.1,
            "R5 trips/min <= F": g["trips"] <= F["trips"],
            "R6 better than F on >= 2 of S1-S5 beyond 2n, worse on none": len(cmp_["better"]) >= 2 and not cmp_["worse"],
            "R7 CoT <= 1.05 x F (PS: low cost of transport)": g["cot"] <= 1.05 * F["cot"],
            "R8 no self-contact, no audit errors": not g["self_contact"] and not gx["self_contact"]
                and not g["audit_errors"] and not gx["audit_errors"],
        }
        out[name] = {"rules": rules, "mcnemar": {"F_only": b, "cand_only": c, "p": p, "pairs": npair},
                     "lost_dc": lost_dc, "lost_xt": lost_xt, **cmp_}
        L += ["", f"## {name}", f"Paired falls vs F on {npair} runs: F fell alone {b}, {name} fell alone {c}, McNemar p = {p:.3f}",
              f"Official-curve Terrain (reported only): falls {gx['falls']}/{gx['runs']} vs F {Fx['falls']}/{Fx['runs']}"]
        for k, ok in rules.items():
            L.append(f"- {'PASS' if ok else 'FAIL'}  {k}")
        if lost_dc or lost_xt:
            L.append("- lost checks: " + "; ".join(f"{s}:{r}" for s, r in lost_dc + lost_xt))
        L.append(f"- **{'ELIGIBLE to replace F (after your visual check)' if all(rules.values()) else 'F STAYS'}**")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
        Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("screen", "final"))
    ap.add_argument("--n", type=int, default=500, help="checkpoint iteration for screen mode")
    ap.add_argument("--cand", nargs="*", help="NAME=DIR, overrides auto-discovery")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    screen(a) if a.mode == "screen" else final(a)


if __name__ == "__main__":
    main()
