#!/usr/bin/env python3
"""S4F reward-group screen scorecard (FINE_TUNE_STAGE.md 5). Replaces the old governor-based rs_score.py.

Reads only what train/branches/eval_screen.sh + ww_probe write per tag (logs/branches/screens/eval/ft_<TAG>/):
terrain72.json, slope_summary.json, audit/audit.json, speedprobe.json, ww.json. Policies are exported with the
pipeline's flags (wheel lock, no governor) and judged on the official curve with flipped braking (xterra2026).

  python train/branches/ft/ft_score.py [--ref REF] [--ctrl CTRL CTRL2] [--out logs/branches/screens/ft_round1.md]

Vetoes vs REF (S4V's winner, same as ft_accepts where the screen has the data): audit self-contact or fall; lost
critical audit checks; audit passes < REF - 3; slope-battery falls > REF + 2; same-side wheel contacts worse than REF
beyond Poisson noise; flat top speed (0 kg) < REF - 0.1.
Scores (higher = better after the sign): falls /72, cruise55 speed, top speed 0 kg and 10 kg, turn-while-driving wz,
wheel contacts. Noise per score = max(|CTRL - CTRL2|, floor). WIN = no veto, >= 2 scores better than CTRL by > 2 noise,
none worse by > 2 noise. Winners go to 288 runs (seeds 200-295) before the scales are written to the config.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

EV = Path("logs/branches/screens/eval")
CRITICAL = ("no self-contact", "self-clearance gap", "no knee/base ground touch", "no fall (70 deg tilt)",
            "recovers from 250 N push", "hips near 0", "front wheels not behind hips")
# key, label, sign (+1 = higher is better), noise floor
SCORES = (("falls", "broad falls /72", -1, 2.0), ("cruise", "cruise55 m/s", +1, 0.05),
          ("top0", "top speed 0 kg", +1, 0.05), ("top10", "top speed 10 kg", +1, 0.05),
          ("turn", "turn 3 m/s wz (cmd 0.8)", +1, 0.03), ("ww", "same-side wheel contacts", -1, 4.0))


def ww_worse(ref: int, new: int) -> bool:
    """New contacts beyond Poisson noise of the reference: new > ref + 2 sqrt(max(ref, 1)) + 2 (S6's rule)."""
    return new > ref + 2.0 * math.sqrt(max(ref, 1)) + 2.0


def load(tag: str) -> dict | None:
    d = EV / f"ft_{tag}"
    try:
        runs = json.load(open(d / "terrain72.json"))
        sl = json.load(open(d / "slope_summary.json"))
        sl = next(iter(sl.values()))["total"]
        au = json.load(open(d / "audit" / "audit.json"))
        sp = json.load(open(d / "speedprobe.json"))
        ww = len(json.load(open(d / "ww.json"))["events"])
    except (OSError, ValueError, StopIteration, KeyError):
        return None
    res = au["results"]
    cruise = [r["v_mean"] for r in runs if r["scen"] == "cruise55"]
    top = lambda kg: max((r["vx_mean"] for r in sp if float(r["kg"]) == kg), default=float("nan"))  # noqa: E731
    return {"falls": sum(1 for r in runs if r.get("fell")), "runs": len(runs),
            "cruise": sum(cruise) / max(len(cruise), 1), "top0": top(0.0), "top10": top(10.0),
            "turn": res.get("turn_3mps_0.8", {}).get("wz_mean", float("nan")), "ww": ww,
            "slope_falls": sl["falls"], "slope_selfc": sl["selfc"],
            "audit_pass": sum(c["pass"] for c in au["checks"]), "audit_total": len(au["checks"]),
            "audit_sc": sum(1 for r in res.values() if r.get("self_contact_ticks", 0) > 0),
            "audit_falls": sum(1 for r in res.values() if r.get("fell")),
            "checks": {f"{c['scenario']}|{c['rule']}": c["pass"] for c in au["checks"]}}


def vetoes(m: dict, ref: dict) -> list[str]:
    v = []
    if m["audit_sc"] or m["audit_falls"]:
        v.append(f"audit self-contact {m['audit_sc']} / falls {m['audit_falls']}")
    lost = [k for k, ok in ref["checks"].items() if ok and not m["checks"].get(k, False) and k.split("|", 1)[1] in CRITICAL]
    if lost:
        v.append(f"lost critical audit checks {lost}")
    if m["audit_pass"] < ref["audit_pass"] - 3:
        v.append(f"audit {m['audit_pass']} < REF {ref['audit_pass']} - 3")
    if m["slope_falls"] > ref["slope_falls"] + 2 or m["slope_selfc"] > ref["slope_selfc"]:
        v.append(f"slopes {m['slope_falls']} falls / {m['slope_selfc']} self-contact vs REF {ref['slope_falls']} / {ref['slope_selfc']}")
    if ww_worse(ref["ww"], m["ww"]):
        v.append(f"wheel contacts {m['ww']} vs REF {ref['ww']}")
    if m["top0"] < ref["top0"] - 0.1:
        v.append(f"top speed {m['top0']:.2f} < REF {ref['top0']:.2f} - 0.1")
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="REF")
    ap.add_argument("--ctrl", nargs=2, default=["CTRL", "CTRL2"])
    ap.add_argument("--out", default="logs/branches/screens/ft_round1.md")
    a = ap.parse_args()
    tags = sorted(p.name[3:] for p in EV.glob("ft_*") if p.is_dir())
    M = {t: m for t in tags if (m := load(t)) is not None}
    for need in [a.ref, *a.ctrl]:
        if need not in M:
            raise SystemExit(f"missing evaluation ft_{need} (run run_ft_screen.sh first)")
    ref, c1, c2 = M[a.ref], M[a.ctrl[0]], M[a.ctrl[1]]
    noise = {k: max(abs(c1[k] - c2[k]), fl) for k, _, _, fl in SCORES}
    L = [f"# S4F screen vs CTRL (noise = max(|CTRL - CTRL2|, floor)); REF = ft_{a.ref}", "",
         "| tag | falls/72 | cruise | top 0/10 kg | turn wz | ww | slopes f/sc | audit | vetoes | better | worse | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for t, m in M.items():
        v = vetoes(m, ref) if t != a.ref else []
        better, worse = [], []
        for k, lab, sign, _ in SCORES:
            d = sign * (m[k] - c1[k])
            if d > 2 * noise[k]:
                better.append(lab)
            elif d < -2 * noise[k]:
                worse.append(lab)
        verdict = "REF" if t == a.ref else ("CTRL" if t in a.ctrl else
                  "VETO" if v else "WIN" if len(better) >= 2 and not worse else "no win")
        out[t] = {**{k: m[k] for k in ("falls", "cruise", "top0", "top10", "turn", "ww", "slope_falls", "audit_pass")},
                  "vetoes": v, "better": better, "worse": worse, "verdict": verdict}
        L.append(f"| {t} | {m['falls']} | {m['cruise']:.2f} | {m['top0']:.2f}/{m['top10']:.2f} | {m['turn']:.2f} | "
                 f"{m['ww']} | {m['slope_falls']}/{m['slope_selfc']} | {m['audit_pass']}/{m['audit_total']} | "
                 f"{'; '.join(v) or '-'} | {', '.join(better) or '-'} | {', '.join(worse) or '-'} | **{verdict}** |")
    L += ["", "noise: " + ", ".join(f"{k} {noise[k]:.3g}" for k in noise)]
    Path(a.out).write_text("\n".join(L) + "\n")
    Path(a.out).with_suffix(".json").write_text(json.dumps({"noise": noise, "rows": out}, indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
