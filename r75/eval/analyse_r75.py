"""Gait and failure analysis of r75 vs s75 from the gate / analysis outputs (2026-12-06, user: "complete analysis of
the gait and all the points of failures ... test on all parameters").

Reads logs/speed6/r75/eval/<tag>/ (gate: metrics.json, speedprobe.json, screen288 / fresh288 / lat20 Terrain.py rows,
yaw.json, wheel_contact.json, hw.log) and logs/speed6/r75/eval/analysis/ (selfcol census, hw_full_<tag>, audit_<tag>,
ramps_<tag>.json) and prints one markdown report (sections are skipped when their input is missing).

usage: analyse_r75.py --a s75_300 --b r75_399 [--out report.md]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import collections
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
E = REPO / "logs" / "speed6" / "r75" / "eval"
A = E / "analysis"
HW_S75_FULL = REPO / "discarded_logs" / "hw_eval_20261205" / "hi75"


def J(p: Path):
    try:
        return json.load(open(p))
    except Exception:
        return None


def f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def fall_kind(tail) -> str:
    if not tail:
        return "?"
    roll, pitch = tail[-1][6], tail[-1][7]
    if max(abs(roll), abs(pitch)) > math.radians(65):
        if abs(pitch) >= abs(roll):
            return "pitch_fwd" if pitch > 0 else "pitch_back"
        return "roll"
    return "low_z/trunk"


def corner(r) -> str:
    sx, sy = r["dr"]["corner"]
    return ("F" if sx > 0 else "R") + ("L" if sy > 0 else "R")


def falls_table(rows: list[dict]) -> dict:
    F = [r for r in rows if r["fell"]]
    out = {"n": len(rows), "falls": len(F),
           "by_scen": dict(collections.Counter(r["scen"] for r in F)),
           "by_corner": dict(collections.Counter(corner(r) for r in F)),
           "by_kind": dict(collections.Counter(fall_kind(r.get("tail")) for r in F)),
           "trips_per_run": sum(r.get("trips", 0) for r in rows) / max(1, len(rows)),
           "unrecovered_trips": sum(r.get("rec_unrecovered", 0) for r in rows),
           "fall_speed_band": dict(collections.Counter(
               (">=5" if (r.get("trip_speeds") or [0])[-1] >= 5 else "4-5" if (r.get("trip_speeds") or [0])[-1] >= 4
                else "<4") for r in F))}
    return out


def section_battery(tags, M):
    keys = [("falls 0 ms (screen+fresh /576)", lambda m: int(m["falls_screen"]) + int(m["falls_fresh"])),
            ("falls +20 ms (/288)", lambda m: m.get("falls_lat20")),
            ("obstacle cruise55 / steer4 / stopgo (m/s)",
             lambda m: " / ".join(f(m["obstacle"].get(k)) for k in ("cruise55", "steer4", "stopgo"))),
            ("flat 0 kg @6.5 / 7.0 / 7.5", lambda m: " / ".join(f(m["speed"].get(f"0kg@{c}")) for c in ("6.5", "7.0", "7.5"))),
            ("flat 10 kg @6.5 / 7.0 / 7.5", lambda m: " / ".join(f(m["speed"].get(f"10kg@{c}")) for c in ("6.5", "7.0", "7.5"))),
            ("organiser 10 kg step @4 / 5 / 6 / 7", lambda m: " / ".join(f((m.get("org") or {}).get(f"10kg@{c}")) for c in ("4.0", "5.0", "6.0", "7.0"))),
            ("organiser 0 kg step @5 / 6 / 7.5", lambda m: " / ".join(f((m.get("org") or {}).get(f"0kg@{c}")) for c in ("5.0", "6.0", "7.5"))),
            ("audit pass /307, fall / self-contact scen", lambda m: f"{m['audit_pass']}, {m['audit_fall_scen']} / {m['audit_selfc_scen']}"),
            ("slope falls", lambda m: f"{m['slope_falls']}/{m['slope_runs']}"),
            ("worst 5 s thigh RMS (N.m)", lambda m: f(m.get("thigh_win5s_max"))),
            ("hw subset failed", lambda m: ", ".join(m.get("hw_failed") or [])),
            ("yaw ratio @0 / 2 / 4 / 5.5 (ordered 1 rad/s)",
             lambda m: " / ".join(f((m.get("yaw") or {}).get(f"wz_ratio@{v}")) for v in ("0", "2", "4", "5.5"))),
            ("wheel contact -> fall in 2 s: side / rim / tread (obstacle)",
             lambda m: " / ".join(f(((m.get("wheel_contact") or {}).get("rate") or {}).get(k), 3) for k in ("side_obs", "rim_obs", "tread_obs")))]
    L = ["## 1. Gate battery", "", "| metric | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for name, fn in keys:
        cells = []
        for t in tags:
            try:
                cells.append(str(fn(M[t])))
            except Exception:
                cells.append("-")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    return L


def section_falls(tags):
    L = ["", "## 2. Where the Terrain.py falls happen (0 ms screen + fresh, and +20 ms)", ""]
    for t in tags:
        for name in ("screen288.json", "fresh288.json", "lat20_screen288.json"):
            rows = J(E / t / name)
            if not rows:
                continue
            ft = falls_table(rows)
            L.append(f"- **{t} {name.replace('.json', '')}**: {ft['falls']}/{ft['n']} falls; by scenario {ft['by_scen']}; "
                     f"by payload corner {ft['by_corner']}; how {ft['by_kind']}; speed at the last trip {ft['fall_speed_band']}; "
                     f"trips/run {ft['trips_per_run']:.2f}, unrecovered trips {ft['unrecovered_trips']}")
    return L


def section_gait(tags):
    L = ["", "## 3. Gait at speed (flat speed probe, ramped command)", "",
         "| model | kg | cmd | vx | height | all wheels off ground | stride Hz | thigh amp | calf amp | calf > 90 % speed | calf torque sat | thigh torque sat | wheel torque sat | leg power W |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tags:
        for r in J(E / t / "speedprobe.json") or []:
            if r["v_cmd"] not in (6.0, 7.0, 7.5):
                continue
            L.append(f"| {t} | {r['kg']:g} | {r['v_cmd']:g} | {f(r['vx_mean'])} | {f(r['height'])} | {f(r['all_lifted'])} | "
                     f"{f(r.get('stride_hz'))} | {f(r.get('thigh_amp'))} | {f(r.get('calf_amp'))} | {f(r['calf']['speed_gt90'])} | "
                     f"{f(r['calf']['torque_sat95'])} | {f(r['thigh']['torque_sat95'])} | {f(r['wheel']['torque_sat95'])} | "
                     f"{f(r['hip']['power_w'] + r['thigh']['power_w'] + r['calf']['power_w'], 0)} |")
    return L


def hw_full_failed(d: Path):
    rep = next(iter(sorted(d.rglob("failures_compilation.md"))), None) if d.exists() else None
    if rep is None:
        return None
    return {l.split("`")[1]: l.split("—", 1)[1].strip() if "—" in l else "" for l in rep.read_text().splitlines()
            if l.startswith("## `")}


def section_hw_full(sel):
    a, b = hw_full_failed(HW_S75_FULL), hw_full_failed(A / f"hw_full_{sel}")
    if a is None and b is None:
        return []
    L = ["", "## 4. Full hw-readiness suite (462 scenarios)", "", f"| scenario | s75_300 | {sel} |", "|---|---|---|"]
    for k in sorted(set(a or {}) | set(b or {})):
        L.append(f"| {k} {(a or {}).get(k) or (b or {}).get(k)} | {'FAIL' if a and k in a else 'pass'} | "
                 f"{'FAIL' if b and k in b else ('pass' if b is not None else '-')} |")
    return L


def section_audit(tags):
    L = []
    for t in tags:
        d = J(A / f"audit_{t}" / "audit.json")
        if not d:
            continue
        if not L:
            L = ["", "## 5. Audit batteries (slopes, slopes x yaw, hard braking, forces)", ""]
        fails = [c for c in d.get("checks", []) if not c.get("pass", True)]
        res = d.get("results", {})
        fell = sorted(k for k, v in res.items() if isinstance(v, dict) and v.get("fell"))
        selfc = sorted(k for k, v in res.items() if isinstance(v, dict) and (v.get("selfc_steps") or v.get("self_contact")))
        L.append(f"- **{t}**: {len(res)} scenarios, {len(fails)} failed checks, falls {fell}, self-contact {selfc[:12]}")
    return L


def section_ramps(tags):
    L = []
    for t in tags:
        rows = J(A / f"ramps_{t}.json")
        if not rows:
            continue
        if not L:
            L = ["", "## 6. Terrain.py ramp course (10 / 15 / 20 / 25 deg + obstacles)", ""]
        ft = falls_table(rows)
        v = {s: sum(r["v_mean"] for r in rows if r["scen"] == s and not r["fell"]) /
             max(1, sum(1 for r in rows if r["scen"] == s and not r["fell"])) for s in sorted({r["scen"] for r in rows})}
        L.append(f"- **{t}**: {ft['falls']}/{ft['n']} falls {ft['by_scen']} {ft['by_kind']}; speed {{{', '.join(f'{k} {x:.2f}' for k, x in v.items())}}}")
    return L


def section_census():
    L = []
    for env in ("sw2", "r75"):
        d = J(A / f"selfcol_{env}env.json")
        if not d:
            continue
        if not L:
            L = ["", "## 7. GPU self-collision census (training DR, self-collision termination off)", ""]
        for ck, v in d.items():
            s = v.get("summary", v) if isinstance(v, dict) else {}
            L.append(f"- {env} env, {Path(ck).parent.parent.name}/{Path(ck).name}: {json.dumps(s)[:400]}")
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="s75_300")
    ap.add_argument("--b", default="r75_399")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tags = [a.a, a.b]
    M = {t: J(E / t / "metrics.json") or {} for t in tags}
    L = [f"# r75 gait and failure analysis: {a.a} vs {a.b}", ""]
    L += section_battery(tags, M) + section_falls(tags) + section_gait(tags) + section_hw_full(a.b)
    L += section_audit(tags) + section_ramps(tags) + section_census()
    txt = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys = _sys
    sys.exit(main())
