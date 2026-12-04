"""speedmax scoring (docs/speed6/SPEEDMAX_METHOD.md; user 2026-12-02): rank by speed, every robustness measure a veto.

Pure (no torch / mjlab / numpy): plain dicts in, JSON-serialisable dicts out; unit-tested in tests/test_speedmax.py.

User's rules, verbatim essentials:
  * "the fall can be maximum 6/288" on the same 288-run screen as X2 (seeds 200-295; X2 = 5/288);
  * "all other robustness measures should not go down" than the current model, "not compromised at any cost";
  * collision limits; "keep the torque max to be 26.12 instead of 27.2" (worst 5 s motor-side RMS, X2 27.24 N*m);
  * among the members that pass, the fastest wins.

Falls family (any count of falls): total <= cap on the screen; because one extra fall may land anywhere, every
breakdown of the falls (per scenario, per payload corner, gate 144 = seeds 200-247, 72-run subset = seeds 200-223,
falls after a trip at >= 4.5 m/s) may exceed REF's by at most cap - REF falls (1 for X2). On the fresh seeds the
same: total <= REF_fresh + (cap - REF screen falls), breakdowns likewise.
Every other measure: strictly not worse than REF (no noise allowance), on the screen and on the fresh seeds.
The trip formulas are train/eval/fall_diagnosis.py's (they reproduce the user's X2 table exactly).
"""
from __future__ import annotations

import statistics
from collections import Counter

GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6")   # fine_tune_speed: + G6 = knee_wall weight
CLIP = {"G1": (0.25, 4.0), "G2": (0.25, 4.0), "G3": (0.25, 4.0), "G4": (0.25, 4.0), "G5": (0.5, 2.0), "G6": (0.25, 2.0)}
SCEN = ("cruise55", "steer4", "stopgo")
CORNERS = ("front-left", "front-right", "rear-left", "rear-right")
FAST_TRIP = 4.5                    # m/s: "chance a trip at >= 4.5 m/s becomes a fall" (fall_diagnosis band 4.5-+)
GATE_SEEDS, SUB72_SEEDS = 48, 24   # gate 144 = first 48 seeds of the 288 (identical runs), 72-run subset = first 24
SPEED_UNIT = 0.05                  # m/s per F unit (margin 2 = 0.1 m/s backjump, min_gain 1 = 0.05 m/s stall rule)
GAP_BANDS = ("<0.2", "<0.25")      # ww_probe near-miss shares checked (wheel-centre distance)
JOINTS = ("hip", "thigh", "calf")


# --------------------------------------------------------------------------- #
# Measures.
# --------------------------------------------------------------------------- #
def corner(r: dict) -> str:
    sx, sy = r["dr"]["corner"]
    return ("front" if sx > 0 else "rear") + ("-left" if sy > 0 else "-right")


def stats(rows: list[dict], seed0: int) -> dict:
    """Every robustness number of one Terrain.py screen (= fall_diagnosis.py's formulas)."""
    F = [r for r in rows if r["fell"]]
    mins = sum(float(r["dur"]) for r in rows) / 60.0
    fast_trips = fast_falls = 0
    for r in rows:
        sp = r.get("trip_speeds") or []
        for i, v in enumerate(sp):
            if v >= FAST_TRIP:
                fast_trips += 1
                if r["fell"] and i == len(sp) - 1:   # the last trip of a fallen run is the fall's trip
                    fast_falls += 1
    trips = sum(int(r["trips"]) for r in rows)
    return {"runs": len(rows), "falls": len(F), "seed0": seed0,
            "falls_scen": {s: sum(1 for r in F if r["scen"] == s) for s in SCEN},
            "falls_corner": {c: n for c, n in sorted(Counter(corner(r) for r in F).items())},
            "falls_gate144": sum(1 for r in F if int(r["seed"]) < seed0 + GATE_SEEDS),
            "falls_sub72": sum(1 for r in F if int(r["seed"]) < seed0 + SUB72_SEEDS),
            "trips": trips, "trips_per_min": trips / mins if mins else 0.0,
            "fast_trips": fast_trips, "fast_trip_falls": fast_falls,
            "unrecovered": sum(int(r.get("rec_unrecovered") or 0) for r in rows),
            "fall_time_median": statistics.median(float(r["fell"]) for r in F) if F else None}


def speed_objective(probe: list[dict], cmds=(6.5, 7.0), payloads=(0.0, 10.0)) -> float:
    """Mean flat speed (speed_probe vx_mean) over cmd 6.5 / 7.0 x 0 / 10 kg."""
    v = [float(r["vx_mean"]) for r in probe if any(abs(float(r["v_cmd"]) - c) < 1e-6 for c in cmds)
         and any(abs(float(r["kg"]) - k) < 1e-6 for k in payloads)]
    if len(v) != len(cmds) * len(payloads):
        raise ValueError(f"speed probe has {len(v)} of the {len(cmds) * len(payloads)} rows needed")
    return sum(v) / len(v)


def torque_max(rows: list[dict]) -> dict:
    """Worst 5 s sliding-window motor-side RMS over every run and leg joint type (torque_rms_probe.py)."""
    best = {"nm": -1.0}
    for r in rows:
        for j in JOINTS:
            x = float(r[j]["win5s_rms_nm"])
            if x > best["nm"]:
                best = {"nm": x, "joint": j, "v_cmd": float(r["v_cmd"]), "kg": float(r["kg"])}
    return best


def ww_fields(d: dict) -> dict:
    """Same-side wheel contacts (ww_probe.py): events, events followed by a fall within 1 s, near-miss shares."""
    ev = d["events"]
    shares = {}
    for band, h in d.get("gap_hist", {}).items():
        tot = float(h.get("<9.0", 0)) or 1.0
        shares[band] = {b: float(h.get(b, 0)) / tot for b in GAP_BANDS}
    return {"ww_events": len(ev), "ww_fall_after": sum(1 for e in ev if e.get("fell_within_s") is not None),
            "ww_share": shares}


def selfcol_fields(d: dict) -> dict:
    """selfcol_probe.py summary of the (single) checkpoint: self-contact counts per kind."""
    res = next(iter(d.values())) if "summary" not in d else d
    s = dict(res["summary"])
    s.pop("robot_steps", None)
    return {k: int(v) for k, v in sorted(s.items())}


def audit_fields(a: dict) -> dict:
    checks = {f"{c['scenario']}|{c['rule']}": bool(c["pass"]) for c in a["checks"]}
    gaps = [c["value"] for c in a["checks"] if c["rule"] == "self-clearance gap" and c.get("value") is not None]
    turn = [c["value"] for c in a["checks"] if c["rule"] == "tracks wz" and c["scenario"].startswith("turn")]
    return {"audit_pass": sum(checks.values()), "audit_total": len(checks), "checks": checks,
            "audit_falls": sum(1 for r in a["results"].values() if r.get("fell")),
            "audit_self_contact": sum(1 for r in a["results"].values() if r.get("self_contact_ticks")),
            "gap_min": min(gaps) if gaps else None, "turn_yaw_err": float(turn[0]) if turn else None,
            "audit_errors": sorted((a.get("errors") or {}).keys())}


# --------------------------------------------------------------------------- #
# Score and vetoes.
# --------------------------------------------------------------------------- #
def F(m: dict, ref: dict) -> float:
    """Speed in noise units vs REF (positive = faster)."""
    return (float(m["speed"]) - float(ref["speed"])) / SPEED_UNIT


def _falls_family(tag: str, m: dict, ref: dict, extra: int, cap: int | None) -> list[str]:
    v = []
    if cap is not None and m["falls"] > cap:
        v.append(f"{tag} falls {m['falls']}/{m['runs']} > cap {cap}")
    if cap is None and m["falls"] > ref["falls"] + extra:
        v.append(f"{tag} falls {m['falls']}/{m['runs']} > REF {ref['falls']} + {extra}")
    for k in ("falls_gate144", "falls_sub72", "fast_trip_falls"):
        if m[k] > ref[k] + extra:
            v.append(f"{tag} {k} {m[k]} > REF {ref[k]} + {extra}")
    for fam in ("falls_scen", "falls_corner"):
        for key in sorted(set(m[fam]) | set(ref[fam])):
            if m[fam].get(key, 0) > ref[fam].get(key, 0) + extra:
                v.append(f"{tag} {fam}[{key}] {m[fam].get(key, 0)} > REF {ref[fam].get(key, 0)} + {extra}")
    return v


def _trips(tag: str, m: dict, ref: dict) -> list[str]:
    v = []
    if m["trips_per_min"] > ref["trips_per_min"]:
        v.append(f"{tag} trips/min {m['trips_per_min']:.3f} > REF {ref['trips_per_min']:.3f}")
    if m["unrecovered"] > ref["unrecovered"]:
        v.append(f"{tag} unrecovered trips {m['unrecovered']} > REF {ref['unrecovered']}")
    return v


def vetoes(m: dict, ref: dict, L: dict) -> list[str]:
    """Every bound of the method. L = config `limits`: fall_cap (6), torque_max (26.12), yaw_tol (0.03)."""
    if m.get("eval_failed"):
        return [f"V0 evaluation failed: {m['eval_failed']}"]
    v = []
    if m.get("health") != "ok":
        v.append(f"V6 training health: {m.get('health')}")
    sc, rs = m["screen"], ref["screen"]
    cap = int(L["fall_cap"])
    extra = max(0, cap - rs["falls"])
    v += ["F " + x for x in _falls_family("screen", sc, rs, extra, cap)]
    v += ["R " + x for x in _trips("screen", sc, rs)]
    if m.get("fresh") is None or ref.get("fresh") is None:
        v.append("V0 no fresh-seed screen (member or REF)")
    else:
        v += ["F " + x for x in _falls_family("fresh", m["fresh"], ref["fresh"], extra, None)]
        v += ["R " + x for x in _trips("fresh", m["fresh"], ref["fresh"])]
    a, ra = m["audit"], ref["audit"]
    if a["audit_errors"]:
        v.append(f"A audit errors {a['audit_errors']}")
    if a["audit_falls"] > ra["audit_falls"] or a["audit_self_contact"] > ra["audit_self_contact"]:
        v.append(f"A audit falls {a['audit_falls']} / self-contact scenarios {a['audit_self_contact']} > REF "
                 f"{ra['audit_falls']} / {ra['audit_self_contact']}")
    lost = sorted(k for k, ok in ra["checks"].items() if ok and not a["checks"].get(k, False))
    if lost:
        v.append(f"A lost audit checks REF passes: {lost}")
    if ra["gap_min"] is not None and (a["gap_min"] is None or a["gap_min"] < ra["gap_min"]):
        v.append(f"C audit min self-clearance gap {a['gap_min']} < REF {ra['gap_min']}")
    if a["turn_yaw_err"] is None or a["turn_yaw_err"] > ra["turn_yaw_err"] + float(L["yaw_tol"]):
        v.append(f"Y turn yaw error {a['turn_yaw_err']} > REF {ra['turn_yaw_err']} + {L['yaw_tol']}")
    s, rsl = m["slope"], ref["slope"]
    for k, worse in (("slope_falls", 1), ("slope_selfc", 1), ("slope_targets_met", -1)):
        if (s[k] - rsl[k]) * worse > 0:
            v.append(f"S {k} {s[k]} vs REF {rsl[k]}")
    w, rw = m["ww"], ref["ww"]   # REF's GPU probes: the max over its repeated runs (ref["ww"] is built that way)
    for k in ("ww_events", "ww_fall_after"):
        if w[k] > rw[k]:
            v.append(f"C {k} {w[k]} > REF {rw[k]}")
    for band, sh in rw["ww_share"].items():
        for b, x in sh.items():
            y = w["ww_share"].get(band, {}).get(b)
            if y is None or y > x:
                v.append(f"C near-miss share {band} m/s {b} m {y} > REF {x}")
    for kind in sorted(set(m["selfcol"]) | set(ref["selfcol"])):
        if m["selfcol"].get(kind, 0) > ref["selfcol"].get(kind, 0):
            v.append(f"C self-contacts {kind} {m['selfcol'].get(kind, 0)} > REF {ref['selfcol'].get(kind, 0)}")
    if m["torque"]["nm"] > float(L["torque_max"]):
        t = m["torque"]
        v.append(f"T 5 s motor RMS {t['nm']:.2f} N*m ({t['joint']}, {t['v_cmd']:g} m/s, {t['kg']:g} kg) > "
                 f"{float(L['torque_max']):g}")
    return v


def ref_bounds(runs: list[dict]) -> dict:
    """REF's metrics with its GPU-probe fields (ww, selfcol) replaced by the max over repeated runs, so REF never
    fails its own bound through GPU nondeterminism. runs[0] is the record of the first evaluation."""
    out = dict(runs[0])
    ww = [r["ww"] for r in runs]
    out["ww"] = {"ww_events": max(x["ww_events"] for x in ww), "ww_fall_after": max(x["ww_fall_after"] for x in ww),
                 "ww_share": {band: {b: max(x["ww_share"].get(band, {}).get(b, 0.0) for x in ww) for b in GAP_BANDS}
                              for band in ww[0]["ww_share"]}}
    kinds = set().union(*(r["selfcol"] for r in runs))
    out["selfcol"] = {k: max(r["selfcol"].get(k, 0) for r in runs) for k in sorted(kinds)}
    out["ref_repeats"] = len(runs)
    return out


def rank_key(mid: str, m: dict, f: float) -> tuple:
    """Fastest first; ties: fewer screen falls, fewer trips per minute, name."""
    return (-f, m["screen"]["falls"], m["screen"]["trips_per_min"], mid)
