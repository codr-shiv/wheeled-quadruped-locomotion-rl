"""Aligned robustness-first scoring & bounds (docs/speed6/robustmaxnew.md) for 33-35 rad/s & o40 hardware.

Reuses stats / audit / torque / ww / selfcol extractors from speedmax.py and check_values / beyond_tolerance from
pbt_core.py. Pure Python (unit-tested in tests/test_robustmaxnew.py).
"""
from __future__ import annotations

import math

import pbt_core as pc
import speedmax as S

GROUPS = S.GROUPS
CLIP = {**S.CLIP, "G5": (0.5, 2.5)}
SPEED_UNIT = 0.05


def _probe_val(probe: dict, v: float, kg: float) -> float:
    for key in (f"{v:g}@{kg:g}kg", f"{float(v):.1f}@{kg:g}kg", f"{float(v):.1f}@{int(kg)}kg"):
        if key in probe:
            return float(probe[key])
    raise KeyError(f"probe missing ({v}, {kg}) in {sorted(probe)}")


def hi_cmds(*probes: dict) -> tuple[float, ...]:
    """High-speed commands scored: 6.0 / 6.5, plus 7.0 and 7.5 when every probe has them (evaluations at cap >= 7.0 /
    7.5; user 2026-12-05: hi75 trained to 7.5). Members evaluated before a command was added fall back to the common set."""
    has = lambda c: all(any(k.startswith((f"{c:g}@", f"{c:.1f}@")) for k in p) for p in probes if p)
    return (6.0, 6.5) + tuple(c for c in (7.0, 7.5) if has(c))


def torque_limit(ref: dict, L: dict) -> float:
    """limits.torque_max: a number (N*m), or "ref" = REF's own measured worst 5 s motor RMS (user 2026-12-04, hi7
    fine-tune: hi7 at cap 7.0 is above 26.5 N*m, so the bound is "not worse than the start model")."""
    t = L["torque_max"]
    return float(ref["torque"]["nm"]) if str(t).strip().lower() == "ref" else float(t)


def speed_tol(L: dict, w: int, kg: float) -> float:
    """Speed tolerance vs REF at wheel speed w (34 / 33 rad/s) and payload kg. limits.speed_{w}_tol (0 kg, and 10 kg
    unless set) and optional limits.speed_{w}_tol_10kg (user 2026-12-05: the 10 kg tolerance after round 3)."""
    base = float(L.get(f"speed_{w}_tol", 0.10 if w == 34 else 0.15))
    return float(L.get(f"speed_{w}_tol_10kg", base)) if kg >= 10.0 else base


def mean_payload_speed(probe: dict, kg: float, cmds=None) -> float:
    cmds = cmds or hi_cmds(probe)
    return sum(_probe_val(probe, c, kg) for c in cmds) / len(cmds)


def F_speed(m: dict, ref: dict) -> float:
    """Weighted speed score vs REF at W=34 (units of 0.05 m/s; 70% 10 kg, 30% 0 kg, spread evenly over the scored
    commands: 6.0 / 6.5 (+ 7.0 at cap 7.0); at 6.0 / 6.5 this is exactly 0.35 / 0.35 / 0.15 / 0.15 as before)."""
    mp, rp = m["probe"], ref["probe"]
    cmds = hi_cmds(mp, rp)
    dv = sum(0.70 / len(cmds) * (_probe_val(mp, c, 10.0) - _probe_val(rp, c, 10.0))
             + 0.30 / len(cmds) * (_probe_val(mp, c, 0.0) - _probe_val(rp, c, 0.0)) for c in cmds)
    return dv / SPEED_UNIT


def R_score(m: dict, ref: dict) -> dict:
    """Continuous robustness index R = R_fall + R_margin (paired vs REF; positive = safer/cleaner than REF)."""
    sc, rs = m["screen"], ref["screen"]
    fr, rf = m.get("fresh"), ref.get("fresh")
    falls_m = sc["falls"] + (fr["falls"] if fr else sc["falls"])
    falls_r = rs["falls"] + (rf["falls"] if rf else rs["falls"])
    ftf_m = sc["fast_trip_falls"] + (fr["fast_trip_falls"] if fr else sc["fast_trip_falls"])
    ftf_r = rs["fast_trip_falls"] + (rf["fast_trip_falls"] if rf else rs["fast_trip_falls"])
    unr_m = sc["unrecovered"] + (fr["unrecovered"] if fr else sc["unrecovered"])
    unr_r = rs["unrecovered"] + (rf["unrecovered"] if rf else rs["unrecovered"])
    r_fall = (2.0 * (falls_r - falls_m) + 1.0 * (ftf_r - ftf_m) + 0.25 * (unr_r - unr_m)
              + 1.0 * (ref["ww"]["ww_fall_after"] - m["ww"]["ww_fall_after"]))

    gap_m = float(m["audit"].get("gap_min") or 0.0)
    gap_r = float(ref["audit"].get("gap_min") or 0.0)
    sc_m = sum(m["selfcol"].values())
    sc_r = sum(ref["selfcol"].values())
    r_margin = ((gap_m - gap_r) / 0.005
                + (float(ref["torque"]["nm"]) - float(m["torque"]["nm"])) / 0.5
                + 0.25 * (m["audit"]["audit_pass"] - ref["audit"]["audit_pass"])
                + 2.0 * (sc_r - sc_m) / max(10.0, 0.1 * sc_r))
    return {"R": r_fall + r_margin, "R_fall": r_fall, "R_margin": r_margin, "F_speed": F_speed(m, ref)}


def vetoes(m: dict, ref: dict, L: dict) -> list[str]:
    """Aligned hardware + robustness bounds (never zero-tolerance micro-bins or cmd 7.0 >= 6.5 traps)."""
    if m.get("eval_failed"):
        return [f"V0 evaluation failed: {m['eval_failed']}"]
    v = []
    if m.get("health") != "ok":
        v.append(f"V6 training health: {m.get('health')}")
    a, ra = m["audit"], ref["audit"]
    if a.get("audit_errors"):
        v.append(f"A audit errors {a['audit_errors']}")
    if a["audit_falls"] > 0 or a["audit_self_contact"] > 0:
        v.append(f"A audit falls {a['audit_falls']} / self-contact {a['audit_self_contact']}")
    if a.get("gap_min") is None or a["gap_min"] < 0.015:
        v.append(f"A min self-clearance gap {a.get('gap_min')} < 0.015 m")
    lost = sorted(k for k, ok in ra["checks"].items() if ok and not a["checks"].get(k, False))
    m_with_cv = {**a, "check_values": m.get("check_values") or a.get("check_values") or {}}
    crit = [k for k in lost if k.split("|", 1)[1] in pc.CRITICAL_RULES and pc.beyond_tolerance(k, m_with_cv)]
    if crit:
        v.append(f"A lost critical audit checks {crit}")
    pass_drop = int(L.get("audit_pass_drop_max", 3))
    if a["audit_pass"] < ra["audit_pass"] - pass_drop:
        v.append(f"A audit {a['audit_pass']} < REF {ra['audit_pass']} - {pass_drop}")
    if a.get("turn_yaw_err") is None or a["turn_yaw_err"] > ra["turn_yaw_err"] + float(L["yaw_tol"]):
        v.append(f"Y turn yaw error {a.get('turn_yaw_err')} > REF {ra['turn_yaw_err']} + {L['yaw_tol']}")

    sl, rsl = m["slope"], ref["slope"]
    if sl["slope_falls"] > 0 or sl["slope_selfc"] > 0:
        v.append(f"S slope falls {sl['slope_falls']} / selfc {sl['slope_selfc']}")
    if sl["slope_targets_met"] < rsl["slope_targets_met"]:
        v.append(f"S slope_targets_met {sl['slope_targets_met']} < REF {rsl['slope_targets_met']}")

    if float(m["torque"]["nm"]) > torque_limit(ref, L):
        t = m["torque"]
        v.append(f"T 5 s motor RMS {t['nm']:.2f} N*m ({t['joint']}, {t['v_cmd']:g} m/s, {t['kg']:g} kg) > "
                 f"{torque_limit(ref, L):g}")

    sc, rs = m["screen"], ref["screen"]
    fall_cap = int(L["fall_cap"])
    if sc["falls"] > fall_cap:
        v.append(f"F screen falls {sc['falls']}/{sc['runs']} > cap {fall_cap}")
    for s in S.SCEN:
        if sc["falls_scen"].get(s, 0) > rs["falls_scen"].get(s, 0) + 2:
            v.append(f"F screen falls_scen[{s}] {sc['falls_scen'].get(s, 0)} > REF {rs['falls_scen'].get(s, 0)} + 2")
    fr, rf = m.get("fresh"), ref.get("fresh")
    if fr is None or rf is None:
        v.append("V0 no fresh-seed screen (member or REF)")
    else:
        fcap = min(int(L.get("fresh_cap", fall_cap + 1)), rf["falls"] + 2)
        if fr["falls"] > fcap:
            v.append(f"F fresh falls {fr['falls']}/{fr['runs']} > {fcap}")
        for tag, mm, rr in (("screen", sc, rs), ("fresh", fr, rf)):
            if mm["trips_per_min"] > float(L.get("trips_ratio", 1.15)) * rr["trips_per_min"] + 1e-6:
                v.append(f"R {tag} trips/min {mm['trips_per_min']:.3f} > "
                         f"{float(L.get('trips_ratio', 1.15)):g} x REF {rr['trips_per_min']:.3f}")
            if mm["unrecovered"] > rr["unrecovered"] + int(L.get("unrecov_tol", 8)):
                v.append(f"R {tag} unrecovered {mm['unrecovered']} > REF {rr['unrecovered']} + {int(L.get('unrecov_tol', 8))}")

    w, rw = m["ww"], ref["ww"]
    if w["ww_fall_after"] > rw["ww_fall_after"]:
        v.append(f"C ww_fall_after {w['ww_fall_after']} > REF {rw['ww_fall_after']}")
    if w["ww_events"] > rw["ww_events"] + 2.0 * math.sqrt(rw["ww_events"] + 1.0) + 2.0:
        v.append(f"C ww_events {w['ww_events']} vs REF {rw['ww_events']} (beyond Poisson noise)")
    sc_m, sc_r = sum(m["selfcol"].values()), sum(ref["selfcol"].values())
    sc_lim = math.ceil(float(L.get("selfcol_ratio", 1.25)) * max(1, sc_r))
    if sc_m > sc_lim:
        v.append(f"C total selfcol {sc_m} > {sc_lim}")

    for kg in (0.0, 10.0):
        tol34 = speed_tol(L, 34, kg)
        cm = hi_cmds(m["probe"], ref["probe"])
        mv = mean_payload_speed(m["probe"], kg, cm)
        rv = mean_payload_speed(ref["probe"], kg, cm)
        if mv < rv - tol34:
            v.append(f"V3 W34 {kg:g}kg speed {mv:.2f} < REF {rv:.2f} - {tol34:.2f}")
    p33, rp33 = m.get("probe33"), ref.get("probe33")
    if p33 and rp33:
        if m.get("probe33_falls", 0) > 0:
            v.append(f"V3 W33 probe falls {m['probe33_falls']} > 0")
        for kg in (0.0, 10.0):
            tol33 = speed_tol(L, 33, kg)
            cm = hi_cmds(p33, rp33)
            mv = mean_payload_speed(p33, kg, cm)
            rv = mean_payload_speed(rp33, kg, cm)
            if mv < rv - tol33:
                v.append(f"V3 W33 {kg:g}kg speed {mv:.2f} < REF {rv:.2f} - {tol33:.2f}")
    return v


def penalty(m: dict, ref: dict, L: dict) -> float:
    """Smooth continuous excess penalty P_pen >= 0 in R units for non-blocking ridge regression."""
    sc = m["screen"]
    fr, rf = m.get("fresh"), ref.get("fresh")
    fresh_lim = (rf["falls"] + 2) if rf else int(L["fall_cap"]) + 1
    fresh_ex = max(0, fr["falls"] - fresh_lim) if fr else 0
    a, ra = m["audit"], ref["audit"]
    audit_floor = ra["audit_pass"] - int(L.get("audit_pass_drop_max", 3))
    sl = m["slope"]
    sp_def = sum(max(0.0, (mean_payload_speed(ref["probe"], kg) - speed_tol(L, 34, kg)) - mean_payload_speed(m["probe"], kg))
                 for kg in (0.0, 10.0))
    return (2.0 * max(0, sc["falls"] - int(L["fall_cap"]))
            + 2.0 * fresh_ex
            + 2.0 * max(0.0, float(m["torque"]["nm"]) - torque_limit(ref, L))
            + 1.0 * max(0, audit_floor - int(a["audit_pass"]))
            + 5.0 * (int(a["audit_falls"]) + int(a["audit_self_contact"])
                     + int(sl["slope_falls"]) + int(sl["slope_selfc"]))
            + 2.0 * (sp_def / SPEED_UNIT))


def rank_members(ok_mids: list[str], scores: dict[str, dict], eps_R: float = 2.5) -> list[str]:
    """Lexicographic ranking: candidates within eps_R of top R tie on robustness and rank by F_speed."""
    if not ok_mids:
        return []
    r_max = max(scores[m]["R"] for m in ok_mids)
    tier1 = sorted((m for m in ok_mids if r_max - scores[m]["R"] <= eps_R),
                   key=lambda m: (-scores[m]["F_speed"], -scores[m]["R"], m))
    tier2 = sorted((m for m in ok_mids if r_max - scores[m]["R"] > eps_R),
                   key=lambda m: (-scores[m]["R"], -scores[m]["F_speed"], m))
    return tier1 + tier2
