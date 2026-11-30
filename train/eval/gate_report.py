"""Gate report on the official leg curve: NEW vs the current BEST, on what the user sees driving.

usage: gate_report.py --best-audit A.json --new-audit B.json --best-terrain T1.json --new-terrain T2.json
                      --best-probe P1.json --new-probe P2.json [--best-model PATH] [--new-model PATH]
Terrain files: terrain_headless.py --out (list of per-run metrics; may hold several models, filtered by path).
Regressions are listed first.
"""
import argparse
import json
import math


def load(p):
    return json.load(open(p)) if p else None


def terrain_stats(rows, model_sub=None):
    if model_sub:
        rows = [r for r in rows if model_sub in r["model"]]
    out = {}
    for sc in sorted({r["scen"] for r in rows}):
        rs = [r for r in rows if r["scen"] == sc]
        rec = sorted(r["rec_med"] for r in rs if r["rec_med"] == r["rec_med"] and r["rec_med"] is not None)
        mins = sum(r["dur"] for r in rs) / 60.0
        out[sc] = {"n": len(rs), "falls": sum(r["fell"] is not None for r in rs),
                   "v_mean": sum(r["v_mean"] for r in rs) / len(rs),
                   "trips_per_min": sum(r["trips"] for r in rs) / max(mins, 1e-9),
                   "rec_med": rec[len(rec) // 2] if rec else float("nan"),
                   "unrecovered": sum(r["rec_unrecovered"] for r in rs),
                   "h_min": min(r["h_min"] for r in rs if r["h_min"] is not None)}
    return out


def probe(rows):
    return {(r["v_cmd"], r["kg"]): r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    for k in ("best-audit", "new-audit", "best-terrain", "new-terrain", "best-probe", "new-probe",
              "best-model", "new-model"):
        ap.add_argument("--" + k, default=None)
    a = ap.parse_args()
    reg, good, rows = [], [], []

    def cmp(label, b, n, higher_better, tol):
        if b is None or n is None or (isinstance(b, float) and math.isnan(b)) or (isinstance(n, float) and math.isnan(n)):
            rows.append(f"  {label:44s} {b!s:>9} -> {n!s:>9}")
            return
        d = n - b
        worse = (d < -tol) if higher_better else (d > tol)
        better = (d > tol) if higher_better else (d < -tol)
        tag = "WORSE" if worse else ("better" if better else "same")
        line = f"  {label:44s} {b:9.3f} -> {n:9.3f}  {tag}"
        rows.append(line)
        (reg if worse else good if better else []).append(line)

    # ---- Terrain (what the user sees driving) ----
    tb, tn = load(a.best_terrain), load(a.new_terrain)
    if tb and tn:
        sb = terrain_stats(tb, a.best_model)
        sn = terrain_stats(tn, a.new_model)
        rows.append("Terrain.py, official curve (gamma 1):")
        for sc in sorted(set(sb) & set(sn)):
            B, N = sb[sc], sn[sc]
            cmp(f"{sc} falls (/{N['n']})", float(B["falls"]), float(N["falls"]), False, 0.5)
            cmp(f"{sc} mean speed m/s", B["v_mean"], N["v_mean"], True, 0.05)
            cmp(f"{sc} trips / min", B["trips_per_min"], N["trips_per_min"], False, 0.3)
            cmp(f"{sc} back to speed after trip, median s", B["rec_med"], N["rec_med"], False, 0.2)
            cmp(f"{sc} min height m", B["h_min"], N["h_min"], True, 0.02)
    # ---- flat speed probe ----
    pb, pn = load(a.best_probe), load(a.new_probe)
    if pb and pn:
        PB, PN = probe(pb), probe(pn)
        rows.append("Flat speed probe, official curve:")
        for key in sorted(set(PB) & set(PN)):
            B, N = PB[key], PN[key]
            cmp(f"vx at cmd {key[0]} / {key[1]:.0f} kg", B["vx_mean"], N["vx_mean"], True, 0.05)
            if key[0] >= 5.0:
                cmp(f"leg power W at cmd {key[0]} / {key[1]:.0f} kg",
                    B["calf"]["power_w"] + B["thigh"]["power_w"] + B["hip"]["power_w"],
                    N["calf"]["power_w"] + N["thigh"]["power_w"] + N["hip"]["power_w"], False, 10.0)
                cmp(f"calf speed p95 / DC no-load at cmd {key[0]} / {key[1]:.0f} kg",
                    B["calf"]["speed_p95"], N["calf"]["speed_p95"], False, 0.03)
    # ---- audit ----
    ab, an = load(a.best_audit), load(a.new_audit)
    if ab and an:
        kb = {(c["scenario"], c["rule"]): c for c in ab["checks"]}
        kn = {(c["scenario"], c["rule"]): c for c in an["checks"]}
        nb, nn = sum(c["pass"] for c in ab["checks"]), sum(c["pass"] for c in an["checks"])
        rows.append(f"Audit, official curve: {nb}/{len(ab['checks'])} -> {nn}/{len(an['checks'])}")
        for k in kb:
            if k in kn and kb[k]["pass"] != kn[k]["pass"]:
                line = f"  {'LOST' if kb[k]['pass'] else 'GAIN'} {k[0]} | {k[1]}: {kb[k]['value']} -> {kn[k]['value']}"
                rows.append(line)
                (reg if kb[k]["pass"] else good).append(line)
        for s in ("push_moving_1mps", "push_moving_3mps", "push_moving_5mps", "turn_3mps_0.8", "top_speed_0kg",
                  "top_speed_10kg", "fwd_5mps"):
            if s in ab["results"] and s in an["results"]:
                cmp(f"audit {s} vx", ab["results"][s].get("vx_mean", float("nan")),
                    an["results"][s].get("vx_mean", float("nan")), True, 0.05)
                cmp(f"audit {s} leg power W", ab["results"][s].get("leg_power_w", float("nan")),
                    an["results"][s].get("leg_power_w", float("nan")), False, 10.0)
        for k in kb:   # turn / yaw / vy tracking values
            if k in kn and k[1].startswith("tracks"):
                cmp(f"audit {k[0]} {k[1]} (err)", float(kb[k]["value"]), float(kn[k]["value"]), False, 0.01)
    print("REGRESSIONS:" if reg else "REGRESSIONS: none")
    for l in reg:
        print(l)
    print("IMPROVEMENTS:" if good else "IMPROVEMENTS: none")
    for l in good:
        print(l)
    print("\nFULL TABLE (best -> new):")
    for l in rows:
        print(l)


if __name__ == "__main__":
    main()
