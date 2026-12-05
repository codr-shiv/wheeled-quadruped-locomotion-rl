"""Human report of one PBT round: every member vs REF, all evaluation numbers (read-only; not part of the search).

usage: report.py [--config fine_tune/pbt.yaml] [--round R]   -> <hub>/reports/round_RR.md (also printed)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import pbt_core as pc  # noqa: E402

SCEN = ("cruise55", "stopgo", "steer4")


def f(x, n=2):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--round", type=int, default=None)
    a = ap.parse_args()
    C = K.load_cfg(a.config)
    H = K.hub(C)
    st = K.read_json(H / "state.json")
    r = a.round or int(st["round"])
    ref = K.read_metrics(H / "ref" / "metrics.json")
    dec = K.read_json(K.rdir(H, r) / "decision.json") or K.read_json(K.rdir(H, r) / "decision_auto.json")
    pol = {"REF": ref}
    for m in C["members"]:
        pol[m] = K.read_metrics(K.mdir(H, r, m) / "metrics.json")
    ins = {m: K.read_json(K.mdir(H, r, m) / "instruction.json") for m in C["members"]}
    dn = {m: K.read_json(K.mdir(H, r, m) / "done.json") for m in C["members"]}
    names = list(pol)
    L = [f"# PBT round {r}: every member vs REF ({K.now()})", "",
         f"REF = S4V model_3000 (cap {K.read_json(H / 'ref' / 'ref_meta.json')['cap']}). Evaluation: seeds "
         f"{ref['seed0']} x {ref['seeds']} x 3 schedules, broad Terrain.py, law {ref['law']}, exports at the cap with the "
         "wheel lock. F = 2 z_falls + z_speed + 0.5 z_yaw vs REF (noise units); vetoes first, F ranks survivors. Margin checks (gap, hips, wheel position, stance) veto only "
         f"beyond their tolerance {dict((k, v[1]) for k, v in pc.MARGIN_TOL.items())}.", "",
         "## Decision" + ("" if (K.rdir(H, r) / "decision.json").exists() else " (AUTOMATIC proposal; waiting for the user's choice)"),
         "", f"rank (survivors): {dec['rank']}" + (f"; best chosen by the user: {dec.get('best_by_user')}" if dec.get("best_by_user") else ""), ""]
    for m in C["members"]:
        ac = dec["actions"][m]
        row = dec["rows"][m]
        L.append(f"- **{m}** {ins[m]['scales'] or '{}'} from {ins[m]['parent']['kind']}"
                 f"{' ' + ins[m]['parent'].get('member', '') if ins[m]['parent']['kind'] == 'member' else ''}: "
                 f"F {f(row['F'])}; {'vetoed: ' + '; '.join(row['vetoes']) if row['vetoes'] else 'no veto'} -> "
                 f"**{ac['action']}**" + (f" from {ac['parent']} with {ac['scales']}" if ac["action"] != "continue" else "")
                 + (f" ({ac['why']})" if ac.get("why") else "")
                 + (" nudges " + ", ".join(f"{n['group']}{'+' if n['dir'] > 0 else '-'}({n['src']})" for n in ac["nudges"])
                    if ac.get("nudges") else "")
                 + (f"; {len(ac['rejected'])} nudge(s) rejected by rules" if ac.get("rejected") else ""))
    if dec.get("version") == 2:
        tr, md = dec["trust"], dec["model"]
        L += ["", f"Search v2: rules active {dec['rules_active'] or 'none'}; trust {tr['before']} -> {tr['after']} "
              f"(last round's nudges right: model {tr['hit_model']} of {tr['n_model']}, random {tr['hit_random']} of "
              f"{tr['n_random']}); direction model {'active' if md.get('active') else 'inactive'} on {md.get('n_zf')} points"
              + (" (dF/dlog scale: " + ", ".join(f"{g} {v:+.2f}" for g, v in md["grad_F"].items()) + ")"
                 if md.get("active") else "") + "."]
    hdr = "| | " + " | ".join(names) + " |"
    sep = "|---" * (len(names) + 1) + "|"

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(n, pol[n]) for n in names) + " |"

    def fit(n, m, k):
        return "0" if n == "REF" else f(dec["rows"][n][k])
    L += ["", "## Stability and speed on Terrain.py (144 runs each)", "", hdr, sep,
          row("falls / runs", lambda n, m: f"{m['falls']}/{m['runs']}"),
          row("falls Wilson 95 %", lambda n, m: "{:.1f}-{:.1f} %".format(*[100 * x for x in pc.wilson(m['falls'], m['runs'])]))]
    for s in SCEN:
        L += [row(f"{s}: falls / 48", lambda n, m, s=s: str(m["per_scen"][s]["falls"])),
              row(f"{s}: mean speed m/s", lambda n, m, s=s: f(m["per_scen"][s]["v_mean"])),
              row(f"{s}: trips / min", lambda n, m, s=s: f(m["per_scen"][s]["trips_per_min"])),
              row(f"{s}: unrecovered trips", lambda n, m, s=s: str(m["per_scen"][s].get("unrecovered", "-"))),
              row(f"{s}: lowest base height m", lambda n, m, s=s: f(m["per_scen"][s].get("h_min"), 3))]
    L += [row("speed index (mean of 3)", lambda n, m: f(pc.speed_index(m), 3))]
    fr = {n: (K.read_json(K.mdir(H, r, n) / "fresh.json") if n != "REF" else
              K.read_json(H / "ref" / "fresh" / f"r{r:02d}.json")) for n in names}
    if any(fr.values()):
        L += [row("FRESH seeds: falls / runs", lambda n, m: f"{fr[n]['falls']}/{fr[n]['runs']} (seed0 {fr[n]['seed0']})"
                  if fr[n] else "-"),
              row("FRESH seeds: Wilson 95 %", lambda n, m: "{:.1f}-{:.1f} %".format(
                  *[100 * x for x in pc.wilson(fr[n]['falls'], fr[n]['runs'])]) if fr[n] else "-")]
    cmds = sorted({k for m in pol.values() for k in m["probe"]}, key=lambda k: (float(k.split("@")[1][:-2]), float(k.split("@")[0])))
    L += ["", "## Flat speed probe (measured speed at each command, m/s; Q9 top speed = best over commands)", "", hdr, sep]
    L += [row(f"cmd {k.replace('@', ' m/s, ').replace('kg', ' kg')}", lambda n, m, k=k: f(m["probe"].get(k))) for k in cmds]
    L += [row("**top speed 0 kg**", lambda n, m: f(m["top0"])), row("**top speed 10 kg**", lambda n, m: f(m["top10"]))]
    L += ["", "## Deployability audit (xterra2026 law)", "", hdr, sep,
          row("checks passed", lambda n, m: f"{m['audit_pass']}/{m['audit_total']}"),
          row("scenarios with self-contact", lambda n, m: str(m["audit_self_contact"])),
          row("scenarios with a fall", lambda n, m: str(m["audit_falls"])),
          row("turn while driving: yaw error", lambda n, m: f(m["turn_yaw_err"], 3)),
          row("spin in place: worst yaw error", lambda n, m: f(max(m["yaw_stand"].values()) if m["yaw_stand"] else None, 3)),
          row("CoT (mech., 4 / 5 m/s / top)", lambda n, m: f(m["cot"], 3)),
          "", "## Slopes (15 / 20 / 25 deg, 0 and 10 kg) and wheel contacts", "", hdr, sep,
          row("slope falls / scenarios", lambda n, m: f"{m['slope_falls']}/{m['slope_runs']}"),
          row("slope scenarios with self-contact", lambda n, m: str(m["slope_selfc"])),
          row("slope targets met", lambda n, m: f"{m['slope'].get('slope_targets_met')}/{m['slope'].get('slope_targets')}"),
          row("hold at zero command on 25 deg: drift", lambda n, m: f(m["slope"].get("slope_hold_25"), 3)),
          row("same-side wheel contacts (ww_probe)", lambda n, m: str(m["ww_events"])),
          "", "## Fitness and training", "", hdr, sep,
          row("F", lambda n, m: fit(n, m, "F")), row("z falls", lambda n, m: fit(n, m, "zf")),
          row("z speed", lambda n, m: fit(n, m, "zs")), row("z yaw", lambda n, m: fit(n, m, "zt")),
          row("training s/it", lambda n, m: "-" if n == "REF" else f(dn[n].get("s_per_it"))),
          row("training health", lambda n, m: "-" if n == "REF" else str(dn[n].get("health")))]
    rc = {k for k, ok in ref["checks"].items() if ok}
    L += ["", "## Audit checks REF passes that the member fails (critical ones in bold)", ""]
    for m in C["members"]:
        lost = sorted(k for k in rc if not pol[m]["checks"].get(k, False))
        gained = sorted(k for k, ok in pol[m]["checks"].items() if ok and k not in rc)
        cv = pol[m].get("check_values") or {}

        def lab(k, cv=cv, mm=pol[m]):
            rule = k.split("|", 1)[1]
            if rule not in pc.CRITICAL_RULES:
                return k
            val = cv.get(k, [None, None])
            tag = ("VETO" if pc.beyond_tolerance(k, mm) else "within tolerance") if rule in pc.MARGIN_TOL else "VETO"
            return f"**{k}** ({val[0]} vs limit {val[1]}, {tag})"
        L.append(f"- **{m}**: lost {len(lost)}: " + (", ".join(lab(k) for k in lost) or "none") + f"; gained {len(gained)}")
    L += ["", "## Watch them (MuJoCo viewer, real Terrain.py, official leg curve)", "", "```bash"]
    L += [f"$PY train/eval/terrain_view_xt2026.py --model {Path(pol[n]['policy'])} --gamma 1.0   # {n}" for n in names]
    L += ["```", ""]
    out = H / "reports" / f"round_{r:02d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
