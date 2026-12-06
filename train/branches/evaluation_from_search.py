"""logs/eval/EVALUATION.md (endterm guidelines section 2: speed, CoT, push recovery, payload) for an FT stage from the
fine-tune search's own evaluation of its selected checkpoint (FT1: GPU3's records in
logs/finetune/FT1/gpu3_r01_m1/eval), and the evidence files next to it.

Used until the submission battery (train/branches/eval_ft.py, run by `train/run_all.py --export`) has been run on the
stage; that battery then rewrites logs/eval/. The search evaluated the exported policy (same wrappers as final.pt) with
the wheels capped at 34 rad/s (XT_EVAL_WHEEL_WMAX=34; speed probes also at 33 / 35 rad/s).

usage: evaluation_from_search.py [FT1]
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ft = sys.argv[1] if len(sys.argv) > 1 else "FT1"
    G = sorted((REPO / "logs" / "finetune" / ft).glob("gpu3_*"))[-1]
    E = G / "eval"
    M = json.load(open(G / "metrics.json"))
    gate = E / "S4V" / "gates" / Path(M["ckpt"]).stem.split("_")[1]
    A = json.load(open(gate / "audit" / "audit.json"))
    res = A["results"]
    scr, fre = json.load(open(E / "terrain288.json")), json.load(open(E / "fresh_800.json"))
    sp = {k: json.load(open(E / f"speedprobe_{k}.json")) for k in ("hi", "33", "35")}
    tq = json.load(open(E / "torque_rms.json"))
    sl = json.load(open(gate / "slope" / "audit.json"))["results"]
    import torch
    sd = torch.load(REPO / "logs" / "finetune" / ft / "selected" / Path(M["ckpt"]).name, map_location="cpu",
                    weights_only=False)["actor_state_dict"]
    std = float(next(v for k, v in sd.items() if "std" in k).mean())
    out = REPO / "logs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    rel =lambda p: p.relative_to(REPO)   # noqa: E731
    L = ["# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m)", "",
         f"`final.pt` = `logs/finetune/{ft}/selected/{Path(M['ckpt']).name}` ({ft}, `docs/finetune/{ft}.md`), with the "
         "command clamp (vx -1.5..7.0, vy +-1.0, wz +-1.5), lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 "
         "and the zero-command wheel lock. Source: the fine-tune search's evaluation of the exported checkpoint, wheels "
         f"capped at 34 rad/s (`{rel(E)}`; deploy audit and slopes in `{rel(gate)}`). Written by "
         "`train/branches/evaluation_from_search.py`; `python train/run_all.py --export` replaces it with the full "
         "submission battery (`train/branches/eval_ft.py`).", "",
         "## Summary", "", "| measure | final.pt |", "|---|---|",
         f"| mean action std | {std:.2f} |",
         f"| Terrain.py broad screen falls, 10 kg at a corner + random per-wheel friction (seeds 200+ / fresh 800+) | "
         f"{sum(1 for r in scr if r['fell'])}/{len(scr)} + {sum(1 for r in fre if r['fell'])}/{len(fre)} |",
         f"| deploy audit checks passed | {sum(c['pass'] for c in A['checks'])}/{len(A['checks'])} |",
         f"| slope battery falls (15 / 20 / 25 deg) | {sum(1 for v in sl.values() if v.get('fell'))}/{len(sl)} |",
         f"| worst 5 s thigh RMS torque (N.m), 0 / 10 kg at 5.5-7.0 m/s | "
         f"{max(r['thigh']['win5s_rms_nm'] for r in tq if 'thigh' in r):.2f} |", "",
         "## Speed (flat ground, m/s; command ramped from rest, mean over 5-12 s)", "",
         "| command | 0 kg (34 rad/s) | 10 kg (34 rad/s) | 0 kg (33 rad/s) | 10 kg (33 rad/s) | 0 kg (35 rad/s) | 10 kg (35 rad/s) |",
         "|---|---|---|---|---|---|---|"]
    cell = lambda k, v, kg: next((f"{r['vx_mean']:.2f}" for r in sp[k] if abs(r["v_cmd"] - v) < 1e-6 and r["kg"] == kg and "vx_mean" in r), "-")   # noqa: E731
    for v in sorted({float(r["v_cmd"]) for r in sp["hi"]}):
        L.append(f"| {v:g} | " + " | ".join(cell(k, v, kg) for k in ("hi", "33", "35") for kg in (0.0, 10.0)) + " |")
    for t in ("top_speed_0kg", "top_speed_10kg"):
        if t in res:
            L.append(f"\nAudit `{t}` (ramp to 8 m/s): mean {res[t]['vx_mean']:.2f} m/s.")
    L += ["", "## Cost of transport (mechanical, deploy audit, flat)", "", "| scenario | speed m/s | CoT |", "|---|---|---|"]
    for t in ("fwd_1mps", "fwd_2mps", "fwd_3mps", "fwd_4mps", "fwd_5mps", "top_speed_0kg", "top_speed_10kg"):
        if t in res and res[t].get("cot_mech") is not None:
            L.append(f"| {t} | {res[t]['vx_mean']:.2f} | {res[t]['cot_mech']:.3f} |")
    L += ["", "## Push recovery (deploy audit: 250 N pushes / kicks, standing with 10 kg and moving)", "",
          "| scenario | fell | max tilt (deg) |", "|---|---|---|"]
    for t in sorted(k for k in res if "push" in k or "kick" in k):
        L.append(f"| {t} | {'yes' if res[t].get('fell') else 'no'} | {math.degrees(res[t].get('max_tilt_rad', 0.0)):.1f} |")
    L += ["", "## Lateral and yaw tracking (deploy audit)", "", "| scenario | vx | vy | wz | fell |", "|---|---|---|---|---|"]
    for t in sorted(k for k in res if k.startswith(("lat_", "yaw_", "turn_"))):
        r = res[t]
        L.append(f"| {t} | {r['vx_mean']:.2f} | {r['vy_mean']:.2f} | {r['wz_mean']:.2f} | {'yes' if r.get('fell') else 'no'} |")
    corner = {}
    for r in scr + fre:
        sx, sy = r["dr"]["corner"]
        k = ("front" if sx > 0 else "rear") + ("-left" if sy > 0 else "-right")
        corner.setdefault(k, [0, 0])
        corner[k][1] += 1
        corner[k][0] += bool(r["fell"])
    pl = scr[0]["dr"]["spec"]
    L += ["", f"## Payload ({pl['payload_kg']:g} kg at a corner: +-{pl['corner_xy'] * 100:g} cm in x and y, "
              f"+{pl['payload_dz'] * 100:g} cm in z; Terrain.py screen + fresh seeds, {len(scr) + len(fre)} runs)", "",
          "| payload corner | falls / runs |", "|---|---|"]
    for k, (n_f, n) in sorted(corner.items()):
        L.append(f"| {k} | {n_f}/{n} |")
    if "stand_10kg" in res:
        L.append(f"\nAudit `stand_10kg`: fell {'yes' if res['stand_10kg'].get('fell') else 'no'}.")
    (out / "EVALUATION.md").write_text("\n".join(L) + "\n")
    for src, dst in ((G / "metrics.json", "metrics_final.json"), (gate / "audit" / "audit.json", "audit.json"),
                     (E / "speedprobe_hi.json", "speedprobe.json"), (E / "terrain288.json", "terrain_screen288.json"),
                     (E / "fresh_800.json", "terrain_fresh288.json"), (gate / "slope" / "audit.json", "slope_audit.json"),
                     (E / "torque_rms.json", "torque_rms.json")):
        shutil.copy2(src, out / dst)
    print(out / "EVALUATION.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
