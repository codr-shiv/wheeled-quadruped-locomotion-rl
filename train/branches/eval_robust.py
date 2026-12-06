"""Robustness gate of a fine-tune stage (FT2.., docs/finetune/FT2.md): the r75 gate (final_submission branch,
r75/eval_r75.py, 2026-12-06) generalised to any FT stage and judged on falls, self-collisions and wheel side / rim
contact.

Battery per checkpoint (same seeds for every checkpoint, start included; steps whose output exists are skipped):
  * train/branches/eval_actionreduction.py: export with the shipped wrappers (clamp vx -1.5..<cap>, lateral 2.943,
    heading hold 2.0, wheel lock); Terrain.py broad screen 288 (seed 200) + fresh 288 (seed 300), 10 kg at a corner,
    random per-wheel friction; flat speed probe 0 / 10 kg; deploy audit (self-contact scenarios, CoT, pushes);
    slopes 15-25 deg; torque RMS; organiser step commands 0 / 10 kg;
  * lat20: the broad screen with every sensor one 20 ms tick late (288 runs from seed 200);
  * hw: train/eval/hw_readiness_eval.py on HW_SCEN = every descent / 3D ramp / incline-braking scenario of the suite
    (HW_DOWNHILL) + r75's self-collision / payload subset;
  * wheel: train/eval/wheel_contact_probe.py (side / rim / tread wheel contacts -> fall within 2 s, 96 runs);
  * yaw: train/eval/yaw_step_probe.py (report only);
  * census (--census, GPU): train/eval/selfcol_probe.py in the stage's training env (self-contacts / falls; coarse,
    +-40 between repeats of one checkpoint: tie-break and report only).

usage:
  eval_robust.py eval <FT> <tag> <ckpt.pt> [--cap 7.0] [--workers 12] [--census]
      -> logs/finetune/<FT>/eval/<tag>/metrics.json   (evaluate the start checkpoint the same way, e.g. FT1_300)
  eval_robust.py select <FT> --start FT1_300 --cands FT2a_300 FT2a_399 ...
      Vetoes = every problem seen in the r75 rounds (final_submission WHEEL34.md, 2026-12-06), each vs the start:
        - stall: any 10 kg organiser step-from-standstill cell < 0.8 x start, or any cell (flat probe / organiser)
          the robot fell in;
        - speed loss: a flat-probe cell < start - 0.10 or an organiser cell < start - 0.15, unless it tracks the
          command at least as closely as the start (|v - min(cmd, cap)| <= start's; r75l's false veto: the start
          overshot a 3.0 command); mean flat-probe change < -0.05; obstacle speeds < min(start - 0.15, 3.0);
        - audit passes < start - 3, new audit fall / self-contact scenarios, slope falls > start, worst 5 s thigh RMS
          > start + 0.5 N.m (eval_actionreduction);
        - new hw-suite failure (WFR_26 infeasible: report only);
        - +20 ms falls > start + 2;
        - yaw at speed: step ratio at 4 or 5.5 m/s < start - 0.05, or a yaw-probe fall the start did not have;
        - wheel tipped onto its side face on the floor: onsets > 1.3 x start + 5;
        - census (when both have one): self-contacts or falls > 1.3 x start (+-40 repeat noise);
      targets: falls (screen + fresh + 20 ms) strictly below the start's; side + rim obstacle contact -> fall rate <=
      the start's; downhill / ramp hw scenarios (HW_DOWNHILL, 43) failed: strictly fewer than the start's when the
      start fails any.
      Among passers: fewest falls, then most hw scenarios fixed, then lowest side + rim -> fall rate, then fewest
      census self-contacts, then the earlier checkpoint. Writes eval/selection.json and, when one passes,
      logs/finetune/<FT>/selection.json {"selected": N}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))   # this repo's code first, never the env's editable xterra_loco install
sys.path.insert(0, str(REPO / "train" / "branches"))
import eval_actionreduction as AR  # noqa: E402

FTD = REPO / "logs" / "finetune"
LAT_SEED0 = 200
LIMITS = {k: v for k, v in AR.LIMITS.items() if k != "std_max"}
LIMITS["obstacle_floor"] = 3.0          # r75 (user 2026-12-06): obstacle speed passes at >= start - 0.15 OR >= 3.0
LIMITS["contact_rate_tol"] = 0.0        # side + rim -> fall rate <= start + this
LIMITS["lat20_extra_falls_max"] = 2     # +20 ms screen falls <= start + this
LIMITS["yaw_ratio_drop"] = 0.05         # yaw step ratio at 4 / 5.5 m/s >= start - this
LIMITS["tip_ratio"], LIMITS["tip_abs"] = 1.3, 5    # wheel tipped onto its side face: <= ratio x start + abs
LIMITS["census_ratio"] = 1.3            # GPU census self-contacts / falls <= ratio x start
# downhill / ramp set (user 2026-12-06: "the bot falls while going downhill"): every hw-suite scenario with a descent,
# a 3D ramp (crest / transitions) or braking on an incline (43, listed by train/eval/hw_readiness/scenarios.py)
HW_DOWNHILL = ["SLP_05", "SLP_06", "SLP_07", "SLP_08", "SLP_09", "SLP_10", "SLP_11", "SLP_12", "SLP_13", "TIP_08",
               "ACT_13", "HRD_05", "HRD_06", "HRD_07", "HRD_08", "BDC_06", "BDC_07", "HSS_08", "RPO_10", "RMP_02",
               "RMP_03", "RMP_04", "RMP_06", "RMP_09", "RMP_13", "RMP_18", "RMP_19", "RMP_21", "RMP_22", "LAT_13",
               "TRQ_08", "TRQ_12", "TRQ_19", "TRQ_20", "CMB_01", "CMB_02", "CMB_07", "CMB_08", "CMB_11", "CMB_18",
               "ADV_02", "WFR_25", "WFR_26"]
# r75's subset (self-collision / payload scenarios S75 failed on 2026-12-05) + the downhill set
HW_SCEN = sorted(set(["CMD_05", "WRP_08", "CMB_05", "CMB_07", "CMP_13", "HSS_03", "WFR_25", "WFR_26", "ACT_13",
                      "TRQ_19"]) | set(HW_DOWNHILL))
HW_INFEASIBLE = {"WFR_26"}   # 25 deg downhill braking at mu 0.25 < tan 25 = 0.47: slides whatever the policy does
PY = sys.executable
CAP = [7.0]


def stage_setup(ft: str, cap: float) -> Path:
    AR.EVAL_DIR = FTD / ft / "eval"
    AR.EXPORT[AR.EXPORT.index("--vx-max") + 1] = f"{cap:g}"
    CAP[0] = float(cap)
    return AR.EVAL_DIR


def _run(cmd: list, log: Path, ok_codes: tuple = (0,), env: dict | None = None) -> None:
    with open(log, "w") as fp:
        r = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=fp, stderr=subprocess.STDOUT,
                           env={**os.environ, "OMP_NUM_THREADS": "1", **(env or {})})
    if r.returncode not in ok_codes:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(map(str, cmd))} (see {log})")


def lat20(tag: str, W: int) -> dict:
    O = AR.EVAL_DIR / tag
    out = O / "lat20_screen288.json"
    if not out.exists():
        os.environ.setdefault("XT_PIPE_DIR", str(O))
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = rp.load_cfg()
        P["gates"]["workers"] = W
        rp.terrain([O / "export" / "final.pt"], out, 96, LAT_SEED0, P, extra_env={"XT_OBS_DELAY_TICKS": "1"},
                   sweep=True, stage="final")
    rows = json.load(open(out)) if out.exists() else []
    if not rows:
        raise SystemExit(f"{out}: no runs (invalid +20 ms screen)")
    return {"falls_lat20": sum(1 for r in rows if r["fell"]), "runs_lat20": len(rows)}


def hw(tag: str, W: int) -> dict:
    """hw_readiness_eval.py on HW_SCEN; exit 2 = its SAFETY_FAIL verdict (a result, not a crash)."""
    O = AR.EVAL_DIR / tag
    log = O / "hw.log"
    if not (log.exists() and "FINAL SAFETY VERDICT" in log.read_text()):
        ex = O / "export"
        _run([PY, "train/eval/hw_readiness_eval.py", "--policy", ex / "final.pt", "--deploy", ex / "deploy.yaml",
              "--actuator-model", "xterra2026", "--scenarios", *HW_SCEN, "--workers", min(W, 8), "--out", O / "hw"],
             log, ok_codes=(0, 1, 2))
    txt = log.read_text()
    if "FINAL SAFETY VERDICT" not in txt:
        raise SystemExit(f"{log}: hw evaluator did not finish")
    failed = sorted({l.split("]", 1)[1].split()[0] for l in txt.splitlines() if l.strip().startswith("[FAIL")})
    verdict = [l for l in txt.splitlines() if "FINAL SAFETY VERDICT" in l][-1].split(":")[-1].strip()
    return {"hw_failed": failed, "hw_scen": HW_SCEN, "hw_verdict": verdict}


def extras(tag: str, W: int) -> dict:
    O = AR.EVAL_DIR / tag
    ex = O / "export"
    if not (O / "wheel_contact.json").exists():
        _run([PY, "train/eval/wheel_contact_probe.py", ex / "final.pt", "--out", O / "wheel_contact.json",
              "--seeds", 32, "--workers", W], O / "wheel_contact.log")
    if not (O / "yaw.json").exists():
        _run([PY, "train/eval/yaw_step_probe.py", ex, "--out", O / "yaw.json", "--workers", min(W, 8)], O / "yaw.log")
    return {"wheel_contact": json.load(open(O / "wheel_contact.json"))["summary"],
            "yaw": json.load(open(O / "yaw.json"))["summary"]}


def census(ft: str, tag: str, ck: Path, cap: float) -> dict:
    """GPU self-collision census in the stage's training env (configs/branches/<FT>.yaml, task E2E-PBT)."""
    O = AR.EVAL_DIR / tag
    out = O / "selfcol_census.json"
    if not out.exists():
        _run([PY, "train/eval/selfcol_probe.py", "--task", "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT", "--ckpt", ck,
              "--num-envs", 1024, "--steps", 1000, "--out", out], O / "selfcol_census.log",
             env={"OMP_NUM_THREADS": "4", "XT_E2E_CONFIG": str(REPO / "configs" / "branches" / f"{ft}.yaml"),
                  "XT_E2E_CAP": f"{cap:g}", "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json"),
                  "XT_CARRY_CURRICULUM": "1", "XT_WHEEL_ERA": "w35"})
    r = next(iter(json.load(open(out)).values()))   # {ckpt: {events, falls_total, robot_steps, summary}}
    return {"census": {**r["summary"], "falls_total": r["falls_total"]}}


def evaluate(ft: str, tag: str, ck: Path, W: int, cap: float, with_census: bool) -> dict:
    O = AR.EVAL_DIR / tag
    m = json.load(open(O / "metrics.json")) if (O / "metrics.json").exists() else AR.evaluate(tag, ck, W)
    for key, fn in (("falls_lat20", lambda: lat20(tag, W)), ("hw_failed", lambda: hw(tag, W)),
                    ("wheel_contact", lambda: extras(tag, W))):
        if key not in m:
            m.update(fn())
            json.dump(m, open(O / "metrics.json", "w"), indent=1)
    if with_census and "census" not in m:
        m.update(census(ft, tag, ck, cap))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    return m


def falls_all(m: dict) -> int:
    return AR.falls_total(m) + int(m["falls_lat20"])


def contact_rate(m: dict) -> float:
    """Side + rim wheel contacts with an obstacle followed by a fall within 2 s, per contact onset."""
    w = m["wheel_contact"]
    on = sum(int(w["onsets"].get(k, 0)) for k in ("side_obs", "rim_obs"))
    f = sum(int(w["fall_within_2s"].get(k, 0)) for k in ("side_obs", "rim_obs"))
    return f / on if on else 0.0


def census_contacts(m: dict) -> int | None:
    c = m.get("census") or {}
    keys = [k for k in c if k in ("calf_hip", "wheel_wheel_same_side", "thigh_trunk", "other")]
    return sum(int(c[k]) for k in keys) if keys else None


def downhill_failed(m: dict) -> list[str]:
    return sorted(set(m["hw_failed"]) & set(HW_DOWNHILL) - HW_INFEASIBLE)


def hw_new(c: dict, s: dict) -> list[str]:
    return sorted(set(c["hw_failed"]) - set(s["hw_failed"]) - HW_INFEASIBLE)


def hw_fixed(c: dict, s: dict) -> list[str]:
    return sorted(set(s["hw_failed"]) - set(c["hw_failed"]))


def _cmd(key: str) -> float:
    return float(key.split("@")[1])


def cell_vetoes(c: dict, s: dict, field: str, drop: float, stall_frac: float | None) -> list[str]:
    """Per speed cell ("<kg>kg@<cmd>"): fell where the start did not; stall (< stall_frac x start, 10 kg cells);
    speed loss (< start - drop) unless the candidate tracks min(cmd, cap) at least as closely as the start."""
    v = []
    for k, v0 in (s.get(field) or {}).items():
        if v0 is None:
            continue
        v1 = (c.get(field) or {}).get(k)
        if v1 is None:
            v.append(f"{field} {k}: fell / missing (start {v0:.2f})")
            continue
        target = min(_cmd(k), CAP[0])
        closer = abs(v1 - target) <= abs(v0 - target) + 1e-9
        if stall_frac is not None and k.startswith("10kg") and v1 < stall_frac * v0 and not closer:
            v.append(f"{field} {k}: STALL {v1:.2f} < {stall_frac} x start {v0:.2f}")
        elif v1 < v0 - drop and not closer:
            v.append(f"{field} {k}: {v1:.2f} < start {v0:.2f} - {drop}")
    return v


def vetoes(c: dict, s: dict) -> list[str]:
    off = {"std_max": float("inf"), "obstacle_drop": float("inf"), "speed_cell_drop": float("inf"),
           "speed_mean_drop": float("inf"), "org_cell_drop": float("inf"), "org_stall_frac": 0.0}
    v = [x for x in AR.vetoes(c, s, {**LIMITS, **off}) if not x.startswith(("speed ", "organiser "))]
    d = [x for x in AR.speed_deltas(c, s).values() if x is not None]
    if d and sum(d) / len(d) < -LIMITS["speed_mean_drop"]:
        v.append(f"speed mean {sum(d) / len(d):+.3f} < -{LIMITS['speed_mean_drop']}")
    v += cell_vetoes(c, s, "speed", LIMITS["speed_cell_drop"], None)
    v += cell_vetoes(c, s, "org", LIMITS["org_cell_drop"], LIMITS["org_stall_frac"])
    for k, v0 in s["obstacle"].items():
        v1, lim = c["obstacle"].get(k), min(float(v0) - LIMITS["obstacle_drop"], LIMITS["obstacle_floor"])
        if v1 is None or float(v1) < lim:
            v.append(f"obstacle {k}: {v1} < {lim:.3f}")
    if falls_all(c) >= falls_all(s):
        v.append(f"falls 0 + 20 ms {falls_all(c)} not below start {falls_all(s)}")
    if int(c["falls_lat20"]) > int(s["falls_lat20"]) + LIMITS["lat20_extra_falls_max"]:
        v.append(f"+20 ms falls {c['falls_lat20']} > start {s['falls_lat20']} + {LIMITS['lat20_extra_falls_max']}")
    if contact_rate(c) > contact_rate(s) + LIMITS["contact_rate_tol"]:
        v.append(f"side + rim contact -> fall {contact_rate(c):.4f} > start {contact_rate(s):.4f}")
    tip_c, tip_s = (int(m["wheel_contact"]["onsets"].get("side_floor", 0)) for m in (c, s))
    if tip_c > LIMITS["tip_ratio"] * tip_s + LIMITS["tip_abs"]:
        v.append(f"wheel tipped onto its side {tip_c} > {LIMITS['tip_ratio']} x start {tip_s} + {LIMITS['tip_abs']}")
    yc, ys = c.get("yaw") or {}, s.get("yaw") or {}
    for k in ("wz_ratio@4", "wz_ratio@5.5"):
        if k in yc and k in ys and float(yc[k]) < float(ys[k]) - LIMITS["yaw_ratio_drop"]:
            v.append(f"yaw {k} {float(yc[k]):.3f} < start {float(ys[k]):.3f} - {LIMITS['yaw_ratio_drop']}")
    if int(yc.get("falls", 0)) > int(ys.get("falls", 0)):
        v.append(f"yaw-probe falls {yc.get('falls')} > start {ys.get('falls')}")
    for get, lab in ((census_contacts, "census self-contacts"),
                     (lambda m: (m.get("census") or {}).get("falls_total"), "census falls")):
        a, b = get(c), get(s)
        if a is not None and b is not None and a > LIMITS["census_ratio"] * b:
            v.append(f"{lab} {a} > {LIMITS['census_ratio']} x start {b}")
    if hw_new(c, s):
        v.append(f"new hw failures: {hw_new(c, s)}")
    dc, ds = downhill_failed(c), downhill_failed(s)
    if ds and len(dc) >= len(ds):
        v.append(f"downhill / ramp failures {dc} not fewer than start {ds}")
    if "hw_scen" in c and set(HW_SCEN) - set(c["hw_scen"]):
        v.append(f"hw suite missing scenarios {sorted(set(HW_SCEN) - set(c['hw_scen']))} (re-run hw)")
    return v


def choose(cands: dict[str, dict], s: dict) -> tuple[str | None, dict]:
    rows = {t: {"vetoes": vetoes(m, s), "falls_0ms_20ms": falls_all(m), "hw_fixed": hw_fixed(m, s),
                "contact_rate": contact_rate(m), "census_contacts": census_contacts(m)} for t, m in cands.items()}
    ok = [t for t, r in rows.items() if not r["vetoes"]]
    best = min(ok, key=lambda t: (rows[t]["falls_0ms_20ms"], -len(rows[t]["hw_fixed"]), rows[t]["contact_rate"],
                                  rows[t]["census_contacts"] if rows[t]["census_contacts"] is not None else 10 ** 9,
                                  int(t.split("_")[-1]))) if ok else None
    return best, rows


def line(m: dict) -> str:
    return (AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']} | hw failed {m.get('hw_failed')}"
            f" | side+rim->fall {contact_rate(m):.4f} | census self-contacts {census_contacts(m)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("ft")
    e.add_argument("tag")
    e.add_argument("ckpt", type=Path)
    e.add_argument("--cap", type=float, default=7.0)
    e.add_argument("--workers", type=int, default=12)
    e.add_argument("--census", action="store_true")
    s = sub.add_parser("select")
    s.add_argument("ft")
    s.add_argument("--start", required=True)
    s.add_argument("--cands", nargs="+", required=True)
    s.add_argument("--cap", type=float, default=7.0)
    a = ap.parse_args()
    E = stage_setup(a.ft, a.cap)
    if a.cmd == "eval":
        if a.workers > 14:
            raise SystemExit("compute cap: <= 14 CPU sim workers (team PC: <= ~14 sim workers in total)")
        print(line(evaluate(a.ft, a.tag, a.ckpt.resolve(), a.workers, a.cap, a.census)))
        return 0
    S = json.load(open(E / a.start / "metrics.json"))
    C = {t: json.load(open(E / t / "metrics.json")) for t in a.cands}
    best, rows = choose(C, S)
    print("START " + line(S))
    for t, m in C.items():
        r = rows[t]
        print(line(m))
        print(f"   falls 0+20 ms {r['falls_0ms_20ms']} (start {falls_all(S)}), hw fixed {r['hw_fixed']}, "
              f"side+rim->fall {r['contact_rate']:.4f} (start {contact_rate(S):.4f}), vetoes: {r['vetoes'] or 'none'}")
    json.dump({"start": a.start, "limits": LIMITS, "chosen": best, "rows": rows}, open(E / "selection.json", "w"),
              indent=1)
    if best is not None:
        json.dump({"selected": int(best.split("_")[-1]), "tag": best, "rule": "eval_robust.py select"},
                  open(FTD / a.ft / "selection.json", "w"), indent=1)
    print(f"CHOSEN {best or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
