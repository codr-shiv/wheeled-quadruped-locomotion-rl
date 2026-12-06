"""Evaluation battery, vetoes and choice of the action-std reduction (the method test first ran on S75_300, ACTION_REDUCTION_PLAN.md;
ported from branch `actionreduction`, 2026-12-05: + organiser starter evaluator step commands, + "strictly better than
the start first" choice, heading hold 2.0 in the export as this repo's EXPORT_FLAGS, up to 12 workers).

usage:
  eval_actionreduction.py eval <tag> <ckpt.pt> [--workers 8]
      export (S75's submission flags: cap 7.5, lateral 2.943, wheel lock 0.05 / 8.0 / 0) -> Terrain.py broad screen
      (cruise55 / stopgo / steer4, 96 seeds from 200 = 288 runs) + fresh (96 seeds from 300 = 288 runs) -> flat speed
      probe (5.5-7.5 m/s, 0 / 10 kg) -> deploy_audit -> slope battery (15 / 20 / 25 deg) -> 24 s torque RMS
      (6.5 / 7.0 / 7.5 m/s, 0 / 10 kg) -> organiser starter evaluator (scripts/eval_policy_dhav1w.py: flat, forward STEP
      commands 3.0-7.5 m/s from standstill, 0 / 10 kg, 12 s, first 4 s discarded). Steps run one after another (never two audits at once) and are skipped when
      their output exists, so a killed eval resumes. Output: logs/speed6/19_C75/eval/<tag>/metrics.json.
  eval_actionreduction.py select --start E75_399 --cands <tag> [<tag> ...]
      vetoes (LIMITS) of each candidate vs the start model; among the passers one that is strictly better than the
      start (no more falls, no lower mean speed in the probe and the organiser sweep, better in one) first -- most falls
      removed, then fastest -- else the passer closest to the start (fewest extra falls, then smallest mean |speed change|). Output: logs/speed6/19_C75/eval/selection.json, prints CHOSEN <tag|none>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))   # this repo's code first, never the env's editable xterra_loco install
EVAL_DIR = REPO / "logs" / "speed6" / "19_C75" / "eval"   # default: where C75 / E75_399 were evaluated (--eval-dir overrides)

LIMITS = {
    "std_max": 0.3,              # organisers: mean action std < 0.3
    "extra_falls_max": 2,        # Terrain.py falls (288 screen + 288 fresh) <= start + 2
    "speed_cell_drop": 0.10,     # every speed-probe cell >= start - 0.10 m/s
    "speed_mean_drop": 0.05,     # mean change over cells >= -0.05 m/s
    "obstacle_drop": 0.15,       # Terrain.py per-scenario speed >= start - 0.15 m/s
    "audit_pass_drop": 3,        # audit passes >= start - 3, no new audit fall / self-contact scenarios
    "slope_extra_falls": 0,      # slope falls <= start
    "thigh_rms_rise": 0.5,       # worst 5 s thigh RMS <= start + 0.5 N.m
    "org_cell_drop": 0.15,       # organiser step-command sweep: every cell >= start - 0.15 m/s
    "org_stall_frac": 0.8,       # ... and no 10 kg cell below 0.8 x start (the 10 kg stall found 2026-12-05)
}

SPEED_CMDS = [5.5, 6.0, 6.5, 7.0, 7.5]
PAYLOADS = [0, 10]
TORQUE_CMDS = [6.5, 7.0, 7.5]
ORG_CMDS = [3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
EXPORT = ["--vx-max", "7.5", "--lat-acc", "2.943", "--heading-hold", "2.0", "--wheel-lock", "--lock-cmd-eps", "0.05",
          "--lock-w-eps", "8.0", "--lock-brake-k", "0.0"]


# --------------------------------------------------------------------------- #
# Vetoes and choice (pure functions, tested in tests/test_actionreduction_select.py).
# --------------------------------------------------------------------------- #
def falls_total(m: dict) -> int:
    return int(m["falls_screen"]) + int(m["falls_fresh"])


def speed_deltas(c: dict, s: dict) -> dict:
    """Per speed-probe cell: candidate - start (None when either fell / is missing)."""
    out = {}
    for k, v0 in s["speed"].items():
        v1 = c["speed"].get(k)
        out[k] = None if v0 is None or v1 is None else float(v1) - float(v0)
    return out


def vetoes(c: dict, s: dict, L: dict = LIMITS) -> list[str]:
    v = []
    if not float(c["std"]) < L["std_max"]:
        v.append(f"std {c['std']:.4f} >= {L['std_max']}")
    if falls_total(c) > falls_total(s) + L["extra_falls_max"]:
        v.append(f"falls {falls_total(c)} > start {falls_total(s)} + {L['extra_falls_max']}")
    d = speed_deltas(c, s)
    for k, x in d.items():
        if x is None:
            if s["speed"].get(k) is not None:
                v.append(f"speed {k}: fell / missing")
        elif x < -L["speed_cell_drop"]:
            v.append(f"speed {k}: {x:+.3f} < -{L['speed_cell_drop']}")
    vals = [x for x in d.values() if x is not None]
    if vals and sum(vals) / len(vals) < -L["speed_mean_drop"]:
        v.append(f"speed mean {sum(vals) / len(vals):+.3f} < -{L['speed_mean_drop']}")
    for k, v0 in s["obstacle"].items():
        v1 = c["obstacle"].get(k)
        if v1 is None or float(v1) < float(v0) - L["obstacle_drop"]:
            v.append(f"obstacle {k}: {v1} < {float(v0) - L['obstacle_drop']:.3f}")
    if int(c["audit_pass"]) < int(s["audit_pass"]) - L["audit_pass_drop"]:
        v.append(f"audit pass {c['audit_pass']} < start {s['audit_pass']} - {L['audit_pass_drop']}")
    new_f = sorted(set(c["audit_fall_scen"]) - set(s["audit_fall_scen"]))
    if new_f:
        v.append(f"new audit falls: {new_f}")
    new_sc = sorted(set(c["audit_selfc_scen"]) - set(s["audit_selfc_scen"]))
    if new_sc:
        v.append(f"new audit self-contact: {new_sc}")
    errs = list(c.get("audit_errors", [])) + list(c.get("slope_errors", []))
    if errs:   # a crashed scenario (deploy_audit scene-file race) is a missing measurement, not a pass
        v.append(f"audit/slope scenarios errored (re-run them): {errs}")
    if int(c["slope_falls"]) > int(s["slope_falls"]) + L["slope_extra_falls"]:
        v.append(f"slope falls {c['slope_falls']} > start {s['slope_falls']}")
    if c.get("thigh_win5s_max") is None or float(c["thigh_win5s_max"]) > float(s["thigh_win5s_max"]) + L["thigh_rms_rise"]:
        v.append(f"thigh 5 s RMS {c.get('thigh_win5s_max')} > start {s['thigh_win5s_max']} + {L['thigh_rms_rise']}")
    for k, v0 in (s.get("org") or {}).items():   # organiser starter evaluator, step commands
        v1 = (c.get("org") or {}).get(k)
        if v0 is None:
            continue
        if v1 is None:
            v.append(f"organiser {k}: fell / missing")
        elif v1 < v0 - L["org_cell_drop"]:
            v.append(f"organiser {k}: {v1:.2f} < start {v0:.2f} - {L['org_cell_drop']}")
        if v1 is not None and k.startswith("10kg") and v1 < L["org_stall_frac"] * v0:
            v.append(f"organiser {k}: stall {v1:.2f} < {L['org_stall_frac']} x start {v0:.2f}")
    return v


def _mean_delta(cd: dict, sd: dict) -> float:
    d = [float(cd[k]) - float(v) for k, v in sd.items() if v is not None and cd.get(k) is not None]
    return sum(d) / len(d) if d else 0.0


def better(c: dict, s: dict) -> bool:
    """Strictly better than the start: no more falls, mean speed (probe and organiser sweep) not lower, and at
    least one of them strictly better."""
    df = falls_total(c) - falls_total(s)
    dv, do = _mean_delta(c["speed"], s["speed"]), _mean_delta(c.get("org") or {}, s.get("org") or {})
    return df <= 0 and dv >= 0 and do >= 0 and (df < 0 or dv > 0 or do > 0)


def distance(c: dict, s: dict) -> tuple[int, float]:
    """(extra falls vs start, mean |speed change| over cells): smaller = closer to the start model."""
    vals = [abs(x) for x in speed_deltas(c, s).values() if x is not None]
    return falls_total(c) - falls_total(s), (sum(vals) / len(vals) if vals else float("inf"))


def choose(cands: dict[str, dict], s: dict, L: dict = LIMITS) -> tuple[str | None, dict]:
    rows = {t: {"vetoes": vetoes(m, s, L), "distance": distance(m, s)} for t, m in cands.items()}
    ok = [t for t, r in rows.items() if not r["vetoes"]]
    for t in rows:
        rows[t]["better"] = better(cands[t], s)
    up = [t for t in ok if rows[t]["better"]]
    if up:   # strictly better than the start: most falls removed, then the fastest (probe + organiser mean)
        best = min(up, key=lambda t: (falls_total(cands[t]), -(_mean_delta(cands[t]["speed"], s["speed"])
                                                                + _mean_delta(cands[t].get("org") or {}, s.get("org") or {})), t))
    else:
        best = min(ok, key=lambda t: (rows[t]["distance"], t)) if ok else None
    return best, rows


# --------------------------------------------------------------------------- #
# Battery.
# --------------------------------------------------------------------------- #
def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ckpt_std(ck: Path) -> float:
    import torch
    sd = torch.load(str(ck), map_location="cpu", weights_only=False)["actor_state_dict"]
    return float(next(v for k, v in sd.items() if "std" in k).mean())


def run(cmd: list, log: Path, done: Path | None = None) -> None:
    if done is not None and done.exists():
        print(f"[skip] {done} exists", flush=True)
        return
    env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_ACT_LAW": "xterra2026",
           "PYTHONPATH": str(REPO) + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    print(f"[run] {' '.join(map(str, cmd))}  > {log}", flush=True)
    with open(log, "w") as f:
        r = subprocess.run(list(map(str, cmd)), cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode}): see {log}")


def terrain(pol: Path, out: Path, seed0: int, W: int) -> list[dict]:
    os.environ.setdefault("XT_PIPE_DIR", str(out.parent))
    sys.path.insert(0, str(REPO / "train"))
    import run_pipeline as rp
    P = rp.load_cfg()
    P["gates"]["workers"] = W
    if not out.exists():
        rp.terrain([pol], out, 96, seed0, P, stage="final")
    if not out.exists():
        raise SystemExit(f"Terrain.py screen produced no {out}")
    rows = json.load(open(out))
    if not rows:
        raise SystemExit(f"{out}: 0 runs (invalid screen)")
    return rows


def evaluate(tag: str, ck: Path, W: int, start: bool = False) -> dict:
    """start=True: the comparison column of logs/eval/EVALUATION.md (the checkpoint a stage started from), which
    reports only std, the Terrain.py screens, the audit, slopes and thigh torque, so the speed probe and the organiser
    evaluator (reported for final.pt only) are not run."""
    py = sys.executable
    O = EVAL_DIR / tag
    O.mkdir(parents=True, exist_ok=True)
    ex = O / "export"
    run([py, "scripts/export_deploy.py", ck, "--out", ex, *EXPORT], O / "export.log", ex / "final.pt")
    pol = ex / "final.pt"
    scr = terrain(pol, O / "screen288.json", 200, W)
    fre = terrain(pol, O / "fresh288.json", 300, W)
    obst = {}
    for sc in sorted({r["scen"] for r in scr}):
        v = [float(r["v_mean"]) for r in scr + fre if r["scen"] == sc and not r["fell"]]
        obst[sc] = sum(v) / len(v) if v else None
    speed = {}
    if not start:
        run([py, "train/eval/speed_probe.py", pol, "--cmds", *SPEED_CMDS, "--payloads", *PAYLOADS, "--workers", W,
             "--actuator-model", "xterra2026", "--out", O / "speedprobe.json"], O / "speedprobe.log",
            O / "speedprobe.json")
        speed = {f"{int(r['kg'])}kg@{float(r['v_cmd']):.1f}": (None if "error" in r else float(r["vx_mean"]))
                 for r in json.load(open(O / "speedprobe.json"))}
    run([py, "scripts/deploy_audit.py", "--policy", pol, "--actuator-model", "xterra2026", "--workers", min(W, 6),
         "--out", O / "audit"], O / "audit.log", O / "audit" / "audit.json")
    A = json.load(open(O / "audit" / "audit.json"))
    run([py, "scripts/deploy_audit.py", "--policy", pol, "--slopes", "--only", "slope15", "slope20", "slope25",
         "--actuator-model", "xterra2026", "--workers", min(W, 6), "--out", O / "slope"], O / "slope.log",
        O / "slope" / "audit.json")
    sys.path.insert(0, str(REPO / "train" / "eval"))
    import slope_summary
    _, tot = slope_summary.summarize(str(O / "slope" / "audit.json"))
    run([py, "train/eval/torque_rms_probe.py", f"{tag}={ex / 'final_unclamped.pt'}", "--cmds", *TORQUE_CMDS,
         "--payloads", *PAYLOADS, "--workers", min(W, 6), "--out", O / "torque_rms.json"], O / "torque_rms.log",
        O / "torque_rms.json")
    T = json.load(open(O / "torque_rms.json"))
    org = {}
    for kg in (() if start else PAYLOADS):   # organiser starter evaluator: step commands from standstill (shipped final.pt)
        od = O / "organiser" / f"{kg}kg"
        run([py, "scripts/eval_policy_dhav1w.py", "--policy", pol, "--label", tag, "--terrain", "flat", "--axes",
             "forward", "--vx", *ORG_CMDS, "--duration", "12", "--transient", "4", "--payload-kg", kg, "--out", od],
            O / f"organiser_{kg}kg.log", od / "runs.csv")
        import csv
        for r in csv.DictReader(open(od / "runs.csv")):
            org[f"{kg}kg@{float(r['cmd_vx']):.1f}"] = None if r["fell"] == "True" else float(r["vx_mean"])
    thigh = [float(r["thigh"]["win5s_rms_nm"]) for r in T if "thigh" in r and "error" not in r]
    m = {
        "tag": tag, "ckpt": str(ck), "ckpt_sha256": sha256(ck), "final_pt_sha256": sha256(pol), "std": ckpt_std(ck),
        "falls_screen": sum(1 for r in scr if r["fell"]), "runs_screen": len(scr),
        "falls_fresh": sum(1 for r in fre if r["fell"]), "runs_fresh": len(fre),
        "falls_by_scen": {sc: [sum(1 for r in R if r["scen"] == sc and r["fell"]) for R in (scr, fre)] for sc in obst},
        "obstacle": obst, "speed": speed,
        "audit_pass": sum(1 for c in A["checks"] if c["pass"]), "audit_total": len(A["checks"]),
        "audit_fall_scen": sorted(k for k, v in A["results"].items() if v.get("fell")),
        "audit_selfc_scen": sorted(k for k, v in A["results"].items() if v.get("self_contact_ticks")),
        "audit_errors": sorted(A.get("errors", {})),
        "slope_falls": int(tot["falls"]), "slope_runs": int(tot["scenarios"]), "slope_selfc": int(tot["selfc"]),
        "slope_errors": sorted(json.load(open(O / "slope" / "audit.json")).get("errors", {})),
        "thigh_win5s_max": max(thigh) if len(thigh) == len(T) and thigh else None,
        "torque_errors": [f"{r['v_cmd']}@{r['kg']}" for r in T if "error" in r],
        "org": org,
    }
    json.dump(m, open(O / "metrics.json", "w"), indent=1)
    return m


def fmt(m: dict) -> str:
    sp = " ".join(f"{k}={'fell' if v is None else f'{v:.2f}'}" for k, v in m["speed"].items())
    ob = " ".join(f"{k}={'-' if v is None else f'{v:.2f}'}" for k, v in m["obstacle"].items())
    return (f"{m['tag']}: std {m['std']:.4f} | falls {m['falls_screen']}/{m['runs_screen']} + "
            f"{m['falls_fresh']}/{m['runs_fresh']} | obstacle {ob} | speed {sp} | audit {m['audit_pass']}/"
            f"{m['audit_total']} falls {m['audit_fall_scen']} selfc {m['audit_selfc_scen']} | slope falls "
            f"{m['slope_falls']}/{m['slope_runs']} | thigh5s {m['thigh_win5s_max']} | organiser " +
            " ".join(f"{k}={'fell' if v is None else f'{v:.2f}'}" for k, v in (m.get("org") or {}).items()))


def main() -> int:
    global EVAL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, help=f"battery folder (default {EVAL_DIR.relative_to(REPO)})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("tag")
    e.add_argument("ckpt", type=Path)
    e.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("select")
    s.add_argument("--start", default="E75_399")
    s.add_argument("--cands", nargs="+", required=True)
    a = ap.parse_args()
    if a.eval_dir is not None:
        EVAL_DIR = a.eval_dir.resolve()
    if a.cmd == "eval":
        if a.workers > 12:
            raise SystemExit("compute cap: <= 12 CPU sim workers (team PC: <= ~14 sim workers in total)")
        print(fmt(evaluate(a.tag, a.ckpt.resolve(), a.workers)))
        return 0
    S = json.load(open(EVAL_DIR / a.start / "metrics.json"))
    C = {t: json.load(open(EVAL_DIR / t / "metrics.json")) for t in a.cands}
    best, rows = choose(C, S)
    print(fmt(S))
    for t, m in C.items():
        r = rows[t]
        d = speed_deltas(m, S)
        print(fmt(m))
        print(f"   vs start: falls {falls_total(m) - falls_total(S):+d}, speed " +
              " ".join(f"{k}={'-' if x is None else f'{x:+.2f}'}" for k, x in d.items()) +
              f" | distance {r['distance']} | better {r['better']} | vetoes: {r['vetoes'] or 'none'}")
    json.dump({"start": a.start, "limits": LIMITS, "chosen": best, "rows": rows}, open(EVAL_DIR / "selection.json", "w"),
              indent=1)
    print(f"CHOSEN {best or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
