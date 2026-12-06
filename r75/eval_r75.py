"""r75 checkpoint evaluation and selection (step 18, docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md).

Battery = train/branches/eval_actionreduction.py (export with the shipped wrapper chain: cap 7.5, lateral 2.943,
heading hold 2.0, wheel lock; Terrain.py broad screen 288 from seed 200 + fresh 288 from seed 300, flat speed probe
5.5-7.5 m/s at 0 / 10 kg, deploy audit, slope battery, torque RMS, organiser step commands 0 / 10 kg) plus:
  * lat20: the broad screen with every sensor one 20 ms tick late (288 runs from seed 200);
  * hw:    hw_readiness_eval.py on HW_SCEN (the scenarios s75 / its std-reduced exports failed on 2026-12-05);
  * yaw:   r75/eval/yaw_step_probe.py (ordered 1 rad/s at 0 / 2 / 4 / 5.5 m/s, payload corners);
  * wheel: r75/eval/wheel_contact_probe.py (side / rim / tread wheel contacts -> fall rate, 96 broad-screen runs).
Reference = s75_300 (logs/speed6/r75/eval/s75_300; battery + lat20 copied, PROVENANCE.json; extras run here).

usage:
  eval_r75.py eval <tag> <ckpt.pt> [--workers 12]   -> logs/speed6/r75/eval/<tag>/metrics.json
  eval_r75.py select --start s75_300 --cands r75_300 r75_399
      vetoes = eval_actionreduction.vetoes without the std limit (no speed loss: every flat cell >= start - 0.10,
      obstacle speeds >= min(start - 0.15, 3.0), organiser cells >= start - 0.15 and no 10 kg cell < 0.8 x start; falls <= start
      + 2; audit / slope / thigh) + +20 ms falls <= start + 2 + no hw scenario failing that s75 passed (WFR_26 is
      physically unholdable: report only). Among passers: fewest falls (0 ms + 20 ms), then the most hw scenarios
      fixed, then the highest speed gain, then the earlier checkpoint. Writes eval/selection.json and, when one
      passes, logs/speed6/r75/selection.json {"selected": N}. --with-std (step 19, train/run_all.py): also the
      organisers' mean action std < 0.3; the choice is printed (CHOSEN) only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # this repo's code first, never the env's editable xterra_loco install
sys.path.insert(0, str(REPO / "train" / "branches"))
import eval_actionreduction as AR  # noqa: E402

STAGE = REPO / "logs" / "speed6" / "r75"
AR.EVAL_DIR = STAGE / "eval"
LAT_SEED0 = 200
LIMITS = {k: v for k, v in AR.LIMITS.items() if k != "std_max"}
LIMITS["lat20_extra_falls_max"] = 2
# user 2026-12-06 04:10: "speed on obstacles can stay in 3-4 range": an obstacle speed passes when >= start - drop OR
# >= this floor (m/s); a scenario whose start is below the floor (stopgo) keeps the relative rule.
LIMITS["obstacle_floor"] = 3.0
HW_SCEN = ["CMD_05", "WRP_08", "CMB_05", "CMB_07", "CMP_13", "HSS_03", "WFR_25", "WFR_26", "ACT_13", "TRQ_19"]
HW_INFEASIBLE = {"WFR_26"}   # 25 deg downhill braking at mu 0.25 < tan 25 = 0.47: slides whatever the policy does
PY = sys.executable


def lat20(tag: str, W: int) -> dict:
    """Terrain.py broad screen with the sensor side one 20 ms tick late (the sweep variant of the screen)."""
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
    v = {}
    for sc in sorted({r["scen"] for r in rows}):
        s = [float(r["v_mean"]) for r in rows if r["scen"] == sc and not r["fell"]]
        v[sc] = sum(s) / len(s) if s else None
    return {"falls_lat20": sum(1 for r in rows if r["fell"]), "runs_lat20": len(rows), "obstacle_lat20": v}


def _run(cmd: list, log: Path, ok_codes: tuple = (0,)) -> None:
    with open(log, "w") as fp:
        r = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=fp, stderr=subprocess.STDOUT,
                           env={**os.environ, "OMP_NUM_THREADS": "1"})
    if r.returncode not in ok_codes:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(map(str, cmd))} (see {log})")


def hw(tag: str, W: int) -> dict:
    """hw_readiness_eval.py on HW_SCEN; exit 2 = its SAFETY_FAIL verdict (a result, not a crash). Failed scenarios =
    the "[FAIL    ] ID" lines of its console summary (hw.log)."""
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
    if not (O / "yaw.json").exists():
        _run([PY, "r75/eval/yaw_step_probe.py", ex, "--out", O / "yaw.json", "--workers", min(W, 8)], O / "yaw.log")
    if not (O / "wheel_contact.json").exists():
        _run([PY, "r75/eval/wheel_contact_probe.py", ex / "final.pt", "--out", O / "wheel_contact.json",
              "--seeds", 32, "--workers", W], O / "wheel_contact.log")
    y = json.load(open(O / "yaw.json"))["summary"]
    w = json.load(open(O / "wheel_contact.json"))["summary"]
    return {"yaw": y, "wheel_contact": w}


def evaluate(tag: str, ck: Path | None, W: int) -> dict:
    O = AR.EVAL_DIR / tag
    m = json.load(open(O / "metrics.json")) if (O / "metrics.json").exists() else AR.evaluate(tag, ck, W)
    if "falls_lat20" not in m:
        m.update(lat20(tag, W))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    if "hw_failed" not in m:
        m.update(hw(tag, W))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    if "yaw" not in m:
        m.update(extras(tag, W))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    return m


def falls_all(m: dict) -> int:
    return AR.falls_total(m) + int(m["falls_lat20"])


def hw_new(c: dict, s: dict) -> list[str]:
    return sorted(set(c["hw_failed"]) - set(s["hw_failed"]) - HW_INFEASIBLE)


def hw_fixed(c: dict, s: dict) -> list[str]:
    return sorted(set(s["hw_failed"]) - set(c["hw_failed"]))


def vetoes(c: dict, s: dict, with_std: bool = False) -> list[str]:
    v = AR.vetoes(c, s, {**LIMITS, "std_max": AR.LIMITS["std_max"] if with_std else float("inf"),
                         "obstacle_drop": float("inf")})
    for k, v0 in s["obstacle"].items():
        v1, lim = c["obstacle"].get(k), min(float(v0) - LIMITS["obstacle_drop"], LIMITS["obstacle_floor"])
        if v1 is None or float(v1) < lim:
            v.append(f"obstacle {k}: {v1} < {lim:.3f}")
    if int(c["falls_lat20"]) > int(s["falls_lat20"]) + LIMITS["lat20_extra_falls_max"]:
        v.append(f"+20 ms falls {c['falls_lat20']} > start {s['falls_lat20']} + {LIMITS['lat20_extra_falls_max']}")
    if hw_new(c, s):
        v.append(f"new hw failures: {hw_new(c, s)}")
    return v


def speed_gain(c: dict, s: dict) -> float:
    return AR._mean_delta(c["speed"], s["speed"]) + AR._mean_delta(c.get("org") or {}, s.get("org") or {})


def choose(cands: dict[str, dict], s: dict, with_std: bool = False) -> tuple[str | None, dict]:
    rows = {t: {"vetoes": vetoes(m, s, with_std), "falls_0ms_20ms": falls_all(m), "hw_fixed": hw_fixed(m, s),
                "speed_gain": speed_gain(m, s)} for t, m in cands.items()}
    ok = [t for t, r in rows.items() if not r["vetoes"]]
    best = min(ok, key=lambda t: (rows[t]["falls_0ms_20ms"], -len(rows[t]["hw_fixed"]), -rows[t]["speed_gain"],
                                  int(t.split("_")[-1]))) if ok else None
    return best, rows


def line(m: dict) -> str:
    y, w = m.get("yaw") or {}, (m.get("wheel_contact") or {}).get("rate", {})
    return (AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']} | hw failed {m.get('hw_failed')}"
            f" | yaw ratio @4 {y.get('wz_ratio@4')} @5.5 {y.get('wz_ratio@5.5')}"
            f" | side/rim/tread->fall {w.get('side_obs')}/{w.get('rim_obs')}/{w.get('tread_obs')}")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("tag")
    e.add_argument("ckpt", type=Path, nargs="?")
    e.add_argument("--workers", type=int, default=12)
    s = sub.add_parser("select")
    s.add_argument("--start", default="s75_300")
    s.add_argument("--cands", nargs="+", required=True)
    s.add_argument("--with-std", action="store_true", help="step 19: also the organisers' mean action std < 0.3")
    a = ap.parse_args()
    if a.cmd == "eval":
        if a.workers > 12:
            raise SystemExit("compute cap: <= 12 CPU sim workers (team PC: <= ~14 sim workers in total)")
        m = evaluate(a.tag, a.ckpt.resolve() if a.ckpt else None, a.workers)
        print(line(m))
        return 0
    S = json.load(open(AR.EVAL_DIR / a.start / "metrics.json"))
    C = {t: json.load(open(AR.EVAL_DIR / t / "metrics.json")) for t in a.cands}
    best, rows = choose(C, S, a.with_std)
    print("START " + line(S))
    for t, m in C.items():
        print(line(m))
        r = rows[t]
        print(f"   falls 0+20 ms {r['falls_0ms_20ms']} (start {falls_all(S)}), hw fixed {r['hw_fixed']}, "
              f"speed gain {r['speed_gain']:+.3f}, vetoes: {r['vetoes'] or 'none'}")
    json.dump({"start": a.start, "limits": LIMITS, "chosen": best, "rows": rows},
              open(AR.EVAL_DIR / "selection.json", "w"), indent=1)
    if best is not None and not a.with_std:   # step 18's choice (step 19's is read from CHOSEN by run_all)
        json.dump({"selected": int(best.split("_")[-1]), "tag": best, "rule": "eval_r75.py select"},
                  open(STAGE / "selection.json", "w"), indent=1)
    print(f"CHOSEN {best or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
