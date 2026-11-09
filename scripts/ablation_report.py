#!/usr/bin/env python3
"""Build ABLATION_REPORT.md from the one-change tests in scripts/run_ablations.sh.

Every test resumes from iteration 10,100. It reads the checks saved in each run
folder and compares each test with the control at the final checkpoint.
"""

from __future__ import annotations

import glob
import json
import math
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = "logs/him_rsl_rl/mjlab/overnight/highspeed"
TESTS = [
    ("control", "Control: nothing changed from 10,100"),
    ("heading", "Heading and straight-line rewards (run 22 version)"),
    ("commands", "Sudden commands, stick releases, stopping reward"),
    ("grass", "Grass drag and soft ground"),
    ("payload", "Payload mix: 0-12 kg, 40 % unloaded"),
    ("noise", "Gyro noise 0.05 and stick jitter"),
    ("stand", "Stronger standing pose"),
    ("target", "Speed reward scored against the real target"),
]
BASE = "skate_v22_robust"
FINAL = 10500


def run_dir(name: str) -> str | None:
    d = sorted(glob.glob(os.path.join(ROOT, f"*{name}")))
    return d[-1] if d else None


def scalar(run: str, sub: str, tag: str, it: int) -> float:
    path = os.path.join(run, sub)
    if not os.path.isdir(path):
        return float("nan")
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags()["scalars"]:
        return float("nan")
    v = [e.value for e in ea.Scalars(tag) if e.step == it]
    return float(v[-1]) if v else float("nan")


def suite(run: str, it: int) -> dict:
    p = os.path.join(run, f"suite_{it}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def measures(run: str, it: int) -> dict[str, float]:
    s = suite(run, it)
    drift = [abs(r["y_100m"]) for t, r in s.items() if t.startswith("drift_") and "y_100m" in r]
    low = [abs(r["y_end"]) for t, r in s.items() if t.startswith("lowdrift_") and "y_end" in r]
    g = lambda t, k: s.get(t, {}).get(k, float("nan"))
    return {
        "cruise": scalar(run, "_gaitprobe", "Gait/cruise_speed_0kg", it),
        "cruise10": scalar(run, "_gaitprobe", "Gait/cruise_speed_10kg", it),
        "top": scalar(run, "_speedprobe", "Speed/top_speed", it),
        "v1": scalar(run, "_speedprobe", "Speed/vx_at_cmd_1", it),
        "v3": scalar(run, "_speedprobe", "Speed/vx_at_cmd_3", it),
        "falls": float(sum(1 for r in s.values() if r.get("fell"))) if s else float("nan"),
        "runs": float(len(s)),
        "drift": sum(drift) / len(drift) if drift else float("nan"),
        "low": sum(low) / len(low) if low else float("nan"),
        "stop0": g("stop_0kg", "stop_m"),
        "stop10": g("stop_10kg", "stop_m"),
        "front": scalar(run, "_gaitprobe", "Gait/landing_ahead_of_hip_cm_front", it),
    }


def f(x: float, n: int = 2) -> str:
    return "n/a" if x != x else f"{x:.{n}f}"


def delta(x: float, ref: float, n: int = 2) -> str:
    return "n/a" if x != x or ref != ref else f"{x - ref:+.{n}f}"


def main() -> None:
    b = run_dir(BASE)
    L: list[str] = ["# One-change tests from iteration 10,100", ""]
    L += ["Each test resumed from iteration 10,100 for 400 iterations with one group of changes on its own. "
          "Measured in the simulator checks; the final checkpoint is iteration 10,500.", ""]
    R = {n: run_dir(f"skate_abl_{n}") for n, _ in TESTS}
    base = measures(b, 10100) if b else {}
    ctl = measures(R["control"], FINAL) if R["control"] else {}
    L += ["## Results at iteration 10,500", "",
          "| Test | Cruise (m/s) | vs control | Cruise 10 kg | vs control | Short check | Speed at 1 / 3 m/s | Falls | Mean drift 100 m (m) | Low-speed drift (m) | Stop 0 kg / 10 kg (m) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L.append(f"| Starting point, 10,100 | {f(base.get('cruise', math.nan))} | | {f(base.get('cruise10', math.nan))} | | {f(base.get('top', math.nan))} | {f(base.get('v1', math.nan))} / {f(base.get('v3', math.nan))} | {f(base.get('falls', math.nan), 0)} | {f(base.get('drift', math.nan), 1)} | {f(base.get('low', math.nan), 1)} | {f(base.get('stop0', math.nan), 1)} / {f(base.get('stop10', math.nan), 1)} |")
    rows = {}
    for n, title in TESTS:
        if not R[n]:
            L.append(f"| {title} | not run | | | | | | | | | |")
            continue
        m = rows[n] = measures(R[n], FINAL)
        L.append(f"| {title} | {f(m['cruise'])} | {delta(m['cruise'], ctl.get('cruise', math.nan))} | {f(m['cruise10'])} | {delta(m['cruise10'], ctl.get('cruise10', math.nan))} | {f(m['top'])} | {f(m['v1'])} / {f(m['v3'])} | {f(m['falls'], 0)} of {f(m['runs'], 0)} | {f(m['drift'], 1)} | {f(m['low'], 1)} | {f(m['stop0'], 1)} / {f(m['stop10'], 1)} |")
    L += ["", "## Cruise speed by checkpoint (no payload, m/s)", "", "| Test | 10,100 | 10,200 | 10,300 | 10,400 | 10,500 |", "|---|---|---|---|---|---|"]
    for n, title in TESTS:
        if R[n]:
            v = [base.get("cruise", math.nan)] + [scalar(R[n], "_gaitprobe", "Gait/cruise_speed_0kg", i) for i in (10200, 10300, 10400, 10500)]
            L.append(f"| {title} | " + " | ".join(f(x) for x in v) + " |")
    L += ["", "## Randomised and kerb tests at iteration 10,400", "", "| Test | Randomised falls (of 12) | 10 cm kerb falls (of 3) |", "|---|---|---|"]
    for n, title in TESTS:
        if R[n]:
            L.append(f"| {title} | {f(scalar(R[n], '_robustprobe', 'Robust/falls_highspeed', 10400), 0)} | {f(scalar(R[n], '_robustprobe', 'Robust/falls_kerb', 10400), 0)} |")
    L += ["", "## Findings", "", "_Added after reviewing the tables._", ""]
    open("ABLATION_REPORT.md", "w").write("\n".join(L))
    print("wrote ABLATION_REPORT.md")


if __name__ == "__main__":
    main()
