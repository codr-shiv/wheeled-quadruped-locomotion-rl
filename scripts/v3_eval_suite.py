#!/usr/bin/env python3
"""One-command checkpoint report: every check we agreed to judge SprintV3 by.

    python scripts/v3_eval_suite.py <checkpoint.pt> [--task ...] [--official]

Writes analysis/v3_suite/<run>/<ckpt>/summary.md (+ raw logs) and prints it.

A. Training simulator (mjlab, GPU, 128 robots, 10 kg, NO heading hold):
   1. per-speed tables 0.5-7 m/s on rough and flat (speed, drift, gait, falls)
   2. worst-case payload placements at 3/5/7 m/s on flat: PS limits
      (+-7 cm sideways, +14 cm up) -- drift is reported WITHOUT any external
      steering, because xTerra runs final.pt only
B. Plain MuJoCo (CPU, the evaluator's physics, 10 kg):
   3. instant full-stick launch at 3 / 5 / 7 m/s (no ramp)
   4. turning 0.5 rad/s standing and at 3 m/s; sideways 0.5 m/s
   5. straight 7 m/s dash, 14 s, no heading hold: lateral drift
   6. 250 N x 0.1 s sideways push at 5 m/s
   7. hardware report at 6 m/s (joint speed vs no-load, end-stop margin,
      self-contacts, cost of transport)
C. --official: xTerra's scripts/eval_hs_dhav1w.sh (forward to 7 m/s, terrain
   pass, 10 kg). Slow (CPU, several minutes).

Pass targets (from the action plan) are printed next to each number.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", "/home/akshat-sinha/Research/robotics/environments/robo/bin/python")
SCENE = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
ENV = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "MUJOCO_GL": "egl"}


def run(cmd: list[str], log: Path, cpu_only: bool = False) -> str:
    env = dict(ENV)
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    return log.read_text(errors="replace")


# ---------------------------------------------------------------- mjlab
def mjlab_tables(task, ckpt, out, flat, extra=(), speeds="0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0", tag=None):
    tag = tag or ("flat" if flat else "rough")
    cmd = [PY, "scripts/mjlab/eval_drift.py", task, str(ckpt), "--speeds", speeds,
           "--num-envs", "128", "--payload-kg", "10", *extra] + (["--flat"] if flat else [])
    txt = run(cmd, out / f"mjlab_{tag}.log")
    m = re.search(r"^# xTerra.*", txt, re.M)
    return txt[m.start():].strip() if m else f"(failed -- see mjlab_{tag}.log)\n" + txt[-800:]


def parse_drift_rows(table: str) -> dict[str, dict]:
    rows, fall = {}, {}
    sect = 0
    for line in table.splitlines():
        if line.startswith("# gait"):
            sect = 1
        elif line.startswith("# falls"):
            sect = 2
        p = line.split()
        if not p or not re.match(r"^\d+\.\d$", p[0]):
            continue
        if sect == 0 and len(p) >= 11:
            rows[p[0]] = {"v_trk": float(p[2]), "dpsi_abs": float(p[8]), "lat10": float(p[10])}
        elif sect == 2:
            fall[p[0]] = float(p[1])
    for k in rows:
        rows[k]["fall"] = fall.get(k, float("nan"))
    return rows


# ---------------------------------------------------------------- MuJoCo
def mj(ckpt, out, name, *args, analyze=False):
    cmd = [PY, "scripts/dev/sim2sim_mujoco_dhav1w.py", "-m", SCENE, "-p", str(ckpt),
           "--payload-kg", "10", "--payload-com-z", "0.05", *args]
    if analyze:
        cmd += ["--analyze", "--analyze-settle", "4", "--analyze-dir", str(out / "analyze6"),
                "--plot-format", "none", "--no-csv"]
    txt = run(cmd, out / f"mj_{name}.log", cpu_only=True)
    rows = [tuple(map(float, m)) for m in re.findall(
        r"^ps=\d+ t=([\d.]+) h=([\d.]+) vel=\[([-\d.]+),([-\d.]+)\] yaw_rate=([-\d.]+)", txt, re.M)]
    fin = re.search(r"displacement=\(([-\d.]+), ([-\d.]+)\)", txt)
    if not rows or not fin:
        return {"error": txt[-600:]}
    dur = rows[-1][0]
    steady = [r for r in rows if r[0] >= dur / 2] or rows
    hmin = min(r[1] for r in rows if r[0] > 1.0) if any(r[0] > 1.0 for r in rows) else rows[-1][1]
    dx, dy = float(fin.group(1)), float(fin.group(2))
    return {
        "fell": hmin < 0.2,
        "vx": sum(r[2] for r in steady) / len(steady),
        "vy": sum(r[3] for r in steady) / len(steady),
        "wz": sum(r[4] for r in steady) / len(steady),
        "dx": dx, "dy": dy, "lat10": abs(dy) / max(abs(dx), 1e-3) * 10,
    }


def hardware(out) -> str:
    p = out / "analyze6" / "summary.md"
    if not p.exists():
        return "(hardware report missing -- see mj_analyze6.log)"
    s = p.read_text()
    keep = [l for l in s.splitlines() if l.startswith("**Overall") or l.startswith("- self_contact_pairs")
            or re.match(r"^\| (FAIL|WARN|PASS) \|", l) or "cost of transport" in l]
    return "\n".join(keep)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--task", default="xTerra-Mjlab-Velocity-SprintV3-Dhav1w")
    ap.add_argument("--official", action="store_true", help="also run xTerra's eval_hs_dhav1w.sh")
    ap.add_argument("--skip-mjlab", action="store_true")
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    out = REPO / "analysis" / "v3_suite" / ckpt.parent.name / ckpt.stem
    out.mkdir(parents=True, exist_ok=True)

    # MuJoCo checks are CPU-only: run them in parallel with the GPU tables.
    jobs = {
        "launch3": ("--cmd-vel", "3", "0", "0", "--duration", "10"),
        "launch5": ("--cmd-vel", "5", "0", "0", "--duration", "10"),
        "launch7": ("--cmd-vel", "7", "0", "0", "--duration", "10"),
        "turn_stand": ("--cmd-vel", "0", "0", "0.5", "--cmd-accel", "2.5", "--duration", "8"),
        "turn_at3": ("--cmd-vel", "3", "0", "0.5", "--cmd-accel", "2.5", "--duration", "8"),
        "side05": ("--cmd-vel", "0", "0.5", "0", "--cmd-accel", "2.5", "--duration", "8"),
        "dash7": ("--cmd-vel", "7", "0", "0", "--cmd-accel", "2.5", "--duration", "14"),
        "push5": ("--cmd-vel", "5", "0", "0", "--cmd-accel", "2.5", "--duration", "10",
                  "--push-force-n", "250", "--push-dir", "0", "1", "0",
                  "--push-start-s", "6", "--push-dur-s", "0.1"),
    }
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {k: ex.submit(mj, ckpt, out, k, *v) for k, v in jobs.items()}
        futs["analyze6"] = ex.submit(mj, ckpt, out, "analyze6", "--cmd-vel", "6", "0", "0",
                                     "--cmd-accel", "2.5", "--duration", "10", analyze=True)
        official = None
        if a.official:
            # its default forward sweep already reaches 7 m/s; TERRAIN=1 adds the terrain pass
            ENV["PY"], ENV["TERRAIN"], ENV["OUT"] = PY, "1", str(out / "official")
            official = ex.submit(lambda: run(
                ["bash", "scripts/eval_hs_dhav1w.sh", str(ckpt), "--payload-kg", "10",
                 "--payload-com-z", "0.05"], out / "official.log", cpu_only=True))
        tables = {}
        if not a.skip_mjlab:
            tables["rough"] = mjlab_tables(a.task, ckpt, out, flat=False)
            tables["flat"] = mjlab_tables(a.task, ckpt, out, flat=True)
            worst = {}
            # trunk-COM offsets that put the WHOLE-ROBOT COM at the PS's
            # +-7 cm / +14 cm with 10 kg (trunk 18.08 of 32.91 kg)
            for nm, com in (("centre", "0 0 0.06"), ("left7", "0 0.128 0.06"),
                            ("right7", "0 -0.128 0.06"), ("left7_high14", "0 0.128 0.255"),
                            ("front7_left7_high14", "0.128 0.128 0.255")):
                t = mjlab_tables(a.task, ckpt, out, flat=True, speeds="3.0,5.0,7.0",
                                 extra=("--payload-com", *com.split()), tag=f"com_{nm}")
                worst[nm] = parse_drift_rows(t)
            tables["worst"] = worst
        mjr = {k: f.result() for k, f in futs.items()}
        off_txt = official.result() if official else None

    # ---------------- report ----------------
    L = [f"# SprintV3 suite: `{ckpt.relative_to(REPO) if ckpt.is_relative_to(REPO) else ckpt}`", ""]
    L += ["## B. MuJoCo (evaluator physics, 10 kg)", "",
          "| check | result | target |", "|---|---|---|"]

    def fmt(k, what):
        r = mjr[k]
        if "error" in r:
            return f"| {k} | ERROR (see mj_{k}.log) | |"
        fell = "**FELL**" if r["fell"] else "no fall"
        if what == "launch":
            return f"| instant launch {k[-1]} m/s | {fell}, {r['vx']:.2f} m/s | no fall |"
        if what == "turn":
            return f"| {k} (0.5 rad/s) | {r['wz']:.2f} rad/s, {fell} | >= 0.40 |"
        if what == "side":
            return f"| sideways 0.5 m/s | {r['vy']:.2f} m/s, {fell} | >= 0.40 |"
        if what == "dash":
            return (f"| 7 m/s dash, no heading hold | {r['vx']:.2f} m/s, drift {r['lat10']:.2f} m/10 m"
                    f" ({r['dy']:+.1f} m over {r['dx']:.0f} m), {fell} | >= 5.5 m/s, <= 1 m/10 m |")
        if what == "push":
            return f"| 250 N side push at 5 m/s | {fell}, {r['vx']:.2f} m/s | no fall |"
        return ""

    for k in ("launch3", "launch5", "launch7"):
        L.append(fmt(k, "launch"))
    L += [fmt("turn_stand", "turn"), fmt("turn_at3", "turn"), fmt("side05", "side"),
          fmt("dash7", "dash"), fmt("push5", "push"), ""]
    L += ["### Hardware report at 6 m/s", "", hardware(out), ""]

    if tables:
        L += ["## A. Training simulator (mjlab, 128 robots, 10 kg, no heading hold)", "",
              "### Worst-case payload placement, flat (whole-robot COM at the PS limits: +-7 cm, +14 cm)", "",
              "| placement | 3 m/s: speed / heading / lat per 10 m / falls | 5 m/s | 7 m/s |",
              "|---|---|---|---|"]
        for nm, rows in tables["worst"].items():
            cells = []
            for v in ("3.0", "5.0", "7.0"):
                r = rows.get(v)
                cells.append("-" if r is None else
                             f"{r['v_trk']:.2f} / {r['dpsi_abs']:.1f} deg / {r['lat10']:.2f} m / {100 * r['fall']:.0f}%")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L += ["", "### Rough terrain", "", "```", tables["rough"], "```", "",
              "### Flat", "", "```", tables["flat"], "```", ""]
    if off_txt is not None:
        L += ["## C. xTerra evaluator (eval_hs_dhav1w.sh)", "", "```", off_txt[-3000:], "```", ""]

    report = "\n".join(L)
    (out / "summary.md").write_text(report)
    (out / "mujoco.json").write_text(json.dumps(mjr, indent=1))
    print(report)
    print(f"\n[written] {out / 'summary.md'}")


if __name__ == "__main__":
    sys.exit(main())
