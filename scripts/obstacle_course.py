#!/usr/bin/env python3
"""Headless 10 cm obstacle-course test in xTerra's MuJoCo driver (CPU), for exported final.pt files.

    python scripts/obstacle_course.py <final.pt> [<final.pt> ...] [--h-max 0.10] [--seed 7] [--workers 12]
    python scripts/obstacle_course.py <final.pt> --log-run <run_dir> --iteration N   # also Bench/obst_* in TB

A straight 320 m lane on flat ground with an obstacle every ~1.2 m: blocks, curbs, logs, stones and
mounds, top heights drawn between 0.6 and 1.0 x ``--h-max`` (default 10 cm, the problem statement's
obstacles; taller than the 8.6 cm wheel radius, so a wheel cannot just roll over a block). Obstacles
span the lane, so every wheel meets them. The robot starts standing and gets an instant forward
command (like xTerra's evaluator; the exported wrapper ramps it), optionally with 10 kg on top.

Cases: 3, 5 and 7 m/s, each with 0 kg and 10 kg, 20 s. Per case: fall (70 deg), knee/shin contacts
with anything outside the robot (``knee_hits``: shins hitting obstacles count), steady speed and
distance, and a stall (steady speed below 0.3 m/s: stuck on an obstacle). Static scene (nothing is
moved at run time), so MuJoCo's collision midphase is valid here.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import _scene_builder as sb  # noqa: E402

SCENE_NAME = "scene_obstacle_course.xml"
CASES = [(v, kg) for v in (3.0, 5.0, 7.0) for kg in (0.0, 10.0)]
DURATION = 20.0


def build_obstacle_course(seed: int = 7, h_max: float = 0.10, length: float = 320.0, x0: float = 3.0,
                          spacing: tuple[float, float] = (0.9, 1.5), lane: float = 0.9) -> Path:
    """Write the obstacle-course scene next to the robot MJCF; returns its path."""
    rng = np.random.default_rng(seed)
    g = []
    x = x0
    i = 0
    common = 'contype="1" conaffinity="1" rgba="0.55 0.5 0.42 1"'
    while x < length:
        h = float(rng.uniform(0.6, 1.0) * h_max)
        y = float(rng.uniform(-0.25, 0.25))
        k = rng.random()
        if k < 0.30:  # block / curb across the lane
            hx, hy = float(rng.uniform(0.05, 0.30)), float(rng.uniform(lane, lane + 0.6))
            g.append(f'<geom name="oc_{i}" type="box" size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{x:.3f} {y:.3f} {h/2:.4f}" {common}/>')
        elif k < 0.55:  # log across the lane (diameter = h)
            ang = math.radians(float(rng.uniform(-25, 25)))
            c, s = math.cos(ang / 2), math.sin(ang / 2)
            q = (c * 0.707107, c * 0.707107, -s * 0.707107, s * 0.707107)
            g.append(f'<geom name="oc_{i}" type="cylinder" size="{h/2:.4f} {lane + 0.5:.3f}" pos="{x:.3f} {y:.3f} {h/2:.4f}" '
                     f'quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}" {common}/>')
        elif k < 0.80:  # a row of stones (spheres sunk so the top is at h)
            for yy in np.arange(-lane, lane + 1e-6, float(rng.uniform(0.25, 0.45))):
                r = float(rng.uniform(0.08, 0.18))
                g.append(f'<geom name="oc_{i}" type="sphere" size="{r:.3f}" pos="{x + rng.uniform(-0.1, 0.1):.3f} '
                         f'{yy + y:.3f} {h - r:.4f}" {common}/>')
                i += 1
        else:  # mound (wide flat ellipsoid)
            rz = float(rng.uniform(0.08, 0.16))
            g.append(f'<geom name="oc_{i}" type="ellipsoid" size="{rng.uniform(0.2, 0.45):.3f} {lane + 0.3:.3f} {rz:.3f}" '
                     f'pos="{x:.3f} {y:.3f} {h - rz:.4f}" {common}/>')
        i += 1
        x += float(rng.uniform(*spacing))
    xml = (sb._scene_header("dhav1w_obstacle_course", "dhav1w") + "  <worldbody>\n" + sb._SCENE_LIGHT + sb._FLOOR_GEOM
           + "\n".join("    " + s for s in g) + "\n  </worldbody>\n</mujoco>\n")
    return sb.write_scene(xml, SCENE_NAME, robot="dhav1w")


def _run(job):
    policy, v, kg = job
    import skate10_probe as sp

    try:
        r = sp.rollout(str(REPO), policy, v, 0.0, kg, 0.0, SCENE_NAME, DURATION)
    except Exception as e:  # noqa: BLE001
        r = {"error": str(e)[-300:]}
    return policy, v, kg, r


def summarise(rows: list) -> dict:
    ok = [r for *_, r in rows if "error" not in r]
    falls = sum(r["fell"] is not None for r in ok)
    stalls = sum(r["fell"] is None and r.get("v", 0.0) < 0.3 for r in ok)
    knee = sum(r["knee_hits"] > 0 for r in ok)
    sp = {f"{v:.0f}_{kg:.0f}": (r.get("v", 0.0) if r["fell"] is None else 0.0) for _, v, kg, r in rows if "error" not in r}
    return {"falls": falls, "stalls": stalls, "knee_runs": knee, "speed": sp,
            "speed_7_0kg": sp.get("7_0", 0.0), "speed_5_10kg": sp.get("5_10", 0.0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--h-max", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log-run", type=Path, default=None, help="also log Bench/obst_* into <run>/_probe")
    ap.add_argument("--iteration", type=int, default=None)
    a = ap.parse_args()
    build_obstacle_course(a.seed, a.h_max)
    jobs = [(str(Path(p).resolve()), v, kg) for p in a.policies for v, kg in CASES]
    with cf.ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        rows = list(ex.map(_run, jobs))
    out = {}
    for p in a.policies:
        pr = [row for row in rows if row[0] == str(Path(p).resolve())]
        for _, v, kg, r in pr:
            if "error" in r:
                print(f"{p}  {v:.0f} m/s {kg:.0f} kg  ERROR {r['error']}")
                continue
            st = "FELL" if r["fell"] is not None else ("STALL" if r.get("v", 0.0) < 0.3 else "ok")
            print(f"{p}  {v:.0f} m/s {kg:>2.0f} kg  {st:5s}  v {r.get('v', 0.0):5.2f}  dist {r.get('dist', 0.0):6.1f} m  "
                  f"knee_hits {r['knee_hits']:4d}  tilt_max {r['tilt_max']:5.1f}")
        out[p] = summarise(pr)
        print(f"{p}  SUMMARY {json.dumps(out[p])}")
    if a.log_run is not None and a.iteration is not None and len(a.policies) == 1:
        from torch.utils.tensorboard import SummaryWriter

        s = out[a.policies[0]]
        w = SummaryWriter(str(a.log_run / "_probe"))
        for k in ("falls", "stalls", "knee_runs", "speed_7_0kg", "speed_5_10kg"):
            w.add_scalar(f"Bench/obst_{k}", float(s[k]), a.iteration)
        w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
