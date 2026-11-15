#!/usr/bin/env python3
"""Goal check for a CG checkpoint in xTerra's MuJoCo driver (CPU only; the GPU keeps training).

Goals (user, 2026-11-15): >= 6.8 m/s on flat ground with no payload, no falls, high robustness,
great turning. Each checkpoint is exported exactly like a submission (``scripts/export_cg.py``)
except the forward clamp is opened (``--vx-max 10``) so the top speed is the policy's own; the
3 m/s^2 command rise stays. Scenarios (flat ground, run in parallel):

    flat_0kg      10 m/s command, no payload, 12 s     -> top speed (goal >= 6.8)
    flat_10kg     10 m/s command, 10 kg at +14 cm, 12 s
    turn_spot     standing, +2 rad/s, 8 s              -> achieved / commanded yaw rate
    turn_fast     5 m/s with +0.5 rad/s, 10 s          -> achieved / commanded yaw rate at speed
    push_side     3 m/s, 10 kg, 250 N x 0.1 s sideways push at 4 s, 8 s

    python scripts/cg_goal_probe.py check <run>/model_N.pt
    python scripts/cg_goal_probe.py watch <runs_root> [--suffix cg_scratch] [--every 800]

Writes <run>/_goal/<N>.json; ``scripts/tb_cg_important.py`` turns those into the 0_Goal_MuJoCo/*
curves on the important-curves page (across resumes). Speed = mean forward speed over the last 3 s; also the peak.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
SCEN = {
    "flat_0kg": dict(cmd=(10.0, 0.0, 0.0), dur=12.0, kg=0.0),
    "flat_10kg": dict(cmd=(10.0, 0.0, 0.0), dur=12.0, kg=10.0),
    "turn_spot": dict(cmd=(0.0, 0.0, 2.0), dur=8.0, kg=0.0),
    "turn_fast": dict(cmd=(5.0, 0.0, 0.5), dur=10.0, kg=0.0),
    "push_side": dict(cmd=(3.0, 0.0, 0.0), dur=8.0, kg=10.0, push=True),
}


def run_one(name: str, final: Path, dep: Path, out: Path) -> dict:
    s = SCEN[name]
    d = out / name
    argv = [PY, str(REPO / "scripts/sim2sim_mujoco_dhav1w.py"), "-m", str(SCENE), "-p", str(final),
            "--deploy-cfg", str(dep), "--cmd-vel", *map(str, s["cmd"]), "--duration", str(s["dur"]),
            "--analyze", "--analyze-dir", str(d)]
    if s["kg"]:
        argv += ["--payload-kg", str(s["kg"]), "--payload-com-z", "0.14"]
    if s.get("push"):
        argv += ["--push-force-n", "250", "--push-dir", "0", "1", "0", "--push-start-s", "4.0", "--push-dur-s", "0.1"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MUJOCO_GL="egl", PYTHONPATH=str(REPO))
    r = subprocess.run(argv, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    try:
        m = json.load(open(d / "metrics.json"))
        rows = list(csv.DictReader(open(d / "timeseries_policy.csv")))
    except (OSError, ValueError):
        return {"error": (r.stderr or r.stdout)[-400:]}
    t = [float(x["t"]) for x in rows]
    vx = [float(x["v_x"]) for x in rows]
    wz = [float(x["w_z"]) for x in rows]
    last = [i for i, ti in enumerate(t) if ti >= t[-1] - 3.0]
    st = m.get("stability", {})
    res = {"fell": bool(st.get("fell", False)), "roll_max_deg": round(57.3 * st.get("roll_abs_max", 0.0), 1),
           "pitch_max_deg": round(57.3 * st.get("pitch_abs_max", 0.0), 1),
           "speed": round(sum(vx[i] for i in last) / len(last), 3), "speed_peak": round(max(vx), 3)}
    if s["cmd"][2]:
        res["yaw_ratio"] = round(sum(wz[i] for i in last) / len(last) / s["cmd"][2], 3)
    return res


def check(ckpt: Path) -> dict:
    run = ckpt.parent
    n = int(re.search(r"model_(\d+)\.pt$", ckpt.name).group(1))
    out = run / "_goal" / str(n)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO))
    subprocess.run([PY, str(REPO / "scripts/export_cg.py"), str(ckpt), "--out", str(out / "export"), "--vx-max", "10"],
                   cwd=REPO, env=env, check=True, capture_output=True)
    final, dep = out / "export/final.pt", out / "export/deploy.yaml"
    with cf.ProcessPoolExecutor(max_workers=len(SCEN)) as ex:
        futs = {k: ex.submit(run_one, k, final, dep, out) for k in SCEN}
        res = {k: f.result() for k, f in futs.items()}
    summary = {
        "iteration": n,
        "top_speed_flat_0kg": res["flat_0kg"].get("speed"),
        "top_speed_flat_0kg_peak": res["flat_0kg"].get("speed_peak"),
        "top_speed_flat_10kg": res["flat_10kg"].get("speed"),
        "yaw_ratio_spot_2rad": res["turn_spot"].get("yaw_ratio"),
        "yaw_ratio_5ms_05rad": res["turn_fast"].get("yaw_ratio"),
        "falls": sum(1 for r in res.values() if r.get("fell")),
        "push_survived": int(not res["push_side"].get("fell", True)),
        "goal_speed_met": int((res["flat_0kg"].get("speed") or 0.0) >= 6.8),
        "runs": res,
    }
    (run / "_goal" / f"{n}.json").write_text(json.dumps(summary, indent=1))
    return summary


def to_tb(run: Path, s: dict) -> None:
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(str(run / "_important"))
    for k in ("top_speed_flat_0kg", "top_speed_flat_0kg_peak", "top_speed_flat_10kg", "yaw_ratio_spot_2rad",
              "yaw_ratio_5ms_05rad", "falls", "push_survived", "goal_speed_met"):
        if s.get(k) is not None:
            w.add_scalar(f"0_Goal_MuJoCo/{k}", float(s[k]), s["iteration"])
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("ckpt", type=Path)
    w = sub.add_parser("watch")
    w.add_argument("run", type=Path, help="folder holding the run folders (each resume makes one)")
    w.add_argument("--suffix", default="cg_scratch")
    w.add_argument("--every", type=int, default=800)
    a = ap.parse_args()
    if a.cmd == "check":
        s = check(a.ckpt)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}))
        return 0
    done: set = set()
    while True:
        cks = sorted(a.run.glob(f"*_{a.suffix}/model_*.pt"), key=lambda q: int(re.search(r"model_(\d+)", q.name).group(1)))
        for p in cks:
            n = int(re.search(r"model_(\d+)", p.name).group(1))
            if n % a.every or (p, n) in done or (p.parent / "_goal" / f"{n}.json").exists():
                continue
            time.sleep(20)
            try:
                s = check(p)
                print(f"[goal] {json.dumps({k: v for k, v in s.items() if k != 'runs'})}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[goal] {n}: failed: {e}", flush=True)
            done.add((p, n))
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
