#!/usr/bin/env python3
"""gallop_experiment checkpoint probe (CPU, MuJoCo, xTerra's sim2sim driver).

For every new ``model_N.pt`` with N % EVERY == 0 in a run folder: export it like the submission
(vx -2..7, vy 0.5, wz 2) and measure what the user asked for:

  stand_10kg   zero command, 10 kg at +14 cm, 6 s   -> front knee height, base height (stance)
  fast_0kg     7 m/s, 10 s                           -> top speed, wheel x vs hip, wheelbase, CG
  fast_10kg    7 m/s, 10 kg, 10 s                    -> same with payload
  push_side    3 m/s, 10 kg, 250 N x 0.1 s sideways  -> falls
  push_down    3 m/s, 10 kg, 250 N x 0.1 s diagonal down-forward-side -> falls

Writes <out>/<N>/summary.json and appends one line per checkpoint to <out>/probe.log.

    python scripts/gallop_probe.py watch <run_dir> [--every 400] [--out <run_dir>/_gallop]
    python scripts/gallop_probe.py one <run_dir>/model_N.pt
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

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
PAY = ["--payload-kg", "10", "--payload-com-z", "0.14"]
SCEN = {
    "stand_10kg": dict(cmd=(0, 0, 0), dur=6, extra=PAY),
    "fast_0kg": dict(cmd=(7, 0, 0), dur=10, extra=[]),
    "fast_10kg": dict(cmd=(7, 0, 0), dur=10, extra=PAY),
    "push_side": dict(cmd=(3, 0, 0), dur=8, extra=PAY + ["--push-force-n", "250", "--push-dir", "0", "1", "0",
                                                         "--push-start-s", "4.0", "--push-dur-s", "0.1"]),
    "push_down": dict(cmd=(3, 0, 0), dur=8, extra=PAY + ["--push-force-n", "250", "--push-dir", "0.5", "-0.5", "-0.7",
                                                         "--push-start-s", "4.0", "--push-dur-s", "0.1"]),
}
L1, L2 = 0.25, 0.22088353
LEGS = ("FL", "FR", "RL", "RR")


def fk_metrics(d: Path) -> dict:
    import mujoco
    from scipy.spatial.transform import Rotation as Rot

    m = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(m)
    jadr = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]  # noqa: E731
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    P = list(csv.DictReader(open(d / "timeseries_policy.csv")))
    S = list(csv.DictReader(open(d / "timeseries_sim.csv")))
    ts = np.array([float(r["t"]) for r in S])
    rows = []
    for r in P:
        t = float(r["t"])
        s = S[int(np.searchsorted(ts, t).clip(0, len(S) - 1))]
        data.qpos[:3] = [float(r["base_x"]), float(r["base_y"]), float(r["base_z"])]
        q = Rot.from_euler("xyz", [float(r["roll"]), float(r["pitch"]), float(r["yaw"])]).as_quat()
        data.qpos[3:7] = [q[3], q[0], q[1], q[2]]
        for leg in LEGS:
            for j in ("hip", "thigh", "calf", "wheel"):
                data.qpos[jadr(f"{leg}_{j}_joint")] = float(s[f"q_{leg}_{j}_joint"])
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        R = data.xmat[bid("base")].reshape(3, 3)
        pb = data.xpos[bid("base")]
        ground = np.mean([data.xpos[bid(f"{leg}_wheel")][2] for leg in LEGS]) - 0.086
        knee = [data.xpos[bid(f"{leg}_calf_link")][2] - ground for leg in LEGS]
        dx = [(R.T @ (data.xpos[bid(f"{leg}_wheel")] - data.xpos[bid(f"{leg}_thigh_link")]))[0] for leg in LEGS]
        rows.append([t, float(r["v_x"]), *knee, *dx, float(r["base_z"]) - ground,
                     data.subtree_com[bid("base")][2] - ground])
    A = np.array(rows)
    last = A[:, 0] >= A[-1, 0] - 3.0
    B = A[last]
    wb = 0.447 + np.minimum(A[:, 6] - A[:, 8], A[:, 7] - A[:, 9])
    return {
        "speed": round(float(B[:, 1].mean()), 3),
        "knee_front_min": round(float(A[:, 2:4].min()), 3), "knee_front_last": round(float(B[:, 2:4].mean()), 3),
        "base_h_last": round(float(B[:, 10].mean()), 3),
        "front_dx_last": round(float(B[:, 6:8].mean()), 3), "front_dx_min": round(float(A[:, 6:8].min()), 3),
        "rear_dx_last": round(float(B[:, 8:10].mean()), 3), "rear_dx_max": round(float(A[:, 8:10].max()), 3),
        "wheelbase_min": round(float(wb.min()), 3), "wheelbase_last": round(float(wb[last].mean()), 3),
        "cg_robot_min": round(float(A[:, 11].min()), 3),
    }


def run_one(name: str, final: Path, dep: Path, out: Path) -> dict:
    s = SCEN[name]
    d = out / name
    argv = [PY, str(REPO / "scripts/sim2sim_mujoco_dhav1w.py"), "-m", str(SCENE), "-p", str(final),
            "--deploy-cfg", str(dep), "--cmd-vel", *map(str, s["cmd"]), "--duration", str(s["dur"]),
            "--analyze", "--analyze-dir", str(d), "--plot-format", "none", *s["extra"]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MUJOCO_GL="egl", PYTHONPATH=str(REPO))
    r = subprocess.run(argv, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    try:
        st = json.load(open(d / "metrics.json")).get("stability", {})
        res = fk_metrics(d)
    except (OSError, ValueError, IndexError) as e:
        return {"error": f"{e}: {(r.stderr or r.stdout)[-300:]}"}
    res["fell"] = bool(st.get("fell", False))
    return res


def check(ckpt: Path, out_root: Path) -> dict:
    n = int(re.search(r"model_(\d+)\.pt$", ckpt.name).group(1))
    out = out_root / str(n)
    out.mkdir(parents=True, exist_ok=True)
    exp = out / "export"
    subprocess.run([PY, str(REPO / "scripts/export_cg.py"), str(ckpt), "--out", str(exp), "--vx-max", "7",
                    "--vx-min", "-2", "--vy-max", "0.5", "--wz-max", "2"], cwd=REPO, check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO)), capture_output=True)
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {k: ex.submit(run_one, k, exp / "final.pt", exp / "deploy.yaml", out) for k in SCEN}
        res = {k: f.result() for k, f in futs.items()}
    res["iteration"] = n
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    g = lambda k, f: res.get(k, {}).get(f, float("nan"))  # noqa: E731
    falls = sum(int(v.get("fell", True)) for k, v in res.items() if isinstance(v, dict))
    line = (f"{n}: speed 0kg {g('fast_0kg', 'speed')} 10kg {g('fast_10kg', 'speed')} | stand10 knee "
            f"{g('stand_10kg', 'knee_front_last')} base {g('stand_10kg', 'base_h_last')} | front dx fast "
            f"{g('fast_0kg', 'front_dx_last')} (min {g('fast_0kg', 'front_dx_min')}) rear {g('fast_0kg', 'rear_dx_last')}"
            f" | wheelbase min {g('fast_0kg', 'wheelbase_min')}/{g('fast_10kg', 'wheelbase_min')} | CG robot min "
            f"{g('fast_10kg', 'cg_robot_min')} | falls {falls}/5")
    with open(out_root / "probe.log", "a") as fh:
        fh.write(time.strftime("%m-%d %H:%M ") + line + "\n")
    print(line, flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("watch", "one"))
    ap.add_argument("path", type=Path)
    ap.add_argument("--every", type=int, default=400)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.mode == "one":
        check(a.path, a.out or a.path.parent / "_gallop")
        return 0
    out = a.out or a.path / "_gallop"
    out.mkdir(parents=True, exist_ok=True)
    while True:
        cks = sorted(a.path.glob("model_*.pt"), key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))
        todo = [p for p in cks if int(re.search(r"(\d+)", p.name).group(1)) % a.every == 0
                and not (out / re.search(r"(\d+)", p.name).group(1) / "summary.json").exists()]
        if todo:
            try:
                check(todo[-1] if len(todo) > 2 else todo[0], out)  # catch up on the newest when behind
            except Exception as e:  # noqa: BLE001
                print(f"[gallop_probe] {todo[0].name}: {e}", flush=True)
                time.sleep(120)
        else:
            time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
