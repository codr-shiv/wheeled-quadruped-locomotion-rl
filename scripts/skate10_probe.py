#!/usr/bin/env python3
"""Skate10 checks in xTerra's MuJoCo driver, written to TensorBoard (CPU only).

    # one checkpoint, print the table
    python scripts/skate10_probe.py check <run>/model_N.pt
    # watch a training run: every --every iterations export + battery + TensorBoard
    python scripts/skate10_probe.py watch <run_dir> [--every 200] [--workers 12]

Each checked checkpoint is exported exactly as it would be submitted
(``scripts/export_skate10.py``: forward clamp + ramp + heading slots) into
``<run>/_probe/<N>/`` and driven through ``scripts/sim2sim_mujoco_dhav1w.py``
(xTerra's physics, actuator model and observation pipeline) from a detached
git worktree, so a branch switch in the shared checkout cannot change the
code under a running check. Commands are applied from step 0, like xTerra's
evaluator. A fall is 70 deg of pitch or roll (the hardware trip). A knee
contact is any thigh or upper-calf geom touching the ground.

TensorBoard tags (``<run>/_probe``), step = iteration:
  Probe/speed_10cmd_0kg, Probe/speed_10cmd_10kg, Probe/speed_10cmd_10kg_rough,
  Probe/speed_7cmd_0kg            steady forward speed (m/s)
  Probe/falls                     runs that tipped past 70 deg (want 0)
  Probe/knee_contact_runs         runs with any knee/thigh ground contact (want 0)
  Probe/knee_min_m                lowest knee height seen in any run
  Probe/yaw_ratio_*               achieved / commanded turn rate
  Probe/turn_tilt_max_deg         worst tilt while turning
  Probe/drift_side_payload_m10    lateral drift per 10 m, 10 kg 7 cm to the side
  Probe/est_*                     (Skate10P) predictor vs MuJoCo truth: body velocity error (m/s),
                                  payload mass error (kg, 10 kg runs), sideways COM error (cm,
                                  side-payload runs)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCENES = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls"

# name, vx, wz, payload kg, lateral payload shift (m, payload body), scene, seconds
BATTERY = [
    ("speed_10cmd_0kg", 10.0, 0.0, 0.0, 0.0, "scene_flat.xml", 14.0),
    ("speed_10cmd_10kg", 10.0, 0.0, 10.0, 0.0, "scene_flat.xml", 14.0),
    ("speed_10cmd_10kg_rough", 10.0, 0.0, 10.0, 0.0, "scene_rough_dr_s0.xml", 14.0),
    ("speed_7cmd_0kg", 7.0, 0.0, 0.0, 0.0, "scene_flat.xml", 12.0),
    ("drift_side_payload", 10.0, 0.0, 10.0, 0.23, "scene_flat.xml", 14.0),
    ("yaw_0ms_2rad", 0.0, 2.0, 0.0, 0.0, "scene_flat.xml", 8.0),
    ("yaw_0ms_m2rad", 0.0, -2.0, 0.0, 0.0, "scene_flat.xml", 8.0),
    ("yaw_3ms_1rad", 3.0, 1.0, 0.0, 0.0, "scene_flat.xml", 10.0),
    ("yaw_6ms_05rad", 6.0, 0.5, 0.0, 0.0, "scene_flat.xml", 10.0),
    ("yaw_6ms_m05rad", 6.0, -0.5, 0.0, 0.0, "scene_flat.xml", 10.0),
    ("yaw_6ms_05rad_side", 6.0, 0.5, 10.0, 0.23, "scene_flat.xml", 10.0),
    ("yaw_6ms_m05rad_side", 6.0, -0.5, 10.0, 0.23, "scene_flat.xml", 10.0),
]


def rollout(wt: str, policy: str, vx: float, wz: float, kg: float, y_off: float, scene: str, dur: float) -> dict:
    """One MuJoCo run; returns fall time, tilt, knee clearance/contacts, speed, yaw rate, drift."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, f"{wt}/scripts")
    os.chdir(wt)
    import mujoco
    import numpy as np
    import sim2sim_mujoco_dhav1w as s2s

    argv = ["-m", f"{wt}/xterra_loco/mjlab/assets/dhav1w/xmls/{scene}", "-p", policy,
            "--cmd-vel", str(vx), "0", str(wz), "--duration", str(dur)]
    if kg > 0:
        argv += ["--payload-kg", str(kg), "--payload-com-z", "0.10"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        args = s2s._build_parser().parse_args(argv)
        ctx = s2s.build_context(args)
    m, base = ctx.model, ctx.base_id
    if y_off and kg > 0:
        m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "eval_payload")][1] += y_off
    knee = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf_link") for leg in ("FL", "FR", "RL", "RR")]
    robot = set()
    for b in range(m.nbody):
        r = b
        while r not in (0, base):
            r = m.body_parentid[r]
        if r == base:
            robot.add(b)
    st = {"tilt": 0.0, "fell": None, "kmin": 9.0, "knee_hits": 0, "n": 0, "log": [], "est": []}
    pol = getattr(ctx, "torch_policy", None)
    has_pred = pol is not None and hasattr(pol, "last_pred")
    pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "eval_payload") if kg > 0 else -1

    class Fell(Exception):
        pass

    orig = mujoco.mj_step

    def step(mm, dd):
        orig(mm, dd)
        st["n"] += 1
        R = dd.xmat[base].reshape(3, 3)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        st["tilt"] = max(st["tilt"], tilt)
        if dd.time > 0.5:
            st["kmin"] = min(st["kmin"], min(float(dd.xpos[b][2]) for b in knee))
        for c in dd.contact[: dd.ncon]:
            b1, b2 = mm.geom_bodyid[c.geom1], mm.geom_bodyid[c.geom2]
            if (b1 in robot) != (b2 in robot):
                g = c.geom1 if b1 in robot else c.geom2
                n = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if "thigh" in n or "calf_collision1" in n or "calf_collision2" in n:
                    st["knee_hits"] += 1
        if has_pred and st["n"] % 20 == 0 and dd.time > 2.0:
            e = pol.last_pred[0].detach().cpu().numpy()
            v_b = R.T @ dd.qvel[0:3]
            mb, ib = mm.body_mass[base], mm.body_ipos[base]
            com = ib.copy()
            if pb >= 0:  # composite trunk + payload COM in the base frame (the training target)
                pp = R.T @ (dd.xipos[pb] - dd.xpos[base])
                com = (mb * ib + kg * pp) / (mb + kg)
            st["est"].append((float(np.linalg.norm(e[0:3] - v_b)), abs(float(e[3]) * 20.0 - kg),
                              abs(float(e[6]) * 0.20 - float(com[1])) * 100.0))
        if st["n"] % 10 == 0:
            p = dd.xpos[base]
            st["log"].append((float(dd.time), float(p[0]), float(p[1]), math.atan2(R[1, 0], R[0, 0])))
        if tilt >= 70.0:
            st["fell"] = float(dd.time)
            raise Fell()

    s2s.mujoco.mj_step = step
    try:
        with contextlib.redirect_stdout(buf):
            s2s._rollout(**vars(ctx))
    except Fell:
        pass
    finally:
        s2s.mujoco.mj_step = orig
    out = {"fell": st["fell"], "tilt_max": round(st["tilt"], 1), "knee_min": round(st["kmin"], 3),
           "knee_hits": st["knee_hits"]}
    if st["est"]:
        E = np.asarray(st["est"])
        out["est_vel_err"] = round(float(E[:, 0].mean()), 3)
        out["est_mass_err_kg"] = round(float(E[:, 1].mean()), 2)
        out["est_comy_err_cm"] = round(float(E[:, 2].mean()), 2)
    L = np.asarray(st["log"])
    if len(L) > 40:
        # Steady window: from 3 s (or the last 6 s), but never empty, so a run
        # that falls at 2-3 s is reported as a fall instead of crashing the
        # whole check (12,200 and 12,400 on 14 Nov).
        w = L[:, 0] >= min(max(3.0, L[-1, 0] - 6.0), L[-1, 0] - 1.0)
        t, x, y, yaw = L[w, 0], L[w, 1], L[w, 2], np.unwrap(L[w, 3])
        dt = t[-1] - t[0]
        out["v"] = round(float(np.hypot(x[-1] - x[0], y[-1] - y[0]) / dt), 3)
        out["wz"] = round(float((yaw[-1] - yaw[0]) / dt), 3)
        dist = float(np.hypot(L[-1, 1] - L[0, 1], L[-1, 2] - L[0, 2]))
        out["drift_m10"] = round(abs(float(L[-1, 2] - L[0, 2])) / max(abs(float(L[-1, 1] - L[0, 1])), 1e-3) * 10, 3)
        out["dist"] = round(dist, 1)
    return out


def _run(args):
    return args[0], rollout(*args[1:])


def battery(wt: str, policy: str, workers: int) -> dict:
    jobs = [(n, wt, policy, vx, wz, kg, yo, sc, d) for n, vx, wz, kg, yo, sc, d in BATTERY]
    res = {}
    with cf.ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        for name, r in ex.map(_run, jobs):
            res[name] = r
    return res


def scalars(res: dict) -> dict:
    import numpy as np

    s = {}
    for k in ("speed_10cmd_0kg", "speed_10cmd_10kg", "speed_10cmd_10kg_rough", "speed_7cmd_0kg"):
        s[f"Probe/{k}"] = res[k].get("v", 0.0) if res[k]["fell"] is None else 0.0
    s["Probe/falls"] = float(sum(r["fell"] is not None for r in res.values()))
    s["Probe/knee_contact_runs"] = float(sum(r["knee_hits"] > 0 for r in res.values()))
    s["Probe/knee_min_m"] = min(r["knee_min"] for r in res.values())
    s["Probe/drift_side_payload_m10"] = res["drift_side_payload"].get("drift_m10", float("nan"))
    for n, vx, wz, *_ in BATTERY:
        if n.startswith("yaw_"):
            s[f"Probe/yaw_ratio_{n[4:]}"] = res[n].get("wz", 0.0) / wz
    s["Probe/turn_tilt_max_deg"] = max(r["tilt_max"] for n, r in res.items() if n.startswith("yaw_"))
    if any("est_vel_err" in r for r in res.values()):
        s["Probe/est_vel_err_mps"] = float(np.mean([r["est_vel_err"] for r in res.values() if "est_vel_err" in r]))
        s["Probe/est_mass_err_kg"] = float(np.mean([r["est_mass_err_kg"] for n, r in res.items()
                                                    if "est_mass_err_kg" in r and "10kg" in n]))
        side = [r["est_comy_err_cm"] for n, r in res.items() if "est_comy_err_cm" in r and "side" in n]
        s["Probe/est_comy_err_cm_side_payload"] = float(np.mean(side)) if side else float("nan")
    return s


def make_worktree(path: Path) -> Path:
    if not path.exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(path), "HEAD"], cwd=REPO, check=True,
                       capture_output=True)
    for f in ("scene_flat.xml", "scene_rough_dr_s0.xml"):
        if (SCENES / f).exists():
            shutil.copy(SCENES / f, path / "xterra_loco/mjlab/assets/dhav1w/xmls" / f)
    return path


def export(ckpt: Path, out: Path) -> Path:
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    tool = "export_predictor.py" if any(k.startswith("predictor.") for k in sd) else "export_skate10.py"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / tool), str(ckpt), "--out", str(out)],
                       cwd=REPO, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return out / "final.pt"


def check(ckpt: Path, wt: Path, workers: int) -> tuple[dict, dict]:
    pol = export(ckpt, ckpt.parent / "_probe" / re.search(r"model_(\d+)", ckpt.name).group(1))
    res = battery(str(wt), str(pol), workers)
    return res, scalars(res)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("check", "watch"))
    ap.add_argument("path", type=Path)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--worktree", type=Path, default=Path("/home/robotics/xterra_wt_skate10_probe"))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    wt = make_worktree(a.worktree)
    if a.mode == "check":
        res, s = check(a.path.resolve(), wt, a.workers)
        print(json.dumps(res, indent=1))
        print(json.dumps(s, indent=1))
        return 0

    from torch.utils.tensorboard import SummaryWriter

    run = a.path.resolve()
    w = SummaryWriter(str(run / "_probe"))
    done_f = run / "_probe" / "done.json"
    done = set(json.loads(done_f.read_text())) if done_f.exists() else set()
    best = None
    print(f"[probe] watching {run} every {a.every} iterations", flush=True)
    while True:
        cks = sorted(run.glob("model_*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
        todo = [p for p in cks if int(re.search(r"(\d+)", p.stem).group(1)) % a.every == 0 and p.name not in done]
        for p in todo[-1:]:  # newest only: never fall behind training
            it = int(re.search(r"(\d+)", p.stem).group(1))
            time.sleep(20)  # let the save (and its curriculum rewrite) finish
            try:
                res, s = check(p, wt, a.workers)
            except Exception as e:  # noqa: BLE001
                print(f"[probe] {p.name} failed: {e}", flush=True)
                done.add(p.name)
                continue
            for k, v in s.items():
                w.add_scalar(k, v, it)
            w.flush()
            (run / "_probe" / f"{it}.json").write_text(json.dumps({"runs": res, "scalars": s}, indent=1))
            done.add(p.name)
            done_f.write_text(json.dumps(sorted(done)))
            ok = s["Probe/falls"] == 0 and s["Probe/knee_contact_runs"] == 0
            score = s["Probe/speed_10cmd_10kg"] + s["Probe/speed_10cmd_0kg"]
            if ok and (best is None or score > best[0]):
                best = (score, it)
                dst = run / "best_probe"
                dst.mkdir(exist_ok=True)
                shutil.copy(p, dst / "model_best.pt")
                (dst / "best_info.json").write_text(json.dumps({"iteration": it, **s}, indent=1))
            print(f"[probe] {it}: " + "  ".join(f"{k[6:]}={v:.2f}" for k, v in s.items()), flush=True)
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
