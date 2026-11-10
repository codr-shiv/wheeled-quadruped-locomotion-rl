#!/usr/bin/env python3
"""Real-run checks that the official evaluator does not cover.

    python scripts/robust_suite.py <policy.pt> <iteration> <tb_logdir> [--quick] [--voltage]

Runs the simulator copy in scripts/dev/ (same physics as the official script,
plus payload COM offsets and wheel friction) in fixed worlds, and writes
<tb_logdir>/_suite at step <iteration>. Prints lines starting with SUITE.

  drift    7 m/s command for 20 s with nobody steering, unloaded and with payload.
  lowdrift 1, 2 and 3 m/s commands for 12 s with nobody steering.
  stop     7 m/s for 10 s, then full stick release to zero.
  driver   a simulated driver holds a straight line for 100 m (0.3 s reaction).
  stand    zero command with payload: distance from the calibrated standing pose.
  launch   full-stick step commands from standing, with 10 kg.
  stick    7 m/s with radio stick jitter, with 10 kg.
  grass    soft ground plus rolling drag, with 10 kg.
  voltage  (only with --voltage) motor speed and torque scaled down for battery sag.

--quick runs only the drift, launch and stop checks, for use at every checkpoint.
--only=launch_,stop_,stick_,stand_ runs only the tests whose tag starts with one of these.
--margin adds worlds beyond the problem statement (12 kg, COM +10/-10/+18 cm).
CPU only, so it does not slow a training run on the GPU.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SCENE = str(REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml")
SIM = REPO / "scripts/dev/sim2sim_dr.py"
LEGS = ("FL", "FR", "RL", "RR")
DEFAULT_POSE = {
    "FL": (0.0, 0.65, -1.44), "FR": (0.0, 0.65, -1.44),
    "RL": (0.0, 0.87, -1.37528), "RR": (0.0, 0.87, -1.37528),
}
WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in LEGS)
DRIVER_DELAY_S = 0.3
DRIVER_RATE_HZ = 10.0
DRIVER_YAW_LIMIT = 0.5  # rad/s, the trained yaw range
GRASS_SOLREF = (0.05, 1.0)  # time constant (default 0.02) and damping ratio
GRASS_CRR = 0.08  # rolling drag as a fraction of the wheel's normal force


def _child(spec_path: str) -> int:
    spec = json.load(open(spec_path))
    sys.path[:0] = [str(REPO / "scripts/dev"), str(REPO / "scripts")]
    os.chdir(REPO)
    import _contacts
    import mujoco

    log: list[list[float]] = []
    state: dict = {"cmd": None, "ids": None, "queue": [], "yaw_cmd": 0.0, "next": 0.0}
    rng = random.Random(8914)
    orig_read = _contacts.ContactProbe.read
    mode = spec["mode"]

    def read(self, model, data):
        n, t, w = orig_read(self, model, data)
        if state["ids"] is None:
            state["ids"] = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in WHEEL_BODIES]
        q = data.qpos[3:7]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]))
        vx = float(data.qvel[0] * math.cos(yaw) + data.qvel[1] * math.sin(yaw))
        cmd = state["cmd"]
        if cmd is not None:
            if mode == "stop":
                cmd[0] = 7.0 if data.time < spec["stop_at"] else 0.0
            elif mode == "stick" and int(data.time * 2000) % 40 == 0:  # new jitter at 50 Hz
                cmd[0] = 7.0 + rng.uniform(-0.2, 0.2)
                cmd[2] = rng.uniform(-0.05, 0.05)
            elif mode == "driver":
                state["queue"].append((data.time, float(data.qpos[1]), yaw))
                while state["queue"] and state["queue"][0][0] < data.time - DRIVER_DELAY_S:
                    _, y, psi = state["queue"].pop(0)
                    if data.time >= state["next"]:
                        state["next"] = data.time + 1.0 / DRIVER_RATE_HZ
                        state["yaw_cmd"] = float(np.clip(-1.5 * psi - 0.15 * y, -DRIVER_YAW_LIMIT, DRIVER_YAW_LIMIT))
                cmd[2] = state["yaw_cmd"]
        data.xfrc_applied[state["ids"], :3] = 0.0
        if spec.get("crr", 0.0) > 0.0:
            v6 = np.zeros(6)
            for i, b in enumerate(state["ids"]):
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                sp = float(np.hypot(v6[3], v6[4]))
                if n[i] > 1.0 and sp > 0.05:
                    data.xfrc_applied[b, :2] = -spec["crr"] * n[i] * v6[3:5] / sp
        log.append([data.time, float(data.qpos[0]), float(data.qpos[1]), yaw, vx])
        return n, t, w

    _contacts.ContactProbe.read = read
    sys.argv = ["sim2sim_dr.py", *spec["argv"]]
    import sim2sim_dr as sim

    orig_rollout = sim._rollout

    def rollout(**kw):
        state["cmd"] = kw["cmd_vel"]
        return orig_rollout(**kw)

    sim._rollout = rollout
    if spec.get("solref"):
        orig_load = sim.load_model

        def load(*a, **k):
            m = orig_load(*a, **k)
            m.geom_solref[:] = np.asarray(spec["solref"])
            return m

        sim.load_model = load
    try:
        sim.main()
    finally:
        np.save(spec["out"], np.asarray(log))
    return 0


def _deploy_for(ckpt: str) -> str:
    from motor_probe import _deploy_for as f

    return f(ckpt)


def _job(tag: str, mode: str, cmd, duration: float, kg=0.0, z=0.1, xy=None, mu=None, **kw) -> dict:
    return dict(tag=tag, mode=mode, cmd=cmd, duration=duration, kg=kg, z=z, xy=xy, mu=mu, **kw)


def jobs_for(quick: bool, voltage: bool, margin: bool = False) -> list[dict]:
    full7 = (7.0, 0.0, 0.0)
    j = [
        _job("drift_0kg", "plain", full7, 20),
        _job("drift_10kg", "plain", full7, 20, kg=10),
        _job("drift_10kg_com_ff", "plain", full7, 20, kg=10, xy=(0.07, 0.07)),
        _job("drift_10kg_com_bb", "plain", full7, 20, kg=10, xy=(-0.07, -0.07)),
        _job("drift_12kg_top", "plain", full7, 20, kg=12, z=0.14, xy=(0.07, -0.07)),
        _job("launch_7", "plain", full7, 8, kg=10),
        _job("launch_3", "plain", (3.0, 0.0, 0.0), 8, kg=10),
        _job("stop_0kg", "stop", full7, 16, stop_at=10.0),
        _job("stop_10kg", "stop", full7, 16, kg=10, stop_at=10.0),
    ]
    for v in (1.0, 2.0, 3.0):
        for kg in (0.0, 10.0):
            j.append(_job(f"lowdrift_{v:g}_{kg:g}kg", "plain", (v, 0.0, 0.0), 12, kg=kg))
    if quick:
        return j
    j += [
        _job("launch_1", "plain", (1.0, 0.0, 0.0), 8, kg=10),
        _job("launch_5", "plain", (5.0, 0.0, 0.0), 8, kg=10),
        _job("driver_10kg", "driver", full7, 22, kg=10),
        _job("driver_10kg_com", "driver", full7, 22, kg=10, xy=(0.07, 0.07)),
        _job("driver_12kg_top", "driver", full7, 22, kg=12, z=0.14, xy=(0.07, -0.07)),
        _job("stand_10kg", "plain", (0.0, 0.0, 0.0), 8, kg=10),
        _job("stand_12kg_top", "plain", (0.0, 0.0, 0.0), 8, kg=12, z=0.14, xy=(0.07, -0.07)),
        _job("stick_10kg", "stick", full7, 14, kg=10),
        _job("grass_0kg", "plain", full7, 14, mu=0.6, solref=GRASS_SOLREF, crr=GRASS_CRR),
        _job("grass_10kg", "plain", full7, 14, kg=10, mu=0.6, solref=GRASS_SOLREF, crr=GRASS_CRR),
        _job("grass_soft_only", "plain", full7, 14, kg=10, mu=0.6, solref=GRASS_SOLREF),
        _job("grass_drag_only", "plain", full7, 14, kg=10, mu=0.6, crr=GRASS_CRR),
    ]
    if margin:
        j += [
            _job("margin_drift", "plain", full7, 20, kg=12, z=0.18, xy=(0.10, -0.10)),
            _job("margin_stop", "stop", full7, 16, kg=12, z=0.18, xy=(0.10, -0.10), stop_at=10.0),
        ]
    if voltage:
        for f in (1.0, 0.95, 0.9, 0.85):
            j.append(_job(f"volt_{int(f * 100)}", "plain", full7, 20, kg=10, voltage=f))
    return j


def _scaled_deploy(path: str, f: float, out: str) -> str:
    import yaml

    d = yaml.safe_load(open(path))
    a = d["actuator"]
    a["saturation_effort"] = [None if x is None else float(x) * f for x in a["saturation_effort"]]
    a["velocity_limit"] = [None if x is None else float(x) * f for x in a["velocity_limit"]]
    yaml.safe_dump(d, open(out, "w"), sort_keys=False)
    return out


def _run(ckpt: str, deploy: str, work: str, job: dict) -> dict:
    tag = job["tag"]
    out = os.path.join(work, tag)
    os.makedirs(out, exist_ok=True)
    dep = _scaled_deploy(deploy, job["voltage"], os.path.join(out, "deploy.yaml")) if "voltage" in job else deploy
    cmd = job["cmd"]
    argv = ["-m", SCENE, "-p", ckpt, "--deploy-cfg", dep, "--cmd-vel", *map(str, cmd),
            "--duration", str(job["duration"]), "--analyze", "--analyze-dir", out]
    if job["kg"]:
        argv += ["--payload-kg", str(job["kg"]), "--payload-com-z", str(job["z"])]
    if job.get("xy"):
        argv += ["--payload-com-xy", *map(str, job["xy"])]
    if job.get("mu"):
        argv += ["--wheel-friction", str(job["mu"])]
    spec = dict(mode=job["mode"], argv=argv, out=out + ".npy", stop_at=job.get("stop_at", 0.0),
                crr=job.get("crr", 0.0), solref=job.get("solref"))
    sp = out + ".json"
    json.dump(spec, open(sp, "w"))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, __file__, "--child", sp], cwd=REPO, capture_output=True, text=True, env=env)
    if not os.path.exists(os.path.join(out, "metrics.json")):
        return {"tag": tag, "error": (r.stdout + r.stderr)[-500:]}
    return {"tag": tag, **_measure(job, out)}


def _measure(job: dict, out: str) -> dict:
    m = json.load(open(os.path.join(out, "metrics.json")))
    st = m["stability"]
    L = np.load(out + ".npy")
    t, x, y, yaw, vx = L.T
    res = {"fell": bool(st["fell"]), "tilt_deg": math.degrees(max(st["roll_abs_max"], st["pitch_abs_max"])),
           "self_coll_frac": m["self_collision"]["steps_frac"], "self_coll_N": m["self_collision"]["max_force_N"]}
    if res["fell"]:
        return res
    if job["cmd"][0] > 0.0:
        res["cruise"] = float(vx[t > 6.0].mean()) if (t > 6.0).any() else float("nan")
        res["v_last3s"] = float(vx[t > t[-1] - 3.0].mean())
    res["y_end"] = float(y[-1])
    res["yaw_end"] = float(yaw[-1])
    if job["mode"] == "plain" and job["cmd"][0] > 0.0:
        i = int(np.argmax(x >= 100.0)) if (x >= 100.0).any() else len(x) - 1
        res["y_100m"] = float(y[i])
        res["yaw_100m"] = float(yaw[i])
    if job["mode"] == "driver":
        i = int(np.argmax(x >= 100.0)) if (x >= 100.0).any() else len(x) - 1
        res["y_max"] = float(np.abs(y[: i + 1]).max())
        res["t_100m"] = float(t[i])
    if job["mode"] == "stop":
        after = t > job["stop_at"]
        below = np.where(after & (np.abs(vx) < 0.3))[0]
        res["stop_s"] = float(t[below[0]] - job["stop_at"]) if len(below) else float("nan")
        res["stop_m"] = float(x[below[0]] - x[np.searchsorted(t, job["stop_at"])]) if len(below) else float("nan")
        res["v_before"] = float(vx[(t > job["stop_at"] - 2.0) & (t < job["stop_at"])].mean())
    if job["cmd"][0] == 0.0:
        import csv as _c

        rows = list(_c.DictReader(open(os.path.join(out, "timeseries_sim.csv"))))
        rows = [r for r in rows if float(r["t"]) > 5.0]
        err = []
        for leg in LEGS:
            for k, name in enumerate(("hip", "thigh", "calf")):
                err.append(abs(np.mean([float(r[f"q_{leg}_{name}_joint"]) for r in rows]) - DEFAULT_POSE[leg][k]))
        res["pose_err_mean"], res["pose_err_max"] = float(np.mean(err)), float(np.max(err))
    return res


def probe(ckpt: str, quick: bool, voltage: bool, margin: bool = False, only: tuple[str, ...] = ()) -> dict[str, dict]:
    deploy = _deploy_for(ckpt)
    work = tempfile.mkdtemp(prefix="suite_")
    jobs = jobs_for(quick and not only, voltage, margin)
    if only:  # --only=launch_,stop_ : tags starting with any of these prefixes
        jobs = [j for j in jobs if j["tag"].startswith(only)]
    with ThreadPoolExecutor(int(os.environ.get("XT_SUITE_WORKERS", "12"))) as ex:
        rows = list(ex.map(lambda j: _run(ckpt, deploy, work, j), jobs))
    return {r["tag"]: r for r in rows}


def _summary(R: dict[str, dict]) -> tuple[dict[str, float], list[str]]:
    g = lambda t, k: R.get(t, {}).get(k, float("nan"))
    fell = [t for t, r in R.items() if r.get("fell")]
    err = [t for t, r in R.items() if "error" in r]
    tags = {"Suite/falls": float(len(fell)), "Suite/runs": float(len(R))}
    drift = [t for t in R if t.startswith("drift_")]
    for t in drift:
        tags[f"Suite/{t}_y_100m"] = abs(g(t, "y_100m"))
        tags[f"Suite/{t}_yaw_100m_deg"] = abs(math.degrees(g(t, "yaw_100m")))
        tags[f"Suite/{t}_cruise"] = g(t, "cruise")
    for t in R:
        if t.startswith("lowdrift_"):
            tags[f"Suite/{t}_y"] = abs(g(t, "y_end"))
            tags[f"Suite/{t}_yaw_deg"] = abs(math.degrees(g(t, "yaw_end")))
        if t.startswith("stop_"):
            tags[f"Suite/{t}_stop_m"] = g(t, "stop_m")
            tags[f"Suite/{t}_tilt"] = g(t, "tilt_deg")
        if t.startswith("launch_"):
            tags[f"Suite/{t}_v_last3s"] = g(t, "v_last3s")
        if t.startswith("driver_"):
            tags[f"Suite/{t}_y_max"] = g(t, "y_max")
        if t.startswith("stand_"):
            tags[f"Suite/{t}_pose_err_max"] = g(t, "pose_err_max")
        if t.startswith("margin_"):
            tags[f"Suite/{t}_tilt"] = g(t, "tilt_deg")
            tags[f"Suite/{t}_fell"] = float(bool(g(t, "fell")))
        if t.startswith(("grass_", "stick_", "volt_")):
            tags[f"Suite/{t}_cruise"] = g(t, "cruise")
    lines = [f"SUITE falls {len(fell)}/{len(R)}{' ' + ','.join(fell) if fell else ''}{' ERR ' + ','.join(err) if err else ''}"]
    if "drift_10kg" in R:
        lines.append("SUITE drift at 100 m, sideways m (heading deg): " + " | ".join(
            f"{t[6:]} {abs(g(t, 'y_100m')):.1f} ({abs(math.degrees(g(t, 'yaw_100m'))):.0f})" for t in drift))
        lines.append("SUITE cruise " + " ".join(f"{t[6:]} {g(t, 'cruise'):.2f}" for t in drift))
    if "margin_drift" in R:
        lines.append(f"SUITE beyond-spec 12 kg COM +10/-10/+18 cm: drift {abs(g('margin_drift', 'y_100m')):.1f} m, cruise {g('margin_drift', 'cruise'):.2f}, stop tilt {g('margin_stop', 'tilt_deg'):.0f}, falls {sum(bool(g(t, 'fell')) for t in ('margin_drift', 'margin_stop'))}/2")
    if "lowdrift_1_0kg" in R:
        lines.append("SUITE low-speed drift over 12 s, sideways m (heading deg): " + " | ".join(
            f"{t[9:]} {abs(g(t, 'y_end')):.1f} ({abs(math.degrees(g(t, 'yaw_end'))):.0f})" for t in R if t.startswith("lowdrift_")))
    if "stop_10kg" in R:
        lines.append("SUITE stop " + " | ".join(
            f"{t[5:]} {g(t, 'stop_m'):.1f} m {g(t, 'stop_s'):.1f} s tilt {g(t, 'tilt_deg'):.0f}" for t in R if t.startswith("stop_")))
    if "launch_7" in R:
        lines.append("SUITE launch 10 kg " + " ".join(f"{t[7:]}:{g(t, 'v_last3s'):.2f}" for t in R if t.startswith("launch_")))
    if "driver_10kg" in R:
        lines.append("SUITE driver max sideways m " + " ".join(f"{t[7:]} {g(t, 'y_max'):.1f}" for t in R if t.startswith("driver_")))
    if "stand_10kg" in R:
        lines.append("SUITE stand joint err rad mean/max " + " ".join(
            f"{t[6:]} {g(t, 'pose_err_mean'):.3f}/{g(t, 'pose_err_max'):.3f}" for t in R if t.startswith("stand_")))
    if "grass_10kg" in R:
        lines.append("SUITE ground cruise " + " ".join(f"{t} {g(t, 'cruise'):.2f}" for t in R if t.startswith(("grass_", "stick_"))))
    if any(t.startswith("volt_") for t in R):
        lines.append("SUITE voltage cruise " + " ".join(f"{t[5:]}%:{g(t, 'cruise'):.2f}" for t in R if t.startswith("volt_")))
    sc = max((r.get("self_coll_frac", 0.0) for r in R.values()), default=0.0)
    tags["Suite/self_collision_frac_max"] = sc
    lines.append(f"SUITE self-collision max {sc * 100:.1f}% of steps")
    return tags, lines


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return _child(sys.argv[2])
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3:
        print(__doc__)
        return 2
    sys.path.insert(0, str(REPO / "scripts"))
    ckpt, it, logdir = os.path.abspath(args[0]), int(args[1]), args[2]
    only = next((tuple(a.split("=", 1)[1].split(",")) for a in sys.argv if a.startswith("--only=")), ())
    R = probe(ckpt, "--quick" in sys.argv, "--voltage" in sys.argv, "--margin" in sys.argv, only)
    tags, lines = _summary(R)
    json.dump(R, open(os.path.join(logdir, f"suite_{it}.json"), "w"), indent=1)
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(os.path.join(logdir, "_suite"))
    for k, v in tags.items():
        if v == v:
            w.add_scalar(k, v, it)
    w.close()
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
