"""Slope screen: an exported policy on 15 / 25 deg ramps (the pipeline gate's "slope screen").

Scenarios per ramp angle (command after a 1 s stand-still, ramped in over 1 s, then held to the end):

    up     vx = --vx along the fall line, robot facing uphill
    down   vx = --vx along the fall line, robot facing downhill
    stand  all commands 0, robot facing uphill (slip-back test)
    vy     vy = +1 m/s, robot facing uphill: the sidestep runs along the contour, across the fall line
    yaw    wz = +1.5 rad/s, robot starting uphill

Uses the organisers' sim2sim rollout (``eval_policy_dhav1w.rollout``, the policy's own deploy.yaml, the training motor
law ``xterra2026`` by default) on an infinite inclined plane that rises towards world +x. The robot spawns already
lying on the slope in its default stance (base pose rotated with the plane), so the first observation is consistent.
``rollout`` resets the stateful LSTM (``reset_state(1)``) at the start of every run.

Per run: fall (tilt from world vertical >= 70 deg, the hardware safety trip, or trunk/base touching the ground),
self-contact (physics steps x robot-robot contacts, deploy_audit's ``selfc`` count), delivered forward speed (mean body
vx over the commanded window [t_cmd + t_ramp, end]), and slip (net displacement down the fall line over
[t_cmd, end] in m, and its mean downhill speed in m/s; reported for stand / vy / yaw).

usage: slope_probe.py POLICY.pt [--angles 15 25] [--seeds 4] [--vx 5.5] [--workers 8] [--out probe.json]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCENARIOS = ("up", "down", "stand", "vy", "yaw")
SLIP_SCENS = ("stand", "vy", "yaw")          # scenarios that report slip (no commanded motion along the fall line)
FALL_TILT_DEG = 70.0                          # PS: 70 deg pitch or roll triggers the hardware safety (deploy_audit)
T_CMD, T_RAMP = 1.0, 1.0                      # stand-still, then the command ramps in over 1 s
VY_CMD, WZ_CMD = 1.0, 1.5
YAW_NOISE_DEG, POS_NOISE_M = 5.0, 0.05        # per-seed spawn noise (uniform +-)


def scenario_spec(scen: str, vx: float) -> tuple[float, tuple[float, float, float]]:
    """(spawn yaw about the slope normal [rad], body-frame command (vx, vy, wz)) for one scenario."""
    if scen == "up":
        return 0.0, (vx, 0.0, 0.0)
    if scen == "down":
        return math.pi, (vx, 0.0, 0.0)
    if scen == "stand":
        return 0.0, (0.0, 0.0, 0.0)
    if scen == "vy":
        return 0.0, (0.0, VY_CMD, 0.0)
    if scen == "yaw":
        return 0.0, (0.0, 0.0, WZ_CMD)
    raise ValueError(f"unknown scenario {scen!r}; expected one of {SCENARIOS}")


def slope_frame(angle_deg: float):
    """Rotation of the plane (about world y by -angle: surface rises towards +x), its quaternion, and the unit
    uphill fall-line vector in the world."""
    th = math.radians(angle_deg)
    phi = -th
    R = np.array([[math.cos(phi), 0.0, math.sin(phi)], [0.0, 1.0, 0.0], [-math.sin(phi), 0.0, math.cos(phi)]])
    q = np.array([math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0])
    up = R @ np.array([1.0, 0.0, 0.0])          # (cos th, 0, sin th)
    return R, q, up


def slope_scene_xml(angle_deg: float) -> str:
    import _scene_builder as sb
    _, q, _ = slope_frame(angle_deg)
    floor = (f'    <geom name="floor" type="plane" size="0 0 0.05" quat="{q[0]:.12g} {q[1]:.12g} {q[2]:.12g} {q[3]:.12g}"'
             ' material="groundplane" contype="1" conaffinity="1"/>\n')
    return (sb._scene_header(f"dhav1w_slope{angle_deg:g}") + "  <worldbody>\n" + sb._SCENE_LIGHT + floor
            + "  </worldbody>\n</mujoco>\n")


def _cmd_fn(cmd):
    def f(t):
        a = min(max((t - T_CMD) / T_RAMP, 0.0), 1.0)
        return (cmd[0] * a, cmd[1] * a, cmd[2] * a)
    return f


_CACHE: dict = {}


def _runtime(policy: str, law: str):
    key = ("rt", policy, law)
    if key not in _CACHE:
        import eval_policy_dhav1w as ev
        act = argparse.Namespace(actuator_model=law, actuator_report=False)
        with contextlib.redirect_stdout(io.StringIO()):
            _CACHE[key] = ev.build_runtime(Path(policy).stem, policy, None, False, None, actuator_args=act)
    return _CACHE[key]


def _model(angle: float, payload_kg: float):
    import mujoco
    key = ("model", float(angle), float(payload_kg))
    if key not in _CACHE:
        import _scene_builder as sb
        import deploy_audit as da
        # One scene file per worker PID (deploy_audit's parse-race fix), next to the robot MJCF so its includes resolve.
        path = sb.write_scene(slope_scene_xml(angle), f"scene_slope{angle:g}_sp{os.getpid()}.xml")
        try:
            pl = (0.0, 0.0, 0.0, 0.0) if not payload_kg else (float(payload_kg), 0.0, 0.0, 0.14)
            _CACHE[key] = da.load_scene(str(path), pl)
        finally:
            path.unlink(missing_ok=True)
    return _CACHE[key], mujoco


class _SpawnOnSlope:
    """Stand-in for the ``mujoco`` module inside ``eval_policy_dhav1w``: its ``rollout`` places the robot upright at
    the origin and then calls ``mj_forward`` once before the first observation. This proxy rewrites the floating
    base pose at that call so the robot starts lying on the slope in its default stance; everything else is the
    real module."""

    def __init__(self, real, qadr: int, pos, quat):
        self._real, self._qadr, self._pos, self._quat = real, qadr, pos, quat
        self.pending = True

    def __getattr__(self, name):
        return getattr(self._real, name)

    def mj_forward(self, model, data):
        if self.pending:
            data.qpos[self._qadr:self._qadr + 3] = self._pos
            data.qpos[self._qadr + 3:self._qadr + 7] = self._quat
            self.pending = False
        return self._real.mj_forward(model, data)


def run_one(policy: str, angle: float, scen: str, seed: int, vx: float = 5.5, duration: float = 7.0,
            payload_kg: float = 0.0, law: str = "xterra2026") -> dict:
    """One rollout; returns a row {angle, scen, seed, fell, selfcol, vx_mean, slip_m, downhill_mps, ...}."""
    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv

    t_wall = time.perf_counter()
    rt = _runtime(policy, law)
    model, mujoco = _model(angle, payload_kg)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    base = idx.base_id
    wheel_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES}
    gbody = model.geom_bodyid

    yaw0, cmd = scenario_spec(scen, vx)
    rng = np.random.default_rng(int(seed))
    yaw = yaw0 + math.radians(rng.uniform(-YAW_NOISE_DEG, YAW_NOISE_DEG))
    dxy = rng.uniform(-POS_NOISE_M, POS_NOISE_M, size=2)
    R, qs, up = slope_frame(angle)
    pos = R @ np.array([dxy[0], dxy[1], rt.spawn_z])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, qs, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))

    acc = {"selfc": 0, "base_ground": 0, "ground": 0}
    pairs: set = set()

    def step_hook(d):
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = gbody[c.geom1], gbody[c.geom2]
            if b1 > 0 and b2 > 0:
                acc["selfc"] += 1
                pairs.add("~".join(sorted((model.geom(int(c.geom1)).name, model.geom(int(c.geom2)).name))))
            elif (b1 == 0) != (b2 == 0):
                g = c.geom2 if b1 == 0 else c.geom1
                if g not in wheel_gids:
                    acc["ground"] += 1
                    if gbody[g] == base:
                        acc["base_ground"] += 1

    T = {"t": [], "p": [], "vx": []}
    state = {"fell": False, "t_fall": None, "cause": None}
    cos_fall = math.cos(math.radians(FALL_TILT_DEG))

    def tick_hook(d, info):
        T["t"].append(float(d.time)); T["p"].append(d.xpos[base].copy()); T["vx"].append(float(info["lin_vel"][0]))
        tilt_cos = -float(info["proj_grav"][2])       # cos of the angle between body z and world vertical
        cause = "tilt" if tilt_cos <= cos_fall else ("base_ground" if acc["base_ground"] > 0 else None)
        if cause:
            state.update(fell=True, t_fall=float(d.time), cause=cause)
            return True
        return False

    proxy = _SpawnOnSlope(ev.mujoco, idx.floating_base_qadr, pos, quat)
    real = ev.mujoco
    ev.mujoco = proxy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ev.rollout(model, data, rt, idx, (0.0, 0.0, 0.0), duration, cmd_fn=_cmd_fn(cmd),
                       tick_hook=tick_hook, step_hook=step_hook)
    finally:
        ev.mujoco = real
    assert not proxy.pending, "rollout no longer calls mj_forward before its first observation: spawn not applied"

    t = np.asarray(T["t"]); P = np.asarray(T["p"]).reshape(-1, 3); vxs = np.asarray(T["vx"])
    wv = t >= T_CMD + T_RAMP
    vx_mean = float(vxs[wv].mean()) if wv.any() else None
    ws = np.nonzero(t >= T_CMD)[0]
    slip_m = downhill = None
    if scen in SLIP_SCENS and len(ws) >= 2:
        i0, i1 = ws[0], ws[-1]
        slip_m = float(-(P[i1] - P[i0]) @ up)
        downhill = float(slip_m / max(t[i1] - t[i0], 1e-6))
    return {"angle": float(angle), "scen": scen, "seed": int(seed), "fell": bool(state["fell"]),
            "fall_cause": state["cause"], "t_fall": state["t_fall"], "selfcol": int(acc["selfc"]),
            "selfcol_pairs": sorted(pairs), "ground_touch": int(acc["ground"]), "cmd": list(cmd),
            "vx_mean": vx_mean, "slip_m": slip_m, "downhill_mps": downhill, "t_end": float(t[-1]) if len(t) else 0.0,
            "wall_s": round(time.perf_counter() - t_wall, 2)}


def _job(a):
    import torch
    torch.set_num_threads(1)
    return run_one(*a)


def _mean(xs):
    v = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def summary_key(angle: float, scen: str) -> str:
    return f"{float(angle):g}/{scen}"


def summarize(rows: list[dict]) -> dict:
    """Per (angle, scen): falls / n, self-contact total and runs with any, mean vx, mean slip, mean downhill speed;
    plus totals. Keys of ``summary`` are ``"<angle>/<scen>"`` (e.g. ``"25/stand"``)."""
    groups: dict = {}
    for r in rows:
        groups.setdefault((float(r["angle"]), r["scen"]), []).append(r)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    summ = {}
    for (ang, scen) in sorted(groups, key=lambda k: (k[0], order.get(k[1], 99), k[1])):
        g = groups[(ang, scen)]
        falls = sum(bool(r["fell"]) for r in g)
        summ[summary_key(ang, scen)] = {
            "angle": ang, "scen": scen, "n": len(g), "falls": falls, "fall_rate": falls / len(g),
            "selfcol": int(sum(int(r.get("selfcol") or 0) for r in g)),
            "selfcol_runs": int(sum(1 for r in g if (r.get("selfcol") or 0) > 0)),
            "vx_mean": _mean(r.get("vx_mean") for r in g),
            "slip_m": _mean(r.get("slip_m") for r in g),
            "downhill_mps": _mean(r.get("downhill_mps") for r in g),
        }
    return {"summary": summ, "falls": int(sum(bool(r["fell"]) for r in rows)), "runs": len(rows),
            "selfcol": int(sum(int(r.get("selfcol") or 0) for r in rows))}


def run(policy: str, angles=(15.0, 25.0), seeds: int = 4, seed0: int = 0, vx: float = 5.5, duration: float = 7.0,
        payload_kg: float = 0.0, law: str = "xterra2026", workers: int = 8, scens=SCENARIOS) -> dict:
    """Full screen; returns the JSON document (policy, settings, rows, summary, totals)."""
    import multiprocessing as mp
    policy = str(Path(policy).resolve())
    jobs = [(policy, float(a), s, seed0 + k, vx, duration, payload_kg, law)
            for a in angles for s in scens for k in range(seeds)]
    t0 = time.perf_counter()
    if workers <= 1:
        rows = [_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            rows = pool.map(_job, jobs, chunksize=1)
    doc = {"policy": policy, "settings": {"angles": [float(a) for a in angles], "scens": list(scens), "seeds": seeds,
                                          "seed0": seed0, "vx": vx, "vy": VY_CMD, "wz": WZ_CMD, "duration": duration,
                                          "t_cmd": T_CMD, "t_ramp": T_RAMP, "payload_kg": payload_kg,
                                          "actuator_model": law, "fall_tilt_deg": FALL_TILT_DEG},
           "rows": rows}
    doc.update(summarize(rows))
    doc["wall_s"] = round(time.perf_counter() - t0, 1)
    return doc


def _f(x, fmt):
    return "-" if x is None else format(x, fmt)


def print_table(doc: dict) -> None:
    print(f"{'angle':>5} {'scen':>5} {'falls':>6} {'selfcol':>8} {'vx':>6} {'slip_m':>7} {'down_m/s':>8}")
    for s in doc["summary"].values():
        print(f"{s['angle']:5g} {s['scen']:>5} {s['falls']:>3d}/{s['n']:<2d} {s['selfcol']:8d} {_f(s['vx_mean'], '6.2f')} "
              f"{_f(s['slip_m'], '7.3f')} {_f(s['downhill_mps'], '8.3f')}")
    print(f"total falls {doc['falls']}/{doc['runs']}, self-contact {doc['selfcol']}"
          + (f", wall {doc['wall_s']} s" if "wall_s" in doc else ""))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Slope screen of an exported policy (15/25 deg ramps).")
    ap.add_argument("policy", help="exported policy (final.pt) with its deploy.yaml next to it")
    ap.add_argument("--angles", nargs="+", type=float, default=[15.0, 25.0], help="ramp angles [deg]")
    ap.add_argument("--seeds", type=int, default=4, help="runs per (angle, scenario), spawn yaw/position noise")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--vx", type=float, default=5.5, help="forward command for up / down [m/s]")
    ap.add_argument("--scens", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--duration", type=float, default=7.0, help="seconds per run (command from 1 s)")
    ap.add_argument("--payload-kg", type=float, default=0.0, help="payload on the base, COM +14 cm z")
    ap.add_argument("--actuator-model", default="xterra2026", help="motor law (xterra2026 = training law)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="JSON output path")
    return ap


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    doc = run(a.policy, a.angles, a.seeds, a.seed0, a.vx, a.duration, a.payload_kg, a.actuator_model, a.workers,
              tuple(a.scens))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1))
    print_table(doc)
    return doc


if __name__ == "__main__":
    main()
