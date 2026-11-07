#!/usr/bin/env python3
"""The PS test battery (MASTER_PLAN.md §6.0), on xTerra's own CPU evaluator.

    python scripts/eval_battery.py --policy <model_N.pt> [--vmax 3.5] [--dts 0.0005 0.005 0.01]
        [--quick] [--out DIR]

Every test runs at each physics timestep in ``--dts`` (the hidden sim eval's is
unknown; xTerra trains with decimation 2). Uses ``eval_policy_dhav1w``'s
``build_runtime`` / ``rollout`` / ``summarize`` so the policy is replayed through
the run's own deploy.yaml exactly as the evaluator does.

A run FALLS if pitch/roll tilt reaches 70 deg (the hardware cut-off) or the base
drops below 0.15 m at any policy tick. Self-collision counts robot-robot
contacts (excluding the parent-child pairs MuJoCo already filters).

Tests (G = gate, must pass; R = recorded):
  G sweep     flat forward sweep, sustained vx (mean after 2.5 s; best 5 s window)
  G dash      100 m from standing, full command from t = 0, 40 s: time, mean speed, lateral drift
  G payload   10 kg at the 8 COM corners (x +-0.07, y +-0.07, z 0 / +0.14) at 3 m/s and at vmax
  G push      250 N x 0.1 s lateral force pulse at 0, 2 m/s and vmax, 0 and 10 kg
  G friction  mu 0.3 / 0.6 / 1.0 at vmax
  G rough     uneven 6 and 10 cm, 10 cm stairs at 1.5 m/s; uneven 6 cm at min(3.0, vmax)
  G track     every sweep command below 0.95 x the robot's top speed held within max(0.15 m/s, 5%)
  G sway      5 kg on top + 24 N lateral sway at 2 Hz (swinging payload), at 0 and vmax
  G weak      all torque limits x 0.85 (battery sag): vmax run, and a 250 N push at 2 m/s
  R yaw       vmax with +-0.5 rad/s yaw: achieved yaw, error
  G stance    zero command 10 s: base drift <= 0.25 m and heading change <= 0.2 rad after 2 s
              (joint error vs default_joint_pos recorded)
  friction now includes mu 0.2 (marble)
Writes battery.csv and prints a gate summary; exit 1 if any gate fails.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import _scene_builder as scenebuild  # noqa: E402
import eval_policy_dhav1w as ev  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402
from _contacts import ContactProbe  # noqa: E402
from _scene_load import PAYLOAD_BODY, PAYLOAD_HALF_SIZE  # noqa: E402

TILT_FALL = math.radians(70.0)


_SCENE_CACHE: dict[str, str] = {}


def _private_scene(token: str) -> str:
    """Path to a process-private copy of a scene MJCF.

    ``resolve_scene`` REWRITES the shared scene file on every call, so parallel
    workers (or parallel battery jobs) can read it while another process has just
    truncated it ("ParseXML: empty file"; this killed the first stride-probe job at
    360/390). Resolve once per process, read with retries until the text parses,
    and keep a copy next to it (same directory, so its relative includes resolve)
    that no other process writes."""
    if token in _SCENE_CACHE:
        return _SCENE_CACHE[token]
    import os
    import time
    shared = scenebuild.resolve_scene(token)
    private = shared.with_name(f"{shared.stem}.pid{os.getpid()}.xml")
    for attempt in range(20):
        text = shared.read_text()
        if text.strip():
            tmp = private.with_suffix(".tmp")
            tmp.write_text(text)
            os.replace(tmp, private)                     # atomic
            try:
                mujoco.MjSpec.from_file(str(private))
                _SCENE_CACHE[token] = str(private)
                import atexit
                atexit.register(lambda f=private: f.unlink(missing_ok=True))
                return str(private)
            except ValueError:
                pass                                     # caught mid-write: retry
        time.sleep(0.1 * (attempt + 1))
    raise RuntimeError(f"could not read a complete scene file for {token!r}: {shared}")


def load_scene(token: str, payload_kg: float = 0.0, com=(0.0, 0.0, 0.10), mu: float | None = None,
               dt: float | None = None) -> mujoco.MjModel:
    """Scene + optional rigid payload at an (x, y, z) offset on the base + wheel friction."""
    path = _private_scene(token)
    spec = mujoco.MjSpec.from_file(path)
    if payload_kg:
        body = spec.body("base").add_body(name=PAYLOAD_BODY, pos=[float(c) for c in com])
        g = body.add_geom(name=f"{PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=list(PAYLOAD_HALF_SIZE), contype=0, conaffinity=0)
        g.mass = float(payload_kg)
    model = spec.compile()
    if mu is not None:
        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if name.endswith("_wheel_collision"):
                model.geom_friction[i, 0] = mu
    if dt is not None:
        model.opt.timestep = dt
    return model


def _robot_root(model) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")


_LAST = {"ground": 0}


def run(rt, model, cmd, duration, push=None, sway=None):
    """One rollout. ``push`` = (t0, dur, fy) world-frame lateral force [N] on the
    base; ``sway`` = (amp, hz) a continuous lateral force amp*sin(2 pi hz t) on the
    base (a swinging payload's reaction). Also counts self-contacts every physics step."""
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    probe = ContactProbe(model, ev.drv.FOOT_GEOM_NAMES, None)
    root = _robot_root(model)
    rootid = model.body_rootid
    wheels = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ev.drv.FOOT_GEOM_NAMES}
    state = {"self": 0, "ground": 0}

    def _cb(m, d):
        if push is not None or sway is not None:
            fy = 0.0
            if push is not None:
                t0, dur, fp = push
                fy += fp if t0 <= d.time < t0 + dur else 0.0
            if sway is not None:
                amp, hz = sway
                fy += amp * math.sin(2.0 * math.pi * hz * d.time)
            d.xfrc_applied[idx.base_id, :3] = (0.0, fy, 0.0)
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = rootid[b1] == root, rootid[b2] == root
            if b1 and b2 and r1 and r2 and c.dist < 0:
                state["self"] += 1
            elif r1 != r2 and (c.geom1 if r1 else c.geom2) not in wheels:
                state["ground"] += 1        # a non-wheel robot geom touching the world

    mujoco.set_mjcb_control(_cb)
    try:
        log = ev.rollout(model, data, rt, idx, cmd, duration, probe=probe)
    finally:
        mujoco.set_mjcb_control(None)
    tilt = np.arccos(np.clip(-log["gz"], -1.0, 1.0))
    fell = bool((tilt >= TILT_FALL).any() or (log["pz"] < 0.15).any())
    # Only the wheels may touch the ground (hard requirement). Kept out of the return
    # tuple so existing callers are unchanged; rec() reads the last run's count.
    log["leg_ground"] = state["ground"]
    _LAST["ground"] = state["ground"]
    return log, data, idx, fell, state["self"]


def best_window(t, v, win=5.0):
    if len(t) < 2:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    n = max(1, int(round(win / dt)))
    if len(v) < n:
        return float(np.mean(v))
    c = np.convolve(v, np.ones(n) / n, mode="valid")
    return float(c.max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--vmax", type=float, default=None, help="top command [m/s]; default = deploy.yaml lin_vel_x max")
    ap.add_argument("--dts", type=float, nargs="+", default=[0.0005, 0.005, 0.01])
    ap.add_argument("--sweep", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.2, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
    ap.add_argument("--quick", action="store_true", help="fewer cases (smoke)")
    ap.add_argument("--out", default=None)
    add_actuator_args(ap)
    a = ap.parse_args()

    rt = ev.build_runtime(Path(a.policy).stem, a.policy, a.deploy_cfg, False, None, actuator_args=a)
    rt.spawn_yaw = 0.0
    vmax = a.vmax
    if vmax is None:
        import yaml
        dep = Path(a.deploy_cfg) if a.deploy_cfg else Path(a.policy).parent / "params" / "deploy.yaml"
        vmax = float(yaml.safe_load(dep.read_text())["twist_command"]["lin_vel_x"][1])
    out = Path(a.out) if a.out else (_SCRIPT_DIR.parent / "analysis" / "battery" /
                                     Path(a.policy).resolve().parent.name / Path(a.policy).stem)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[battery] {a.policy}  vmax={vmax}  dts={a.dts}  -> {out}")

    rows, gates = [], []
    sweep = [v for v in a.sweep if v <= vmax + 1e-9] or [vmax]
    if a.quick:
        sweep = sorted({min(3.0, vmax), vmax})
    corners = list(itertools.product((-0.07, 0.07), (-0.07, 0.07), (0.0, 0.14)))
    if a.quick:
        corners = [(0.07, 0.07, 0.14), (-0.07, -0.07, 0.14)]

    def rec(test, dt, **kv):
        kv.setdefault("ground", _LAST["ground"])      # non-wheel ground contacts in the run just done
        rows.append({"test": test, "dt": dt, **kv})
        print(f"  {test:9s} dt={dt:<7g} " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                  for k, v in kv.items()))

    for dt in a.dts:
        m_flat = load_scene("flat", dt=dt)
        mass = float(sum(m_flat.body_mass))
        # sweep
        for v in sweep:
            log, *_rest, fell, sc = run(rt, m_flat, (v, 0.0, 0.0), 10.0)
            s = ev.summarize(log, (v, 0.0, 0.0), mass, 0.086, rt.policy_dt, 2.5, 0.0)
            rec("sweep", dt, cmd=v, vx=s.get("vx_mean", float("nan")), vx_best5=best_window(log["t"], log["vx"]),
                cot=s.get("cot", float("nan")), fell=fell, self=sc)
            gates.append(("sweep", dt, v, not fell and sc == 0))
        # speed tracking: every command clearly below the robot's own top speed must be
        # held to within max(0.15 m/s, 5%). Above it the robot is at its ceiling (recorded).
        sw = [r for r in rows if r["test"] == "sweep" and r["dt"] == dt and not r["fell"]]
        top = max((r["vx"] for r in sw), default=float("nan"))
        for r in sw:
            if r["cmd"] < 0.95 * top:
                err = abs(r["vx"] - r["cmd"])
                ok = err <= max(0.15, 0.05 * r["cmd"])
                rec("track", dt, cmd=r["cmd"], vx=r["vx"], err=err, ok=ok, ground=r["ground"])
                gates.append(("track", dt, r["cmd"], ok))
        # dash
        log, *_rest, fell, sc = run(rt, m_flat, (vmax, 0.0, 0.0), 40.0)
        dx = log["px"] - log["px"][0]
        hit = np.nonzero(dx >= 100.0)[0]
        t100 = float(log["t"][hit[0]]) if hit.size else float("nan")
        path = float(np.sum(np.hypot(np.diff(log["px"]), np.diff(log["py"]))))
        rec("dash", dt, cmd=vmax, t100=t100, v_mean=(100.0 / t100 if hit.size else float("nan")),
            drift=float(np.abs(log["py"] - log["py"][0]).max()), path40=path, fell=fell, self=sc)
        gates.append(("dash", dt, vmax, (not fell) and sc == 0 and bool(hit.size)))
        # payload corners
        for (cx, cy, cz), v in itertools.product(corners, sorted({min(3.0, vmax), vmax})):
            m = load_scene("flat", 10.0, (cx, cy, cz), dt=dt)   # point payload at (+-7, +-7, 0 / +14) cm
            log, *_rest, fell, sc = run(rt, m, (v, 0.0, 0.0), 10.0)
            rec("payload", dt, com=f"{cx:+.2f},{cy:+.2f},{cz:+.2f}", cmd=v, vx=float(log["vx"][-150:].mean()),
                fell=fell, self=sc)
            gates.append(("payload", dt, v, not fell and sc == 0))
        # push
        for kg, v, fy in itertools.product((0.0, 10.0), sorted({0.0, min(2.0, vmax), vmax}), (250.0, -250.0)):
            if a.quick and kg == 0.0:
                continue
            m = load_scene("flat", kg, (0.0, 0.0, 0.14), dt=dt) if kg else m_flat
            log, *_rest, fell, sc = run(rt, m, (v, 0.0, 0.0), 8.0, push=(4.0, 0.1, fy))
            rec("push", dt, kg=kg, cmd=v, fy=fy, fell=fell, self=sc)
            gates.append(("push", dt, v, not fell and sc == 0))
        # friction
        for mu in ((0.2, 1.0) if a.quick else (0.2, 0.3, 0.6, 1.0)):     # 0.2: marble (doubt session)
            m = load_scene("flat", mu=mu, dt=dt)
            log, *_rest, fell, sc = run(rt, m, (vmax, 0.0, 0.0), 10.0)
            rec("friction", dt, mu=mu, cmd=vmax, vx=float(log["vx"][-150:].mean()), fell=fell, self=sc)
            gates.append(("friction", dt, vmax, not fell and sc == 0))
        # rough
        for tok in (("uneven:0.10",) if a.quick else ("uneven", "uneven:0.10", "stairs:0.10")):
            m = load_scene(tok, dt=dt)
            log, *_rest, fell, sc = run(rt, m, (1.5, 0.0, 0.0), 10.0)
            rec("rough", dt, scene=tok, cmd=1.5, vx=float(log["vx"][-150:].mean()), fell=fell, self=sc)
            gates.append(("rough", dt, 1.5, not fell and sc == 0))
        # rough at speed: the PS judges speed on flat AND uneven ground
        v_r = min(3.0, vmax)
        m = load_scene("uneven", dt=dt)
        log, *_rest, fell, sc = run(rt, m, (v_r, 0.0, 0.0), 10.0)
        rec("rough_fast", dt, scene="uneven", cmd=v_r, vx=float(log["vx"][-150:].mean()), fell=fell, self=sc)
        gates.append(("rough_fast", dt, v_r, not fell and sc == 0))
        # yaw at speed (recorded)
        for wz in (0.5, -0.5):
            log, *_rest, fell, sc = run(rt, m_flat, (vmax, 0.0, wz), 8.0)
            ss = log["t"] >= 3.0
            rec("yaw", dt, cmd=vmax, wz=wz, yaw=float(log["yaw"][ss].mean()),
                yaw_err=float(np.sqrt(np.mean((log["yaw"][ss] - wz) ** 2))), fell=fell)
        # swaying payload (doubt session: "actively moving (e.g., a swinging mechanism)"):
        # 5 kg on top, plus its swing reaction 5 kg x 3 cm x (2 pi 2 Hz)^2 = 24 N at 2 Hz.
        m5 = load_scene("flat", 5.0, (0.0, 0.0, 0.14), dt=dt)
        for v in sorted({0.0, vmax}):
            log, *_rest, fell, sc = run(rt, m5, (v, 0.0, 0.0), 10.0, sway=(5.0 * 0.03 * (2 * math.pi * 2.0) ** 2, 2.0))
            rec("sway", dt, kg=5.0, cmd=v, vx=float(log["vx"][-150:].mean()), fell=fell, self=sc)
            gates.append(("sway", dt, v, not fell and sc == 0))
        # weak motors (doubt session: 7S battery sag): every torque limit x 0.85
        act = rt.actuator
        saved = (act.effort.copy(), act.sat.copy())
        act.effort *= 0.85
        act.sat *= 0.85
        try:
            log, *_rest, fell, sc = run(rt, m_flat, (vmax, 0.0, 0.0), 10.0)
            rec("weak", dt, scale=0.85, cmd=vmax, vx=float(log["vx"][-150:].mean()), fell=fell, self=sc)
            gates.append(("weak", dt, vmax, not fell and sc == 0))
            log, *_rest, fell, sc = run(rt, m_flat, (min(2.0, vmax), 0.0, 0.0), 8.0, push=(4.0, 0.1, 250.0))
            rec("weak", dt, scale=0.85, cmd=min(2.0, vmax), fy=250.0, fell=fell, self=sc)
            gates.append(("weak", dt, min(2.0, vmax), not fell and sc == 0))
        finally:
            act.effort, act.sat = saved
        # stance: zero command 10 s. Joint error recorded; drifting at zero velocity is a
        # stability failure (doubt session), so base drift and heading change are gated.
        log, data, idx, fell, sc = run(rt, m_flat, (0.0, 0.0, 0.0), 10.0)
        q = np.array([data.qpos[idx.qpos_idx[i]] for i in range(16)])
        legs = [i for i in range(16) if i % 4 != 3]
        tt = np.asarray(log["t"])
        k = tt >= 2.0
        drift = float(np.hypot(log["px"][k] - log["px"][k][0], log["py"][k] - log["py"][k][0]).max()) if k.any() else float("nan")
        yaw_drift = float(abs(np.sum(np.asarray(log["yaw"])[k]) * float(np.median(np.diff(tt))))) if k.sum() > 1 else float("nan")
        ok = (not fell) and sc == 0 and drift <= 0.25 and yaw_drift <= 0.2
        rec("stance", dt, err_max=float(np.abs(q[legs] - rt.default_joint_pos[legs]).max()),
            drift_m=drift, yaw_drift=yaw_drift, fell=fell, self=sc)
        gates.append(("stance", dt, 0.0, ok))

    with open(out / "battery.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("test", "dt"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    failed = [g for g in gates if not g[3]]
    print(f"\n[battery] gates: {len(gates) - len(failed)}/{len(gates)} passed")
    for t, dt, v, _ in failed:
        print(f"  FAILED {t} dt={dt} cmd={v}")
    best = max((r["vx"] for r in rows if r["test"] == "sweep" and not r["fell"] and r["self"] == 0
                and r["ground"] == 0), default=float("nan"))
    touch = [r for r in rows if r.get("ground", 0) > 0]
    print(f"[battery] runs where something other than a wheel touched the ground: {len(touch)}/{len(rows)}"
          + ("" if not touch else "  (" + ", ".join(sorted({r['test'] for r in touch})) + ")"))
    print(f"[battery] best sustained flat vx without falls or non-wheel ground contact: {best:.2f} m/s (over all dts)")
    print(f"[battery] wrote {out / 'battery.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
