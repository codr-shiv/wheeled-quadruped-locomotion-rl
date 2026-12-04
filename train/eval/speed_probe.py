"""Where does a policy run out of actuator at speed? Uses deploy_audit's rollout (organisers' sim2sim contract,
DC-motor law, eval MJCF) and records per-joint speed / torque utilisation, wheel speed and contact.

usage: speed_probe.py POLICY.pt [--cmds 4 4.5 5 5.5] [--payloads 0 10] [--out probe.json] [--workers 6]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse, json, math, sys
from pathlib import Path
import multiprocessing as mp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

KINDS = ("hip", "thigh", "calf", "wheel")
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C  # noqa: E402
VNL = {"hip": _C.HIP_NO_LOAD_SPEED, "thigh": _C.HIP_NO_LOAD_SPEED, "calf": _C.KNEE_NO_LOAD_SPEED,
       "wheel": _C.WHEEL_NO_LOAD_SPEED}
LEGS = ("FL", "FR", "RL", "RR")


def job(args):
    policy, v, kg, law = args
    import os
    _eval_dir = str(Path(__file__).resolve().parent)
    if _eval_dir not in sys.path:
        sys.path.insert(0, _eval_dir)
    from wheel_eval_hook import install_from_env as _install_wheel_eval
    _install_wheel_eval()
    import deploy_audit as da
    if not getattr(da.scenebuild, "_sp_patched", False):   # workers must not share scene_flat.xml (parse race)
        _ws = da.scenebuild.write_scene
        da.scenebuild.write_scene = lambda xml, name, **kw: _ws(xml, name.replace(".xml", f"_sp{os.getpid()}.xml"), **kw)
        da.scenebuild._sp_patched = True
    captured = {}
    def _cap(sc, A, *a, **k):
        captured["A"] = A
        return {}
    da.metrics = _cap
    pl = (0.0, 0.0, 0.0, 0.0) if kg == 0 else (float(kg), 0.0, 0.0, 0.14)
    sc = da.Scenario(f"v{v}_{kg}kg", 12.0, da.ramp(v, t_ramp=2.0), (5.0, 12.0), payload=pl, kind="move",
                     cmd_ref=(v, 0.0, 0.0))
    ap = argparse.ArgumentParser(); da.add_actuator_args(ap); d = ap.parse_args([])
    act = argparse.Namespace(actuator_model=law, actuator_report=False)
    da.run_scenario(sc, policy, None, act)
    A = captured["A"]
    t = A["t"]; w = (t >= 5.0) & (t <= 12.0)
    if w.sum() < 10:
        return {"v_cmd": v, "kg": kg, "error": "fell or too short", "t_end": float(t[-1]) if len(t) else 0}
    dq, tau, hi, lo = A["dq"][w], A["tau"][w], A["tau_hi"][w], A["tau_lo"][w]
    avail = np.where(tau >= 0, np.abs(hi), np.abs(lo))
    tr = np.where(avail > 1e-6, np.abs(tau) / avail, 0.0)
    out = {"v_cmd": v, "kg": kg, "vx_mean": float(A["v"][w][:, 0].mean()), "height": float(A["pz"][w].mean()),
           "airborne_any": float(A["lift"][w].any(axis=1).mean()), "all_lifted": float(A["lift"][w].all(axis=1).mean())}
    for kind in KINDS:
        cols = [i for i in range(16) if i % 4 == KINDS.index(kind)]
        s = np.abs(dq[:, cols]) / VNL[kind]
        r = tr[:, cols]
        P = np.maximum(tau[:, cols] * dq[:, cols], 0.0)
        out[kind] = {
            "speed_p50": float(np.percentile(s, 50)), "speed_p95": float(np.percentile(s, 95)),
            "speed_gt75": float((s > 0.75).mean()), "speed_gt90": float((s > 0.90).mean()),
            "torque_p50": float(np.percentile(r, 50)), "torque_p95": float(np.percentile(r, 95)),
            "torque_sat95": float((r > 0.95).mean()), "power_w": float(P.sum(axis=1).mean()),
            "per_leg_speed_p95": [float(np.percentile(s[:, j], 95)) for j in range(4)],
            "per_leg_torque_sat95": [float((r[:, j] > 0.95).mean()) for j in range(4)],
        }
    wl = A["lift"][w]
    out["wheel_contact"] = [float(1 - wl[:, j].mean()) for j in range(4)]
    out["wheel_rad_s_mean"] = [float(np.abs(dq[:, 4 * j + 3]).mean()) for j in range(4)]
    out["wheel_rad_s_p95"] = [float(np.percentile(np.abs(dq[:, 4 * j + 3]), 95)) for j in range(4)]
    out["wheel_rad_s_max"] = [float(np.abs(dq[:, 4 * j + 3]).max()) for j in range(4)]
    # stride frequency from thigh angle (FL) zero crossings of the de-meaned signal
    q = A["q"][w][:, 1] - A["q"][w][:, 1].mean()
    zc = np.nonzero(np.diff(np.sign(q)) > 0)[0]
    out["stride_hz"] = float(len(zc) / (t[w][-1] - t[w][0])) if len(zc) > 1 else 0.0
    out["thigh_amp"] = float(np.percentile(np.abs(q), 95))
    qc = A["q"][w][:, 2] - A["q"][w][:, 2].mean()
    out["calf_amp"] = float(np.percentile(np.abs(qc), 95))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--cmds", nargs="+", type=float, default=[4.0, 4.5, 5.0, 5.5])
    ap.add_argument("--payloads", nargs="+", type=float, default=[0.0, 10.0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--actuator-model", default="xterra2026", help="xterra2026 (official measured curve, the training law; default) or auto (organisers' DC law, comparison only)")
    a = ap.parse_args()
    jobs = [(a.policy, v, kg, a.actuator_model) for kg in a.payloads for v in a.cmds]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(job, jobs)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{'cmd':>4} {'kg':>3} {'vx':>5} {'h':>5} | " + " | ".join(f"{k:^31s}" for k in KINDS) + " | stride thighA calfA contact")
    print(" " * 21 + " | ".join(f"{'spd95':>6}{'>75%':>6}{'tq95':>6}{'sat':>6}{'W':>6}" for _ in KINDS))
    for r in res:
        if "error" in r:
            print(f"{r['v_cmd']:4.1f} {r['kg']:3.0f} {r['error']} t={r['t_end']:.1f}"); continue
        cols = " | ".join(f"{r[k]['speed_p95']:6.2f}{r[k]['speed_gt75']:6.2f}{r[k]['torque_p95']:6.2f}{r[k]['torque_sat95']:6.2f}{r[k]['power_w']:6.0f}" for k in KINDS)
        print(f"{r['v_cmd']:4.1f} {r['kg']:3.0f} {r['vx_mean']:5.2f} {r['height']:5.3f} | {cols} | {r['stride_hz']:5.2f} {r['thigh_amp']:5.2f} {r['calf_amp']:5.2f} "
              + "/".join(f"{c:.2f}" for c in r["wheel_contact"]))
    for r in res:
        if "error" in r: continue
        print(f"cmd {r['v_cmd']} {r['kg']:.0f}kg per-leg FL/FR/RL/RR: calf spd95 " + "/".join(f"{x:.2f}" for x in r["calf"]["per_leg_speed_p95"])
              + "  thigh spd95 " + "/".join(f"{x:.2f}" for x in r["thigh"]["per_leg_speed_p95"])
              + "  calf sat " + "/".join(f"{x:.2f}" for x in r["calf"]["per_leg_torque_sat95"])
              + "  thigh sat " + "/".join(f"{x:.2f}" for x in r["thigh"]["per_leg_torque_sat95"])
              + "  wheel rad/s " + "/".join(f"{x:.0f}" for x in r["wheel_rad_s_mean"]))


if __name__ == "__main__":
    main()
