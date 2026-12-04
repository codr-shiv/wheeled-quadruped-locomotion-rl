"""Sustained-torque probe (organisers 2026-11-30 15:08: "an actuator cannot hold peak torque for long").

A 100 m-dash-like flat run (2 s command ramp, then hold) through deploy_audit's rollout (eval MJCF, chosen actuator law),
and per joint type the ABSOLUTE torque statistics on the motor side (knee torque / KNEE_REDUCTION):
RMS over the whole run, the worst 5 s sliding-window RMS, p95 |tau|, and the share of time above 50 / 80 % of the
motor's peak (plateau) torque. Distance and time to 100 m are reported too. Nothing here changes training.

usage: torque_rms_probe.py NAME=POLICY.pt [...] --cmds 5.5 [--payloads 0 10] [--secs 24] --out out.json [--workers 3]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C  # noqa: E402

KINDS = ("hip", "thigh", "calf", "wheel")
# motor-side peak torque: leg plateau of the official curve (knee joint = KNEE_REDUCTION x motor), wheel DC stall
PEAK = {"hip": _C.XT_PLATEAU, "thigh": _C.XT_PLATEAU, "calf": _C.XT_PLATEAU, "wheel": None}
RED = {"hip": 1.0, "thigh": 1.0, "calf": float(_C.KNEE_REDUCTION), "wheel": 1.0}


def window_rms_max(x: np.ndarray, dt: float, win_s: float) -> float:
    n = max(1, int(round(win_s / dt)))
    if len(x) < n:
        return float(np.sqrt(np.mean(x ** 2)))
    c = np.cumsum(np.concatenate([[0.0], x ** 2]))
    return float(np.sqrt(((c[n:] - c[:-n]) / n).max()))


def job(args):
    name, policy, v, kg, law, secs = args
    import os
    _eval_dir = str(Path(__file__).resolve().parent)
    if _eval_dir not in sys.path:
        sys.path.insert(0, _eval_dir)
    from wheel_eval_hook import install_from_env as _install_wheel_eval
    _install_wheel_eval()
    import deploy_audit as da
    if not getattr(da.scenebuild, "_tp_patched", False):   # workers must not share scene files (parse race)
        _ws = da.scenebuild.write_scene
        da.scenebuild.write_scene = lambda xml, nm, **kw: _ws(xml, nm.replace(".xml", f"_tp{os.getpid()}.xml"), **kw)
        da.scenebuild._tp_patched = True
    captured = {}

    def _cap(sc, A, *a, **k):
        captured["A"] = A
        return {}
    da.metrics = _cap
    pl = (0.0, 0.0, 0.0, 0.0) if kg == 0 else (float(kg), 0.0, 0.0, 0.14)
    sc = da.Scenario(f"tq_v{v}_{kg}kg", float(secs), da.ramp(v, t_ramp=2.0), (0.0, float(secs)), payload=pl,
                     kind="move", cmd_ref=(v, 0.0, 0.0))
    da.run_scenario(sc, policy, None, argparse.Namespace(actuator_model=law, actuator_report=False))
    A = captured["A"]
    t = np.asarray(A["t"])
    out = {"name": name, "v_cmd": v, "kg": kg, "t_end": float(t[-1]) if len(t) else 0.0}
    if len(t) < 50 or t[-1] < secs - 0.5:
        out["error"] = "fell or ended early"
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    vx = np.asarray(A["v"])[:, 0]
    dist = np.cumsum(vx * dt)
    out["distance_m"] = float(dist[-1]) if len(dist) else 0.0
    hit = np.nonzero(dist >= 100.0)[0]
    out["t_100m"] = float(t[hit[0]]) if len(hit) else None
    hold = t >= 4.0
    out["vx_hold"] = float(vx[hold].mean()) if hold.any() else 0.0
    tau = np.asarray(A["tau"])
    for kind in KINDS:
        cols = [i for i in range(16) if i % 4 == KINDS.index(kind)]
        m = np.abs(tau[:, cols]) / RED[kind]               # motor-side |torque|, [T, 4 legs]
        rms_leg = np.sqrt((m ** 2).mean(axis=0))
        d = {"rms_nm": float(rms_leg.max()), "rms_nm_mean": float(rms_leg.mean()),
             "win5s_rms_nm": float(max(window_rms_max(m[:, j], dt, 5.0) for j in range(4))),
             "p95_nm": float(np.percentile(m, 95)), "per_leg_rms_nm": [float(x) for x in rms_leg]}
        if PEAK[kind]:
            d["rms_frac_peak"] = d["rms_nm"] / PEAK[kind]
            d["frac_t_gt50"] = float((m > 0.5 * PEAK[kind]).mean())
            d["frac_t_gt80"] = float((m > 0.8 * PEAK[kind]).mean())
        out[kind] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+", help="NAME=path/to/final_unclamped.pt")
    ap.add_argument("--cmds", nargs="+", type=float, default=[5.5])
    ap.add_argument("--payloads", nargs="+", type=float, default=[0, 10])
    ap.add_argument("--secs", type=float, default=24.0)
    ap.add_argument("--actuator-model", default="xterra2026")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = []
    for spec in a.policies:
        name, path = spec.split("=", 1)
        for v in a.cmds:
            for kg in a.payloads:
                jobs.append((name, path, v, kg, a.actuator_model, a.secs))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{'policy':10} {'cmd':>4} {'kg':>3} {'vx':>5} {'t100':>6} | motor-side RMS N.m (worst leg) / 5 s window / %time >50 % peak")
    for r in res:
        cols = " | ".join(f"{k[:5]} {r[k]['rms_nm']:5.1f}/{r[k]['win5s_rms_nm']:5.1f}"
                          + (f" {100 * r[k]['frac_t_gt50']:4.0f}%" if 'frac_t_gt50' in r[k] else "") for k in KINDS)
        t100 = f"{r['t_100m']:.1f}" if r.get("t_100m") else "  -  "
        print(f"{r['name']:10} {r['v_cmd']:4.1f} {int(r['kg']):3d} {r['vx_hold']:5.2f} {t100:>6} | {cols}"
              + ("  " + r["error"] if "error" in r else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
