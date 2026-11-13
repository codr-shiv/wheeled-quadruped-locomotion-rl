#!/usr/bin/env python3
"""Steering-stability tests at speed, on xTerra's own evaluator (CPU MuJoCo).

    python scripts/eval_steer.py --policy <model_N.pt | final.pt> [--payload-kg 10] [--out DIR]

Two tests, both on flat ground, spawned facing +x, using the evaluator's
``build_runtime`` / ``rollout`` / ``summarize`` so every number is computed the
way xTerra's battery computes it:

A. STEER: drive at forward speed vx while commanding a small yaw rate wz.
   Reports achieved yaw rate, yaw-tracking error, forward speed held, roll,
   falls, and the +wz / -wz asymmetry (a symmetric robot turns both ways alike).

B. KICK: drive straight (wz = 0) and apply a twisting push: a yaw torque
   (N·m, default ±75 = the PS 250 N / 0.1 s push applied 0.3 m off-centre)
   for ``--kick-dur`` s at ``--kick-at`` s. Reports the peak yaw rate, the time
   to settle back under 0.1 rad/s, the heading change it caused, the lateral
   offset at the end, and falls.

Run it as a CPU job (never on the login node).
"""
from __future__ import annotations

import argparse
import csv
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
from _scene_load import load_model  # noqa: E402


def _run(model, data, rt, idx, probe, cmd, duration, kick=None):
    """One rollout; ``kick`` = (t0, dur, tau_z) applies a world-z torque [N·m] to
    the base for ``dur`` s from ``t0`` (via mjcb_control -> xfrc_applied).

    A torque impulse rather than a direct angular-velocity jump: with four
    wheels gripping, the contact solver cancels a velocity jump within one
    physics step, so it is not a real disturbance. A twisting push is."""
    if kick is None:
        return ev.rollout(model, data, rt, idx, cmd, duration, probe=probe)
    t0, dur, tau_z = kick
    base = idx.base_id

    def _cb(m, d):
        d.xfrc_applied[base, 3:6] = (0.0, 0.0, tau_z) if t0 <= d.time < t0 + dur else 0.0

    mujoco.set_mjcb_control(_cb)
    try:
        return ev.rollout(model, data, rt, idx, cmd, duration, probe=probe)
    finally:
        mujoco.set_mjcb_control(None)
        data.xfrc_applied[base, :] = 0.0


def _kick_metrics(log, t_kick, settle_band=0.1, hold=0.5):
    t, w = log["t"], log["yaw"]
    after = t >= t_kick
    if after.sum() < 3:
        return {"peak_yaw": np.nan, "settle_s": np.nan, "heading_deg": np.nan}
    ta, wa = t[after], w[after]
    peak = float(np.max(np.abs(wa)))
    dt = np.diff(ta, prepend=ta[0])
    heading = float(np.degrees(np.sum(wa * dt)))
    settle = np.nan
    inside = np.abs(wa) < settle_band
    for k in range(len(ta)):
        win = (ta >= ta[k]) & (ta <= ta[k] + hold)
        if inside[k] and win.sum() > 1 and inside[win].all():
            settle = float(ta[k] - t_kick)
            break
    return {"peak_yaw": peak, "settle_s": settle, "heading_deg": heading}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--vx", type=float, nargs="+", default=[1.0, 2.0, 3.0, 3.4, 4.0, 5.0])
    ap.add_argument("--wz", type=float, nargs="+", default=[-0.6, -0.3, 0.3, 0.6],
                    help="steer test yaw-rate commands (rad/s)")
    ap.add_argument("--kick", type=float, nargs="+", default=[20.0, -20.0, 75.0, -75.0],
                    help="kick test yaw torques (N·m): 20 = a small twist; 75 = the PS 250 N push "
                         "applied 0.3 m off-centre")
    ap.add_argument("--kick-at", type=float, default=3.0)
    ap.add_argument("--kick-dur", type=float, default=0.1, help="kick duration (s), PS push is 0.1 s")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--transient", type=float, default=2.5)
    ap.add_argument("--payload-kg", type=float, default=0.0)
    ap.add_argument("--payload-com-z", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    add_actuator_args(ap)
    args = ap.parse_args()

    out = Path(args.out) if args.out else (
        _SCRIPT_DIR.parent / "analysis" / "steer" / Path(args.policy).resolve().parent.name
        / (Path(args.policy).stem + (f"_payload{args.payload_kg:g}kg" if args.payload_kg else "")))
    out.mkdir(parents=True, exist_ok=True)

    rt = ev.build_runtime(Path(args.policy).stem, args.policy, args.deploy_cfg, False,
                          None, actuator_args=args)
    rt.spawn_yaw = 0.0
    model = load_model(str(scenebuild.resolve_scene("flat")), args.payload_kg, args.payload_com_z)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    probe = ContactProbe(model, ev.drv.FOOT_GEOM_NAMES, None)
    print(f"[steer] {args.policy}  mass={idx.mass:.2f} kg  payload={args.payload_kg:g} kg -> {out}")

    steer_rows = []
    for vx in args.vx:
        for wz in args.wz:
            cmd = (vx, 0.0, wz)
            log = _run(model, data, rt, idx, probe, cmd, args.duration)
            s = ev.summarize(log, cmd, idx.mass, idx.wheel_radius, rt.policy_dt,
                             args.transient, rt.spawn_yaw)
            row = {"vx": vx, "wz": wz, "yaw_mean": s.get("yaw_mean", np.nan),
                   "yaw_err_rms": s.get("yaw_err_rms", np.nan), "vx_mean": s.get("vx_mean", np.nan),
                   "roll_rms": s.get("roll_rms", np.nan), "fell": s.get("fell", True)}
            steer_rows.append(row)
            print(f"  steer vx={vx:4.1f} wz={wz:+.2f} -> yaw {row['yaw_mean']:+.3f} "
                  f"(err {row['yaw_err_rms']:.3f})  vx {row['vx_mean']:.2f}  "
                  f"roll_rms {row['roll_rms']:.3f}  fell {row['fell']}")

    kick_rows = []
    for vx in args.vx:
        for dw in args.kick:
            cmd = (vx, 0.0, 0.0)
            log = _run(model, data, rt, idx, probe, cmd, args.duration,
                       kick=(args.kick_at, args.kick_dur, dw))
            s = ev.summarize(log, cmd, idx.mass, idx.wheel_radius, rt.policy_dt,
                             args.transient, rt.spawn_yaw)
            k = _kick_metrics(log, args.kick_at)
            row = {"vx": vx, "kick": dw, **k, "lateral_end_m": float(log["py"][-1] - log["py"][0]),
                   "vx_mean": s.get("vx_mean", np.nan), "fell": s.get("fell", True)}
            kick_rows.append(row)
            print(f"  kick  vx={vx:4.1f} tau={dw:+.0f} N·m -> peak {k['peak_yaw']:.2f} rad/s  "
                  f"settle {k['settle_s']:.2f} s  heading {k['heading_deg']:+.1f} deg  "
                  f"lateral {row['lateral_end_m']:+.2f} m  fell {row['fell']}")

    for name, rows in (("steer.csv", steer_rows), ("kick.csv", kick_rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # +wz / -wz asymmetry per speed (mirror augmentation should shrink it)
    print("\n[steer] left/right asymmetry (|yaw(+w)| - |yaw(-w)|) per speed:")
    for vx in args.vx:
        for wz in sorted({abs(w) for w in args.wz}):
            p = [r for r in steer_rows if r["vx"] == vx and r["wz"] == wz]
            n = [r for r in steer_rows if r["vx"] == vx and r["wz"] == -wz]
            if p and n:
                print(f"  vx={vx:4.1f} |wz|={wz:.2f}: "
                      f"{abs(p[0]['yaw_mean']) - abs(n[0]['yaw_mean']):+.3f} rad/s")
    print(f"\n[steer] wrote {out/'steer.csv'} and {out/'kick.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
