#!/usr/bin/env python3
"""Phase 0: does a hand-coded stride-roll beat rolling in xTerra's own physics?

    python scripts/stride_probe/sweep.py --contract <model_N.pt> [--dts 0.0005 0.005]
        [--workers 16] [--quick] [--out DIR]

Runs :class:`StrideCPG` (no learning) through ``eval_policy_dhav1w``'s rollout on
flat ground for every setting in the grid (frequency x thigh amplitude x stance
wheel speed x duty x knee lift = 144), at each physics timestep, plus a
rolling-only control per stance wheel speed (amplitude 0). ``--contract`` is any
checkpoint of ours; only its ``deploy.yaml`` (joint order, gains, scales, clips)
is used, the network is replaced by the controller.

Per rollout (16 s: 6 s roll-up, 1 s fade-in, 9 s stride): best 5 s average forward
speed after the fade-in, mean speed over the last 8 s, falls (tilt >= 70 deg or
base < 0.15 m), self-contacts, peak thigh / knee torque as a share of the limit.

PASS: some setting averages > 3.6 m/s over 5 s with no fall, no self-collision and
nothing but the wheels touching the ground, at EVERY timestep.
STRONG PASS: > 4.5 m/s. Writes ``sweep.csv`` (all rows, ranked) and
``best.json`` (the best settings, the reference for imitation).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

GRID = {
    # Measured in a first probe: the leg PD (kp 40) needs ~0.5 rad of tracking error
    # to push, so a commanded +-0.4 only reached -0.32..+0.11 rad; and the wheel's
    # velocity loop lags its target by ~5 rad/s (target 32 -> 27.6 rad/s). So the
    # grid commands larger swings and wheel targets up to the 45 rad/s clip.
    "freq": (2.0, 2.5, 3.0, 3.5),
    "amp": (0.3, 0.5, 0.7, 0.9),
    "omega_stance": (38.0, 42.0, 45.0),
    "duty": (0.5, 0.6),
    "knee_lift": (0.3, 0.6),
}
DOC_GRID = {
    # The Stride-Roll plan's Phase 0 grid, exactly as written (144 settings).
    "freq": (2.5, 3.0, 3.5, 4.0),
    "amp": (0.3, 0.4, 0.5),
    "omega_stance": (28.0, 32.0, 36.0),
    "duty": (0.5, 0.6),
    "knee_lift": (0.4, 0.7),
}
QUICK = {"freq": (3.0,), "amp": (0.4,), "omega_stance": (32.0,), "duty": (0.5,), "knee_lift": (0.5,)}
# Roll-up over 6 s (0.5 m/s^2). The original 2 s roll-up pitched the body back
# under wheel torque and touched both rear calves to the floor (t = 1.7-2.3 s,
# ~1 mm) even with the legs held still; 3 s and 4 s still touched, 6 s does not.
T_ROLL = 6.0
T_STRIDE = T_ROLL + 1.0   # + t_fade 1 s
DURATION = 16.0           # 9 s of stride after the fade-in, as before

_W: dict = {}


def _init(contract: str, deploy: str | None) -> None:
    import torch
    torch.set_num_threads(1)                   # one rollout per core; no oversubscription
    import eval_policy_dhav1w as ev
    from _actuator import add_actuator_args
    from eval_battery import load_scene, run
    ap = argparse.ArgumentParser()
    add_actuator_args(ap)                      # the evaluator's default actuator model
    rt = ev.build_runtime("stride_probe", contract, deploy, False, None, actuator_args=ap.parse_args([]))
    rt.spawn_yaw = 0.0
    _W.update(ev=ev, rt=rt, load_scene=load_scene, run=run)


def _one(job) -> dict:
    """One rollout. Never raises: a failed rollout comes back as a row with an
    ``error`` field, so one bad run cannot discard the whole sweep."""
    try:
        return _one_inner(job)
    except Exception as e:  # noqa: BLE001
        dt, params = job
        return {"dt": dt, **params, "best5_vx": float("nan"), "pitch_rms": float("nan"),
                "mean_vx_last8": float("nan"), "fell": True, "self_contacts": -1,
                "thigh_tau_peak_frac": float("nan"), "knee_tau_peak_frac": float("nan"),
                "wheel_speed_mean": float("nan"), "leg_ground": -1,
                "error": f"{type(e).__name__}: {e}"[:200]}


def _one_inner(job) -> dict:
    from stride_cpg_policy import StrideCPG
    dt, params = job
    ev, rt = _W["ev"], _W["rt"]
    cpg = StrideCPG(rt.default_joint_pos.tolist(), [float(s) for s in rt.per_joint_scale],
                    **{"t_roll": T_ROLL, **params})
    cpg.reset()
    rt.policy, rt.kind = cpg, "jit"
    model = _W["load_scene"]("flat", dt=dt)
    log, _data, _idx, fell, sc = _W["run"](rt, model, (params.get("v_roll", 3.0), 0.0, 0.0), DURATION)
    t, vx = log["t"], log["vx"]
    on = t >= T_STRIDE
    n5 = max(1, int(round(5.0 / max(float(np.median(np.diff(t))), 1e-6))))
    seg = vx[on]
    best5 = float(np.convolve(seg, np.ones(n5) / n5, mode="valid").max()) if seg.size >= n5 else float("nan")
    tail = vx[t >= DURATION - 8.0]
    tau = log["tau"]
    thigh = float(np.abs(tau[:, [1, 5, 9, 13]]).max() / 40.0) if tau.size else float("nan")
    knee = float(np.abs(tau[:, [2, 6, 10, 14]]).max() / 80.0) if tau.size else float("nan")
    pitch_rms = float(np.sqrt(np.mean(np.arcsin(np.clip(log["gx"][on], -1, 1)) ** 2))) if on.any() else float("nan")
    return {"dt": dt, **params, "best5_vx": best5, "pitch_rms": pitch_rms, "mean_vx_last8": float(tail.mean()) if tail.size else float("nan"),
            "fell": bool(fell), "self_contacts": int(sc), "thigh_tau_peak_frac": thigh, "knee_tau_peak_frac": knee,
            "wheel_speed_mean": float(log["wheel_speed"][on].mean()) if on.any() else float("nan"),
            "leg_ground": int(log.get("leg_ground", -1)), "error": ""}


def _record_cycle(params: dict, dts, out: Path) -> None:
    """Re-run the best setting and save its leg cycle against phase (the reference
    for imitation): joint angles and velocities of the 12 leg joints and the wheel
    speeds, binned over 50 phase bins and averaged over the stride, plus contacts."""
    import mujoco
    from stride_cpg_policy import StrideCPG
    ev, rt = _W["ev"], _W["rt"]
    for dt in dts:
        cpg = StrideCPG(rt.default_joint_pos.tolist(), [float(s) for s in rt.per_joint_scale],
                        **{"t_roll": T_ROLL, **params})
        cpg.reset()
        rt.policy, rt.kind = cpg, "jit"
        model = _W["load_scene"]("flat", dt=dt)
        data = mujoco.MjData(model)
        idx = ev.index_model(model)
        wheel_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision")
                       for l in ("FL", "FR", "RL", "RR")]
        rec = []

        def cb(m, d):
            t = d.time - T_STRIDE
            if t < 1.0:                                  # skip the fade-in
                return
            ph = (params["freq"] * t) % 1.0              # FL/RR phase; FR/RL are +0.5
            c = [any(g in (d.contact[k].geom1, d.contact[k].geom2) for k in range(d.ncon)) for g in wheel_geoms]
            rec.append((ph, [d.qpos[i] for i in idx.qpos_idx], [d.qvel[i] for i in idx.dof_idx], c))

        mujoco.set_mjcb_control(cb)
        try:
            ev.rollout(model, data, rt, idx, (params.get("v_roll", 3.0), 0.0, 0.0), DURATION)
        finally:
            mujoco.set_mjcb_control(None)
        ph = np.array([r[0] for r in rec])
        q = np.array([r[1] for r in rec])
        qd = np.array([r[2] for r in rec])
        c = np.array([r[3] for r in rec], dtype=float)
        bins = np.minimum((ph * 50).astype(int), 49)
        legs = [i for i in range(16) if i % 4 != 3]
        wheels = [3, 7, 11, 15]
        q_ref = np.stack([q[bins == b][:, legs].mean(0) for b in range(50)])
        qd_ref = np.stack([qd[bins == b][:, legs].mean(0) for b in range(50)])
        w_ref = np.stack([qd[bins == b][:, wheels].mean(0) for b in range(50)])
        c_ref = np.stack([c[bins == b].mean(0) for b in range(50)])
        np.savez(out / f"ref_cycle_dt{dt:g}.npz", phase=(np.arange(50) + 0.5) / 50, q_leg=q_ref,
                 qd_leg=qd_ref, wheel_speed=w_ref, contact=c_ref, params=json.dumps(params),
                 leg_joints=np.array(legs))
        print(f"[stride] reference cycle ({dt:g} s step) -> {out / f'ref_cycle_dt{dt:g}.npz'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contract", required=True, help="a checkpoint of ours (only its deploy.yaml is used)")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--dts", type=float, nargs="+", default=[0.0005, 0.005])
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--quick", action="store_true", help="one setting + controls (smoke test)")
    ap.add_argument("--grid", choices=("doc", "adjusted", "both"), default="both",
                    help="doc = the plan's 144 settings; adjusted = larger swings and wheel targets "
                         "(the PD lag and wheel-loop lag measured in the first probe); both = union")
    ap.add_argument("--out", default=str(_HERE.parent.parent / "analysis" / "stride_probe"))
    a = ap.parse_args()

    grids = [QUICK] if a.quick else {"doc": [DOC_GRID], "adjusted": [GRID], "both": [DOC_GRID, GRID]}[a.grid]
    keys = list(GRID)
    settings, seen = [], set()
    for grid in grids:
        for v in itertools.product(*grid.values()):
            if v not in seen:
                seen.add(v)
                settings.append(dict(zip(keys, v)))
    ws = sorted({p["omega_stance"] for p in settings})
    controls = [{"freq": 3.0, "amp": 0.0, "omega_stance": w, "duty": 0.5, "knee_lift": 0.0}
                for w in ws]                            # rolling only, same wheel targets
    jobs = [(dt, p) for dt in a.dts for p in settings + controls]
    print(f"[stride] {len(settings)} settings + {len(controls)} rolling controls x {len(a.dts)} timesteps "
          f"= {len(jobs)} rollouts on {a.workers} workers")

    # Fail fast here: a Pool initializer that raises is silently respawned forever.
    _init(a.contract, a.deploy_cfg)
    _one((a.dts[0], {**settings[0], "freq": settings[0]["freq"]}))
    print("[stride] setup check passed")
    # spawn, not fork: forking after torch has started its thread pools deadlocks.
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.contract, a.deploy_cfg)) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_one, jobs), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    errs = [r for r in rows if r.get("error")]
    if errs:
        print(f"[stride] WARNING: {len(errs)} rollouts failed (counted as falls); first: {errs[0]['error']}")
    def valid(r):   # no fall, no self-collision, ONLY the wheels touch the ground
        return not r["fell"] and r["self_contacts"] == 0 and r["leg_ground"] == 0 and not math.isnan(r["best5_vx"])
    rows.sort(key=lambda r: -(r["best5_vx"] if valid(r) else -1))
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # a setting passes only if it holds at EVERY timestep
    def key(r):
        return tuple(r[k] for k in keys)
    per = {}
    for r in rows:
        per.setdefault(key(r), []).append(r)
    scored = []
    for k, rs in per.items():
        # Hard rules: no falls, no self-collisions, and nothing but the wheels touches
        # the ground (knee scrapes disqualify), at every timestep.
        if len(rs) < len(a.dts) or not all(valid(r) for r in rs) or k[1] == 0.0:
            continue
        scored.append((min(r["best5_vx"] for r in rs), k, rs))
    scored.sort(reverse=True)
    strides = [k for k in per if k[1] != 0.0]
    n_touch = sum(any(r["leg_ground"] != 0 for r in per[k]) for k in strides)
    n_fall = sum(any(r["fell"] for r in per[k]) for k in strides)
    n_self = sum(any(r["self_contacts"] > 0 for r in per[k]) for k in strides)
    print(f"\n[stride] {len(strides)} stride settings: {len(scored)} valid; disqualified (overlapping): "
          f"{n_touch} non-wheel ground contact, {n_self} self-collision, {n_fall} fall")
    ctrl = [r for r in rows if r["amp"] == 0.0]
    print("\n[stride] rolling-only controls (best 5 s vx):")
    for r in sorted(ctrl, key=lambda r: (r["dt"], r["omega_stance"])):
        print(f"  dt={r['dt']:<7g} omega={r['omega_stance']:4.0f}  vx={r['best5_vx']:.2f}  fell={r['fell']}  "
              f"leg_ground={r['leg_ground']}")
    print("\n[stride] best settings (worst case over timesteps; no falls, no self-collision, wheels-only ground contact):")
    for v, k, rs in scored[:5]:
        print(f"  {dict(zip(keys, k))}  ->  {v:.2f} m/s  "
              f"(thigh tau {max(r['thigh_tau_peak_frac'] for r in rs):.2f}, knee tau {max(r['knee_tau_peak_frac'] for r in rs):.2f})")
    best = scored[0][0] if scored else float("nan")
    verdict = "STRONG PASS" if best > 4.5 else "PASS" if best > 3.6 else "FAIL"
    print(f"\n[stride] verdict: {verdict} (best valid 5 s average over all timesteps: {best:.2f} m/s)")
    if scored:
        _record_cycle(dict(zip(keys, scored[0][1])), a.dts, out)
    json.dump({"verdict": verdict, "best_vx": best, "keys": keys,
               "best": [{"params": dict(zip(keys, k)), "vx": v} for v, k, _ in scored[:5]]},
              open(out / "best.json", "w"), indent=2)
    print(f"[stride] wrote {out / 'sweep.csv'} and {out / 'best.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
