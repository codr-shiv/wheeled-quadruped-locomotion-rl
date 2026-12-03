"""Headless, scripted Terrain.py (xterra_ultimate_test) for A/B comparisons of checkpoints.

Runs the real Terrain.py main() (same gamma scene, DR, shoves, friction changes, heading hold, actuator law),
with the viewer replaced by a fake that (a) presses keys on a schedule through Terrain's own key callback,
(b) logs the base state at 50 Hz, (c) stops on a fall or at the time limit.

usage: terrain_headless.py --models A.pt B.pt --seeds 8 --workers 8 --out res.json [--gamma 1.0] [--T 60]
"""
from __future__ import annotations

import argparse, io, json, math, os, sys, contextlib
from pathlib import Path
import multiprocessing as mp

UT = Path(os.environ.get("XT_ULTIMATE_TEST", str(Path(__file__).resolve().parents[2] / "third_party" / "xterra_ultimate_test")))  # organisers' Terrain.py, vendored in this repo (unmodified, commit 6f3d298)
KEY = {"UP": 265, "DOWN": 264, "Q": 81, "E": 69, "SPACE": 32, **{str(i): 48 + i for i in range(10)}}


def _keys_to(v: float):
    """Key list that sets vx to v (digit sets the integer part, UP adds 0.5)."""
    k = [str(int(v))]
    if v - int(v) >= 0.5:
        k.append("UP")
    return k


def schedule(name: str, T: float):
    """[(t, key)]: keys pressed at sim time t. All start from standstill at t=1 s."""
    ev = []
    if name == "cruise55":            # full-throttle on obstacles
        ev += [(1.0, k) for k in _keys_to(5.5)]
    elif name == "full9":             # full throttle: 9 m/s, each policy clamps to its own trained cap
        ev += [(1.0, "9")]
    elif name == "low2":              # the low-speed regime where B's falls happened (1.2-2.5 m/s)
        ev += [(1.0, k) for k in _keys_to(2.0)]
    elif name == "stopgo":            # 5.5 <-> 1.5 every 8 s: speed recovery
        t, hi = 1.0, True
        while t < T:
            ev += [(t, k) for k in _keys_to(5.5 if hi else 1.5)]
            hi = not hi
            t += 8.0
    elif name == "steer4":            # 4 m/s with 15 deg steering steps every 4 s (Q/E alternate pairs)
        ev += [(1.0, k) for k in _keys_to(4.0)]
        t, i = 5.0, 0
        while t < T:
            ev.append((t, "Q" if (i // 2) % 2 == 0 else "E"))
            t += 4.0
            i += 1
    return sorted(ev)


SCEN = ("cruise55", "low2", "stopgo", "steer4", "full9")


def _install_sweep_patches(TR):
    """Sensitivity knobs (env vars), all in-process; xterra_ultimate_test is untouched.
    XT_OBS_DELAY_TICKS  k: every sensor reading reaches the policy k control ticks (k x 20 ms) late
                         (end-to-end loop latency incl. wheel channels).
    XT_IMU_TAU          s: first-order low-pass (time constant s) on gyro and gravity (IMU attitude filter lag).
    XT_ENC_BIAS         rad: encoder zero-bias bound (Terrain gamma 1: 0.025).
    XT_NOISE_SCALE      x: sensor noise scale (Terrain gamma 1: 0.5).
    XT_EFFORT_SCALE     x: effort scale on every actuator, legs AND wheels (Terrain gamma 1: 0.85-1.0).
    XT_KP_SCALE / XT_KD_SCALE x: fixed PD gain scales (Terrain gamma 1: 0.8-1.2 random).
    XT_SOLREF "tc,dr"   : solref on EVERY contact geom (Terrain obstacles: 0.002,1 = stiff).
    XT_SOLIMP "d0,dw,w" : solimp first three on every geom."""
    import collections, dataclasses as _dc
    import numpy as np
    env = os.environ
    # wrap the ORIGINALS freshly on every run (pool workers run many jobs): no nesting, no state carried over
    for name, obj in (("apply_obs_noise_and_bias", TR.pdr), ("compile_model_with_payload_slot", TR.pdr),
                      ("get_gamma_dr_params", TR)):
        if not hasattr(obj, "_xt_orig_" + name):
            setattr(obj, "_xt_orig_" + name, getattr(obj, name))
        setattr(obj, name, getattr(obj, "_xt_orig_" + name))
    k = int(env.get("XT_OBS_DELAY_TICKS", "0")); tau = float(env.get("XT_IMU_TAU", "0"))
    if k > 0 or tau > 0:
        _orig = TR.pdr.apply_obs_noise_and_bias
        buf = collections.deque(maxlen=max(k, 0) + 1); filt = {}
        def _obs(ang_vel, proj_grav, jp, jv, bias, scale, rng):
            out = _orig(ang_vel, proj_grav, jp, jv, bias, scale, rng)
            av, pg, jpo, jvo = (np.array(x, dtype=np.float32, copy=True) for x in out)
            if tau > 0:
                a = 0.02 / (tau + 0.02)
                if not filt:
                    filt["av"], filt["pg"] = av.copy(), pg.copy()
                filt["av"] += a * (av - filt["av"]); filt["pg"] += a * (pg - filt["pg"])
                av, pg = filt["av"].copy(), filt["pg"].copy()
            buf.append((av, pg, jpo, jvo))
            return buf[0] if len(buf) > k else buf[-len(buf)]
        TR.pdr.apply_obs_noise_and_bias = _obs
    over = {}
    if "XT_ENC_BIAS" in env: over["encoder_bias_max_rad"] = float(env["XT_ENC_BIAS"])
    if "XT_NOISE_SCALE" in env: over["obs_noise_scale"] = float(env["XT_NOISE_SCALE"])
    if "XT_EFFORT_SCALE" in env: over["effort_scale"] = float(env["XT_EFFORT_SCALE"])
    if "XT_KP_SCALE" in env: over["kp_scale"] = float(env["XT_KP_SCALE"])
    if "XT_KD_SCALE" in env: over["kd_scale"] = float(env["XT_KD_SCALE"])
    # XT_ACT_DELAY_MS: ACTUATOR latency. Terrain.py delays the joint targets inside its 2 kHz physics loop
    # (delay_buf, lag = physics_delay_steps), but its buffer holds only 16 steps (8 ms). Enlarge that buffer and set
    # the lag to ms / timestep: the policy's own last-action input stays the commanded action, as on hardware.
    if "XT_ACT_DELAY_MS" in env:
        ms = float(env["XT_ACT_DELAY_MS"])
        if not hasattr(TR, "_xt_orig_deque"):
            TR._xt_orig_deque = TR.deque
        _dq = TR._xt_orig_deque
        if env.get("XT_ACT_DELAY_LEGS_ONLY", "0") == "1":
            # diagnosis: delay the 12 LEG targets only; the 4 wheel velocity targets (joint order FL/FR/RL/RR x
            # hip, thigh, calf, wheel -> indices 3, 7, 11, 15) stay current, as in our training env
            class _LegDelay(_dq):
                def __getitem__(self, i):
                    out = _dq.__getitem__(self, i)
                    if isinstance(i, int) and i != -1 and len(self):
                        out = out.copy(); cur = _dq.__getitem__(self, -1)
                        out[[3, 7, 11, 15]] = cur[[3, 7, 11, 15]]
                    return out
            TR.deque = lambda *aa, maxlen=None, **kk: (_LegDelay(*aa, maxlen=1024, **kk) if maxlen == 16 else _dq(*aa, maxlen=maxlen, **kk))
        else:
            TR.deque = lambda *aa, maxlen=None, **kk: _dq(*aa, maxlen=(1024 if maxlen == 16 else maxlen), **kk)
        over["physics_delay_steps"] = int(round(ms * 1e-3 / float(env.get("XT_PHYS_DT", "0.0005"))))
    if over:
        _g = TR.get_gamma_dr_params
        TR.get_gamma_dr_params = lambda gamma, rng: _dc.replace(_g(gamma, rng), **over)
    if "XT_SOLREF" in env or "XT_SOLIMP" in env:
        _cm = TR.pdr.compile_model_with_payload_slot
        def _compile(*a, **kw):
            model, handles = _cm(*a, **kw)
            if "XT_SOLREF" in env:
                model.geom_solref[:] = [float(x) for x in env["XT_SOLREF"].split(",")]
            if "XT_SOLIMP" in env:
                v = [float(x) for x in env["XT_SOLIMP"].split(",")]
                model.geom_solimp[:, :3] = v
            return model, handles
        TR.pdr.compile_model_with_payload_slot = _compile


class FakeViewer:
    def __init__(self, model, data, key_callback, events, T, log, holder=None):
        import mujoco
        self.m, self.d, self.cb, self.ev, self.T, self.log = model, data, key_callback, list(events), T, log
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
        self.bid = int(model.jnt_bodyid[jid])
        self.qadr, self.vadr = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
        self.trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")
        self.cam = type("C", (), {})()
        self.user_scn = None
        self._next_log = 0.0
        self.fell = None
        self.holder = holder if holder is not None else {}

    # context manager used as viewer.lock()
    def lock(self):
        return contextlib.nullcontext()

    def is_running(self):
        d = self.d
        t = float(d.time)
        while self.ev and self.ev[0][0] <= t:
            self.cb(KEY[self.ev.pop(0)[1]])
        if t >= self._next_log:
            self._next_log = t + 0.02
            q = d.qpos[self.qadr:self.qadr + 7]
            w, x, y, z = q[3:7]
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
            v = d.qvel[self.vadr:self.vadr + 3]
            vf = math.cos(yaw) * v[0] + math.sin(yaw) * v[1]
            wb = d.qvel[self.vadr + 3:self.vadr + 6]          # free-joint angular velocity, body frame
            mod = getattr(self.holder.get("bundle"), "module", None)
            cap = float(mod.v_cap[0]) if mod is not None and hasattr(mod, "v_cap") else float("nan")
            self.log.append((round(t, 3), float(q[0]), float(q[1]), float(q[2]), float(vf), yaw, roll, pitch,
                             float(wb[0]), float(wb[1]), float(wb[2]), cap))
            tilt = max(abs(roll), abs(pitch))
            if t > 0.3 and (tilt > math.radians(70) or q[2] < 0.14 or self._trunk_hit()):
                self.fell = t
                return False
        return t < self.T

    def _trunk_hit(self):
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.trunk or c.geom2 == self.trunk:
                return True
        return False

    def sync(self):
        pass

    def set_texts(self, *_):
        pass

    def close(self):
        pass


def run_one(job):
    model_path, scen, seed, gamma, T = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(UT / "scripts"))
    import time
    import torch
    torch.set_num_threads(1)
    import mujoco, mujoco.viewer
    import Terrain as TR

    log, holder = [], {}

    def launch_passive(model, data, key_callback=None, **_):
        holder["v"] = FakeViewer(model, data, key_callback, schedule(scen, T), T, log, holder)
        return holder["v"]

    class NoKeys:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def poll_keys(self): return []

    mujoco.viewer.launch_passive = launch_passive
    _lb = TR.pdr.load_policy_bundle
    law = os.environ.get("XT_ACT_LAW", "xterra2026")
    if law != "xterra2026":   # user 2026-12-03: the posted leg curve only, never the DC law
        raise SystemExit(f"XT_ACT_LAW={law!r} refused: only xterra2026 (the posted o40 curve)")
    if law != "auto":   # swap in this repo's ActuatorModel (adds the official curve); xterra_ultimate_test untouched
        import importlib.util
        spec = importlib.util.spec_from_file_location("_xt_actuator_repo", str(Path(__file__).resolve().parents[2] / "scripts" / "_actuator.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        TR.pdr.ActuatorModel = mod.ActuatorModel
    def _load(*a, **k):
        holder["bundle"] = _lb(*a, **k)
        if law != "auto":
            holder["bundle"].actuator_args.actuator_model = law
        return holder["bundle"]
    TR.pdr.load_policy_bundle = _load
    import importlib.util as _ilu_wl   # wheel top-speed hardware change (XT_WHEEL_W; scripts/_wheel_limit.py)
    _s_wl = _ilu_wl.spec_from_file_location("_xt_wheel_limit", str(Path(__file__).resolve().parents[2] / "scripts" / "_wheel_limit.py"))
    _wl = _ilu_wl.module_from_spec(_s_wl); _s_wl.loader.exec_module(_wl)
    _wl.patch_terrain(TR, int(seed))
    _install_sweep_patches(TR)
    TR._TerminalKeyReader = NoKeys
    # parallel workers must not share Terrain's fixed scene file name (XML parse race)
    if not getattr(TR.scenebuild, "_hl_patched", False):   # pool workers run many jobs: patch once
        _ws = TR.scenebuild.write_scene
        TR.scenebuild.write_scene = lambda xml, name, **kw: _ws(xml, name.replace(".xml", f"_hl{os.getpid()}.xml"), **kw)
        TR.scenebuild._hl_patched = True
    time.sleep = lambda *_: None
    sys.argv = ["Terrain.py", "--model", str(model_path), "--gamma", str(gamma), "--seed", str(seed), "--no-hud", "--no-cog"]
    cwd = os.getcwd()
    os.chdir(UT)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            TR.main()
    finally:
        os.chdir(cwd)
    used = [l for l in buf.getvalue().splitlines() if "Model       :" in l]
    v = holder["v"]
    return {"model": str(model_path), "loaded": used[0].split(":", 1)[1].strip() if used else "?", "scen": scen,
            "seed": seed, "fell": v.fell, "log": log}


def metrics(r, T):
    """Trips, recovery, height dips from a 50 Hz log."""
    L = r["log"]
    t = [x[0] for x in L]; z = [x[3] for x in L]; vf = [x[4] for x in L]
    n = len(L)
    # smoothed speed (0.2 s window)
    vs = [sum(vf[max(0, i - 5):i + 5]) / len(vf[max(0, i - 5):i + 5]) for i in range(n)]
    trips, rec = [], []
    i = 50  # skip first 1 s
    while i < n - 25:
        # trip: smoothed speed falls >= 1.0 m/s within 0.5 s from >= 1.0 m/s (command-independent; a stopgo
        # brake is excluded below by requiring the command phase to be constant)
        j = i + 25
        if vs[i] >= 1.0 and vs[i] - min(vs[i:j]) >= 1.0 and not _brake_phase(r["scen"], t[i], t[j]):
            k0 = i + vs[i:j].index(min(vs[i:j]))
            target = vs[i] - 0.3
            k = k0
            while k < n and vs[k] < target:
                k += 1
            trips.append((t[i], vs[i], vs[k0]))
            rec.append(t[k] - t[k0] if k < n else float("nan"))
            i = max(k, j)
        else:
            i += 1
    z0 = sorted(z[50:])[len(z[50:]) // 2] if n > 50 else float("nan")
    dips = 0
    below = False
    for zz in z[50:]:
        if zz < z0 - 0.06 and not below:
            dips += 1; below = True
        elif zz > z0 - 0.03:
            below = False
    dur = t[-1] if t else 0
    dist = math.hypot(L[-1][1] - L[0][1], L[-1][2] - L[0][2]) if L else 0
    return {"fell": r["fell"], "dur": dur, "dist": dist, "v_mean": (sum(vf[50:]) / max(1, n - 50)),
            "trips": len(trips), "rec_med": _med([x for x in rec if x == x]), "rec_unrecovered": sum(1 for x in rec if x != x),
            "trip_speeds": [round(x[1], 2) for x in trips], "h_dips6cm": dips, "h_min": min(z[50:]) if n > 50 else None,
            "h_med": z0}


def _brake_phase(scen, t0, t1):
    if scen != "stopgo":
        return False
    # command changes at 1, 9, 17, ... ; 5.5 -> 1.5 at 9, 25, 41 ... ; exclude 3 s after a braking command
    for tc in range(9, 200, 16):
        if t0 <= tc + 3.0 and t1 >= tc:
            return True
    return False


def _med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--scen", nargs="*", default=list(SCEN))
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-logs", default=None, help="dir: write every run's full 50 Hz log as .npy")
    a = ap.parse_args()
    models = [str(Path(m).resolve()) for m in a.models]
    jobs = [(m, s, a.seed0 + k, a.gamma, a.T) for m in models for s in a.scen for k in range(a.seeds)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(run_one, jobs, chunksize=1)
    out = []
    if a.save_logs:
        import numpy as np
        Path(a.save_logs).mkdir(parents=True, exist_ok=True)
        for r in res:
            tag = Path(r["model"]).parent.parent.name + "_" + Path(r["model"]).parent.name
            np.save(Path(a.save_logs) / f"{tag}__{r['scen']}__{r['seed']}.npy", np.asarray(r["log"], dtype=np.float64))
    for r in res:
        if Path(r["loaded"]).resolve() != Path(r["model"]).resolve():
            raise SystemExit(f"Terrain.py loaded {r['loaded']} instead of {r['model']}")
        m = metrics(r, a.T)
        out.append({k: r[k] for k in ("model", "scen", "seed")} | m | {"tail": r["log"][-100:] if r["fell"] else []})
    Path(a.out).write_text(json.dumps(out, indent=1))
    # summary
    for s in a.scen:
        print(f"\n== {s}")
        print(f"{'model':60s} falls  trips  rec_med  unrec  v_mean  dist  hdips  hmin")
        for m in models:
            R = [o for o in out if o["model"] == m and o["scen"] == s]
            fl = sum(1 for o in R if o["fell"])
            tr = sum(o["trips"] for o in R)
            rec = _med([o["rec_med"] for o in R if o["rec_med"] == o["rec_med"]])
            un = sum(o["rec_unrecovered"] for o in R)
            vm = sum(o["v_mean"] for o in R) / len(R)
            di = sum(o["dist"] for o in R) / len(R)
            hd = sum(o["h_dips6cm"] for o in R)
            hm = min(o["h_min"] for o in R)
            print(f"{m[-60:]:60s} {fl:2d}/{len(R)} {tr:5d} {rec:7.2f}s {un:5d} {vm:6.2f} {di:5.0f} {hd:6d} {hm:5.3f}")


if __name__ == "__main__":
    main()
