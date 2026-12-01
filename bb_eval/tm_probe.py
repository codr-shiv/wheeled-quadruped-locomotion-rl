"""Replay a submitted final.pt through xTerra's own rollout (eval_policy_dhav1w.rollout,
unmodified, from the export's scripts/) at a fixed command, under conditions the
public tools cannot apply: actuator delay, sensor noise, encoder bias, pose commands,
and one observation term zeroed at a time. The policy is wrapped, never modified.

    python tm_probe.py --bb <export> --scene <scene_flat.xml> [--cmd 7.2] [--dur 10] [--jobs 4]
"""
import argparse
import concurrent.futures as cf
import math
import os
import sys
from pathlib import Path

import numpy as np

# term-major network input: (name, one-step width); 6 frames each, oldest first
TERMS = [("cmd", 3), ("ang_vel", 3), ("gravity", 3), ("joint_pos", 16), ("joint_vel", 16), ("last_action", 16), ("pose_cmd", 3)]
FRAMES = 6
# deploy.yaml noise (uniform half-width, raw units) x scale -> network units
NOISE = {"ang_vel": 0.2 * 0.25, "gravity": 0.05, "joint_pos": 0.01, "joint_vel": 0.5 * 0.05}


def _slices():
    out, o = {}, 0
    for n, w in TERMS:
        out[n] = slice(o, o + w * FRAMES)
        o += w * FRAMES
    return out


SL = _slices()


class Wrapped:
    """obs -> (noise / bias / zeroing) -> policy -> (delay) -> action."""

    def __init__(self, pol, noise=0.0, delay=0, zero=None, bias=0.0, seed=0, jp=None, jv_x=1.0, av_x=1.0, wcap=None):
        import torch
        self.torch, self.pol, self.noise, self.delay, self.zero = torch, pol, noise, delay, zero
        self.rng = np.random.default_rng(seed)
        self.bias = (self.rng.uniform(-bias, bias, 16) if bias else None)
        self.buf = []
        self.jp, self.jv_x, self.av_x, self.jp_hist = jp, jv_x, av_x, []
        self.wcap, self.wheel_act, self.wheel_scale, self.wt = wcap, [], [], []

    def attach(self, data, idx, default, wheel_cols, rt=None):
        self.data, self.idx, self.default, self.wheels = data, idx, np.asarray(default, np.float32), list(wheel_cols)
        if rt is not None:   # action slots that drive a velocity-controlled (wheel) joint, and their scale
            for a in range(16):
                j = int(rt.action_to_joint[a])
                if rt.per_joint_kind[j] == "velocity":
                    self.wheel_act.append(a); self.wheel_scale.append(float(rt.per_joint_scale[j]))

    def _joint_pos(self):
        """The joint-position term as a differently-built evaluator might produce it."""
        q = np.array([self.data.qpos[self.idx.qpos_idx[i]] for i in range(16)], dtype=np.float32)
        absolute = self.jp.startswith("absolute")
        v = q.copy() if absolute else q - self.default
        for j in self.wheels:
            if self.jp.endswith("wheels_raw"):
                v[j] = q[j]
            elif self.jp.endswith("wheels_wrapped"):
                v[j] = (q[j] + np.pi) % (2 * np.pi) - np.pi
            else:
                v[j] = 0.0
        return np.clip(v, -100.0, 100.0)

    def __call__(self, obs_t):
        x = obs_t.clone()
        if self.noise:
            for n, h in NOISE.items():
                s = SL[n]
                x[0, s] += self.torch.from_numpy(self.rng.uniform(-h * self.noise, h * self.noise, s.stop - s.start).astype(np.float32))
        if self.bias is not None:
            s = SL["joint_pos"]
            x[0, s] += self.torch.from_numpy(np.tile(self.bias, FRAMES).astype(np.float32))
        if self.zero:
            x[0, SL[self.zero]] = 0.0
        if self.jp:
            f = self._joint_pos()
            self.jp_hist = (self.jp_hist + [f])[-FRAMES:] if self.jp_hist else [f] * FRAMES
            x[0, SL["joint_pos"]] = self.torch.from_numpy(np.concatenate(self.jp_hist))
        if self.jv_x != 1.0:
            x[0, SL["joint_vel"]] = self.torch.clamp(x[0, SL["joint_vel"]] * self.jv_x, -100.0, 100.0)
        if self.av_x != 1.0:
            x[0, SL["ang_vel"]] = self.torch.clamp(x[0, SL["ang_vel"]] * self.av_x, -100.0, 100.0)
        a = self.pol(x)
        if self.wheel_act:
            tgt = np.array([float(a[0, k]) * sc for k, sc in zip(self.wheel_act, self.wheel_scale)])
            self.wt.append(tgt)                      # commanded wheel velocity targets [rad/s], before any clamp
            if self.wcap is not None:
                a = a.clone()
                for k, sc in zip(self.wheel_act, self.wheel_scale):
                    a[0, k] = self.torch.clamp(a[0, k], -self.wcap / sc, self.wcap / sc)
        if self.delay:
            self.buf.append(a)
            if len(self.buf) <= self.delay:
                return self.torch.zeros_like(a)
            return self.buf.pop(0)
        return a


def cases():
    c = [("baseline", {})]
    c += [(f"delay_{d * 20}ms", {"delay": d}) for d in (1, 2, 3)]
    c += [("noise_x1", {"noise": 1.0}), ("noise_x2", {"noise": 2.0}), ("noise_x1+delay_20ms", {"noise": 1.0, "delay": 1}),
          ("encoder_bias_0.02rad", {"bias": 0.02}), ("encoder_bias_0.05rad", {"bias": 0.05})]
    c += [(f"pose_{n}", {"pose": p}) for n, p in (("h-0.06", (-0.06, 0, 0)), ("h+0.05", (0.05, 0, 0)), ("h-0.3", (-0.3, 0, 0)),
                                                 ("pitch+0.1", (0, 0.1, 0)), ("pitch-0.1", (0, -0.1, 0)))]
    c += [(f"zero_{n}", {"zero": n}) for n, _ in TERMS]
    return c


def cases2():
    c = [("baseline", {})]
    c += [(f"delay_{d * 20}ms", {"delay": d}) for d in (4, 5, 6)]
    c += [(f"10kg+delay_{d * 20}ms", {"payload": 10.0, "delay": d}) for d in (0, 2, 3)]
    c += [("jp_wheels_raw", {"jp": "rel_wheels_raw"}), ("jp_wheels_wrapped", {"jp": "rel_wheels_wrapped"}),
          ("jp_absolute", {"jp": "absolute"}), ("jp_absolute_wheels_raw", {"jp": "absolute_wheels_raw"}),
          ("jv_unscaled_x20", {"jv_x": 20.0}), ("angvel_unscaled_x4", {"av_x": 4.0})]
    return c


def cases3():
    """Top forward command with the other two axes inside the declared box."""
    c = [("vx7.2", {"cmdv": (7.2, 0.0, 0.0)})]
    c += [(f"vx7.2_wz{w:+g}", {"cmdv": (7.2, 0.0, w)}) for w in (0.1, 0.25, 0.5, -0.25, -0.5)]
    c += [(f"vx7.2_vy{y:+g}", {"cmdv": (7.2, y, 0.0)}) for y in (0.25, 0.5, 1.0, -0.5, -1.0)]
    c += [("vx7.2_vy+1_wz+0.5", {"cmdv": (7.2, 1.0, 0.5)}), ("vx7.2_vy-1_wz-0.5", {"cmdv": (7.2, -1.0, -0.5)})]
    c += [("vx5_wz+0.5", {"cmdv": (5.0, 0.0, 0.5)}), ("vx5_vy+0.5", {"cmdv": (5.0, 0.5, 0.0)})]
    return c


def cases4():
    """Wheel velocity targets the policy commands, and the same run with targets clamped
    at the wheel's physical limits (doubt session: 'commanding 70 rad/s when the wheel caps at 40')."""
    c = [("vx7.2_free", {})]
    c += [(f"vx7.2_wheelcap{w}", {"wcap": float(w)}) for w in (45, 40, 35)]
    c += [(f"vx5_free", {"cmdv": (5.0, 0.0, 0.0)}), ("vx5_wheelcap40", {"cmdv": (5.0, 0.0, 0.0), "wcap": 40.0})]
    c += [(f"vx3_free", {"cmdv": (3.0, 0.0, 0.0)}), ("vx3_wheelcap40", {"cmdv": (3.0, 0.0, 0.0), "wcap": 40.0})]
    return c


def cases5():
    """Separate the two effects of a wheel clamp at cmd 7.2:
    physics-only = the evaluator's own wheel target clip lowered (last-action input untouched);
    obs-only     = policy output clamped at the deploy clip (+-45 rad/s): same physics as baseline,
                   only the fed-back last action changes."""
    c = [("baseline (target clip 45)", {})]
    c += [(f"physics_only_clip{w}", {"tclip": float(w)}) for w in (40, 35, 30)]
    c += [("obs_only_lastaction_clip45", {"wcap": 45.0})]
    c += [("physics40+lastaction_clip40", {"tclip": 40.0, "wcap": 40.0})]
    return c


def run(args):
    name, kw, bb, scene, cmd, dur, pol_over, dep_over = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(Path(bb) / "scripts"))
    import mujoco
    import torch
    torch.set_num_threads(1)
    import eval_policy_dhav1w as ev
    from _actuator import add_actuator_args
    p = argparse.ArgumentParser(); add_actuator_args(p)
    pol_path = pol_over or str(Path(bb) / "submission" / "final.pt")
    dep_path = dep_over or str(Path(pol_path).parent / "deploy.yaml")
    rt = ev.build_runtime("probe", pol_path, dep_path, False, None,
                          actuator_args=p.parse_args([]))
    rt.spawn_yaw = 0.0
    if rt.kind != "jit":
        return name, {"error": f"policy kind {rt.kind}, expected jit"}
    rt.policy = Wrapped(rt.policy, kw.get("noise", 0.0), kw.get("delay", 0), kw.get("zero"), kw.get("bias", 0.0),
                        jp=kw.get("jp"), jv_x=kw.get("jv_x", 1.0), av_x=kw.get("av_x", 1.0), wcap=kw.get("wcap"))
    if kw.get("payload"):
        from _scene_load import PAYLOAD_BODY, PAYLOAD_HALF_SIZE
        spec = mujoco.MjSpec.from_file(scene)
        body = spec.body("base").add_body(name=PAYLOAD_BODY, pos=[0.0, 0.0, 0.14])
        g = body.add_geom(name=f"{PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=list(PAYLOAD_HALF_SIZE), contype=0, conaffinity=0)
        g.mass = float(kw["payload"])
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    rt.policy.attach(data, idx, rt.default_joint_pos, ev.WHEEL_COLS, rt)
    if kw.get("tclip"):   # physics-only: lower the evaluator's own wheel target limits
        for j in ev.WHEEL_COLS:
            rt.target_lo[j], rt.target_hi[j] = -kw["tclip"], kw["tclip"]
    pose = None
    if "pose" in kw:
        pose = np.asarray(rt.cmd_pose, dtype=np.float32).copy()
        pose[:] = np.asarray(kw["pose"], dtype=np.float32) + (pose * 0 if rt.is_v2 else pose)
    log = ev.rollout(model, data, rt, idx, kw.get("cmdv", (cmd, 0.0, 0.0)), dur, cmd_pose=pose)
    t, vx = np.asarray(log["t"]), np.asarray(log["vx"])
    gz, pz, px, py = (np.asarray(log[k]) for k in ("gz", "pz", "px", "py"))
    tilt = np.degrees(np.arccos(np.clip(-gz, -1, 1)))
    fell = bool((tilt >= 70).any() or (pz < 0.15).any())
    wt = np.abs(np.asarray(rt.policy.wt)) if rt.policy.wt else np.zeros((1, 4))
    nt = len(wt); late = wt[int(nt * 0.25):] if nt > 4 else wt
    ws = np.asarray(log.get("wheel_speed", [np.nan]))
    return name, {"wt_mean": float(late.mean()), "wt_p95": float(np.percentile(late, 95)), "wt_max": float(wt.max()),
                  "ws_mean": float(ws[t >= 2.5].mean()) if ws.size == t.size else float("nan"),
                  "vx": float(vx[t >= 2.5].mean()), "peak": float(vx.max()),
                  "dist_x": float(px[-1] - px[0]), "drift_y": float(np.abs(py - py[0]).max()),
                  "tilt_max": float(tilt.max()), "fell": fell}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--cmd", type=float, default=7.2)
    ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--set", type=int, choices=(1, 2, 3, 4, 5), default=1)
    ap.add_argument("--policy", default=None, help="final.pt to test (default: <bb>/submission/final.pt)")
    ap.add_argument("--deploy", default=None, help="deploy.yaml (default: next to the policy)")
    a = ap.parse_args()
    C = {1: cases, 2: cases2, 3: cases3, 4: cases4, 5: cases5}[a.set]()
    jobs = [(n, kw, a.bb, a.scene, a.cmd, a.dur, a.policy, a.deploy) for n, kw in C]
    print(f"[probe] {len(jobs)} runs at cmd {a.cmd} for {a.dur} s, policy {a.policy or a.bb + '/submission/final.pt'}", flush=True)
    res = {}
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for n, r in ex.map(run, jobs):
            res[n] = r
            print(f"  done {n}", flush=True)
    print(f"\n{'condition':26s} {'vx':>6s} {'peak':>6s} {'dist_x':>7s} {'drift':>6s} {'tilt':>5s} fell  "
          f"| wheel target |rad/s|: mean  p95   max | wheel speed")
    for n, _ in C:
        r = res[n]
        if "error" in r:
            print(f"{n:26s} ERROR {r['error']}"); continue
        print(f"{n:26s} {r['vx']:6.2f} {r['peak']:6.2f} {r['dist_x']:7.1f} {r['drift_y']:6.1f} {r['tilt_max']:5.0f} {str(r['fell']):5s} "
              f"|                     {r['wt_mean']:5.1f} {r['wt_p95']:5.1f} {r['wt_max']:5.1f} | {r['ws_mean']:5.1f}")


if __name__ == "__main__":
    main()
