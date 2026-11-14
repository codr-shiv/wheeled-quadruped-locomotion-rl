#!/usr/bin/env python3
"""CG height vs forward speed under TURNING and OBSTACLES (no braking), best policy, on the GPU.

Same setup as ``scripts/cg_headon_sweep.py`` (one env = one sim; a random payload of
0-15 kg at a random height on the trunk sets each sim's whole-robot CG; the policy runs
raw, without the deploy clamps; a fall = 70 deg of pitch or roll), two experiments:

turn      flat ground. Stand 0.5 s, forward command v_cmd ramped at 3 m/s^2, cruise; then
          at 4.5 s a turn command +s*wz for 2 s, at 6.5 s the opposite -s*wz for 2 s (a
          direction change: the "w changes while turning"), at 8.5 s straight again, end
          at 10 s. The forward command stays on throughout, no stop. wz comes from a
          random lateral-acceleration demand a = 0.5-8 m/s^2: wz = a / v_cmd (<= 3 rad/s).
          Half of the sims get the turn commands as instant steps (xTerra's evaluator),
          half ramped at 3 rad/s^2.
obstacle  bars 10 cm high and 10 cm deep, 30 m wide, across the path at x = 4, 8, 13, 19,
          26, 34, 43, 53, 64, 76, 89 m. Stand 0.5 s, forward command ramped at 3 m/s^2 to
          v_cmd and held, straight, 15 s, no stop. Every bar the robot reaches is one
          crossing record: speed and CG height just before it, and whether it fell within
          2 s.

The CG height of a sim is the whole-robot CG (MuJoCo ``subtree_com`` of the base) in the
1 s of cruise before the turn starts (turn) / the 0.3 s before reaching a bar (obstacle).
Per speed bin: lowest CG that fell, highest CG that survived, and a fit of P(fall) vs CG
height giving the CG at 10 % (h_safe) and 50 % (h_limit) fall chance; for turns, per
lateral-acceleration band too.

    python scripts/cg_turn_obstacle_sweep.py run --mode turn     [--batches 20] [--num-envs 4608]
    python scripts/cg_turn_obstacle_sweep.py run --mode obstacle [--batches 20] [--bar-h 0.10]
    python scripts/cg_turn_obstacle_sweep.py plot <out_dir>
    tensorboard --logdir <out_dir>/tb --bind_all      # live: CG / speed / yaw rate / tilt vs time

Output: analysis/cg_<mode>/<stamp>/ (runs.csv, curve_*.csv, summary.json, fig_*.png, tb/).
The robot model files are not touched (payload and bars are added in memory).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cg_headon", REPO / "scripts/cg_headon_sweep.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)  # set_payload, pin_commands, _h_at_prob, TASK, CKPT, DT

DT = H.DT
FALL_DEG, ONSET_DEG = 70.0, 30.0
ACC = 3.0  # m/s^2 forward ramp (the deploy wrapper's rise)
YAW_RAMP = 3.0  # rad/s^2 for the ramped half
BARS_X = (4.0, 8.0, 13.0, 19.0, 26.0, 34.0, 43.0, 53.0, 64.0, 76.0, 89.0)
A_BANDS = ((0.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0), (6.0, 8.5))
T_TURN1, T_TURN2, T_STRAIGHT, T_END_TURN = 4.5, 6.5, 8.5, 10.0
T_END_OBST = 15.0


# ----------------------------------------------------------------------------- simulation
def build(mode: str, num_envs: int, device: str, bar_h: float):
    import mujoco
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(H.TASK, play=False)
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.episode_length_s = 60.0
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "nonfinite_obs")}
    cfg.curriculum = {}
    for k in ("push_impulse", "foot_friction", "encoder_bias"):
        cfg.events.pop(k, None)
    ev = cfg.events.get("base_inertia")
    if ev is not None:
        for p in ("alpha_range", "t1_range", "t2_range", "t3_range"):
            if p in ev.params:
                ev.params[p] = (0.0, 0.0)
        if getattr(ev, "mode", None) == "interval":
            ev.interval_range_s = (1e6, 1e6)
    if mode == "obstacle":
        # every env in its own world at the same origin, facing +x, so the bars are in front of all of them
        cfg.scene.env_spacing = 0.0
        cfg.scene.terrain.env_spacing = 0.0
        rb = cfg.events["reset_base"]
        rb.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.01, 0.03), "yaw": (0.0, 0.0)}

        def add_bars(spec):
            for x in BARS_X:
                spec.worldbody.add_geom(name=f"bar_{x:g}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                        size=[0.05, 15.0, bar_h / 2], pos=[x, 0.0, bar_h / 2],
                                        contype=1, conaffinity=1, rgba=[0.8, 0.3, 0.2, 1.0])
        cfg.scene.spec_fn = add_bars
    agent = load_rl_cfg(H.TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(H.TASK)(env, asdict(agent), device=device)
    runner.load(str(H.CKPT), load_cfg={"actor": True}, strict=False, map_location=device)
    return env, runner.get_inference_policy(device=device)


def run_batch(env, policy, mode: str, seed: int, a):
    import torch

    uw = env.unwrapped
    dev, n = uw.device, uw.num_envs
    g = torch.Generator(device="cpu").manual_seed(seed)
    rnd = lambda lo, hi: (lo + (hi - lo) * torch.rand(n, generator=g)).to(dev)  # noqa: E731
    v_cmd = rnd(a.vmin, a.vmax)
    kg = rnd(0.0, a.kg_max)
    z = rnd(a.z_lo, a.z_hi)
    a_dem = rnd(0.5, 8.0)
    wz = torch.clamp(a_dem / v_cmd.clamp(min=0.5), 0.1, 3.0)
    sgn = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).to(dev)
    instant = (torch.arange(n) % 2 == 0).to(dev)

    twist, pose = H.pin_commands(uw)
    robot = uw.scene["robot"]
    root = int(robot.indexing.root_body_id)
    uw.reset()
    H.set_payload(uw, kg, z)
    twist.vel_command_b[:] = 0.0
    if pose is not None:
        pose.pose_command_b[:] = 0.0
    if hasattr(policy, "reset"):
        try:
            policy.reset(torch.ones(n, dtype=torch.bool, device=dev))
        except TypeError:
            policy.reset()

    T = int(round((T_END_TURN if mode == "turn" else T_END_OBST) / DT))
    i0 = int(round(0.5 / DT))
    keys = ("H", "VX", "WZ", "PIT", "ROL", "CMDX", "CMDW", "X", "Y")
    R = {k: torch.zeros(T, n, device=dev) for k in keys}
    cmd_x = torch.zeros(n, device=dev)
    cmd_w = torch.zeros(n, device=dev)
    for t in range(T):
        tt = t * DT
        cmd_x = torch.where(torch.full_like(v_cmd, t) < i0, torch.zeros_like(v_cmd),
                            torch.minimum(v_cmd, (t - i0 + 1) * DT * ACC * torch.ones_like(v_cmd)))
        if mode == "turn":
            if tt < T_TURN1 or tt >= T_STRAIGHT:
                tgt_w = torch.zeros_like(wz)
            elif tt < T_TURN2:
                tgt_w = sgn * wz
            else:
                tgt_w = -sgn * wz
            stepped = cmd_w + torch.clamp(tgt_w - cmd_w, -YAW_RAMP * DT, YAW_RAMP * DT)
            cmd_w = torch.where(instant, tgt_w, stepped)
        twist.vel_command_b[:, 0] = cmd_x
        twist.vel_command_b[:, 1] = 0.0
        twist.vel_command_b[:, 2] = cmd_w
        if pose is not None:
            pose.pose_command_b[:] = 0.0
        obs = env.get_observations()
        env.step(policy(obs))
        gb = robot.data.projected_gravity_b
        R["H"][t] = uw.sim.data.subtree_com[:, root, 2]
        R["VX"][t] = robot.data.root_link_lin_vel_b[:, 0]
        R["WZ"][t] = robot.data.root_link_ang_vel_b[:, 2]
        R["PIT"][t] = torch.rad2deg(torch.atan2(gb[:, 0], -gb[:, 2]))
        R["ROL"][t] = torch.rad2deg(torch.atan2(-gb[:, 1], -gb[:, 2]))
        R["CMDX"][t] = cmd_x
        R["CMDW"][t] = cmd_w
        pos = robot.data.root_link_pos_w - uw.scene.env_origins
        R["X"][t] = pos[:, 0]
        R["Y"][t] = pos[:, 1]
    return dict(R, v_cmd=v_cmd, kg=kg, z=z, a_dem=a_dem, wz=wz, sgn=sgn, instant=instant)


def _fall_index(d):
    import torch

    T = d["H"].shape[0]
    tilt = torch.maximum(d["PIT"].abs(), d["ROL"].abs())
    fell = (tilt >= FALL_DEG).any(0)
    fall_t = torch.where(fell, (tilt >= FALL_DEG).float().argmax(0), torch.full_like(fell, T, dtype=torch.long))
    onset_t = torch.where((tilt >= ONSET_DEG).any(0), (tilt >= ONSET_DEG).float().argmax(0),
                          torch.full_like(fell, T, dtype=torch.long))
    return fell, fall_t, onset_t


def summarise_turn(d, b: int) -> list[dict]:
    import torch

    fell, fall_t, onset_t = _fall_index(d)
    i1, i2, i3 = (int(round(x / DT)) for x in (T_TURN1, T_TURN2, T_STRAIGHT))
    Hc, VX, WZ = d["H"].cpu(), d["VX"].cpu(), d["WZ"].cpu()
    PIT, ROL = d["PIT"].cpu(), d["ROL"].cpu()
    rows = []
    for e in range(Hc.shape[1]):
        f = bool(fell[e])
        on = int(onset_t[e])
        end = int(fall_t[e]) if f else Hc.shape[0]
        phase = "" if not f else ("before_turn" if on < i1 else ("turn" if on < i2 else ("switch" if on < i3 else "after")))
        h_cr = float(Hc[i1 - 50:i1, e].mean())
        v_cr = float(VX[i1 - 50:i1, e].mean())
        lo, hi = i1, max(i1 + 1, min(end, i3))
        a_ach = float((VX[lo:hi, e] * WZ[lo:hi, e]).abs().mean())
        h_pre = float(Hc[max(0, on - 30):max(1, on - 5), e].mean()) if f else float(Hc[i1:i3, e].mean())
        rows.append(dict(
            batch=b, env=e, yaw_cmd="step" if bool(d["instant"][e]) else "ramp",
            v_cmd=round(float(d["v_cmd"][e]), 3), wz_cmd=round(float(d["wz"][e]), 3),
            a_cmd=round(float(d["wz"][e]) * max(v_cr, 0.0), 3), a_ach=round(a_ach, 3),
            payload_kg=round(float(d["kg"][e]), 2), payload_z=round(float(d["z"][e]), 3),
            h=round(h_cr, 4), v=round(v_cr, 3), h_pre=round(h_pre, 4),
            fell=int(f), phase=phase, t_onset=round(on * DT, 2) if f else "",
            fall_axis=("" if not f else ("roll" if float(ROL[on, e].abs()) > float(PIT[on, e].abs()) else "pitch")),
            roll_max=round(float(ROL[:end, e].abs().max()), 1), pitch_max=round(float(PIT[:end, e].abs().max()), 1),
        ))
    return rows


def summarise_obstacle(d, b: int) -> list[dict]:
    fell, fall_t, onset_t = _fall_index(d)
    Hc, VX, X, Y = d["H"].cpu(), d["VX"].cpu(), d["X"].cpu(), d["Y"].cpu()
    PIT, ROL = d["PIT"].cpu(), d["ROL"].cpu()
    T = Hc.shape[0]
    rows = []
    for e in range(Hc.shape[1]):
        f = bool(fell[e])
        end = int(fall_t[e]) if f else T
        on = int(onset_t[e])
        x = X[:, e]
        for k, bx in enumerate(BARS_X):
            reach = (x >= bx - 0.45).nonzero()
            if len(reach) == 0:
                break
            t0 = int(reach[0])
            if t0 >= end:
                break
            this_fell = f and (t0 <= on <= t0 + 100)  # tipped within 2 s of reaching this bar
            if abs(float(Y[t0, e])) > 14.0:  # drifted past the end of the bar: not a crossing
                if this_fell:
                    break
                continue
            rows.append(dict(
                batch=b, env=e, bar=k, bar_x=bx, v_cmd=round(float(d["v_cmd"][e]), 3),
                payload_kg=round(float(d["kg"][e]), 2), payload_z=round(float(d["z"][e]), 3),
                h=round(float(Hc[max(0, t0 - 15):t0 + 1, e].mean()), 4),
                v=round(float(VX[max(0, t0 - 15):t0 + 1, e].mean()), 3),
                y_at_bar=round(float(Y[t0, e]), 2), fell=int(this_fell),
                fall_axis=("" if not this_fell else ("roll" if float(ROL[on, e].abs()) > float(PIT[on, e].abs()) else "pitch")),
                pitch_max=round(float(PIT[t0:min(end, t0 + 100), e].abs().max()), 1),
            ))
            if this_fell:
                break
    return rows


# ----------------------------------------------------------------------------- analysis
def _curve(v, h, y, edges):
    import numpy as np

    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v >= lo) & (v < hi)
        f, s = m & (y > 0), m & (y == 0)
        h50, h10 = H._h_at_prob(h[m], y[m].astype(float)) if m.any() else (None, None)
        out.append(dict(v_lo=round(lo, 3), v_hi=round(hi, 3), n_fell=int(f.sum()), n_ok=int(s.sum()),
                        fall_rate=round(float(f.sum() / max(1, m.sum())), 4),
                        h_min_fell=round(float(h[f].min()), 4) if f.any() else None,
                        h_max_ok=round(float(h[s].max()), 4) if s.any() else None, h_fall50=h50, h_fall10=h10))
    return out


def plot(out: Path, bin_w: float = 0.5) -> None:
    import numpy as np

    cfgj = json.loads((out / "config.json").read_text())
    mode = cfgj["mode"]
    rows = list(csv.DictReader((out / "runs.csv").open()))
    if not rows:
        return
    num = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])  # noqa: E731
    v, h, y = num("v"), num("h"), num("fell")
    edges = np.arange(0.0, 8.0 + bin_w, bin_w)
    panels = []
    if mode == "turn":
        ph = np.array([r["phase"] for r in rows])
        keep = ph != "before_turn"  # a fall before the turn started is not a turning fall
        a_ = num("a_cmd")
        ycmd = np.array([r["yaw_cmd"] for r in rows])
        for st in ("step", "ramp"):
            for lo, hi in A_BANDS:
                sel = keep & (ycmd == st) & (a_ >= lo) & (a_ < hi)
                panels.append((f"{st}_a{lo:g}-{hi:g}", f"turn {st}, lateral accel {lo:g}-{hi:g} m/s^2", sel))
    else:
        panels.append(("bar", f"10 cm bar ({cfgj.get('bar_h', 0.1):.2f} m) at speed", np.ones(len(rows), bool)))
    summary = {"mode": mode, "records": len(rows), "fell": int(y.sum()), "curves": {}}
    if mode == "turn":
        summary["fell_by_phase"] = {p: int((ph == p).sum()) for p in ("before_turn", "turn", "switch", "after")}
        summary["fall_axis"] = {k: sum(1 for r in rows if r["fall_axis"] == k) for k in ("roll", "pitch")}
    for key, _, sel in panels:
        cur = _curve(v[sel], h[sel], y[sel], edges)
        summary["curves"][key] = cur
        with (out / f"curve_{key}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cur[0].keys()))
            w.writeheader()
            w.writerows(cur)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    cols = 5 if mode == "turn" else 1
    nr = 2 if mode == "turn" else 1
    fig, axes = plt.subplots(nr, cols, figsize=(5.2 * cols, 4.8 * nr), sharex=True, sharey=True, squeeze=False)
    for ax, (key, title, sel) in zip(axes.flat, panels):
        ok, fl = sel & (y == 0), sel & (y > 0)
        ax.scatter(v[ok], h[ok], s=2, c="tab:blue", alpha=0.15, label=f"ok ({ok.sum()})")
        ax.scatter(v[fl], h[fl], s=3, c="tab:red", alpha=0.4, label=f"fell ({fl.sum()})")
        cur = summary["curves"][key]
        vc = [(c["v_lo"] + c["v_hi"]) / 2 for c in cur]
        nan = lambda x: np.nan if x is None else x  # noqa: E731
        ax.plot(vc, [nan(c["h_min_fell"]) for c in cur], "k-", lw=1.5, label="lowest CG that fell")
        ax.plot(vc, [nan(c["h_fall50"]) for c in cur], "m-o", ms=3, lw=2, label="50 % fall chance")
        ax.plot(vc, [nan(c["h_fall10"]) for c in cur], "-o", color="orange", ms=3, lw=2, label="10 % fall chance")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("forward speed before the turn / at the bar (m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("whole-robot CG height (m)")
    fig.tight_layout()
    fig.savefig(out / "fig_v_vs_cg.png", dpi=120)
    plt.close(fig)


def band_from_runs(turn_csv: Path, obst_csv: Path, a_cap: float = 3.0, v_edges=None) -> dict:
    """The CG band (plan 5.1): per 0.5 m/s bin, logistic fit of P(fall | CG height) for turning
    (instant turn commands, lateral accel <= a_cap, falls after the turn command) and for bar
    crossings; h_safe = min of the 10 % heights, h_limit = min of the 50 % heights; bins with no
    usable fit (no falls) take the low-speed cap; then non-increasing in v, h_limit >= h_safe + 1 cm.
    Returns {"v", "h_safe", "h_limit", "n_turn", "n_obst", "measured_safe"} (measured_safe: None
    where the bin had no fit)."""
    import numpy as np

    def load(path):
        rows = list(csv.DictReader(open(path)))
        num = lambda k: np.array([float(r[k]) if r.get(k, "") != "" else np.nan for r in rows])  # noqa: E731
        return rows, num

    rt, nt = load(turn_csv)
    ro, no = load(obst_csv)
    tv, th, ty, ta = nt("v"), nt("h"), nt("fell"), nt("a_cmd")
    tk = (np.array([r["phase"] for r in rt]) != "before_turn") & (np.array([r["yaw_cmd"] for r in rt]) == "step") \
        & (ta <= a_cap)
    ov, oh, oy = no("v"), no("h"), no("fell")
    edges = np.array(v_edges) if v_edges is not None else np.arange(0.5, 7.01, 0.5)
    mids, s10, s50, nT, nO = [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        vals10, vals50 = [], []
        st = tk & (tv >= lo) & (tv < hi)
        so = (ov >= lo) & (ov < hi)
        for v_, h_, y_, m_ in ((tv, th, ty, st), (ov, oh, oy, so)):
            p50, p10 = H._h_at_prob(h_[m_], y_[m_].astype(float))
            if p10 is not None:
                vals10.append(p10)
            if p50 is not None:
                vals50.append(p50)
        mids.append((lo + hi) / 2)
        s10.append(min(vals10) if vals10 else None)
        s50.append(min(vals50) if vals50 else None)
        nT.append(int(st.sum()))
        nO.append(int(so.sum()))

    def iso(y, cap):
        y = [cap if v is None else v for v in y]
        vals = [[v, 1] for v in y]
        i = 0
        while i < len(vals) - 1:
            if vals[i][0] < vals[i + 1][0]:
                a_, b_ = vals[i], vals[i + 1]
                w = a_[1] + b_[1]
                vals[i] = [(a_[0] * a_[1] + b_[0] * b_[1]) / w, w]
                del vals[i + 1]
                i = max(i - 1, 0)
            else:
                i += 1
        out = []
        for v, w in vals:
            out += [v] * w
        return out

    hs = iso(s10, 0.52)
    hl = [max(x, y + 0.01) for x, y in zip(iso(s50, 0.56), hs)]
    return {"v": [round(x, 3) for x in mids], "h_safe": [round(x, 4) for x in hs], "h_limit": [round(x, 4) for x in hl],
            "n_turn": nT, "n_obst": nO, "measured_safe": s10}


# ----------------------------------------------------------------------------- TensorBoard
TB_TAGS = (("CG/height_m", "H"), ("Speed/forward_mps", "VX"), ("Speed/command_mps", "CMDX"),
           ("Yaw/rate_radps", "WZ"), ("Yaw/command_radps", "CMDW"), ("Tilt/pitch_deg", "PIT"),
           ("Tilt/roll_deg", "ROL"), ("Pos/x_m", "X"))


def _tb_examples(tb: Path, b: int, d: dict, rows: list[dict], mode: str) -> None:
    from torch.utils.tensorboard import SummaryWriter

    by_env: dict[int, dict] = {}
    for r in rows:  # obstacle: one row per bar; keep the last (fell, or the furthest bar)
        by_env[r["env"]] = r
    per = list(by_env.values())
    picks = []
    for lo, hi in ((0.5, 3.0), (3.0, 5.0), (5.0, 8.1)):
        cand = [r for r in per if lo <= r["v_cmd"] < hi]
        fl = [r for r in cand if r["fell"]]
        ok = [r for r in cand if not r["fell"]]
        for pool in (fl, ok):
            if pool:
                picks.append(pool[(b * 7) % len(pool)])
    for r in picks:
        e = r["env"]
        tag = "FELL" if r["fell"] else "ok"
        extra = f"_a{r['a_cmd']:.1f}" if mode == "turn" else f"_bar{r['bar']}"
        name = f"b{b:02d}_v{r['v_cmd']:04.1f}{extra}_cg{r['h']:.2f}_{tag}"
        w = SummaryWriter(str(tb / name))
        series = {k: d[k][:, e].float().cpu().numpy() for _, k in TB_TAGS}
        for t in range(len(series["H"])):
            for tg, k in TB_TAGS:
                w.add_scalar(tg, float(series[k][t]), int(round(t * DT * 1000)))
        w.close()


def cmd_run(a) -> int:
    import torch
    from torch.utils.tensorboard import SummaryWriter

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(a.out or REPO / f"analysis/cg_{a.mode}") / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | {"task": H.TASK, "ckpt": str(H.CKPT), "stamp": stamp},
                                                indent=1, default=str))
    env, policy = build(a.mode, a.num_envs, a.device, a.bar_h)
    tb = out / "tb"
    tb_sum = SummaryWriter(str(tb / "summary"))
    writer = None
    t0 = time.time()
    with (out / "runs.csv").open("w", newline="") as fh:
        for b in range(a.batches):
            with torch.inference_mode():
                d = run_batch(env, policy, a.mode, a.seed + b, a)
            rows = summarise_turn(d, b) if a.mode == "turn" else summarise_obstacle(d, b)
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            try:
                _tb_examples(tb, b, d, rows, a.mode)
                tb_sum.add_scalar("Sweep/fall_rate", sum(r["fell"] for r in rows) / max(1, len(rows)), b + 1)
                tb_sum.add_scalar("Sweep/records", (b + 1) * len(rows), b + 1)
                plot(out)
                import matplotlib.image as mpimg
                tb_sum.add_image("Curve/v_vs_cg", mpimg.imread(str(out / "fig_v_vs_cg.png"))[..., :3], b + 1,
                                 dataformats="HWC")
                tb_sum.flush()
            except Exception as ex:  # noqa: BLE001
                print(f"[cg-{a.mode}] tensorboard write failed: {ex}", flush=True)
            print(f"[cg-{a.mode}] batch {b + 1}/{a.batches}: {len(rows)} records, "
                  f"{sum(r['fell'] for r in rows)} fell, {time.time() - t0:.0f}s", flush=True)
    plot(out)
    tb_sum.close()
    print(f"[cg-{a.mode}] done: {out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=("turn", "obstacle"), required=True)
    r.add_argument("--batches", type=int, default=20)
    r.add_argument("--num-envs", type=int, default=4608)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--vmin", type=float, default=0.5)
    r.add_argument("--vmax", type=float, default=8.0)
    r.add_argument("--kg-max", type=float, default=15.0)
    r.add_argument("--z-lo", type=float, default=-0.25)
    r.add_argument("--z-hi", type=float, default=0.60)
    r.add_argument("--bar-h", type=float, default=0.10)
    r.add_argument("--out", default=None)
    r.add_argument("--ckpt", default=None, help="checkpoint (default models/final_weights.pt)")
    r.add_argument("--task", default=None, help="task id of that checkpoint (default the Skate10P task)")
    p = sub.add_parser("plot")
    p.add_argument("dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "run":
        if a.ckpt:
            H.CKPT = Path(a.ckpt).resolve()
        if a.task:
            H.TASK = a.task
        return cmd_run(a)
    plot(a.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
