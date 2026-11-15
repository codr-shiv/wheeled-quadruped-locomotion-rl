#!/usr/bin/env python3
"""Head-on CG-height limit of the best policy: forward speed v vs CG height, on the GPU.

Every env is one simulation. The payload is a point mass on the trunk with a random
mass and height, so each run has its own whole-robot CG height (MuJoCo ``subtree_com``
of the base: trunk + legs + payload). Each run:

    0.0-0.5 s   stand (command 0) with the payload on
    0.5-7.0 s   forward command v_cmd, head-on (no turn). Half of the envs get it as an
                instant step (xTerra's evaluator), half ramped at 3 m/s^2 (our deploy wrapper)
    7.0-11.0 s  stop: command back to 0, instantly for the step half, at -ax_down (default 3 m/s^2) for the ramp half

A fall is 70 deg of tilt (problem statement). For every run the script records the
CG height and forward speed in the window just before the robot started to go over
(tilt passing 30 deg) for falls while going forward; for falls while stopping and for
survivors, the cruise values in the last 1 s before the stop command. Then, per phase and
speed bin, the LOWEST CG height that still fell, and the HIGHEST CG height that survived.

    python scripts/cg_headon_sweep.py run  [--batches 10] [--num-envs 4096]
    python scripts/cg_headon_sweep.py plot analysis/cg_headon/<stamp>
    tensorboard --logdir analysis/cg_headon/<stamp>/tb --bind_all      # live while it runs

TensorBoard (``<stamp>/tb``, x axis = time in ms from the start of each run):
  one TB run per example sim, named b<round>_<step|ramp>_v<command>_cg<standing CG>_<ok|FELL_phase>
  (about 8 per round, slow / medium / fast / very fast, instant and ramped):
    CG/height_m          whole-robot CG height above the ground vs time
    Speed/forward_mps    forward speed vs time;  Speed/command_mps  the command it was given
    Tilt/pitch_deg, Tilt/roll_deg
  mean_<start>_<ok|fell>: the same, averaged over every sim of that kind so far (written at the end)
  summary: Curve/v_vs_cg image (the speed-vs-CG figure, redrawn after every round),
           Sweep/fall_rate_step, Sweep/fall_rate_ramp, Sweep/runs (step = round)

Policy: models/final_weights.pt (11,400), raw (no deploy clamps), task ...-TwoFold-Skate10P.
The robot model files are not touched: the payload is written into the per-env copy of
the trunk's inertial fields in memory (pseudo-inertia sum, exact) and set_const recomputed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P"
CKPT = REPO / "models/final_weights.pt"
DT = 0.02
T_STAND, T_CMD, T_STOP = 0.5, 7.0, 11.0
FALL_DEG, ONSET_DEG = 70.0, 30.0
RAMP = 3.0  # m/s^2, the deploy wrapper's rise


# ----------------------------------------------------------------------------- simulation
def build(num_envs: int, device: str):
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(TASK, play=False)
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.episode_length_s = 60.0
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "nonfinite_obs")}
    cfg.curriculum = {}
    for k in ("push_impulse", "foot_friction", "encoder_bias"):
        cfg.events.pop(k, None)
    ev = cfg.events.get("base_inertia")
    if ev is not None:  # keep the event (it makes the inertial fields per-env), with no randomisation
        for p in ("alpha_range", "t1_range", "t2_range", "t3_range"):
            if p in ev.params:
                ev.params[p] = (0.0, 0.0)
        # it is an INTERVAL event in training (payload re-drawn mid-episode): never fire it here,
        # or it puts the nominal trunk back over the payload written by set_payload()
        if getattr(ev, "mode", None) == "interval":
            ev.interval_range_s = (1e6, 1e6)
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(agent), device=device)
    runner.load(str(CKPT), load_cfg={"actor": True}, strict=False, map_location=device)
    policy = runner.get_inference_policy(device=device)
    return env, policy, runner


def pin_commands(uw):
    """Stop the training command generators: the script writes the commands itself."""
    twist = uw.command_manager.get_term("twist")
    twist._update_command = lambda: None
    twist._resample_command = lambda env_ids: None
    pose = None
    try:
        pose = uw.command_manager.get_term("base_pose")
        pose._update_command = lambda: None
        pose._resample_command = lambda env_ids: None
    except Exception:  # noqa: BLE001
        pass
    return twist, pose


def set_payload(uw, kg, z):
    """Point mass ``kg`` at (0, 0, z) in the trunk frame, added to the trunk's pseudo-inertia (exact)."""
    import torch
    from mjlab.envs.mdp.dr.body import _decompose_pseudo_inertia_J, _reconstruct_pseudo_inertia_J
    from mjlab.managers.event_manager import RecomputeLevel

    robot = uw.scene["robot"]
    row = int(robot.indexing.root_body_id)
    sim = uw.sim
    n = uw.num_envs
    m0 = sim.get_default_field("body_mass")[row].expand(n).reshape(n, 1)
    p0 = sim.get_default_field("body_ipos")[row].expand(n, 3).reshape(n, 1, 3)
    i0 = sim.get_default_field("body_inertia")[row].expand(n, 3).reshape(n, 1, 3)
    q0 = sim.get_default_field("body_iquat")[row].expand(n, 4).reshape(n, 1, 4)
    J = _reconstruct_pseudo_inertia_J(m0, p0, i0, q0)  # (n, 1, 4, 4)
    p = torch.zeros(n, 4, device=uw.device)
    p[:, 2] = z
    p[:, 3] = 1.0
    # a 10 cm cube of that mass rather than a point, so the trunk inertia stays well conditioned
    s = (0.1 ** 2) / 12.0
    Jp = kg.view(n, 1, 1) * (p.unsqueeze(2) * p.unsqueeze(1))
    Jp[:, 0, 0] += kg * s
    Jp[:, 1, 1] += kg * s
    Jp[:, 2, 2] += kg * s
    mass, ipos, inertia, iquat = _decompose_pseudo_inertia_J(J + Jp.unsqueeze(1))
    sim.model.body_mass[:, row] = mass[:, 0]
    sim.model.body_ipos[:, row] = ipos[:, 0]
    sim.model.body_inertia[:, row] = inertia[:, 0]
    sim.model.body_iquat[:, row] = iquat[:, 0]
    sim.recompute_constants(RecomputeLevel.set_const)


def run_batch(env, policy, b: int, rng_seed: int, vmin: float, vmax: float, kg_max: float, z_lo: float, z_hi: float,
              ax_down: float = RAMP):
    import torch

    uw = env.unwrapped
    dev = uw.device
    n = uw.num_envs
    g = torch.Generator(device="cpu").manual_seed(rng_seed)
    v_cmd = (vmin + (vmax - vmin) * torch.rand(n, generator=g)).to(dev)
    kg = (kg_max * torch.rand(n, generator=g)).to(dev)
    z = (z_lo + (z_hi - z_lo) * torch.rand(n, generator=g)).to(dev)
    step_start = (torch.arange(n) % 2 == 0).to(dev)  # even envs: instant step, odd: 3 m/s^2 ramp

    twist, pose = pin_commands(uw)
    robot = uw.scene["robot"]
    root = int(robot.indexing.root_body_id)

    uw.reset()
    set_payload(uw, kg, z)
    twist.vel_command_b[:] = 0.0
    if pose is not None:
        pose.pose_command_b[:] = 0.0
    obs = env.get_observations()
    if hasattr(policy, "reset"):
        try:
            policy.reset(torch.ones(n, dtype=torch.bool, device=dev))
        except TypeError:
            policy.reset()

    T = int(round(T_STOP / DT))
    i_cmd, i_stop = int(round(T_STAND / DT)), int(round(T_CMD / DT))
    H = torch.zeros(T, n, device=dev)
    VX = torch.zeros(T, n, device=dev)
    PIT = torch.zeros(T, n, device=dev)
    ROL = torch.zeros(T, n, device=dev)
    CMD = torch.zeros(T, n, device=dev)
    cmd = torch.zeros(n, device=dev)
    with torch.inference_mode():
        for t in range(T):
            if t < i_cmd:
                cmd = torch.zeros_like(v_cmd)
            elif t < i_stop:
                ramped = torch.minimum(v_cmd, (t - i_cmd + 1) * DT * RAMP * torch.ones_like(v_cmd))
                cmd = torch.where(step_start, v_cmd, ramped)
            else:
                cmd = torch.where(step_start, torch.zeros_like(v_cmd), (cmd - DT * ax_down).clamp(min=0.0))
            twist.vel_command_b[:, 0] = cmd
            CMD[t] = cmd
            twist.vel_command_b[:, 1:] = 0.0
            if pose is not None:
                pose.pose_command_b[:] = 0.0
            obs = env.get_observations()
            act = policy(obs)
            env.step(act)
            gb = robot.data.projected_gravity_b
            H[t] = uw.sim.data.subtree_com[:, root, 2]
            VX[t] = robot.data.root_link_lin_vel_b[:, 0]  # forward speed along the heading
            PIT[t] = torch.rad2deg(torch.atan2(gb[:, 0], -gb[:, 2]))
            ROL[t] = torch.rad2deg(torch.atan2(-gb[:, 1], -gb[:, 2]))
    return dict(v_cmd=v_cmd, kg=kg, z=z, step_start=step_start, H=H, VX=VX, PIT=PIT, ROL=ROL, CMD=CMD,
                i_cmd=i_cmd, i_stop=i_stop)


def summarise(d: dict, batch: int) -> list[dict]:
    import torch

    H, VX, PIT, ROL = d["H"], d["VX"], d["PIT"], d["ROL"]
    T, n = H.shape
    tilt = torch.maximum(PIT.abs(), ROL.abs())  # per-axis tilt; a fall is 70 deg on either axis
    fell_t = torch.where((tilt >= FALL_DEG).any(0), (tilt >= FALL_DEG).float().argmax(0), torch.full((n,), T, device=H.device))
    onset_t = torch.where((tilt >= ONSET_DEG).any(0), (tilt >= ONSET_DEG).float().argmax(0), torch.full((n,), T, device=H.device))
    fell = fell_t < T
    i_cmd, i_stop = d["i_cmd"], d["i_stop"]
    rows = []
    Hc, VXc = H.cpu(), VX.cpu()
    for e in range(n):
        f = bool(fell[e])
        on = int(onset_t[e])
        end = int(fell_t[e]) if f else T
        phase = "" if not f else ("stand" if on < i_cmd else ("forward" if on < i_stop else "stop"))
        if phase in ("forward", "stand"):
            a, b = max(0, on - 30), max(1, on - 5)  # 0.6 s .. 0.1 s before tilt passed 30 deg
        else:
            a, b = i_stop - 50, i_stop  # last 1 s before the stop command (cruise)
        h_win = float(Hc[a:b, e].mean())
        v_win = float(VXc[a:b, e].mean())
        rows.append(dict(
            batch=batch, env=e, start="step" if bool(d["step_start"][e]) else "ramp",
            v_cmd=round(float(d["v_cmd"][e]), 4), payload_kg=round(float(d["kg"][e]), 3),
            payload_z=round(float(d["z"][e]), 4), h_stand=round(float(Hc[i_cmd - 10:i_cmd, e].mean()), 4),
            fell=int(f), phase=phase, t_onset=round(on * DT, 3) if f else "", t_fall=round(end * DT, 3) if f else "",
            h=round(h_win, 4), v=round(v_win, 4), v_max=round(float(VXc[:end, e].max()), 4),
            h_min=round(float(Hc[i_cmd:end, e].min()), 4) if end > i_cmd else round(float(Hc[:end, e].min()), 4),
            pitch_max=round(float(PIT[:end, e].abs().max()), 2), roll_max=round(float(ROL[:end, e].abs().max()), 2),
            fall_axis=("" if not f else ("pitch" if float(PIT[on, e].abs()) >= float(ROL[on, e].abs()) else "roll")),
        ))
    return rows


TB_TAGS = (("CG/height_m", "H"), ("Speed/forward_mps", "VX"), ("Speed/command_mps", "CMD"),
           ("Tilt/pitch_deg", "PIT"), ("Tilt/roll_deg", "ROL"))
V_BINS = ((0.5, 3.0), (3.0, 5.0), (5.0, 7.0), (7.0, 10.01))


def _tb_examples(tb: Path, b: int, d: dict, rows: list[dict]) -> None:
    """Write ~8 example sims of this round as separate TensorBoard runs (time series vs ms)."""
    from torch.utils.tensorboard import SummaryWriter

    picks = []
    for lo, hi in V_BINS:
        for st in ("step", "ramp"):
            cand = [r for r in rows if r["start"] == st and lo <= r["v_cmd"] < hi]
            fell = [r for r in cand if r["fell"]]
            ok = [r for r in cand if not r["fell"]]
            # instant commands: show a fall when there is one; ramped: show a survivor (falls are rare)
            pool = (fell or ok) if st == "step" else (ok or fell)
            if pool:
                picks.append(pool[(b * 7) % len(pool)])
    fwd = [r for r in rows if r["phase"] == "forward"]
    if fwd:
        picks.append(fwd[b % len(fwd)])
    for r in picks:
        e = r["env"]
        tag = "ok" if not r["fell"] else f"FELL_{r['phase']}"
        name = f"b{b:02d}_{r['start']}_v{r['v_cmd']:04.1f}_cg{r['h_stand']:.2f}_{tag}"
        w = SummaryWriter(str(tb / name))
        series = {k: d[k][:, e].float().cpu().numpy() for _, k in TB_TAGS}
        for t in range(len(series["H"])):
            for tg, k in TB_TAGS:
                w.add_scalar(tg, float(series[k][t]), int(round(t * DT * 1000)))
        w.close()


def _tb_means(tb: Path, sums: dict) -> None:
    from torch.utils.tensorboard import SummaryWriter

    for key, (cnt, acc) in sums.items():
        if cnt == 0:
            continue
        w = SummaryWriter(str(tb / f"mean_{key}"))
        for t in range(acc["H"].shape[0]):
            for tg, k in TB_TAGS:
                w.add_scalar(tg, float(acc[k][t] / cnt), int(round(t * DT * 1000)))
        w.close()


def cmd_run(a) -> int:
    import numpy as np
    import torch

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(a.out) / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | {"task": TASK, "ckpt": str(CKPT), "stamp": stamp}, indent=1, default=str))
    env, policy, _ = build(a.num_envs, a.device)
    path = out / "runs.csv"
    writer = None
    tb = out / "tb"
    from torch.utils.tensorboard import SummaryWriter
    tb_sum = SummaryWriter(str(tb / "summary"))
    sums: dict = {}
    t0 = time.time()
    with path.open("w", newline="") as fh:
        for b in range(a.batches):
            with torch.inference_mode():  # reset, payload and stepping all in one mode (tensors are reused)
                d = run_batch(env, policy, b, a.seed + b, a.vmin, a.vmax, a.kg_max, a.z_lo, a.z_hi, a.ax_down)
            rows = summarise(d, b)
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            if a.traces:
                np.savez_compressed(out / f"traces_b{b:02d}.npz", **{k: d[k].cpu().numpy().astype(np.float16)
                                                                   for k in ("H", "VX", "PIT", "ROL")})
            try:
                _tb_examples(tb, b, d, rows)
                fl = torch.tensor([r["fell"] for r in rows], dtype=torch.bool, device=d["H"].device)
                for st, sel in (("step", d["step_start"]), ("ramp", ~d["step_start"])):
                    tb_sum.add_scalar(f"Sweep/fall_rate_{st}", float((fl & sel).sum() / sel.sum().clamp(min=1)), b + 1)
                    for oc, m_ in (("ok", ~fl), ("fell", fl)):
                        m_ = m_ & sel
                        c, acc = sums.setdefault(f"{st}_{oc}", (0, {k: np.zeros(d["H"].shape[0]) for _, k in TB_TAGS}))
                        for _, k in TB_TAGS:
                            acc[k] += d[k][:, m_].sum(1).float().cpu().numpy()
                        sums[f"{st}_{oc}"] = (c + int(m_.sum()), acc)
                tb_sum.add_scalar("Sweep/runs", (b + 1) * len(rows), b + 1)
                plot(out)
                import matplotlib.image as mpimg
                img = mpimg.imread(str(out / "fig_v_vs_cg.png"))[..., :3]
                tb_sum.add_image("Curve/v_vs_cg", img, b + 1, dataformats="HWC")
                tb_sum.flush()
            except Exception as ex:  # noqa: BLE001  (TensorBoard is a view; never stop the sweep for it)
                print(f"[cg-headon] tensorboard write failed: {ex}", flush=True)
            nf = sum(r["fell"] for r in rows)
            print(f"[cg-headon] batch {b + 1}/{a.batches}: {len(rows)} runs, {nf} fell, "
                  f"{time.time() - t0:.0f}s", flush=True)
    print(f"[cg-headon] done: {out}", flush=True)
    plot(out)
    _tb_means(tb, sums)
    tb_sum.close()
    return 0


# ----------------------------------------------------------------------------- analysis
def _h_at_prob(h, y, probs=(0.5, 0.1)):
    """Fit P(fall) = sigmoid(a + b h) in one speed bin (Newton, light L2); CG height where
    P(fall) = p for each p, or None where falls do not rise with the CG (b <= 0) or the
    crossing is outside the heights seen in the bin."""
    import numpy as np

    if len(h) < 30 or y.sum() < 5 or (1 - y).sum() < 5:
        return [None] * len(probs)
    mu, sd = h.mean(), h.std() + 1e-6
    x = (h - mu) / sd
    w = np.zeros(2)
    X = np.stack([np.ones_like(x), x], 1)
    for _ in range(30):
        p_ = 1 / (1 + np.exp(-(X @ w)))
        grad = X.T @ (y - p_) - 1e-3 * w
        hess = -(X.T * (p_ * (1 - p_))) @ X - 1e-3 * np.eye(2)
        w = w - np.linalg.solve(hess, grad)
    if w[1] <= 0.05:
        return [None] * len(probs)
    out = []
    for pr in probs:
        hp = mu + sd * (np.log(pr / (1 - pr)) - w[0]) / w[1]
        out.append(round(float(hp), 4) if h.min() - 0.02 <= hp <= h.max() + 0.02 else None)
    return out


def plot(out: Path, bin_w: float = 0.25) -> None:
    import numpy as np

    rows = list(csv.DictReader((out / "runs.csv").open()))
    if not rows:
        return
    R = {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
         for k in ("v_cmd", "payload_kg", "payload_z", "h_stand", "fell", "h", "v", "v_max")}
    start = np.array([r["start"] for r in rows])
    phase = np.array([r["phase"] for r in rows])
    summary = {"runs": len(rows), "fell": int(R["fell"].sum()),
               "fell_by_phase": {p: int((phase == p).sum()) for p in ("stand", "forward", "stop")}, "curves": {}}
    edges = np.arange(0.0, 10.0 + bin_w, bin_w)
    ok_all = R["fell"] == 0
    panels = [(ph, st) for ph in ("forward", "stop") for st in ("step", "ramp")]
    for ph, st in panels:
        fell = (phase == ph) & (start == st)
        ok = ok_all & (start == st)
        cur = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            f = fell & (R["v"] >= lo) & (R["v"] < hi)
            s_ = ok & (R["v"] >= lo) & (R["v"] < hi)
            cur.append(dict(v_lo=round(lo, 3), v_hi=round(hi, 3), n_fell=int(f.sum()), n_ok=int(s_.sum()),
                            fall_rate=round(float(f.sum() / max(1, f.sum() + s_.sum())), 4),
                            h_min_fell=round(float(R["h"][f].min()), 4) if f.any() else None,
                            h_p10_fell=round(float(np.percentile(R["h"][f], 10)), 4) if f.sum() >= 10 else None,
                            h_max_ok=round(float(R["h"][s_].max()), 4) if s_.any() else None))
            hh = np.concatenate([R["h"][f], R["h"][s_]])
            yy = np.concatenate([np.ones(int(f.sum())), np.zeros(int(s_.sum()))])
            cur[-1]["h_fall50"], cur[-1]["h_fall10"] = _h_at_prob(hh, yy)
        key = f"{ph}_{st}"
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
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), sharey=True, sharex=True)
    for ax, (ph, st) in zip(axes.flat, panels):
        ok = ok_all & (start == st)
        fl = (phase == ph) & (start == st)
        ax.scatter(R["v"][ok], R["h"][ok], s=2, c="tab:blue", alpha=0.2, label=f"survived ({ok.sum()})")
        ax.scatter(R["v"][fl], R["h"][fl], s=4, c="tab:red", alpha=0.5, label=f"fell while {ph} ({fl.sum()})")
        cur = summary["curves"][f"{ph}_{st}"]
        vc = [(c["v_lo"] + c["v_hi"]) / 2 for c in cur]
        ax.plot(vc, [c["h_min_fell"] if c["h_min_fell"] is not None else np.nan for c in cur], "k-", lw=2,
                label="lowest CG that fell")
        ax.plot(vc, [c["h_max_ok"] if c["h_max_ok"] is not None else np.nan for c in cur], "g--", lw=1.5,
                label="highest CG that survived")
        ax.plot(vc, [c["h_fall50"] if c["h_fall50"] is not None else np.nan for c in cur], "m-o", lw=2, ms=3,
                label="50 % fall chance (fit)")
        ax.plot(vc, [c["h_fall10"] if c["h_fall10"] is not None else np.nan for c in cur], "-o", color="orange",
                lw=2, ms=3, label="10 % fall chance (fit)")
        ax.set_title(f"head-on, {st} command, falls while {ph}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("forward speed (m/s): before the fall (forward) / cruise before the stop (stop, survivors)")
    for ax in axes[:, 0]:
        ax.set_ylabel("whole-robot CG height above ground (m)")
    fig.tight_layout()
    fig.savefig(out / "fig_v_vs_cg.png", dpi=130)
    plt.close(fig)
    print(f"[cg-headon] figure {out / 'fig_v_vs_cg.png'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--batches", type=int, default=10)
    r.add_argument("--num-envs", type=int, default=4096)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--vmin", type=float, default=0.5)
    r.add_argument("--vmax", type=float, default=10.0)
    r.add_argument("--kg-max", type=float, default=15.0)
    r.add_argument("--z-lo", type=float, default=-0.25, help="payload height above the trunk origin (m)")
    r.add_argument("--z-hi", type=float, default=0.60)
    r.add_argument("--ax-down", type=float, default=RAMP, help="stop deceleration of the ramp half (m/s^2); the deployed wrapper uses 6")
    r.add_argument("--traces", action="store_true", help="also save every run's 0.02 s traces (fp16)")
    r.add_argument("--out", default=str(REPO / "analysis/cg_headon"))
    p = sub.add_parser("plot")
    p.add_argument("dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "run":
        return cmd_run(a)
    plot(a.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
