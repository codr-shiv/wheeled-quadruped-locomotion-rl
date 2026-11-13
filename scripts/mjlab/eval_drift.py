#!/usr/bin/env python3
"""Straight-line eval: command (vx, 0, 0) from standing, per commanded speed.

Reports, per commanded speed (drift/gait over envs that did not fall):
  vx / v_trk       achieved body-forward speed / speed along the start heading [m/s]
  vy_mean / |vy|   body-frame lateral velocity (signed bias / magnitude) [m/s]
  |yaw_rate|       body yaw rate [rad/s]
  dpsi             heading change from start [deg] (signed mean, |.| mean)
  lat_dev          world lateral displacement off the start heading line [m]
  lat_per_10m      lat_dev normalised per 10 m travelled
  gait             wheel-contact pattern (see ``_gait``)
  falls            first real termination per env, by cause

Works with RampedVelocityCommand (writes the TARGET; the ramp runs as trained)
and with plain velocity commands. ``build_eval_env`` / ``evaluate_speed`` are
reused by ``eval_ckpts_to_tb.py``.

Usage:
  python scripts/mjlab/eval_drift.py <TASK_ID> <checkpoint.pt> [--speeds 0.5,1.0] [--flat]
"""
import argparse
import math
import pathlib
import sys
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # this checkout's xterra_loco

import torch

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def _trunk_mass_kg() -> float:
    """The dhav1w XML's base-body mass (8.079 kg). pseudo_inertia scales THIS
    mass by e^{2 alpha}; env_cfgs' comment assumes 7.312 kg, so training's
    alpha band actually spans -1.1 .. +11.05 kg."""
    import mujoco
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_XML
    return float(mujoco.MjModel.from_xml_path(str(DHAV1W_XML)).body("base").mass[0])


def build_eval_env(task: str, num_envs: int, steps: int, flat: bool, device: str,
                   payload_kg: float | None = None,
                   payload_com: tuple[float, float, float] | None = None):
    """Play-mode env with pushes off and straight-line command lanes. Returns
    (vec_env, runner) -- load weights with ``runner.load``.

    ``payload_kg``: play mode drops training's payload randomization. When set,
    every env carries exactly this extra trunk mass (pseudo-inertia alpha, as in
    training) with the COM offset drawn per env from training's band
    (x/y +-2.5 cm, z -3..+10 cm). ``payload_com``: pin that offset (m, body
    frame x/y/z, the pseudo-inertia t1/t2/t3) on every env instead."""
    env_cfg = load_env_cfg(task, play=True)
    if payload_kg:
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        m0 = _trunk_mass_kg()
        alpha = 0.5 * math.log((m0 + payload_kg) / m0)
        tr = ([(c, c) for c in payload_com] if payload_com is not None
              else [(-0.025, 0.025), (-0.025, 0.025), (-0.03, 0.10)])
        env_cfg.events["eval_payload"] = EventTermCfg(
            func=dr.pseudo_inertia, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                    "alpha_range": (alpha, alpha), "t1_range": tr[0],
                    "t2_range": tr[1], "t3_range": tr[2]})
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, steps * 0.02 + 2.0)
    if flat:
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
    for k in list(env_cfg.events or {}):  # no pushes during a drift measurement
        if "push" in k:
            env_cfg.events.pop(k)
    agent_cfg = load_rl_cfg(task)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None),
                             clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(task)(env, asdict(agent_cfg), device=device)
    c = env.unwrapped.command_manager.get_term("twist").cfg
    c.rel_standing_envs = 0.0; c.rel_heading_envs = 0.0
    c.rel_forward_envs = 0.0; c.rel_world_envs = 0.0
    c.heading_command = False
    if hasattr(c.ranges, "heading"):
        c.ranges.heading = None
    c.resampling_time_range = (1e6, 1e6)
    return env, runner


def evaluate_speed(env, policy, v: float, steps: int, heading_kp: float | None = None,
                   heading_ki: float = 0.0, heading_max_rate: float = 1.0) -> dict:
    """One straight-line launch from standing at commanded speed ``v``.

    ``heading_kp``: hold the start heading with the deployment controller of
    sim2sim_mujoco_dhav1w.py --heading-hold: yaw cmd = clip(kp*err + ki*I,
    +-max_rate), integrator clamped so ki*I stays inside the clip. None = no
    heading feedback (yaw command 0)."""
    uw = env.unwrapped
    dev = uw.device
    n_env = uw.num_envs
    robot = uw.scene["robot"]
    cmd = uw.command_manager.get_term("twist")
    c = cmd.cfg
    ramped = hasattr(cmd, "target_b")
    contact = uw.scene["wheels_ground_contact"]
    dt = uw.step_dt
    tm = uw.termination_manager
    fail_terms = [k for k in tm.active_terms if not tm.get_term_cfg(k).time_out]

    c.ranges.lin_vel_x = (v, v); c.ranges.lin_vel_y = (0.0, 0.0)
    c.ranges.ang_vel_z = (0.0, 0.0)
    uw.reset()  # launch from standing
    cmd.is_standing_env[:] = False
    if ramped:
        cmd.target_b[:] = torch.tensor([v, 0.0, 0.0], device=dev)
        cmd.yaw_hold[:] = 0.0
    p0 = robot.data.root_link_pos_w[:, :2].clone()
    h0 = robot.data.heading_w.clone()
    alive = torch.ones(n_env, dtype=torch.bool, device=dev)
    cause = {k: torch.zeros(n_env, dtype=torch.bool, device=dev) for k in fail_terms}
    t_fall = torch.full((n_env,), float("nan"), device=dev)
    fwd0 = torch.stack([torch.cos(h0), torch.sin(h0)], 1)
    vy, vx, yr, vtrk, cont = [], [], [], [], []
    rew = torch.zeros(n_env, device=dev)
    obs = env.get_observations()
    half = steps // 2
    h_int = torch.zeros(n_env, device=dev)
    for t in range(steps):
        if not ramped:
            cmd.vel_command_b[:] = torch.tensor([v, 0.0, 0.0], device=dev)
        if heading_kp is not None:
            err = torch.remainder(h0 - robot.data.heading_w + torch.pi, 2 * torch.pi) - torch.pi
            if heading_ki > 0.0:
                imax = heading_max_rate / heading_ki
                h_int = (h_int + err * dt).clamp(-imax, imax)
            yaw = (heading_kp * err + heading_ki * h_int).clamp(-heading_max_rate, heading_max_rate)
            (cmd.target_b if ramped else cmd.vel_command_b)[:, 2] = yaw
        with torch.no_grad():
            obs, r, dones, _ = env.step(policy(obs))
        rew += r * alive  # reward until first termination
        new = alive & tm.terminated  # first real failure per env (time-outs excluded)
        if new.any():
            t_fall[new] = (t + 1) * dt
            for k in fail_terms:
                cause[k] |= new & tm._term_dones[k].bool()
        alive &= ~dones.bool()
        if t >= half:  # second half: steady state
            lv = robot.data.root_link_lin_vel_b
            vx.append(lv[:, 0].clone()); vy.append(lv[:, 1].clone())
            yr.append(robot.data.root_link_ang_vel_b[:, 2].abs().clone())
            # world velocity projected on the START heading = speed along the track
            vtrk.append((robot.data.root_link_lin_vel_w[:, :2] * fwd0).sum(1))
            cont.append(contact.data.found.reshape(n_env, -1)[:, :4] > 0)

    fell = ~torch.isnan(t_fall)
    nf = int(fell.sum())
    out = {
        "v_cmd": v, "n": n_env, "fall_rate": nf / n_env,
        "t_fall": float(t_fall[fell].mean()) if nf else float("nan"),
        "fall_causes": {k: int(cause[k].sum()) for k in fail_terms},
        "episode_reward": float(rew.mean()),
    }
    ok = alive
    n = int(ok.sum())
    out["survivors"] = n
    if n == 0:
        return out
    VX = torch.stack(vx)[:, ok]; VY = torch.stack(vy)[:, ok]; YR = torch.stack(yr)[:, ok]
    VT = torch.stack(vtrk)[:, ok]
    d = robot.data.root_link_pos_w[ok, :2] - p0[ok]
    fwd = fwd0[ok]
    along = (d * fwd).sum(1)
    lat = d[:, 0] * -fwd[:, 1] + d[:, 1] * fwd[:, 0]
    dh = robot.data.heading_w[ok] - h0[ok]
    dpsi = torch.rad2deg(torch.atan2(torch.sin(dh), torch.cos(dh)))
    out.update(
        vx=float(VX.mean()), v_track=float(VT.mean()), track_ratio=float(VT.mean()) / v,
        vy_mean=float(VY.mean()), vy_abs=float(VY.abs().mean()), yaw_rate_abs=float(YR.mean()),
        drift_deg=float(dpsi.mean()), drift_deg_abs=float(dpsi.abs().mean()),
        lat_dev=float(lat.abs().mean()),
        lat_per_10m=float((lat.abs() / along.clamp_min(0.5) * 10).mean()),
    )
    out.update(_gait_stats(torch.stack(cont)[:, ok].float(), dt))
    return out


def _gait_stats(c: torch.Tensor, dt: float) -> dict:
    """Wheel-contact record c[T, N, 4] (1 = wheel on ground) -> gait numbers.

    duty      fraction of time each wheel is down (FL FR RL RR)
    all4      fraction of time all four are down (rolling)
    airborne  fraction of time none are down (flight phase)
    step_hz   touchdowns per wheel per second
    diag/fr/lr  sync scores in [-1, 1]: + = pair moves together (correlation)
    """
    duty = c.mean((0, 1))
    all4 = float(c.all(-1).float().mean())
    air = float((c.sum(-1) == 0).float().mean())
    td = ((c[1:] - c[:-1]) > 0).float().sum(0)
    hz = float(td.mean() / (c.shape[0] * dt))

    def corr(i, j):
        x, y = c[..., i] - c[..., i].mean(0), c[..., j] - c[..., j].mean(0)
        den = (x.pow(2).mean(0) * y.pow(2).mean(0)).sqrt()
        r = (x * y).mean(0) / den.clamp_min(1e-6)
        return float(r[den > 1e-6].mean()) if (den > 1e-6).any() else 0.0

    FL, FR, RL, RR = 0, 1, 2, 3
    diag = 0.5 * (corr(FL, RR) + corr(FR, RL))
    fr = 0.5 * (corr(FL, FR) + corr(RL, RR))
    lr = 0.5 * (corr(FL, RL) + corr(FR, RR))
    if all4 > 0.9:
        g = "roll"
    elif hz < 0.5:
        g = "roll*"  # mostly rolling, occasional lift
    else:
        name, score = max((("trot", diag), ("bound", fr), ("pace", lr)), key=lambda kv: kv[1])
        g = name if score > 0.3 else "mixed"
        if air > 0.05:
            g += "+fly"
    return {"gait": g, "duty": duty.tolist(), "all4": all4, "airborne": air,
            "step_hz": hz, "sync_diag": diag, "sync_fr": fr, "sync_lr": lr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("checkpoint")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400, help="50 Hz steps per speed")
    ap.add_argument("--speeds", default="0.5,1.0,1.5")
    ap.add_argument("--flat", action="store_true", help="flat plane instead of play terrain")
    ap.add_argument("--payload-kg", type=float, default=0.0,
                    help="extra trunk mass on every env, COM randomized as in training")
    ap.add_argument("--payload-com", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="pin the payload COM offset (m, body frame) instead of randomizing it")
    ap.add_argument("--heading-hold", type=float, nargs="?", const=0.5, default=None,
                    help="hold the start heading, yaw cmd = K*err (bare flag: 0.5, training's stiffness)")
    ap.add_argument("--heading-ki", type=float, default=0.0)
    ap.add_argument("--heading-max-rate", type=float, default=1.0)
    a = ap.parse_args()

    env, runner = build_eval_env(a.task, a.num_envs, a.steps, a.flat, a.device, a.payload_kg,
                                 tuple(a.payload_com) if a.payload_com else None)
    base = env.unwrapped.scene["robot"]
    bid = base.find_bodies("base")[0][0]
    m = env.unwrapped.sim.model.body_mass[:, base.indexing.body_ids[bid]]
    print(f"# trunk mass over envs: mean {float(m.mean()):.2f} kg, "
          f"min {float(m.min()):.2f}, max {float(m.max()):.2f}  (payload {a.payload_kg} kg)")
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
    ramped = hasattr(env.unwrapped.command_manager.get_term("twist"), "target_b")
    print(f"# {a.task}\n# {a.checkpoint}\n# {a.num_envs} envs, {a.steps} steps/speed, "
          f"{'flat' if a.flat else 'play terrain'}, ramped={ramped}, heading_hold={a.heading_hold} ki={a.heading_ki}")

    res = [evaluate_speed(env, policy, float(s), a.steps, a.heading_hold, a.heading_ki,
                          a.heading_max_rate) for s in a.speeds.split(",")]

    print(f"{'cmd':>5}{'vx':>7}{'v_trk':>8}{'trk/cmd':>8}{'vy_mean':>9}{'|vy|':>7}"
          f"{'|yaw_r|':>9}{'dpsi':>8}{'|dpsi|':>8}{'lat_dev':>9}{'lat/10m':>9}")
    for r in res:
        if not r["survivors"]:
            print(f"{r['v_cmd']:>5.1f}  all envs fell"); continue
        print(f"{r['v_cmd']:>5.1f}{r['vx']:>7.2f}{r['v_track']:>8.2f}{r['track_ratio']:>8.2f}"
              f"{r['vy_mean']:>9.3f}{r['vy_abs']:>7.3f}{r['yaw_rate_abs']:>9.3f}"
              f"{r['drift_deg']:>8.1f}{r['drift_deg_abs']:>8.1f}{r['lat_dev']:>9.2f}"
              f"{r['lat_per_10m']:>9.2f}")
    print("\n# gait (steady state; wheel order FL FR RL RR)")
    print(f"{'cmd':>5}  {'gait':<8}{'duty FL/FR/RL/RR':<22}{'4-down':>7}{'airborne':>9}"
          f"{'step Hz':>8}{'diag':>6}{'F/R':>6}{'L/R':>6}")
    for r in res:
        if not r["survivors"]:
            print(f"{r['v_cmd']:>5.1f}  -"); continue
        d = "/".join(f"{x:.2f}" for x in r["duty"])
        print(f"{r['v_cmd']:>5.1f}  {r['gait']:<8}{d:<22}{r['all4']:>7.2f}{r['airborne']:>9.2f}"
              f"{r['step_hz']:>8.2f}{r['sync_diag']:>6.2f}{r['sync_fr']:>6.2f}{r['sync_lr']:>6.2f}")
    causes = list(res[0]["fall_causes"]) if res else []
    print("\n# falls (first real termination per env; time-outs excluded; drift/gait use survivors)")
    print(f"{'cmd':>5}{'fall_rate':>10}{'n':>10}{'t_fall[s]':>11}"
          + "".join(f"{k:>{max(len(k), 6) + 2}}" for k in causes) + f"{'ep_reward':>11}")
    for r in res:
        nf = round(r["fall_rate"] * r["n"])
        tf = f"{r['t_fall']:>11.2f}" if nf else f"{'-':>11}"
        print(f"{r['v_cmd']:>5.1f}{r['fall_rate']:>10.3f}{nf:>5d}/{r['n']:<4d}{tf}"
              + "".join(f"{r['fall_causes'][k]:>{max(len(k), 6) + 2}d}" for k in causes)
              + f"{r['episode_reward']:>11.2f}")


if __name__ == "__main__":
    main()
