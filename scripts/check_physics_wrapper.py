#!/usr/bin/env python3
"""Physics wrapper prototype: every quantity that can be COMPUTED from the actor's own
input (50 x 60-d frames), measured against MuJoCo truth on the GPU.

The wrapper (``PhysicsWrapper``) uses only the actor observation and constants read from the
MJCF / actuator config, so the same code can run inside the policy (training and final.pt):

  joint torque        PD law + DC-motor torque-speed clip (mjlab dc_motor_clip, exact copy)
  leg kinematics      forward kinematics of hip -> thigh -> calf -> wheel (MJCF offsets)
  wheel contact point wheel centre + r * (gravity direction projected into the wheel plane)
  contact force F_i   leg statics, wheel joint included:  J_c^T F = -(tau_act - tau_passive + tau_grav)
                      (4 equations, 3 unknowns, damped least squares)
  contact flag        F_n > 15 N
  mass                sum F_n / g, averaged over the window
  CG (horizontal)     centre of pressure  sum F_n,i c_i / sum F_n, averaged over the window
  body velocity       leg odometry: v = -(w x c_i) - J_c,i qdot_i, contact-force weighted
  CG height           pitch / roll moment balance about the CG over the window:
                      h = - sum_i (x_i - x_cg) F_z,i / sum_i F_x,i   (and the same with y, F_y)
                      (only informative while the robot accelerates, brakes or turns)

    python scripts/check_physics_wrapper.py [--num-envs 512] [--steps 600] [--noise]

Prints a table of errors (median / p90) per quantity and speed band. Training env, flat
ground, the training command generator and payload DR (so the motion is the policy's own).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P"
CKPT = REPO / "models/final_weights.pt"
G = 9.81
LEGS = ("FL", "FR", "RL", "RR")
TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)  # command, gyro, gravity, joint_pos, joint_vel, action, pose
F = 50


# ----------------------------------------------------------------------------- constants
def mjcf_constants():
    import mujoco
    import yaml

    m = mujoco.MjModel.from_xml_path(str(REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
    dep = yaml.safe_load((REPO / "models/deploy.yaml").read_text())
    c = {"default": torch.tensor(dep["default_joint_pos"], dtype=torch.float32)}
    pos, ipos, mass = [], [], []
    for leg in LEGS:
        bs = [f"{leg}_hip_link", f"{leg}_thigh_link", f"{leg}_calf_link", f"{leg}_wheel"]
        pos.append([m.body_pos[m.body(b).id] for b in bs])
        ipos.append([m.body_ipos[m.body(b).id] for b in bs])
        mass.append([m.body_mass[m.body(b).id] for b in bs])
    c["pos"] = torch.tensor(pos, dtype=torch.float32)  # (4 legs, 4 bodies, 3)
    c["ipos"] = torch.tensor(ipos, dtype=torch.float32)
    c["mass"] = torch.tensor(mass, dtype=torch.float32)  # (4, 4)
    c["base_mass"] = float(m.body_mass[m.body("base").id])
    c["base_ipos"] = torch.tensor(m.body_ipos[m.body("base").id], dtype=torch.float32)
    c["radius"] = float(m.geom_size[m.geom("FL_wheel_collision").id][0])
    dof = [m.jnt_dofadr[m.joint(f"{leg}_{j}_joint").id] for leg in LEGS for j in ("hip", "thigh", "calf", "wheel")]
    c["damping"] = torch.tensor(m.dof_damping[dof], dtype=torch.float32)
    c["frictionloss"] = torch.tensor(m.dof_frictionloss[dof], dtype=torch.float32)
    c["kp"] = torch.tensor(dep["stiffness"], dtype=torch.float32)
    c["kd"] = torch.tensor(dep["damping"], dtype=torch.float32)
    c["sat"] = torch.tensor(dep["actuator"]["saturation_effort"], dtype=torch.float32)
    c["vlim"] = torch.tensor(dep["actuator"]["velocity_limit"], dtype=torch.float32)
    c["flim"] = torch.tensor(dep["effort_limit"], dtype=torch.float32)
    scales = []
    for leg in LEGS:
        scales += list(dep["actions"][f"Pos_{leg}"]["scale"]) + list(dep["actions"][f"Vel_{leg}"]["scale"])
    c["scale"] = torch.tensor(scales, dtype=torch.float32)
    c["is_wheel"] = torch.tensor([j % 4 == 3 for j in range(16)])
    return c


def dc_motor_clip(effort, sat, vlim, flim, vel):
    """Exact copy of mjlab.actuator.dc_actuator.dc_motor_clip."""
    v_at = vlim * (1 + flim / sat)
    v = torch.clamp(vel, -v_at, v_at)
    top = torch.clamp(sat * (1.0 - v / vlim), max=flim)
    bot = torch.clamp(sat * (-1.0 - v / vlim), min=-flim)
    return torch.minimum(torch.maximum(effort, bot), top)


def _rx(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([o, z, z, z, c, -s, z, s, c], -1).reshape(*a.shape, 3, 3)


def _ry(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).reshape(*a.shape, 3, 3)


class PhysicsWrapper(torch.nn.Module):
    """Formulas only, no learned weights. Input: the newest frame(s) decoded from the actor obs."""

    def __init__(self, c: dict):
        super().__init__()
        for k, v in c.items():
            if isinstance(v, torch.Tensor):
                self.register_buffer(k, v.clone())
            else:
                setattr(self, k, v)

    def decode(self, obs: torch.Tensor, frame: int = -1) -> dict:
        """obs (B, 50*60) term-major oldest first -> physical newest-frame quantities."""
        out, i0 = {}, 0
        names = ("cmd", "gyro", "grav", "jpos", "jvel", "act", "pose")
        for name, d in zip(names, TERM_DIMS):
            blk = obs[:, i0:i0 + F * d].reshape(-1, F, d)
            out[name] = blk[:, frame]
            i0 += F * d
        out["gyro"] = out["gyro"] / 0.25
        out["jvel"] = out["jvel"] / 0.05
        q = self.default + out["jpos"]
        q = torch.where(self.is_wheel, torch.zeros_like(q), q)  # wheel slots carry the heading error
        out["q"] = q
        return out

    def torque(self, d: dict) -> torch.Tensor:
        target = self.default + self.scale * d["act"]
        pos_err = torch.where(self.is_wheel, torch.zeros_like(target), target - d["q"])
        vel_tgt = torch.where(self.is_wheel, self.scale * d["act"], torch.zeros_like(target))
        tau = self.kp * pos_err + self.kd * (vel_tgt - d["jvel"])
        return dc_motor_clip(tau, self.sat, self.vlim, self.flim, d["jvel"])

    def legs(self, d: dict):
        """FK per leg: joint origins, axes, contact point, link COMs (base frame)."""
        B = d["q"].shape[0]
        q = d["q"].reshape(B, 4, 4)
        gdir = torch.nn.functional.normalize(d["grav"], dim=-1)  # unit, pointing down, base frame
        ex = torch.tensor([1.0, 0, 0], device=q.device)
        ey = torch.tensor([0, 1.0, 0], device=q.device)
        P, IP = self.pos, self.ipos  # (4, 4, 3)
        R1 = _rx(q[..., 0])
        R2 = R1 @ _ry(q[..., 1])
        R3 = R2 @ _ry(q[..., 2])
        o_hip = P[:, 0].expand(B, 4, 3)
        o_thigh = o_hip + (R1 @ P[:, 1].unsqueeze(-1)).squeeze(-1)
        o_calf = o_thigh + (R2 @ P[:, 2].unsqueeze(-1)).squeeze(-1)
        o_wheel = o_calf + (R3 @ P[:, 3].unsqueeze(-1)).squeeze(-1)
        ax_hip = ex.expand(B, 4, 3)
        ax_thigh = (R1 @ ey).expand(B, 4, 3) if R1.dim() == 2 else (R1 @ ey.view(3, 1)).squeeze(-1)
        ax_calf = (R2 @ ey.view(3, 1)).squeeze(-1)
        n = (R3 @ ey.view(3, 1)).squeeze(-1)  # wheel axle
        g = gdir.unsqueeze(1).expand(B, 4, 3)
        dn = g - (g * n).sum(-1, keepdim=True) * n
        dn = torch.nn.functional.normalize(dn, dim=-1)
        c = o_wheel + self.radius * dn  # contact point
        com = torch.stack([
            o_hip + (R1 @ IP[:, 0].unsqueeze(-1)).squeeze(-1),
            o_thigh + (R2 @ IP[:, 1].unsqueeze(-1)).squeeze(-1),
            o_calf + (R3 @ IP[:, 2].unsqueeze(-1)).squeeze(-1),
            o_wheel + (R3 @ IP[:, 3].unsqueeze(-1)).squeeze(-1)], 2)  # (B, 4 legs, 4 links, 3)
        origins = torch.stack([o_hip, o_thigh, o_calf, o_wheel], 2)
        axes = torch.stack([ax_hip, ax_thigh, ax_calf, n], 2)  # (B, 4, 4 joints, 3)
        J = torch.cross(axes, c.unsqueeze(2) - origins, dim=-1)  # (B, 4, 4 joints, 3): contact-point Jacobian columns
        return dict(c=c, com=com, origins=origins, axes=axes, J=J, gdir=gdir, wheel=o_wheel)

    def forces(self, d: dict, L: dict, tau: torch.Tensor, lam: float = 1e-3) -> torch.Tensor:
        """Contact force on each wheel (base frame), from leg statics."""
        B = tau.shape[0]
        qd = d["jvel"].reshape(B, 4, 4)
        t = tau.reshape(B, 4, 4)
        passive = self.damping.reshape(4, 4) * qd + self.frictionloss.reshape(4, 4) * torch.tanh(qd / 0.05)
        gvec = G * L["gdir"]  # gravity acceleration in base frame
        # gravity generalized force on joint j: sum over links k at/after j of axis_j . ((com_k - o_j) x m_k g)
        tg = torch.zeros(B, 4, 4, device=tau.device)
        for j in range(4):
            for k in range(j, 4):
                r = L["com"][:, :, k] - L["origins"][:, :, j]
                fk = self.mass[:, k].view(1, 4, 1) * gvec.unsqueeze(1)
                tg[:, :, j] += (L["axes"][:, :, j] * torch.cross(r, fk, dim=-1)).sum(-1)
        b = t - passive + tg  # (B, 4, 4): must be balanced by J^T F
        J = L["J"]  # (B, 4, 4 joints, 3) -> J^T is (4 joints x 3)
        A = J.transpose(-1, -2) @ J + lam * torch.eye(3, device=tau.device)  # (3x3)
        rhs = -(J.transpose(-1, -2) @ b.unsqueeze(-1))
        return torch.linalg.solve(A, rhs).squeeze(-1)  # (B, 4, 3)

    def odometry(self, d: dict, L: dict, w: torch.Tensor) -> torch.Tensor:
        B = w.shape[0]
        qd = d["jvel"].reshape(B, 4, 4, 1)
        vc = (L["J"] * qd).sum(2)  # (B, 4, 3) contact-point velocity from the joints
        vi = -torch.cross(d["gyro"].unsqueeze(1).expand(B, 4, 3), L["c"], dim=-1) - vc
        ww = w.clamp(min=1e-3).unsqueeze(-1)
        return (vi * ww).sum(1) / ww.sum(1), vi

    def robot_cg0(self, L: dict) -> torch.Tensor:
        """CG of the robot without payload (nominal trunk), base frame."""
        m_legs = self.mass.sum()
        s = (L["com"] * self.mass.view(1, 4, 4, 1)).sum((1, 2)) + self.base_mass * self.base_ipos
        return s / (m_legs + self.base_mass)


# ----------------------------------------------------------------------------- measurement
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--noise", action="store_true", help="keep the training observation noise on")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(TASK, play=False)
    cfg.scene.num_envs = a.num_envs
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items() if k != "terrain_levels"}
    if not a.noise:
        cfg.observations["actor"].enable_corruption = False
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=a.device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(agent), device=a.device)
    runner.load(str(CKPT), load_cfg={"actor": True}, strict=False, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
    uw = env.unwrapped
    robot = uw.scene["robot"]
    root = int(robot.indexing.root_body_id)
    sensor = uw.scene.sensors["wheels_ground_contact"]
    body_ids = robot.indexing.body_ids
    pw = PhysicsWrapper(mjcf_constants()).to(a.device)

    from mjlab.utils.lab_api.math import quat_apply_inverse

    rec = {k: [] for k in ("tau", "fn", "fn_true", "ft", "ft_true", "contact", "contact_true", "v_odo",
                           "v_true", "speed", "cop", "cg_true", "fsum", "mass_true", "h_true", "cg0",
                           "Fx", "momx", "Fy", "momy", "moving")}
    with torch.inference_mode():
        obs = env.get_observations()
        for t in range(a.steps):
            obs, _, dones, _ = env.step(policy(obs))
            x = obs["actor"]
            d = pw.decode(x)
            tau = pw.torque(d)
            L = pw.legs(d)
            Fb = pw.forces(d, L, tau)  # (B, 4, 3)
            up = -L["gdir"]
            fn = (Fb * up.unsqueeze(1)).sum(-1)
            ft = Fb - fn.unsqueeze(-1) * up.unsqueeze(1)
            w = torch.clamp((fn - 15.0) / 20.0, 0.0, 1.0)
            v_odo, _ = pw.odometry(d, L, w)
            # truth
            quat = robot.data.root_link_quat_w
            Fw = sensor.data.force  # (B, 4, 3) world, net force
            Ftrue = quat_apply_inverse(quat.unsqueeze(1).expand(-1, 4, 4).reshape(-1, 4),
                                       Fw.reshape(-1, 3)).reshape(-1, 4, 3)
            found = sensor.data.found.reshape(-1, 4) > 0
            fn_true = (Ftrue * up.unsqueeze(1)).sum(-1)
            cgw = uw.sim.data.subtree_com[:, root]
            cgb = quat_apply_inverse(quat, cgw - robot.data.root_link_pos_w)
            mtrue = uw.sim.model.body_mass[:, body_ids].sum(1) if uw.sim.model.body_mass.dim() == 2 else \
                uw.sim.model.body_mass[body_ids].sum().expand(x.shape[0])
            fresh = uw.episode_length_buf > 60
            rec["tau"].append((tau - robot.data.qfrc_actuator[:, :16]).abs()[fresh])
            rec["fn"].append(fn[fresh]); rec["fn_true"].append(fn_true[fresh])
            rec["ft"].append(ft[fresh]); rec["ft_true"].append((Ftrue - fn_true.unsqueeze(-1) * up.unsqueeze(1))[fresh])
            rec["contact"].append((fn > 15.0)[fresh]); rec["contact_true"].append(found[fresh])
            rec["v_odo"].append(v_odo[fresh]); rec["v_true"].append(robot.data.root_link_lin_vel_b[fresh])
            rec["speed"].append(robot.data.root_link_lin_vel_b[fresh, 0])
            # horizontal (gravity-aligned) CoP vs CG
            cp = (fn.clamp(min=0).unsqueeze(-1) * L["c"]).sum(1) / fn.clamp(min=0).sum(1, keepdim=True).clamp(min=1.0)
            proj = lambda p: p - (p * up).sum(-1, keepdim=True) * up  # noqa: E731
            rec["cop"].append(proj(cp)[fresh]); rec["cg_true"].append(proj(cgb)[fresh])
            rec["fsum"].append(fn.clamp(min=0).sum(1)[fresh]); rec["mass_true"].append(mtrue[fresh])
            # true CG height above the contact plane (flat ground: world z)
            rec["h_true"].append(cgw[fresh, 2])
            rec["cg0"].append(pw.robot_cg0(L)[fresh])
            # moment-balance pieces for the CG height (heading frame from the base frame, small tilt)
            xi = L["c"][..., 0] - cgb[:, 0:1]
            yi = L["c"][..., 1] - cgb[:, 1:2]
            rec["Fx"].append(ft[..., 0].sum(1)[fresh]); rec["momx"].append((xi * fn).sum(1)[fresh])
            rec["Fy"].append(ft[..., 1].sum(1)[fresh]); rec["momy"].append((yi * fn).sum(1)[fresh])
            rec["moving"].append(robot.data.root_link_lin_vel_b[fresh, 0].abs() > 0.3)
    R = {k: torch.cat(v).cpu() for k, v in rec.items()}
    R = {k: (v if v.dtype == torch.bool else v.float()) for k, v in R.items()}
    q = lambda x, p: float(torch.quantile(x.flatten()[:2_000_000], p))  # noqa: E731
    print(f"\n=== physics wrapper vs MuJoCo truth ({'with' if a.noise else 'no'} obs noise), "
          f"{len(R['speed'])} env-steps, flat ground, policy 11,400 ===")
    print(f"leg torque |err| N.m   median {q(R['tau'][:, ~pw.is_wheel.cpu()], .5):.2f}  p90 {q(R['tau'][:, ~pw.is_wheel.cpu()], .9):.2f}")
    print(f"wheel torque |err| N.m median {q(R['tau'][:, pw.is_wheel.cpu()], .5):.2f}  p90 {q(R['tau'][:, pw.is_wheel.cpu()], .9):.2f}")
    sign = 1.0 if float((R["fn_true"] * R["fn"]).sum()) >= 0 else -1.0
    fnt = sign * R["fn_true"]
    ftt = sign * R["ft_true"]
    con = R["contact_true"]
    mg4 = 9.81 * R["mass_true"].mean() / 4
    print(f"truth force sign {sign:+.0f}; mean sum F_n true {float(fnt.sum(1).mean()):.1f} N vs m*g "
          f"{float(9.81 * R['mass_true'].mean()):.1f} N")
    for lo, hi in ((0, 1), (1, 3), (3, 5), (5, 8)):
        m = (R["speed"].abs() >= lo) & (R["speed"].abs() < hi)
        if m.sum() < 100:
            continue
        cm = con[m]
        efn = (R["fn"][m] - fnt[m]).abs()[cm]
        eft = (R["ft"][m] - ftt[m]).norm(dim=-1)[cm]
        acc = (R["contact"][m] == cm).float().mean()
        ev = (R["v_odo"][m] - R["v_true"][m]).norm(dim=-1)
        print(f"v {lo}-{hi} m/s: F_n err median {q(efn, .5):5.1f} N p90 {q(efn, .9):5.1f} N (= {q(efn, .5) / mg4 * 100:4.1f} % of mg/4)"
              f" | F_t err median {q(eft, .5):5.1f} N | contact agree {float(acc) * 100:4.1f} %"
              f" | odometry |v err| median {q(ev, .5):.2f} p90 {q(ev, .9):.2f} m/s")
    # window (50-step) mass and CoP: average consecutive blocks
    n = (len(R["fsum"]) // 50) * 50
    # NB rows are env-major per step; use per-step means over all envs as a sanity proxy plus per-sample errors
    m_est = R["fsum"] / 9.81
    em = (m_est - R["mass_true"]).abs()
    ecop = (R["cop"] - R["cg_true"]).norm(dim=-1)
    print(f"mass (one step) |err| median {q(em, .5):.2f} kg p90 {q(em, .9):.2f} kg; mean bias "
          f"{float((m_est - R['mass_true']).mean()):+.2f} kg  (window averaging removes most of the per-step part)")
    print(f"CoP vs true CG (horizontal, one step) |err| median {q(ecop, .5) * 100:.1f} cm p90 {q(ecop, .9) * 100:.1f} cm")
    # CG height by moment balance, pooled where the net tangential force is large
    for axis, Fk, Mk in (("x (accel/brake)", "Fx", "momx"), ("y (turns)", "Fy", "momy")):
        Ft, Mo = R[Fk], R[Mk]
        big = Ft.abs() > 0.15 * 9.81 * R["mass_true"]
        if big.sum() > 50:
            h_est = -Mo[big] / Ft[big]  # sum_i (r_i x F_i) = 0 about the CG, r_z = -h
            eh = (h_est - R["h_true"][big]).abs()
            print(f"CG height from moment balance, {axis}: {int(big.sum())} samples with |F_tot| > 0.15 m g: "
                  f"|err| median {q(eh, .5) * 100:.1f} cm p90 {q(eh, .9) * 100:.1f} cm")
    print(f"true CG height: median {q(R['h_true'], .5):.3f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
