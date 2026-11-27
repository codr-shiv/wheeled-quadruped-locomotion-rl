"""Physics wrapper (Layer A) and derived quantities (Layer C) for the CG policy.

Formulas only, no learned weights. Everything is computed from the actor's own
input (``frames`` x 60-d frames, term-major oldest first), so the SAME code runs in
training and inside ``final.pt``. Constants come from the MJCF and the actuator
model (``dhav1w_constants``) once, at construction, and live in buffers (saved with
the checkpoint, so export does not need MuJoCo).

Formulas, notation and their measured accuracy vs MuJoCo: ``CG_IMPLEMENTATION_PLAN.md``
section 2.3 (prototype and accuracy check: ``scripts/check_physics_wrapper.py``).

A1 joint torque     PD law (+ action clip) + torque-speed clip: legs the measured dyno curve
                    (assets/dhav1w/measured_actuator.py), wheels the linear DC law (copy of mjlab)
A2 leg FK           hip -> thigh -> calf -> wheel, MJCF offsets, axes x, y, y, y
A3 contact point    c = o_wheel + r * normalize(g - (g.n) n)
A4 Jacobian         J_j = e_j x (c - o_j)
A5 contact force    J F = -(tau - passive + tau_grav), damped least squares (4 eq, 3 unknowns)
A6 contact flag     sigmoid((F_n - 15) / 5)
A7 mass             window mean of sum F_n / g
A8 CoP              window mean of sum F_n c / sum F_n, projected on the plane normal to g
A9 leg odometry     v = -(w x c_i) - J_i qdot_i, weighted by grip
A10 CG height       moment balance h = -sum (x_i - x_cg) F_z,i / sum F_x,i (+ y), with validity flag
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

G = 9.81
LEGS = ("FL", "FR", "RL", "RR")
TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)  # command, gyro, gravity, joint_pos, joint_vel, action, pose
GYRO_SCALE = 0.25
JVEL_SCALE = 0.05
HIP_CLIP = 0.419  # rad, professor's +-theta/2 of the 0.8378 rad hip limit (action-side clip)

# Default stance (deploy contract, models/deploy.yaml default_joint_pos)
DEFAULT_Q = (0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0,
             0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0)
ACTION_SCALE = (0.125, 0.25, 0.25, 5.0) * 4

N_FRAME = 57   # per-frame physics features
N_WINDOW = 7   # window features
N_DERIVED = 31  # Layer C (28 + support margin + h_lo + lower band margin); layout: CgDerived

# Layout of the 57 per-frame features (offsets into the feature vector)
F_TAU = slice(0, 16)
F_RIM = slice(16, 20)
F_HUB = slice(20, 32)
F_CG0 = slice(32, 35)
F_TILT = slice(35, 37)
F_FORCE = slice(37, 49)   # per wheel (n, heading, side) x 4, / (m0 g / 4)
F_CONTACT = slice(49, 53)
F_ODO = slice(53, 56)
F_SPREAD = slice(56, 57)


def mjcf_constants() -> dict:
    """Read leg geometry and masses from the MJCF; actuator constants from dhav1w_constants."""
    from pathlib import Path

    import mujoco

    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

    xml = Path(dc.__file__).resolve().parent / "xmls" / "dhav1w.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    pos, ipos, mass = [], [], []
    for leg in LEGS:
        bs = (f"{leg}_hip_link", f"{leg}_thigh_link", f"{leg}_calf_link", f"{leg}_wheel")
        pos.append([m.body_pos[m.body(b).id].tolist() for b in bs])
        ipos.append([m.body_ipos[m.body(b).id].tolist() for b in bs])
        mass.append([float(m.body_mass[m.body(b).id]) for b in bs])
    dof = [int(m.jnt_dofadr[m.joint(f"{leg}_{j}_joint").id]) for leg in LEGS for j in ("hip", "thigh", "calf", "wheel")]
    hip_sat, knee_sat, wheel_sat = dc.EFFORT_HIP, dc.EFFORT_KNEE, dc.EFFORT_WHEEL
    per_leg = lambda h, k, w: [h, h, k, w] * 4  # noqa: E731
    return {
        "pos": torch.tensor(pos), "ipos": torch.tensor(ipos), "mass": torch.tensor(mass),
        "base_mass": torch.tensor(float(m.body_mass[m.body("base").id])),
        "base_ipos": torch.tensor(m.body_ipos[m.body("base").id].tolist()),
        "radius": torch.tensor(float(m.geom_size[m.geom("FL_wheel_collision").id][0])),
        "damping": torch.tensor([float(m.dof_damping[i]) for i in dof]),
        "frictionloss": torch.tensor([float(m.dof_frictionloss[i]) for i in dof]),
        "kp": torch.tensor(per_leg(dc.STIFFNESS_HIP, dc.STIFFNESS_KNEE, 0.0)),
        "kd": torch.tensor(per_leg(dc.DAMPING_HIP, dc.DAMPING_KNEE, dc.WHEEL_DAMPING)),
        "sat": torch.tensor(per_leg(hip_sat, knee_sat, wheel_sat)),
        "flim": torch.tensor(per_leg(hip_sat, knee_sat, wheel_sat)),
        "vlim": torch.tensor(per_leg(dc.HIP_NO_LOAD_SPEED, dc.KNEE_NO_LOAD_SPEED, dc.WHEEL_NO_LOAD_SPEED)),
        "wheel_tgt_lim": torch.tensor(float(dc.WHEEL_NO_LOAD_SPEED)),
    }


from xterra_loco.mjlab.assets.dhav1w.measured_actuator import measured_motor_clip  # noqa: E402


def dc_motor_clip(effort, sat, vlim, flim, vel):
    """Exact copy of ``mjlab.actuator.dc_actuator.dc_motor_clip``."""
    v_at = vlim * (1 + flim / sat)
    v = torch.maximum(torch.minimum(vel, v_at), -v_at)
    top = torch.minimum(sat * (1.0 - v / vlim), flim)
    bot = torch.maximum(sat * (-1.0 - v / vlim), -flim)
    return torch.minimum(torch.maximum(effort, bot), top)


def _rx(a: torch.Tensor) -> torch.Tensor:
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([o, z, z, z, c, -s, z, s, c], -1).reshape(a.shape[0], a.shape[1], 3, 3)


def _ry(a: torch.Tensor) -> torch.Tensor:
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).reshape(a.shape[0], a.shape[1], 3, 3)


def _mv(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (R @ v.unsqueeze(-1)).squeeze(-1)


class PhysicsWrapper(nn.Module):
    """Layer A. ``forward(seq)`` with seq (B, T, 60) raw frames ->
    (per-frame features (B, T, 57), window features (B, 7), newest-frame internals (B, 4, 3) x 3)."""

    def __init__(self, const: dict | None = None, frames: int = 50, hip_clip: float = HIP_CLIP) -> None:
        super().__init__()
        const = const or mjcf_constants()
        for k, v in const.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32).clone())
        self.register_buffer("default_q", torch.tensor(DEFAULT_Q))
        self.register_buffer("scale", torch.tensor(ACTION_SCALE))
        self.register_buffer("is_wheel", torch.tensor([j % 4 == 3 for j in range(16)]))
        self.register_buffer("is_hip", torch.tensor([j % 4 == 0 for j in range(16)]))
        self.register_buffer("hip_clip", torch.tensor(float(hip_clip)))
        self.register_buffer("m0", (self.mass.sum() + self.base_mass).reshape(1))
        self.frames = int(frames)

    # ---------------------------------------------------------------- per frame
    @torch.jit.unused
    def _numba_frame_features(
            self, fr: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        import os

        if os.environ.get("XT_NUMBA", "0") != "1":  # don't import the kernel (it imports the task package)
            return None
        from xterra_loco.mjlab.rl import _numba_layer_a

        return _numba_layer_a.try_frame_features(self, fr)

    def frame_features(self, fr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """fr (N, 60) one frame -> (features (N, 57), contact points c (N,4,3), forces F (N,4,3), up (N,3)).

        With ``XT_NUMBA=1`` (training, no grad) one fused Numba kernel computes the same outputs
        (``_numba_layer_a``); TorchScript (``final.pt``) always runs the torch code below."""
        if not torch.jit.is_scripting():
            fused = self._numba_frame_features(fr)
            if fused is not None:
                return fused
        N = fr.shape[0]
        gyro = fr[:, 3:6] / 0.25
        grav = fr[:, 6:9]
        gdir = grav / grav.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        up = -gdir
        jpos = fr[:, 9:25]
        qd = fr[:, 25:41] / 0.05
        act = fr[:, 41:57]
        q = torch.where(self.is_wheel, torch.zeros_like(jpos), self.default_q + jpos)

        # A1 joint torque (PD + action clip + DC-motor clip)
        tgt = self.default_q + self.scale * act
        tgt = torch.where(self.is_hip, torch.clamp(tgt, -self.hip_clip, self.hip_clip), tgt)
        wtgt = torch.clamp(self.scale * act, -self.wheel_tgt_lim, self.wheel_tgt_lim)
        tau_leg = self.kp * (tgt - q) - self.kd * qd
        tau_whl = self.kd * (wtgt - qd)
        tau_cmd = torch.where(self.is_wheel, tau_whl, tau_leg)
        # legs: xTerra's measured torque-speed curve (same function as the simulator's actuator);
        # wheels: the linear DC model until their curve is measured
        tau = torch.where(self.is_wheel, dc_motor_clip(tau_cmd, self.sat, self.vlim, self.flim, qd),
                          measured_motor_clip(tau_cmd, self.sat, self.vlim, self.flim, qd))

        # A2 FK
        q4 = q.reshape(N, 4, 4)
        R1 = _rx(q4[..., 0])
        R2 = R1 @ _ry(q4[..., 1])
        R3 = R2 @ _ry(q4[..., 2])
        P, IP = self.pos.unsqueeze(0), self.ipos.unsqueeze(0)  # (1, 4, 4, 3)
        o_hip = P[:, :, 0].expand(N, 4, 3)
        o_thigh = o_hip + _mv(R1, P[:, :, 1].expand(N, 4, 3))
        o_calf = o_thigh + _mv(R2, P[:, :, 2].expand(N, 4, 3))
        o_whl = o_calf + _mv(R3, P[:, :, 3].expand(N, 4, 3))
        ey = torch.zeros(N, 4, 3, device=fr.device, dtype=fr.dtype)
        ey[..., 1] = 1.0
        ex = torch.zeros_like(ey)
        ex[..., 0] = 1.0
        e_t, e_c, n = _mv(R1, ey), _mv(R2, ey), _mv(R3, ey)
        # A3 contact point
        g4 = gdir.unsqueeze(1).expand(N, 4, 3)
        d = g4 - (g4 * n).sum(-1, keepdim=True) * n
        d = d / d.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        c = o_whl + self.radius * d
        # A4 Jacobian (N, 4 legs, 4 joints, 3)
        origins = torch.stack([o_hip, o_thigh, o_calf, o_whl], 2)
        axes = torch.stack([ex, e_t, e_c, n], 2)
        J = torch.cross(axes, c.unsqueeze(2) - origins, dim=-1)
        # link COMs
        com = torch.stack([o_hip + _mv(R1, IP[:, :, 0].expand(N, 4, 3)),
                           o_thigh + _mv(R2, IP[:, :, 1].expand(N, 4, 3)),
                           o_calf + _mv(R3, IP[:, :, 2].expand(N, 4, 3)),
                           o_whl + _mv(R3, IP[:, :, 3].expand(N, 4, 3))], 2)  # (N, 4, 4, 3)
        # A5 contact force from leg statics
        qd4 = qd.reshape(N, 4, 4)
        passive = self.damping.reshape(4, 4) * qd4 + self.frictionloss.reshape(4, 4) * torch.tanh(qd4 / 0.05)
        # tau_g[j] = e_j . ((sum_{k>=j} m_k com_k - (sum_{k>=j} m_k) o_j) x m g)   (suffix sums over links)
        gvec = (9.81 * gdir).reshape(N, 1, 1, 3)
        mk = self.mass.reshape(1, 4, 4, 1)
        mc = mk * com  # (N, 4, 4 links, 3)
        smc = torch.flip(torch.cumsum(torch.flip(mc, [2]), 2), [2])
        sm = torch.flip(torch.cumsum(torch.flip(mk, [2]), 2), [2])
        lever = smc - sm * origins
        tg = (torch.cross(lever, gvec.expand_as(lever), dim=-1) * axes).sum(-1)  # (N, 4, 4)
        b = tau.reshape(N, 4, 4) - passive + tg
        A = J.transpose(-1, -2) @ J + 1e-3 * torch.eye(3, device=fr.device, dtype=fr.dtype)
        F = -torch.linalg.solve(A, J.transpose(-1, -2) @ b.unsqueeze(-1)).squeeze(-1)  # (N, 4, 3) on the wheel
        # resolve: normal, heading, side
        u4 = up.unsqueeze(1).expand(N, 4, 3)
        fn = (F * u4).sum(-1)
        hx = ex[:, 0] - (ex[:, 0] * up).sum(-1, keepdim=True) * up
        hx = hx / hx.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        hy = torch.cross(up, hx, dim=-1)
        f_head = (F * hx.unsqueeze(1)).sum(-1)
        f_side = (F * hy.unsqueeze(1)).sum(-1)
        # A6 contact flag
        cf = torch.sigmoid((fn - 15.0) / 5.0)
        # A9 leg odometry
        vc = (J * qd4.unsqueeze(-1)).sum(2)
        vi = -torch.cross(gyro.unsqueeze(1).expand(N, 4, 3), c, dim=-1) - vc
        w = torch.clamp((fn - 15.0) / 20.0, 0.0, 1.0).unsqueeze(-1)
        v = (vi * w).sum(1) / w.sum(1).clamp(min=1e-3)
        spread = ((vi - v.unsqueeze(1)).norm(p=2, dim=-1) * w.squeeze(-1)).sum(1, keepdim=True) / w.sum(1).clamp(min=1e-3)
        # robot-only CG
        cg0 = ((com * self.mass.reshape(1, 4, 4, 1)).sum((1, 2)) + self.base_mass * self.base_ipos) / self.m0
        roll = torch.atan2(-grav[:, 1], -grav[:, 2])
        pitch = torch.atan2(grav[:, 0], -grav[:, 2])
        fscale = self.m0 * 9.81 / 4.0
        feats = torch.cat([
            tau / self.flim,
            qd.reshape(N, 4, 4)[..., 3] * self.radius / 10.0,
            o_whl.reshape(N, 12) / 0.5,
            cg0 / 0.3,
            torch.stack([roll, pitch], -1),
            torch.stack([fn, f_head, f_side], -1).reshape(N, 12) / fscale,
            cf,
            v / 10.0,
            spread,
        ], dim=-1)
        Fhs = torch.stack([fn, f_head, f_side], -1)
        return feats, c, Fhs, up

    # ---------------------------------------------------------------- window
    def frame_stage(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-frame stage on (B, T, 60) -> feats (B,T,57), c (B,T,4,3), F (B,T,4,3), up (B,T,3); chunked."""
        B, T, D = seq.shape
        flat = seq.reshape(B * T, D)
        n = flat.shape[0]
        chunk = 131072
        if n <= chunk:
            feats, c, Fhs, up = self.frame_features(flat)
        else:
            fl, cl, Fl, ul = [], [], [], []
            for i in range(0, n, chunk):
                f_, c_, F_, u_ = self.frame_features(flat[i:i + chunk])
                fl.append(f_)
                cl.append(c_)
                Fl.append(F_)
                ul.append(u_)
            feats, c, Fhs, up = torch.cat(fl, 0), torch.cat(cl, 0), torch.cat(Fl, 0), torch.cat(ul, 0)
        return feats.reshape(B, T, 57), c.reshape(B, T, 4, 3), Fhs.reshape(B, T, 4, 3), up.reshape(B, T, 3)

    def window_stage(self, feats: torch.Tensor, c: torch.Tensor, Fhs: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Window stage: (B,T,...) per-frame results -> (B, 7) window features."""
        T = feats.shape[1]
        fn = Fhs[..., 0].clamp(min=0.0)
        fsum = fn.sum(-1)
        m_hat = fsum.mean(1) / 9.81  # A7
        cop = (fn.unsqueeze(-1) * c).sum(2) / fsum.clamp(min=1.0).unsqueeze(-1)  # A8
        cop = cop - (cop * up).sum(-1, keepdim=True) * up
        cop_w = cop.mean(1)
        v = feats[..., 53:56] * 10.0
        k = min(5, T - 1)
        acc = (v[:, -1, :2] - v[:, -1 - k, :2]) / (k * 0.02)
        x = c[..., 0] - cop_w[:, None, None, 0]  # A10
        y = c[..., 1] - cop_w[:, None, None, 1]
        fx = Fhs[..., 1].sum(-1)
        fy = Fhs[..., 2].sum(-1)
        mx = (x * fn).sum(-1)
        my = (y * fn).sum(-1)
        num = -(mx * fx + my * fy).sum(1)
        den = (fx * fx + fy * fy).sum(1)
        valid = (den.sqrt() / T > 0.15 * self.m0 * 9.81).to(feats.dtype)
        h_mb = torch.where(den > 1e-3, num / den.clamp(min=1e-3), torch.zeros_like(num)).clamp(0.0, 1.0)
        return torch.stack([m_hat / 40.0, cop_w[:, 0] / 0.3, cop_w[:, 1] / 0.3,
                            acc[:, 0] / 10.0, acc[:, 1] / 10.0, h_mb, valid], dim=-1)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """seq (B, T, 60) -> (feats (B, T, 57), window (B, 7), c_new (B,4,3), F_new (B,4,3), up_new (B,3))."""
        feats, c, Fhs, up = self.frame_stage(seq)
        return feats, self.window_stage(feats, c, Fhs, up), c[:, -1], Fhs[:, -1], up[:, -1]


# Packed physics per sample (cached during PPO / P2 updates): feats 50*57 | window 7 | c 12 | F 12 | up 3
def pack_physics(feats, window, c, F, up) -> torch.Tensor:
    B = feats.shape[0]
    return torch.cat([feats.reshape(B, -1), window, c.reshape(B, 12), F.reshape(B, 12), up], 1)


def unpack_physics(x: torch.Tensor, frames: int = 50):
    B = x.shape[0]
    n = frames * 57
    x = x.float()
    return (x[:, :n].reshape(B, frames, 57), x[:, n:n + 7], x[:, n + 7:n + 19].reshape(B, 4, 3),
            x[:, n + 19:n + 31].reshape(B, 4, 3), x[:, n + 31:n + 34])


# --------------------------------------------------------------------------- Layer C + band
# CG limit curves (user 2026-11-23): h_lo(v), h_safe(v), h_limit(v) on a speed grid, re-measured
# during training by ``scripts/cg_band_watch.py``. The LOWER curve is a hard limit: a new table may
# raise h_lo but never lower it below the initial curve (``H_LO_FLOOR``).
H_LO_FLOOR: float = 0.28
BAND_V = [0.75 + 0.5 * i for i in range(13)]
BAND_H_SAFE = [0.512] + [0.486] * 4 + [0.479] * 8
BAND_H_LIMIT = [0.579, 0.554, 0.540, 0.524, 0.524] + [0.521] * 8


class CgBand(nn.Module):
    """h_lo(v), h_safe(v), h_limit(v): linear interpolation in a speed table (buffers, updatable)."""

    def __init__(self, v=None, h_safe=None, h_limit=None, h_lo=None) -> None:
        super().__init__()
        v = list(v if v is not None else BAND_V)
        h_safe = h_safe if h_safe is not None else BAND_H_SAFE
        h_limit = h_limit if h_limit is not None else BAND_H_LIMIT
        self.register_buffer("v", torch.tensor(v, dtype=torch.float32))
        self.register_buffer("h_safe", torch.tensor(h_safe, dtype=torch.float32))
        self.register_buffer("h_limit", torch.tensor(h_limit, dtype=torch.float32))
        self.register_buffer("h_lo", self._lo_table(h_lo, len(v)))

    @staticmethod
    def _lo_table(h_lo, n: int, device=None) -> torch.Tensor:
        if h_lo is None:
            t = torch.full((n,), H_LO_FLOOR)
        elif isinstance(h_lo, (int, float)):
            t = torch.full((n,), float(h_lo))
        else:
            t = torch.as_tensor(h_lo, dtype=torch.float32)
            assert t.numel() == n, ("h_lo table length", t.numel(), n)
        return t.float().clamp(min=H_LO_FLOOR).to(device) if device is not None else t.float().clamp(min=H_LO_FLOOR)

    def set_table(self, v, h_safe, h_limit, h_lo=None) -> None:
        with torch.no_grad():
            dev = self.v.device
            self.v = torch.as_tensor(v, dtype=torch.float32, device=dev)
            self.h_safe = torch.as_tensor(h_safe, dtype=torch.float32, device=dev)
            self.h_limit = torch.as_tensor(h_limit, dtype=torch.float32, device=dev)
            if h_lo is not None or self.h_lo.numel() != self.v.numel():
                self.h_lo = self._lo_table(h_lo, self.v.numel(), dev)

    def forward(self, speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = speed.abs().clamp(min=float(self.v[0]), max=float(self.v[-1]))
        idx = torch.searchsorted(self.v, s.contiguous()).clamp(1, self.v.numel() - 1)
        v0, v1 = self.v[idx - 1], self.v[idx]
        w = ((s - v0) / (v1 - v0).clamp(min=1e-6)).clamp(0.0, 1.0)
        lo = self.h_lo[idx - 1] + w * (self.h_lo[idx] - self.h_lo[idx - 1])
        hs = self.h_safe[idx - 1] + w * (self.h_safe[idx] - self.h_safe[idx - 1])
        hl = self.h_limit[idx - 1] + w * (self.h_limit[idx] - self.h_limit[idx - 1])
        return lo, hs, hl


# Support polygon (requirement 9): the quadrilateral of the four wheel contact points, walked
# FL -> FR -> RR -> RL (clockwise seen from above in the base frame, x forward, y left).
QUAD_ORDER = (0, 1, 3, 2)


def polygon_margin(q: torch.Tensor, p_xy: torch.Tensor) -> torch.Tensor:
    """Signed distance (m) from ``p_xy`` (B, 2) to a convex polygon ``q`` (B, K, 2) whose vertices
    run CLOCKWISE seen from above: positive inside, negative outside (min over the K edges)."""
    a, b = q, torch.roll(q, shifts=-1, dims=1)
    e = b - a
    r = p_xy.unsqueeze(1) - a
    cross = e[..., 0] * r[..., 1] - e[..., 1] * r[..., 0]
    d = -cross / (e * e).sum(-1).sqrt().clamp(min=1e-6)  # clockwise polygon: inside = right of each edge
    return d.min(dim=1).values


def support_margin(c_xy: torch.Tensor, p_xy: torch.Tensor) -> torch.Tensor:
    """Signed distance (m) of ``p_xy`` (B, 2) to the quad of the wheel contact points ``c_xy``
    (B, 4, 2; FL FR RL RR)."""
    # QUAD_ORDER (FL, FR, RR, RL) written out: TorchScript cannot read the Python global
    q = torch.stack([c_xy[:, 0], c_xy[:, 1], c_xy[:, 3], c_xy[:, 2]], dim=1)
    return polygon_margin(q, p_xy)


def triangle_margin(c_xy: torch.Tensor, p_xy: torch.Tensor, lifted: torch.Tensor) -> torch.Tensor:
    """Signed distance of ``p_xy`` to the triangle of the three wheels other than ``lifted`` (B,)
    (index 0..3, FL FR RL RR). Dropping one vertex of the clockwise quad keeps the order clockwise."""
    order = torch.tensor([[v for v in QUAD_ORDER if v != k] for k in range(4)], device=c_xy.device)
    idx = order[lifted.long().clamp(0, 3)]  # (B, 3)
    return polygon_margin(torch.gather(c_xy, 1, idx.unsqueeze(-1).expand(-1, 3, 2)), p_xy)


# P2 output layout (physical units)
P2_DV = slice(0, 3)        # velocity residual (m/s, base frame)
P2_DF = slice(3, 15)       # contact-force residual (N): (normal, heading, side) x FL, FR, RL, RR
P2_DLOGIT = slice(15, 19)  # contact logit residual
P2_DM = slice(19, 20)      # mass residual (kg)
P2_DCG = slice(20, 22)     # CG horizontal residual (m, base frame x, y)
P2_H = slice(22, 23)       # CG height above the contact plane (m)
P2_MU = slice(23, 24)      # wheel friction coefficient
P2_H0 = slice(24, 25)      # stance CG height with this robot's payload (m), absolute (D11, CP 3.3)
N_P2 = 25
N_P2_V2 = 24               # width of v2's label (no h0): handled by skipping the h0 loss and gate
P2_NLL = (0, 19, 20, 21, 22, 23)  # outputs that also get a log-variance (v_x, dm, dcg x/y, h, mu)
N_P2_HEAD = N_P2 + len(P2_NLL)    # 31

# Layer C output layout (CgDerived.forward), 31 values
DERIVED_NAMES = (
    "v_x", "v_y", "v_z", "vh_x", "vh_y", "vh_z", "speed", "mass/40", "cg_x/0.3", "cg_y/0.3", "h", "a_c/10", "f_c",
    "kappa", "d_left", "d_right", "r_lat", "r_lon", "n_contact", "ltr", "fuse_FL", "fuse_FR", "fuse_RL", "fuse_RR",
    "h_hi", "h_limit", "margin_hi", "wz", "support", "h_lo", "margin_lo")
assert len(DERIVED_NAMES) == N_DERIVED


class CgDerived(nn.Module):
    """Layer C (B, 31): formulas on Layer A + P2 (see plan 2.7), plus the support-polygon margin
    of the estimated CG and the actor's place in the CG band (RR 4.1, D11):

        h_hi = min(h_safe(v), h0_hat + above),   h_lo = max(h_lo_tab(v), h0_hat - below)

    with ``h0_hat`` P2's stance-CG-height estimate. Until P2 has ever seen an h0 label (``h0_valid`` = 0,
    a 24-wide v2 ``cg_target``) the band falls back to the table alone (h_hi = h_safe, h_lo = h_lo_tab)."""

    def __init__(self, band: CgBand, above_h0: float = 0.04, below_h0: float = 0.05) -> None:
        super().__init__()
        self.band = band
        self.above_h0: float = float(above_h0)
        self.below_h0: float = float(below_h0)
        self.register_buffer("h0_valid", torch.zeros(()))

    def forward(self, raw_newest: torch.Tensor, newest: torch.Tensor, window: torch.Tensor,
                c: torch.Tensor, Fhs: torch.Tensor, up: torch.Tensor, est: torch.Tensor,
                m0: torch.Tensor) -> torch.Tensor:
        wz = raw_newest[:, 5:6] / 0.25
        v = newest[:, 53:56] * 10.0 + est[:, 0:3]
        vh = v - (v * up).sum(-1, keepdim=True) * up
        speed = vh.norm(p=2, dim=-1, keepdim=True)
        mass = window[:, 0:1] * 40.0 + est[:, 19:20]
        cg = window[:, 1:3] * 0.3 + est[:, 20:22]
        h = est[:, 22:23].clamp(min=0.05)
        mu = est[:, 23:24].clamp(min=0.02)
        h0 = est[:, 24:25]
        F = (Fhs.reshape(-1, 12) + est[:, 3:15]).reshape(-1, 4, 3)
        fn = F[..., 0].clamp(min=0.0)
        ft = F[..., 1:].norm(p=2, dim=-1)
        p = newest[:, 49:53].clamp(1e-4, 1.0 - 1e-4)
        contact = torch.sigmoid(torch.log(p / (1.0 - p)) + est[:, 15:19])
        a_c = v[:, 0:1] * wz
        f_c = mass * a_c / (m0 * 9.81)
        kappa = wz / speed.clamp(min=0.3)
        # support geometry from the contact points (base frame; small-tilt approximation)
        y_left = 0.5 * (c[:, 0, 1] + c[:, 2, 1])
        y_right = 0.5 * (c[:, 1, 1] + c[:, 3, 1])
        x_front = 0.5 * (c[:, 0, 0] + c[:, 1, 0])
        x_rear = 0.5 * (c[:, 2, 0] + c[:, 3, 0])
        d_left = (y_left - cg[:, 1]).unsqueeze(-1)
        d_right = (cg[:, 1] - y_right).unsqueeze(-1)
        d_front = (x_front - cg[:, 0]).unsqueeze(-1)
        d_rear = (cg[:, 0] - x_rear).unsqueeze(-1)
        d_out = torch.where(a_c > 0, d_right, d_left).clamp(min=0.02)
        r_lat = a_c.abs() * h / (9.81 * d_out)
        a_x = window[:, 3:4] * 10.0
        d_lon = torch.where(a_x < 0, d_front, d_rear).clamp(min=0.02)
        r_lon = a_x.abs() * h / (9.81 * d_lon)
        n_contact = contact.sum(-1, keepdim=True)
        ltr = ((fn[:, 0] + fn[:, 2]) - (fn[:, 1] + fn[:, 3])).unsqueeze(-1) / fn.sum(-1, keepdim=True).clamp(min=1.0)
        fuse = (ft / (mu * fn + 1.0)).clamp(max=2.0)
        lo, hs, hl = self.band(speed.squeeze(-1))
        lo, hs, hl = lo.unsqueeze(-1), hs.unsqueeze(-1), hl.unsqueeze(-1)
        # RR 4.1: the actor's own band from its estimated stance CG height (D11)
        use = self.h0_valid > 0.5
        h_hi = torch.where(use, torch.minimum(hs, h0 + self.above_h0), hs)
        h_lo = torch.where(use, torch.maximum(lo, h0 - self.below_h0), lo)
        margin_hi = (h_hi - h) / 0.05
        margin_lo = (h - h_lo) / 0.05
        # requirement 9: CG (P2) inside the quad of the four contact points (Layer A kinematics)
        sup = support_margin(c[..., :2], cg).unsqueeze(-1) / 0.1
        return torch.cat([v, vh, speed, mass / 40.0, cg / 0.3, h, a_c / 10.0, f_c, kappa, d_left, d_right,
                          r_lat.clamp(max=3.0), r_lon.clamp(max=3.0), n_contact, ltr, fuse, h_hi, hl,
                          margin_hi.clamp(-5.0, 5.0), wz, sup.clamp(-3.0, 3.0), h_lo,
                          margin_lo.clamp(-5.0, 5.0)], dim=-1)
