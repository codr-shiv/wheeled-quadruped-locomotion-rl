"""Conservative self-clearance for DHAV-1W, computed in torch from geom poses.

Why analytic: mujoco_warp rejects a non-zero contact margin while MULTICCD is
enabled (it is by default, in training and in the CPU evaluator alike), so the
"safe gap" the organisers' PDF asks for cannot come from MuJoCo near-contacts.

Shapes (all conservative, i.e. the estimate is <= the true gap up to sampling):
  * thin thigh boxes -> capsules along their long axis, radius = half-diagonal of
    the cross-section (encloses the box);
  * calf / hip cylinders -> capsules (enclose the cylinder);
  * wheels -> disks (radius 0.086, half-thickness 0.027);
  * trunk boxes -> exact oriented boxes, tested against points sampled along the
    capsule axis.

Pairs = the ones the Terrain.py stress test showed touching
(DEPLOYABILITY_RESEARCH.md section 9), plus their mirrors:
  thigh vs trunk (main box and corner blocks), calf vs own hip, same-side
  front/rear leg (wheel-wheel, wheel-calf, calf-calf), cross-body wheel-wheel.
Validated against mj_geomDistance in outputs/diag/check_self_clearance.py.
"""

from __future__ import annotations

import torch

LEGS = ("FL", "FR", "RL", "RR")
TRUNK_BOXES = ("trunk_collision", "trunk_front_left_collision", "trunk_front_right_collision",
               "trunk_rear_left_collision", "trunk_rear_right_collision")
N_SAMPLES = 9  # points along a capsule axis for capsule-vs-box


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by unit quaternions q (w, x, y, z); broadcasts over leading dims."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _seg_seg(p1, d1, p2, d2):
    """Closest distance between segments p1 + s d1, p2 + t d2 (s, t in [0, 1])."""
    r = p1 - p2
    a = (d1 * d1).sum(-1).clamp_min(1e-12)
    e = (d2 * d2).sum(-1).clamp_min(1e-12)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = (a * e - b * b).clamp_min(1e-12)
    s = ((b * f - c * e) / den).clamp(0, 1)
    t = ((b * s + f) / e).clamp(0, 1)
    s = ((b * t - c) / a).clamp(0, 1)
    return torch.linalg.norm(p1 + d1 * s[..., None] - (p2 + d2 * t[..., None]), dim=-1)


def _point_seg(p, a, d):
    t = (((p - a) * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-12)).clamp(0, 1)
    return a + d * t[..., None]


def _point_box_signed(p, c, q, half):
    """Signed distance from points p [..., 3] to oriented boxes (c, q, half)."""
    qc = torch.cat([q[..., :1], -q[..., 1:]], dim=-1)  # inverse rotation
    local = quat_rotate(qc, p - c)
    d = local.abs() - half
    outside = torch.linalg.norm(d.clamp_min(0.0), dim=-1)
    inside = d.max(dim=-1).values.clamp_max(0.0)
    return outside + inside


def _disk_point(c, n, R, t, p):
    """Approximate distance from points p to a disk (center c, unit normal n, radius R, half-thickness t)."""
    v = p - c
    vn = (v * n).sum(-1)
    vp = torch.linalg.norm(v - vn[..., None] * n, dim=-1)
    out = torch.sqrt((vp - R).clamp_min(0) ** 2 + (vn.abs() - t).clamp_min(0) ** 2)
    inside = torch.minimum(R - vp, t - vn.abs())
    return torch.where((vp <= R) & (vn.abs() <= t), -inside, out)


class SelfClearance:
    """Precomputes geom indices/sizes once; ``__call__(pos, quat)`` -> (min gap [B], per-pair gaps [B, P])."""

    def __init__(self, geom_names, geom_type, geom_size, device="cpu", extra_pairs: bool = False):
        """extra_pairs (optional edge-case stage, optional edge-case lanes): also left-right calf-calf, left-right
        wheel-calf and same-side front/rear wheel-hip pairs."""
        idx = {n: i for i, n in enumerate(geom_names)}
        self.dev = device

        def cap(name):  # capsule spec: (index, local axis, half length, radius)
            i = idx[name]
            sz = geom_size[i]
            if geom_type[i] == "box":
                ax = int(max(range(3), key=lambda k: sz[k]))
                others = [sz[k] for k in range(3) if k != ax]
                return i, ax, float(sz[ax]), float((others[0] ** 2 + others[1] ** 2) ** 0.5)
            return i, 2, float(sz[1]), float(sz[0])  # cylinder: radius, half-length along z

        self.caps, self.disks, self.boxes, self.pairs = {}, {}, {}, []
        for leg in LEGS:
            for n in (f"{leg}_thigh_collision1", f"{leg}_thigh_collision2", f"{leg}_calf_collision1",
                      f"{leg}_calf_collision2", f"{leg}_calf_collision3", f"{leg}_hip_collision"):
                self.caps[n] = cap(n)
            w = f"{leg}_wheel_collision"
            self.disks[w] = (idx[w], float(geom_size[idx[w]][0]), float(geom_size[idx[w]][1]))
        for b in TRUNK_BOXES:
            self.boxes[b] = (idx[b], torch.tensor(geom_size[idx[b]][:3], dtype=torch.float32))
        for leg in LEGS:
            for th in (f"{leg}_thigh_collision1", f"{leg}_thigh_collision2"):
                for b in TRUNK_BOXES:
                    self.pairs.append(("cap_box", th, b))
            for cf in (f"{leg}_calf_collision1", f"{leg}_calf_collision2", f"{leg}_calf_collision3"):
                self.pairs.append(("cap_cap", cf, f"{leg}_hip_collision"))
        for front, rear in (("FL", "RL"), ("FR", "RR")):
            self.pairs.append(("disk_disk", f"{front}_wheel_collision", f"{rear}_wheel_collision"))
            for cf in ("calf_collision2", "calf_collision3"):
                self.pairs.append(("disk_cap", f"{front}_wheel_collision", f"{rear}_{cf}"))
                self.pairs.append(("disk_cap", f"{rear}_wheel_collision", f"{front}_{cf}"))
            for a in ("calf_collision1", "calf_collision2", "calf_collision3"):
                for b in ("calf_collision1", "calf_collision2", "calf_collision3"):
                    self.pairs.append(("cap_cap", f"{front}_{a}", f"{rear}_{b}"))
        for l, r in (("FL", "FR"), ("RL", "RR")):
            self.pairs.append(("disk_disk", f"{l}_wheel_collision", f"{r}_wheel_collision"))
        if extra_pairs:
            for l, r in (("FL", "FR"), ("RL", "RR")):
                for a in ("calf_collision1", "calf_collision2", "calf_collision3"):
                    for b in ("calf_collision1", "calf_collision2", "calf_collision3"):
                        self.pairs.append(("cap_cap", f"{l}_{a}", f"{r}_{b}"))
                for cf in ("calf_collision2", "calf_collision3"):
                    self.pairs.append(("disk_cap", f"{l}_wheel_collision", f"{r}_{cf}"))
                    self.pairs.append(("disk_cap", f"{r}_wheel_collision", f"{l}_{cf}"))
            for front, rear in (("FL", "RL"), ("FR", "RR")):
                self.pairs.append(("disk_cap", f"{front}_wheel_collision", f"{rear}_hip_collision"))
                self.pairs.append(("disk_cap", f"{rear}_wheel_collision", f"{front}_hip_collision"))
        self.names = [f"{a}~{b}" for _, a, b in self.pairs]
        self._s = torch.linspace(-1.0, 1.0, N_SAMPLES)
        self._theta = torch.linspace(0, 2 * torch.pi, 25)[:-1]

    def _capsule(self, name, pos, quat):
        i, ax, h, r = self.caps[name]
        e = torch.zeros(3, device=pos.device); e[ax] = 1.0
        axis = quat_rotate(quat[:, i], e.expand_as(pos[:, i]))
        return pos[:, i] - axis * h, 2.0 * axis * h, r

    def _disk(self, name, pos, quat):
        i, R, t = self.disks[name]
        n = quat_rotate(quat[:, i], torch.tensor([0.0, 0.0, 1.0], device=pos.device).expand_as(pos[:, i]))
        return pos[:, i], n, R, t

    def __call__(self, pos: torch.Tensor, quat: torch.Tensor):
        gaps = []
        for kind, a, b in self.pairs:
            if kind == "cap_cap":
                p1, d1, r1 = self._capsule(a, pos, quat); p2, d2, r2 = self._capsule(b, pos, quat)
                gaps.append(_seg_seg(p1, d1, p2, d2) - r1 - r2)
            elif kind == "cap_box":
                p1, d1, r1 = self._capsule(a, pos, quat)
                bi, half = self.boxes[b]
                s = (self._s.to(pos.device) + 1.0) / 2.0
                pts = p1[:, None, :] + d1[:, None, :] * s[None, :, None]
                sd = _point_box_signed(pts, pos[:, bi][:, None, :], quat[:, bi][:, None, :], half.to(pos.device))
                gaps.append(sd.min(dim=1).values - r1)
            elif kind == "disk_cap":
                c, n, R, t = self._disk(a, pos, quat); p1, d1, r1 = self._capsule(b, pos, quat)
                s = (self._s.to(pos.device) + 1.0) / 2.0
                pts = p1[:, None, :] + d1[:, None, :] * s[None, :, None]
                dd = _disk_point(c[:, None], n[:, None], R, t, pts)
                gaps.append(dd.min(dim=1).values - r1)
            else:  # disk_disk: rim + face samples of disk a against disk b (no parallel-plane assumption)
                c1, n1, R1, t1 = self._disk(a, pos, quat); c2, n2, R2, t2 = self._disk(b, pos, quat)
                ref = torch.where(n1[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=pos.device),
                                  torch.tensor([0, 1.0, 0], device=pos.device))
                u = torch.nn.functional.normalize(torch.cross(n1, ref, dim=-1), dim=-1)
                v = torch.cross(n1, u, dim=-1)
                th = self._theta.to(pos.device)
                rim = c1[:, None] + R1 * (torch.cos(th)[None, :, None] * u[:, None] + torch.sin(th)[None, :, None] * v[:, None])
                pts = torch.cat([rim + t1 * n1[:, None], rim - t1 * n1[:, None], c1[:, None]], dim=1)
                gaps.append(_disk_point(c2[:, None], n2[:, None], R2, t2, pts).min(dim=1).values)
        G = torch.stack(gaps, dim=-1)
        return G.min(dim=-1).values, G


def same_side_mask(names: list[str]) -> torch.Tensor:
    """Pairs between the front and the rear leg of the same side (FL-RL, FR-RR): wheel-wheel, wheel-calf, calf-calf."""
    out = []
    for n in names:
        legs = {p.split("_", 1)[0] for p in n.split("~")}
        out.append(legs in ({"FL", "RL"}, {"FR", "RR"}))
    return torch.tensor(out, dtype=torch.bool)


def floor_penalty(gaps: torch.Tensor, floor: float, soft: float, steep: float) -> torch.Tensor:
    """Per pair: 0 above `soft`; ((soft - gap) / (soft - floor))^2 up to 1 at `floor`; plus steep * ((floor - gap) /
    floor)^2 below `floor` (stage S4V, SLOPE_PLAN.md 10.2: same-side wheels may close to the 4 cm floor, never below)."""
    a = ((soft - gaps) / (soft - floor)).clamp(0.0, 1.0) ** 2
    b = steep * ((floor - gaps) / floor).clamp(0.0, 1.0) ** 2
    return (a + b).sum(dim=-1)


def margin_penalty(gaps: torch.Tensor, margin: float) -> torch.Tensor:
    """sum over pairs of (relu(margin - gap) / margin)^2, capped at 1 per pair."""
    return (((margin - gaps) / margin).clamp(0.0, 1.0) ** 2).sum(dim=-1)
