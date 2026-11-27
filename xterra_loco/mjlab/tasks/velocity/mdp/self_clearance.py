"""Analytic self-clearance (surface gaps) for DHAV-1W: REWARD_REFERENCE 9.2.

Ported from ``origin/constrained_test`` (``mdp/self_clearance.py``, validated there against exact
point-to-box distances: median 5.5 mm under the true gap, p99 0.9 mm over) and changed for RR 9.2:

* the pair list covers every RR 9.2 category: trunk-thigh, trunk-calf, trunk-wheel, thigh-thigh,
  calf-calf, wheel-wheel and wheel-other leg's calf, plus constrained_test's calf-own hip;
* everything is computed in the **trunk (base) frame**, where the five trunk collision boxes are
  axis-aligned and fixed, so no per-box rotation is needed;
* the pairs are grouped by kind and evaluated with one batched torch expression per kind (no Python
  loop over pairs), and the same math runs fused in one Numba kernel (``_numba_gaps``) with
  ``XT_NUMBA=1``;
* every pair has its own barrier radius ``r`` (RR 9.2: "r must sit below the stance gap, or the pair
  gets its own r"): ``PAIR_R`` below, chosen so the default stance pays 0.

Why analytic: mujoco_warp rejects a contact margin with MULTICCD on, and MuJoCo 3.10's
``mj_geomDistance`` returned wrong values for 45 of 734 trunk-thigh box-box poses (constrained_test).

Shapes (conservative, i.e. the estimate is at most the true gap up to sampling):
  * thigh boxes -> capsules along their long axis, radius = half-diagonal of the cross-section;
  * calf / hip cylinders -> capsules along the cylinder axis (radius, half-length);
  * wheels -> disks (radius 0.086, half-thickness 0.027), sampled on both rims and the centre;
  * trunk boxes -> exact axis-aligned boxes in the base frame (signed point-box distance).

Kinds: 0 capsule-capsule, 1 capsule-box, 2 disk-box, 3 disk-capsule, 4 disk-disk.
"""

from __future__ import annotations

import math

import torch

LEGS = ("FL", "FR", "RL", "RR")
SIDE = {"FL": "left", "FR": "right", "RL": "left", "RR": "right"}
TRUNK_BOXES = ("trunk_collision", "trunk_front_left_collision", "trunk_front_right_collision",
               "trunk_rear_left_collision", "trunk_rear_right_collision")
THIGHS = ("thigh_collision1", "thigh_collision2")
CALVES = ("calf_collision1", "calf_collision2", "calf_collision3")
N_CAP_SAMPLES = 9          # points along a capsule axis (capsule vs box, disk vs capsule)
N_RIM = 24                 # angles on each disk rim (disk vs box, disk vs disk)
N_DISK_PTS = 2 * N_RIM + 1  # both rims + the centre
CAP_CAP, CAP_BOX, DISK_BOX, DISK_CAP, DISK_DISK = 0, 1, 2, 3, 4
KIND_NAMES = ("cap_cap", "cap_box", "disk_box", "disk_cap", "disk_disk")

# Leg pairs: non-diagonal neighbours (left-right and same side) and the diagonals.
NEIGHBOUR_LEGS = (("FL", "FR"), ("RL", "RR"), ("FL", "RL"), ("FR", "RR"))
DIAGONAL_LEGS = (("FL", "RR"), ("FR", "RL"))

# Barrier radius per RR 9.2 category (m). RR: r = 0.04 m, but "r must sit below the stance gap (or the
# pair gets its own r)". Minimum gap per category at the default stance (this module on dhav1w.xml,
# tests/test_rew_self_collision.py): trunk-thigh 0.0336 (capsule estimate; the exact box gap is 0.042),
# trunk-calf 0.109, trunk-wheel 0.201, calf-hip 0.194, thigh-thigh 0.267, calf-calf 0.273, wheel-wheel
# 0.341, wheel-calf 0.305. With the hips 10 deg inward (the edge of RR 7.4's free band) trunk-thigh is
# 0.025 m and 0.021 m at 0.25 rad (v2's hip p99), so trunk-thigh gets its own r = 0.02: the stance and the
# free band pay 0, the 24 deg hip clip inward (0.008 m) pays 0.36 per thigh capsule. Every other category
# keeps RR's 0.04. Not yet checked against logged poses (RR 9.2 asks for < 1 % of normal-driving steps).
PAIR_R = {
    "trunk-thigh": 0.02,
    "trunk-calf": 0.04,
    "trunk-wheel": 0.04,
    "calf-hip": 0.04,
    "thigh-thigh": 0.04,
    "calf-calf": 0.04,
    "wheel-wheel": 0.04,
    "wheel-calf": 0.04,
}


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by unit quaternions q (w, x, y, z); broadcasts over leading dims."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_rotate(torch.cat([q[..., :1], -q[..., 1:]], dim=-1), v)


# --------------------------------------------------------------------------- primitive distances
def seg_seg(p1, d1, p2, d2, eps: float = 1e-12):
    """Closest distance between segments p1 + s d1 and p2 + t d2 (s, t in [0, 1])."""
    r = p1 - p2
    a = (d1 * d1).sum(-1).clamp_min(eps)
    e = (d2 * d2).sum(-1).clamp_min(eps)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = (a * e - b * b).clamp_min(eps)
    s = ((b * f - c * e) / den).clamp(0, 1)
    t = ((b * s + f) / e).clamp(0, 1)
    s = ((b * t - c) / a).clamp(0, 1)
    return torch.linalg.norm(p1 + d1 * s[..., None] - (p2 + d2 * t[..., None]), dim=-1)


def point_box_signed(p, c, half):
    """Signed distance from points p [..., 3] to axis-aligned boxes (centre c, half sizes) [..., 3]."""
    d = (p - c).abs() - half
    outside = torch.linalg.norm(d.clamp_min(0.0), dim=-1)
    inside = d.max(dim=-1).values.clamp_max(0.0)
    return outside + inside


def disk_point(c, n, R: float, t: float, p):
    """Distance from points p to a disk (centre c, unit normal n, radius R, half-thickness t); < 0 inside."""
    v = p - c
    vn = (v * n).sum(-1)
    vp = torch.linalg.norm(v - vn[..., None] * n, dim=-1)
    out = torch.sqrt((vp - R).clamp_min(0) ** 2 + (vn.abs() - t).clamp_min(0) ** 2)
    inside = torch.minimum(R - vp, t - vn.abs())
    return torch.where((vp <= R) & (vn.abs() <= t), -inside, out)


def disk_basis(n):
    """In-plane unit vectors (u, v) of a disk with unit normal n."""
    ex = torch.zeros_like(n)
    ex[..., 0] = 1.0
    ey = torch.zeros_like(n)
    ey[..., 1] = 1.0
    ref = torch.where(n[..., :1].abs() < 0.9, ex, ey)
    u = torch.nn.functional.normalize(torch.cross(n, ref, dim=-1), dim=-1)
    v = torch.cross(n, u, dim=-1)
    return u, v


def cap_samples(p, d):
    s = torch.linspace(0.0, 1.0, N_CAP_SAMPLES, device=p.device, dtype=p.dtype)
    return p[..., None, :] + d[..., None, :] * s[:, None]


# --------------------------------------------------------------------------- the pair set
class SelfClearance:
    """Geom tables and the RR 9.2 pair list, built once from the robot's geom names, types and sizes.

    ``gaps(pos_w, quat_w, base_pos, base_quat)`` -> (B, P) surface gaps (m, < 0 = overlap), P = len(pairs).
    ``pos_w``/``quat_w`` are the robot's geom poses (B, G, 3/4) in the order of ``geom_names``.
    """

    def __init__(self, geom_names, geom_type, geom_size, geom_pos_local=None, geom_body_is_base=None):
        names = [n.split("/")[-1] for n in geom_names]
        idx = {n: i for i, n in enumerate(names)}
        self.geom_index = idx
        # moving geoms (capsules and disks): one row each in the gathered tables
        self.rows: list[int] = []           # geom index of each row
        self.row_axis: list[int] = []       # local axis of each row (0, 1, 2)
        self.row_half: list[float] = []     # capsule half-length / disk half-thickness
        self.row_rad: list[float] = []      # capsule radius / disk radius
        row_of: dict[str, int] = {}

        def add_cap(name):
            i = idx[name]
            sz = [float(x) for x in geom_size[i]]
            if geom_type[i] == "box":
                ax = max(range(3), key=lambda k: sz[k])
                o = [sz[k] for k in range(3) if k != ax]
                half, rad = sz[ax], math.hypot(o[0], o[1])
            else:  # cylinder / capsule: (radius, half-length) along local z
                ax, half, rad = 2, sz[1], sz[0]
            row_of[name] = len(self.rows)
            self.rows.append(i)
            self.row_axis.append(ax)
            self.row_half.append(half)
            self.row_rad.append(rad)

        def add_disk(name):
            i = idx[name]
            sz = [float(x) for x in geom_size[i]]
            row_of[name] = len(self.rows)
            self.rows.append(i)
            self.row_axis.append(2)
            self.row_half.append(sz[1])
            self.row_rad.append(sz[0])

        for leg in LEGS:
            for g in THIGHS + CALVES + ("hip_collision",):
                add_cap(f"{leg}_{g}")
            add_disk(f"{leg}_wheel_collision")
        # trunk boxes: fixed, axis-aligned in the base frame
        self.boxes: list[tuple[float, ...]] = []
        box_of = {}
        for b in TRUNK_BOXES:
            i = idx[b]
            c = [0.0, 0.0, 0.0] if geom_pos_local is None else [float(x) for x in geom_pos_local[i]]
            h = [float(x) for x in geom_size[i][:3]]
            box_of[b] = len(self.boxes)
            self.boxes.append(tuple(c + h))

        pairs: list[tuple[int, int, int, str, str]] = []   # (kind, a, b, category, name)

        def side_boxes(leg):
            s = SIDE[leg]
            return ("trunk_collision", f"trunk_front_{s}_collision", f"trunk_rear_{s}_collision")

        for leg in LEGS:
            for b in side_boxes(leg):
                for th in THIGHS:
                    pairs.append((CAP_BOX, row_of[f"{leg}_{th}"], box_of[b], "trunk-thigh", f"{leg}_{th}~{b}"))
                for cf in CALVES:
                    pairs.append((CAP_BOX, row_of[f"{leg}_{cf}"], box_of[b], "trunk-calf", f"{leg}_{cf}~{b}"))
                pairs.append((DISK_BOX, row_of[f"{leg}_wheel_collision"], box_of[b], "trunk-wheel",
                              f"{leg}_wheel_collision~{b}"))
            for cf in CALVES:
                pairs.append((CAP_CAP, row_of[f"{leg}_{cf}"], row_of[f"{leg}_hip_collision"], "calf-hip",
                              f"{leg}_{cf}~{leg}_hip_collision"))
        for a, b in NEIGHBOUR_LEGS + DIAGONAL_LEGS:
            for ta in THIGHS:
                for tb in THIGHS:
                    pairs.append((CAP_CAP, row_of[f"{a}_{ta}"], row_of[f"{b}_{tb}"], "thigh-thigh",
                                  f"{a}_{ta}~{b}_{tb}"))
        for a, b in NEIGHBOUR_LEGS:
            for ca in CALVES:
                for cb in CALVES:
                    pairs.append((CAP_CAP, row_of[f"{a}_{ca}"], row_of[f"{b}_{cb}"], "calf-calf",
                                  f"{a}_{ca}~{b}_{cb}"))
        for a, b in NEIGHBOUR_LEGS + DIAGONAL_LEGS:
            pairs.append((DISK_DISK, row_of[f"{a}_wheel_collision"], row_of[f"{b}_wheel_collision"], "wheel-wheel",
                          f"{a}_wheel_collision~{b}_wheel_collision"))
        for a, b in NEIGHBOUR_LEGS:
            for w, c in ((a, b), (b, a)):
                for cf in CALVES:
                    pairs.append((DISK_CAP, row_of[f"{w}_wheel_collision"], row_of[f"{c}_{cf}"], "wheel-calf",
                                  f"{w}_wheel_collision~{c}_{cf}"))
        self.pairs = pairs
        self.names = [p[4] for p in pairs]
        self.categories = [p[3] for p in pairs]
        self.pair_r = [PAIR_R[p[3]] for p in pairs]
        self._dev_cache: dict = {}

    # ------------------------------------------------------------------ tensors on a device
    def tables(self, device, dtype=torch.float32) -> dict:
        key = (str(device), dtype)
        t = self._dev_cache.get(key)
        if t is None:
            mk = lambda x, dt=dtype: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
            kinds = [p[0] for p in self.pairs]
            t = {
                "rows": mk(self.rows, torch.long),
                "axis": mk(self.row_axis, torch.long),
                "half": mk(self.row_half),
                "rad": mk(self.row_rad),
                "boxes": mk(self.boxes),
                "pairs": mk([[p[0], p[1], p[2]] for p in self.pairs], torch.long),
                "pair_r": mk(self.pair_r),
                "by_kind": {k: mk([i for i, kk in enumerate(kinds) if kk == k], torch.long) for k in range(5)},
            }
            self._dev_cache[key] = t
        return t

    def frames(self, pos_w, quat_w, base_pos, base_quat):
        """(centre (B, R, 3), unit axis (B, R, 3)) of every capsule / disk row in the base frame."""
        t = self.tables(pos_w.device, pos_w.dtype)
        p = pos_w[:, t["rows"]]
        q = quat_w[:, t["rows"]]
        e = torch.nn.functional.one_hot(t["axis"], 3).to(p.dtype).expand_as(p)
        ax_w = quat_rotate(q, e)
        bq = base_quat[:, None, :].expand(q.shape)
        c_b = quat_rotate_inv(bq, p - base_pos[:, None, :])
        a_b = quat_rotate_inv(bq, ax_w)
        return c_b.contiguous(), a_b.contiguous()

    def gaps(self, pos_w, quat_w, base_pos, base_quat) -> torch.Tensor:
        c_b, a_b = self.frames(pos_w, quat_w, base_pos, base_quat)
        from xterra_loco.mjlab.tasks.velocity.mdp import _numba_gaps

        fused = _numba_gaps.try_self_gaps(self, c_b, a_b)
        if fused is not None:
            return fused
        return self.gaps_from_frames(c_b, a_b)

    def gaps_from_frames(self, c_b: torch.Tensor, a_b: torch.Tensor) -> torch.Tensor:
        """Torch reference: (B, P) gaps from the base-frame row frames (same math as the Numba kernel)."""
        t = self.tables(c_b.device, c_b.dtype)
        B, P = c_b.shape[0], t["pairs"].shape[0]
        out = torch.empty(B, P, device=c_b.device, dtype=c_b.dtype)
        half, rad, boxes = t["half"], t["rad"], t["boxes"]

        def seg(rows):  # capsule segment start and direction
            c, a, h = c_b[:, rows], a_b[:, rows], half[rows][None, :, None]
            return c - a * h, 2.0 * a * h

        for kind, ids in t["by_kind"].items():
            if ids.numel() == 0:
                continue
            pr = t["pairs"][ids]
            ia, ib = pr[:, 1], pr[:, 2]
            if kind == CAP_CAP:
                p1, d1 = seg(ia)
                p2, d2 = seg(ib)
                g = seg_seg(p1, d1, p2, d2) - rad[ia] - rad[ib]
            elif kind == CAP_BOX:
                p1, d1 = seg(ia)
                pts = cap_samples(p1, d1)                                   # (B, K, S, 3)
                bx = boxes[ib]
                sd = point_box_signed(pts, bx[None, :, None, :3], bx[None, :, None, 3:])
                g = sd.min(dim=-1).values - rad[ia]
            elif kind == DISK_BOX:
                pts = self._disk_pts(c_b[:, ia], a_b[:, ia], rad[ia], half[ia])
                bx = boxes[ib]
                g = point_box_signed(pts, bx[None, :, None, :3], bx[None, :, None, 3:]).min(dim=-1).values
            elif kind == DISK_CAP:
                p1, d1 = seg(ib)
                pts = cap_samples(p1, d1)
                g = self._disk_dist(c_b[:, ia], a_b[:, ia], rad[ia], half[ia], pts).min(dim=-1).values - rad[ib]
            else:  # DISK_DISK: both rims + centre of disk a against disk b
                pts = self._disk_pts(c_b[:, ia], a_b[:, ia], rad[ia], half[ia])
                g = self._disk_dist(c_b[:, ib], a_b[:, ib], rad[ib], half[ib], pts).min(dim=-1).values
            out[:, ids] = g
        return out

    @staticmethod
    def _disk_pts(c, n, R, t):
        u, v = disk_basis(n)
        th = torch.arange(N_RIM, device=c.device, dtype=c.dtype) * (2.0 * math.pi / N_RIM)
        Rr = R[None, :, None, None]
        rim = c[..., None, :] + Rr * (torch.cos(th)[:, None] * u[..., None, :] + torch.sin(th)[:, None] * v[..., None, :])
        tn = t[None, :, None, None] * n[..., None, :]
        return torch.cat([rim + tn, rim - tn, c[..., None, :]], dim=-2)

    @staticmethod
    def _disk_dist(c, n, R, t, p):
        """Distance from points p (B, K, S, 3) to the disks (c, n: (B, K, 3); R, t: (K,))."""
        v = p - c[..., None, :]
        vn = (v * n[..., None, :]).sum(-1)
        vp = torch.linalg.norm(v - vn[..., None] * n[..., None, :], dim=-1)
        Rr, tt = R[None, :, None], t[None, :, None]
        out = torch.sqrt((vp - Rr).clamp_min(0) ** 2 + (vn.abs() - tt).clamp_min(0) ** 2)
        inside = torch.minimum(Rr - vp, tt - vn.abs())
        return torch.where((vp <= Rr) & (vn.abs() <= tt), -inside, out)


def from_mj_model(m, geom_ids=None, geom_names=None) -> SelfClearance:
    """Build from a MuJoCo ``MjModel``. ``geom_ids``: the robot's geom ids (default: every named geom);
    ``geom_names``: their names (default: from the model). Rows of ``pos_w``/``quat_w`` must follow
    ``geom_ids``."""
    import mujoco

    if geom_ids is None:
        geom_ids = [g for g in range(m.ngeom) if m.geom(g).name]
    if geom_names is None:
        geom_names = [m.geom(g).name for g in geom_ids]
    types = ["box" if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else "cylinder" for g in geom_ids]
    sizes = [m.geom_size[g].tolist() for g in geom_ids]
    local = [m.geom_pos[g].tolist() for g in geom_ids]
    return SelfClearance(geom_names, types, sizes, geom_pos_local=local)


def barrier(gaps: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """RR 9.2: sum_pairs min((relu(r - gap) / r)^2, 4) + 0.5 sum_pairs [gap <= 0]; r per pair (P,)."""
    return (((r - gaps).clamp_min(0.0) / r) ** 2).clamp(max=4.0).sum(-1) + 0.5 * (gaps <= 0.0).float().sum(-1)
