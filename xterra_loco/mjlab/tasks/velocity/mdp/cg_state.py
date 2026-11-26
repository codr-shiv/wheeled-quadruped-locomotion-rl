"""True-state CG, contact and leg geometry, computed once per env step (privileged).

Everything here reads the simulator directly. It feeds the reward terms (``rewards.py``), the
critic's privileged inputs and the P2 predictor's labels (``observations.py``), the monitors and
the curriculum. Nothing here reaches the actor: the actor's own estimate of the same quantities is
``rl/cg_physics.py`` (formulas on its own input) plus the learned predictor P2.

Ported from ``gallop_experiment`` (``cg_terms.cg_state`` and helpers from ``finetune10`` /
``gallop_terms``) and extended for the one-shot plan (2026-11-23):

* ``h_min``: half the CG height of the default stance WITH this env's payload (requirement 3);
* ``support``: signed distance of the CG to the quad of the four wheel contact points (requirement 9);
* ``knee_dz``: knee height above the hip in the base frame (requirement 2, front thighs);
* ``wheel_pair_d``: the six wheel-centre distances (requirement 10);
* ``self_gap``: capsule surface gaps between legs and leg-to-trunk (requirement 8).

CG band (limit curves): ``band(env)`` is an ``rl.cg_physics.CgBand`` loaded from the JSON file in
``$XTERRA_CG_BAND`` (written by ``scripts/cg_band_watch.py`` during training) and re-read when the
file changes; otherwise the measured starting table.

Curriculum stage: the one-shot stage machine (``curriculums.one_shot_stage``) keeps
``env._xt_speed_stage = {"stage": 1..5, ...}`` (the ``_xt_speed`` prefix makes the runner save it).
``stage(env)`` returns 5 (everything on) when no stage machine runs (play, tests).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from xterra_loco.mjlab.tasks.velocity.mdp import _numba_gaps, _numba_geom

G = 9.81
WHEEL_R = 0.086
LEGS = ("FL", "FR", "RL", "RR")
_ROBOT = SceneEntityCfg("robot")
SAME_SIDE = ((0, 2), (1, 3))  # FL-RL, FR-RR
CROSS = ((0, 1), (2, 3), (0, 3), (1, 2))
WHEEL_PAIRS = SAME_SIDE + CROSS
# Self-collision capsules (radius, m): thigh and calf links are ~3 cm thick boxes / cylinders.
THIGH_R = 0.02
CALF_R = 0.02
TRUNK_HALF = (0.1781, 0.10, 0.057)  # trunk_collision box half sizes (dhav1w.xml)


# --------------------------------------------------------------------------- stage
def stage(env) -> int:
    st = getattr(env, "_xt_speed_stage", None)
    return int(st["stage"]) if st else 5


def stage_on(env, first_stage: int) -> float:
    """1.0 once the one-shot curriculum has reached ``first_stage``, else 0.0."""
    return 1.0 if stage(env) >= first_stage else 0.0


# --------------------------------------------------------------------------- small helpers
def body_ids(env, asset, attr: str, suffix: str) -> list[int]:
    ids = getattr(env, attr, None)
    if ids is None:
        ids = [asset.find_bodies(f"{leg}_{suffix}")[0][0] for leg in LEGS]
        setattr(env, attr, ids)
    return ids


def to_base(quat: torch.Tensor, vec_w: torch.Tensor) -> torch.Tensor:
    """World vectors (B, K, 3) into the base frame of ``quat`` (B, 4)."""
    B, K = vec_w.shape[:2]
    return quat_apply_inverse(quat.unsqueeze(1).expand(B, K, 4).reshape(-1, 4), vec_w.reshape(-1, 3)).reshape(B, K, 3)


def seg_seg_dist(p1, q1, p2, q2, eps: float = 1e-9) -> torch.Tensor:
    """Closest distance between segments p1-q1 and p2-q2 (batched, [..., 3])."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1).clamp(min=eps)
    e = (d2 * d2).sum(-1).clamp(min=eps)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = (a * e - b * b).clamp(min=eps)
    s = ((b * f - c * e) / den).clamp(0.0, 1.0)
    t = ((b * s + f) / e).clamp(0.0, 1.0)
    s = ((b * t - c) / a).clamp(0.0, 1.0)
    return ((p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])).norm(dim=-1)


def point_seg_dist(p, a, b, eps: float = 1e-9) -> torch.Tensor:
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=eps)).clamp(0.0, 1.0)
    return (p - (a + ab * t[..., None])).norm(dim=-1)


def point_box_dist(p_b: torch.Tensor, half=TRUNK_HALF) -> torch.Tensor:
    """Distance from base-frame points (..., 3) to the trunk box centred at the base origin (0 inside)."""
    h = torch.tensor(half, device=p_b.device, dtype=p_b.dtype)
    return (p_b.abs() - h).clamp(min=0.0).norm(dim=-1)


def whole_body_com_state(asset) -> tuple[torch.Tensor, torch.Tensor]:
    """``(com_pos_w [B, 3], com_lin_vel_w [B, 3])`` of the WHOLE robot (payload included).

    Position from MuJoCo's ``subtree_com`` at the root; velocity as total momentum / total mass.
    ``model.body_mass`` may or may not carry a world dimension (randomised or not).
    """
    data = asset.data
    com_pos_w = data.data.subtree_com[:, data.indexing.root_body_id]
    body_mass = data.model.body_mass
    mass = body_mass[data.indexing.body_ids].unsqueeze(0) if body_mass.ndim == 1 else body_mass[:, data.indexing.body_ids]
    mass = mass.unsqueeze(-1)
    com_vel_w = (data.body_com_lin_vel_w * mass).sum(dim=1) / mass.sum(dim=1).clamp(min=1e-6)
    return com_pos_w, com_vel_w


def wheel_friction(env) -> torch.Tensor:
    """Sliding friction of each wheel geom, (B, 4) in FL FR RL RR order."""
    ids = getattr(env, "_xt_wheel_geom_ids", None)
    if ids is None:
        a = env.scene["robot"]
        cfg = SceneEntityCfg("robot", geom_names=tuple(f"{leg}_wheel_collision" for leg in LEGS), preserve_order=True)
        cfg.resolve(env.scene)
        ids = a.indexing.geom_ids[cfg.geom_ids]
        env._xt_wheel_geom_ids = ids
    fr = env.sim.model.geom_friction
    if fr.ndim == 2:
        return fr[ids, 0].unsqueeze(0).expand(env.num_envs, 4)
    return fr[:, ids, 0]


def substep_contact(force_history: torch.Tensor, thresh: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4, H, 3) force over the H physics substeps of one control step -> (mean force (B, 4, 3),
    fraction of substeps with |F| > thresh (B, 4)). Single-substep readings flicker, so P2 labels
    use these averages."""
    mag = force_history.norm(dim=-1)
    return force_history.mean(dim=2), (mag > thresh).float().mean(dim=2)


@lru_cache(maxsize=1)
def stance_leg_moment() -> tuple[float, float, float]:
    """(sum of leg-body masses, sum of mass x COM height above the ground, base-origin height)
    in the default stance, from the MJCF (legs are not randomised; the base is)."""
    from pathlib import Path

    import mujoco

    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

    m = mujoco.MjModel.from_xml_path(str(Path(dc.__file__).resolve().parent / "xmls" / "dhav1w.xml"))
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[2] = 1.0
    d.qpos[3] = 1.0
    for name, q in dc.INIT_STATE.joint_pos.items():
        if "*" in name:
            continue
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    wheel_z = [d.xpos[m.body(f"{leg}_wheel").id][2] for leg in LEGS]
    ground = sum(wheel_z) / 4.0 - WHEEL_R
    base = m.body("base").id
    mass, moment = 0.0, 0.0
    for b in range(1, m.nbody):
        if b == base:
            continue
        mass += float(m.body_mass[b])
        moment += float(m.body_mass[b]) * float(d.xipos[b][2] - ground)
    return mass, moment, float(d.xpos[base][2] - ground)


def stance_cg_height(env) -> torch.Tensor:
    """h0 (B,): CG height above the ground of the default stance with each env's CURRENT base mass
    and base COM (payload). Recomputed every step, so payload resampling is followed."""
    a = env.scene["robot"]
    base = int(a.indexing.root_body_id)
    leg_m, leg_mz, base_z = stance_leg_moment()
    bm = env.sim.model.body_mass
    bi = env.sim.model.body_ipos
    mb = bm[:, base] if bm.ndim == 2 else bm[base].expand(env.num_envs)
    zb = bi[:, base, 2] if bi.ndim == 3 else bi[base, 2].expand(env.num_envs)
    return (leg_mz + mb * (base_z + zb)) / (leg_m + mb)


# --------------------------------------------------------------------------- CG band
def band(env):
    from xterra_loco.mjlab.rl.cg_physics import CgBand

    b = getattr(env, "_xt_cg_band", None)
    if b is None:
        b = CgBand().to(env.device)
        env._xt_cg_band = b
        env._xt_cg_band_src = (None, None)
    path = os.environ.get("XTERRA_CG_BAND")
    if path and (env.common_step_counter % 500 == 0 or env._xt_cg_band_src[0] is None):
        try:
            mt = os.path.getmtime(path)
            if env._xt_cg_band_src != (path, mt):
                t = json.load(open(path))
                b.set_table(t["v"], t["h_safe"], t["h_limit"], t.get("h_lo"))
                env._xt_cg_band_src = (path, mt)
                env._xt_cg_band_version = int(t.get("version", 0))
                print(f"[cg] band table loaded from {path} (version {env._xt_cg_band_version})", flush=True)
        except (OSError, ValueError, KeyError) as e:
            print(f"[cg] band table {path} not readable ({e}); keeping the current one", flush=True)
            env._xt_cg_band_src = (path, -1.0)
    return b


# --------------------------------------------------------------------------- the state
def cg_state(env, sensor_name: str = "wheels_ground_contact") -> dict[str, torch.Tensor]:
    """True CG / contact / leg-geometry quantities, computed once per env step."""
    key = int(env.common_step_counter)
    cached = getattr(env, "_xt_cg_state", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    a = env.scene["robot"]
    root = int(a.indexing.root_body_id)
    quat = a.data.root_link_quat_w
    pos = a.data.root_link_pos_w
    B = quat.shape[0]
    up_b = -a.data.projected_gravity_b
    # CG (robot + payload)
    cg_w = env.sim.data.subtree_com[:, root]
    # bodies
    wid = body_ids(env, a, "_xt_wheel_ids", "wheel")
    kid = body_ids(env, a, "_xt_calf_ids", "calf_link")  # calf_link origin = knee joint
    tid = body_ids(env, a, "_xt_thigh_ids", "thigh_link")  # thigh_link origin = hip-pitch joint
    w_w = a.data.body_link_pos_w[:, wid]
    k_w = a.data.body_link_pos_w[:, kid]
    t_w = a.data.body_link_pos_w[:, tid]
    # flat-ground contact point under each wheel centre
    c_w = w_w.clone()
    c_w[..., 2] -= WHEEL_R
    sensor = env.scene[sensor_name]
    found = sensor.data.found.reshape(B, 4) > 0
    F_w = -sensor.data.force.reshape(B, 4, 3)  # force ON the wheel (the sensor reports the reaction)
    hist = getattr(sensor.data, "force_history", None)
    if hist is not None:
        Fm_w, contact_frac = substep_contact(hist.reshape(B, 4, -1, 3))
    else:
        Fm_w, contact_frac = None, found.float()
    # frame changes, force components, support margin, knee height, wheel pairs: one Numba kernel
    # with XT_NUMBA=1, else the torch reference
    geo = _numba_geom.try_geometry(quat, pos, up_b, cg_w, w_w, k_w, t_w, F_w, Fm_w, WHEEL_R)
    if geo is None:
        geo = _geom_torch(quat, pos, up_b, cg_w, w_w, k_w, t_w, c_w, F_w, Fm_w)
    cg_b, cg_proj = geo["cg_b"], geo["cg_proj"]
    w_b, k_b, t_b, c_b = geo["w_b"], geo["k_b"], geo["t_b"], geo["c_b"]
    fn, f_head, f_side = geo["fn"], geo["f_head"], geo["f_side"]
    fn_l, fhead_l, fside_l = geo["fn_l"], geo["fhead_l"], geo["fside_l"]
    # ground under the robot: mean contact-point height of the wheels in contact
    nf = found.float()
    zc = c_w[..., 2]
    ground = torch.where(nf.sum(1) > 0, (zc * nf).sum(1) / nf.sum(1).clamp(min=1.0), zc.mean(1))
    h = torch.nan_to_num(cg_w[:, 2] - ground, nan=0.35)
    # mass and friction
    bm = env.sim.model.body_mass
    ids = a.indexing.body_ids
    mass = bm[:, ids].sum(1) if bm.dim() == 2 else bm[ids].sum().expand(B)
    mu_w = wheel_friction(env)
    mu = mu_w.mean(1)
    # velocity, yaw rate, accelerations (finite difference, EMA)
    v_b = a.data.root_link_lin_vel_b
    wz = a.data.root_link_ang_vel_b[:, 2]
    prev = getattr(env, "_xt_cg_prev_v", None)
    if prev is None or prev.shape[0] != B:
        prev = v_b[:, :2].clone()
        env._xt_cg_acc = torch.zeros(B, 2, device=env.device)
    acc_raw = (v_b[:, :2] - prev) / env.step_dt
    acc_raw = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(acc_raw), acc_raw)
    acc_raw = torch.nan_to_num(acc_raw, nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
    env._xt_cg_acc = torch.nan_to_num(0.7 * env._xt_cg_acc + 0.3 * acc_raw, nan=0.0)
    env._xt_cg_prev_v = torch.nan_to_num(v_b[:, :2], nan=0.0).clone()
    a_x = env._xt_cg_acc[:, 0]
    a_c = v_b[:, 0] * wz
    # support geometry (base frame, small-tilt)
    y_left = 0.5 * (c_b[:, 0, 1] + c_b[:, 2, 1])
    y_right = 0.5 * (c_b[:, 1, 1] + c_b[:, 3, 1])
    x_front = 0.5 * (c_b[:, 0, 0] + c_b[:, 1, 0])
    x_rear = 0.5 * (c_b[:, 2, 0] + c_b[:, 3, 0])
    d_left, d_right = y_left - cg_b[:, 1], cg_b[:, 1] - y_right
    d_front, d_rear = x_front - cg_b[:, 0], cg_b[:, 0] - x_rear
    d_out = torch.where(a_c > 0, d_right, d_left).clamp(min=0.02)
    r_lat = torch.nan_to_num(a_c.abs() * h / (G * d_out), nan=0.0, posinf=5.0).clamp(max=5.0)
    d_lon = torch.where(a_x < 0, d_front, d_rear).clamp(min=0.02)
    r_lon = torch.nan_to_num(a_x.abs() * h / (G * d_lon), nan=0.0, posinf=5.0).clamp(max=5.0)
    support = geo["support"]
    fnp = fn.clamp(min=0.0)
    ltr = ((fnp[:, 0] + fnp[:, 2]) - (fnp[:, 1] + fnp[:, 3])) / fnp.sum(1).clamp(min=1.0)
    ft = torch.stack([f_head, f_side], -1).norm(dim=-1)
    fuse = ft / (mu_w * fnp + 1.0)
    lo, hs, hl = band(env)(v_b[:, 0])
    h_min = 0.5 * stance_cg_height(env)
    # leg geometry
    knee_dz = geo["knee_dz"]  # > 0: knee above the hip-pitch joint (thigh above parallel)
    wheel_pair_d = geo["wheel_pair_d"]
    self_gap = _self_gaps(t_b, k_b, w_b)
    st = dict(cg_b=cg_b, cg_proj=cg_proj, h=h, found=found, fn=fn, f_head=f_head, f_side=f_side, mass=mass, mu=mu,
              fn_l=fn_l, fhead_l=fhead_l, fside_l=fside_l, contact_frac=contact_frac,
              v_b=v_b, wz=wz, a_x=a_x, a_c=a_c, r_lat=r_lat, r_lon=r_lon, ltr=ltr, fuse=fuse,
              h_lo=lo, h_safe=hs, h_limit=hl, n_contact=nf.sum(1), h_min=h_min, support=support,
              c_b=c_b, w_b=w_b, k_b=k_b, t_b=t_b, knee_dz=knee_dz, wheel_pair_d=wheel_pair_d, self_gap=self_gap)
    env._xt_cg_state = (key, st)
    return st


def _geom_torch(quat, pos, up_b, cg_w, w_w, k_w, t_w, c_w, F_w, Fm_w=None) -> dict[str, torch.Tensor]:
    """Torch reference of the per-step geometry (``_numba_geom.geometry`` computes the same ``KEYS``):
    points into the base frame, wheel forces as (normal, heading, side), CG projection, support margin,
    knee height, wheel-pair distances. F_w = force ON the wheel; Fm_w = substep-mean sensor READING or None."""
    from xterra_loco.mjlab.rl.cg_physics import support_margin

    B = quat.shape[0]
    cg_b = quat_apply_inverse(quat, cg_w - pos)
    rel = lambda x: to_base(quat, x - pos.unsqueeze(1))  # noqa: E731
    w_b, k_b, t_b, c_b = rel(w_w), rel(k_w), rel(t_w), rel(c_w)
    F_b = to_base(quat, F_w)
    u4 = up_b.unsqueeze(1).expand(B, 4, 3)
    fn = (F_b * u4).sum(-1)
    hx = torch.zeros_like(up_b)
    hx[:, 0] = 1.0
    hx = hx - (hx * up_b).sum(-1, keepdim=True) * up_b
    hx = hx / hx.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    hy = torch.cross(up_b, hx, dim=-1)
    f_head = (F_b * hx.unsqueeze(1)).sum(-1)
    f_side = (F_b * hy.unsqueeze(1)).sum(-1)
    if Fm_w is not None:
        Fm_b = to_base(quat, -Fm_w)
        fn_l = (Fm_b * u4).sum(-1)
        fhead_l = (Fm_b * hx.unsqueeze(1)).sum(-1)
        fside_l = (Fm_b * hy.unsqueeze(1)).sum(-1)
    else:
        fn_l, fhead_l, fside_l = fn, f_head, f_side
    cg_proj = cg_b - (cg_b * up_b).sum(-1, keepdim=True) * up_b
    support = torch.nan_to_num(support_margin(c_b[..., :2], cg_proj[:, :2]), nan=0.0)
    knee_dz = k_b[..., 2] - t_b[..., 2]
    wheel_pair_d = torch.stack([(w_b[:, i] - w_b[:, j]).norm(dim=-1) for i, j in WHEEL_PAIRS], -1)
    return dict(cg_b=cg_b, cg_proj=cg_proj, w_b=w_b, k_b=k_b, t_b=t_b, c_b=c_b, fn=fn, f_head=f_head,
                f_side=f_side, fn_l=fn_l, fhead_l=fhead_l, fside_l=fside_l, knee_dz=knee_dz,
                wheel_pair_d=wheel_pair_d, support=support)


def _self_gaps(t_b: torch.Tensor, k_b: torch.Tensor, w_b: torch.Tensor) -> torch.Tensor:
    """(B, P) capsule SURFACE gaps (m; negative = overlap) for every pair that can self-collide:

    * across legs i < j: thigh-thigh, thigh-calf, calf-thigh, calf-calf, wheel-thigh, wheel-calf
      (both ways) and wheel-wheel (spheres of the wheel radius);
    * each leg's calf (3 points) and wheel against the trunk box (its own thigh is attached there).

    With ``XT_NUMBA=1`` the same 70 gaps come from one fused Numba kernel (``_numba_gaps``); this torch
    code is the reference and the fallback.
    """
    fused = _numba_gaps.try_self_gaps(t_b, k_b, w_b)
    if fused is not None:
        return fused
    gaps = []
    for i in range(4):
        for j in range(i + 1, 4):
            ti, ki, wi, tj, kj, wj = t_b[:, i], k_b[:, i], w_b[:, i], t_b[:, j], k_b[:, j], w_b[:, j]
            gaps += [
                seg_seg_dist(ti, ki, tj, kj) - 2 * THIGH_R,
                seg_seg_dist(ti, ki, kj, wj) - THIGH_R - CALF_R,
                seg_seg_dist(ki, wi, tj, kj) - CALF_R - THIGH_R,
                seg_seg_dist(ki, wi, kj, wj) - 2 * CALF_R,
                point_seg_dist(wi, tj, kj) - WHEEL_R - THIGH_R,
                point_seg_dist(wi, kj, wj) - WHEEL_R - CALF_R,
                point_seg_dist(wj, ti, ki) - WHEEL_R - THIGH_R,
                point_seg_dist(wj, ki, wi) - WHEEL_R - CALF_R,
                (wi - wj).norm(dim=-1) - 2 * WHEEL_R,
            ]
    for i in range(4):
        for s in (0.0, 0.5, 1.0):
            gaps.append(point_box_dist(k_b[:, i] + s * (w_b[:, i] - k_b[:, i])) - CALF_R)
        gaps.append(point_box_dist(w_b[:, i]) - WHEEL_R)
    return torch.stack(gaps, -1)
