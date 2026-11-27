"""True-state CG, support geometry and leg geometry, computed once per env step (privileged).

Everything here reads the simulator directly (REWARD_REFERENCE 0.2 and 0.5: rewards use the true CG,
never the actor's estimate). It feeds the reward terms (``rewards.py``), the gates (``gates.py``), the
critic's privileged inputs and the P2 predictor's labels (``observations.py``), the terminations and
the curriculum. Nothing here reaches the actor.

What it computes (RR 0.2, 4.1, 5, 8.2, 8.3; IMPLEMENTATION_GUIDE WP5 step 2):

* **Whole-system CG** = MuJoCo's ``subtree_com`` at the robot's root body, so every child body counts,
  including the payload box the environment adds as a child of ``base`` (CP 6.2). The **total mass** is
  the sum of ``body_mass`` over the root's whole subtree (``body_rootid``), read per world, so it is
  right whether the payload is a child body or (as in v2) extra trunk mass.
* ``h``: CG height above the mean wheel-contact plane (mean contact-point height of the grounded
  wheels; of all four when none is grounded).
* ``h0``: the stance CG height **with this robot's payload**: legs at the default stance from the MJCF
  (legs are never randomised), the base and every extra child body (the payload) from the per-world
  model (mass, ``body_pos``, ``body_quat``, ``body_ipos``). Recomputed every step (it only changes at
  a reset; a moving payload slides in x/y only). Written to the blackboard as ``h0`` (xt_state).
* ``d``: horizontal distance between the trunk centre's and the CG's ground projections;
  zones 1-4 (7 cm circle, trunk box +-0.178 x +-0.10 m, quadrilateral of the four wheel contact
  points, outside it), ``r_box`` (centre to box edge along the CG's direction), ``e_box`` (distance
  outside the box), ``e_quad`` (Euclidean distance outside the quadrilateral), ``z_need`` (RR 0.4).
* Tip ratios (RR 8.2, 8.3, v2.3): wheel **lines through the current positions of both wheels of a side
  (front / rear) whether or not they touch the ground**, base frame, small-tilt, distances floored at
  2 cm. ``rho_lat = |v_x w_z| h / (g d_out)``, ``rho_lon = |LPF_0.1s(dv_x/dt)| h / (g d_fa)``.
* The CG band at the robot's speed: ``h_lo`` (table), ``h_safe``, ``h_limit`` from ``band(env)``, an
  ``rl.cg_physics.CgBand`` (owned by the model/curriculum side; the curriculum's calibration updates it
  with ``band(env).set_table(...)``; it may also be re-read from ``$XTERRA_CG_BAND``, a per-run file).
* ``h_front``: height of the trunk's front-bottom edge above the terrain under it (RR 4.4, 12.1), from
  the ``trunk_front_terrain`` height sensor when the scene has it, else above the wheel-contact plane.
* Leg geometry for the posture terms, wheel-pair distances (RR 9.3) and the RR 9.2 self-clearance gaps
  (``self_clearance.py``; fused Numba kernel with ``XT_NUMBA=1``).

All keys of the v2 version are kept (the observations read them). ``h_min`` stays h0 / 2 (v2 meaning).
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from xterra_loco.mjlab.tasks.velocity.mdp import _numba_geom

G = 9.81
WHEEL_R = 0.086
LEGS = ("FL", "FR", "RL", "RR")
_ROBOT = SceneEntityCfg("robot")
SAME_SIDE = ((0, 2), (1, 3))  # FL-RL, FR-RR
CROSS = ((0, 1), (2, 3), (0, 3), (1, 2))
WHEEL_PAIRS = SAME_SIDE + CROSS   # order of ``wheel_pair_d`` (the Numba kernel uses the same)
TRUNK_HALF = (0.1781, 0.10, 0.057)  # trunk_collision box half sizes (dhav1w.xml)
TRUNK_BOX_XY = (0.178, 0.10)        # RR 5: trunk ground projection used for the zones
CG_CIRCLE = 0.07                    # RR 5: zone 1 radius
TIP_D_FLOOR = 0.02                  # RR 8.2, 8.3
ACC_LPF_S = 0.1                     # RR 8.3
FRONT_EDGE_B = ((0.178, 0.10, -0.057), (0.178, -0.10, -0.057))   # trunk front-bottom corners (base frame)
FRONT_TERRAIN_SENSOR = "trunk_front_terrain"


# --------------------------------------------------------------------------- stage (v2 compatibility)
def stage(env) -> int:
    """1..5 (S5a-c -> 5) from the curriculum state; 5 when no curriculum runs (play, tests)."""
    st = getattr(env, "_xt_speed_curr", None)
    if st and "stage" in st:
        s = str(st["stage"])
        return int(s[1]) if len(s) >= 2 and s[1].isdigit() else 5
    st = getattr(env, "_xt_speed_stage", None)
    return int(st["stage"]) if st else 5


def stage_on(env, first_stage: int) -> float:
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


def yaw_of(quat: torch.Tensor) -> torch.Tensor:
    """Heading (rad) of (w, x, y, z) quaternions."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_yaw(yaw: torch.Tensor, vec_w: torch.Tensor) -> torch.Tensor:
    """World vectors (B, ..., 3) into the yaw-aligned frame (rotation by -yaw about z)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    while c.dim() < vec_w.dim() - 1:
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    x, y = vec_w[..., 0], vec_w[..., 1]
    return torch.stack([c * x + s * y, -s * x + c * y, vec_w[..., 2]], dim=-1)


def point_box_dist(p_b: torch.Tensor, half=TRUNK_HALF) -> torch.Tensor:
    h = torch.tensor(half, device=p_b.device, dtype=p_b.dtype)
    return (p_b.abs() - h).clamp(min=0.0).norm(dim=-1)


def _model_field(env, name: str, ids) -> torch.Tensor:
    """Per-world model field (B, len(ids), ...) whether or not it carries a world dimension."""
    f = getattr(env.sim.model, name)
    ids_t = torch.as_tensor(ids, device=f.device, dtype=torch.long)
    nd = {"body_mass": 1, "body_pos": 2, "body_quat": 2, "body_ipos": 2}[name]
    if f.dim() == nd:
        return f[ids_t].unsqueeze(0).expand(env.num_envs, *f[ids_t].shape)
    return f[:, ids_t]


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
    """(B, 4, H, 3) force over the H physics substeps -> (mean force (B, 4, 3), fraction of substeps with
    |F| > thresh (B, 4)). Single-substep readings flicker, so P2 labels use these averages."""
    mag = force_history.norm(dim=-1)
    return force_history.mean(dim=2), (mag > thresh).float().mean(dim=2)


def lpf_alpha(dt: float, tau: float) -> float:
    """EMA factor of a first-order low-pass with time constant ``tau`` at step ``dt`` (RR 0.2 LPF)."""
    return 1.0 - math.exp(-dt / tau)


# --------------------------------------------------------------------------- stance CG height h0
@lru_cache(maxsize=1)
def stance_model() -> dict:
    """Default-stance kinematics from the MJCF (legs are not randomised): leg-body mass and moment
    (mass x COM height above the ground), the base origin height, and the MJCF body names."""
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
    names = {m.body(b).name for b in range(1, m.nbody)}
    return {"leg_m": mass, "leg_mz": moment, "base_z": float(d.xpos[base][2] - ground), "names": names}


def _topology(env) -> dict:
    """Static body bookkeeping (cached): the robot root's whole subtree (global body ids) and the bodies
    that are not in the MJCF (a payload child body), each with its chain of ancestors up to the base."""
    t = getattr(env, "_xt_cg_topology", None)
    if t is not None:
        return t
    a = env.scene["robot"]
    root = int(a.indexing.root_body_id)
    m = env.sim.mj_model
    rootid = m.body_rootid
    subtree = [b for b in range(m.nbody) if int(rootid[b]) == int(rootid[root])]
    known = stance_model()["names"]
    extra, chains = [], []
    for b in subtree:
        if b == root:
            continue
        name = m.body(b).name.split("/")[-1]
        if name in known:
            continue
        chain = []          # b, parent(b), ... up to (not including) the root
        c = b
        while c != root and c > 0:
            chain.append(c)
            c = int(m.body_parentid[c])
        if c == root:
            extra.append(b)
            chains.append(chain)
    t = {"root": root, "subtree": subtree, "extra": extra, "chains": chains}
    env._xt_cg_topology = t
    return t


def stance_cg_height(env) -> torch.Tensor:
    """h0 (B,): CG height above the ground at the default stance with each robot's CURRENT payload and
    base mass (RR 4.1: 0.354 m unloaded, 0.398 m with 10 kg on the trunk top, 0.440 m at +14 cm)."""
    st = stance_model()
    top = _topology(env)
    root = top["root"]
    mb = _model_field(env, "body_mass", [root])[:, 0]
    zb = _model_field(env, "body_ipos", [root])[:, 0, 2]
    num = st["leg_mz"] + mb * (st["base_z"] + zb)
    den = st["leg_m"] + mb
    for b, chain in zip(top["extra"], top["chains"]):
        me = _model_field(env, "body_mass", [b])[:, 0]
        p = _model_field(env, "body_ipos", [b])[:, 0]
        for c in chain:   # COM of b in its ancestors' frames, up to the base (base level at stance)
            p = quat_apply(_model_field(env, "body_quat", [c])[:, 0], p) + _model_field(env, "body_pos", [c])[:, 0]
        num = num + me * (st["base_z"] + p[:, 2])
        den = den + me
    return num / den


def total_mass(env) -> torch.Tensor:
    """(B,) mass of the robot root's whole subtree (payload body included), per world."""
    return _model_field(env, "body_mass", _topology(env)["subtree"]).sum(1)


# --------------------------------------------------------------------------- CG band
def band(env):
    """The ``rl.cg_physics.CgBand`` used by the rewards (starting table = RR 4.1's measured table)."""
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


# --------------------------------------------------------------------------- pure geometry (tested on tensors)
def zone_geometry(p_xy: torch.Tensor, c_xy: torch.Tensor) -> dict[str, torch.Tensor]:
    """RR 5 zones from the CG projection ``p_xy`` (B, 2, base frame, trunk centre at 0) and the four wheel
    contact points ``c_xy`` (B, 4, 2; FL FR RL RR). Returns d, r_box, e_box, inside_box, e_quad, support
    (signed min edge distance, > 0 inside), zone (1..4, outside the quad = 4), z_need."""
    hx, hy = TRUNK_BOX_XY
    d = p_xy.norm(dim=-1)
    u = p_xy / d.clamp(min=1e-9).unsqueeze(-1)
    rx = torch.where(u[:, 0].abs() > 1e-9, hx / u[:, 0].abs().clamp(min=1e-9), torch.full_like(d, 1e9))
    ry = torch.where(u[:, 1].abs() > 1e-9, hy / u[:, 1].abs().clamp(min=1e-9), torch.full_like(d, 1e9))
    r_box = torch.minimum(rx, ry)
    out = (p_xy.abs() - torch.tensor([hx, hy], device=p_xy.device, dtype=p_xy.dtype)).clamp(min=0.0)
    e_box = out.norm(dim=-1)
    inside_box = e_box <= 0.0
    # quadrilateral FL -> FR -> RR -> RL (clockwise seen from above, x forward, y left)
    q = c_xy[:, [0, 1, 3, 2]]
    a, b = q, torch.roll(q, shifts=-1, dims=1)
    e = b - a
    r = p_xy.unsqueeze(1) - a
    elen = e.norm(dim=-1).clamp(min=1e-9)
    cross = e[..., 0] * r[..., 1] - e[..., 1] * r[..., 0]
    support = (-cross / elen).min(dim=1).values
    t = ((r * e).sum(-1) / (elen * elen)).clamp(0.0, 1.0)
    seg_d = (r - e * t.unsqueeze(-1)).norm(dim=-1).min(dim=1).values
    inside_quad = support >= 0.0
    e_quad = torch.where(inside_quad, torch.zeros_like(seg_d), seg_d)
    zone = torch.where(d <= CG_CIRCLE, 1, torch.where(inside_box, 2, 3))
    zone = torch.where(inside_quad, zone, torch.full_like(zone, 4))
    z_need = torch.where(inside_box, ((d - CG_CIRCLE) / (r_box - CG_CIRCLE).clamp(min=1e-6)).clamp(0.0, 1.0),
                         torch.ones_like(d))
    return {"d": d, "r_box": r_box, "e_box": e_box, "inside_box": inside_box, "e_quad": e_quad,
            "support": support, "zone": zone, "z_need": z_need}


def wheel_line_distances(p_xy: torch.Tensor, c_xy: torch.Tensor) -> dict[str, torch.Tensor]:
    """Signed distances (> 0 inside) from the CG projection to the four wheel lines through BOTH wheels'
    current positions (RR 8.2, 8.3 v2.3): left (FL-RL), right (FR-RR), front (FL-FR), rear (RL-RR)."""

    def line(a, b, p, inside_left: bool):
        e = a - b
        n = torch.stack([-e[:, 1], e[:, 0]], -1) if inside_left else torch.stack([e[:, 1], -e[:, 0]], -1)
        return ((p - b) * n).sum(-1) / e.norm(dim=-1).clamp(min=1e-9)

    FL, FR, RL, RR = c_xy[:, 0], c_xy[:, 1], c_xy[:, 2], c_xy[:, 3]
    return {
        "left": line(FL, RL, p_xy, inside_left=False),    # e points forward; inside (-y) is to its right
        "right": line(FR, RR, p_xy, inside_left=True),    # inside (+y) is to its left
        "front": line(FL, FR, p_xy, inside_left=True),    # e points +y; inside (-x) is to its left
        "rear": line(RL, RR, p_xy, inside_left=False),    # inside (+x) is to its right
    }


def tip_ratios(a_c: torch.Tensor, a_x: torch.Tensor, h: torch.Tensor, lines: dict) -> dict[str, torch.Tensor]:
    """rho_lat = |a_c| h / (g d_out), d_out = the outer side's line (right in a left turn, a_c = v_x w_z > 0);
    rho_lon = |a_x| h / (g d_fa), d_fa = front line when braking (a_x < 0), rear when accelerating.
    Distances floored at 2 cm (RR 8.2, 8.3)."""
    d_out = torch.where(a_c > 0, lines["right"], lines["left"]).clamp(min=TIP_D_FLOOR)
    d_fa = torch.where(a_x < 0, lines["front"], lines["rear"]).clamp(min=TIP_D_FLOOR)
    r_lat = torch.nan_to_num(a_c.abs() * h / (G * d_out), nan=0.0, posinf=5.0).clamp(max=5.0)
    r_lon = torch.nan_to_num(a_x.abs() * h / (G * d_fa), nan=0.0, posinf=5.0).clamp(max=5.0)
    return {"r_lat": r_lat, "r_lon": r_lon, "d_out": d_out, "d_fa": d_fa}


def _height_below(env, sensor_name: str, fill: float = 1.0):
    """min over the pattern of a terrain-height sensor's frame-to-ground heights (B, K); None if absent.
    Ray misses read as ``fill`` m."""
    try:
        sensor = env.scene[sensor_name]
    except (KeyError, AttributeError):
        return None
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    return torch.where(miss, torch.full_like(h, fill), h).min(dim=-1).values


# --------------------------------------------------------------------------- self-clearance
def self_clearance_model(env):
    sc = getattr(env, "_xt_self_clearance", None)
    if sc is None:
        from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance

        a = env.scene["robot"]
        gids = a.indexing.geom_ids.tolist()
        names = [n.split("/")[-1] for n in a.geom_names]
        sc = self_clearance.from_mj_model(env.sim.mj_model, geom_ids=gids, geom_names=names)
        env._xt_self_clearance = sc
    return sc


# --------------------------------------------------------------------------- the state
def cg_state(env, sensor_name: str = "wheels_ground_contact") -> dict[str, torch.Tensor]:
    """True CG / contact / leg-geometry quantities, computed once per env step (cached on the step)."""
    key = int(env.common_step_counter)
    cached = getattr(env, "_xt_cg_state", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    a = env.scene["robot"]
    root = int(a.indexing.root_body_id)
    quat = a.data.root_link_quat_w
    pos = a.data.root_link_pos_w
    B = quat.shape[0]
    dt = float(env.step_dt)
    fresh = env.episode_length_buf <= 1
    up_b = -a.data.projected_gravity_b
    cg_w = env.sim.data.subtree_com[:, root]           # robot + every child body (payload)
    wid = body_ids(env, a, "_xt_wheel_ids", "wheel")
    kid = body_ids(env, a, "_xt_calf_ids", "calf_link")    # calf_link origin = knee joint
    tid = body_ids(env, a, "_xt_thigh_ids", "thigh_link")  # thigh_link origin = hip-pitch joint
    w_w = a.data.body_link_pos_w[:, wid]
    k_w = a.data.body_link_pos_w[:, kid]
    t_w = a.data.body_link_pos_w[:, tid]
    c_w = w_w.clone()
    c_w[..., 2] -= WHEEL_R                               # flat-ground contact point under each wheel centre
    sensor = env.scene[sensor_name]
    found = sensor.data.found.reshape(B, 4) > 0
    F_w = -sensor.data.force.reshape(B, 4, 3)            # force ON the wheel
    hist = getattr(sensor.data, "force_history", None)
    if hist is not None:
        Fm_w, contact_frac = substep_contact(hist.reshape(B, 4, -1, 3))
    else:
        Fm_w, contact_frac = None, found.float()
    geo = _numba_geom.try_geometry(quat, pos, up_b, cg_w, w_w, k_w, t_w, F_w, Fm_w, WHEEL_R)
    if geo is None:
        geo = _geom_torch(quat, pos, up_b, cg_w, w_w, k_w, t_w, c_w, F_w, Fm_w)
    cg_b, cg_proj = geo["cg_b"], geo["cg_proj"]
    w_b, k_b, t_b, c_b = geo["w_b"], geo["k_b"], geo["t_b"], geo["c_b"]
    fn, f_head, f_side = geo["fn"], geo["f_head"], geo["f_side"]
    # ground under the robot: mean contact-point height of the grounded wheels (all four if none)
    nf = found.float()
    zc = c_w[..., 2]
    ground = torch.where(nf.sum(1) > 0, (zc * nf).sum(1) / nf.sum(1).clamp(min=1.0), zc.mean(1))
    h = torch.nan_to_num(cg_w[:, 2] - ground, nan=0.35)
    mass = total_mass(env)
    h0 = stance_cg_height(env)
    mu_w = wheel_friction(env)
    # velocities: base frame (v2 keys) and yaw-aligned frame (RR 0.2)
    yaw = yaw_of(quat)
    v_b = a.data.root_link_lin_vel_b
    v_yaw = to_yaw(yaw, a.data.root_link_lin_vel_w.unsqueeze(1)).squeeze(1)
    wz = a.data.root_link_ang_vel_w[:, 2]
    # filtered forward acceleration (RR 8.3: LPF 0.1 s of dv_x/dt)
    st = getattr(env, "_xt_cg_filt", None)
    if st is None or st["v"].shape[0] != B:
        st = {"v": v_yaw[:, 0].clone(), "a": torch.zeros(B, device=env.device)}
    acc_raw = torch.where(fresh, torch.zeros_like(st["a"]), (v_yaw[:, 0] - st["v"]) / dt)
    acc_raw = torch.nan_to_num(acc_raw, nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
    k = lpf_alpha(dt, ACC_LPF_S)
    a_x = torch.where(fresh, torch.zeros_like(acc_raw), torch.nan_to_num((1 - k) * st["a"] + k * acc_raw, nan=0.0))
    env._xt_cg_filt = {"v": torch.nan_to_num(v_yaw[:, 0], nan=0.0).clone(), "a": a_x}
    a_c = v_yaw[:, 0] * wz
    # zones and tip ratios (base frame, small tilt)
    zg = zone_geometry(cg_proj[:, :2], c_b[..., :2])
    lines = wheel_line_distances(cg_proj[:, :2], c_b[..., :2])
    tip = tip_ratios(a_c, a_x, h, lines)
    fnp = fn.clamp(min=0.0)
    ltr = ((fnp[:, 0] + fnp[:, 2]) - (fnp[:, 1] + fnp[:, 3])) / fnp.sum(1).clamp(min=1.0)
    ft = torch.stack([f_head, f_side], -1).norm(dim=-1)
    fuse = ft / (mu_w * fnp + 1.0)
    lo, hs, hl = band(env)(v_yaw[:, 0])
    # trunk front-bottom edge above the terrain (RR 4.4)
    edge_b = torch.tensor(FRONT_EDGE_B, device=env.device, dtype=pos.dtype).unsqueeze(0).expand(B, 2, 3)
    edge_w = pos.unsqueeze(1) + quat_apply(quat.unsqueeze(1).expand(B, 2, 4).reshape(-1, 4),
                                           edge_b.reshape(-1, 3)).reshape(B, 2, 3)
    hf = _height_below(env, FRONT_TERRAIN_SENSOR)
    if hf is not None:
        h_front = hf.reshape(B, -1).min(-1).values
    else:
        h_front = edge_w[..., 2].min(-1).values - ground
    knee_h = _height_below(env, "knee_terrain")
    # self-clearance (RR 9.2)
    sc = self_clearance_model(env)
    self_gap = sc.gaps(a.data.geom_pos_w, a.data.geom_quat_w, pos, quat)
    s = dict(cg_w=cg_w, cg_b=cg_b, cg_proj=cg_proj, h=h, ground=ground, h0=h0, h_min=0.5 * h0, found=found,
             fn=fn, f_head=f_head, f_side=f_side, fn_l=geo["fn_l"], fhead_l=geo["fhead_l"], fside_l=geo["fside_l"],
             contact_frac=contact_frac, mass=mass, mu=mu_w.mean(1), mu_w=mu_w, v_b=v_b, v_yaw=v_yaw,
             wz_b=a.data.root_link_ang_vel_b[:, 2], wz=wz, yaw=yaw, a_x=a_x, a_c=a_c, ltr=ltr, fuse=fuse,
             h_lo=lo, h_safe=hs, h_limit=hl, n_contact=nf.sum(1), c_b=c_b, c_w=c_w, w_b=w_b, w_w=w_w, k_b=k_b,
             t_b=t_b, t_w=t_w, knee_dz=geo["knee_dz"], wheel_pair_d=geo["wheel_pair_d"], self_gap=self_gap,
             h_front=h_front, knee_h=knee_h, **zg, **tip,
             d_left=lines["left"], d_right=lines["right"], d_front=lines["front"], d_rear=lines["rear"])
    env._xt_cg_state = (key, s)
    try:  # blackboard (xt_state): h0 for the curriculum and the predictor labels
        from xterra_loco.mjlab.tasks.velocity.mdp import xt_state

        info = xt_state.step_info(env)
        info.setdefault("h0", h0)
    except Exception:  # noqa: BLE001  (blackboard optional in tests)
        pass
    return s


def _geom_torch(quat, pos, up_b, cg_w, w_w, k_w, t_w, c_w, F_w, Fm_w=None) -> dict[str, torch.Tensor]:
    """Torch reference of the per-step geometry (``_numba_geom.geometry`` computes the same ``KEYS``):
    points into the base frame, wheel forces as (normal, heading, side), CG projection, support margin,
    knee height above the hip, wheel-pair distances. F_w = force ON the wheel; Fm_w = substep-mean
    sensor READING or None."""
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
