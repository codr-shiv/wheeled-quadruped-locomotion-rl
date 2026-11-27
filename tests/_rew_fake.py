"""A minimal stand-in for mjlab's ManagerBasedRlEnv, enough to run ``mdp/gates.py`` and every RR reward term
on hand-built state tensors (no simulator). ``cg_state.cg_state`` is replaced by ``env.state``, a dict built
from the MuJoCo default stance (``stance_state``) and then edited by each test.

Used by tests/test_rew_*.py. Not a test module itself.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cgs
from xterra_loco.mjlab.tasks.velocity.mdp import gates as gates_mod
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import reward_weights as RW

LEGS = ("FL", "FR", "RL", "RR")
JOINT_NAMES = [f"{leg}_{k}_joint" for leg in LEGS for k in ("hip", "thigh", "calf", "wheel")]
WHEEL_R = 0.086
DT = 0.02


# --------------------------------------------------------------------------- MuJoCo stance (cached)
def mj_model(payload=None):
    """dhav1w.xml, optionally with a payload box body (child of base): payload = (kg, x, y, dz above the trunk
    top surface)."""
    import mujoco

    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

    path = Path(dc.__file__).resolve().parent / "xmls" / "dhav1w.xml"
    if payload is None:
        return mujoco.MjModel.from_xml_path(str(path))
    kg, x, y, dz = payload
    spec = mujoco.MjSpec.from_file(str(path))
    base = spec.body("base")
    b = base.add_body(name="payload", pos=[x, y, 0.057 + dz])
    b.add_geom(name="payload_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.08, 0.05], contype=0,
               conaffinity=0, mass=max(kg, 1e-6))
    return spec.compile()


@lru_cache(maxsize=16)
def stance(payload=None) -> dict:
    """Default-stance kinematics standing on z = 0 (numpy -> python lists)."""
    import mujoco
    import numpy as np

    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

    m = mj_model(payload)
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    for n, q in dc.INIT_STATE.joint_pos.items():
        if "*" not in n:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    d.qpos[2] = 1.0
    mujoco.mj_kinematics(m, d)
    wz = np.mean([d.xpos[m.body(f"{leg}_wheel").id][2] for leg in LEGS]) - WHEEL_R
    d.qpos[2] = 1.0 - wz
    mujoco.mj_forward(m, d)
    base = m.body("base").id
    gids = [g for g in range(m.ngeom) if m.geom(g).name]
    gq = []
    for g in gids:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        gq.append(q)
    out = {
        "base_pos": d.xpos[base].tolist(), "cg_w": d.subtree_com[base].tolist(),
        "mass": float(sum(m.body_mass[b] for b in range(1, m.nbody))),
        "wheel_w": [d.xpos[m.body(f"{leg}_wheel").id].tolist() for leg in LEGS],
        "knee_w": [d.xpos[m.body(f"{leg}_calf_link").id].tolist() for leg in LEGS],
        "thigh_w": [d.xpos[m.body(f"{leg}_thigh_link").id].tolist() for leg in LEGS],
        "axle_w": [d.site_xpos[m.site(f"{leg}_axle").id].tolist() for leg in LEGS],
        "geom_names": [m.geom(g).name for g in gids], "geom_ids": gids,
        "geom_pos": np.array([d.geom_xpos[g] for g in gids]).tolist(), "geom_quat": np.array(gq).tolist(),
        "q0": [float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in JOINT_NAMES],
        "limits": [m.jnt_range[m.joint(n).id].tolist() for n in JOINT_NAMES],
    }
    return out


@lru_cache(maxsize=1)
def self_clearance():
    from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc

    st = stance()
    return sc.from_mj_model(mj_model(), geom_ids=st["geom_ids"], geom_names=st["geom_names"])


def stance_state(B: int = 1, payload=None, h0: float | None = None) -> dict:
    """A cg_state dict for B robots at the default stance on flat ground, at rest."""
    st = stance(payload)
    t = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    bp = t(st["base_pos"])
    rel = lambda key: (t(st[key]) - bp).unsqueeze(0).repeat(B, 1, 1)  # noqa: E731  (base frame = world, level)
    w_b, k_b, t_b = rel("wheel_w"), rel("knee_w"), rel("thigh_w")
    c_b = w_b.clone()
    c_b[..., 2] -= WHEEL_R
    cg_b = (t(st["cg_w"]) - bp).unsqueeze(0).repeat(B, 1)
    cg_proj = cg_b.clone()
    cg_proj[:, 2] = 0.0
    h = torch.full((B,), st["cg_w"][2])
    h0v = torch.full((B,), st["cg_w"][2] if h0 is None else h0)
    zg = cgs.zone_geometry(cg_proj[:, :2], c_b[..., :2])
    lines = cgs.wheel_line_distances(cg_proj[:, :2], c_b[..., :2])
    tip = cgs.tip_ratios(torch.zeros(B), torch.zeros(B), h, lines)
    from xterra_loco.mjlab.rl.cg_physics import CgBand

    lo, hs, hl = CgBand()(torch.zeros(B))
    sc = self_clearance()
    gp = t(st["geom_pos"]).unsqueeze(0).repeat(B, 1, 1)
    gq = t(st["geom_quat"]).unsqueeze(0).repeat(B, 1, 1)
    gaps = sc.gaps(gp, gq, bp.unsqueeze(0).repeat(B, 1), torch.tensor([[1.0, 0, 0, 0]]).repeat(B, 1))
    pairs = cgs.WHEEL_PAIRS
    wpd = torch.stack([(w_b[:, i] - w_b[:, j]).norm(dim=-1) for i, j in pairs], -1)
    s = dict(cg_b=cg_b, cg_proj=cg_proj, h=h, ground=torch.zeros(B), h0=h0v, h_min=0.5 * h0v,
             mass=torch.full((B,), st["mass"]), mu_w=torch.full((B, 4), 0.8), mu=torch.full((B,), 0.8),
             v_b=torch.zeros(B, 3), v_yaw=torch.zeros(B, 3), wz=torch.zeros(B), wz_b=torch.zeros(B),
             yaw=torch.zeros(B), a_x=torch.zeros(B), a_c=torch.zeros(B), h_lo=lo, h_safe=hs, h_limit=hl,
             c_b=c_b, c_w=c_b + bp, w_b=w_b, w_w=w_b + bp, k_b=k_b, t_b=t_b, t_w=t_b + bp,
             knee_dz=k_b[..., 2] - t_b[..., 2], wheel_pair_d=wpd, self_gap=gaps,
             h_front=torch.full((B,), bp[2].item() - 0.057), knee_h=(k_b[..., 2] + bp[2]).clone(),
             **zg, **tip, d_left=lines["left"], d_right=lines["right"], d_front=lines["front"], d_rear=lines["rear"])
    return s


# --------------------------------------------------------------------------- fake env
class _Sensor:
    def __init__(self, data, first_contact=None, primary_names=None):
        self.data = data
        self._first = first_contact
        if primary_names is not None:
            self.primary_names = primary_names

    def compute_first_contact(self, dt):
        return self._first if self._first is not None else torch.zeros_like(self.data.current_air_time, dtype=torch.bool)


class _Scene(dict):
    def __getitem__(self, k):
        return dict.__getitem__(self, k)


class FakeEnv:
    """B robots; edit ``env.state`` (cg_state dict), ``env.cmd``, ``env.air_t``, joints, actions; call
    ``env.step()`` between control steps."""

    def __init__(self, B: int = 1, cmd=(0.0, 0.0, 0.0), tile: str = "flat", payload=None, stage: str = "S4"):
        self.num_envs = B
        self.device = "cpu"
        self.step_dt = DT
        self.max_episode_length_s = 14.0
        self.episode_length_buf = torch.ones(B, dtype=torch.long)
        self.common_step_counter = 1
        self.cmd = torch.tensor(cmd, dtype=torch.float32).repeat(B, 1)
        self.command_manager = NS(get_command=lambda name: self.cmd)
        self.state = stance_state(B, payload)
        st = stance(payload)
        q0 = torch.tensor(st["q0"]).repeat(B, 1)
        lim = torch.tensor(st["limits"]).unsqueeze(0).repeat(B, 1, 1)
        lim[:, 3::4] = torch.tensor([-1e9, 1e9])
        axle = torch.tensor(st["axle_w"]).unsqueeze(0).repeat(B, 1, 1)
        rd = NS(joint_pos=q0.clone(), default_joint_pos=q0.clone(), joint_vel=torch.zeros(B, 16), joint_pos_limits=lim,
                qfrc_actuator=torch.zeros(B, 16), projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(B, 1),
                root_link_ang_vel_b=torch.zeros(B, 3), root_link_ang_vel_w=torch.zeros(B, 3),
                root_link_pos_w=torch.tensor([st["base_pos"]]).repeat(B, 1),
                root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(B, 1),
                root_link_lin_vel_w=torch.zeros(B, 3), site_pos_w=axle.clone(), site_lin_vel_w=torch.zeros(B, 4, 3))
        robot = NS(data=rd, joint_names=list(JOINT_NAMES),
                   find_sites=lambda name: ([[f"{leg}_axle" for leg in LEGS].index(name)], [name]))
        self.air_t = torch.zeros(B, 4)
        self.first_contact = torch.zeros(B, 4, dtype=torch.bool)
        contact = _Sensor(NS(current_air_time=self.air_t, found=torch.ones(B, 4), force=torch.zeros(B, 4, 3),
                             force_history=torch.zeros(B, 4, 4, 3)))
        contact._first = self.first_contact
        edge = _Sensor(NS(found=torch.zeros(B, 4), force=torch.zeros(B, 4, 3), normal=torch.tensor([0.0, 0.0, 1.0]).repeat(B, 4, 1)),
                       primary_names=[f"robot/{leg}_wheel_collision" for leg in LEGS])
        patch = NS(heights=torch.full((B, 4, 9), WHEEL_R), distances=torch.ones(B, 4, 9))
        names = list(("flat", "random_rough", "slopes", "blocks", "kerbs", "step_downs", "fast_obstacles"))
        terrain = NS(terrain_types=torch.full((B,), names.index(tile)),
                     cfg=NS(terrain_generator=NS(sub_terrains={n: None for n in names})))
        self.scene = _Scene(robot=robot, wheels_ground_contact=contact, wheels_edge_contact=edge,
                            foot_terrain_patch=_Sensor(patch))
        self.scene.terrain = terrain
        am_action = torch.zeros(B, 16)
        self.action_manager = NS(active_terms=[f"{k}_{leg}" for leg in LEGS for k in ("Pos", "Vel")],
                                 action_term_dim=[3, 1] * 4, action=am_action.clone(), prev_action=am_action.clone(),
                                 prev_prev_action=am_action.clone())
        self.termination_manager = NS(terminated=torch.zeros(B, dtype=torch.bool))
        self._xt_self_clearance = self_clearance()
        xt.curr(self)["stage"] = stage

    # shortcuts
    @property
    def robot(self):
        return self.scene["robot"].data

    def set_air(self, mask):
        """mask: (4,) or (B, 4) of 0/1 = airborne FL FR RL RR; air times accumulate."""
        m = torch.as_tensor(mask, dtype=torch.bool).expand(self.num_envs, 4)
        prev_air = self.air_t > 0
        self.first_contact.copy_(prev_air & ~m)
        self.air_t.copy_(torch.where(m, self.air_t + DT, torch.zeros_like(self.air_t)))
        self.scene["wheels_ground_contact"].data.found = (~m).float()

    def set_action(self, a):
        am = self.action_manager
        am.prev_prev_action = am.prev_action.clone()
        am.prev_action = am.action.clone()
        am.action = torch.as_tensor(a, dtype=torch.float32).expand(self.num_envs, 16).clone()

    def step(self, publish_cmd: bool = True):
        """Next control step; like the commands producer, publish ``cmd_clean`` (pre-jitter) on the blackboard."""
        self.common_step_counter += 1
        self.episode_length_buf += 1
        if publish_cmd:
            xt.put(self, "cmd_clean", self.cmd)


class patched_cg_state:
    """Context manager: ``cg_state.cg_state(env)`` returns ``env.state`` (the fake) while active."""

    def __enter__(self):
        self._orig = cgs.cg_state
        cgs.cg_state = lambda env, *a, **k: env.state
        return self

    def __exit__(self, *exc):
        cgs.cg_state = self._orig
        return False


def term_values(env) -> dict[str, torch.Tensor]:
    """Every RR term's f on the fake env (params from reward_weights)."""
    return {n: getattr(R, n)(env, **RW.PARAMS.get(n, {})) for n in R.TERMS}


def reward_rate(env) -> torch.Tensor:
    """sum_k w_k f_k (per second) over all 44 terms."""
    v = term_values(env)
    return sum(RW.WEIGHTS[n] * v[n] for n in R.TERMS)


def heading(env):
    return gates_mod.gates(env)


def deg(x):
    return math.radians(x)
