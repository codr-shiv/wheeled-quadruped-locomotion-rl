"""What the world does to the robot (CURRICULUM_PLAN 6.1-6.4, 6.7; guide WP3 steps 4-7).

Everything here changes the ENVIRONMENT, never the robot's own parameters (CP 6.5, hard rule 1). Numbers
come from ``config/dhav1w/curriculum_cfg.py`` (imported lazily: importing the dhav1w package registers the
task, which builds this env). Ranges that slide with the robustness level rho read ``xt_state.curr(env)``
(written by the curriculum machine) at the moment of each draw.

* **Payload as a child body of the trunk** (CP 6.2, RR 4.1): ``add_payload_body`` adds a body ``payload``
  under ``base`` at the trunk's top surface when the robot spec is built (``dhav1w.xml`` is not edited).
  ``PayloadEvent`` (reset) draws per episode: ``PAYLOAD_UNLOADED_FRAC`` unloaded, else U(PAYLOAD_KG); COM
  offsets by rho (x, y symmetric; height 0..PAYLOAD_COM_Z_MAX above the trunk top surface); box inertia.
  ``moving_payload`` (step): in ``MOVING_PAYLOAD_FRAC`` of loaded episodes the COM slides once, at a random
  time, by up to +-MOVING_PAYLOAD_MAX_M in x and y over MOVING_PAYLOAD_DURATION_S.
* **Per-wheel friction** (CP 6.2, D4): ``WheelFriction`` (step). Every reset draws each wheel; in
  ``FRICTION_REDRAW_FRAC`` of the episodes each wheel is re-drawn every FRICTION_REDRAW_S. A draw: low tail
  (FRICTION_LOW_TAIL_FRAC x rho), high grip (FRICTION_HIGH_GRIP_FRAC), high-grip tail (D4, from
  HIGH_GRIP_TAIL_FROM), else the rho main range. A robot whose lane (``xt_state.get(env, "lane")``) is
  ``slippery`` gets SLIPPERY_FRICTION on every wheel for that segment (CP 7.1 lane 14).
* **Pushes and rolling drag** (CP 6.2 D6, CP 6.4 D9): ``ExternalForces`` (step) owns ``xfrc_applied`` of
  every robot body, so pushes and drag on the same wheel add up instead of overwriting each other.
  Pushes: every PUSH_INTERVAL_S, PUSH_DURATION_S long, PUSH_LATERAL_FRAC sideways (+-PUSH_LATERAL_SPREAD_DEG),
  PUSH_LONG_FRAC long and gentle; PUSH_TRUNK_FRAC on the trunk-plus-payload volume near the whole-robot CG
  height, the rest on a hip / thigh / calf / wheel body at PUSH_LEG_SCALE; force U(PUSH_FORCE_LO, HI) by rho.
  Drag: on each grounded wheel ``c * F_n`` against its rolling direction, F_n the NORMAL load summed over
  its terrain contacts (``rolling_drag_force``), c = DRAG_COEFF x ``curr["drag_scale"]`` (default 1; the
  CP 6.4 fallback ramp) + grass Crr in S5b (GRASS_FRAC of episodes, Crr <= GRASS_CRR_MAX).

Blackboard (``xt_state``): ``publish(env)`` puts ``mu_wheel`` [B,4], ``mu_min`` [B], ``push_active``,
``push_recent`` (active or ended < PUSH_RECENT_S), ``payload_kg`` [B]. It is called from the first
termination term (``terminations.xt_publish``), i.e. at the START of every control step before terminations
and rewards: the per-step dict is cleared when ``common_step_counter`` changes, which happens right after
physics, while events run after rewards. The tensors are this module's live state, updated in place, so
later readers in the same step (commands, observations) see post-reset values too.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

PAYLOAD_BODY = "payload"
LEGS = ("FL", "FR", "RL", "RR")
WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in LEGS)
PUSH_LEG_BODIES = tuple(f"{leg}_{part}" for leg in LEGS for part in ("hip_link", "thigh_link", "calf_link", "wheel"))
# RR 0.4 hip_need: "push active or ended < 1 s ago" (not in curriculum_cfg; cited here)
PUSH_RECENT_S = 1.0
# Numerical smoothing of the drag's sign near zero rolling speed (m/s at the tyre). Not a design number:
# MuJoCo's rolling friction is a constraint that can hold at zero speed; a hard sign() would chatter.
DRAG_V_SMOOTH = 0.05
# v2 values for where a leg/wheel push lands: within this radius of the link COM, on the tyre for wheels
PUSH_LEG_POINT_R = 0.08


def _C():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


def _xt():
    from xterra_loco.mjlab.tasks.velocity.mdp import xt_state

    return xt_state


def _rho(env) -> float:
    try:
        return float(_xt().curr(env).get("rho", 0.0))
    except Exception:  # noqa: BLE001  (tests without a curriculum)
        return 0.0


def _stage_at_least(env, name: str) -> bool:
    try:
        return bool(_xt().stage_at_least(env, name))
    except Exception:  # noqa: BLE001
        return False


def _stage(env) -> str:
    try:
        return str(_xt().stage(env))
    except Exception:  # noqa: BLE001
        return "S1"


def _u(lo, hi, shape, device) -> torch.Tensor:
    return torch.rand(shape, device=device) * (float(hi) - float(lo)) + float(lo)


def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    return env_ids.to(env.device, dtype=torch.long)


# =========================================================================== robot spec additions
def trunk_half_size(spec: mujoco.MjSpec) -> tuple[float, float, float]:
    return tuple(float(x) for x in spec.geom("trunk_collision").size[:3])


def add_payload_body(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Add the payload box as a child body of ``base`` at the trunk's top surface (CP 6.2, RR 4.1).

    Massless at build time; ``PayloadEvent`` sets mass, COM and inertia per robot. The body frame sits on
    the top surface, so its COM offset z IS the height above that surface. The compile-time COM is put at
    the box centre (non-zero): with ``ipos == 0`` MuJoCo flags the body ``sameframe`` and then ignores any
    COM offset written later. Visual-only geom (contype 0): the evaluator's payload is a mass on the trunk.
    """
    C = _C()
    if any(b.name == PAYLOAD_BODY for b in spec.bodies):
        return spec
    hx, hy, hz = C.PAYLOAD_BOX_HALF
    top = trunk_half_size(spec)[2]
    body = spec.body("base").add_body(name=PAYLOAD_BODY, pos=[0.0, 0.0, top])
    body.explicitinertial = True
    body.mass = 0.0
    body.ipos = [0.0, 0.0, hz]
    body.inertia = [0.0, 0.0, 0.0]
    body.add_geom(name="payload_visual", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], pos=[0.0, 0.0, hz],
                  contype=0, conaffinity=0, group=2, mass=0.0, rgba=[0.85, 0.55, 0.15, 0.6])
    return spec


def add_front_edge_sites(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Sites on the trunk's front-bottom edge (left corner, centre, right corner) for the RR 4.4 / 12.1
    front-edge height (a terrain-height sensor reads the ground under each)."""
    hx, hy, hz = trunk_half_size(spec)
    base = spec.body("base")
    names = {s.name for s in spec.sites}
    for name, y in (("front_edge_left", hy), ("front_edge_mid", 0.0), ("front_edge_right", -hy)):
        if name not in names:
            base.add_site(name=name, pos=[hx, y, -hz], size=[0.005, 0.005, 0.005], group=5)
    return spec


def robot_spec_fn(base_fn):
    """Wrap a robot ``spec_fn``: payload body and front-edge sites added at build time."""

    def fn() -> mujoco.MjSpec:
        spec = base_fn()
        add_payload_body(spec)
        add_front_edge_sites(spec)
        return spec

    fn.__name__ = f"xt_{getattr(base_fn, '__name__', 'spec')}"
    return fn


def payload_body_id(env) -> int:
    """Global MuJoCo body id of the payload body (cached)."""
    pid = getattr(env, "_xt_payload_bid", None)
    if pid is None:
        a = env.scene["robot"]
        k = list(a.body_names).index(PAYLOAD_BODY)
        pid = int(a.indexing.body_ids[k])
        env._xt_payload_bid = pid
    return pid


def box_inertia(mass: torch.Tensor, half) -> torch.Tensor:
    hx, hy, hz = (float(h) for h in half)
    m = mass.unsqueeze(-1)
    return m / 3.0 * torch.tensor([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy],
                                  device=mass.device, dtype=mass.dtype)


# =========================================================================== payload
def payload_state(env) -> dict:
    """Per-robot payload state (created on first use): kg [B], com0 [B,3] (body frame of ``payload``),
    slide flag, start time, duration, delta [B,2], done flag."""
    st = getattr(env, "_xt_payload", None)
    if st is None or st["kg"].shape[0] != env.num_envs:
        n, dev = env.num_envs, env.device
        st = {"kg": torch.zeros(n, device=dev), "com0": torch.zeros(n, 3, device=dev),
              "com": torch.zeros(n, 3, device=dev), "slide": torch.zeros(n, dtype=torch.bool, device=dev),
              "t0": torch.zeros(n, device=dev), "dur": torch.ones(n, device=dev),
              "delta": torch.zeros(n, 2, device=dev), "slid": torch.zeros(n, dtype=torch.bool, device=dev)}
        env._xt_payload = st
    return st


@requires_model_fields("body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const)
def payload_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, fixed_kg: float | None = None,
                  fixed_com: tuple[float, float, float] | None = None, enable: bool = True) -> None:
    """Draw each reset robot's payload (CP 6.2) and write it into its model (mode ``reset``).

    ``fixed_kg`` / ``fixed_com`` pin the draw (tests, evaluation); ``enable=False`` keeps every robot
    unloaded (play)."""
    C = _C()
    ids = _ids(env, env_ids)
    n, dev = ids.numel(), env.device
    if n == 0:
        return
    st = payload_state(env)
    rho = _rho(env)
    if fixed_kg is not None:
        kg = torch.full((n,), float(fixed_kg), device=dev)
    else:
        kg = _u(*C.PAYLOAD_KG, (n,), dev)
        kg = torch.where(torch.rand(n, device=dev) < C.PAYLOAD_UNLOADED_FRAC, torch.zeros_like(kg), kg)
    if not enable:
        kg = torch.zeros_like(kg)
    if fixed_com is not None:
        com = torch.tensor(fixed_com, device=dev, dtype=torch.float32).expand(n, 3).clone()
    else:
        cx = C.lerp(*C.PAYLOAD_COM_X, rho)
        cy = C.lerp(*C.PAYLOAD_COM_Y, rho)
        cz = C.lerp(*C.PAYLOAD_COM_Z_MAX, rho)
        com = torch.stack([_u(-cx, cx, (n,), dev), _u(-cy, cy, (n,), dev), _u(0.0, cz, (n,), dev)], -1)
    loaded = kg > 0
    slide = loaded & (torch.rand(n, device=dev) < C.MOVING_PAYLOAD_FRAC) & (fixed_com is None) & enable
    dur = _u(*C.MOVING_PAYLOAD_DURATION_S, (n,), dev)
    t0 = torch.rand(n, device=dev) * (C.EPISODE_S - dur).clamp(min=0.0)
    delta = _u(-C.MOVING_PAYLOAD_MAX_M, C.MOVING_PAYLOAD_MAX_M, (n, 2), dev)
    st["kg"][ids] = kg
    st["com0"][ids] = com
    st["com"][ids] = com
    st["slide"][ids] = slide
    st["slid"][ids] = False
    st["t0"][ids] = t0
    st["dur"][ids] = dur
    st["delta"][ids] = delta
    pid = payload_body_id(env)
    model = env.sim.model
    model.body_mass[ids, pid] = kg
    model.body_ipos[ids, pid] = com
    model.body_inertia[ids, pid] = box_inertia(kg, C.PAYLOAD_BOX_HALF)


@requires_model_fields("body_ipos")
def moving_payload(env: "ManagerBasedRlEnv", env_ids=None) -> None:
    """Step event: slide the COM of the robots whose episode has a moving payload (CP 6.2), once, linearly
    from its drawn position by ``delta`` over ``dur`` seconds starting at ``t0``. Mass is unchanged, so no
    ``set_const`` is needed (subtree masses stay valid; only ``body_invweight0`` would move, negligibly)."""
    del env_ids
    st = payload_state(env)
    if not bool(st["slide"].any()):
        return
    t = env.episode_length_buf.float() * env.step_dt
    frac = ((t - st["t0"]) / st["dur"]).clamp(0.0, 1.0)
    moving = st["slide"] & (frac > 0.0) & ~st["slid"]
    if not bool(moving.any()):
        return
    ids = moving.nonzero(as_tuple=False).squeeze(-1)
    com = st["com0"][ids].clone()
    com[:, :2] += st["delta"][ids] * frac[ids].unsqueeze(-1)
    st["com"][ids] = com
    st["slid"][ids] = frac[ids] >= 1.0
    env.sim.model.body_ipos[ids, payload_body_id(env)] = com


# =========================================================================== wheel friction
def wheel_geom_ids(env) -> torch.Tensor:
    ids = getattr(env, "_xt_wheel_geom_gids", None)
    if ids is None:
        a = env.scene["robot"]
        names = list(a.geom_names)
        ids = torch.tensor([int(a.indexing.geom_ids[names.index(f"{leg}_wheel_collision")]) for leg in LEGS],
                           device=env.device, dtype=torch.long)
        env._xt_wheel_geom_gids = ids
    return ids


def draw_friction(env, shape, rho: float | None = None, high_tail: bool | None = None) -> torch.Tensor:
    """One friction draw per element of ``shape`` from the CP 6.2 mixture at the current rho / stage."""
    C = _C()
    dev = env.device
    rho = _rho(env) if rho is None else rho
    if high_tail is None:
        high_tail = _stage_at_least(env, C.HIGH_GRIP_TAIL_FROM)
    main = _u(C.lerp(*C.FRICTION_LO, rho), C.lerp(*C.FRICTION_HI, rho), shape, dev)
    u = torch.rand(shape, device=dev)
    p_low = C.FRICTION_LOW_TAIL_FRAC * rho
    p_high = C.FRICTION_HIGH_GRIP_FRAC
    p_tail = C.FRICTION_HIGH_TAIL_FRAC if high_tail else 0.0
    out = main
    out = torch.where(u < p_low, _u(*C.FRICTION_LOW_TAIL, shape, dev), out)
    out = torch.where((u >= p_low) & (u < p_low + p_high), _u(*C.FRICTION_HIGH_GRIP, shape, dev), out)
    out = torch.where((u >= p_low + p_high) & (u < p_low + p_high + p_tail), _u(*C.FRICTION_HIGH_TAIL, shape, dev),
                      out)
    return out


@requires_model_fields("geom_friction")
class WheelFriction:
    """Per-wheel sliding friction (CP 6.2, D4) and the slippery lane (CP 7.1), mode ``step``.

    ``reset(env_ids)`` (called by the event manager at every episode reset) draws all four wheels and
    picks the robots that re-draw mid-episode; ``__call__`` runs every control step: re-draws expired
    wheels, applies or lifts the slippery-lane override, and writes changed robots into the model.
    Params: ``enable`` (False: every wheel keeps the training collision default; play)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        n, dev = env.num_envs, env.device
        self._env = env
        self.enable = bool(cfg.params.get("enable", True))
        self.mu = torch.full((n, 4), 0.6, device=dev)
        self.mu_min = torch.full((n,), 0.6, device=dev)
        self.redraw = torch.zeros(n, dtype=torch.bool, device=dev)
        self.timer = torch.zeros(n, 4, device=dev)
        self.slippery = torch.zeros(n, dtype=torch.bool, device=dev)
        self._init = False
        env._xt_friction = self

    def _write(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        g = wheel_geom_ids(self._env)
        self._env.sim.model.geom_friction[ids.unsqueeze(1), g.unsqueeze(0), 0] = self.mu[ids]
        self.mu_min[ids] = self.mu[ids].min(dim=1).values

    def _slip_draw(self, shape) -> torch.Tensor:
        C = _C()
        return _u(*C.SLIPPERY_FRICTION, shape, self._env.device)

    def reset(self, env_ids=None) -> None:
        C = _C()
        env = self._env
        ids = _ids(env, env_ids)
        if ids.numel() == 0:
            return
        if not self.enable:
            g = wheel_geom_ids(env)
            self.mu[ids] = env.sim.get_default_field("geom_friction")[g, 0].unsqueeze(0)
            self._write(ids)
            self._init = True
            return
        n = ids.numel()
        self.mu[ids] = draw_friction(env, (n, 4))
        self.redraw[ids] = torch.rand(n, device=env.device) < C.FRICTION_REDRAW_FRAC
        self.timer[ids] = _u(*C.FRICTION_REDRAW_S, (n, 4), env.device)
        self.slippery[ids] = False
        self._write(ids)
        self._init = True

    def __call__(self, env, env_ids=None, enable: bool = True) -> None:
        del env_ids, enable
        C = _C()
        if not self._init:
            self.reset(None)
        if not self.enable:
            return
        changed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # slippery lane on / off (lane drawn by the commands; -1 standing)
        lane = _xt().get(env, "lane")
        if lane is not None and "slippery" in C.LANE_ID:
            slip = lane.to(env.device).long() == C.LANE_ID["slippery"]
            enter = slip & ~self.slippery
            leave = ~slip & self.slippery
            if bool(enter.any()):
                e = enter.nonzero(as_tuple=False).squeeze(-1)
                self.mu[e] = self._slip_draw((e.numel(), 4))
            if bool(leave.any()):
                lv = leave.nonzero(as_tuple=False).squeeze(-1)
                self.mu[lv] = draw_friction(env, (lv.numel(), 4))
            self.slippery = slip
            changed |= enter | leave
        # mid-episode re-draws, each wheel on its own timer
        self.timer -= env.step_dt
        exp = (self.timer <= 0.0) & self.redraw.unsqueeze(1)
        if bool(exp.any()):
            normal = draw_friction(env, tuple(self.mu.shape))
            slipd = self._slip_draw(tuple(self.mu.shape))
            new = torch.where(self.slippery.unsqueeze(1), slipd, normal)
            self.mu.copy_(torch.where(exp, new, self.mu))
            self.timer = torch.where(exp, _u(*C.FRICTION_REDRAW_S, tuple(self.timer.shape), env.device), self.timer)
            changed |= exp.any(dim=1)
        if bool(changed.any()):
            self._write(changed.nonzero(as_tuple=False).squeeze(-1))


# =========================================================================== rolling drag
def rolling_drag_force(fn: torch.Tensor, n_up: torch.Tensor, axle: torch.Tensor, omega: torch.Tensor,
                       c: torch.Tensor | float, radius: float, v_smooth: float = DRAG_V_SMOOTH) -> torch.Tensor:
    """CP 6.4 rolling drag on each wheel, world frame [..., 3].

    ``fn`` [...]: NORMAL load (N, >= 0; never the full contact force); ``n_up`` [..., 3]: unit contact
    normal pointing away from the ground; ``axle`` [..., 3]: unit spin axis (the wheel joint axis, world);
    ``omega`` [...]: wheel angular velocity about ``axle`` (rad/s); ``c``: coefficient (scalar or [...]).
    The rolling direction for positive ``omega`` is ``t = axle x n_up`` (no-slip: v = omega R t); the force
    is ``-c F_n t``, smoothed to zero within ``v_smooth`` of zero tyre speed."""
    t = torch.cross(axle, n_up, dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    s = (omega * radius / v_smooth).clamp(-1.0, 1.0)
    c = torch.as_tensor(c, device=fn.device, dtype=fn.dtype)
    mag = c * fn.clamp(min=0.0) * s
    return -mag.unsqueeze(-1) * t


def wheel_normal_load(sensor_data, num_wheels: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """From a ``found, force, normal`` contact sensor on the wheels (contact-frame force, any ``num_slots``):
    (F_n [B,4] summed over the kept contacts, n_up [B,4,3] of the strongest contact, grounded bool [B,4]).
    Contact frame x is the contact normal, so ``force[..., 0]`` is each contact's normal force."""
    found = sensor_data.found
    B = found.shape[0]
    found = found.reshape(B, num_wheels, -1) > 0
    f = sensor_data.force.reshape(B, num_wheels, -1, 3)
    nrm = sensor_data.normal.reshape(B, num_wheels, -1, 3)
    fn = torch.where(found, f[..., 0].abs(), torch.zeros_like(f[..., 0])).sum(-1)
    n_up = -nrm[:, :, 0, :]   # sensor normal points primary (wheel) -> secondary (terrain)
    n_up = n_up / n_up.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.nan_to_num(fn, nan=0.0), torch.nan_to_num(n_up, nan=0.0), found.any(-1)


# =========================================================================== pushes + drag
class ExternalForces:
    """Every external force on the robot (mode ``step``): pushes (CP 6.2, D6) and rolling drag (CP 6.4).

    Params: ``drag_sensor`` (contact sensor with found/force/normal on the 4 wheel geoms vs terrain),
    ``pushes`` (bool), ``drag`` (bool), ``fixed_push`` (dict, tests: force N, duration s, body name).
    State read by others: ``push_active``, ``push_recent``, ``push_since_end`` [B] (s since the last push
    ended; inf before the first), ``drag_c`` [B] (current drag coefficient), ``drag_force`` [B,4,3]."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        C = _C()
        p = cfg.params
        self._env = env
        self._a = env.scene["robot"]
        a = self._a
        n, dev = env.num_envs, env.device
        names = list(a.body_names)
        self.nb = len(names)
        self.base_k = names.index("base")
        self.wheel_k = torch.tensor([names.index(b) for b in WHEEL_BODIES], device=dev)
        self.leg_k = torch.tensor([names.index(b) for b in PUSH_LEG_BODIES], device=dev)
        self.is_wheel = torch.tensor([nm.endswith("_wheel") for nm in names], device=dev)
        gid = int(a.indexing.geom_ids[list(a.geom_names).index("trunk_collision")])
        self.trunk_half = torch.tensor(env.sim.mj_model.geom_size[gid][:3], device=dev, dtype=torch.float32)
        self.wheel_r = float(C.WHEEL_RADIUS)
        self.push_on = bool(p.get("pushes", True))
        self.drag_on = bool(p.get("drag", True)) and C.ROLLING_MODEL == "drag"
        self.drag_sensor = p.get("drag_sensor", "wheels_drag_contact")
        self.fixed_push = p.get("fixed_push")
        # push state
        self.push_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.push_recent = torch.zeros(n, dtype=torch.bool, device=dev)
        self.push_since_end = torch.full((n,), float("inf"), device=dev)
        self.t_left = torch.zeros(n, device=dev)
        self.next_in = _u(*C.PUSH_INTERVAL_S, (n,), dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev)       # body index (entity order)
        self.f_w = torch.zeros(n, 3, device=dev)                      # world force
        self.off = torch.zeros(n, 3, device=dev)                      # point offset, body frame
        # drag state
        self.grass = torch.zeros(n, device=dev)
        self.drag_c = torch.full((n,), float(C.DRAG_COEFF), device=dev)
        self.drag_force = torch.zeros(n, 4, 3, device=dev)
        env._xt_forces = self

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids=None) -> None:
        C = _C()
        env = self._env
        ids = _ids(env, env_ids)
        if ids.numel() == 0:
            return
        n = ids.numel()
        self.push_active[ids] = False
        self.push_recent[ids] = False
        self.push_since_end[ids] = float("inf")
        self.t_left[ids] = 0.0
        self.next_in[ids] = _u(*C.PUSH_INTERVAL_S, (n,), env.device)
        self.f_w[ids] = 0.0
        # grass drag (CP 9, S5b only): GRASS_FRAC of the episodes (its midpoint), Crr U(0, GRASS_CRR_MAX)
        if _stage(env) == "S5b":
            p = 0.5 * (C.GRASS_FRAC[0] + C.GRASS_FRAC[1])
            on = torch.rand(n, device=env.device) < p
            self.grass[ids] = torch.where(on, _u(0.0, C.GRASS_CRR_MAX, (n,), env.device), torch.zeros(n, device=env.device))
        else:
            self.grass[ids] = 0.0

    # ------------------------------------------------------------------ pushes
    def _start_pushes(self, ids: torch.Tensor) -> None:
        C = _C()
        env, a, dev = self._env, self._a, self._env.device
        n = ids.numel()
        rho = _rho(env)
        heading = a.data.heading_w[ids]
        side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        spread = math.radians(C.PUSH_LATERAL_SPREAD_DEG)
        lat = side * (0.5 * math.pi) + (torch.rand(n, device=dev) * 2.0 - 1.0) * spread
        anyh = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
        ang = torch.where(torch.rand(n, device=dev) < C.PUSH_LATERAL_FRAC, lat, anyh) + heading
        d = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        mag = _u(C.lerp(*C.PUSH_FORCE_LO, rho), C.lerp(*C.PUSH_FORCE_HI, rho), (n,), dev)
        on_trunk = torch.rand(n, device=dev) < C.PUSH_TRUNK_FRAC if C.PUSH_ANYWHERE else torch.ones(n, dtype=torch.bool, device=dev)
        leg_pick = self.leg_k[torch.randint(len(self.leg_k), (n,), device=dev)]
        k = torch.where(on_trunk, torch.full_like(leg_pick, self.base_k), leg_pick)
        mag = mag * torch.where(on_trunk, 1.0, C.PUSH_LEG_SCALE)
        is_long = torch.rand(n, device=dev) < C.PUSH_LONG_FRAC
        mag = mag * torch.where(is_long, C.PUSH_LONG_SCALE, 1.0)
        dur = torch.where(is_long, _u(*C.PUSH_LONG_DURATION_S, (n,), dev), _u(*C.PUSH_DURATION_S, (n,), dev))
        # application point. Trunk: a random point of the trunk-plus-payload volume near the whole-robot CG
        # height (base frame: trunk footprint, z within a trunk half-height of the CG). Legs: within
        # PUSH_LEG_POINT_R of the link COM; wheels: on the tyre (body/COM frame).
        h = self.trunk_half
        cg_w = env.sim.data.subtree_com[ids, int(a.indexing.root_body_id)]
        from mjlab.utils.lab_api.math import quat_apply_inverse

        cg_b = quat_apply_inverse(a.data.root_link_quat_w[ids], cg_w - a.data.root_link_pos_w[ids])
        off_t = torch.stack([_u(-h[0], h[0], (n,), dev), _u(-h[1], h[1], (n,), dev),
                             cg_b[:, 2] + _u(-h[2], h[2], (n,), dev)], -1)
        rd = torch.randn(n, 3, device=dev)
        rd = rd / rd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        r = torch.where(self.is_wheel[k], torch.full((n,), self.wheel_r, device=dev),
                        PUSH_LEG_POINT_R * torch.rand(n, device=dev) ** (1.0 / 3.0))
        off_l = rd * r.unsqueeze(-1)
        off = torch.where(on_trunk.unsqueeze(-1), off_t, off_l)
        if self.fixed_push is not None:
            fp = self.fixed_push
            names = list(a.body_names)
            k = torch.full((n,), names.index(fp.get("body", "base")), device=dev, dtype=torch.long)
            mag = torch.full((n,), float(fp["force"]), device=dev)
            dur = torch.full((n,), float(fp["duration"]), device=dev)
            ang = heading + 0.5 * math.pi
            d = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
            off = torch.zeros(n, 3, device=dev)
        self.k[ids] = k
        self.f_w[ids] = d * mag.unsqueeze(-1)
        self.off[ids] = off
        self.t_left[ids] = dur
        self.push_active[ids] = True

    def _push_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, nb, 3] forces and torques of the active pushes (torques about each body's COM)."""
        a, env = self._a, self._env
        B, dev = env.num_envs, env.device
        F = torch.zeros(B, self.nb, 3, device=dev)
        T = torch.zeros(B, self.nb, 3, device=dev)
        act = self.push_active
        if not bool(act.any()):
            return F, T
        ids = act.nonzero(as_tuple=False).squeeze(-1)
        k = self.k[ids]
        f = self.f_w[ids]
        on_base = k == self.base_k
        # trunk: point in the base LINK frame; r from the base COM. legs: offset in the COM frame.
        lq = a.data.body_link_quat_w[ids, k]
        lp = a.data.body_link_pos_w[ids, k]
        cq = a.data.body_com_quat_w[ids, k]
        cp = a.data.body_com_pos_w[ids, k]
        p_base = lp + quat_apply(lq, self.off[ids])
        r = torch.where(on_base.unsqueeze(-1), p_base - cp, quat_apply(cq, self.off[ids]))
        F[ids, k] = f
        T[ids, k] = torch.cross(r, f, dim=-1)
        return F, T

    # ------------------------------------------------------------------ drag
    def _drag(self) -> torch.Tensor:
        C = _C()
        env, a = self._env, self._a
        try:
            sensor = env.scene[self.drag_sensor]
        except KeyError:
            return torch.zeros(env.num_envs, 4, 3, device=env.device)
        fn, n_up, grounded = wheel_normal_load(sensor.data)
        q = a.data.body_link_quat_w[:, self.wheel_k]                         # [B,4,4]
        y = torch.zeros_like(n_up)
        y[..., 1] = 1.0
        axle = quat_apply(q.reshape(-1, 4), y.reshape(-1, 3)).reshape_as(n_up)
        w = a.data.body_link_ang_vel_w[:, self.wheel_k]                      # [B,4,3]
        omega = (w * axle).sum(-1)
        try:
            scale = float(_xt().curr(env).get("drag_scale", 1.0))
        except Exception:  # noqa: BLE001
            scale = 1.0
        self.drag_c = C.DRAG_COEFF * scale + self.grass
        f = rolling_drag_force(fn, n_up, axle, omega, self.drag_c.unsqueeze(-1), self.wheel_r)
        f = torch.where(grounded.unsqueeze(-1), f, torch.zeros_like(f))
        return torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)

    # ------------------------------------------------------------------ step
    def __call__(self, env, env_ids=None, **kwargs) -> None:
        del env_ids, kwargs
        dt = env.step_dt
        # pushes: count down, end, start
        self.t_left = torch.where(self.push_active, self.t_left - dt, self.t_left)
        ended = self.push_active & (self.t_left <= 0.0)
        self.push_active &= ~ended
        self.push_since_end = torch.where(ended, torch.zeros_like(self.push_since_end),
                                          torch.where(self.push_active, self.push_since_end, self.push_since_end + dt))
        if self.push_on:
            self.next_in = torch.where(self.push_active, self.next_in, self.next_in - dt)
            start = ~self.push_active & (self.next_in <= 0.0)
            if bool(start.any()):
                ids = start.nonzero(as_tuple=False).squeeze(-1)
                C = _C()
                self._start_pushes(ids)
                self.next_in[ids] = _u(*C.PUSH_INTERVAL_S, (ids.numel(),), env.device)
        self.push_recent.copy_(self.push_active | (self.push_since_end < PUSH_RECENT_S))
        F, T = self._push_wrench()
        if self.drag_on:
            self.drag_force = self._drag()
            F[:, self.wheel_k] += self.drag_force
        self._a.write_external_wrench_to_sim(F, T)


# =========================================================================== blackboard
def publish(env) -> None:
    """Put this module's per-step keys on the ``xt_state`` blackboard (see module docstring)."""
    xt = _xt()
    fr = getattr(env, "_xt_friction", None)
    if fr is not None:
        xt.put(env, "mu_wheel", fr.mu)
        xt.put(env, "mu_min", fr.mu_min)
    fo = getattr(env, "_xt_forces", None)
    if fo is not None:
        xt.put(env, "push_active", fo.push_active)
        xt.put(env, "push_recent", fo.push_recent)
    pl = getattr(env, "_xt_payload", None)
    if pl is not None:
        xt.put(env, "payload_kg", pl["kg"])


def push_grace(env, seconds: float) -> torch.Tensor:
    """bool[B]: a push is acting or ended less than ``seconds`` ago."""
    fo = getattr(env, "_xt_forces", None)
    if fo is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return fo.push_active | (fo.push_since_end < seconds)


# =========================================================================== obstacle-lane placement
def obstacle_placement_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
    """Reset event (must run BEFORE ``reset_base``): robots whose coming episode starts in the obstacle lane
    (``twofold_commands.obstacle_placement``) spawn on an obstacle tile of their current row -- the fast-obstacle
    column when ``place_fast_obstacle`` is set, else one of the other OBSTACLE_TILES (CP 7.1 lane 13); every
    other robot goes back to its home column (the one mjlab assigned by TERRAIN_SHARES at start-up)."""
    C = _C()
    t = env.scene.terrain
    if t is None or getattr(t, "terrain_origins", None) is None or getattr(t, "terrain_types", None) is None:
        return
    ids = _ids(env, env_ids)
    if ids.numel() == 0:
        return
    home = getattr(env, "_xt_home_terrain_type", None)
    if home is None or home.shape[0] != env.num_envs:
        home = t.terrain_types.clone()
        env._xt_home_terrain_type = home
    try:
        from .twofold_commands import obstacle_placement

        place, fast = obstacle_placement(env, ids)
    except (ImportError, KeyError, AttributeError, ValueError):  # no lane command term: everyone home
        place = torch.zeros(ids.numel(), dtype=torch.bool, device=env.device)
        fast = place.clone()
    names = list(t.cfg.terrain_generator.sub_terrains.keys())
    others = [names.index(n) for n in C.OBSTACLE_TILES if n in names and n != "fast_obstacles"]
    col = home[ids].clone()
    if "fast_obstacles" in names:
        col = torch.where(place & fast, torch.full_like(col, names.index("fast_obstacles")), col)
    if others:
        pick = torch.tensor(others, device=env.device)[torch.randint(len(others), (ids.numel(),), device=env.device)]
        col = torch.where(place & ~(fast & ("fast_obstacles" in names)), pick, col)
    t.terrain_types[ids] = col
    t.env_origins[ids] = t.terrain_origins[t.terrain_levels[ids], col]
