"""B0 building blocks (MASTER_PLAN.md §5): one reward set with a rolling and a
gait regime, the stroke drive, PS-envelope terminations, driver-shaped commands
and the curriculum helpers. Only ``config/dhav1w/b0_env_cfg.py`` uses them.

Regime weight ``g = clip((cmd_x - g_lo) / (g_hi - g_lo), 0, 1)``: 0 while the
command is one the wheels can roll (<= 3.1 m/s), 1 once it needs the legs
(>= 3.4 m/s). It is keyed to the COMMAND (an actor input), never to body speed,
so the policy cannot move itself between regimes to dodge a penalty.

Every per-wheel tensor here is in leg order FL, FR, RL, RR (the axle sites and
the ``wheels_ground_contact`` primaries are both declared in that order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as K
from xterra_loco.mjlab.tasks.velocity.mdp.r1 import (
    XTerraAcsVelocityCommand,
    XTerraAcsVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

G_LO, G_HI = 3.1, 3.4
"""Regime blend edges [m/s]. Sustained rolling tops out at 3.08-3.21 m/s
(teammate audit; R1b ``model_800``), so commands above 3.4 cannot be met by
the wheels alone."""

NOMINAL_MASS = 22.91
"""Robot mass [kg] the evaluator reports for the unloaded robot. CoT terms
normalise by this constant, not the per-env payload mass, so a heavy env is
charged for the extra energy it really spends."""

WHEEL_JOINT_IDX = (3, 7, 11, 15)
LEG_JOINT_IDX = tuple(i for i in range(16) if i not in WHEEL_JOINT_IDX)
WHEEL_FWD_SIGN = (1.0, 1.0, 1.0, 1.0)
"""Sign that maps each wheel joint's velocity to "positive = rolling forward".
All four wheel joints spin about the calf body's +y axis with no rotated
frames, so +omega rolls the contact point backward and the hub forward on
every corner. Asserted against the simulator by ``scripts/test_b0.py``."""

_GRAVITY = 9.81


def regime_g(env: "ManagerBasedRlEnv", command_name: str = "twist",
             g_lo: float = G_LO, g_hi: float = G_HI) -> torch.Tensor:
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.clamp((cmd_x - g_lo) / (g_hi - g_lo), 0.0, 1.0)


def regime_mix(inner: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Scale a term by ``(1-g) * roll_scale + g * gait_scale``.

    roll_scale = gait_scale = 1 reproduces the wrapped term exactly, which is how
    the B1 stage keeps the stock reward; G2 lowers gait_scale on the terms that
    tax the motions a stroke needs (MASTER_PLAN.md E3).
    """

    def term(env: "ManagerBasedRlEnv", roll_scale: float = 1.0, gait_scale: float = 1.0,
             regime_command_name: str = "twist", **params) -> torch.Tensor:
        value = inner(env, **params)
        if roll_scale == gait_scale:
            return value * roll_scale
        g = regime_g(env, regime_command_name)
        return value * ((1.0 - g) * roll_scale + g * gait_scale)

    term.__name__ = f"regime_mix_{inner.__name__}"
    return term


def yaw_speed_scaled(inner: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Yaw-tracking weight x (1 + 0.5 * clip(cmd_x - 2, 0, 1)): x1.5 above 3 m/s
    (PS: the robot must yaw comfortably at its top speed)."""

    def term(env: "ManagerBasedRlEnv", yaw_command_name: str = "twist", **params) -> torch.Tensor:
        cmd_x = env.command_manager.get_command(yaw_command_name)[:, 0]
        return inner(env, **params) * (1.0 + 0.5 * torch.clamp(cmd_x - 2.0, 0.0, 1.0))

    term.__name__ = f"yaw_speed_scaled_{inner.__name__}"
    return term


def progress_capped_at_command(inner: Callable[..., torch.Tensor], margin: float = 0.1) -> Callable[..., torch.Tensor]:
    """Cap ``directional_progress`` at the commanded planar speed (+ ``margin``).

    The raw term pays progress up to ``max_progress_rate`` (6.5 m/s in B0) whatever
    the command, so at 2.5 m/s commands running flat out (+0.75 m/s progress) beat
    the loosened tracking kernels: b1_gate4 model_2700 did 2.0 -> 2.40 and
    2.5 -> 3.25 m/s. Capped, extra speed earns nothing and only costs tracking; a
    command above the robot's ceiling still pays everything up to its top speed.
    """

    def term(env: "ManagerBasedRlEnv", command_name: str = "twist", **params) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        cap = torch.norm(cmd[:, :2], dim=1) + margin
        return torch.minimum(inner(env, command_name=command_name, **params), cap)

    term.__name__ = f"capped_{inner.__name__}"
    return term


# ------------------------------------------------------------ plain rewards
def alive(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """1 per step. Keeps the per-step total positive so ending an episode early
    never pays (R1b: -3.9 per 1000 steps at caps <= 1.0 drove 4 collapses)."""
    return torch.ones(env.num_envs, device=env.device)


def _mech_power(env: "ManagerBasedRlEnv", joint_ids) -> torch.Tensor:
    robot = env.scene["robot"]
    tau = robot.data.qfrc_actuator[:, joint_ids]
    qd = robot.data.joint_vel[:, joint_ids]
    return torch.sum(torch.abs(tau * qd), dim=1)


def cost_of_transport(env: "ManagerBasedRlEnv", command_name: str = "twist",
                      joints: str = "all", v_floor: float = 0.5) -> torch.Tensor:
    """Mechanical CoT  sum|tau*qdot| / (m g max(|cmd_x|, v_floor))  [-].

    The PS metric itself, normalised by the COMMANDED speed so the energy/speed
    trade-off has the same weight at every command (Fu 2111.01674: energy plus
    speed selects the gait for each speed). ``joints="legs"`` gives the leg-only
    share, used to keep the legs passive while rolling (Lee 2405.01792)."""
    ids = list(LEG_JOINT_IDX) if joints == "legs" else list(range(16))
    cmd_x = env.command_manager.get_command(command_name)[:, 0].abs()
    return _mech_power(env, ids) / (NOMINAL_MASS * _GRAVITY * torch.clamp(cmd_x, min=v_floor))


# --------------------------------------------------------------- stroke drive
def _wheel_kinematics(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg, sensor_name: str):
    """Per wheel: grounded flag, leg-driven hub velocity along body x, hub ground
    velocity along the heading, forward-signed wheel speed [rad/s]."""
    robot = env.scene["robot"]
    d = robot.data
    p_hub = d.site_pos_w[:, asset_cfg.site_ids]            # [B,4,3]
    v_hub = d.site_lin_vel_w[:, asset_cfg.site_ids]        # [B,4,3]
    p_base = d.root_link_pos_w.unsqueeze(1)
    v_base = d.root_link_lin_vel_w.unsqueeze(1)
    w_base = d.root_link_ang_vel_w.unsqueeze(1).expand_as(v_hub)
    # Leg-driven part only: remove the rigid-body velocity of the base at the hub
    # point, so a yawing or pitching body with frozen legs produces zero sweep.
    v_rigid = v_base + torch.cross(w_base, p_hub - p_base, dim=-1)
    quat = d.root_link_quat_w.unsqueeze(1).expand(-1, v_hub.shape[1], -1)
    v_leg_b = quat_apply_inverse(quat, v_hub - v_rigid)    # [B,4,3]
    # Rolling direction: body +x projected onto the ground plane.
    fwd = quat_apply(d.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, 3))
    fwd = fwd.clone()
    fwd[:, 2] = 0.0
    fwd = fwd / torch.linalg.norm(fwd, dim=1, keepdim=True).clamp(min=1e-6)
    v_hub_fwd = torch.sum(v_hub * fwd.unsqueeze(1), dim=-1)  # [B,4]
    sign = torch.tensor(WHEEL_FWD_SIGN, device=env.device)
    omega = d.joint_vel[:, list(WHEEL_JOINT_IDX)] * sign    # [B,4]
    sensor = env.scene[sensor_name]
    grounded = (sensor.data.found > 0).float()              # [B,4]
    return grounded, v_leg_b[..., 0], v_hub_fwd, omega


def stroke(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg,
           sensor_name: str = "wheels_ground_contact", v_max: float = 3.0,
           omega_gate: float = 34.0, command_name: str = "twist") -> torch.Tensor:
    """g * sum_i c_i * clip(-v_leg_x,i, -v_max, v_max) * 1[omega_i >= omega_gate].

    SIGNED: a grounded hub sweeping backward is paid; a grounded hub moving
    forward is charged (that wheel would over-speed and brake); an airborne
    return is neutral. So only "push in stance, return in air" earns net reward
    over a cycle -- the stroke -- and its value equals the legs' contribution to
    body speed (v_body = v_rim + v_sweep). The omega gate (rim >= 2.9 m/s) stops
    "slow the rim and sweep instead"; the slip term stops "sweep while the
    contact slides". Zero outside the gait regime."""
    grounded, v_leg_x, _, omega = _wheel_kinematics(env, asset_cfg, sensor_name)
    gate = (omega >= omega_gate).float()
    per_wheel = grounded * torch.clamp(-v_leg_x, -v_max, v_max) * gate
    return regime_g(env, command_name) * per_wheel.sum(dim=1)


def longitudinal_slip(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg,
                      sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """sum_i c_i * |v_hub_fwd,i - omega_i * r|  [m/s].

    Along the rolling direction ONLY: DHAV yaws by skid-steering its four fixed
    wheels, so lateral slip is how it turns and must stay free (PS: yaw at
    speed). A grounded wheel that grips makes this zero."""
    grounded, _, v_hub_fwd, omega = _wheel_kinematics(env, asset_cfg, sensor_name)
    slip = (v_hub_fwd - omega * float(K.DHAV1W_WHEEL_RADIUS)).abs()
    return (grounded * slip).sum(dim=1)


def wheel_impact(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact",
                 bw_frac: float = 1.5) -> torch.Tensor:
    """sum_i relu(|F_i| - bw_frac * m g) / (m g): per-wheel contact force above
    1.5 nominal body weights. Keeps landings within what hardware survives."""
    sensor = env.scene[sensor_name]
    f = torch.linalg.norm(sensor.data.force, dim=-1)        # [B,4]
    bw = NOMINAL_MASS * _GRAVITY
    return torch.relu(f - bw_frac * bw).sum(dim=1) / bw


_LEG_SAT = torch.tensor([K.EFFORT_HIP, K.EFFORT_HIP, K.EFFORT_KNEE] * 4)
_LEG_VNL = torch.tensor([K.HIP_NO_LOAD_SPEED, K.HIP_NO_LOAD_SPEED, K.KNEE_NO_LOAD_SPEED] * 4)


def torque_margin(env: "ManagerBasedRlEnv", frac: float = 0.9) -> torch.Tensor:
    """sum over leg joints of clip((|tau|/tau_avail - frac) / (1 - frac), 0, 1).

    tau_avail = sat * (1 - |qdot| / v_nl) is the DC-motor curve the simulator
    clips to. The README calls the curve between its endpoints an approximation,
    so a gait living on the edge of it is a gait that may not exist on hardware."""
    robot = env.scene["robot"]
    ids = list(LEG_JOINT_IDX)
    tau = robot.data.qfrc_actuator[:, ids].abs()
    qd = robot.data.joint_vel[:, ids].abs()
    sat, vnl = _LEG_SAT.to(env.device), _LEG_VNL.to(env.device)
    avail = torch.clamp(sat * (1.0 - qd / vnl), min=1e-3)
    return torch.clamp((tau / avail - frac) / (1.0 - frac), 0.0, 1.0).sum(dim=1)


def tilt_beyond(env: "ManagerBasedRlEnv", limit_deg: float = 25.0) -> torch.Tensor:
    """relu(tilt - limit) [rad]: free attitude inside +-25 deg, charged beyond.
    Replaces ``flat_orientation`` in the gait regime (a stroke pitches)."""
    g = env.scene["robot"].data.projected_gravity_b
    tilt = torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0))
    return torch.relu(tilt - math.radians(limit_deg))


def height_band(env: "ManagerBasedRlEnv", nominal: float = 0.44049, band: float = 0.08) -> torch.Tensor:
    """relu(|z_base - z_origin - nominal| - band) [m]. Replaces ``base_height`` in
    the gait regime: a band, not a target, so the trunk may bob within +-8 cm."""
    z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.relu((z - nominal).abs() - band)


def leg_ground_contact(env: "ManagerBasedRlEnv", sensor_name: str = "leg_ground_touch") -> torch.Tensor:
    """Number of thigh/calf collision geoms touching the ground (Walk These Ways,
    arXiv 2212.03238, Table 1 "thigh/calf collision"). A stroke swings the legs
    low; a knee or shin strike at speed is a trip and a hardware risk."""
    found = env.scene[sensor_name].data.found
    return (found > 0).float().sum(dim=1)


# --------------------------------------------------------------- terminations
def leg_ground_termination(env: "ManagerBasedRlEnv", sensor_name: str = "leg_ground_touch") -> torch.Tensor:
    """Any hip/thigh/calf touching the ground ends the episode. Hard rule (user,
    2026-11-07): only the wheels may touch the floor."""
    return (env.scene[sensor_name].data.found > 0).any(dim=1)


def self_contact(env: "ManagerBasedRlEnv", sensor_name: str = "self_collision",
                 force_threshold: float = 5.0) -> torch.Tensor:
    """Any robot-robot contact above ``force_threshold`` N ends the episode (PS:
    no self-collisions; CaT 2403.18765: constraints as terminations)."""
    data = env.scene[sensor_name].data
    if data.force_history is not None:
        mag = torch.linalg.norm(data.force_history, dim=-1)  # [B,N,H]
        return (mag > force_threshold).flatten(1).any(dim=1)
    return (data.found > 0).any(dim=1)


# ---------------------------------------------------------------- terrain tile
def flat_tile_mask(env: "ManagerBasedRlEnv", flat_col: int = 0) -> torch.Tensor:
    """True where the robot currently stands on the flat column or outside the
    grid (the border is flat). Rows run along x and columns along y
    (``TerrainGenerator._get_sub_terrain_position``); the column is read from
    the robot's y position, not its spawn column, because a robot can drive
    across columns."""
    terrain = env.scene.terrain
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if gen is None or getattr(terrain, "terrain_origins", None) is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    num_rows, num_cols = terrain.terrain_origins.shape[:2]
    sx, sy = float(gen.size[0]), float(gen.size[1])
    pos = env.scene["robot"].data.root_link_pos_w
    col = torch.floor((pos[:, 1] + num_cols * sy * 0.5) / sy).long()
    row = torch.floor((pos[:, 0] + num_rows * sx * 0.5) / sx).long()
    inside = (col >= 0) & (col < num_cols) & (row >= 0) & (row < num_rows)
    return ~inside | (col == flat_col)


# ------------------------------------------------------------------ commands
class XTerraB0VelocityCommand(XTerraAcsVelocityCommand):
    """ACS command + three B0 rules (MASTER_PLAN.md §5.2):

    1. Lateral and yaw commands shrink with |cmd_x| and are only re-drawn on
       about 1 in 4 resamples, so at speed the robot gets a driver's inputs, not
       a new heading every 1-2 s (R1b E8).
    2. Off the flat column, cmd_x is capped at ``rough_cap_x``: nobody is asked
       for 6 m/s over 10 cm obstacles.
    3. Speed certification (band metrics) counts robots on flat ground only.
       Rough-tile robots are marked as probe envs while the parent accumulates
       its band metrics, then restored; probe envs never certify.
    """

    cfg: "XTerraB0VelocityCommandCfg"

    def __init__(self, cfg: "XTerraB0VelocityCommandCfg", env):
        super().__init__(cfg, env)
        self.on_flat = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._held_yz = torch.zeros(self.num_envs, 2, device=self.device)
        self.is_dash_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        c = self.cfg
        cmd = self.vel_command_b[env_ids]
        # 1. hold y/yaw on most resamples (new draws only with prob redraw_prob,
        #    and always at an episode start).
        fresh = (torch.rand(env_ids.numel(), device=self.device) < c.yz_redraw_prob) | (
            self._env.episode_length_buf[env_ids] <= 1
        )
        # Forward-only envs keep the parent's zero y/yaw (their lane contract);
        # without this the held values of an earlier segment leaked back in.
        fresh = fresh | self.is_forward_env[env_ids]
        held = self._held_yz[env_ids]
        y = torch.where(fresh, cmd[:, 1], held[:, 0])
        z = torch.where(fresh, cmd[:, 2], held[:, 1])
        vx = cmd[:, 0].abs()
        t = torch.clamp((vx - c.shrink_from) / (c.shrink_to - c.shrink_from), 0.0, 1.0)
        y_max = c.y_max_slow + (c.y_max_fast - c.y_max_slow) * t
        z_max = c.yaw_max_slow + (c.yaw_max_fast - c.yaw_max_slow) * t
        y = torch.clamp(y, -y_max, y_max)
        z = torch.clamp(z, -z_max, z_max)
        self._held_yz[env_ids, 0] = y
        self._held_yz[env_ids, 1] = z
        self.vel_command_b[env_ids, 1] = y
        heading = self.is_heading_env[env_ids]
        self.vel_command_b[env_ids, 2] = torch.where(heading, self.vel_command_b[env_ids, 2], z)
        # 1b. dash lane (the PS run: a 100 m dash from a standing pose, stick at max).
        # Drawn at episode start only: the robot stands, the command jumps straight
        # to the current forward cap with no lateral/yaw, and is held for the whole
        # episode. ACS never trains that 0 -> cap jump on its own.
        if c.dash_frac > 0.0:
            start = self._env.episode_length_buf[env_ids] <= 1
            draw = (torch.rand(env_ids.numel(), device=self.device) < c.dash_frac) \
                & ~self.is_standing_env[env_ids] & ~self.is_heading_env[env_ids]
            self.is_dash_env[env_ids] = torch.where(start, draw, self.is_dash_env[env_ids])
            d = self.is_dash_env[env_ids]
            if bool(d.any()):
                ids = env_ids[d]
                self.vel_command_b[ids, 0] = float(self.cfg.ranges.lin_vel_x[1])
                self.vel_command_b[ids, 1] = 0.0
                self.vel_command_b[ids, 2] = 0.0
                self._held_yz[ids] = 0.0
        # 2. rough-tile forward cap
        flat = flat_tile_mask(self._env, c.flat_col)[env_ids]
        capped = torch.clamp(self.vel_command_b[env_ids, 0], max=c.rough_cap_x)
        self.vel_command_b[env_ids, 0] = torch.where(flat, self.vel_command_b[env_ids, 0], capped)
        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    def _update_metrics(self) -> None:
        # 3. flat-only certification
        self.on_flat = flat_tile_mask(self._env, self.cfg.flat_col)
        saved = self.is_probe_env.clone()
        self.is_probe_env |= ~self.on_flat
        try:
            super()._update_metrics()
        finally:
            self.is_probe_env.copy_(saved)


@dataclass(kw_only=True)
class XTerraB0VelocityCommandCfg(XTerraAcsVelocityCommandCfg):
    rough_cap_x: float = 2.5
    flat_col: int = 0
    yz_redraw_prob: float = 0.25
    shrink_from: float = 1.0
    shrink_to: float = 2.0
    y_max_slow: float = 1.0
    y_max_fast: float = 0.3
    yaw_max_slow: float = 1.0
    yaw_max_fast: float = 0.6
    dash_frac: float = 0.0

    def build(self, env: "ManagerBasedRlEnv") -> XTerraB0VelocityCommand:
        return XTerraB0VelocityCommand(self, env)


def upgrade_twist_to_b0(env_cfg, **fields) -> None:
    """Swap the twist term for the B0 subclass IN PLACE, keeping every field."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    env_cfg.commands["twist"] = XTerraB0VelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)}, **fields
    )


# -------------------------------------------------------------- curriculum
def event_ramp(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, event_name: str,
               key: str, axes: tuple[str, ...], start: float, end: float,
               num_steps: int) -> dict[str, torch.Tensor]:
    """Linearly ramp ``params[key][axis] = (-v, v)`` of an event term from
    ``start`` to ``end`` over ``num_steps`` env steps (the push ramp)."""
    del env_ids
    step = float(getattr(env, "common_step_counter", 0))
    v = start + (end - start) * min(step / max(num_steps, 1), 1.0)
    cfg = env.event_manager.get_term_cfg(event_name)
    rng = dict(cfg.params[key])
    for a in axes:
        rng[a] = (-v, v)
    cfg.params[key] = rng
    return {"magnitude": torch.tensor(v)}


class push_impulse:
    """The PS push: a lateral FORCE held for ``duration_s`` (250 N x 0.1 s), not a
    velocity kick. The velocity change is then impulse / mass, as it is on the
    robot: 1.09 m/s unloaded (22.9 kg), 0.76 m/s with 10 kg on top. A uniform
    velocity kick (mjlab ``push_by_setting_velocity``) gives a loaded, high-COM
    robot the same 1.2 m/s, about 50% beyond the PS, and that combination was where
    B1's first probe tipped over.

    Each env runs its own timer: idle for ``cooldown_s``, then a wrench on the base
    COM for ``duration_s``. Lateral magnitude is U(0.5, 1) * ``force_y_max`` with a
    random sign (so the PS magnitude is well covered, not just its average), plus a
    smaller fore-aft component U(-force_x_max, force_x_max). ``force_y_max`` is read
    at every call, so ``event_param_ramp`` can ramp it. Use with ``mode="step"``.

    Swaying payload (doubt session: "payloads may be asymmetric or actively moving
    (e.g., a swinging mechanism)"): a continuous horizontal force
    F = m_p * a_p * (2 pi f)^2 * sin(2 pi f t + phi) along a random horizontal
    direction, the reaction of a payload of mass m_p ~ U(0, 5) kg swinging with
    amplitude a_p = 3 cm at f ~ U(0.5, 2) Hz (up to ~24 N). ``sway_scale`` (0..1,
    ramped by the fall gate) multiplies it; 0 disables it. Re-drawn after every push.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._asset = env.scene[cfg.params["asset_cfg"].name]
        self._body_ids = cfg.params["asset_cfg"].body_ids
        self._n = env.num_envs
        self._dev = env.device
        self._dt = env.step_dt
        lo, hi = cfg.params["cooldown_s"]
        self._cool = (lo, hi)
        self._left = torch.rand(self._n, device=self._dev) * (hi - lo) + lo
        self._active = torch.zeros(self._n, dtype=torch.bool, device=self._dev)
        self._remaining = torch.zeros(self._n, device=self._dev)
        self._nb = len(self._body_ids) if isinstance(self._body_ids, list) else self._asset.num_bodies
        self._push = torch.zeros((self._n, 3), device=self._dev)      # current push force (0 when idle)
        self._sway_amp = torch.zeros(self._n, device=self._dev)
        self._sway_w = torch.zeros(self._n, device=self._dev)
        self._sway_ph = torch.zeros(self._n, device=self._dev)
        self._sway_dir = torch.zeros((self._n, 3), device=self._dev)
        self._redraw_sway(torch.arange(self._n, device=self._dev))

    def _redraw_sway(self, ids: torch.Tensor) -> None:
        n = ids.numel()
        f_hz = 0.5 + 1.5 * torch.rand(n, device=self._dev)
        w = 2.0 * math.pi * f_hz
        m_p = 5.0 * torch.rand(n, device=self._dev)
        self._sway_w[ids] = w
        self._sway_amp[ids] = m_p * 0.03 * w * w
        self._sway_ph[ids] = 2.0 * math.pi * torch.rand(n, device=self._dev)
        ang = 2.0 * math.pi * torch.rand(n, device=self._dev)
        self._sway_dir[ids, 0] = torch.cos(ang)
        self._sway_dir[ids, 1] = torch.sin(ang)

    def __call__(self, env, env_ids, asset_cfg, force_y_max: float, force_x_max: float,
                 duration_s: float, cooldown_s: tuple[float, float], sway_scale: float = 0.0) -> None:
        del env, env_ids, asset_cfg, cooldown_s
        self._remaining[self._active] -= self._dt
        done = self._active & (self._remaining <= 1e-6)
        if done.any():
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            self._push[ids] = 0.0
            self._active[ids] = False
            lo, hi = self._cool
            self._left[ids] = torch.rand(ids.numel(), device=self._dev) * (hi - lo) + lo
            self._redraw_sway(ids)
        self._left -= self._dt
        go = (~self._active) & (self._left <= 0)
        changed = done.clone()
        if go.any():
            ids = go.nonzero(as_tuple=False).squeeze(-1)
            n = ids.numel()
            sign = torch.where(torch.rand(n, device=self._dev) < 0.5, -1.0, 1.0)
            self._push[ids, 1] = sign * (0.5 + 0.5 * torch.rand(n, device=self._dev)) * float(force_y_max)
            self._push[ids, 0] = (torch.rand(n, device=self._dev) * 2 - 1) * float(force_x_max)
            self._remaining[ids] = float(duration_s)
            self._active[ids] = True
            changed |= go
        if sway_scale > 0.0:
            self._sway_ph += self._sway_w * self._dt
            sway = (float(sway_scale) * self._sway_amp * torch.sin(self._sway_ph)).unsqueeze(1) * self._sway_dir
            total = self._push + sway
            ids = torch.arange(self._n, device=self._dev)                 # sway moves every step
        else:
            if not changed.any():
                return
            ids = changed.nonzero(as_tuple=False).squeeze(-1)
            total = self._push
        f = total[ids].unsqueeze(1).expand(-1, self._nb, -1).contiguous()
        self._asset.write_external_wrench_to_sim(f, torch.zeros_like(f), env_ids=ids, body_ids=self._body_ids)


def disturbance_gate(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, num_steps: int,
                     advance_below: float = 0.20, retreat_above: float = 0.35,
                     alpha: float = 0.002, flat_col: int | None = 0) -> dict[str, torch.Tensor]:
    """Performance-gated progress ``f`` in [0, 1] for the disturbance ramps (push
    force, COM band), read by ``event_param_ramp(gated=True)``.

    Why: B1 full (job 581379) ramped both on a fixed clock. By iteration 570 (f ~0.38)
    the share of episodes ending in a fall had climbed from ~16% to ~49% (tilt), so
    the clock outran the policy. Here ``f`` moves at most as fast as the old clock
    (``num_steps`` env steps from 0 to 1), and only while the policy copes:

    * fall share (EMA over ended episodes, ``alpha`` per episode) < ``advance_below``:
      f advances;
    * between the two thresholds: f holds;
    * above ``retreat_above``: f backs off at the same rate.

    A "fall" is any non-time-out termination (tilt, trunk contact, self contact, bad
    state). State lives on the env, so a resumed run starts again from f = 0 (easy
    disturbances) and climbs back quickly if the policy already copes.

    Only robots ending on the FLAT column count (``flat_col``; None = all). b1_gate2
    (job 581428) showed why: flat at-cap survival 0.92 while 70% of ALL episodes
    ended in a tilt, because the terrain curriculum keeps promoting robots to the
    rough/obstacle rows they fail on. Counting those, the gate held pushes at 120 N
    for 1000 iterations. ``fall_share_all`` is still logged for diagnosis.

    One call advances at most 10 env steps: on --resume the runner moves
    ``common_step_counter`` from 0 to iteration x 24 in one jump, which otherwise
    counted as thousands of fall-free steps (b1_gate2 started at f = 0.33).
    """
    st = getattr(env, "_xt_dist", None)
    step = int(getattr(env, "common_step_counter", 0))
    if st is None:
        # XT_DIST_F0: start the gate where a previous run left it (a resume would
        # otherwise climb from 0 again; b1_gate5 ended at 0.67). The gate still
        # backs off if falls rise, so a start the policy already handles is safe.
        import os
        f0 = min(max(float(os.environ.get("XT_DIST_F0", "0")), 0.0), 1.0)
        st = {"f": f0, "fall": 0.0, "fall_all": 0.0, "last": step}
        env._xt_dist = st
    dstep = min(max(step - st["last"], 0), 10)
    st["last"] = step
    if env_ids is not None and step > 0:
        ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.as_tensor(env_ids)
        if ids.numel() > 0:
            term = env.termination_manager.terminated[ids].float()
            w = 1.0 - (1.0 - alpha) ** int(ids.numel())
            st["fall_all"] += w * (float(term.mean()) - st["fall_all"])
            if flat_col is not None and hasattr(env, "scene"):
                on_flat = flat_tile_mask(env, flat_col)[ids]
                term = term[on_flat]
            if term.numel() > 0:
                w = 1.0 - (1.0 - alpha) ** int(term.numel())
                st["fall"] += w * (float(term.mean()) - st["fall"])
    rate = dstep / max(num_steps, 1)
    if st["fall"] < advance_below:
        st["f"] = min(st["f"] + rate, 1.0)
    elif st["fall"] > retreat_above:
        st["f"] = max(st["f"] - rate, 0.0)
    return {"f": torch.tensor(st["f"]), "fall_share": torch.tensor(st["fall"]),
            "fall_share_all": torch.tensor(st["fall_all"])}


def event_param_ramp(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, event_name: str,
                     ramps: dict, num_steps: int, gated: bool = False) -> dict[str, torch.Tensor]:
    """Linearly move event params from a start to an end range over ``num_steps``
    env steps: ``ramps = {param: ((lo0, hi0), (lo1, hi1))}``. Used for the COM
    offset ramp. B1 starts at R1b's band (which learned rolling in ~200 it) and
    widens to the PS envelope, the same way the pushes ramp. With ``gated=True`` the
    progress comes from ``disturbance_gate`` instead of the clock."""
    del env_ids
    if gated and getattr(env, "_xt_dist", None) is not None:
        f = float(env._xt_dist["f"])
    else:
        f = min(float(getattr(env, "common_step_counter", 0)) / max(num_steps, 1), 1.0)
    cfg = env.event_manager.get_term_cfg(event_name)
    out = {}
    for name, (start, end) in ramps.items():
        if isinstance(start, (int, float)):          # scalar parameter
            v = float(start) + (float(end) - float(start)) * f
            cfg.params[name] = v
            out[name] = torch.tensor(v)
        else:                                        # (lo, hi) range
            (lo0, hi0), (lo1, hi1) = start, end
            lo, hi = lo0 + (lo1 - lo0) * f, hi0 + (hi1 - hi0) * f
            cfg.params[name] = (lo, hi)
            out[f"{name}_hi"] = torch.tensor(hi)
    return out


def b0_diagnostics(env: "ManagerBasedRlEnv", env_ids: torch.Tensor,
                   asset_cfg: SceneEntityCfg, command_name: str = "twist",
                   sensor_name: str = "wheels_ground_contact") -> dict[str, torch.Tensor]:
    """Logging only: negative-step fraction (falling-pays alarm), stroke sweep
    and slip in the gait band, share of robots on flat tiles."""
    del env_ids
    rew = getattr(env, "reward_buf", None)
    neg = (rew < 0).float().mean() if rew is not None else torch.tensor(0.0)
    g = regime_g(env, command_name)
    grounded, v_leg_x, v_hub_fwd, omega = _wheel_kinematics(env, asset_cfg, sensor_name)
    sweep = (grounded * (-v_leg_x)).sum(dim=1)
    slip = (grounded * (v_hub_fwd - omega * float(K.DHAV1W_WHEEL_RADIUS)).abs()).sum(dim=1)
    gait = (g > 0.5).float()
    n = gait.sum().clamp(min=1.0)
    term = env.command_manager.get_term(command_name)
    flat = getattr(term, "on_flat", None)
    return {
        "neg_step_frac": neg,
        "sweep_gait": (sweep * gait).sum() / n,
        "slip_gait": (slip * gait).sum() / n,
        "gait_share": gait.mean(),
        "flat_share": flat.float().mean() if flat is not None else torch.tensor(1.0),
    }
