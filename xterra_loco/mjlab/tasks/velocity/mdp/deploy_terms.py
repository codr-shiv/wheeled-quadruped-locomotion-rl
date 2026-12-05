"""Terms for the Deploy task (DEPLOYABILITY_RESEARCH.md section 6).

Each term reproduces a published formula. The source is given in the docstring:
  * robot_lab (github.com/fan-ziqi/robot_lab, Unitree Go2-W wheeled config,
    ``tasks/manager_based/locomotion/velocity/mdp/rewards.py``),
  * Lee et al. 2405.01792 (ETH wheeled-legged ANYmal),
  * legged_gym (``legged_robot.py``),
  * the problem statement (PS) push spec.

Pure-tensor helpers (``*_value``) are separated from the env-reading wrappers so
they can be unit-tested on CPU without a simulator (tests/test_deploy_terms.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")

# Leg effort / no-load speed / knee ratio, all from dhav1w_constants (the single source of truth). The DC no-load
# speeds feed only the legacy law="dc" soft limit and the audit-style rate scales; training uses law="plant".
_LEG_SAT = {"hip": _C.EFFORT_HIP, "thigh": _C.EFFORT_HIP, "calf": _C.EFFORT_KNEE}
_LEG_VNL = {"hip": _C.HIP_NO_LOAD_SPEED, "thigh": _C.HIP_NO_LOAD_SPEED, "calf": _C.KNEE_NO_LOAD_SPEED}
_LEG_RATIO = {"hip": 1.0, "thigh": 1.0, "calf": _C.KNEE_REDUCTION}
WHEEL_ROLL_LIMIT = _C.WHEEL_ROLL_LIMIT
WHEEL_RADIUS = _C.DHAV1W_WHEEL_RADIUS


# --------------------------------------------------------------------------- #
# Pure helpers.
# --------------------------------------------------------------------------- #
def height_deadband_value(h: torch.Tensor, target: float, deadband: float) -> torch.Tensor:
    """relu(|h - target| - deadband)^2. Lee et al. 2405.01792 penalise base height
    only outside a 0.05 m band around nominal."""
    return torch.square(torch.clamp(torch.abs(h - target) - deadband, min=0.0))


def available_torque(sat: torch.Tensor, vnl: torch.Tensor, tau: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
    """Torque the DC motor can deliver in the direction of ``tau`` at speed ``dq``.

    Same law as scripts/_actuator.py: tau_max = sat * (1 - dq / vnl) for positive
    torque, tau_min = sat * (-1 - dq / vnl) for negative, each capped at sat."""
    hi = torch.clamp(sat * (1.0 - dq / vnl), min=0.0, max=None)
    lo = torch.clamp(sat * (1.0 + dq / vnl), min=0.0, max=None)
    return torch.minimum(torch.where(tau >= 0, hi, lo), sat)


def soft_torque_limit_value(tau, dq, sat, vnl, frac: float) -> torch.Tensor:
    """sum(relu(|tau| - frac * tau_avail) / sat) over joints.

    legged_gym ``_reward_torque_limits`` form (clip(|tau| - soft_limit * limit, 0)),
    with the soft limit at 0.75 (P3O 2309.15430's 75% torque constraint; PDF: the
    motors are derated) and the limit taken from the speed-dependent DC curve.
    Divided by the stall torque so hip/thigh and calf violations are comparable."""
    avail = available_torque(sat, vnl, tau, dq)
    return torch.sum(torch.clamp(torch.abs(tau) - frac * avail, min=0.0) / sat, dim=-1)


def contact_force_excess_value(force_mag: torch.Tensor, threshold: float) -> torch.Tensor:
    """sum(relu(|F| - threshold)). robot_lab ``contact_forces`` (legged_gym
    ``_reward_feet_contact_forces``)."""
    return torch.sum(torch.clamp(force_mag - threshold, min=0.0), dim=-1)


KNEE_ZERO_SPEED = _C.XT_ZERO_SPEED / _C.KNEE_REDUCTION   # official knee curve 2 tau(2 w): zero torque at ~12.15 rad/s


THIGH_ZERO_SPEED = _C.XT_ZERO_SPEED   # official hip / thigh curve: zero torque at ~24.3 rad/s


def thigh_drive_value(dq_thigh: torch.Tensor, cap: float) -> torch.Tensor:
    """mean over thighs of min(|dq| / w0_thigh, cap). Speed-push branch I (2026-11-30, SPEED_RESEARCH.md): G and H
    plateau at ~5.0 m/s with the rear knee at its zero-torque speed, a short fast stride (3.6-3.9 Hz, thigh amplitude
    0.22-0.26 rad) and thighs at ~30 % of their speed; best_s2 reaches 5.87 m/s with a long thigh-led stroke (3.2 Hz,
    0.35 rad, thigh p95 0.54). A positive, bounded incentive for thigh swing speed asks for a thigh-led stroke without
    taking thrust away from the knee (knee penalties B / B2 removed thrust and the policy stopped stroking)."""
    return torch.clamp(dq_thigh.abs() / THIGH_ZERO_SPEED, max=cap).mean(dim=-1)


def thigh_drive(env: "ManagerBasedRlEnv", cap: float = 0.6, gate_v: float = WHEEL_ROLL_LIMIT, command_name: str = "twist",
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_thigh_joint",))) -> torch.Tensor:
    """Paid only while the forward command is above `gate_v` (the wheel limit: the leg-stroking regime)."""
    asset = env.scene[asset_cfg.name]
    v = thigh_drive_value(asset.data.joint_vel[:, asset_cfg.joint_ids], cap)
    return v * (env.command_manager.get_command(command_name)[:, 0] > float(gate_v)).float()


def upward_value(gravity_z: torch.Tensor) -> torch.Tensor:
    """(1 - g_z)^2: 4 when upright (g_z = -1). robot_lab ``upward``."""
    return torch.square(1.0 - gravity_z)


def upright_scale(gravity_z: torch.Tensor) -> torch.Tensor:
    """robot_lab's uprightness gate clamp(-g_z, 0, 0.7) / 0.7."""
    return torch.clamp(-gravity_z, 0.0, 0.7) / 0.7


# --------------------------------------------------------------------------- #
# Rewards.
# --------------------------------------------------------------------------- #
def base_height_deadband(
    env: "ManagerBasedRlEnv",
    target_height: float,
    deadband: float = 0.05,
    sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Lee et al. 2405.01792 base-height penalty with a +-0.05 m deadband.

    Height is measured above the terrain under the robot when ``sensor_name``
    names a terrain ray-cast sensor (mean of its hits), else world z."""
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2]
    if sensor_name is not None:
        hits = env.scene[sensor_name].data.hit_pos_w[..., 2]
        ground = torch.nan_to_num(hits, nan=0.0).mean(dim=-1)
        z = z - ground
    return height_deadband_value(z, target_height, deadband)


def _leg_limits(env, asset, joint_ids):
    cache = getattr(env, "_xt_deploy_leg_limits", None)
    if cache is None:
        names = [asset.joint_names[j] for j in joint_ids]
        kind = [next(k for k in _LEG_SAT if f"_{k}_" in n) for n in names]
        sat = torch.tensor([_LEG_SAT[k] for k in kind], device=env.device)
        vnl = torch.tensor([_LEG_VNL[k] for k in kind], device=env.device)
        ratio = torch.tensor([_LEG_RATIO[k] for k in kind], device=env.device)
        cache = (sat, vnl, ratio)
        env._xt_deploy_leg_limits = cache
    return cache


def plant_available_torque(sat, ratio, tau, dq, effort_scale=None) -> torch.Tensor:
    """Torque the PLANT (official XTerra leg curve, flipped braking: ``xt_curve_actuator.curve_limits``) can deliver
    in the direction of ``tau`` at speed ``dq``. ``effort_scale`` (n_env, 1) follows the effort DR."""
    from xterra_loco import actuator_curves as xtc

    scale = 1.0 if effort_scale is None else effort_scale.expand(dq.shape)
    lo, hi = xtc.limits_torch(dq, ratio.expand(dq.shape), scale)
    return torch.where(tau >= 0, hi.clamp_min(0.0), (-lo).clamp_min(0.0))


def soft_torque_limit(env: "ManagerBasedRlEnv", frac: float = 0.75, asset_cfg: SceneEntityCfg = _ROBOT,
                      law: str = "dc") -> torch.Tensor:
    """See :func:`soft_torque_limit_value`. ``asset_cfg`` must select leg joints only.

    ``law="plant"`` (every E2E stage): available torque = the official leg curve (flipped braking), scaled by the
    robot's effort DR (``env._xt_adr_effort_env``), so torque the real motor can legally give is not penalised and
    the 75 % derating follows the real motor (Review Meet: "do not rely on peak torque").
    ``law="dc"`` (legacy DC-era tasks only): the DC curve."""
    asset: Entity = env.scene[asset_cfg.name]
    jid = asset_cfg.joint_ids
    if isinstance(jid, slice):
        jid = list(range(asset.num_joints))[jid]
    sat, vnl, ratio = _leg_limits(env, asset, jid)
    tau = asset.data.qfrc_actuator[:, jid]
    dq = asset.data.joint_vel[:, jid]
    if law == "dc":
        return soft_torque_limit_value(tau, dq, sat, vnl, frac)
    assert law == "plant", law
    eff = getattr(env, "_xt_adr_effort_env", None)
    avail = plant_available_torque(sat, ratio, tau, dq, None if eff is None else eff.unsqueeze(-1))
    return torch.sum(torch.clamp(torch.abs(tau) - frac * avail, min=0.0) / sat, dim=-1)


def wheel_contact_force_excess(env: "ManagerBasedRlEnv", sensor_name: str, threshold: float) -> torch.Tensor:
    """robot_lab ``contact_forces`` on the wheel contact sensor (net force per wheel)."""
    data = env.scene[sensor_name].data
    force = data.force_history if data.force_history is not None else data.force.unsqueeze(2)
    mag = torch.norm(force, dim=-1).amax(dim=-1)  # [B, wheels], peak over substeps
    return contact_force_excess_value(mag, threshold)


def stand_still_l1(
    env: "ManagerBasedRlEnv",
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """robot_lab ``stand_still``: L1 joint deviation when |cmd| < threshold, upright-gated."""
    asset: Entity = env.scene[asset_cfg.name]
    dev = torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids]
                              - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    return dev * (cmd < command_threshold) * upright_scale(asset.data.projected_gravity_b[:, 2])


def upward(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return upward_value(asset.data.projected_gravity_b[:, 2])


def joint_power_abs(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """robot_lab ``joint_power``: sum |q_dot * tau|."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]
                               * asset.data.qfrc_actuator[:, asset_cfg.joint_ids]), dim=1)


def step_gate_value(cmd: torch.Tensor, vx_max: float, vy_min: float, wz_min: float) -> torch.Tensor:
    """1 where arXiv 2601.10723's gait library steps (yaw / lateral commands at low
    forward speed), 0 where it drives (straight or stationary)."""
    return ((cmd[:, 0].abs() < vx_max)
            & ((cmd[:, 1].abs() >= vy_min) | (cmd[:, 2].abs() >= wz_min))).float()


def feet_air_time_value(last_air: torch.Tensor, first_contact: torch.Tensor, threshold: float) -> torch.Tensor:
    """legged_gym ``_reward_feet_air_time``: sum (last_air_time - threshold) at touchdown."""
    return torch.sum((last_air - threshold) * first_contact, dim=1)


def feet_air_time_gated(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    threshold: float,
    vx_max: float = 1.0,
    vy_min: float = 0.2,
    wz_min: float = 0.3,
) -> torch.Tensor:
    """legged_gym feet air time, paid only inside :func:`step_gate_value`'s gate."""
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    rew = feet_air_time_value(sensor.data.last_air_time, first, threshold)
    return rew * step_gate_value(env.command_manager.get_command(command_name), vx_max, vy_min, wz_min)


def feet_air_time_positive_value(last_air: torch.Tensor, first_contact: torch.Tensor, threshold: float) -> torch.Tensor:
    """sum min(last_air_time, threshold) at touchdown: never negative.

    Isaac Lab's ``feet_air_time_positive_biped`` clips the paid time at the
    threshold and never pays a negative value. Stage 2's legged_gym form
    (air - threshold) was net negative for the robot's short steps, so the policy
    stepped less (DEPLOYABILITY_RESEARCH.md section 7 finding)."""
    return torch.sum(torch.clamp(last_air, min=0.0, max=threshold) * first_contact, dim=1)


def feet_air_time_positive_gated(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    threshold: float,
    vx_max: float = 1.0,
    vy_min: float = 0.2,
    wz_min: float = 0.3,
) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    rew = feet_air_time_positive_value(sensor.data.last_air_time, first, threshold)
    return rew * step_gate_value(env.command_manager.get_command(command_name), vx_max, vy_min, wz_min)


def self_proximity_value(found: torch.Tensor, dist: torch.Tensor, margin: float) -> torch.Tensor:
    """sum over contacting pairs of (relu(margin - dist) / margin)^2, in [0, 1] per pair.

    PDF: "a distance margin may be added, leave a safe gap". ``dist`` > 0 is a
    near-contact inside the detection margin, <= 0 a touch. Normalised so one
    pair at contact costs 1, the same scale as robot_lab's undesired_contacts
    (1 per contacting body)."""
    near = (found > 0).float()
    pen = torch.clamp((margin - dist) / margin, min=0.0, max=1.0) ** 2
    return torch.sum(near * pen, dim=-1)


def self_proximity(env: "ManagerBasedRlEnv", sensor_name: str, margin: float) -> torch.Tensor:
    d = env.scene[sensor_name].data
    return self_proximity_value(d.found, d.dist.squeeze(-1) if d.dist.dim() == 3 else d.dist, margin)


def self_touch(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Terminate on an actual self-touch (dist <= 0). With a detection margin the
    sensor also reports near-contacts (dist > 0), which only the penalty uses."""
    d = env.scene[sensor_name].data
    dist = d.dist.squeeze(-1) if d.dist.dim() == 3 else d.dist
    return torch.any((d.found > 0) & (dist <= 0.0), dim=-1)


# --------------------------------------------------------------------------- #
# Events.
# --------------------------------------------------------------------------- #
class lateral_push_impulse:
    """Problem-statement push: a horizontal force on the base for ~0.1 s.

    PS: "The lateral push will be of 250 N for 0.1 seconds". Magnitude uniform in
    ``force_range`` (trained to 1.2x the PS value), duration in ``duration_s``,
    then a cooldown in ``cooldown_s``. Direction is in the base yaw frame:
    lateral (+-y) with probability ``lateral_frac``, otherwise a uniform heading,
    so fore-aft shoves are also seen. Applied at every speed (pushes while the
    wheels move, PDF). Lifecycle mirrors ``domain_randomization.foot_impulse``.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = cfg.params
        self._asset = env.scene[p["asset_cfg"].name]
        self._body_ids = p["asset_cfg"].body_ids
        self._dev = env.device
        self._dt = env.step_dt
        n = env.num_envs
        self._cool = p["cooldown_s"]
        self._remain = torch.zeros(n, device=self._dev)
        self._active = torch.zeros(n, dtype=torch.bool, device=self._dev)
        self._wait = self._sample(self._cool, n)

    def _sample(self, rng, n):
        lo, hi = rng
        return torch.rand(n, device=self._dev) * (hi - lo) + lo

    def __call__(self, env, env_ids, asset_cfg, force_range, duration_s, cooldown_s, lateral_frac=0.7):
        del env_ids, asset_cfg, cooldown_s
        self._remain[self._active] -= self._dt
        done = self._active & (self._remain <= 0)
        if done.any():
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            z = torch.zeros((len(ids), 1, 3), device=self._dev)
            self._asset.write_external_wrench_to_sim(z, z, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._wait[ids] = self._sample(self._cool, len(ids))
        self._wait -= self._dt
        go = (~self._active) & (self._wait <= 0)
        if not go.any():
            return
        ids = go.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        quat = self._asset.data.root_link_quat_w[ids]  # (w, x, y, z)
        yaw = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                          1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        lateral = torch.rand(n, device=self._dev) < lateral_frac
        side = torch.where(torch.rand(n, device=self._dev) < 0.5, -1.0, 1.0)
        ang = torch.where(lateral, yaw + side * torch.pi / 2, torch.rand(n, device=self._dev) * 2 * torch.pi)
        mag = self._sample(force_range, n)
        f = torch.zeros((n, 1, 3), device=self._dev)
        f[:, 0, 0] = mag * torch.cos(ang)
        f[:, 0, 1] = mag * torch.sin(ang)
        self._asset.write_external_wrench_to_sim(f, torch.zeros_like(f), env_ids=ids, body_ids=self._body_ids)
        self._remain[ids] = self._sample(duration_s, n)
        self._active[ids] = True


# --------------------------------------------------------------------------- #
# Curriculum.
# --------------------------------------------------------------------------- #
def widen_ranges(ranges: dict, maxima: dict, steps: dict, axes, fine: dict | None = None) -> dict:
    """legged_gym ``update_command_curriculum`` step: widen each axis by its step,
    clipped to its maximum. ``ranges[a] = (lo, hi)``; ``maxima[a] = (lo_max, hi_max)``."""
    out = dict(ranges)
    for a in axes:
        lo, hi = ranges[a]
        lo_max, hi_max = maxima[a]
        up = steps[a]
        if fine and a in fine and hi >= fine[a][0]:  # (threshold, step): finer above e.g. the wheel limit
            up = fine[a][1]
        out[a] = (max(lo - steps[a], lo_max), min(hi + up, hi_max))
    return out


def band_promote_ok(rel_err: float, band_steps: float, max_rel_err: float, min_steps: float) -> bool:
    """Promote only with enough top-band samples and a relative error below the bar."""
    return band_steps >= min_steps and rel_err < max_rel_err


def band_level_decision(st: dict, rel: float, cnt: float, promote_err: float, demote_err: float,
                        min_steps: float, min_windows: int, above_floor: bool):
    """Hysteresis on the mean of the last ``min_windows`` valid windows at this level.
    Returns (promote, demote, level_err); clears the window list on a level change."""
    wins = st.setdefault("band_windows", [])
    if cnt >= min_steps:
        wins.append(float(rel))
    if len(wins) < max(1, int(min_windows)):
        return False, False, None
    lvl = sum(wins[-min_windows:]) / min_windows
    up = lvl < promote_err
    down = (not up) and lvl > demote_err and above_floor
    if up or down:
        st["band_windows"] = []
    return up, down, lvl


def raise_to_floor(ranges, st: dict, floor: float | None) -> None:
    """After a carried / resumed curriculum is installed, the forward cap is never below the stage's floor.

    From S2 on the floor is the frozen cap XT_E2E_CAP. Found 2026-11-30 05:00: an S6 cap step (XT_E2E_CAP 4.44)
    warm-started with XT_CARRY_CURRICULUM restored S5's ranges, lin_vel_x [-1.5, 4.19], over the env's 4.44, so the
    step trained at 4.19 and S6 could never raise the speed. S2-S5 (floor = restored cap) and S0 / S1 (floor = the
    wheel limit, below the restored ranges) are unchanged."""
    if floor is None:
        return
    lo, hi = tuple(ranges.lin_vel_x)
    if hi < float(floor) - 1e-9:
        ranges.lin_vel_x = (lo, float(floor))
        if "ranges" in st:
            st["ranges"]["lin_vel_x"] = [lo, float(floor)]


def command_levels_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    lin_term: str,
    ang_term: str,
    maxima: dict,
    steps: dict,
    threshold: float = 0.8,
    lat_term: str | None = None,
    fine_steps: dict | None = None,
    lin_unscaled_attr: str | None = None,
    x_band_from: float | None = None,
    x_band_rel_err: float = 0.2,
    x_band_min_steps: float = 500.0,
    pool_band: bool = False,
    x_band_demote_err: float | None = None,
    x_band_min_windows: int = 1,
    x_band_floor: float | None = None,
    fixed_axes: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    """legged_gym command curriculum (``update_command_curriculum``).

    Once per episode length, for the envs being reset: if the mean per-second
    episode tracking reward exceeds ``threshold`` x its weight, widen the linear
    ranges (lin_vel_x, lin_vel_y) by ``steps``; likewise the yaw range from the
    angular tracking term. legged_gym uses 0.8 and +-0.5 m/s steps.
    Reads the reward manager's dt-scaled episode sums BEFORE they are reset.

    Hysteresis (``x_band_demote_err`` set; section 11.12): above ``x_band_from`` the cap is
    judged on the mean top-band error of the last ``x_band_min_windows`` check windows at the
    current level. Promote one step below ``x_band_rel_err``, demote one step above
    ``x_band_demote_err`` (never below ``x_band_floor``), hold in between; the window list
    restarts after every level change.
    """
    term = env.command_manager.get_term(command_name)
    cfg = term.cfg
    rm = env.reward_manager
    L = env.max_episode_length_s
    # State under the ``_xt_speed`` prefix so XTerraOnPolicyRunner saves it in the
    # checkpoint and --resume restores it; the widened ranges are re-applied here.
    st = getattr(env, "_xt_speed_deploy_curr", None)
    if st is None:
        st = {"last_step": -1}
        env._xt_speed_deploy_curr = st
    # Keyed on the dict's identity: the env's init-time reset may run this before
    # the runner restores a checkpoint, and the restore installs a new dict.
    if getattr(env, "_xt_deploy_ranges_src", None) is not st:
        if "ranges" in st:
            for a, v in st["ranges"].items():
                setattr(cfg.ranges, a, tuple(v))
            st["last_step"] = -1  # step counter restarts at 0 after a resume
        env._xt_deploy_ranges_src = st
        raise_to_floor(cfg.ranges, st, x_band_floor)
    # Axes held at their maxima (E2E S1+: vy +-1, yaw +-1.5 as in best_s2's lineage from run A on). Applied after any
    # restored state too, so a carried-over curriculum that never widened yaw cannot keep it narrow.
    for a in fixed_axes:
        if tuple(getattr(cfg.ranges, a)) != tuple(maxima[a]):
            setattr(cfg.ranges, a, tuple(maxima[a]))
            if "ranges" in st:
                st["ranges"][a] = list(maxima[a])
    if pool_band and x_band_from is not None and len(env_ids) > 0 and hasattr(term, "metrics"):
        met = term.metrics
        pool = st.setdefault("band_pool", [0.0, 0.0, 0.0])
        pool[0] += float(met["band_x_cnt"][env_ids].sum())
        pool[1] += float(met["band_x_err"][env_ids].sum())
        pool[2] += float(met["band_x_mag"][env_ids].sum())
    if (len(env_ids) > 0 and env.common_step_counter - st["last_step"] >= env.max_episode_length
            and env.common_step_counter > 0):
        st["last_step"] = env.common_step_counter
        ranges = {a: tuple(getattr(cfg.ranges, a)) for a in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}
        w_lin = rm.get_term_cfg(lin_term).weight
        w_ang = rm.get_term_cfg(ang_term).weight
        lin = float(torch.mean(rm._episode_sums[lin_term][env_ids])) / L
        acc = getattr(env, lin_unscaled_attr, None) if lin_unscaled_attr else None
        if acc is not None:  # unscaled kernel sum x weight: comparable with threshold * weight
            lin = float(torch.mean(acc[env_ids])) / L * w_lin
        ang = float(torch.mean(rm._episode_sums[ang_term][env_ids])) / L
        lin_axes = ("lin_vel_x",) if lat_term else ("lin_vel_x", "lin_vel_y")
        x_ok = lin > threshold * w_lin
        # Above x_band_from (the wheel limit) promote forward speed only on TOP-BAND tracking
        # (section 11.4): relative error of envs commanded at >= 0.75 x cap below 20 %
        # (Lee et al. 2405.01792 success criterion; Margolis 2205.02824 promotes per command
        # cell). The fleet-average rule above lets easy low-speed commands open the cap.
        if x_band_from is not None and ranges["lin_vel_x"][1] >= x_band_from and hasattr(term, "metrics"):
            # Section 11.7 fix C: pooled over every env reset since the last check (accumulated
            # above on each call), not only the few envs resetting on the check step.
            if pool_band:
                cnt, err, mag = st.get("band_pool", [0.0, 0.0, 0.0])
            else:  # legacy (v2-v5): only the envs resetting on the check step
                met = term.metrics
                cnt = float(met["band_x_cnt"][env_ids].sum())
                err = float(met["band_x_err"][env_ids].sum())
                mag = float(met["band_x_mag"][env_ids].sum())
            rel = err / max(mag, 1e-6)
            x_ok = band_promote_ok(rel, cnt, x_band_rel_err, x_band_min_steps)
            st["band_x_rel_err"] = rel
            st["band_x_pool_cnt"] = cnt
            if x_band_demote_err is not None:
                x_ok, x_down, lvl = band_level_decision(
                    st, rel, cnt, x_band_rel_err, x_band_demote_err, x_band_min_steps, x_band_min_windows,
                    ranges["lin_vel_x"][1] > (x_band_floor if x_band_floor is not None else x_band_from))
                if lvl is not None:
                    st["band_x_level_err"] = lvl
                if x_down:
                    lo, hi = ranges["lin_vel_x"]
                    down = fine_steps["lin_vel_x"][1] if fine_steps and "lin_vel_x" in fine_steps else steps["lin_vel_x"]
                    floor = x_band_floor if x_band_floor is not None else x_band_from
                    ranges["lin_vel_x"] = (lo, max(hi - down, floor))
                    st["x_demotions"] = st.get("x_demotions", 0) + 1
        if pool_band:
            st["band_pool"] = [0.0, 0.0, 0.0]  # every check starts a fresh window
        if x_ok:
            ranges = widen_ranges(ranges, maxima, steps, ("lin_vel_x",), fine_steps)
        if lin > threshold * w_lin and not lat_term:
            ranges = widen_ranges(ranges, maxima, steps, ("lin_vel_y",), fine_steps)
        if lat_term:  # per-axis tracking (Stage 2): y widens on its own term
            lat = float(torch.mean(rm._episode_sums[lat_term][env_ids])) / L
            if lat > threshold * rm.get_term_cfg(lat_term).weight:
                ranges = widen_ranges(ranges, maxima, steps, ("lin_vel_y",))
        if ang > threshold * w_ang:
            ranges = widen_ranges(ranges, maxima, steps, ("ang_vel_z",))
        for a, v in ranges.items():
            setattr(cfg.ranges, a, v)
        st["ranges"] = {a: list(v) for a, v in ranges.items()}
    r = cfg.ranges
    return {
        "band_x_rel_err": torch.tensor(float(st.get("band_x_rel_err", float("nan")))),
        "band_x_level_err": torch.tensor(float(st.get("band_x_level_err", float("nan")))),
        "x_demotions": torch.tensor(float(st.get("x_demotions", 0))),
        "lin_vel_x_max": torch.tensor(r.lin_vel_x[1]),
        "lin_vel_x_min": torch.tensor(r.lin_vel_x[0]),
        "lin_vel_y_max": torch.tensor(r.lin_vel_y[1]),
        "ang_vel_z_max": torch.tensor(r.ang_vel_z[1]),
    }


# --------------------------------------------------------------------------- #
# Self-clearance safety margin (obstacle stage; DEPLOYABILITY_RESEARCH.md section 10).
# --------------------------------------------------------------------------- #
class self_clearance_margin:
    """Penalty sum_pairs (relu(margin - gap) / margin)^2 from mdp/self_clearance.py.

    Conservative analytic gaps for the pairs the Terrain.py stress test showed
    touching. Validated against mj_geomDistance (outputs/diag/check_self_clearance.py):
    median 5.5 mm under the true gap, p99 0.9 mm over, on non-penetrating pairs
    within 5 cm."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        import mujoco
        from xterra_loco.mjlab.tasks.velocity.mdp.self_clearance import SelfClearance
        self._asset = env.scene[cfg.params.get("asset_name", "robot")]
        m = env.sim.mj_model
        gids = self._asset.indexing.geom_ids.tolist()
        names = [n.split("/")[-1] for n in self._asset.geom_names]
        types = ["box" if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else "cylinder" for g in gids]
        sizes = [m.geom_size[g].tolist() for g in gids]
        self._sc = SelfClearance(names, types, sizes, device=env.device,
                                 extra_pairs=bool(cfg.params.get("extra_pairs", False)))
        env._xt_min_self_gap = torch.zeros(env.num_envs, device=env.device)

    def __call__(self, env, margin: float = 0.02, asset_name: str = "robot", same_side: dict | None = None,
                 extra_pairs: bool = False):
        """same_side (stage S4V, SLOPE_PLAN.md 10.2): {floor, soft, steep} for the same-side front-rear pairs; the
        other pairs keep `margin`. None = the original term on every pair. extra_pairs is read once in __init__
        (stage 4B: extra left-right / wheel-hip pairs)."""
        from xterra_loco.mjlab.tasks.velocity.mdp.self_clearance import floor_penalty, margin_penalty, same_side_mask
        d = self._asset.data
        gmin, gaps = self._sc(d.geom_pos_w, d.geom_quat_w)
        env._xt_min_self_gap = gmin
        if same_side is None:
            return margin_penalty(gaps, margin)
        m = getattr(self, "_ss_mask", None)
        if m is None:
            m = self._ss_mask = same_side_mask(self._sc.names).to(gaps.device)
        env._xt_min_same_side_gap = gaps[:, m].min(dim=-1).values
        return margin_penalty(gaps[:, ~m], margin) + floor_penalty(
            gaps[:, m], float(same_side["floor"]), float(same_side["soft"]), float(same_side["steep"]))


# --------------------------------------------------------------------------- #
# Obstacle stage: impact-triggered leg-lift reflex and anti-nosedive.
# --------------------------------------------------------------------------- #
def stumble_detect_value(force_w: torch.Tensor, force_min: float, ratio: float) -> torch.Tensor:
    """Per-wheel stumble flag from the net contact force in the world frame [B, 4, 3]:
    horizontal > max(force_min, ratio * |vertical|). legged_gym ``_reward_feet_stumble``
    uses ratio 5 for point feet; for a wheel on an edge of height h the contact normal is at
    acos((r - h) / r) from vertical, so ratio 2.0 fires from h ~ 5 cm up (2.1 at 5 cm) while
    staying above the traction ratio on flat ground (<= mu = 1.6). force_min 30 N: CTBC
    (arXiv 2509.02986) horizontal-force trigger."""
    fxy = torch.linalg.norm(force_w[..., :2], dim=-1)
    fz = force_w[..., 2].abs()
    return fxy > torch.clamp(ratio * fz, min=force_min)


class stumble_reflex:
    """Impact-triggered leg lift (CTBC, arXiv 2509.02986; Chamorro et al., arXiv 2402.06143).

    A wheel that stumbles for ``frames`` consecutive steps opens a ``window_s`` window for
    its leg. During the window the leg is exempt from the leg-pose penalty
    (``joint_pos_penalty_masked`` reads ``env._xt_stumble_active``) and this term pays
    ``min(lift / h_target, 1)``, where lift is the axle height gained since the trigger.
    CTBC's clearance bonus is weight 2.0, active only after a wheel contacts an obstacle."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = cfg.params
        self._asset = env.scene["robot"]
        sensor = env.scene[p["sensor_name"]]
        names = list(getattr(sensor, "primary_names", [])) or [f"{l}_wheel_collision" for l in ("FL", "FR", "RL", "RR")]
        legs = ("FL", "FR", "RL", "RR")
        self._wheel_order = [next(i for i, n in enumerate(names) if n.split("/")[-1].startswith(l)) for l in legs]
        self._site_ids = [self._asset.find_sites(f"{l}_axle")[0][0] for l in legs]
        n = env.num_envs
        self._count = torch.zeros(n, 4, device=env.device)
        self._timer = torch.zeros(n, 4, device=env.device)
        self._zref = torch.zeros(n, 4, device=env.device)
        self._dt = env.step_dt
        env._xt_stumble_active = torch.zeros(n, 4, dtype=torch.bool, device=env.device)

    def __call__(self, env, sensor_name, force_min=30.0, ratio=2.0, frames=3, window_s=0.3, h_target=0.12):
        data = env.scene[sensor_name].data
        f = data.force_history.mean(dim=2) if data.force_history is not None else data.force
        f = f[:, self._wheel_order]
        fresh = (env.episode_length_buf <= 1)[:, None]
        self._count = torch.where(fresh, 0.0, self._count)
        self._timer = torch.where(fresh, 0.0, self._timer)
        stumble = stumble_detect_value(f, force_min, ratio)
        self._count = torch.where(stumble, self._count + 1.0, torch.zeros_like(self._count))
        z = self._asset.data.site_pos_w[:, self._site_ids, 2]
        trig = (self._count >= frames) & (self._timer <= 0.0)
        self._zref = torch.where(trig, z, self._zref)
        self._timer = torch.where(trig, torch.full_like(self._timer, window_s), (self._timer - self._dt).clamp_min(0.0))
        active = self._timer > 0.0
        env._xt_stumble_active = active
        lift = ((z - self._zref) / h_target).clamp(0.0, 1.0)
        return (lift * active.float()).sum(dim=1)


def joint_pos_penalty_masked(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """robot_lab ``joint_pos_penalty`` with the joints of legs in an active stumble window
    removed (see :class:`stumble_reflex`), so the reflex is not punished."""
    asset = env.scene[asset_cfg.name]
    jid = asset_cfg.joint_ids
    if isinstance(jid, slice):
        jid = list(range(asset.num_joints))[jid]
    leg_of = getattr(env, "_xt_joint_leg_index", None)
    if leg_of is None:
        legs = ("FL", "FR", "RL", "RR")
        leg_of = torch.tensor([legs.index(asset.joint_names[j][:2]) for j in jid], device=env.device)
        env._xt_joint_leg_index = leg_of
    dev = asset.data.joint_pos[:, jid] - asset.data.default_joint_pos[:, jid]
    active = getattr(env, "_xt_stumble_active", None)
    if active is not None:
        dev = dev * (~active[:, leg_of]).float()
    running = torch.linalg.norm(dev, dim=1)
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    rew = torch.where((cmd > command_threshold) | (body_vel > velocity_threshold), running, stand_still_scale * running)
    return rew * upright_scale(asset.data.projected_gravity_b[:, 2])


def nose_down_rate_value(ang_vel_y_b: torch.Tensor) -> torch.Tensor:
    """relu(pitch rate) in the body frame (x forward, z up: +omega_y tips the nose down)."""
    return torch.clamp(ang_vel_y_b, min=0.0)


def nose_down_rate(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """One-sided L1 nose-down pitch-rate penalty: the wheeled ANYmal's -0.4|omega_y|
    (arXiv 2405.01792) restricted to nose-down, so the brief nose-up of a leg lift is free."""
    return nose_down_rate_value(env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 1])


# --------------------------------------------------------------------------- #
# Speed stage (DEPLOYABILITY_RESEARCH.md section 11).
# --------------------------------------------------------------------------- #
def speed_schedule_value(vx_cmd: torch.Tensor, v_lo: float, v_hi: float, s_min: float) -> torch.Tensor:
    """1 for |vx_cmd| <= v_lo, linear to s_min at v_hi (the wheel rolling limit) and above."""
    a = ((vx_cmd.abs() - v_lo) / max(v_hi - v_lo, 1e-6)).clamp(0.0, 1.0)
    return 1.0 - (1.0 - s_min) * a


def joint_pos_penalty_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    v_lo: float = 3.0,
    v_hi: float = WHEEL_ROLL_LIMIT,
    s_min: float = 0.2,
) -> torch.Tensor:
    """``joint_pos_penalty_masked`` scaled down above the wheel limit, where the legs must
    add propulsion; unchanged below 3.0 m/s (legs at the default pose while wheels suffice)."""
    base = joint_pos_penalty_masked(env, command_name, asset_cfg, stand_still_scale, velocity_threshold, command_threshold)
    vx = env.command_manager.get_command(command_name)[:, 0]
    return base * speed_schedule_value(vx, v_lo, v_hi, s_min)


def polygon_margin_t(poly: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Signed distance [B] from points p [B, 2] to convex polygons poly [B, K, 2] (cyclic, any
    orientation): > 0 inside, < 0 outside. Torch twin of deploy_audit.polygon_margin."""
    nxt = torch.roll(poly, -1, dims=1)
    area2 = (poly[..., 0] * nxt[..., 1] - nxt[..., 0] * poly[..., 1]).sum(-1)
    sgn = torch.where(area2 >= 0, 1.0, -1.0)
    e = nxt - poly
    cross = e[..., 0] * (p[:, None, 1] - poly[..., 1]) - e[..., 1] * (p[:, None, 0] - poly[..., 0])
    return (sgn[:, None] * cross / torch.linalg.norm(e, dim=-1).clamp_min(1e-9)).min(dim=1).values


def cg_guard_terms(com_xy, wheel_xy, prev_off, dt, r_circle, out_scale):
    """Professor's CG rule. wheel_xy [B, 4, 2] in FL, FR, RL, RR order. Returns
    (quadratic outside-circle, offset rate, outside-rectangle, offset)."""
    poly = wheel_xy[:, [0, 1, 3, 2]]
    off = torch.linalg.norm(com_xy - wheel_xy.mean(dim=1), dim=-1)
    quad = ((off - r_circle).clamp_min(0.0) / r_circle) ** 2
    rate = (off - prev_off).abs() / dt
    outside = (-polygon_margin_t(poly, com_xy)).clamp_min(0.0) / out_scale
    return quad, rate, outside, off


def gravity_plane_coords(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """2-D coordinates of points p [..., 3] projected along gravity g ([3] or [N, 3], any length) onto the plane with
    gravity as its normal. Basis: e1 = world x made orthogonal to g, e2 = up x e1 (up = -g), so for g = -z the
    coordinates are exactly world (x, y)."""
    gh = g / torch.linalg.norm(g, dim=-1, keepdim=True)
    while gh.dim() < p.dim():
        gh = gh.unsqueeze(-2)
    x = torch.zeros_like(gh); x[..., 0] = 1.0
    e1 = x - (x * gh).sum(-1, keepdim=True) * gh
    e1 = e1 / torch.linalg.norm(e1, dim=-1, keepdim=True).clamp_min(1e-9)
    e2 = torch.cross(-gh, e1, dim=-1)
    return torch.stack([(p * e1).sum(-1), (p * e2).sum(-1)], dim=-1)


def wheel_contact_points(axle: torch.Tensor, normal: torch.Tensor, radius: float) -> torch.Tensor:
    """Ground contact of each wheel [N, 4, 3]: axle centre minus radius along the ground normal [N, 3] (on a slope of
    angle theta the contact lies radius * sin(theta) uphill of the axle in the horizontal plane)."""
    return axle - radius * normal[:, None, :]


def sim_gravity(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Gravity vector of the simulation, [3] or [N, 3] (mjwarp model may hold one per world)."""
    g = getattr(env.sim.model.opt, "gravity", None)
    if g is None:
        return torch.tensor([0.0, 0.0, -9.81], device=env.device)
    g = torch.as_tensor(g, device=env.device, dtype=torch.float32).reshape(-1, 3)
    return g[0] if g.shape[0] == 1 or bool((g == g[0]).all()) else g


class cg_guard:
    """Professor's CG constraint (2026-11-24) on the COM ground projection against the
    4-wheel rectangle. ``component``: 'quad' (outside a ``r_circle`` circle around the
    rectangle centre, quadratic), 'rate' (linear in the offset rate), 'outside' (linear in
    the distance outside the rectangle, per ``out_scale``)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._asset = env.scene["robot"]
        self._site_ids = [self._asset.find_sites(f"{l}_axle")[0][0] for l in ("FL", "FR", "RL", "RR")]
        self._prev = None
        self._dt = env.step_dt

    def __call__(self, env, component: str, r_circle: float = 0.07, out_scale: float = 0.05, contact: bool = False,
                 gate: dict | None = None):
        """contact (S4S on, slope.cg_contact): the support polygon of the wheel CONTACT points (axle - r * ground
        normal from the terrain-scan plane fit) and the COM, both projected along gravity onto the gravity-normal
        plane. Off: today's term (axle centres, world xy)."""
        a = self._asset
        if contact:
            n = terrain_slope(env, **(gate or {}))["normal"]
            pts = wheel_contact_points(a.data.site_pos_w[:, self._site_ids, :], n, float(_C.DHAV1W_WHEEL_RADIUS))
            g = sim_gravity(env)
            com = gravity_plane_coords(a.data.data.subtree_com[:, a.indexing.root_body_id], g)
            wxy = gravity_plane_coords(pts, g)
        else:
            com = a.data.data.subtree_com[:, a.indexing.root_body_id][:, :2]
            wxy = a.data.site_pos_w[:, self._site_ids, :2]
        prev = self._prev if self._prev is not None else torch.zeros(env.num_envs, device=env.device)
        quad, rate, outside, off = cg_guard_terms(com, wxy, prev, self._dt, r_circle, out_scale)
        fresh = env.episode_length_buf <= 1
        rate = torch.where(fresh, torch.zeros_like(rate), rate)
        self._prev = off.detach().clone()
        env._xt_cg_off = off
        return {"quad": quad, "rate": rate, "outside": outside}[component]


# --------------------------------------------------------------------------- #
# Slopes (stage S4S, docs/handover/e2e_live/SLOPE_PLAN.md, 2026-11-30). Rewards only: no network input changes.
# --------------------------------------------------------------------------- #
def plane_fit_slope(hits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Least-squares plane z = a x + b y + c through ray hits [N, R, 3] (NaN / missing rays ignored).
    Returns (slope angle [N] rad, uphill gradient (a, b) [N, 2], RMS residual [N] m)."""
    ok = torch.isfinite(hits).all(dim=-1)
    w = ok.float()
    n = w.sum(dim=1).clamp_min(1.0)
    h = torch.nan_to_num(hits, nan=0.0)
    mean = (h * w[..., None]).sum(dim=1) / n[:, None]
    d = (h - mean[:, None, :]) * w[..., None]
    sxx = (d[..., 0] ** 2).sum(1); syy = (d[..., 1] ** 2).sum(1); sxy = (d[..., 0] * d[..., 1]).sum(1)
    sxz = (d[..., 0] * d[..., 2]).sum(1); syz = (d[..., 1] * d[..., 2]).sum(1)
    det = (sxx * syy - sxy ** 2).clamp_min(1e-9)
    a = (sxz * syy - syz * sxy) / det
    b = (syz * sxx - sxz * sxy) / det
    res = d[..., 2] - a[:, None] * d[..., 0] - b[:, None] * d[..., 1]
    rms = torch.sqrt(((res * w) ** 2).sum(1) / n)
    grad = torch.stack([a, b], dim=-1)
    return torch.atan(torch.linalg.norm(grad, dim=-1)), grad, rms


def slope_gate_value(theta: torch.Tensor, rms: torch.Tensor, lo_deg: float, hi_deg: float,
                     rms_max: float) -> torch.Tensor:
    """0 below lo_deg, 1 above hi_deg, linear between; 0 where the fit is not a plane (rms > rms_max: box edges,
    rough ground), so posture relaxations never switch on off a smooth slope."""
    lo, hi = math.radians(lo_deg), math.radians(hi_deg)
    return ((theta - lo) / (hi - lo)).clamp(0.0, 1.0) * (rms <= rms_max).float()


def terrain_slope(env: "ManagerBasedRlEnv", lo_deg: float = 4.0, hi_deg: float = 8.0, rms_max: float = 0.02,
                  sensor_name: str = "terrain_scan") -> dict:
    """Per-step cached slope of the ground under the robot from the existing terrain ray scan (privileged, used by
    rewards only): {'theta', 'grad', 'rms', 'gate', 'normal' (world, unit, up)}."""
    step = int(getattr(env, "common_step_counter", 0))
    c = getattr(env, "_xt_slope", None)
    if c is not None and c["step"] == step and c["key"] == (lo_deg, hi_deg, rms_max):
        return c
    theta, grad, rms = plane_fit_slope(env.scene[sensor_name].data.hit_pos_w)
    nrm = torch.cat([-grad, torch.ones_like(grad[:, :1])], dim=-1)
    nrm = nrm / torch.linalg.norm(nrm, dim=-1, keepdim=True)
    try:
        gv = env.scene["robot"].data.gravity_vec_w
    except (KeyError, AttributeError):
        gv = None
    if isinstance(gv, torch.Tensor) and gv.shape[0] == nrm.shape[0]:   # angle between ground normal and "up" = -gravity
        theta = torch.acos((-(nrm * gv).sum(-1) / torch.linalg.norm(gv, dim=-1).clamp_min(1e-9)).clamp(-1.0, 1.0))
    c = {"step": step, "key": (lo_deg, hi_deg, rms_max), "theta": theta, "grad": grad, "rms": rms,
         "gate": slope_gate_value(theta, rms, lo_deg, hi_deg, rms_max), "normal": nrm}
    env._xt_slope = c
    return c


class slope_scaled:
    """Wraps an existing reward term and scales it by (1 - r * on_slope): posture terms relaxed only on detected
    slopes (SLOPE_PLAN.md 5, change 1; r = 0 leaves the term exactly as it was). With k (default 1) the term is
    instead multiplied by (1 + (k - 1) * on_slope) (add-on 1: e.g. CG guard x2 on slopes)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        import dataclasses as _dc
        p = dict(cfg.params)
        inner = p.pop("inner")
        for k in ("r", "k", "gate"):
            p.pop(k, None)
        self._kw = p
        self._inner = inner(_dc.replace(cfg, func=inner, params=p), env) if isinstance(inner, type) else inner

    def __call__(self, env, inner=None, r: float = 0.0, k: float = 1.0, gate: dict | None = None, **kw):
        v = self._inner(env, **self._kw)
        s = terrain_slope(env, **(gate or {}))["gate"]
        return v * (1.0 - r * s) * (1.0 + (k - 1.0) * s)


def lin_vel_z_slope_l2(env: "ManagerBasedRlEnv", gate: dict | None = None, max_vel: float | None = None,
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """lin_vel_z_l2 whose axis follows the ground on slopes (SLOPE_PLAN.md 5, change 2): body-frame z velocity on
    flat ground (exactly the old term), velocity along the terrain normal on slopes, blended by the slope gate. With a
    body kept level on a slope, body z speed is v sin(theta) while climbing; the normal component is the real bounce."""
    a = env.scene[asset_cfg.name]
    c = terrain_slope(env, **(gate or {}))
    vb = a.data.root_link_lin_vel_b[:, 2]
    vn = (a.data.root_link_lin_vel_w * c["normal"]).sum(-1)
    v = (1.0 - c["gate"]) * vb + c["gate"] * vn
    if max_vel is not None:
        v = torch.clamp(v, -max_vel, max_vel)
    return torch.square(v)


def slope_hold(env: "ManagerBasedRlEnv", command_name: str = "twist", cmd_thr: float = 0.1, cap: float = 1.0,
               gate: dict | None = None, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Hold position on slopes (SLOPE_PLAN.md 5, change 3): with a zero command (|cmd| < cmd_thr) on a detected
    slope, min(|world base velocity|, cap). The wheels have damping only (no position gain), so a zero wheel-speed
    target rolls back 0.4-0.6 m/s on 25-30 deg; holding needs the policy to command an uphill wheel target."""
    a = env.scene[asset_cfg.name]
    s = terrain_slope(env, **(gate or {}))["gate"]
    still = (torch.linalg.norm(env.command_manager.get_command(command_name)[:, :3], dim=-1) < cmd_thr).float()
    return s * still * torch.linalg.norm(a.data.root_link_lin_vel_w, dim=-1).clamp(max=cap)


def slope_tile_tan(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Per env: the tangent of its terrain tile's slope (0 off slope columns). Curriculum grid: one column per
    sub-terrain in dict order, row r at difficulty r / (rows - 1) (mjlab TerrainGenerator)."""
    t = env.scene.terrain
    cache = getattr(env, "_xt_tile_tan", None)
    if cache is None:
        g = t.cfg.terrain_generator
        rows = int(g.num_rows)
        lo_hi = []
        for sub in g.sub_terrains.values():
            sr = getattr(sub, "slope_range", None)
            lo_hi.append((abs(float(sr[0])), abs(float(sr[1]))) if sr is not None else (0.0, 0.0))
        lh = torch.tensor(lo_hi, device=env.device)
        frac = torch.arange(rows, device=env.device).float() / max(rows - 1, 1)
        cache = lh[:, :1] + (lh[:, 1:] - lh[:, :1]) * frac[None, :]   # [cols, rows]
        env._xt_tile_tan = cache
    return cache[t.terrain_types.long(), t.terrain_levels.long()]


@requires_model_fields("geom_friction")
def slope_friction(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, ranges, margin: float = 0.1,
                   asset_cfg: SceneEntityCfg = _ROBOT, **kw) -> None:
    """Per-wheel friction (mjlab geom_friction, unchanged sampling), then on slope tiles raised to at least
    tan(tile slope) + margin (SLOPE_PLAN.md 6.3): no robot gets a slope its tyres cannot hold."""
    from mjlab.envs.mdp.dr._core import _get_entity_indices
    from mjlab.envs.mdp.dr.geom import geom_friction
    geom_friction(env, env_ids, ranges=ranges, asset_cfg=asset_cfg, **kw)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device).long()
    floor = slope_tile_tan(env)[env_ids]
    tilt = getattr(env, "_xt_tilt", None)
    if tilt is not None:
        floor = torch.maximum(floor, torch.tan(tilt[env_ids]))
    on = floor > 0
    if not bool(on.any()):
        return
    ids = env_ids[on]
    gi = _get_entity_indices(env.scene[asset_cfg.name].indexing, asset_cfg, "geom", False).long()
    f = env.sim.model.geom_friction
    eg, gg = torch.meshgrid(ids, gi, indexing="ij")
    f[eg, gg, 0] = torch.maximum(f[eg, gg, 0], (floor[on] + margin)[:, None])


def mix_slope_rows(levels: torch.Tensor, types: torch.Tensor, cols, frac: float, rows: int,
                   gen=None) -> tuple[torch.Tensor, torch.Tensor]:
    """F1 (SLOPE_ROOT_CAUSE.md): for robots on the slope columns, with probability `frac` a uniform random row
    0..rows-1 instead of the curriculum's row. Returns (new levels, mask of re-drawn robots)."""
    on = torch.zeros_like(types, dtype=torch.bool)
    for c in cols:
        on |= types == int(c)
    pick = on & (torch.rand(types.shape, device=types.device, generator=gen) < frac)
    rnd = torch.randint(0, rows, types.shape, device=types.device, generator=gen).to(levels.dtype)
    return torch.where(pick, rnd, levels), pick


def terrain_levels_slope_mix(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                             frac: float = 0.5, cols: tuple = ()) -> dict:
    """The terrain curriculum (mjlab terrain_levels_vel) on each robot's CURRICULUM level, then F1: a share `frac` of
    the slope-column robots is placed on a uniform random row for this episode. The curriculum level is kept apart
    (env._xt_curr_level), so the random rows never move the curriculum. Steep slopes were 1.7 % of training steps
    with the curriculum alone (SLOPE_ROOT_CAUSE.md C1); robots on training slopes roll back rather than fall (C4)."""
    from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel
    t = env.scene.terrain
    cur = getattr(env, "_xt_curr_level", None)
    if cur is None or cur.shape != t.terrain_levels.shape:
        cur = t.terrain_levels.clone()
    t.terrain_levels[env_ids] = cur[env_ids]
    out = terrain_levels_vel(env, env_ids, command_name)
    cur[env_ids] = t.terrain_levels[env_ids]
    env._xt_curr_level = cur
    rows = int(t.cfg.terrain_generator.num_rows)
    lv, pick = mix_slope_rows(t.terrain_levels[env_ids], t.terrain_types[env_ids], cols, frac, rows)
    t.terrain_levels[env_ids] = lv
    t.env_origins[env_ids] = t.terrain_origins[t.terrain_levels[env_ids], t.terrain_types[env_ids]]
    return out


def track_lin_vel_x_slope_widened(env, std: float, command_name: str, v0: float = WHEEL_ROLL_LIMIT, k: float = 0.5,
                                  widen: float = 2.0, gate: dict | None = None,
                                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """F2 (SLOPE_ROOT_CAUSE.md C2): track_lin_vel_x_speed_scaled whose kernel std grows on detected slopes,
    std * (1 + widen * sin(theta) * gate), so a 1-1.5 m/s uphill shortfall still pays (exp(-err^2/0.25) is ~6e-5 there).
    Flat ground: identical to the original term. The curriculum accumulator keeps the ORIGINAL kernel."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = torch.square(cmd[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    kern0 = torch.exp(-err / std ** 2)
    acc = getattr(env, "_xt_trk_x_unscaled", None)
    if acc is None or acc.shape[0] != env.num_envs:
        acc = torch.zeros(env.num_envs, device=env.device)
    fresh = env.episode_length_buf <= 1
    env._xt_trk_x_unscaled = torch.where(fresh, kern0 * env.step_dt, acc + kern0 * env.step_dt)
    c = terrain_slope(env, **(gate or {}))
    s = std * (1.0 + widen * torch.sin(c["theta"]) * c["gate"])
    return torch.exp(-err / torch.square(s)) * speed_track_scale_value(cmd[:, 0], v0, k)


def pyramid_height_grad(dx: torch.Tensor, dy: torch.Tensor, tan: torch.Tensor, inverted: torch.Tensor,
                        size: float, platform: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """mjlab HfPyramidSlopedTerrainCfg (border 0) surface at an offset (dx, dy) from the tile centre, relative to the
    tile's spawn origin (the centre plateau): z = H * xx * yy with xx = 1 - |dx| / (size / 2), H = +-tan * size / 2,
    clipped at the platform-corner value H * (1 - platform / size)^2 (the plateau). Returns (dz, dz/dx, dz/dy).
    (SLOPE_ROOT_CAUSE.md section 6: robots must start ON the incline.)"""
    half = size / 2.0
    H = torch.where(inverted, -tan, tan) * half
    xx = (1.0 - dx.abs() / half).clamp(min=0.0)
    yy = (1.0 - dy.abs() / half).clamp(min=0.0)
    h = H * xx * yy
    z_pf = H * (1.0 - (platform / 2.0) / half) ** 2
    plateau = h.abs() >= z_pf.abs()
    gx = torch.where(plateau, torch.zeros_like(h), -H * torch.sign(dx) / half * yy)
    gy = torch.where(plateau, torch.zeros_like(h), -H * torch.sign(dy) / half * xx)
    return torch.where(plateau, z_pf, h) - z_pf, gx, gy


class spawn_on_slope:
    """Reset event (after reset_base), stage S4S fix: a share `frac` of the robots on slope columns start ON the
    incline: a random point of their tile (outside a `margin` from the tile edge), the base at its default height
    along the local ground normal, the body tilted to that normal, a random heading, zero velocity. Without it every
    robot starts on the flat plateau and gets steep-uphill data only if it can already climb (measured: 62 % of the
    time < 4 deg, 0 % > 30 deg on steep tiles; SLOPE_ROOT_CAUSE.md section 6). Sets env._xt_incline_spawn."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        g = env.scene.terrain.cfg.terrain_generator
        names = list(g.sub_terrains)
        self._cols = [i for i, n in enumerate(names) if n.startswith("slope")]
        tan = torch.zeros(len(names), device=env.device)
        inv = torch.zeros(len(names), dtype=torch.bool, device=env.device)
        plat = 0.0
        for i in self._cols:
            s = g.sub_terrains[names[i]]
            tan[i] = abs(float(s.slope_range[1])); inv[i] = bool(s.inverted); plat = float(s.platform_width)
        self._tan, self._inv, self._plat = tan, inv, plat
        self._rows, self._size = int(g.num_rows), float(g.size[0])
        env._xt_incline_spawn = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids: torch.Tensor | None, frac: float = 0.5, margin: float = 0.6,
                 asset_cfg: SceneEntityCfg = _ROBOT):
        from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_from_euler_xyz, quat_mul
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        t = env.scene.terrain
        env._xt_incline_spawn[env_ids] = False
        types, levels = t.terrain_types[env_ids].long(), t.terrain_levels[env_ids].long()
        on = torch.zeros_like(types, dtype=torch.bool)
        for c in self._cols:
            on |= types == c
        on &= torch.rand(len(env_ids), device=env.device) < frac
        ids = env_ids[on]
        if len(ids) == 0:
            return
        n = len(ids)
        tan = self._tan[types[on]] * levels[on].float() / max(self._rows - 1, 1)
        lim = self._size / 2.0 - margin
        dx = (torch.rand(n, device=env.device) * 2 - 1) * lim
        dy = (torch.rand(n, device=env.device) * 2 - 1) * lim
        dz, gx, gy = pyramid_height_grad(dx, dy, tan, self._inv[types[on]], self._size, self._plat)
        nrm = torch.stack([-gx, -gy, torch.ones_like(gx)], dim=-1)
        nrm = nrm / torch.linalg.norm(nrm, dim=-1, keepdim=True)
        a = env.scene[asset_cfg.name]
        d = a.data.default_root_state[ids].clone()
        ground = env.scene.env_origins[ids] + torch.stack([dx, dy, dz], dim=-1)
        pos = ground + d[:, 2:3] * nrm
        yaw = (torch.rand(n, device=env.device) * 2 - 1) * math.pi
        q_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(n, 3)
        axis = torch.cross(z, nrm, dim=-1)
        sin_a = torch.linalg.norm(axis, dim=-1)
        axis = torch.where(sin_a[:, None] > 1e-6, axis / sin_a.clamp_min(1e-9)[:, None],
                           torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(n, 3))
        q_tilt = quat_from_angle_axis(torch.atan2(sin_a, nrm[:, 2]), axis)
        q = quat_mul(q_tilt, quat_mul(q_yaw, d[:, 3:7]))
        a.write_root_state_to_sim(torch.cat([pos, q, torch.zeros(n, 6, device=env.device)], dim=-1), ids)
        env._xt_incline_spawn[ids] = True


def terrain_levels_incline_aware(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str) -> dict:
    """mjlab terrain_levels_vel, except robots whose episode started on the incline (spawn_on_slope) keep their level:
    their distance from the tile centre says nothing about how far they drove."""
    from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel
    t = env.scene.terrain
    prev = t.terrain_levels[env_ids].clone()
    out = terrain_levels_vel(env, env_ids, command_name)
    flag = getattr(env, "_xt_incline_spawn", None)
    if flag is not None:
        keep = flag[env_ids]
        t.terrain_levels[env_ids] = torch.where(keep, prev, t.terrain_levels[env_ids])
        t.env_origins[env_ids] = t.terrain_origins[t.terrain_levels[env_ids], t.terrain_types[env_ids]]
    return out


def tilt_gravity_vector(theta: torch.Tensor, phi: torch.Tensor, g0: float) -> torch.Tensor:
    """Gravity [N, 3] of magnitude g0 tilted by theta from -z towards azimuth phi: on flat ground this is an incline
    of angle theta whose DOWNHILL direction is phi (rigid-body rotation: physically identical to a real incline)."""
    return torch.stack([g0 * torch.sin(theta) * torch.cos(phi), g0 * torch.sin(theta) * torch.sin(phi),
                        -g0 * torch.cos(theta)], dim=-1)


def slippery_wheel_mask(sel: torch.Tensor, u_mode: torch.Tensor, one: torch.Tensor) -> torch.Tensor:
    """[k, 4] wheel mask (FL, FR, RL, RR) for tilt_gravity's low_mu_frac: rows with sel get both rear wheels
    (u_mode < 0.5) or the single wheel `one` (0..3); other rows nothing."""
    k = sel.numel()
    rear = torch.tensor([False, False, True, True], device=sel.device).expand(k, 4)
    single = torch.nn.functional.one_hot(one.long(), 4).bool()
    return sel[:, None] & torch.where((u_mode < 0.5)[:, None], rear, single)


class tilt_gravity:
    """Reset event (stage S4T, SLOPE_ROOT_CAUSE.md sections 8-10): a share of the robots gets, for the whole episode,
    gravity tilted by theta ~ U(0, max_deg) towards a random direction -- a sustained incline of any length (the
    pyramid faces are <= ~4 m: robots left them in 1-3 s). The physics reads mujoco_warp opt.gravity[world]; the
    policy's projected gravity, the fall termination and the orientation rewards read EntityData.gravity_vec_w, both
    set here per env. Wheel friction is raised to tan(theta) + margin (the tyres must be able to hold the incline).
    The constructor makes opt.gravity per-world (mjlab expands only top-level model fields); the event manager is
    built before mjlab re-captures the CUDA graph, so the new array is in the captured graph."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        import numpy as np
        import warp as wp
        sim = env.sim
        g = sim.wp_model.opt.gravity
        self._g0 = float(np.linalg.norm(g.numpy()[0]))
        if g.shape[0] != env.num_envs:
            sim.wp_model.opt.gravity = wp.array(np.tile(g.numpy()[0:1], (env.num_envs, 1)), dtype=wp.vec3,
                                                device=g.device)
            sim._model_bridge.clear_cache()
        self._g = wp.to_torch(sim.wp_model.opt.gravity)
        env._xt_tilt = torch.zeros(env.num_envs, device=env.device)
        self._wheels = None

    def __call__(self, env, env_ids: torch.Tensor | None, share: float = 0.3, max_deg: float = 25.0,
                 margin: float = 0.1, asset_cfg: SceneEntityCfg = _ROBOT, skip_cols: tuple[int, ...] = (),
                 low_mu_frac: float = 0.0):
        """skip_cols (stage 4B): terrain columns with real geometric slopes, never tilted (no double incline).
        low_mu_frac (r75, ROBUST_NO_SPEED_LOSS_PLAN.md 2, M2c; 0 = E75 / earlier): that share of the tilted robots
        gets slippery wheels below the hold margin (slippery_wheel_mask: both rear wheels, or one random wheel) at
        mu ~ U(0.2, max(tan theta, 0.2)); the other wheels keep tan(theta) + margin (hw WFR_25: 25 deg, rear 0.20)."""
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        n = len(env_ids)
        on = torch.rand(n, device=env.device) < share
        if skip_cols:
            tt = env.scene.terrain.terrain_types[env_ids]
            for c in skip_cols:
                on &= tt != int(c)
        theta = torch.where(on, torch.rand(n, device=env.device) * math.radians(max_deg), torch.zeros(n, device=env.device))
        phi = torch.rand(n, device=env.device) * 2 * math.pi
        g = tilt_gravity_vector(theta, phi, self._g0)
        self._g[env_ids] = g
        a = env.scene[asset_cfg.name]
        a.data.gravity_vec_w[env_ids] = g / self._g0
        env._xt_tilt[env_ids] = theta
        phis = getattr(env, "_xt_tilt_phi", None)
        if phis is None or phis.shape[0] != env.num_envs:
            phis = env._xt_tilt_phi = torch.zeros(env.num_envs, device=env.device)
        phis[env_ids] = phi
        if bool(on.any()):
            from mjlab.envs.mdp.dr._core import _get_entity_indices
            if self._wheels is None:
                wcfg = SceneEntityCfg(asset_cfg.name, geom_names=tuple(f"{l}_wheel_collision" for l in ("FL", "FR", "RL", "RR")))
                wcfg.resolve(env.scene)
                self._wheels = _get_entity_indices(a.indexing, wcfg, "geom", False).long()
            ids = env_ids[on]
            f = env.sim.model.geom_friction
            eg, gg = torch.meshgrid(ids, self._wheels, indexing="ij")
            f[eg, gg, 0] = torch.maximum(f[eg, gg, 0], (torch.tan(theta[on]) + margin)[:, None])
            if float(low_mu_frac) > 0.0:
                k = ids.numel()
                low = slippery_wheel_mask(torch.rand(k, device=env.device) < float(low_mu_frac),
                                          torch.rand(k, device=env.device), torch.randint(0, 4, (k,), device=env.device))
                tan = torch.tan(theta[on]).clamp_min(0.2)
                mu = 0.2 + torch.rand(k, 4, device=env.device) * (tan[:, None] - 0.2)
                f[eg, gg, 0] = torch.where(low, mu, f[eg, gg, 0])


def stand_hold(env: "ManagerBasedRlEnv", command_name: str = "twist", cmd_thr: float = 0.1, yaw_coef: float = 0.5,
               cap: float = 1.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Zero command => do not move, on ALL terrain (SLOPE_ROOT_CAUSE.md section 11): min(|base velocity| +
    yaw_coef * |yaw rate|, cap) while |command| < cmd_thr. Measured: S4 already drifts 0.078 m/s forward at zero
    command on flat ground (audit limit 0.05) and nothing else penalises it (the x-tracking kernel loses ~2.5 % at
    0.08 m/s; stand_still is leg posture only); on a slope the same rule asks for the hold."""
    a = env.scene[asset_cfg.name]
    still = (torch.linalg.norm(env.command_manager.get_command(command_name)[:, :3], dim=-1) < cmd_thr).float()
    v = torch.linalg.norm(a.data.root_link_lin_vel_w, dim=-1) + yaw_coef * a.data.root_link_ang_vel_b[:, 2].abs()
    return still * v.clamp(max=cap)


class stand_wheel_hold:
    """Zero command => zero wheel-velocity TARGET (SLOPE_ROOT_CAUSE.md section 12): mean over the four wheels of
    min(|target|, cap) [rad/s] while |command| < cmd_thr. Measured cause of the flat drift: at zero command the policy
    outputs a constant forward wheel target (S4 +2.98, S4S +3.80, S4T-val +3.46 rad/s) with the legs still; stand_hold
    acts on the body speed this produces (0.08-0.14 m/s), whose gradient is weak. A zero target is also the hold on a
    slope (the velocity loop brakes the wheel), so the rule does not conflict with S4T."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._terms = [t for n, t in ((n, env.action_manager.get_term(n)) for n in env.action_manager.active_terms) if n.startswith("Vel_")]
        assert len(self._terms) == 4, env.action_manager.active_terms

    def __call__(self, env, command_name: str = "twist", cmd_thr: float = 0.1, cap: float = 10.0):
        still = (torch.linalg.norm(env.command_manager.get_command(command_name)[:, :3], dim=-1) < cmd_thr).float()
        tgt = torch.cat([t._processed_actions for t in self._terms], dim=-1)
        return still * tgt.abs().clamp(max=cap).mean(dim=-1)


def speed_track_scale_value(vx_cmd: torch.Tensor, v0: float, k: float) -> torch.Tensor:
    """max(1, 1 + k(|vx_cmd| - v0)). Spot (Isaac Lab spot flat cfg, arXiv 2504.17857) scales
    linear tracking by max(1, 1 + 0.5(|v| - 1)); Hound (2312.17507) raises tracking weights so
    the policy does not give up on high commands. Applied only above the wheel limit v0."""
    return torch.clamp(1.0 + k * (vx_cmd.abs() - v0), min=1.0)


def track_lin_vel_x_speed_scaled(env, std: float, command_name: str, v0: float = WHEEL_ROLL_LIMIT, k: float = 0.5,
                                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = torch.square(cmd[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    kern = torch.exp(-err / std ** 2)
    # Unscaled per-episode accumulator for the curriculum (section 11.3): promotion must follow
    # real tracking, not the speed-scaled reward.
    acc = getattr(env, "_xt_trk_x_unscaled", None)
    if acc is None or acc.shape[0] != env.num_envs:
        acc = torch.zeros(env.num_envs, device=env.device)
    fresh = env.episode_length_buf <= 1
    acc = torch.where(fresh, kern * env.step_dt, acc + kern * env.step_dt)
    env._xt_trk_x_unscaled = acc
    return kern * speed_track_scale_value(cmd[:, 0], v0, k)


def forward_progress_value(vx_body: torch.Tensor, vx_cmd: torch.Tensor, v_gate: float) -> torch.Tensor:
    """Capped linear forward progress clamp(v, 0, cmd) / cmd for cmd > v_gate, else 0 (Extreme
    Parkour, arXiv 2309.14341 Eq. 2: r = min(<v, d>, v_cmd); body-frame, normalised to [0, 1])."""
    on = vx_cmd > v_gate
    c = vx_cmd.clamp_min(max(v_gate, 1e-3))
    r = torch.minimum(vx_body.clamp_min(0.0), c) / c
    return torch.where(on, r, torch.zeros_like(r))


def track_lin_vel_x_progress(env, command_name: str, v_gate: float = 1.0,
                             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Section 11.7 fix A: unlike the exp kernel (0 beyond ~1 m/s error) it pays every m/s
    gained up to the command, removing the low-speed local optimum (the crawl)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return forward_progress_value(asset.data.root_link_lin_vel_b[:, 0], cmd[:, 0], v_gate)


def diagonal_pair_value(contact: torch.Tensor) -> torch.Tensor:
    """Hound (arXiv 2312.17507) gait term: 1 when one diagonal pair (FL+RR or FR+RL) is in
    contact and the other is airborne. ``contact`` [B, 4] in FL, FR, RL, RR order."""
    a = contact[:, 0] & contact[:, 3] & ~contact[:, 1] & ~contact[:, 2]
    b = contact[:, 1] & contact[:, 2] & ~contact[:, 0] & ~contact[:, 3]
    return (a | b).float()


def diagonal_pair_gait(env, sensor_name: str, command_name: str, v0: float = WHEEL_ROLL_LIMIT) -> torch.Tensor:
    """Hound's diagonal-pair reward, paid only for forward commands above the wheel limit (where
    leg strokes are needed); below it the legs stay quiet."""
    found = env.scene[sensor_name].data.found
    contact = (found.reshape(found.shape[0], -1)[:, :4] > 0)
    gate = (env.command_manager.get_command(command_name)[:, 0] > v0).float()
    return diagonal_pair_value(contact) * gate


def stroke_headroom_value(v_body_x, wheel_omega, grounded, vx_cmd, radius, v_wheel_target, sigma, v0):
    """Driven-wheel stroke signal (section 11.2). For each grounded wheel, the leg's rearward
    sweep supplies e = v_body - omega * r. Above the wheel limit v0 the wheel must stay in its
    torque region (hub ground speed <= v_wheel_target), so the target sweep is
    e* = vx_cmd - v_wheel_target. Pays the mean over grounded wheels of exp(-(e - e*)^2 / sigma^2),
    gated to vx_cmd > v0. This is the driven-wheel analogue of the inline-skating rolling
    reward (arXiv 2606.31807, without which the robot stepped instead of skating)."""
    e = v_body_x[:, None] - wheel_omega * radius
    e_star = (vx_cmd - v_wheel_target).clamp_min(0.0)[:, None]
    k = torch.exp(-((e - e_star) ** 2) / sigma ** 2) * grounded.float()
    n = grounded.float().sum(dim=1).clamp_min(1.0)
    return (k.sum(dim=1) / n) * (vx_cmd > v0).float()


class stroke_headroom:
    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._asset = env.scene["robot"]
        legs = ("FL", "FR", "RL", "RR")
        self._wheel_j = [self._asset.find_joints(f"{l}_wheel_joint")[0][0] for l in legs]
        sensor = env.scene[cfg.params["sensor_name"]]
        names = list(getattr(sensor, "primary_names", [])) or [f"{l}_wheel_collision" for l in legs]
        self._order = [next(i for i, n in enumerate(names) if n.split("/")[-1].startswith(l)) for l in legs]

    def __call__(self, env, sensor_name, command_name, radius=WHEEL_RADIUS, v_wheel_target=3.0, sigma=0.5, v0=WHEEL_ROLL_LIMIT):
        a = self._asset
        found = env.scene[sensor_name].data.found
        grounded = (found.reshape(found.shape[0], -1)[:, self._order] > 0)
        omega = a.data.joint_vel[:, self._wheel_j]
        vx = env.command_manager.get_command(command_name)[:, 0]
        return stroke_headroom_value(a.data.root_link_lin_vel_b[:, 0], omega, grounded, vx, radius, v_wheel_target, sigma, v0)


# --------------------------------------------------------------------------- #
# Obstacle exposure at speed and ride quality (DEPLOYABILITY_RESEARCH.md 11.13-11.14).
# --------------------------------------------------------------------------- #
def terrain_grid_bounds(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """(x_min, x_max, y_min, y_max) of the generated sub-terrain grid (border excluded), cached."""
    b = getattr(env, "_xt_grid_bounds", None)
    if b is None:
        terrain = env.scene.terrain
        gen = terrain.cfg.terrain_generator
        org = terrain.terrain_origins  # (rows, cols, 3) tile spawn origins = tile centres
        sx, sy = gen.size
        b = torch.stack([org[..., 0].min() - sx / 2, org[..., 0].max() + sx / 2,
                         org[..., 1].min() - sy / 2, org[..., 1].max() + sy / 2]).to(env.device)
        env._xt_grid_bounds = b
    return b


def off_terrain_grid(env: "ManagerBasedRlEnv", margin: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """True once the base has left the sub-terrain grid onto the flat border (time-out, not a failure).
    v7 envs commanded >= 4.5 m/s spent 49 % of their time on the flat border (11.13c step 0); resetting
    them onto a tile keeps high-speed training on obstacles, as Terrain.py's obstacle streaming does."""
    b = terrain_grid_bounds(env)
    p = env.scene[asset_cfg.name].data.root_link_pos_w
    return (p[:, 0] < b[0] - margin) | (p[:, 0] > b[1] + margin) | (p[:, 1] < b[2] - margin) | (p[:, 1] > b[3] + margin)


def attitude_rate_excess(env: "ManagerBasedRlEnv", deadband: float = 0.8, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Ride-quality ('sky-hook') term: sum over roll and pitch of relu(|rate| - deadband)^2, body frame.
    Measured on v7 5000 (11.14): with a 0.8 rad/s deadband the term is 13x larger in the 0.5 s after an
    obstacle contact than far from obstacles, so it targets impact shake, not the stroking gait."""
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, :2]
    return torch.sum(torch.clamp(w.abs() - deadband, min=0.0) ** 2, dim=1)


def edge_strike(env: "ManagerBasedRlEnv", sensor_name: str, force_min: float = 30.0, tilt_deg: float = 45.0) -> torch.Tensor:
    """[B, 4] a wheel's strongest terrain contact pushes > force_min N along a normal tilted more than
    tilt_deg from vertical: a box edge, not rolling ground (whose normal is near-vertical whatever the
    traction). Sim truth for rewards only; the actor never sees it."""
    d = env.scene[sensor_name].data
    fn = d.force[..., 0]                      # contact frame: x = normal component
    nz = d.normal[..., 2].abs()
    return (d.found > 0) & (fn > force_min) & (nz < math.cos(math.radians(tilt_deg)))


class attitude_rate_excess_gated:
    """``attitude_rate_excess`` only within ``hold_s`` after any wheel's stumble (horizontal impact)
    detected by ``stumble_reflex`` (``env._xt_stumble_active``; that term must come first in the reward
    dict). Ungated, the term mostly charged exploration noise: in the run-B smoke run (stochastic leg
    actions) it equalled the forward-tracking reward, against 3 % for the deterministic policy (11.14d).
    0.6 s covers the measured post-impact settling (median 0.48-0.78 s)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._timer = torch.zeros(env.num_envs, device=env.device)
        self._dt = env.step_dt
        env._xt_ride_gate = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self._timer[:] = 0.0
        else:
            self._timer[env_ids] = 0.0

    def __call__(self, env, deadband: float = 0.8, hold_s: float = 0.6, sensor_name: str | None = None,
                 force_min: float = 30.0, tilt_deg: float = 45.0, asset_cfg: SceneEntityCfg = _ROBOT):
        if sensor_name is not None:
            hit = edge_strike(env, sensor_name, force_min, tilt_deg).any(dim=1)
        else:  # stumble_reflex windows (3 frames of horizontal > 2x vertical): opened only 1.9 % of steps
            hit = getattr(env, "_xt_stumble_active", None)
            hit = hit.any(dim=1) if hit is not None else torch.zeros_like(self._timer, dtype=torch.bool)
        self._timer = torch.where(hit, torch.full_like(self._timer, hold_s), (self._timer - self._dt).clamp_min(0.0))
        gate = self._timer > 0.0
        env._xt_ride_gate = gate
        return attitude_rate_excess(env, deadband, asset_cfg) * gate.float()


# --------------------------------------------------------------------------- #
# Run C: smoothness, power, heave (DEPLOYABILITY_RESEARCH.md 11.16).
# --------------------------------------------------------------------------- #
# 16-d action layout (ActionManager): Pos_FL(hip, thigh, calf), Vel_FL(wheel), Pos_FR, Vel_FR, Pos_RL, Vel_RL,
# Pos_RR, Vel_RR. Leg slots below; DHAV1W_ACTION_SCALE gives hip 0.125, thigh/calf 0.25. No-load speeds from
# _LEG_VNL (named _LEG_ACT_* so the module-level _LEG_VNL dict used by soft_torque_limit is not shadowed).
_LEG_ACT_IDX = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
_LEG_ACT_SCALE = tuple(_C.DHAV1W_ACTION_SCALE[f".*_{k}_joint"] for k in ("hip", "thigh", "calf")) * 4
_LEG_ACT_VNL = (_LEG_VNL["hip"], _LEG_VNL["thigh"], _LEG_VNL["calf"]) * 4


def style_mask_value(vx_cmd: torch.Tensor, impact: torch.Tensor, vmax: float) -> torch.Tensor:
    """1 where the organisers' style rules apply: |vx command| <= vmax (the wheels alone can do the speed;
    deploy_audit.py's ``slow``) and no obstacle impact in progress. Run C2 (11.16b): run C's unmasked hinges
    made the policy fold a blocked front leg slowly (C 500: 15/32 Terrain.py falls vs B 500's 2/32) and
    give up the leg strokes that propel it above the wheel limit (10 kg top speed 5.12 -> 3.18 m/s at C 1000)."""
    return ((vx_cmd.abs() <= vmax) & ~impact).float()


def style_mask(env: "ManagerBasedRlEnv", vmax: float, command_name: str = "twist") -> torch.Tensor:
    """See :func:`style_mask_value`. Impact = run-B ride gate (0.6 s after a wheel edge strike) or a stumble
    window; both terms come earlier in the reward dict, so they hold this step's values."""
    vx = env.command_manager.get_command(command_name)[:, 0]
    imp = torch.zeros_like(vx, dtype=torch.bool)
    g = getattr(env, "_xt_ride_gate", None)
    if g is not None:
        imp = imp | g
    st = getattr(env, "_xt_stumble_active", None)
    if st is not None:
        imp = imp | st.any(dim=1)
    return style_mask_value(vx, imp, vmax)


def leg_target_rate_excess_value(action, prev_action, fresh, step_dt, frac: float = 0.5, power: float = 2.0):
    """sum over leg slots of relu(|d target / dt| - frac * v_nl)^power, zero where ``fresh``."""
    dev = action.device
    idx = torch.as_tensor(_LEG_ACT_IDX, device=dev)
    scale = torch.as_tensor(_LEG_ACT_SCALE, device=dev, dtype=action.dtype)
    lim = frac * torch.as_tensor(_LEG_ACT_VNL, device=dev, dtype=action.dtype)
    rate = (action[:, idx] - prev_action[:, idx]).abs() * scale / step_dt
    ex = torch.clamp(rate - lim, min=0.0) ** power
    return torch.where(fresh[:, None], torch.zeros_like(ex), ex).sum(dim=1)


def leg_target_rate_excess(env: "ManagerBasedRlEnv", frac: float = 0.5, power: float = 2.0,
                           style_vmax: float | None = None) -> torch.Tensor:
    """Leg target-rate hinge at the P3O limit the audit checks (target rate <= frac x joint no-load speed).
    Steady rolling (calf at 16-43 % of the limit) is untouched; the calf (half the hip/thigh speed) is what
    exceeds it. Target change = action scale x action change; prev_action is zero right after a reset."""
    am = env.action_manager
    r = leg_target_rate_excess_value(am.action, am.prev_action, env.episode_length_buf <= 1,
                                     env.step_dt, frac, power)
    return r if style_vmax is None else r * style_mask(env, style_vmax)


class leg_joint_acc_excess:
    """sum over leg joints of relu(|q_dd| - frac * v_nl / dt)^2 with each joint's own v_nl (P3O 2309.15430,
    the audit's 'smooth joints (acceleration)' check). Joint ids and limits are resolved by name."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        asset = env.scene["robot"]
        ids, names = asset.find_joints((".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))
        self._ids = torch.as_tensor(ids, device=env.device)
        vnl = [_LEG_VNL[next(k for k in _LEG_VNL if f"_{k}_" in n)] for n in names]
        self._lim = cfg.params.get("frac", 0.5) * torch.as_tensor(vnl, device=env.device) / env.step_dt

    def __call__(self, env, frac: float = 0.5, style_vmax: float | None = None):
        qdd = env.scene["robot"].data.joint_acc[:, self._ids]
        r = (torch.clamp(qdd.abs() - self._lim, min=0.0) ** 2).sum(dim=1)
        return r if style_vmax is None else r * style_mask(env, style_vmax)


def leg_positive_power(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT,
                       style_vmax: float | None = None) -> torch.Tensor:
    """Positive mechanical leg power sum relu(q_dot * tau) in W (the energy the leg motors must supply).
    Same fields as joint_power_abs; pass asset_cfg with the leg joints only (wheels excluded)."""
    a = env.scene[asset_cfg.name]
    p = a.data.joint_vel[:, asset_cfg.joint_ids] * a.data.qfrc_actuator[:, asset_cfg.joint_ids]
    r = torch.clamp(p, min=0.0).sum(dim=1)
    return r if style_vmax is None else r * style_mask(env, style_vmax)


def heave_excess_value(h, prev_h, fresh, gate, dt: float, deadband: float, down_only: bool = False):
    """relu(|dh/dt| - deadband)^2 * gate, zero where ``fresh``. ``down_only`` (run C2) charges only sinking
    (dh/dt < 0): every C 500 fall began with a 5-8 cm drop in 0.2 s; rising is recovery or climbing."""
    rate = torch.where(fresh, torch.zeros_like(h), (h - prev_h) / dt)
    mag = torch.clamp(-rate, min=0.0) if down_only else rate.abs()
    return torch.clamp(mag - deadband, min=0.0) ** 2 * gate.float()


class heave_rate_excess_gated:
    """Heave part of the ride term: relu(|d(h_above_terrain)/dt| - deadband)^2 while the run-B ride gate
    (env._xt_ride_gate, 0.6 s after a wheel edge strike) is open. Height is measured ABOVE THE TERRAIN under the
    robot (mean of the terrain ray-cast hits, as base_height_deadband does), so climbing onto a box is free;
    only the bobbing of the body relative to the ground is penalised. Must come AFTER ride_attitude_rate in
    the reward dict (it reads that term's gate for this step)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._prev = torch.zeros(env.num_envs, device=env.device)
        self._dt = env.step_dt

    def __call__(self, env, sensor_name: str = "terrain_scan", deadband: float = 0.15,
                 asset_cfg: SceneEntityCfg = _ROBOT, down_only: bool = False):
        z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
        hits = env.scene[sensor_name].data.hit_pos_w[..., 2]
        h = z - torch.nan_to_num(hits, nan=0.0).mean(dim=-1)
        gate = getattr(env, "_xt_ride_gate", None)
        if gate is None:
            gate = torch.zeros_like(h, dtype=torch.bool)
        out = heave_excess_value(h, self._prev, env.episode_length_buf <= 1, gate, self._dt, deadband, down_only)
        self._prev = h.clone()
        return out


# --------------------------------------------------------------------------- #
# Run G: the deployed IMU slow-down governor inside training (DEPLOYABILITY_RESEARCH.md 11.17).
# --------------------------------------------------------------------------- #
def governor_step(since: torch.Tensor, cap: torch.Tensor, haz: torch.Tensor, dt: float, v_safe: float,
                  hold_s: float, rate: float) -> tuple[torch.Tensor, torch.Tensor]:
    """One tick of ``scripts/export_deploy.py::GovernedPolicy``: a hazard resets the timer; while the timer is
    under ``hold_s`` the forward cap is ``v_safe``, after that it rises by ``rate * dt`` per tick."""
    since = torch.where(haz, torch.zeros_like(since), since + dt)
    cap = torch.where(since < hold_s, torch.full_like(cap, v_safe), (cap + rate * dt).clamp_max(1e6))
    return since, cap


class governed_commands:
    """Actor command observation with the deployed slow-down governor applied (run G).

    The exported policy caps vx at ``v_safe`` whenever its observed |roll rate| or |pitch rate| exceeds
    ``thr`` (held ``hold_s``, released at ``rate`` m/s^2). In training the actor never saw that capped command,
    and nothing in the reward charged it for a trip: measured on B 500 in Terrain.py, the governor caps the
    command 41-45 % of the time at full throttle (7-8 trips/min). Here the actor sees the capped command (each
    history frame holds the cap of its step, as deployed) while every reward and the critic keep the driver's
    command, so each trip costs the lost tracking reward and the policy is pushed to keep the body below
    ``thr`` and to reaccelerate. The trigger reads the same IMU sensor as the actor's base_ang_vel with the same
    U(-noise, noise) noise. State advances once per env step (guarded by ``common_step_counter``)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        n = env.num_envs
        self._since = torch.full((n,), 1e6, device=env.device)
        self._cap = torch.full((n,), 1e6, device=env.device)
        self._last = -1
        self._dt = env.step_dt

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._since[env_ids] = 1e6
        self._cap[env_ids] = 1e6

    def __call__(self, env, command_name: str = "twist", v_safe: float = 3.0, hold_s: float = 0.6,
                 rate: float = 1.5, thr: float = 1.5, noise: float = 0.2, sensor_name: str = "robot/imu_ang_vel"):
        from mjlab.envs import mdp as _mdp
        cmd = env.command_manager.get_command(command_name).clone()
        step = int(env.common_step_counter)
        if step != self._last:
            self._last = step
            w = _mdp.builtin_sensor(env, sensor_name)[:, :2]
            if noise > 0:
                w = w + (torch.rand_like(w) * 2.0 - 1.0) * noise
            haz = (w.abs() > thr).any(dim=1)
            self._since, self._cap = governor_step(self._since, self._cap, haz, self._dt, v_safe, hold_s, rate)
            env._xt_gov_capped = self._cap < 1e5
            log = env.extras.setdefault("log", {})
            log["Metrics/governor_capped_frac"] = float((self._cap < 1e5).float().mean())
        cmd[:, 0] = torch.minimum(cmd[:, 0], self._cap)
        return cmd


# --------------------------------------------------------------------------- #
# End-to-end pipeline additions (configs/pipeline.yaml, docs: train/README.md).
# --------------------------------------------------------------------------- #
FALL_TERMS = ("fell_over", "base_contact")


def fall_event(env: "ManagerBasedRlEnv", term_names: tuple[str, ...] = FALL_TERMS) -> torch.Tensor:
    """1.0 on the step an episode ends in a FALL (70 deg tilt or trunk contact), else 0. Time-outs, self-collision,
    off-grid and NaN resets are not falls. mjlab computes terminations before rewards, so the flag is this step's.
    Used with weight = -penalty / step_dt, so one fall costs exactly ``penalty`` reward units (user: -250)."""
    tm = env.termination_manager
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for t in term_names:
        if t in tm.active_terms:
            out |= tm.get_term(t)
    return out.float()


def wide_x_kernel_value(vx_body: torch.Tensor, vx_cmd: torch.Tensor, std: float, v0: float) -> torch.Tensor:
    """exp(-(vx_cmd - vx)^2 / std^2) for vx_cmd > v0, else 0 (stage S6, "fix 10" of the earlier run). The narrow
    kernel (std 0.5) pays ~0 beyond 0.7 m/s of error and normalised progress only 2/cmd per m/s, while stroking
    costs 0.5-1.0 per m/s, so rolling at the wheel limit out-scored 3.4-4.3 m/s whenever the command was out of
    reach (docs/handover/AUTONOMOUS_RUN_REPORT.md, stage 4 diagnosis). Bounded, constant at the command."""
    k = torch.exp(-torch.square(vx_cmd - vx_body) / std ** 2)
    return torch.where(vx_cmd > v0, k, torch.zeros_like(k))


def track_lin_vel_x_wide_gated(env, command_name: str, std: float = 2.0, v0: float = WHEEL_ROLL_LIMIT,
                               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return wide_x_kernel_value(asset.data.root_link_lin_vel_b[:, 0], cmd[:, 0], std, v0)


# ---- total loop latency (stage S5) ---------------------------------------- #
OBS_TICK_MS = 20.0       # one 50 Hz policy step
SUBSTEP_MS = 5.0         # physics step (sim timestep 0.005 s): actuator-lag granularity
LAG_CAPACITY = 8         # delay-buffer capacity in substeps = 40 ms


def split_loop_latency(lat_ms: torch.Tensor, nominal: torch.Tensor, obs_coin: torch.Tensor, nominal_lag: torch.Tensor,
                       obs_ms: float = OBS_TICK_MS, sub_ms: float = SUBSTEP_MS, cap: int = LAG_CAPACITY):
    """Split a per-robot total sensor-to-actuation latency (ms) into (obs_delay_ticks, actuator_lag_substeps).

    * ``nominal`` robots keep the constants' band: legs U{1..4} substeps (5-20 ms, ``nominal_lag``), no sensor delay.
    * Others: with ``obs_coin`` (and L >= obs_ms + sub_ms) one policy tick (20 ms) is spent on the sensor side, the
      rest on the actuator side; actuator lag = round(rest / 5 ms), clipped to [1, cap]. Total <= the sampled L."""
    use_obs = obs_coin & (lat_ms >= obs_ms + sub_ms) & ~nominal
    rest = lat_ms - use_obs.float() * obs_ms
    lag = torch.round(rest / sub_ms).long().clamp(1, cap)
    lag = torch.where(nominal, nominal_lag, lag)
    return use_obs.long(), lag


class loop_latency_reset:
    """Reset event (after the ADR sample): fix each robot's sensor delay and leg + wheel actuator lag for the episode.

    The ADR dimension ``loop_latency_ms`` (``adr._apply_loop_latency``) writes the robot's total latency to
    ``env._xt_adr_latency_ms``. ``p_nominal`` of the non-boundary robots are put back in the constants' nominal band
    (5-20 ms legs, wheels 0, no sensor delay) so short real latency is never untrained (with the reference robots,
    ~40 % of the fleet). Buffers are built with hold_prob 1 (stage S5 cfg), so they keep the lag set here."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        import random

        self._gen = torch.Generator(device=env.device)
        self._gen.manual_seed(random.randrange(2**31))

    def __call__(self, env, env_ids, p_nominal: float = 0.3, obs_prob: float = 0.5,
                 nominal_lag: tuple[int, int] = (1, 4), exact_obs_20ms: bool = False):
        """exact_obs_20ms (stage 4B E75, REPRODUCE_SX_TO_C75.md 4B.1): 1 - p_nominal of the robots get exactly
        one 20 ms policy tick of sensor delay, the rest none; legs keep the nominal 5-20 ms lag, wheels 0."""
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        n = len(env_ids)
        if n == 0:
            return
        dev, g = env.device, self._gen
        lat_all = getattr(env, "_xt_adr_latency_ms", None)
        lat = lat_all[env_ids] if lat_all is not None else torch.full((n,), 20.0, device=dev)
        bnd = getattr(env, "_xt_adr_bnd_dim", None)
        is_bnd = bnd[env_ids] >= 0 if bnd is not None else torch.zeros(n, dtype=torch.bool, device=dev)
        nominal = (lat <= 20.0 + 1e-6) | ((~is_bnd) & (torch.rand(n, device=dev, generator=g) < p_nominal))
        coin = torch.rand(n, device=dev, generator=g) < obs_prob
        nl = torch.randint(nominal_lag[0], nominal_lag[1] + 1, (n,), device=dev, generator=g)
        if exact_obs_20ms:
            obs_ticks = (torch.rand(n, device=dev, generator=g) >= float(p_nominal)).long()
            lag = nl
            wheel_lag = torch.zeros_like(lag)
        else:
            obs_ticks, lag = split_loop_latency(lat, nominal, coin, nl)
            wheel_lag = torch.where(nominal, torch.zeros_like(lag), lag)
        seen = set()
        for act in env.scene["robot"]._actuators:
            buf = getattr(act, "_delay_buffer", None)
            if buf is None or id(buf) in seen:
                continue
            seen.add(id(buf))
            is_wheel = any("wheel" in nm for nm in getattr(act, "_target_names", []))
            buf.set_lags(wheel_lag if is_wheel else lag, env_ids)
        for attr, val in (("_xt_obs_delay_ticks", obs_ticks), ("_xt_act_lag", lag)):
            t = getattr(env, attr, None)
            if t is None or t.shape[0] != env.num_envs:
                t = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
                setattr(env, attr, t)
            t[env_ids] = val


def loop_latency_log(env, env_ids) -> dict[str, torch.Tensor]:
    """Curriculum-slot LOGGER: fleet total latency (ms) = sensor ticks x 20 + actuator lag x 5."""
    lag = getattr(env, "_xt_act_lag", None)
    ob = getattr(env, "_xt_obs_delay_ticks", None)
    if lag is None or ob is None:
        return {}
    ms = lag.float() * SUBSTEP_MS + ob.float() * OBS_TICK_MS
    return {"total_ms_mean": ms.mean(), "total_ms_max": ms.max(), "share_ge_30ms": (ms >= 30.0).float().mean(),
            "obs_delay_share": (ob > 0).float().mean()}
