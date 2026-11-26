"""Every reward function used by the xTerra DHAV-1W tasks: the single place reward code lives.

Weights, parameters and which terms are active live in ONE other file:
``xterra_loco/mjlab/tasks/velocity/config/dhav1w/reward_weights.py``.

Each function returns the raw per-env value ``f`` of one term; the reward
manager adds ``weight * f * step_dt``. Penalties return a positive magnitude
and take a negative weight. Functions that were in the starter repo but never
used were removed on 2026-11-23; ``REWARD_FUNCTION_CATALOG.md`` lists them and
they can be restored from git (commit ``a1e4d1b``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

try:  # ground-normal helper (used by mjlab's own `upright` reward)
    from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
except Exception:  # pragma: no cover
    terrain_normal_from_sensors = None  # type: ignore

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_ROBOT = _DEFAULT_ASSET_CFG


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #


# =========================================================================== #
# FULL reward set (foot kinematics via mjlab SITES, terrain via mjlab terrain  #
# sensors / terrain_normal_from_sensors).                                      #
# =========================================================================== #
def _cmd_norm(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    return torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])


def _stand_scale(env, twist_command_name, threshold, scale):
    """Multiplier that raises a posture penalty when the robot is commanded to
    STAND. 1.0 while moving, ``scale`` at standstill.

    Posture terms are deliberately weak on stairs (climbing needs vertical
    excursion and body pitch), but that only holds WHILE MOVING: at zero command
    there is nothing to climb and the weak weight reopens the crouch a stronger
    weight was derived to close. Measured at zero command on flat: the robot
    stands at 0.283 m against a 0.3987 m nominal with mean |q - q_default| =
    0.307 rad, while base_height charges only -0.014 against
    joint_pos_penalty's -0.376.
    """
    if scale == 1.0 or twist_command_name is None:
        return 1.0
    cmd = torch.norm(env.command_manager.get_command(twist_command_name), dim=1)
    return torch.where(
        cmd <= threshold,
        torch.full_like(cmd, float(scale)),
        torch.ones_like(cmd),
    )


# --------------------------------------------------------------------------- #
# Action-term-scoped rate penalties (dhav1w)                                   #
# --------------------------------------------------------------------------- #
def _action_term_cols(
    env: ManagerBasedRlEnv,
    term_names: tuple[str, ...],
    local_index: int | None = None,
) -> list[int]:
    """Column indices of ``term_names`` inside the flat action vector.

    The ActionManager concatenates term slices in registration order; offsets are
    rebuilt here from ``active_terms`` / ``action_term_dim`` (cheap: a few ints)
    so the mapping can never drift from the manager's own routing.

    ``local_index``, if given, selects a SINGLE column within each named term
    (``offset + local_index``) instead of the term's whole range -- for scoping a
    penalty to one joint inside a multi-joint action term, e.g. the thigh column
    of a hip/thigh/calf ``Pos_{leg}`` term is local index 1, per the
    ``actuator_names=(hip, thigh, calf)`` order. Still derived from the manager's
    own offsets, so it cannot drift out of sync with a reordering the way a
    hardcoded flat index (e.g. ``[1, 5, 9, 13]``) could.
    """
    am = env.action_manager
    offsets: dict[str, tuple[int, int]] = {}
    idx = 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        offsets[name] = (idx, idx + dim)
        idx += dim
    cols: list[int] = []
    for name in term_names:
        assert name in offsets, f"unknown action term {name!r}; have {list(offsets)}"
        start, end = offsets[name]
        if local_index is None:
            cols.extend(range(start, end))
        else:
            assert 0 <= local_index < end - start, (
                f"local_index {local_index} out of range for term {name!r} "
                f"(dim {end - start})"
            )
            cols.append(start + local_index)
    return cols


def _wheel_contact_force_mag(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Per-wheel net contact-force magnitude ``|F_i|`` [B, N], current step.

    The sensor is built ``reduce="netforce"``/``num_slots=1`` against the
    terrain body, so each slot is ONE wheel's net force against the ground and
    a wheel out of contact reads exactly 0.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force  # [B, N, 3] world, current step
    assert force is not None
    return torch.norm(force, dim=-1)  # [B, N]


def _ground_normal(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor | None:
    if terrain_normal_from_sensors is None:
        return None
    try:
        return terrain_normal_from_sensors(env, sensor_names)
    except Exception:
        return None


def _dirw_from(psi: torch.Tensor, cmd_xy: torch.Tensor) -> torch.Tensor:
    """World-frame unit vector of ``cmd_xy`` expressed at heading ``psi``."""
    c, s = torch.cos(psi), torch.sin(psi)
    d = torch.stack(
        [c * cmd_xy[:, 0] - s * cmd_xy[:, 1],
         s * cmd_xy[:, 0] + c * cmd_xy[:, 1]],
        dim=1,
    )
    return d / torch.norm(d, dim=1, keepdim=True).clamp(min=1e-6)


# --------------------------------------------------------------------------- #
# Velocity tracking (per-command kernel width)                                #
# --------------------------------------------------------------------------- #


def _axis_band_k(env, axis: str, mag: torch.Tensor):
    """Blend an axis's LOW- and HIGH-band std coefficients by command magnitude.

    Each band learns its own coefficient from its own tracking error; this
    interpolates linearly between the two band centres so std stays CONTINUOUS
    in ``||cmd||`` (a hard switch would reward identical tracking differently
    for two near-identical commands).
    """
    k_lo = float(getattr(env, f"_xt_speed_stdk_lo_{axis}", 0.4))
    k_hi = float(getattr(env, f"_xt_speed_stdk_{axis}", 0.4))
    c_lo = float(getattr(env, f"_xt_speed_c_lo_{axis}", 0.35))
    c_hi = float(getattr(env, f"_xt_speed_c_hi_{axis}", 1.0))
    u = ((mag - c_lo) / max(c_hi - c_lo, 1e-6)).clamp(0.0, 1.0)
    return (1.0 - u) * k_lo + u * k_hi


# --- Per-command tracking std ---------------------------------------------
# A SINGLE global tracking std cannot serve slow and fast commands at once: the
# exp kernel exp(-e^2/std^2) is FLAT once e >> std, so a std wide enough to give
# gradient on a fast (high-error) command is far too loose on a slow one (0.3 m/s
# off a 0.5 m/s command still scores exp(-0.09/1.04)=0.92 -- no precision
# incentive; the sweep showed cmd 0.5 -> achieved 0.20). Coupling std PER ENV to
# that env's commanded magnitude fixes both ends at once:
#   std_i = clip(k * ||cmd_i||, std_min, std_max)
# At cmd 0.5, std=0.25 -> the 0.3 error scores exp(-0.09/0.0625)=0.24 with a ~4x
# stronger gradient; at high commands std grows so the fast-command gradient
# survives. Stateless and per-env: no EMA, no curriculum coupling. Standing envs
# (||cmd||=0) get std_min, the tightest, so they must actually hold still.
def _band_std_k_lin(env, cmd_xy: torch.Tensor, k_default: float):
    """Band-adaptive std coefficient for the 2-D linear kernel.

    ``mdp.curriculums.speed_levels`` publishes a per-axis coefficient
    ``k_a = kappa * rel_err_a``. The linear kernel scores ``||cmd_xy - v_xy||``
    and is NOT separable into x and y, so it takes ONE std, blended per env by
    that env's own command composition (a forward command judged by the x band's
    difficulty, a lateral one by the y band's). The blend is continuous in
    ``cmd``: a piecewise-constant std would hand near-identical commands
    different rewards for identical tracking quality.

    Falls back to the static ``k_default`` when no speed curriculum is running
    or before its first call.
    """
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        return k_default
    ax, ay = cmd_xy[:, 0].abs(), cmd_xy[:, 1].abs()
    kx = _axis_band_k(env, "x", ax)
    ky = _axis_band_k(env, "y", ay)
    return (ax * kx + ay * ky) / (ax + ay + 1e-6)


def _percmd_err2(
    env: "ManagerBasedRlEnv",
    cmd: torch.Tensor,
    v: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
    anisotropic: bool,
    std_min_y: float | None,
) -> torch.Tensor:
    """Normalised squared tracking error for the per-command-std kernels.

    ISOTROPIC (default): one std from ``||cmd_xy||`` applied to the 2-D error,
    ``||e||^2 / std^2``, with ``std = clip(k*|cmd|, std_min, std_max)``. A
    too-small ``std_max`` makes the gradient VANISH at high command.

    ANISOTROPIC: per-axis std, ``(e_x/std_x)^2 + (e_y/std_y)^2``, with
    ``std_i = clip(k|cmd_i|, min_i, max)``. Still ONE reward term, so the exp of
    this sum is the PRODUCT of two per-axis kernels -- conjunctive, and it does
    NOT change the number of terms. (SPLITTING tracking into two separately
    weighted reward terms instead raised the standing-still payout
    1.04 -> 2.40/step, an alive bonus that stalled traversal. A product has no
    such effect.)

    Why it matters for DRIFT: isotropically std comes from ``||cmd_xy||``, so a
    fast STRAIGHT run (cmd_y = 0) makes the y kernel as wide as the x one and
    lateral drift becomes nearly free. Measured at cmd_x 3.6: drift |v_y| p50
    0.10 / p90 0.33 m/s costs only 0.5% of the tracking reward at std 1.44; with
    std_y floored at 0.30 the same drift costs 11% (~22x the pressure) while the
    x kernel is untouched.
    """
    e = cmd - v
    if not anisotropic:
        k_eff = _band_std_k_lin(env, cmd, k)
        std = torch.clamp(k_eff * torch.norm(cmd, dim=1), std_min, std_max)
        return torch.sum(torch.square(e), dim=1) / (std * std)
    # Per-axis std: the curriculum publishes an x and a y coefficient separately,
    # so each axis is scaled by how well the fleet currently tracks THAT axis --
    # no blending across axes. Falls back to the static k with no speed
    # curriculum running, matching _band_std_k_lin.
    ax, ay = cmd[:, 0].abs(), cmd[:, 1].abs()
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        kx = ky = torch.full_like(ax, float(k))
    else:
        kx = _axis_band_k(env, "x", ax)
        ky = _axis_band_k(env, "y", ay)
    std_x = torch.clamp(kx * ax, std_min, std_max)
    std_y = torch.clamp(
        ky * ay, std_min if std_min_y is None else std_min_y, std_max
    )
    return torch.square(e[:, 0] / std_x) + torch.square(e[:, 1] / std_y)


def _percmd_axis_err2(
    env: "ManagerBasedRlEnv",
    axis: str,
    cmd_a: torch.Tensor,
    v_a: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
) -> torch.Tensor:
    """``((cmd_a − v_a) / std_a)²`` with ``std_a = clip(k_a·|cmd_a|, min, max)``.

    Single-axis counterpart of :func:`_percmd_err2`: each split kernel takes its
    std from its OWN command component and its OWN band coefficient, with no
    blending across axes. ``k`` is the fallback used when no speed curriculum is
    running.
    """
    mag = cmd_a.abs()
    if getattr(env, f"_xt_speed_stdk_{axis}", None) is None:
        k_eff = torch.full_like(mag, float(k))
    else:
        k_eff = _axis_band_k(env, axis, mag)
    std = torch.clamp(k_eff * mag, std_min, std_max)
    return torch.square((cmd_a - v_a) / std)


def track_lin_vel_x_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Forward-axis tracking with a per-command kernel width.

    ``exp(−(cmd_x − v_x_b)² / std_x²)`` with ``std_x = clip(k|cmd_x|, min, max)``.

    Required when a :func:`~..curriculums.speed_levels` curriculum ramps the x
    cap: a fixed-``std`` kernel is FLAT once the error exceeds ``std``, so a 0.25
    std that is correct at cap 1 m/s underflows to exactly zero gradient at cap
    5. ``k`` is replaced per env by the x band's adaptive coefficient once the
    curriculum publishes one.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(
        -_percmd_axis_err2(
            env, "x", cmd_x, asset.data.root_link_lin_vel_b[:, 0],
            k, std_min, std_max,
        )
    )


def track_lin_vel_y_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Lateral-axis tracking with a per-command kernel width.

    Same construction as :func:`track_lin_vel_x_percmd_exp` on the y axis, with
    its own band coefficient (``_xt_speed_stdk_y``). ``std_max`` defaults TIGHTER
    than the x kernel's: the lateral envelope is much narrower, and a y std
    allowed to grow to 1.5 makes lateral drift during a fast straight run
    essentially free.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    return torch.exp(
        -_percmd_axis_err2(
            env, "y", cmd_y, asset.data.root_link_lin_vel_b[:, 1],
            k, std_min, std_max,
        )
    )


def track_avg_lin_vel_xy_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    window_s: float = 1.0,
    anisotropic: bool = False,
    std_min_y: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of the averaged-velocity tracking term.

    ``exp(-||cmd_xy - ema_xy||^2 / std^2)`` on a 1 s exponential moving average of
    the base-frame xy velocity (state on ``env._xt_avgvel_{ema,cmd}``; reset when
    the command changes or the episode starts), with
    ``std = clip(k ||cmd_xy||, std_min, std_max)`` (see :func:`_percmd_err2`).
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_avgvel_ema", None)
    prev_cmd = getattr(env, "_xt_avgvel_cmd", None)
    if ema is None or ema.shape != v.shape or prev_cmd is None:
        ema = v.clone()
    else:
        just_reset = env.episode_length_buf <= 1
        new_leg = torch.any(cmd != prev_cmd, dim=1) | just_reset
        smoothed = (1.0 - alpha) * ema + alpha * v
        ema = torch.where(new_leg.unsqueeze(1), v, smoothed)
    env._xt_avgvel_ema = ema.detach()
    env._xt_avgvel_cmd = cmd.clone()
    return torch.exp(
        -_percmd_err2(env, cmd, ema, k, std_min, std_max, anisotropic, std_min_y)
    )


def track_ang_vel_z_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_yaw - w_z)^2 / std_i^2), std_i = clip(k|cmd_yaw|, min, max).

    Yaw is in rad/s, so it runs its OWN per-command std on the yaw command
    (feeding a linear m/s std into the angular kernel is a units bug), with its
    own band-adaptive coefficient ``_xt_speed_stdk_yaw``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
    err2 = torch.square(cmd_yaw - asset.data.root_link_ang_vel_b[:, 2])
    k_eff = (
        k
        if getattr(env, "_xt_speed_stdk_yaw", None) is None
        else _axis_band_k(env, "yaw", cmd_yaw.abs())
    )
    std = torch.clamp(k_eff * cmd_yaw.abs(), std_min, std_max)
    return torch.exp(-err2 / (std * std))


def track_lin_vel_x_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_x − v_x_b| / scale, 0, 1)``. Forward (base-x) axis only.

    Linear-kernel alternative to the exp tracking kernel for when the exp
    kernel's vanishing tail is the problem (at std 0.25 an error of 3 m/s
    underflows fp32 to EXACTLY zero, so a command far outside the policy's
    current ability teaches nothing). Constant gradient ``1/scale`` everywhere
    inside its support, so a 4 m/s error pulls exactly as hard as a 0.4 m/s one.
    Output is ``[0, 1]``, matching the exp kernel's range — weights transfer.

    ``scale`` sets the support, not the sharpness: pick it >= the widest
    commanded ``|v_x|`` (e.g. 5.0 for a ``lin_vel_x`` envelope of (−2, 5)) for
    gradient across the WHOLE envelope with no dead zone. The tradeoff is no
    extra pull toward precision as the error shrinks, so this tracks a command
    band uniformly; pair it with a tight exp term to get both.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def track_lin_vel_y_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_y − v_y_b| / scale, 0, 1)``. Lateral (base-y) axis only.

    Lateral counterpart of :func:`track_lin_vel_x_lin` — see it for the full
    rationale.

    ``scale`` must be sized to the LATERAL envelope, typically a third of the
    forward one. Reusing x's scale makes the term nearly flat over the entire y
    range (at scale 5.0 the worst reachable y error costs a fraction of the
    reward and lateral drift becomes almost free) — the same defect an over-wide
    ``std_max`` produces in the exp kernels.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


# --------------------------------------------------------------------------- #
# Progress along the commanded direction                                      #
# --------------------------------------------------------------------------- #


def directional_progress(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    max_progress_rate: float = 1.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Dense reward for NEW base displacement along the commanded direction.

    HIGH-WATER-MARK form: a ``clamp(rate, min=0)`` pays full rate on every
    approach while retreat is free, so oscillating against an obstacle re-earns
    the same metre of ground indefinitely (measured: progress farmed at 0.30/s
    while the stall carrots idled, and the robot pushed back and retried instead
    of stepping over). A per-leg cumulative projection is tracked with its
    maximum, and only increments BEYOND that maximum pay. True climbers earn
    identical totals; an oscillator earns nothing until it passes its old
    frontier; backing off to re-angle stays free rather than penalized.

    ANCHORED TO THE COMMANDED HEADING, not to a frozen one. Freezing
    ``R(heading_at_leg_start)`` for a whole leg diverges from
    ``XTerraVelocityCommand``, which integrates the INSTANTANEOUS yaw
    (``expected_net_dx += (cos(yaw_t)*vx - sin(yaw_t)*vy)*dt``): legs last 10 s
    and a commanded yaw of up to 1.0 rad/s rotates the robot several radians
    within one. Measured mismatch between the frozen anchor and where the command
    actually pointed: p50 60.9 deg, p90 142.8, with 32.0% of moving samples beyond
    90 deg -- the anchor pointed BEHIND the command a third of the time. Harmless
    while progress merely clamped at zero, but ``off_direction_penalty`` is
    signed, so it charged the robot for obeying its own yaw command.

    The anchor instead evolves by the COMMANDED yaw rate from the leg's starting
    heading. Actual yaw is never read after the leg anchor, so an UNCOMMANDED
    turn-around cannot re-aim the reward.

    WORLD-ANCHORED per command leg: projecting onto the commanded direction in
    the CURRENT body frame lets yaw re-orientation re-aim the reward, and the
    policy learned to TURN AROUND at stair faces and harvest full progress income
    walking away across flat ground (a one-off ~1 reward turn cost bought a
    permanent ~+0.8/s flat subsidy). The commanded direction is frozen in the
    WORLD frame when the leg starts (``dir_w = R(heading_at_sample) @ cmd_xy``,
    the ``expected_net`` construction of :class:`XTerraVelocityCommand`) and the
    cum/high-water ledger resets per leg, so motion away from where the command
    pointed is negative cumulative progress. A resample (detected by a cmd_xy
    value change; resets resample too) starts a fresh leg, so reversed legs still
    accumulate fresh ground in their own direction. The leg-boundary step's delta
    (respawn teleport / mixed-command motion) is dropped rather than attributed.
    """
    asset: Entity = env.scene[asset_cfg.name]
    root_xy = asset.data.root_link_pos_w[:, :2]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    prev = getattr(env, "_xt_dirprog_prev", None)
    if prev is None or prev.shape[0] != root_xy.shape[0]:
        env._xt_dirprog_prev = root_xy.clone()
        env._xt_dirprog_cum = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_hwm = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_cmd = cmd_xy.clone()
        # Anchor NOW: the stored cmd matches next step's, so the leg-change
        # branch won't fire — a zero anchor here would never be replaced
        # and the term would silently pay 0 forever.
        env._xt_dirprog_psides = asset.data.heading_w.clone()
        env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
        return torch.zeros(env.num_envs, device=env.device)
    delta_w = root_xy - prev
    env._xt_dirprog_prev = root_xy.clone()

    new_leg = (
        torch.any(cmd_xy != env._xt_dirprog_cmd, dim=1)
        | (env.episode_length_buf <= 1)
    )
    if torch.any(new_leg):
        keep = ~new_leg
        # A new leg re-anchors the COMMANDED heading to the actual one; from
        # there it evolves by the commanded yaw rate alone.
        env._xt_dirprog_psides = torch.where(
            keep, env._xt_dirprog_psides, asset.data.heading_w
        )
        env._xt_dirprog_cmd = torch.where(
            keep.unsqueeze(1), env._xt_dirprog_cmd, cmd_xy
        )
        env._xt_dirprog_cum = env._xt_dirprog_cum * keep.float()
        env._xt_dirprog_hwm = env._xt_dirprog_hwm * keep.float()

    # Direction is rebuilt EVERY step from the commanded heading, not held
    # frozen for the whole 10 s leg (see the note above the function).
    env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
    proj = torch.sum(delta_w * env._xt_dirprog_dirw, dim=1)
    proj = torch.where(new_leg, torch.zeros_like(proj), proj)
    env._xt_dirprog_cum = env._xt_dirprog_cum + proj
    new_ground = torch.clamp(env._xt_dirprog_cum - env._xt_dirprog_hwm, min=0.0)
    # Published for terrain_height_gain, which gates on genuinely NEW ground so
    # that bobbing at a step edge cannot re-earn the same metre of climb. Sharing
    # this ledger means there is one anti-farming mechanism, not two.
    env._xt_dirprog_new_ground = new_ground
    env._xt_dirprog_hwm = torch.maximum(env._xt_dirprog_hwm, env._xt_dirprog_cum)

    # Integrate the COMMANDED yaw rate for the next step. Actual yaw is never
    # used after the leg anchor, which is what keeps the turn-around exploit shut.
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    env._xt_dirprog_psides = env._xt_dirprog_psides + wz_cmd * env.step_dt

    rate = torch.clamp(new_ground / env.step_dt, min=0.0, max=max_progress_rate)
    moving = (cmd_norm > command_threshold).float()
    return rate * moving


def off_direction_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    lateral_scale: float = 0.5,
    dead_zone: float = 0.1,
    max_rate: float = 1.5,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalise world-frame motion that is NOT along the commanded direction.

    ``directional_progress`` clamps at zero, so retreating is merely unrewarded,
    never punished -- deliberate, to leave backing-off-to-re-angle free. Measured
    consequence: runs sit at 0.91-0.97 body-frame tracking while travelling -2.0
    to -2.6 m in WORLD frame, i.e. turning around and walking away is free.

    HORIZONTAL only: ``d_hat`` comes from ``cmd_xy``, so vertical velocity never
    enters and descending a staircase is never mistaken for going the wrong way.

    The dead zone preserves the re-angling allowance. Reuses
    ``directional_progress``'s world anchor, so both terms agree on which way
    "forward" is; returns 0 before that anchor exists.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dirw = getattr(env, "_xt_dirprog_dirw", None)
    if dirw is None:
        return torch.zeros(env.num_envs, device=env.device)

    v_xy = asset.data.root_link_lin_vel_w[:, :2]
    along = torch.sum(v_xy * dirw, dim=1)
    perp = torch.norm(v_xy - along.unsqueeze(1) * dirw, dim=1)

    back = torch.clamp(-along - dead_zone, min=0.0)
    side = torch.clamp(perp - dead_zone, min=0.0)
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name)[:, :2], dim=1
    )
    pen = torch.clamp(back + lateral_scale * side, max=max_rate)
    return pen * (cmd_norm > command_threshold).float()


# --------------------------------------------------------------------------- #
# Base motion, orientation and height                                         #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Body stability                                                               #
# --------------------------------------------------------------------------- #
def lin_vel_z_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_vel: float | None = None,
) -> torch.Tensor:
    """v_z^2, optionally with |v_z| clamped first.

    Unclamped this is a squared velocity with no ceiling: measured mean -0.041
    but WORST -3.678 (89x the mean), with Loss/value spiking to 20.7.
    ``max_vel`` bounds the term at ``max_vel^2`` while leaving the gradient
    untouched below the cap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v = asset.data.root_link_lin_vel_b[:, 2]
    if max_vel is not None:
        v = torch.clamp(v, -max_vel, max_vel)
    return torch.square(v)


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_rate: float | None = None,
) -> torch.Tensor:
    """sum(w_xy^2), optionally with each component clamped.

    After capping action_rate / smoothness / lin_vel_z / soft_landing this was
    the largest remaining UNBOUNDED penalty: worst -3.004 against a -0.042 mean
    (71x).
    """
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.root_link_ang_vel_b[:, :2]
    if max_rate is not None:
        w = torch.clamp(w, -max_rate, max_rate)
    return torch.sum(torch.square(w), dim=1)


def orientation_command_terrain_relative(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    max_slope_deg: float = 40.0,
    pitch_up_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
) -> torch.Tensor:
    """Pose-attitude penalty with the commanded pitch/roll interpreted as an
    offset from the LOCAL TERRAIN PLANE instead of from gravity.

    Mechanism: substitute the (tilt-clamped) local ground normal for gravity --
    ``g_rel_b = R_base^T · (−n̂)`` -- and compare it with the commanded target
    ``(sin(pitch), -sin(roll)*cos(pitch))``. With the trunk parallel to
    the terrain plane ``g_rel_b = (0,0,−1)`` regardless of yaw, so a
    level-commanded robot is rewarded for slope-parallel posture; on flat ground
    ``n̂ = ẑ`` and the term reduces EXACTLY to the gravity-referenced form. The
    normal's tilt is clamped to ``max_slope_deg`` so a stair riser or scan
    discontinuity cannot demand a near-vertical trunk.

    ``pitch_up_scale`` (EXPERIMENTAL) scales the PITCH error only when the nose
    is ABOVE the commanded attitude, leaving nose-down at full weight; 1.0 is the
    symmetric default. This term is what stops the robot rearing to climb: it
    charges -0.250 at -30 deg and -0.500 at -45 deg regardless of direction,
    against stall carrots capped at +0.3, so the reward-optimal pitch when
    stalled at a step is only -13.5 deg (-24.5 deg with limb contact) -- never
    the -30..-45 a tall riser needs. At scale 0.3 those optima move to -22.5 and
    -32 deg. The risk is a robot riding permanently nose-up on flat ground, where
    the symmetric term was doing a real job; revert to 1.0 if overall orientation
    tracking regresses.

    Notes:

    * The COMMAND term still samples and observes raw offsets -- composing the
      slope into the command would leak privileged terrain into the blind actor's
      obs. Only this (privileged, train-time) reward reads the terrain.
    * Stick-only. With a gravity-referenced target, staying level out-earned
      slope alignment by ~0.3/s on 26° stairs, so the
      ``slope_aligned_orientation`` carrot is expected to ride on top in the
      stair cfgs; dropping it made the net orientation incentive around steps
      negative and policies learned stair avoidance.
    * ``sensor_names=()`` (or a missing/failed normal) falls back to projected
      gravity, identical to the plain term.
    * The command term's ``error_orientation`` metric stays gravity-referenced
      (monitoring only; approximate on steep tiles).
    """
    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names) if sensor_names else None
    if normal is None:
        g_rel = asset.data.projected_gravity_b
    else:
        # Clamp the normal's tilt to max_slope_deg (same construction as
        # slope_aligned_orientation): limit the horizontal gradient.
        tan_max = math.tan(math.radians(max_slope_deg))
        nz = normal[:, 2].clamp(min=1e-3)
        grad = normal[:, :2] / nz.unsqueeze(1)
        gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
        grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
        clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
        clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
        g_rel = quat_apply_inverse(asset.data.root_link_quat_w, -clamped)

    cmd = env.command_manager.get_command(command_name)
    pitch_cmd, roll_cmd = cmd[:, 1], cmd[:, 2]
    g_target_x = torch.sin(pitch_cmd)
    g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
    err_x = g_rel[:, 0] - g_target_x
    if pitch_up_scale != 1.0:
        # projected_gravity_b[:,0] = sin(pitch) and the front pitching UP drives
        # it NEGATIVE, so err_x < 0 is "nose higher than commanded".
        err_x = torch.where(err_x < 0.0, err_x * math.sqrt(pitch_up_scale), err_x)
    return (torch.square(err_x) + torch.square(g_rel[:, 1] - g_target_y)) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


def base_height_command(
    env: ManagerBasedRlEnv,
    command_name: str,
    height_sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
    max_error: float | None = None,
    over_height_gain: float = 0.0,
) -> torch.Tensor:
    """Penalize height error against the COMMANDED base height, upright-gated.

    The per-env target is ``command[:, 0]`` of a ``UniformBasePoseCommand``.
    Terrain-relative clearance comes from a ``TerrainHeightSensor`` framed on the
    base (``frame_z − hit_z``, mean over rays); ``height_sensor_name=None`` uses
    absolute world z, exact on flat ground.

    ``max_error`` clamps |height - target| before squaring, bounding the term at
    ``max_error^2``. Unclamped this is an unbounded square and was the
    second-worst tail in the set: mean -0.0245 against a -6.3765 worst single
    step, a 260x ratio. A -6.38 step implies a 1.13 m height error -- the base in
    a pit or inverted, not a tracking error the policy can act on. Below the cap
    the gradient is untouched, the same shape as ``lin_vel_z_l2(max_vel=...)``.

    ``over_height_gain`` adds a ONE-SIDED LINEAR term on positive error --
    ``err^2 + gain * max(0, err)`` -- so riding ABOVE the commanded height has a
    non-vanishing gradient at zero. A pure quadratic at weight -5.0 makes the
    first few centimetres of upward drift nearly free (7 cm costs -0.025/step,
    which IS this term's measured mean), and that dead zone is what lets
    ``foot_clearance`` (-10.0, moving-gated) buy ride height: it reads SWING axle
    height above terrain in world, so raising the trunk lifts every swing axle
    one-for-one and permanently.

    ONE-SIDED on purpose: a symmetric linear term would tax the DOWNWARD
    excursions this term was deliberately loosened for. Crouching and climbing
    dips keep their price exactly; only standing tall gets more expensive.
    Default 0.0 reproduces the previous shape bit-for-bit.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # The base-pose command is a DEVIATION from the nominal height: target =
    # nominal + command, with the nominal on the command term's cfg
    # (default_height). A 0-centered deviation command is robot-agnostic and
    # deploy-intuitive.
    nominal = env.command_manager.get_term(command_name).cfg.default_height
    target_height = nominal + env.command_manager.get_command(command_name)[:, 0]
    if height_sensor_name is not None:
        sensor = env.scene[height_sensor_name]
        height = sensor.data.heights.mean(dim=1)
    else:
        height = asset.data.root_link_pos_w[:, 2]
    err = height - target_height
    if max_error is not None:
        err = torch.clamp(err, -max_error, max_error)
    reward = torch.square(err)
    if over_height_gain > 0.0:
        # err is already clamped, so this is bounded by gain * max_error.
        reward = reward + over_height_gain * err.clamp(min=0.0)
    reward = reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return (reward) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


# --------------------------------------------------------------------------- #
# Joint posture                                                               #
# --------------------------------------------------------------------------- #


def joint_pos_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """L2 leg-pose deviation that scales differently while running vs standing.

    Moving (cmd or body vel above threshold) pays ``||q − q_default||``; standing
    pays ``stand_still_scale ×`` that, so idle poses get an extra pull-back to
    default. Scaled by uprightness (``clamp(−g_z, 0, 0.7)/0.7``) so a fallen
    robot isn't pose-penalized.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    running_reward = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )
    reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(diff), dim=1)


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    velocity_threshold: float = 0.1,
    upright_gravity_z: float = -0.94,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Pose-error penalty when commanded-still AND measured-still AND upright."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    pose_error = torch.sum(
        torch.abs(
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    cmd_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    meas_norm = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1) + torch.abs(
        asset.data.root_link_ang_vel_b[:, 2]
    )
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    return pose_error * (
        (cmd_norm < command_threshold) & (meas_norm < velocity_threshold) & upright
    )


def no_command_base_velocity(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    wheel_asset_cfg: SceneEntityCfg | None = None,
    max_lin_vel: float | None = None,
    max_ang_vel: float | None = None,
    max_wheel_vel: float | None = None,
) -> torch.Tensor:
    """Penalise residual base motion when commanded to stand still.

    The exp tracking kernels saturate — a slow creep at zero command still
    scores near-max reward — so on a WHEELED robot nothing pins the wheels to a
    dead stop. This is the missing linear penalty: ``||v_xy||^2 + w_z^2`` in the
    base frame, masked to the no-command envelope, giving a gradient all the way
    to zero that the saturating exp reward does not.

    If ``wheel_asset_cfg`` is given, the wheel joints' velocity magnitude is
    added under the same gate — wheel velocity is well-defined even though a
    wheel's *position* drifts unbounded (why the pose-based ``stand_still``
    excludes the wheels).

    THE CLAMPS bound the spikiest term in the set: an unbounded sum of squared
    velocities dominated by the wheel slice (a free-spinning wheel reaches
    ~59 rad/s = 5.1 m/s at the 0.086 m radius, so four give ``4 * 59^2 = 13924``,
    i.e. -139 in a single step at the -1e-2 weight). Measured mean -0.0008
    against a -0.3238 worst, a 403x ratio. Beyond a modest creep the extra
    magnitude carries no usable gradient. Each component is clamped
    independently before squaring; ``None`` leaves that component unbounded.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    no_command = (cmd_norm < command_threshold).float()

    v_xy = asset.data.root_link_lin_vel_b[:, :2]
    w_z = asset.data.root_link_ang_vel_b[:, 2]
    if max_lin_vel is not None:
        v_xy = torch.clamp(v_xy, -max_lin_vel, max_lin_vel)
    if max_ang_vel is not None:
        w_z = torch.clamp(w_z, -max_ang_vel, max_ang_vel)

    penalty = torch.sum(torch.square(v_xy), dim=1) + torch.square(w_z)

    if wheel_asset_cfg is not None:
        wheel_asset: Entity = env.scene[wheel_asset_cfg.name]
        wheel_vel = wheel_asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
        if max_wheel_vel is not None:
            wheel_vel = torch.clamp(wheel_vel, -max_wheel_vel, max_wheel_vel)
        penalty = penalty + torch.sum(torch.square(wheel_vel), dim=1)

    return no_command * penalty


# --------------------------------------------------------------------------- #
# Effort and action smoothness                                                #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Effort / smoothness                                                          #
# --------------------------------------------------------------------------- #
def joint_torques_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum(tau^2) over the selected joints (IsaacLab applied_torque -> qfrc_actuator)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.qfrc_actuator[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
) -> torch.Tensor:
    """``sum((a_t − a_{t−1})²)`` over the named action terms only.

    Lets the wheel-velocity slice carry a much lighter rate penalty than the
    leg-position slice (arXiv:2506.05516 §4.2: a leg-weight rate penalty spanning
    the wheels fights wheel-velocity tracking, while a fully unconstrained wheel
    slice lets the action std run away).

    ``max_delta`` clamps the per-action delta before squaring, bounding the term
    at ``len(cols) * max_delta^2``.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    diff = am.action[:, cols] - am.prev_action[:, cols]
    if max_delta is not None:
        diff = torch.clamp(diff, -max_delta, max_delta)
    return torch.sum(torch.square(diff), dim=1)


def smoothness_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
    local_index: int | None = None,
) -> torch.Tensor:
    """``sum((a_t − 2a_{t−1} + a_{t−2})²)`` over the named action terms only.

    ``max_delta`` clamps the per-action jerk before squaring (bounding the term
    at ``len(cols) * max_delta^2``); see :func:`action_rate_l2_term`.

    ``local_index`` scopes this to ONE column inside each named term (see
    :func:`_action_term_cols`) — e.g. ``action_term_names=POS_ACTION_TERMS,
    local_index=1`` is jerk on just the four thigh joints, not the full
    hip/thigh/calf slice each ``Pos_{leg}`` term carries. Jerk (not rate) is
    the right instrument for JITTER specifically: a steady ramp has constant
    ``a_t − a_{t−1}`` but zero second difference, while back-and-forth
    buzzing has near-zero mean rate and large jerk.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names), local_index=local_index)
    jerk = am.action[:, cols] - 2.0 * am.prev_action[:, cols] + am.prev_prev_action[:, cols]
    if max_delta is not None:
        jerk = torch.clamp(jerk, -max_delta, max_delta)
    return torch.sum(torch.square(jerk), dim=1)


# --------------------------------------------------------------------------- #
# Wheel contact                                                               #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Wheel-contact maintenance (dhav1w anti-churn / anti-three-wheeling)          #
# --------------------------------------------------------------------------- #
def wheel_air_dwell(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    grace: float = 0.01,
    ramp: float = 0.04,
    command_name: str | None = None,
    relax_max: float = 0.0,
    vy_ref: float = 0.7,
    wz_ref: float = 2.0,
    stall_relax: float = 0.0,
    stall_velocity_threshold: float = 0.10,
    command_threshold: float = 0.1,
    stall_relax_hold: float = 0.0,
) -> torch.Tensor:
    """Bounded per-wheel airborne-dwell penalty (mean over wheels, 0..1).

    ``clamp((current_air_time − grace)/ramp, 0, 1)`` per wheel: zero during a
    short grace window, saturating at 1 once the wheel has been airborne for
    ``grace + ramp`` seconds. Catches both a wheel held 1 mm off the ground and
    one lifted permanently. Deliberately never fully command-gated: four-wheel
    support is desired while standing and coasting too.

    With ``command_name`` set and ``relax_max > 0`` the penalty is attenuated by
    up to ``relax_max`` in proportion to the LATERAL/YAW command magnitude
    (``|vy|/vy_ref + |wz|/wz_ref``, clamped to 1) -- dynamic skid-steer
    maneuvers legitimately unload wheels. Forward speed does not relax it.

    ``stall_relax``: additional attenuation while STALLED -- command active but
    projected velocity along the commanded direction below
    ``stall_velocity_threshold``, the same gate as the stall-recovery reward
    pack, which REWARDS lifting wheels at a step face. Steady tripod DRIVING has
    healthy projected velocity and never enters the relaxed regime, so the
    anti-three-wheeling pressure is preserved.

    ``stall_relax_hold``: seconds the relaxation PERSISTS after the stall flag
    clears. The clearing motion itself -- lifting wheels while accelerating over
    the step -- has healthy projected velocity, so the instantaneous gate
    re-applied the FULL dwell penalty at precisely the moment of stepping over,
    surcharging the wanted behaviour relative to a free push-back-and-retry loop.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    dwell = torch.clamp((air - grace) / ramp, min=0.0, max=1.0).mean(dim=1)
    if command_name is not None and relax_max > 0.0:
        cmd = env.command_manager.get_command(command_name)
        agility = torch.clamp(
            cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0
        )
        dwell = dwell * (1.0 - relax_max * agility)
    if command_name is not None and stall_relax > 0.0:
        asset: Entity = env.scene["robot"]
        cmd = env.command_manager.get_command(command_name)
        cmd_xy = cmd[:, :2]
        cmd_norm = torch.norm(cmd_xy, dim=1)
        cmd_dir = cmd_xy / cmd_norm.clamp(min=1e-3).unsqueeze(1)
        projected = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
        stalled = (cmd_norm > command_threshold) & (
            projected < stall_velocity_threshold
        )
        if stall_relax_hold > 0.0:
            hold = getattr(env, "_xt_wheel_dwell_hold", None)
            if hold is None or hold.shape[0] != env.num_envs:
                hold = torch.zeros(env.num_envs, device=env.device)
            hold = torch.clamp(hold - env.step_dt, min=0.0)
            hold = torch.where(
                stalled, torch.full_like(hold, stall_relax_hold), hold
            )
            hold = torch.where(
                env.episode_length_buf <= 1, torch.zeros_like(hold), hold
            )
            env._xt_wheel_dwell_hold = hold
            stalled = stalled | (hold > 0.0)
        dwell = torch.where(stalled, dwell * (1.0 - stall_relax), dwell)
    return dwell


def wheel_touchdown_rate(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Touchdown events per second, summed over wheels.

    The ``/step_dt`` makes the configured weight approximately a cost per
    touchdown event (the reward manager multiplies by ``step_dt``). Pairs
    with :func:`wheel_air_dwell`: the dwell term alone can be gamed by rapid
    micro-hops that keep ``current_air_time`` under the grace window; pricing
    each contact cycle closes that loophole.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    return sensor.compute_first_contact(env.step_dt).float().sum(dim=1) / env.step_dt


def soft_landing(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.1,
    max_force: float | None = None,
) -> torch.Tensor:
    """Penalise peak impact force at first contact (gated on a moving command)."""
    sensor: ContactSensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    fh = sensor.data.force_history
    assert fh is not None
    force_mag = torch.max(fh.norm(dim=-1), dim=-1)[0]  # [B, N] peak over history
    if max_force is not None:
        # Raw contact force is genuinely unbounded -- measured up to 2777 N on a
        # single landing, giving a -6.234 single-step term against a -0.040 mean.
        # Clamping per foot bounds it while keeping the gradient below the cap.
        force_mag = torch.clamp(force_mag, max=max_force)
    penalty = torch.sum(force_mag * first_contact, dim=1)
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def ground_reaction_force_when_moving(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    reference_force: float = 0.0,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``moving * sum(max(0, |F_i| - reference_force)^2)`` -- price OVERLOAD, not load.

    EXCESS, not level. The four wheels must together carry ``mg``, and for a fixed
    total the sum of raw ``|F_i|^2`` is already minimised by even four-wheel
    contact, so that form evaluated to a near-constant ``(mg)^2/4`` -- measured
    ~-0.28/step unloaded and ~-0.62/step at the +10 kg payload ceiling, against
    ``base_height``'s -0.025 mean. That is a survival tax on being supported at
    all, worst for exactly the heavy-payload envs the term was added to help, and
    its only real gradient was "unload the wheels".

    Subtracting a per-wheel ``reference_force`` makes ordinary supported rolling
    score exactly 0, so only genuine overload registers: sustained hard loading
    after a touchdown, a wheel wedged against a riser face, or a wheel pressed
    hard under a heavier payload while climbing. That makes this a companion to
    :func:`soft_landing` (the touchdown SPIKE) rather than a
    tax on the stance phase between touchdowns.

    Gated to ``||cmd|| > command_threshold`` -- the same MOVING envelope
    ``soft_landing`` uses.

    ``reference_force`` should be the per-wheel STATIC share at the payload
    CEILING, not at the nominal mass, so no env pays merely for standing up; a
    lighter env then gets extra headroom before the term bites, which is the
    conservative direction. FLAGGED, not fixed: the payload-invariant form would
    derive it per env from that env's randomized total mass.

    ``max_excess`` clamps the excess before squaring (wired through
    ``_clamp_unbounded_penalties``, not the term's own params).
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    excess = (force_mag - reference_force).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    penalty = torch.sum(torch.square(excess), dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    return (cmd_norm > command_threshold).float() * penalty


# =========================================================================== #
# One-shot CG task (2026-11-23).                                               #
#                                                                              #
# Part A: the terms of the 39-term recommended set that were not in the        #
# starter, ported from gallop_experiment (skate_rewards, common_fix_rewards,   #
# finetune10, cg_terms, gallop_terms). Formulas unchanged unless noted.        #
# Part B: new terms for the 11 behaviour requirements.                          #
# True-state geometry (CG, contact points, leg capsules) lives in cg_state.py. #
# =========================================================================== #
from . import cg_state as cgs  # noqa: E402

NEIGHBOR_PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3))  # FL-FR, RL-RR, FL-RL, FR-RR
# Joint indices (deploy order, interleaved per leg: hip, thigh, calf, wheel). Used instead of a default
# ``SceneEntityCfg(joint_names=...)`` argument: mjlab resolves only the SceneEntityCfgs passed in a term's
# params, so a default one silently covers ALL 16 joints (wheels included) -- a bug in v1's
# thigh_calf_hold (wheel angles grow without bound) found 2026-11-24.
HIP_IDS = [0, 4, 8, 12]
LEG_IDS = [j for j in range(16) if j % 4 != 3]
DIAGONALS = ((0, 3), (1, 2))  # FL+RR, FR+RL


# --------------------------------------------------------------------------- shared gates
def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return torch.clamp((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def speed_gate_scale(env: ManagerBasedRlEnv, command_name: str, gate_lo: float, gate_hi: float,
                     relax: float) -> torch.Tensor:
    """``1 - relax * ramp(|cmd_vx|; lo, hi)``: relaxes a penalty at high forward commands."""
    return 1.0 - relax * _ramp(env.command_manager.get_command(command_name)[:, 0].abs(), gate_lo, gate_hi)


def agility_scale(env: ManagerBasedRlEnv, command_name: str, relax: float, vy_ref: float = 0.4,
                  wz_ref: float = 2.0) -> torch.Tensor:
    """``1 - relax * min(|cmd_vy|/vy_ref + |cmd_wz|/wz_ref, 1)``: wheels cannot steer, so sideways and
    turning need steps; leg-motion penalties are relaxed under those commands."""
    if relax <= 0.0:
        return torch.ones(env.num_envs, device=env.device)
    cmd = env.command_manager.get_command(command_name)
    return 1.0 - relax * torch.clamp(cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0)


def _action_relax(env: ManagerBasedRlEnv, command_name: str, relax: float, ramp: tuple[float, float]) -> torch.Tensor:
    return 1.0 - relax * _ramp(env.command_manager.get_command(command_name)[:, 0], ramp[0], ramp[1])


def _segment_changed(env: ManagerBasedRlEnv, command_name: str, key: str) -> torch.Tensor:
    """True where the command term resampled since this caller last looked."""
    counter = env.command_manager.get_term(command_name).command_counter
    prev = getattr(env, key, None)
    changed = torch.ones_like(counter, dtype=torch.bool) if prev is None or prev.shape != counter.shape \
        else counter != prev
    setattr(env, key, counter.clone())
    return changed


def _heading_ref(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Heading each robot should have: segment-start heading + integrated commanded yaw rate."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    yaw = asset.data.heading_w
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_heading_ref", None)
    if st is None or st["ref"].shape[0] != env.num_envs:
        st = {"ref": yaw.clone(), "step": -1}
    if st["step"] != step:
        reset = _segment_changed(env, command_name, "_xt_heading_ref_counter") | (env.episode_length_buf <= 1)
        st = {"ref": torch.where(reset, yaw, st["ref"] + cmd[:, 2] * env.step_dt), "step": step}
        env._xt_heading_ref = st
    return st["ref"]


def _airborne(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    air = env.scene[sensor_name].data.current_air_time
    assert air is not None
    return air > 0.0


def _axle_pos_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle positions relative to the base, base frame. [B, 4, 3]"""
    d = env.scene[asset_cfg.name].data
    rel_w = d.site_pos_w[:, asset_cfg.site_ids] - d.root_link_pos_w.unsqueeze(1)
    return cgs.to_base(d.root_link_quat_w, rel_w)


def _axle_vel_rel_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle velocity relative to the base (rigid-body part removed), base frame. [B, 4, 3]"""
    d = env.scene[asset_cfg.name].data
    r_w = d.site_pos_w[:, asset_cfg.site_ids] - d.root_link_pos_w.unsqueeze(1)
    w = d.root_link_ang_vel_w.unsqueeze(1).expand_as(r_w)
    v_rel_w = d.site_lin_vel_w[:, asset_cfg.site_ids] - d.root_link_lin_vel_w.unsqueeze(1) - torch.cross(w, r_w, dim=-1)
    return cgs.to_base(d.root_link_quat_w, v_rel_w)


def _standing(env: ManagerBasedRlEnv, command_name: str, cmd_thr: float, settle_s: float) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    still = (cmd[:, :2].norm(dim=-1) < cmd_thr) & (cmd[:, 2].abs() < cmd_thr)
    return still | (env.episode_length_buf.float() * env.step_dt < settle_s)


def knee_clearance_m(env: ManagerBasedRlEnv, sensor_name: str, knee_offset: float) -> torch.Tensor:
    """Knee height above the highest ground cell under it, [B, 4] (FL FR RL RR), minus
    ``knee_offset`` (the knee geometry below the calf_link origin). Ray misses read as 1 m."""
    sensor = env.scene[sensor_name]
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    return torch.where(miss, torch.ones_like(h), h).min(dim=-1).values - knee_offset


def _stage_param(env: ManagerBasedRlEnv, key: str, default: float) -> float:
    st = getattr(env, "_xt_speed_stage", None)
    v = st.get(key) if st else None
    return default if v is None else float(v)


# --------------------------------------------------------------------------- A. tracking
def low_speed_linear(env: ManagerBasedRlEnv, command_name: str, scale: float = 1.0, min_cmd: float = 0.1,
                     max_cmd: float = 10.0, scale_k: float = 0.3, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """``clamp(1 - |e_xy| / width, 0, 1)`` for command speeds in (min_cmd, max_cmd],
    ``width = max(scale, scale_k |cmd|)``: every 0.1 m/s of shortfall costs the same (run 7 settled
    ~13 % slow where the exp kernels are flat)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    e = torch.norm(cmd - asset.data.root_link_lin_vel_b[:, :2], dim=1)
    c = torch.norm(cmd, dim=1)
    on = ((c > min_cmd) & (c <= max_cmd)).float()
    return torch.clamp(1.0 - e / torch.clamp(scale_k * c, min=scale), 0.0, 1.0) * on


def _yaw_gate(env, command_name: str, std: float, min_cmd: float = 0.1,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """``exp(-(wz_cmd - wz)^2 / std^2)`` while |wz_cmd| >= min_cmd, else 1 (std <= 0 turns it off).
    Gates the high-speed rewards so speed pays only while the commanded turn is tracked (6,000)."""
    if std <= 0.0:
        return torch.ones(env.num_envs, device=env.device)
    c = env.command_manager.get_command(command_name)[:, 2]
    wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    g = torch.exp(-torch.square((c - wz) / std))
    return torch.where(c.abs() >= min_cmd, g, torch.ones_like(g))


def speed_beyond_rolling(env: ManagerBasedRlEnv, command_name: str, v_roll: float = 3.2, yaw_std: float = 0.0,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Linear credit for each m/s above rolling speed, up to the command (no overspeed incentive):
    ``clamp((v_x - v_roll) / (cmd - v_roll), 0, 1)`` for commands above v_roll + 0.2."""
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    r = torch.clamp((vx - v_roll) / (cmd - v_roll).clamp(min=1e-3), 0.0, 1.0)
    r = r * _yaw_gate(env, command_name, yaw_std)
    return torch.where(cmd > v_roll + 0.2, r, torch.zeros_like(r))


def track_lin_vel_x_filtered(env: ManagerBasedRlEnv, command_name: str, alpha: float = 0.1, k: float = 0.4,
                             std_min: float = 0.2, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Forward tracking on a low-pass filtered speed ``v_f = (1 - a) v_f + a v`` (Cheng et al.,
    arXiv 2607.10815): a stride's surge and dip are not punished. ``exp(-(e/s)^2)``,
    ``s = max(k |cmd|, std_min)``."""
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_skate_vf", None)
    if st is None or st["v"].shape[0] != env.num_envs:
        st = {"step": -1, "v": vx.clone()}
    if st["step"] != step:
        st = {"step": step, "v": torch.where(env.episode_length_buf <= 1, vx, (1.0 - alpha) * st["v"] + alpha * vx)}
        env._xt_skate_vf = st
    cmd = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(-(((cmd - st["v"]) / torch.clamp(k * cmd.abs(), min=std_min)) ** 2))


def track_ang_vel_z_lin(env: ManagerBasedRlEnv, command_name: str, scale: float = 1.0,
                        asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """``clamp(1 - |cmd_wz - w_z| / scale, 0, 1)``: a constant slope at any yaw error."""
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = torch.abs(cmd - env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2])
    return torch.clamp(1.0 - err / scale, 0.0, 1.0)


def heading_hold_all(env: ManagerBasedRlEnv, command_name: str, lo: float = 0.1, hi: float = 0.5,
                     yaw_weight: float = 0.5, clip: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """``min(|wrap(heading - ref)|, clip) * ramp(max(|vx|, |vy|, yaw_weight |wz|); lo, hi)``; ref =
    segment-start heading + integrated commanded yaw rate. Drift at any speed costs. Negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = torch.remainder(asset.data.heading_w - _heading_ref(env, command_name, asset_cfg) + math.pi,
                          2.0 * math.pi) - math.pi
    m = torch.maximum(torch.maximum(cmd[:, 0].abs(), cmd[:, 1].abs()), yaw_weight * cmd[:, 2].abs())
    return torch.clamp(err.abs(), max=clip) * _ramp(m, lo, hi)


def _com_vel_xy_and_cmd_dir(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg):
    a = env.scene[asset_cfg.name]
    _, com_vel_w = cgs.whole_body_com_state(a)
    cmd = env.command_manager.get_command(command_name)
    yaw = a.data.heading_w
    c, s = torch.cos(yaw), torch.sin(yaw)
    cmd_w = torch.stack([c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]], dim=1)
    speed = cmd_w.norm(dim=1)
    d = cmd_w / speed.clamp(min=1e-6).unsqueeze(1)
    v = com_vel_w[:, :2]
    return (v * d).sum(dim=1), (v[:, 0] * d[:, 1] - v[:, 1] * d[:, 0]).abs(), speed


def com_forward_progress(env: ManagerBasedRlEnv, command_name: str, slack: float = 0.1, min_cmd: float = 0.5,
                         threshold: float = 0.1, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Whole-robot (payload included) COM velocity along the command / max(|cmd|, min_cmd), capped
    at (1 + slack)|cmd|: real progress, which a trunk surging ahead of its legs cannot fake."""
    v_par, _, speed = _com_vel_xy_and_cmd_dir(env, command_name, asset_cfg)
    r = torch.minimum(v_par.clamp(min=0.0), (1.0 + slack) * speed) / speed.clamp(min=min_cmd)
    return torch.where(speed > threshold, r, torch.zeros_like(r))


def com_off_direction(env: ManagerBasedRlEnv, command_name: str, threshold: float = 0.1,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """|whole-body COM velocity perpendicular to the command| (m/s). Negative weight."""
    _, v_perp, speed = _com_vel_xy_and_cmd_dir(env, command_name, asset_cfg)
    return torch.where(speed > threshold, v_perp, torch.zeros_like(v_perp))


# --------------------------------------------------------------------------- A. upright and posture
def lin_vel_z_speed_relaxed(env: ManagerBasedRlEnv, command_name: str = "twist", max_vel: float | None = 1.0,
                            relax: float = 0.6, ramp: tuple[float, float] = (4.0, 5.5),
                            asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """``lin_vel_z_l2`` eased x(1 - relax) above a ramp[1] command: a flight stride moves the body
    up and down."""
    g = _ramp(env.command_manager.get_command(command_name)[:, 0], ramp[0], ramp[1])
    return lin_vel_z_l2(env, asset_cfg=asset_cfg, max_vel=max_vel) * (1.0 - relax * g)


def ang_vel_xy_speed_scaled(env: ManagerBasedRlEnv, command_name: str, k: float = 3.0, lo: float = 2.0,
                            hi: float = 5.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Roll/pitch-rate penalty, x1 below lo and xk above hi m/s command: wobble at speed is what falls."""
    g = _ramp(env.command_manager.get_command(command_name)[:, 0].abs(), lo, hi)
    return ang_vel_xy_l2(env, asset_cfg=asset_cfg) * (1.0 + (k - 1.0) * g)


def lean_angle(vx: torch.Tensor, wz: torch.Tensor, k: float, max_rad: float) -> torch.Tensor:
    """Inward lean (rad, positive = left side down) for a lateral acceleration vx * wz."""
    return torch.clamp(torch.atan(k * vx * wz / cgs.G), -max_rad, max_rad)


def orientation_lean(env: ManagerBasedRlEnv, command_name: str = "base_pose", lean_k0: float = 0.6,
                     lean_k1: float = 0.9, k1_stage: int = 3, lean_max: float = 0.30,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Body attitude against the pose command with an inward lean added to the roll target (bank
    into turns: a level robot in a fast turn is the one that rolls over). Positive roll lifts the
    left side, so a left turn (v w > 0) targets ``roll = roll_cmd - lean``. Lean gain lean_k0, then
    lean_k1 from stage ``k1_stage`` (gallop ramped it over the first 1,000 iterations)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    k = lean_k1 if cgs.stage(env) >= k1_stage else lean_k0
    vx = asset.data.root_link_lin_vel_b[:, 0]
    wz = asset.data.root_link_ang_vel_b[:, 2]
    roll = cmd[:, 2] - lean_angle(vx, wz, k, lean_max)
    pitch = cmd[:, 1]
    g = asset.data.projected_gravity_b
    return torch.square(g[:, 0] - torch.sin(pitch)) + torch.square(g[:, 1] + torch.sin(roll) * torch.cos(pitch))


def bank_into_turn(env: ManagerBasedRlEnv, command_name: str = "twist", k: float = 1.0, max_rad: float = 0.25,
                   std: float = 0.05, a_full: float = 1.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Bank into turns (user + professor, 2026-11-25). Target roll = inward lean for the COMMANDED lateral
    acceleration a = vx_cmd * wz_cmd: clamp(atan(k a / g), +-max_rad); positive roll lifts the left side, so a
    left turn (a > 0) targets a negative roll. ``exp(-(roll - target)^2 / std^2)`` x clamp(|a| / a_full, 0, 1):
    pays only while a turn with real lateral acceleration is commanded. The old lean in ``orientation_lean`` was
    built from the MEASURED turn (no turn -> no bank asked) and weighed ~0.05/s: MuJoCo at 2,600 banked 2.5 deg in
    a 1.5 m/s^2 turn (full bank 8.9 deg) and leaned slightly outward on spot turns."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    a = cmd[:, 0] * cmd[:, 2]
    target = -lean_angle(cmd[:, 0], cmd[:, 2], k, max_rad)
    roll = torch.asin(torch.clamp(-asset.data.projected_gravity_b[:, 1], -1.0, 1.0))
    active = torch.clamp(a.abs() / a_full, 0.0, 1.0)
    return torch.exp(-torch.square(roll - target) / (std * std)) * active


def bank_error(env: ManagerBasedRlEnv, command_name: str = "twist", k: float = 1.0, max_rad: float = 0.30,
               tol: float = 0.035, wz_on: float = 0.1, wz_max: float = 2.0, cap: float = 9.0,
               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Penalty for not banking at the right angle in a commanded turn (user, 2026-11-25). Target roll =
    -clamp(atan(k v_cmd w_cmd / g), +-max_rad) from the COMMANDED forward speed and yaw rate (positive roll lifts the
    left side).
    ``min(((roll - target) / tol)^2, cap)`` while wz_on <= |w_cmd| <= wz_max, else 0. tol 2 deg."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    wz = cmd[:, 2]
    # COMMANDED speed (8,200): with the measured speed, running slower shrank the target and the penalty,
    # and top speed fell 4.73 -> 4.46 m/s in 200 its
    vx = cmd[:, 0]
    target = -lean_angle(vx, wz, k, max_rad)
    roll = torch.asin(torch.clamp(-asset.data.projected_gravity_b[:, 1], -1.0, 1.0))
    on = (wz.abs() >= wz_on) & (wz.abs() <= wz_max)
    return torch.clamp(torch.square((roll - target) / tol), max=cap) * on.float()


def wheel_stumble(env: ManagerBasedRlEnv, sensor_name: str, ratio: float = 3.0, min_force: float = 5.0) -> torch.Tensor:
    """Wheels driven into a vertical face (kerb; Rudin et al. 2022 'feet stumble', user 2026-11-25): number of wheels
    with horizontal contact force > ratio x vertical (and > min_force N). Rolling and skid friction stay below
    mu x F_z, so ratio 3 only fires on a wall or kerb face."""
    sensor: ContactSensor = env.scene[sensor_name]
    f = sensor.data.force
    fxy = torch.norm(f[..., :2], dim=-1)
    return ((fxy > ratio * f[..., 2].abs()) & (fxy > min_force)).float().sum(dim=-1)


def stumble_lift(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg, ratio: float = 2.0,
                 min_force: float = 5.0, hold_s: float = 0.3, v_ref: float = 0.6,
                 wheels: tuple[int, ...] = (0, 1), rear_scale: float = 0.5) -> torch.Tensor:
    """Lift reflex on a wheel hit (user 2026-11-25, 7,700): the policy is blind, so a 10 cm kerb is felt only when a
    wheel is driven into its face (horizontal contact force > ratio x vertical and > min_force N). For hold_s after
    such a hit, pays clamp(v_up / v_ref, 0, 1) per wheel, v_up = the axle's upward speed relative to the body
    (legs folding the wheel up onto the step). Front wheels full, the others x rear_scale (``wheels`` lists the
    full-weight ones; LEG_ORDER FL, FR, RL, RR). Summed over wheels."""
    sensor: ContactSensor = env.scene[sensor_name]
    f = sensor.data.force
    fxy = torch.norm(f[..., :2], dim=-1)
    hit = (fxy > ratio * f[..., 2].abs()) & (fxy > min_force)
    t = getattr(env, "_xt_stumble_t", None)
    step = int(env.common_step_counter)
    if t is None or t[1].shape != hit.shape:
        t = (-1, torch.zeros_like(fxy))
    if t[0] != step:
        tm = torch.where(hit, torch.full_like(fxy, hold_s), (t[1] - env.step_dt).clamp(min=0.0))
        tm = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(tm), tm)
        t = (step, tm)
        env._xt_stumble_t = t
    v_up = _axle_vel_rel_b(env, asset_cfg)[..., 2]
    w = torch.full_like(fxy, rear_scale)
    w[:, list(wheels)] = 1.0
    return (torch.clamp(v_up / v_ref, 0.0, 1.0) * (t[1] > 0).float() * w).sum(-1)


# --------------------------------------------------------------------------- kerb hits (constrained_test port)
_LEGS4 = ("FL", "FR", "RL", "RR")


def hit_state(env: ManagerBasedRlEnv, sensor_name: str = "wheels_edge_contact", force_min: float = 30.0,
              tilt_deg: float = 45.0, lift_window_s: float = 0.3, ride_hold_s: float = 0.6, h_target: float = 0.12,
              asset_cfg: SceneEntityCfg = _ROBOT) -> dict | None:
    """Shared kerb-hit state, computed once per step (ported from constrained_test run B, 2026-11-25).

    * strike [B, 4]: a wheel's strongest terrain contact pushes > force_min N along a normal tilted more than
      tilt_deg from vertical (a kerb face or box edge; rolling ground stays near vertical whatever the traction).
      Replaces the horizontal/vertical net-force ratio, which the ground support under the same wheel hides
      (constrained_test: that detector opened windows on 1.9 % of steps and its reflex earned ~0).
    * lift_active [B, 4]: lift_window_s after a strike on that wheel (one window per event); pose penalties are
      masked on that leg and ``kerb_lift`` pays the axle height gained since the strike / h_target.
    * ride_gate [B]: ride_hold_s after a strike on any wheel (``ride_attitude_rate``).
    None if the task has no edge sensor."""
    step = int(env.common_step_counter)
    c = getattr(env, "_xt_hit", None)
    if c is not None and c["step"] == step:
        return c
    try:
        sensor = env.scene[sensor_name]
    except KeyError:
        return None
    a = env.scene[asset_cfg.name]
    order = getattr(env, "_xt_hit_order", None)
    if order is None:
        names = list(getattr(sensor, "primary_names", [])) or [f"{l}_wheel_collision" for l in _LEGS4]
        order = [next(i for i, n in enumerate(names) if n.split("/")[-1].startswith(l)) for l in _LEGS4]
        env._xt_hit_order = order
        env._xt_hit_sites = [a.find_sites(f"{l}_axle")[0][0] for l in _LEGS4]
    d = sensor.data
    found = d.found.reshape(d.found.shape[0], -1)[:, order] > 0
    fn = d.force[:, order, 0]
    nz = d.normal[:, order, 2].abs()
    strike = found & (fn > force_min) & (nz < math.cos(math.radians(tilt_deg)))
    z = a.data.site_pos_w[:, env._xt_hit_sites, 2]
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
    if c is None or c["lift_t"].shape != strike.shape:
        zero = torch.zeros_like(z)
        c = {"lift_t": zero.clone(), "zref": z.clone(), "best": zero.clone(),
             "ride_t": torch.zeros(env.num_envs, device=env.device)}
    lift_t = torch.where(fresh, 0.0, c["lift_t"])
    trig = strike & (lift_t <= 0.0)
    zref = torch.where(trig, z, c["zref"])
    lift_t = torch.where(trig, torch.full_like(lift_t, lift_window_s), (lift_t - env.step_dt).clamp(min=0.0))
    active = lift_t > 0.0
    frac = ((z - zref) / h_target).clamp(0.0, 1.0) * active.float()
    best_prev = torch.where(trig | fresh, 0.0, c["best"])
    best = torch.maximum(best_prev, frac)
    ride_t = torch.where(fresh[:, 0], 0.0, c["ride_t"])
    ride_t = torch.where(strike.any(-1), torch.full_like(ride_t, ride_hold_s), (ride_t - env.step_dt).clamp(min=0.0))
    c = {"step": step, "strike": strike, "lift_t": lift_t, "lift_active": active, "zref": zref,
         "gain": best - best_prev, "best": best, "ride_t": ride_t, "ride_gate": ride_t > 0.0}
    env._xt_hit = c
    return c


def hit_keep(env: ManagerBasedRlEnv) -> torch.Tensor:
    """[B, 4] 0 on a leg inside its post-strike lift window, else 1: pose penalties leave the struck leg free."""
    h = hit_state(env)
    if h is None:
        return torch.ones(env.num_envs, 4, device=env.device)
    return 1.0 - h["lift_active"].float()


def kerb_lift(env: ManagerBasedRlEnv, command_name: str = "twist", min_cmd: float = 0.3,
              rear_scale: float = 0.5) -> torch.Tensor:
    """Leg-lift reflex after a kerb strike (constrained_test ``stumble_reflex`` with its detector replaced, 2026-11-25):
    pays the NEW best axle height gained since the strike (/ h_target 12 cm) per step / dt, so one event pays at most
    1 per wheel whatever its length (no farming by hovering). Front wheels full, rear x rear_scale, only while a
    forward command >= min_cmd is given (no seeking edges at rest)."""
    h = hit_state(env)
    if h is None:
        return torch.zeros(env.num_envs, device=env.device)
    w = torch.tensor([1.0, 1.0, rear_scale, rear_scale], device=env.device)
    on = (env.command_manager.get_command(command_name)[:, 0] >= min_cmd).float()
    return (h["gain"] * w).sum(-1) / env.step_dt * on


def ride_attitude_rate(env: ManagerBasedRlEnv, deadband: float = 0.8, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Ride quality after a kerb strike (constrained_test run B 'sky-hook' term, 2026-11-25): within 0.6 s of any wheel
    strike, sum over roll and pitch of relu(|rate| - deadband)^2. The 0.8 rad/s deadband sits above the stroking
    gait's 0.9-1.2 peaks only partly, so ungated it would charge the gait; gated it targets the pitch-over the
    MuJoCo kerb test shows (rear legs extend, nose down 0.04 -> 0.59 rad in 0.2 s at 8,200)."""
    h = hit_state(env)
    if h is None:
        return torch.zeros(env.num_envs, device=env.device)
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, :2]
    return torch.sum(torch.clamp(w.abs() - deadband, min=0.0) ** 2, dim=1) * h["ride_gate"].float()


def base_height_speed_gated(env: ManagerBasedRlEnv, command_name: str, relax: float = 0.7, lo: float = 1.0,
                            hi: float = 3.0, **params) -> torch.Tensor:
    """``base_height_command`` eased x(1 - relax) above lo..hi m/s command: the CG curves set the
    height at speed."""
    r = base_height_command(env, command_name=command_name, **params)
    return r * (1.0 - relax * _ramp(env.command_manager.get_command("twist")[:, 0].abs(), lo, hi))


def joint_deviation_speed_gated(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, command_name: str,
                                gate_lo: float, gate_hi: float, relax: float, agility_relax: float = 0.0,
                                vy_ref: float = 0.4, wz_ref: float = 2.0) -> torch.Tensor:
    """``joint_deviation_l1`` relaxed at high forward commands and under sideways / turn commands."""
    return (joint_deviation_l1(env, asset_cfg=asset_cfg) * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)
            * agility_scale(env, command_name, agility_relax, vy_ref, wz_ref))


def thigh_calf_hold(env: ManagerBasedRlEnv, command_name: str = "twist", cmd_thr: float = 0.15,
                    settle_s: float = 0.4, std: float = 0.08, clip: float = 4.0,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum over hip + thigh + calf (hips added after the 2026-11-24 review: "keep the hip-side joint
    at 0") of ``min(((q - q0) / std)^2, clip)`` while standing (or in the first
    settle_s of the episode): the calibrated stance holds with 10 kg on top. Negative weight."""
    a = env.scene[asset_cfg.name]
    dq = a.data.joint_pos[:, LEG_IDS] - a.data.default_joint_pos[:, LEG_IDS]
    per = ((dq / std) ** 2).clamp(max=clip)
    # professor 2026-11-25: once the hips are freed (CG outside 8 cm, push, vy, turn) only theta/2 binds them
    hip_cols = [LEG_IDS.index(h) for h in HIP_IDS]
    per[:, hip_cols] = per[:, hip_cols] * (1.0 - hip_need(env, command_name)).unsqueeze(-1)
    return per.sum(-1) * _standing(env, command_name, cmd_thr, settle_s).float()


# --------------------------------------------------------------------------- A. smoothness and energy
def action_rate_speed_relaxed(env: ManagerBasedRlEnv, action_term_names, command_name: str, relax: float,
                              ramp: tuple[float, float]) -> torch.Tensor:
    """``action_rate_l2_term`` eased above ramp[0] forward command: a fast stroke needs fast targets."""
    return action_rate_l2_term(env, action_term_names) * _action_relax(env, command_name, relax, ramp)


def smoothness_speed_relaxed(env: ManagerBasedRlEnv, action_term_names, command_name: str, relax: float,
                             ramp: tuple[float, float]) -> torch.Tensor:
    """``smoothness_term`` eased above ramp[0] forward command."""
    return smoothness_term(env, action_term_names) * _action_relax(env, command_name, relax, ramp)


def cost_of_transport_phased(env: ManagerBasedRlEnv, command_name: str = "twist", v_floor: float = 0.5,
                             clip: float = 3.0, cmd_ramp: tuple[float, float] = (3.5, 4.5), dip: float = 1.0,
                             copper_k: float = 0.02, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """CoT = P / (m g max(|v_xy|, v_floor)), clipped. xTerra measures CoT from BATTERY power, so
    P = sum_j (|tau_j qdot_j| + copper_k tau_j^2): mechanical power plus a copper-loss estimate
    (a joint holding torque without moving still drains the battery). copper_k (W / (N m)^2) is an
    assumption until the dyno data gives R / Kt^2. m is the TRUE total mass with this env's payload.
    Review 2026-11-24 ("cut unnecessary power use at high speed"): full price at every speed by
    default (dip = 1); a dip < 1 would cheapen CoT above cmd_ramp."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator
    power = torch.sum(torch.abs(tau * asset.data.joint_vel) + copper_k * tau * tau, dim=1)
    speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1).clamp(min=v_floor)
    cot = torch.clamp(power / (cgs.cg_state(env)["mass"] * cgs.G * speed), max=clip)
    t = _ramp(env.command_manager.get_command(command_name)[:, 0].abs(), cmd_ramp[0], cmd_ramp[1])
    return cot * (1.0 - (1.0 - dip) * t)


# --------------------------------------------------------------------------- A. wheels and gait
def wheel_air_dwell_speed_gated(env: ManagerBasedRlEnv, sensor_name: str, command_name: str, gate_lo: float,
                                gate_hi: float, relax: float, **kwargs) -> torch.Tensor:
    """``wheel_air_dwell`` relaxed at high forward commands (strides need air time)."""
    base = wheel_air_dwell(env, sensor_name=sensor_name, command_name=command_name, **kwargs)
    return base * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)


def wheel_touchdown_rate_agility(env: ManagerBasedRlEnv, sensor_name: str, command_name: str, gate_lo: float,
                                 gate_hi: float, relax: float, agility_relax: float = 0.0, vy_ref: float = 0.4,
                                 wz_ref: float = 2.0) -> torch.Tensor:
    """``wheel_touchdown_rate`` relaxed at high forward commands and under sideways / turn commands."""
    return (wheel_touchdown_rate(env, sensor_name) * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)
            * agility_scale(env, command_name, agility_relax, vy_ref, wz_ref))


def neighbor_swing(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Requirement 11 (anti-gallop / bound / pace): number of NEIGHBOURING pairs (front, rear, left,
    right) airborne together while at least one wheel is still down (0..4). Diagonal pairs are free
    (the trot). All four up (flight) is priced by ``support_count`` instead."""
    air = _airborne(env, sensor_name).float()
    partial = (air.sum(-1) < 4.0).float()
    return sum(air[:, i] * air[:, j] for i, j in NEIGHBOR_PAIRS) * partial


def coordinated_stroke(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg, command_name: str,
                       v_max: float = 3.5, sigma_z: float = 0.8, cmd_ramp: tuple[float, float] = (3.4, 4.0),
                       body_ramp: tuple[float, float] = (3.2, 3.8), first_stage: int = 3,
                       yaw_std: float = 0.0) -> torch.Tensor:
    """Mean over the 4 legs of a flat rearward hub sweep on grounded wheels past rolling speed:
    ``clamp(-v_x, 0, v_max)/v_max * exp(-(v_z/sigma_z)^2)`` with v the joint-made axle velocity
    relative to the body. Above ~40 rad/s the wheel has no torque left; sweeping the hub back lets
    the body outrun the wheel. On from stage ``first_stage``."""
    v = _axle_vel_rel_b(env, asset_cfg)
    push = torch.clamp(-v[..., 0], 0.0, v_max) / v_max
    flat = torch.exp(-((v[..., 2] / sigma_z) ** 2))
    per = (push * flat * (~_airborne(env, sensor_name)).float()).mean(dim=1)
    c = env.command_manager.get_command(command_name)[:, 0]
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    return (per * _ramp(c, *cmd_ramp) * _ramp(vx, *body_ramp) * cgs.stage_on(env, first_stage)
            * _yaw_gate(env, command_name, yaw_std))


def stride_air_time(env: ManagerBasedRlEnv, sensor_name: str, command_name: str, threshold_s: float = 0.10,
                    max_s: float = 0.30, gate_lo: float = 3.0, gate_hi: float = 3.6,
                    body_ramp: tuple[float, float] = (3.2, 3.6), first_stage: int = 3,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Feet air time (Rudin et al. 2022): at each touchdown ``clamp(t_air - threshold, 0, max_s)``,
    / dt, ramped in on the forward command AND on the measured body speed (review 2026-11-24: no
    heavy leg use when rolling can do the job, i.e. below the ~3.4 m/s rolling limit)."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    pay = torch.clamp(sensor.data.last_air_time - threshold_s, min=0.0, max=max_s)
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    on = _ramp(env.command_manager.get_command(command_name)[:, 0].abs(), gate_lo, gate_hi) * _ramp(vx, *body_ramp)
    return (first * pay).sum(dim=1) / env.step_dt * on * cgs.stage_on(env, first_stage)


def stance_width(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, near_m: float = 0.22, far_m: float = 0.55,
                 band_m: float = 0.05, command_name: str = "twist", agility_relax: float = 0.0,
                 vy_ref: float = 0.4, wz_ref: float = 2.0) -> torch.Tensor:
    """Front and rear wheel-pair width (left minus right axle y, base frame; stance 0.395 m):
    ``clamp((near - w)/band, 0, 1) + clamp((w - far)/band, 0, 1)`` per pair (run 3 rolled over when
    the legs closed in)."""
    p = _axle_pos_b(env, asset_cfg)
    w = torch.stack((p[:, 0, 1] - p[:, 1, 1], p[:, 2, 1] - p[:, 3, 1]), dim=1)
    # too wide is free whenever the hips are freed (hip_need: CG outside 8 cm, push, vy, turn; 2026-11-25);
    # too narrow (rollover) always counts
    wide = torch.clamp((w - far_m) / band_m, 0.0, 1.0) * (1.0 - hip_need(env, command_name)).unsqueeze(-1)
    pen = (torch.clamp((near_m - w) / band_m, 0.0, 1.0) + wide).sum(dim=1)
    # turns and sidesteps (2026-11-24): skid-steering drags the wheels, relaxed by agility_relax
    return pen * agility_scale(env, command_name, agility_relax, vy_ref, wz_ref)


# --------------------------------------------------------------------------- A. safety limits
def knee_clearance(env: ManagerBasedRlEnv, sensor_name: str = "knee_terrain", radius: float = 0.12,
                   knee_offset: float = 0.03) -> torch.Tensor:
    """Sum over knees of ``(clamp(radius - c, 0, radius) / radius)^2``: 0 while every knee is
    ``radius`` above the ground under it, 1 per knee touching (inflation radius)."""
    c = knee_clearance_m(env, sensor_name, knee_offset)
    return ((torch.clamp(radius - c, 0.0, radius) / radius) ** 2).sum(dim=1)


def joint_stop_proximity(env: ManagerBasedRlEnv, margin: float = 0.1, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum over joints of ``relu(margin - distance to the nearer hard stop)`` (rad)."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    lim = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    return torch.clamp(margin - torch.minimum(q - lim[..., 0], lim[..., 1] - q), min=0.0).sum(dim=1)


def joint_speed_over_no_load(env: ManagerBasedRlEnv, no_load_speed: float, frac: float = 0.9,
                             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum over joints of ``relu(|dq| / no_load_speed - frac)``: near its zero-torque speed a motor
    has no drive torque and the ground is dragging the joint (knee: 12.15 rad/s on the measured curve)."""
    dq = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids].abs()
    return torch.clamp(dq / no_load_speed - frac, min=0.0).sum(dim=1)


def hip_excess(env: ManagerBasedRlEnv, limit: float = 0.419, width: float = 0.1,
               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Actual hip abduction beyond +-limit (the action clip only limits the target):
    sum over hips of ``clamp((|q| - limit) / width, 0, 2)^2``."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, [0, 4, 8, 12]].abs()
    return (((q - limit) / width).clamp(0.0, 2.0) ** 2).sum(-1)


def wheel_hip_dx(env: ManagerBasedRlEnv) -> torch.Tensor:
    """(B, 4) wheel-centre x minus hip-pitch joint x in the base frame, FL FR RL RR."""
    s = cgs.cg_state(env)
    return s["w_b"][..., 0] - s["t_b"][..., 0]


def wheel_fore_aft_range(env: ManagerBasedRlEnv, front: tuple[float, float] = (-0.06, 0.15),
                         rear: tuple[float, float] = (-0.20, 0.04), width: float = 0.05,
                         clip: float = 4.0, early_scale: float = 0.25, full_stage: int = 3,
                         command_name: str = "twist", agility_relax: float = 0.0, vy_ref: float = 0.4,
                         wz_ref: float = 2.0) -> torch.Tensor:
    """Requirement 10 + review 2026-11-24 ("wheels behind the hips", "front wheels at or below the
    CG" are deployability fails): sum over wheels of ``min((distance outside [lo, hi] / width)^2, clip)``
    on wheel x - hip x (stance: front +0.006, rear -0.084). x ``early_scale`` before stage
    ``full_stage`` (on gallop -0.25 kept speed and -1.0 cost it; placement now outranks speed)."""
    dx = wheel_hip_dx(env)
    lo = torch.tensor([front[0], front[0], rear[0], rear[0]], device=env.device)
    hi = torch.tensor([front[1], front[1], rear[1], rear[1]], device=env.device)
    out = (lo - dx).clamp(min=0.0) + (dx - hi).clamp(min=0.0)
    scale = 1.0 if cgs.stage(env) >= full_stage else early_scale
    # turns and sidesteps (2026-11-24): skid forces swing the wheels fore / aft while the legs brace
    return (((out / width) ** 2).clamp(max=clip) * hit_keep(env)).sum(-1) * scale * agility_scale(env, command_name, agility_relax,
                                                                                vy_ref, wz_ref)


# --------------------------------------------------------------------------- A. CG terms
def cg_band_violation(env: ManagerBasedRlEnv) -> torch.Tensor:
    """CG above the safe curve: 0 at h_safe(v), 1 at h_limit(v), quadratic beyond (cap 9). The
    LOWER side is the hard term ``cg_below_band``."""
    s = cgs.cg_state(env)
    return ((s["h"] - s["h_safe"]) / (s["h_limit"] - s["h_safe"] + 0.01)).clamp(0.0, 3.0) ** 2


def tip_margin_lateral(env: ManagerBasedRlEnv, start: float = 0.5) -> torch.Tensor:
    """Rollover ratio r_lat = |a_c| h / (g d_out) (1 = outer wheels lifting):
    ``clamp((r_lat - start) / (1 - start), 0, 2)^2``."""
    return ((cgs.cg_state(env)["r_lat"] - start) / (1.0 - start)).clamp(0.0, 2.0) ** 2


def friction_use(env: ManagerBasedRlEnv, start: float = 0.8) -> torch.Tensor:
    """Sum over grounded wheels of ``clamp((u - start) / (1 - start), 0, 1)``, u = |F_t| / (mu F_n + 1):
    a wheel above 80 % of its grip is about to slip."""
    s = cgs.cg_state(env)
    return (((s["fuse"] - start) / (1.0 - start)).clamp(0.0, 1.0) * s["found"].float()).sum(-1)


# --------------------------------------------------------------------------- B. requirement terms
def front_rear_load_share(env: ManagerBasedRlEnv, command_name: str = "twist", target: float = 0.40,
                          width: float = 0.10, tau_s: float = 0.5, min_power_w: float = 20.0,
                          asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Requirement 1: front legs stabilise, rear legs drive. s = EMA(P_front) / EMA(P_front + P_rear)
    with P = sum |tau qdot| over hip, thigh, calf (wheels excluded; EMA time constant tau_s).
    ``clamp((s - target) / width, 0, 2)^2`` while moving and the legs do real work. Negative weight."""
    a = env.scene[asset_cfg.name]
    p = (a.data.qfrc_actuator * a.data.joint_vel).abs()
    legs = p.reshape(-1, 4, 4)[..., :3].sum(-1)  # (B, 4) FL FR RL RR, joints interleaved per leg
    now = torch.stack([legs[:, :2].sum(-1), legs[:, 2:].sum(-1)], -1)
    step = int(env.common_step_counter)
    st = getattr(env, "_xt_load_share", None)
    if st is None or st["p"].shape[0] != env.num_envs:
        st = {"p": now.clone(), "step": -1}
    if st["step"] != step:
        k = env.step_dt / tau_s
        st = {"p": torch.where((env.episode_length_buf <= 1).unsqueeze(-1), now, (1 - k) * st["p"] + k * now),
              "step": step}
        env._xt_load_share = st
    tot = st["p"].sum(-1)
    s = st["p"][:, 0] / tot.clamp(min=1e-3)
    env._xt_front_share = s
    cmd = env.command_manager.get_command(command_name)
    moving = ((cmd[:, :2].norm(dim=-1) > 0.3) & (tot > min_power_w)).float()
    return ((s - target) / width).clamp(0.0, 2.0) ** 2 * moving


def front_thigh_above_parallel(env: ManagerBasedRlEnv, start_m: float = -0.02, width: float = 0.05) -> torch.Tensor:
    """Requirement 2: a front thigh may at most reach parallel to the body, never above it.
    Geometric (sign-proof): knee height above the hip-pitch joint in the base frame, dz.
    ``clamp((dz - start_m) / width, 0, 2)^2`` per front leg (stance dz = -0.20 m). Penalised, not clipped."""
    dz = cgs.cg_state(env)["knee_dz"][:, :2]
    return ((((dz - start_m) / width).clamp(0.0, 2.0) ** 2) * hit_keep(env)[:, :2]).sum(-1)  # struck leg free


def cg_below_band(env: ManagerBasedRlEnv, command_name: str = "twist", width: float = 0.02,
                  max_drop: float = 0.05) -> torch.Tensor:
    """Requirement 3 (hard lower curve): ``clamp((floor - h) / width, 0, 3)^2`` with
    floor = max(h_lo(v), h0 - max_drop): the CG limit curve (recalibrated in training, never below
    its initial value) and, after the 2026-11-24 review ("the robot should be near its stance
    position"), at most ``max_drop`` below this env's default-stance CG height h0. Applies while a
    motion is commanded; standing still, the organisers' crouch command (base_pose) may lower the
    body, and only the absolute floor ``cg_below_half_stance`` holds."""
    s = cgs.cg_state(env)
    cmd = env.command_manager.get_command(command_name)
    moving = ((cmd[:, :2].norm(dim=-1) > 0.3) | (cmd[:, 2].abs() > 0.3)).float()
    floor = torch.maximum(s["h_lo"], 2.0 * s["h_min"] - max_drop)
    return ((floor - s["h"]) / width).clamp(0.0, 3.0) ** 2 * moving


def cg_below_half_stance(env: ManagerBasedRlEnv, width: float = 0.02) -> torch.Tensor:
    """Requirement 3 (absolute floor, penalised, NOT terminated): while the CG is below h_min = h0/2
    (h0 = default-stance CG height with this env's payload): ``1 + clamp((h_min - h) / width, 0, 3)^2``."""
    s = cgs.cg_state(env)
    below = (s["h"] < s["h_min"]).float()
    return below * (1.0 + ((s["h_min"] - s["h"]) / width).clamp(0.0, 3.0) ** 2)


def knee_height(env: ManagerBasedRlEnv, command_name: str = "twist", pose_command_name: str = "base_pose",
                sensor_name: str = "knee_terrain", floor_roll: tuple[float, float] = (0.21, 0.25),
                floor_stroke: tuple[float, float] = (0.17, 0.21), ramp: tuple[float, float] = (2.5, 3.4),
                crouch_gain: float = 0.5, width: float = 0.04, turn_drop: float = 0.0, vy_ref: float = 0.4,
                wz_ref: float = 2.0) -> torch.Tensor:
    """Requirement 4 + review 2026-11-24 ("rear wheels or knees about to touch the ground"): KNEE
    HEIGHT (knee joint above the ground under it, ray cast), not the knee angle, so banking into a
    turn is not penalised. Floors (front, rear) = (0.21, 0.25) m while rolling (stance 0.241 / 0.279 m:
    the rest and rolling stance pay nothing), easing to (0.17, 0.21) m at stroking commands, and
    lowered by ``crouch_gain`` x a commanded crouch (the knee drops about half as much as the base).
    ``clamp((floor - h_knee) / width, 0, 2)^2`` summed over the four knees."""
    h = knee_clearance_m(env, sensor_name, 0.0)
    g = _ramp(env.command_manager.get_command(command_name)[:, 0].abs(), ramp[0], ramp[1]).unsqueeze(-1)
    crouch = env.command_manager.get_command(pose_command_name)[:, 0].clamp(max=0.0).unsqueeze(-1)
    roll = torch.tensor([floor_roll[0], floor_roll[0], floor_roll[1], floor_roll[1]], device=env.device)
    stroke = torch.tensor([floor_stroke[0], floor_stroke[0], floor_stroke[1], floor_stroke[1]], device=env.device)
    # turns and sidesteps (2026-11-24): the floor drops by up to turn_drop while the legs brace a skid turn
    turn = (1.0 - agility_scale(env, command_name, 1.0, vy_ref, wz_ref)).unsqueeze(-1)
    floor = roll + (stroke - roll) * g + crouch_gain * crouch - turn_drop * turn
    return ((((floor - h) / width).clamp(0.0, 2.0) ** 2) * hit_keep(env)).sum(-1)  # struck leg free (2026-11-25)


def support_margin_penalty(env: ManagerBasedRlEnv, command_name: str = "twist", safe_moving: float = 0.05,
                           safe_standing: float = 0.08, triangle_scale: float = 0.5) -> torch.Tensor:
    """Requirement 9: the gravity projection of the CG inside the quad of the four wheel contact
    points with a margin: ``clamp((m_safe - m) / m_safe, 0, 3)^2`` (m = signed distance, + inside).
    With exactly three wheels down, the same on their triangle, x triangle_scale."""
    from xterra_loco.mjlab.rl.cg_physics import triangle_margin

    s = cgs.cg_state(env)
    safe = torch.where(_standing(env, command_name, 0.15, 0.0), torch.full_like(s["h"], safe_standing),
                       torch.full_like(s["h"], safe_moving))
    pen = ((safe - s["support"]) / safe).clamp(0.0, 3.0) ** 2
    three = s["found"].sum(-1) == 3
    # computed for every env and masked (no bool(three.any()) host sync each step)
    lifted = (~s["found"]).float().argmax(-1)
    m3 = triangle_margin(s["c_b"][..., :2], s["cg_proj"][:, :2], lifted)
    tri = triangle_scale * ((safe - m3) / safe).clamp(0.0, 3.0) ** 2
    return pen + torch.where(three, tri, torch.zeros_like(tri))


def self_collision_count(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Number of overlapping capsule pairs (legs, wheels, trunk; scored by the PS). The robot geoms
    have conaffinity 0 in dhav1w_constants, so legs pass through each other in this simulator and
    geometry is the only way to see a self-collision."""
    return (cgs.cg_state(env)["self_gap"] < 0.0).float().sum(-1)


def self_collision_barrier(env: ManagerBasedRlEnv, inflation: float = 0.04) -> torch.Tensor:
    """Requirement 8: inflation radius. Sum over capsule pairs of
    ``clamp((inflation - gap) / inflation, 0, 2)^2`` (gap = surface distance): an early, smooth
    warning before contact."""
    gap = cgs.cg_state(env)["self_gap"]
    return (((inflation - gap) / inflation).clamp(0.0, 2.0) ** 2).sum(-1)


def wheel_min_distance(env: ManagerBasedRlEnv, d_min: float = 0.26, width: float = 0.04) -> torch.Tensor:
    """Requirement 10: wheels never touch. Sum over the six wheel-centre pairs of
    ``clamp((d_min - d) / width, 0, 2)^2`` (d_min = 2 r + 9 cm)."""
    d = cgs.cg_state(env)["wheel_pair_d"]
    return (((d_min - d) / width).clamp(0.0, 2.0) ** 2).sum(-1)


def support_count(env: ManagerBasedRlEnv, sensor_name: str, flight_cost: float = 2.0) -> torch.Tensor:
    """Requirement 11 (trot) + review 2026-11-24 (flight banned, user decision): never fewer than two
    wheels on the ground. ``[3 airborne] + flight_cost * [4 airborne]``."""
    n_air = _airborne(env, sensor_name).float().sum(-1)
    return (n_air == 3).float() + flight_cost * (n_air == 4).float()


def diagonal_alternation(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = "twist",
                         ramp: tuple[float, float] = (3.0, 3.5), first_stage: int = 3,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Requirement 11 (trot rhythm): at each lift-off of a full diagonal pair (FL+RR or FR+RL),
    1/dt if it is the OPPOSITE diagonal from the previous pair lift-off. Phase-free (no clock).
    Ramped in on the forward command, and on for sideways / turn commands."""
    air = _airborne(env, sensor_name)
    pair = torch.stack([air[:, i] & air[:, j] for i, j in DIAGONALS], -1)  # (B, 2)
    st = getattr(env, "_xt_diag", None)
    if st is None or st["prev"].shape[0] != env.num_envs:
        st = {"prev": pair.clone(), "last": torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)}
    if "t_last" not in st or st["t_last"].shape[0] != env.num_envs:
        st["t_last"] = torch.full((env.num_envs,), -1e3, device=env.device)
    now = env.episode_length_buf.float() * env.step_dt
    reset = env.episode_length_buf <= 1
    lift = pair & ~st["prev"]
    which = torch.where(lift[:, 0], 0, torch.where(lift[:, 1], 1, -1))
    pay = ((which >= 0) & (st["last"] >= 0) & (which != st["last"]) & ~reset
           & (now - st["t_last"] >= min_period_s)).float()
    st["t_last"] = torch.where(reset, torch.full_like(now, -1e3), torch.where(which >= 0, now, st["t_last"]))
    st["last"] = torch.where(reset, torch.full_like(st["last"], -1), torch.where(which >= 0, which, st["last"]))
    st["prev"] = pair.clone()
    env._xt_diag = st
    # forward strides only where rolling runs out (measured speed, review 2026-11-24); steps for
    # sideways / turn commands at any speed
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0].abs()
    gate = torch.maximum(_ramp(vx, *ramp), 1.0 - agility_scale(env, command_name, 1.0))
    return pay / env.step_dt * gate * cgs.stage_on(env, first_stage)


def swing_clearance(env: ManagerBasedRlEnv, contact_sensor: str = "wheels_ground_contact",
                    terrain_sensor: str = "foot_terrain_patch", target: float = 0.06, first_stage: int = 3) -> torch.Tensor:
    """Requirement 11 / obstacles: for each airborne wheel, ``clamp(clearance / target, 0, 1)`` with
    the wheel bottom's height above the highest ground cell under its axle. Never penalises a wheel
    that is down; pays only for lifting cleanly (10 cm obstacles)."""
    sensor = env.scene[terrain_sensor]
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    clear = torch.where(miss, torch.full_like(h, 1.0), h).min(dim=-1).values - cgs.WHEEL_R
    air = _airborne(env, contact_sensor).float()
    return (torch.clamp(clear / target, 0.0, 1.0) * air).sum(-1) * cgs.stage_on(env, first_stage)



# --------------------------------------------------------------------------- C. xTerra review (2026-11-24)
def front_support(env: ManagerBasedRlEnv, min_m: float = 0.15, width: float = 0.05) -> torch.Tensor:
    """"Keep wheels under the front of the body": the CG's horizontal distance behind the line
    through the two front contact points (base frame) must stay above ``min_m`` (stance ~0.27 m).
    ``clamp((min_m - d_front) / width, 0, 3)^2``."""
    s = cgs.cg_state(env)
    d_front = 0.5 * (s["c_b"][:, 0, 0] + s["c_b"][:, 1, 0]) - s["cg_proj"][:, 0]
    return ((min_m - d_front) / width).clamp(0.0, 3.0) ** 2


def cg_above_stance(env: ManagerBasedRlEnv, command_name: str = "twist", max_rise: float = 0.04,
                    width: float = 0.03) -> torch.Tensor:
    """"Base too high" + "large unnecessary height changes": CG more than ``max_rise`` above this
    env's default-stance CG height h0 (payload included) while a motion is commanded:
    ``clamp((h - h0 - max_rise) / width, 0, 3)^2``. The absolute upper curve stays in
    ``cg_band_violation``."""
    s = cgs.cg_state(env)
    cmd = env.command_manager.get_command(command_name)
    moving = ((cmd[:, :2].norm(dim=-1) > 0.3) | (cmd[:, 2].abs() > 0.3)).float()
    return ((s["h"] - 2.0 * s["h_min"] - max_rise) / width).clamp(0.0, 3.0) ** 2 * moving


def joint_acc_legs(env: ManagerBasedRlEnv, max_acc: float = 500.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """"Joint motion should be smooth, not constantly accelerating and decelerating": sum over the
    12 leg joints of clamp(qddot, +-max_acc)^2 (rad/s^2; the clamp bounds impact spikes)."""
    acc = env.scene[asset_cfg.name].data.joint_acc[:, LEG_IDS]
    return torch.clamp(acc, -max_acc, max_acc).square().sum(-1)


def base_acceleration(env: ManagerBasedRlEnv, max_lin: float = 20.0, max_ang: float = 50.0, w_ang: float = 0.02,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """"A costly payload needs gentle body motion": |a_xy|^2 (horizontal base acceleration, EMA of
    the finite difference, m/s^2) + w_ang |roll/pitch angular acceleration|^2 (rad/s^2), clamped."""
    s = cgs.cg_state(env)
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, :2]
    prev = getattr(env, "_xt_prev_wxy", None)
    step = int(env.common_step_counter)
    st = getattr(env, "_xt_ang_acc", None)
    if prev is None or prev.shape != w.shape:
        prev = w.clone()
    if st is None or st[0] != step:
        aw = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(w), (w - prev) / env.step_dt)
        aw = torch.nan_to_num(aw, nan=0.0).clamp(-max_ang, max_ang)
        env._xt_ang_acc = (step, aw)
        env._xt_prev_wxy = torch.nan_to_num(w, nan=0.0).clone()
    aw = env._xt_ang_acc[1]
    lin = env._xt_cg_acc.clamp(-max_lin, max_lin).square().sum(-1)
    return lin + w_ang * aw.square().sum(-1)


def tip_margin_longitudinal(env: ManagerBasedRlEnv, start: float = 0.5) -> torch.Tensor:
    """Nose-dive / wheelie ratio r_lon = |a_x| h / (g d_front|rear) (1 = tipping over the front or
    rear axle): ``clamp((r_lon - start) / (1 - start), 0, 2)^2`` ("avoid nosedive at high
    acceleration: if an obstacle appears, the front hits the ground")."""
    return ((cgs.cg_state(env)["r_lon"] - start) / (1.0 - start)).clamp(0.0, 2.0) ** 2


def torque_use(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Applied torque as a fraction of what the leg motor can give at its current speed, [B, 12]:
    xTerra's measured torque-speed curve (driving and braking alike; ``measured_actuator.py``).
    1.0 = on the curve."""
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
    from xterra_loco.mjlab.assets.dhav1w.measured_actuator import measured_torque_limit

    a = env.scene[asset_cfg.name]
    ids = [j for j in range(16) if j % 4 != 3]
    tau = a.data.qfrc_actuator[:, ids]
    dq = a.data.joint_vel[:, ids]
    calf = torch.tensor([j % 3 == 2 for j in range(12)], device=env.device)
    sat = torch.where(calf, torch.full_like(dq[0], dc.EFFORT_KNEE), torch.full_like(dq[0], dc.EFFORT_HIP))
    vnl = torch.where(calf, torch.full_like(dq[0], dc.KNEE_NO_LOAD_SPEED), torch.full_like(dq[0], dc.HIP_NO_LOAD_SPEED))
    avail = measured_torque_limit(dq, sat, vnl)
    return torch.where(avail > 1e-3, tau.abs() / avail.clamp(min=1e-3), torch.ones_like(tau) * (tau.abs() > 1e-3))


def actuator_saturation(env: ManagerBasedRlEnv, start: float = 0.8) -> torch.Tensor:
    """"Motors are derated: do not rely on peak torque" (KAIST Hound, arXiv 2312.17507): sum over the
    12 leg joints of ``clamp((use - start) / (1 - start), 0, 1)``; work moves to joints with
    headroom (the rear thighs)."""
    return torch.clamp((torque_use(env) - start) / max(1.0 - start, 1e-6), 0.0, 1.0).sum(dim=1)


def command_change_smoothness(env: ManagerBasedRlEnv, action_term_names, command_name: str = "twist",
                              window_s: float = 0.5) -> torch.Tensor:
    """"No sudden, unexpected motion as soon as a command is given": the leg action rate again, but
    only in the first ``window_s`` after a new command segment (and after an episode start)."""
    changed = _segment_changed(env, command_name, "_xt_cmd_change_counter") | (env.episode_length_buf <= 1)
    t = getattr(env, "_xt_cmd_change_t", None)
    step = int(env.common_step_counter)
    if t is None or t[1].shape[0] != env.num_envs:
        t = (-1, torch.full((env.num_envs,), 1e3, device=env.device))
    if t[0] != step:
        t = (step, torch.where(changed, torch.zeros_like(t[1]), t[1] + env.step_dt))
        env._xt_cmd_change_t = t
    return action_rate_l2_term(env, action_term_names) * (t[1] < window_s).float()


# =========================================================================== #
# D. One-shot v2 (professor's changes, 2026-11-24): docs/ONE_SHOT_V2_PLAN.md  #
# =========================================================================== #
def leg_need(env: ManagerBasedRlEnv, command_name: str = "twist", roll_ramp: tuple[float, float] = (3.0, 3.4),
             vy_ref: float = 0.3, wz_ref: float = 1.0, stall_frac: float = 0.3, step_m: float = 0.06, stall_budget_s: float = 2.0,
             terrain_sensor: str = "foot_terrain_patch", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """[0, 1] per env: how much the legs are needed (diagonal stepping on), max of
    * speed past rolling: ramp(measured v_x; 3.0, 3.4) m/s;
    * sideways / turn command: |vy| / vy_ref + |wz| / wz_ref (the wheels cannot steer);
    * a stall at an obstacle: a moving command (> 0.3 m/s), progress along it < stall_frac x the command,
      AND a step of at least step_m in the ground under some wheel's +-10 cm patch (a kerb edge). Without
      the obstacle check, standing still on flat ground unlocked ``diagonal_gait`` (v2 run 1, 2026-11-24:
      the policy stepped in place instead of driving). A stall counts for at most stall_budget_s; the
      budget refills once the robot makes progress again, so standing still never pays for long.
    Cached once per step."""
    step = int(env.common_step_counter)
    c = getattr(env, "_xt_leg_need", None)
    if c is not None and c[0] == step:
        return c[1]
    cmd = env.command_manager.get_command(command_name)
    v = env.scene[asset_cfg.name].data.root_link_lin_vel_b
    speed = _ramp(v[:, 0], *roll_ramp)
    agile = torch.clamp(cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0)
    cn = cmd[:, :2].norm(dim=-1)
    along = (v[:, :2] * cmd[:, :2]).sum(-1) / cn.clamp(min=1e-3)
    sensor = env.scene[terrain_sensor]
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    hi = torch.where(miss, torch.full_like(h, -1e3), h).max(-1).values
    lo = torch.where(miss, torch.full_like(h, 1e3), h).min(-1).values
    obstacle = ((hi - lo) >= step_m).any(-1)  # sensor-to-ground distances: the ground steps by >= step_m
    stalled = (cn > 0.3) & (along < stall_frac * cn) & (env.episode_length_buf > 50) & obstacle
    t = getattr(env, "_xt_stall_t", None)
    if t is None or t.shape[0] != env.num_envs:
        t = torch.zeros(env.num_envs, device=env.device)
    t = torch.where(stalled, t + env.step_dt, torch.zeros_like(t))
    t = torch.where(env.episode_length_buf <= 1, torch.zeros_like(t), t)
    env._xt_stall_t = t
    stall = (stalled & (t <= stall_budget_s)).float()
    need = torch.maximum(torch.maximum(speed, agile), stall)
    env._xt_leg_need = (step, need)
    return need


def sideways_swing(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg, command_name: str = "twist",
                   vy_on: float = 0.05, v_ref_min: float = 0.2) -> torch.Tensor:
    """Sidestep shaping (2026-11-25: sideways, the legs only vibrated, thigh +-1-4 deg, hips +-1 deg). For a
    sideways command |vy| >= vy_on: sum over AIRBORNE wheels of clamp(v_axle_y x sign(vy) / max(|vy|, v_ref_min),
    0, 1), v_axle_y = the axle's sideways velocity relative to the trunk (base frame): a lifted leg swinging out
    toward the commanded side (hip + thigh). 0 for wheels on the ground and for other commands."""
    vy = env.command_manager.get_command(command_name)[:, 1]
    on = (vy.abs() >= vy_on).float()
    v = _axle_vel_rel_b(env, asset_cfg)[..., 1]  # (B, 4)
    toward = (v * torch.sign(vy).unsqueeze(-1) / vy.abs().clamp(min=v_ref_min).unsqueeze(-1)).clamp(0.0, 1.0)
    return (toward * _airborne(env, sensor_name).float()).sum(-1) * on


def hip_sidestep(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = "twist", vy_on: float = 0.05,
                 lever_m: float = 0.46, v_ref_min: float = 0.2) -> torch.Tensor:
    """Sideways with the hips (user, 2026-11-25). +hip moves every wheel +y (left) by ~lever_m per rad (MJCF:
    4.6-4.8 cm per 0.1 rad). For a sideways command |vy| >= vy_on, per leg, s = lever_m x dq_hip toward the
    commanded side / max(|vy|, v_ref_min):
    * lifted leg: clamp(s, 0, 1), the hip swings the wheel out toward the commanded side;
    * planted leg: clamp(-s, 0, 1), the hip pushes the body toward it (wheel moves back under the body);
    summed over legs, x the body's progress along vy (clamp(v_y / vy, 0, 1)), so hip vibration without the body
    moving earns nothing."""
    cmd = env.command_manager.get_command(command_name)
    vy = cmd[:, 1]
    sgn = torch.sign(vy).unsqueeze(-1)
    dq = env.scene["robot"].data.joint_vel[:, HIP_IDS]
    s = lever_m * dq * sgn / vy.abs().clamp(min=v_ref_min).unsqueeze(-1)
    air = _airborne(env, sensor_name)
    per_leg = torch.where(air, s.clamp(0.0, 1.0), (-s).clamp(0.0, 1.0))
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    progress = (v / torch.where(vy.abs() > 1e-3, vy, torch.ones_like(vy))).clamp(0.0, 1.0)
    return per_leg.sum(-1) * progress * (vy.abs() >= vy_on).float()


def diagonal_gait(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = "twist",
                  min_period_s: float = 0.2, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Professor's change 1: at each lift-off of a full diagonal pair (FL+RR or FR+RL), 1/dt if it is
    the opposite pair from the previous one AND at least min_period_s after that previous lift-off
    (2026-11-24: quick stomping in spot turns paid more; now it pays nothing), x ``leg_need``
    x progress (2026-11-25: sideways it stamped in place at ~4 steps/s; a step now pays only as much as the
    robot moves along the command: v along the commanded direction / |v_cmd|, or yaw rate / commanded yaw
    rate, the better of the two, clamped to [0, 1]) (phase-free, no clock in the input)."""
    air = _airborne(env, sensor_name)
    pair = torch.stack([air[:, i] & air[:, j] for i, j in DIAGONALS], -1)
    st = getattr(env, "_xt_diag2", None)
    if st is None or st["prev"].shape[0] != env.num_envs:
        st = {"prev": pair.clone(), "last": torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)}
    if "t_last" not in st or st["t_last"].shape[0] != env.num_envs:
        st["t_last"] = torch.full((env.num_envs,), -1e3, device=env.device)
    now = env.episode_length_buf.float() * env.step_dt
    reset = env.episode_length_buf <= 1
    lift = pair & ~st["prev"]
    which = torch.where(lift[:, 0], 0, torch.where(lift[:, 1], 1, -1))
    pay = ((which >= 0) & (st["last"] >= 0) & (which != st["last"]) & ~reset
           & (now - st["t_last"] >= min_period_s)).float()
    st["t_last"] = torch.where(reset, torch.full_like(now, -1e3), torch.where(which >= 0, now, st["t_last"]))
    st["last"] = torch.where(reset, torch.full_like(st["last"], -1), torch.where(which >= 0, which, st["last"]))
    st["prev"] = pair.clone()
    env._xt_diag2 = st
    cmd = env.command_manager.get_command(command_name)
    a = env.scene[asset_cfg.name]
    v = a.data.root_link_lin_vel_b[:, :2]
    cn = cmd[:, :2].norm(dim=-1)
    lin = torch.where(cn > 0.05, ((v * cmd[:, :2]).sum(-1) / cn.clamp(min=1e-3) ** 2).clamp(0.0, 1.0),
                      torch.zeros_like(cn))
    wz = cmd[:, 2]
    yaw = torch.where(wz.abs() > 0.05, (a.data.root_link_ang_vel_b[:, 2] / torch.where(wz.abs() > 0.05, wz,
                                                                                         torch.ones_like(wz))).clamp(0.0, 1.0),
                      torch.zeros_like(wz))
    progress = torch.maximum(lin, yaw)
    return pay / env.step_dt * leg_need(env, command_name) * progress


def gait_pattern(env: ManagerBasedRlEnv, sensor_name: str, flight_cost: float = 2.0) -> torch.Tensor:
    """Professor's change 1 (what the diagonal walk is NOT): neighbouring pairs airborne together
    (front, rear, left or right side; at most 4), three wheels up, or all four up (x flight_cost)."""
    air = _airborne(env, sensor_name).float()
    n = air.sum(-1)
    pairs = sum(air[:, i] * air[:, j] for i, j in NEIGHBOR_PAIRS) * (n < 4).float()
    return pairs + (n == 3).float() + flight_cost * (n == 4).float()


def stride_air_time_need(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = "twist",
                         threshold_s: float = 0.10, max_s: float = 0.30) -> torch.Tensor:
    """Feet air time 0.1-0.3 s per touchdown (Rudin et al. 2022), / dt, x ``leg_need``."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    pay = torch.clamp(sensor.data.last_air_time - threshold_s, min=0.0, max=max_s)
    return (first * pay).sum(dim=1) / env.step_dt * leg_need(env, command_name)


def swing_clearance_need(env: ManagerBasedRlEnv, contact_sensor: str = "wheels_ground_contact",
                         terrain_sensor: str = "foot_terrain_patch", command_name: str = "twist",
                         target: float = 0.06) -> torch.Tensor:
    """Each airborne wheel: clamp(clearance / target, 0, 1), x ``leg_need`` (lift cleanly over kerbs)."""
    sensor = env.scene[terrain_sensor]
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    clear = torch.where(miss, torch.full_like(h, 1.0), h).min(dim=-1).values - cgs.WHEEL_R
    air = _airborne(env, contact_sensor).float()
    return (torch.clamp(clear / target, 0.0, 1.0) * air).sum(-1) * leg_need(env, command_name)


def swing_clearance_kerb(env: ManagerBasedRlEnv, contact_sensor: str = "wheels_ground_contact",
                         terrain_sensor: str = "foot_terrain_patch", command_name: str = "twist",
                         target: float = 0.06, step_m: float = 0.07) -> torch.Tensor:
    """Each airborne wheel: clamp(clearance / target, 0, 1) x max(leg_need, that wheel has a ground step of at
    least step_m in its +-10 cm patch while a move is commanded). 2026-11-25: the old term was x leg_need only,
    which is 0 when driving straight at 2 m/s, so nothing paid for lifting a wheel over a kerb until after a stall
    (MuJoCo: drives into the first 10 cm kerb and flips; the actor is blind, so this is a reaction to the edge)."""
    sensor = env.scene[terrain_sensor]
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    clear = torch.where(miss, torch.full_like(h, 1.0), h).min(dim=-1).values - cgs.WHEEL_R
    hi = torch.where(miss, torch.full_like(h, -1e3), h).max(-1).values
    lo = torch.where(miss, torch.full_like(h, 1e3), h).min(-1).values
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=-1) > 0.3).float().unsqueeze(-1)
    edge = ((hi - lo) >= step_m).float() * moving
    need = torch.maximum(edge, leg_need(env, command_name).unsqueeze(-1))
    air = _airborne(env, contact_sensor).float()
    return (torch.clamp(clear / target, 0.0, 1.0) * air * need).sum(-1)


def wheel_air_dwell_need(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = "twist",
                         grace: float = 0.01, ramp: float = 0.04) -> torch.Tensor:
    """Wheels stay down when rolling is enough: mean over wheels of ramp(t_air; grace, grace + ramp),
    x (1 - ``leg_need``)."""
    air = env.scene[sensor_name].data.current_air_time
    f = torch.clamp((air - grace) / ramp, 0.0, 1.0).mean(dim=1)
    return f * (1.0 - leg_need(env, command_name))


def cg_vertical(env: ManagerBasedRlEnv, command_name: str = "twist", tau_s: float = 1.0, band_m: float = 0.02,
                step_ease: float = 0.5) -> torch.Tensor:
    """Professor's change 2: the CG should not go up and down unnecessarily. With h the true CG height
    (payload included): clamp(dh/dt, +-1)^2 + min(((h - h_avg) / band)^2, 9), h_avg = EMA over tau_s.
    x (1 - step_ease) while a diagonal step is in the air (a stride lifts the body a little)."""
    s = cgs.cg_state(env)
    h = s["h"]
    step = int(env.common_step_counter)
    st = getattr(env, "_xt_cgv", None)
    if st is None or st["h"].shape[0] != env.num_envs:
        st = {"h": h.clone(), "avg": h.clone(), "rate": torch.zeros_like(h), "step": -1}
    if st["step"] != step:
        reset = env.episode_length_buf <= 1
        rate = torch.where(reset, torch.zeros_like(h), (h - st["h"]) / env.step_dt)
        k = env.step_dt / tau_s
        avg = torch.where(reset, h, (1 - k) * st["avg"] + k * h)
        st = {"h": h.clone(), "avg": avg, "rate": torch.nan_to_num(rate, nan=0.0), "step": step}
        env._xt_cgv = st
    f = st["rate"].clamp(-1.0, 1.0) ** 2 + (((h - st["avg"]) / band_m) ** 2).clamp(max=9.0)
    stepping = (env.scene["wheels_ground_contact"].data.current_air_time > 0.0).any(-1).float() \
        * (leg_need(env, command_name) > 0.0).float()
    return f * (1.0 - step_ease * stepping)


def cg_circle(env: ManagerBasedRlEnv, inner_m: float = 0.05, radius_m: float = 0.07, edge_width_m: float = 0.02,
              cap: float = 30.0) -> torch.Tensor:
    """Professor's change 4: the CG's ground projection within a 7 cm circle around the centre of the
    four wheel contact points. d = that distance:
    d <= 5 cm proportional d / 7 cm; 5-7 cm (close to the edge) + ((d - 5 cm) / 2 cm)^2;
    outside 7 cm + 4 ((d - 7 cm) / 2 cm)^2, capped."""
    d = cg_circle_distance(env)
    f = d / radius_m
    f = f + (((d - inner_m) / edge_width_m).clamp(min=0.0)) ** 2
    f = f + 4.0 * (((d - radius_m) / edge_width_m).clamp(min=0.0)) ** 2
    return f.clamp(max=cap)


def cg_height_limits(env: ManagerBasedRlEnv, command_name: str = "twist", width: float = 0.02,
                     max_drop: float = 0.05, max_rise: float = 0.04, w_half: float = 2.0, w_rise: float = 0.2,
                     w_upper: float = 0.1) -> torch.Tensor:
    """Requirement 3 and xTerra's "near its stance position", one term (v1 had four):
    * floor while moving: max(h_lo(v), h0 - max_drop), clamp((floor - h) / width, 0, 3)^2;
    * absolute floor h0 / 2 at any time: w_half x (1 + clamp((h0/2 - h) / width, 0, 3)^2);
    * ceiling while moving: w_rise x clamp((h - h0 - max_rise) / 0.03, 0, 3)^2;
    * the CG limit curve above: w_upper x clamp((h - h_safe(v)) / (h_limit - h_safe + 0.01), 0, 3)^2."""
    s = cgs.cg_state(env)
    cmd = env.command_manager.get_command(command_name)
    moving = ((cmd[:, :2].norm(dim=-1) > 0.3) | (cmd[:, 2].abs() > 0.3)).float()
    h, h_min = s["h"], s["h_min"]
    h0 = 2.0 * h_min
    floor = torch.maximum(s["h_lo"], h0 - max_drop)
    below = ((floor - h) / width).clamp(0.0, 3.0) ** 2 * moving
    half = (h < h_min).float() * (1.0 + ((h_min - h) / width).clamp(0.0, 3.0) ** 2)
    rise = ((h - h0 - max_rise) / 0.03).clamp(0.0, 3.0) ** 2 * moving
    upper = ((h - s["h_safe"]) / (s["h_limit"] - s["h_safe"] + 0.01)).clamp(0.0, 3.0) ** 2
    return below + w_half * half + w_rise * rise + w_upper * upper


def cg_circle_distance(env: ManagerBasedRlEnv) -> torch.Tensor:
    """d (m): horizontal distance from the CG's ground projection to the trunk centre's (the trunk
    collision box is centred at the base origin, so in the base frame this is the norm of the CG
    component perpendicular to gravity). User decision 2026-11-24: trunk centre, not contact centre."""
    return cgs.cg_state(env)["cg_proj"].norm(dim=-1)


def cg_speed_gate(env: ManagerBasedRlEnv, bound_m: float = 0.08, zero_m: float = 0.10) -> torch.Tensor:
    """1 while the CG projection is inside the bound_m circle, linear to 0 at zero_m (user 2026-11-25: 8 cm is the
    bound; speed pays only while the CG is in it)."""
    return 1.0 - _ramp(cg_circle_distance(env), bound_m, zero_m)


def cg_gated(env: ManagerBasedRlEnv, inner, bound_m: float = 0.08, zero_m: float = 0.10, **params) -> torch.Tensor:
    """``inner(env, **params) * cg_speed_gate``: a speed reward that fades once the CG leaves the 8 cm circle."""
    return inner(env, **params) * cg_speed_gate(env, bound_m, zero_m)


def cg_zone_reward(env: ManagerBasedRlEnv, inner_m: float = 0.05) -> torch.Tensor:
    """CG zone 1: a constant 1 while d <= inner_m (5 cm), anywhere inside the circle; else 0."""
    return (cg_circle_distance(env) <= inner_m).float()


def cg_zone_penalty(env: ManagerBasedRlEnv, inner_m: float = 0.05, radius_m: float = 0.08, quad_w_m: float = 0.02,
                    out_base: float = 10.0, out_w_m: float = 0.02, cap: float = 60.0) -> torch.Tensor:
    """CG zones 2-4 (weight -3.0 gives the plan's per-second values):
    * zone 2, 5-8 cm: (d - 5 cm) / 3 cm, 0 -> 1;
    * zone 3, beyond 8 cm: 1 + ((d - 8 cm) / 2 cm)^2 (2 at 10 cm, 5 at 12 cm, 10 at 14 cm);
    * zone 4, CG outside the contact quadrilateral by e: + out_base (1 + (e / 2 cm)^2) on top;
    capped at ``cap``."""
    s = cgs.cg_state(env)
    d = cg_circle_distance(env)
    f = ((d - inner_m) / (radius_m - inner_m)).clamp(0.0, 1.0)
    f = f + (d > radius_m).float() * ((d - radius_m) / quad_w_m) ** 2
    e = (-s["support"]).clamp(min=0.0)
    f = f + (s["support"] < 0.0).float() * out_base * (1.0 + (e / out_w_m) ** 2)
    return f.clamp(max=cap)


def cg_zone_id(env: ManagerBasedRlEnv, inner_m: float = 0.05, radius_m: float = 0.08) -> torch.Tensor:
    """Zone 1..4 per env (monitor and tests)."""
    s = cgs.cg_state(env)
    d = cg_circle_distance(env)
    z = 1 + (d > inner_m).long() + (d > radius_m).long()
    return torch.where(s["support"] < 0.0, torch.full_like(z, 4), z)


def hip_need(env: ManagerBasedRlEnv, command_name: str = "twist", vy_on: float = 0.05, push_hold_s: float = 1.0,
             cg_edge: tuple[float, float] = (0.079, 0.08), wz_on: float = 0.1) -> torch.Tensor:
    """[0, 1]: how much the hips may work (professor's change 3, refined by the user 2026-11-24). Max of
    * a sideways command: fully needed for any |vy| >= vy_on (2026-11-25, user: the hips are fully relaxed
      sideways; the old |vy| / 0.3 left a third of the penalty on at the 0.2 m/s training cap);
    * a push: while an external push acts and for push_hold_s after it;
    * the CG leaving the 5 cm circle: ramp(d; 5 cm, 8 cm), fully needed from 8 cm -- the hips may widen the
      support to catch it.
    * a turn command |wz| >= wz_on (professor, 2026-11-25: relax the hips in turns).
    Professor 2026-11-25: the CG relief is a switch at the 8 cm circle (was a 5 -> 8 cm ramp); outside it, and
    during a push, only ``hip_limit`` (theta/2) applies. Forward commands do not relax the hips."""
    step = int(env.common_step_counter)
    c = getattr(env, "_xt_hip_need", None)
    if c is not None and c[0] == step:
        return c[1]
    cmd = env.command_manager.get_command(command_name)
    quiet = getattr(env, "_xt_push_quiet", None)
    timer = getattr(env, "_xt_hip_push_t", None)
    if timer is None or timer.shape[0] != env.num_envs:
        timer = torch.zeros(env.num_envs, device=env.device)
    pushed = (quiet > 0) if quiet is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    timer = torch.where(pushed, torch.full_like(timer, push_hold_s), (timer - env.step_dt).clamp(min=0.0))
    timer = torch.where(env.episode_length_buf <= 1, torch.zeros_like(timer), timer)
    env._xt_hip_push_t = timer
    edge = _ramp(cg_circle_distance(env), *cg_edge)
    need = torch.maximum(torch.maximum((cmd[:, 1].abs() >= vy_on).float(), (timer > 0).float()), edge)
    need = torch.maximum(need, (cmd[:, 2].abs() >= wz_on).float())
    env._xt_hip_need = (step, need)
    return need


def hip_posture(env: ManagerBasedRlEnv, command_name: str = "twist", low_rad: float = 0.0873, low_cost: float = 0.25,
                limit: float = 0.419, limit_cost: float = 3.0) -> torch.Tensor:
    """The hip rule, 0 to theta/2 (user, 2026-11-24). Per hip, a = |q_hip - q0|:
    * 0 to 5 deg: low, linear 0 -> low_cost;
    * 5 to 24 deg: heavy, linear low_cost -> limit_cost (stays at limit_cost beyond; ``hip_limit`` takes over);
    summed over the four hips, x (1 - ``hip_need``): fully off for a sideways command, a push (+1 s) and
    the CG at 8 cm (partial in the 5-8 cm band)."""
    a = env.scene["robot"]
    dev = (a.data.joint_pos[:, HIP_IDS] - a.data.default_joint_pos[:, HIP_IDS]).abs()
    lo = low_cost * (dev / low_rad).clamp(max=1.0)
    hi = (limit_cost - low_cost) * ((dev - low_rad) / (limit - low_rad)).clamp(0.0, 1.0)
    return (lo + hi).sum(-1) * (1.0 - hip_need(env, command_name))


def hip_limit(env: ManagerBasedRlEnv, limit: float = 0.419, base: float = 5.0, width: float = 0.0349,
              cap: float = 50.0) -> torch.Tensor:
    """The theta/2 = 24 deg hard bound, ALWAYS on (needed or not): per hip beyond it by x,
    base (1 + (x / 2 deg)^2) (5 at 24 deg, 10 at 26 deg), capped per hip; summed."""
    q = env.scene["robot"].data.joint_pos[:, HIP_IDS].abs()
    x = q - limit
    return ((x > 0.0).float() * base * (1.0 + (x.clamp(min=0.0) / width) ** 2)).clamp(max=cap).sum(-1)


def self_collision_v2(env: ManagerBasedRlEnv, inflation: float = 0.05, overlap_cost: float = 1.0) -> torch.Tensor:
    """Self-collision, one term: inflation barrier sum clamp((r - gap) / r, 0, 2)^2 plus overlap_cost
    per overlapping capsule pair (the scored event)."""
    gap = cgs.cg_state(env)["self_gap"]
    return (((inflation - gap) / inflation).clamp(0.0, 2.0) ** 2).sum(-1) + overlap_cost * (gap < 0.0).float().sum(-1)
