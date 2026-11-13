"""Skate10 fine-tune terms (task ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10``).

Everything the 10,100 fine-tune adds on top of the skate task. Values live in
``config/dhav1w/twofold_curriculum_cfg.py`` (``Finetune10Cfg``). Nothing here
touches the robot model, gains, limits or the 360-in / 16-out contract.

* **Learned heading hold** (``joint_pos_heading_slots``, ``biased_gyro_shared``).
  The four wheel slots of the joint-position term are always zero in the
  contract (a wheel angle carries no information). They now carry the heading
  error ``e`` (+k*e on the left wheels, -k*e on the right), so the ACTOR learns
  how to hold and track heading. ``e = wrap(ref - yaw_est)`` with ``yaw_est``
  the integral of the gyro's yaw rate (the same biased reading the actor
  sees) and ``ref`` the integral of the commanded yaw rate, anti-windup
  limited to +-``e_max``. Deploy computes exactly this inside ``final.pt``
  from the observation's own gyro and command (``scripts/export_skate10.py``),
  so no new input exists at deployment. Under the left/right mirror the slot
  pattern maps to ``-e``: consistent with the mirrored heading error.
* **Knee clearance** (``knee_clearance``): a soft "inflation radius" barrier on
  the knee's height above the local ground (ray-cast under each knee), on top
  of the hard knee/thigh ground-contact termination set in the env cfg.
* **Lean into turns** (``orientation_command_lean``): the attitude target gets
  an inward roll ``atan(k * v * w / g)`` from the measured centripetal
  acceleration (centre-of-mass shift into the turn, IEEE 11385280 eq. 4).
* **Heading at every speed** (``heading_hold_all``): skate's heading_hold was
  gated on forward commands of 2-3 m/s; this charges it for any motion command.
* **Whole-body COM terms** (``com_forward_progress``, ``com_off_direction``):
  from the team's ``kachua`` SprintV3, measured on the true robot+payload COM.
* **Self-collision proximity** (``self_collision_proximity``): kachua's
  lower-leg segment distance penalty, a gradient before any contact.
* **Estimator targets** (``est_body_vel``): the true body velocity; the payload
  descriptor reuses ``observations.payload_system_privileged``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .observations import joint_pos_rel_without_wheel
from .rewards import _whole_body_com_state
from .skate_rewards import _heading_ref

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
LEGS = ("FL", "FR", "RL", "RR")
# Wheel slots in the 16-slot interleaved joint order (hip, thigh, calf, wheel per leg).
WHEEL_SLOTS = (3, 7, 11, 15)
# +1 on the left wheels (FL, RL), -1 on the right (FR, RR).
WHEEL_SLOT_SIGN = (1.0, -1.0, 1.0, -1.0)
GRAVITY = 9.81


# --------------------------------------------------------------------------- #
# Learned heading hold: shared per-env state                                   #
# --------------------------------------------------------------------------- #
def heading_error_update(yaw_est, ref, wz_gyro, wz_cmd, dt: float, e_max: float):
    """One control step of the heading-error integrator (pure; shared with deploy).

    Returns ``(yaw_est, ref, e)``. ``ref`` is pulled back so ``|ref - yaw_est|``
    never exceeds ``e_max`` (anti-windup: a turn the robot cannot follow does
    not leave a large catch-up turn behind when the stick returns to zero).
    """
    yaw_est = yaw_est + wz_gyro * dt
    ref = ref + wz_cmd * dt
    e = torch.remainder(ref - yaw_est + math.pi, 2.0 * math.pi) - math.pi
    e = torch.clamp(e, -e_max, e_max)
    ref = yaw_est + e
    return yaw_est, ref, e


def _hslot_state(env: "ManagerBasedRlEnv", command_name: str, gyro_bias: float, e_max: float) -> dict:
    """Per-env gyro bias + heading-error integrator, advanced once per control step."""
    n, dev = env.num_envs, env.device
    st = getattr(env, "_xt_hslot", None)
    if st is None or st["e"].shape[0] != n:
        st = {
            "bias": (torch.rand(n, 3, device=dev) * 2 - 1) * gyro_bias,
            "yaw": torch.zeros(n, device=dev),
            "ref": torch.zeros(n, device=dev),
            "e": torch.zeros(n, device=dev),
            "step": -1,
        }
        env._xt_hslot = st
    step = int(env.common_step_counter)
    if st["step"] != step:
        asset: Entity = env.scene["robot"]
        wz = asset.data.root_link_ang_vel_b[:, 2] + st["bias"][:, 2]
        wz_cmd = env.command_manager.get_command(command_name)[:, 2]
        st["yaw"], st["ref"], st["e"] = heading_error_update(
            st["yaw"], st["ref"], wz, wz_cmd, env.step_dt, e_max
        )
        st["step"] = step
    reset = env.episode_length_buf == 0
    if bool(reset.any()):
        k = int(reset.sum())
        st["bias"][reset] = (torch.rand(k, 3, device=dev) * 2 - 1) * gyro_bias
        st["yaw"][reset] = 0.0
        st["ref"][reset] = 0.0
        st["e"][reset] = 0.0
    return st


def biased_gyro_shared(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    gyro_bias: float = 0.01,
    e_max: float = 0.5,
) -> torch.Tensor:
    """IMU gyro + the per-episode bias the heading integrator also sees (actor only).

    A real MEMS gyro keeps ~0.002-0.017 rad/s of zero-rate offset; noise
    averages out, a bias does not, so the integrated heading at deploy drifts
    by it. Training the actor on the same biased reading it integrates makes
    the learned hold robust to that.
    """
    st = _hslot_state(env, command_name, gyro_bias, e_max)
    return env.scene[sensor_name].data + st["bias"]


def joint_pos_heading_slots(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    biased: bool = False,
    k_slot: float = 2.0,
    gyro_bias: float = 0.01,
    e_max: float = 0.5,
) -> torch.Tensor:
    """``joint_pos_rel_without_wheel`` with the heading error in the wheel slots."""
    jp = joint_pos_rel_without_wheel(env, asset_cfg, biased=biased)
    st = _hslot_state(env, command_name, gyro_bias, e_max)
    sign = torch.tensor(WHEEL_SLOT_SIGN, device=env.device, dtype=jp.dtype)
    jp = jp.clone()
    jp[:, list(WHEEL_SLOTS)] = k_slot * st["e"].unsqueeze(1) * sign
    return jp


# --------------------------------------------------------------------------- #
# Knee clearance ("inflation radius")                                          #
# --------------------------------------------------------------------------- #
def knee_clearance_m(env: "ManagerBasedRlEnv", sensor_name: str, knee_offset: float) -> torch.Tensor:
    """Knee height above the highest ground cell under it, [B, 4] (FL, FR, RL, RR).

    ``heights`` = knee-frame z - hit z for each ray of a small patch; the
    minimum is the clearance to the highest nearby ground. ``knee_offset``
    removes the knee geometry below the calf_link origin. Ray misses read as
    clear (1 m).
    """
    sensor = env.scene[sensor_name]
    h = sensor.data.heights  # [B, F, P]
    miss = (sensor.data.distances < 0).view_as(h)
    h = torch.where(miss, torch.ones_like(h), h)
    return h.min(dim=-1).values - knee_offset


def knee_clearance(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "knee_terrain",
    radius: float = 0.08,
    knee_offset: float = 0.03,
) -> torch.Tensor:
    """Sum over legs of ``(clamp(radius - c, 0, radius) / radius)^2`` (0..4).

    Zero while every knee is at least ``radius`` above the ground; 1 per knee
    touching. Quadratic, so a knee just inside the radius costs little and one
    near the ground costs a lot. Use with a negative weight.
    """
    c = knee_clearance_m(env, sensor_name, knee_offset)
    pen = (torch.clamp(radius - c, min=0.0, max=radius) / radius) ** 2
    return pen.sum(dim=1)


# --------------------------------------------------------------------------- #
# Lean into the turn                                                           #
# --------------------------------------------------------------------------- #
def lean_angle(vx: torch.Tensor, wz: torch.Tensor, k: float, max_rad: float) -> torch.Tensor:
    """Inward lean (rad, positive = lean LEFT, i.e. left side down) for a = vx * wz."""
    return torch.clamp(torch.atan(k * vx * wz / GRAVITY), -max_rad, max_rad)


def orientation_command_lean(
    env: "ManagerBasedRlEnv",
    command_name: str,
    lean_k: float = 0.6,
    lean_max: float = 0.25,
    asset_cfg: SceneEntityCfg = _ROBOT,
    **_ignored,
) -> torch.Tensor:
    """``orientation_command`` with an inward lean added to the roll target.

    Pose convention (``rewards.orientation_command``): projected gravity target
    ``g_y = -sin(roll) cos(pitch)``, and POSITIVE roll lifts the left side
    (+y). Leaning left (into a left turn, ``v * w > 0``) therefore means a
    NEGATIVE roll target: ``roll = roll_cmd - lean``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    wz = asset.data.root_link_ang_vel_b[:, 2]
    roll = cmd[:, 2] - lean_angle(vx, wz, lean_k, lean_max)
    pitch = cmd[:, 1]
    g = asset.data.projected_gravity_b
    tx = torch.sin(pitch)
    ty = -torch.sin(roll) * torch.cos(pitch)
    return torch.square(g[:, 0] - tx) + torch.square(g[:, 1] - ty)


# --------------------------------------------------------------------------- #
# Heading at every speed                                                       #
# --------------------------------------------------------------------------- #
def heading_hold_all(
    env: "ManagerBasedRlEnv",
    command_name: str,
    lo: float = 0.1,
    hi: float = 0.5,
    yaw_weight: float = 0.5,
    clip: float = 0.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``min(|wrap(heading - heading_ref)|, clip)`` for any motion command.

    Same reference as skate's ``heading_hold`` (segment-start heading + the
    integrated COMMANDED yaw rate), but the gate is the command magnitude
    ``max(|vx|, |vy|, yaw_weight * |wz|)`` ramped over ``lo..hi``: drift at
    1 m/s and an under-tracked spot turn both cost. Negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    ref = _heading_ref(env, command_name, asset_cfg)
    err = torch.remainder(asset.data.heading_w - ref + math.pi, 2.0 * math.pi) - math.pi
    m = torch.maximum(torch.maximum(cmd[:, 0].abs(), cmd[:, 1].abs()), yaw_weight * cmd[:, 2].abs())
    scale = torch.clamp((m - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return torch.clamp(err.abs(), max=clip) * scale


# --------------------------------------------------------------------------- #
# Whole-body COM (kachua SprintV3)                                             #
# --------------------------------------------------------------------------- #
def _com_vel_xy_and_cmd_dir(env, command_name: str, asset_cfg: SceneEntityCfg):
    a = env.scene[asset_cfg.name]
    _, com_vel_w = _whole_body_com_state(a)
    cmd = env.command_manager.get_command(command_name)
    yaw = a.data.heading_w
    c, s = torch.cos(yaw), torch.sin(yaw)
    cmd_w = torch.stack([c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]], dim=1)
    speed = cmd_w.norm(dim=1)
    d = cmd_w / speed.clamp(min=1e-6).unsqueeze(1)
    v = com_vel_w[:, :2]
    v_par = (v * d).sum(dim=1)
    v_perp = (v[:, 0] * d[:, 1] - v[:, 1] * d[:, 0]).abs()
    return v_par, v_perp, speed


def com_forward_progress(
    env, command_name: str, slack: float = 0.1, min_cmd: float = 0.5, threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Whole-robot COM velocity along the command / max(|cmd|, min_cmd), capped at (1+slack)|cmd|.

    The TRUE robot+payload COM, not the trunk: a trunk that surges with each
    stroke while the legs lag earns nothing extra. Linear, so every m/s of real
    progress is worth the same at 1 or 9 m/s; capped, so over-speeding pays nothing.
    """
    v_par, _, speed = _com_vel_xy_and_cmd_dir(env, command_name, asset_cfg)
    r = torch.minimum(v_par.clamp(min=0.0), (1.0 + slack) * speed) / speed.clamp(min=min_cmd)
    return torch.where(speed > threshold, r, torch.zeros_like(r))


def com_off_direction(env, command_name: str, threshold: float = 0.1,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """|whole-body COM velocity perpendicular to the command| (m/s). Negative weight."""
    _, v_perp, speed = _com_vel_xy_and_cmd_dir(env, command_name, asset_cfg)
    return torch.where(speed > threshold, v_perp, torch.zeros_like(v_perp))


# --------------------------------------------------------------------------- #
# Self-collision proximity (kachua SprintV3)                                   #
# --------------------------------------------------------------------------- #
def _body_ids(env, asset, attr: str, suffix: str):
    ids = getattr(env, attr, None)
    if ids is None:
        ids = [asset.find_bodies(f"{leg}_{suffix}")[0][0] for leg in LEGS]
        setattr(env, attr, ids)
    return ids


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


# same side, across the front / rear pair, diagonals
LEG_PAIRS = ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2))


def self_collision_proximity(env, min_m: float = 0.20, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Metres inside ``min_m`` of the closest distance between lower-leg segments
    (knee -> wheel centre), summed over the 6 leg pairs. Negative weight."""
    a = env.scene[asset_cfg.name]
    knee = a.data.body_link_pos_w[:, _body_ids(env, a, "_xt10_calf_ids", "calf_link")]
    foot = a.data.body_link_pos_w[:, _body_ids(env, a, "_xt10_wheel_ids", "wheel")]
    pen = torch.zeros(env.num_envs, device=env.device)
    for i, j in LEG_PAIRS:
        d = seg_seg_dist(knee[:, i], foot[:, i], knee[:, j], foot[:, j])
        pen = pen + (min_m - d).clamp(min=0.0)
    return pen


# --------------------------------------------------------------------------- #
# Actuator saturation (load sharing between hip, thigh and calf)               #
# --------------------------------------------------------------------------- #
# Leg joints in the 16-slot model order (FL, FR, RL, RR x hip, thigh, calf).
LEG_SLOTS = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)


def torque_use(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Applied torque as a fraction of what the motor can give at its current speed, [B, 12].

    Same linear DC curve as the simulator (``mjlab.actuator.dc_motor_clip``,
    constants from ``dhav1w_constants``): motoring torque available is
    ``sat * (1 - |dq| / v_no_load)`` capped at the effort limit; braking has
    ``sat * (1 + |dq| / v_no_load)``. 1.0 = on the curve, nothing left.
    """
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

    a = env.scene[asset_cfg.name]
    ids = list(LEG_SLOTS)
    tau = a.data.qfrc_actuator[:, ids]
    dq = a.data.joint_vel[:, ids]
    calf = torch.tensor([j % 3 == 2 for j in range(12)], device=env.device)
    sat = torch.where(calf, torch.full_like(dq[0], dc.EFFORT_KNEE), torch.full_like(dq[0], dc.EFFORT_HIP))
    vnl = torch.where(calf, torch.full_like(dq[0], dc.KNEE_NO_LOAD_SPEED), torch.full_like(dq[0], dc.HIP_NO_LOAD_SPEED))
    motoring = tau * dq >= 0.0
    avail = torch.where(motoring, sat * (1.0 - dq.abs() / vnl), sat * (1.0 + dq.abs() / vnl))
    avail = torch.minimum(avail, sat)
    return torch.where(avail > 1e-3, tau.abs() / avail.clamp(min=1e-3), torch.ones_like(tau) * (tau.abs() > 1e-3))


def actuator_saturation(env, start: float = 0.9, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum over the 12 leg joints of ``clamp((use - start) / (1 - start), 0, 1)``.

    Actuator-constrained RL (KAIST Hound, arXiv 2312.17507): charge torque
    requested at the edge of the torque-speed curve. It applies to every joint
    alike, so the policy moves work to joints with headroom. Measured on 10,100
    at a 7 m/s command: calves at 102-113 % of no-load speed and 56-63 % of the
    time at the curve, front thighs 60 %, rear thighs 0-8 % (headroom unused).
    Negative weight.
    """
    u = torque_use(env, asset_cfg)
    return torch.clamp((u - start) / max(1.0 - start, 1e-6), 0.0, 1.0).sum(dim=1)


# --------------------------------------------------------------------------- #
# Estimator target                                                             #
# --------------------------------------------------------------------------- #
def est_body_vel(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """True base linear velocity in the base frame (m/s), estimator target."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b


def est_wheel_friction(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=(".*_wheel_collision",))
                       ) -> torch.Tensor:
    """Mean sliding friction of the four wheel geoms, (B, 1) (predictor target / critic).

    The wheel geoms carry contact priority 1 in dhav1w.xml, so their own friction
    is the contact friction; ``foot_friction`` randomises it per robot.
    """
    a = env.scene[asset_cfg.name]
    ids = a.indexing.geom_ids[asset_cfg.geom_ids]
    fr = env.sim.model.geom_friction
    if fr.ndim == 2:  # not randomised: shared across envs
        return fr[ids, 0].mean().expand(env.num_envs, 1)
    return fr[:, ids, 0].mean(dim=1, keepdim=True)


# --------------------------------------------------------------------------- #
# Monitoring (curriculum term: logged as Curriculum/skate10/*)                  #
# --------------------------------------------------------------------------- #
def skate10_monitor(env, env_ids, sensor_name: str = "knee_terrain", knee_offset: float = 0.03,
                    command_name: str = "twist") -> dict[str, torch.Tensor]:
    """Fleet snapshot for TensorBoard: knee clearance, heading error, full-stick speed."""
    c = knee_clearance_m(env, sensor_name, knee_offset)
    out = {
        "knee_min_front_m": c[:, :2].min(dim=1).values.mean(),
        "knee_min_rear_m": c[:, 2:].min(dim=1).values.mean(),
        "knee_below_5cm_frac": (c.min(dim=1).values < 0.05).float().mean(),
    }
    # Knee-contact terminations among the envs resetting now (the curriculum runs
    # before the reset, so their state is the terminal one): the knee height
    # they ended at should be near 0 if the contacts are real.
    if isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
        dones = getattr(env.termination_manager, "_term_dones", {})
        hit = dones["knee_contact"][env_ids] if "knee_contact" in dones else None
        if hit is not None and bool(hit.any()):
            out["knee_term_clearance_m"] = c[env_ids][hit].min(dim=1).values.mean()
            out["knee_term_frac"] = hit.float().mean()
    # Load sharing at speed: share of time each joint group is on its
    # torque-speed curve, among robots above 4.5 m/s.
    fast = env.scene["robot"].data.root_link_lin_vel_b[:, 0] > 4.5
    if bool(fast.any()):
        at = (torque_use(env)[fast] > 0.97).float().mean(dim=0)  # [12]
        out["sat_thigh_front"] = at[[1, 4]].mean()
        out["sat_thigh_rear"] = at[[7, 10]].mean()
        out["sat_calf_front"] = at[[2, 5]].mean()
        out["sat_calf_rear"] = at[[8, 11]].mean()
    st = getattr(env, "_xt_hslot", None)
    if st is not None:
        out["heading_err_abs"] = st["e"].abs().mean()
    term = env.command_manager.get_term(command_name)
    m = getattr(term, "is_fullstick_env", None)
    if m is not None and bool(m.any()):
        out["fullstick_vx"] = env.scene["robot"].data.root_link_lin_vel_b[m, 0].mean()
    return {k: v.detach().float().cpu() for k, v in out.items()}
