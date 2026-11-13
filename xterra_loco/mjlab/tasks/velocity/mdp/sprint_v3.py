"""SprintV3: command lanes, reward terms and the payload/disturbance ramp.

Everything here answers a measured failure of SprintV2 (run
v2_scratch_20261112_033536, model_9999) or a lesson from the team's
IMPLEMENTATION_GUIDE (runs 1-22 on the same robot):

* instant full-stick launch fell at 6 m/s (MuJoCo)  -> launch/step/stop lanes
* yaw cap frozen at 0.5 rad/s for 10k its, ~0.03 rad/s
  achieved at 3 m/s                                -> turn lane, wide/linear yaw
* wheels tucked to 0.15-0.20 m at >5 m/s, front and
  rear same-side wheels 9 cm apart (wheel-wheel
  self-contact in MuJoCo)                          -> stance_width, wheel_clearance
* rear calf 103% of no-load, 38 mrad into its stop
  (sim2sim --analyze FAIL)                         -> joint_stop_proximity, joint_overspeed
* 0.86-0.90 m/s at a 1 m/s command                  -> low_speed_linear
* drift 45 deg / 3.7 m per 10 m with a 2.5 cm
  sideways payload; xTerra runs final.pt only, so
  the fix must live in the policy                  -> heading_hold, straight_line_bias,
                                                      raw-zero-yaw straight lane
* PS: COM +-7 cm / +14 cm, 250 N push               -> payload_disturbance_ramp

All per-step paths are vectorised; no host syncs except in the curriculum
term (once per reset batch, like sprint_two_fold).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi

from .sprint import RampedVelocityCommand, RampedVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

_ROBOT = SceneEntityCfg("robot")
LEGS = ("FL", "FR", "RL", "RR")
HIP_THIGH_NO_LOAD = 19.0315  # rad/s, dhav1w_constants.HIP_NO_LOAD_SPEED
CALF_NO_LOAD = 19.0315 / 2.0  # KNEE_NO_LOAD_SPEED


# --------------------------------------------------------------------------
# Command: SprintV2's ramp + launch / step / stop / turn / straight lanes
# --------------------------------------------------------------------------
class SprintV3Command(RampedVelocityCommand):
    """Ramped command with the radio-stick cases the evaluator and the real
    dash produce, plus a heading REFERENCE the drift rewards score against.

    Lanes (disjoint, applied after the ramp's own resample):
      * turn     : pure yaw OR pure lateral target at 30-100% of its cap, x = 0
      * straight : forward target, y = 0, yaw = 0 RAW (not heading-controlled):
                   the evaluator's dash; the policy must hold the line itself
      * stop     : a moving env's target is set to 0 (stick released)
    Delivery (independent of the lane):
      * launch   : a fresh episode starts AT its target (instant full stick)
      * step     : a mid-episode resample jumps straight to its target

    ``heading_ref``: reset to the current heading at episode start, then moved
    only by the yaw that was COMMANDED (integrated). So a commanded turn costs
    nothing and any unasked-for heading change is an error, across segments.
    """

    cfg: "SprintV3CommandCfg"

    def __init__(self, cfg: "SprintV3CommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, d = self.num_envs, self.device
        self.heading_ref = torch.zeros(n, device=d)
        self.is_turn_env = torch.zeros(n, dtype=torch.bool, device=d)
        self.is_straight_env = torch.zeros(n, dtype=torch.bool, device=d)
        self.is_stop_env = torch.zeros(n, dtype=torch.bool, device=d)
        self.metrics["heading_err"] = torch.zeros(n, device=d)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        fresh = self.command_counter[env_ids] == 0  # read before super() bumps nothing
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        cfg, d = self.cfg, self.device
        n = env_ids.numel()
        moving = ~self.is_standing_env[env_ids]
        tgt = self.target_b[env_ids]
        r = lambda: torch.rand(n, device=d)  # noqa: E731

        # heading reference: fresh episodes start from the spawn heading
        fid = env_ids[fresh]
        self.heading_ref[fid] = self.robot.data.heading_w[fid]

        # ---- turn lane ----
        turn = moving & (r() < cfg.turn_lane_frac)
        yaw_axis = r() < 0.5
        cap_y = float(self.cfg.ranges.lin_vel_y[1])
        cap_w = float(self.cfg.ranges.ang_vel_z[1])
        mag = 0.3 + 0.7 * r()
        sign = torch.where(r() < 0.5, -1.0, 1.0)
        t_turn = torch.zeros_like(tgt)
        t_turn[:, 2] = torch.where(yaw_axis, sign * mag * cap_w, 0.0)
        t_turn[:, 1] = torch.where(yaw_axis, 0.0, sign * mag * cap_y)
        tgt = torch.where(turn.unsqueeze(1), t_turn, tgt)

        # ---- straight lane (raw zero yaw, no command-side heading control) ----
        straight = moving & ~turn & (r() < cfg.straight_lane_frac)
        tgt[:, 0] = torch.where(straight, tgt[:, 0].abs().clamp(min=0.3), tgt[:, 0])
        tgt[:, 1:] = torch.where(straight.unsqueeze(1), 0.0, tgt[:, 1:])

        # ---- skate-practice lane: straight 3.6-4.5 m/s targets from iteration 1,
        # whatever the cap; marked probe so they never gate the curricula ----
        skate = moving & ~turn & ~straight & (r() < cfg.skate_lane_frac)
        lo, hi = cfg.skate_range
        t_sk = torch.zeros_like(tgt)
        t_sk[:, 0] = lo + (hi - lo) * r()
        tgt = torch.where(skate.unsqueeze(1), t_sk, tgt)

        # ---- stop lane: stick released while moving fast ----
        fast = self.ramp_b[env_ids, 0].abs() > cfg.stop_min_speed
        stop = moving & ~fresh & fast & ~turn & ~skate & (r() < cfg.stop_frac)
        tgt = torch.where(stop.unsqueeze(1), torch.zeros_like(tgt), tgt)

        self.is_turn_env[env_ids] = turn
        self.is_straight_env[env_ids] = straight
        self.is_stop_env[env_ids] = stop
        self.is_probe_env[env_ids] |= skate  # excluded from every gate
        # these lanes own their yaw: no heading controller, no yaw delay
        own = turn | straight | stop | skate
        self.is_heading_env[env_ids] &= ~own
        self.yaw_hold[env_ids] = torch.where(turn, 0.0, self.yaw_hold[env_ids])
        self.target_b[env_ids] = tgt
        self.vel_command_w[env_ids] = tgt

        # ---- delivery: instant launch (fresh) / instant jump (mid-episode) ----
        jump = torch.where(fresh, r() < cfg.launch_step_frac, r() < cfg.step_segment_frac)
        jump &= moving
        jid = env_ids[jump]
        self.ramp_b[jid] = self.target_b[jid]
        self.yaw_hold[jid] = 0.0
        self.vel_command_b[env_ids] = self.ramp_b[env_ids]

    def _update_command(self) -> None:
        super()._update_command()
        dt = self._env.step_dt
        # the reference turns only by what was commanded
        self.heading_ref = wrap_to_pi(self.heading_ref + self.vel_command_b[:, 2] * dt)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        err = wrap_to_pi(self.heading_ref - self.robot.data.heading_w).abs()
        self.metrics["heading_err"] += err * (
            self._env.step_dt / self._env.max_episode_length_s)


@dataclass(kw_only=True)
class SprintV3CommandCfg(RampedVelocityCommandCfg):
    launch_step_frac: float = 0.20
    """Share of fresh episodes whose command starts AT the target (full stick
    from standing; the official evaluator commands speed this way)."""
    step_segment_frac: float = 0.15
    """Share of mid-episode resamples that jump to the target with no ramp."""
    stop_frac: float = 0.08
    """Share of fast-moving envs whose target goes to 0 at a resample."""
    stop_min_speed: float = 2.0
    turn_lane_frac: float = 0.10
    """Share of moving envs given a pure yaw or pure lateral target."""
    straight_lane_frac: float = 0.40
    """Share of moving envs given a straight forward target with RAW zero yaw."""
    skate_lane_frac: float = 0.10
    """Share of moving envs given a straight target in ``skate_range`` regardless
    of the speed cap (practise strokes early; never gates the curricula)."""
    skate_range: tuple[float, float] = (3.6, 4.5)

    def build(self, env: "ManagerBasedRlEnv") -> SprintV3Command:
        return SprintV3Command(self, env)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return ((x - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)


def _wheel_pos_b(env: "ManagerBasedRlEnv", asset: "Entity") -> torch.Tensor:
    """Wheel centres in the base frame, [N, 4, 3], order FL FR RL RR."""
    ids = getattr(env, "_v3_wheel_body_ids", None)
    if ids is None:
        ids = [asset.find_bodies(f"{leg}_wheel")[0][0] for leg in LEGS]
        env._v3_wheel_body_ids = ids
    p = asset.data.body_link_pos_w[:, ids] - asset.data.root_link_pos_w[:, None]
    q = asset.data.root_link_quat_w[:, None].expand(-1, 4, -1)
    return quat_apply_inverse(q.reshape(-1, 4), p.reshape(-1, 3)).reshape(-1, 4, 3)


def _leg_joint_ids(env, asset: "Entity"):
    ids = getattr(env, "_v3_leg_joint_ids", None)
    if ids is None:
        names = list(asset.joint_names)
        ht = [names.index(f"{l}_{j}_joint") for l in LEGS for j in ("hip", "thigh")]
        calf = [names.index(f"{l}_calf_joint") for l in LEGS]
        ids = env._v3_leg_joint_ids = (ht, calf)
    return ids


# --------------------------------------------------------------------------
# reward terms (positive magnitudes; sign comes from the weight)
# --------------------------------------------------------------------------
def stance_width(env, near_m: float = 0.30, far_m: float = 0.55,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Metres outside [near, far] of the front-pair and rear-pair lateral wheel
    spacing (base frame). Standing width is 0.395 m."""
    b = _wheel_pos_b(env, env.scene[asset_cfg.name])
    w = torch.stack([b[:, 0, 1] - b[:, 1, 1], b[:, 2, 1] - b[:, 3, 1]], dim=1)
    return ((near_m - w).clamp(min=0.0) + (w - far_m).clamp(min=0.0)).sum(dim=1)


def wheel_clearance(env, min_m: float = 0.25,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Metres by which same-side front/rear wheel centres (xy, base frame) come
    closer than ``min_m``. Wheel diameter is 0.172 m; standing gap 0.52 m."""
    b = _wheel_pos_b(env, env.scene[asset_cfg.name])[..., :2]
    d = torch.stack([(b[:, 0] - b[:, 2]).norm(dim=1), (b[:, 1] - b[:, 3]).norm(dim=1)], dim=1)
    return (min_m - d).clamp(min=0.0).sum(dim=1)


def joint_stop_proximity(env, margin: float = 0.1,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Radians inside the last ``margin`` before a hard stop, summed over the 12
    leg joints (wheels are unlimited)."""
    a = env.scene[asset_cfg.name]
    ht, calf = _leg_joint_ids(env, a)
    ids = ht + calf
    q = a.data.joint_pos[:, ids]
    lim = a.data.joint_pos_limits[:, ids]
    lo = (margin - (q - lim[..., 0])).clamp(min=0.0)
    hi = (margin - (lim[..., 1] - q)).clamp(min=0.0)
    return (lo + hi).sum(dim=1)


def joint_overspeed(env, frac: float = 0.9, which: str = "calf",
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum of |qd|/no_load - frac above zero: charges joint speed above
    ``frac`` of the motor's no-load speed (19.03 rad/s hip/thigh, 9.52 calf)."""
    a = env.scene[asset_cfg.name]
    ht, calf = _leg_joint_ids(env, a)
    ids, nl = (calf, CALF_NO_LOAD) if which == "calf" else (ht, HIP_THIGH_NO_LOAD)
    return (a.data.joint_vel[:, ids].abs() / nl - frac).clamp(min=0.0).sum(dim=1)


def track_ang_vel_z_lin(env, command_name: str, scale: float = 1.0,
                        asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """clamp(1 - |cmd_wz - wz| / scale, 0, 1): a slope everywhere, so a robot
    that does not turn at all still learns which way is better (the exp
    kernel at std 0.25 gave ~0 at a 0.5 rad/s miss)."""
    a = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = (cmd[:, 2] - a.data.root_link_ang_vel_b[:, 2]).abs()
    return (1.0 - err / scale).clamp(0.0, 1.0)


def low_speed_linear(env, command_name: str, min_width: float = 1.0, k: float = 0.3,
                     max_cmd: float = 8.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """1 - |cmd_x - v_x| / max(min_width, k*|cmd_x|) on moving forward commands.
    Linear, so every 0.1 m/s of shortfall costs the same near or far (the wide
    per-command exp kernel made being ~13% slow nearly free)."""
    a = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    width = (k * cmd.abs()).clamp(min=min_width)
    r = (1.0 - (cmd - a.data.root_link_lin_vel_b[:, 0]).abs() / width).clamp(0.0, 1.0)
    on = (cmd.abs() > 0.1) & (cmd.abs() <= max_cmd)
    return torch.where(on, r, torch.zeros_like(r))


def speed_beyond_rolling(env, command_name: str, v_roll: float = 3.2,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """clamp((v_x - v_roll) / (cmd - v_roll), 0, 1) for forward commands above
    v_roll + 0.2: linear credit for every m/s gained past rolling, up to the
    command (the exp kernel is nearly flat between 4.8 and 5.0 at a 5.8 cmd)."""
    a = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = a.data.root_link_lin_vel_b[:, 0]
    r = ((v - v_roll) / (cmd - v_roll).clamp(min=0.2)).clamp(0.0, 1.0)
    return torch.where(cmd > v_roll + 0.2, r, torch.zeros_like(r))


def cost_of_transport(env, command_name: str, v_floor: float = 0.5, clip: float = 3.0,
                      ease: tuple[float, float] = (3.5, 4.5), ease_to: float = 0.3,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """The PS's CoT, P / (m g v): sum over joints of |torque x joint speed|,
    over (whole-robot mass incl. payload x g x max(speed, v_floor)), capped.
    Eased linearly to ``ease_to`` between 3.5 and 4.5 m/s forward commands
    (the team's run 6: full price there taxed the leg strokes needed past the
    rolling ceiling); full price at every lower speed."""
    a = env.scene[asset_cfg.name]
    p = (a.data.qfrc_actuator * a.data.joint_vel).abs().sum(dim=1)
    bm = a.data.model.body_mass
    m = (bm[a.data.indexing.body_ids] if bm.ndim == 1 else bm[:, a.data.indexing.body_ids]).sum(dim=-1)
    v = a.data.root_link_lin_vel_b[:, :2].norm(dim=1).clamp(min=v_floor)
    cot = (p / (m * 9.81 * v)).clamp(max=clip)
    cmd = env.command_manager.get_command(command_name)
    return cot * (1.0 - (1.0 - ease_to) * _ramp(cmd[:, 0], *ease))


def stopping_speed(env, command_name: str, threshold: float = 0.1,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Planar speed left while the command is ~0 (stick released / standing).
    The tracking kernels have no slope at a zero command."""
    a = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    still = cmd[:, :2].norm(dim=1) < threshold
    v = a.data.root_link_lin_vel_b[:, :2].norm(dim=1)
    return torch.where(still, v, torch.zeros_like(v))


def heading_hold(env, command_name: str, clip: float = math.pi,
                 ramp: tuple[float, float] = (0.3, 0.6),
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """|heading_ref - heading| in radians, proportional to the deviation over
    the whole range, once moving. heading_ref is a WORLD heading that moves
    only by the commanded yaw (see SprintV3Command), so a deviation caused by
    an obstacle or a push stays charged until the robot turns back."""
    term = env.command_manager.get_term(command_name)
    a = env.scene[asset_cfg.name]
    err = wrap_to_pi(term.heading_ref - a.data.heading_w).abs().clamp(max=clip)
    cmd = env.command_manager.get_command(command_name)
    return err * _ramp(cmd[:, :2].norm(dim=1), *ramp)


class straight_line_bias:
    """exp(-(wz_f / sigma)^2) on straight commands, where wz_f is the yaw rate
    low-passed over ``tau_s``: the stroke-by-stroke wobble averages out and the
    steady bias -- what turns into drift -- remains. Paid only while the robot
    holds >= ``speed_gate`` of its command, so slowing down never earns it."""

    def __init__(self, cfg: "RewardTermCfg", env: "ManagerBasedRlEnv"):
        self.wz_f = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.wz_f.zero_()
        else:
            self.wz_f[env_ids] = 0.0

    def __call__(self, env, command_name: str, tau_s: float = 1.0, sigma_wz: float = 0.05,
                 ramp: tuple[float, float] = (0.3, 0.6), speed_gate: float = 0.85,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
        a = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        alpha = min(env.step_dt / tau_s, 1.0)
        self.wz_f += alpha * (a.data.root_link_ang_vel_b[:, 2] - self.wz_f)
        straight = (cmd[:, 2].abs() < 0.05) & (cmd[:, 1].abs() < 0.05)
        fast_enough = a.data.root_link_lin_vel_b[:, 0] >= speed_gate * cmd[:, 0]
        r = torch.exp(-torch.square(self.wz_f / sigma_wz))
        gate = _ramp(cmd[:, 0], *ramp) * (straight & fast_enough).float()
        return r * gate


def _body_ids(env, asset, attr: str, suffix: str):
    ids = getattr(env, attr, None)
    if ids is None:
        ids = [asset.find_bodies(f"{leg}_{suffix}")[0][0] for leg in LEGS]
        setattr(env, attr, ids)
    return ids


def _seg_seg_dist(p1, q1, p2, q2, eps: float = 1e-9) -> torch.Tensor:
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


# leg pairs that can touch: same side, across the front/rear pair, diagonals
_LEG_PAIRS = ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2))


def self_collision_proximity(env, min_m: float = 0.20,
                             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Self-collision penalty that works in TRAINING.

    xTerra's training collision config (contype=1, conaffinity=0 on every
    robot geom) disables robot-robot contacts in mjlab, so a contact sensor
    reads 0 there; the evaluator's dhav1w.xml (contype=conaffinity=1) does
    collide them (FL_wheel|RL_wheel at 6 m/s, model_9999). This measures the
    closest distance between the lower-leg segments (knee -> wheel centre) of
    every leg pair and charges the metres inside ``min_m`` -- before contact,
    so the policy gets a gradient. 0.20 m ~ two wheel radii (0.172) + margin;
    standing, the closest pair is 0.39 m apart.
    """
    a = env.scene[asset_cfg.name]
    knee = a.data.body_link_pos_w[:, _body_ids(env, a, "_v3_calf_ids", "calf_link")]
    foot = a.data.body_link_pos_w[:, _body_ids(env, a, "_v3_wheel_ids", "wheel")]
    pen = torch.zeros(env.num_envs, device=env.device)
    for i, j in _LEG_PAIRS:
        d = _seg_seg_dist(knee[:, i], foot[:, i], knee[:, j], foot[:, j])
        pen = pen + (min_m - d).clamp(min=0.0)
    return pen


def _wheel_grounded(env, sensor_name: str) -> torch.Tensor:
    s = env.scene[sensor_name]
    found = getattr(s.data, "found", None)
    if found is not None:
        return found.reshape(env.num_envs, 4, -1).any(dim=-1)
    return s.data.current_air_time <= 0.0


def coordinated_stroke(env, command_name: str, sensor_name: str = "wheels_ground_contact",
                       v_max: float = 3.5, sigma_z: float = 0.8,
                       body_ramp: tuple[float, float] = (3.2, 3.8),
                       cmd_ramp: tuple[float, float] = (3.4, 4.0),
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """The team's run-12/14 stroke reward: pays each GROUNDED wheel's real
    backward hub speed relative to the body (all leg joints together, so a
    thigh swing the knee cancels earns nothing), discounted by vertical hub
    speed (bobbing), averaged over all four legs (longer ground time earns
    more), normalised to [0, 1] by ``v_max``. Only once the BODY is past rolling
    speed: below it a backward hub velocity can just be the wheel braking.
    body speed = wheel rolling speed + hub sweep, so this is the thrust the
    3.44 m/s wheel ceiling cannot give."""
    a = env.scene[asset_cfg.name]
    ids = _body_ids(env, a, "_v3_wheel_ids", "wheel")
    p_rel = a.data.body_link_pos_w[:, ids] - a.data.root_link_pos_w[:, None]
    w = a.data.root_link_ang_vel_w[:, None].expand_as(p_rel)
    v_rel_w = a.data.body_link_lin_vel_w[:, ids] - (
        a.data.root_link_lin_vel_w[:, None] + torch.cross(w, p_rel, dim=-1))
    q = a.data.root_link_quat_w[:, None].expand(-1, 4, -1)
    v_rel = quat_apply_inverse(q.reshape(-1, 4), v_rel_w.reshape(-1, 3)).reshape(-1, 4, 3)
    back = (-v_rel[..., 0]).clamp(0.0, v_max) / v_max
    bob = torch.exp(-torch.square(v_rel[..., 2] / sigma_z))
    per_leg = back * bob * _wheel_grounded(env, sensor_name).float()
    cmd = env.command_manager.get_command(command_name)
    gate = _ramp(a.data.root_link_lin_vel_b[:, 0], *body_ramp) * _ramp(cmd[:, 0], *cmd_ramp)
    return per_leg.mean(dim=1) * gate


def _inner_terms():
    from . import go2_parity_rewards as gp
    from . import rewards as rw
    return {
        "wheel_air_dwell": rw.wheel_air_dwell,
        "wheel_touchdown_rate": rw.wheel_touchdown_rate,
        "joint_pos_penalty": rw.joint_pos_penalty,
        "joint_deviation_l1": gp.joint_deviation_l1,
        "ground_reaction_force_when_moving": rw.ground_reaction_force_when_moving,
    }


def speed_relaxed(env, inner: str, speed_cmd: str = "twist", relax: float = 0.8,
                  gate: tuple[float, float] = (2.5, 3.4), **params) -> torch.Tensor:
    """An existing penalty, scaled by 1 - relax * ramp(forward command, gate).

    Above the 3.44 m/s rolling ceiling extra speed needs leg strokes: wheels in
    the air, wheel touchdowns, legs away from the standing pose. Those
    penalties keep slow driving tidy but tax exactly the motion that adds speed
    (SprintV2 at 6 m/s paid -0.43 air-dwell, -0.39 leg-pose per step). The
    team's values: air-dwell / touchdowns relaxed 90 %, leg pose 80 %, hip
    deviation and ground force 50 %, ramping in between 2.5 and 3.4 m/s.
    Full strength below 2.5 m/s and when standing."""
    base = _inner_terms()[inner](env, **params)
    cmd_x = env.command_manager.get_command(speed_cmd)[:, 0]
    return base * (1.0 - relax * _ramp(cmd_x, *gate))


def stride_air_time(env, command_name: str, sensor_name: str = "wheels_ground_contact",
                    min_air: float = 0.1, max_air: float = 0.4,
                    cmd_ramp: tuple[float, float] = (1.0, 1.5),
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """POSITIVE stride incentive: at each wheel landing, pays
    clamp(air_time - min_air, 0, max_air - min_air) seconds -- a real recovery
    stride earns, a tiny hop does not, hanging in the air earns no more.
    Divided by step_dt so the weight is the pay per second of useful flight
    per landing. On from ~1.5 m/s commands: strokes are encouraged, never
    punished, at every moving speed (legged_gym / Rapid Locomotion feet-air-time,
    the team's stride_air_time)."""
    s = env.scene[sensor_name]
    first = s.compute_first_contact(env.step_dt).float()
    air = s.data.last_air_time
    pay = ((air - min_air).clamp(min=0.0, max=max_air - min_air) * first).sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    return pay / env.step_dt * _ramp(cmd[:, 0], *cmd_ramp)


def _com_vel_xy_and_cmd_dir(env, command_name: str, asset_cfg: SceneEntityCfg):
    from .rewards import _whole_body_com_state  # mass-weighted over every body (+payload)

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


def com_forward_progress(env, command_name: str, slack: float = 0.1, min_cmd: float = 0.5,
                         threshold: float = 0.1, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Whole-body COM velocity along the commanded direction, / max(|cmd|, min_cmd),
    capped at (1 + slack) x the command.

    Uses the TRUE whole-robot centre of mass (all bodies, payload included),
    not the trunk: a trunk that surges with each stroke while the legs drag
    behind earns nothing extra; only coordinated motion that carries the whole
    mass forward pays. Linear in speed up to the command, so every m/s of real
    progress is worth the same at 1 m/s or at 6 m/s; the cap means over-speeding
    and lunging earn nothing."""
    v_par, _, speed = _com_vel_xy_and_cmd_dir(env, command_name, asset_cfg)
    r = torch.minimum(v_par.clamp(min=0.0), (1.0 + slack) * speed) / speed.clamp(min=min_cmd)
    return torch.where(speed > threshold, r, torch.zeros_like(r))


def com_off_direction(env, command_name: str, threshold: float = 0.1,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """|whole-body COM velocity perpendicular to the commanded direction| (m/s):
    the sideways part of the mass's motion, i.e. drift and side-to-side sway."""
    _, v_perp, speed = _com_vel_xy_and_cmd_dir(env, command_name, asset_cfg)
    return torch.where(speed > threshold, v_perp, torch.zeros_like(v_perp))


# --------------------------------------------------------------------------
# curriculum: payload COM band and push strength, one ramp at a time
# --------------------------------------------------------------------------
def payload_disturbance_ramp(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    payload_event: str = "base_inertia",
    push_event: str = "push_robot",
    com_xy_start: float = 0.025,
    com_xy_end: float = 0.07,
    com_z_top_start: float = 0.10,
    com_z_top_end: float = 0.14,
    push_xy_start: float = 0.6,
    push_xy_end: float = 1.0,
    step: float = 0.05,
    healthy_fall: float = 0.08,
    retreat_fall: float = 0.20,
    ema: float = 0.02,
    cooldown_steps: int = 4800,
) -> dict[str, torch.Tensor]:
    """Robustness level rho in [0, 1] widening the payload COM band from
    (+-2.5 cm, z <= 10 cm) to the PS's (+-7 cm, z <= 14 cm), and the push from
    0.6 to 1.0 m/s (250 N x 0.1 s is ~0.76 m/s on 33 kg, ~1.1 on 23 kg).

    rho rises by ``step`` when the fleet fall EMA is under ``healthy_fall``,
    backs off when it exceeds ``retreat_fall``. ONE RAMP AT A TIME: rho only
    moves while the speed cap has been idle for ``cooldown_steps``, and it
    stamps ``term._ramp_last_step`` so sprint_two_fold holds the speed cap for
    the same cooldown after a robustness step.
    """
    term = env.command_manager.get_term(command_name)
    st = getattr(term, "_robust_state", None)
    # RESUME: same scheme as sprint_two_fold (env attribute _xt_speed* is saved
    # in checkpoints and restored by XTerraOnPolicyRunner).
    saved = getattr(env, "_xt_speed_robust", None)
    if st is None or saved is not st:
        if st is None:
            st = term._robust_state = {"rho": 0.0, "fall": 0.0, "last": -cooldown_steps}
        if isinstance(saved, dict):
            st.update(saved)
            if "ramp_last" in st:
                term._ramp_last_step = st["ramp_last"]
        env._xt_speed_robust = st
        _apply_rho(env, st["rho"], payload_event, push_event, com_xy_start, com_xy_end,
                   com_z_top_start, com_z_top_end, push_xy_start, push_xy_end)
    if env_ids is not None and len(env_ids) > 0:
        ids = env_ids[~term.is_probe_env[env_ids]] if hasattr(term, "is_probe_env") else env_ids
        if len(ids) == 0:
            ids = env_ids
        fall = float(env.termination_manager.terminated[ids].float().mean())
        st["fall"] += ema * (fall - st["fall"])
        stepc = env.common_step_counter
        speed_idle = stepc - getattr(term, "_sprint_state", {}).get("last_x", -10**9) >= cooldown_steps
        if stepc - st["last"] >= cooldown_steps:
            new = st["rho"]
            if st["fall"] > retreat_fall:
                new = max(0.0, st["rho"] - step)
            elif st["fall"] < healthy_fall and speed_idle:
                new = min(1.0, st["rho"] + step)
            if new != st["rho"]:
                st["rho"], st["last"] = new, stepc
                term._ramp_last_step = st["ramp_last"] = stepc
                _apply_rho(env, new, payload_event, push_event, com_xy_start, com_xy_end,
                           com_z_top_start, com_z_top_end, push_xy_start, push_xy_end)
    return {"rho": torch.tensor(st["rho"]), "robust_fall_rate": torch.tensor(st["fall"])}


def _apply_rho(env, rho, payload_event, push_event, xy0, xy1, z0, z1, p0, p1) -> None:
    em = env.event_manager

    def cfg_of(name):
        try:
            return em.get_term_cfg(name)
        except Exception:  # noqa: BLE001 - absent term: nothing to ramp
            return None

    xy = xy0 + rho * (xy1 - xy0)
    c = cfg_of(payload_event)
    if c is not None:
        c.params = {**c.params, "t1_range": (-xy, xy), "t2_range": (-xy, xy),
                    "t3_range": (c.params.get("t3_range", (-0.03, z0))[0], z0 + rho * (z1 - z0))}
    p = p0 + rho * (p1 - p0)
    c = cfg_of(push_event)
    if c is not None:
        vr = dict(c.params.get("velocity_range", {}))
        vr["x"], vr["y"] = (-p, p), (-p, p)
        c.params = {**c.params, "velocity_range": vr}


def payload_alpha_range(kg_min: float, kg_max: float, trunk_kg: float = 8.07906075):
    """pseudo_inertia's alpha band for an ADDED mass range on the base body.
    mass scales by e^{2 alpha}; the trunk in dhav1w.xml is 8.079 kg (env_cfgs'
    PAYLOAD_ALPHA_RANGE assumed 7.312 kg, which made its "+10 kg" +11.05 kg)."""
    f = lambda kg: 0.5 * math.log((trunk_kg + kg) / trunk_kg)  # noqa: E731
    return (f(kg_min), f(kg_max))


class biased_gyro:
    """IMU gyro reading + a constant per-episode bias (rad/s, per axis, uniform
    in +-``bias``), resampled at every reset. Added BEFORE the term's noise and
    scale (mjlab order: compute -> noise -> clip -> scale), so the policy sees
    what a real, imperfectly zeroed gyro would give. MEMS gyros typically keep
    ~0.1-1 deg/s (0.002-0.017 rad/s) of zero-rate offset after a power-on
    zero; the per-step noise (+-0.2 rad/s) averages out, a bias does not --
    integrated over a 20 s dash it is the heading error the heading-hold
    wrapper inherits. Actor only; the critic keeps the true rate."""

    def __init__(self, cfg, env):
        self.bias = torch.zeros(env.num_envs, 3, device=env.device)
        self.mag = float(cfg.params.get("bias", 0.01))
        self.reset(None)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        n = self.bias[env_ids].shape[0]
        self.bias[env_ids] = (torch.rand(n, 3, device=self.bias.device) * 2 - 1) * self.mag

    def __call__(self, env, sensor_name: str, bias: float = 0.01) -> torch.Tensor:
        return env.scene[sensor_name].data + self.bias
