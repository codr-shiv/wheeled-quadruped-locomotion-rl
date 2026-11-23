"""gallop_experiment terms (branch ``gallop_experiment``, warm start from CG 34,900).

User's four requests (2026-11-23):

1. Stable initial / standing stance. 34,900 at zero command with 10 kg sags to a front knee height
   of 0.197 m (default pose 0.241 m) and base 0.383 m (0.440): ``thigh_calf_hold`` charges the
   ACTUAL thigh / calf angles' distance from ``default_joint_pos`` while the command is ~0 and in
   the first ``settle_s`` of every episode, so the policy offsets its PD targets against the load.
2. CG lower bound clipped at its initial value (0.28 m) everywhere: no speed easing (``FAST_H_LO``
   off), band tables floored (``rl.cg_physics.CgBand``), and ``cg_below_floor`` terminates an
   episode whose true CG stays more than ``margin`` below the floor (the fall penalty applies).
3. Wheels kept in a safe fore-aft range. At 6 m/s 34,900 runs its front wheels 0.20 m behind the
   front hips (wheelbase 0.53 -> 0.41 m mean, 0.23 m min). ``wheel_fore_aft_range`` charges each
   wheel outside a per-leg window around its hip (base frame), ``wheelbase_min`` charges a
   same-side front-rear wheel distance below ``d_min``. Impact is handled by a compliant landing
   instead (``touchdown_impact``: vertical wheel speed at touchdown) rather than by tucking the
   front legs under the CG.
4. ``omni_push_impulse``: pushes from every direction (horizontal and full sphere, so also up and
   down), on the trunk at a random point, or on any hip / thigh / calf link, short impulses and
   longer shoves, magnitude from the robustness curriculum (rho).

All penalties ramp in over ``ramp_steps`` env steps from the first step of this process
(``_ramp``), so the warm-started gait is reshaped gradually instead of collapsing.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from . import cg_terms as cgt
from . import finetune10 as f10

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
LEGS = ("FL", "FR", "RL", "RR")
# Ramp value at the first step of this process (set by apply_gallop from CgCfg.gallop_ramp_start), so a
# resume part-way through the ramp continues from there instead of dropping the penalties to 0.
RAMP_START: float = 0.0


def _ramp(env, ramp_steps: int) -> float:
    """0 -> 1 linearly over ramp_steps env steps stepped in THIS process. Counts its own steps (one per
    new value of env.common_step_counter): a resume restores common_step_counter after the first call,
    so a difference against it would jump straight to 1."""
    c = int(env.common_step_counter)
    if getattr(env, "_xt_gallop_last_c", None) != c:
        env._xt_gallop_last_c = c
        env._xt_gallop_n = int(getattr(env, "_xt_gallop_n", -1)) + 1
    n = int(getattr(env, "_xt_gallop_n", 0))
    if ramp_steps <= 0:
        ramp_steps = int(getattr(env, "_xt_gallop_ramp_steps", 0))
        if ramp_steps <= 0:
            return 1.0
    else:
        env._xt_gallop_ramp_steps = int(ramp_steps)
    return float(min(1.0, max(0.0, RAMP_START + (1.0 - RAMP_START) * n / float(ramp_steps))))


def _standing(env, command_name: str, cmd_thr: float, settle_s: float) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    still = (cmd[:, :2].norm(dim=-1) < cmd_thr) & (cmd[:, 2].abs() < cmd_thr)
    early = env.episode_length_buf.float() * env.step_dt < settle_s
    return still | early


# --------------------------------------------------------------------------- 1. stance
def thigh_calf_hold(env, command_name: str = "twist", cmd_thr: float = 0.15, settle_s: float = 0.4,
                    std: float = 0.08, clip: float = 4.0, ramp_steps: int = 0,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_thigh_joint", ".*_calf_joint"))
                    ) -> torch.Tensor:
    """Sum over thigh + calf of min(((q - q_default) / std)^2, clip), while standing (command below
    cmd_thr) or in the first settle_s of the episode. Negative weight."""
    a = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dq = a.data.joint_pos[:, ids] - a.data.default_joint_pos[:, ids]
    pen = ((dq / std) ** 2).clamp(max=clip).sum(-1)
    return pen * _standing(env, command_name, cmd_thr, settle_s).float() * _ramp(env, ramp_steps)


def base_height_standing(env, target_m: float = 0.44, command_name: str = "twist", cmd_thr: float = 0.15,
                         settle_s: float = 0.4, std: float = 0.03, clip: float = 4.0, ramp_steps: int = 0
                         ) -> torch.Tensor:
    """min(((h_base - target) / std)^2, clip) below the target only (sagging), while standing.
    Height above the mean wheel-contact ground (cg_state). Negative weight."""
    a = env.scene["robot"]
    wid = f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")
    ground = a.data.body_link_pos_w[:, wid, 2].mean(1) - 0.086
    h = a.data.root_link_pos_w[:, 2] - ground
    pen = (((target_m - h) / std).clamp(min=0.0) ** 2).clamp(max=clip)
    return pen * _standing(env, command_name, cmd_thr, settle_s).float() * _ramp(env, ramp_steps)


# --------------------------------------------------------------------------- 2. CG floor
def cg_below_floor(env, floor_m: float = 0.28, margin_m: float = 0.03, steps: int = 3) -> torch.Tensor:
    """Termination: true CG height (incl. payload, above the wheel-contact ground) below
    floor_m - margin_m for ``steps`` consecutive control steps."""
    s = cgt.cg_state(env)
    low = s["h"] < (floor_m - margin_m)
    quiet = getattr(env, "_xt_push_quiet", None)  # a push (or its 0.3 s aftermath) may press the CG down
    if quiet is not None and quiet.shape[0] == low.shape[0]:
        low = low & (quiet <= 0)
    cnt = getattr(env, "_xt_cg_floor_cnt", None)
    if cnt is None or cnt.shape[0] != env.num_envs:
        cnt = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    cnt = torch.where(low, cnt + 1, torch.zeros_like(cnt))
    cnt = torch.where(env.episode_length_buf <= 1, torch.zeros_like(cnt), cnt)
    env._xt_cg_floor_cnt = cnt
    return cnt >= steps


# --------------------------------------------------------------------------- 3. wheel placement
def wheel_hip_dx(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(B, 4) wheel-centre x minus hip (thigh joint) x, in the base frame, FL FR RL RR."""
    a = env.scene[asset_cfg.name]
    wid = f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")
    tid = f10._body_ids(env, a, "_xt_gallop_thigh_ids", "thigh_link")
    q = a.data.root_link_quat_w
    B = q.shape[0]
    d_w = a.data.body_link_pos_w[:, wid] - a.data.body_link_pos_w[:, tid]
    d_b = quat_apply_inverse(q.unsqueeze(1).expand(B, 4, 4).reshape(-1, 4), d_w.reshape(-1, 3)).reshape(B, 4, 3)
    return d_b[..., 0]


def wheel_fore_aft_range(env, front: tuple[float, float] = (-0.06, 0.15), rear: tuple[float, float] = (-0.20, 0.04),
                         width: float = 0.03, clip: float = 4.0, ramp_steps: int = 0,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum over wheels of min(((distance outside [lo, hi]) / width)^2, clip); windows are wheel x
    minus hip x in the base frame (default stance: front +0.006, rear -0.084). Negative weight."""
    dx = wheel_hip_dx(env, asset_cfg)
    lo = torch.tensor([front[0], front[0], rear[0], rear[0]], device=env.device)
    hi = torch.tensor([front[1], front[1], rear[1], rear[1]], device=env.device)
    out = (lo - dx).clamp(min=0.0) + (dx - hi).clamp(min=0.0)
    return ((out / width) ** 2).clamp(max=clip).sum(-1) * _ramp(env, ramp_steps)


def wheelbase_min(env, d_min: float = 0.43, width: float = 0.03, clip: float = 4.0, ramp_steps: int = 0,
                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Same-side (FL-RL, FR-RR) wheel distance along base x below d_min (default 0.537 m):
    sum over sides of min(((d_min - d) / width)^2, clip). Negative weight."""
    dx = wheel_hip_dx(env, asset_cfg)
    hip_gap = 0.447  # front hip x - rear hip x (MJCF: +-0.2235)
    d_left = hip_gap + dx[:, 0] - dx[:, 2]
    d_right = hip_gap + dx[:, 1] - dx[:, 3]
    pen = ((d_min - d_left).clamp(min=0.0) / width) ** 2 + ((d_min - d_right).clamp(min=0.0) / width) ** 2
    return pen.clamp(max=2 * clip) * _ramp(env, ramp_steps)


def touchdown_impact(env, sensor_name: str = "wheels_ground_contact", v_free: float = 0.3, clip: float = 3.0,
                     ramp_steps: int = 0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Compliant landing: at each wheel's first contact, (downward wheel-centre speed - v_free)^2,
    clipped. Lands the stroke softly (knee gives) instead of tucking the front wheels under the CG."""
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    a = env.scene[asset_cfg.name]
    wid = f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")
    vz = a.data.body_link_lin_vel_w[:, wid, 2]
    hit = ((-vz) - v_free).clamp(min=0.0, max=clip)
    return (first * hit ** 2).sum(-1) * _ramp(env, ramp_steps)


def placement_monitor(env, env_ids, command_name: str = "twist") -> dict[str, torch.Tensor]:
    """Logged as Curriculum/gallop/*: wheel placement, standing posture, CG floor."""
    dx = wheel_hip_dx(env)
    s = cgt.cg_state(env)
    a = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    fast = cmd[:, 0] > 4.0
    still = (cmd[:, :2].norm(dim=-1) < 0.15) & (cmd[:, 2].abs() < 0.15)
    sel = lambda x, m: x[m] if bool(m.any()) else x  # noqa: E731
    wb = 0.447 + torch.minimum(dx[:, 0] - dx[:, 2], dx[:, 1] - dx[:, 3])
    kid = f10._body_ids(env, a, "_xt10_calf_ids", "calf_link")
    wid = f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")
    ground = a.data.body_link_pos_w[:, wid, 2].mean(1) - 0.086
    knee_front = (a.data.body_link_pos_w[:, kid[:2], 2] - ground.unsqueeze(1)).min(1).values
    return {
        "front_dx_mean_fast": sel(dx[:, :2].mean(1), fast).mean(),
        "rear_dx_mean_fast": sel(dx[:, 2:].mean(1), fast).mean(),
        "wheelbase_p05": torch.nanquantile(wb.float(), 0.05),
        "wheelbase_p05_fast": torch.nanquantile(sel(wb, fast).float(), 0.05),
        "knee_front_h_still": sel(knee_front, still).mean(),
        "cg_h_p01": torch.nanquantile(s["h"].float(), 0.01),
        "cg_below_floor_frac": (s["h"] < 0.28).float().mean(),
        "ramp": torch.tensor(_ramp(env, 0)),
    }


# --------------------------------------------------------------------------- 4. pushes from everywhere
class omni_push_impulse:
    """Push from any direction at many places. Per push, independently per env:

    * where: the trunk (prob. ``base_frac``) at a random point inside ``base_box`` (base frame, so
      the push also rolls / pitches / yaws the body), else one random hip / thigh / calf link at its
      COM, with the force scaled by ``leg_scale`` (the links are light);
    * direction: with prob. ``sphere_frac`` uniform over the whole sphere (up, down, any slant),
      else horizontal: lateral +-30 deg with prob. ``lateral_frac``, any heading otherwise;
    * how long: short impulse ``duration_s`` (the PS 250 N x 0.1 s) or, with prob. ``long_frac``, a
      longer shove ``long_duration_s`` at ``long_scale`` of the magnitude;
    * magnitude: ``force_range`` (written by the robustness curriculum, rho), N.

    Step event (same lifecycle as ``horizontal_push_impulse``; the curriculum finds it by the
    event name ``push_impulse``)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Entity = env.scene[asset_cfg.name]
        self._body_ids = list(asset_cfg.body_ids)
        names = [self._asset.body_names[i] for i in self._body_ids]
        self._base_k = names.index("base")
        self._leg_k = torch.tensor([k for k, n in enumerate(names) if n != "base"], device=env.device)
        self._nb = len(self._body_ids)
        self._num_envs = env.num_envs
        self._device = env.device
        self._step_dt = env.step_dt
        self._cooldown_s = cfg.params["cooldown_s"]
        self._time_remaining = torch.zeros(self._num_envs, device=self._device)
        self._active = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._interval_time_left = self._u(self._cooldown_s, self._num_envs)
        self._quiet = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        env._xt_push_quiet = self._quiet

    def _u(self, rng, n):
        lo, hi = rng
        return torch.rand(n, device=self._device) * (hi - lo) + lo

    def _clear(self, ids):
        z = torch.zeros((len(ids), self._nb, 3), device=self._device)
        self._asset.write_external_wrench_to_sim(z, z, env_ids=ids, body_ids=self._body_ids)

    def __call__(self, env, env_ids, force_range, duration_s, cooldown_s, asset_cfg, base_frac: float = 0.6,
                 leg_scale: float = 0.5, sphere_frac: float = 0.4, lateral_frac: float = 0.4,
                 long_frac: float = 0.2, long_duration_s=(0.3, 1.0), long_scale: float = 0.35,
                 base_box=((-0.25, 0.25), (-0.10, 0.10), (-0.05, 0.15)), ramp_steps: int = 0) -> None:
        del env_ids, asset_cfg, cooldown_s
        dt = self._step_dt
        self._quiet = (self._quiet - 1).clamp(min=0)
        env._xt_push_quiet = self._quiet
        # the new push kinds (3-D, leg links, long shoves) ease in with the gallop ramp; at 0 this is the
        # old trunk push (horizontal, short)
        r = _ramp(env, ramp_steps) if ramp_steps > 0 else 1.0
        sphere_frac, long_frac = sphere_frac * r, long_frac * r
        base_frac = 1.0 - (1.0 - base_frac) * r
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0.0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            self._clear(ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._u(self._cooldown_s, len(ids))
        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0.0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        dev = self._device
        # direction
        heading = self._asset.data.heading_w[ids]
        side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        lat = side * (0.5 * math.pi) + (torch.rand(n, device=dev) - 0.5) * (math.pi / 3.0)
        anyh = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
        ang = torch.where(torch.rand(n, device=dev) < lateral_frac, lat, anyh) + heading
        d = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        sph = torch.randn(n, 3, device=dev)
        sph = sph / sph.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        d = torch.where((torch.rand(n, device=dev) < sphere_frac).unsqueeze(-1), sph, d)
        # where
        on_base = torch.rand(n, device=dev) < base_frac
        leg_pick = self._leg_k[torch.randint(len(self._leg_k), (n,), device=dev)]
        k = torch.where(on_base, torch.full_like(leg_pick, self._base_k), leg_pick)
        # how long / how hard
        is_long = torch.rand(n, device=dev) < long_frac
        mag = self._u(force_range, n)
        mag = mag * torch.where(on_base, torch.ones_like(mag), torch.full_like(mag, leg_scale))
        mag = mag * torch.where(is_long, torch.full_like(mag, long_scale), torch.ones_like(mag))
        dur = torch.where(is_long, self._u(long_duration_s, n), self._u(duration_s, n))
        f = d * mag.unsqueeze(-1)
        forces = torch.zeros((n, self._nb, 3), device=dev)
        forces[torch.arange(n, device=dev), k] = f
        # trunk pushes act at a random point of the trunk box (torque = r x F about the COM)
        torques = torch.zeros_like(forces)
        box = torch.tensor(base_box, device=dev)
        off_b = box[:, 0] + torch.rand(n, 3, device=dev) * (box[:, 1] - box[:, 0])
        quat = self._asset.data.body_com_quat_w[ids][:, self._body_ids[self._base_k]]
        off_w = quat_apply(quat, off_b)
        tb = torch.cross(off_w, f, dim=-1) * on_base.float().unsqueeze(-1)
        torques[torch.arange(n, device=dev), self._base_k] = tb
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        self._time_remaining[ids] = dur
        self._quiet[ids] = (dur / dt).long() + int(round(0.3 / dt))
        self._active[ids] = True
        self._interval_time_left[ids] = self._u(self._cooldown_s, n) + dur

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        if not self._active[env_ids].any():
            return
        if isinstance(env_ids, slice):
            ids = self._active.nonzero(as_tuple=False).squeeze(-1)
        else:
            ids = env_ids[self._active[env_ids]]
        if len(ids) > 0:
            self._clear(ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
