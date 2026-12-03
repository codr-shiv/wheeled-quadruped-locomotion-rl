"""Speed-6 curriculum terms (rebuilt from the s4v_high_speed.md specification, user 2026-12-02 "Rebuild from doc").

Everything here is NEW and only used when a config carries `speed6: {enabled: true}` (configs/branches/speed6_*.yaml).
S0-S4V and every existing test / eval script are unchanged. Spec sections referenced as "doc 2.A.n" / "doc 2.B".

  dash_reset              doc 2.A.1  flat-strip 100 m dash episodes (event, reset)
  Speed6VelocityCommand   doc 2.A.1-2 dash commands, all-terrain speed lane, per-env ACS floors
  terrain_levels_box_mix  doc 2.A.5  a share of box-column resets on rows row_lo..9 (curriculum level kept apart)
  payload_privileged      doc 2.A.4  critic-only payload obs [d_mass / 10, (com - com0) * 10] (4 dims)
  stumble_reflex6         doc 2.B    stumble_reflex with frames=1 and rear anticipation
  impact_speed_relax      doc 2.B    sprint terms x impact_scale for hold_s after an edge strike at |vx_cmd| > 3.44
  sustained_torque_rms    doc 2.B    5 s EMA RMS of motor-side leg torque above frac x plateau
"""
from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp.commands import DeployRampVelocityCommand, DeployRampVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

LEGS = ("FL", "FR", "RL", "RR")


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested on CPU in tests/test_speed6.py).
# --------------------------------------------------------------------------- #
def acs_ceiling(vx: torch.Tensor, floor: torch.Tensor, delta: float) -> torch.Tensor:
    """ACS ceiling per env: max(vx, floor) + delta (floor per env: lane / dash / base)."""
    return torch.maximum(vx, floor) + delta


def ema_rms_penalty(ema_sq: torch.Tensor, frac: float, plateau: float) -> torch.Tensor:
    """sum_j relu(sqrt(ema_sq_j) - frac * plateau) / plateau."""
    return torch.clamp(torch.sqrt(ema_sq.clamp_min(0.0)) - frac * plateau, min=0.0).sum(dim=-1) / plateau


def impact_timer_step(timer: torch.Tensor, strike: torch.Tensor, fresh: torch.Tensor, hold_s: float,
                      dt_: float) -> torch.Tensor:
    t = torch.where(strike, torch.full_like(timer, hold_s), (timer - dt_).clamp_min(0.0))
    return torch.where(fresh, torch.zeros_like(t), t)


def mix_box_rows(levels: torch.Tensor, types: torch.Tensor, cols, frac: float, row_lo: int, rows: int,
                 gen=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Robots on `cols`: with probability frac a uniform row in row_lo..rows-1 instead of the curriculum row."""
    on = torch.zeros_like(types, dtype=torch.bool)
    for c in cols:
        on |= types == int(c)
    pick = on & (torch.rand(types.shape, device=types.device, generator=gen) < frac)
    rnd = torch.randint(int(row_lo), int(rows), types.shape, device=types.device, generator=gen).to(levels.dtype)
    return torch.where(pick, rnd, levels), pick


def rear_of_front(trig: torch.Tensor) -> torch.Tensor:
    """[B, 4] trigger mask (FL, FR, RL, RR) -> [B, 4] mask of the same-side rear legs of triggered front legs."""
    out = torch.zeros_like(trig)
    out[:, 2] = trig[:, 0]
    out[:, 3] = trig[:, 1]
    return out


# --------------------------------------------------------------------------- #
# Doc 2.A.1: flat dash episodes.
# --------------------------------------------------------------------------- #
class dash_reset:
    """Reset event, AFTER reset_base / tilt_gravity: robots whose terrain column is `column` ("flat", the 100 x 10 m
    strip) start, with probability p, at the strip's start (`back` m in), yaw ~ U(-yaw, yaw), level 0, untilted.
    env._xt_dash marks them for the episode (Speed6VelocityCommand gives them dash commands, heading 0)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        t = env.scene.terrain
        gen = t.cfg.terrain_generator
        self._col = list(gen.sub_terrains).index(cfg.params.get("column", "flat"))
        self._size_x = float(gen.size[0])
        self._g0 = float(torch.linalg.norm(torch.tensor(env.sim.mj_model.opt.gravity)))
        env._xt_dash = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids: torch.Tensor | None, p: float = 0.8, back: float = 3.0, yaw: float = 0.1,
                 column: str = "flat"):
        from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        env._xt_dash[env_ids] = False
        t = env.scene.terrain
        on = (t.terrain_types[env_ids] == self._col) & (torch.rand(env_ids.numel(), device=env.device) < p)
        ids = env_ids[on]
        if ids.numel() == 0:
            return
        env._xt_dash[ids] = True
        t.terrain_levels[ids] = 0
        o = t.terrain_origins[0, self._col]
        t.env_origins[ids] = o
        a = env.scene["robot"]
        st = a.data.default_root_state[ids].clone()
        st[:, 0] = o[0] - 0.5 * self._size_x + back
        st[:, 1] = o[1] + st[:, 1]
        st[:, 2] = o[2] + st[:, 2]
        z = torch.zeros(ids.numel(), device=env.device)
        q = quat_from_euler_xyz(z, z, (torch.rand(ids.numel(), device=env.device) * 2 - 1) * yaw)
        st[:, 3:7] = quat_mul(st[:, 3:7], q)
        st[:, 7:] = 0.0
        a.write_root_state_to_sim(st, env_ids=ids)
        if getattr(env, "_xt_tilt", None) is not None:   # undo tilt_gravity for dash robots (doc: skip tilt)
            import warp as wp
            g = wp.to_torch(env.sim.wp_model.opt.gravity)
            if g.shape[0] == env.num_envs:
                g[ids] = torch.tensor([0.0, 0.0, -self._g0], device=g.device)
            a.data.gravity_vec_w[ids] = torch.tensor([0.0, 0.0, -1.0], device=env.device)
            env._xt_tilt[ids] = 0.0


# --------------------------------------------------------------------------- #
# Doc 2.A.1-2: commands (dash, speed lane, per-env ACS floor).
# --------------------------------------------------------------------------- #
class Speed6VelocityCommand(DeployRampVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.is_lane_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_dash_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_gap_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _speed_lanes(self, env_ids: torch.Tensor) -> None:
        cap = float(self.cfg.ranges.lin_vel_x[1])
        n = env_ids.numel()
        dash = getattr(self._env, "_xt_dash", None)
        dash = dash[env_ids] if dash is not None else torch.zeros(n, dtype=torch.bool, device=self.device)
        self.is_dash_env[env_ids] = dash
        self.is_lane_env[env_ids] = False
        ids = env_ids[dash]
        if ids.numel():
            lo = min(float(self.cfg.dash_lo), cap)
            self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=self.device) * (cap - lo)
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = 0.0
            self.is_standing_env[ids] = False
            self.is_heading_env[ids] = True
            self.heading_target[ids] = 0.0
            self.is_atcap_env[ids] = False
            self.is_probe_env[ids] = False
            self.is_world_env[ids] = False
            self.vel_command_w[ids] = self.vel_command_b[ids]
        share = float(self.cfg.lane_share)
        if share <= 0.0:
            return
        c = self.vel_command_b[env_ids]
        turn = (c[:, 0].abs() < 1e-6) & (c[:, 1].abs() < 1e-6) & (c[:, 2].abs() > 0)
        free = ~dash & ~self.is_standing_env[env_ids] & ~self.is_world_env[env_ids] & ~turn
        sel = free & (torch.rand(n, device=self.device) < share)
        ids = env_ids[sel]
        if ids.numel():
            lo = min(float(self.cfg.lane_lo), cap)
            self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=self.device) * (cap - lo)
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_lane_env[ids] = True

    def _acs_clip(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._speed_lanes(env_ids)
        d = float(getattr(self.cfg, "acs_delta", 0.0))
        if d <= 0.0:
            return
        floor = torch.full((env_ids.numel(),), float(self.cfg.acs_floor), device=self.device)
        floor = torch.where(self.is_lane_env[env_ids], torch.full_like(floor, float(self.cfg.lane_lo)), floor)
        floor = torch.where(self.is_dash_env[env_ids], torch.full_like(floor, float(self.cfg.dash_lo)), floor)
        vx = self.robot.data.root_link_lin_vel_b[env_ids, 0]
        # wheel34 plan A: a share of resamples keeps the sampled command (an instant step, possibly far above the
        # robot's own speed): the large command gaps the organisers' fixed commands produce, otherwise never trained
        gap = torch.rand(env_ids.numel(), device=self.device) < float(getattr(self.cfg, "gap_share", 0.0))
        self.is_gap_env[env_ids] = gap
        clipped = torch.minimum(self.vel_command_b[env_ids, 0], acs_ceiling(vx, floor, d))
        self.vel_command_b[env_ids, 0] = torch.where(gap, self.vel_command_b[env_ids, 0], clipped)
        self.vel_command_w[env_ids, 0] = self.vel_command_b[env_ids, 0]


@dataclasses.dataclass(kw_only=True)
class Speed6VelocityCommandCfg(DeployRampVelocityCommandCfg):
    lane_share: float = 0.0
    lane_lo: float = 5.0
    dash_lo: float = 5.0
    gap_share: float = 0.0          # wheel34 plan A: share of resamples exempt from the ACS clip

    def build(self, env):
        return Speed6VelocityCommand(self, env)


def upgrade_to_speed6_command_cfg(env_cfg, lane_share: float, lane_lo: float, dash_lo: float) -> None:
    old = env_cfg.commands["twist"]
    assert isinstance(old, DeployRampVelocityCommandCfg), type(old)
    fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    env_cfg.commands["twist"] = Speed6VelocityCommandCfg(**fields, lane_share=float(lane_share),
                                                         lane_lo=float(lane_lo), dash_lo=float(dash_lo))


# --------------------------------------------------------------------------- #
# Doc 2.A.5: tall-box exposure.
# --------------------------------------------------------------------------- #
def terrain_levels_box_mix(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                           frac: float = 0.5, row_lo: int = 7, cols: tuple = ()) -> dict:
    """mjlab terrain_levels_vel on each robot's TRUE curriculum level (env._xt_box_curr_level), then a share `frac`
    of the box-column robots is placed on a uniform row in row_lo..num_rows-1 for this episode."""
    from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel
    t = env.scene.terrain
    cur = getattr(env, "_xt_box_curr_level", None)
    if cur is None or cur.shape != t.terrain_levels.shape:
        cur = t.terrain_levels.clone()
    t.terrain_levels[env_ids] = cur[env_ids]
    out = terrain_levels_vel(env, env_ids, command_name)
    cur[env_ids] = t.terrain_levels[env_ids]
    env._xt_box_curr_level = cur
    rows = int(t.cfg.terrain_generator.num_rows)
    lv, _ = mix_box_rows(t.terrain_levels[env_ids], t.terrain_types[env_ids], cols, frac, row_lo, rows)
    t.terrain_levels[env_ids] = lv
    t.env_origins[env_ids] = t.terrain_origins[t.terrain_levels[env_ids], t.terrain_types[env_ids]]
    return out


# --------------------------------------------------------------------------- #
# Doc 2.A.4: critic-only payload.
# --------------------------------------------------------------------------- #
class payload_privileged:
    """[d_mass / 10, (com - com0) * 10] of the trunk (the body the payload DR changes), 4 dims, critic only."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        local = a.find_bodies("base")[0][0]
        self._bid = int(a.indexing.body_ids[local])
        m = env.sim.mj_model
        self._m0 = float(m.body_mass[self._bid])
        self._c0 = torch.tensor(m.body_ipos[self._bid], dtype=torch.float32, device=env.device)

    def __call__(self, env) -> torch.Tensor:
        mass = env.sim.model.body_mass[:, self._bid]
        ipos = env.sim.model.body_ipos[:, self._bid]
        if mass.dim() == 0 or mass.shape[0] != env.num_envs:   # field not expanded per world: nominal
            mass = mass.expand(env.num_envs) if mass.dim() else torch.full((env.num_envs,), float(mass), device=env.device)
            ipos = ipos.expand(env.num_envs, 3)
        return torch.cat([((mass - self._m0) / 10.0)[:, None], (ipos - self._c0) * 10.0], dim=-1).float()


# --------------------------------------------------------------------------- #
# Doc 2.B: rewards.
# --------------------------------------------------------------------------- #
class stumble_reflex6(dt.stumble_reflex):
    """stumble_reflex (same detector, window, lift reward) with `frames` (doc: 1 = the first 20 ms tick) and
    rear_anticipation: a front-wheel trigger also opens the same-side rear leg's window (lift measured from its own
    axle height at that moment)."""

    def __call__(self, env, sensor_name, force_min=30.0, ratio=2.0, frames=1, window_s=0.3, h_target=0.12,
                 rear_anticipation=True):
        data = env.scene[sensor_name].data
        f = data.force_history.mean(dim=2) if data.force_history is not None else data.force
        f = f[:, self._wheel_order]
        fresh = (env.episode_length_buf <= 1)[:, None]
        self._count = torch.where(fresh, 0.0, self._count)
        self._timer = torch.where(fresh, 0.0, self._timer)
        stumble = dt.stumble_detect_value(f, force_min, ratio)
        self._count = torch.where(stumble, self._count + 1.0, torch.zeros_like(self._count))
        z = self._asset.data.site_pos_w[:, self._site_ids, 2]
        trig = (self._count >= frames) & (self._timer <= 0.0)
        if rear_anticipation:
            trig = trig | (rear_of_front(trig) & (self._timer <= 0.0))
        self._zref = torch.where(trig, z, self._zref)
        self._timer = torch.where(trig, torch.full_like(self._timer, window_s), (self._timer - self._dt).clamp_min(0.0))
        active = self._timer > 0.0
        env._xt_stumble_active = active
        lift = ((z - self._zref) / h_target).clamp(0.0, 1.0)
        return (lift * active.float()).sum(dim=1)


RELAX_KEYS = ("relax_sensor", "relax_hold_s", "relax_scale", "relax_force_min", "relax_tilt_deg", "relax_v_gate",
              "relax_command")


class impact_speed_relax:
    """Wraps a reward term: x impact_scale while an edge strike (dt.edge_strike: fn > force_min N, normal tilted
    > tilt_deg) happened within hold_s AND the forward command is above v_gate. One shared per-env timer per step."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = dict(cfg.params)
        inner = p.pop("inner")
        for k in RELAX_KEYS:
            p.pop(k, None)
        self._kw = p
        self._inner = inner(dataclasses.replace(cfg, func=inner, params=p), env) if isinstance(inner, type) else inner
        if getattr(env, "_xt_impact_timer", None) is None:
            env._xt_impact_timer = torch.zeros(env.num_envs, device=env.device)
            env._xt_impact_step = -1

    def __call__(self, env, inner=None, relax_sensor="wheels_edge_contact", relax_hold_s=1.2, relax_scale=0.2,
                 relax_force_min=30.0, relax_tilt_deg=45.0, relax_v_gate=_C.WHEEL_ROLL_LIMIT, relax_command="twist",
                 **kw):
        v = self._inner(env, **self._kw)
        step = int(env.common_step_counter)
        if env._xt_impact_step != step:
            strike = dt.edge_strike(env, relax_sensor, relax_force_min, relax_tilt_deg).reshape(env.num_envs, -1).any(dim=1)
            env._xt_impact_timer = impact_timer_step(env._xt_impact_timer, strike, env.episode_length_buf <= 1,
                                                     float(relax_hold_s), env.step_dt)
            env._xt_impact_step = step
        cmd = env.command_manager.get_command(relax_command)[:, 0]
        relax = (env._xt_impact_timer > 0) & (cmd > float(relax_v_gate))
        return v * torch.where(relax, torch.full_like(v, float(relax_scale)), torch.ones_like(v))


class sustained_torque_rms:
    """EMA (time constant window_s) of the squared motor-side leg torque (calves / KNEE_REDUCTION); penalty
    sum_j relu(sqrt(ema) - frac * XT_PLATEAU) / XT_PLATEAU. Brief bursts barely move a 5 s average."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        self._asset = a
        jid, names = a.find_joints((".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"), preserve_order=True)
        self._jid = list(jid)
        self._div = torch.tensor([_C.KNEE_REDUCTION if "calf" in n else 1.0 for n in names], device=env.device)
        self._ema = torch.zeros(env.num_envs, len(self._jid), device=env.device)
        env._xt_torque_rms = torch.zeros(env.num_envs, len(self._jid), device=env.device)

    def __call__(self, env, frac: float = 0.5, window_s: float = 5.0):
        tau = self._asset.data.qfrc_actuator[:, self._jid] / self._div
        al = min(env.step_dt / float(window_s), 1.0)
        fresh = (env.episode_length_buf <= 1)[:, None]
        ema = (1 - al) * self._ema + al * tau.square()
        self._ema = torch.where(fresh, tau.square(), ema)
        env._xt_torque_rms = torch.sqrt(self._ema)
        return ema_rms_penalty(self._ema, float(frac), _C.XT_PLATEAU)


# --------------------------------------------------------------------------- #
# Wheel top-speed change (xTerra hardware notice 2026-12-03: actual max wheel speed 33-35 rad/s, was 40).
# Fine-tune from X2: the wheel top speed W is lowered a little every iteration (start -> [lo, hi] over anneal_iters),
# then held. Each reset gives every robot its own W ~ U(band) and one of two equivalent plants for it:
#   damping:  wheel dof_damping = b(W), v_nl = 45                  (W = free-spin balance with more viscous loss)
#   vnl:      wheel dof_damping = ADR's (MJCF x scale), v_nl = v(W, b)   (W = free-spin balance with a slower motor)
# Both put the free-spin balance 14 (1 - w / v_nl) = frictionloss + b w exactly at W for THIS robot, so the policy
# sees both laws an evaluator might implement and the sampled W is the robot's true top speed (the band already
# carries the spread ADR's +-15 % wheel damping gave before; at b(34) that jitter alone would move W by +-1.2 rad/s). Every reward / command gate placed at the old rolling limit
# (3.44 m/s) moves in lockstep to W_c x 0.086 (W_c = band centre); the gates 3.0 m/s just below it scale with it.
# --------------------------------------------------------------------------- #
WHEEL_SAT = float(_C.WHEEL_SATURATION_EFFORT)
WHEEL_VNL = float(_C.WHEEL_NO_LOAD_SPEED)
WHEEL_FLOSS = float(_C.WHEEL_JOINT_FRICTIONLOSS)
OLD_ROLL = float(_C.WHEEL_ROLL_LIMIT)          # 3.44 m/s (the constants stay at 40 rad/s; this branch moves it)
OLD_BAND_LO = 3.0                             # v_lo / v_wheel_target just below the old rolling limit
ROLL_KEYS_LO = ("v_lo", "v_wheel_target")


def wheel_damping_for_w(w, sat: float = WHEEL_SAT, vnl: float = WHEEL_VNL, floss: float = WHEEL_FLOSS):
    """Viscous wheel damping b with free-spin balance sat (1 - w / vnl) = floss + b w at w."""
    return (sat * (1.0 - w / vnl) - floss) / w


def wheel_vnl_for_w(w, b, sat: float = WHEEL_SAT, floss: float = WHEEL_FLOSS):
    """No-load speed v_nl with free-spin balance sat (1 - w / v_nl) = floss + b w at w (damping b kept)."""
    return w / (1.0 - (floss + b * w) / sat)


def wheel_band(step: int, start: float, lo: float, hi: float, anneal_iters: int, steps_per_iter: int):
    """(w_lo, w_hi, frac): the band moves linearly from [start, start] to [lo, hi] over anneal_iters iterations."""
    n = int(anneal_iters) * int(steps_per_iter)
    frac = 1.0 if n <= 0 else min(max(float(step) / n, 0.0), 1.0)
    return start + (lo - start) * frac, start + (hi - start) * frac, frac


def roll_gates(frac: float, start: float, lo: float, hi: float, radius: float = _C.DHAV1W_WHEEL_RADIUS):
    """(rolling gate, gate just below it) for the band centre at frac: 3.44 / 3.0 at 40 rad/s."""
    w = start + (0.5 * (lo + hi) - start) * frac
    roll = w * radius
    return roll, OLD_BAND_LO * roll / OLD_ROLL


def _param_chain(term_cfg):
    """[cfg.params, wrapper._kw, ...] down a wrapper chain (slope_scaled / impact_speed_relax keep the inner
    term's kwargs in `_kw`), and the innermost callable."""
    dicts, f = [term_cfg.params], term_cfg.func
    while hasattr(f, "_kw") and hasattr(f, "_inner"):
        dicts.append(f._kw)
        f = f._inner
    return dicts, f


def collect_roll_gates(env) -> list:
    """Every (dict, key, kind) that holds a rolling-limit gate: float params equal to 3.44 ('roll'), v_lo /
    v_wheel_target equal to 3.0 ('lo'), including signature defaults the config never set (written in explicitly),
    plus the command's ACS floor."""
    import inspect
    out = []
    rm = env.reward_manager
    for cfg in rm._term_cfgs:
        dicts, inner = _param_chain(cfg)
        try:
            sig = inspect.signature(inner)
            for name, p in sig.parameters.items():
                if isinstance(p.default, float) and name not in dicts[-1] and (
                        abs(p.default - OLD_ROLL) < 1e-6 or (name in ROLL_KEYS_LO and abs(p.default - OLD_BAND_LO) < 1e-6)):
                    for d in dicts:
                        d[name] = p.default
        except (TypeError, ValueError):
            pass
        for d in dicts:
            for k, v in list(d.items()):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                if abs(float(v) - OLD_ROLL) < 1e-6:
                    out.append((d, k, "roll"))
                elif k in ROLL_KEYS_LO and abs(float(v) - OLD_BAND_LO) < 1e-6:
                    out.append((d, k, "lo"))
    cm = env.command_manager.get_term("twist")
    if abs(float(getattr(cm.cfg, "acs_floor", 0.0)) - OLD_ROLL) < 1e-6:
        out.append((cm.cfg, "acs_floor", "roll"))
    return out


def _set(holder, key, v):
    if isinstance(holder, dict):
        holder[key] = v
    else:
        setattr(holder, key, v)


class wheel_limit_reset:
    """Reset event, registered LAST (after xt_adr_sample, which writes dof_damping = default x ADR scale)."""

    from mjlab.managers.event_manager import RecomputeLevel as _RL
    model_fields = ("dof_damping",)
    recompute = _RL.none

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        robot = env.scene["robot"]
        jl, names = robot.find_joints(".*_wheel_joint", preserve_order=True)
        self._dofs = robot.indexing.joint_v_adr[torch.tensor(jl, device=robot.indexing.joint_v_adr.device)].to(env.device)
        self._b0 = env.sim.get_default_field("dof_damping")[self._dofs].clone().to(env.device)   # MJCF 0.0339
        acts = [a for a in robot._actuators if any("wheel" in n for n in a._target_names)]
        assert len(acts) == 1 and acts[0].velocity_limit_motor is not None, "one DcMotor wheel actuator expected"
        self._act = acts[0]
        n, k = env.num_envs, len(jl)
        self._scale = torch.ones(n, k, device=env.device)
        self._written = self._b0.expand(n, k).clone()
        env._xt_wheel_w = torch.full((n,), WHEEL_VNL, device=env.device)
        env._xt_wheel_vnl_mode = torch.zeros(n, dtype=torch.bool, device=env.device)
        env._xt_wheel_frac = 0.0
        self._gates = None
        self._last_frac = -1.0

    def _retarget(self, env, frac, start, lo, hi):
        if self._gates is None:
            self._gates = collect_roll_gates(env)
        roll, band_lo = roll_gates(frac, start, lo, hi)
        for holder, key, kind in self._gates:
            _set(holder, key, float(roll if kind == "roll" else band_lo))
        env._xt_wheel_roll = roll

    def __call__(self, env, env_ids, start: float = 40.0, lo: float = 33.0, hi: float = 35.0, anneal_iters: int = 300,
                 steps_per_iter: int = 24, p_vnl: float = 0.5):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        w_lo, w_hi, frac = wheel_band(int(env.common_step_counter), start, lo, hi, anneal_iters, steps_per_iter)
        env._xt_wheel_frac = frac
        if abs(frac - self._last_frac) > 1e-4:
            self._retarget(env, frac, start, lo, hi)
            self._last_frac = frac
        if env_ids.numel() == 0:
            return
        m = env.sim.model
        ei = env_ids.reshape(-1, 1)
        cur = m.dof_damping[ei, self._dofs]
        # ADR's damping scale (it rewrote dof_damping this reset) or the one stored at the last reset (it did not)
        fresh = (cur - self._written[env_ids]).abs() > 1e-9
        self._scale[env_ids] = torch.where(fresh, (cur / self._b0).clamp(0.5, 2.0), self._scale[env_ids])
        s = self._scale[env_ids]
        w = w_lo + torch.rand(env_ids.numel(), device=env.device) * (w_hi - w_lo)
        vnl_mode = torch.rand(env_ids.numel(), device=env.device) < float(p_vnl)
        b_nom = self._b0 * s                                              # ADR-scaled MJCF damping
        b_damp = wheel_damping_for_w(w)[:, None].expand_as(s)
        b = torch.where(vnl_mode[:, None], b_nom, b_damp)
        vnl = torch.where(vnl_mode[:, None], wheel_vnl_for_w(w[:, None], b_nom), torch.full_like(b, WHEEL_VNL))
        m.dof_damping[ei, self._dofs] = b
        self._written[env_ids] = b
        self._act.velocity_limit_motor[env_ids] = vnl
        env._xt_wheel_w[env_ids] = w
        env._xt_wheel_vnl_mode[env_ids] = vnl_mode


def wheel_limit_log(env, env_ids, **_) -> dict:
    """Curriculum logger: anneal progress, current rolling gate, mean sampled wheel top speed."""
    w = getattr(env, "_xt_wheel_w", None)
    return {"frac": float(getattr(env, "_xt_wheel_frac", 0.0)), "roll_gate": float(getattr(env, "_xt_wheel_roll", OLD_ROLL)),
            "w_mean": float(w.mean()) if w is not None else 0.0}


# --------------------------------------------------------------------------- #
# wheel34 plan B (docs/handover/e2e_live/WHEEL34_IMPROVEMENT_PLAN.md 3.B): a thigh-led rear sweep.
# m400 @ 34 rad/s, 0 kg, cmd 6.5: rear knee p95 1.15 of its zero-torque speed (34 % torque-saturated), rear thigh
# 0.32; the leg stroke adds ~3.0 m/s on both wheel limits, so it did not get faster for the slower wheels.
# --------------------------------------------------------------------------- #
def thigh_legs_value(dq_thigh: torch.Tensor, cap: float, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean over legs (FL, FR, RL, RR) of min(|dq_thigh| / w0, cap)."""
    v = torch.clamp(dq_thigh.abs() / _C.XT_ZERO_SPEED, max=cap)
    return (v * weights).sum(dim=-1) / weights.sum()


def knee_wall_value(dq_calf: torch.Tensor, thr: float) -> torch.Tensor:
    """sum over calves of relu(|dq| / knee zero-torque speed - thr): only the part of the speed past thr."""
    return torch.clamp(dq_calf.abs() / _C.KNEE_NO_LOAD_SPEED - thr, min=0.0).sum(dim=-1)


def sweep_match_value(v_hub_x: torch.Tensor, omega: torch.Tensor, grounded: torch.Tensor, radius: float,
                      sigma: float) -> torch.Tensor:
    """Mean over grounded wheels of exp(-(v_hub_x - |omega| r)^2 / sigma^2): the hub moves over the ground at the
    wheel's rim speed (rolls without braking or spinning), whatever the command; 0 with no wheel grounded."""
    k = torch.exp(-((v_hub_x - omega.abs() * radius) ** 2) / sigma ** 2) * grounded.float()
    return k.sum(dim=-1) / grounded.float().sum(dim=-1).clamp_min(1.0)


class thigh_drive_legs:
    """thigh_drive per leg with leg weights (rear x2 by default), paid while cmd > gate_v (the rolling limit)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        self._asset = a
        self._j = [a.find_joints(f"{l}_thigh_joint")[0][0] for l in LEGS]
        self._w = torch.tensor(cfg.params.get("weights", (1.0, 1.0, 2.0, 2.0)), dtype=torch.float32, device=env.device)

    def __call__(self, env, cap: float = 0.45, gate_v: float = _C.WHEEL_ROLL_LIMIT, weights=(1.0, 1.0, 2.0, 2.0),
                 command_name: str = "twist"):
        v = thigh_legs_value(self._asset.data.joint_vel[:, self._j], cap, self._w)
        return v * (env.command_manager.get_command(command_name)[:, 0] > float(gate_v)).float()


class knee_wall:
    """Penalty (negative weight) on calf speed past thr x its zero-torque speed, while cmd > gate_v."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        self._asset = a
        self._j = [a.find_joints(f"{l}_calf_joint")[0][0] for l in LEGS]

    def __call__(self, env, thr: float = 0.9, gate_v: float = _C.WHEEL_ROLL_LIMIT, command_name: str = "twist"):
        v = knee_wall_value(self._asset.data.joint_vel[:, self._j], thr)
        return v * (env.command_manager.get_command(command_name)[:, 0] > float(gate_v)).float()


class sweep_match:
    """Grounded wheels roll at their own rim speed (hub ground speed along the body x axis = |omega| r), while
    cmd > gate_v: the leg sweeps the hub back by exactly v_body - omega r, so the wheel neither brakes nor spins."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        self._asset = a
        self._wj = [a.find_joints(f"{l}_wheel_joint")[0][0] for l in LEGS]
        self._wb = [a.find_bodies(f"{l}_wheel")[0][0] for l in LEGS]
        sensor = env.scene[cfg.params.get("sensor_name", "wheels_ground_contact")]
        names = list(getattr(sensor, "primary_names", [])) or [f"{l}_wheel_collision" for l in LEGS]
        self._order = [next(i for i, n in enumerate(names) if n.split("/")[-1].startswith(l)) for l in LEGS]

    def __call__(self, env, sensor_name: str = "wheels_ground_contact", sigma: float = 0.5,
                 gate_v: float = _C.WHEEL_ROLL_LIMIT, radius: float = _C.DHAV1W_WHEEL_RADIUS, command_name: str = "twist"):
        from mjlab.utils.lab_api.math import quat_apply_inverse
        a = self._asset
        found = env.scene[sensor_name].data.found
        grounded = found.reshape(found.shape[0], -1)[:, self._order] > 0
        vw = a.data.body_link_lin_vel_w[:, self._wb]                                   # [B, 4, 3]
        q = a.data.root_link_quat_w[:, None, :].expand(-1, len(LEGS), -1)
        v_hub_x = quat_apply_inverse(q.reshape(-1, 4), vw.reshape(-1, 3)).reshape(-1, len(LEGS), 3)[..., 0]
        v = sweep_match_value(v_hub_x, a.data.joint_vel[:, self._wj], grounded, float(radius), float(sigma))
        return v * (env.command_manager.get_command(command_name)[:, 0] > float(gate_v)).float()
