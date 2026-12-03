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

    def _acs_clip(self, env_ids: torch.Tensor, skip: torch.Tensor | None = None) -> None:
        if env_ids.numel() == 0:
            return
        self._speed_lanes(env_ids)   # lanes for every env; ``skip`` (acs_free_envs) only leaves the clip out
        d = float(getattr(self.cfg, "acs_delta", 0.0))
        if d <= 0.0:
            return
        if skip is not None:
            env_ids = env_ids[~skip]
            if env_ids.numel() == 0:
                return
        floor = torch.full((env_ids.numel(),), float(self.cfg.acs_floor), device=self.device)
        floor = torch.where(self.is_lane_env[env_ids], torch.full_like(floor, float(self.cfg.lane_lo)), floor)
        floor = torch.where(self.is_dash_env[env_ids], torch.full_like(floor, float(self.cfg.dash_lo)), floor)
        vx = self.robot.data.root_link_lin_vel_b[env_ids, 0]
        self.vel_command_b[env_ids, 0] = torch.minimum(self.vel_command_b[env_ids, 0], acs_ceiling(vx, floor, d))
        self.vel_command_w[env_ids, 0] = self.vel_command_b[env_ids, 0]


@dataclasses.dataclass(kw_only=True)
class Speed6VelocityCommandCfg(DeployRampVelocityCommandCfg):
    lane_share: float = 0.0
    lane_lo: float = 5.0
    dash_lo: float = 5.0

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
# Wheel top-speed hardware change (organisers 2026-12-03: "vary your max wheel speed (actual, not no load) between
# 33 rad/s and 35 rad/s ... just decrease the max speed of the wheel per iteration by some amount").
# The wheel's actual top speed is where the wheel motor's available torque (stall 14 N*m, no-load 45 rad/s, linear)
# equals its passive losses: frictionloss 0.2 N*m + viscous damping b * w (dhav1w_constants.WHEEL_JOINT_DAMPING
# derives b for 40 rad/s). For a top speed w: b(w) = (14 (1 - w / 45) - 0.2) / w. Same law as the evaluation tools'
# scripts/_wheel_limit.py (XT_WHEEL_W).
# --------------------------------------------------------------------------- #
def wheel_damping_for(w):
    """Viscous wheel damping [N*m*s/rad] that puts the free-spin balance at top speed w [rad/s]."""
    return (_C.WHEEL_SATURATION_EFFORT * (1.0 - w / _C.WHEEL_NO_LOAD_SPEED) - _C.WHEEL_JOINT_FRICTIONLOSS) / w


def wheel_band(it: float, start: float, lo: float, hi: float, anneal_iters: float) -> tuple[float, float]:
    """Top-speed band at training iteration `it`: linear from (start, start) to (lo, hi) over anneal_iters, then held."""
    f = min(max(float(it) / float(anneal_iters), 0.0), 1.0) if anneal_iters > 0 else 1.0
    return start - (start - lo) * f, start - (start - hi) * f


from mjlab.managers.event_manager import requires_model_fields  # noqa: E402


@requires_model_fields("dof_damping")
def wheel_limit_damping(env, env_ids, start: float = 40.0, lo: float = 32.0, hi: float = 36.0,
                        anneal_iters: float = 400.0, steps_per_iter: int = 24):
    """Reset event (after xt_adr_sample): every resetting robot draws one top speed PER WHEEL from the current band
    and gets the wheel damping for it, times the ADR joint-damping scale the robot just drew (ADR wrote
    default x scale into every dof at this reset)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    robot = env.scene["robot"]
    widx = [i for i, n in enumerate(robot.joint_names) if n.endswith("wheel_joint")]
    dofs = robot.indexing.joint_v_adr.to(env.device)[widx]
    a, b = wheel_band(int(env.common_step_counter) / steps_per_iter, start, lo, hi, anneal_iters)
    w = a + (b - a) * torch.rand(len(env_ids), len(widx), device=env.device)
    m = env.sim.model
    rows = env_ids.reshape(-1, 1)
    default = env.sim.get_default_field("dof_damping")[dofs].unsqueeze(0)
    scale = m.dof_damping[rows, dofs] / default
    m.dof_damping[rows, dofs] = wheel_damping_for(w) * scale
    env._xt_wheel_band = (a, b)


# reward / curriculum / command parameters gated at the pure-rolling limit (wheel top speed x wheel radius)
ROLL_KEYS = ("v0", "gate_v", "relax_v_gate", "v_hi")


def retarget_roll_limit(cfg, roll: float, keep_acs_floor: bool = False) -> list[str]:
    """Move every rolling-limit gate of the built env from WHEEL_ROLL_LIMIT (40 rad/s x 0.086 = 3.44 m/s) to `roll`,
    and scale the two gates set just below it (joint_pos_penalty v_lo 3.0, stroke_headroom v_wheel_target 3.0) by
    the same ratio. Returns what changed (for the log / tests)."""
    old = float(_C.WHEEL_ROLL_LIMIT)
    r = roll / old
    done = []
    for kind, terms in (("rewards", cfg.rewards), ("curriculum", cfg.curriculum)):
        for name, t in terms.items():
            for k, v in list((t.params or {}).items()):
                if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v - old) < 1e-6 and (
                        k in ROLL_KEYS or k == "x_band_from"):
                    t.params[k] = roll
                    done.append(f"{kind}.{name}.{k}")
                elif (name, k) in (("joint_pos_penalty", "v_lo"), ("stroke_headroom", "v_wheel_target")):
                    t.params[k] = float(v) * r
                    done.append(f"{kind}.{name}.{k}")
    tw = cfg.commands["twist"]
    if not keep_acs_floor and abs(float(getattr(tw, "acs_floor", 0.0)) - old) < 1e-6:   # keep: steps from rest to 4.44
        tw.acs_floor = roll
        done.append("commands.twist.acs_floor")
    return done
