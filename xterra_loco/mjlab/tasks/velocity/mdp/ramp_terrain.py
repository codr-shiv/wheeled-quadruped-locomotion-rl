"""Long straight ramps (curriculum v2 revised 2026-12-01, CURRICULUM_V2_PLAN.md section 6).

Why (SLOPE_ROOT_CAUSE.md, measured on S4S): on pyramid tiles a robot reaches the steep part only if it can already
climb it, the faces were <= ~4 m long, and steep slopes were 1.7 % of training steps. v2:

* ``HfRampTerrainCfg``: a ridge along the tile's x axis (the fall line), rising from a flat ``apron`` (z = 0) at both
  x edges to a flat crest of ``platform_width`` at the tile centre: z(dx) = tan * (L/2 - apron - max(|dx|, p/2)),
  clipped at 0. With 20 m tiles, a 1 m apron and a 1 m crest each face is 8.5 m long; neighbouring rows meet in a 2 m
  flat valley instead of a sharp V (up to 66 deg of direction change at 33 deg). Consecutive ramp columns of the same row have the same profile, so they join into one wide band; the
  rows (difficulty, along x) meet at z = 0. Slope rises with the terrain level (``slope_range`` = tangents).
* ``ramp_spawn`` (reset event, after reset_base): every robot on a ramp column starts ON a face at a random point,
  at the surface height of the analytic profile, body tilted to the face normal, heading along the fall line (up or
  down) with probability ``fall_line_share``, else random. Exposure no longer depends on current ability.
* ``ramp_tracker`` (step event): per ramp robot and episode, the distance commanded uphill, the distance actually
  driven uphill, and the zero-command time with the largest drift from where the stop began.
* ``terrain_levels_ramp`` (curriculum): ramp columns promote on "held or gained height": commanded >= ``min_up`` m
  uphill and drove >= ``promote_frac`` of it (capped at a face length), or (barely commanded uphill) stood >=
  ``hold_time`` s within ``hold_drift`` m. Demotion mirrors it (< ``demote_frac`` uphill, or a stop that drifted more
  than ``demote_drift``). Other columns: mjlab ``terrain_levels_vel`` with a FIXED promotion distance ``up_dist``
  (4 m = half the old 8 m tile), so the 20 m tiles do not change the obstacle curriculum.
* ``fix_hfield_orientation``: mjlab's heightfield terrains pass ``nrow = noise.shape[0]`` (the x pixels) while MuJoCo
  lays rows along y; harmless on square tiles, a 20 x 8 m tile would stretch rough terrain 2.5x along x. Wrapping a
  heightfield sub-terrain cfg in ``IsoHf`` transposes its data so x and y keep their resolution.

All ramp quantities are privileged (training only); the actor input is unchanged.
"""

from __future__ import annotations

import dataclasses
import math
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

RAMP_PREFIX = "slope_ramp"
_MIN_H = 1e-3


# --------------------------------------------------------------------------- geometry (pure)
def ramp_profile(dx: torch.Tensor | np.ndarray, tan, half: float, platform: float, apron: float = 0.0):
    """Surface height above the tile's z = 0 at offset dx from the tile centre (along the fall line)."""
    lib = torch if isinstance(dx, torch.Tensor) else np
    a = lib.abs(dx)
    m = lib.maximum(a, a * 0 + platform / 2.0) if lib is np else torch.clamp(a, min=platform / 2.0)
    h = tan * (half - apron - m)
    return lib.clip(h, 0.0, None) if lib is np else torch.clamp(h, min=0.0)


def ramp_height_grad(dx: torch.Tensor, tan: torch.Tensor, half: float, platform: float, apron: float = 0.0):
    """(dz relative to the crest, dz/dx) at offset dx from the tile centre."""
    on_face = (dx.abs() > platform / 2.0) & (dx.abs() < half - apron)
    dz = -tan * (dx.abs().clamp(min=platform / 2.0, max=half - apron) - platform / 2.0)
    gx = torch.where(on_face, -tan * torch.sign(dx), torch.zeros_like(dx))
    return dz, gx


def uphill_dir_x(dx: torch.Tensor, half: float, platform: float, apron: float = 0.0) -> torch.Tensor:
    """+1 / -1: the world x direction that goes uphill at dx (towards the crest); 0 on the crest, apron or off tile."""
    on_face = (dx.abs() > platform / 2.0) & (dx.abs() < half - apron)
    return torch.where(on_face, -torch.sign(dx), torch.zeros_like(dx))


# --------------------------------------------------------------------------- terrain
@dataclass(kw_only=True)
class HfRampTerrainCfg(SubTerrainCfg):
    """Ridge ramp along x (see module doc). ``slope_range``: (min, max) tangent over the difficulty."""

    slope_range: tuple[float, float]
    platform_width: float = 1.0
    apron: float = 1.0
    horizontal_scale: float = 0.2
    vertical_scale: float = 0.005
    base_thickness_ratio: float = 1.0

    def tan_at(self, difficulty: float) -> float:
        return float(self.slope_range[0] + difficulty * (self.slope_range[1] - self.slope_range[0]))

    def heights(self, difficulty: float) -> np.ndarray:
        """[ny, nx] surface heights in metres (MuJoCo order: rows along y, columns along x)."""
        nx = int(round(self.size[0] / self.horizontal_scale)) + 1
        ny = int(round(self.size[1] / self.horizontal_scale)) + 1
        x = np.linspace(-self.size[0] / 2.0, self.size[0] / 2.0, nx)
        row = ramp_profile(x, self.tan_at(difficulty), self.size[0] / 2.0, self.platform_width, self.apron)
        row = np.round(row / self.vertical_scale) * self.vertical_scale
        return np.tile(row[None, :], (ny, 1))

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        h = self.heights(difficulty)
        top = float(h.max())
        zmax = max(top, _MIN_H)
        norm = h / zmax if top > 0 else np.zeros_like(h)
        uid = uuid.uuid4().hex
        field = spec.add_hfield(name=f"hfield_ramp_{uid}",
                                size=[self.size[0] / 2.0, self.size[1] / 2.0, zmax,
                                      max(zmax * self.base_thickness_ratio, _MIN_H)],
                                nrow=h.shape[0], ncol=h.shape[1],
                                userdata=norm.flatten().astype(np.float32).tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                             pos=[self.size[0] / 2.0, self.size[1] / 2.0, 0.0], rgba=[0.45, 0.6, 0.45, 1.0])
        origin = np.array([self.size[0] / 2.0, self.size[1] / 2.0, top])   # crest centre
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)], flat_patches=None)


def iso_hf(sub: SubTerrainCfg) -> SubTerrainCfg:
    """Wrap a mjlab heightfield sub-terrain cfg so its data is laid out with rows along y (see module doc)."""
    base = type(sub)
    if getattr(base, "_xt_iso", False):
        return sub

    def function(self, difficulty, spec, rng):
        out = base.function(self, difficulty, spec, rng)
        for g in out.geometries:
            f = getattr(g, "hfield", None)
            if f is None:
                continue
            nr, nc = int(f.nrow), int(f.ncol)
            data = np.asarray(f.userdata, dtype=np.float32).reshape(nr, nc).T
            f.nrow, f.ncol = nc, nr
            f.userdata = data.flatten().tolist()
        return out

    cls = type(f"Iso{base.__name__}", (base,), {"function": function, "_xt_iso": True})
    cls = dataclass(kw_only=True)(cls)
    return cls(**{fl.name: getattr(sub, fl.name) for fl in dataclasses.fields(sub)})


# --------------------------------------------------------------------------- env helpers
def ramp_columns(env: "ManagerBasedRlEnv") -> list[int]:
    names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
    return [i for i, n in enumerate(names) if n.startswith(RAMP_PREFIX)]


def _ramp_cfg(env) -> HfRampTerrainCfg | None:
    g = env.scene.terrain.cfg.terrain_generator
    for n, s in g.sub_terrains.items():
        if n.startswith(RAMP_PREFIX):
            return s
    return None


def ramp_mask(env: "ManagerBasedRlEnv") -> torch.Tensor:
    m = getattr(env, "_xt_ramp_mask", None)
    if m is not None and m.shape[0] == env.num_envs:
        return m
    cols = ramp_columns(env)
    t = env.scene.terrain
    if not cols or getattr(t, "terrain_types", None) is None:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        m = torch.isin(t.terrain_types, torch.tensor(cols, device=t.terrain_types.device,
                                                     dtype=t.terrain_types.dtype)).to(env.device)
    env._xt_ramp_mask = m
    return m


def ramp_tan(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Per env: tangent of its ramp tile (0 off ramp columns)."""
    s = _ramp_cfg(env)
    if s is None:
        return torch.zeros(env.num_envs, device=env.device)
    t = env.scene.terrain
    rows = int(t.cfg.terrain_generator.num_rows)
    d = t.terrain_levels.float() / max(rows - 1, 1)
    tan = float(s.slope_range[0]) + d * (float(s.slope_range[1]) - float(s.slope_range[0]))
    return torch.where(ramp_mask(env), tan.to(env.device), torch.zeros_like(tan, device=env.device))


class ramp_spawn:
    """Reset event (after reset_base): ramp-column robots start on a face (see module doc). Sets env._xt_ramp_spawn."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        g = env.scene.terrain.cfg.terrain_generator
        self._half_x, self._half_y = float(g.size[0]) / 2.0, float(g.size[1]) / 2.0
        s = _ramp_cfg(env)
        self._plat = float(s.platform_width) if s is not None else 1.0
        self._apron = float(getattr(s, "apron", 0.0)) if s is not None else 0.0
        cols = ramp_columns(env)
        self._first, self._last = (min(cols), max(cols)) if cols else (-1, -1)
        env._xt_ramp_spawn = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids: torch.Tensor | None, margin_x: float = 0.6, margin_y: float = 1.0,
                 fall_line_share: float = 0.6, heading_jitter_deg: float = 15.0, asset_name: str = "robot"):
        from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_from_euler_xyz, quat_mul
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        env._xt_ramp_spawn[env_ids] = False
        on = ramp_mask(env)[env_ids]
        ids = env_ids[on]
        n = len(ids)
        if n == 0:
            return
        dev = env.device
        tan = ramp_tan(env)[ids]
        lo, hi = self._plat / 2.0 + 0.3, self._half_x - self._apron - margin_x
        dx = (lo + torch.rand(n, device=dev) * (hi - lo)) * torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        ly = self._half_y - margin_y
        u = torch.rand(n, device=dev)
        col = env.scene.terrain.terrain_types[ids].long()
        dy = (u * 2 - 1) * ly
        dy = torch.where(col == self._first, u * ly, dy)                     # band edges: keep to the inner side
        dy = torch.where((col == self._last) & (self._last != self._first), -u * ly, dy)
        dz, gx = ramp_height_grad(dx, tan, self._half_x, self._plat, self._apron)
        nrm = torch.stack([-gx, torch.zeros_like(gx), torch.ones_like(gx)], dim=-1)
        nrm = nrm / torch.linalg.norm(nrm, dim=-1, keepdim=True)
        a = env.scene[asset_name]
        d = a.data.default_root_state[ids].clone()
        ground = env.scene.env_origins[ids] + torch.stack([dx, dy, dz], dim=-1)
        pos = ground + d[:, 2:3] * nrm
        jit = math.radians(heading_jitter_deg)
        fl = torch.rand(n, device=dev) < fall_line_share
        yaw_fl = torch.where(torch.rand(n, device=dev) < 0.5, 0.0, math.pi) + (torch.rand(n, device=dev) * 2 - 1) * jit
        yaw = torch.where(fl, yaw_fl, (torch.rand(n, device=dev) * 2 - 1) * math.pi)
        q_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        axis = torch.cross(z, nrm, dim=-1)
        sin_a = torch.linalg.norm(axis, dim=-1)
        axis = torch.where(sin_a[:, None] > 1e-6, axis / sin_a.clamp_min(1e-9)[:, None],
                           torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3))
        q_tilt = quat_from_angle_axis(torch.atan2(sin_a, nrm[:, 2]), axis)
        q = quat_mul(q_tilt, quat_mul(q_yaw, d[:, 3:7]))
        a.write_root_state_to_sim(torch.cat([pos, q, torch.zeros(n, 6, device=dev)], dim=-1), ids)
        env._xt_ramp_spawn[ids] = True


def _cmd_world(env, command_name: str, asset_name: str = "robot") -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    q = env.scene[asset_name].data.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([cy * c[:, 0] - sy * c[:, 1], sy * c[:, 0] + cy * c[:, 1]], dim=-1), c


class ramp_tracker:
    """Step event: per-episode uphill / hold statistics of ramp robots (env._xt_ramp_stats, read by the curriculum)."""

    KEYS = ("up_cmd", "up_done", "still_time", "still_drift")

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        g = env.scene.terrain.cfg.terrain_generator
        self._half_x = float(g.size[0]) / 2.0
        s = _ramp_cfg(env)
        self._plat = float(s.platform_width) if s is not None else 1.0
        self._apron = float(getattr(s, "apron", 0.0)) if s is not None else 0.0
        n, dev = env.num_envs, env.device
        env._xt_ramp_stats = {k: torch.zeros(n, device=dev) for k in self.KEYS}
        self._anchor = torch.zeros(n, 2, device=dev)
        self._was_still = torch.zeros(n, dtype=torch.bool, device=dev)

    def __call__(self, env, env_ids=None, command_name: str = "twist", up_min: float = 0.3, still_thr: float = 0.1,
                 asset_name: str = "robot"):
        S = env._xt_ramp_stats
        fresh = env.episode_length_buf <= 0
        if bool(fresh.any()):
            for k in self.KEYS:
                S[k][fresh] = 0.0
            self._was_still[fresh] = False
        # every ramp-column robot, flat rows included: row 0 is flat (tan 0) and its robots must be able to promote
        # ("uphill" = towards the crest). 2026-12-01: a tan > 0.07 filter here kept every robot at row 0.
        m = ramp_mask(env)
        a = env.scene[asset_name]
        p = a.data.root_link_pos_w[:, :2]
        dx = p[:, 0] - env.scene.env_origins[:, 0]
        ux = uphill_dir_x(dx, self._half_x, self._plat, self._apron)
        cw, c = _cmd_world(env, command_name, asset_name)
        dt = env.step_dt
        c_up = cw[:, 0] * ux
        up = m & (c_up > up_min)
        S["up_cmd"] += torch.where(up, c_up * dt, torch.zeros_like(c_up))
        v_up = (a.data.root_link_lin_vel_w[:, 0] * ux).clamp(min=0.0)
        S["up_done"] += torch.where(up, v_up * dt, torch.zeros_like(v_up))
        still = m & (c[:, :3].abs() < still_thr).all(dim=-1)
        start = still & ~self._was_still
        self._anchor[start] = p[start]
        S["still_time"] += still.float() * dt
        drift = torch.linalg.norm(p - self._anchor, dim=-1)
        S["still_drift"] = torch.where(still, torch.maximum(S["still_drift"], drift), S["still_drift"])
        self._was_still = still


def ramp_level_moves(S: dict, min_up: float, face: float, promote_frac: float, demote_frac: float,
                     hold_time: float, hold_drift: float, demote_drift: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure rule on per-episode stats (see module doc) -> (move_up, move_down) bool tensors."""
    asked = S["up_cmd"] >= min_up
    need = torch.clamp(S["up_cmd"], max=face)
    climbed = asked & (S["up_done"] >= promote_frac * need)
    stood = S["still_time"] >= hold_time
    held = ~asked & stood & (S["still_drift"] <= hold_drift)
    up = climbed | held
    down = (asked & (S["up_done"] < demote_frac * need)) | (stood & (S["still_drift"] > demote_drift))
    return up, down & ~up


def terrain_levels_ramp(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str, up_dist: float = 4.0,
                        min_up: float = 2.0, promote_frac: float = 0.5, demote_frac: float = 0.25,
                        hold_time: float = 3.0, hold_drift: float = 0.5, demote_drift: float = 1.0,
                        asset_name: str = "robot") -> dict:
    """Terrain curriculum: ramp columns by ramp_level_moves, other columns by distance (fixed ``up_dist``)."""
    t = env.scene.terrain
    g = t.cfg.terrain_generator
    a = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    dist = torch.norm(a.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    up = dist > up_dist
    down = (dist < torch.norm(cmd[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5) & ~up
    S = getattr(env, "_xt_ramp_stats", None)
    on = ramp_mask(env)[env_ids]
    if S is not None and bool(on.any()):
        sub = {k: v[env_ids] for k, v in S.items()}
        s_ = _ramp_cfg(env)
        face = float(g.size[0]) / 2.0 - float(getattr(s_, "apron", 0.0)) - float(getattr(s_, "platform_width", 0.0)) / 2.0
        rup, rdown = ramp_level_moves(sub, min_up, face, promote_frac, demote_frac, hold_time,
                                      hold_drift, demote_drift)
        up = torch.where(on, rup, up)
        down = torch.where(on, rdown, down)
    if env.common_step_counter == 0:
        up, down = torch.zeros_like(up), torch.zeros_like(down)
    t.update_env_origins(env_ids, up, down)
    lv = t.terrain_levels.float()
    out = {"mean": lv.mean(), "max": lv.max()}
    names = list(g.sub_terrains)
    for i, nme in enumerate(names):
        mk = t.terrain_types == i
        if mk.any():
            out[nme] = lv[mk].mean()
    rm = ramp_mask(env)
    if bool(rm.any()):
        out["ramp_deg"] = torch.rad2deg(torch.atan(ramp_tan(env)[rm])).mean()
    return out


__all__ = ["HfRampTerrainCfg", "RAMP_PREFIX", "iso_hf", "ramp_profile", "ramp_height_grad", "uphill_dir_x",
           "ramp_columns", "ramp_mask", "ramp_tan", "ramp_spawn", "ramp_tracker", "ramp_level_moves",
           "terrain_levels_ramp"]
