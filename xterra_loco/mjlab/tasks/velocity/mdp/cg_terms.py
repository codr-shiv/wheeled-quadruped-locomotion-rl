"""CG task terms (``...-TwoFold-CG``; ``CG_IMPLEMENTATION_PLAN.md``).

Everything here reads the TRUE simulator state (privileged): the CG-predictor labels,
the critic's extra inputs, the CG rewards and the monitor. Nothing here reaches the
actor; the actor's view of the same quantities is ``rl/cg_physics.py`` (formulas on its
own input) plus the learned predictor P2.

Stage control: ``CgPPO`` writes ``env._xt_speed_cg = {"phase": 0|1|2, "ft_iters": n}``
(0 = predictor warm-up, 1 = critic warm-up, 2 = fine-tune). The new reward terms are
off in phase 0, the lean target ramps over the first fine-tune iterations, and the speed
curriculum only moves in phase 2. The ``_xt_speed`` prefix makes the runner persist it.

CG band: ``env._xt_cg_band`` (``rl.cg_physics.CgBand``), loaded from the JSON file in
``$XTERRA_CG_BAND`` when set (written by ``scripts/cg_band_watch.py`` during training) and
re-read when the file changes; otherwise the measured 11,400 table (plan section 5.3).
"""

from __future__ import annotations

import json
import math
import os

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import finetune10 as f10

G = 9.81
_ROBOT = SceneEntityCfg("robot")
SAME_SIDE = ((0, 2), (1, 3))  # FL-RL, FR-RR: wheels in the same plane
CROSS = ((0, 1), (2, 3), (0, 3), (1, 2))


# --------------------------------------------------------------------------- stage / band
def cg_phase(env) -> tuple[int, int]:
    st = getattr(env, "_xt_speed_cg", None) or {}
    return int(st.get("phase", 2)), int(st.get("ft_iters", 10 ** 9))


def new_terms_on(env) -> float:
    return 1.0 if cg_phase(env)[0] >= 1 else 0.0


def band(env):
    from xterra_loco.mjlab.rl.cg_physics import CgBand

    b = getattr(env, "_xt_cg_band", None)
    if b is None:
        b = CgBand().to(env.device)
        env._xt_cg_band = b
        env._xt_cg_band_src = (None, None)
    path = os.environ.get("XTERRA_CG_BAND")
    if path and (env.common_step_counter % 500 == 0 or env._xt_cg_band_src[0] is None):
        try:
            mt = os.path.getmtime(path)
            if env._xt_cg_band_src != (path, mt):
                t = json.load(open(path))
                b.set_table(t["v"], t["h_safe"], t["h_limit"], t.get("h_lo"))
                env._xt_cg_band_src = (path, mt)
                env._xt_cg_band_version = int(t.get("version", 0))
                print(f"[cg] band table loaded from {path} (version {env._xt_cg_band_version})", flush=True)
        except (OSError, ValueError, KeyError) as e:
            print(f"[cg] band table {path} not readable ({e}); keeping the current one", flush=True)
            env._xt_cg_band_src = (path, -1.0)
    return b


# --------------------------------------------------------------------------- true state
def substep_contact(force_history: torch.Tensor, thresh: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4, H, 3) sensor force over the H physics substeps of one control step ->
    (mean force over the substeps (B, 4, 3), fraction of substeps with |F| > thresh N (B, 4)).
    A 20 ms control step averages 4 substeps; single-substep readings flicker (wheel contact
    chatters inside 13-67 % of steps at 2-10 m/s), so the P2 labels use these averages."""
    mag = force_history.norm(dim=-1)
    return force_history.mean(dim=2), (mag > thresh).float().mean(dim=2)


def cg_state(env, sensor_name: str = "wheels_ground_contact") -> dict[str, torch.Tensor]:
    """True CG / contact quantities, computed once per env step."""
    key = int(env.common_step_counter)
    cached = getattr(env, "_xt_cg_state", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from mjlab.utils.lab_api.math import quat_apply_inverse

    a = env.scene["robot"]
    root = int(a.indexing.root_body_id)
    quat = a.data.root_link_quat_w
    pos = a.data.root_link_pos_w
    B = quat.shape[0]
    up_b = -a.data.projected_gravity_b
    # CG
    cg_w = env.sim.data.subtree_com[:, root]
    cg_b = quat_apply_inverse(quat, cg_w - pos)
    # wheels and contacts (flat-ground contact point under each wheel centre)
    wid = f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")
    w_w = a.data.body_link_pos_w[:, wid]  # (B, 4, 3)
    r = 0.086
    c_w = w_w.clone()
    c_w[..., 2] -= r
    c_b = quat_apply_inverse(quat.unsqueeze(1).expand(B, 4, 4).reshape(-1, 4),
                             (c_w - pos.unsqueeze(1)).reshape(-1, 3)).reshape(B, 4, 3)
    sensor = env.scene[sensor_name]
    found = sensor.data.found.reshape(B, 4) > 0
    F_w = -sensor.data.force.reshape(B, 4, 3)  # force ON the wheel (sensor reports the reaction)
    F_b = quat_apply_inverse(quat.unsqueeze(1).expand(B, 4, 4).reshape(-1, 4), F_w.reshape(-1, 3)).reshape(B, 4, 3)
    u4 = up_b.unsqueeze(1).expand(B, 4, 3)
    fn = (F_b * u4).sum(-1)
    hx = torch.zeros_like(up_b)
    hx[:, 0] = 1.0
    hx = hx - (hx * up_b).sum(-1, keepdim=True) * up_b
    hx = hx / hx.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    hy = torch.cross(up_b, hx, dim=-1)
    f_head = (F_b * hx.unsqueeze(1)).sum(-1)
    f_side = (F_b * hy.unsqueeze(1)).sum(-1)
    # substep-averaged force and soft contact (P2 labels only; rewards / critic use the instantaneous values)
    hist = getattr(sensor.data, "force_history", None)
    if hist is not None:
        Fm_w, contact_frac = substep_contact(hist.reshape(B, 4, -1, 3))
        Fm_b = quat_apply_inverse(quat.unsqueeze(1).expand(B, 4, 4).reshape(-1, 4),
                                  (-Fm_w).reshape(-1, 3)).reshape(B, 4, 3)
        fn_l = (Fm_b * u4).sum(-1)
        fhead_l = (Fm_b * hx.unsqueeze(1)).sum(-1)
        fside_l = (Fm_b * hy.unsqueeze(1)).sum(-1)
    else:
        fn_l, fhead_l, fside_l, contact_frac = fn, f_head, f_side, found.float()
    # ground height under the robot: mean contact-point height of the wheels in contact
    nf = found.float()
    zc = c_w[..., 2]
    ground = torch.where(nf.sum(1) > 0, (zc * nf).sum(1) / nf.sum(1).clamp(min=1.0), zc.mean(1))
    h = cg_w[:, 2] - ground
    # horizontal CG (base frame, projected normal to gravity)
    cg_proj = cg_b - (cg_b * up_b).sum(-1, keepdim=True) * up_b
    # mass and friction
    bm = env.sim.model.body_mass
    ids = a.indexing.body_ids
    mass = bm[:, ids].sum(1) if bm.dim() == 2 else bm[ids].sum().expand(B)
    mu = f10.est_wheel_friction(env).reshape(B)
    mu_w = wheel_friction(env)  # (B, 4) per wheel, FL FR RL RR (per-wheel friction DR)
    # velocity, yaw rate, accelerations (yaw frame finite difference, EMA)
    v_b = a.data.root_link_lin_vel_b
    wz = a.data.root_link_ang_vel_b[:, 2]
    prev = getattr(env, "_xt_cg_prev_v", None)
    if prev is None or prev.shape[0] != B:
        prev = v_b[:, :2].clone()
        env._xt_cg_acc = torch.zeros(B, 2, device=env.device)
    acc_raw = (v_b[:, :2] - prev) / env.step_dt
    just_reset = env.episode_length_buf <= 1
    acc_raw = torch.where(just_reset.unsqueeze(-1), torch.zeros_like(acc_raw), acc_raw)
    # a non-finite velocity (an env the NaN guard is about to reset) must not poison the running average
    acc_raw = torch.nan_to_num(acc_raw, nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
    env._xt_cg_acc = torch.nan_to_num(0.7 * env._xt_cg_acc + 0.3 * acc_raw, nan=0.0)
    env._xt_cg_prev_v = torch.nan_to_num(v_b[:, :2], nan=0.0).clone()
    a_x = env._xt_cg_acc[:, 0]
    a_c = v_b[:, 0] * wz
    # support geometry (base frame, small-tilt)
    y_left = 0.5 * (c_b[:, 0, 1] + c_b[:, 2, 1])
    y_right = 0.5 * (c_b[:, 1, 1] + c_b[:, 3, 1])
    x_front = 0.5 * (c_b[:, 0, 0] + c_b[:, 1, 0])
    x_rear = 0.5 * (c_b[:, 2, 0] + c_b[:, 3, 0])
    d_left, d_right = y_left - cg_b[:, 1], cg_b[:, 1] - y_right
    d_front, d_rear = x_front - cg_b[:, 0], cg_b[:, 0] - x_rear
    d_out = torch.where(a_c > 0, d_right, d_left).clamp(min=0.02)
    r_lat = a_c.abs() * h / (G * d_out)
    d_lon = torch.where(a_x < 0, d_front, d_rear).clamp(min=0.02)
    r_lon = a_x.abs() * h / (G * d_lon)
    h = torch.nan_to_num(h, nan=0.35)
    r_lat = torch.nan_to_num(r_lat, nan=0.0, posinf=5.0).clamp(max=5.0)
    r_lon = torch.nan_to_num(r_lon, nan=0.0, posinf=5.0).clamp(max=5.0)
    fnp = fn.clamp(min=0.0)
    ltr = ((fnp[:, 0] + fnp[:, 2]) - (fnp[:, 1] + fnp[:, 3])) / fnp.sum(1).clamp(min=1.0)
    ft = torch.stack([f_head, f_side], -1).norm(dim=-1)
    fuse = ft / (mu_w * fnp + 1.0)
    lo, hs, hl = band(env)(v_b[:, 0])
    if H_LO_OVERRIDE is not None:  # CG v2: one floor at every speed (robot height / 2)
        lo = torch.full_like(lo, float(H_LO_OVERRIDE))
    # 3,200 speed fix: above FAST_RAMP the floor eases to FAST_H_LO so a low leg stroke is allowed at speed
    fast = ((v_b[:, 0] - FAST_RAMP[0]) / (FAST_RAMP[1] - FAST_RAMP[0])).clamp(0.0, 1.0)
    fast = torch.nan_to_num(fast, nan=0.0)
    if FAST_H_LO is not None:
        lo = lo + (torch.minimum(lo, torch.full_like(lo, FAST_H_LO)) - lo) * fast
    a_y = torch.nan_to_num(env._xt_cg_acc[:, 1] + a_c, nan=0.0)  # lateral CG acceleration, yaw frame
    st = dict(cg_b=cg_b, cg_proj=cg_proj, h=h, found=found, fn=fn, f_head=f_head, f_side=f_side, mass=mass, mu=mu,
              c_b=c_b, a_y=a_y,
              fn_l=fn_l, fhead_l=fhead_l, fside_l=fside_l, contact_frac=contact_frac,
              v_b=v_b, wz=wz, a_x=a_x, a_c=a_c, r_lat=r_lat, r_lon=r_lon, ltr=ltr, fuse=fuse,
              h_lo=lo, h_safe=hs, h_limit=hl, n_contact=nf.sum(1), fast=fast)
    env._xt_cg_state = (key, st)
    return st


# --------------------------------------------------------------------------- observations
def cg_label(env, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """P2 labels (24, true): v_b 3 | per wheel (F_n, F_head, F_side) 12 | contact 4 | mass 1 |
    CG horizontal (base x, y) 2 | CG height 1 | mu 1. Same order as the P2 outputs. Forces are
    averaged over the control step's 4 substeps and contact is the loaded-substep fraction (soft)."""
    s = cg_state(env, sensor_name)
    F = torch.stack([s["fn_l"], s["fhead_l"], s["fside_l"]], -1).reshape(-1, 12)
    return torch.cat([s["v_b"], F, s["contact_frac"], s["mass"].unsqueeze(-1), s["cg_proj"][:, :2],
                      s["h"].unsqueeze(-1), s["mu"].unsqueeze(-1)], dim=-1)


def cg_privileged(env, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """Critic extras (23, true): CG_b 3 | h 1 | band lo/safe/limit 3 | r_lat, r_lon 2 | LTR 1 |
    F_n 4 | (F_head, F_side) x 4 = 8 | a_c 1."""
    s = cg_state(env, sensor_name)
    Ft = torch.stack([s["f_head"], s["f_side"]], -1).reshape(-1, 8)
    return torch.cat([s["cg_b"], s["h"].unsqueeze(-1), torch.stack([s["h_lo"], s["h_safe"], s["h_limit"]], -1),
                      torch.stack([s["r_lat"].clamp(max=3.0), s["r_lon"].clamp(max=3.0)], -1),
                      s["ltr"].unsqueeze(-1), s["fn"] / 60.0, Ft / 60.0, s["a_c"].unsqueeze(-1) / 10.0], dim=-1)


def wheel_friction(env) -> torch.Tensor:
    """Sliding friction of each wheel geom, (B, 4) in FL FR RL RR order."""
    from mjlab.managers.scene_entity_config import SceneEntityCfg as _S

    ids = getattr(env, "_xt_wheel_geom_ids", None)
    if ids is None:
        a = env.scene["robot"]
        cfg = _S("robot", geom_names=("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision",
                                       "RR_wheel_collision"), preserve_order=True)
        cfg.resolve(env.scene)
        ids = a.indexing.geom_ids[cfg.geom_ids]
        env._xt_wheel_geom_ids = ids
    fr = env.sim.model.geom_friction
    if fr.ndim == 2:
        return fr[ids, 0].unsqueeze(0).expand(env.num_envs, 4)
    return fr[:, ids, 0]


def _req_friction(func):
    from mjlab.managers.event_manager import requires_model_fields

    return requires_model_fields("geom_friction")(func)


@_req_friction
def wheel_friction_mixed(env, env_ids, ranges, asset_cfg, per_wheel_frac: float = 0.5,
                         operation: str = "abs", shared_random: bool = True) -> None:
    """Wheel friction DR: every reset env gets one shared value for its four wheels (as before), then a
    random ``per_wheel_frac`` of them is re-drawn PER WHEEL from the same range (uneven grip: the
    xTerra terrain test runs e.g. FL 0.35 / FR 0.95 / RL 0.60 / RR 0.25). ``ranges`` is widened by
    the robustness curriculum exactly as for the stock event."""
    from mjlab.envs.mdp.dr.geom import geom_friction

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    geom_friction(env, env_ids, ranges=ranges, asset_cfg=asset_cfg, operation=operation, shared_random=True)
    if per_wheel_frac > 0.0 and env_ids.numel() > 0:
        pick = env_ids[torch.rand(env_ids.numel(), device=env.device) < per_wheel_frac]
        if pick.numel() > 0:
            geom_friction(env, pick, ranges=ranges, asset_cfg=asset_cfg, operation=operation, shared_random=False)


# Speed-gated band floor (set by apply_cg from CgCfg): h_lo eases to FAST_H_LO and the crouch
# multiplier to FAST_LOW_SCALE as measured forward speed goes FAST_RAMP[0] -> FAST_RAMP[1] m/s.
FAST_H_LO: float | None = None
FAST_LOW_SCALE: float = 4.0
FAST_RAMP: tuple[float, float] = (3.6, 4.4)
# CG v2 (set by apply_cg_v2; None = unchanged for every other task):
# H_LO_OVERRIDE replaces the band table's h_lo at every speed; FAST_LOW_SCALE_CONTACT is the crouch
# multiplier above FAST_RAMP while >= 2 wheels touch (the ground estimate under the CG is reliable),
# FAST_LOW_SCALE stays in flight / single contact, where tucked wheels make h read low.
H_LO_OVERRIDE: float | None = None
FAST_LOW_SCALE_CONTACT: float | None = None


# --------------------------------------------------------------------------- rewards (true state)
def _moving(env, command_name: str = "twist") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :2].norm(dim=-1) > 0.3) | (cmd[:, 2].abs() > 0.3)


def cg_band_inside(env, command_name: str = "twist") -> torch.Tensor:
    """N1 (constant): 1 inside h_lo < h < h_safe(v), smooth 1 cm edges, while moving."""
    s = cg_state(env)
    inside = torch.sigmoid((s["h"] - s["h_lo"]) / 0.01) * torch.sigmoid((s["h_safe"] - s["h"]) / 0.01)
    return inside * _moving(env, command_name).float() * new_terms_on(env)


def cg_band_violation(env, low_scale: float = 4.0) -> torch.Tensor:
    """N2 (proportional, positive magnitude; negative weight): 0 at h_safe, 1 at h_limit above the band;
    below h_lo the cost is ``low_scale`` x ((h_lo - h) / 0.05)^2: crouching too deep puts the knees near
    the ground (scratch run: CG 0.26 m at speed, knees within 5 cm of the ground 2 % of the time)."""
    s = cg_state(env)
    fast_scale = FAST_LOW_SCALE
    if FAST_LOW_SCALE_CONTACT is not None:
        fast_scale = torch.where(s["n_contact"] >= 2, torch.full_like(s["h"], float(FAST_LOW_SCALE_CONTACT)),
                                 torch.full_like(s["h"], float(FAST_LOW_SCALE)))
    ls = low_scale + (fast_scale - low_scale) * s["fast"]
    below = ls * ((s["h_lo"] - s["h"]) / 0.05).clamp(0.0, 2.0) ** 2
    above = ((s["h"] - s["h_safe"]) / (s["h_limit"] - s["h_safe"] + 0.01)).clamp(0.0, 3.0) ** 2
    return (below + above) * new_terms_on(env)


def tip_margin_lateral(env, start: float = 0.5) -> torch.Tensor:
    """N3: ((r_lat - start) / (1 - start))^2, 0 below r_lat = start."""
    s = cg_state(env)
    return (((s["r_lat"] - start) / (1.0 - start)).clamp(0.0, 2.0) ** 2) * new_terms_on(env)


def tip_margin_longitudinal(env, start: float = 0.5) -> torch.Tensor:
    """N4: the same for braking / accelerating (r_lon)."""
    s = cg_state(env)
    return (((s["r_lon"] - start) / (1.0 - start)).clamp(0.0, 2.0) ** 2) * new_terms_on(env)


def load_transfer(env, start: float = 0.6) -> torch.Tensor:
    """N5: (|LTR| - start) / (1 - start), with >= 3 wheels down or turning."""
    s = cg_state(env)
    gate = ((s["n_contact"] >= 3) | (s["wz"].abs() > 0.3)).float()
    return ((s["ltr"].abs() - start) / (1.0 - start)).clamp(0.0, 1.0) * gate * new_terms_on(env)


def friction_use(env, start: float = 0.8) -> torch.Tensor:
    """N6: sum over wheels in contact of (u - start) / (1 - start), u = |F_t| / (mu F_n + 1)."""
    s = cg_state(env)
    u = ((s["fuse"] - start) / (1.0 - start)).clamp(0.0, 1.0) * s["found"].float()
    return u.sum(-1) * new_terms_on(env)


def self_collision_barrier(env, d_same: float = 0.19, d_cross: float = 0.10, width: float = 0.03,
                           asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """N7: legs may come close; only near-contact costs. Lower-leg segments (knee -> wheel
    centre); same-side pairs (wheels in one plane) d_same, left/right and diagonal d_cross."""
    a = env.scene[asset_cfg.name]
    knee = a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_calf_ids", "calf_link")]
    foot = a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")]
    pen = torch.zeros(env.num_envs, device=env.device)
    for pairs, dmin in ((SAME_SIDE, d_same), (CROSS, d_cross)):
        for i, j in pairs:
            d = f10.seg_seg_dist(knee[:, i], foot[:, i], knee[:, j], foot[:, j])
            pen = pen + ((dmin - d) / width).clamp(0.0, 2.0) ** 2
    return pen


def hip_excess(env, limit: float = 0.419, width: float = 0.1, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """N9b: the ACTUAL hip abduction beyond +-limit (the action clip only limits the target; under
    turns and pushes the compliant hip swung out to ~0.73 rad in the scratch run). Sum over the 4 hips
    of ((|q_hip| - limit) / width)^2, clipped at 4 per hip. Negative weight."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, [0, 4, 8, 12]].abs()
    return (((q - limit) / width).clamp(0.0, 2.0) ** 2).sum(-1)


def orientation_lean_ramped(env, command_name: str, lean_k0: float = 0.6, lean_k1: float = 0.9,
                            ramp_iters: int = 1000, lean_max: float = 0.30, **kw) -> torch.Tensor:
    """N8: the Skate10 lean target with lean_k ramped k0 -> k1 over the first fine-tune iterations."""
    phase, ft = cg_phase(env)
    k = lean_k0 if phase < 2 else lean_k0 + (lean_k1 - lean_k0) * min(1.0, ft / max(1, ramp_iters))
    lm = lean_max if phase >= 1 else 0.25
    return f10.orientation_command_lean(env, command_name, lean_k=k, lean_max=lm)


def base_height_speed_gated(env, command_name: str, relax: float = 0.7, lo: float = 1.0, hi: float = 3.0,
                            **params) -> torch.Tensor:
    """base_height, eased above lo..hi m/s command (x(1 - relax)) so the CG band sets the height at speed."""
    from .rewards import base_height_command

    r = base_height_command(env, command_name=command_name, **params)
    v = env.command_manager.get_command("twist")[:, 0].abs()
    g = ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
    return r * (1.0 - relax * g * new_terms_on(env))


def lin_vel_z_speed_relaxed(env, command_name: str = "twist", max_vel: float | None = 1.0, relax: float = 0.6,
                            ramp: tuple[float, float] = (4.0, 5.5), **params) -> torch.Tensor:
    """lin_vel_z_l2, eased at high forward commands (x(1 - relax) above ramp[1]): a longer flight
    stride moves the body up and down more; below ramp[0] the full penalty stays."""
    from .go2_parity_rewards import lin_vel_z_l2

    c = env.command_manager.get_command(command_name)[:, 0]
    g = ((c - ramp[0]) / max(ramp[1] - ramp[0], 1e-6)).clamp(0.0, 1.0)
    return lin_vel_z_l2(env, max_vel=max_vel, **params) * (1.0 - relax * g)


# --------------------------------------------------------------------------- curriculum hooks
_CAP_CEIL = {"path": None, "mtime": None, "val": None}


def cap_ceiling() -> float | None:
    """Forward-cap ceiling from the file named by XT_CAP_CEILING_FILE (written by the MuJoCo goal
    watcher: best recent flat top speed + margin). None when unset / missing / unreadable.
    Re-read only when the file's mtime changes."""
    p = os.environ.get("XT_CAP_CEILING_FILE")
    if not p:
        return None
    try:
        m = os.path.getmtime(p)
    except OSError:
        return None
    if _CAP_CEIL["path"] != p or _CAP_CEIL["mtime"] != m:
        try:
            with open(p) as fh:
                v = float(fh.read().split()[0])
            v = v if math.isfinite(v) and v > 0.0 else None
        except (OSError, ValueError, IndexError):
            v = None
        _CAP_CEIL.update(path=p, mtime=m, val=v)
    return _CAP_CEIL["val"]


def twofold_curriculum_staged(env, env_ids, **params):
    """The speed curriculum only moves in the fine-tune phase (frozen phases must not move caps).
    The forward cap is held at or below ``cap_ceiling()``: a cap far above what the robot reaches
    flattens the forward reward (leash), so the cap follows the MuJoCo goal checks."""
    from .twofold_curriculum import twofold_command_curriculum

    if cg_phase(env)[0] < 2:
        st = getattr(env, "_xt_speed_twofold", {}) or {}
        return {"cap_x": torch.tensor(float(st.get("cap_x", 0.0))), "held": torch.tensor(1.0)}
    out = twofold_command_curriculum(env, env_ids, **params)
    ceil = cap_ceiling()
    st = getattr(env, "_xt_speed_twofold", None)
    if ceil is not None and st and float(st.get("cap_x", 0.0)) > ceil:
        st["cap_x"] = float(ceil)
    if isinstance(out, dict):
        out["cap_ceiling"] = torch.tensor(float(ceil) if ceil is not None else 0.0)
    return out


def cg_monitor(env, env_ids, command_name: str = "twist") -> dict[str, torch.Tensor]:
    """Logged as Curriculum/cg/* : CG, band, tip and leg metrics of the moving envs (true state)."""
    s = cg_state(env)
    mv = _moving(env, command_name)
    fast = env.command_manager.get_command(command_name)[:, 0].abs() > 4.0
    a = env.scene["robot"]
    hip = a.data.joint_pos[:, [0, 4, 8, 12]].abs()
    sel = lambda x, m: x[m] if bool(m.any()) else x  # noqa: E731
    inside = ((s["h"] > s["h_lo"]) & (s["h"] < s["h_safe"])).float()
    phase, ft = cg_phase(env)
    out = {
        "phase": torch.tensor(float(phase)),
        "ft_iters": torch.tensor(float(min(ft, 10 ** 6))),
        "band_inside_frac": sel(inside, mv).mean(),
        "margin_to_safe_p05": torch.nanquantile(sel(s["h_safe"] - s["h"], mv).float(), 0.05),
        "h_mean_fast": sel(s["h"], fast).mean(),
        "h_safe_2ms": band(env)(torch.tensor([2.0], device=env.device))[1][0],
        "h_safe_6ms": band(env)(torch.tensor([6.0], device=env.device))[1][0],
        "band_version": torch.tensor(float(getattr(env, "_xt_cg_band_version", 0))),
        "r_lat_p95": torch.nanquantile(sel(s["r_lat"], mv).float().clamp(max=5.0), 0.95),
        "r_lon_p95": torch.nanquantile(sel(s["r_lon"], mv).float().clamp(max=5.0), 0.95),
        "ltr_p95": torch.nanquantile(sel(s["ltr"].abs(), mv).float(), 0.95),
        "friction_use_p95": torch.nanquantile(sel(s["fuse"].max(-1).values, mv).float().clamp(max=5.0), 0.95),
        "hip_abs_p99_rad": torch.nanquantile(hip.flatten().float(), 0.99),
    }
    return out
