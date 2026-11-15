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
def substep_contact(force_history: torch.Tensor, loaded_n: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-wheel contact over one control step from the sensor's substep history.

    ``force_history`` (B, 4, H, 3): the sensor's reported force (the reaction, world frame) for the
    last H physics substeps. Returns ``(mean force ON the wheel (B, 4, 3), fraction of substeps with
    more than ``loaded_n`` newtons (B, 4))``.
    """
    return -force_history.mean(2), (force_history.norm(dim=-1) > loaded_n).float().mean(2)


def accel_filter_step(ema: torch.Tensor, prev_v: torch.Tensor, v: torch.Tensor, dt: float,
                      just_reset: torch.Tensor, alpha: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the horizontal-acceleration EMA (finite difference of the base velocity).

    Returns ``(ema, v to store as prev)``. The filter starts again from 0 for envs that just reset,
    and a non-finite velocity or filter value is replaced by 0: a filter state is never allowed to
    stay NaN (15 Nov: one NaN step at 15,825 left two envs in a reset loop for the rest of the run,
    because the EMA carried the NaN across every reset).
    """
    v_ok = torch.isfinite(v).all(dim=-1, keepdim=True)
    v_safe = torch.where(v_ok, v, torch.zeros_like(v))
    prev_safe = torch.nan_to_num(prev_v, nan=0.0, posinf=0.0, neginf=0.0)
    acc_raw = (v_safe - prev_safe) / dt
    rst = just_reset.unsqueeze(-1) | ~v_ok
    acc_raw = torch.where(rst, torch.zeros_like(acc_raw), acc_raw)
    ema = (1.0 - alpha) * torch.nan_to_num(ema, nan=0.0, posinf=0.0, neginf=0.0) + alpha * acc_raw
    ema = torch.where(just_reset.unsqueeze(-1), torch.zeros_like(ema), ema)
    return ema, v_safe.clone()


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
    # P2 labels: averaged over the control step's physics substeps (force_history holds exactly
    # the last `decimation` substeps). The last-substep value chatters inside a 20 ms step (wheel
    # contact flickers in 13-67 % of steps at 2-10 m/s, MuJoCo, 15 Nov), which no 50 Hz predictor
    # can follow. Contact becomes a soft label: the fraction of substeps with > 1 N on the wheel.
    fh = sensor.data.force_history
    if fh is not None:
        Fl_w, contact_frac = substep_contact(fh.reshape(B, 4, -1, 3))
        Fl_b = quat_apply_inverse(quat.unsqueeze(1).expand(B, 4, 4).reshape(-1, 4),
                                  Fl_w.reshape(-1, 3)).reshape(B, 4, 3)
    else:
        Fl_b, contact_frac = F_b, found.float()
    fn_l = (Fl_b * u4).sum(-1)
    fhead_l = (Fl_b * hx.unsqueeze(1)).sum(-1)
    fside_l = (Fl_b * hy.unsqueeze(1)).sum(-1)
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
    # velocity, yaw rate, accelerations (yaw frame finite difference, EMA)
    v_b = a.data.root_link_lin_vel_b
    wz = a.data.root_link_ang_vel_b[:, 2]
    prev = getattr(env, "_xt_cg_prev_v", None)
    if prev is None or prev.shape[0] != B:
        prev = v_b[:, :2].clone()
        env._xt_cg_acc = torch.zeros(B, 2, device=env.device)
    env._xt_cg_acc, env._xt_cg_prev_v = accel_filter_step(
        env._xt_cg_acc, prev, v_b[:, :2], env.step_dt, env.episode_length_buf <= 1)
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
    fnp = fn.clamp(min=0.0)
    ltr = ((fnp[:, 0] + fnp[:, 2]) - (fnp[:, 1] + fnp[:, 3])) / fnp.sum(1).clamp(min=1.0)
    ft = torch.stack([f_head, f_side], -1).norm(dim=-1)
    fuse = ft / (mu.unsqueeze(-1) * fnp + 1.0)
    lo, hs, hl = band(env)(v_b[:, 0])
    st = dict(cg_b=cg_b, cg_proj=cg_proj, h=h, found=found, fn=fn, f_head=f_head, f_side=f_side, mass=mass, mu=mu,
              v_b=v_b, wz=wz, a_x=a_x, a_c=a_c, r_lat=r_lat, r_lon=r_lon, ltr=ltr, fuse=fuse,
              h_lo=lo, h_safe=hs, h_limit=hl, n_contact=nf.sum(1),
              fn_l=fn_l, fhead_l=fhead_l, fside_l=fside_l, contact_frac=contact_frac)
    env._xt_cg_state = (key, st)
    return st


# --------------------------------------------------------------------------- observations
def cg_label(env, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """P2 labels (24, true): v_b 3 | per wheel (F_n, F_head, F_side) 12 | contact 4 | mass 1 |
    CG horizontal (base x, y) 2 | CG height 1 | mu 1. Same order as the P2 outputs.

    Wheel forces are the mean over the control step's physics substeps and contact is the
    fraction of those substeps with the wheel loaded (soft label), see ``cg_state``."""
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


# --------------------------------------------------------------------------- rewards (true state)
def _moving(env, command_name: str = "twist") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :2].norm(dim=-1) > 0.3) | (cmd[:, 2].abs() > 0.3)


def cg_band_inside(env, command_name: str = "twist") -> torch.Tensor:
    """N1 (constant): 1 inside h_lo < h < h_safe(v), smooth 1 cm edges, while moving."""
    s = cg_state(env)
    inside = torch.sigmoid((s["h"] - s["h_lo"]) / 0.01) * torch.sigmoid((s["h_safe"] - s["h"]) / 0.01)
    return inside * _moving(env, command_name).float() * new_terms_on(env)


def cg_band_violation(env) -> torch.Tensor:
    """N2 (proportional, positive magnitude; negative weight): 0 at h_safe, 1 at h_limit."""
    s = cg_state(env)
    below = ((s["h_lo"] - s["h"]) / 0.05).clamp(0.0, 2.0) ** 2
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


# --------------------------------------------------------------------------- curriculum hooks
def twofold_curriculum_staged(env, env_ids, **params):
    """The speed curriculum only moves in the fine-tune phase (frozen phases must not move caps).

    While held, the restored caps and robustness level are still APPLIED to the commands and the
    randomisation every call, so the warm-ups see the same world as the fine-tune."""
    from .twofold_curriculum import apply_state, twofold_command_curriculum

    if cg_phase(env)[0] < 2:
        st = apply_state(env, params.get("command_name", "twist"), params.get("friction_phased", True)) or {}
        return {"cap_x": torch.tensor(float(st.get("cap_x", 0.0))), "held": torch.tensor(1.0)}
    return twofold_command_curriculum(env, env_ids, **params)


def rlat_gate_ema(ema: float | None, p95: float, alpha: float) -> float:
    """Smoothed r_lat p95 for the yaw gate; a non-finite sample is skipped (a single NaN step
    once closed the gate for the rest of a run, 15 Nov). Starts at the first finite sample."""
    import math

    if not math.isfinite(p95):
        return ema if ema is not None and math.isfinite(ema) else float("inf")
    if ema is None or not math.isfinite(ema):
        return p95
    return ema + alpha * (p95 - ema)


def cg_monitor(env, env_ids, command_name: str = "twist", yaw_gate_rlat: float = 0.7,
               yaw_gate_alpha: float = 0.02) -> dict[str, torch.Tensor]:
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
        "margin_to_safe_p05": torch.quantile(sel(s["h_safe"] - s["h"], mv).float(), 0.05),
        "h_mean_fast": sel(s["h"], fast).mean(),
        "h_safe_2ms": band(env)(torch.tensor([2.0], device=env.device))[1][0],
        "h_safe_6ms": band(env)(torch.tensor([6.0], device=env.device))[1][0],
        "band_version": torch.tensor(float(getattr(env, "_xt_cg_band_version", 0))),
        "r_lat_p95": torch.quantile(sel(s["r_lat"], mv).float().clamp(max=5.0), 0.95),
        "r_lon_p95": torch.quantile(sel(s["r_lon"], mv).float().clamp(max=5.0), 0.95),
        "ltr_p95": torch.quantile(sel(s["ltr"].abs(), mv).float(), 0.95),
        "friction_use_p95": torch.quantile(sel(s["fuse"].max(-1).values, mv).float().clamp(max=5.0), 0.95),
        "hip_abs_p99_rad": torch.quantile(hip.flatten().float(), 0.99),
    }
    # Yaw-cap gate (plan section 7, Phase 3): the turning cap may only grow while the fleet's
    # true lateral tip ratio p95 (moving envs) is below yaw_gate_rlat. Smoothed over ~50 control
    # steps so one bad snapshot does not flip it; read by twofold_curriculum's yaw decision.
    ema = rlat_gate_ema(getattr(env, "_xt_cg_rlat_ema", None), float(out["r_lat_p95"]), yaw_gate_alpha)
    env._xt_cg_rlat_ema = ema
    env._xt_cg_yaw_ok = ema < yaw_gate_rlat
    out["r_lat_p95_smoothed"] = torch.tensor(ema)
    out["yaw_gate_ok"] = torch.tensor(float(env._xt_cg_yaw_ok))
    return out
