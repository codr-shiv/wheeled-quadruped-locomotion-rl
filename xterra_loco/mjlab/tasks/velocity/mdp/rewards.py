"""The 44 reward terms of REWARD_REFERENCE.md v2.4 (RR), one function each, named as in RR.

Weights and parameters live in ``config/dhav1w/reward_weights.py`` (one row per term). The reward manager
adds ``weight * f * step_dt`` per term, so weights are per second (RR 0.2). Every function returns
``f >= 0``; the sign is in the weight. Event terms return ``1 / dt`` at the event step so they pay ``w``
per event (``diagonal_gait``, ``non_diagonal_gait``'s repeat part, ``kerb_lift``, ``fall``);
``soft_landing`` is a per-step value (RR 6.4).

Shared inputs, each computed once per control step and cached:

* ``cg_state.cg_state(env)``: true whole-system CG (payload body included), h, h0, zones, tip ratios,
  leg geometry, self-clearance gaps, the CG band;
* ``gates.gates(env)``: G_gait, leg_need, hip_need, K_i, edge strikes and kerb_lift edges, the clean
  command and tracking targets (vbar^c, omega*), standing gate, progress factor, diagonal lift-offs, LPFs.

Rewards read the TRUE simulator state and the command BEFORE jitter (RR 0.5). Velocities v_x, v_y are in
the yaw-aligned frame, w_z is the world yaw rate, w_x, w_y the body roll / pitch rates (RR 0.2).

**Dynamic weights.** mjlab's weights are static. Three RR weights change with the curriculum; their static
weight is fixed and the function multiplies by the dynamic part, so the logged term is the true one:
``wheel_placement`` (static -1.0, x |curr(env)["wheel_placement_w"]|: -0.3, ramped to -0.5 by the
curriculum), ``wheel_slip_low_mu`` (static -1.0, x |WHEEL_SLIP_W[stage]|: 0 before S5a, 0.05, 0.1 in S5c),
``straight_yaw_bias`` (static +2.5, x [stage >= S2]).

**Penalty sum cap (RR 0.2, D19).** The 13 penalty terms of RR sections 4, 5, 7 and 9 (all but ``fall``;
``cg_xy_zone_reward`` is a reward and is not capped) are computed together once per step
(``capped_penalties``); if sum_k |w_k| f_k exceeds ``PENALTY_SUM_CAP`` (60 per second), each of them is
multiplied by the same factor 60 / sum. The weights come from the live reward manager (so a retuned
weight is respected), else from ``reward_weights.WEIGHTS``. The factor is put on the blackboard as
``penalty_scale``.
"""

from __future__ import annotations

import math

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cgs
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt
from xterra_loco.mjlab.tasks.velocity.mdp.gates import C, RW, DIAG_BITS, gates, popcount, ramp

_ROBOT = SceneEntityCfg("robot")
LEGS = ("FL", "FR", "RL", "RR")
POS_ACTION_TERMS = tuple(f"Pos_{leg}" for leg in LEGS)   # (hip, thigh, calf) per leg, deploy order
VEL_ACTION_TERMS = tuple(f"Vel_{leg}" for leg in LEGS)   # wheel per leg
CAPPED = ("cg_height_band", "cg_vertical", "knee_height", "front_trunk_height_floor", "cg_xy_zone_penalty",
          "wheel_placement", "front_knee_limit", "front_thigh_above_parallel", "hip_posture", "hip_limit",
          "self_collision", "wheel_min_distance", "joint_stop_proximity")


# =========================================================================== #
# Helpers                                                                     #
# =========================================================================== #
def joint_groups(env) -> dict[str, list[int]]:
    """Entity joint indices by name (FL FR RL RR order): hip, thigh, calf, wheel, legs (12), cached."""
    g = getattr(env, "_xt_joint_groups", None)
    if g is None:
        a = env.scene["robot"]
        names = [n.split("/")[-1] for n in a.joint_names]

        def ids(kind):
            return [names.index(f"{leg}_{kind}_joint") for leg in LEGS]

        g = {"hip": ids("hip"), "thigh": ids("thigh"), "calf": ids("calf"), "wheel": ids("wheel")}
        g["legs"] = [j for leg in range(4) for j in (g["hip"][leg], g["thigh"][leg], g["calf"][leg])]
        env._xt_joint_groups = g
    return g


def action_cols(env, term_names) -> list[int]:
    """Columns of the named action terms in the flat action vector (offsets from the action manager)."""
    key = ("_xt_action_cols", tuple(term_names))
    cache = getattr(env, "_xt_action_cols", None)
    if cache is None:
        cache = {}
        env._xt_action_cols = cache
    cols = cache.get(key)
    if cols is None:
        am = env.action_manager
        offsets, idx = {}, 0
        for name, dim in zip(am.active_terms, am.action_term_dim):
            offsets[name] = (idx, idx + dim)
            idx += dim
        cols = []
        for name in term_names:
            assert name in offsets, f"unknown action term {name!r}; have {list(offsets)}"
            cols.extend(range(*offsets[name]))
        cache[key] = cols
    return cols


def _weight(env, name: str) -> float:
    rm = getattr(env, "reward_manager", None)
    if rm is not None:
        try:
            return float(rm.get_term_cfg(name).weight)
        except (ValueError, AttributeError, KeyError):
            pass
    return float(RW().WEIGHTS[name])


def _yaw_gate(cmd_wz: torch.Tensor, wz: torch.Tensor, std: float = 0.25, on: float = 0.1) -> torch.Tensor:
    """RR 1.3 Y (D3): exp(-(w^c - w)^2 / 0.25^2) in a commanded turn (|w^c| >= 0.1), else 1."""
    if not C().YAW_GATE_SPEED_REWARDS:
        return torch.ones_like(wz)
    return torch.where(cmd_wz.abs() >= on, torch.exp(-((cmd_wz - wz) / std) ** 2), torch.ones_like(wz))


def _axle_vel_rel_b(env) -> torch.Tensor:
    """Wheel-hub (axle site) velocity relative to the base made by the leg joints (body rotation removed),
    base frame, (B, 4, 3)."""
    from xterra_loco.mjlab.tasks.velocity.mdp.gates import _axle_sites

    d = env.scene["robot"].data
    sid = _axle_sites(env)
    r_w = d.site_pos_w[:, sid] - d.root_link_pos_w.unsqueeze(1)
    w = d.root_link_ang_vel_w.unsqueeze(1).expand_as(r_w)
    v_rel_w = d.site_lin_vel_w[:, sid] - d.root_link_lin_vel_w.unsqueeze(1) - torch.cross(w, r_w, dim=-1)
    return cgs.to_base(d.root_link_quat_w, v_rel_w)


def _placement_errors(x_front: torch.Tensor, x_rear_rel: torch.Tensor, p: dict):
    """RR 7.1 errors: front (B, 2) contact x (trunk yaw frame); rear (B, 2) contact x relative to its hip."""
    e1 = ((p["front_hip_x"] - p["behind_hip"]) - x_front).clamp(min=0.0)
    e2 = (p["trunk_front_x"] - x_front).clamp(min=0.0)
    e3 = (x_front - (p["front_hip_x"] + p["reach"])).clamp(min=0.0)
    lo, hi = p["rear_window"]
    er = (lo - x_rear_rel).clamp(min=0.0) + (x_rear_rel - hi).clamp(min=0.0)
    return e1, e2, e3, er


def _placement_xy(env):
    """(front contact x (B, 2), rear contact x relative to its hip (B, 2)) in the trunk yaw frame."""
    s = cgs.cg_state(env)
    a = env.scene["robot"]
    pos = a.data.root_link_pos_w
    c_y = cgs.to_yaw(s["yaw"], s["c_w"] - pos.unsqueeze(1))
    t_y = cgs.to_yaw(s["yaw"], s["t_w"] - pos.unsqueeze(1))
    return c_y[:, :2, 0], c_y[:, 2:, 0] - t_y[:, 2:, 0]


# =========================================================================== #
# Pure formulas (hand-checked in tests/test_rew_*.py)                         #
# =========================================================================== #
def track_x_value(v_x, ref_x, k=0.25, lo=0.1, hi=2.5):
    sig = (k * ref_x.abs()).clamp(lo, hi)
    return torch.exp(-((v_x - ref_x) / sig) ** 2)


def low_speed_linear_value(v_xy, ref_xy, cmd, p):
    e = (v_xy - ref_xy).norm(dim=-1)
    n = ref_xy.norm(dim=-1)
    narrow = (1.0 - e / torch.clamp(p["narrow_k"] * n, min=p["width_floor"])).clamp(0.0, 1.0)
    wide = (1.0 - e / torch.clamp(n, min=p["width_floor"])).clamp(0.0, 1.0)
    spot = (cmd[:, :2].norm(dim=-1) < 0.1) & (cmd[:, 2].abs() >= 0.1)
    return (p["narrow_share"] * narrow + (1.0 - p["narrow_share"]) * wide) * (~spot).float()


def speed_beyond_rolling_value(v_x, cmd_x, g_gait, Y, v_roll, margin=0.2):
    r = ((v_x - v_roll) / (cmd_x - v_roll).clamp(min=1e-3)).clamp(0.0, 1.0)
    return (cmd_x > v_roll + margin).float() * r * g_gait * Y


def stroke_value(u, grounded, m, cmd_x, v_x, g_gait, Y, v_roll, p):
    per = grounded.float() * m * (-u[..., 0]).clamp(0.0, p["v_max"]) / p["v_max"] * torch.exp(-(u[..., 2] / p["sigma_z"]) ** 2)
    return per.mean(-1) * ramp(cmd_x, v_roll + p["cmd_ramp"][0], v_roll + p["cmd_ramp"][1]) \
        * ramp(v_x, v_roll + p["body_ramp"][0], v_roll + p["body_ramp"][1]) * g_gait * Y


def track_y_value(v_y, ref_y, k=0.4, lo=0.08, hi=0.15):
    sig = (k * ref_y.abs()).clamp(lo, hi)
    return torch.exp(-((v_y - ref_y) / sig) ** 2)


def hip_sidestep_value(hip_rate, air, in_D, cmd_vy, v_y, lever=0.46, on=0.05):
    s = torch.sign(cmd_vy).unsqueeze(-1)
    big = cmd_vy.abs() >= on
    den = torch.where(big, cmd_vy.abs(), torch.ones_like(cmd_vy)).unsqueeze(-1)
    kappa = torch.where(air, torch.ones_like(hip_rate), -torch.ones_like(hip_rate))
    per = (lever * hip_rate * s * kappa / den).clamp(0.0, 1.0)
    per = torch.where(air & ~in_D.unsqueeze(-1), torch.zeros_like(per), per)   # lifted legs only in a diagonal lift
    prog = (v_y / torch.where(big, cmd_vy, torch.ones_like(cmd_vy))).clamp(0.0, 1.0)
    return per.sum(-1) * prog * big.float()


def track_wz_value(wz, target, k=0.4, lo=0.1, hi=0.8):
    sig = (k * target.abs()).clamp(lo, hi)
    return torch.exp(-((wz - target) / sig) ** 2)


def track_wz_lin_value(wz, target, floor=0.3, k=0.6, k_wide=1.5, wide_share=0.25):
    """RR 2.4 (v2.6): narrow linear pull plus a wide part. The narrow part alone is 0 for a robot that is not
    turning (its width max(0.3, 0.6|w_t|) is smaller than |w_t|), so a policy that never turned got no
    gradient toward turning and learned to cancel the feedforward (TRAINING_LOG change 2). The wide part
    (width max(0.3, 1.5|w_t|)) keeps a slope from standstill to the command, as D17 did for speed."""
    e = (wz - target).abs()
    narrow = (1.0 - e / torch.clamp(k * target.abs(), min=floor)).clamp(0.0, 1.0)
    wide = (1.0 - e / torch.clamp(k_wide * target.abs(), min=floor)).clamp(0.0, 1.0)
    return (1.0 - wide_share) * narrow + wide_share * wide


def straight_yaw_bias_value(wz_lpf, omega_t, cmd, v_x, std=0.05):
    on = (cmd[:, 2].abs() < 0.05) & (cmd[:, 0].abs() >= 0.5)
    ratio = v_x / torch.where(cmd[:, 0].abs() > 1e-6, cmd[:, 0], torch.ones_like(v_x))
    return torch.exp(-((wz_lpf - omega_t) / std) ** 2) * on.float() * ((ratio - 0.7) / 0.15).clamp(0.0, 1.0)


def cg_height_band_value(h, h0, h_lo_tab, h_safe, h_limit, p):
    h_hi = torch.minimum(h_safe, h0 + p["above_h0"])
    h_lo = torch.maximum(h_lo_tab, h0 - p["below_h0"])
    up = ((h - h_hi).clamp(min=0.0) / (h_limit - h_safe).clamp(min=1e-3)) ** 2
    down = ((h_lo - h).clamp(min=0.0) / p["low_width"]) ** 2
    return p["upper_factor"] * up.clamp(max=9.0) + down.clamp(max=9.0)


def cg_vertical_value(h_rate, h, h_lpf, ease, band=0.02):
    f = h_rate.clamp(-1.0, 1.0) ** 2 + (((h - h_lpf) / band) ** 2).clamp(max=9.0)
    return f * torch.where(ease, torch.full_like(f, 0.5), torch.ones_like(f))


def knee_floor(leg_need, cmd_wz, p):
    """(B, 4) knee floors FL FR RL RR (RR 4.3)."""
    dev = leg_need.device
    base = torch.tensor(p["floor"][:1] * 2 + p["floor"][1:] * 2, device=dev)
    mid = torch.tensor(p["floor_legs"][:1] * 2 + p["floor_legs"][1:] * 2, device=dev)
    low = torch.tensor(p["floor_turn"][:1] * 2 + p["floor_turn"][1:] * 2, device=dev)
    f = torch.where((leg_need > 0).unsqueeze(-1), mid, base)
    return torch.where((cmd_wz.abs() >= p["turn_on"]).unsqueeze(-1), torch.minimum(f, low), f)


def knee_height_value(z_knee, floor, K, width=0.02):
    return ((((floor - z_knee) / width).clamp(0.0, 2.0) ** 2) * K).sum(-1)


def front_trunk_floor_value(h_front, floor=0.222, width=0.03):
    return (((floor - h_front).clamp(min=0.0) / width) ** 2).clamp(max=9.0)


def zone_reward_value(d, r=0.07):
    return (d <= r).float() * (0.5 + (1.0 - d / r))


def zone_penalty_value(zone, d, r_box, e_box, e_quad, r=0.07, w=0.02, cap=180.0):
    z2 = 3.0 * ((d - r) / (r_box - r).clamp(min=1e-6)).clamp(0.0, 1.0)
    z3 = 3.0 * (1.0 + (e_box / w) ** 2)
    z4 = (z3 + 30.0 * (1.0 + (e_quad / w) ** 2)).clamp(max=cap)
    f = torch.zeros_like(d)
    f = torch.where(zone == 2, z2, f)
    f = torch.where(zone == 3, z3, f)
    return torch.where(zone == 4, z4, f)


def diagonal_pi(v_xy, cmd, wz):
    n2 = (cmd[:, :2] ** 2).sum(-1)
    lin = ((v_xy * cmd[:, :2]).sum(-1) / n2.clamp(min=1e-9)).clamp(0.0, 1.0)
    wzc = cmd[:, 2]
    yaw = (wz / torch.where(wzc.abs() > 1e-9, wzc, torch.ones_like(wzc))).clamp(0.0, 1.0)
    return torch.where(n2.sqrt() >= 0.1, lin, torch.where(wzc.abs() >= 0.1, yaw, torch.zeros_like(lin)))


def non_diagonal_cost(bits, allowed, single_graced, p):
    n = popcount(bits)
    v = torch.zeros(bits.shape, dtype=torch.float32, device=bits.device)
    v = torch.where(n == 1, torch.full_like(v, p["single"]), v)
    v = torch.where(n == 2, torch.full_like(v, p["pair"]), v)
    v = torch.where(n == 3, torch.full_like(v, p["three"]), v)
    v = torch.where(n == 4, torch.full_like(v, p["four"]), v)
    return torch.where(allowed | single_graced, torch.zeros_like(v), v)


def air_dwell_value(air_t, leg_need, g_gait, grace=0.01, width=0.04):
    return ((air_t - grace) / width).clamp(0.0, 1.0).mean(-1) * (1.0 - leg_need * g_gait)


def wheel_placement_value(e1, e2, e3, er, K):
    front = ((e1 / 0.03) ** 2).clamp(max=4.0) + 10.0 * ((e2 / 0.02) ** 2).clamp(max=4.0) + ((e3 / 0.05) ** 2).clamp(max=4.0)
    rear = ((er / 0.05) ** 2).clamp(max=4.0)
    return (torch.cat([front, rear], -1) * K).sum(-1)


def hip_posture_value(q_hip, hip_need, free=math.radians(10.0), full=math.radians(24.0), cost=3.0):
    a = q_hip.abs()
    return (1.0 - hip_need) * (cost * ((a - free) / (full - free)).clamp(0.0, 1.0)).sum(-1)


def hip_limit_value(q_hip, limit=math.radians(24.0), width=math.radians(2.0), base=5.0, cap=50.0):
    a = q_hip.abs()
    x = (a - limit).clamp(min=0.0)
    return ((a > limit).float() * base * (1.0 + (x / width) ** 2)).clamp(max=cap).sum(-1)


def bank_target(v_x, wz, k=0.9, lim=0.25):
    """RR 8.1 (v2.3 sign): r* = -clamp(atan(0.9 v_x w_z / g), -0.25, 0.25); left turn -> negative roll."""
    return -torch.clamp(torch.atan(k * v_x * wz / cgs.G), -lim, lim)


def flat_orientation_value(g_b, v_x, wz, k=0.9, lim=0.25):
    r_star = bank_target(v_x, wz, k, lim)
    return g_b[:, 0] ** 2 + (g_b[:, 1] + torch.sin(r_star)) ** 2      # p* = 0


def tip_value(rho, start=0.5):
    return ((rho - start) / (1.0 - start)).clamp(0.0, 2.0) ** 2


def action_rate_value(da, cmd_x, scale, w0_half, dt, rate_hinge=True, hinge_k=1.0 / 15.0):
    ease = 1.0 - 0.6 * ramp(cmd_x, 4.0, 5.5)
    f = (da ** 2).sum(-1) * ease
    if rate_hinge:
        f = f + hinge_k * ((scale * da.abs() / dt - w0_half).clamp(min=0.0) ** 2).sum(-1)
    return f


def self_collision_value(gaps, r):
    from xterra_loco.mjlab.tasks.velocity.mdp.self_clearance import barrier

    return barrier(gaps, r)


def wheel_min_distance_value(d_pairs, d_min, width=0.04):
    return (((d_min - d_pairs) / width).clamp(0.0, 2.0) ** 2).sum(-1)


def cot_value(tau, dq, mass, v_xy_n, wz, copper=0.02, cap=3.0):
    power = (tau * dq).abs().sum(-1) + copper * (tau * tau).sum(-1)
    den = mass * cgs.G * torch.maximum(torch.maximum(v_xy_n, 0.25 * wz.abs()), torch.full_like(v_xy_n, 0.5))
    return (power / den).clamp(max=cap)


def saturation_value(tau, avail, floor=0.5, start=0.8):
    return (((tau.abs() / avail.clamp(min=floor)) - start) / (1.0 - start)).clamp(0.0, 1.0).sum(-1)


def penalty_cap_scale(values: dict, weights: dict, cap: float) -> torch.Tensor:
    """D19: one factor <= 1 so that sum_k |w_k| f_k <= cap (per second)."""
    total = sum(abs(float(weights[k])) * v for k, v in values.items())
    if not cap or cap <= 0:
        return torch.ones_like(total)
    return torch.where(total > cap, cap / total.clamp(min=1e-9), torch.ones_like(total))


# =========================================================================== #
# 1. High speed and forward tracking                                          #
# =========================================================================== #
def track_lin_vel_x(env, k: float = 0.25, sigma_min: float = 0.1, sigma_max: float = 2.5) -> torch.Tensor:
    """RR 1.1: exp(-(v_x - vbar^c_x)^2 / sigma^2), sigma = clamp(0.25 |vbar^c_x|, 0.1, 2.5)."""
    g, s = gates(env), cgs.cg_state(env)
    return track_x_value(s["v_yaw"][:, 0], g["v_ref"][:, 0], k, sigma_min, sigma_max)


def low_speed_linear(env, narrow_k: float = 0.3, width_floor: float = 0.5, narrow_share: float = 0.75) -> torch.Tensor:
    """RR 1.2 (D17): 0.75 narrow + 0.25 wide linear pull to vbar^c_xy; off during spot turns."""
    g, s = gates(env), cgs.cg_state(env)
    p = {"narrow_k": narrow_k, "width_floor": width_floor, "narrow_share": narrow_share}
    return low_speed_linear_value(s["v_yaw"][:, :2], g["v_ref"], g["cmd"], p)


def speed_beyond_rolling(env, margin: float = 0.2) -> torch.Tensor:
    """RR 1.3: [v^c_x > v_roll + 0.2] clamp((v_x - v_roll) / (v^c_x - v_roll), 0, 1) G_gait Y."""
    g, s = gates(env), cgs.cg_state(env)
    Y = _yaw_gate(g["cmd"][:, 2], s["wz"])
    return speed_beyond_rolling_value(s["v_yaw"][:, 0], g["cmd"][:, 0], g["g_gait"], Y, C().V_ROLL, margin)


def coordinated_stroke(env, v_max: float = 3.5, sigma_z: float = 0.8, cmd_ramp=(0.4, 1.0),
                       body_ramp=(0.0, 0.6)) -> torch.Tensor:
    """RR 1.4: mean over legs of c_i m_i clamp(-u_x, 0, 3.5)/3.5 exp(-(u_z/0.8)^2) x ramps (v_roll offsets)
    x G_gait x Y; m_i = 1 rear, [inside the placement window] front."""
    g, s = gates(env), cgs.cg_state(env)
    u = _axle_vel_rel_b(env)
    xf, xr = _placement_xy(env)
    e1, e2, e3, _ = _placement_errors(xf, xr, RW().PLACEMENT)
    inside = ((e1 <= 0) & (e2 <= 0) & (e3 <= 0)).float()
    m = torch.cat([inside, torch.ones_like(inside)], -1)
    Y = _yaw_gate(g["cmd"][:, 2], s["wz"])
    p = {"v_max": v_max, "sigma_z": sigma_z, "cmd_ramp": cmd_ramp, "body_ramp": body_ramp}
    return stroke_value(u, g["grounded"], m, g["cmd"][:, 0], s["v_yaw"][:, 0], g["g_gait"], Y, C().V_ROLL, p)


# =========================================================================== #
# 2. Sideways, turning and straight-line holding                              #
# =========================================================================== #
def track_lin_vel_y(env, k: float = 0.4, sigma_min: float = 0.08, sigma_max: float = 0.15) -> torch.Tensor:
    """RR 2.1: exp(-(v_y - vbar^c_y)^2 / sigma_y^2) x P (D17)."""
    g, s = gates(env), cgs.cg_state(env)
    return track_y_value(s["v_yaw"][:, 1], g["v_ref"][:, 1], k, sigma_min, sigma_max) * g["P"]


def hip_sidestep(env, lever_m: float = 0.46, vy_on: float = 0.05) -> torch.Tensor:
    """RR 2.2: hips moving the wheels toward the commanded side (lifted, only inside a diagonal lift) or
    pushing the body (planted), x the body's sideways progress; |v^c_y| >= 0.05."""
    g, s = gates(env), cgs.cg_state(env)
    dq = env.scene["robot"].data.joint_vel[:, joint_groups(env)["hip"]]
    in_D = (g["bits"] == 0) | (g["bits"] == DIAG_BITS[0]) | (g["bits"] == DIAG_BITS[1])
    return hip_sidestep_value(dq, g["air"], in_D, g["cmd"][:, 1], s["v_yaw"][:, 1], lever_m, vy_on)


def track_ang_vel_z(env, k: float = 0.4, sigma_min: float = 0.1, sigma_max: float = 0.8) -> torch.Tensor:
    """RR 2.3: exp(-(w_z - w_t)^2 / sigma^2), w_t = w^c_z or omega* on straights (D14), x P (D17)."""
    g, s = gates(env), cgs.cg_state(env)
    return track_wz_value(s["wz"], g["wz_t"], k, sigma_min, sigma_max) * g["P"]


def track_ang_vel_z_lin(env, floor: float = 0.3, k: float = 0.6) -> torch.Tensor:
    """RR 2.4: clamp(1 - |w_z - w_t| / max(0.3, 0.6 |w_t|), 0, 1) x P."""
    g, s = gates(env), cgs.cg_state(env)
    return track_wz_lin_value(s["wz"], g["wz_t"], floor, k) * g["P"]


def heading_hold(env, clip: float = 0.5) -> torch.Tensor:
    """RR 2.5: [|w^c_z| < 0.1] min(|wrap(psi - psi_ref)|, 0.5); psi_ref latched once the body stops turning."""
    g = gates(env)
    return (~g["turn_cmd"]).float() * g["heading_err"].abs().clamp(max=clip)


def straight_yaw_bias(env, std: float = 0.05) -> torch.Tensor:
    """RR 2.6: exp(-((LPF_1s(w_z) - omega*) / 0.05)^2) [|w^c_z| < 0.05] [|v^c_x| >= 0.5]
    clamp((v_x / v^c_x - 0.7) / 0.15, 0, 1); on from S2 (RR 12.3)."""
    if not xt.stage_at_least(env, C().STRAIGHT_YAW_BIAS_FROM):
        return torch.zeros(env.num_envs, device=env.device)
    g, s = gates(env), cgs.cg_state(env)
    return straight_yaw_bias_value(g["wz_lpf"], g["wz_t"], g["cmd"], s["v_yaw"][:, 0], std)


# =========================================================================== #
# 3. Stopping and standing still                                              #
# =========================================================================== #
def stopping_speed(env, cmd_off: float = 0.1) -> torch.Tensor:
    """RR 3.1: [|v^c_xy| < 0.1] relu(|v_xy| - profile): speed above the 3 m/s^2 stop profile
    (``stop_profile`` from the commands; default |vbar^c_xy|)."""
    g, s = gates(env), cgs.cg_state(env)
    off = g["cmd_n"] < cmd_off
    return off.float() * (s["v_yaw"][:, :2].norm(dim=-1) - g["stop_profile"]).clamp(min=0.0)


def stance_hold(env, std: float = 0.08, clip: float = 4.0, settle_s: float = 0.4) -> torch.Tensor:
    """RR 3.2: [standing or t_ep < 0.4 s] (sum_{thigh, calf} min(((q - q0)/0.08)^2, 4)
    + (1 - hip_need) sum_hips min(...))."""
    g = gates(env)
    jg = joint_groups(env)
    d = env.scene["robot"].data
    per = lambda ids: (((d.joint_pos[:, ids] - d.default_joint_pos[:, ids]) / std) ** 2).clamp(max=clip).sum(-1)  # noqa: E731
    f = per(jg["thigh"] + jg["calf"]) + (1.0 - g["hip_need"]) * per(jg["hip"])
    early = env.episode_length_buf.float() * env.step_dt < settle_s
    return f * (g["standing"] | early).float()


def no_command_motion(env, lin_cap: float = 3.0, yaw_cap: float = 2.0, wheel_cap: float = 45.0) -> torch.Tensor:
    """RR 3.3 (D13, D16): [|v^c_xy| < 0.1][|w^c_z| < 0.1] (min(|v_xy - vbar^c|^2, 3) + min(w_z^2, 2)
    + min(sum qdot_w^2, 45) once the stop profile has reached zero)."""
    g, s = gates(env), cgs.cg_state(env)
    on = (g["cmd_n"] < 0.1) & ~g["turn_cmd"]
    lin = ((s["v_yaw"][:, :2] - g["v_ref"]) ** 2).sum(-1).clamp(max=lin_cap)
    yaw = (s["wz"] ** 2).clamp(max=yaw_cap)
    dqw = env.scene["robot"].data.joint_vel[:, joint_groups(env)["wheel"]]
    at_rest = ~g["stopping"] & (g["v_ref"].norm(dim=-1) < 1e-6)
    wheel = (dqw ** 2).sum(-1).clamp(max=wheel_cap) * at_rest.float()
    return on.float() * (lin + yaw + wheel)


# =========================================================================== #
# Penalty sum cap (RR 0.2, D19): sections 4, 5, 7, 9                          #
# =========================================================================== #
def capped_penalties(env) -> tuple[dict, torch.Tensor]:
    """The raw f of the 13 capped penalties and the common scale factor, once per step."""
    step = int(env.common_step_counter)
    c = getattr(env, "_xt_capped", None)
    if c is not None and c[0] == step:
        return c[1], c[2]
    raw = {name: _RAW[name](env) for name in CAPPED}
    weights = {name: _weight(env, name) for name in CAPPED}
    scale = penalty_cap_scale(raw, weights, C().PENALTY_SUM_CAP)
    env._xt_capped = (step, raw, scale)
    xt.step_info(env).setdefault("penalty_scale", scale)
    return raw, scale


def _capped(env, name: str) -> torch.Tensor:
    raw, scale = capped_penalties(env)
    return raw[name] * scale


# --------------------------------------------------------------------------- 4. CG bounds, vertical
def _raw_cg_height_band(env) -> torch.Tensor:
    s = cgs.cg_state(env)
    Cf = C()
    p = {"above_h0": Cf.CG_BAND_ABOVE_H0, "below_h0": Cf.CG_BAND_BELOW_H0, "low_width": 0.02,
         "upper_factor": Cf.CG_BAND_UPPER_FACTOR}
    return cg_height_band_value(s["h"], s["h0"], s["h_lo"], s["h_safe"], s["h_limit"], p)


def cg_height_band(env) -> torch.Tensor:
    """RR 4.1 (D1): 0.2 min((relu(h - h_hi)/(h_limit - h_safe))^2, 9) + min((relu(h_lo - h)/0.02)^2, 9);
    h_hi = min(h_safe(v), h0 + 0.04), h_lo = max(h_lo_tab(v), h0 - 0.05). Capped (D19)."""
    return _capped(env, "cg_height_band")


def _raw_cg_vertical(env) -> torch.Tensor:
    g, s = gates(env), cgs.cg_state(env)
    one_pair = (g["bits"] == DIAG_BITS[0]) | (g["bits"] == DIAG_BITS[1])
    return cg_vertical_value(g["h_rate"], s["h"], g["h_lpf"], one_pair & (g["leg_need"] > 0))


def cg_vertical(env) -> torch.Tensor:
    """RR 4.2: clamp(dh/dt, -1, 1)^2 + min(((h - LPF_1s(h))/0.02)^2, 9); x 0.5 only with exactly one
    diagonal pair airborne and leg_need > 0. Capped (D19)."""
    return _capped(env, "cg_vertical")


def _raw_knee_height(env) -> torch.Tensor:
    g, s = gates(env), cgs.cg_state(env)
    z = s["knee_h"]
    if z is None:  # no knee terrain sensor: knee height above the wheel-contact plane
        a = env.scene["robot"]
        z = a.data.body_link_pos_w[:, cgs.body_ids(env, a, "_xt_calf_ids", "calf_link"), 2] - s["ground"].unsqueeze(-1)
    floor = knee_floor(g["leg_need"], g["cmd"][:, 2], RW().KNEE)
    return knee_height_value(z.reshape(env.num_envs, 4), floor, g["K"])


def knee_height(env) -> torch.Tensor:
    """RR 4.3: sum_knees clamp((z_floor - z_k)/0.02, 0, 2)^2 x K_i; floors 0.21/0.25, 0.19/0.23 with
    leg_need > 0, 0.17/0.21 with |w^c_z| >= 0.3. Capped (D19)."""
    return _capped(env, "knee_height")


def _raw_front_trunk_height_floor(env) -> torch.Tensor:
    return front_trunk_floor_value(cgs.cg_state(env)["h_front"])


def front_trunk_height_floor(env) -> torch.Tensor:
    """RR 4.4: min((relu(0.222 - h_f)/0.03)^2, 9). Capped (D19)."""
    return _capped(env, "front_trunk_height_floor")


# --------------------------------------------------------------------------- 5. CG bounds, horizontal
def cg_xy_zone_reward(env) -> torch.Tensor:
    """RR 5.1: [d <= 0.07] (0.5 + (1 - d/0.07)). A reward: not capped."""
    return zone_reward_value(cgs.cg_state(env)["d"])


def _raw_cg_xy_zone_penalty(env) -> torch.Tensor:
    s = cgs.cg_state(env)
    return zone_penalty_value(s["zone"], s["d"], s["r_box"], s["e_box"], s["e_quad"])


def cg_xy_zone_penalty(env) -> torch.Tensor:
    """RR 5.2: 0 / linear 0-3 / 3(1 + (e_box/0.02)^2) / min(... + 30(1 + (e_quad/0.02)^2), 180). Capped."""
    return _capped(env, "cg_xy_zone_penalty")


# =========================================================================== #
# 6. Gait                                                                      #
# =========================================================================== #
def diagonal_gait(env) -> torch.Tensor:
    """RR 6.1 (event, D15): at an opposite-pair diagonal lift-off >= 0.2 s after the previous one,
    (1/dt) leg_need pi G_gait min(dt_prev, 0.35)/0.35."""
    g, s = gates(env), cgs.cg_state(env)
    pi = diagonal_pi(s["v_yaw"][:, :2], g["cmd"], s["wz"])
    return g["diag_pay"] * g["leg_need"] * pi * g["g_gait"] / env.step_dt


def non_diagonal_gait(env) -> torch.Tensor:
    """RR 6.2: v(S) outside the allowed sets (single wheel free within 0.06 s of the last allowed set; the
    D18 kerb exception counts as allowed) + (1/dt) [same diagonal pair again within 1.5 s]."""
    g = gates(env)
    v = non_diagonal_cost(g["bits"], g["allowed"], g["single_graced"], RW().NON_DIAGONAL)
    return v + g["repeat"].float() / env.step_dt


def wheel_air_dwell(env, grace: float = 0.01, width: float = 0.04) -> torch.Tensor:
    """RR 6.3: mean_i clamp((t_air_i - 0.01)/0.04, 0, 1) (1 - leg_need G_gait)."""
    g = gates(env)
    return air_dwell_value(g["air_t"], g["leg_need"], g["g_gait"], grace, width)


def soft_landing(env, sensor_name: str = "wheels_ground_contact", max_force: float = 500.0) -> torch.Tensor:
    """RR 6.4 (per step, not an event): sum_i [touchdown_i] min(max over the landing substeps |F_i|, 500 N)."""
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    fh = sensor.data.force_history
    peak = fh.norm(dim=-1).max(dim=-1).values if fh is not None else sensor.data.force.norm(dim=-1)
    return (first * peak.reshape(first.shape).clamp(max=max_force)).sum(-1)


def leg_motion_when_rolling(env, cap: float = 25.0, front_w: float = 2.0, rear_w: float = 1.0) -> torch.Tensor:
    """RR 6.5: gamma sum_legs w_l sum_{thigh, calf} min(qdot^2, 25); gamma = (1 - leg_need)(1 - hip_need)
    [|v^c| >= 0.1][no push]."""
    g = gates(env)
    jg = joint_groups(env)
    dq = env.scene["robot"].data.joint_vel
    per = (dq[:, jg["thigh"]] ** 2).clamp(max=cap) + (dq[:, jg["calf"]] ** 2).clamp(max=cap)
    w = torch.tensor([front_w, front_w, rear_w, rear_w], device=env.device)
    gamma = (1.0 - g["leg_need"]) * (1.0 - g["hip_need"]) * (g["cmd"].norm(dim=-1) >= 0.1).float() \
        * (~g["push_recent"]).float()
    return gamma * (per * w).sum(-1)


# =========================================================================== #
# 7. Leg geometry                                                             #
# =========================================================================== #
def _raw_wheel_placement(env) -> torch.Tensor:
    g = gates(env)
    xf, xr = _placement_xy(env)
    e1, e2, e3, er = _placement_errors(xf, xr, RW().PLACEMENT)
    w = abs(float(xt.curr(env).get("wheel_placement_w", C().WHEEL_PLACEMENT_W[0])))
    return w * wheel_placement_value(e1, e2, e3, er, g["K"])


def wheel_placement(env) -> torch.Tensor:
    """RR 7.1: front windows (2 cm behind the hip soft, trunk front edge x10, 15 cm reach), rear window
    [-0.20, +0.04] around its hip; x K_i; x |curriculum weight| (-0.3 -> -0.5; static weight -1). Capped."""
    return _capped(env, "wheel_placement")


def _raw_front_knee_limit(env) -> torch.Tensor:
    g, s = gates(env), cgs.cg_state(env)
    x = s["k_b"][:, :2, 0]
    return ((((x - 0.158).clamp(min=0.0) / 0.02) ** 2).clamp(max=9.0) * g["K"][:, :2]).sum(-1)


def front_knee_limit(env) -> torch.Tensor:
    """RR 7.2: sum_front min((relu(x_k - 0.158)/0.02)^2, 9) x K_i. Capped."""
    return _capped(env, "front_knee_limit")


def _raw_front_thigh_above_parallel(env) -> torch.Tensor:
    g, s = gates(env), cgs.cg_state(env)
    dz = s["knee_dz"][:, :2]
    return ((((dz.clamp(min=0.0)) / 0.02) ** 2).clamp(max=4.0) * g["K"][:, :2]).sum(-1)


def front_thigh_above_parallel(env) -> torch.Tensor:
    """RR 7.3: sum_front min((relu(z_knee - z_hip)/0.02)^2, 4) (trunk frame) x K_i. Capped."""
    return _capped(env, "front_thigh_above_parallel")


def _raw_hip_posture(env) -> torch.Tensor:
    g = gates(env)
    q = env.scene["robot"].data.joint_pos[:, joint_groups(env)["hip"]]
    return hip_posture_value(q, g["hip_need"])


def hip_posture(env) -> torch.Tensor:
    """RR 7.4: (1 - hip_need) sum_hips 3 clamp((|q| - 10 deg)/14 deg, 0, 1). Capped."""
    return _capped(env, "hip_posture")


def _raw_hip_limit(env) -> torch.Tensor:
    q = env.scene["robot"].data.joint_pos[:, joint_groups(env)["hip"]]
    return hip_limit_value(q)


def hip_limit(env) -> torch.Tensor:
    """RR 7.5: sum_hips min(5 (1 + (relu(a - 24 deg)/2 deg)^2) [a > 24 deg], 50). Capped."""
    return _capped(env, "hip_limit")


# =========================================================================== #
# 8. Body stability and smoothness                                            #
# =========================================================================== #
def flat_orientation(env) -> torch.Tensor:
    """RR 8.1 (v2.3 sign): (g_x - sin p*)^2 + (g_y + sin r* cos p*)^2, p* = 0,
    r* = -clamp(atan(0.9 v_x w_z / g), -0.25, 0.25) from the measured v_x and w_z."""
    s = cgs.cg_state(env)
    return flat_orientation_value(env.scene["robot"].data.projected_gravity_b, s["v_yaw"][:, 0], s["wz"])


def tip_margin_lateral(env, start: float = 0.5) -> torch.Tensor:
    """RR 8.2: clamp((rho_lat - 0.5)/0.5, 0, 2)^2, wheel lines through all four wheels, d_out >= 2 cm."""
    return tip_value(cgs.cg_state(env)["r_lat"], start)


def tip_margin_longitudinal(env, start: float = 0.5) -> torch.Tensor:
    """RR 8.3: clamp((rho_lon - 0.5)/0.5, 0, 2)^2 with LPF_0.1s(dv_x/dt), d_fa >= 2 cm."""
    return tip_value(cgs.cg_state(env)["r_lon"], start)


def ang_vel_xy(env) -> torch.Tensor:
    """RR 8.4: (w_x^2 + w_y^2)(1 + 2 ramp(v^c_x; 2, 5))."""
    g = gates(env)
    w = env.scene["robot"].data.root_link_ang_vel_b[:, :2]
    return (w ** 2).sum(-1) * (1.0 + 2.0 * ramp(g["cmd"][:, 0], 2.0, 5.0))


def _leg_action_consts(env, term_names):
    """(action scale s_j, half zero-torque speed 0.5 w0_j) per leg action column (hip, thigh, calf)."""
    c = getattr(env, "_xt_leg_action_consts", None)
    if c is None:
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

        sc = dc.DHAV1W_ACTION_SCALE
        s = [sc[".*_hip_joint"], sc[".*_thigh_joint"], sc[".*_calf_joint"]] * len(term_names)
        w0 = [dc.HIP_NO_LOAD_SPEED, dc.HIP_NO_LOAD_SPEED, dc.KNEE_NO_LOAD_SPEED] * len(term_names)
        c = (torch.tensor(s, device=env.device), 0.5 * torch.tensor(w0, device=env.device))
        env._xt_leg_action_consts = c
    return c


def action_rate(env, action_term_names=POS_ACTION_TERMS) -> torch.Tensor:
    """RR 8.5 (D8): sum_legs (da)^2 (1 - 0.6 ramp(v^c_x; 4, 5.5)) + (1/15) sum_legs relu(s_j |da_j|/dt
    - 0.5 w0_j)^2 (w0 = 24.3 hip / thigh, 12.15 knee: the measured curve's zero-torque speeds)."""
    g = gates(env)
    am = env.action_manager
    cols = action_cols(env, action_term_names)
    da = am.action[:, cols] - am.prev_action[:, cols]
    s, w0h = _leg_action_consts(env, action_term_names)
    return action_rate_value(da, g["cmd"][:, 0], s, w0h, env.step_dt, C().RATE_HINGE)


def smoothness(env, action_term_names=POS_ACTION_TERMS) -> torch.Tensor:
    """RR 8.6: sum_legs (a_t - 2 a_{t-1} + a_{t-2})^2 (1 - 0.6 ramp(v^c_x; 4, 5.5))."""
    g = gates(env)
    am = env.action_manager
    cols = action_cols(env, action_term_names)
    j = am.action[:, cols] - 2.0 * am.prev_action[:, cols] + am.prev_prev_action[:, cols]
    return (j ** 2).sum(-1) * (1.0 - 0.6 * ramp(g["cmd"][:, 0], 4.0, 5.5))


def wheel_action_rate(env, action_term_names=VEL_ACTION_TERMS, cap: float = 3.0) -> torch.Tensor:
    """RR 8.7: min(sum_wheels (da)^2, 3)."""
    am = env.action_manager
    cols = action_cols(env, action_term_names)
    return ((am.action[:, cols] - am.prev_action[:, cols]) ** 2).sum(-1).clamp(max=cap)


# =========================================================================== #
# 9. Safety, limits, self-collision                                           #
# =========================================================================== #
def fall(env) -> torch.Tensor:
    """RR 9.1 (event): (1/dt) [terminated, not by time-out]; with w = -250 a fall costs 250."""
    return env.termination_manager.terminated.float() / env.step_dt


def _raw_self_collision(env) -> torch.Tensor:
    s = cgs.cg_state(env)
    sc = cgs.self_clearance_model(env)
    r = sc.tables(s["self_gap"].device, s["self_gap"].dtype)["pair_r"]
    return self_collision_value(s["self_gap"], r)


def self_collision(env) -> torch.Tensor:
    """RR 9.2: sum_pairs min((relu(r - gap)/r)^2, 4) + 0.5 sum_pairs [gap <= 0] over the analytic surface
    gaps of ``self_clearance.py`` (r per pair: ``self_clearance.PAIR_R``). Capped."""
    return _capped(env, "self_collision")


def _raw_wheel_min_distance(env) -> torch.Tensor:
    d = cgs.cg_state(env)["wheel_pair_d"]           # pairs FL-RL, FR-RR, FL-FR, RL-RR, FL-RR, FR-RL
    p = RW().WHEEL_MIN
    dmin = torch.tensor([p["front_rear"]] * 2 + [p["left_right"]] * 2 + [p["diagonal"]] * 2, device=d.device)
    return wheel_min_distance_value(d, dmin)


def wheel_min_distance(env) -> torch.Tensor:
    """RR 9.3: sum_pairs clamp((d_min - d)/0.04, 0, 2)^2; d_min 0.30 left-right, 0.40 front-rear, 0.45
    diagonal (wheel centres). Capped."""
    return _capped(env, "wheel_min_distance")


def _raw_joint_stop_proximity(env, margin: float = 0.1) -> torch.Tensor:
    d = env.scene["robot"].data
    ids = joint_groups(env)["legs"]
    q = d.joint_pos[:, ids]
    lim = d.joint_pos_limits[:, ids]
    return (margin - torch.minimum(q - lim[..., 0], lim[..., 1] - q)).clamp(min=0.0).sum(-1)


def joint_stop_proximity(env) -> torch.Tensor:
    """RR 9.4: sum_legs relu(0.1 - distance to the nearer hard stop) (wheels have none). Capped."""
    return _capped(env, "joint_stop_proximity")


# =========================================================================== #
# 10. Energy and actuators                                                    #
# =========================================================================== #
def cost_of_transport(env, copper_k: float = 0.02, cap: float = 3.0) -> torch.Tensor:
    """RR 10.1: min(sum_j (|tau qdot| + 0.02 tau^2) / (m g max(|v_xy|, 0.25|w_z|, 0.5)), 3), 16 joints,
    m with the payload."""
    s = cgs.cg_state(env)
    d = env.scene["robot"].data
    return cot_value(d.qfrc_actuator, d.joint_vel, s["mass"], s["v_yaw"][:, :2].norm(dim=-1), s["wz"], copper_k, cap)


def available_leg_torque(env, dq_legs: torch.Tensor) -> torch.Tensor:
    """tau_avail(qdot) on the measured curve (same function as the simulator's leg actuators)."""
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
    from xterra_loco.mjlab.assets.dhav1w.measured_actuator import measured_torque_limit_t

    c = getattr(env, "_xt_sat_consts", None)
    if c is None:
        sat = torch.tensor([dc.EFFORT_HIP, dc.EFFORT_HIP, dc.EFFORT_KNEE] * 4, device=dq_legs.device)
        vnl = torch.tensor([dc.HIP_NO_LOAD_SPEED, dc.HIP_NO_LOAD_SPEED, dc.KNEE_NO_LOAD_SPEED] * 4, device=dq_legs.device)
        c = (sat, vnl)
        env._xt_sat_consts = c
    return measured_torque_limit_t(dq_legs, c[0], c[1])


def actuator_saturation(env) -> torch.Tensor:
    """RR 10.2: sum_legs clamp((|tau|/max(tau_avail(qdot), 0.5) - 0.8)/0.2, 0, 1), measured curve."""
    d = env.scene["robot"].data
    ids = joint_groups(env)["legs"]
    dq = d.joint_vel[:, ids]
    return saturation_value(d.qfrc_actuator[:, ids], available_leg_torque(env, dq))


# =========================================================================== #
# 11. Terrain, kerbs and low friction                                         #
# =========================================================================== #
def kerb_lift(env) -> torch.Tensor:
    """RR 11.1 (event, D18): when wheel i gets past an edge it struck on an obstacle tile, (1/dt) kappa_i
    clamp(best axle rise in its strike windows / 0.12, 0, 1); the rise counts only on steps with
    [v^c_x >= 0.3 or |v^c_y| >= 0.1], [S in D or S = {i}], G_gait and t_stall <= 2 s. Once per edge."""
    return gates(env)["kerb_pay"].sum(-1) / env.step_dt


def wheel_slip_low_mu(env, mu_max: float = 0.35, cap: float = 3.0) -> torch.Tensor:
    """RR 11.2: sum_{grounded i} [mu_i < 0.35] min(|v_hub,x - qdot_w r_w|, 3), x |WHEEL_SLIP_W[stage]|
    (0 before S5a; static weight -1)."""
    w = abs(float(C().WHEEL_SLIP_W.get(xt.stage(env), 0.0)))
    if w == 0.0:
        return torch.zeros(env.num_envs, device=env.device)
    from xterra_loco.mjlab.tasks.velocity.mdp.gates import _axle_sites

    g = gates(env)
    d = env.scene["robot"].data
    v_hub = cgs.to_base(d.root_link_quat_w, d.site_lin_vel_w[:, _axle_sites(env)])[..., 0]
    roll = d.joint_vel[:, joint_groups(env)["wheel"]] * C().WHEEL_RADIUS
    slip = (v_hub - roll).abs().clamp(max=cap)
    return w * (slip * (g["grounded"] & (g["mu_w"] < mu_max)).float()).sum(-1)


# The raw (uncapped) functions of the capped terms.
_RAW = {
    "cg_height_band": _raw_cg_height_band,
    "cg_vertical": _raw_cg_vertical,
    "knee_height": _raw_knee_height,
    "front_trunk_height_floor": _raw_front_trunk_height_floor,
    "cg_xy_zone_penalty": _raw_cg_xy_zone_penalty,
    "wheel_placement": _raw_wheel_placement,
    "front_knee_limit": _raw_front_knee_limit,
    "front_thigh_above_parallel": _raw_front_thigh_above_parallel,
    "hip_posture": _raw_hip_posture,
    "hip_limit": _raw_hip_limit,
    "self_collision": _raw_self_collision,
    "wheel_min_distance": _raw_wheel_min_distance,
    "joint_stop_proximity": _raw_joint_stop_proximity,
}

TERMS = (
    "track_lin_vel_x", "low_speed_linear", "speed_beyond_rolling", "coordinated_stroke",
    "track_lin_vel_y", "hip_sidestep", "track_ang_vel_z", "track_ang_vel_z_lin", "heading_hold", "straight_yaw_bias",
    "stopping_speed", "stance_hold", "no_command_motion",
    "cg_height_band", "cg_vertical", "knee_height", "front_trunk_height_floor",
    "cg_xy_zone_reward", "cg_xy_zone_penalty",
    "diagonal_gait", "non_diagonal_gait", "wheel_air_dwell", "soft_landing", "leg_motion_when_rolling",
    "wheel_placement", "front_knee_limit", "front_thigh_above_parallel", "hip_posture", "hip_limit",
    "flat_orientation", "tip_margin_lateral", "tip_margin_longitudinal", "ang_vel_xy", "action_rate", "smoothness",
    "wheel_action_rate",
    "fall", "self_collision", "wheel_min_distance", "joint_stop_proximity",
    "cost_of_transport", "actuator_saturation",
    "kerb_lift", "wheel_slip_low_mu",
)
assert len(TERMS) == 44

__all__ = list(TERMS)
