"""CG v2 terms (``...-TwoFold-CG-V2``; ``CG_V2_PLAN.md``). Rewards, termination and monitor only.

Everything reads the TRUE simulator state (training only). Nothing reaches the actor, so the
3,000-in / 16-out policy contract is unchanged.

  A  legs / wheels apart      ``leg_gaps`` (tyre-gap geometry), ``self_collision_skin`` (soft barrier),
                              ``virtual_self_collision`` (near-contact charged like a collision),
                              ``self_contact_termination`` (a REAL self-collision ends the episode),
                              ``wheelbase_floor`` (same-side front-rear distance, low speeds)
  B  trunk off the ground     ``trunk_clearance`` (lowest trunk point above the highest ground under the
                              trunk, from the ``terrain_scan`` rays), ``trunk_clearance_barrier``
  C  joints by role           ``stance_width_adaptive`` (hips: widen only when balance needs it),
                              ``coordinated_stroke_thigh`` (thigh: the rearward sweep and lift),
                              ``stride_air_time_fast`` (longer flight allowed at the top speeds)
     monitor                  ``cg_v2_monitor`` (gaps, clearance, gait contact pattern, joint power shares)

The new penalties ramp in over ``ramp_iters`` fine-tune iterations (``new_terms_ramp``); the
self-collision termination is on from iteration 0.
"""

from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from . import cg_terms as cgt
from . import finetune10 as f10
from . import skate_rewards as skr

_ROBOT = SceneEntityCfg("robot")

# ---- geometry (dhav1w.xml, read only) ----
WHEEL_R = 0.086        # wheel cylinder radius
WHEEL_HALF_W = 0.027   # wheel cylinder half-width
CALF_R = 0.015         # calf collision cylinders
SAME_SIDE = ((0, 2), (1, 3))                      # FL-RL, FR-RR: wheels in one plane
CROSS = ((0, 1), (2, 3), (0, 3), (1, 2))          # front pair, rear pair, diagonals
ALL_PAIRS = SAME_SIDE + CROSS
# Trunk underside points, base frame: the 8 bottom corners of trunk_collision (half 0.1781 x 0.10 x
# 0.057) and the 4 under-trunk boxes (trunk_*_collision at x +-0.12, y +-0.07, bottom z -0.107).
_TRUNK_PTS = tuple((sx * 0.1781, sy * 0.10, -0.057) for sx in (1, -1) for sy in (1, -1)) + \
    tuple((sx * 0.13, sy * 0.085, -0.107) for sx in (1, -1) for sy in (1, -1))
# Footprint under the trunk in the yaw frame (half-extents, m) where ground hits count.
TRUNK_FOOT_X = 0.25
TRUNK_FOOT_Y = 0.15
# Joint columns (interleaved per leg: hip, thigh, calf, wheel).
HIP_COLS = (0, 4, 8, 12)
THIGH_COLS = (1, 5, 9, 13)
CALF_COLS = (2, 6, 10, 14)


def new_terms_ramp(env, ramp_iters: int = 500) -> float:
    """0 -> 1 over the first ``ramp_iters`` fine-tune iterations (1 when no stage state, e.g. play).

    With ``cfg.xt_v2_ramp_from_start`` (the -CG-V2-FT task, warm-started from 34,900 whose stage
    counter is already ~34,900), the ramp counts from the first iteration of THIS fine-tune instead;
    the start is kept in ``env._xt_speed_v2ramp`` so it survives --resume (``_xt_speed*`` state)."""
    phase, ft = cgt.cg_phase(env)
    if phase < 2:
        return 0.0
    ft0 = 0
    if getattr(getattr(env, "cfg", None), "xt_v2_ramp_from_start", False) and getattr(env, "_xt_speed_cg", None):
        st = getattr(env, "_xt_speed_v2ramp", None)
        if not st:
            st = {"ft0": int(ft)}
            env._xt_speed_v2ramp = st
        ft0 = int(st["ft0"])
    return min(1.0, max(0, ft - ft0) / max(1, int(ramp_iters)))


def _cmd_vx(env, command_name: str = "twist") -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, 0]


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return ((x - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- A: gaps
def point_seg_dist(p, a, b, eps: float = 1e-9) -> torch.Tensor:
    """Distance from points p to segments a-b (batched, [..., 3])."""
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=eps)).clamp(0.0, 1.0)
    return (p - (a + ab * t[..., None])).norm(dim=-1)


def pair_gaps(knee: torch.Tensor, wheel: torch.Tensor) -> torch.Tensor:
    """Surface gaps (m) for the 6 leg pairs, (B, 6) in ``ALL_PAIRS`` order, from knee and wheel-centre
    positions (B, 4, 3), any common frame.

    Same side (wheels in one plane): the smallest of
      tyre gap          |w_i - w_j| - 2 r_wheel
      wheel vs calf     dist(w_i, calf_j) - r_wheel - r_calf   (and i <-> j)
      calf vs calf      dist(calf_i, calf_j) - 2 r_calf
    Cross pairs (different planes): lower-leg segment distance - (wheel half-width + calf radius + 1.8 cm),
    i.e. ~0 when the inner faces of the two lower legs meet."""
    out = []
    for i, j in SAME_SIDE:
        tyre = (wheel[:, i] - wheel[:, j]).norm(dim=-1) - 2.0 * WHEEL_R
        wc1 = point_seg_dist(wheel[:, i], knee[:, j], wheel[:, j]) - WHEEL_R - CALF_R
        wc2 = point_seg_dist(wheel[:, j], knee[:, i], wheel[:, i]) - WHEEL_R - CALF_R
        cc = f10.seg_seg_dist(knee[:, i], wheel[:, i], knee[:, j], wheel[:, j]) - 2.0 * CALF_R
        out.append(torch.minimum(torch.minimum(tyre, cc), torch.minimum(wc1, wc2)))
    for i, j in CROSS:
        d = f10.seg_seg_dist(knee[:, i], wheel[:, i], knee[:, j], wheel[:, j])
        out.append(d - (WHEEL_HALF_W + CALF_R + 0.018))
    return torch.stack(out, dim=-1)


def leg_gaps(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(B, 6) surface gaps of the 6 leg pairs (same side first), cached per env step."""
    key = int(env.common_step_counter)
    c = getattr(env, "_xt_v2_gaps", None)
    if c is not None and c[0] == key:
        return c[1]
    a = env.scene[asset_cfg.name]
    knee = a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_calf_ids", "calf_link")]
    wheel = a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")]
    g = torch.nan_to_num(pair_gaps(knee, wheel), nan=1.0)
    env._xt_v2_gaps = (key, g)
    return g


def skin_penalty(gaps: torch.Tensor, gap_same: float, gap_cross: float, width: float, clip: float) -> torch.Tensor:
    """Sum over pairs of ((skin - gap) / width)^2, the ratio clipped at ``clip``; skin per pair type."""
    skin = torch.tensor([gap_same] * len(SAME_SIDE) + [gap_cross] * len(CROSS), device=gaps.device, dtype=gaps.dtype)
    return (((skin - gaps) / width).clamp(0.0, clip) ** 2).sum(-1)


def self_collision_skin(env, gap_same: float = 0.05, gap_cross: float = 0.04, width: float = 0.04,
                        clip: float = 3.0, ramp_iters: int = 500) -> torch.Tensor:
    """A2/A3 virtual skin (training only): soft barrier once two lower legs come within ``gap_same``
    (same side, tyre gap) or ``gap_cross`` (left/right, diagonal) of touching. Negative weight."""
    return skin_penalty(leg_gaps(env), gap_same, gap_cross, width, clip) * new_terms_ramp(env, ramp_iters)


def virtual_self_collision(env, gap_m: float = 0.015, ramp_iters: int = 500) -> torch.Tensor:
    """A4: number of leg pairs closer than ``gap_m`` (near-contact counted as a self-collision).
    Penalty only (no termination); a REAL contact ends the episode (``self_contact_termination``)."""
    return (leg_gaps(env) < gap_m).float().sum(-1) * new_terms_ramp(env, ramp_iters)


def self_contact_arm_update(st: dict, hit_frac: float, arm_rate: float, hold_steps: int, max_steps: int,
                            alpha: float) -> dict:
    """Section 19: EMA of the per-step self-contact fraction; latch ``armed`` once the EMA has stayed
    below ``arm_rate`` for ``hold_steps`` consecutive steps, or after ``max_steps`` steps at the latest."""
    if st.get("armed"):
        return st
    st["ema"] = float(st.get("ema", hit_frac)) + alpha * (hit_frac - float(st.get("ema", hit_frac)))
    st["below"] = int(st.get("below", 0)) + 1 if st["ema"] < arm_rate else 0
    st["n"] = int(st.get("n", 0)) + 1
    if st["below"] >= hold_steps or st["n"] >= max_steps:
        st["armed"] = True
    return st


def self_contact_termination(env, sensor_name: str = "self_contact", ramp_iters: int | None = None,
                             arm_rate: float | None = None, arm_hold_iters: int = 100, arm_max_iters: int = 3000,
                             steps_per_iter: int = 24, ema_iters: int = 50) -> torch.Tensor:
    """Q1: any real contact between a leg body (thigh, calf, wheel) and another robot body ends the
    episode (charged by ``fall``, -250, like a trunk contact).

    ``ramp_iters`` (section 14): never armed while the new terms ramp in. ``arm_rate`` (section 19): after
    the ramp, armed only once the training self-contact fraction (EMA over ~``ema_iters`` iterations) has
    stayed below ``arm_rate`` for ``arm_hold_iters`` iterations, or after ``arm_max_iters`` at the latest;
    latched and persisted in ``env._xt_speed_selfc``. Armed at a fixed iteration it cut 35,400's rear-thigh
    stroke power 35 % (flat speed -5.5 %) to remove the last DR-induced calf/trunk grazes."""
    found = env.scene[sensor_name].data.found
    hit = (found > 0).any(dim=-1)
    if ramp_iters is not None and new_terms_ramp(env, ramp_iters) < 1.0:
        return torch.zeros_like(hit)
    if arm_rate is None:
        return hit
    st = getattr(env, "_xt_speed_selfc", None) or {}
    if not st.get("armed"):
        st = self_contact_arm_update(st, float(hit.float().mean()), float(arm_rate), int(arm_hold_iters * steps_per_iter),
                                     int(arm_max_iters * steps_per_iter), 1.0 / max(1, ema_iters * steps_per_iter))
        env._xt_speed_selfc = st
    return hit if st.get("armed") else torch.zeros_like(hit)


# trunk_collision box in the base frame (dhav1w.xml: type box, size 0.1781 0.10 0.057, centred)
TRUNK_HALF = (0.1781, 0.10, 0.057)
# fractions of knee -> wheel along the calf; vs MuJoCo mj_geomDistance over 400 random stroke poses: 0 false
# fires (gap < 4 cm while exact >= 6 cm), 0.06 % misses (>= 4 cm while exact < 2 cm), bias +0.9 cm
KNEE_SAMPLES = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65)


def box_signed_dist(p: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Signed distance of points p (..., 3) to a centred axis-aligned box (negative inside)."""
    q = p.abs() - half
    return q.clamp(min=0.0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0.0)


def knee_trunk_gaps_b(knee_b: torch.Tensor, wheel_b: torch.Tensor) -> torch.Tensor:
    """(B, 4) surface gap (m) between each upper calf (sampled along knee -> wheel) and the trunk box,
    inputs in the base frame (B, 4, 3)."""
    half = torch.tensor(TRUNK_HALF, device=knee_b.device, dtype=knee_b.dtype)
    d = torch.stack([box_signed_dist(knee_b + t * (wheel_b - knee_b), half) for t in KNEE_SAMPLES], dim=-1)
    return d.min(dim=-1).values - CALF_R


def knee_trunk_clearance(env, margin_m: float = 0.04, width_m: float = 0.04, clip: float = 3.0,
                         ramp_iters: int = 500, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Section 14: smooth barrier on the upper-calf / trunk gap, the pair the leg skin does not cover
    (52 of 66 self-contacts of 34,900 at 6 m/s in training were front calf vs trunk; MuJoCo eval min
    clearance of that pair 2.2 cm). Sum over legs of ((margin - gap) / width)^2, ratio clipped. Negative weight."""
    a = env.scene[asset_cfg.name]
    pos, quat = a.data.root_link_pos_w, a.data.root_link_quat_w
    def to_b(x):
        n = x.shape[1]
        return quat_apply_inverse(quat.unsqueeze(1).expand(-1, n, -1).reshape(-1, 4),
                                  (x - pos.unsqueeze(1)).reshape(-1, 3)).reshape(-1, n, 3)
    knee = to_b(a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_calf_ids", "calf_link")])
    wheel = to_b(a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")])
    g = torch.nan_to_num(knee_trunk_gaps_b(knee, wheel), nan=1.0)
    env._xt_v2_knee_trunk_gap = g
    return (((margin_m - g) / width_m).clamp(0.0, clip) ** 2).sum(-1) * new_terms_ramp(env, ramp_iters)


def wheelbase_floor(env, asset_cfg: SceneEntityCfg, min_m: float = 0.40, band_m: float = 0.05,
                    gate: tuple[float, float] = (3.0, 3.6), command_name: str = "twist",
                    ramp_iters: int = 500, agility_relax: float = 0.0, vy_ref: float = 0.25,
                    wz_ref: float = 0.4) -> torch.Tensor:
    """A5: same-side front-to-rear axle distance below ``min_m`` (default stance ~0.54 m), quadratic,
    summed over both sides. On below gate[0] m/s command, off above gate[1] (the gallop stride may close
    the wheelbase; the skin still guards it there). Negative weight.

    Relaxed by ``agility_relax`` under sideways / turn commands (``agility_scale``): 34,900 turns on the
    spot by pulling front and rear wheels together to a 0.22-0.24 m wheelbase and pivoting, which this
    floor forbade (v2 at 7,700 reached 1-8 % of the spot-turn command, 34,900 100 %)."""
    p = skr._axle_pos_b(env, asset_cfg)
    wb = torch.stack((p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 3, 0]), dim=1)
    pen = (((min_m - wb) / band_m).clamp(0.0, 2.0) ** 2).sum(-1)
    slow = 1.0 - _ramp(_cmd_vx(env, command_name).abs(), *gate)
    agile = skr.agility_scale(env, command_name, agility_relax, vy_ref, wz_ref)
    return pen * slow * agile * new_terms_ramp(env, ramp_iters)


# --------------------------------------------------------------------------- B: trunk clearance
def trunk_clearance(env, sensor_name: str = "terrain_scan", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(B,) lowest trunk point minus the HIGHEST ground hit under the trunk footprint (m). Sees an
    obstacle between the wheels, which the CG height (measured from the wheel contacts) cannot.
    Cached per env step. With no hit inside the footprint, the clearance above the lowest wheel contact."""
    key = int(env.common_step_counter)
    c = getattr(env, "_xt_v2_clear", None)
    if c is not None and c[0] == key:
        return c[1]
    a = env.scene[asset_cfg.name]
    quat = a.data.root_link_quat_w
    pos = a.data.root_link_pos_w
    B = quat.shape[0]
    pts_b = torch.tensor(_TRUNK_PTS, device=env.device, dtype=pos.dtype)  # (P, 3)
    P = pts_b.shape[0]
    pts_w = quat_apply(quat.unsqueeze(1).expand(B, P, 4).reshape(-1, 4),
                       pts_b.unsqueeze(0).expand(B, P, 3).reshape(-1, 3)).reshape(B, P, 3) + pos.unsqueeze(1)
    low = pts_w[..., 2].min(dim=1).values
    d = env.scene[sensor_name].data
    hit = d.hit_pos_w  # (B, N, 3)
    ok = d.distances >= 0.0
    # hit offsets in the yaw frame
    yaw_fwd = quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(B, 3))
    fx = torch.nn.functional.normalize(yaw_fwd[:, :2], dim=-1)  # (B, 2)
    rel = hit[..., :2] - pos[:, None, :2]
    dx = rel[..., 0] * fx[:, None, 0] + rel[..., 1] * fx[:, None, 1]
    dy = -rel[..., 0] * fx[:, None, 1] + rel[..., 1] * fx[:, None, 0]
    inside = ok & (dx.abs() <= TRUNK_FOOT_X) & (dy.abs() <= TRUNK_FOOT_Y)
    gz = torch.where(inside, hit[..., 2], torch.full_like(hit[..., 2], -1e3)).max(dim=1).values
    wheel = a.data.body_link_pos_w[:, f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")]
    fallback = wheel[..., 2].min(dim=1).values - WHEEL_R
    ground = torch.where(inside.any(dim=1), gz, fallback)
    clr = torch.nan_to_num(low - ground, nan=1.0)
    env._xt_v2_clear = (key, clr)
    return clr


def clearance_penalty(clr: torch.Tensor, safe_m: float = 0.10, hard_m: float = 0.04,
                      hard_scale: float = 4.0) -> torch.Tensor:
    """0 above ``safe_m``; ((safe - c) / (safe - hard))^2 below it, plus ``hard_scale`` x
    ((hard - c) / hard)^2 below ``hard_m`` (steep near contact). Clipped ratios."""
    soft = ((safe_m - clr) / (safe_m - hard_m)).clamp(0.0, 2.0) ** 2
    hard = hard_scale * ((hard_m - clr) / hard_m).clamp(0.0, 1.5) ** 2
    return soft + hard


def trunk_clearance_barrier(env, sensor_name: str = "terrain_scan", safe_m: float = 0.10, hard_m: float = 0.04,
                            hard_scale: float = 4.0, ramp_iters: int = 500) -> torch.Tensor:
    """B2: barrier on ``trunk_clearance``. Negative weight. The hard floor is the trunk-contact
    termination (all five trunk geoms)."""
    return clearance_penalty(trunk_clearance(env, sensor_name), safe_m, hard_m, hard_scale) * new_terms_ramp(env, ramp_iters)


# --------------------------------------------------------------------------- C: joints by role
def balance_demand(r_lat: torch.Tensor, sin_roll: torch.Tensor, roll_rate: torch.Tensor, vx: torch.Tensor,
                   r_lat_lo: float = 0.25, r_lat_hi: float = 0.60, roll_lo: float = 0.05, roll_hi: float = 0.20,
                   rate_lo: float = 0.5, rate_hi: float = 2.5, v_lo: float = 4.0, v_hi: float = 6.5,
                   v_share: float = 0.4) -> torch.Tensor:
    """(B,) 0..1: how much the robot needs a wide track right now. Max of: lateral tip ratio r_lat
    (turning at speed), roll angle, roll rate (pushes, uneven ground), and ``v_share`` x speed."""
    d = torch.stack([
        _ramp(r_lat, r_lat_lo, r_lat_hi),
        _ramp(sin_roll.abs(), roll_lo, roll_hi),
        _ramp(roll_rate.abs(), rate_lo, rate_hi),
        v_share * _ramp(vx, v_lo, v_hi),
    ], dim=-1)
    return torch.nan_to_num(d.max(dim=-1).values, nan=0.0)


def width_penalty(w: torch.Tensor, target: torch.Tensor, deadband: float, band: float) -> torch.Tensor:
    """Sum over the pairs (B, 2) of ((|w - target| - deadband)+ / band)^2, ratio clipped at 2."""
    return ((((w - target.unsqueeze(-1)).abs() - deadband).clamp(min=0.0) / band).clamp(0.0, 2.0) ** 2).sum(-1)


def stance_width_adaptive(env, asset_cfg: SceneEntityCfg, w0: float = 0.395, w_max: float = 0.50,
                          deadband: float = 0.03, band: float = 0.05, ramp_iters: int = 500,
                          command_name: str = "twist", agility_relax: float = 0.0, vy_ref: float = 0.25,
                          wz_ref: float = 0.4) -> torch.Tensor:
    """C3 (Q2): hips set the track width; wide only when balance needs it. Target track (front and
    rear pair) = w0 + (w_max - w0) x ``balance_demand``; deviation beyond ``deadband`` costs. So the
    default width when nothing threatens balance (no inertia, actuator or obstacle cost of a wide
    stance), wider in fast turns, after pushes, on rolling ground and at top speed. Negative weight.

    Relaxed by ``agility_relax`` under sideways / turn commands: with wheels that cannot steer, a
    sidestep swings the hips, so the track width varies (34,900: 0.26-0.53 m at a 0.5 m/s sideways
    command, charged 80-90 % of the time by this term; v2 at 7,700 did not move sideways at all)."""
    s = cgt.cg_state(env)
    a = env.scene[asset_cfg.name]
    p = skr._axle_pos_b(env, asset_cfg)
    w = torch.stack((p[:, 0, 1] - p[:, 1, 1], p[:, 2, 1] - p[:, 3, 1]), dim=1)
    dem = balance_demand(s["r_lat"], a.data.projected_gravity_b[:, 1], a.data.root_link_ang_vel_b[:, 0],
                         s["v_b"][:, 0])
    tgt = w0 + (w_max - w0) * dem
    agile = skr.agility_scale(env, command_name, agility_relax, vy_ref, wz_ref)
    return width_penalty(w, tgt, deadband, band) * agile * new_terms_ramp(env, ramp_iters)


def thigh_share(v_thigh_x: torch.Tensor, v_calf_x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Share of the rearward hub sweep (body frame x < 0) produced by the thigh joint, 0..1."""
    t = (-v_thigh_x).clamp(min=0.0)
    c = (-v_calf_x).clamp(min=0.0)
    return t / (t + c + eps)


def joint_hub_vel_x(env, asset_cfg: SceneEntityCfg = _ROBOT) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4) x-velocity (base frame) of each wheel hub produced by the thigh joint alone and by the calf
    joint alone: qd x (axis x (hub - joint)), the joint axis being the link's y axis (dhav1w.xml)."""
    a = env.scene[asset_cfg.name]
    d = a.data
    th = f10._body_ids(env, a, "_xt_v2_thigh_ids", "thigh_link")
    ca = f10._body_ids(env, a, "_xt10_calf_ids", "calf_link")
    wh = f10._body_ids(env, a, "_xt10_wheel_ids", "wheel")
    B = d.root_link_quat_w.shape[0]
    hub = d.body_link_pos_w[:, wh]
    ey = torch.tensor([0.0, 1.0, 0.0], device=env.device).expand(B * 4, 3)

    def part(ids, cols):
        ax = quat_apply(d.body_link_quat_w[:, ids].reshape(-1, 4), ey).reshape(B, 4, 3)
        v = torch.cross(ax, hub - d.body_link_pos_w[:, ids], dim=-1) * d.joint_vel[:, list(cols)].unsqueeze(-1)
        q = d.root_link_quat_w.unsqueeze(1).expand(B, 4, 4).reshape(-1, 4)
        return quat_apply_inverse(q, v.reshape(-1, 3)).reshape(B, 4, 3)[..., 0]

    return part(th, THIGH_COLS), part(ca, CALF_COLS)


def coordinated_stroke_thigh(env, sensor_name: str, asset_cfg: SceneEntityCfg, command_name: str,
                             v_max: float = 3.5, sigma_z: float = 0.8, cmd_ramp: tuple[float, float] = (3.4, 4.0),
                             body_ramp: tuple[float, float] = (3.2, 3.8), share_base: float = 0.6,
                             share_gain: float = 0.8, leg_w: tuple[float, float] = (1.0, 1.0)) -> torch.Tensor:
    """C1: ``skate_rewards.coordinated_stroke`` with a per-leg multiplier ``share_base + share_gain x
    thigh_share``: 0.6 when the calf alone sweeps the hub back, 1.0 at an even split, 1.4 when the
    thigh does it. The calves already run at their no-load speed while the thighs sit at 20-40 %, so
    a longer, faster stroke has to come from the thigh. Same gates as the stock term.

    ``leg_w`` = (front, rear) weight per leg (mean 1 keeps an even four-leg push unchanged): the
    bio-inspired rear drive (galloping animals push with the hind legs; the forelegs mostly support
    and vault), e.g. (0.7, 1.3) makes a rear push worth 1.86 x a front push."""
    v = skr._axle_vel_rel_b(env, asset_cfg)
    push = torch.clamp(-v[..., 0], min=0.0, max=v_max) / v_max
    flat = torch.exp(-((v[..., 2] / sigma_z) ** 2))
    grounded = (~skr._airborne(env, sensor_name)).float()
    vt, vc = joint_hub_vel_x(env)
    mult = share_base + share_gain * thigh_share(vt, vc)
    lw = torch.tensor([leg_w[0], leg_w[0], leg_w[1], leg_w[1]], device=v.device, dtype=v.dtype)
    per = (push * flat * grounded * mult * lw).mean(dim=1)
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    c = _cmd_vx(env, command_name)
    return per * _ramp(c, *cmd_ramp) * _ramp(vx, *body_ramp)


# --------------------------------------------------------------------------- D: CG over the contacts
_HULL = (0, 2, 3, 1)  # FL -> RL -> RR -> FR: counter-clockwise seen from above (x forward, y left)


def polygon_margin(pts: torch.Tensor, mask: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Signed distance (m) of points ``z`` (B, 2) to the polygon of the wheels in contact (``pts``
    (B, 4, 2) in FL FR RL RR order, ``mask`` (B, 4)), positive inside. The wheels are visited in the
    fixed counter-clockwise order FL, RL, RR, FR, skipping those not in contact, so the result is the
    margin of the support triangle / quadrilateral. Meaningful only with >= 3 contacts (+inf otherwise)."""
    P = pts[:, list(_HULL)]
    M = mask[:, list(_HULL)]
    out = torch.full(z.shape[:1], float("inf"), device=z.device, dtype=z.dtype)
    for i in range(4):
        j1, j2, j3 = (i + 1) % 4, (i + 2) % 4, (i + 3) % 4
        b = torch.where(M[:, j1, None], P[:, j1], torch.where(M[:, j2, None], P[:, j2], P[:, j3]))
        a = P[:, i]
        e = b - a
        d = (e[:, 0] * (z[:, 1] - a[:, 1]) - e[:, 1] * (z[:, 0] - a[:, 0])) / e.norm(dim=-1).clamp(min=1e-6)
        out = torch.where(M[:, i], torch.minimum(out, d), out)
    return out


def pair_line_dist(pts: torch.Tensor, mask: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Distance (m) of ``z`` to the segment between the two wheels in contact (rows with exactly two)."""
    order = torch.sort(mask.float(), dim=1, descending=True, stable=True).indices
    a = torch.gather(pts, 1, order[:, 0:1, None].expand(-1, 1, 2)).squeeze(1)
    b = torch.gather(pts, 1, order[:, 1:2, None].expand(-1, 1, 2)).squeeze(1)
    e = b - a
    t = (((z - a) * e).sum(-1) / (e * e).sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
    return (z - (a + t.unsqueeze(-1) * e)).norm(dim=-1)


def zmp_b(s: dict) -> torch.Tensor:
    """Dynamic CG point (B, 2), base frame: horizontal CG minus h/g x the CG's horizontal acceleration
    (forward from the speed derivative, lateral = dv_y/dt + v_x w_z). Where the wheels must push for
    the robot not to tip; equal to the CG projection when not accelerating."""
    acc = torch.stack((s["a_x"], s["a_y"]), dim=-1)
    return s["cg_proj"][:, :2] - (s["h"] / cgt.G).unsqueeze(-1) * acc


def support_terms(s: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(polygon margin with >= 3 contacts else +inf, distance to the contact pair's line with exactly 2
    else 0, number of contacts)."""
    z = zmp_b(s)
    pts = s["c_b"][..., :2]
    m = s["found"]
    n = m.sum(1)
    mg = torch.where(n >= 3, polygon_margin(pts, m, z), torch.full_like(z[:, 0], float("inf")))
    d2 = torch.where(n == 2, pair_line_dist(pts, m, z), torch.zeros_like(z[:, 0]))
    return mg, d2, n


def support_penalty(mg: torch.Tensor, d2: torch.Tensor, n: torch.Tensor, margin_m: float, band_m: float,
                    line_tol_m: float, line_band_m: float, line_w: float) -> torch.Tensor:
    p3 = ((margin_m - mg.clamp(max=1.0)) / band_m).clamp(0.0, 2.0) ** 2 * (n >= 3).float()
    p2 = ((d2 - line_tol_m) / line_band_m).clamp(0.0, 2.0) ** 2 * (n == 2).float()
    return p3 + line_w * p2


def cg_over_contacts(env, margin_m: float = 0.02, band_m: float = 0.05, line_tol_m: float = 0.30,
                     line_band_m: float = 0.10, line_w: float = 0.5, ramp_iters: int = 500) -> torch.Tensor:
    """E (user point 4): keep the dynamic CG point over the wheel contacts, by number of wheels down.
    - >= 3 wheels: inside the contact polygon with ``margin_m`` to spare, quadratic below (34,900 in
      MuJoCo: 2-9 % of 3+-wheel steps in turns / after a 250 N push had it outside by 4-9 cm);
    - 2 wheels: within ``line_tol_m`` of the line between them (a loose guard: in 34,900's gallop the
      point is 12-15 cm from that line at the median and up to ~30 cm, so a tight limit would forbid
      the gallop);
    - 0-1 wheel (flight): no rule.
    Complements N3/N4 (r_lat, r_lon), which use the nominal four-wheel lines, not the contacts.
    Negative weight."""
    s = cgt.cg_state(env)
    mg, d2, n = support_terms(s)
    return support_penalty(mg, d2, n, margin_m, band_m, line_tol_m, line_band_m, line_w) * new_terms_ramp(env, ramp_iters)


# --------------------------------------------------------------------------- F: rear drive (bio-inspired)
FRONT_THIGH_COLS = (1, 5)
REAR_THIGH_COLS = (9, 13)


def front_thigh_share(env, tau_s: float = 0.5) -> torch.Tensor:
    """(B,) front share of the thigh mechanical power |tau qd|, averaged over ~``tau_s`` (EMA, reset at
    episode start); +1 W in the denominator so idle thighs read ~0. Cached per env step."""
    key = int(env.common_step_counter)
    c = getattr(env, "_xt_v2_fts", None)
    if c is not None and c[0] == key:
        return c[1]
    a = env.scene["robot"]
    pw = (a.data.qfrc_actuator * a.data.joint_vel).abs()
    pf = pw[:, list(FRONT_THIGH_COLS)].sum(-1)
    pr = pw[:, list(REAR_THIGH_COLS)].sum(-1)
    ema = getattr(env, "_xt_v2_thighP", None)
    if ema is None or ema.shape[0] != pf.shape[0]:
        ema = torch.stack((pf, pr), dim=-1).clone()
    new = torch.stack((pf, pr), dim=-1)
    alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-3))
    ema = torch.nan_to_num(ema + alpha * (new - ema), nan=0.0)
    ema = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), new, ema)
    env._xt_v2_thighP = ema
    share = ema[:, 0] / (ema[:, 0] + ema[:, 1] + 1.0)
    env._xt_v2_fts = (key, share)
    return share


def share_excess(share: torch.Tensor, share_max: float, band: float) -> torch.Tensor:
    return ((share - share_max) / band).clamp(0.0, 2.0) ** 2


def front_thigh_economy(env, command_name: str = "twist", share_max: float = 0.45, band: float = 0.15,
                        cmd_ramp: tuple[float, float] = (3.6, 4.4), tau_s: float = 0.5,
                        ramp_iters: int = 500) -> torch.Tensor:
    """F (user point 3, bio-inspired): at gallop commands the FRONT thighs should do less of the thigh
    work than the rear ones. Cost when the front share of thigh power exceeds ``share_max``. Measured in
    MuJoCo: 34,900 0.33 at 5.8 m/s and 0.41-0.46 at 4.3-4.5 m/s (so ~no cost); v2 at 7,700 0.65 at
    4 m/s, with a 1.2 rad front-thigh swing against 0.76 rear. Only the share is charged, so the front
    legs can still lift for flight and obstacles. Negative weight."""
    sh = front_thigh_share(env, tau_s)
    return share_excess(sh, share_max, band) * _ramp(_cmd_vx(env, command_name), *cmd_ramp) * new_terms_ramp(env, ramp_iters)


REAR_LEGS = (2, 3)  # RL, RR in the FL FR RL RR order of the wheel contact sensor and REAR_THIGH_COLS


def rear_thigh_drive_value(p_thigh: torch.Tensor, grounded: torch.Tensor, p_ref: float = 300.0) -> torch.Tensor:
    """(B,) in [0, 1]: mean over the two rear legs of grounded * clamp(P / p_ref, 0, 1), P = tau * qd of
    the rear thigh (positive = the thigh does work). Section 15."""
    return (grounded.float() * (p_thigh / p_ref).clamp(0.0, 1.0)).mean(-1)


def rear_thigh_drive(env, sensor_name: str = "wheels_ground_contact", command_name: str = "twist",
                     p_ref: float = 300.0, cmd_ramp: tuple[float, float] = (3.6, 4.4), ramp_iters: int = 500,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Section 15 (user point 3, bio-inspired rear drive, made precise): positive rear-thigh work while that
    rear wheel is on the ground, i.e. propulsive stance work. 34,900 at top speed: calves at their speed
    limit 44-47 % of the time, thighs at 40 % of theirs; the thigh sweeps the hub 4.5x faster than the calf
    can; rear-thigh power correlates +0.91 with speed across robots. Gated above the rolling regime
    (forward command ramp), ramped in with the new terms. Positive weight."""
    a = env.scene[asset_cfg.name]
    p = (a.data.qfrc_actuator * a.data.joint_vel)[:, list(REAR_THIGH_COLS)]
    grounded = ~skr._airborne(env, sensor_name)[:, list(REAR_LEGS)]
    v = rear_thigh_drive_value(torch.nan_to_num(p, nan=0.0), grounded, p_ref)
    return v * _ramp(_cmd_vx(env, command_name), *cmd_ramp) * new_terms_ramp(env, ramp_iters)


def neighbor_swing_gated(env, sensor_name: str = "wheels_ground_contact", command_name: str = "twist",
                         cmd_ramp: tuple[float, float] = (3.6, 4.4)) -> torch.Tensor:
    """Section 17: Bjelonic's neighbouring-legs rule (skr.neighbor_swing), faded out over ``cmd_ramp`` of
    forward command. A bound (the gait that carries the robot past the rolling ceiling) has neighbouring
    legs airborne together; 34,900 at top speed paid -0.98/step for it, the largest penalty there, and
    -0.19 per m/s across robots. Slow walking, trotting, sidesteps and turns keep the full rule. Negative weight."""
    return skr.neighbor_swing(env, sensor_name) * (1.0 - _ramp(_cmd_vx(env, command_name).abs(), *cmd_ramp))


# --------------------------------------------------------------------------- G: skid-steer through the deadzone
WHEEL_ACT_COLS = (3, 7, 11, 15)  # FL FR RL RR wheel slots of the interleaved 16-d action


def skid_target_action(wz_abs: torch.Tensor, d0: float = 3.5, k: float = 9.0, scale: float = 5.0) -> torch.Tensor:
    """Per-side wheel velocity target (in action units) that a spot turn at |wz| needs. Scripted MuJoCo
    sweep (outputs/diag/skid_sweep.py, real gains kp 40 / kd 1 / wheel kd 0.5): +-3 rad/s of
    left/right wheel targets give NO rotation (tyre scrub holds the wheels), +-5 -> 0.21 rad/s,
    +-8 -> 0.46, +-12 -> 1.01, +-20 -> 1.82; i.e. d ~ 3.5 + 9 |wz| rad/s, / 5 rad/s per action unit."""
    return (d0 + k * wz_abs) / scale


def spot_turn_differential(diff: torch.Tensor, wz_cmd: torch.Tensor, wz_meas: torch.Tensor, vx_cmd: torch.Tensor,
                           vx_max: float = 0.4, wz_min: float = 0.2, d0: float = 3.5, k: float = 9.0,
                           scale: float = 5.0) -> torch.Tensor:
    """In [0, 1]. diff = (a_FR + a_RR - a_FL - a_RL) / 2 in raw action units. Pays the opposite-sign
    wheel action in the commanded turn direction, linearly up to the measured need (so there is a
    gradient inside the deadzone, where yaw tracking gives none), times the fraction of the commanded
    yaw not yet achieved (0 once the robot turns: no effect on a solved turn), only for near-spot
    commands (|vx| < vx_max, |wz| > wz_min)."""
    sgn = torch.sign(wz_cmd)
    gate = ((vx_cmd.abs() < vx_max) & (wz_cmd.abs() > wz_min)).float()
    tgt = skid_target_action(wz_cmd.abs(), d0, k, scale)
    pay = (sgn * diff / tgt).clamp(0.0, 1.0)
    unmet = (1.0 - sgn * wz_meas / wz_cmd.abs().clamp(min=1e-3)).clamp(0.0, 1.0)
    return gate * pay * unmet


def skid_steer_shaping(env, command_name: str = "twist", vx_max: float = 0.4, wz_min: float = 0.2,
                       d0: float = 3.5, k: float = 9.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Round 2c (CG_V2_PLAN.md section 11). Positive weight."""
    a = env.action_manager.action
    c = list(WHEEL_ACT_COLS)
    diff = 0.5 * (a[:, c[1]] + a[:, c[3]] - a[:, c[0]] - a[:, c[2]])
    cmd = env.command_manager.get_command(command_name)
    wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    return spot_turn_differential(diff, cmd[:, 2], wz, cmd[:, 0], vx_max, wz_min, d0, k)


def stride_air_time_fast(env, sensor_name: str, command_name: str, threshold_s: float = 0.10,
                         max_s: float = 0.30, max_s_fast: float = 0.40, fast_ramp: tuple[float, float] = (4.5, 5.0),
                         gate_lo: float = 3.0, gate_hi: float = 3.6) -> torch.Tensor:
    """C2: ``skate_rewards.stride_air_time`` with the flight cap rising max_s -> max_s_fast as the
    forward command goes fast_ramp[0] -> fast_ramp[1] m/s (longer flight = longer stride at top speed)."""
    from .common_fix_rewards import speed_gate_scale

    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    air = sensor.data.last_air_time
    cap = max_s + (max_s_fast - max_s) * _ramp(_cmd_vx(env, command_name), *fast_ramp)
    pay = torch.minimum((air - threshold_s).clamp(min=0.0), cap.unsqueeze(-1))
    on = 1.0 - speed_gate_scale(env, command_name, gate_lo, gate_hi, relax=1.0)
    return (first * pay).sum(dim=1) / env.step_dt * on


# --------------------------------------------------------------------------- monitor
def gait_pattern(contact: torch.Tensor) -> dict[str, torch.Tensor]:
    """Shares of the wheel-contact states over the given rows (B, 4 bool, FL FR RL RR): number of wheels
    down (0..4), and among two-wheel states diagonal (gallop/trot), same side (pace), front or rear
    pair (bound). Plus the duty factor (mean contact)."""
    c = contact.float()
    n = c.sum(-1)
    out = {f"gait_n{k}": (n == k).float().mean() for k in range(5)}
    two = n == 2
    m = lambda x: (x & two).float().sum() / two.float().sum().clamp(min=1.0)  # noqa: E731
    b = contact.bool()
    out["gait2_diag"] = m((b[:, 0] & b[:, 3]) | (b[:, 1] & b[:, 2]))
    out["gait2_side"] = m((b[:, 0] & b[:, 2]) | (b[:, 1] & b[:, 3]))
    out["gait2_fore_hind"] = m((b[:, 0] & b[:, 1]) | (b[:, 2] & b[:, 3]))
    out["duty"] = c.mean()
    return out


def cg_v2_monitor(env, env_ids, command_name: str = "twist", sensor_name: str = "wheels_ground_contact",
                  axle_cfg: SceneEntityCfg | None = None, fast_cmd: float = 4.5) -> dict[str, torch.Tensor]:
    """Logged as Curriculum/cg_v2/* : leg gaps, virtual collisions, trunk clearance (all and on the
    obstacle / curb columns), track width and balance demand, gait contact pattern above ``fast_cmd``,
    and the joint power shares (hip / thigh / calf)."""
    g = leg_gaps(env)
    mv = cgt._moving(env, command_name)
    sel = lambda x, m: x[m] if bool(m.any()) else x  # noqa: E731
    clr = trunk_clearance(env)
    out = {
        "ramp": torch.tensor(new_terms_ramp(env)),
        "tyre_gap_same_p01": torch.nanquantile(sel(g[:, :2].min(-1).values, mv).float(), 0.01),
        "gap_cross_p01": torch.nanquantile(sel(g[:, 2:].min(-1).values, mv).float(), 0.01),
        "virtual_collision_rate": (g < 0.015).any(-1).float().mean(),
        "trunk_clearance_p01": torch.nanquantile(clr.float(), 0.01),
        "trunk_clearance_mean": clr.mean(),
    }
    terrain = env.scene.terrain
    gen = None if terrain is None else terrain.cfg.terrain_generator
    if gen is not None and terrain.terrain_types is not None:
        names = list(gen.sub_terrains.keys())
        for nm in ("obstacles", "curbs"):
            if nm in names:
                m = terrain.terrain_types == names.index(nm)
                if bool(m.any()):
                    out[f"trunk_clearance_{nm}_p01"] = torch.nanquantile(clr[m].float(), 0.01)
    if "self_contact" in env.scene.sensors:
        out["self_contact_rate"] = (env.scene["self_contact"].data.found > 0).any(dim=-1).float().mean()
        sc = getattr(env, "_xt_speed_selfc", None)
        if sc:  # section 19: adaptive arming state
            out["self_contact_ema"] = torch.tensor(float(sc.get("ema", 0.0)))
            out["self_contact_armed"] = torch.tensor(1.0 if sc.get("armed") else 0.0)
        kg = getattr(env, "_xt_v2_knee_trunk_gap", None)
        if kg is not None:  # section 14: closest upper calf to the trunk, per env
            out["knee_trunk_gap_p01"] = torch.quantile(kg.min(dim=-1).values.float(), 0.01)
    a = env.scene["robot"]
    if axle_cfg is not None:
        p = skr._axle_pos_b(env, axle_cfg)
        w = torch.stack((p[:, 0, 1] - p[:, 1, 1], p[:, 2, 1] - p[:, 3, 1]), dim=1).mean(-1)
        wb = torch.stack((p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 3, 0]), dim=1).min(-1).values
        s = cgt.cg_state(env)
        dem = balance_demand(s["r_lat"], a.data.projected_gravity_b[:, 1], a.data.root_link_ang_vel_b[:, 0],
                             s["v_b"][:, 0])
        hi = dem > 0.5
        out["track_width_mean"] = sel(w, mv).mean()
        out["track_width_demand_hi"] = sel(w, hi).mean()
        out["track_width_demand_lo"] = sel(w, ~hi).mean()
        out["balance_demand_mean"] = sel(dem, mv).mean()
        out["wheelbase_p01"] = torch.nanquantile(sel(wb, mv).float(), 0.01)
    s_cg = cgt.cg_state(env)
    mg, d2, n = support_terms(s_cg)
    m3 = (n >= 3) & mv
    if bool(m3.any()):
        out["support_inside_frac"] = (mg[m3] > 0).float().mean()
        out["support_margin_p05"] = torch.nanquantile(mg[m3].float(), 0.05)
    m2 = (n == 2) & mv
    if bool(m2.any()):
        out["support_line_p95"] = torch.nanquantile(d2[m2].float(), 0.95)
    out["contacts_ge3_frac"] = sel((n >= 3).float(), mv).mean()
    out["cg_h_p01"] = torch.nanquantile(sel(s_cg["h"], mv).float(), 0.01)
    fast = _cmd_vx(env, command_name) > fast_cmd
    if bool(fast.any()):
        out["front_thigh_share"] = front_thigh_share(env)[fast].mean()
        found = env.scene[sensor_name].data.found.reshape(env.num_envs, 4) > 0
        for k, v in gait_pattern(found[fast]).items():
            out[k] = v
        # joint power shares (|tau qd| summed per joint type) on the fast envs
        tau = a.data.qfrc_actuator  # joint space, same column order as joint_vel
        if tau.shape[-1] == a.data.joint_vel.shape[-1]:
            pw = (tau * a.data.joint_vel).abs()[fast]
            tot = pw[:, list(HIP_COLS) + list(THIGH_COLS) + list(CALF_COLS)].sum().clamp(min=1e-6)
            out["power_share_hip"] = pw[:, list(HIP_COLS)].sum() / tot
            out["power_share_thigh"] = pw[:, list(THIGH_COLS)].sum() / tot
            out["power_share_calf"] = pw[:, list(CALF_COLS)].sum() / tot
        vt, vc = joint_hub_vel_x(env)
        grounded = found[fast]
        sh = thigh_share(vt[fast], vc[fast])
        out["thigh_share_grounded"] = sh[grounded].mean() if bool(grounded.any()) else sh.mean()
    return out
