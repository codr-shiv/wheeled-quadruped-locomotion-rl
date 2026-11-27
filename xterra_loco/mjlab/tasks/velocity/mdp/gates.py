"""Gates shared by many reward terms (REWARD_REFERENCE 0.2, 0.4, 2.5, 6, 11.1), computed ONCE per step.

``gates(env)`` returns a dict cached on the control step and publishes the gate keys on the xt_state
blackboard (``air_set``, ``g_gait``, ``leg_need``, ``hip_need``, ``K``, ``strike_new``, ``strike_past``,
``stall_s``). Every reward term reads its gates from here, so they all see the same values.

What is in it:

* **Commands the rewards read** (RR 0.5: before jitter): ``cmd`` = ``cmd_clean`` from the blackboard
  (default: the twist command), ``v_ref`` = the tracking target vbar^c (``v_ref_xy``, D16; default
  ``cmd[:, :2]``), ``wz_t`` = the yaw target with the corrective omega* on straights (``wz_target``, D14;
  default: omega* from this module's own heading reference while |w^c_z| < 0.1, else w^c_z).
* **Gait gate G_gait** (RR 0.4, v2.3): S = airborne set (``air_set`` bitmask FL=1 FR=2 RL=4 RR=8),
  allowed sets {none, {FL,RR}, {FR,RL}}; t_out = time since S was last allowed, whatever sets it passed
  through; a 0.06 s grace only while exactly ONE wheel is up. Kerb exception (D18): S = {i} during wheel i's
  0.3 s struck window on an obstacle tile counts as allowed (it also resets t_out).
* **leg_need** (RR 0.4): max(beyond the wheels x speed guard, sideways, hard turns,
  [kerb] [|v^c_xy| >= 0.3] [t_stall <= 2 s]); [kerb] = a step >= 6 cm within +-10 cm of a wheel
  (``foot_terrain_patch``); t_stall counts while |v^c_xy| >= 0.3 and progress along it < 0.1 m/s.
* **hip_need** (RR 0.4, D6): max(|v^c_y| / 0.05, push active or < 1 s ago, [|w^c_z| >= 0.1], z_need).
* **Edge strikes and K_i** (RR 0.4, 11.1): ``wheels_edge_contact`` (maxforce, with normals): > 30 N along a
  normal tilted > 45 deg from vertical, **on obstacle tiles only** (``curriculum_cfg.OBSTACLE_TILES``).
  K_i = 0 while wheel i struck less than 0.3 s ago. ``strike_new`` = a strike after >= 0.3 s without one.
* **kerb_lift bookkeeping** (RR 11.1, D18): per wheel an "edge" opens at its first strike and stays the same
  edge until the wheel gets past it; inside each strike window the best axle rise (above the axle height
  at that strike) is kept, counted only on steps where the lift gates hold; when the wheel is past (it is
  grounded again beyond the struck edge, or the body advanced >= 0.15 m along the command within 1 s of
  the strike), ``kerb_pay`` = kappa_i clamp(best / 0.12, 0, 1) is paid once and the edge closes.
* **Diagonal lift-offs** (RR 6.1, 6.2): both wheels of one diagonal pair up within 0.06 s of each other;
  the opposite-pair pay factor (cadence cap, D15) and the same-pair repeat flag.
* Heading reference psi_ref (RR 2.5, D14), the standing gate (D13), the progress factor P (D17), the push
  flags, the yaw-rate LPF (RR 2.6) and the CG-height LPF and rate (RR 4.2).

Blackboard timing: commands and events compute at the END of an env step (after the rewards), so the
rewards read their keys with ``xt_state.get`` (this step's value, else the previous step's). Rewards never
read the twist command (it is the jittered actor command) unless no ``cmd_clean`` is published at all
(tests, play; warned once). ``heading_err`` and ``stop_profile`` from the commands are used when present.
"""

from __future__ import annotations

import math

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cgs
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt

LEGS = ("FL", "FR", "RL", "RR")
DIAG_BITS = (1 | 8, 2 | 4)              # {FL,RR}, {FR,RL}
ALLOWED_BITS = (0,) + DIAG_BITS
_TOL = 1e-6

_mods: dict = {}


def C():
    """curriculum_cfg (imported lazily: the config package imports the env, which imports this package)."""
    m = _mods.get("C")
    if m is None:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as m
        _mods["C"] = m
    return m


def RW():
    """reward_weights (lazy, same reason): the gate parameters live in ``reward_weights.GATE``."""
    m = _mods.get("RW")
    if m is None:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import reward_weights as m
        _mods["RW"] = m
    return m


# --------------------------------------------------------------------------- blackboard access
def consume(env, key: str, default=None):
    """A blackboard key: this step's value, else the previous step's (``xt_state.get``: commands and events
    write after the rewards), else ``default``."""
    return xt.get(env, key, default)


# --------------------------------------------------------------------------- pure functions (tested on tensors)
def ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """0 below lo, 1 above hi, linear between (RR 0.2)."""
    return torch.clamp((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def air_bits(air: torch.Tensor) -> torch.Tensor:
    """(B, 4) bool FL FR RL RR -> long bitmask FL=1 FR=2 RL=4 RR=8."""
    w = torch.tensor([1, 2, 4, 8], device=air.device, dtype=torch.long)
    return (air.long() * w).sum(-1)


def in_allowed(bits: torch.Tensor) -> torch.Tensor:
    return (bits == 0) | (bits == DIAG_BITS[0]) | (bits == DIAG_BITS[1])


def kerb_exception(air: torch.Tensor, K: torch.Tensor, obstacle: torch.Tensor) -> torch.Tensor:
    """D18: exactly one wheel up and it is inside its struck window (K_i = 0) on an obstacle tile."""
    single = air.sum(-1) == 1
    struck_up = (air & (K < 0.5)).any(-1)
    return single & struck_up & obstacle


def gait_gate_step(bits: torch.Tensor, t_out_prev: torch.Tensor, dt: float, grace: float,
                   exception: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One step of G_gait (RR 0.4). Returns (g_gait, t_out, allowed). t_out = time since S was last
    allowed; the grace applies only to a single wheel up."""
    allowed = in_allowed(bits)
    if exception is not None:
        allowed = allowed | exception
    t_out = torch.where(allowed, torch.zeros_like(t_out_prev), t_out_prev + dt)
    single = popcount(bits) == 1
    g = allowed | (single & (t_out <= grace + _TOL))
    return g.float(), t_out, allowed


def popcount(bits: torch.Tensor) -> torch.Tensor:
    return (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1) + ((bits >> 3) & 1)


def leg_need_value(cmd: torch.Tensor, v_x: torch.Tensor, kerb: torch.Tensor, t_stall: torch.Tensor,
                   v_roll: float, p: dict) -> torch.Tensor:
    """RR 0.4 leg_need from the clean command (B, 3), true forward speed, [kerb] and t_stall."""
    beyond = torch.clamp((cmd[:, 0] - v_roll) / p["speed_width"], 0.0, 1.0) * (v_x >= v_roll - p["speed_guard"]).float()
    side = torch.clamp(cmd[:, 1].abs() / p["side_full"], 0.0, 1.0)
    turn = torch.clamp((cmd[:, 2].abs() - p["turn_on"]) / p["turn_width"], 0.0, 1.0)
    moving = cmd[:, :2].norm(dim=-1) >= p["kerb_min_cmd"]
    obstacle = (kerb & moving & (t_stall <= p["stall_budget_s"] + _TOL)).float()
    return torch.maximum(torch.maximum(beyond, side), torch.maximum(turn, obstacle))


def hip_need_value(cmd: torch.Tensor, push_recent: torch.Tensor, z_need: torch.Tensor, p: dict,
                   turns_free: bool = True) -> torch.Tensor:
    """RR 0.4 hip_need (D6 turn term behind ``HIPS_FREE_IN_TURNS``)."""
    need = torch.clamp(cmd[:, 1].abs() / p["hip_vy_full"], 0.0, 1.0)
    need = torch.maximum(need, push_recent.float())
    if turns_free:
        need = torch.maximum(need, (cmd[:, 2].abs() >= p["hip_wz_on"]).float())
    return torch.maximum(need, z_need)


def progress_factor(v_xy: torch.Tensor, cmd_xy: torch.Tensor, on: float = 0.5) -> torch.Tensor:
    """RR 0.2 (D17): P = 0.3 + 0.7 clamp(v . v^c / |v^c|^2, 0, 1) for |v^c_xy| >= 0.5, else 1."""
    n2 = (cmd_xy * cmd_xy).sum(-1)
    r = ((v_xy * cmd_xy).sum(-1) / n2.clamp(min=1e-9)).clamp(0.0, 1.0)
    return torch.where(n2.sqrt() >= on, 0.3 + 0.7 * r, torch.ones_like(r))


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def omega_star(heading_err: torch.Tensor, gain: float = 0.5, lim: float = 0.15) -> torch.Tensor:
    """RR 2.5 (D14): corrective yaw target clamp(-0.5 wrap(psi - psi_ref), -0.15, 0.15)."""
    return torch.clamp(-gain * heading_err, -lim, lim)


# --------------------------------------------------------------------------- env adapters
def _state(env, name: str, init):
    st = getattr(env, "_xt_gate_state", None)
    if st is None:
        st = {}
        env._xt_gate_state = st
    v = st.get(name)
    n = None if v is None else (v["open"] if isinstance(v, dict) else v).shape[0]
    if n != env.num_envs:
        v = init()
        st[name] = v
    return v


def _put_state(env, name: str, value) -> None:
    env._xt_gate_state[name] = value


def _edge_order(env, sensor) -> list[int]:
    order = getattr(env, "_xt_edge_order", None)
    if order is None:
        names = list(getattr(sensor, "primary_names", [])) or [f"{leg}_wheel_collision" for leg in LEGS]
        order = [next(i for i, n in enumerate(names) if n.split("/")[-1].startswith(leg)) for leg in LEGS]
        env._xt_edge_order = order
    return order


def _axle_sites(env) -> list[int]:
    ids = getattr(env, "_xt_axle_site_ids", None)
    if ids is None:
        a = env.scene["robot"]
        ids = [a.find_sites(f"{leg}_axle")[0][0] for leg in LEGS]
        env._xt_axle_site_ids = ids
    return ids


def kerb_near(env, sensor_name: str, step_m: float) -> torch.Tensor:
    """(B,) the ground under some wheel's +-10 cm patch steps by >= step_m (RR 0.4 [kerb])."""
    try:
        sensor = env.scene[sensor_name]
    except KeyError:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    h = sensor.data.heights
    miss = (sensor.data.distances < 0).view_as(h)
    hi = torch.where(miss, torch.full_like(h, -1e3), h).max(-1).values
    lo = torch.where(miss, torch.full_like(h, 1e3), h).min(-1).values
    step = torch.where((hi > -1e2) & (lo < 1e2), hi - lo, torch.zeros_like(hi))
    return (step >= step_m).reshape(env.num_envs, -1).any(-1)


def gates(env, command_name: str = "twist", contact_sensor: str = "wheels_ground_contact",
          edge_sensor: str = "wheels_edge_contact", terrain_sensor: str = "foot_terrain_patch") -> dict:
    """Every gate of RR 0.4 (and the shared per-step state of RR 2.5, 2.6, 4.2, 6.1, 11.1), cached per step."""
    step = int(env.common_step_counter)
    c = getattr(env, "_xt_gates", None)
    if c is not None and c["_step"] == step:
        return c
    Cf = C()
    p = RW().GATE
    B, dev = env.num_envs, env.device
    dt = float(env.step_dt)
    fresh = env.episode_length_buf <= 1
    fresh4 = fresh.unsqueeze(-1)
    a = env.scene["robot"]
    s = cgs.cg_state(env, contact_sensor)
    v_xy = s["v_yaw"][:, :2]
    wz = s["wz"]

    # ---- commands (before jitter) and tracking targets
    cmd = consume(env, "cmd_clean", None)
    if cmd is None:   # no commands producer (tests, play): the twist command (jittered in training!)
        if not getattr(env, "_xt_warned_cmd_clean", False):
            print("[gates] blackboard has no cmd_clean: rewards read the twist command", flush=True)
            env._xt_warned_cmd_clean = True
        cmd = env.command_manager.get_command(command_name)[:, :3]
    else:
        cmd = cmd[:, :3]
    v_ref = consume(env, "v_ref_xy", None)
    v_ref = cmd[:, :2] if (v_ref is None or not Cf.STOP_TRACKS_PROFILE) else v_ref
    stopping = consume(env, "stopping", None)
    stopping = torch.zeros(B, dtype=torch.bool, device=dev) if stopping is None else stopping.bool()
    stop_profile = consume(env, "stop_profile", None)    # [B] speed of the 3 m/s^2 stop profile (D16)
    stop_profile = v_ref.norm(dim=-1) if stop_profile is None else stop_profile
    cmd_n = cmd[:, :2].norm(dim=-1)
    turn_cmd = cmd[:, 2].abs() >= p["turn_cmd_on"]

    # ---- heading reference psi_ref (RR 2.5, D14): latch when |w^c| < 0.1 and |w| < 0.1, and at the start
    yaw = s["yaw"]
    psi_ref = _state(env, "psi_ref", lambda: yaw.clone())
    latched = _state(env, "psi_latched", lambda: torch.ones(B, dtype=torch.bool, device=dev))
    calm = (~turn_cmd) & (wz.abs() < p["turn_cmd_on"])
    latch_now = fresh | ((~latched) & calm)
    psi_ref = torch.where(latch_now, yaw, psi_ref)
    latched = torch.where(fresh, torch.ones_like(latched), torch.where(turn_cmd, torch.zeros_like(latched), latched | calm))
    _put_state(env, "psi_ref", psi_ref)
    _put_state(env, "psi_latched", latched)
    heading_err = torch.where(latched, wrap(yaw - psi_ref), torch.zeros_like(yaw))
    # The commands' ``heading_err`` is computed from the TRUE heading (robot.heading_w) with the same latch
    # that sets ``wz_target``, so heading_hold and the corrective yaw target share one psi_ref (RR 0.5, 2.5).
    he = consume(env, "heading_err", None)
    if he is not None:
        heading_err = he
    wz_t = consume(env, "wz_target", None)
    if wz_t is None:
        corr = omega_star(heading_err) if Cf.YAW_TARGET_CORRECTS_HEADING else torch.zeros_like(yaw)
        wz_t = torch.where(turn_cmd, cmd[:, 2], torch.where(latched, corr, torch.zeros_like(corr)))

    # ---- push flags, friction, tiles
    push_recent = consume(env, "push_recent", None)
    push_recent = torch.zeros(B, dtype=torch.bool, device=dev) if push_recent is None else push_recent.bool()
    push_active = consume(env, "push_active", None)
    push_active = torch.zeros(B, dtype=torch.bool, device=dev) if push_active is None else push_active.bool()
    mu_w = consume(env, "mu_wheel", None)
    mu_w = s["mu_w"] if mu_w is None else mu_w
    obstacle_tile = xt.tile_mask(env, Cf.OBSTACLE_TILES)

    # ---- airborne set, wheel air times
    contact = env.scene[contact_sensor]
    air_t = contact.data.current_air_time
    air = air_t > 0.0
    grounded = ~air
    bits = air_bits(air)

    # ---- edge strikes (obstacle tiles only) and the struck-leg exemption K
    t_strike_prev = _state(env, "t_strike", lambda: torch.full((B, 4), 1e3, device=dev))
    t_strike_prev = torch.where(fresh4, torch.full_like(t_strike_prev, 1e3), t_strike_prev)
    strike = torch.zeros(B, 4, dtype=torch.bool, device=dev)
    nz = torch.ones(B, 4, device=dev)
    try:
        es = env.scene[edge_sensor]
    except KeyError:
        es = None
    if es is not None:
        order = _edge_order(env, es)
        d = es.data
        found = d.found.reshape(B, -1)[:, order] > 0
        fn = d.force[:, order, 0]
        nz = d.normal[:, order, 2].abs()
        strike = (found & (fn > Cf.STRIKE_FORCE_N) & (nz < math.cos(math.radians(Cf.STRIKE_TILT_DEG)))
                  & obstacle_tile.unsqueeze(-1))
    t_strike = torch.where(strike, torch.zeros_like(t_strike_prev), t_strike_prev + dt)
    _put_state(env, "t_strike", t_strike)
    window = p["struck_window_s"]
    strike_new = strike & (t_strike_prev >= window - _TOL)
    K = (t_strike >= window - _TOL).float()

    # ---- gait gate
    exc = kerb_exception(air, K, obstacle_tile) if Cf.KERB_SINGLE_WHEEL_OK else torch.zeros_like(fresh)
    t_out_prev = _state(env, "t_out", lambda: torch.zeros(B, device=dev))
    t_out_prev = torch.where(fresh, torch.zeros_like(t_out_prev), t_out_prev)
    g_gait, t_out, allowed = gait_gate_step(bits, t_out_prev, dt, p["single_grace_s"], exc)
    _put_state(env, "t_out", t_out)
    single_graced = (popcount(bits) == 1) & (t_out <= p["single_grace_s"] + _TOL) & ~allowed

    # ---- stall timer and leg_need
    along = (v_xy * cmd[:, :2]).sum(-1) / cmd_n.clamp(min=1e-6)
    moving = cmd_n >= p["kerb_min_cmd"]
    stalled = moving & (along < p["stall_progress"])
    t_stall = _state(env, "t_stall", lambda: torch.zeros(B, device=dev))
    t_stall = torch.where(stalled & ~fresh, t_stall + dt, torch.zeros_like(t_stall))
    _put_state(env, "t_stall", t_stall)
    kerb = kerb_near(env, terrain_sensor, p["kerb_step_m"])
    leg_need = leg_need_value(cmd, s["v_yaw"][:, 0], kerb, t_stall, Cf.V_ROLL, p)

    # ---- hip_need
    hip_need = hip_need_value(cmd, push_recent, s["z_need"], p, Cf.HIPS_FREE_IN_TURNS)

    # ---- standing (D13) and the progress factor (D17)
    # Standing is decided by the COMMAND, not by the robot's own speed (training log, iteration 1,695): with
    # a speed condition, creeping above 0.2 m/s switched stance_hold off, and the policy learned a 0.5 m/s
    # forward creep at zero command. A robot still braking after a stick release is inside the 3 m/s^2 stop
    # profile (D16, ``stopping``) and is not standing yet, which is what the speed condition used to cover.
    standing = (cmd_n < p["still_cmd"]) & ~stopping
    if Cf.STANDING_GATE_INCLUDES_YAW:
        standing = standing & ~turn_cmd
    P = progress_factor(v_xy, cmd[:, :2], p["progress_on"]) if Cf.PROGRESS_SCALED_TRACKING else torch.ones(B, device=dev)

    # ---- diagonal lift-offs (RR 6.1, 6.2)
    now = env.episode_length_buf.float() * dt
    prev_both = _state(env, "diag_both", lambda: torch.zeros(B, 2, dtype=torch.bool, device=dev))
    last_pair = _state(env, "diag_last", lambda: torch.full((B,), -1, dtype=torch.long, device=dev))
    t_last = _state(env, "diag_t", lambda: torch.full((B,), -1e3, device=dev))
    last_pair = torch.where(fresh, torch.full_like(last_pair, -1), last_pair)
    t_last = torch.where(fresh, torch.full_like(t_last, -1e3), t_last)
    both = torch.stack([air[:, 0] & air[:, 3], air[:, 1] & air[:, 2]], -1)
    sync = torch.stack([(air_t[:, 0] - air_t[:, 3]).abs(), (air_t[:, 1] - air_t[:, 2]).abs()], -1) \
        <= p["liftoff_sync_s"] + _TOL
    exact = torch.stack([bits == DIAG_BITS[0], bits == DIAG_BITS[1]], -1)
    lift = both & ~(prev_both & ~fresh4) & sync & exact
    which = torch.where(lift[:, 0], 0, torch.where(lift[:, 1], 1, -1))
    dt_prev = now - t_last
    has_prev = last_pair >= 0
    opposite = (which >= 0) & has_prev & (which != last_pair) & (dt_prev >= p["liftoff_min_period_s"] - _TOL)
    cadence = (dt_prev.clamp(max=p["cadence_cap_s"]) / p["cadence_cap_s"]) if Cf.DIAGONAL_GAIT_RATE_CAP \
        else torch.ones_like(dt_prev)
    diag_pay = opposite.float() * cadence
    repeat = (which >= 0) & has_prev & (which == last_pair) & (dt_prev <= p["repeat_window_s"] + _TOL)
    last_pair = torch.where(which >= 0, which, last_pair)
    t_last = torch.where(which >= 0, now, t_last)
    _put_state(env, "diag_both", both)
    _put_state(env, "diag_last", last_pair)
    _put_state(env, "diag_t", t_last)

    # ---- kerb_lift edges (RR 11.1, D18)
    sid = _axle_sites(env)
    axle_w = a.data.site_pos_w[:, sid]                       # (B, 4, 3)
    base_xy = a.data.root_link_pos_w[:, :2]
    c_, s_ = torch.cos(yaw), torch.sin(yaw)
    cmd_w = torch.stack([c_ * cmd[:, 0] - s_ * cmd[:, 1], s_ * cmd[:, 0] + c_ * cmd[:, 1]], -1)
    heading_w = torch.stack([c_, s_], -1)
    u_now = torch.where((cmd_n > 1e-3).unsqueeze(-1), cmd_w / cmd_n.clamp(min=1e-6).unsqueeze(-1), heading_w)
    ed = _state(env, "edge", lambda: {
        "open": torch.zeros(B, 4, dtype=torch.bool, device=dev), "zref": torch.zeros(B, 4, device=dev),
        "best": torch.zeros(B, 4, device=dev), "p0": torch.zeros(B, 4, 2, device=dev),
        "b0": torch.zeros(B, 4, 2, device=dev), "u": torch.zeros(B, 4, 2, device=dev),
        "t": torch.zeros(B, 4, device=dev), "dedge": torch.zeros(B, 4, device=dev)})
    open_ = ed["open"] & ~fresh4
    first = strike_new & ~open_
    zref = torch.where(strike_new, axle_w[..., 2], ed["zref"])        # z at the start of every strike window
    best = torch.where(first | fresh4, torch.zeros_like(ed["best"]), ed["best"])
    p0 = torch.where(first.unsqueeze(-1), axle_w[..., :2], ed["p0"])
    b0 = torch.where(first.unsqueeze(-1), base_xy.unsqueeze(1).expand(B, 4, 2), ed["b0"])
    u0 = torch.where(first.unsqueeze(-1), u_now.unsqueeze(1).expand(B, 4, 2), ed["u"])
    t_e = torch.where(first, torch.zeros_like(ed["t"]), ed["t"] + dt)
    dedge = torch.where(first, Cf.WHEEL_RADIUS * (1.0 - nz.clamp(max=1.0) ** 2).clamp(min=0.0).sqrt(), ed["dedge"])
    open_ = open_ | first
    lift_cmd = (cmd[:, 0] >= p["kerb_min_vx"]) | (cmd[:, 1].abs() >= p["kerb_min_vy"])
    single_i = air & (popcount(bits) == 1).unsqueeze(-1)              # S = {i}
    gait_ok = ((allowed & ~exc).unsqueeze(-1) | (single_i & Cf.KERB_SINGLE_WHEEL_OK)) & (g_gait > 0.5).unsqueeze(-1)
    lift_ok = (K < 0.5) & open_ & gait_ok & (lift_cmd & (t_stall <= p["stall_budget_s"] + _TOL)).unsqueeze(-1)
    rise = (axle_w[..., 2] - zref).clamp(min=0.0)
    best_new = torch.where(lift_ok, torch.maximum(best, rise), best)
    kappa = torch.tensor([1.0, 1.0, p["kerb_rear_scale"], p["kerb_rear_scale"]], device=dev)
    frac = (best_new / p["kerb_target_m"]).clamp(0.0, 1.0)
    if Cf.KERB_LIFT_PAST_EDGE:
        wheel_past = grounded & (((axle_w[..., :2] - p0) * u0).sum(-1) >= dedge)
        body_past = (t_e <= p["past_body_window_s"] + _TOL) & \
            (((base_xy.unsqueeze(1) - b0) * u0).sum(-1) >= p["past_body_m"] - _TOL)
        past = open_ & (wheel_past | body_past)
        kerb_pay = past.float() * kappa * frac
        open_after = open_ & ~past
    else:  # v2: pay each new best gain inside the window
        past = torch.zeros_like(open_)
        kerb_pay = kappa * ((best_new - best) / p["kerb_target_m"]).clamp(0.0, 1.0)
        open_after = open_ & (K < 0.5)
    _put_state(env, "edge", {"open": open_after, "zref": zref, "best": torch.where(past, torch.zeros_like(best_new), best_new),
                             "p0": p0, "b0": b0, "u": u0, "t": t_e, "dedge": dedge})

    # ---- LPF of the yaw rate (RR 2.6) and of the CG height (RR 4.2)
    k1 = cgs.lpf_alpha(dt, 1.0)
    wz_lpf = _state(env, "wz_lpf", lambda: wz.clone())
    wz_lpf = torch.where(fresh, wz, (1 - k1) * wz_lpf + k1 * wz)
    _put_state(env, "wz_lpf", wz_lpf)
    h = s["h"]
    h_prev = _state(env, "h_prev", lambda: h.clone())
    h_lpf = _state(env, "h_lpf", lambda: h.clone())
    h_rate = torch.where(fresh, torch.zeros_like(h), (h - h_prev) / dt)
    h_lpf = torch.where(fresh, h, (1 - k1) * h_lpf + k1 * h)
    _put_state(env, "h_prev", h.clone())
    _put_state(env, "h_lpf", h_lpf)

    out = {
        "_step": step, "cmd": cmd, "v_ref": v_ref, "wz_t": wz_t, "stopping": stopping, "stop_profile": stop_profile, "cmd_n": cmd_n,
        "turn_cmd": turn_cmd, "heading_err": heading_err, "psi_ref": psi_ref, "latched": latched,
        "push_recent": push_recent, "push_active": push_active, "mu_w": mu_w, "obstacle_tile": obstacle_tile,
        "air": air, "air_t": air_t, "grounded": grounded, "bits": bits, "allowed": allowed, "g_gait": g_gait,
        "t_out": t_out, "single_graced": single_graced, "kerb_exc": exc,
        "strike": strike, "strike_new": strike_new, "K": K, "t_strike": t_strike,
        "t_stall": t_stall, "kerb": kerb, "leg_need": leg_need, "hip_need": hip_need,
        "standing": standing, "P": P, "liftoff": which, "diag_pay": diag_pay, "repeat": repeat, "dt_prev": dt_prev,
        "kerb_pay": kerb_pay, "strike_past": past, "wz_lpf": wz_lpf, "h_rate": h_rate, "h_lpf": h_lpf,
    }
    env._xt_gates = out
    info = xt.step_info(env)
    for k_bb, v_bb in (("air_set", bits), ("g_gait", g_gait), ("leg_need", leg_need), ("hip_need", hip_need),
                       ("K", K), ("strike_new", strike_new), ("strike_past", past), ("stall_s", t_stall)):
        info.setdefault(k_bb, v_bb)
    return out
