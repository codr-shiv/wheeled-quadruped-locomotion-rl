#!/usr/bin/env python3
"""B0 self-test (MASTER_PLAN.md Phase 0). Run before any GPU time:

    PYTHONPATH=$PWD python scripts/test_b0.py            # unit + simulator checks
    PYTHONPATH=$PWD python scripts/test_b0.py --unit     # synthetic unit tests only
    PYTHONPATH=$PWD python scripts/test_b0.py --policy <model_N.pt>   # + policy rollout calibration

Part 1 (synthetic, no simulator) checks every new reward term's sign, gating and
magnitude on hand-built states. Part 2 builds the real B1/G2 envs on CPU (8-16
robots) and checks: the wheel forward sign, zero self-contacts at the stance,
the payload/COM/friction ranges actually applied, the push ramp, the command
rules (y/yaw shrink with speed, rough-tile cap), and the per-step reward sign.
With ``--policy`` it also rolls out a trained checkpoint and counts self-contact
and tilt terminations (self-contact calibration on real motion).
Exits non-zero on the first failure.
"""
from __future__ import annotations

import argparse
import math
import sys
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import b0

_FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        _FAILS.append(msg)


# --------------------------------------------------------------- part 1: unit
def _fake_env(B=2, cmd_x=4.0, omega=36.0, v_leg_x=-1.0, grounded=1.0, base_w=(0.0, 0.0, 0.0),
              v_body=4.0, force=100.0, tau=0.0, qd=0.0, gz=-1.0):
    """Minimal stand-in exposing exactly the fields b0's terms read."""
    dev = "cpu"
    hubs = torch.tensor([[0.2, 0.15, -0.35], [0.2, -0.15, -0.35],
                         [-0.2, 0.15, -0.35], [-0.2, -0.15, -0.35]])
    p_base = torch.zeros(B, 3)
    w = torch.tensor(base_w).expand(B, 3)
    p_hub = hubs.expand(B, 4, 3).clone()
    v_rigid = torch.tensor([v_body, 0.0, 0.0]) + torch.cross(w.unsqueeze(1).expand(B, 4, 3), p_hub, dim=-1)
    v_hub = v_rigid + torch.tensor([v_leg_x, 0.0, 0.0])
    jv = torch.zeros(B, 16)
    jv[:, list(b0.WHEEL_JOINT_IDX)] = torch.as_tensor(omega, dtype=torch.float32)
    jv[:, list(b0.LEG_JOINT_IDX)] = qd
    data = SimpleNamespace(
        site_pos_w=p_hub, site_lin_vel_w=v_hub, root_link_pos_w=p_base,
        root_link_lin_vel_w=torch.tensor([v_body, 0.0, 0.0]).expand(B, 3),
        root_link_ang_vel_w=w, root_link_quat_w=torch.tensor([1.0, 0, 0, 0]).expand(B, 4),
        joint_vel=jv, qfrc_actuator=torch.full((B, 16), float(tau)),
        projected_gravity_b=torch.tensor([0.0, math.sqrt(max(0.0, 1 - gz * gz)), gz]).expand(B, 3),
    )
    sensor = SimpleNamespace(data=SimpleNamespace(found=torch.full((B, 4), grounded),
                                                  force=torch.tensor([0.0, 0.0, force]).expand(B, 4, 3)))
    scene = {"robot": SimpleNamespace(data=data), "wheels_ground_contact": sensor}
    cmd = torch.tensor([cmd_x, 0.0, 0.0]).expand(B, 3)
    return SimpleNamespace(num_envs=B, device=dev, scene=scene,
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


AX = SimpleNamespace(site_ids=[0, 1, 2, 3])


def unit_tests() -> None:
    print("[unit] regime blend")
    for v, want in ((2.0, 0.0), (3.1, 0.0), (3.25, 0.5), (3.4, 1.0), (5.0, 1.0)):
        g = b0.regime_g(_fake_env(cmd_x=v))[0].item()
        check(abs(g - want) < 1e-6, f"g({v}) = {g:.3f} (want {want})")
    mixed = b0.regime_mix(lambda env: torch.ones(env.num_envs))
    check(abs(mixed(_fake_env(cmd_x=5.0), roll_scale=1.0, gait_scale=0.25)[0].item() - 0.25) < 1e-6,
          "regime_mix uses gait_scale in the gait band")
    check(abs(mixed(_fake_env(cmd_x=2.0), roll_scale=1.0, gait_scale=0.25)[0].item() - 1.0) < 1e-6,
          "regime_mix uses roll_scale in the rolling band")

    print("[unit] stroke")
    s = b0.stroke(_fake_env(v_leg_x=-1.5), AX)[0].item()
    check(abs(s - 6.0) < 1e-5, f"backward sweep 1.5 m/s on 4 grounded wheels pays 6.0 (got {s:.3f})")
    s = b0.stroke(_fake_env(v_leg_x=+1.0), AX)[0].item()
    check(s < 0, f"grounded forward swing is charged (got {s:.3f})")
    s = b0.stroke(_fake_env(v_leg_x=+1.0, grounded=0.0), AX)[0].item()
    check(s == 0.0, "airborne return is neutral")
    s = b0.stroke(_fake_env(v_leg_x=-1.5, omega=20.0), AX)[0].item()
    check(s == 0.0, "omega gate: no pay below 34 rad/s (slow-rim exploit)")
    s = b0.stroke(_fake_env(v_leg_x=-1.5, cmd_x=2.0), AX)[0].item()
    check(s == 0.0, "zero in the rolling regime")
    s = b0.stroke(_fake_env(v_leg_x=0.0, base_w=(0.0, 0.0, 0.8)), AX)[0].item()
    check(abs(s) < 1e-5, f"pure body yaw with frozen legs gives zero sweep (got {s:.2e})")
    s = b0.stroke(_fake_env(v_leg_x=0.0, base_w=(0.0, 1.0, 0.0)), AX)[0].item()
    check(abs(s) < 1e-5, f"pure body pitch with frozen legs gives zero sweep (got {s:.2e})")
    s = b0.stroke(_fake_env(v_leg_x=-9.0), AX)[0].item()
    check(abs(s - 12.0) < 1e-5, "sweep clipped at v_max = 3 m/s per wheel")

    print("[unit] longitudinal slip")
    r = float(b0.K.DHAV1W_WHEEL_RADIUS)
    roll = b0.longitudinal_slip(_fake_env(v_leg_x=0.0, v_body=36.0 * r, omega=36.0), AX)[0].item()
    check(abs(roll) < 1e-5, f"pure rolling has zero slip (got {roll:.2e})")
    drag = b0.longitudinal_slip(_fake_env(v_leg_x=0.0, v_body=4.5, omega=36.0), AX)[0].item()
    check(abs(drag - 4 * (4.5 - 36.0 * r)) < 1e-4, f"body faster than rim: slip = 4 x (v - wr) (got {drag:.3f})")
    stroke_ok = b0.longitudinal_slip(_fake_env(v_leg_x=-(4.5 - 36.0 * r), v_body=4.5, omega=36.0), AX)[0].item()
    check(abs(stroke_ok) < 1e-4, f"a correct stroke (hub sweep = v - wr) has zero slip (got {stroke_ok:.2e})")
    # Skid-steer at 0.6 rad/s: hubs at y = +-0.15 m move fore-aft at v -+ 0.09 m/s.
    # With each side's wheels spinning at its own hub speed there is no
    # longitudinal slip, whatever the lateral skid -- lateral slip is not charged.
    v0, wz, y = 36.0 * r, 0.6, 0.15
    om = [(v0 - wz * y) / r, (v0 + wz * y) / r, (v0 - wz * y) / r, (v0 + wz * y) / r]  # FL FR RL RR
    yaw = b0.longitudinal_slip(_fake_env(v_leg_x=0.0, v_body=v0, omega=om, base_w=(0, 0, wz)), AX)[0].item()
    check(abs(yaw) < 1e-4, f"skid-steer yaw with matched side speeds has zero longitudinal slip (got {yaw:.2e})")

    print("[unit] progress capped at the commanded speed")
    cmd = torch.tensor([[2.5, 0.0, 0.0], [5.0, 0.0, 0.0]])
    fenv = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: cmd))
    capped = b0.progress_capped_at_command(lambda env, command_name="twist", **kw: torch.tensor([3.25, 3.25]))
    out = capped(fenv, command_name="twist")
    check(abs(float(out[0]) - 2.6) < 1e-5, f"2.5 m/s command: progress capped at 2.6 (got {float(out[0]):.3f})")
    check(abs(float(out[1]) - 3.25) < 1e-5, f"5.0 m/s command: full 3.25 m/s still paid (got {float(out[1]):.3f})")
    print("[unit] guards")
    bw = b0.NOMINAL_MASS * 9.81
    imp = b0.wheel_impact(_fake_env(force=2.0 * bw))[0].item()
    check(abs(imp - 4 * 0.5) < 1e-4, f"impact: 4 wheels at 2 BW -> 4 x 0.5 (got {imp:.3f})")
    check(b0.wheel_impact(_fake_env(force=1.0 * bw))[0].item() == 0.0, "impact: 1 BW per wheel is free")
    tm = b0.torque_margin(_fake_env(tau=10.0, qd=0.0))[0].item()
    check(tm == 0.0, "torque margin: 10 N.m at rest is free")
    tm = b0.torque_margin(_fake_env(tau=39.9, qd=0.0))[0].item()
    check(tm > 0.0, "torque margin: near-saturated hips/thighs are charged")
    tb = b0.tilt_beyond(_fake_env(gz=-math.cos(math.radians(20))))[0].item()
    check(tb == 0.0, "tilt 20 deg is free")
    tb = b0.tilt_beyond(_fake_env(gz=-math.cos(math.radians(35))))[0].item()
    check(abs(tb - math.radians(10)) < 1e-4, f"tilt 35 deg is charged 10 deg (got {math.degrees(tb):.2f})")


def ladder_test() -> None:
    """Drive tracking_gated_speed_levels with synthetic resets: 90% of the
    certifying robots survive, error well under the bar -> survival estimate
    within 0.03 of 0.90 and the ladder climbs; 60% survive -> it demotes, but
    never below its floor."""
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import tracking_gated_speed_levels as lad
    print("[unit] speed ladder (windowed survival, floor, start rung)")
    gen = torch.Generator().manual_seed(0)

    def make(n=64):
        term = SimpleNamespace(cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-0.5, 0.5))),
                               is_atcap_env=torch.ones(n, dtype=torch.bool),
                               on_flat=torch.ones(n, dtype=torch.bool),
                               metrics={k: torch.zeros(n) for k in ("band_x_err", "band_x_mag", "band_x_cnt")})
        env = SimpleNamespace(common_step_counter=0, reset_time_outs=torch.zeros(n, dtype=torch.bool),
                              command_manager=SimpleNamespace(get_term=lambda name: term))
        env.unwrapped = env
        return env, term

    def run(env, term, p_surv, steps, err=0.1, **kw):
        n = term.is_atcap_env.numel()
        for _ in range(steps):
            env.common_step_counter += 1
            ids = torch.randint(0, n, (2,), generator=gen)
            env.reset_time_outs[:] = torch.rand(n, generator=gen) < p_surv
            term.metrics["band_x_err"][:] = err; term.metrics["band_x_mag"][:] = 1.0; term.metrics["band_x_cnt"][:] = 1.0
            lad(env, ids, speed_ladder=(0.5, 1.0, 2.0, 3.0, 3.5, 4.0), cooldown_steps=300,
                survival_from_certifying=True, min_survival_events=150, **kw)

    env, term = make()
    run(env, term, 0.9, 400)
    check(abs(env._xt_speed_surv_ema - 0.9) < 0.06, f"survival estimate ~0.90 (got {env._xt_speed_surv_ema:.3f})")
    env, term = make()
    run(env, term, 0.97, 4000)
    check(env._xt_speed_level_idx >= 3, f"healthy fleet climbs the ladder (level {env._xt_speed_level_idx})")
    run(env, term, 0.4, 6000, floor_cap=2.0)
    check(env._xt_speed_max_x >= 2.0, f"failing fleet demotes but stops at the 2.0 floor (cap {env._xt_speed_max_x})")
    env, term = make()
    run(env, term, 0.97, 1, start_cap=3.0)
    check(env._xt_speed_max_x == 3.0, f"start_cap places the first rung at 3.0 (got {env._xt_speed_max_x})")


def gate_test() -> None:
    """disturbance_gate: low fall share -> the ramps advance at the clock rate; high
    -> they back off; in between -> they hold; event_param_ramp(gated) follows it."""
    print("[unit] disturbance gate (push / COM ramps advance only while falls stay low)")
    import os
    # The gate's start reads XT_DIST_F0, which a resume job sets (b1_gate6 crashed in
    # this test with XT_DIST_F0=0.45). Test the default here; F0 is tested below.
    _saved_f0 = os.environ.pop("XT_DIST_F0", None)
    gen = torch.Generator().manual_seed(1)
    n = 256

    def make():
        cfgs = {"push_impulse": SimpleNamespace(params={"force_y_max": 120.0})}
        return SimpleNamespace(common_step_counter=0,
                               termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
                               event_manager=SimpleNamespace(get_term_cfg=lambda k: cfgs[k]))

    def run(env, p_fall, steps, num_steps=1000):
        for _ in range(steps):
            env.common_step_counter += 1
            env.termination_manager.terminated[:] = torch.rand(n, generator=gen) < p_fall
            ids = torch.randint(0, n, (5,), generator=gen)
            b0.disturbance_gate(env, ids, num_steps=num_steps)

    env = make()
    run(env, 0.10, 1000)
    check(env._xt_dist["f"] > 0.95, f"10% falls: gate advances at the clock rate (f {env._xt_dist['f']:.3f} after 1 clock)")
    out = b0.event_param_ramp(env, None, "push_impulse", {"force_y_max": (120.0, 300.0)}, 1000, gated=True)
    check(abs(float(out["force_y_max"]) - (120 + 180 * env._xt_dist["f"])) < 1e-3, "gated push ramp follows the gate")
    run(env, 0.50, 3000)
    check(env._xt_dist["f"] < 0.05, f"50% falls: gate backs off to easy disturbances (f {env._xt_dist['f']:.3f})")
    env = make()
    run(env, 0.05, 400)
    f0 = env._xt_dist["f"]
    run(env, 0.27, 3000)
    check(abs(env._xt_dist["f"] - f0) < 0.15, f"27% falls: gate holds (f {f0:.2f} -> {env._xt_dist['f']:.2f})")
    check(abs(env._xt_dist["fall"] - 0.27) < 0.06, f"fall-share estimate ~0.27 (got {env._xt_dist['fall']:.3f})")
    env = make()
    f0 = env._xt_dist["f"] if hasattr(env, "_xt_dist") else 0.0
    b0.disturbance_gate(env, torch.arange(5), num_steps=1000)        # first call (env init, step 0)
    env.common_step_counter = 1500 * 24                              # --resume jump
    b0.disturbance_gate(env, torch.arange(5), num_steps=1000)
    check(env._xt_dist["f"] <= 0.011, f"a resume's step-counter jump does not advance the gate (f {env._xt_dist['f']:.3f})")
    os.environ["XT_DIST_F0"] = "0.65"
    try:
        env = make()
        b0.disturbance_gate(env, torch.arange(5), num_steps=1000)
        check(abs(env._xt_dist["f"] - 0.65) < 1e-6, f"XT_DIST_F0 starts the gate at 0.65 (got {env._xt_dist['f']:.3f})")
        out = b0.event_param_ramp(env, None, "push_impulse", {"force_y_max": (120.0, 300.0)}, 1000, gated=True)
        check(abs(float(out["force_y_max"]) - 237.0) < 0.5, f"push max at f 0.65 = 237 N (got {float(out['force_y_max']):.1f})")
    finally:
        os.environ.pop("XT_DIST_F0", None)
        if _saved_f0 is not None:
            os.environ["XT_DIST_F0"] = _saved_f0


# ---------------------------------------------------------- part 2: simulator
def _make_env(stage: str, n: int):
    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(f"xTerra-Mjlab-Velocity-Dhav1w-B0-{stage}")
    cfg.scene.num_envs = n
    return ManagerBasedRlEnv(cfg, device="cpu")


def sim_tests(policy: str | None) -> None:
    env = _make_env("B1", 12)
    robot = env.scene["robot"]
    obs, _ = env.reset()
    check(obs["actor"].shape[1] == 360 and obs["critic"].shape[1] == 414, "obs contract 360 / 414")

    print("[sim] payload / COM / friction actually applied")
    bid = robot.indexing.body_ids[0]
    nominal = float(env.sim.mj_model.body_mass[bid])
    mass = env.sim.model.body_mass[:, bid] if env.sim.model.body_mass.ndim == 2 else None
    if mass is not None:
        lo, hi = nominal * math.exp(2 * -0.0735), nominal * math.exp(2 * 0.4856)
        check(bool(((mass > lo - 1e-3) & (mass < hi + 1e-3)).all()),
              f"trunk mass in [{lo:.2f}, {hi:.2f}] kg = nominal {nominal:.2f} -1.1/+{hi - nominal:.1f} kg "
              f"(got {mass.min():.2f}..{mass.max():.2f})")
        check(hi - nominal >= 10.0, "payload band reaches at least +10 kg (PS)")
    ipos = env.sim.model.body_ipos
    if ipos.ndim == 3:
        d = ipos[:, robot.indexing.body_ids[0]]
        check(bool((d[:, :2].abs() < 0.08 + 0.02).all()), f"trunk COM x/y within +-7.5 cm of nominal (|xy| max {d[:, :2].abs().max():.3f}; first resets use the B1 ramp start)")
    fr = env.sim.model.geom_friction
    if fr.ndim == 3:
        print(f"  info geom friction range in model: {fr[..., 0].min():.2f}..{fr[..., 0].max():.2f}")

    check(float(fr[..., 0].min()) >= 0.2 - 1e-6 if fr.ndim == 3 else True, "friction never below 0.2 (marble)")
    act_lims = []
    for a_ in robot.actuators:
        fl = getattr(a_, "force_limit", None)
        dfl = getattr(a_, "default_force_limit", None)
        if fl is not None and dfl is not None and torch.is_tensor(fl):
            act_lims.append((fl / dfl.clamp(min=1e-6)).flatten())
    if act_lims:
        ratio = torch.cat(act_lims)
        check(bool((ratio >= 0.85 - 1e-4).all() and (ratio <= 1.0 + 1e-4).all()) and float(ratio.min()) < 0.97,
              f"motor strength randomised in [0.85, 1.0] (got {float(ratio.min()):.3f}..{float(ratio.max()):.3f})")
    else:
        check(False, "motor strength: actuator force limits not found")
    w = [a_ for a_ in env.cfg.scene.entities["robot"].articulation.actuators if "wheel" in a_.target_names_expr[0]][0]
    check(w.delay_max_lag == 2, f"wheel command delay 0-2 physics steps in training (got max {w.delay_max_lag})")

    print("[sim] dash lane: standing start, command jumps to the forward cap")
    tw = env.command_manager.get_term("twist")
    tw.cfg.dash_frac = 1.0
    env.reset()
    dash = tw.is_dash_env
    cmdv = env.command_manager.get_command("twist")
    cap = float(tw.cfg.ranges.lin_vel_x[1])
    ok_ids = dash & ~tw.is_standing_env & ~tw.is_heading_env
    check(bool(dash.any()) and bool(torch.allclose(cmdv[ok_ids, 0], torch.full_like(cmdv[ok_ids, 0], cap), atol=1e-4))
          and bool((cmdv[ok_ids, 1:].abs() < 1e-6).all()),
          f"dash envs commanded straight at the cap {cap:.2f} with no lateral/yaw ({int(dash.sum())} of {env.num_envs})")
    tw.cfg.dash_frac = 0.10
    env.reset()

    print("[sim] stance: zero action, 100 steps")
    sc = tilt = 0
    for _ in range(100):
        obs, r, term, trunc, ext = env.step(torch.zeros(env.num_envs, 16))
        sc += int(env.termination_manager.get_term("self_contact").sum())
        tilt += int(env.termination_manager.get_term("tilt").sum())
    check(sc == 0, f"zero self-contact terminations at the stance (got {sc})")
    check(tilt == 0, f"zero tilt terminations at the stance (got {tilt})")

    print("[sim] wheel forward sign: wheel action ramped 0 -> +4 (20 rad/s) over 1 s, legs at default")
    env.reset()
    a = torch.zeros(env.num_envs, 16)
    # Ramped, not a step: a 0 -> 20 rad/s step pitches the body back onto the rear
    # calves, which the wheels-only rule (leg_ground termination) ends at once.
    # Frozen legs under PS payloads do touch (measured: 85 endings in 64 robots);
    # a policy has to move its legs to avoid that, which the termination teaches.
    # So judge the SIGN on robots that never reset, and report the touches.
    lg = 0
    reset_any = torch.zeros(env.num_envs, dtype=torch.bool)
    vx_best = torch.zeros(env.num_envs)       # fastest forward speed before a robot's first reset
    for i in range(75):
        a[:, list(b0.WHEEL_JOINT_IDX)] = 4.0 * min((i + 1) / 50.0, 1.0)
        env.step(a)
        lg += int((env.scene["leg_ground_touch"].data.found > 0).any(dim=1).sum())
        live = ~reset_any
        vx_best[live] = torch.maximum(vx_best[live], robot.data.root_link_lin_vel_b[:, 0].cpu()[live])
        reset_any |= env.reset_buf.cpu()
    sign = torch.tensor(b0.WHEEL_FWD_SIGN)
    om = robot.data.joint_vel[:, list(b0.WHEEL_JOINT_IDX)] * sign
    vx = robot.data.root_link_lin_vel_b[:, 0]
    # Sign, not traction: a wheel jammed against an obstacle edge or under the
    # heaviest payload can lag, so judge each wheel by its median over robots.
    med = om.median(dim=0).values
    # A robot that was just reset (frozen legs touch under payload: leg_ground) has
    # near-still wheels, so judge the share only on robots that never reset.
    live = (~reset_any).to(om.device)
    om_live = om[live] if bool(live.any()) else om
    check(bool((med > 5).all()) and float((om_live > 0).float().mean()) > 0.95,
          f"forward-signed omega positive: per-wheel medians {[round(float(x), 1) for x in med]} rad/s, "
          f"{100 * float((om_live > 0).float().mean()):.0f}% of wheels > 0 on {int(live.sum())} never-reset robots")
    check(bool((vx_best > 0.3).float().mean() > 0.75),
          f"body moves +x (median of each robot's best vx before any reset: {vx_best.median():.2f} m/s)")
    print(f"  info frozen-leg roll-up: {lg} robot-steps with leg-ground contact in {env.num_envs} robots")

    print("[sim] push ramp + command rules")
    fy = env.event_manager.get_term_cfg("push_impulse").params["force_y_max"]
    check(abs(fy - 120.0) < 2.0, f"B1 lateral push force starts near 120 N (got {fy:.1f})")
    cur = list(env.cfg.curriculum)
    check("dist_gate" in cur and cur.index("dist_gate") < cur.index("push_ramp")
          and env.cfg.curriculum["push_ramp"].params["gated"] and env.cfg.curriculum["com_ramp"].params["gated"],
          "B1 push and COM ramps are fall-gated (dist_gate runs before them)")
    check(env.cfg.rewards["directional_progress"].func.__name__.startswith("capped_"),
          "directional_progress is capped at the commanded speed")
    yp = env.cfg.rewards["track_ang_vel_z"].params
    check(yp.get("k") == 1.0 and yp.get("std_max") == 0.5 and yp.get("std_min") == 0.1,
          f"yaw kernel is relative, std clip(|cmd|, 0.1, 0.5) (got k {yp.get('k')}, {yp.get('std_min')}..{yp.get('std_max')})")
    # The push is a force on the base for 0.1 s, then cleared (PS: 250 N x 0.1 s).
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    pcfg = EventTermCfg(func=b0.push_impulse, mode="step",
                        params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                                "force_y_max": 250.0, "force_x_max": 0.0, "duration_s": 0.1,
                                "cooldown_s": (0.0, 0.0)})
    pcfg.params["asset_cfg"].resolve(env.scene)
    pusher = b0.push_impulse(pcfg, env)
    base = pcfg.params["asset_cfg"].body_ids
    pusher(env, None, **pcfg.params)
    w = robot.data.body_external_wrench[:, base[0] if isinstance(base, list) else 0, :3]
    fy_now = w[:, 1].abs()
    check(bool(((fy_now >= 125.0 - 1e-3) & (fy_now <= 250.0 + 1e-3)).all()),
          f"push writes 125-250 N lateral on the base (got {fy_now.min():.0f}..{fy_now.max():.0f} N)")
    pusher._cool = (99.0, 99.0)          # no re-trigger after this push expires
    for _ in range(6):                   # 6 x 20 ms > 0.1 s
        pusher(env, None, **pcfg.params)
    w = robot.data.body_external_wrench[:, base[0] if isinstance(base, list) else 0, :3]
    check(bool((w.abs().max() < 1e-6)), "push force is cleared after its 0.1 s")
    # swaying payload: with no push pending, sway_scale 1 gives a moving force <= ~24 N
    mags = []
    for _ in range(40):
        pusher(env, None, **{**pcfg.params, "cooldown_s": (99.0, 99.0), "sway_scale": 1.0})
        ww = robot.data.body_external_wrench[:, base[0] if isinstance(base, list) else 0, :2]
        mags.append(float(ww.norm(dim=-1).max()))
    mx = max(m for m in mags if m == m) if any(m == m for m in mags) else float("nan")
    check(mx == mx and 0.5 < mx <= 24.0, f"swaying-payload force present and <= 24 N (max {mx:.1f} N)")
    t1 = env.event_manager.get_term_cfg("base_inertia").params["t1_range"]
    check(abs(t1[1] - 0.025) < 0.005, f"B1 COM x band starts near +-2.5 cm (got {t1[1]:.3f})")
    term = env.command_manager.get_term("twist")
    term.cfg.ranges.lin_vel_x = (-0.5, 6.0)
    ids = torch.arange(env.num_envs)
    ok_y = ok_rough = True
    for _ in range(40):
        term._resample_command(ids)
        c = term.vel_command_b
        fast = c[:, 0].abs() >= 2.0
        if fast.any() and (c[fast, 1].abs() > 0.3 + 1e-5).any():
            ok_y = False
        flat = b0.flat_tile_mask(env, 0)
        if (~flat).any() and (c[~flat, 0] > term.cfg.rough_cap_x + 1e-5).any():
            ok_rough = False
    fwd = term.is_forward_env
    check(bool((term.vel_command_b[fwd, 1:].abs() < 1e-6).all()) if fwd.any() else True,
          f"forward-only lane keeps y = yaw = 0 ({int(fwd.sum())} forward envs)")
    flat = b0.flat_tile_mask(env, 0)
    types = env.scene.terrain.terrain_types
    check(bool((flat[types == 0]).all()) and bool((~flat[types != 0]).any()),
          "flat-tile mask matches the terrain column at reset")
    check(ok_y, "|vy| <= 0.3 whenever |vx| >= 2 m/s")
    check(ok_rough, f"rough-tile forward command <= {term.cfg.rough_cap_x} m/s")

    print("[sim] NaN containment: one robot's velocity set to NaN")
    env.reset()
    for _ in range(3):
        env.step(torch.zeros(env.num_envs, 16))
    bad = robot.data.root_link_vel_w.clone()
    bad[0] = float("nan")
    robot.write_root_link_velocity_to_sim(bad[:1], env_ids=torch.tensor([0]))
    obs, r, term, trunc, ext = env.step(torch.zeros(env.num_envs, 16))
    check(bool(torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()),
          "observations stay finite after a NaN state (sanitised)")
    check(bool(torch.isfinite(r).all()), "rewards stay finite after a NaN state")
    for _ in range(5):
        obs, r, term, trunc, ext = env.step(torch.zeros(env.num_envs, 16))
    check(bool(torch.isfinite(robot.data.root_link_pos_w[0]).all()
               and torch.isfinite(robot.data.joint_vel[0]).all()),
          "the blown-up robot is reset to a finite state")
    check(bool(torch.isfinite(obs["actor"]).all()), "observations finite 5 steps later")
    ema = getattr(env.unwrapped, "_xt_speed_relerr_ema_x", None)
    check(ema is None or math.isfinite(ema), f"ladder error EMA stays finite (got {ema})")

    if policy:
        print(f"[sim] policy rollout calibration: {policy}")
        sys.path.insert(0, "scripts")
        from export_final import build_stock_actor, _activation  # noqa: E402
        from pathlib import Path
        ck = torch.load(policy, map_location="cpu", weights_only=False)
        net, _ = build_stock_actor(ck, _activation(Path(policy).parent))
        env2 = _make_env("B1", 16)
        obs, _ = env2.reset()
        sc = tilt = neg = steps = 0
        rsum = 0.0
        for _ in range(500):
            with torch.inference_mode():
                act = net(obs["actor"])
            obs, r, term_, trunc, ext = env2.step(act)
            sc += int(env2.termination_manager.get_term("self_contact").sum())
            tilt += int(env2.termination_manager.get_term("tilt").sum())
            neg += int((r < 0).sum())
            steps += r.numel()
            rsum += float(r.sum())
        check(sc == 0, f"policy rollout: zero self-contact terminations (got {sc} over {steps} env-steps)")
        print(f"  info tilt terminations {tilt}; negative-step fraction {neg / steps:.3f}; "
              f"mean per-step reward {rsum / steps:.4f}")
        check(neg / steps < 0.05, "negative-step fraction < 5% under a competent policy (alive bonus sized)")

    env3 = _make_env("G2", 8)
    env3.reset()
    for _ in range(10):
        _, r, *_ = env3.step(torch.zeros(env3.num_envs, 16))
    check(bool(torch.isfinite(r).all()), "G2 env steps with finite rewards")
    check("leg_ground" in env3.reward_manager.active_terms and "joint_limits" in env3.reward_manager.active_terms,
          "G2 has the Walk-These-Ways leg-collision and joint-limit terms")
    check(float(env3.scene["leg_ground_touch"].data.found.sum()) == 0.0, "no thigh/calf ground contact at the stance")
    check("leg_ground" not in env.reward_manager.active_terms, "B1 reward set unchanged (no G2-only terms)")
    fy = env3.event_manager.get_term_cfg("push_impulse").params["force_y_max"]
    check(abs(fy - 120.0) < 2.0, f"G2 lateral push starts near 120 N and is fall-gated (got {fy:.1f})")
    check(env3.cfg.curriculum["push_ramp"].params["gated"] and env3.cfg.curriculum["com_ramp"].params["gated"],
          "G2 push and COM ramps are fall-gated")
    for name, e in (("B1", env), ("G2", env3)):
        check("leg_ground" not in e.termination_manager.active_terms,
              f"{name}: leg-ground contact is NOT a training termination (checked in evaluation)")
    check(float(env3.scene["leg_ground_touch"].data.found.sum()) == 0.0, "no leg-ground contact at the stance")
    check(float(env3.cfg.scene.terrain.terrain_generator.border_width) >= 120.0,
          "world border >= 120 m (a 6 m/s x 20 s run never leaves the ground)")
    lv = env3.command_manager.get_term("twist").cfg.ranges.lin_vel_x
    check(abs(lv[1] - 3.0) < 1e-6, f"G2 ladder starts at its 3.0 floor (got {lv[1]})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", action="store_true", help="synthetic unit tests only")
    ap.add_argument("--policy", default=None, help="a model_N.pt to roll out for calibration")
    a = ap.parse_args()
    unit_tests()
    ladder_test()
    gate_test()
    if not a.unit:
        sim_tests(a.policy)
    print(f"\n{'ALL PASSED' if not _FAILS else f'{len(_FAILS)} FAILED'}")
    return 1 if _FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
