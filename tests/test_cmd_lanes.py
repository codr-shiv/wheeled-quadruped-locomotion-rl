"""WP4: lanes, shaping and jitter of the twist command (CURRICULUM_PLAN 6.1, 7.1, 7.2; RR 0.2, 2.5).

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -m pytest tests/test_cmd_lanes.py -q
"""

from __future__ import annotations

import math

import pytest
import torch

from _cmd_common import FakeEnv, cfg, import_mdp

C = cfg()
cm = import_mdp("commands")
xt = import_mdp("xt_state")


def _shares(lanes: torch.Tensor) -> dict[str, float]:
    moving = lanes[lanes >= 0]
    return {n: 100.0 * float((moving == i).sum()) / max(moving.numel(), 1) for i, n in enumerate(C.LANES)}


@pytest.mark.parametrize("stage", C.STAGES)
@pytest.mark.parametrize("n_moving,tol,pooled", [(10_000, 1.0, True), (400_000, 0.25, False)])
def test_lane_shares_match_table(stage, n_moving, tol, pooled):
    """CP 16: lane shares over 10,000 robots' new moving targets within 1 point of the table (first and
    continuation targets pooled; one 10,000 sample alone has sigma ~0.5 point at a 40 % share, so 1 point would
    be a 2-sigma test); and 400,000 first / continuation targets each within 0.25 point (the expectation is exact)."""
    g = torch.Generator().manual_seed(1)
    n = math.ceil(n_moving / (1.0 - C.STANDING_SHARE[stage]))
    first = cm.draw_lanes(stage, None, "cpu", generator=g, n=n)
    second = cm.draw_lanes(stage, first, "cpu", generator=g)
    for lanes in ((torch.cat([first, second]),) if pooled else (first, second)):
        got = _shares(lanes)
        for name in C.LANES:
            want = float(C.LANE_SHARES[stage].get(name, 0.0))
            assert abs(got[name] - want) <= tol, (stage, name, got[name], want)
        stand = 100.0 * float((lanes < 0).float().mean())
        assert abs(stand - 100.0 * C.STANDING_SHARE[stage]) <= tol, (stage, stand)
        if stage == "S4":
            assert abs(got["at_cap"] - 40.0) <= tol


def test_sticky_lanes_continue():
    g = torch.Generator().manual_seed(2)
    first = cm.draw_lanes("S4", None, "cpu", generator=g, n=5000)
    second = cm.draw_lanes("S4", first, "cpu", generator=g)
    for name in cm.STICKY_LANES:
        i = C.LANES.index(name)
        assert bool((second[first == i] == i).all())
        assert int(((second == i) & (first != i)).sum()) == 0   # never drawn fresh at a continuation


@pytest.mark.parametrize("stage", ["S1", "S2", "S4"])
def test_episode_start_shares(stage):
    g = torch.Generator().manual_seed(3)
    dash, full = cm.episode_start_kind(stage, 20_000, "cpu", generator=g)
    assert not bool((dash & full).any())
    fs = C.FULL_STICK_SHARE.get(stage, C.FULL_STICK_SHARE_DEFAULT)
    assert abs(float(dash.float().mean()) - C.DASH_SHARE) <= 0.01
    assert abs(float(full.float().mean()) - fs) <= 0.01


def test_term_lane_shares_over_episodes():
    """The command term itself: lane draws per new target over two segments of 4,000 robots (S3)."""
    env = FakeEnv(4000, stage="S3", cap_x=4.0, cap_y=0.4, cap_obs=3.0)
    term = env.build_twist()
    drawn = [term.lane_drawn.clone()]
    starts = [(term.dash.clone(), term.full_stick.clone())]
    for _ in range(int(C.SEGMENT_S / C.STEP_DT) + 2):
        env.step()
    drawn.append(term.lane_drawn.clone())
    got = _shares(torch.cat(drawn))
    for name in C.LANES:
        assert abs(got[name] - float(C.LANE_SHARES["S3"].get(name, 0.0))) <= 1.0, (name, got[name])
    d, f = starts[0]
    assert abs(float(d.float().mean()) - C.DASH_SHARE) <= 0.015
    assert abs(float(f.float().mean()) - C.FULL_STICK_SHARE_DEFAULT) <= 0.015


def test_dead_band_exact_zero():
    g = torch.Generator().manual_seed(4)
    ja, jr = torch.zeros(10_000, 3), torch.zeros(10_000, 3)
    for _ in range(20):
        ja, jr = cm.jitter_step(ja, jr, generator=g)
        assert float(ja.abs().max()) <= C.CMD_JITTER_ABS + 1e-7
        assert float(jr.abs().max()) <= C.CMD_JITTER_REL + 1e-7
    out = cm.apply_jitter(torch.zeros(10_000, 3), ja, jr)
    assert bool((out == 0.0).all())
    small = (torch.rand(10_000, 3, generator=g) * 2 - 1) * 0.04
    out = cm.apply_jitter(small, torch.zeros_like(small), torch.zeros_like(small))
    assert bool((out == 0.0).all())
    big = torch.full((4, 3), 2.0)
    out = cm.apply_jitter(big, torch.full_like(big, 0.05), torch.full_like(big, 0.02))
    assert torch.allclose(out, torch.full_like(big, 2.0 + 0.05 + 0.04))


def test_standing_and_straight_observed_commands_are_exact_zero():
    env = FakeEnv(2000, stage="S2", cap_x=2.5, cap_y=0.3)
    term = env.build_twist()
    for _ in range(400):
        env.step()
        obs = term.command
        stand = term.lane == cm.LANE_STANDING
        settled_stand = stand & (term.cmd_clean.abs().sum(1) == 0)
        assert bool((obs[settled_stand] == 0.0).all())
        straight = (term.target[:, 2] == 0) & (term.cmd_clean[:, 2] == 0)
        assert bool((obs[straight, 2] == 0.0).all())
        assert not torch.equal(obs, term.cmd_clean)   # jitter is on the observed command only


@pytest.mark.parametrize("stage,cap_x", [("S2", 3.0), ("S4", 6.0), ("S5c", 6.0)])
def test_no_shaped_command_breaks_turn_limit(stage, cap_x):
    """|wz| <= clip(min(3, 0.9 mu_min g) / |vx|, 0.3, 2.0) for its robot, every step, every lane, wrapper too."""
    n = 3000
    mu = torch.rand(n) * 1.1 + 0.1

    def put_mu(e):
        xt.put(e, "mu_min", mu)

    env = FakeEnv(n, stage=stage, cap_x=cap_x, cap_y=0.6, cap_obs=cap_x)
    term = env.build_twist()
    for _ in range(int(C.EPISODE_S / C.STEP_DT) + 50):
        env.step(pre=put_mu)
        for cmd in (term.cmd_clean, term.command):
            a_lat = torch.clamp(C.TURN_MU_FRAC * mu * 9.81, max=C.TURN_LAT_ACC)
            lim = torch.clamp(a_lat / cmd[:, 0].abs().clamp(min=1e-6), C.TURN_LIMIT_CLIP[0], C.TURN_LIMIT_CLIP[1])
            assert bool((cmd[:, 2].abs() <= lim + 1e-5).all())
        assert float(term.cmd_clean[:, 1].abs().max()) <= C.DEPLOY_VY_MAX + 1e-6
        fade = cm.sideways_fade(term.cmd_clean[:, 0])
        assert bool((term.cmd_clean[:, 1].abs() <= term.vy_bound * fade + 1e-6).all())


def test_turn_limit_examples():
    """CP 7.2: 1.0 rad/s at 3 m/s and 0.6 at 5 m/s on good grip; a_lat 2.2 at mu 0.25."""
    lim = cm.turn_rate_limit(torch.tensor([3.0, 5.0, 0.1]), torch.tensor([10.0, 10.0, 10.0]))
    assert torch.allclose(lim, torch.tensor([1.0, 0.6, 2.0]), atol=1e-6)
    assert abs(float(cm.lat_acc_budget(torch.tensor(0.25))) - 0.9 * 0.25 * 9.81) < 1e-5


def test_stop_profile():
    """RR 0.2 (D16): from the step the command drops below 0.1, target = max(0, v0 - 3 t) along the travel."""
    dt = 0.02
    v = torch.tensor([[3.0, 4.0]])               # 5 m/s, direction (0.6, 0.8)
    below = torch.tensor([False])
    v0, el, u = torch.zeros(1), torch.zeros(1), torch.zeros(1, 2)
    v_ref, stopping, below, v0, el, u, prof = cm.stop_profile_step(torch.tensor([[2.0, 0.0]]), v, below, v0, el, u,
                                                                   dt)
    assert not bool(stopping) and torch.allclose(v_ref, torch.tensor([[2.0, 0.0]]))
    seen = []
    for k in range(150):
        v_ref, stopping, below, v0, el, u, prof = cm.stop_profile_step(torch.zeros(1, 2), v, below, v0, el, u, dt)
        seen.append((float(prof), bool(stopping), v_ref.clone()))
    assert abs(seen[0][0] - 5.0) < 1e-6 and seen[0][1]
    assert abs(seen[50][0] - (5.0 - 3.0 * 50 * dt)) < 1e-4                # 1 s later: 2 m/s
    assert torch.allclose(seen[50][2], torch.tensor([[0.6, 0.8]]) * seen[50][0], atol=1e-5)
    k0 = math.ceil(5.0 / 3.0 / dt) + 1
    assert seen[k0][0] == 0.0 and not seen[k0][1] and torch.equal(seen[k0][2], torch.zeros(1, 2))
    # the command rises again: the profile ends at once
    v_ref, stopping, *_ = cm.stop_profile_step(torch.tensor([[1.0, 0.0]]), v, torch.tensor([True]),
                                               torch.tensor([5.0]), torch.tensor([0.1]), torch.tensor([[1.0, 0.0]]), dt)
    assert not bool(stopping) and torch.allclose(v_ref, torch.tensor([[1.0, 0.0]]))


def test_stop_lane_snaps_and_publishes_profile():
    env = FakeEnv(3000, stage="S2", cap_x=3.0, cap_y=0.3)
    term = env.build_twist()
    stop = term.lane_drawn == C.LANES.index("stop")
    assert int(stop.sum()) > 50
    fast = stop & ~term.dash & ~term.full_stick
    assert bool((term.target[fast, 0] >= C.STOP_FIRST_FRAC[0] * 3.0 - 1e-6).all())
    seg = int(round(C.SEGMENT_S / C.STEP_DT))
    while int(term.seg_idx[stop].min()) == 0:
        env.step()
    assert bool((term.target[stop] == 0.0).all()) and bool((term.cmd_clean[stop] == 0.0).all())
    assert bool(term.stopping[stop].all())                                # stopping from speed
    prof0 = term.stop_profile[stop].clone()
    assert torch.allclose(xt.get(env, "v_ref_xy")[stop].norm(dim=1), prof0, atol=1e-5)
    for _ in range(25):
        env.step()
    assert bool((term.stop_profile[stop] <= torch.clamp(prof0 - 3.0 * 25 * C.STEP_DT, min=0) + 1e-4).all())
    assert seg > 0


def test_ramp_leash_and_jumps():
    """Ramp rates within 1-4 m/s^2 except instant targets; leashed robots never lead their speed by > 1 m/s."""
    env = FakeEnv(3000, stage="S4", cap_x=6.0, cap_y=0.5, cap_obs=4.0)
    term = env.build_twist()
    prev = term.cmd_clean.clone()
    for _ in range(300):
        env.step(lag=0.02)
        d = (term.cmd_clean[:, 0] - prev[:, 0]).abs()
        own = ~term.jump & ~term.wrapper
        tr = term.lane == C.LANES.index("transition")
        assert bool((d[own & ~tr] <= C.RAMP_X_ACC[1] * C.STEP_DT + 1e-5).all())
        lead = term.cmd_clean[:, 0] - env.data.root_link_lin_vel_b[:, 0]
        speeding = term.leashed & (term.target[:, 0] > term.cmd_clean[:, 0]) & (term.cmd_clean[:, 0] > 0)
        assert bool((lead[speeding] <= C.LEASH_AHEAD + 1e-5).all())
        w = term.wrapper
        assert bool((d[w] <= C.DEPLOY_ACC * C.STEP_DT + 1e-5).all())       # wrapper: 3 m/s^2
        prev = term.cmd_clean.clone()
    assert 0.10 < float(term.jump[term.lane >= 0].float().mean()) < 0.45


def test_wrapper_segments_and_full_stick():
    env = FakeEnv(4000, stage="S2", cap_x=3.0, cap_y=0.3)
    term = env.build_twist()
    assert bool(term.wrapper[term.full_stick].all())
    LI = C.LANES.index
    elig = ((term.lane == LI("at_cap")) | (term.lane == cm.lane_dash_id())) & (term.target[:, 1:].abs().sum(1) == 0)
    share = float(term.wrapper[elig].float().mean())
    assert abs(share - C.WRAPPER_IN_LOOP_FRAC) < 0.06, share
    assert not bool(term.wrapper[(term.lane == LI("turn")) | (term.lane == LI("low_speed"))].any())
    env1 = FakeEnv(500, stage="S1")
    t1 = env1.build_twist()
    assert not bool(t1.wrapper.any()) and not bool(t1.full_stick.any())


def test_obstacle_placement_is_the_first_lane():
    env = FakeEnv(4000, stage="S4", cap_x=5.0, cap_y=0.5, cap_obs=3.0)
    term = env.build_twist()
    pre = term.place_obstacle.clone()
    fast = term.place_fast_obstacle.clone()
    assert bool((pre == (term.next_lane == C.LANES.index("obstacle"))).all())
    assert abs(float(fast[pre].float().mean()) - C.OBSTACLE_FAST_RUN_FRAC) < 0.1
    ids = torch.arange(4000)
    env.reset(ids)
    assert bool((term.lane_drawn[pre] == C.LANES.index("obstacle")).all())
    obst = (term.lane == C.LANES.index("obstacle"))
    assert bool((term.target[obst, 0] <= 3.0 + 1e-6).all()) and bool((term.target[obst, 0] >= 0.75 * 3.0 - 1e-6).all())
    assert bool((term.target[obst, 2].abs() <= C.OBSTACLE_MAX_WZ + 1e-6).all())


def test_lane_targets_within_their_ranges():
    env = FakeEnv(6000, stage="S4", cap_x=5.0, cap_y=0.5, cap_obs=3.0)
    term = env.build_twist()
    LI = C.LANES.index
    t, lane = term.target, term.lane
    m = lane == LI("at_cap")
    assert bool((t[m, 0] >= 4.5 - 1e-6).all() & (t[m, 0] <= 5.0 + 1e-6).all())
    m = lane == LI("low_speed")
    sp = t[m, :2].norm(dim=1)
    assert bool(((sp >= 0.15 - 1e-6) & (sp <= 0.5 + 1e-6)).all())
    m = lane == LI("skate")
    assert bool(((t[m, 0] >= 5.25 - 1e-6) & (t[m, 0] <= 6.0 + 1e-6)).all())
    m = lane == LI("speed_turn")
    assert bool(((t[m, 0] >= 3.0 - 1e-6) & (t[m, 0] <= 5.0 + 1e-6)).all())
    m = lane == LI("probe")
    assert bool(((t[m, 0] <= 5.5 + 1e-6) & (t[m, 1].abs() <= 0.6 + 1e-6)).all())
    m = lane == cm.lane_dash_id()
    assert bool(((t[m, 0] >= 3.5 - 1e-6) & (t[m, 0] <= 5.0 + 1e-6)).all())
    m = lane == cm.lane_full_stick_id()
    assert bool((t[m, 0] == 5.0).all())
    ft = term.fast_turn
    assert 0.2 < float(ft[(lane == cm.lane_dash_id()) | (lane == LI("skate"))].float().mean()) < 0.4
    assert float(t[:, 0].min()) >= -2.0 - 1e-6                       # reverse up to min(c_x, 2)


def test_corrective_yaw_target_and_latch():
    """RR 2.5 (D14): psi_ref latches at episode start and after a turn once |w_z| < 0.1; w* corrects."""
    env = FakeEnv(8, stage="S2", cap_x=2.0, cap_y=0.3)
    term = env.build_twist()
    term.target[:] = torch.tensor([1.0, 0.0, 0.0])
    term.jump[:] = True
    term.wrapper[:] = False
    term.yaw_delay[:] = 0.0
    env.data.heading_w[:] = 0.3                                     # pushed off by 0.3 rad
    env.step(lag=0.0)
    w = xt.get(env, "wz_target")
    assert torch.allclose(w, torch.full((8,), -0.15))               # clamp(-0.5 * 0.3) = -0.15
    assert torch.allclose(xt.get(env, "heading_err"), torch.full((8,), 0.3), atol=1e-6)
    # a turn command: the reference is dropped, the target is the command
    term.target[:, 2] = 0.5
    env.step(lag=0.0)
    assert not bool(term.psi_valid.any()) and torch.allclose(term.wz_target, term.cmd_clean[:, 2])
    # turn ends but the body still turns: no latch yet, w* = 0
    term.target[:, 2] = 0.0
    env.data.root_link_ang_vel_b[:, 2] = 0.5
    env.step(lag=0.0)
    assert not bool(term.psi_valid.any()) and bool((term.wz_target == 0).all())
    env.data.root_link_ang_vel_b[:, 2] = 0.0
    env.data.heading_w[:] = 1.0
    env.step(lag=0.0)
    assert bool(term.psi_valid.all()) and torch.allclose(term.psi_ref, torch.full((8,), 1.0))


def test_published_keys():
    env = FakeEnv(64, stage="S3", cap_x=3.5, cap_y=0.4)
    env.build_twist()
    env.step()
    for k in ("lane", "target", "cmd_clean", "v_ref_xy", "stopping", "settled", "standing", "wrapper",
              "wz_target"):
        assert xt.get(env, k) is not None, k


def test_pose_command_is_zero():
    pc = cm.build_pose_command_cfg()
    assert pc.ranges.height == (0.0, 0.0) and pc.ranges.pitch == (0.0, 0.0) and pc.ranges.roll == (0.0, 0.0)
    assert pc.rel_default_envs == 1.0
