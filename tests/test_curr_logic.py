"""Curriculum machine decision logic on made-up statistics (CURRICULUM_PLAN 16 "Test the machinery").

    OMP_NUM_THREADS=1 /home/robotics/miniconda3/envs/dhav/bin/python tests/test_curr_logic.py
(also runs under pytest)."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _curr_stub  # noqa: E402

_curr_stub.install()

import torch  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import curriculum_machine as cm  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt  # noqa: E402

NAN = float("nan")


# --------------------------------------------------------------------------- helpers
def make_curr(stage="S2", **kw) -> dict:
    c = xt._defaults()
    c["stage"] = stage
    c["yaw_range"] = C.YAW_RANGE_S1 if stage == "S1" else C.YAW_RANGE
    c["robust_lock_released"] = stage != "S1"
    c["rho"] = C.STAGE_LIMITS[stage].rho_max
    if stage != "S1":
        c["p2_blend"], c["p2_passed"] = 1.0, True
    if stage in ("S3", "S4", "S5a", "S5b", "S5c"):
        c["cap_x"] = C.V_ROLL
        c["wp_ramp_done"] = True
        c["row_cap"] = 10
    c.update(kw)
    cm.enforce(c)
    return c


def W(**kw) -> dict:
    w = {k: 0.0 for k in cm.ACC_KEYS}
    w["terrain_nf_mean"] = NAN
    for k, v in kw.items():
        w[k] = float(v) if k == "terrain_nf_mean" else w.get(k, 0.0) + float(v)
    return w


def x_stats(cap, rel_err=0.05, n=3000, falls=0.0, eps=1000):
    tgt = 0.95 * cap
    return dict(x_err=n * rel_err * tgt, x_tgt=n * tgt, x_n=n, eps=eps, falls=eps * falls,
                all_eps=eps, all_falls=eps * falls)


def gait_ok(n=1000):
    return dict(fast_n=n, flight_n=0.0, two_n=n, diag_n=n)


def ctx(it=1000, **kw):
    d = {"iteration": it, "ceiling": None, "goal": {}, "noise": None, "skip_stages": ()}
    d.update(kw)
    return d


def run(curr, wins, it0=1000, step=15, **ctxkw):
    outs = []
    for i, w in enumerate(wins):
        outs.append(cm.decide(curr, w, ctx(it0 + i * step, **ctxkw)))
    return outs


# --------------------------------------------------------------------------- thresholds
def test_no_gate_statistic_empty_at_starting_caps():
    """CP 4.1: every top-band threshold sits below its starting cap, so samples can count."""
    assert cm.band_threshold(C.CAP_X_START, C.BAND_FLOOR_X) < C.CAP_X_START
    assert cm.band_threshold(C.CAP_Y_START, C.BAND_FLOOR_Y) < C.CAP_Y_START
    for cap in (0.2, 0.3, 0.6, 1.0, 2.0, 3.0, 4.6, 7.0):
        assert cm.band_threshold(cap, C.BAND_FLOOR_X) < cap and cm.band_threshold(cap, C.BAND_FLOOR_Y) < cap
    assert C.LARGE_TURN_MIN < C.YAW_RANGE_S1                  # large turns exist in S1 (yaw range 1.0)
    assert C.SMALL_TURN[0] < C.SMALL_TURN[1] <= C.YAW_RANGE_S1
    assert C.SLOW_BAND[1] < C.CAP_X_START                      # slow band inside the S1 cap
    c_obs0 = min(C.CAP_OBS_START, C.V_ROLL)                    # S3 start: c_obs <= c_x
    assert C.STRIKE_CMD_FRAC * c_obs0 < c_obs0 * C.OBSTACLE_CMD_FRAC[1]   # obstacle lane targets reach the strike band


def test_window_validity_minimums():
    assert not cm.window_valid(W(x_n=C.CAP_X_MIN_SAMPLES - 1), "cap_x")
    assert cm.window_valid(W(x_n=C.CAP_X_MIN_SAMPLES), "cap_x")
    assert cm.window_valid(W(y_n=C.CAP_Y_MIN_SAMPLES), "cap_y")
    assert not cm.window_valid(W(strikes=C.CAP_OBS_MIN_STRIKES - 1), "cap_obs")


# --------------------------------------------------------------------------- cap logic
def test_cap_x_promotes_after_three_valid_windows_and_clears_windows():
    c = make_curr("S2")
    outs = run(c, [W(**x_stats(1.0)) for _ in range(3)])
    assert [o["changes"] for o in outs[:2]] == [[], []], outs[:2]
    assert outs[2]["changes"][0][:3] == ("cap_x", 1.0, 1.2)
    assert c["cap_x"] == 1.2 and c["pause"] == C.PAUSE_DECISIONS_AFTER_CHANGE
    assert all(len(v) == 0 for v in c["windows"].values())


def test_cap_x_holds_between_bars():
    c = make_curr("S2", cap_x=2.0)
    run(c, [W(**x_stats(2.0, rel_err=0.2)) for _ in range(4)])   # 0.14 < 0.2 < 0.30
    assert c["cap_x"] == 2.0


def test_cap_x_demotes_and_respects_floor():
    c = make_curr("S2", cap_x=1.2)
    run(c, [W(**x_stats(1.2, rel_err=0.6))])
    assert c["cap_x"] == 1.0
    run(c, [W(**x_stats(1.0, rel_err=0.9)) for _ in range(3)], it0=2000)
    assert c["cap_x"] == 1.0                                      # floor 1.0


def test_cap_x_floor_is_rolling_limit_from_s3():
    c = make_curr("S3", cap_x=round(C.V_ROLL + 0.2, 4))
    run(c, [W(**x_stats(c["cap_x"], rel_err=0.9))])
    assert c["cap_x"] == round(C.V_ROLL, 4)
    run(c, [W(**x_stats(c["cap_x"], rel_err=0.9))], it0=1100)
    assert c["cap_x"] == round(C.V_ROLL, 4)


def test_cap_x_fine_step_above_4_5_and_demote_on_falls():
    c = make_curr("S4", cap_x=4.5, cap_obs=4.5)
    run(c, [W(**x_stats(4.5), **gait_ok()) for _ in range(3)])
    assert c["cap_x"] == 4.6
    c = make_curr("S4", cap_x=4.6, cap_obs=3.0)
    run(c, [W(**x_stats(4.6, falls=0.35))])                      # falls > 30 % demote
    assert c["cap_x"] == 4.5


def test_cap_x_needs_gait_from_s3():
    c = make_curr("S3")
    run(c, [W(**x_stats(c["cap_x"]), fast_n=1000, flight_n=50, two_n=1000, diag_n=1000) for _ in range(3)])
    assert c["cap_x"] == round(C.V_ROLL, 4)                       # flight 5 % blocks
    c = make_curr("S3")
    run(c, [W(**x_stats(c["cap_x"]), fast_n=100, flight_n=0, two_n=100, diag_n=100) for _ in range(3)])
    assert c["cap_x"] == round(C.V_ROLL, 4)                       # fewer than 500 qualifying steps
    c = make_curr("S3")
    run(c, [W(**x_stats(c["cap_x"]), **gait_ok()) for _ in range(3)])
    assert c["cap_x"] > C.V_ROLL


def test_cap_x_blocked_by_predictor_band_slow_band_and_drift():
    for extra, kw in ((dict(), {"p2_band_ok": False}), (dict(slow_err=500 * 0.3, slow_n=500), {}),
                      (dict(stand_v=500 * 0.2, stand_n=500), {})):
        c = make_curr("S2")
        run(c, [W(**x_stats(1.0), **extra) for _ in range(3)], **kw)
        assert c["cap_x"] == 1.0, (extra, kw)


def test_cap_y_promote_hold_demote():
    c = make_curr("S2")
    y = lambda rel, n=600: dict(y_err=n * rel * 0.19, y_tgt=n * 0.19, y_n=n)  # noqa: E731
    run(c, [W(**y(0.2), eps=100) for _ in range(3)])
    assert c["cap_y"] == 0.3
    c = make_curr("S2", cap_y=0.3)
    y3 = lambda rel, n=600: dict(y_err=n * rel * 0.28, y_tgt=n * 0.28, y_n=n)  # noqa: E731
    run(c, [W(**y3(0.4), eps=100) for _ in range(4)])
    assert c["cap_y"] == 0.3                                     # hold zone (bars 0.10 / 0.20 m/s here)
    run(c, [W(**y3(0.9), eps=100) for _ in range(2)], it0=3000)
    assert c["cap_y"] == 0.2


def test_cap_obs_promote_hold_demote_and_bounds():
    c = make_curr("S3", cap_x=4.0, cap_obs=3.0)
    s = lambda succ, fall=0.0, stall=0.0, n=300: dict(strikes=n, s_succ=n * succ, s_fall=n * fall,  # noqa: E731
                                                       s_stall=n * stall, eps=100)
    run(c, [W(**s(0.93, 0.03, 0.04)) for _ in range(3)])
    assert c["cap_obs"] == 3.25 and c["cap_obs_raised"]
    c = make_curr("S3", cap_x=4.0, cap_obs=3.0)
    run(c, [W(**s(0.85, 0.03, 0.04)) for _ in range(4)])
    assert c["cap_obs"] == 3.0                                    # hold
    run(c, [W(**s(0.40))], it0=2000)                              # pooled success (0.85+0.85+0.4)/3 < 0.75
    assert c["cap_obs"] == 2.75
    c = make_curr("S3", cap_x=4.0, cap_obs=2.0)
    run(c, [W(**s(0.5))])
    assert c["cap_obs"] == 2.0                                    # floor
    c = make_curr("S3", cap_x=3.1, cap_obs=3.0)
    run(c, [W(**s(0.95)) for _ in range(3)])
    assert c["cap_obs"] == 3.1                                    # never above c_x
    c = make_curr("S2", cap_x=1.4)
    assert c["cap_obs"] == 1.4                                    # S1-S2: min(2.5, c_x)


def test_row_cap_rules_and_limits():
    nf = lambda falls, lv, n=400: dict(nf_eps=n, nf_falls=n * falls, terrain_nf_mean=lv, eps=100)  # noqa: E731
    c = make_curr("S2", row_cap=3)
    run(c, [W(**nf(0.05, 2.5)) for _ in range(3)])
    assert c["row_cap"] == 4
    c = make_curr("S2", row_cap=3)
    run(c, [W(**nf(0.05, 1.0)) for _ in range(4)])
    assert c["row_cap"] == 3                                      # mean level too low
    run(c, [W(**nf(0.6, 2.5))], it0=2000)                          # pooled (0.05+0.05+0.6)/3
    assert c["row_cap"] == 2                                      # falls > 20 %
    c = make_curr("S2", row_cap=5)
    run(c, [W(**nf(0.0, 5.0)) for _ in range(4)])
    assert c["row_cap"] == 5                                      # S2 limit
    c = make_curr("S2", row_cap=3, robust_lock_released=False, rho=0.3)
    run(c, [W(**nf(0.0, 3.0)) for _ in range(4)])
    assert c["row_cap"] == 3                                      # <= 3 while the robust lock holds
    c = make_curr("S1")
    assert c["row_cap"] == 2


# --------------------------------------------------------------------------- interlock
def test_one_promotion_per_decision_and_rotation():
    c = make_curr("S2")
    y = dict(y_err=600 * 0.05 * 0.19, y_tgt=600 * 0.19, y_n=600)
    w = lambda cap: W(**x_stats(cap), **y)  # noqa: E731
    outs = run(c, [w(1.0) for _ in range(3)])
    assert [ch[0] for ch in outs[-1]["changes"]] == ["cap_x"]     # cap_x first by priority
    assert c["cap_y"] == 0.2
    # pause 3 decisions, then both eligible again: rotation gives cap_y its turn
    outs = run(c, [w(1.2) for _ in range(4)], it0=1100)
    assert all(o["changes"] == [] for o in outs[:3]), [o["changes"] for o in outs]
    assert [ch[0] for ch in outs[3]["changes"]] == ["cap_y"], outs[3]
    assert c["cap_x"] == 1.2 and c["cap_y"] == 0.3


def test_one_demotion_unless_emergency():
    c = make_curr("S2", cap_x=2.0, cap_y=0.4, rho=0.5)
    bad = dict(**x_stats(2.0, rel_err=0.7, falls=0.25), y_err=600 * 0.9 * 0.38, y_tgt=600 * 0.38, y_n=600)
    out = run(c, [W(**bad)])[0]
    assert [ch[0] for ch in out["changes"]] == ["cap_x"], out["changes"]    # rho (falls > 20 %) waits
    c = make_curr("S2", cap_x=2.0, cap_y=0.4, rho=0.5)
    bad = dict(**x_stats(2.0, rel_err=0.7, falls=0.35), y_err=600 * 0.9 * 0.38, y_tgt=600 * 0.38, y_n=600)
    out = run(c, [W(**bad)])[0]
    assert sorted(ch[0] for ch in out["changes"]) == ["cap_x", "cap_y", "rho"], out["changes"]


def test_demotion_during_pause_and_no_promotion_with_it():
    c = make_curr("S2", cap_x=1.4, pause=2)
    out = run(c, [W(**x_stats(1.4, rel_err=0.6))])[0]
    assert out["changes"][0][:3] == ("cap_x", 1.4, 1.2)
    assert c["pause"] == C.PAUSE_DECISIONS_AFTER_CHANGE


def test_ramp_and_noise_block_promotions():
    c = make_curr("S3", ramp="wheel_placement", ramp_iter0=1000, wp_ramp_done=False)
    outs = run(c, [W(**x_stats(c["cap_x"]), **gait_ok()) for _ in range(4)])
    assert all(o["changes"] == [] for o in outs) and "ramp wheel_placement" in outs[-1]["blocked"]
    assert C.WHEEL_PLACEMENT_W[1] < c["wheel_placement_w"] < C.WHEEL_PLACEMENT_W[0]
    run(c, [W()], it0=1000 + C.WHEEL_PLACEMENT_RAMP_ITERS)
    assert c["ramp"] is None and c["wheel_placement_w"] == C.WHEEL_PLACEMENT_W[1] and c["wp_ramp_done"]
    # predictor blend in S1 is a ramp too
    c = make_curr("S1", rho=0.0, p2_blend=0.4)
    cm.update_ramps(c, 500)
    assert c["ramp"] == "p2_blend"
    # noise rising > 15 % over 300 it
    c = make_curr("S2")
    for i, it in enumerate(range(0, 301, 15)):
        cm.decide(c, W(), ctx(it, noise={"std_legs": 1.0 if it < 300 else 1.2, "std_wheels": 0.5}))
    assert c["noise_rising"]
    outs = run(c, [W(**x_stats(1.0)) for _ in range(3)], it0=315,
               noise={"std_legs": 1.2, "std_wheels": 0.5})
    assert all(o["changes"] == [] for o in outs) and "noise rising" in outs[-1]["blocked"]
    run(c, [W()], it0=700, noise={"std_legs": 1.6, "std_wheels": 0.5})
    assert c["entropy_halve_pending"]


def test_lane_alarm_blocks_promotions():
    c = make_curr("S2")
    for it in range(0, 346, 15):
        v = 2.0 if it < 300 else 1.0
        cm.decide(c, W(lv_at_cap_v=100 * v, lv_at_cap_t=200, lv_at_cap_n=100), ctx(it))
    assert c["lane_alarm"] == ["at_cap"]


# --------------------------------------------------------------------------- rho and lock
def test_rho_healthy_streak_steps_and_limits():
    c = make_curr("S1", rho=0.0)
    outs = run(c, [W(**x_stats(1.0)) for _ in range(2)])
    assert c["rho"] == 0.025 and [ch[0] for ch in outs[1]["changes"]] == ["rho"]
    assert c["rho_streak"] == 0
    # an unhealthy decision (falls 10 %) resets the streak
    c = make_curr("S1", rho=0.2)
    run(c, [W(**x_stats(1.0)), W(**x_stats(1.0, falls=0.3)), W(**x_stats(1.0))])
    assert c["rho"] == 0.2
    # too few top-band steps: no decision for rho
    c = make_curr("S1", rho=0.2)
    run(c, [W(**x_stats(1.0, n=500)) for _ in range(3)])
    assert c["rho"] == 0.2
    # falls > 20 %: down
    c = make_curr("S1", rho=0.3)
    run(c, [W(**x_stats(1.0, falls=0.22))])
    assert c["rho"] == 0.275
    # stage limit
    c = make_curr("S1", rho=0.5)
    run(c, [W(**x_stats(1.0)) for _ in range(4)])
    assert c["rho"] == 0.5


def test_rho_0_to_half_takes_at_least_40_decisions():
    c = make_curr("S1", rho=0.0)
    n = 0
    while c["rho"] < 0.5 - 1e-9 and n < 500:
        cm.decide(c, W(**x_stats(1.0)), ctx(n * 15))
        n += 1
    assert c["rho"] >= 0.5 - 1e-9 and n >= 40, n


def test_robust_first_lock():
    c = make_curr("S2", cap_x=2.0, rho=0.3, robust_lock_released=False)
    run(c, [W(**x_stats(2.0)) for _ in range(4)])
    assert c["cap_x"] == 2.0 and not c["robust_lock_released"]
    c["rho"] = 0.5
    run(c, [W(**x_stats(2.0)) for _ in range(4)], it0=2000)
    assert c["robust_lock_released"] and c["cap_x"] == 2.2
    c = make_curr("S2", cap_x=2.0, rho=0.0, robust_lock_released=False, lock_decisions=C.ROBUST_LOCK_MAX_DECISIONS - 1)
    run(c, [W()])
    assert c["robust_lock_released"]
    c["rho"] = 0.0
    cm.update_lock(c)
    assert c["robust_lock_released"] and "robust lock" not in cm.rule_cap_x(c, {})["why"]   # latched


# --------------------------------------------------------------------------- ceiling
def test_ceiling_never_lowers_caps_and_limits_growth():
    c = make_curr("S4", cap_x=4.0, cap_obs=3.0)
    run(c, [W(**x_stats(4.0), **gait_ok()) for _ in range(4)], ceiling=3.5)
    assert c["cap_x"] == 4.0 and c["ceiling"] == 3.5              # not lowered, not raised
    c = make_curr("S4", cap_x=4.0, cap_obs=3.0)
    run(c, [W(**x_stats(4.0), **gait_ok()) for _ in range(3)], ceiling=4.1)
    assert c["cap_x"] == 4.1                                       # clamped to the ceiling
    c = make_curr("S1", rho=0.5)
    run(c, [W()], ceiling=0.5)
    assert c["ceiling"] == float("inf")                            # S1: no ceiling
    assert cm.x_limit(make_curr("S2")) == min(C.V_ROLL, C.CAP_X_ABS_MAX)


def test_read_ceiling_and_goal_files():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        f = d / "cap_ceiling.txt"
        f.write_text("4.75 1200\n")
        assert cm.read_ceiling(f, 1300) == 4.75
        assert cm.read_ceiling(f, 1100) is None                    # from an abandoned future
        f.write_text("5.0\n")
        assert cm.read_ceiling(f, 0) == 5.0
        f.write_text("garbage")
        assert cm.read_ceiling(f, 0) is None
        assert cm.read_ceiling(d / "missing.txt", 0) is None
        g = d / "_goal"
        g.mkdir()
        (g / "1000.json").write_text(json.dumps({"kerb_2ms_pass": True, "full_stick_pass": False}))
        (g / "1200.json").write_text(json.dumps({"full_stick_pass": True, "top_speed_flat_0kg": 4.4}))
        (g / "1400.json").write_text(json.dumps({"kerb_2ms_pass": False}))
        ck = d / "model_1200.pt"
        ck.write_text("x")
        r = cm.read_goal(d, 900, 1300)
        assert r["kerb_2ms_pass"] == (True, 1000) and r["full_stick_pass"] == (True, 1200)
        assert r["clean_top_speed"] == (4.4, 1200)
        assert cm.read_goal(d, 1100, 1300).get("kerb_2ms_pass") is None    # older than the stage start
        (g / "1200.json").write_text(json.dumps({"full_stick_pass": True, "ckpt_mtime": ck.stat().st_mtime - 100}))
        cm._GOAL_CACHE.clear()
        assert "full_stick_pass" not in cm.read_goal(d, 1100, 1300)     # checkpoint overwritten since


# --------------------------------------------------------------------------- stages
def s1_exit_window():
    n = 2000
    return W(**x_stats(1.0), stand_v=n * 0.05, stand_n=n, pose_err=n * 0.02, pose_n=n, stand_eps=200,
             stand_falls=2, lt_err=n * 0.2 * 0.8, lt_tgt=n * 0.8, lt_n=n)


def test_s1_exit_to_s2_after_two_decisions():
    c = make_curr("S1", rho=0.5, p2_blend=1.0, p2_passed=True)
    outs = run(c, [s1_exit_window() for _ in range(3)])
    assert c["stage"] == "S2" and c["yaw_range"] == C.YAW_RANGE
    assert outs[0]["stage_before"] == "S1"
    c = make_curr("S1", rho=0.5, p2_blend=0.5, p2_passed=True)
    run(c, [s1_exit_window() for _ in range(3)])
    assert c["stage"] == "S1"                                      # blend not complete


def test_s1_predictor_failure_stops_run():
    c = make_curr("S1", rho=0.2, stage_iter0=0)
    cm.decide(c, W(), ctx(C.P2_GIVE_UP_ITER))
    assert c["stop"]["code"] == 3
    c = make_curr("S1", rho=0.2, stage_iter0=0, p2_passed=True)
    cm.decide(c, W(), ctx(C.STAGE_LIMITS["S1"].max_iters))
    assert c["stage"] == "S2" and "stop" not in c                  # time limit with the predictor passed


def s2_exit_window():
    n = 2000
    return W(**x_stats(C.V_ROLL), lt_err=n * 0.5 * 1.0, lt_tgt=n * 1.0, lt_n=n, stop_eps=200, stop_falls=2,
             dep_cg_n=10, dep_low=0.1, dep_in7=9.5, dep_out=0.0, dep_gap_n=10, dep_near=0.0, dep_front_n=10,
             dep_front=10, dep_hip_n=10, dep_hip_p99=10 * math.radians(5), dep_knee_n=10, dep_knee_p01=10 * 0.22)


def test_s2_exit_starts_wheel_placement_ramp():
    c = make_curr("S2", cap_x=round(C.V_ROLL, 4), row_cap=5, rho=0.8)
    run(c, [s2_exit_window() for _ in range(2)])
    assert c["stage"] == "S3" and c["ramp"] == "wheel_placement"
    assert c["wheel_placement_w"] == C.WHEEL_PLACEMENT_W[0]
    c = make_curr("S2", cap_x=round(C.V_ROLL, 4), row_cap=4, rho=0.8)
    run(c, [s2_exit_window() for _ in range(2)])
    assert c["stage"] == "S2"                                      # row cap not at 5
    bad = s2_exit_window()
    bad["dep_in7"] = 5.0                                           # deployability gate fails
    c = make_curr("S2", cap_x=round(C.V_ROLL, 4), row_cap=5, rho=0.8)
    run(c, [bad, bad])
    assert c["stage"] == "S2"


def test_s2_time_limit_moves_on_with_flag():
    c = make_curr("S2", stage_iter0=0)
    cm.decide(c, W(), ctx(C.STAGE_LIMITS["S2"].max_iters))
    assert c["stage"] == "S3" and any("time limit" in f for f in c["flags"])


def s3_exit_window():
    w = s2_exit_window()
    for k, v in dict(**gait_ok(), y_err=600 * 0.2 * 0.48, y_tgt=600 * 0.48, y_n=600, strikes=300, s_succ=270).items():
        w[k] += v
    return w


def test_s3_exit_needs_mujoco_checks():
    kw = dict(cap_x=round(C.V_ROLL + 0.6, 4), cap_y=0.5, cap_obs=3.0, cap_obs_raised=True)
    c = make_curr("S3", **kw)
    run(c, [s3_exit_window() for _ in range(3)])
    assert c["stage"] == "S3" and c["exit_detail"]["mj_kerb_2ms"] is False
    c = make_curr("S3", **kw)
    goal = {"kerb_2ms_pass": (True, 1000), "full_stick_pass": (True, 1000)}
    run(c, [s3_exit_window() for _ in range(2)], goal=goal)
    assert c["stage"] == "S4", c["exit_detail"]


def test_s4_exit_freezes_at_confirmed_speed():
    c = make_curr("S4", cap_x=5.0, cap_obs=4.0, stable={"cap_x": 85, "cap_obs": 45, "at_ceiling": 0})
    goal = {"speed_sweep_no_give_up": (True, 1), "full_stick_pass": (True, 1), "drift_battery_pass": (True, 1),
            "speed_sweep_confirmed": (4.8, 1), "clean_top_speed": (4.9, 1)}
    run(c, [s2_exit_window() for _ in range(2)], goal=goal)
    assert c["stage"] == "S5a" and c["frozen"] and c["cap_x"] == 4.8 and c["cap_obs"] == 4.0
    assert c["s4_top_speed"] == 4.9 and c["rho"] <= 0.85
    # frozen caps never move again, even on demotion conditions
    run(c, [W(**x_stats(4.8, rel_err=0.9))], it0=2000, goal=goal)
    assert c["cap_x"] == 4.8
    # rho may now rise to 1.0
    assert C.STAGE_LIMITS["S5a"].rho_max == 1.0


def test_s5_steps_guards_and_end():
    goal = {"clean_top_speed": (4.85, 1)}
    c = make_curr("S5a", frozen=True, cap_x=4.8, cap_obs=4.0, s4_top_speed=4.9, stage_iter0=0)
    cm.decide(c, W(**x_stats(4.8)), ctx(C.STAGE_LIMITS["S5a"].max_iters, goal=goal))
    assert c["stage"] == "S5b"
    c = make_curr("S5b", frozen=True, cap_x=4.8, cap_obs=4.0, s4_top_speed=4.9, stage_iter0=5000)
    run(c, [W(**x_stats(4.8, falls=0.12)) for _ in range(4)], it0=5100, goal=goal)
    assert c["stop"]["code"] == 4 and c["s5_revert"]["failed_stage"] == "S5b"
    assert c["s5_revert"]["back_to_iteration"] == 5000
    c = make_curr("S5b", frozen=True, s4_top_speed=4.9, stage_iter0=5000)
    run(c, [W(**x_stats(4.8)) for _ in range(2)], it0=5100, goal={"clean_top_speed": (4.6, 5100)})
    assert c["stop"]["code"] == 4                                  # MuJoCo top speed dropped > 0.15
    c = make_curr("S5c", frozen=True, stage_iter0=0)
    cm.decide(c, W(), ctx(C.STAGE_LIMITS["S5c"].max_iters))
    assert c["stop"]["code"] == 0 and c["done"]


def test_s5_skip_after_revert():
    c = make_curr("S5a", frozen=True, stage_iter0=0)
    cm.decide(c, W(), ctx(C.STAGE_LIMITS["S5a"].max_iters, skip_stages=("S5b",)))
    assert c["stage"] == "S5c"
    c = make_curr("S5b", frozen=True, stage_iter0=0)
    cm.decide(c, W(), ctx(100, skip_stages=("S5b",)))
    assert c["stage"] == "S5c"


# --------------------------------------------------------------------------- resume (pure python)
def test_curr_round_trip_through_torch_save_continues_identically():
    c = make_curr("S2")
    run(c, [W(**x_stats(1.0)) for _ in range(5)])
    run(c, [W(**x_stats(1.2), y_err=10, y_tgt=114, y_n=600) for _ in range(2)], it0=2000)
    c["acc"] = {"x_n": 123.0, "x_err": 4.0}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ck.pt"
        torch.save({"xt_curriculum": {"_xt_speed_curr": copy.deepcopy(c)}}, p)
        back = torch.load(p, weights_only=False)["xt_curriculum"]["_xt_speed_curr"]
    assert json.dumps(back, sort_keys=True, default=str) == json.dumps(c, sort_keys=True, default=str)
    a, b = copy.deepcopy(c), back
    wins = [W(**x_stats(1.2)) for _ in range(6)]
    oa, ob = run(a, wins, it0=3000), run(b, wins, it0=3000)
    assert [o["changes"] for o in oa] == [o["changes"] for o in ob]
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_curr_defaults_forward_compatible():
    """A checkpoint from an older layout gains the new keys with their defaults (xt_state.curr)."""
    class E:
        pass
    e = E()
    old = {"stage": "S3", "cap_x": 3.4, "rho": 0.85}
    setattr(e, xt.CURR_ATTR, old)
    c = xt.curr(e)
    assert c is old and c["cap_x"] == 3.4 and c["stage"] == "S3" and "windows" in c and c["row_cap"] == 2


if __name__ == "__main__":
    raise SystemExit(_curr_stub.run_all(dict(globals())))
