"""Curriculum-v2 stage configs (e2e_env_cfg.py + configs/pipeline.yaml) and the LSTM runner config (rl_cfg.py).

Config-only (no sim), CPU, < 15 s. Robot numbers come from dhav1w_constants (never literals).
Run: OMP_NUM_THREADS=1 python -m pytest -q tests/test_e2e_v2_cfg.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp import ramp_terrain as rt
from xterra_loco.mjlab.tasks.velocity.mdp import slope_drift_terms as sd

P = E.load_pipeline_cfg()


@pytest.fixture(scope="module")
def cfgs():
    mp = pytest.MonkeyPatch()
    for v in ("XT_E2E_CARRIED", "XT_E2E_LAT_CEIL"):
        mp.delenv(v, raising=False)
    try:
        yield {s: E.e2e_env_cfg(s) for s in E.STAGES}
    finally:
        mp.undo()


def _later(stages=E.STAGES, first="S1"):
    return [s for s in stages if E.stage_index(s) >= E.stage_index(first)]


def test_stage_list():
    assert E.STAGES == ("S0", "S1", "S2", "S3", "S4", "S5", "S7")


def test_actor_single_frame(cfgs):
    for s, cfg in cfgs.items():
        assert cfg.observations["actor"].history_length == 1, s


# --------------------------------------------------------------------------- commands
def test_s0_commands(cfgs):
    tw = cfgs["S0"].commands["twist"]
    start = P["command"]["start"]
    for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        assert tuple(getattr(tw.ranges, axis)) == tuple(start[axis]), axis
    assert float(tw.acs_delta) == 0.0                  # ACS off
    assert getattr(tw, "slope_mix", None) is None
    assert float(tw.rel_atcap_envs) == 0.0             # at-cap lane is an S1 feature
    cl = cfgs["S0"].curriculum["command_levels"].params
    assert cl["maxima"]["lin_vel_x"][1] == pytest.approx(C.WHEEL_ROLL_LIMIT)
    assert tuple(cl["fixed_axes"]) == ()


def test_s1_plus_commands(cfgs):
    c = P["command"]
    for s in _later():
        tw = cfgs[s].commands["twist"]
        assert tuple(tw.ranges.lin_vel_x) == (-1.5, 7.0), s
        assert tuple(tw.ranges.lin_vel_x) == (c["min_x"], c["speed_cap"]), s
        assert tuple(tw.ranges.lin_vel_y) == (-c["max_y"], c["max_y"]), s
        assert tuple(tw.ranges.ang_vel_z) == (-c["max_yaw"], c["max_yaw"]), s
        assert tw.acs_delta == pytest.approx(1.0), s
        assert tw.acs_floor == C.WHEEL_ROLL_LIMIT, s
        assert tw.acs_floor + tw.acs_delta == pytest.approx(C.WHEEL_ROLL_LIMIT + 1.0), s   # ceiling >= 4.44
        assert tw.rel_atcap_envs == pytest.approx(0.2), s
        assert tw.slope_mix == pytest.approx((0.30, 0.25, 0.25, 0.20)), s
        assert sum(tw.slope_mix) == pytest.approx(1.0)
        cl = cfgs[s].curriculum["command_levels"].params
        assert tuple(cl["fixed_axes"]) == ("lin_vel_x", "lin_vel_y", "ang_vel_z"), s
        assert cl["x_band_floor"] == C.WHEEL_ROLL_LIMIT


# --------------------------------------------------------------------------- rewards
S1_ONLY = ("thigh_drive", "track_lin_vel_x_wide", "fall_penalty", "slope_slip_lateral")
FROM_S0 = ("com_height_bound", "lateral_drift", "slope_hold", "cg_circle", "cg_rate", "cg_outside")
REMOVED = ("heading_drift", "com_height_rate", "slope_hold_drift")   # plan revision 2026-12-01: weight 0 / replaced


def test_s0_reward_set(cfgs):
    r = cfgs["S0"].rewards
    for k in S1_ONLY:
        assert k not in r, k
    for k in FROM_S0:
        assert k in r, k


def test_rewards_from_s0_present_everywhere(cfgs):
    for s, cfg in cfgs.items():
        for k in FROM_S0:
            assert k in cfg.rewards, (s, k)
        r = cfg.rewards
        assert r["com_height_bound"].weight == pytest.approx(-abs(P["reward"]["cg_height"]["w_bound"]))
        for k in REMOVED:
            assert k not in r, (s, k)
        assert r["lateral_drift"].weight == pytest.approx(-0.5)
        assert r["slope_hold"].weight == pytest.approx(-2.0) and r["slope_hold"].func is dt.slope_hold
        assert r["lin_vel_z_l2"].func is dt.lin_vel_z_slope_l2
        assert r["joint_pos_penalty"].func is dt.slope_scaled and r["joint_pos_penalty"].params["r"] == 0.5
        for n in ("cg_circle", "cg_rate", "cg_outside"):   # contact-point CG projection from S0
            assert r[n].params.get("contact") is True, n
        assert cfg.events["wheel_friction"].func is dt.slope_friction
        assert r["lateral_drift"].func is sd.lateral_drift


def test_s1_plus_rewards(cfgs):
    for s in _later():
        cfg = cfgs[s]
        r = cfg.rewards
        for k in S1_ONLY:
            assert k in r, (s, k)
        assert r["thigh_drive"].weight == pytest.approx(3.0)
        assert r["thigh_drive"].params["gate_v"] == C.WHEEL_ROLL_LIMIT
        assert r["track_lin_vel_x_wide"].params["v0"] == C.WHEEL_ROLL_LIMIT
        assert r["slope_slip_lateral"].weight == pytest.approx(-1.0)
        step_dt = cfg.sim.mujoco.timestep * cfg.decimation
        assert r["fall_penalty"].weight * step_dt == pytest.approx(-P["reward"]["fall_penalty"])


def test_critic_com_height_last(cfgs):
    for s, cfg in cfgs.items():
        terms = list(cfg.observations["critic"].terms)
        assert terms[-1] == "com_height", s
        assert "com_height" not in cfg.observations["actor"].terms, s


# --------------------------------------------------------------------------- terrain
@pytest.mark.parametrize("stage,deg", [("S0", 15.0)] + [(s, 33.0) for s in _later()])
def test_ramp_columns(cfgs, stage, deg):
    g = cfgs[stage].scene.terrain.terrain_generator
    subs = g.sub_terrains
    assert tuple(g.size) == (20.0, 10.0)
    ramps = [k for k in subs if k.startswith(rt.RAMP_PREFIX)]
    assert len(ramps) == 3 and list(subs)[-3:] == ramps          # consecutive: one wide band
    total = sum(float(v.proportion) for v in subs.values())
    assert sum(float(subs[k].proportion) for k in ramps) / total == pytest.approx(0.25), stage
    tan = math.tan(math.radians(deg))
    for k in ramps:
        assert isinstance(subs[k], rt.HfRampTerrainCfg)
        assert tuple(subs[k].slope_range) == pytest.approx((0.0, tan)), (stage, k)
    assert all(int(v.num_boxes) == 120 for k, v in subs.items() if hasattr(v, "num_boxes"))   # density kept
    assert sd.slope_column_ids(SimpleNamespace(cfg=cfgs[stage])) == [list(subs).index(k) for k in ramps]
    c = cfgs[stage]
    assert c.events["ramp_spawn"].func is rt.ramp_spawn and c.events["ramp_tracker"].mode == "step"
    assert list(c.events)[-2:] == ["ramp_spawn", "ramp_tracker"] or list(c.events).index("ramp_spawn") > \
        list(c.events).index("reset_base")
    assert c.curriculum["terrain_levels"].func is rt.terrain_levels_ramp


def test_terrain_other_columns_keep_relative_proportions(cfgs):
    a = cfgs["S0"].scene.terrain.terrain_generator.sub_terrains
    b = cfgs["S1"].scene.terrain.terrain_generator.sub_terrains
    rest = [k for k in a if not k.startswith(rt.RAMP_PREFIX)]
    ta = sum(a[k].proportion for k in rest)
    tb = sum(b[k].proportion for k in rest)
    for k in rest:
        assert a[k].proportion / ta == pytest.approx(b[k].proportion / tb), k


def test_clearance_floor_from_s1(cfgs):
    assert "same_side" not in cfgs["S0"].rewards["self_clearance"].params
    for s in _later():
        assert cfgs[s].rewards["self_clearance"].params["same_side"] == {"floor": 0.04, "soft": 0.05, "steep": 10.0}


def test_friction_ranges(cfgs):
    for s, cfg in cfgs.items():
        if "wheel_friction" not in cfg.events:
            continue
        want = P["friction"]["s0" if s == "S0" else "s1_plus"]
        assert tuple(cfg.events["wheel_friction"].params["ranges"]) == tuple(want), s


# --------------------------------------------------------------------------- curriculum / events
def test_drift_unlock_curriculum(cfgs):
    for s, cfg in cfgs.items():
        du = cfg.curriculum["drift_unlock"]
        assert du.func is sd.drift_unlock
        assert du.params["terms"] == ("lateral_drift",), s
        assert du.params["max_yaw"] == P["command"]["max_yaw"]
        assert du.params["hold_iters"] == 500 and du.params["threshold"] == pytest.approx(0.8)
        assert du.params["steps_per_iter"] == P["policy"]["num_steps_per_env"]


def test_adr_from_s3(cfgs):
    for s, cfg in cfgs.items():
        k = E.stage_index(s)
        if k >= E.stage_index("S3"):
            assert "xt_adr_sample" in cfg.events, s
        else:
            assert "xt_adr_sample" not in cfg.events and "xt_adr" not in cfg.curriculum, s
    for s in ("S3", "S4", "S5"):                  # moving ADR (S5 without XT_E2E_LAT_CEIL)
        assert "xt_adr" in cfgs[s].curriculum, s
    assert "xt_adr" not in cfgs["S7"].curriculum  # S7: everything frozen


def test_loop_latency_s5_s7_only(cfgs):
    for s, cfg in cfgs.items():
        has = "loop_latency" in cfg.events
        assert has == (s in ("S5", "S7")), s
        assert ("loop_latency" in cfg.curriculum) == has, s


def test_forces_from_s4(cfgs):
    for s, cfg in cfgs.items():
        k = E.stage_index(s)
        assert ("omni_forces" in cfg.events) == (k >= E.stage_index("S4")), s


# --------------------------------------------------------------------------- runner cfg
def test_lstm_runner_cfg():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import rl_cfg

    cfg = rl_cfg.dhav1w_e2e_lstm_runner_cfg()
    for m in (cfg.actor, cfg.critic):
        assert m.rnn_type == "lstm" and m.rnn_hidden_dim == 256 and m.rnn_num_layers == 1
        assert m.class_name == "xterra_loco.mjlab.rl.stateful_rnn:StatefulRNNModel"
        assert m.zero_frac == pytest.approx(0.07) and m.keep_state is True
        assert tuple(m.hidden_dims) == (512, 256, 128)
        assert m.obs_normalization is False
    assert cfg.actor.distribution_cfg["class_name"] == "GaussianDistribution"
    assert cfg.num_steps_per_env == 64
    assert cfg.algorithm.num_mini_batches == 16
    assert cfg.algorithm.class_name == "xterra_loco.mjlab.rl.anchored_ppo:AnchoredPPO"
    # the module-level PPO cfg is not mutated by the builder
    assert rl_cfg._PPO_CFG.num_mini_batches == 8


def test_runner_cfg_resolves_to_real_classes():
    from rsl_rl.utils import resolve_callable

    from xterra_loco.mjlab.rl.anchored_ppo import AnchoredPPO
    from xterra_loco.mjlab.rl.stateful_rnn import StatefulRNNModel
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import rl_cfg

    cfg = rl_cfg.dhav1w_e2e_lstm_runner_cfg()
    assert resolve_callable(cfg.actor.class_name) is StatefulRNNModel
    assert resolve_callable(cfg.algorithm.class_name) is AnchoredPPO
