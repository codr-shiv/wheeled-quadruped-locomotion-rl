"""Critic warm-up + weight ramp schedule (CURRICULUM_V2_PLAN.md section 4.9; xterra_loco/mjlab/rl/reward_schedule.py).

Pure Python, < 1 s. Run: python -m pytest -q tests/test_reward_schedule.py
"""

from __future__ import annotations

import json

import pytest

from xterra_loco.mjlab.rl.reward_schedule import Event, RewardSchedule, WarmupCfg

FULL = {"track": 2.0, "thigh_drive": 3.0, "slope_slip_lateral": -1.0, "heading_drift": -1.0, "lateral_drift": -0.5}
GATED = ("heading_drift", "lateral_drift")
CFG = WarmupCfg(iters=50, max_iters=150, value_loss_ratio=1.5, ramp_iters=200, history=50)


def _sched(vl_level: float | None = 1.0, n_hist: int = 50) -> RewardSchedule:
    s = RewardSchedule(cfg=CFG, full=dict(FULL), gated=GATED)
    if vl_level is not None:
        for _ in range(n_hist):     # pre-change history (no event yet: recorded)
            s.after_update(vl_level)
    return s


def _run(s: RewardSchedule, n: int, vl: float) -> None:
    for _ in range(n):
        s.after_update(vl)


class TestWarmupCfg:
    def test_defaults_are_the_plan(self):
        c = WarmupCfg()
        assert (c.iters, c.max_iters, c.value_loss_ratio, c.ramp_iters) == (50, 150, 1.5, 200)

    def test_from_dict_ignores_unknown_and_casts(self):
        c = WarmupCfg.from_dict({"iters": "20", "ramp_iters": 10.0, "bogus": 1})
        assert c.iters == 20 and isinstance(c.iters, int) and c.ramp_iters == 10
        assert WarmupCfg.from_dict(None) == WarmupCfg()


class TestCriticOnlyPhase:
    def test_lasts_at_least_iters_even_if_value_loss_ok(self):
        s = _sched(1.0)
        start = s.it
        ev = s.stage_start({"track": 2.0})
        assert ev is not None and ev.ref_vl == pytest.approx(1.0)
        for k in range(CFG.iters - 1):
            s.after_update(0.5)                    # far below the ratio
            assert s.in_warmup(), k
        s.after_update(0.5)
        assert not s.in_warmup()
        assert ev.warm_end == start + CFG.iters and not ev.capped

    def test_ends_when_value_loss_back_within_ratio(self):
        s = _sched(1.0)
        ev = s.stage_start({"track": 2.0})
        _run(s, 80, 3.0)                           # 3.0 > 1.5 x 1.0: still warming
        assert s.in_warmup()
        s.after_update(1.5)                        # exactly ratio x ref: done
        assert not s.in_warmup()
        assert ev.warm_end == ev.start + 81 and not ev.capped

    def test_capped_at_max_iters(self):
        s = _sched(1.0)
        ev = s.stage_start({"track": 2.0})
        _run(s, CFG.max_iters - 1, 10.0)
        assert s.in_warmup()
        s.after_update(10.0)
        assert not s.in_warmup()
        assert ev.capped and ev.warm_end == ev.start + CFG.max_iters
        assert any("CAPPED" in line for line in s.log)

    def test_nan_value_loss_does_not_end_phase(self):
        s = _sched(1.0)
        ev = s.stage_start({"track": 2.0})
        _run(s, 60, float("nan"))
        assert s.in_warmup() and ev.warm_end is None

    def test_unknown_ref_minimum_length_only(self):
        s = _sched(None)                           # no history: ref unknown
        ev = s.stage_start({"track": 2.0})
        assert ev.ref_vl is None
        _run(s, CFG.iters, 1e6)
        assert not s.in_warmup() and not ev.capped

    def test_value_loss_not_recorded_during_warmup(self):
        s = _sched(1.0)
        s.stage_start({"track": 2.0})
        _run(s, 30, 9.0)
        assert s.ref_value_loss() == pytest.approx(1.0)


class TestWeights:
    def test_new_term_at_old_weight_during_warmup_then_linear_ramp(self):
        s = _sched(1.0)
        ev = s.stage_start({k: v for k, v in FULL.items() if k != "thigh_drive"})   # thigh_drive new (donor 0)
        assert set(ev.terms) == {"thigh_drive"} and ev.terms["thigh_drive"] == [0.0, 3.0]
        for _ in range(CFG.iters):
            assert s.weights()["thigh_drive"] == 0.0
            s.after_update(1.0)
        w_end = ev.warm_end
        assert s.it == w_end
        for k in range(CFG.ramp_iters + 1):
            assert s.weights()["thigh_drive"] == pytest.approx(3.0 * k / CFG.ramp_iters), k
            s.after_update(1.0)
        assert s.weights()["thigh_drive"] == pytest.approx(3.0)

    def test_reweighted_term_ramps_from_old_to_new(self):
        s = _sched(1.0)
        donor = dict(FULL)
        donor["track"] = 1.0
        ev = s.stage_start(donor)
        assert ev.terms == {"track": [1.0, 2.0]}
        _run(s, CFG.iters, 1.0)
        _run(s, CFG.ramp_iters // 2, 1.0)
        assert s.weights()["track"] == pytest.approx(1.5)
        assert s.scales()["track"] == pytest.approx(0.75)

    def test_finished_events_dropped_and_weights_full(self):
        s = _sched(1.0)
        s.stage_start({"track": 2.0})
        _run(s, CFG.iters + CFG.ramp_iters + 5, 1.0)
        assert s.events == []
        w = s.weights()
        for k in ("thigh_drive", "slope_slip_lateral"):
            assert k not in w                       # not listed = configured (full) weight
        # gated terms are still at 0 (never unlocked)
        assert w == {"heading_drift": 0.0, "lateral_drift": 0.0}
        assert s.scales() == {"heading_drift": 0.0, "lateral_drift": 0.0}


class TestGatedTerms:
    def test_zero_until_unlock(self):
        s = _sched(1.0)
        assert s.weights() == {"heading_drift": 0.0, "lateral_drift": 0.0}
        assert s.check_unlock(False) is None
        assert s.weights()["heading_drift"] == 0.0

    def test_unlock_one_event_idempotent(self):
        s = _sched(1.0)
        ev = s.check_unlock(True)
        assert ev is not None and ev.terms == {"heading_drift": [0.0, -1.0], "lateral_drift": [0.0, -0.5]}
        assert len(s.events) == 1
        assert s.check_unlock(True) is None and len(s.events) == 1
        _run(s, 10, 1.0)
        assert s.check_unlock(True) is None and len(s.events) == 1
        assert s.weights()["heading_drift"] == 0.0            # still warming the critic
        _run(s, CFG.iters - 10 + CFG.ramp_iters, 1.0)
        assert s.weights()["heading_drift"] == pytest.approx(-1.0)
        _run(s, 5, 1.0)
        assert s.events == [] and s.weights() == {}          # all full

    def test_stage_start_excludes_gated(self):
        s = _sched(1.0)
        ev = s.stage_start({})                                # donor with nothing: every non-gated term is new
        assert set(ev.terms) == {"track", "thigh_drive", "slope_slip_lateral"}
        assert not set(ev.terms) & set(GATED)

    def test_stage_start_only_new_or_reweighted(self):
        s = _sched(1.0)
        assert s.stage_start(dict(FULL)) is None             # identical donor: nothing to warm
        assert s.events == []
        donor = dict(FULL)
        del donor["slope_slip_lateral"]
        ev = s.stage_start(donor)
        assert ev.terms == {"slope_slip_lateral": [0.0, -1.0]}

    def test_stage_start_none_no_event(self):
        s = _sched(1.0)
        assert s.stage_start(None) is None and s.events == []


class TestPersistence:
    def test_round_trip_mid_warmup_resume(self):
        a = _sched(1.0)
        a.stage_start({k: v for k, v in FULL.items() if k != "thigh_drive"})
        _run(a, 20, 3.0)                                      # mid critic-only phase
        a.check_unlock(True)
        d = json.loads(json.dumps(a.to_dict()))               # what the checkpoint stores
        b = RewardSchedule(cfg=CFG, full=dict(FULL), gated=GATED)
        b.load_dict(d)
        assert b.it == a.it and b.released == a.released and b.in_warmup()
        assert [e.to_dict() for e in b.events] == [e.to_dict() for e in a.events]
        assert b.weights() == a.weights()
        for k in range(400):
            vl = 3.0 if k < 40 else 1.0
            a.after_update(vl)
            b.after_update(vl)
            assert b.weights() == a.weights(), k
            assert b.in_warmup() == a.in_warmup(), k
        assert b.check_unlock(True) is None                   # released survived the resume

    def test_load_empty_is_noop(self):
        s = _sched(1.0)
        before = s.to_dict()
        s.load_dict(None)
        s.load_dict({})
        assert s.to_dict() == before

    def test_event_dict_round_trip(self):
        e = Event(terms={"x": [0.0, 1.0]}, start=7, reason="r", ref_vl=0.3, warm_end=60, capped=True)
        assert Event.from_dict(e.to_dict()) == e

    def test_vl_hist_bounded(self):
        s = _sched(1.0, n_hist=500)
        assert len(s.vl_hist) == CFG.history
        assert len(s.to_dict()["vl_hist"]) == CFG.history
