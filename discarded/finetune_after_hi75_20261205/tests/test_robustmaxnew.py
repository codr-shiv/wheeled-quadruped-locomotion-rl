"""Tests for robustmaxnew scoring, aligned vetoes, weighted wheel bias, dual penalized ridge fit, and config."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(REPO))

import common as K  # noqa: E402
import pbt_rm_new as rm_dec  # noqa: E402
import robustmaxnew as rm  # noqa: E402
import speedmax as S  # noqa: E402


def _make_metrics(falls=1, fresh_falls=1, gap=0.020, torque=25.5, audit_pass=280,
                  v34=(5.90, 5.45), v33=(5.60, 4.90), ww_events=10, ww_fall=1, selfcol=80):
    def _sc(n_falls, s0=200):
        return {"runs": 288, "falls": n_falls, "seed0": s0,
                "falls_scen": {"cruise55": n_falls, "steer4": 0, "stopgo": 0},
                "falls_corner": {"front-right": n_falls} if n_falls else {},
                "falls_gate144": 0, "falls_sub72": 0, "fast_trips": 50,
                "fast_trip_falls": min(n_falls, 1), "trips": 60, "trips_per_min": 1.2,
                "unrecovered": 40, "fall_time_median": 20.0 if n_falls else None}
    checks = {"fwd_3mps|hips near 0": True, "top_speed_10kg|self-clearance gap": gap >= 0.015,
              "turn_3mps_0.8|tracks wz": True}
    for i in range(audit_pass - 3):
        checks[f"scen_{i}|rule"] = True
    return {
        "health": "ok", "screen": _sc(falls, 200), "fresh": _sc(fresh_falls, 800),
        "probe": {"6@0kg": v34[0], "6.5@0kg": v34[0], "6@10kg": v34[1], "6.5@10kg": v34[1]},
        "probe33": {"6@0kg": v33[0], "6.5@0kg": v33[0], "6@10kg": v33[1], "6.5@10kg": v33[1]},
        "probe33_falls": 0,
        "torque": {"nm": torque, "joint": "thigh", "v_cmd": 6.5, "kg": 10.0},
        "audit": {"audit_pass": audit_pass, "audit_total": 307, "checks": checks,
                  "audit_falls": 0, "audit_self_contact": 0, "gap_min": gap,
                  "turn_yaw_err": 0.10, "audit_errors": []},
        "check_values": {"top_speed_10kg|self-clearance gap": [gap, 0.015]},
        "slope": {"slope_falls": 0, "slope_runs": 120, "slope_selfc": 0, "slope_targets_met": 10},
        "ww": {"ww_events": ww_events, "ww_fall_after": ww_fall, "ww_share": {}},
        "selfcol": {"wheel_wheel_same_side": ww_events, "calf_hip": selfcol},
    }


LIM = {"fall_cap": 5, "fresh_cap": 6, "torque_max": 26.5, "yaw_tol": 0.03,
       "audit_pass_drop_max": 3, "trips_ratio": 1.15, "unrecov_tol": 8,
       "selfcol_ratio": 1.25, "speed_34_tol": 0.10, "speed_33_tol": 0.15, "tie_band": 2.5}


class TestRobustmaxNew(unittest.TestCase):
    def test_ref_passes_self_and_config_matches(self):
        ref = _make_metrics()
        self.assertEqual(rm.vetoes(ref, ref, LIM), [])
        C = K.load_cfg(REPO / "fine_tune/robustmaxnew.yaml")
        self.assertEqual(K.mode(C), "robustmaxnew")
        self.assertEqual(K.sha256(REPO / C["ref"]["ckpt"]), C["ref"]["sha256"])

    def test_hi7_ref_torque_limit_is_ref(self):
        """hi7 fine-tune (user 2026-12-04): torque_max "ref" = REF's own measured torque, so REF passes itself even
        above 26.5 N*m and a member only fails when it is worse than REF."""
        ref = _make_metrics(torque=28.0)
        lim = {**LIM, "torque_max": "ref"}
        self.assertEqual(rm.vetoes(ref, ref, lim), [])
        self.assertEqual(rm.torque_limit(ref, lim), 28.0)
        self.assertTrue(any("5 s motor RMS" in v for v in rm.vetoes(_make_metrics(torque=28.2), ref, lim)))
        self.assertFalse(any("5 s motor RMS" in v for v in rm.vetoes(_make_metrics(torque=27.9), ref, lim)))
        self.assertEqual(rm.torque_limit(ref, LIM), 26.5)

    def test_speed_score_adds_cmd7_only_when_probed(self):
        ref, m = _make_metrics(), _make_metrics(v34=(6.00, 5.55))
        two = rm.F_speed(m, ref)   # 6.0 / 6.5 only: unchanged weights 0.35 / 0.35 / 0.15 / 0.15
        self.assertAlmostEqual(two, (0.70 * 0.10 + 0.30 * 0.10) / rm.SPEED_UNIT)
        for x, v7 in ((ref, (5.0, 4.0)), (m, (5.5, 4.0))):
            x["probe"].update({"7@0kg": v7[0], "7@10kg": v7[1]})
        self.assertEqual(rm.hi_cmds(m["probe"], ref["probe"]), (6.0, 6.5, 7.0))
        self.assertAlmostEqual(rm.F_speed(m, ref), (0.70 * 0.20 / 3 + 0.30 * 0.70 / 3) / rm.SPEED_UNIT)

    def test_speed_score_adds_cmd75_when_probed(self):   # user 2026-12-05: hi75 trains to 7.5 -> check up to 7.5
        ref, m = _make_metrics(), _make_metrics(v34=(6.00, 5.55))
        for x in (ref, m):
            x["probe"].update({"7@0kg": 6.4, "7@10kg": 5.0, "7.5@0kg": 6.5, "7.5@10kg": 4.2})
        m["probe"]["7.5@10kg"] = 4.6
        self.assertEqual(rm.hi_cmds(m["probe"], ref["probe"]), (6.0, 6.5, 7.0, 7.5))
        dv = (0.70 / 4) * (0.10 + 0.10 + 0.0 + 0.4) + (0.30 / 4) * (0.10 + 0.10 + 0.0 + 0.0)
        self.assertAlmostEqual(rm.F_speed(m, ref), dv / rm.SPEED_UNIT)
        del ref["probe"]["7.5@0kg"], ref["probe"]["7.5@10kg"]   # REF without 7.5: fall back to the common commands
        self.assertEqual(rm.hi_cmds(m["probe"], ref["probe"]), (6.0, 6.5, 7.0))

    def test_evaluator_probes_up_to_the_cap(self):
        src = (REPO / "fine_tune/pbt/eval_robustmaxnew.py").read_text()
        self.assertIn('("7.5",) if float(a.cap) >= 7.5', src)
        self.assertIn('("7.5",) if float(cap) >= 7.5', src)

    def test_config_is_hi75_at_cap75(self):
        C = K.load_cfg(REPO / "fine_tune/robustmaxnew.yaml")
        self.assertEqual(C["ref"]["ckpt"], "logs/speed6/17_wheel_m5_hi75/selected/model_300.pt")
        self.assertEqual(float(C["ref"]["cap"]), 7.5)
        L = C["limits"]   # user 2026-12-05, after round 3: falls 12 / 12, torque <= REF, 10 kg tolerance 0.30 / 0.35
        self.assertEqual((L["fall_cap"], L["fresh_cap"], L["torque_max"]), (12, 12, "ref"))
        self.assertEqual((L["speed_34_tol"], L["speed_34_tol_10kg"], L["speed_33_tol"], L["speed_33_tol_10kg"]),
                         (0.10, 0.30, 0.15, 0.35))
        self.assertIn("XT_WHEEL_ERA", K.EXTRA_SCRUB)

    def test_speed_tolerance_per_payload(self):   # user 2026-12-05: 10 kg tolerance separate from 0 kg
        self.assertEqual(rm.speed_tol(LIM, 34, 10.0), 0.10)   # no _10kg key: the 0 kg tolerance applies to both
        lim = {**LIM, "speed_34_tol_10kg": 0.30, "speed_33_tol_10kg": 0.35}
        self.assertEqual((rm.speed_tol(lim, 34, 0.0), rm.speed_tol(lim, 34, 10.0)), (0.10, 0.30))
        self.assertEqual((rm.speed_tol(lim, 33, 0.0), rm.speed_tol(lim, 33, 10.0)), (0.15, 0.35))
        ref = _make_metrics()
        slow10 = _make_metrics(v34=(ref["probe"]["6@0kg"], ref["probe"]["6@10kg"] - 0.2))
        slow10["probe"]["6.5@10kg"] = ref["probe"]["6.5@10kg"] - 0.2
        self.assertTrue(any("W34 10kg" in v for v in rm.vetoes(slow10, ref, LIM)))
        self.assertFalse(any("W34 10kg" in v for v in rm.vetoes(slow10, ref, lim)))
        self.assertLess(rm.penalty(slow10, ref, lim), rm.penalty(slow10, ref, LIM))

    def test_aligned_vetoes_torque_and_w33(self):
        ref = _make_metrics()
        bad_tq = _make_metrics(torque=26.7)
        self.assertTrue(any("5 s motor RMS" in v for v in rm.vetoes(bad_tq, ref, LIM)))
        bad_w33 = _make_metrics(v33=(5.60, 4.60))
        self.assertTrue(any("W33" in v for v in rm.vetoes(bad_w33, ref, LIM)))

    def test_lexicographic_tie_band_and_penalized_surrogate(self):
        ref = _make_metrics()
        m_fast_in_band = _make_metrics(falls=1, fresh_falls=1, gap=0.019, v34=(6.05, 5.75))
        m_safe_in_band = _make_metrics(falls=0, fresh_falls=1, gap=0.020, v34=(5.90, 5.45))
        m_far_unsafe = _make_metrics(falls=3, fresh_falls=3, gap=0.015, v34=(6.25, 5.95))
        sc = {
            "fast": rm.R_score(m_fast_in_band, ref),
            "safe": rm.R_score(m_safe_in_band, ref),
            "unsafe": rm.R_score(m_far_unsafe, ref),
        }
        # fast & safe are within tie_band when eps_R covers gap; strict higher R beats unsafe even if unsafe is faster
        ranked = rm.rank_members(["unsafe", "safe", "fast"], sc, eps_R=4.0)
        self.assertEqual(ranked[0], "fast")
        self.assertEqual(ranked[-1], "unsafe")
        # P_pen stays non-zero on vetoed member so dual ridge fits >= 6 points
        arc = {"REF": {"id": "REF", "parent": None, "scales": {}, "iters": 0, "seed": None,
                       "parent_ok": True, "metrics": ref, "ref_metrics": None}}
        scales = [{}, {"G1": 1.25}, {"G2": 1.25}, {"G3": 1.25}, {"G4": 0.8}, {"G5": 1.25}]
        for idx, s in enumerate(scales):
            eid = f"r01/m{idx}"
            arc[eid] = {"id": eid, "parent": "REF", "scales": s, "iters": 501, "seed": idx,
                        "parent_ok": idx != 5, "metrics": _make_metrics(torque=26.9 if idx == 5 else 25.0)}
        scored = {k: rm_dec.score_entry({**e, "scales_full": rm_dec.full(e["scales"])}, ref, LIM) for k, e in arc.items()}
        model = rm_dec.fit_model(scored)
        self.assertTrue(model["active"])
        self.assertEqual(model["n"], 6)

    def test_soft_recovery_when_all_vetoed_with_low_ppen(self):
        ref = _make_metrics()
        m_low_pen = _make_metrics(torque=26.8)  # P_pen = 0.6 <= 4.0, 0 safety fails
        m_high_pen = _make_metrics(falls=10, torque=28.0)  # P_pen > 4.0
        arc = {
            "REF": {"id": "REF", "parent": None, "scales": {}, "iters": 0, "seed": None, "parent_ok": True, "metrics": ref},
            "r01/m0": {"id": "r01/m0", "parent": "REF", "scales": {}, "iters": 501, "seed": 1, "parent_ok": True, "metrics": m_low_pen},
            "r01/m1": {"id": "r01/m1", "parent": "REF", "scales": {"G1": 1.4}, "iters": 501, "seed": 2, "parent_ok": True, "metrics": m_high_pen},
        }
        d = rm_dec.decide({"round": 1, "members": {"m0": "r01/m0", "m1": "r01/m1"}, "ref": ref, "archive": arc,
                           "rules": [], "best": None, "trust_prev": 0.6, "prev_nudges": [], "seed": 42,
                           "margin": 2.0, "iters": 501, "limits": LIM})
        self.assertEqual(d["soft_parent"], "r01/m0")
        self.assertEqual(d["actions"]["m0"]["action"], "exploit_soft")

    def test_bias_math_towards_35(self):
        # Validate 1 - (1 - u)^bias matches analytic mean 33 + 2*(2/3) = 34.3333 on bias=2.0
        g = torch.Generator().manual_seed(7)
        u = torch.rand(50000, generator=g)
        u_b = 1.0 - (1.0 - u).pow(2.0)
        w = 33.0 + 2.0 * u_b
        self.assertAlmostEqual(float(w.mean()), 34.3333, places=2)


if __name__ == "__main__":
    unittest.main()


class TestPassedOn(unittest.TestCase):
    """user 2026-12-04: a member passes on the checkpoint its evaluation SCORED (model_300 or the last)."""

    def _hub(self, d: Path, scored: str | None):
        M = K.mdir(d, 1, "m0")
        (M / "out" / "params").mkdir(parents=True)
        (M / "out" / "params" / "deploy.yaml").write_text("x")
        for n in ("model_300.pt", "model_500.pt"):
            (M / "out" / n).write_bytes(n.encode())
        K.write_json(M / "done.json", {"path": str((M / "out" / "model_500.pt").relative_to(d)), "sha256": "-"})
        if scored:
            K.write_json(M / "metrics.json", {"ckpt": str(M / "out" / scored)})
        return M

    def test_scored_m300_is_passed_on(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            M = self._hub(d, "model_300.pt")
            u = K.passed_on(d, 1, "m0")
            self.assertEqual(u["iter"], 300)
            self.assertEqual(u["sha256"], K.sha256(M / "out" / "model_300.pt"))

    def test_without_metrics_falls_back_to_last(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._hub(d, None)
            self.assertEqual(K.passed_on(d, 1, "m0")["iter"], 500)


class TestStageAPrecheck(unittest.TestCase):
    """user 2026-12-04: model_300 vs the last checkpoint: push failures first, then falls on 144 runs, then speed."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("eval_rm", REPO / "fine_tune/pbt/eval_robustmaxnew.py")
        cls.E = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.E)

    def test_push_fall_beats_terrain_falls(self):
        fall = ["push_moving_5mps|no fall (70 deg tilt)"]
        self.assertEqual(self.E.choose_stage_a([("m300", fall, 0, 5.2), ("last", [], 6, 5.8)]), "last")

    def test_slow_recovery_only_breaks_ties(self):   # m0 2026-12-04: m300 0/144 + slow 5 m/s recovery vs last 15/144
        slow = ["push_moving_5mps|recovers from 250 N push"]
        self.assertEqual(self.E.choose_stage_a([("m300", slow, 0, 5.2), ("last", [], 15, 5.8)]), "m300")
        self.assertEqual(self.E.choose_stage_a([("m300", slow, 2, 5.2), ("last", [], 2, 5.0)]), "last")

    def test_then_falls_then_speed(self):
        self.assertEqual(self.E.choose_stage_a([("m300", [], 1, 5.2), ("last", [], 4, 5.8)]), "m300")
        self.assertEqual(self.E.choose_stage_a([("m300", [], 2, 5.2), ("last", [], 2, 5.8)]), "last")
        self.assertEqual(self.E.choose_stage_a([("last", [], 2, 5.5), ("m300", [], 2, 5.5)]), "m300")

    def test_missing_push_result_counts_as_fall(self):
        miss = ["push_moving_1mps|no result"]
        self.assertEqual(self.E.choose_stage_a([("m300", miss, 0, 5.2), ("last", [], 3, 5.0)]), "last")

    def test_push_fails_reads_audit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            checks = [{"scenario": s, "rule": r, "pass": not (s == "push_moving_5mps" and r.startswith("recovers"))}
                      for s in self.E.PUSH_SCENARIOS[:3] + ("push_moving_5mps",)
                      for r in ("no fall (70 deg tilt)", "recovers from 250 N push", "self-clearance gap")]
            K.write_json(d / "audit.json", {"checks": checks})
            self.assertEqual(self.E._push_fails(Path("x.pt"), d, {}, K),
                             ["push_moving_5mps|recovers from 250 N push"])
            K.write_json(d / "audit.json", {"checks": [c for c in checks if c["scenario"] != "push_moving_1mps"]})
            self.assertIn("push_moving_1mps|no result", self.E._push_fails(Path("x.pt"), d, {}, K))
