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
