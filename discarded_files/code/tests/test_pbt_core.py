"""Unit tests for fine_tune/pbt/pbt_core.py (fine_tune/PBT_PORT_PLAN.md H.1; from fine_tune/pbt_kit/tests). CPU only."""
import json
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fine_tune" / "pbt"))
import pbt_core as pc  # noqa: E402


def mk(falls, v, yaw=0.20, sc=0, af=0, cot=0.40, top=(5.3, 5.0), checks=None, ap=282, health="ok",
       slope=(0, 0), ww=18):
    return {"falls": falls, "runs": 144, "v_cruise55": v, "v_steer4": v, "v_stopgo": v * 0.7, "turn_yaw_err": yaw,
            "audit_self_contact": sc, "audit_falls": af, "audit_pass": ap,
            "checks": checks or {"a|hips near 0": True, "b|tracks vx": True},
            "top0": top[0], "top10": top[1], "cot": cot, "health": health,
            "slope_falls": slope[0], "slope_selfc": slope[1], "ww_events": ww}


ONES = {"G1": 1.0, "G2": 1.0, "G3": 1.0, "G4": 1.0}


class TestFitness(unittest.TestCase):
    def test_units(self):
        ref = mk(10, 3.5)
        self.assertAlmostEqual(pc.fitness(mk(10, 3.5), ref)["F"], 0.0)
        self.assertAlmostEqual(pc.fitness(mk(7, 3.5), ref)["F"], 2.0)          # 3 fewer falls = 1 unit, weight 2
        self.assertAlmostEqual(pc.fitness(mk(10, 3.57), ref)["zs"], 1.0, 6)   # +2 % speed = 1 unit
        self.assertAlmostEqual(pc.fitness(mk(10, 3.5, yaw=0.17), ref)["zt"], 1.0, 6)
        self.assertAlmostEqual(pc.units(576)["falls"], 6.0)

    def test_no_top_speed_term(self):   # user 2026-12-02: z_top removed, top speed only via the V3 floor
        ref = mk(10, 3.5, top=(5.0, 5.0))
        f = pc.fitness(mk(10, 3.5, top=(5.5, 5.5)), ref)
        self.assertNotIn("zv", f)
        self.assertAlmostEqual(f["F"], 0.0, 6)


class TestMarginTolerance(unittest.TestCase):   # user 2026-12-01: margin checks veto only beyond a tolerance
    def lost(self, rule, value, thr):
        k = f"s|{rule}"
        ref = mk(10, 3.5, checks={k: True})
        m = mk(10, 3.5, checks={k: False})
        m["check_values"] = {k: [value, thr]}
        return pc.vetoes(m, ref)

    def test_within_tolerance_is_not_a_veto(self):
        self.assertEqual(self.lost("self-clearance gap", 0.0178, 0.02), [])
        self.assertEqual(self.lost("hips near 0", 0.242, 0.2), [])
        self.assertEqual(self.lost("front wheels not behind hips", 0.059, 0.05), [])
        self.assertEqual(self.lost("front wheels ahead of COM", -0.009, 0.0), [])
        self.assertEqual(self.lost("stance matches default_joint_pos", 0.149, 0.1), [])

    def test_beyond_tolerance_is_a_veto(self):
        for rule, v, t in (("self-clearance gap", 0.0149, 0.02), ("hips near 0", 0.296, 0.2),
                           ("front wheels not behind hips", 0.061, 0.05), ("front wheels ahead of COM", -0.011, 0.0),
                           ("stance matches default_joint_pos", 0.151, 0.1)):
            self.assertTrue(any(x.startswith("V2 lost") for x in self.lost(rule, v, t)), rule)

    def test_missing_value_and_strict_rules_veto(self):
        k = "s|hips near 0"
        self.assertTrue(pc.vetoes(mk(10, 3.5, checks={k: False}), mk(10, 3.5, checks={k: True})))   # no value
        for rule in ("no self-contact", "no knee/base ground touch", "no fall (70 deg tilt)", "recovers from 250 N push"):
            self.assertTrue(self.lost(rule, 0.0, 0.0), rule)   # actual failures: always a veto


class TestVetoes(unittest.TestCase):
    def test_each_veto(self):
        ref = mk(10, 3.5)
        self.assertEqual(pc.vetoes(mk(10, 3.5), ref), [])
        cases = {"V1": mk(10, 3.5, sc=1), "V3": mk(10, 3.5, top=(5.1, 5.0)), "V4": mk(10, 3.5, cot=0.43),
                 "V6": mk(10, 3.5, health="nan"),
                 "V2 lost": mk(10, 3.5, checks={"a|hips near 0": False, "b|tracks vx": True}),
                 "V2 audit": mk(10, 3.5, ap=278), "V7 slope falls": mk(10, 3.5, slope=(1, 0)),
                 "V7 slope self": mk(10, 3.5, slope=(0, 1)), "V8": mk(10, 3.5, ww=40)}
        for tag, m in cases.items():
            self.assertTrue(any(v.startswith(tag) for v in pc.vetoes(m, ref)), tag)

    def test_v3_floor_is_ref_minus_0_1_per_payload(self):   # REF below 5 m/s at 10 kg: no 5.0 floor
        ref = mk(10, 3.5, top=(5.31, 4.998))
        self.assertEqual(pc.vetoes(mk(10, 3.5, top=(5.22, 4.90)), ref), [])
        self.assertTrue(any(v.startswith("V3 top0") for v in pc.vetoes(mk(10, 3.5, top=(5.20, 5.5)), ref)))
        self.assertTrue(any(v.startswith("V3 top10") for v in pc.vetoes(mk(10, 3.5, top=(5.5, 4.89)), ref)))

    def test_v6_missing_health_is_a_veto(self):   # user 2026-12-01 (Q20): strict
        m = mk(10, 3.5)
        del m["health"]
        self.assertTrue(any(v.startswith("V6") for v in pc.vetoes(m, mk(10, 3.5))))

    def test_no_latency_veto(self):   # user 2026-12-01 (Q8): 40 ms latency dropped; no lat40 fields needed
        self.assertEqual(pc.vetoes(mk(10, 3.5), mk(10, 3.5)), [])

    def test_ww_poisson_band(self):   # = run_pipeline.ww_worse
        self.assertFalse(pc.ww_worse(18, 28))   # 18 + 2*sqrt(19) + 2 = 28.7
        self.assertTrue(pc.ww_worse(18, 29))

    def test_noncritical_loss_alone_is_allowed(self):
        ref = mk(10, 3.5)
        self.assertEqual(pc.vetoes(mk(10, 3.5, checks={"a|hips near 0": True, "b|tracks vx": False}), ref), [])

    def test_eval_failed_is_v0(self):
        self.assertTrue(pc.vetoes({"eval_failed": "twice"}, mk(10, 3.5))[0].startswith("V0"))


class TestDecide(unittest.TestCase):
    def test_exploit_and_determinism(self):
        ref = mk(10, 3.5)
        M = {"a": mk(10, 3.5), "b": mk(4, 3.6), "c": mk(9, 3.5), "d": mk(16, 3.4), "e": mk(10, 3.5, sc=1)}
        sc = {k: dict(ONES) for k in M}
        d = pc.decide(M, ref, sc, 1)
        self.assertEqual(d["rank"][0], "b")
        self.assertEqual((d["actions"]["e"]["action"], d["actions"]["e"]["parent"]), ("exploit", "b"))   # vetoed
        self.assertEqual((d["actions"]["d"]["action"], d["actions"]["d"]["parent"]), ("exploit", "c"))   # top-down
        self.assertEqual(d["actions"]["b"]["action"], "continue")
        self.assertEqual(pc.decide(M, ref, sc, 1), d)

    def test_no_churn_below_margin(self):
        ref = mk(10, 3.5)
        M = {"a": mk(10, 3.5), "b": mk(9, 3.5)}
        d = pc.decide(M, ref, {k: dict(ONES) for k in M}, 2)
        self.assertTrue(all(a["action"] == "continue" for a in d["actions"].values()))

    def test_all_vetoed_restarts_from_ref(self):
        ref = mk(10, 3.5)
        M = {"a": mk(10, 3.5, sc=1), "b": mk(10, 3.5, af=1)}
        d = pc.decide(M, ref, {k: dict(ONES) for k in M}, 3)
        self.assertTrue(all(a["action"] == "restart_from_ref" for a in d["actions"].values()))

    def test_eval_failed_member_is_replaced(self):
        ref = mk(10, 3.5)
        M = {"a": mk(8, 3.5), "b": {"eval_failed": "twice"}}
        d = pc.decide(M, ref, {k: dict(ONES) for k in M}, 1)
        self.assertEqual((d["actions"]["b"]["action"], d["actions"]["b"]["parent"]), ("exploit", "a"))
        json.dumps(d)   # -inf F stays serialisable
        self.assertTrue(math.isinf(d["rows"]["b"]["F"]))

    def test_user_best_overrides_veto_and_is_the_only_parent(self):   # user rule 2026-12-01 (round 1: m2)
        ref = mk(6, 3.24)
        M = {"m0": mk(22, 3.84, ww=32), "m1": mk(18, 3.48), "m2": mk(1, 3.75, checks={"a|hips near 0": False,
             "b|tracks vx": True}), "m3": mk(7, 3.68, slope=(0, 1)), "m4": mk(6, 3.58, sc=1)}
        sc = {k: dict(ONES) for k in M}
        d = pc.decide(M, ref, sc, 1, best="m2")
        self.assertEqual(d["rank"][0], "m2")
        self.assertTrue(d["rows"]["m2"]["veto_waived_by_user"])
        self.assertEqual(d["actions"]["m2"]["action"], "continue")
        for k in ("m0", "m1", "m3", "m4"):   # vetoed ones + m1 (bottom, F gap >= margin) copy m2
            self.assertEqual((d["actions"][k]["action"], d["actions"][k]["parent"]), ("exploit", "m2"), k)
        self.assertEqual(pc.decide(M, ref, sc, 1, best="m2"), d)
        with self.assertRaises(ValueError):
            pc.decide(M, ref, sc, 1, best="m9")
        self.assertIsNone(pc.decide(M, ref, sc, 1)["best_by_user"])

    def test_perturb_clip(self):
        p = pc.perturb({"G1": 4.0, "G2": 0.25, "G3": 1.0, "G4": 1.0}, random.Random(0))
        self.assertTrue(all(0.25 <= x <= 4.0 for x in p.values()))
        self.assertEqual(set(p), set(pc.GROUPS))


if __name__ == "__main__":
    unittest.main()
