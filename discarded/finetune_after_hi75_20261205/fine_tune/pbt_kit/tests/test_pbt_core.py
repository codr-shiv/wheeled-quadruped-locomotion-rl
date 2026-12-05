"""Unit tests for train/pbt/pbt_core.py (docs/PBT_IMPLEMENTATION_PLAN.md, H.1). CPU only, no mjlab."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train" / "pbt"))
import pbt_core as pc  # noqa: E402


def mk(falls, v, yaw=0.20, sc=0, af=0, cot=0.40, top=(5.3, 5.2), lat=(5, 72), checks=None, ap=282, health="ok"):
    return {"falls": falls, "runs": 144, "v_cruise55": v, "v_steer4": v, "v_stopgo": v * 0.7, "turn_yaw_err": yaw,
            "audit_self_contact": sc, "audit_falls": af, "audit_pass": ap,
            "checks": checks or {"a|hips near 0": True, "b|tracks vx": True},
            "top0": top[0], "top10": top[1], "cot": cot, "lat40_falls": lat[0], "lat40_runs": lat[1], "health": health}


ONES = {"G1": 1.0, "G2": 1.0, "G3": 1.0, "G4": 1.0}


class TestFitness(unittest.TestCase):
    def test_units(self):
        ref = mk(10, 3.5)
        self.assertAlmostEqual(pc.fitness(mk(10, 3.5), ref)["F"], 0.0)
        self.assertAlmostEqual(pc.fitness(mk(7, 3.5), ref)["F"], 2.0)          # 3 fewer falls = 1 unit, weight 2
        self.assertAlmostEqual(pc.fitness(mk(10, 3.57), ref)["zs"], 1.0, 6)   # +2 % speed = 1 unit
        self.assertAlmostEqual(pc.fitness(mk(10, 3.5, yaw=0.17), ref)["zt"], 1.0, 6)
        self.assertAlmostEqual(pc.units(576)["falls"], 6.0)


class TestVetoes(unittest.TestCase):
    def test_each_veto(self):
        ref = mk(10, 3.5)
        self.assertEqual(pc.vetoes(mk(10, 3.5), ref), [])
        cases = {"V1": mk(10, 3.5, sc=1), "V3": mk(10, 3.5, top=(4.9, 5.2)), "V4": mk(10, 3.5, cot=0.43),
                 "V5": mk(10, 3.5, lat=(30, 72)), "V6": mk(10, 3.5, health="nan"),
                 "V2 lost": mk(10, 3.5, checks={"a|hips near 0": False, "b|tracks vx": True}),
                 "V2 audit": mk(10, 3.5, ap=278)}
        for tag, m in cases.items():
            self.assertTrue(any(v.startswith(tag) for v in pc.vetoes(m, ref)), tag)

    def test_v3_floor_follows_ref_below_5(self):   # REF slower than 5 m/s: members near REF are not vetoed
        ref = mk(10, 3.5, top=(4.3, 4.2))
        self.assertEqual(pc.vetoes(mk(10, 3.5, top=(4.25, 4.15)), ref), [])
        self.assertTrue(any(v.startswith("V3") for v in pc.vetoes(mk(10, 3.5, top=(4.0, 4.0)), ref)))

    def test_noncritical_loss_alone_is_allowed(self):
        ref = mk(10, 3.5)
        self.assertEqual(pc.vetoes(mk(10, 3.5, checks={"a|hips near 0": True, "b|tracks vx": False}), ref), [])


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

    def test_perturb_clip(self):
        p = pc.perturb({"G1": 4.0, "G2": 0.25, "G3": 1.0, "G4": 1.0}, random.Random(0))
        self.assertTrue(all(0.25 <= x <= 4.0 for x in p.values()))
        self.assertEqual(set(p), set(pc.GROUPS))


if __name__ == "__main__":
    unittest.main()
