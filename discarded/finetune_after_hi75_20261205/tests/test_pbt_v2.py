"""Unit tests for fine_tune/pbt/pbt_v2.py (search v2, fine_tune/PBT_PORT_PLAN.md Part L). CPU only, no simulator."""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fine_tune" / "pbt"))
import pbt_v2 as v2  # noqa: E402

M5 = ("m0", "m1", "m2", "m3", "m4")


def met(falls, v=3.5, sc=0, ww=18, checks=None, top=(5.3, 5.0), slope=(0, 0)):
    return {"falls": falls, "runs": 144, "v_cruise55": v, "v_steer4": v, "v_stopgo": v * 0.7, "turn_yaw_err": 0.2,
            "audit_self_contact": sc, "audit_falls": 0, "audit_pass": 282,
            "checks": checks or {"a|hips near 0": True, "b|tracks vx": True}, "top0": top[0], "top10": top[1],
            "cot": 0.40, "health": "ok", "slope_falls": slope[0], "slope_selfc": slope[1], "ww_events": ww}


REF = met(10)
SOFT = {"a|hips near 0": False, "b|tracks vx": True}   # lost critical check, no value -> V2 (soft)


def entry(i, parent, scales, m, ok=True):
    return {"id": i, "parent": parent, "scales": scales, "iters": 501, "seed": 0, "parent_ok": ok, "metrics": m}


def inputs(arc_extra, members, r, best=None, rules=(), nudges=(), trust=0.6):
    arc = {"REF": entry("REF", None, {}, REF)}
    arc.update(arc_extra)
    return json.loads(json.dumps({"round": r, "members": members, "ref": REF, "archive": arc, "rules": list(rules),
                                  "best": best, "trust_prev": trust, "prev_nudges": list(nudges), "seed": 42,
                                  "margin": 2.0, "iters": 501}))


def round1(ms, scales=None):
    scales = scales or {m: {} for m in M5}
    return {f"r01/{m}": entry(f"r01/{m}", "REF", scales[m], ms[m]) for m in M5}


G2_RULE = {"id": "R1", "when": [{"group": "G2", "op": "<=", "value": 0.5}], "min_iters": 1000, "approved": True,
           "expires_after_round": None, "effect": "self-contact in spin", "confidence": "low", "evidence": []}


class TestGraceAndHard(unittest.TestCase):
    def test_no_grace_soft_veto_and_bottom_replaced_after_one_round(self):   # user 2026-12-02: grace off
        self.assertEqual(v2.GRACE_ROUNDS, 1)
        ms = {"m0": met(8, ww=40), "m1": met(9), "m2": met(4, checks=SOFT), "m3": met(12), "m4": met(9, sc=1)}
        d = v2.decide(inputs(round1(ms), {m: f"r01/{m}" for m in M5}, 1))
        a = d["actions"]
        self.assertEqual(a["m0"]["action"], "exploit")            # V8 wheel contacts = hard (user option A)
        self.assertEqual(a["m4"]["action"], "exploit")            # V1 audit self-contact = hard
        self.assertEqual(a["m2"]["action"], "exploit")            # soft V2: replaced after one round (no grace)
        self.assertTrue(a["m2"]["why"].startswith("soft veto"))
        self.assertEqual(a["m3"]["action"], "exploit")            # bottom with F gap >= 2: replaced
        self.assertEqual(a["m1"]["action"], "continue")

    def test_grace_mechanism_still_works_if_reenabled(self):
        ms = {"m0": met(8), "m1": met(9), "m2": met(4, checks=SOFT), "m3": met(12), "m4": met(9)}
        old = v2.GRACE_ROUNDS
        try:
            v2.GRACE_ROUNDS = 2
            d = v2.decide(inputs(round1(ms), {m: f"r01/{m}" for m in M5}, 1))
            self.assertEqual(d["actions"]["m2"]["action"], "continue")
        finally:
            v2.GRACE_ROUNDS = old

    def test_after_grace_soft_veto_and_bottom_are_replaced(self):
        ms = {m: met(10) for m in M5}
        arc = round1(ms)
        r2 = {"m0": met(8, checks=SOFT), "m1": met(5), "m2": met(10), "m3": met(16), "m4": met(9)}
        arc.update({f"r02/{m}": entry(f"r02/{m}", f"r01/{m}", {}, r2[m]) for m in M5})
        d = v2.decide(inputs(arc, {m: f"r02/{m}" for m in M5}, 2))
        a = d["actions"]
        self.assertEqual(d["best"], "r02/m1")
        self.assertEqual((a["m0"]["action"], a["m0"]["parent"]), ("exploit", "r02/m1"))   # soft veto after grace
        self.assertEqual(a["m3"]["action"], "backjump")   # F 16 vs parent 10 falls: drop of 4 >= 2 -> back to r01/m3


class TestBackjumpAndRules(unittest.TestCase):
    def test_backjump_goes_to_parent_with_new_scales(self):
        ms = {m: met(10) for m in M5}
        ms["m2"] = met(1)
        arc = round1(ms, {m: ({"G2": 0.5} if m == "m2" else {}) for m in M5})
        r2 = {m: met(10) for m in M5}
        r2["m2"] = met(17)
        arc.update({f"r02/{m}": entry(f"r02/{m}", f"r01/{m}", arc[f"r01/{m}"]["scales"], r2[m]) for m in M5})
        d = v2.decide(inputs(arc, {m: f"r02/{m}" for m in M5}, 2))
        a = d["actions"]["m2"]
        self.assertEqual((a["action"], a["parent"]), ("backjump", "r01/m2"))
        self.assertNotEqual(a["scales"], v2.full({"G2": 0.5}))

    def test_rule_blocks_sustaining_scales(self):   # the round-2 lesson: G2 <= 0.5 for >= 1000 iterations
        ms = {m: met(10) for m in M5}
        ms["m2"] = met(1)
        arc = round1(ms, {m: ({"G2": 0.5} if m == "m2" else {}) for m in M5})
        d = v2.decide(inputs(arc, {m: f"r01/{m}" for m in M5}, 1, best="r01/m2", rules=[G2_RULE]))
        a = d["actions"]["m2"]
        self.assertEqual(a["action"], "continue_nudged")
        self.assertGreater(a["scales"]["G2"], 0.5)
        self.assertTrue(a["rejected"] or a["scales"]["G2"] > 0.5)
        d0 = v2.decide(inputs(arc, {m: f"r01/{m}" for m in M5}, 1, best="r01/m2"))
        self.assertEqual(d0["actions"]["m2"]["action"], "continue")   # without the rule: continues

    def test_unapproved_or_expired_rule_is_inactive(self):
        r = dict(G2_RULE, approved=False)
        self.assertEqual(v2.active_rules([r], 2), [])
        self.assertEqual(v2.active_rules([dict(G2_RULE, expires_after_round=1)], 2), [])

    def test_activity_smaller_steps(self):
        rng = __import__("random").Random(0)
        p = v2.propose(rng, {"G2": 1.0}, "REF", 0.0, {"REF": {"scales_full": v2.full({})}}, {"active": False}, 0.6,
                       [dict(G2_RULE, min_iters=10 ** 9)], 501)
        self.assertIn(p["scales"]["G2"], (0.9, 1.1))
        self.assertIn(p["scales"]["G1"], (0.8, 1.25))


class TestExactRepeat(unittest.TestCase):   # user 2026-12-02: never re-train a known (parent, scales)
    def test_known_child_blocks_continue_and_nudges(self):
        ms = {m: met(10) for m in M5}
        ms["m2"] = met(1)
        arc = round1(ms, {m: ({"G2": 0.5} if m == "m2" else {}) for m in M5})
        arc["x:r02/m2"] = entry("x:r02/m2", "r01/m2", {"G2": 0.5}, met(17), ok=False)   # evidence: done already
        d = v2.decide(inputs(arc, {m: f"r01/{m}" for m in M5}, 1, best="r01/m2"))
        a = d["actions"]["m2"]
        self.assertEqual(a["action"], "continue_nudged")
        self.assertIn("already trained", a["why"])
        self.assertNotEqual(v2.full(a["scales"]), v2.full({"G2": 0.5}))
        segs = [(a["parent"], v2.full(a["scales"])) for a in d["actions"].values()]
        self.assertEqual(len(segs), len({(p, json.dumps(q, sort_keys=True)) for p, q in segs}))   # no duplicate plan
        for m, a in d["actions"].items():   # no planned segment equals a known one
            if a["action"] != "continue":
                self.assertEqual(v2.tried(dict((k, dict(e, scales_full=v2.full(e["scales"]))) for k, e in arc.items()),
                                          a["parent"], a["scales"]), [], m)


def per(falls, v):
    return {"cruise55": {"n": 48, "falls": falls, "v_mean": v}, "steer4": {"n": 48, "falls": 0, "v_mean": v},
            "stopgo": {"n": 48, "falls": 0, "v_mean": v * 0.7}}


class TestPooled(unittest.TestCase):   # user 2026-12-02: rank on search + fresh seeds (288 runs), REF on the same seeds
    def test_pool_adds_runs_and_weights_speeds(self):
        m = dict(met(5, v=3.5), per_scen=per(5, 3.5))
        f = {"falls": 13, "runs": 144, "seed0": 900, "per_scen": per(13, 3.3)}
        p = v2.pool(m, f)
        self.assertEqual((p["falls"], p["runs"]), (18, 288))
        self.assertAlmostEqual(p["v_cruise55"], 3.4)
        self.assertEqual(p["pooled"]["fresh"]["seed0"], 900)
        self.assertEqual(p["audit_pass"], m["audit_pass"])   # audit / probe untouched

    def test_lucky_search_seeds_lose_their_edge_when_pooled(self):
        ref_s, ref_f = dict(met(6), per_scen=per(6, 3.5)), {"falls": 6, "runs": 144, "per_scen": per(6, 3.5)}
        lucky = dict(met(1), per_scen=per(1, 3.5))
        e = {"id": "r01/m2", "parent": "REF", "scales": {}, "metrics": v2.pool(lucky, {"falls": 13, "runs": 144,
                                                                                      "per_scen": per(13, 3.5)}),
             "ref_metrics": v2.pool(ref_s, ref_f)}
        self.assertLess(v2.score_entry(e, ref_s)["F"], 0)                     # 14/288 vs REF 12/288
        self.assertGreater(v2.score_entry(dict(e, metrics=lucky, ref_metrics=None), ref_s)["F"], 0)   # search only


class TestModelAndTrust(unittest.TestCase):
    def test_model_needs_8_points(self):
        ms = {m: met(10) for m in M5}
        d = v2.decide(inputs(round1(ms), {m: f"r01/{m}" for m in M5}, 1))
        self.assertFalse(d["model"]["active"])

    def test_model_fits_known_direction(self):
        arc = {"REF": entry("REF", None, {}, REF)}
        import itertools
        for i, (a, b) in enumerate(itertools.product((0.5, 0.8, 1.25, 2.0), (0.5, 2.0))):
            falls = int(round(10 - 6 * __import__("math").log(a)))   # more G1 -> fewer falls
            arc[f"r01/m{i}"] = entry(f"r01/m{i}", "REF", {"G1": a, "G3": b}, met(falls))
        sc = {k: v2.score_entry(e, REF) for k, e in arc.items()}
        for e in sc.values():
            e["scales_full"] = v2.full(e["scales"])
        md = v2.fit_model(sc)
        self.assertTrue(md["active"])
        self.assertGreater(md["grad_F"]["G1"], 0)

    def test_trust_moves_toward_the_better_source(self):
        md = {"active": True, "grad_F": {"G1": 1.0, "G2": -1.0, "G3": 1.0, "G4": -1.0}}
        good_model = [{"group": "G1", "dir": 1, "src": "model"}, {"group": "G2", "dir": 1, "src": "random"}]
        self.assertEqual(v2.update_trust(0.6, good_model, md)["after"], 0.7)
        good_random = [{"group": "G1", "dir": -1, "src": "model"}, {"group": "G2", "dir": -1, "src": "random"}]
        self.assertEqual(v2.update_trust(0.6, good_random, md)["after"], 0.5)
        self.assertEqual(v2.update_trust(0.5, good_random, md)["after"], 0.5)   # floor
        self.assertEqual(v2.update_trust(0.9, good_model, md)["after"], 0.9)    # ceiling
        forced = good_model + [{"group": "G3", "dir": -1, "src": "rules"}]       # rules fallback: not counted
        r = v2.update_trust(0.6, forced, md)
        self.assertEqual((r["after"], r["n_model"], r["n_random"]), (0.7, 1, 1))


class TestReproducibility(unittest.TestCase):
    def test_deterministic_and_json_roundtrip(self):
        ms = {"m0": met(8, ww=40), "m1": met(9), "m2": met(4, checks=SOFT), "m3": met(12), "m4": met(9, sc=1)}
        inp = inputs(round1(ms), {m: f"r01/{m}" for m in M5}, 1, rules=[G2_RULE])
        d1 = v2.decide(copy.deepcopy(inp))
        d2 = v2.decide(json.loads(json.dumps(inp)))
        self.assertEqual(json.dumps(d1, sort_keys=True), json.dumps(d2, sort_keys=True))

    def test_best_must_be_a_parent_snapshot(self):
        ms = {m: met(10) for m in M5}
        arc = round1(ms)
        arc["x:r02/m0"] = entry("x:r02/m0", "r01/m0", {}, met(5), ok=False)   # evidence only
        with self.assertRaises(ValueError):
            v2.decide(inputs(arc, {m: f"r01/{m}" for m in M5}, 1, best="x:r02/m0"))

    def test_evidence_entries_feed_the_model_not_the_members(self):
        ms = {m: met(10) for m in M5}
        arc = round1(ms)
        for i in range(4):
            arc[f"x:r02/m{i}"] = entry(f"x:r02/m{i}", "r01/m0", {"G2": 0.5}, met(14), ok=False)
        d = v2.decide(inputs(arc, {m: f"r01/{m}" for m in M5}, 1))
        self.assertIn("x:r02/m0", d["model_points"])
        self.assertTrue(d["model"]["active"])
        self.assertEqual(set(d["actions"]), set(M5))


if __name__ == "__main__":
    unittest.main()
