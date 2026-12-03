"""speedmax (docs/speed6/SPEEDMAX_METHOD.md): scorer reproduces the user's X2 table, bounds, decision, env. CPU only.

Fixtures in tests/data are cut from X2 model_399's own evaluation (xterra_speed6 logs/speed6/eval/x2_m399).
"""
import copy
import gzip
import json
import os
import random
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(REPO))
import common as K  # noqa: E402
import pbt_sm  # noqa: E402
import speedmax as S  # noqa: E402

D = REPO / "tests" / "data"
LIM = {"fall_cap": 6, "torque_max": 26.12, "yaw_tol": 0.03}


def x2_rows():
    return json.load(gzip.open(D / "x2_m399_terrain288.json.gz", "rt"))


def audit(pass_all=True, gap=0.0199, yaw=0.10):
    checks = [{"scenario": "fwd_3mps", "rule": "hips near 0", "pass": pass_all, "value": 0.1, "threshold": 0.2},
              {"scenario": "top_speed_10kg", "rule": "self-clearance gap", "pass": gap >= 0.02, "value": gap,
               "threshold": 0.02},
              {"scenario": "turn_3mps_0.8", "rule": "tracks wz", "pass": True, "value": yaw, "threshold": 0.2}]
    return S.audit_fields({"checks": checks, "results": {"a": {}, "b": {}}})


def metrics(rows=None, speed=6.0, torque=25.0):
    rows = rows if rows is not None else x2_rows()
    ww = S.ww_fields(json.load(open(D / "x2_m399_ww.json")))
    return {"health": "ok", "screen": S.stats(rows, 200), "fresh": S.stats(rows, 200), "speed": speed,
            "torque": {"nm": torque, "joint": "thigh", "v_cmd": 6.5, "kg": 10.0}, "audit": audit(),
            "slope": {"slope_falls": 0, "slope_runs": 72, "slope_selfc": 0, "slope_targets_met": 6},
            "ww": ww, "selfcol": {"calf_hip": 2, "wheel_wheel_same_side": 3}}


def with_falls(rows, n, scen=None):
    """rows with exactly the first n runs (optionally of one scenario, front-left corner) fallen."""
    rows = copy.deepcopy(rows)
    for r in rows:
        r["fell"] = 0
    k = 0
    for r in rows:
        if k < n and (scen is None or r["scen"] == scen):
            r["fell"] = 30.0
            k += 1
    return rows


class TestX2Table(unittest.TestCase):
    """The user's X2 table (2026-12-02), from fall_diagnosis.py on the 288-run screen."""

    def test_reproduces_table(self):
        s = S.stats(x2_rows(), 200)
        self.assertEqual((s["falls"], s["runs"]), (5, 288))
        self.assertEqual(s["falls_scen"], {"cruise55": 3, "steer4": 2, "stopgo": 0})
        self.assertEqual(s["falls_corner"], {"front-left": 2, "front-right": 2, "rear-left": 1})
        self.assertEqual(s["falls_sub72"], 3)
        self.assertEqual(s["falls_gate144"], 4)
        self.assertEqual((s["fast_trip_falls"], s["fast_trips"]), (2, 124))
        self.assertAlmostEqual(s["trips_per_min"], 1.71, places=2)
        self.assertAlmostEqual(s["fall_time_median"], 34.8, places=1)

    def test_torque_and_ww_and_speed(self):
        t = S.torque_max(json.load(open(D / "x2_m399_torque_rms.json")))
        self.assertEqual((round(t["nm"], 2), t["joint"], t["v_cmd"], t["kg"]), (27.24, "thigh", 6.5, 10.0))
        w = S.ww_fields(json.load(open(D / "x2_m399_ww.json")))
        self.assertEqual((w["ww_events"], w["ww_fall_after"]), (16, 1))
        self.assertAlmostEqual(w["ww_share"]["4.0..6.5"]["<0.2"], 77 / 464447)
        sp = S.speed_objective(json.load(open(D / "x2_m399_speedprobe_hi.json")))
        self.assertAlmostEqual(sp, (6.416652 + 6.660376 + 5.819484 + 5.336472) / 4, places=5)


class TestBounds(unittest.TestCase):
    def setUp(self):
        self.ref = metrics()

    def test_ref_passes_itself(self):
        self.assertEqual(S.vetoes(metrics(), self.ref, LIM), [])

    def test_fall_cap_six(self):
        rows = x2_rows()
        six = with_falls(rows, 0)
        for r, x in zip(six, rows):   # X2's 5 falls + one more on a rear-right steer4 run late in the seeds
            r["fell"] = x["fell"]
        extra = next(r for r in six if not r["fell"] and r["scen"] == "steer4" and r["dr"]["corner"][0] < 0
                     and r["dr"]["corner"][1] < 0 and r["seed"] >= 248)
        extra["fell"] = 40.0
        m = metrics(six)
        self.assertEqual(m["screen"]["falls"], 6)
        self.assertEqual([v for v in S.vetoes(m, self.ref, LIM) if v.startswith("F")], [])
        extra2 = next(r for r in six if not r["fell"] and r["seed"] >= 248 and r["scen"] == "steer4")
        extra2["fell"] = 41.0
        self.assertTrue(any("cap 6" in v for v in S.vetoes(metrics(six), self.ref, LIM)))

    def test_breakdown_may_grow_by_one_only(self):
        m = metrics(with_falls(x2_rows(), 2, scen="stopgo"))   # 2 falls only, but stopgo 0 -> 2
        self.assertTrue(any("falls_scen[stopgo]" in v for v in S.vetoes(m, self.ref, LIM)))

    def test_strict_other_measures(self):
        m = metrics()
        m["screen"] = dict(m["screen"], trips_per_min=m["screen"]["trips_per_min"] + 1e-6)
        self.assertTrue(any("trips/min" in v for v in S.vetoes(m, self.ref, LIM)))
        m = metrics()
        m["ww"] = dict(m["ww"], ww_events=17)
        self.assertTrue(any("ww_events 17" in v for v in S.vetoes(m, self.ref, LIM)))
        m = metrics()
        m["selfcol"] = {"calf_hip": 3, "wheel_wheel_same_side": 3}
        self.assertTrue(any("calf_hip" in v for v in S.vetoes(m, self.ref, LIM)))
        m = metrics()
        m["audit"] = audit(gap=0.0198)
        self.assertTrue(any("min self-clearance gap" in v for v in S.vetoes(m, self.ref, LIM)))
        m = metrics()
        m["audit"] = audit(pass_all=False)
        self.assertTrue(any("lost audit checks" in v for v in S.vetoes(m, self.ref, LIM)))
        m = metrics()
        m["slope"] = dict(m["slope"], slope_targets_met=5)
        self.assertTrue(any("slope_targets_met" in v for v in S.vetoes(m, self.ref, LIM)))

    def test_torque_absolute(self):
        self.assertEqual(S.vetoes(metrics(torque=26.12), self.ref, LIM), [])
        self.assertTrue(any(v.startswith("T ") for v in S.vetoes(metrics(torque=26.13), self.ref, LIM)))

    def test_missing_fresh_is_a_veto(self):
        m = metrics()
        m["fresh"] = None
        self.assertTrue(any("fresh" in v for v in S.vetoes(m, self.ref, LIM)))

    def test_ref_bounds_max_of_repeats(self):
        a, b = metrics(), metrics()
        b["ww"] = dict(b["ww"], ww_events=19)
        b["selfcol"] = {"calf_hip": 1, "thigh_trunk": 2}
        r = S.ref_bounds([a, b])
        self.assertEqual(r["ww"]["ww_events"], 19)
        self.assertEqual(r["selfcol"], {"calf_hip": 2, "thigh_trunk": 2, "wheel_wheel_same_side": 3})


def entry(i, parent, scales, m):
    return {"id": i, "parent": parent, "scales": scales, "iters": 501, "seed": 1, "parent_ok": True, "metrics": m}


class TestDecision(unittest.TestCase):
    def inp(self, ms):
        ref = metrics()
        arc = {"REF": entry("REF", None, {}, ref)}
        mem = {}
        for k, (sc, m) in ms.items():
            arc[f"r01/{k}"] = entry(f"r01/{k}", "REF", sc, m)
            mem[k] = f"r01/{k}"
        return {"round": 1, "members": mem, "ref": ref, "archive": arc, "rules": [], "best": None, "trust_prev": 0.6,
                "prev_nudges": [], "seed": 42, "margin": 2.0, "iters": 501, "limits": LIM}

    def test_fastest_passing_wins(self):
        bad = metrics(speed=6.5)
        bad["ww"] = dict(bad["ww"], ww_events=30)
        d = pbt_sm.decide(self.inp({"m0": ({}, metrics(speed=6.1)), "m1": ({"G5": 1.5}, metrics(speed=6.2)),
                                    "m2": ({"G1": 2.0}, bad)}))
        self.assertEqual(d["best"], "r01/m1")
        self.assertEqual(d["actions"]["m2"]["action"], "exploit")
        self.assertEqual(d["actions"]["m2"]["parent"], "r01/m1")
        self.assertTrue(0.5 <= d["actions"]["m2"]["scales"]["G5"] <= 2.0)
        self.assertEqual(json.dumps(d, sort_keys=True), json.dumps(pbt_sm.decide(self.inp({
            "m0": ({}, metrics(speed=6.1)), "m1": ({"G5": 1.5}, metrics(speed=6.2)), "m2": ({"G1": 2.0}, bad)})),
            sort_keys=True))

    def test_nobody_passes_restarts_from_ref(self):
        m = metrics(torque=30.0)
        d = pbt_sm.decide(self.inp({"m0": ({}, m), "m1": ({"G5": 1.5}, copy.deepcopy(m))}))
        self.assertIsNone(d["best"])
        for a in d["actions"].values():
            self.assertEqual((a["action"], a["parent"]), ("restart_from_ref", "REF"))

    def test_g5_clip(self):
        out = pbt_sm.apply_dirs({"G5": 2.0}, {g: 1 for g in S.GROUPS}, {g: 0 for g in S.GROUPS})
        self.assertEqual(out["G5"], 2.0)
        out = pbt_sm.apply_dirs({"G5": 0.5}, {g: -1 for g in S.GROUPS}, {g: 0 for g in S.GROUPS})
        self.assertEqual(out["G5"], 0.5)


class TestConfig(unittest.TestCase):
    def test_config(self):
        C = K.load_cfg(REPO / "fine_tune" / "speedmax.yaml")
        self.assertEqual(K.mode(C), "speedmax")
        self.assertEqual(C["limits"], {"fall_cap": 6, "torque_max": 26.5, "yaw_tol": 0.03})
        self.assertEqual(C["initial_scales"]["m1"], {"G5": 1.5})
        self.assertEqual(yaml.safe_load(open(REPO / C["v2"]["rules"]))["rules"], [])
        ins = {"round": 1, "member": "m1", "parent": {"path": "x", "sha256": "y"}, "seed": 1, "iters_arg": 501,
               "code_hash": "z", "scales": {"G5": 2.5}}
        self.assertIn("outside", K.validate_instruction(ins, C))
        ins["scales"] = {"G5": 2.0, "G1": 4.0}
        self.assertIsNone(K.validate_instruction(ins, C))
        self.assertIn("XT_ANCHOR_CMD_MAX", K.EXTRA_SCRUB)
        seeds = [int(C["fresh"]["seed0_base"]) + 100 * (r - 1) for r in range(1, int(C["rounds_max"]) + 1)]
        used = [set(range(s, s + 96)) for s in seeds + list(C["final"]["seed0"]) + [200]]
        self.assertEqual(sum(len(u) for u in used), len(set().union(*used)))   # no seed reused

    def test_segment_config(self):
        import tempfile

        import worker
        C = K.load_cfg(REPO / "fine_tune" / "speedmax.yaml")
        with tempfile.TemporaryDirectory() as d:
            p = worker.segment_config({"scales": {"G5": 1.5}, "env": {"freeze_forces": True}}, Path(d) / "p.yaml", C)
            y = yaml.safe_load(open(p))
        base = yaml.safe_load(open(REPO / C["ref"]["config"]))
        ft = y.pop("fine_tune")
        self.assertEqual(y, base)
        self.assertEqual((ft["mode"], ft["scales"], ft["freeze_forces"]), ("speedmax", {"G5": 1.5}, True))


class TestEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["XT_E2E_CARRIED"] = str(REPO / "logs/pipeline/S4V/carried_ranges.json")
        os.environ["XT_E2E_CAP"] = "7.0"
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        cls.E = E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/branches/speed6_stage5.yaml"
            cls.cfg = E.e2e_env_cfg("S4V")
        finally:
            E.CONFIG_PATH = old

    def test_partition(self):
        self.E.check_partition(self.cfg.rewards, "speedmax")
        self.assertEqual(self.E.SPEEDMAX_GROUPS["G5"], ("thigh_drive",))
        self.assertIn("sustained_torque", self.E.SPEEDMAX_FIXED)
        self.assertIn("self_clearance", self.E.SPEEDMAX_FIXED)
        self.assertIn("fall_penalty", self.E.SPEEDMAX_FIXED)

    def test_pbt_task_builds_train_and_play(self):   # the task registration builds both (regression 2026-12-02)
        import tempfile

        import worker
        C = K.load_cfg(REPO / "fine_tune" / "speedmax.yaml")
        E = self.E
        with tempfile.TemporaryDirectory() as d:
            p = worker.segment_config({"scales": {"G5": 1.5}, "env": {"freeze_forces": True}}, Path(d) / "p.yaml", C)
            old = E.CONFIG_PATH
            try:
                E.CONFIG_PATH = p
                tr, pl = E.pbt_env_cfg(), E.pbt_env_cfg(play=True)
            finally:
                E.CONFIG_PATH = old
        self.assertAlmostEqual(tr.rewards["thigh_drive"].weight, 1.5 * self.cfg.rewards["thigh_drive"].weight)
        self.assertIn("payload", tr.observations["critic"].terms)
        self.assertIn("payload", pl.observations["critic"].terms)   # 418-d critic loads in play too

    def test_g5_scales_thigh_drive_only(self):
        R = self.cfg.rewards
        out = self.E.apply_reward_scales(R, {"G5": 1.5}, self.E.SPEEDMAX_GROUPS)
        for n in R:
            self.assertAlmostEqual(out[n].weight, R[n].weight * (1.5 if n == "thigh_drive" else 1.0), msg=n)


if __name__ == "__main__":
    unittest.main()


class TestCandidates(unittest.TestCase):
    """run_all.py's three candidates (user 2026-12-03): x2 = REF, fastest = max speed, stable = fewest falls."""

    def test_pick(self):
        import tempfile

        sys.path.insert(0, str(REPO / "train"))
        import run_all as R
        with tempfile.TemporaryDirectory() as d:
            H = Path(d) / "hub"
            (H / "ref").mkdir(parents=True)
            json.dump({"speed": 6.0, "screen": {"falls": 5, "runs": 288}}, open(H / "ref" / "metrics.json", "w"))
            for mid, sp, f1, f2 in (("m0", 5.9, 3, 3), ("m1", 6.2, 20, 8), ("m2", 6.1, 3, 4), ("m3", 5.0, 0, 0)):
                M = H / "rounds" / "r01" / mid
                (M / "out").mkdir(parents=True)
                json.dump({"speed": sp, "screen": {"falls": f1, "runs": 288}}, open(M / "metrics.json", "w"))
                json.dump({"falls": f2, "runs": 288}, open(M / "fresh.json", "w"))
                json.dump({"path": f"rounds/r01/{mid}/out/model_500.pt"}, open(M / "done.json", "w"))
                json.dump({"parent": {"kind": "REF"}}, open(M / "instruction.json", "w"))
            (H / "rounds" / "r01" / "m4").mkdir()   # failed evaluation: never a candidate
            json.dump({"eval_failed": "x"}, open(H / "rounds" / "r01" / "m4" / "metrics.json", "w"))
            old = R.REPO
            try:
                R.REPO = Path(d)
                c = R.pick_candidates({"hub": {"root": "hub"}, "ref": {"config": "c.yaml"}, "task": "T"})
            finally:
                R.REPO = old
        self.assertEqual(c["x2"]["source"], "REF")
        self.assertEqual(c["fastest"]["source"], "r01/m1")
        self.assertEqual(c["stable"]["source"], "r01/m3")
        self.assertEqual(c["fastest"]["segments"], ["r01/m1"])
