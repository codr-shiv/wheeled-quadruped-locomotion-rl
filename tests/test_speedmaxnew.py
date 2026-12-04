"""fine_tune_speed/ (speedmaxnew, step 18; user 2026-12-04): a self-contained copy of the fine-tune suite with SPEED
as the objective, every robustness bound kept vs the robustness winner, G6 = knee_wall, thigh_legs in the G5 slot."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "fine_tune_speed" / "pbt"


def _fresh_import(name: str):
    """Import a module of the speed suite with ONLY fine_tune_speed/pbt on the path (never fine_tune/pbt)."""
    for m in ("common", "speedmax", "speedmaxnew", "pbt_core", "pbt_sm", "pbt_sm_new", "pbt_v2", "worker",
              "archive", "run_pipeline"):
        sys.modules.pop(m, None)
    sys.path[:] = [p for p in sys.path if not p.rstrip("/").endswith(("fine_tune/pbt", "fine_tune_speed/pbt"))]
    sys.path.insert(0, str(SUITE))
    return __import__(name)


class TestSpeedSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K = _fresh_import("common")
        cls.rm = _fresh_import("speedmaxnew")
        cls.W = _fresh_import("worker")
        cls.D = _fresh_import("pbt_sm_new")

    def test_suite_is_self_contained(self):
        self.assertTrue(str(Path(self.K.__file__)).startswith(str(SUITE)))
        for f in self.K.CODE_FILES:
            self.assertFalse(f.startswith("fine_tune/"), f"{f}: the speed suite must hash its own copy")
            self.assertTrue((REPO / f).exists(), f)
        for f in SUITE.glob("*.py"):
            src = f.read_text()
            self.assertNotIn('"fine_tune/pbt/', src, f"{f.name} calls into the robustness suite")
            self.assertIsNone(re.search(r"^\s*import (robustmaxnew|pbt_rm_new)\b", src, re.M), f.name)

    def test_groups_and_config(self):
        self.assertEqual(tuple(self.rm.GROUPS), ("G1", "G2", "G3", "G4", "G5", "G6"))
        C = self.K.load_cfg(REPO / "fine_tune_speed/speedmaxnew.yaml")
        self.assertEqual(self.K.mode(C), "speedmaxnew")
        self.assertEqual(float(C["ref"]["cap"]), 7.0)
        self.assertEqual(C["ref"]["config"], "configs/branches/speed6_speedmaxnew.yaml")
        robust = self.K.load_cfg(REPO / "fine_tune/robustmaxnew.yaml")
        for k in ("fall_cap", "fresh_cap", "torque_max", "audit_pass_drop_max", "speed_33_tol", "selfcol_ratio"):
            self.assertEqual(C["limits"][k], robust["limits"][k], f"robustness bound {k} must match step 17")
        seeds = {robust["fresh"]["seed0_base"], *robust["final"]["seed0"]}
        self.assertTrue(seeds.isdisjoint({C["fresh"]["seed0_base"], *C["final"]["seed0"]}))
        self.assertNotEqual(C["hub"]["root"], robust["hub"]["root"])
        self.assertNotEqual(C["run_prefix"], robust["run_prefix"])

    def test_speed_first_ranking(self):
        sc = {"fast": {"F_speed": 5.0, "R": -3.0}, "fast_safe": {"F_speed": 4.5, "R": 2.0},
              "slow_safe": {"F_speed": 1.0, "R": 20.0}}
        self.assertEqual(self.rm.rank_members(list(sc), sc, eps_S=1.0), ["fast_safe", "fast", "slow_safe"])

    def test_env_scales_and_knee_wall(self):
        C = {"mode": "speedmaxnew", "ref": {"config": "configs/branches/speed6_speedmaxnew.yaml",
                                            "scales": {"G1": 1.4, "G3": 0.8}}}
        ins = {"scales": {"G1": 1.25, "G5": 1.2, "G6": 0.6}, "env": {"freeze_forces": True}}
        self.assertEqual(self.W.env_scales(ins, C), {"G1": 1.75, "G2": 1.0, "G3": 0.8, "G4": 1.0, "G5": 1.2})
        with tempfile.TemporaryDirectory() as t:
            import yaml
            P = yaml.safe_load(open(self.W.segment_config(ins, Path(t) / "p.yaml", C)))
        self.assertEqual(P["fine_tune"]["mode"], "robustmaxnew")   # the env's G1..G5 map
        self.assertAlmostEqual(P["speed6"]["knee_wall"]["weight"], 0.6)
        self.assertEqual(P["speed6"]["thigh_legs"]["weight"], 1.5)
        self.assertEqual(P["speed6"]["thigh_drive"]["weight"], 0.0)

    def test_decide_prefers_speed_among_passers(self):
        sys.path.insert(0, str(REPO / "tests"))
        from test_robustmaxnew import _make_metrics
        ref = _make_metrics()
        C = self.K.load_cfg(REPO / "fine_tune_speed/speedmaxnew.yaml")
        arc = {"REF": {"id": "REF", "parent": None, "scales": {}, "iters": 0, "seed": None, "parent_ok": True,
                       "metrics": ref, "ref_metrics": None}}
        for i, (mid, v) in enumerate((("m0", (5.95, 5.50)), ("m1", (6.05, 5.70)), ("m2", (5.90, 5.45)))):
            arc[f"r01/{mid}"] = {"id": f"r01/{mid}", "parent": "REF", "scales": {}, "iters": 500, "seed": i,
                                 "parent_ok": True, "metrics": _make_metrics(v34=v), "ref_metrics": None}
        d = self.D.decide({"round": 1, "seed": 43, "ref": ref, "limits": C["limits"], "archive": arc, "rules": [],
                           "iters": 500, "members": {m: f"r01/{m}" for m in ("m0", "m1", "m2")}, "margin": 2.0})
        self.assertEqual(d["best"], "r01/m1")
        self.assertEqual(d["version"], "speedmaxnew")

    def test_prepare_ref_drops_old_g5(self):
        spec = importlib.util.spec_from_file_location("prep", REPO / "fine_tune_speed/prepare_ref.py")
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        with tempfile.TemporaryDirectory() as t:
            ft = Path(t) / "logs" / "speed6" / "17_finetune"
            (ft / "selected").mkdir(parents=True)
            (ft / "selected" / "model_300.pt").write_bytes(b"x")
            json.dump({"winner": "r02_m1", "segments": [{"scales": {"G1": 1.4, "G5": 1.25}}]}, open(ft / "lineage.json", "w"))
            P.REPO = Path(t)
            f = P.ref_fields(ft)
        self.assertEqual(f["scales"], {"G1": 1.4})
        self.assertEqual(f["iter"], 300)
        import yaml
        C = yaml.safe_load(P.rewrite((REPO / "fine_tune_speed/speedmaxnew.yaml").read_text(), f))
        self.assertEqual(C["ref"]["scales"], {"G1": 1.4})
        self.assertEqual(C["ref"]["sha256"], f["sha256"])

    def test_patch_applies_to_the_current_tree(self):
        r = subprocess.run(["git", "apply", "--check", "-p1", "fine_tune_speed/patches/01_thigh_legs_knee_wall.patch"],
                           cwd=REPO, capture_output=True, text=True)
        applied = "\nclass knee_wall:" in (REPO / "xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py").read_text()
        self.assertTrue(r.returncode == 0 or applied, r.stderr)


if __name__ == "__main__":
    unittest.main()
