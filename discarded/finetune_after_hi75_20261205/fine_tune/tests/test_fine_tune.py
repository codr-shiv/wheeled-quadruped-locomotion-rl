"""Fine-tune stage S4F (docs/handover/e2e_live/FINE_TUNE_STAGE.md): config-driven reward-group scales on S4V's env,
the partition check, the stage wiring and its acceptance rule (ft_accepts)."""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E  # noqa: E402


def build(stage, scales=None):
    P = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
    if scales:
        P["fine_tune"]["scales"].update(scales)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(P, f)
    old = E.CONFIG_PATH
    try:
        E.CONFIG_PATH = Path(f.name)
        return E.e2e_env_cfg(stage)
    finally:
        E.CONFIG_PATH = old


class TestRewardScales(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P = rp.load_cfg()
        cls.F = cls.P["fine_tune"]
        cls.v = build("S4V").rewards

    def test_identity_at_ones(self):
        f = build("S4F").rewards
        self.assertEqual(list(f), list(self.v))
        self.assertEqual({k: t.weight for k, t in f.items()}, {k: t.weight for k, t in self.v.items()})

    def test_every_term_in_exactly_one_group(self):
        part = E.reward_partition(self.F)
        self.assertEqual(sorted(n for n in self.v if n not in part), [])

    def test_each_group_scales_only_its_terms(self):
        for g in self.F["groups"]:
            for f in (0.5, 2.0):
                out = build("S4F", {g: f}).rewards
                self.assertEqual(list(out), list(self.v))
                for n, t in self.v.items():
                    want = t.weight * (f if n in self.F["groups"][g] else 1.0)
                    self.assertAlmostEqual(out[n].weight, want, places=12, msg=(g, f, n))
                    self.assertEqual(out[n].params, t.params)

    def test_cg_guard_is_scaled(self):   # compat 2.1: G1 must reach cg_circle / cg_rate (set by the builder)
        out = build("S4F", {"G1": 2.0}).rewards
        self.assertAlmostEqual(out["cg_circle"].weight, 2 * self.v["cg_circle"].weight)
        self.assertAlmostEqual(out["cg_rate"].weight, 2 * self.v["cg_rate"].weight)
        self.assertEqual(out["cg_outside"].weight, self.v["cg_outside"].weight)            # fixed
        self.assertEqual(out["track_lin_vel_x_wide"].weight, self.v["track_lin_vel_x_wide"].weight)   # anchor

    def test_bad_config_raises(self):
        F = copy.deepcopy(self.F)
        for bad in ({"G9": 2.0}, {"G1": 0.0}, {"G1": -1.0}, {"G1": float("nan")}):
            with self.assertRaises((ValueError, KeyError)):
                E.apply_reward_scales(self.v, {**F, "scales": bad})
        F2 = copy.deepcopy(self.F); F2["groups"]["G2"].append("cg_circle")
        with self.assertRaises(ValueError):
            E.reward_partition(F2)
        F3 = copy.deepcopy(self.F); F3["fixed"] = [n for n in F3["fixed"] if n != "fall_penalty"]
        with self.assertRaises(KeyError):
            E.apply_reward_scales(self.v, F3)

    def test_scales_env_var_is_scrubbed(self):
        self.assertIn("XT_REWARD_SCALES", rp.LEGACY_ENV)


class TestIdentityWithS4V(unittest.TestCase):
    """S4F at scales 1.0 builds exactly S4V's environment (adopt_check method: dump and diff), so the fine-tune starts
    from the same task its warm start was trained in. Uses the frozen S4V run's params/env.yaml when present."""

    def test_env_yaml_matches_frozen_s4v(self):
        import os
        params = REPO / "logs/pipeline/S4V/selected/params/env.yaml"
        if not params.exists():
            self.skipTest("S4V not frozen yet")
        from dataclasses import asdict
        from mjlab.utils.os import dump_yaml
        env = {k: v for k, v in os.environ.items()}
        try:
            os.environ["XT_E2E_CAP"] = str(rp.load_cfg()["speed"]["cap"])
            cfg = build("S4F")
        finally:
            os.environ.clear(); os.environ.update(env)
        cfg.seed = 42
        with tempfile.TemporaryDirectory() as d:
            mine = Path(d) / "env.yaml"
            dump_yaml(mine, asdict(cfg))
            ign = ("num_envs:", "run_name:", "max_iterations:", "seed:")
            a = [ln for ln in params.read_text().splitlines() if not ln.strip().startswith(ign)]
            b = [ln for ln in mine.read_text().splitlines() if not ln.strip().startswith(ign)]
            import difflib
            diff = [ln for ln in difflib.unified_diff(a, b, lineterm="", n=0) if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
        self.assertEqual(diff[:20], [])


class TestStage(unittest.TestCase):
    def test_wiring(self):
        P = rp.load_cfg()
        names = [s["name"] for s in P["stages"]]
        self.assertEqual(names[-1], "S4F")
        spec = rp.stage_spec(P, "S4F")
        self.assertEqual((spec["warm"], spec["accept_vs"], spec.get("hold")), ("S4V", "S4V", True))
        for k in ("slope_stages", "gate_last"):
            self.assertIn("S4F", P["gates"][k])
        st = {"stages": {"S1": {"cap": 4.19}, "S4V": {"selected": "/x/S4V/model_1999.pt"}}}
        e = rp.stage_env(P, st, "S4F", check=False)
        self.assertEqual(e["XT_ANCHOR_CKPT"], "/x/S4V/model_1999.pt")
        self.assertEqual(float(e["XT_E2E_CAP"]), float(P["speed"]["cap"]))
        self.assertEqual(sum(int(s["iterations"]) for s in P["stages"]), int(P["total_iterations"]))

    def test_accepts(self):
        P = rp.load_cfg()
        ref = {"sel_falls": 10, "sel_runs": 288, "slope_falls": 0, "audit_pass": 280, "ww_events": 10}
        ok = {"sel_falls": 12, "sel_runs": 288, "slope_falls": 1, "audit_pass": 279, "ww_events": 11,
              "audit_self_contact": 0, "audit_falls": 0}
        self.assertTrue(rp.ft_accepts(P, ref, ok, 5.3, 5.25)[0])
        for bad, top in (({"sel_falls": 40}, 5.3), ({"slope_falls": 3}, 5.3), ({"ww_events": 40}, 5.3),
                         ({}, 5.1), ({"audit_pass": 270}, 5.3), ({"audit_self_contact": 1}, 5.3)):
            self.assertFalse(rp.ft_accepts(P, ref, {**ok, **bad}, 5.3, top)[0], bad)


if __name__ == "__main__":
    unittest.main()
