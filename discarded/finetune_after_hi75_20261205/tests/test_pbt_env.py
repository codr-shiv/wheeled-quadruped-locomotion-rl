"""PBT task E2E-PBT (fine_tune/PBT_PORT_PLAN.md G.2, H.1): S4V's environment with the config's fine_tune.scales."""
import os
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


class TestPbtEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._env = {k: os.environ.get(k) for k in ("XT_E2E_CAP", "XT_E2E_CARRIED")}
        os.environ["XT_E2E_CAP"] = "6.5"
        os.environ["XT_E2E_CARRIED"] = str(REPO / "logs/pipeline/S4V/carried_ranges.json")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        cls.E = E
        cls.old = E.CONFIG_PATH
        E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
        cls.s4v = E.e2e_env_cfg("S4V")
        cls.base = E.pbt_env_cfg()

    @classmethod
    def tearDownClass(cls):
        cls.E.CONFIG_PATH = cls.old
        for k, v in cls._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def with_scales(self, scales):
        P = yaml.safe_load(open(REPO / "configs/pipeline.yaml"))
        P["fine_tune"] = {"scales": scales}
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(P, f, sort_keys=False)
        try:
            self.E.CONFIG_PATH = Path(f.name)
            return self.E.pbt_env_cfg()
        finally:
            self.E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            os.unlink(f.name)

    def test_pipeline_config_has_no_fine_tune_block(self):   # the PBT segments own fine_tune.scales
        self.assertNotIn("fine_tune", yaml.safe_load(open(REPO / "configs/pipeline.yaml")))

    def test_37_terms_partition(self):
        E = self.E
        names = list(self.base.rewards)
        self.assertEqual(len(names), 37)
        buckets = [n for g in E.REWARD_GROUPS.values() for n in g] + list(E.REWARD_ANCHOR) + list(E.REWARD_FIXED)
        self.assertEqual(len(buckets), len(set(buckets)), "a term is in two buckets")
        self.assertEqual(sorted(buckets), sorted(names), "every reward term in exactly one bucket")
        self.assertIn("track_lin_vel_x_wide", E.REWARD_ANCHOR)   # user 2026-12-01: kept exactly like S4V
        self.assertIn("stand_hold", E.REWARD_ANCHOR)             # user 2026-12-01: never scaled

    def test_identity_at_one(self):   # scales {} = S4V's env: same terms, order, weights, params
        self.assertEqual(list(self.base.rewards), list(self.s4v.rewards))
        for n, t in self.base.rewards.items():
            self.assertEqual(t.weight, self.s4v.rewards[n].weight, n)
            self.assertEqual(t.params, self.s4v.rewards[n].params, n)
        self.assertEqual(self.with_scales({"G1": 1.0, "G2": 1.0, "G3": 1.0, "G4": 1.0}).rewards.keys(),
                         self.s4v.rewards.keys())

    def test_each_group_alone(self):
        E = self.E
        for g, terms in E.REWARD_GROUPS.items():
            for f in (0.5, 2.0):
                cfg = self.with_scales({g: f})
                self.assertEqual(list(cfg.rewards), list(self.s4v.rewards))
                for n, t in cfg.rewards.items():
                    want = self.s4v.rewards[n].weight * (f if n in terms else 1.0)
                    self.assertAlmostEqual(t.weight, want, msg=f"{g} x{f}: {n}")

    def test_g3_example_and_tracking_unchanged(self):   # source H.1
        cfg = self.with_scales({"G3": 2.0})
        self.assertEqual(cfg.rewards["stumble_reflex"].weight, 4.0)
        for n in self.E.REWARD_ANCHOR + self.E.REWARD_FIXED:
            self.assertEqual(cfg.rewards[n].weight, self.s4v.rewards[n].weight, n)

    def test_fall_penalty(self):
        self.assertAlmostEqual(self.base.rewards["fall_penalty"].weight * 0.02, -250.0)

    def test_bad_scales_raise(self):
        E = self.E
        for bad in ({"G9": 2.0}, {"G1": 0.0}, {"G1": -1.0}, {"G1": float("nan")}):
            with self.assertRaises(ValueError):
                E.apply_reward_scales(self.s4v.rewards, bad)
        r = dict(self.s4v.rewards)
        r.pop("upward")
        with self.assertRaises(KeyError):
            E.apply_reward_scales(r, {"G1": 2.0})


if __name__ == "__main__":
    unittest.main()
