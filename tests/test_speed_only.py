"""CPU test of the run 19 speed-only task config.

    PYTHONPATH=. python -m unittest tests.test_speed_only -v
"""

from __future__ import annotations

import unittest

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.speed_only_env_cfg import (
    KEEP_REWARDS,
    WHEEL_FRICTION,
    dhav1w_speed_only_env_cfg,
)


class SpeedOnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = dhav1w_speed_only_env_cfg()

    def test_rewards_are_the_whitelist(self):
        self.assertEqual(set(self.cfg.rewards), set(KEEP_REWARDS))
        self.assertEqual(self.cfg.rewards["speed_beyond_rolling"].weight, 5.0)

    def test_no_randomisation(self):
        ev = self.cfg.events
        self.assertEqual(ev["foot_friction"].params["ranges"], (WHEEL_FRICTION, WHEEL_FRICTION))
        self.assertAlmostEqual(ev["base_inertia"].params["alpha_range"][0], 0.0)
        self.assertAlmostEqual(ev["base_inertia"].params["alpha_range"][1], 0.0)
        self.assertEqual(ev["encoder_bias"].params["bias_range"], (0.0, 0.0))
        self.assertEqual(ev["push_impulse"].params["force_range"], (0.0, 0.0))

    def test_flat_plane_and_straight_targets(self):
        self.assertEqual(self.cfg.scene.terrain.terrain_type, "plane")
        self.assertNotIn("terrain_levels", self.cfg.curriculum)
        tw = self.cfg.commands["twist"]
        self.assertEqual(tw.twofold.speed_only_vx, (6.5, 7.5))
        self.assertEqual(tw.twofold.leash_frac, 0.0)
        self.assertEqual((tw.rel_standing_envs, tw.rel_lowspeed_envs, tw.rel_probe_envs), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
