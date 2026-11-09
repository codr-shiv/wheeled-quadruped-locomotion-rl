"""CPU test that the robustness margin dial reaches the training config.

    PYTHONPATH=. python -m unittest tests.test_margin_cfg -v
"""

from __future__ import annotations

import unittest

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
    dhav1w_highspeed_twofold_skate_env_cfg as build,
    payload_alpha,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import RobustMarginCfg, WIDE_MARGIN


class MarginTest(unittest.TestCase):
    def test_wide_margin_exceeds_problem_statement(self):
        m = WIDE_MARGIN
        self.assertGreater(m.payload_max_kg, 10.0)
        self.assertGreater(m.com_xy_max, 0.07)
        self.assertGreater(m.com_z_max, 0.14)
        self.assertGreater(m.push_force_max, 250.0)
        self.assertGreater(m.obstacle_height_max, 0.10)

    def test_dial_reaches_the_config(self):
        m = RobustMarginCfg(payload_max_kg=13.0, com_xy_max=0.11, com_z_max=0.2, push_force_max=320.0,
                            obstacle_height_max=0.13, friction_min=0.2, friction_max=1.3)
        c = build(margin=m)
        tf = c.commands["twist"].twofold
        self.assertEqual(tf.com_xy_range[1], 0.11)
        self.assertEqual(tf.com_z_max_range[1], 0.2)
        self.assertEqual(tf.push_force_hi_range[1], 320.0)
        self.assertEqual(tf.friction_lo_range[1], 0.2)
        self.assertEqual(tf.friction_hi_range[1], 1.3)
        self.assertAlmostEqual(c.events["base_inertia"].params["alpha_range"][1], payload_alpha(13.0))
        self.assertEqual(c.scene.terrain.terrain_generator.sub_terrains["obstacles"].obstacle_height_range[1], 0.13)


if __name__ == "__main__":
    unittest.main()
