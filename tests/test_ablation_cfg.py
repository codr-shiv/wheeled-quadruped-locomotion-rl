"""CPU tests for the one-change test settings.

    PYTHONPATH=. python -m unittest tests.test_ablation_cfg -v
"""

from __future__ import annotations

import copy
import unittest

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import SKATE, ABLATIONS, apply_ablation


def cfg(name):
    sk = copy.deepcopy(SKATE)
    apply_ablation(sk, name)
    return sk


class AblationTest(unittest.TestCase):
    def test_control_is_the_10100_settings(self):
        c = cfg("control")
        self.assertEqual((c.w_heading_hold, c.w_straight_bias, c.step_segment_frac, c.stop_segment_frac), (-2.5, 1.5, 0.0, 0.0))
        self.assertEqual((c.soft_ground, c.grass_drag, c.payload_min_kg, c.gyro_noise, c.stick_noise), (False, False, -1.0, 0.2, 0.0))
        self.assertEqual((c.stand_still_scale, c.speed_ref_target_ramp, c.w_stopping_speed), (3.0, None, 0.0))
        self.assertFalse(c.heading_keep_straight)

    def test_each_group_changes_only_its_own_settings(self):
        base = cfg("control")
        touched = {
            "heading": {"w_heading_hold", "heading_hold_ramp", "w_straight_bias", "straight_bias_tau_s",
                        "straight_bias_sigma_wz", "straight_bias_ramp", "straight_bias_speed_gate", "heading_keep_straight"},
            "commands": {"step_segment_frac", "stop_segment_frac", "w_stopping_speed"},
            "grass": {"soft_ground", "grass_drag"},
            "payload": {"payload_min_kg", "payload_zero_frac"},
            "noise": {"gyro_noise", "stick_noise"},
            "stand": {"stand_still_scale"},
            "target": {"speed_ref_target_ramp"},
        }
        for name, keys in touched.items():
            c = cfg(name)
            changed = {k for k in vars(base) if getattr(c, k) != getattr(base, k)}
            self.assertEqual(changed, keys, name)

    def test_names(self):
        self.assertEqual(len(ABLATIONS), 8)
        with self.assertRaises(ValueError):
            apply_ablation(copy.deepcopy(SKATE), "nope")


if __name__ == "__main__":
    unittest.main()
