"""XT_REWARD_SCALES group multipliers for the run-B reward search (docs/FINE_TUNING_RUNBOOK.md).

Run from the repo root with XT_REWARD_SCALES and XT_RIDE_WEIGHT unset:
    python -m unittest tests/test_reward_scales.py
"""
import json
import os
import tempfile
import unittest

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dec

# Run B's 34 weights (docs/FINE_TUNING_RUNBOOK.md section 2.3). A change here means the doc is stale.
RUN_B_WEIGHTS = {
    "stumble_reflex": 2.0, "track_lin_vel_x_exp": 2.0, "track_lin_vel_y_exp": 2.0, "track_ang_vel_z_exp": 3.0,
    "lin_vel_z_l2": -2.0, "ang_vel_xy_l2": -0.05, "flat_orientation_l2": -2.0, "upward": 1.0,
    "base_height": -100.0, "joint_torques_l2": -2.5e-5, "joint_acc_l2": -2.5e-7, "joint_acc_wheel_l2": -2.5e-9,
    "joint_pos_limits": -5.0, "joint_power": -2e-5, "soft_torque_limit": -5.0, "stand_still": -2.0,
    "joint_pos_penalty": -1.0, "joint_deviation_hip": -0.1, "joint_mirror": -0.05, "action_rate_l2": -0.01,
    "smoothness_legs": -0.01, "undesired_contacts": -1.0, "contact_forces": -1.5e-4, "feet_air_time_step": 1.0,
    "feet_air_time_variance": -1.0, "self_clearance": -1.0, "nose_down_rate": -0.4, "cg_circle": -1.0,
    "cg_rate": -1.0, "cg_outside": -10.0, "diagonal_pair_gait": 1.2, "stroke_headroom": 0.7,
    "track_lin_vel_x_progress": 2.0, "ride_attitude_rate": -2.462,
}


class RewardScalesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert "XT_RIDE_WEIGHT" not in os.environ, "unset XT_RIDE_WEIGHT before running this test"
        os.environ.pop("XT_REWARD_SCALES", None)
        cls.base = dec.dhav1w_deploy_ride_env_cfg().rewards

    def test_run_b_weights_and_order(self):
        self.assertEqual(list(self.base)[0], "stumble_reflex")
        self.assertEqual({k: v.weight for k, v in self.base.items()}, RUN_B_WEIGHTS)

    def test_partition_covers_every_term_once(self):
        grouped = [n for g in dec.REWARD_GROUPS.values() for n in g]
        everything = grouped + list(dec.REWARD_ANCHOR) + list(dec.REWARD_FIXED)
        self.assertEqual(len(everything), len(set(everything)))
        self.assertEqual(sorted(everything), sorted(self.base))

    def test_each_group_scales_only_its_terms(self):
        for group, members in dec.REWARD_GROUPS.items():
            for factor in (0.5, 2.0):
                out = dec.apply_reward_scales(self.base, {group: factor})
                self.assertEqual(list(out), list(self.base))
                for name, term in self.base.items():
                    want = term.weight * (factor if name in members else 1.0)
                    self.assertEqual(out[name].weight, want, (group, factor, name))
                    self.assertIs(out[name].func, term.func)
                    self.assertEqual(out[name].params, term.params)
        self.assertEqual(self.base["stumble_reflex"].weight, 2.0)  # the input dict is not modified

    def test_empty_scales_are_identity(self):
        out = dec.apply_reward_scales(self.base, {})
        self.assertEqual({k: v.weight for k, v in out.items()}, RUN_B_WEIGHTS)

    def test_bad_scales_raise(self):
        for bad in ({"G9": 2.0}, {"G1": 0.0}, {"G1": -1.0}, {"G1": float("nan")}, {"joint_power": 0.5}):
            with self.assertRaises((ValueError, KeyError)):
                dec.apply_reward_scales(self.base, bad)

    def test_env_var_reaches_the_task_config(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"G3": 2.0}, f)
        os.environ["XT_REWARD_SCALES"] = f.name
        try:
            rewards = dec.dhav1w_deploy_ride_env_cfg().rewards
        finally:
            os.environ.pop("XT_REWARD_SCALES", None)
            os.unlink(f.name)
        self.assertEqual(list(rewards)[0], "stumble_reflex")
        self.assertEqual(rewards["stumble_reflex"].weight, 4.0)
        self.assertEqual(rewards["stroke_headroom"].weight, 1.4)
        self.assertEqual(rewards["track_lin_vel_x_exp"].weight, 2.0)
        self.assertEqual(rewards["base_height"].weight, -100.0)


if __name__ == "__main__":
    unittest.main()
