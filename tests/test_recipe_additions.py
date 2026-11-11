"""CPU tests (no simulator) for the single-command recipe additions: the
contiguous ground-rise/fall terrain, the raised terrain-toughness gate, the
thigh-load torque-reserve reward, and the COM-corner stress lane.

    PYTHONPATH=. python -m unittest tests.test_recipe_additions -v
"""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
    dhav1w_highspeed_twofold_skate_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import (
    SkateCfg,
    TwoFoldCurriculumCfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as dr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.terrains import HfDropTerrainCfg


class TerrainGateTest(unittest.TestCase):
    def test_gate_max_terrain_row_raised(self):
        self.assertEqual(TwoFoldCurriculumCfg().gate_max_terrain_row, 14)

    def test_ground_shift_excluded_from_gate_evidence(self):
        self.assertIn("ground_shift", TwoFoldCurriculumCfg().gate_exclude_terrains)
        # The pre-existing exclusions must still be there too.
        self.assertIn("drop", TwoFoldCurriculumCfg().gate_exclude_terrains)
        self.assertIn("obstacles", TwoFoldCurriculumCfg().gate_exclude_terrains)


class GroundShiftTerrainTest(unittest.TestCase):
    def setUp(self):
        self.sub_terrains = (
            dhav1w_highspeed_twofold_skate_env_cfg()
            .scene.terrain.terrain_generator.sub_terrains
        )

    def test_registered_and_is_contiguous_not_stepped(self):
        self.assertIn("ground_shift", self.sub_terrains)
        self.assertIsInstance(self.sub_terrains["ground_shift"], HfDropTerrainCfg)

    def test_height_within_ps_envelope(self):
        term = self.sub_terrains["ground_shift"]
        # PS: "obstacles to ~10 cm" -- the new contiguous rise/fall stays inside it.
        self.assertLessEqual(term.drop_height, 0.10)
        self.assertGreater(term.min_drop, 0.0)

    def test_ramps_height_with_difficulty(self):
        import mujoco
        import numpy as np

        term = self.sub_terrains["ground_shift"]
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        rng = np.random.default_rng(0)
        out_easy = term.function(0.0, spec, rng)
        out_hard = term.function(1.0, spec, rng)
        # origin z is the plateau height h, which must ramp min_drop -> drop_height.
        self.assertAlmostEqual(float(out_easy.origin[2]), term.min_drop, places=6)
        self.assertAlmostEqual(float(out_hard.origin[2]), term.drop_height, places=6)

    def test_proportions_still_sum_to_one(self):
        total = sum(t.proportion for t in self.sub_terrains.values())
        self.assertAlmostEqual(total, 1.0, places=6)


class ThighTorqueReserveTest(unittest.TestCase):
    def test_default_on_with_sane_weight(self):
        sk = SkateCfg()
        self.assertTrue(sk.thigh_torque_reserve)
        self.assertLess(sk.w_thigh_torque_reserve, 0.0)
        self.assertGreater(sk.thigh_torque_u0, 0.0)
        self.assertLess(sk.thigh_torque_u0, 1.0)

    def test_registered_scoped_to_thigh_only(self):
        R = dhav1w_highspeed_twofold_skate_env_cfg().rewards
        self.assertIn("thigh_torque_reserve", R)
        term = R["thigh_torque_reserve"]
        self.assertIs(term.func, xr.torque_reserve)
        self.assertEqual(term.params["asset_cfg"].joint_names, (".*_thigh_joint",))
        # Not the hip (shares the actuator) and not the calf/wheel.
        self.assertNotIn(".*_hip_joint", term.params["asset_cfg"].joint_names)
        self.assertNotIn(".*_calf_joint", term.params["asset_cfg"].joint_names)


class ComCornerFracTest(unittest.TestCase):
    def test_default_fraction_and_wiring(self):
        sk = SkateCfg()
        self.assertGreater(sk.com_corner_frac, 0.0)
        self.assertLessEqual(sk.com_corner_frac, 1.0)
        ev = dhav1w_highspeed_twofold_skate_env_cfg().events.get("base_inertia")
        self.assertIsNotNone(ev)
        self.assertEqual(ev.params["corner_frac"], sk.com_corner_frac)

    def test_corner_sampling_splits_and_pins_magnitude(self):
        """pseudo_inertia_with_zero_frac: of the non-zero envs, corner_frac are
        pinned at the four (sign_x, sign_y) corners at the CURRENT t1/t2/t3
        upper bound, with mass (alpha) left randomized -- not a new DR event,
        just verifying the split/pin arithmetic against a mocked pseudo_inertia.
        """
        calls = []

        def fake_pseudo_inertia(env, env_ids, **kw):
            calls.append((env_ids.clone(), kw))

        env_ids = torch.arange(1000)
        alpha_range = (-0.05, 0.1)
        t1_range = (-0.07, 0.07)
        t2_range = (-0.07, 0.07)
        t3_range = (-0.03, 0.14)
        with mock.patch.object(dr, "pseudo_inertia", side_effect=fake_pseudo_inertia):
            dr.pseudo_inertia_with_zero_frac(
                env=mock.Mock(num_envs=1000, device="cpu"),
                env_ids=env_ids,
                alpha_range=alpha_range,
                t1_range=t1_range,
                t2_range=t2_range,
                t3_range=t3_range,
                zero_frac=0.1,
                corner_frac=0.2,
            )
        # zero call + up to 4 corner-quarter calls + payload call. Classify each
        # call by its own kwargs (not by tensor identity/equality, which is
        # ambiguous for env_ids of differing shapes).
        total_ids = sum(c[0].numel() for c in calls)
        self.assertEqual(total_ids, 1000)
        zero_calls, corner_calls, payload_calls = [], [], []
        for ids, kw in calls:
            if kw["t1_range"] == (0.0, 0.0):
                zero_calls.append((ids, kw))
            elif kw["t1_range"][0] == kw["t1_range"][1]:
                corner_calls.append((ids, kw))
            else:
                payload_calls.append((ids, kw))
        self.assertEqual(sum(c[0].numel() for c in zero_calls), 100)
        # (1000 - 100) * 0.2 = 180 corner envs, split across up to 4 quarters.
        self.assertEqual(sum(c[0].numel() for c in corner_calls), 180)
        for _, kw in corner_calls:
            self.assertEqual(abs(kw["t1_range"][0]), t1_range[1])
            self.assertEqual(abs(kw["t2_range"][0]), t2_range[1])
            self.assertEqual(kw["t3_range"], (t3_range[1], t3_range[1]))
            self.assertEqual(kw["alpha_range"], alpha_range)  # mass still randomized
        # The remaining (1000 - 100 - 180) envs are the ordinary uniform-box draw.
        self.assertEqual(sum(c[0].numel() for c in payload_calls), 720)
        for _, kw in payload_calls:
            self.assertEqual(kw["t1_range"], t1_range)
            self.assertEqual(kw["t2_range"], t2_range)
            self.assertEqual(kw["t3_range"], t3_range)

    def test_zero_corner_frac_is_the_old_behaviour(self):
        calls = []

        def fake_pseudo_inertia(env, env_ids, **kw):
            calls.append((env_ids.clone(), kw))

        with mock.patch.object(dr, "pseudo_inertia", side_effect=fake_pseudo_inertia):
            dr.pseudo_inertia_with_zero_frac(
                env=mock.Mock(num_envs=100, device="cpu"),
                env_ids=torch.arange(100),
                alpha_range=(0.0, 0.1),
                t1_range=(-0.07, 0.07),
                t2_range=(-0.07, 0.07),
                t3_range=(-0.03, 0.14),
                zero_frac=0.1,
                corner_frac=0.0,
            )
        self.assertEqual(len(calls), 2)  # zero + payload, no corner call at all


if __name__ == "__main__":
    unittest.main()
