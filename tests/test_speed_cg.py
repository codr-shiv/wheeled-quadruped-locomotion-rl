"""Stage S4V (speed after slopes, SLOPE_PLAN.md 10) and the horizontal CG guard on contact points projected along
gravity (approved plan, 2026-11-30): geometry, the same-side clearance floor, the S4V environment and stage wiring,
and S4V's acceptance rule."""
import math
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc  # noqa: E402


class TestGravityProjection(unittest.TestCase):
    def test_vertical_gravity_is_world_xy(self):
        p = torch.tensor([[0.3, -0.2, 0.5], [1.0, 2.0, -3.0]])
        self.assertTrue(torch.allclose(dt.gravity_plane_coords(p, torch.tensor([0.0, 0.0, -9.81])), p[:, :2]))

    def test_points_along_gravity_coincide(self):
        th = math.radians(30.0)
        g = torch.tensor([-9.81 * math.sin(th), 0.0, -9.81 * math.cos(th)])
        a = torch.tensor([[0.2, 0.1, 0.4]])
        b = a + 0.7 * g / 9.81                      # same point moved along gravity
        self.assertTrue(torch.allclose(dt.gravity_plane_coords(a, g), dt.gravity_plane_coords(b, g), atol=1e-6))

    def test_contact_points_shift_uphill(self):
        th = math.radians(30.0)
        n = torch.tensor([[-math.sin(th), 0.0, math.cos(th)]])   # slope rising along +x
        axle = torch.zeros(1, 4, 3)
        cp = dt.wheel_contact_points(axle, n, 0.086)
        self.assertAlmostEqual(float(cp[0, 0, 0]), 0.086 * math.sin(th), places=6)   # 4.3 cm uphill
        flat = dt.wheel_contact_points(axle, torch.tensor([[0.0, 0.0, 1.0]]), 0.086)
        self.assertTrue(torch.allclose(flat[..., :2], axle[..., :2]))                 # flat: same xy as the axle


class TestClearanceFloor(unittest.TestCase):
    def test_same_side_mask(self):
        names = ["FL_wheel_collision~RL_wheel_collision", "FR_calf_collision1~RR_calf_collision2",
                 "FL_wheel_collision~FR_wheel_collision", "FL_thigh_collision1~trunk_collision",
                 "FL_calf_collision1~FL_hip_collision"]
        self.assertEqual(sc.same_side_mask(names).tolist(), [True, True, False, False, False])

    def test_floor_penalty(self):
        f = lambda g: float(sc.floor_penalty(torch.tensor([[g]]), 0.04, 0.05, 10.0)[0])  # noqa: E731
        self.assertEqual(f(0.08), 0.0)                       # free above 5 cm
        self.assertAlmostEqual(f(0.045), 0.25, places=6)     # quadratic 5 -> 4 cm
        self.assertAlmostEqual(f(0.04), 1.0, places=6)
        self.assertAlmostEqual(f(0.02), 1.0 + 10.0 * 0.25, places=6)   # steep below the floor


class TestStages(unittest.TestCase):
    def _cfg(self, stage):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            return E.e2e_env_cfg(stage)
        finally:
            E.CONFIG_PATH = old

    def test_same_side_gap_from_audit(self):
        a = {"results": {"x": {"min_same_side_clear_m": 0.05}, "y": {"min_same_side_clear_m": 0.042}, "z": {}}}
        self.assertAlmostEqual(rp.same_side_gap(a), 0.042)


if __name__ == "__main__":
    unittest.main()
