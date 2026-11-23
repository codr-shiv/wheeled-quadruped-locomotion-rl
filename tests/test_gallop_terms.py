"""gallop_experiment terms (mdp/gallop_terms.py) and the CG floor clip. CPU only, no simulator."""

import types
import unittest

import torch

from xterra_loco.mjlab.rl.cg_physics import H_LO_FLOOR, CgBand
from xterra_loco.mjlab.tasks.velocity.mdp import gallop_terms as gt


class _Cmd:
    def __init__(self, c):
        self.c = torch.tensor(c, dtype=torch.float32)

    def get_command(self, name):
        return self.c


def _env(cmd, step=0, ep_len=None, B=None):
    B = B or len(cmd)
    e = types.SimpleNamespace()
    e.command_manager = _Cmd(cmd)
    e.common_step_counter = step
    e.step_dt = 0.02
    e.num_envs = B
    e.device = "cpu"
    e.episode_length_buf = torch.tensor(ep_len if ep_len is not None else [100] * B)
    return e


class CgFloorTest(unittest.TestCase):
    def test_band_lower_bound_never_below_initial(self):
        b = CgBand(h_lo=0.20)
        self.assertAlmostEqual(float(b.h_lo), H_LO_FLOOR)
        b.set_table([1.0, 2.0], [0.5, 0.5], [0.55, 0.55], h_lo=0.22)
        self.assertAlmostEqual(float(b.h_lo), H_LO_FLOOR)
        b.set_table([1.0, 2.0], [0.5, 0.5], [0.55, 0.55], h_lo=0.31)
        self.assertAlmostEqual(float(b.h_lo), 0.31, places=5)

    def test_termination_needs_consecutive_low_steps(self):
        e = _env([[0, 0, 0]] * 2)
        hs = [torch.tensor([0.24, 0.30]), torch.tensor([0.24, 0.24]), torch.tensor([0.24, 0.24])]
        gt.cgt.cg_state = lambda env: {"h": hs[env.common_step_counter]}
        try:
            outs = []
            for k in range(3):
                e.common_step_counter = k
                outs.append(gt.cg_below_floor(e, floor_m=0.28, margin_m=0.03, steps=3))
        finally:
            import importlib

            importlib.reload(gt.cgt)
            importlib.reload(gt)
        self.assertEqual(outs[1].tolist(), [False, False])
        self.assertEqual(outs[2].tolist(), [True, False])


class RampAndStandingTest(unittest.TestCase):
    def test_ramp(self):
        e = _env([[0, 0, 0]], step=1000)
        self.assertEqual(gt._ramp(e, 100), 0.0)
        e.common_step_counter = 34900 * 24  # resume restores the counter: must not jump
        self.assertAlmostEqual(gt._ramp(e, 100), 0.01)
        for k in range(49):
            e.common_step_counter += 1
            gt._ramp(e, 100)
        self.assertAlmostEqual(gt._ramp(e, 100), 0.5)
        self.assertAlmostEqual(gt._ramp(e, 0), 0.5)  # monitor reads the stored length

    def test_standing_gate(self):
        e = _env([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.5]], ep_len=[100, 100, 5, 100])
        self.assertEqual(gt._standing(e, "twist", 0.15, 0.4).tolist(), [True, False, True, False])


class _Data:
    pass


class WheelPlacementTest(unittest.TestCase):
    def _placement_env(self, wheel_x):
        """Level base at the origin; hips at +-0.2235 x; wheels at the given x (FL FR RL RR)."""
        e = _env([[0, 0, 0]] * 1, step=10 ** 6)
        e._xt_gallop_t0 = 0
        a = types.SimpleNamespace()
        a.data = _Data()
        a.data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        hips = torch.tensor([[0.2235, 0.15, 0.0], [0.2235, -0.15, 0.0], [-0.2235, 0.15, 0.0], [-0.2235, -0.15, 0.0]])
        wheels = hips.clone()
        wheels[:, 0] = torch.tensor(wheel_x)
        wheels[:, 2] = -0.35
        a.data.body_link_pos_w = torch.cat([wheels, hips]).unsqueeze(0)  # ids 0-3 wheels, 4-7 thighs
        e._xt10_wheel_ids = [0, 1, 2, 3]
        e._xt_gallop_thigh_ids = [4, 5, 6, 7]
        e.scene = {"robot": a}
        return e

    def test_default_stance_is_free(self):
        e = self._placement_env([0.2235 + 0.006, 0.2235 + 0.006, -0.2235 - 0.084, -0.2235 - 0.084])
        self.assertAlmostEqual(float(gt.wheel_fore_aft_range(e)), 0.0)
        self.assertAlmostEqual(float(gt.wheelbase_min(e)), 0.0)

    def test_front_wheels_tucked_under_cg_cost(self):
        # 34,900 at 6 m/s: front wheels 0.20 m behind the hips
        e = self._placement_env([0.2235 - 0.20, 0.2235 - 0.20, -0.2235 - 0.16, -0.2235 - 0.16])
        self.assertGreater(float(gt.wheel_fore_aft_range(e)), 7.9)  # both front wheels at the clip
        self.assertGreater(float(gt.wheelbase_min(e)), 0.0)  # 0.447 - 0.20 + 0.16 = 0.407 < 0.43
        dx = gt.wheel_hip_dx(e)
        self.assertTrue(torch.allclose(dx, torch.tensor([[-0.20, -0.20, -0.16, -0.16]]), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
