"""CPU tests for the heading hold wrapper (xterra_loco/mjlab/rl/heading_hold.py).

    PYTHONPATH=. python -m unittest tests.test_heading_hold -v
"""

import unittest

import torch
from torch import nn

from xterra_loco.mjlab.rl.heading_hold import HeadingHold

F = 6
WZ = list(range(2, 18, 3))          # yaw-rate command slot in each of the 6 frames


class Echo(nn.Module):
    """Returns the 18 command inputs, so a test can read the commands the actor saw."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :18]


def obs(vx=7.0, wz=0.0, gyro_z=0.0, gyro=None, grav=(0.0, 0.0, -1.0), b=1, vary=True):
    x = torch.zeros(b, 360)
    x[:, 0:18:3] = vx
    x[:, 2:18:3] = wz
    g = gyro if gyro is not None else (0.0, 0.0, gyro_z)
    for k in range(F):
        x[:, 18 + 3 * k:21 + 3 * k] = torch.tensor(g) * 0.25
        x[:, 36 + 3 * k:39 + 3 * k] = torch.tensor(grav)
    if vary:                         # a live history differs between frames
        x[:, 54:60] = torch.arange(6.0)
        x[:, 18] += 1e-4
    return x


class HeadingHoldTest(unittest.TestCase):
    def test_scripts_and_keeps_shape(self):
        ts = torch.jit.script(HeadingHold(Echo()))
        out = ts(obs())
        self.assertEqual(tuple(out.shape), (1, 18))
        ts.reset()
        self.assertEqual(tuple(ts(torch.zeros(1, 360)).shape), (1, 18))

    def test_no_rotation_no_correction(self):
        hh = HeadingHold(Echo())
        for _ in range(50):
            out = hh(obs(gyro_z=0.0))
        self.assertTrue(torch.allclose(out[0, WZ], torch.zeros(6), atol=1e-6))

    def test_turning_right_commands_left(self):
        hh = HeadingHold(Echo())
        for _ in range(100):
            out = hh(obs(gyro_z=-0.05))   # drifting clockwise (negative yaw)
        self.assertGreater(float(out[0, 17]), 0.05)
        self.assertLessEqual(float(out[0, 17]), 0.3 + 1e-6)

    def test_driver_turn_passes_through_and_resets(self):
        hh = HeadingHold(Echo())
        for _ in range(100):
            hh(obs(gyro_z=-0.05))
        out = hh(obs(wz=0.4, gyro_z=0.4))
        self.assertAlmostEqual(float(out[0, 17]), 0.4, places=6)
        self.assertEqual(float(hh.psi[0]), 0.0)

    def test_standing_is_untouched(self):
        hh = HeadingHold(Echo())
        for _ in range(50):
            out = hh(obs(vx=0.0, gyro_z=-0.05))
        self.assertTrue(torch.allclose(out[0, WZ], torch.zeros(6), atol=1e-6))

    def test_backfilled_history_resets(self):
        hh = HeadingHold(Echo())
        for _ in range(100):
            hh(obs(gyro_z=-0.05))
        self.assertNotEqual(float(hh.psi[0]), 0.0)
        hh(obs(gyro_z=0.0, vary=False) * 1.0)   # all frames identical: a new episode
        self.assertAlmostEqual(float(hh.psi[0]), 0.0, places=6)

    def test_exact_heading_rate_with_pitch(self):
        # Pure pitch rate with the body pitched 20 deg: no heading change.
        th = torch.deg2rad(torch.tensor(20.0))
        hh = HeadingHold(Echo())
        for _ in range(100):
            hh(obs(gyro=(0.0, 0.5, 0.0), grav=(float(torch.sin(th)), 0.0, float(-torch.cos(th)))))
        self.assertAlmostEqual(float(hh.psi[0]), 0.0, places=5)

    def test_batch_rows_are_independent(self):
        hh = HeadingHold(Echo())
        x = torch.cat([obs(gyro_z=-0.05), obs(gyro_z=0.05), obs(gyro_z=0.0)])
        for _ in range(100):
            out = hh(x)
        self.assertGreater(float(out[0, 17]), 0.0)
        self.assertLess(float(out[1, 17]), 0.0)
        self.assertAlmostEqual(float(out[2, 17]), 0.0, places=6)


class RebuildFromConfigTest(unittest.TestCase):
    """The organisers may rebuild the actor from agent.yaml; as_jit() must then hold heading too."""

    def _model(self, **extra):
        import copy

        from tensordict import TensorDict

        from xterra_loco.mjlab.rl.window_rnn import WindowRNNModel
        dist = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 4.0)}
        return WindowRNNModel(
            TensorDict({"actor": torch.zeros(4, 360)}, batch_size=[4]), {"actor": ["actor"]}, "actor", 16,
            rnn_type="lstm", rnn_hidden_dim=16, hidden_dims=(32,), activation="elu",
            obs_normalization=False, distribution_cfg=copy.deepcopy(dist), **extra)

    def test_as_jit_wraps_when_configured(self):
        ts = torch.jit.script(self._model(heading_hold={"kp": 2.0, "ki": 0.5}).as_jit())
        self.assertTrue(hasattr(ts, "psi"))
        self.assertEqual(tuple(ts(obs()).shape), (1, 16))

    def test_as_jit_plain_by_default(self):
        self.assertFalse(isinstance(self._model().as_jit(), HeadingHold))


if __name__ == "__main__":
    unittest.main()
