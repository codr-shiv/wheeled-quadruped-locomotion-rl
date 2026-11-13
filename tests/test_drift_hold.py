"""DriftHold: the local drift controller wrapper (xterra_loco/mjlab/rl/heading_hold.py)."""

import math
import unittest

import torch
from torch import nn

from xterra_loco.mjlab.rl.heading_hold import DriftHold, GyroBias, HeadingObs

F, NJ = 6, 16


class Echo(nn.Module):
    """Returns its input, so a test can read what the wrapper fed the actor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def frame_obs(vx=2.0, wz=0.0, gyro_z=0.0, wheel=20.0, b=1, hist=None):
    """(b, 360) observation with every frame equal unless ``hist`` gives older gyro values."""
    x = torch.zeros(b, 60 * F)
    x[:, 0:3 * F:3] = vx
    x[:, 2:3 * F:3] = wz
    x[:, 3 * F + 2:6 * F:3] = gyro_z * 0.25
    x[:, 6 * F + 2:9 * F:3] = -1.0  # gravity straight down
    jv0 = (9 + NJ) * F
    for leg in range(4):
        x[:, jv0 + 4 * leg + 3:jv0 + NJ * F:NJ] = wheel * 0.05
    if hist is not None:  # break the back-filled look so the state is not reset
        x[:, 3 * F] = hist
    return x


class DriftHoldTest(unittest.TestCase):
    def test_equals_heading_obs_with_features_off(self):
        torch.manual_seed(0)
        a, b = DriftHold(Echo()), HeadingObs(Echo())
        for k in range(30):
            x = frame_obs(gyro_z=0.05 * math.sin(k / 3), hist=0.01 * k)
            self.assertTrue(torch.equal(a(x), b(x)))

    def test_pid_turns_against_heading_error_and_respects_lateral_limit(self):
        h = DriftHold(Echo(), ki=0.5, kp=1.0, lat_accel=1.0, limit=0.3)
        for k in range(50):  # robot turning left at 0.2 rad/s with no turn commanded
            y = h(frame_obs(vx=7.0, gyro_z=0.2, wheel=60.0, hist=0.001 * (k + 1)))
        self.assertGreater(float(h.psi[0]), 0.0)
        wz_seen = float(y[0, 3 * F - 1])  # newest command frame, yaw
        self.assertLess(wz_seen, 0.0)  # steers right
        self.assertGreaterEqual(wz_seen, -1.0 / (60.0 * 0.086) - 1e-6)  # 1 m/s^2 at 5.2 m/s

    def test_line_following_targets_back_to_the_line(self):
        h = DriftHold(Echo(), los_lookahead=10.0, los_max=0.035)
        for k in range(40):  # left turn builds a positive (left) offset
            h(frame_obs(gyro_z=0.1, hist=0.001 * (k + 1)))
        self.assertGreater(float(h.side[0]), 0.0)
        psi_ref = float(h.psi[0] - h.err[0])
        self.assertLess(psi_ref, 0.0)  # aim right, back towards the line
        self.assertGreaterEqual(psi_ref, -0.035 - 1e-6)

    def test_bias_learned_while_standing_and_removed_when_moving(self):
        bias = 0.01  # rad/s
        h = GyroBias(DriftHold(Echo(), bias_tau=0.5), bias)
        for k in range(150):  # 3 s standing still
            h(frame_obs(vx=0.0, wheel=0.0, hist=0.001 * (k + 1)))
        self.assertAlmostEqual(float(h.policy.bias[0]), bias, delta=1e-4)
        for k in range(100):  # 2 s driving straight, no true rotation
            h(frame_obs(vx=2.0, hist=0.001 * (k + 1)))
        self.assertLess(abs(float(h.policy.psi[0])), 1e-3)

    def test_standing_turn_seen_by_wheels_is_not_learned_as_bias(self):
        h = DriftHold(Echo(), bias_tau=0.5)
        turn = 0.01  # rad/s, real rotation while standing: gyro and wheels both see it
        dw = turn * 0.40 / 0.086  # right-minus-left wheel speed that makes this turn
        for k in range(150):
            x = frame_obs(vx=0.0, gyro_z=turn, wheel=1.8, hist=0.001 * (k + 1))
            jv0 = (9 + NJ) * F
            for leg, sign in ((0, -1), (1, 1), (2, -1), (3, 1)):  # FL, FR, RL, RR
                x[:, jv0 + 4 * leg + 3:jv0 + NJ * F:NJ] = (1.8 + sign * dw / 2) * 0.05
            h(x)
        self.assertLess(abs(float(h.bias[0])), 1e-4)

    def test_no_calibration_while_legs_move(self):
        h = GyroBias(DriftHold(Echo(), bias_tau=0.5), 0.01)
        for k in range(150):
            x = frame_obs(vx=0.0, wheel=0.0, hist=0.001 * (k + 1))
            x[:, (9 + NJ) * F + (F - 1) * NJ + 1] = 0.5 * 0.05  # FL thigh moving at 0.5 rad/s
            h(x)
        self.assertEqual(float(h.policy.bias[0]), 0.0)

    def test_without_calibration_bias_adds_up(self):
        h = GyroBias(DriftHold(Echo()), 0.01)
        for k in range(100):
            h(frame_obs(vx=2.0, hist=0.001 * (k + 1)))
        self.assertAlmostEqual(float(h.policy.psi[0]), 0.01 * 2.0, delta=1e-3)

    def test_forward_command_saturated(self):
        y = DriftHold(Echo(), vx_max=5.0)(frame_obs(vx=7.0))
        self.assertTrue(torch.all(y[:, 0:3 * F:3] == 5.0))
        y = DriftHold(Echo(), vx_max=5.0)(frame_obs(vx=-2.0))
        self.assertTrue(torch.all(y[:, 0:3 * F:3] == -2.0))

    def test_scripts_and_resets(self):
        net = nn.Sequential(nn.Linear(60 * F, 16))
        ts = torch.jit.script(GyroBias(DriftHold(net, ki=0.5, los_lookahead=10.0, bias_tau=0.5), 0.01))
        x = frame_obs()
        self.assertEqual(tuple(ts(x).shape), (1, 16))
        ts.reset()


if __name__ == "__main__":
    unittest.main()


class ExpandHistoryTest(unittest.TestCase):
    def test_same_output_after_expansion(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from expand_history import expand_columns
        from xterra_loco.mjlab.tasks.velocity.mdp.symmetry import TERM_WIDTHS

        torch.manual_seed(0)
        w = torch.randn(8, 60 * 6)
        w2 = expand_columns(w, 6, 10, TERM_WIDTHS)
        self.assertEqual(tuple(w2.shape), (8, 600))
        x6 = torch.randn(60 * 6)
        x10, off6, off10 = torch.randn(60 * 10), 0, 0  # older frames random: zero weights ignore them
        for width in TERM_WIDTHS:
            x10[off10 + 4 * width:off10 + 10 * width] = x6[off6:off6 + 6 * width]
            off6, off10 = off6 + 6 * width, off10 + 10 * width
        self.assertTrue(torch.allclose(w @ x6, w2 @ x10, atol=1e-5))

    def test_second_moment_padding_is_not_zero(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from expand_history import expand_columns
        from xterra_loco.mjlab.tasks.velocity.mdp.symmetry import TERM_WIDTHS

        v = torch.rand(8, 60 * 6) * 1e-6 + 1e-7
        v2 = expand_columns(v, 6, 15, TERM_WIDTHS, fill="mean")
        new_cmd = v2[:, :3 * 9]  # the nine new command frames
        self.assertTrue(torch.allclose(new_cmd, v[:, :18].mean(dim=1, keepdim=True).expand_as(new_cmd)))
        self.assertGreater(float(v2.min()), 0.0)


class RampTest(unittest.TestCase):
    def test_rise_is_ramped_from_wheel_speed_and_fall_is_immediate(self):
        h = DriftHold(Echo(), ax_max=2.0)
        y = h(frame_obs(vx=7.0, wheel=0.0))  # fresh history, robot standing
        self.assertAlmostEqual(float(y[0, 3 * F - 3]), 0.04, places=5)  # one 0.02 s step at 2 m/s^2
        self.assertTrue(torch.allclose(y[0, 0:3 * F:3], torch.full((F,), 0.04)))
        for k in range(49):
            y = h(frame_obs(vx=7.0, wheel=0.0, hist=0.001 * (k + 1)))
        self.assertAlmostEqual(float(y[0, 3 * F - 3]), 2.0, places=4)  # 1 s later
        self.assertAlmostEqual(float(y[0, 3 * F - 6]), 1.96, places=4)  # older frame one step behind
        y = h(frame_obs(vx=0.0, wheel=0.0, hist=0.2))
        self.assertEqual(float(y[0, 3 * F - 3]), 0.0)  # stop passes at once

    def test_scripts_with_ramp(self):
        net = nn.Sequential(nn.Linear(60 * F, 16))
        ts = torch.jit.script(DriftHold(net, ax_max=3.0, vx_max=6.0, bias_tau=0.5))
        self.assertEqual(tuple(ts(frame_obs()).shape), (1, 16))
        ts.reset()


class YawClampTest(unittest.TestCase):
    def test_yaw_command_clamped_both_ways(self):
        y = DriftHold(Echo(), wz_max=0.75)(frame_obs(vx=1.0, wz=2.0))
        self.assertTrue(torch.allclose(y[0, 2:3 * F:3], torch.full((F,), 0.75)))
        y = DriftHold(Echo(), wz_max=0.75)(frame_obs(vx=1.0, wz=-2.0))
        self.assertTrue(torch.allclose(y[0, 2:3 * F:3], torch.full((F,), -0.75)))
        y = DriftHold(Echo(), wz_max=0.75)(frame_obs(vx=1.0, wz=0.5))
        self.assertTrue(torch.allclose(y[0, 2:3 * F:3], torch.full((F,), 0.5)))
