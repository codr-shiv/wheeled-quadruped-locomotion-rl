"""CPU tests for the world-frame velocity rewards and the yaw gate (no simulator).

    PYTHONPATH=. python -m unittest tests.test_world_frame -v
"""

from __future__ import annotations

import math
import unittest

import torch

from tests.test_skate_rewards import make_env
from xterra_loco.mjlab.tasks.velocity.mdp import world_frame_rewards as wfr


def env_with(cmd, vel_w, heading=0.0, n=1):
    env = make_env(n=n)
    env.cmd[:] = torch.tensor(cmd, dtype=torch.float32)
    d = env.scene["robot"].data
    d.root_link_lin_vel_w[:, :2] = torch.tensor(vel_w, dtype=torch.float32)
    d.heading_w[:] = heading
    d.root_link_ang_vel_b = torch.zeros(n, 3)
    return env


def step(env, heading=None, vel_w=None):
    """Advance one environment step (the heading reference integrates the yaw command)."""
    env.common_step_counter += 1
    env.episode_length_buf += 1
    d = env.scene["robot"].data
    if heading is not None:
        d.heading_w[:] = heading
    if vel_w is not None:
        d.root_link_lin_vel_w[:, :2] = torch.tensor(vel_w, dtype=torch.float32)


class DriftPenaltyTest(unittest.TestCase):
    """gait_v2: drift is charged whatever the forward shortfall is."""

    def test_cross_track_velocity_ignores_forward_shortfall(self):
        on_speed = wfr.world_cross_track_vel_penalty(env_with([7.0, 0.0, 0.0], [7.0, 0.3]), "twist").item()
        slow = wfr.world_cross_track_vel_penalty(env_with([7.0, 0.0, 0.0], [2.7, 0.3]), "twist").item()
        self.assertGreater(slow, 0.05)
        self.assertAlmostEqual(slow, on_speed, places=6)
        # The vector kernel barely notices the same drift while the robot is slow.
        a = wfr.track_lin_vel_world_exp(env_with([7.0, 0.0, 0.0], [2.7, 0.0]), "twist").item()
        b = wfr.track_lin_vel_world_exp(env_with([7.0, 0.0, 0.0], [2.7, 0.3]), "twist").item()
        self.assertLess(abs(a - b), 0.01)
        self.assertEqual(wfr.world_cross_track_vel_penalty(env_with([7.0, 0.0, 0.0], [5.0, 0.02]), "twist").item(), 0.0)
        self.assertEqual(wfr.world_cross_track_vel_penalty(env_with([0.0, 0.0, 0.0], [0.0, 0.5]), "twist").item(), 0.0)

    def test_heading_and_position_on_the_held_line(self):
        env = env_with([7.0, 0.0, 0.0], [2.7, 0.0], n=3)
        env.term.hh_true = torch.tensor([0.0, 0.08, -0.8])
        env.term.hh_cross = torch.tensor([0.0, 1.0, -5.0])
        env.term.hh_active = torch.tensor([True, True, True])
        h = wfr.world_heading_error_penalty(env, "twist")
        self.assertEqual(h[0].item(), 0.0)
        self.assertAlmostEqual(h[1].item(), 0.04 / 0.76, places=5)
        self.assertAlmostEqual(h[2].item(), 1.0, places=5)
        y = wfr.world_cross_track_pos_penalty(env, "twist")
        self.assertEqual(y.tolist(), [0.0, 0.5, 1.0])
        env.term.hh_active = torch.tensor([False, False, False])  # a commanded turn: off
        self.assertEqual(wfr.world_heading_error_penalty(env, "twist").abs().max().item(), 0.0)
        self.assertEqual(wfr.world_cross_track_pos_penalty(env, "twist").abs().max().item(), 0.0)


class WorldErrorTest(unittest.TestCase):
    def test_on_line_is_zero(self):
        env = env_with([5.0, 0.0, 0.0], [5.0, 0.0])
        e, cmd_w = wfr.world_velocity_error(env, "twist")
        self.assertTrue(torch.allclose(e, torch.zeros(1, 2), atol=1e-6))
        self.assertTrue(torch.allclose(cmd_w, torch.tensor([[5.0, 0.0]])))
        self.assertAlmostEqual(wfr.track_lin_vel_world_exp(env, "twist").item(), 1.0, places=5)
        self.assertAlmostEqual(wfr.track_lin_vel_world_lin(env, "twist").item(), 1.0, places=5)

    def test_heading_drift_costs_reward(self):
        # Segment starts facing +x; the robot then turns 5 deg and runs 7 m/s along its new
        # heading: the body frame matches the command, the world frame does not.
        env = env_with([7.0, 0.0, 0.0], [7.0, 0.0])
        wfr.world_velocity_error(env, "twist")  # anchors the reference at heading 0
        th = math.radians(5.0)
        step(env, heading=th, vel_w=[7.0 * math.cos(th), 7.0 * math.sin(th)])
        e, _ = wfr.world_velocity_error(env, "twist")
        self.assertAlmostEqual(torch.linalg.vector_norm(e).item(), 2 * 7.0 * math.sin(th / 2), places=4)
        self.assertLess(wfr.track_lin_vel_world_exp(env, "twist").item(), 0.97)
        self.assertLess(wfr.track_lin_vel_world_lin(env, "twist").item(), 0.95)

    def test_sideways_error_is_part_of_the_vector(self):
        env = env_with([3.0, 0.0, 0.0], [3.0, 0.4])
        e, _ = wfr.world_velocity_error(env, "twist")
        self.assertTrue(torch.allclose(e, torch.tensor([[0.0, 0.4]]), atol=1e-6))

    def test_commanded_turn_is_free(self):
        # Yaw command 0.5 rad/s: after 10 steps the reference has turned 0.1 rad with the robot.
        env = env_with([4.0, 0.0, 0.5], [4.0, 0.0])
        wfr.world_velocity_error(env, "twist")
        th = 0.5 * env.step_dt * 10
        for i in range(1, 11):
            a = 0.5 * env.step_dt * i
            step(env, heading=a, vel_w=[4.0 * math.cos(a), 4.0 * math.sin(a)])
            wfr.world_velocity_error(env, "twist")
        e, cmd_w = wfr.world_velocity_error(env, "twist")
        self.assertLess(torch.linalg.vector_norm(e).item(), 1e-4)
        self.assertAlmostEqual(math.atan2(cmd_w[0, 1].item(), cmd_w[0, 0].item()), th, places=4)

    def test_cached_once_per_step(self):
        env = env_with([2.0, 0.0, 0.0], [2.0, 0.0])
        e1, _ = wfr.world_velocity_error(env, "twist")
        env.scene["robot"].data.root_link_lin_vel_w[:, 0] = 0.0
        e2, _ = wfr.world_velocity_error(env, "twist")
        self.assertTrue(torch.equal(e1, e2))  # same step: same tensor
        step(env)
        e3, _ = wfr.world_velocity_error(env, "twist")
        self.assertAlmostEqual(e3[0, 0].item(), -2.0, places=5)

    def test_kernel_width_grows_with_command(self):
        # Same 0.5 m/s error: tighter at 2 m/s (std 0.5) than at 7 m/s (std 1.75).
        slow = env_with([2.0, 0.0, 0.0], [1.5, 0.0])
        fast = env_with([7.0, 0.0, 0.0], [6.5, 0.0])
        self.assertLess(wfr.track_lin_vel_world_exp(slow, "twist").item(),
                        wfr.track_lin_vel_world_exp(fast, "twist").item())


class YawGateTest(unittest.TestCase):
    def test_gate_values(self):
        # 7 m/s: lo = 0.3 + 1.75 = 2.05, hi = 0.6 + 3.5 = 4.1
        self.assertAlmostEqual(wfr.yaw_gate(env_with([7.0, 0, 0], [5.9, 0.0]), "twist").item(), 1.0)
        mid = env_with([7.0, 0, 0], [7.0 - 3.075, 0.0])
        self.assertAlmostEqual(wfr.yaw_gate(mid, "twist").item(), 0.5, places=4)
        self.assertAlmostEqual(wfr.yaw_gate(env_with([7.0, 0, 0], [2.0, 0.0]), "twist").item(), 0.0)

    def test_gated_yaw_rewards(self):
        env = env_with([7.0, 0.0, 0.0], [7.0, 0.0])
        self.assertAlmostEqual(wfr.track_ang_vel_z_exp_gated(env, "twist", k=0.4, std_min=0.3, std_max=0.8).item(), 1.0)
        self.assertAlmostEqual(wfr.track_ang_vel_z_lin_gated(env, "twist", scale=1.0).item(), 1.0)
        off = env_with([7.0, 0.0, 0.0], [1.0, 0.0])  # |e| = 6 > hi
        self.assertEqual(wfr.track_ang_vel_z_exp_gated(off, "twist").item(), 0.0)
        self.assertEqual(wfr.track_ang_vel_z_lin_gated(off, "twist", scale=1.0).item(), 0.0)


class ConfigTest(unittest.TestCase):
    def test_gait_task_terms(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_env_cfg import dhav1w_gait_env_cfg

        R = dhav1w_gait_env_cfg().rewards
        self.assertNotIn("track_lin_vel_x", R)
        self.assertNotIn("track_lin_vel_y", R)
        self.assertEqual(R["track_lin_vel_world"].weight, GAIT.drift.w_world_exp)  # 1.0 + 1.5 of the old kernels
        self.assertIs(R["track_lin_vel_world"].func, wfr.track_lin_vel_world_exp)
        self.assertIs(R["track_lin_vel_world_lin"].func, wfr.track_lin_vel_world_lin)
        self.assertIs(R["track_ang_vel_z"].func, wfr.track_ang_vel_z_exp_gated)
        self.assertIs(R["track_ang_vel_z_lin"].func, wfr.track_ang_vel_z_lin_gated)
        gate = R["track_ang_vel_z"].params["gate"]
        self.assertEqual((gate["lo_abs"], gate["lo_rel"], gate["hi_abs"], gate["hi_rel"]), (0.3, 0.25, 0.6, 0.5))


if __name__ == "__main__":
    unittest.main()
