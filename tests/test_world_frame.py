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
    def test_world_task_terms(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_skate_env_cfg, dhav1w_highspeed_twofold_skate_world_env_cfg)
        base = dhav1w_highspeed_twofold_skate_env_cfg().rewards
        R = dhav1w_highspeed_twofold_skate_world_env_cfg().rewards
        self.assertNotIn("track_lin_vel_x", R)
        self.assertNotIn("track_lin_vel_y", R)
        self.assertAlmostEqual(R["track_lin_vel_world"].weight,
                               base["track_lin_vel_x"].weight + base["track_lin_vel_y"].weight)
        self.assertIs(R["track_lin_vel_world"].func, wfr.track_lin_vel_world_exp)
        self.assertIs(R["track_lin_vel_world_lin"].func, wfr.track_lin_vel_world_lin)
        self.assertIs(R["track_ang_vel_z"].func, wfr.track_ang_vel_z_exp_gated)
        self.assertIs(R["track_ang_vel_z_lin"].func, wfr.track_ang_vel_z_lin_gated)
        self.assertEqual(R["track_ang_vel_z"].weight, base["track_ang_vel_z"].weight)
        # Everything else is the skate task unchanged.
        changed = {"track_lin_vel_x", "track_lin_vel_y", "track_lin_vel_world", "track_lin_vel_world_lin",
                   "track_ang_vel_z", "track_ang_vel_z_lin"}
        for name in set(base) | set(R):
            if name in changed:
                continue
            self.assertIs(R[name].func, base[name].func, name)
            self.assertEqual(R[name].weight, base[name].weight, name)
        # The original skate task is untouched by the world-frame task.
        self.assertIn("track_lin_vel_x", base)


if __name__ == "__main__":
    unittest.main()
