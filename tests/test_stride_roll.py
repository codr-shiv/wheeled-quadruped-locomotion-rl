"""CPU tests for the stride-roll terms, the wheel cap and the ladder (no simulator).

    PYTHONPATH=. python -m unittest tests.test_stride_roll -v
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.stride_roll_cfg import StrideRollCfg, ladder_values
from xterra_loco.mjlab.tasks.velocity.mdp import stride_terms as st
from xterra_loco.mjlab.tasks.velocity.mdp.stride_curriculum import stride_ladder

R = 0.086
B = 4
IDENT = torch.tensor([1.0, 0.0, 0.0, 0.0])


class _Robot:
    def __init__(self):
        self.data = SimpleNamespace(
            root_link_quat_w=IDENT.repeat(B, 1),
            root_link_lin_vel_w=torch.zeros(B, 3),
            root_link_lin_vel_b=torch.zeros(B, 3),
            body_link_lin_vel_w=torch.zeros(B, 4, 3),
            body_link_ang_vel_w=torch.zeros(B, 4, 3),
            joint_vel=torch.zeros(B, 4),
        )

    def find_bodies(self, names, preserve_order=False):
        return [0, 1, 2, 3], list(names)

    def find_joints(self, names, preserve_order=False):
        return [0, 1, 2, 3], list(names)


class _Sensor:
    # Deliberately NOT in leg order, to check the reordering.
    primary_names = ["RR_wheel_collision", "FL_wheel_collision", "RL_wheel_collision", "FR_wheel_collision"]

    def __init__(self):
        self.data = SimpleNamespace(found=torch.zeros(B, 4), last_air_time=torch.zeros(B, 4))
        self.first = torch.zeros(B, 4, dtype=torch.bool)

    def compute_first_contact(self, dt):
        return self.first

    def set_contacts(self, fl, fr, rl, rr):
        """Set contact flags given in LEG order (FL, FR, RL, RR) -> sensor order."""
        legs = {"FL": fl, "FR": fr, "RL": rl, "RR": rr}
        self.data.found = torch.stack([torch.as_tensor(legs[n[:2]], dtype=torch.float32).expand(B)
                                       for n in self.primary_names], dim=1)


class _Scene(dict):
    pass


def make_env(cmd_vx=0.0):
    robot, sensor = _Robot(), _Sensor()
    cmd = torch.zeros(B, 3)
    cmd[:, 0] = cmd_vx
    term = SimpleNamespace(target=cmd.clone(), settle_left=torch.zeros(B),
                           is_standing_env=torch.zeros(B, dtype=torch.bool),
                           cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(0, 0), lin_vel_y=(0, 0), ang_vel_z=(0, 0))))
    env = SimpleNamespace(
        num_envs=B, device="cpu", step_dt=0.02, common_step_counter=1,
        scene=_Scene(robot=robot, wheels_ground_contact=sensor),
        command_manager=SimpleNamespace(get_command=lambda n: cmd, get_term=lambda n: term),
        termination_manager=SimpleNamespace(terminated=torch.zeros(B, dtype=torch.bool)),
    )
    return env, robot, sensor, term, cmd


def roll(robot, v):
    """Every wheel rolls without slip at body speed v (legs fixed)."""
    robot.data.root_link_lin_vel_w[:, 0] = v
    robot.data.root_link_lin_vel_b[:, 0] = v
    robot.data.body_link_lin_vel_w[..., 0] = v
    robot.data.body_link_ang_vel_w[..., 1] = v / R
    robot.data.joint_vel[:] = v / R


class StrideTermTest(unittest.TestCase):
    def fresh(self, env):
        env.common_step_counter += 1  # invalidate the per-step cache

    def test_pure_rolling_reads_zero(self):
        env, robot, sensor, *_ = make_env(3.0)
        sensor.set_contacts(1, 1, 1, 1)
        roll(robot, 3.0)
        self.assertTrue(torch.allclose(st.leg_speed_contribution(env), torch.zeros(B), atol=1e-5))
        self.assertTrue(torch.allclose(st.stance_slip(env), torch.zeros(B), atol=1e-6))
        self.assertTrue(torch.allclose(st.stance_sweep(env), torch.zeros(B), atol=1e-6))
        # All four down: synced pairs, but not alternating.
        self.assertTrue(torch.allclose(st.diagonal_sync(env), torch.ones(B)))
        self.assertTrue(torch.allclose(st.diagonal_alternation(env), torch.zeros(B)))

    def test_stride_reads_positive(self):
        """FL+RR in stance, sweeping back at 1.5 m/s while spinning at 2.8 m/s: body 4.3 m/s."""
        env, robot, sensor, *_ = make_env(4.5)
        sensor.set_contacts(1, 0, 0, 1)
        v_body, v_wheel = 4.3, 2.8
        robot.data.root_link_lin_vel_w[:, 0] = v_body
        robot.data.root_link_lin_vel_b[:, 0] = v_body
        robot.data.body_link_lin_vel_w[..., 0] = v_wheel  # wheel centre = rim speed (no slip)
        robot.data.body_link_ang_vel_w[..., 1] = v_wheel / R
        robot.data.joint_vel[:] = v_wheel / R
        self.assertTrue(torch.allclose(st.leg_speed_contribution(env), torch.full((B,), 1.5 / 3), atol=1e-5))
        self.assertTrue(torch.allclose(st.stance_slip(env), torch.zeros(B), atol=1e-6))
        self.assertTrue(torch.allclose(st.stance_sweep(env), torch.full((B,), 1.5 / 3.5), atol=1e-5))
        self.assertTrue(torch.allclose(st.diagonal_alternation(env), torch.ones(B)))
        self.assertTrue(torch.allclose(st.diagonal_sync(env), torch.ones(B)))

    def test_skid_is_penalised(self):
        """Body faster than the wheels WITHOUT a leg sweep = slip, caught by stance_slip."""
        env, robot, sensor, *_ = make_env(4.0)
        sensor.set_contacts(1, 1, 1, 1)
        robot.data.root_link_lin_vel_b[:, 0] = 3.0
        robot.data.root_link_lin_vel_w[:, 0] = 3.0
        robot.data.body_link_lin_vel_w[..., 0] = 3.0
        robot.data.body_link_ang_vel_w[..., 1] = 2.0 / R
        robot.data.joint_vel[:] = 2.0 / R
        self.assertTrue((st.leg_speed_contribution(env) > 0.3).all())
        self.assertTrue(torch.allclose(st.stance_slip(env), torch.full((B,), 4.0), atol=1e-5))  # 4 x 1^2

    def test_alternation_cases(self):
        env, robot, sensor, *_ = make_env(4.0)
        for (fl, fr, rl, rr), want in [((0, 0, 0, 0), -1.0), ((0, 1, 1, 0), 1.0), ((1, 1, 1, 0), 0.0)]:
            self.fresh(env)
            sensor.set_contacts(fl, fr, rl, rr)
            self.assertTrue(torch.allclose(st.diagonal_alternation(env), torch.full((B,), want)))

    def test_swing_and_touchdown(self):
        env, robot, sensor, *_ = make_env(4.0)
        sensor.set_contacts(1, 0, 0, 1)
        first = torch.zeros(B, 4, dtype=torch.bool)
        first[:, 0] = True  # sensor slot 0 = RR
        sensor.first = first
        sensor.data.last_air_time[:, 0] = 0.10
        robot.data.body_link_lin_vel_w[..., 0] = 3.0
        robot.data.joint_vel[:] = 2.0 / R  # spun to 2 m/s, lands on 3 m/s
        self.assertTrue(torch.allclose(st.swing_time_band(env, 0.06, 0.14), torch.ones(B)))
        self.assertTrue(torch.allclose(st.touchdown_speed_match(env), torch.ones(B), atol=1e-5))

    def test_speed_linear(self):
        env, robot, sensor, *_ = make_env(4.0)
        roll(robot, 3.0)
        self.assertTrue(torch.allclose(st.speed_linear(env), torch.full((B,), 0.75), atol=1e-5))

    def test_gate_and_blend(self):
        env, *_rest, cmd = make_env(0.0)
        env._xt_speed_stride = {"v_lo": 1.0, "v_hi": 2.0}
        cmd[:, 0] = torch.tensor([0.5, 1.5, 2.0, 3.0])
        self.assertTrue(torch.allclose(st.gate(env), torch.tensor([0.0, 0.5, 1.0, 1.0])))
        f = st.blended(lambda env: torch.ones(B), -1.0, 0.0)
        self.assertTrue(torch.allclose(f(env), torch.tensor([-1.0, -0.5, 0.0, 0.0])))


class LadderTest(unittest.TestCase):
    def test_ladder_values(self):
        cfg = StrideRollCfg()
        v0 = ladder_values(cfg, 0)
        self.assertAlmostEqual(v0["cap_speed"], 16 * 0.086)
        self.assertAlmostEqual(v0["cmd_cap"], 16 * 0.086 + 0.8)
        v6 = ladder_values(cfg, 6)
        self.assertAlmostEqual(v6["cmd_cap"], 40 * 0.086 + 1.6)
        vf = ladder_values(cfg, 7)
        self.assertIsNone(vf["wheel_cap"])
        self.assertEqual((vf["cmd_cap"], vf["v_lo"], vf["v_hi"]), (5.5, 2.8, 3.3))

    def test_promotion_needs_speed_above_cap(self):
        cfg = StrideRollCfg(min_eval_steps=10, passes_to_promote=2, decision_interval_steps=1)
        env, robot, sensor, term, cmd = make_env(2.0)
        stride_ladder(env, torch.arange(B), cfg=cfg)  # init state at step 0
        need = env._xt_speed_stride["cap_speed"] + cfg.exceed_margin
        term.target[:, 0] = need + 0.2
        sensor.set_contacts(1, 1, 1, 1)

        def run(v, steps=10):
            roll(robot, v)
            for _ in range(steps):
                env.common_step_counter += 1
                st.leg_state(env)  # accumulates
            stride_ladder(env, torch.arange(B), cfg=cfg)

        run(need - 0.1)  # rolling at the cap: never promotes
        run(need - 0.1)
        self.assertEqual(env._xt_speed_stride["k"], 0)
        run(need + 0.1)
        run(need + 0.1)
        self.assertEqual(env._xt_speed_stride["k"], 1)
        self.assertEqual(env._xt_speed_stride["wheel_cap"], 20.0)
        self.assertAlmostEqual(term.cfg.ranges.lin_vel_x[1], ladder_values(cfg, 1)["cmd_cap"])


class WheelCapTest(unittest.TestCase):
    def test_clamp(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.wheel_cap_action import WheelCapVelocityAction

        a = WheelCapVelocityAction.__new__(WheelCapVelocityAction)
        a._env = SimpleNamespace(_xt_speed_stride={"wheel_cap": 16.0})
        a.cfg = SimpleNamespace(initial_cap=None, clip=None)
        a._raw_actions = torch.zeros(2, 1)
        a._scale, a._offset = 5.0, 0.0
        a.process_actions(torch.tensor([[8.0], [-1.0]]))  # 40 rad/s, -5 rad/s
        self.assertTrue(torch.allclose(a._processed_actions, torch.tensor([[16.0], [-5.0]])))
        a._env = SimpleNamespace(_xt_speed_stride={"wheel_cap": None})
        a.process_actions(torch.tensor([[8.0]]).expand(2, 1))
        self.assertTrue(torch.allclose(a._processed_actions, torch.full((2, 1), 40.0)))


if __name__ == "__main__":
    unittest.main()
