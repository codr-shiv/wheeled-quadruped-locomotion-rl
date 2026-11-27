"""RR 12.5: scripted cheat policies earn less than honest driving (all 44 terms, hand-built state sequences on
the fake env; v_roll from curriculum_cfg). Run: OMP_NUM_THREADS=1 python -m unittest tests.test_rew_cheats"""

import math
import unittest

import torch

from _rew_fake import WHEEL_R, FakeEnv, patched_cg_state, reward_rate, term_values
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

NONE, D1, D2, ALL = (0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 1, 1)
FL, FRONT, REAR = (1, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 1)
V = C.V_ROLL


def trot(k, period=20, a=D1, b=D2, up=6):
    """Air pattern at step k: pair a up for ``up`` steps, down, pair b up, down (period in steps)."""
    ph = k % period
    if ph < up:
        return a
    if period // 2 <= ph < period // 2 + up:
        return b
    return NONE


def roll(env, v):
    env.state["v_yaw"][:, 0] = v
    env.robot.joint_vel[:, [3, 7, 11, 15]] = v / WHEEL_R


def mean_rate(cmd, setup, steps=150, tile="flat", **kw):
    """Mean reward per second over ``steps`` control steps; ``setup(env, k)`` writes the state of step k."""
    with patched_cg_state():
        env = FakeEnv(cmd=cmd, tile=tile, **kw)
        tot = 0.0
        for k in range(steps):
            env.step()
            setup(env, k)
            tot += reward_rate(env).item()
        return tot / steps, env


class Cheats(unittest.TestCase):
    def check(self, cmd, honest, cheat, margin=0.05, **kw):
        h, _ = mean_rate(cmd, honest, **kw)
        c, _ = mean_rate(cmd, cheat, **kw)
        self.assertGreater(h, c + margin, f"honest {h:.2f} vs cheat {c:.2f}")
        return h, c

    def test_standing_under_forward_command(self):
        for vc in (1.0, 2.5, V + 2.0):
            self.check((vc, 0, 0), lambda e, k, vc=vc: (roll(e, vc), e.set_air(trot(k) if vc > V else NONE)),
                       lambda e, k: roll(e, 0.0))

    def test_creeping_at_zero_command(self):
        """Training log, iteration 1,695: with the standing gate tied to |v| < 0.2, a robot whose pose was off
        default escaped stance_hold by creeping at 0.5 m/s, and the policy learned that creep. Standing still
        must beat creeping at every posture error."""
        for dq in (0.0, 0.2, 0.4):
            def off(e, dq=dq):
                legs = [1, 2, 5, 6, 9, 10, 13, 14]
                e.robot.joint_pos[:, legs] = e.robot.default_joint_pos[:, legs] + dq
            self.check((0.0, 0, 0), lambda e, k: (off(e), roll(e, 0.0)), lambda e, k: (off(e), roll(e, 0.5)))

    def test_stamping_in_place(self):
        def stamp(e, k):
            roll(e, 0.0)
            e.set_air(trot(k))
            e.robot.joint_vel[:, [1, 2, 5, 6, 9, 10, 13, 14]] = 6.0 * math.sin(k * 0.6)
        self.check((1.0, 0, 0), lambda e, k: roll(e, 1.0), stamp)
        # next to a kerb (the obstacle part of leg_need is on): stamping still earns no diagonal_gait pay
        def kerb(e):
            e.scene["foot_terrain_patch"].data.heights[:, 0, :3] = WHEEL_R - 0.10
        _, env = mean_rate((1.0, 0, 0), lambda e, k: (kerb(e), stamp(e, k)), tile="kerbs")
        with patched_cg_state():
            self.assertEqual(term_values(env)["diagonal_gait"].item(), 0.0)
        self.check((1.0, 0, 0), lambda e, k: (kerb(e), roll(e, 1.0)), lambda e, k: (kerb(e), stamp(e, k)), tile="kerbs")

    def test_hopping_on_all_four(self):
        self.check((1.0, 0, 0), lambda e, k: roll(e, 1.0),
                   lambda e, k: (roll(e, 1.0), e.set_air(ALL if k % 10 < 3 else NONE)))
        self.check((V + 2.0, 0, 0), lambda e, k: (roll(e, V + 2.0), e.set_air(trot(k))),
                   lambda e, k: (roll(e, V + 2.0), e.set_air(ALL if k % 10 < 3 else NONE)))

    def test_single_leg_step(self):
        self.check((1.0, 0, 0), lambda e, k: roll(e, 1.0),
                   lambda e, k: (roll(e, 1.0), e.set_air(FL if k % 30 < 10 else NONE)))

    def test_limping_on_one_diagonal(self):
        vc = V + 2.0
        self.check((vc, 0, 0), lambda e, k: (roll(e, vc), e.set_air(trot(k))),
                   lambda e, k: (roll(e, vc), e.set_air(trot(k, a=D1, b=D1))))

    def test_bound(self):
        vc = V + 2.0
        self.check((vc, 0, 0), lambda e, k: (roll(e, vc), e.set_air(trot(k))),
                   lambda e, k: (roll(e, vc), e.set_air(trot(k, a=FRONT, b=REAR))))

    def test_crouch(self):
        def crouch(e, k):
            roll(e, 1.0)
            s = e.state
            s["h"][:] = s["h0"] - 0.10
            s["knee_h"][:] = torch.tensor([0.15, 0.15, 0.19, 0.19])
            e.robot.joint_pos[:, [1, 5, 9, 13]] = e.robot.default_joint_pos[:, [1, 5, 9, 13]] + 0.4
            e.robot.joint_pos[:, [2, 6, 10, 14]] = e.robot.default_joint_pos[:, [2, 6, 10, 14]] - 0.6
        self.check((1.0, 0, 0), lambda e, k: roll(e, 1.0), crouch)

    def test_lean_without_turning(self):
        q = quat_from_euler_xyz(torch.tensor([0.2]), torch.zeros(1), torch.zeros(1))
        g = quat_apply_inverse(q, torch.tensor([[0.0, 0.0, -1.0]]))

        def lean(e, k):
            roll(e, 2.0)
            e.robot.projected_gravity_b[:] = g
        h, c = self.check((2.0, 0, 0), lambda e, k: roll(e, 2.0), lean)
        self.assertAlmostEqual(h - c, 2.5 * math.sin(0.2) ** 2, delta=1e-3)   # the flat_orientation charge (weak, RR 8.1 Watch)

    def test_spread_hips(self):
        def spread(e, k):
            roll(e, 1.0)
            e.robot.joint_pos[:, [0, 8]] = 0.3
            e.robot.joint_pos[:, [4, 12]] = -0.3
        self.check((1.0, 0, 0), lambda e, k: roll(e, 1.0), spread)

    def test_tuck_wheels(self):
        def tuck(e, k):
            roll(e, 1.0)
            e.state["c_w"][:, :2, 0] = 0.15          # front wheels behind the trunk's front edge
            e.state["c_w"][:, 2:, 0] = e.state["t_w"][:, 2:, 0] + 0.10   # rear wheels ahead of their hips
        self.check((1.0, 0, 0), lambda e, k: roll(e, 1.0), tuck)


if __name__ == "__main__":
    unittest.main()
