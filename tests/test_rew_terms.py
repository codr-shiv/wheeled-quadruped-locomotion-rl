"""Term formulas against hand calculations, bank sign, tip margins from all four wheels, penalty cap (D19),
joint selections (legs vs wheels). Run: OMP_NUM_THREADS=1 python -m unittest tests.test_rew_terms"""

import math
import unittest

import torch

from _rew_fake import FakeEnv, patched_cg_state, term_values
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz
from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cgs
from xterra_loco.mjlab.tasks.velocity.mdp import gates as G
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import reward_weights as RW

T = lambda *x: torch.tensor(x, dtype=torch.float32)  # noqa: E731


class HandCalculations(unittest.TestCase):
    def assertClose(self, a, b, tol=1e-4):
        a = a.tolist() if isinstance(a, torch.Tensor) else a
        b = b if isinstance(b, list) else [b]
        a = a if isinstance(a, list) else [a]
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, delta=tol)

    def test_tracking(self):
        self.assertClose(R.track_x_value(T(1.0, 2.0, 0.0), T(2.0, 2.0, 0.0)), [math.exp(-4.0), 1.0, 1.0])
        p = RW.PARAMS["low_speed_linear"]
        cmd = T([5.0, 0, 0], [5.0, 0, 0], [5.0, 0, 0], [0.0, 0, 1.0])
        v = T([4.0, 0], [0.0, 0], [1.0, 0], [0.0, 0])
        ref = T([5.0, 0], [5.0, 0], [5.0, 0], [0.0, 0])
        self.assertClose(R.low_speed_linear_value(v, ref, cmd, p), [0.75 / 3 + 0.25 * 0.8, 0.0, 0.05, 0.0])
        self.assertClose(R.speed_beyond_rolling_value(T(4.0, 4.0), T(5.0, 3.1), T(1.0, 1.0), T(1.0, 1.0), 3.0),
                         [0.5, 0.0])
        self.assertClose(R.track_y_value(T(0.0), T(0.3)), [math.exp(-6.25)])   # sigma 0.12
        self.assertClose(R.track_wz_lin_value(T(0.5, 0.0), T(1.0, 0.1)),   # RR 2.4 v2.6: 0.75 narrow + 0.25 wide
                         [0.75 * (1 - 0.5 / 0.6) + 0.25 * (1 - 0.5 / 1.5), 0.75 * (1 - 0.1 / 0.3) + 0.25 * (1 - 0.1 / 0.3)])
        self.assertClose(G.progress_factor(T([0.0, 0.0], [2.5, 0.0], [0.0, 0.0]), T([5.0, 0.0], [5.0, 0.0], [0.3, 0.0])),
                         [0.3, 0.65, 1.0])
        self.assertClose(G.omega_star(T(0.1, 1.0)), [-0.05, -0.15])

    def test_cg_and_posture(self):
        p = {"above_h0": C.CG_BAND_ABOVE_H0, "below_h0": C.CG_BAND_BELOW_H0, "low_width": 0.02,
             "upper_factor": C.CG_BAND_UPPER_FACTOR}
        h0 = T(0.354, 0.354, 0.354)
        f = R.cg_height_band_value(T(0.414, 0.284, 0.354), h0, T(0.28, 0.28, 0.28), T(0.512, 0.512, 0.512),
                                   T(0.579, 0.579, 0.579), p)
        self.assertClose(f, [0.2 * (0.02 / 0.067) ** 2, 1.0, 0.0])
        self.assertClose(R.zone_penalty_value(torch.tensor([1, 2, 3, 4]), T(0.05, 0.085, 0.2, 0.3),
                                              T(0.2, 0.178, 0.178, 0.178), T(0, 0, 0.02, 0.1), T(0, 0, 0, 0.1)),
                         [0.0, 3 * 0.015 / 0.108, 6.0, 180.0])
        self.assertClose(R.zone_reward_value(T(0.0, 0.035, 0.08)), [1.5, 1.0, 0.0])
        self.assertClose(R.hip_posture_value(torch.full((1, 4), math.radians(17.0)), T(0.0)), [6.0])
        self.assertClose(R.hip_posture_value(torch.full((1, 4), math.radians(17.0)), T(1.0)), [0.0])
        self.assertClose(R.hip_limit_value(T([math.radians(25.0), 0, 0, 0])), [6.25])
        self.assertClose(R.knee_height_value(T([0.20, 0.25, 0.25, 0.25]), T([0.21, 0.21, 0.25, 0.25]), torch.ones(1, 4)),
                         [0.25])
        kf = R.knee_floor(T(0.0, 1.0, 1.0), T(0.0, 0.0, 0.5), RW.KNEE)
        self.assertClose(kf[:, 0], [0.21, 0.19, 0.17])
        self.assertClose(kf[:, 2], [0.25, 0.23, 0.21])
        self.assertClose(R.front_trunk_floor_value(T(0.222, 0.192, 0.0)), [0.0, 1.0, 9.0])

    def test_gait_and_wheels(self):
        bits = torch.tensor([0, 9, 1, 1, 3, 7, 15])
        allowed = G.in_allowed(bits)
        graced = torch.tensor([False, False, True, False, False, False, False])
        self.assertClose(R.non_diagonal_cost(bits, allowed, graced, RW.NON_DIAGONAL), [0, 0, 0, 0.5, 2, 3, 5])
        self.assertClose(R.air_dwell_value(T([0.03, 0.0, 0.0, 0.0]), T(0.0), T(1.0)), [0.125])
        self.assertClose(R.air_dwell_value(T([0.03, 0.0, 0.0, 0.0]), T(1.0), T(1.0)), [0.0])
        self.assertClose(R.air_dwell_value(T([0.03, 0.0, 0.0, 0.0]), T(1.0), T(0.0)), [0.125])   # flight: no relief
        d = T([0.40, 0.40, 0.28, 0.30, 0.45, 0.43])
        dmin = T(0.40, 0.40, 0.30, 0.30, 0.45, 0.45)
        self.assertClose(R.wheel_min_distance_value(d, dmin), [0.25 + 0.25])

    def test_energy_and_actions(self):
        tau, dq = torch.zeros(1, 16), torch.zeros(1, 16)
        tau[0, 1], dq[0, 1] = 10.0, 2.0
        f = R.cot_value(tau, dq, T(20.0), T(0.0), T(0.0))
        self.assertClose(f, [(20.0 + 0.02 * 100.0) / (20.0 * 9.81 * 0.5)])
        self.assertClose(R.cot_value(tau, dq, T(20.0), T(0.0), T(4.0)), [22.0 / (20.0 * 9.81 * 1.0)])
        self.assertClose(R.saturation_value(T([35.0]), T([38.71])), [(35 / 38.71 - 0.8) / 0.2])
        self.assertClose(R.saturation_value(T([1.0]), T([0.0])), [1.0])   # beyond the zero-torque speed
        da = torch.zeros(1, 12)
        da[0, 2] = 1.0                       # FL knee target moves 0.25 rad in one step = 12.5 rad/s
        s = T(*([0.125, 0.25, 0.25] * 4))
        w0h = 0.5 * T(*([24.3, 24.3, 12.15] * 4))
        self.assertClose(R.action_rate_value(da, T(0.0), s, w0h, 0.02, True), [1.0 + (12.5 - 6.075) ** 2 / 15.0], 1e-3)
        self.assertClose(R.action_rate_value(da, T(5.5), s, w0h, 0.02, False), [0.4])
        self.assertClose(R.tip_value(T(0.4, 0.75, 2.0)), [0.0, 0.25, 4.0])

    def test_self_collision_barrier(self):
        r = T(0.02, 0.02, 0.04)
        self.assertClose(R.self_collision_value(T([0.01, -0.01, 0.05]), r), [0.25 + 2.25 + 0.5])


class BankSign(unittest.TestCase):
    def test_left_turn_leans_left(self):
        """RR 12.5: a left turn at 3 m/s is charged less leaning left (left side down) than level or right."""
        rolls = T(-0.12, 0.0, 0.12)                  # left side down, level, left side up (positive roll)
        q = quat_from_euler_xyz(rolls, torch.zeros(3), torch.zeros(3))
        g_b = quat_apply_inverse(q, torch.tensor([[0.0, 0.0, -1.0]]).repeat(3, 1))
        self.assertGreater(g_b[2, 1].item(), 0.0 - 1.0)   # g_y = -sin(r): negative for positive roll
        self.assertAlmostEqual(g_b[2, 1].item(), -math.sin(0.12), places=5)
        f = R.flat_orientation_value(g_b, torch.full((3,), 3.0), torch.full((3,), 0.5))
        self.assertLess(f[0].item(), f[1].item())
        self.assertLess(f[1].item(), f[2].item())
        self.assertLess(R.bank_target(T(3.0), T(0.5)).item(), 0.0)
        self.assertEqual(R.bank_target(T(0.0), T(0.5)).item(), 0.0)   # pure sideways or spot turn: no lean


class TipMargins(unittest.TestCase):
    def test_grounded_diagonal_trot_stays_near_zero(self):
        c = T([[0.23, 0.2], [0.23, -0.2], [-0.31, 0.2], [-0.31, -0.2]])
        cg = T([-0.03, 0.0])
        lines = cgs.wheel_line_distances(cg, c)
        self.assertAlmostEqual(lines["left"].item(), 0.2, places=5)
        self.assertAlmostEqual(lines["right"].item(), 0.2, places=5)
        self.assertAlmostEqual(lines["front"].item(), 0.26, places=5)
        self.assertAlmostEqual(lines["rear"].item(), 0.28, places=5)
        # trot at 4 m/s with a 0.2 rad/s correction and 2 m/s^2 of acceleration: both margins pay 0
        t = cgs.tip_ratios(T(0.8), T(2.0), T(0.36), lines)
        self.assertEqual(R.tip_value(t["r_lat"]).item(), 0.0)
        self.assertEqual(R.tip_value(t["r_lon"]).item(), 0.0)
        # the CG outside a line is floored at 2 cm (no division by zero)
        far = cgs.wheel_line_distances(T([0.0, 0.5]), c)
        self.assertLess(far["left"].item(), 0.0)
        self.assertAlmostEqual(cgs.tip_ratios(T(-1.0), T(0.0), T(0.36), far)["d_out"].item(), 0.02, places=6)

    def test_zone_geometry(self):
        c = T([[0.23, 0.2], [0.23, -0.2], [-0.31, 0.2], [-0.31, -0.2]])
        p = T([0.03, 0.0], [0.12, 0.0], [0.0, 0.15], [0.5, 0.0])
        z = cgs.zone_geometry(p, c.repeat(4, 1, 1))
        self.assertEqual(z["zone"].tolist(), [1, 2, 3, 4])
        self.assertAlmostEqual(z["r_box"][1].item(), 0.178, places=5)
        self.assertAlmostEqual(z["e_box"][2].item(), 0.05, places=5)
        self.assertAlmostEqual(z["e_quad"][3].item(), 0.27, places=5)
        self.assertAlmostEqual(z["z_need"][1].item(), 0.05 / 0.108, places=4)
        self.assertEqual(z["z_need"][2].item(), 1.0)


class PenaltyCap(unittest.TestCase):
    def test_pure(self):
        vals = {"a": T(20.0, 1.0), "b": T(40.0, 1.0)}
        w = {"a": -2.0, "b": -1.0}
        sc = R.penalty_cap_scale(vals, w, 60.0)
        self.assertAlmostEqual(sc[0].item(), 0.75, places=6)
        self.assertEqual(sc[1].item(), 1.0)

    def test_on_env_sum_is_capped(self):
        with patched_cg_state():
            env = FakeEnv(B=2, cmd=(1.0, 0, 0))
            env.step()
            q = env.robot.joint_pos
            q[0, [0, 4, 8, 12]] = math.radians(30.0)          # robot 0: hips at 30 deg (hip_limit 4 x 50)
            env.state["h"][0] = 0.20                          # and a crouch far below the band
            vals = term_values(env)
            raw, scale = R.capped_penalties(env)
            tot = sum(abs(RW.WEIGHTS[k]) * vals[k] for k in R.CAPPED)
            self.assertAlmostEqual(tot[0].item(), C.PENALTY_SUM_CAP, places=3)
            self.assertLess(scale[0].item(), 1.0)
            self.assertEqual(scale[1].item(), 1.0)
            self.assertGreater(vals["cg_xy_zone_reward"][0].item(), 0.0)   # a reward: not capped
            self.assertEqual(vals["fall"][0].item(), 0.0)


class JointSelections(unittest.TestCase):
    def test_groups_and_columns(self):
        with patched_cg_state():
            env = FakeEnv()
            g = R.joint_groups(env)
            self.assertEqual(g["hip"], [0, 4, 8, 12])
            self.assertEqual(g["wheel"], [3, 7, 11, 15])
            self.assertEqual(sorted(g["legs"]), [j for j in range(16) if j % 4 != 3])
            self.assertEqual(R.action_cols(env, R.POS_ACTION_TERMS), [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14])
            self.assertEqual(R.action_cols(env, R.VEL_ACTION_TERMS), [3, 7, 11, 15])
            # by name, not by position
            env2 = FakeEnv()
            names = env2.scene["robot"].joint_names
            env2.scene["robot"].joint_names = names[::-1]
            self.assertEqual(R.joint_groups(env2)["wheel"], [12, 8, 4, 0])

    def test_terms_read_the_right_joints(self):
        with patched_cg_state():
            env = FakeEnv(cmd=(1.0, 0, 0))
            env.step()
            base = term_values(env)
            d = env.robot
            d.joint_pos[:, [3, 7, 11, 15]] = 123.0             # wheel angles grow without bound
            d.qfrc_actuator[:, [3, 7, 11, 15]] = 14.0          # wheel torque at its limit
            env.set_action(torch.tensor([0.0, 0, 0, 3.0] * 4))  # only wheel actions move
            env.step()
            v = term_values(env)
            for name in ("stance_hold", "joint_stop_proximity", "actuator_saturation", "hip_posture", "hip_limit",
                         "action_rate", "smoothness"):
                self.assertEqual(v[name].item(), base[name].item(), name)
            self.assertGreater(v["wheel_action_rate"].item(), 0.0)
            env.set_action(torch.tensor([0.5, 0.5, 0.5, 3.0] * 4))   # legs move, wheels hold
            env.step()
            v = term_values(env)
            self.assertEqual(v["wheel_action_rate"].item(), 0.0)
            self.assertGreater(v["action_rate"].item(), 0.0)
            d.joint_vel[:, [3, 7, 11, 15]] = 30.0              # spinning wheels: not leg motion
            env.cmd[:] = 0.0
            env.step()
            v = term_values(env)
            self.assertEqual(v["leg_motion_when_rolling"].item(), 0.0)
            self.assertGreater(v["no_command_motion"].item(), 40.0)   # but they count at zero command


if __name__ == "__main__":
    unittest.main()


def test_yaw_lin_has_slope_from_standstill():
    """TRAINING_LOG change 2: a robot that is not turning must still be pulled toward the command."""
    import torch
    from xterra_loco.mjlab.tasks.velocity.mdp.rewards import track_wz_lin_value
    for wc in (0.3, 0.5, 1.0, 2.0):
        t = torch.tensor([wc])
        f0 = float(track_wz_lin_value(torch.tensor([0.0]), t))
        f_half = float(track_wz_lin_value(torch.tensor([wc / 2]), t))
        f_full = float(track_wz_lin_value(torch.tensor([wc]), t))
        assert f0 > 0.0 and f0 < f_half < f_full == 1.0, (wc, f0, f_half, f_full)
