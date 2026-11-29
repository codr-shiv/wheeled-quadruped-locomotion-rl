"""CPU tests for the pure helpers in mdp/deploy_terms.py (no simulator)."""

import unittest

import torch

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt


class TestHeightDeadband(unittest.TestCase):
    def test_zero_inside_band(self):
        h = torch.tensor([C.STANCE_HEIGHT, 0.40, 0.49])
        self.assertTrue(torch.allclose(dt.height_deadband_value(h, C.STANCE_HEIGHT, 0.05), torch.zeros(3), atol=1e-12))

    def test_quadratic_outside_band(self):
        v = dt.height_deadband_value(torch.tensor([C.STANCE_HEIGHT - 0.15]), C.STANCE_HEIGHT, 0.05)
        self.assertAlmostEqual(float(v), 0.01, places=6)


class TestTorque(unittest.TestCase):
    sat = torch.tensor([C.EFFORT_HIP, C.EFFORT_KNEE])
    vnl = torch.tensor([C.HIP_NO_LOAD_SPEED, C.KNEE_NO_LOAD_SPEED])

    def test_available_at_rest_is_stall(self):
        a = dt.available_torque(self.sat, self.vnl, torch.tensor([10.0, -10.0]), torch.zeros(2))
        self.assertTrue(torch.allclose(a, self.sat))

    def test_available_drops_with_speed_in_motion_direction(self):
        # Positive torque while spinning positively at half no-load: half the stall torque.
        a = dt.available_torque(self.sat, self.vnl, torch.tensor([1.0, 1.0]), self.vnl / 2)
        self.assertTrue(torch.allclose(a, self.sat / 2))
        # Braking (negative torque at positive speed) keeps the full stall torque (capped).
        b = dt.available_torque(self.sat, self.vnl, torch.tensor([-1.0, -1.0]), self.vnl / 2)
        self.assertTrue(torch.allclose(b, self.sat))

    def test_soft_limit_zero_below_75pct(self):
        tau = torch.tensor([[29.0, 59.0]])
        self.assertEqual(float(dt.soft_torque_limit_value(tau, torch.zeros(1, 2), self.sat, self.vnl, 0.75)), 0.0)

    def test_soft_limit_normalised_excess(self):
        tau = torch.tensor([[40.0, 0.0]])  # 10 Nm over 0.75 * 40
        v = dt.soft_torque_limit_value(tau, torch.zeros(1, 2), self.sat, self.vnl, 0.75)
        self.assertAlmostEqual(float(v), 10.0 / 40.0, places=6)


class TestContactAndUpright(unittest.TestCase):
    def test_contact_force_excess(self):
        f = torch.tensor([[100.0, 200.0, 151.0, 0.0]])
        self.assertAlmostEqual(float(dt.contact_force_excess_value(f, 150.0)), 51.0, places=5)

    def test_upward_and_gate(self):
        self.assertAlmostEqual(float(dt.upward_value(torch.tensor(-1.0))), 4.0)
        self.assertAlmostEqual(float(dt.upright_scale(torch.tensor(-1.0))), 1.0)
        self.assertAlmostEqual(float(dt.upright_scale(torch.tensor(0.2))), 0.0)


class TestCurriculumStep(unittest.TestCase):
    def test_widen_and_clip(self):
        r = {"lin_vel_x": (-1.0, 3.2), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)}
        m = {"lin_vel_x": (-1.5, 3.44), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.5, 1.5)}
        s = {"lin_vel_x": 0.5, "lin_vel_y": 0.25, "ang_vel_z": 0.25}
        out = dt.widen_ranges(r, m, s, ("lin_vel_x", "lin_vel_y"))
        self.assertEqual(out["lin_vel_x"], (-1.5, 3.44))
        self.assertEqual(out["lin_vel_y"], (-0.75, 0.75))
        self.assertEqual(out["ang_vel_z"], (-1.0, 1.0))


class TestNanGuard(unittest.TestCase):
    def test_replaces_flags_and_resets_once(self):
        from types import SimpleNamespace
        from xterra_loco.mjlab.tasks.velocity.mdp import nan_guard as ng

        env = SimpleNamespace(num_envs=3, device="cpu", common_step_counter=7)

        def obs(env):
            return torch.tensor([[1.0, 2.0], [float("nan"), 0.0], [float("inf"), -float("inf")]])

        safe = ng._make_safe(obs, "critic", "x")
        self.assertEqual(safe.__name__, "obs")  # deploy.yaml keeps the original name
        out = safe(env)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(out[2].tolist(), [100.0, -100.0])
        self.assertEqual(ng.nonfinite_obs_reset(env).tolist(), [False, True, True])
        self.assertEqual(ng.nonfinite_obs_reset(env).tolist(), [False, False, False])
        self.assertEqual(env._xt_nonfinite_counts["critic/x"], 2)


class TestStepGate(unittest.TestCase):
    def test_gate_steps_only_for_yaw_or_lateral_at_low_speed(self):
        cmd = torch.tensor([[0.0, 0.0, 0.0],   # standing: drive
                            [2.0, 0.0, 0.0],   # straight: drive
                            [0.0, 0.5, 0.0],   # lateral: step
                            [0.3, 0.0, 1.0],   # turn in place: step
                            [2.0, 0.0, 1.0],   # turning at speed: drive
                            [0.0, 0.1, 0.2]])  # tiny commands: drive
        g = dt.step_gate_value(cmd, vx_max=1.0, vy_min=0.2, wz_min=0.3)
        self.assertEqual(g.tolist(), [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])

    def test_air_time_pays_only_at_touchdown(self):
        last = torch.tensor([[0.5, 0.1, 0.33, 0.0]])
        first = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(dt.feet_air_time_value(last, first, 0.33)), (0.5 - 0.33) + (0.1 - 0.33), places=6)


class TestSymmetry(unittest.TestCase):
    def test_involution_and_signs(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import symmetry_dhav1w as sym
        x = torch.randn(4, 360)
        self.assertTrue(torch.allclose(sym.mirror_actor_obs(sym.mirror_actor_obs(x)), x))
        a = torch.randn(4, 16)
        self.assertTrue(torch.allclose(sym.mirror_actions(sym.mirror_actions(a)), a))
        # Newest command frame (term 0, frame 5): (vx, vy, wz) -> (vx, -vy, -wz).
        cmd = torch.zeros(1, 360); cmd[0, 15:18] = torch.tensor([1.0, 0.5, 0.3])
        self.assertTrue(torch.allclose(sym.mirror_actor_obs(cmd)[0, 15:18], torch.tensor([1.0, -0.5, -0.3])))
        # Action: FL hip 0.2 -> FR hip -0.2; FL thigh 0.4 -> FR thigh 0.4.
        act = torch.zeros(1, 16); act[0, 0] = 0.2; act[0, 1] = 0.4
        m = sym.mirror_actions(act)[0]
        self.assertAlmostEqual(float(m[4]), -0.2, places=6)
        self.assertAlmostEqual(float(m[5]), 0.4, places=6)
        self.assertEqual(float(m[0]), 0.0)

    def test_augmentation_doubles_batch(self):
        from tensordict import TensorDict
        from xterra_loco.mjlab.tasks.velocity.mdp import symmetry_dhav1w as sym
        obs = TensorDict({"actor": torch.randn(8, 360), "critic": torch.randn(8, 414)}, batch_size=[8])
        o, a = sym.data_augmentation_func(obs=obs, actions=torch.randn(8, 16))
        self.assertEqual(tuple(o["actor"].shape), (16, 360))
        self.assertEqual(tuple(a.shape), (16, 16))
        self.assertTrue(torch.allclose(o["critic"][8:], obs["critic"]))
        self.assertTrue(torch.allclose(o["actor"][8:], sym.mirror_actor_obs(obs["actor"])))


class TestObstacleStageTerms(unittest.TestCase):
    def test_positive_air_time_never_negative(self):
        last = torch.tensor([[0.05, 0.5, 0.2, 0.0]])
        first = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
        v = dt.feet_air_time_positive_value(last, first, 0.33)
        self.assertAlmostEqual(float(v), 0.05 + 0.33, places=6)
        self.assertGreaterEqual(float(v), 0.0)

    def test_self_clearance_geometry(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc
        # Two unit-radius-free segments 0.1 m apart -> gap 0.1 - radii.
        p1 = torch.tensor([[0.0, 0.0, 0.0]]); d1 = torch.tensor([[0.0, 0.0, 1.0]])
        p2 = torch.tensor([[0.1, 0.0, 0.0]]); d2 = torch.tensor([[0.0, 0.0, 1.0]])
        self.assertAlmostEqual(float(sc._seg_seg(p1, d1, p2, d2)), 0.1, places=6)
        # Point 0.05 m outside a unit box face; point inside is negative.
        q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]); half = torch.tensor([0.5, 0.5, 0.5])
        self.assertAlmostEqual(float(sc._point_box_signed(torch.tensor([[0.55, 0.0, 0.0]]), torch.zeros(1, 3), q, half)), 0.05, places=6)
        self.assertLess(float(sc._point_box_signed(torch.tensor([[0.4, 0.0, 0.0]]), torch.zeros(1, 3), q, half)), 0.0)
        # Margin penalty: 0 beyond the margin, 1 at contact, capped at 1 when penetrating.
        g = torch.tensor([[0.05, 0.02, 0.01, 0.0, -0.03]])
        self.assertTrue(torch.allclose(sc.margin_penalty(g, 0.02), torch.tensor([0.0 + 0.0 + 0.25 + 1.0 + 1.0])))


class TestReflexAndNosedive(unittest.TestCase):
    def test_stumble_detect(self):
        f = torch.tensor([[[10.0, 0.0, 80.0],     # rolling traction: no
                           [120.0, 0.0, 80.0],    # mu 1.5 traction on flat: no (ratio 1.5 < 2)
                           [100.0, 30.0, 40.0],   # edge hit: yes
                           [25.0, 0.0, 5.0]]])    # small force: below the 30 N floor
        self.assertEqual(dt.stumble_detect_value(f, 30.0, 2.0).tolist(), [[False, False, True, False]])

    def test_nose_down_one_sided(self):
        self.assertEqual(dt.nose_down_rate_value(torch.tensor([-2.0, 0.0, 1.5])).tolist(), [0.0, 0.0, 1.5])


class TestSpeedStage(unittest.TestCase):
    def test_speed_schedule(self):
        v = torch.tensor([0.0, 3.0, 3.22, 3.44, 5.0, -4.0])
        s = dt.speed_schedule_value(v, 3.0, 3.44, 0.2)
        self.assertTrue(torch.allclose(s, torch.tensor([1.0, 1.0, 0.6, 0.2, 0.2, 0.2]), atol=1e-6))

    def test_polygon_margin_and_cg_terms(self):
        wheels = torch.tensor([[[0.23, 0.2], [0.23, -0.2], [-0.34, 0.2], [-0.34, -0.2]]])  # FL FR RL RR
        poly = wheels[:, [0, 1, 3, 2]]
        self.assertAlmostEqual(float(dt.polygon_margin_t(poly, torch.tensor([[-0.055, 0.0]]))), 0.2, places=5)
        self.assertLess(float(dt.polygon_margin_t(poly, torch.tensor([[0.5, 0.0]]))), 0.0)
        q, r, o, off = dt.cg_guard_terms(torch.tensor([[-0.055 + 0.14, 0.0]]), wheels, torch.tensor([0.10]), 0.02, 0.07, 0.05)
        self.assertAlmostEqual(float(off), 0.14, places=5)
        self.assertAlmostEqual(float(q), 1.0, places=5)          # (0.14 - 0.07) / 0.07 = 1
        self.assertAlmostEqual(float(r), 2.0, places=4)          # 0.04 m in 0.02 s
        self.assertEqual(float(o), 0.0)                          # still inside the rectangle
        _, _, o2, _ = dt.cg_guard_terms(torch.tensor([[0.33, 0.0]]), wheels, torch.tensor([0.0]), 0.02, 0.07, 0.05)
        self.assertAlmostEqual(float(o2), 2.0, places=4)         # 0.10 m outside / 0.05


class TestHighSpeedTerms(unittest.TestCase):
    def test_speed_track_scale(self):
        s = dt.speed_track_scale_value(torch.tensor([0.0, 3.44, 5.44, -5.44]), 3.44, 0.5)
        self.assertTrue(torch.allclose(s, torch.tensor([1.0, 1.0, 2.0, 2.0])))

    def test_diagonal_pair(self):
        c = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
        self.assertEqual(dt.diagonal_pair_value(c).tolist(), [1.0, 1.0, 0.0, 0.0, 0.0])


class TestStrokeHeadroom(unittest.TestCase):
    def test_headroom_peaks_at_target_sweep(self):
        # 5 m/s body, command 5: target sweep 2.0 m/s -> wheel at 3.0 m/s surface speed pays 1.
        v = torch.tensor([5.0]); grounded = torch.tensor([[True, False, False, True]])
        om_good = torch.full((1, 4), 3.0 / 0.086); om_free = torch.full((1, 4), 5.0 / 0.086)
        good = dt.stroke_headroom_value(v, om_good, grounded, torch.tensor([5.0]), 0.086, 3.0, 0.5, 3.44)
        free = dt.stroke_headroom_value(v, om_free, grounded, torch.tensor([5.0]), 0.086, 3.0, 0.5, 3.44)
        self.assertAlmostEqual(float(good), 1.0, places=5)
        self.assertLess(float(free), 0.01)  # wheel spinning at body speed: no sweep, no reward
        off = dt.stroke_headroom_value(v, om_good, grounded, torch.tensor([3.0]), 0.086, 3.0, 0.5, 3.44)
        self.assertEqual(float(off), 0.0)    # gated off below the wheel limit

    def test_fine_curriculum_step(self):
        r = {"lin_vel_x": (-1.5, 3.44), "lin_vel_y": (-1.0, 1.0)}
        m = {"lin_vel_x": (-1.5, 5.5), "lin_vel_y": (-1.0, 1.0)}
        out = dt.widen_ranges(r, m, {"lin_vel_x": 0.5, "lin_vel_y": 0.25}, ("lin_vel_x",), {"lin_vel_x": (3.44, 0.25)})
        self.assertAlmostEqual(out["lin_vel_x"][1], 3.69)


class TestBandPromotion(unittest.TestCase):
    def test_band_promote_ok(self):
        self.assertTrue(dt.band_promote_ok(0.15, 800, 0.2, 500))
        self.assertFalse(dt.band_promote_ok(0.35, 800, 0.2, 500))   # top band not tracked
        self.assertFalse(dt.band_promote_ok(0.10, 100, 0.2, 500))   # too few top-band samples


class TestCommandRamp(unittest.TestCase):
    def test_ramp_toward_reaches_target_in_ramp_time(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.commands import ramp_toward
        cur = torch.tensor([[0.0, 0.0]]); tgt = torch.tensor([[5.0, -1.0]])
        rate = (tgt - cur).abs() / 1.0  # 1 s ramp
        for _ in range(25):  # 0.5 s at 50 Hz
            cur = ramp_toward(cur, tgt, rate, 0.02)
        self.assertTrue(torch.allclose(cur, torch.tensor([[2.5, -0.5]]), atol=1e-5))
        for _ in range(40):
            cur = ramp_toward(cur, tgt, rate, 0.02)
        self.assertTrue(torch.allclose(cur, tgt))  # no overshoot, holds the target


class TestSpeed2Fixes(unittest.TestCase):
    """Section 11.7: progress reward (A), lateral-acceleration envelope (B), pooled curriculum (C)."""

    def test_forward_progress_linear_capped_gated(self):
        v = torch.tensor([0.7, 4.0, 6.0, -1.0, 0.5])
        c = torch.tensor([5.0, 5.0, 5.0, 5.0, 0.8])
        r = dt.forward_progress_value(v, c, 1.0)
        self.assertTrue(torch.allclose(r, torch.tensor([0.14, 0.8, 1.0, 0.0, 0.0]), atol=1e-6))

    def test_lat_acc_clip(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.commands import lat_acc_clip
        a = 0.3 * 9.81
        vx = torch.tensor([0.0, 1.5, 5.5, -3.44, 5.5]); wz = torch.tensor([1.5, -1.5, -1.0, 1.5, 0.3])
        out = lat_acc_clip(vx, wz, a)
        self.assertTrue(torch.allclose(out, torch.tensor([1.5, -1.5, -a / 5.5, a / 3.44, 0.3]), atol=1e-6))
        self.assertTrue(torch.equal(lat_acc_clip(vx, wz, 0.0), wz))  # disabled

    def test_clamped_policy_lat_acc(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from export_deploy import ClampedPolicy

        class Echo(torch.nn.Module):
            def forward(self, x):
                return x[:, :18]
        lo = torch.tensor([-1.5, -1.0, -1.5] * 6); hi = torch.tensor([5.5, 1.0, 1.5] * 6)
        pol = torch.jit.script(ClampedPolicy(Echo(), lo, hi, 2.943))
        obs = torch.zeros(1, 360); obs[0, 0:3] = torch.tensor([5.5, 0.0, -1.2]); obs[0, 3:6] = torch.tensor([1.0, 0.2, 1.4])
        out = pol(obs)[0]
        self.assertAlmostEqual(float(out[2]), -2.943 / 5.5, places=5)   # fast frame: envelope
        self.assertAlmostEqual(float(out[5]), 1.4, places=5)            # slow frame: untouched
        off = torch.jit.script(ClampedPolicy(Echo(), lo, hi, 0.0))(obs)[0]
        self.assertAlmostEqual(float(off[2]), -1.2, places=5)

    def test_pooled_band_curriculum(self):
        from types import SimpleNamespace as NS
        ranges = NS(lin_vel_x=(-1.5, 3.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5))
        met = {k: torch.zeros(8) for k in ("band_x_cnt", "band_x_err", "band_x_mag")}
        term = NS(cfg=NS(ranges=ranges), metrics=met)
        rm = NS(get_term_cfg=lambda n: NS(weight=2.0), _episode_sums={"lin": torch.full((8,), 40.0), "ang": torch.zeros(8)})
        env = NS(command_manager=NS(get_term=lambda n: term), reward_manager=rm, max_episode_length_s=20.0,
                 max_episode_length=1000, common_step_counter=10)
        kw = dict(command_name="twist", lin_term="lin", ang_term="ang",
                  maxima={"lin_vel_x": (-1.5, 5.5), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.5, 1.5)},
                  steps={"lin_vel_x": 0.5, "lin_vel_y": 0.25, "ang_vel_z": 0.25},
                  fine_steps={"lin_vel_x": (3.44, 0.25)}, x_band_from=3.44, pool_band=True)
        # 6 envs reset between checks with bad top-band tracking (90 % error)
        for i in range(6):
            met["band_x_cnt"][i], met["band_x_err"][i], met["band_x_mag"][i] = 300.0, 900.0, 1000.0
            dt.command_levels_tracking(env, torch.tensor([i]), **kw)
        # check step: one lucky env (5 % error) resets; the legacy rule would promote on it alone
        env.common_step_counter = 2000
        met["band_x_cnt"][7], met["band_x_err"][7], met["band_x_mag"][7] = 600.0, 50.0, 1000.0
        out = dt.command_levels_tracking(env, torch.tensor([7]), **kw)
        self.assertAlmostEqual(float(out["band_x_rel_err"]), (5400 + 50) / 7000, places=4)
        self.assertEqual(ranges.lin_vel_x[1], 3.5)  # not promoted
        self.assertEqual(env._xt_speed_deploy_curr["band_pool"], [0.0, 0.0, 0.0])  # window reset
        # legacy behaviour on the same lucky check would have promoted
        ranges.lin_vel_x = (-1.5, 3.5); env.common_step_counter = 4000
        env._xt_speed_deploy_curr = None; env._xt_deploy_ranges_src = None
        kw["pool_band"] = False
        dt.command_levels_tracking(env, torch.tensor([7]), **kw)
        self.assertEqual(ranges.lin_vel_x[1], 3.75)


class TestCurriculumHysteresis(unittest.TestCase):
    """Section 11.12: promote < 0.20, hold 0.20-0.30, demote > 0.30 on the mean of 3 windows, floor 5.0."""

    def _setup(self, cap):
        from types import SimpleNamespace as NS
        ranges = NS(lin_vel_x=(-1.5, cap), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5))
        met = {k: torch.zeros(4) for k in ("band_x_cnt", "band_x_err", "band_x_mag")}
        term = NS(cfg=NS(ranges=ranges), metrics=met)
        rm = NS(get_term_cfg=lambda n: NS(weight=2.0), _episode_sums={"lin": torch.full((4,), 40.0), "ang": torch.zeros(4)})
        env = NS(command_manager=NS(get_term=lambda n: term), reward_manager=rm, max_episode_length_s=20.0,
                 max_episode_length=1000, common_step_counter=0)
        kw = dict(command_name="twist", lin_term="lin", ang_term="ang",
                  maxima={"lin_vel_x": (-1.5, 6.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.5, 1.5)},
                  steps={"lin_vel_x": 0.5, "lin_vel_y": 0.25, "ang_vel_z": 0.25},
                  fine_steps={"lin_vel_x": (3.44, 0.25)}, x_band_from=3.44, pool_band=True,
                  x_band_demote_err=0.30, x_band_min_windows=3, x_band_floor=5.0)
        return ranges, met, env, kw

    def _check(self, env, met, kw, rel):
        env.common_step_counter += 1000
        met["band_x_cnt"][0], met["band_x_err"][0], met["band_x_mag"][0] = 600.0, rel * 1000.0, 1000.0
        return dt.command_levels_tracking(env, torch.tensor([0]), **kw)

    def test_one_lucky_window_does_not_promote(self):
        ranges, met, env, kw = self._setup(5.75)
        for rel in (0.25, 0.26, 0.15):  # mean 0.22: hold
            self._check(env, met, kw, rel)
        self.assertEqual(ranges.lin_vel_x[1], 5.75)

    def test_promote_on_mean_and_restart(self):
        ranges, met, env, kw = self._setup(5.5)
        self._check(env, met, kw, 0.15); self._check(env, met, kw, 0.18)
        self.assertEqual(ranges.lin_vel_x[1], 5.5)  # only 2 windows
        self._check(env, met, kw, 0.19)
        self.assertEqual(ranges.lin_vel_x[1], 5.75)
        self.assertEqual(env._xt_speed_deploy_curr["band_windows"], [])

    def test_demote_above_030_and_floor(self):
        ranges, met, env, kw = self._setup(5.25)
        for _ in range(3):
            out = self._check(env, met, kw, 0.33)
        self.assertEqual(ranges.lin_vel_x[1], 5.0)
        self.assertEqual(float(out["x_demotions"]), 1.0)
        for _ in range(6):  # at the floor: hold, never below 5.0
            self._check(env, met, kw, 0.40)
        self.assertEqual(ranges.lin_vel_x[1], 5.0)

    def test_hold_band(self):
        ranges, met, env, kw = self._setup(6.0)
        for _ in range(9):
            out = self._check(env, met, kw, 0.27)
        self.assertEqual(ranges.lin_vel_x[1], 6.0)
        self.assertAlmostEqual(float(out["band_x_level_err"]), 0.27, places=5)

    def test_v7_trace_settles_below_6(self):
        """v7 per-window band errors at cap 6.0 were 0.25-0.33 (mean ~0.29 in 4000-6000)."""
        import random
        random.seed(0)
        ranges, met, env, kw = self._setup(6.0)
        caps = []
        for _ in range(60):
            cap = ranges.lin_vel_x[1]
            mu = {6.0: 0.30, 5.75: 0.25, 5.5: 0.19, 5.25: 0.15, 5.0: 0.12}[cap]
            self._check(env, met, kw, mu + random.uniform(-0.04, 0.04))
            caps.append(ranges.lin_vel_x[1])
        self.assertLess(sum(c == 6.0 for c in caps[20:]), 20)  # not stuck at an unreachable cap
        self.assertGreaterEqual(min(caps), 5.0)

    def test_speed4_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.deploy_env_cfg import dhav1w_deploy_speed4_env_cfg
        cfg = dhav1w_deploy_speed4_env_cfg()
        p = cfg.curriculum["command_levels"].params
        self.assertEqual((p["x_band_demote_err"], p["x_band_min_windows"], p["x_band_floor"]), (0.30, 3, 5.0))
        self.assertEqual(p["maxima"]["lin_vel_x"][1], 6.0)
        self.assertTrue(p["pool_band"])


class TestObstacleExposureAndRide(unittest.TestCase):
    """Sections 11.13-11.14: off-grid time-out, ride-quality term, run A / run B configs."""

    def _env(self, pos, angv=None):
        from types import SimpleNamespace as NS
        org = torch.zeros(10, 6, 3)
        org[..., 0] = torch.linspace(-45, 45, 10)[:, None]; org[..., 1] = torch.linspace(-25, 25, 6)[None, :]
        gen = NS(size=(10.0, 10.0))
        data = NS(root_link_pos_w=torch.tensor(pos, dtype=torch.float32),
                  root_link_ang_vel_b=torch.tensor(angv if angv is not None else [[0.0, 0.0, 0.0]] * len(pos)))
        scene = {"robot": NS(data=data)}
        class Scene(dict):
            pass
        sc = Scene(scene); sc.terrain = NS(cfg=NS(terrain_generator=gen), terrain_origins=org)
        return NS(scene=sc, device="cpu")

    def test_off_grid(self):
        env = self._env([[0, 0, 0.4], [49.9, 0, 0.4], [50.6, 0, 0.4], [0, -30.6, 0.4], [0, 30.4, 0.4]])
        out = dt.off_terrain_grid(env, margin=0.5)
        self.assertEqual(out.tolist(), [False, False, True, True, False])
        self.assertEqual(dt.terrain_grid_bounds(env).tolist(), [-50.0, 50.0, -30.0, 30.0])

    def test_attitude_rate_excess(self):
        env = self._env([[0, 0, 0.4]] * 3, angv=[[0.5, -0.7, 3.0], [1.3, 0.0, 0.0], [-1.0, 1.8, 0.0]])
        out = dt.attitude_rate_excess(env, deadband=0.8)
        self.assertTrue(torch.allclose(out, torch.tensor([0.0, 0.25, 0.04 + 1.0]), atol=1e-6))  # yaw ignored

    def test_ride_gate(self):
        from types import SimpleNamespace as NS
        env = self._env([[0, 0, 0.4]] * 2, angv=[[1.8, 0.0, 0.0], [1.8, 0.0, 0.0]])
        env.num_envs = 2; env.step_dt = 0.2
        term = dt.attitude_rate_excess_gated(NS(params={}), env)
        env._xt_stumble_active = torch.tensor([[False, True, False, False], [False] * 4])
        self.assertTrue(torch.allclose(term(env, deadband=0.8, hold_s=0.5), torch.tensor([1.0, 0.0]), atol=1e-5))   # env 1 never hit
        env._xt_stumble_active = torch.zeros(2, 4, dtype=torch.bool)
        self.assertTrue(torch.allclose(term(env, 0.8, 0.5), torch.tensor([1.0, 0.0]), atol=1e-5))   # 0.3 s left
        self.assertTrue(torch.allclose(term(env, 0.8, 0.5), torch.tensor([1.0, 0.0]), atol=1e-5))   # 0.1 s left
        self.assertEqual(term(env, 0.8, 0.5).tolist(), [0.0, 0.0])   # window closed
        term.reset(torch.tensor([0]))

    def test_edge_strike(self):
        from types import SimpleNamespace as NS
        d = NS(found=torch.tensor([[1, 1, 0, 1]]), force=torch.tensor([[[100.0, 0, 0], [100.0, 0, 0], [100.0, 0, 0], [10.0, 0, 0]]]),
               normal=torch.tensor([[[0, 0, -1.0], [-0.9, 0, -0.436], [-0.9, 0, -0.436], [-0.9, 0, -0.436]]]))
        env = NS(scene={"s": NS(data=d)})
        self.assertEqual(dt.edge_strike(env, "s", 30.0, 45.0).tolist(), [[False, True, False, False]])

    def test_run_a_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.deploy_env_cfg import dhav1w_deploy_obstacle_fast_env_cfg
        c = dhav1w_deploy_obstacle_fast_env_cfg()
        gen = c.scene.terrain.terrain_generator
        boxes = sum(v.proportion for k, v in gen.sub_terrains.items() if k.startswith("boxes"))
        self.assertAlmostEqual(boxes, 0.7, places=6)
        self.assertEqual(len(gen.sub_terrains), 6)
        self.assertEqual(c.commands["twist"].ranges.lin_vel_x, (-1.5, 5.5))
        self.assertEqual(c.curriculum["command_levels"].params["maxima"]["lin_vel_x"], (-1.5, 5.5))
        self.assertTrue(c.terminations["off_grid"].time_out)
        ev = c.events["wheel_friction"]
        self.assertEqual((ev.mode, ev.interval_range_s, ev.params["ranges"], ev.params["shared_random"]),
                         ("interval", (2.5, 4.0), (0.15, 1.6), False))
        self.assertNotIn("foot_friction", c.events)
        self.assertNotIn("ride_attitude_rate", c.rewards)

    def test_run_b_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.deploy_env_cfg import dhav1w_deploy_ride_env_cfg
        c = dhav1w_deploy_ride_env_cfg()
        r = c.rewards["ride_attitude_rate"]
        self.assertEqual((r.weight, r.params["deadband"]), (-2.462, 0.8))
        self.assertIs(r.func, dt.attitude_rate_excess_gated)
        self.assertEqual((r.params["hold_s"], r.params["sensor_name"], r.params["tilt_deg"]), (0.6, "wheels_edge_contact", 45.0))
        self.assertTrue(any(s.name == "wheels_edge_contact" and "normal" in s.fields for s in c.scene.sensors))
        self.assertIn("off_grid", c.terminations)
        p = dhav1w_deploy_ride_env_cfg(play=True)
        self.assertNotIn("off_grid", p.terminations)


if __name__ == "__main__":
    unittest.main()


class TestSpeed3AndGovernor(unittest.TestCase):
    """Section 11.11: exported IMU slow-down governor and the turn-in-place lane."""

    def _gov(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from export_deploy import GovernedPolicy

        class Echo(torch.nn.Module):
            def forward(self, x):
                return x[:, :18]
        return torch.jit.script(GovernedPolicy(Echo(), 3.0, 1.0, 1.5, 1.5, 0.02, 0.25))

    def test_governor_trigger_hold_release_and_history(self):
        g = self._gov()
        calm = torch.zeros(1, 360); calm[0, 0:18:3] = 5.0
        self.assertTrue(torch.equal(g(calm), calm[:, :18]))          # idle: unchanged
        hit = calm.clone(); hit[0, 18 + 16] = 2.0 * 0.25            # newest pitch rate 2 rad/s
        out = g(hit)[0]
        self.assertAlmostEqual(float(out[15]), 3.0, places=5)        # newest frame capped
        self.assertAlmostEqual(float(out[12]), 5.0, places=5)        # older frame: applied 5.0 then
        for _ in range(49):
            out = g(calm)[0]
        self.assertAlmostEqual(float(out[15]), 3.0, places=5)        # still holding at 0.98 s
        for _ in range(11):
            out = g(calm)[0]
        self.assertGreater(float(out[15]), 3.0); self.assertLess(float(out[15]), 3.4)  # releasing at 1.5 m/s^2
        self.assertTrue(torch.all(out[0:18:3][:-1] <= out[0:18:3][1:] + 1e-6))      # history = applied ramp
        slow = calm.clone(); slow[0, 0:18:3] = -1.0; slow[0, 18 + 15] = 1.0
        self.assertAlmostEqual(float(g(slow)[0, 15]), -1.0, places=5)   # reverse never capped

    def test_governor_batch_resize(self):
        g = self._gov()
        x = torch.zeros(4, 360); x[:, 0:18:3] = 5.0; x[1, 18 + 15] = 0.5
        out = g(x)
        self.assertAlmostEqual(float(out[1, 15]), 3.0, places=5)
        self.assertAlmostEqual(float(out[0, 15]), 5.0, places=5)
        self.assertEqual(tuple(g(torch.zeros(1, 360)).shape), (1, 18))

    def test_speed3_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.deploy_env_cfg import dhav1w_deploy_speed3_env_cfg
        cfg = dhav1w_deploy_speed3_env_cfg()
        self.assertEqual(cfg.curriculum["command_levels"].params["maxima"]["lin_vel_x"][1], 6.0)
        self.assertAlmostEqual(cfg.commands["twist"].rel_turn_envs, 0.1)
        self.assertAlmostEqual(cfg.commands["twist"].lat_acc_max, 0.3 * 9.81, places=6)
        self.assertTrue(cfg.curriculum["command_levels"].params["pool_band"])
        self.assertEqual(getattr(dhav1w_deploy_speed3_env_cfg(play=True).commands["twist"], "rel_turn_envs", 0.0), 0.0)


class TestRunCSmooth(unittest.TestCase):
    """Section 11.16 run C: target-rate / acceleration hinges, positive leg power, gated heave."""

    def test_target_rate_hinge(self):
        dtc = 0.02
        a0 = torch.zeros(1, 16)
        z = torch.zeros(1, dtype=torch.bool)
        # 0.4 x v_nl on every leg slot: below the 0.5 limit -> zero.
        a1 = torch.zeros(1, 16)
        for i, s, v in zip(dt._LEG_ACT_IDX, dt._LEG_ACT_SCALE, dt._LEG_ACT_VNL):
            a1[0, i] = 0.4 * v * dtc / s
        self.assertEqual(float(dt.leg_target_rate_excess_value(a1, a0, z, dtc)), 0.0)
        # FL calf (slot 2) at 2x its limit (= v_nl): excess = 0.5 v_nl -> (0.5 v_nl)^2; wheels ignored.
        vc = dt._LEG_VNL["calf"]
        a2 = torch.zeros(1, 16)
        a2[0, 2] = vc * dtc / 0.25
        a2[0, 3] = 100.0
        self.assertAlmostEqual(float(dt.leg_target_rate_excess_value(a2, a0, z, dtc)), (0.5 * vc) ** 2, places=3)
        self.assertEqual(float(dt.leg_target_rate_excess_value(a2, a0, torch.ones(1, dtype=torch.bool), dtc)), 0.0)
        # The shared no-load-speed dict must not be shadowed by the run-C constants.
        self.assertIsInstance(dt._LEG_VNL, dict)
        self.assertEqual(dt._LEG_ACT_VNL[2], dt._LEG_VNL["calf"])

    def test_heave_gate(self):
        h, prev = torch.tensor([0.40, 0.40]), torch.tensor([0.39, 0.40])
        f = torch.zeros(2, dtype=torch.bool)
        # rate 0.5 m/s in env 0, 0 in env 1.
        closed = dt.heave_excess_value(h, prev, f, torch.zeros(2, dtype=torch.bool), 0.02, 0.15)
        self.assertEqual(closed.tolist(), [0.0, 0.0])
        opened = dt.heave_excess_value(h, prev, f, torch.ones(2, dtype=torch.bool), 0.02, 0.15)
        self.assertAlmostEqual(float(opened[0]), (0.5 - 0.15) ** 2, places=5)
        self.assertEqual(float(opened[1]), 0.0)
        fresh = dt.heave_excess_value(h, prev, torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool), 0.02, 0.15)
        self.assertEqual(fresh.tolist(), [0.0, 0.0])

    def test_run_c_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dc
        c = dc.dhav1w_deploy_smooth_env_cfg()
        w = {k: c.rewards[k].weight for k in ("smooth_target_rate", "smooth_joint_acc", "leg_power_pos", "ride_heave")}
        self.assertEqual(w, {"smooth_target_rate": dc.SMOOTH_RATE_WEIGHT, "smooth_joint_acc": dc.SMOOTH_ACC_WEIGHT,
                             "leg_power_pos": dc.LEG_POWER_WEIGHT, "ride_heave": dc.HEAVE_WEIGHT})
        self.assertTrue(all(v < 0 for v in w.values()))
        names = list(c.rewards)
        self.assertEqual(names[0], "stumble_reflex")
        self.assertGreater(names.index("ride_heave"), names.index("ride_attitude_rate"))
        for k in ("joint_power", "action_rate_l2", "smoothness_legs"):
            self.assertIn(k, c.rewards)
        self.assertIn("off_grid", c.terminations)
        self.assertNotIn("off_grid", dc.dhav1w_deploy_smooth_env_cfg(play=True).terminations)

    def test_run_c_calibrated_weights(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dc
        import os
        if any(k in os.environ for k in ("XT_SMOOTH_RATE_W", "XT_SMOOTH_ACC_W", "XT_LEG_POWER_W", "XT_HEAVE_W")):
            self.skipTest("weights overridden by env vars")
        self.assertEqual((dc.SMOOTH_RATE_WEIGHT, dc.SMOOTH_ACC_WEIGHT, dc.LEG_POWER_WEIGHT, dc.HEAVE_WEIGHT),
                         (-1.05e-4, -6.3e-7, -6.7e-4, -31.3))


class TestRunC2StyleMask(unittest.TestCase):
    """Section 11.16b run C2: style terms only at <= wheel-limit commands outside impacts; heave down-only."""

    def test_style_mask(self):
        vx = torch.tensor([1.0, -3.44, 3.5, 2.0])
        imp = torch.tensor([False, False, False, True])
        self.assertEqual(dt.style_mask_value(vx, imp, 3.44).tolist(), [1.0, 1.0, 0.0, 0.0])

    def test_heave_down_only(self):
        h, f, g = torch.tensor([0.41, 0.39]), torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool)
        prev = torch.tensor([0.40, 0.40])          # env 0 rising 0.5 m/s, env 1 sinking 0.5 m/s
        both = dt.heave_excess_value(h, prev, f, g, 0.02, 0.15)
        down = dt.heave_excess_value(h, prev, f, g, 0.02, 0.15, down_only=True)
        self.assertAlmostEqual(float(both[0]), 0.35 ** 2, places=5)
        self.assertEqual(float(down[0]), 0.0)
        self.assertAlmostEqual(float(down[1]), 0.35 ** 2, places=5)

    def test_run_c2_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dc
        c, c1 = dc.dhav1w_deploy_smooth2_env_cfg(), dc.dhav1w_deploy_smooth_env_cfg()
        for k in ("smooth_target_rate", "smooth_joint_acc", "leg_power_pos"):
            self.assertEqual(c.rewards[k].params["style_vmax"], dc.WHEEL_ROLL_LIMIT)
            self.assertEqual(c.rewards[k].weight, c1.rewards[k].weight)
            self.assertNotIn("style_vmax", c1.rewards[k].params)       # run C stays reproducible
        self.assertTrue(c.rewards["ride_heave"].params["down_only"])
        self.assertNotIn("down_only", c1.rewards["ride_heave"].params)
        names = list(c.rewards)
        self.assertEqual(names[0], "stumble_reflex")
        for k in ("smooth_target_rate", "smooth_joint_acc", "leg_power_pos", "ride_heave"):
            self.assertGreater(names.index(k), names.index("ride_attitude_rate"))


class TestRunGGovernorInLoop(unittest.TestCase):
    """Section 11.17 run G: the training-side governor equals the exported GovernedPolicy tick for tick."""

    def test_governor_step_matches_export(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from export_deploy import GovernedPolicy

        class Echo(torch.nn.Module):
            def forward(self, x):
                return x[:, :18]
        vs, hs, rt, th, dtt = 3.0, 0.6, 1.5, 1.5, 0.02
        g = torch.jit.script(GovernedPolicy(Echo(), vs, hs, rt, th, dtt, 0.25))
        gen = torch.Generator().manual_seed(3)
        B, T = 6, 400
        gyro = (torch.rand(T, B, 2, generator=gen) * 2 - 1) * 1.0
        gyro[torch.rand(T, B, generator=gen) < 0.03] *= 3.0          # sparse jolts above 1.5 rad/s
        since = torch.full((B,), 1e6); cap = torch.full((B,), 1e6)
        for t in range(T):
            obs = torch.zeros(B, 360); obs[:, 0:18:3] = 5.5
            obs[:, 18 + 15:18 + 17] = gyro[t] * 0.25                # newest roll/pitch frame, scaled
            exp = g(obs)[:, 15]
            haz = (gyro[t].abs() > th).any(dim=1)
            since, cap = dt.governor_step(since, cap, haz, dtt, vs, hs, rt)
            got = torch.minimum(torch.full((B,), 5.5), cap)
            self.assertTrue(torch.allclose(got, exp, atol=1e-4), f"tick {t}: {got} vs {exp}")

    def test_run_g_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dc
        c, b = dc.dhav1w_deploy_gov_env_cfg(), dc.dhav1w_deploy_ride_env_cfg()
        a = c.observations["actor"].terms["command"]
        self.assertIs(a.func, dt.governed_commands)
        self.assertEqual((a.params["v_safe"], a.params["hold_s"], a.params["rate"], a.params["thr"]), (3.0, 0.6, 1.5, 1.5))
        self.assertIsNot(c.observations["critic"].terms["command"].func, dt.governed_commands)   # critic: driver cmd
        self.assertEqual(list(c.rewards), list(b.rewards))                                        # rewards untouched
        self.assertEqual({k: v.weight for k, v in c.rewards.items()}, {k: v.weight for k, v in b.rewards.items()})
        self.assertEqual(list(c.observations["actor"].terms), list(b.observations["actor"].terms))


class TestRunSSpeed5(unittest.TestCase):
    """Section 11.18 run S: run B's env with the forward cap free to move 5.5 -> 7.0 under hysteresis."""

    def _level(self, hi, errs, st=None):
        """Replay the curriculum's x decision (band_level_decision + widen_ranges / demote) over window errors."""
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dc
        p = dc.dhav1w_deploy_speed5_env_cfg().curriculum["command_levels"].params
        st = {} if st is None else st
        hist = []
        for e in errs:
            up, down, _ = dt.band_level_decision(st, e, 1e4, p["x_band_rel_err"], p["x_band_demote_err"],
                                                 p["x_band_min_steps"], p["x_band_min_windows"], hi > p["x_band_floor"])
            if down:
                hi = max(hi - p["fine_steps"]["lin_vel_x"][1], p["x_band_floor"])
            if up:
                hi = dt.widen_ranges({"lin_vel_x": (-1.5, hi)}, p["maxima"], p["steps"], ("lin_vel_x",),
                                     p["fine_steps"])["lin_vel_x"][1]
            hist.append(hi)
        return hist

    def test_promotes_on_b500_error(self):
        h = self._level(5.5, [0.149] * 3)           # B 500's measured top-band error at 5.5
        self.assertEqual(h, [5.5, 5.5, 5.75])       # needs 3 windows, then one 0.25 step

    def test_hold_demote_floor_ceiling(self):
        self.assertEqual(self._level(6.0, [0.25] * 9)[-1], 6.0)                 # 0.20-0.30: hold
        self.assertEqual(self._level(6.0, [0.35] * 3)[-1], 5.75)                # > 0.30: one step down
        self.assertEqual(self._level(5.5, [0.6] * 12)[-1], 5.5)                 # never below run B's 5.5
        self.assertEqual(max(self._level(5.5, [0.05] * 60)), 7.0)               # never above 7.0
        self.assertEqual(self._level(5.5, [0.149, 0.149, 0.35]), [5.5, 5.5, 5.5])  # mean 0.216: hold

    def test_only_the_cap_changes_vs_run_b(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import deploy_env_cfg as dc
        s, b = dc.dhav1w_deploy_speed5_env_cfg(), dc.dhav1w_deploy_ride_env_cfg()
        self.assertEqual({k: (v.weight, v.func) for k, v in s.rewards.items()},
                         {k: (v.weight, v.func) for k, v in b.rewards.items()})
        self.assertEqual(list(s.observations["actor"].terms), list(b.observations["actor"].terms))
        self.assertEqual(list(s.events), list(b.events))
        self.assertEqual(list(s.terminations), list(b.terminations))
        self.assertEqual(s.commands["twist"].ranges.lin_vel_x, (-1.5, 5.5))      # starts at B's cap
        ps, pb = dict(s.curriculum["command_levels"].params), dict(b.curriculum["command_levels"].params)
        self.assertEqual(ps.pop("maxima")["lin_vel_x"], (-1.5, 7.0))
        self.assertEqual(pb.pop("maxima")["lin_vel_x"], (-1.5, 5.5))
        for k in ("x_band_demote_err", "x_band_min_windows", "x_band_floor"):
            ps.pop(k)
        self.assertEqual(ps, pb)


class TestXterra2026ActuatorCurve(unittest.TestCase):
    """Official leg curve in the test tools: motoring measured, braking = the curve flipped (Review Meet 1);
    ``xterra2026_dcbrake`` keeps best_s2's DC braking for comparisons."""

    def _models(self):
        import argparse, sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import _actuator as A
        names = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint"]
        ns = lambda m: argparse.Namespace(actuator_model=m, actuator_report=False)
        return A, A.ActuatorModel(names, [40, 40, 80, 14], None, ns("auto")), A.ActuatorModel(names, [40, 40, 80, 14], None, ns("xterra2026"))

    def test_curve_points(self):
        import numpy as np
        A, dc, xt = self._models()
        f = lambda w: min(38.71, 53.34 - 0.9759 * w - 0.04997 * w * w)
        for w in (0.0, 5.0, 9.9, 15.0, 20.0):
            _, hi = xt.limits(np.array([w, w, w / 2, 0.0]))
            self.assertAlmostEqual(hi[1], max(f(w), 0.0), places=4)          # thigh
            self.assertAlmostEqual(hi[2], 2 * max(f(w), 0.0), places=4)      # knee: 2x torque at half speed
        _, hi = xt.limits(np.array([24.4, 24.4, 12.2, 0.0]))
        self.assertEqual((hi[1], hi[2]), (0.0, 0.0))                          # past zero-torque speed

    def test_braking_and_wheels_unchanged_default_untouched(self):
        import argparse
        import numpy as np
        A, dc, xt = self._models()
        dq = np.array([8.0, 8.0, 8.0, 30.0])
        lo_dc, hi_dc = dc.limits(dq); lo_xt, hi_xt = xt.limits(dq)
        np.testing.assert_allclose(lo_xt[:3], -hi_xt[:3])                   # braking = the flipped curve
        self.assertEqual((lo_dc[3], hi_dc[3]), (lo_xt[3], hi_xt[3]))          # wheel untouched
        lo, hi = xt.limits(-dq)                                               # backward motoring mirrored
        self.assertAlmostEqual(lo[1], -hi_xt[1], places=6)
        names = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint"]
        db = A.ActuatorModel(names, [40, 40, 80, 14], None,
                             argparse.Namespace(actuator_model="xterra2026_dcbrake", actuator_report=False))
        lo_db, _ = db.limits(dq)
        self.assertTrue(np.allclose(lo_dc[:3], lo_db[:3]))                    # dcbrake: braking = DC law
        self.assertEqual(dc.law, "auto")
