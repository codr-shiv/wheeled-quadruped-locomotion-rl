"""CPU-only tests for the pure helpers in scripts/deploy_audit.py (no rollout is run)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import deploy_audit as da  # noqa: E402


class TestCommands(unittest.TestCase):
    def test_ramp_reaches_target_after_one_second(self):
        f = da.ramp(3.0, t0=1.0, t_ramp=1.0, wz=0.5)
        self.assertEqual(f(0.5), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(f(1.5)[0], 1.5)
        self.assertEqual(f(5.0), (3.0, 0.0, 0.5))

    def test_steps_are_piecewise_constant(self):
        f = da.steps((2.0, (2.0, 0.0, 0.0)), (6.0, (0.0, 0.0, 0.0)))
        self.assertEqual(f(1.99), (0.0, 0.0, 0.0))
        self.assertEqual(f(2.0), (2.0, 0.0, 0.0))
        self.assertEqual(f(6.5), (0.0, 0.0, 0.0))


class TestSettleTime(unittest.TestCase):
    def test_settles_after_spike(self):
        t = np.arange(0, 5, 0.02)
        tilt = np.where((t > 1.0) & (t < 1.6), 0.3, 0.02)
        self.assertAlmostEqual(da.settle_time(t, tilt, 1.0, 0.1, hold=0.5), 0.6, places=1)

    def test_never_settles(self):
        t = np.arange(0, 3, 0.02)
        self.assertEqual(da.settle_time(t, np.full_like(t, 0.2), 1.0, 0.1), float("inf"))


class TestThresholds(unittest.TestCase):
    def test_every_threshold_has_a_source(self):
        for k, (v, src) in da.THRESH.items():
            self.assertIsInstance(v, (int, float), k)
            self.assertGreater(len(src), 10, k)

    def test_literature_values(self):
        self.assertAlmostEqual(da.thr("fall_tilt_rad"), math.radians(70))
        self.assertEqual(da.thr("tilt_rad"), 0.10)   # CaT orientation
        self.assertEqual(da.thr("hip_rad"), 0.20)    # CaT hip
        self.assertEqual(da.thr("viol_frac"), 0.025)  # Kim et al.
        self.assertEqual(da.thr("track_rel"), 0.20)  # Lee et al.


def _metrics(**kw):
    m = {"fell": False, "t_fall": None, "n": 100, "self_contact_ticks": 0, "ground_touch_ticks": 0,
         "min_self_clear_m": 0.03, "min_clear_pair": None, "height_mean_dev_m": 0.01, "height_std_m": 0.005,
         "orth_vel_mean": 0.05, "tilt_rms_rad": 0.02, "roll_p95_rad": 0.02, "hip_p95_rad": 0.05,
         "leg_dev_max_rad": 0.05, "joint_speed_viol": 0.0, "torque_viol": 0.0, "target_rate_viol": 0.0,
         "joint_acc_viol": 0.0, "wheel_force_viol": 0.0, "wheel_lift_frac": 0.0,
         "front_wheel_ahead_of_com_min_m": 0.2, "front_wheel_behind_hip_max_m": 0.0,
         "track_err_rel": {"vx": 0.05}, "idle_axis_abs": {"vy": 0.01, "wz": 0.01}}
    m.update(kw)
    return m


class TestChecks(unittest.TestCase):
    def _sc(self, name):
        return next(s for s in da.battery() if s.name == name)

    def test_clean_slow_run_passes(self):
        cs = da.checks_for(self._sc("fwd_2mps"), _metrics())
        self.assertTrue(all(c["pass"] for c in cs), [c for c in cs if not c["pass"]])

    def test_self_clearance_fails_below_gap(self):
        cs = da.checks_for(self._sc("fwd_2mps"), _metrics(min_self_clear_m=0.01))
        self.assertFalse(next(c for c in cs if c["rule"] == "self-clearance gap")["pass"])

    def test_leg_use_above_wheel_limit_needs_tracking(self):
        sc = self._sc("fwd_5mps")
        ok = da.checks_for(sc, _metrics(wheel_lift_frac=0.5, track_err_rel={"vx": 0.1}))
        bad = da.checks_for(sc, _metrics(wheel_lift_frac=0.5, track_err_rel={"vx": 0.4}))
        rule = "reaches the commanded speed (justifies leg use)"
        self.assertTrue(next(c for c in ok if c["rule"] == rule)["pass"])
        self.assertFalse(next(c for c in bad if c["rule"] == rule)["pass"])
        # Style checks (wheel lift, smoothness) are not applied above the wheel limit.
        self.assertFalse(any("wheel lift" in c["rule"] for c in ok))

    def test_rough_ground_gets_only_hard_checks(self):
        cs = da.checks_for(self._sc("rough10cm_2mps"), _metrics(tilt_rms_rad=0.5))
        self.assertEqual({c["rule"] for c in cs},
                         {"no fall (70 deg tilt)", "no self-contact", "self-clearance gap", "no knee/base ground touch"})

    def test_fall_short_circuits(self):
        cs = da.checks_for(self._sc("fwd_2mps"), {"fell": True, "t_fall": 1.0, "n": 1})
        self.assertEqual(len(cs), 1)
        self.assertFalse(cs[0]["pass"])


if __name__ == "__main__":
    unittest.main()
