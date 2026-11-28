"""Stage 1 of DEPLOYABILITY_RESEARCH.md section 12: the official XTerra leg curve in training, and ADR.

Run: python -m unittest tests/test_xt_curve.py
"""

import argparse
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from mjlab.actuator.dc_actuator import DcMotorActuator, dc_motor_clip  # noqa: E402

import _actuator as test_act  # noqa: E402
from xterra_loco import actuator_curves as xtc  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.xt_curve_actuator import XtCurveDcMotorActuator, blended_limits  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import adr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402

JOINTS = [f"{l}_{k}_joint" for l in ("FL", "FR", "RL", "RR") for k in ("hip", "thigh", "calf")]
SAT = torch.tensor([80.0 if "calf" in j else 40.0 for j in JOINTS])
VNL = torch.tensor([9.5157 if "calf" in j else 19.0315 for j in JOINTS])
RATIO = torch.tensor([2.0 if "calf" in j else 1.0 for j in JOINTS])


def _params(n, alpha, force_scale=1.0):
    sh = (n, len(JOINTS))
    return {"saturation_effort": SAT.expand(sh).clone(), "velocity_limit_motor": VNL.expand(sh).clone(),
            "force_limit": (SAT * force_scale).expand(sh).clone(), "xt_nominal": SAT.expand(sh).clone(),
            "xt_ratio": RATIO.expand(sh).clone(), "xt_alpha": torch.full(sh, float(alpha)),
            "xt_noise": torch.zeros(sh)}


def _rand(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    vel = (torch.rand(n, len(JOINTS), generator=g) * 2 - 1) * 30.0
    vel[:5] = 0.0  # standstill rows
    tau = (torch.rand(n, len(JOINTS), generator=g) * 2 - 1) * 100.0
    return tau, vel


class TestCurveTable(unittest.TestCase):
    def test_points_from_the_organisers_post(self):
        self.assertAlmostEqual(float(xtc.motoring_np(0.0, 1.0)), 38.71, places=6)       # plateau
        self.assertAlmostEqual(float(xtc.motoring_np(9.9, 1.0)), 38.71, delta=0.2)       # corner ~9.9 rad/s
        self.assertLess(float(xtc.motoring_np(24.3, 1.0)), 0.2)                          # zero at 24.3
        self.assertEqual(float(xtc.motoring_np(26.0, 1.0)), 0.0)
        self.assertAlmostEqual(float(xtc.motoring_np(0.0, 2.0)), 77.42, places=6)       # knee: 2x torque
        self.assertAlmostEqual(float(xtc.motoring_np(8.5, 2.0)), 2 * float(xtc.motoring_np(17.0, 1.0)), places=9)
        self.assertEqual(float(xtc.motoring_np(-5.0, 1.0)), float(xtc.motoring_np(5.0, 1.0)))  # mirrored

    def test_torch_and_numpy_agree(self):
        w = np.linspace(-30, 30, 601)
        for r in (1.0, 2.0):
            a = xtc.motoring_np(w, r)
            b = xtc.motoring_torch(torch.tensor(w, dtype=torch.float64), r).numpy()
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def test_test_tools_use_the_shared_table(self):
        self.assertIs(test_act.xt2026_motoring, xtc.motoring_np)
        self.assertIs(test_act.XT2026_NOMINAL, xtc.NOMINAL)


class TestBlendedLaw(unittest.TestCase):
    def test_alpha0_bit_identical_to_dc_motor_clip(self):
        tau, vel = _rand(4096)
        for fs in (1.0, 0.85, 1.15):
            p = _params(4096, 0.0, fs)
            cmd = type("C", (), {"position_target": tau / 40.0, "pos": torch.zeros_like(tau), "velocity_target": vel,
                                 "vel": vel, "effort_target": torch.zeros_like(tau)})()
            p["stiffness"], p["damping"] = torch.full_like(tau, 40.0), torch.zeros_like(tau)
            got = XtCurveDcMotorActuator.control_law(p, cmd)   # the actual training law
            ref = DcMotorActuator.control_law(p, cmd)              # mjlab's DC law, same inputs
            self.assertTrue(torch.equal(got, ref), f"force scale {fs}")
            ref2 = dc_motor_clip(tau, p["saturation_effort"], p["velocity_limit_motor"], p["force_limit"], vel)
            lo, hi = blended_limits(p, vel)
            self.assertTrue(torch.equal(torch.clamp(tau, min=lo, max=hi), ref2))

    def test_alpha1_matches_test_model_xterra2026(self):
        tau, vel = _rand(2048, seed=1)
        lo, hi = blended_limits(_params(2048, 1.0), vel)
        args = argparse.Namespace(actuator_model="xterra2026", actuator_report=False)
        model = test_act.ActuatorModel(JOINTS, SAT.numpy(), None, args)
        for i in range(0, 2048, 97):
            rlo, rhi = model.limits(vel[i].numpy())
            np.testing.assert_allclose(hi[i].numpy(), rhi, atol=2e-4)
            np.testing.assert_allclose(lo[i].numpy(), rlo, atol=2e-4)

    def test_braking_side_unchanged_any_alpha(self):
        _, vel = _rand(1024, seed=2)
        dlo, dhi = blended_limits(_params(1024, 0.0), vel)
        for a in (0.3, 0.7, 1.0):
            lo, hi = blended_limits(_params(1024, a), vel)
            pos, neg = vel > 0, vel < 0
            self.assertTrue(torch.equal(lo[pos], dlo[pos]))   # moving forward: negative torque brakes
            self.assertTrue(torch.equal(hi[neg], dhi[neg]))   # moving backward: positive torque brakes

    def test_blend_is_linear_in_alpha(self):
        _, vel = _rand(512, seed=3)
        _, h0 = blended_limits(_params(512, 0.0), vel)
        _, h1 = blended_limits(_params(512, 1.0), vel)
        _, hh = blended_limits(_params(512, 0.5), vel)
        m = vel >= 0
        torch.testing.assert_close(hh[m], 0.5 * (h0[m] + h1[m]), atol=1e-4, rtol=0)

    def test_effort_scale_scales_the_official_curve(self):
        vel = torch.full((1, len(JOINTS)), 6.0)
        _, h = blended_limits(_params(1, 1.0, 1.1), vel)
        np.testing.assert_allclose(h[0].numpy(), (xtc.motoring_np(6.0, RATIO.numpy()) * 1.1), rtol=1e-5)


class TestSoftTorqueLimitPlant(unittest.TestCase):
    def test_alpha0_equals_dc_available_torque(self):
        tau, dq = _rand(2048, seed=4)
        a0 = dt.plant_available_torque(SAT, VNL, RATIO, torch.zeros(2048, 1), tau, dq)
        ref = dt.available_torque(SAT, VNL, tau, dq)
        torch.testing.assert_close(a0, ref, atol=1e-4, rtol=0)

    def test_alpha1_knee_at_speed(self):
        dq = torch.zeros(1, len(JOINTS))
        dq[0, 2] = 8.5                                  # FL calf, motoring forward
        tau = torch.zeros(1, len(JOINTS))
        tau[0, 2] = 30.0
        a1 = dt.plant_available_torque(SAT, VNL, RATIO, torch.ones(1, 1), tau, dq)
        self.assertAlmostEqual(float(a1[0, 2]), float(xtc.motoring_np(8.5, 2.0)), places=3)  # 44.6 N.m


class TestAdrCore(unittest.TestCase):
    DIMS = {"a": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 1.0, "delta": 0.1},
            "k": {"nominal": 1.0, "lim_lo": 0.75, "lim_hi": 1.25, "delta": 0.05}}

    def test_starts_as_a_point_at_nominal(self):
        st = adr.new_state(self.DIMS)
        for d in st["dims"].values():
            self.assertEqual(d["lo"], d["nominal"])
            self.assertEqual(d["hi"], d["nominal"])
        self.assertEqual(set(adr.movable_sides(st)), {("a", "hi"), ("k", "lo"), ("k", "hi")})

    def test_widen_hold_narrow(self):
        st = adr.new_state(self.DIMS)
        self.assertEqual(adr.record(st, "a", "hi", [1.0] * 10, m=10, t_lo=0.5, t_hi=0.9), ["widen"])
        self.assertAlmostEqual(st["dims"]["a"]["hi"], 0.1)
        self.assertEqual(adr.record(st, "a", "hi", [1.0] * 7 + [0.0] * 3, m=10, t_lo=0.5, t_hi=0.9), ["hold"])
        self.assertEqual(adr.record(st, "a", "hi", [0.0] * 10, m=10, t_lo=0.5, t_hi=0.9), ["narrow"])
        self.assertAlmostEqual(st["dims"]["a"]["hi"], 0.0)
        self.assertEqual(adr.record(st, "a", "hi", [0.0] * 10, m=10, t_lo=0.5, t_hi=0.9), ["narrow"])
        self.assertEqual(st["dims"]["a"]["hi"], 0.0)            # never crosses the nominal

    def test_buffer_waits_for_m_and_clears(self):
        st = adr.new_state(self.DIMS)
        self.assertEqual(adr.record(st, "a", "hi", [1.0] * 239, m=240, t_lo=0.5, t_hi=0.9), [])
        self.assertEqual(len(st["dims"]["a"]["buf_hi"]), 239)
        self.assertEqual(adr.record(st, "a", "hi", [1.0], m=240, t_lo=0.5, t_hi=0.9), ["widen"])
        self.assertEqual(len(st["dims"]["a"]["buf_hi"]), 0)

    def test_lower_side_widens_downward_and_limits_hold(self):
        st = adr.new_state(self.DIMS)
        for _ in range(10):
            adr.record(st, "k", "lo", [1.0] * 4, m=4, t_lo=0.5, t_hi=0.9)
            adr.record(st, "a", "hi", [1.0] * 4, m=4, t_lo=0.5, t_hi=0.9)
        self.assertAlmostEqual(st["dims"]["k"]["lo"], 0.75)
        self.assertEqual(st["dims"]["k"]["hi"], 1.0)
        self.assertAlmostEqual(st["dims"]["a"]["hi"], 1.0)
        adr.record(st, "a", "hi", [1.0] * 4, m=4, t_lo=0.5, t_hi=0.9)
        self.assertAlmostEqual(st["dims"]["a"]["hi"], 1.0)       # capped at the limit
        for _ in range(20):                                     # no float drift off the Delta grid
            adr.record(st, "a", "hi", [0.0] * 4, m=4, t_lo=0.5, t_hi=0.9)
            adr.record(st, "a", "hi", [1.0] * 4, m=4, t_lo=0.5, t_hi=0.9)
        self.assertEqual(round(st["dims"]["a"]["hi"] / 0.1, 9) % 1, 0)

    def test_entropy_is_mean_log_width(self):
        st = adr.new_state(self.DIMS)
        self.assertTrue(math.isnan(adr.entropy(st)))
        st["dims"]["a"]["hi"] = 0.5
        st["dims"]["k"]["lo"], st["dims"]["k"]["hi"] = 0.9, 1.1
        self.assertAlmostEqual(adr.entropy(st), (math.log(0.5) + math.log(0.2)) / 2)


class TestAdrRelativeAndReconcile(unittest.TestCase):
    DIMS = TestAdrCore.DIMS

    def test_relative_pairs_ratio_of_sums(self):
        st = adr.new_state(self.DIMS)
        # edge as good as the reference (0.7 vs 0.7) -> ratio 1.0 >= 0.95 -> widen
        pairs = [(1.0, 0.7)] * 7 + [(0.0, 0.7)] * 3
        self.assertEqual(adr.record(st, "a", "hi", pairs, m=10, t_lo=0.8, t_hi=0.95), ["widen"])
        # edge much worse than the reference -> narrow
        pairs = [(1.0, 0.9)] * 5 + [(0.0, 0.9)] * 5
        self.assertEqual(adr.record(st, "a", "hi", pairs, m=10, t_lo=0.8, t_hi=0.95), ["narrow"])

    def test_reconcile_pins_and_clips(self):
        st = adr.new_state(self.DIMS)
        st["dims"]["a"]["hi"] = 0.7
        st["dims"]["a"]["buf_hi"] = [1.0] * 5
        adr.reconcile(st, {"a": {"nominal": 1.0, "lim_lo": 1.0, "lim_hi": 1.0, "delta": 0.1}})
        d = st["dims"]["a"]
        self.assertEqual((d["lo"], d["hi"]), (1.0, 1.0))
        self.assertEqual(d["buf_hi"], [])
        self.assertNotIn("k", st["dims"])
        self.assertEqual(adr.movable_sides(st), [])

    def test_reconcile_unchanged_is_noop(self):
        st = adr.new_state(self.DIMS)
        st["dims"]["k"]["lo"] = 0.85
        st["dims"]["k"]["buf_lo"] = [1.0]
        adr.reconcile(st, self.DIMS)
        self.assertEqual(st["dims"]["k"]["lo"], 0.85)
        self.assertEqual(st["dims"]["k"]["buf_lo"], [1.0])


if __name__ == "__main__":
    unittest.main()


# --- stage 4 fix 10: gated wide x-tracking kernel ---------------------------------------------------------------
def test_wide_x_kernel_gated_bounded_and_monotone():
    import torch
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_terms import wide_x_kernel_value
    v = torch.linspace(0.0, 6.5, 66)
    k = wide_x_kernel_value(v, torch.full_like(v, 6.5), std=2.0, v0=3.44)
    assert torch.all(k[1:] >= k[:-1])                    # rises all the way to the command: no valley
    assert float(k.max()) <= 1.0 and abs(float(k[-1]) - 1.0) < 1e-6
    # slope across the measured valley (3.4 -> 4.3 m/s at a 5.5 command): weight 3 pays > 0.5 per m/s
    a = wide_x_kernel_value(torch.tensor([3.4, 4.3]), torch.tensor([5.5, 5.5]), std=2.0, v0=3.44)
    assert 3.0 * float(a[1] - a[0]) / 0.9 > 0.5
    # zero at and below the wheel limit (no change to low-speed behaviour)
    low = wide_x_kernel_value(torch.tensor([1.0, 3.0, 3.4]), torch.tensor([2.0, 3.44, 3.0]), std=2.0, v0=3.44)
    assert torch.all(low == 0)


# --- stage 4 fix 11: minimum front-wheel gap ----------------------------------------------------------------------
def test_front_wheel_gap_zero_at_nominal_and_one_at_midline():
    import torch
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_terms import front_wheel_gap_value
    v = front_wheel_gap_value(torch.tensor([0.198, 0.15, 0.10, 0.044, 0.0]), torch.tensor([-0.198, -0.15, -0.05, -0.048, 0.0]), 0.30)
    assert float(v[0]) == 0.0 and float(v[1]) == 0.0          # nominal 0.396 m and 0.30 m: no cost
    assert 0.0 < float(v[2]) < float(v[3]) < float(v[4]) == 1.0 # rises as the wheels close in, 1 at the midline


# --- stage 5: per-episode actuator lag ---------------------------------------------------------------------------
def test_actuator_lag_sampling_bounds_and_low_share():
    import torch
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_terms import sample_actuator_lags
    g = torch.Generator().manual_seed(0)
    lags = sample_actuator_lags(200000, 8, 0.4, 4, "cpu", g)
    assert int(lags.min()) == 1 and int(lags.max()) == 8          # 5-40 ms, never 0, never above the ceiling
    share_hi = float((lags >= 5).float().mean())                   # only the 0.6 "ceiling" robots can exceed 20 ms
    assert abs(share_hi - 0.6 * 4 / 8) < 0.01
    lags5 = sample_actuator_lags(100000, 5, 0.4, 4, "cpu", g)       # step 5.1: ceiling 25 ms
    assert int(lags5.max()) == 5
