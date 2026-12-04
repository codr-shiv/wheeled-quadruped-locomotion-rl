"""The official XTerra leg curve (flipped braking) in training and in the test tools, and the ADR core.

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

import _actuator as test_act  # noqa: E402
from xterra_loco import actuator_curves as xtc  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.xt_curve_actuator import XtCurveActuator, curve_limits  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import adr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402

JOINTS = [f"{l}_{k}_joint" for l in ("FL", "FR", "RL", "RR") for k in ("hip", "thigh", "calf")]
SAT = torch.tensor([C.EFFORT_KNEE if "calf" in j else C.EFFORT_HIP for j in JOINTS])
VNL = torch.tensor([C.KNEE_NO_LOAD_SPEED if "calf" in j else C.HIP_NO_LOAD_SPEED for j in JOINTS])
RATIO = torch.tensor([C.KNEE_REDUCTION if "calf" in j else 1.0 for j in JOINTS])


def _params(n, force_scale=1.0, noise=0.0):
    sh = (n, len(JOINTS))
    return {"saturation_effort": SAT.expand(sh).clone(), "velocity_limit_motor": VNL.expand(sh).clone(),
            "force_limit": (SAT * force_scale).expand(sh).clone(), "xt_nominal": SAT.expand(sh).clone(),
            "xt_ratio": RATIO.expand(sh).clone(), "xt_noise": torch.full(sh, float(noise))}


def _rand(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    vel = (torch.rand(n, len(JOINTS), generator=g) * 2 - 1) * 30.0
    vel[:5] = 0.0  # standstill rows
    tau = (torch.rand(n, len(JOINTS), generator=g) * 2 - 1) * 100.0
    return tau, vel


def _cmd(tau, vel):
    return type("C", (), {"position_target": tau / 40.0, "pos": torch.zeros_like(tau), "velocity_target": vel,
                          "vel": vel, "effort_target": torch.zeros_like(tau)})()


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
        # the test tools load the SAME file by path (Terrain.py workers shadow the xterra_loco package)
        self.assertEqual(Path(test_act._xtc.__file__).resolve(), Path(xtc.__file__).resolve())
        w = np.linspace(-30, 30, 121)
        for r in (1.0, 2.0):
            np.testing.assert_array_equal(test_act.xt2026_motoring(w, r), xtc.motoring_np(w, r))

    def test_path_constants_equal_imported_constants(self):
        c = xtc.constants()
        for n in ("XT_PLATEAU", "XT_C0", "XT_C1", "XT_C2", "XT_ZERO_SPEED", "XT_BRAKING", "EFFORT_HIP", "EFFORT_KNEE",
                  "KNEE_REDUCTION", "HIP_NO_LOAD_SPEED", "KNEE_NO_LOAD_SPEED", "WHEEL_NO_LOAD_SPEED", "STANCE_HEIGHT"):
            self.assertEqual(getattr(c, n), getattr(C, n), n)

    def test_coefficients_come_from_the_constants(self):
        self.assertEqual(xtc.coeffs(), (C.XT_PLATEAU, C.XT_C0, C.XT_C1, C.XT_C2, C.XT_ZERO_SPEED))
        self.assertEqual(xtc.nominal()["_calf_joint"], (C.KNEE_REDUCTION, C.EFFORT_KNEE))
        self.assertEqual(xtc.nominal()["_hip_joint"], (1.0, C.EFFORT_HIP))
        self.assertEqual(xtc.braking_mode(), "flipped")


class TestTrainingLaw(unittest.TestCase):
    """XtCurveActuator: |tau| <= tau_xt(|w|) x effort scale in all four quadrants, no DC law anywhere."""

    def test_symmetric_in_all_quadrants(self):
        _, vel = _rand(2048, seed=1)
        lo, hi = curve_limits(_params(2048), vel)
        ref = torch.tensor(xtc.motoring_np(vel.numpy(), RATIO.numpy()), dtype=torch.float32)
        torch.testing.assert_close(hi, ref, atol=1e-4, rtol=0)
        torch.testing.assert_close(lo, -ref, atol=1e-4, rtol=0)

    def test_braking_is_flipped_curve_not_dc(self):
        vel = torch.full((1, len(JOINTS)), 15.0)       # hip/thigh at 15 rad/s; knee at 15 rad/s is beyond 12.15
        lo, hi = curve_limits(_params(1), vel)
        exp = float(xtc.motoring_np(15.0, 1.0))         # ~27.8 N.m
        self.assertAlmostEqual(float(hi[0, 0]), exp, places=3)
        self.assertAlmostEqual(float(lo[0, 0]), -exp, places=3)   # DC braking would allow -40
        self.assertEqual(float(hi[0, 2]), 0.0)                    # knee past its zero-torque speed
        self.assertEqual(float(lo[0, 2]), 0.0)

    def test_control_law_clamps_pd_to_the_curve(self):
        tau, vel = _rand(4096, seed=2)
        p = _params(4096)
        p["stiffness"], p["damping"] = torch.full_like(tau, 40.0), torch.zeros_like(tau)
        from mjlab.actuator.pd_actuator import pd_torque
        cmd = _cmd(tau, vel)
        got = XtCurveActuator.control_law(p, cmd)
        lo, hi = curve_limits(p, vel)
        self.assertTrue(torch.equal(got, torch.clamp(pd_torque(p["stiffness"], p["damping"], cmd), min=lo, max=hi)))

    def test_matches_test_model_xterra2026(self):
        _, vel = _rand(2048, seed=3)
        lo, hi = curve_limits(_params(2048), vel)
        args = argparse.Namespace(actuator_model="xterra2026", actuator_report=False)
        model = test_act.ActuatorModel(JOINTS, SAT.numpy(), None, args)
        for i in range(0, 2048, 97):
            rlo, rhi = model.limits(vel[i].numpy())
            np.testing.assert_allclose(hi[i].numpy(), rhi, atol=2e-4)
            np.testing.assert_allclose(lo[i].numpy(), rlo, atol=2e-4)

    def test_dcbrake_test_law_keeps_dc_braking(self):
        args = argparse.Namespace(actuator_model="xterra2026_dcbrake", actuator_report=False)
        model = test_act.ActuatorModel(JOINTS, SAT.numpy(), None, args)
        lo, hi = model.limits(np.full(len(JOINTS), 15.0))
        self.assertAlmostEqual(hi[0], float(xtc.motoring_np(15.0, 1.0)), places=5)   # SAT is float32
        self.assertAlmostEqual(lo[0], -C.EFFORT_HIP, places=5)   # SAT is float32

    def test_effort_scale_scales_the_curve(self):
        vel = torch.full((1, len(JOINTS)), 6.0)
        _, h = curve_limits(_params(1, 1.1), vel)
        np.testing.assert_allclose(h[0].numpy(), xtc.motoring_np(6.0, RATIO.numpy()) * 1.1, rtol=1e-5)

    def test_motor_noise_zero_is_identity_and_stays_on_curve(self):
        tau, vel = _rand(1024, seed=4)
        p = _params(1024)
        p["stiffness"], p["damping"] = torch.full_like(tau, 40.0), torch.zeros_like(tau)
        a = XtCurveActuator.control_law(p, _cmd(tau, vel))
        b = XtCurveActuator.control_law(p, _cmd(tau, vel))
        self.assertTrue(torch.equal(a, b))
        p["xt_noise"] = torch.full_like(tau, 0.08)
        lo, hi = curve_limits(p, vel)
        n = XtCurveActuator.control_law(p, _cmd(tau, vel))
        self.assertTrue(bool(((n >= lo - 1e-6) & (n <= hi + 1e-6)).all()))

    def test_constants_articulation_uses_the_curve(self):
        for art in (C.DHAV1W_ARTICULATION_XT, C.DHAV1W_ARTICULATION_XT_DELAYED):
            legs = [a for a in art.actuators if any("wheel" not in e for e in a.target_names_expr)]
            self.assertTrue(all(type(a).__name__ == "XtCurveActuatorCfg" for a in legs))


class TestSoftTorqueLimitPlant(unittest.TestCase):
    def test_knee_at_speed_and_braking(self):
        dq = torch.zeros(1, len(JOINTS))
        dq[0, 2] = 8.5                                  # FL calf
        tau = torch.zeros(1, len(JOINTS))
        tau[0, 2] = 30.0
        a1 = dt.plant_available_torque(SAT, RATIO, tau, dq)
        self.assertAlmostEqual(float(a1[0, 2]), float(xtc.motoring_np(8.5, 2.0)), places=3)  # 44.6 N.m
        tau[0, 2] = -30.0                               # braking: the same (flipped) curve
        a2 = dt.plant_available_torque(SAT, RATIO, tau, dq)
        self.assertAlmostEqual(float(a2[0, 2]), float(xtc.motoring_np(8.5, 2.0)), places=3)

    def test_effort_scale(self):
        tau, dq = _rand(64, seed=5)
        a = dt.plant_available_torque(SAT, RATIO, tau, dq, torch.full((64, 1), 0.85))
        b = dt.plant_available_torque(SAT, RATIO, tau, dq)
        torch.testing.assert_close(a, 0.85 * b, atol=1e-4, rtol=0)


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
