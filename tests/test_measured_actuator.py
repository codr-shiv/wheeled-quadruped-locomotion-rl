"""xTerra's measured leg torque-speed curve (2026-11-24) is what the simulator, the CG actor's
physics wrapper and the sim2sim tools all apply.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -c "import tests.test_measured_actuator as t; [getattr(t, n)() for n in dir(t) if n.startswith('test_')]"
"""

import numpy as np
import torch

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
from xterra_loco.mjlab.assets.dhav1w.measured_actuator import (
    MeasuredDcMotorActuatorCfg,
    measured_motor_clip,
    measured_torque_limit,
)


def xterra_formula(w):
    """The posted fit, hip / thigh motoring side: min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)."""
    return max(0.0, min(38.71, 53.34 - 0.9759 * w - 0.04997 * w * w)) if w < 24.3 else 0.0


def test_hip_matches_posted_fit():
    for w in (0.0, 5.0, 9.9, 12.0, 15.0, 20.0, 24.0, 24.3, 30.0):
        got = float(measured_torque_limit(torch.tensor(w), dc.EFFORT_HIP, dc.HIP_NO_LOAD_SPEED))
        assert abs(got - xterra_formula(w)) < 1e-4, (w, got)


def test_knee_is_twice_torque_half_speed():
    for w in (0.0, 2.5, 5.0, 7.5, 10.0, 12.0):
        knee = float(measured_torque_limit(torch.tensor(w), dc.EFFORT_KNEE, dc.KNEE_NO_LOAD_SPEED))
        assert abs(knee - 2.0 * xterra_formula(2.0 * w)) < 1e-3, (w, knee)


def test_braking_is_the_flipped_curve():
    w = torch.tensor([15.0, -15.0, 15.0, -15.0])
    tau = measured_motor_clip(torch.tensor([100.0, 100.0, -100.0, -100.0]), torch.tensor(dc.EFFORT_HIP),
                              torch.tensor(dc.HIP_NO_LOAD_SPEED), torch.tensor(1e3), w)
    lim = xterra_formula(15.0)
    assert torch.allclose(tau, torch.tensor([lim, lim, -lim, -lim]), atol=1e-4)


def test_numpy_and_torch_agree():
    w = np.linspace(-30, 30, 121)
    a = measured_torque_limit(w, dc.EFFORT_KNEE, dc.KNEE_NO_LOAD_SPEED)
    b = measured_torque_limit(torch.tensor(w), dc.EFFORT_KNEE, dc.KNEE_NO_LOAD_SPEED).numpy()
    assert np.allclose(a, b, atol=1e-6)


def test_leg_actuators_use_the_measured_curve():
    for cfg in (dc.DHAV1W_HIP_ACTUATOR_CFG, dc.DHAV1W_KNEE_ACTUATOR_CFG, dc.DHAV1W_HIP_DELAYED_CFG,
                dc.DHAV1W_KNEE_DELAYED_CFG):
        assert isinstance(cfg, MeasuredDcMotorActuatorCfg)
    assert not isinstance(dc.DHAV1W_WHEEL_ACTUATOR_CFG, MeasuredDcMotorActuatorCfg)
    assert abs(dc.EFFORT_KNEE - 77.42) < 1e-6 and abs(dc.KNEE_NO_LOAD_SPEED - 12.15) < 1e-6


def test_physics_wrapper_uses_the_same_curve():
    from xterra_loco.mjlab.rl.cg_physics import PhysicsWrapper

    ph = PhysicsWrapper(frames=1)
    qd = torch.tensor([[0.0, 15.0, 7.5, 0.0] * 4])
    want = measured_motor_clip(torch.full((1, 16), 1e3), ph.sat, ph.vlim, ph.flim, qd)
    leg = ~ph.is_wheel
    assert torch.allclose(want[0, leg][1], torch.tensor(xterra_formula(15.0)), atol=1e-4)
    assert torch.allclose(want[0, leg][2], torch.tensor(2.0 * xterra_formula(15.0)), atol=1e-3)
