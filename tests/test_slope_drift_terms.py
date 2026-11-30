"""Pure helpers of the curriculum-v2 slope / heading-drift terms (CURRICULUM_V2_PLAN.md 4.7, 4.8;
xterra_loco/mjlab/tasks/velocity/mdp/slope_drift_terms.py). CPU, < 5 s."""

from __future__ import annotations

import math

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import slope_drift_terms as sd


def _plane_points(gx, gy, a=0.3, n_env=None, r=60, noise=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    gx = torch.as_tensor(gx, dtype=torch.float64).reshape(-1)
    gy = torch.as_tensor(gy, dtype=torch.float64).reshape(-1)
    n = gx.shape[0]
    xy = (torch.rand(n, r, 2, generator=g, dtype=torch.float64) - 0.5) * 1.6
    z = a + gx[:, None] * xy[..., 0] + gy[:, None] * xy[..., 1]
    z = z + noise * torch.randn(n, r, generator=g, dtype=torch.float64)
    return torch.cat([xy, z.unsqueeze(-1)], dim=-1)


class TestPlaneGradient:
    def test_recovers_known_plane_with_noise_and_nans(self):
        gx = torch.tensor([0.0, 0.2, -0.47, 0.1])
        gy = torch.tensor([0.0, -0.3, 0.05, 0.47])
        p = _plane_points(gx, gy, noise=0.005)
        p[:, :7, 2] = float("nan")          # rays that missed
        p[1, 10:15, 0] = float("inf")
        out = sd.plane_gradient(p)
        assert out.shape == (4, 2)
        torch.testing.assert_close(out[:, 0], gx.double(), atol=0.02, rtol=0)
        torch.testing.assert_close(out[:, 1], gy.double(), atol=0.02, rtol=0)

    def test_exact_plane_float32(self):
        p = _plane_points([0.25], [-0.1]).float()
        out = sd.plane_gradient(p)
        torch.testing.assert_close(out, torch.tensor([[0.25, -0.1]]), atol=1e-4, rtol=0)

    def test_degenerate_inputs_give_zeros(self):
        all_nan = torch.full((1, 20, 3), float("nan"))
        two_pts = _plane_points([0.3], [0.3], r=20)
        two_pts[:, 2:, :] = float("nan")     # only 2 valid points
        collinear = torch.zeros(1, 20, 3)
        collinear[0, :, 0] = torch.linspace(-1, 1, 20)   # all on the x axis: y spread 0
        collinear[0, :, 2] = 0.5 * collinear[0, :, 0]
        for p in (all_nan, two_pts, collinear):
            out = sd.plane_gradient(p.float())
            assert torch.isfinite(out).all()
            assert torch.equal(out, torch.zeros(1, 2))


class TestDownhillSpeed:
    def test_sign_and_magnitude(self):
        grad = torch.tensor([[0.4, 0.0], [0.4, 0.0], [0.0, -0.3]])   # z rises with +x; z falls with +y
        v = torch.tensor([[-1.0, 0.0],    # moving to -x = downhill: 1.0
                          [1.0, 0.0],     # uphill: 0
                          [0.5, 2.0]])    # downhill is +y: 2.0
        out = sd.downhill_speed_value(v, grad)
        torch.testing.assert_close(out, torch.tensor([1.0, 0.0, 2.0]))
        assert (out >= 0).all()

    def test_flat_ground_cutoff(self):
        tiny = math.tan(math.radians(1.0))
        grad = torch.tensor([[tiny, 0.0], [sd.MIN_GRADE * 1.01, 0.0]])
        v = torch.tensor([[-3.0, 0.0], [-3.0, 0.0]])
        out = sd.downhill_speed_value(v, grad)
        assert out[0] == 0.0 and out[1] == pytest.approx(3.0)
        assert sd.MIN_GRADE == pytest.approx(math.tan(math.radians(2.0)))
        assert sd.downhill_speed_value(v[:1], torch.zeros(1, 2)).item() == 0.0


class TestWrapPi:
    def test_range_and_values(self):
        a = torch.tensor([0.0, math.pi / 2, 3 * math.pi / 2, -3 * math.pi / 2, 7.0, -7.0, 4 * math.pi + 0.1])
        w = sd.wrap_pi(a)
        assert ((w >= -math.pi) & (w < math.pi)).all()
        torch.testing.assert_close(w, torch.tensor([0.0, math.pi / 2, -math.pi / 2, math.pi / 2,
                                                    7.0 - 2 * math.pi, -7.0 + 2 * math.pi, 0.1]), atol=1e-5, rtol=0)
        torch.testing.assert_close(torch.cos(w), torch.cos(a), atol=1e-5, rtol=0)


class TestLatch:
    def _step(self, psi, lat, yaw, quiet, relatch=False):
        return sd.latch_update(psi, lat, torch.tensor([yaw]), torch.tensor([quiet]), torch.tensor([relatch]))

    def test_follow_hold_relatch(self):
        psi, lat = torch.zeros(1), torch.zeros(1, dtype=torch.bool)
        psi, lat = self._step(psi, lat, 0.3, True)          # never set: latch now
        assert psi.item() == pytest.approx(0.3) and lat.all()
        psi, lat = self._step(psi, lat, 0.35, True)         # quiet: hold
        assert psi.item() == pytest.approx(0.3)
        for y in (0.5, 0.8, 1.1):                            # yaw commanded: follow the heading
            psi, lat = self._step(psi, lat, y, False)
            assert psi.item() == pytest.approx(y)
        psi, lat = self._step(psi, lat, 1.2, True)          # command went quiet: holds the last commanded heading
        assert psi.item() == pytest.approx(1.1)
        psi, lat = self._step(psi, lat, 1.4, True)
        assert psi.item() == pytest.approx(1.1)
        psi, lat = self._step(psi, lat, -2.0, True, relatch=True)   # reset / resample
        assert psi.item() == pytest.approx(-2.0)

    def test_vectorised_per_env(self):
        psi = torch.tensor([0.1, 0.2, 0.3])
        lat = torch.tensor([True, True, False])
        yaw = torch.tensor([1.0, 2.0, 3.0])
        quiet = torch.tensor([True, False, True])
        relatch = torch.tensor([False, False, False])
        psi2, lat2 = sd.latch_update(psi, lat, yaw, quiet, relatch)
        torch.testing.assert_close(psi2, torch.tensor([0.1, 2.0, 3.0]))
        assert lat2.all()


class TestLateralDrift:
    def test_value(self):
        psi = torch.tensor([0.0, 0.0, math.pi / 2, math.pi / 4])
        v = torch.tensor([[3.0, 0.0],     # straight along heading: 0
                          [3.0, -0.4],    # sideways 0.4
                          [0.2, 5.0],     # heading +y, x is sideways: 0.2
                          [1.0, 1.0]])    # along 45 deg heading: 0
        out = sd.lateral_drift_value(v, psi)
        torch.testing.assert_close(out, torch.tensor([0.0, 0.4, 0.2, 0.0]), atol=1e-6, rtol=0)
        assert (out >= 0).all()


class TestUnlockStep:
    def test_fires_after_hold_iters_and_resets_on_miss(self):
        st = {"ok_since": -1}
        hold = 5
        fired = [sd.unlock_step(st, it, True, hold) for it in range(0, hold - 1)]
        assert not any(fired)
        assert sd.unlock_step(st, hold - 1, True, hold)      # iterations 0 .. hold-1 = exactly hold iterations
        st = {"ok_since": -1}
        for it in range(4):
            assert not sd.unlock_step(st, it, True, hold)
        assert not sd.unlock_step(st, 4, False, hold)       # miss: streak restarts
        assert st["ok_since"] == -1
        for it in range(5, 4 + hold):
            assert not sd.unlock_step(st, it, True, hold)
        assert sd.unlock_step(st, 4 + hold, True, hold)

    def test_iteration_counter_reset_restarts_streak(self):
        st = {"ok_since": 1000}                              # warm start reset the iteration counter
        assert not sd.unlock_step(st, 3, True, 5)
        assert st["ok_since"] == 3

    def test_hold_zero_fires_immediately(self):
        assert sd.unlock_step({}, 7, True, 0)
