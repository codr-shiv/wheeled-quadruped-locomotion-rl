"""Convergence v2 (docs/handover/e2e_live/STD_CONVERGENCE.md): current-std anchor, std timing, action perturbation.
Defaults must reproduce the earlier behaviour exactly."""
import os
import types
import unittest

import torch

from xterra_loco.mjlab.rl import anchored_ppo as A


def _fake(scale="ref", perturb=0.0, std=(1.6, 3.3, 0.2)):
    actor = torch.nn.Module()
    actor.std_param = torch.nn.Parameter(torch.tensor(list(std)))
    f = types.SimpleNamespace(actor=actor, _std0=None, anchor_scale=scale, act_perturb=perturb, _perturb_sigma=None,
                              anchor_beta=1.0, _ref=None)
    f._std_params = lambda: [actor.std_param]
    return f


class TestAnchorScale(unittest.TestCase):
    def _loss(self, scale, cur_std, ref_std):
        f = _fake(scale)
        mu = torch.zeros(4, 2); mu_ref = torch.full((4, 2), 0.5)
        f.actor.output_mean = mu
        f.actor.output_std = torch.full((4, 2), cur_std)
        ref = types.SimpleNamespace(output_mean=mu_ref, output_std=torch.full((4, 2), ref_std))
        ref.__call__ = None
        f._ref = lambda obs, stochastic_output=True: None
        f._ref.output_mean = mu_ref  # type: ignore[attr-defined]
        f._ref.output_std = torch.full((4, 2), ref_std)  # type: ignore[attr-defined]
        batch = types.SimpleNamespace(observations=torch.zeros(4, 3))
        return float(A.AnchoredPPO._anchor_loss(f, batch, 4))

    def test_ref_default_unchanged(self):
        self.assertAlmostEqual(self._loss("ref", 0.25, 1.6), (0.5 / 1.6) ** 2, places=6)

    def test_current_keeps_pace(self):
        self.assertAlmostEqual(self._loss("current", 0.25, 1.6), (0.5 / 0.25) ** 2, places=5)   # 41x the ref version

    def test_fixed(self):
        self.assertAlmostEqual(self._loss("0.5", 0.25, 1.6), 1.0, places=6)


class TestPerturb(unittest.TestCase):
    def test_sigma_keeps_total_noise(self):
        f = _fake(perturb=1.0)
        A.AnchoredPPO._update_perturb_sigma(f)                        # at the start: s = s0 -> no extra noise
        self.assertTrue(torch.allclose(f._perturb_sigma, torch.zeros(3)))
        with torch.no_grad():
            f.actor.std_param.copy_(torch.tensor([0.25, 0.25, 0.2]))
        A.AnchoredPPO._update_perturb_sigma(f)
        s0 = torch.tensor([1.6, 3.3, 0.2]); s = torch.tensor([0.25, 0.25, 0.2])
        self.assertTrue(torch.allclose(f._perturb_sigma ** 2 + s ** 2, s0 ** 2, atol=1e-5))   # total variance = start

    def test_off_by_default(self):
        f = _fake(perturb=0.0)
        A.AnchoredPPO._update_perturb_sigma(f)
        self.assertIsNone(f._perturb_sigma)


class TestDefaults(unittest.TestCase):
    def test_env_defaults(self):
        for k in ("XT_ANCHOR_SCALE", "XT_STD_TIMING", "XT_ACT_PERTURB"):
            self.assertNotIn(k, os.environ, f"{k} must not leak into tests")
        src = open(A.__file__).read()
        self.assertIn('os.environ.get("XT_ANCHOR_SCALE", "ref")', src)
        self.assertIn('os.environ.get("XT_STD_TIMING", "before")', src)
        self.assertIn('os.environ.get("XT_ACT_PERTURB", "0")', src)


if __name__ == "__main__":
    unittest.main()
