"""Heading hold inside final.pt (scripts/export_deploy.py HeadingHoldPolicy; user request 2026-12-03)."""
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import export_deploy as ed  # noqa: E402


class Echo(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :18]


def step(vx=3.0, wz=0.0, yaw_rate=0.0, start=False):
    o = torch.zeros(1, 360)
    o[:, 0:18:3] = vx
    o[:, 2:18:3] = wz
    if not start:
        o[:, 35] = yaw_rate * 0.25
        o[:, 20] = 0.01            # not a backfilled frame
    return o


class TestHeadingHold(unittest.TestCase):
    def setUp(self):
        self.p = torch.jit.script(ed.HeadingHoldPolicy(Echo(), k=2.0, wz_lim=1.5))

    def test_corrects_drift(self):
        self.p(step(start=True))
        for _ in range(50):
            out = self.p(step(yaw_rate=0.1))
        self.assertAlmostEqual(float(out[0, 17]), -2.0 * 0.100, places=3)
        self.assertTrue(torch.all(out[0, 2:18:3] < 0))

    def test_user_yaw_passes_through(self):
        self.p(step(start=True))
        out = self.p(step(wz=0.8, yaw_rate=0.3))
        self.assertTrue(torch.all(out[0, 2:18:3] == 0.8))

    def test_inactive_at_zero_speed(self):
        self.p(step(vx=0.0, start=True))
        for _ in range(20):
            out = self.p(step(vx=0.0, yaw_rate=0.2))
        self.assertTrue(torch.all(out == 0))

    def test_shipped_final_pt(self):
        if not (REPO / "final.pt").exists():
            self.skipTest("no policy shipped at the root yet (S0 -> s75 done; the s75 fine-tune export is pending)")
        m = torch.jit.load(str(REPO / "final.pt"))
        c = m.inner.inner
        self.assertEqual(c.lo[:3].tolist(), [-1.5, -1.0, -1.5])
        self.assertEqual(c.hi[:3].tolist(), [7.0, 1.0, 1.5])
        self.assertEqual(float(m.inner.k), 2.0)


if __name__ == "__main__":
    unittest.main()
