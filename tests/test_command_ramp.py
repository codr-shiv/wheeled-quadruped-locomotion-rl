"""CommandRampPolicy (scripts/export_deploy.py --cmd-ramp, user 2026-12-05): (vx, vy) slew-rate limit inside final.pt,
ramp from rest at an episode start, history frames from the wrapper's own outputs, wz untouched."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from export_deploy import CommandRampPolicy  # noqa: E402


class Echo(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, :18]


class TestCommandRamp(unittest.TestCase):
    def test_ramp_from_rest(self):
        p = torch.jit.script(CommandRampPolicy(Echo(), acc=3.0))
        x = torch.zeros(1, 360)
        x[0, 0:18:3] = 6.0
        x[0, 2:18:3] = 0.5                     # wz
        out = p(x)                             # backfilled first observation: episode start
        self.assertAlmostEqual(float(out[0, 15]), 0.06, places=5)
        for t in range(99):
            o = x.clone()
            o[0, 35] = 0.01 * (t + 1)          # gyro differs between frames: not an episode start
            out = p(o)
        self.assertAlmostEqual(float(out[0, 15]), 6.0, places=4)   # 100 ticks x 0.06 = 6.0 m/s after 2 s
        self.assertTrue(torch.allclose(out[0, 2:18:3], torch.full((6,), 0.5)))   # wz untouched
        vx = out[0, 0:18:3]
        self.assertTrue(bool((vx[1:] >= vx[:-1]).all()))           # history = the wrapper's own rising ramp

    def test_slew_down_and_reset(self):
        p = torch.jit.script(CommandRampPolicy(Echo(), acc=3.0))
        x = torch.zeros(1, 360)
        p(x)
        for t in range(200):
            o = x.clone(); o[0, 15] = 4.0; o[0, 35] = 0.01 * (t + 1)
            p(o)
        o = x.clone(); o[0, 15] = 0.0; o[0, 35] = 0.5
        self.assertAlmostEqual(float(p(o)[0, 15]), 3.94, places=4)  # braking is rate limited too
        self.assertAlmostEqual(float(p(torch.zeros(1, 360))[0, 15]), 0.0, places=6)   # new episode: back to rest


if __name__ == "__main__":
    unittest.main()
