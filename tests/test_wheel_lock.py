"""Zero-command wheel lock in final.pt (scripts/export_deploy.py WheelLockPolicy; user decision 2026-12-01):
engaged only when the newest command is zero AND every wheel is (nearly) still; otherwise output is untouched."""
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import export_deploy as ed  # noqa: E402

TERMS = ["velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action",
         "pose_commands"]
DEP = {"action_joint_order": [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")],
       "observations": [{"name": t, **({"scale": 0.05} if t == "joint_vel_rel" else {})} for t in TERMS]}


class Bias(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.full((obs.shape[0], 16), 0.7)


class TestWheelLock(unittest.TestCase):
    def setUp(self):
        self.ci, self.wv, self.wa, sc = ed.wheel_lock_indices(DEP)
        self.p = torch.jit.script(ed.WheelLockPolicy(Bias(), self.ci, self.wv, self.wa, sc, 0.05, 2.0))

    def test_indices(self):
        self.assertEqual(self.ci, [15, 16, 17])                 # newest command frame
        self.assertEqual(self.wv, [233, 237, 241, 245])         # newest joint_vel frame, wheels
        self.assertEqual(self.wa, [3, 7, 11, 15])

    def _obs(self, cmd=(0.0, 0.0, 0.0), wheel=0.0):
        o = torch.zeros(1, 360)
        o[0, self.ci] = torch.tensor(cmd, dtype=torch.float32)
        o[0, self.wv] = wheel * 0.05
        return o

    def test_locks_at_zero_command_when_still(self):
        a = self.p(self._obs())
        self.assertTrue(torch.all(a[0, self.wa] == 0))
        legs = [i for i in range(16) if i not in self.wa]
        self.assertTrue(torch.all(a[0, legs] == 0.7))           # legs never touched

    def test_passes_through_otherwise(self):
        for cmd, w in (((0.1, 0, 0), 0.0), ((0, 0.1, 0), 0.0), ((0, 0, 0.1), 0.0), ((0, 0, 0), 5.0), ((2.0, 0, 0), 30.0)):
            self.assertTrue(torch.all(self.p(self._obs(cmd, w)) == 0.7), (cmd, w))

    def test_older_frames_do_not_matter(self):
        o = self._obs(); o[0, :15] = 3.0                         # older command frames non-zero
        self.assertTrue(torch.all(self.p(o)[0, self.wa] == 0))


if __name__ == "__main__":
    unittest.main()
