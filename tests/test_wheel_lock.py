"""Zero-command wheel lock inside the stateful LSTM final.pt (runners/policy.py ``set_wheel_lock``, exported by
scripts/export_deploy.py --wheel-lock; user decision 2026-12-01): engaged only when the current frame's command is zero
AND every wheel is (nearly) still; otherwise the output is untouched. The memory advances either way."""
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import export_deploy as ed  # noqa: E402
from runners.policy import StatefulLSTMPolicy  # noqa: E402

TERMS = ["velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action",
         "pose_commands"]
DEP = {"action_joint_order": [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")],
       "observations": [{"name": t, **({"scale": 0.05} if t == "joint_vel_rel" else {})} for t in TERMS]}


def _pol(w_eps=2.0, brake_k=0.0, act_scale=5.0, target_max=10.0):
    torch.manual_seed(0)
    p = StatefulLSTMPolicy()
    wv, wa, sc = ed.wheel_lock_indices(DEP)
    ref = torch.jit.script(StatefulLSTMPolicy())
    ref.load_state_dict(p.state_dict())
    p.set_wheel_lock(wv, wa, sc, 0.05, w_eps, brake_k, act_scale, target_max)
    return torch.jit.script(p), ref, wv, wa


def _obs(wv, cmd=(0.0, 0.0, 0.0), wheel=0.0):
    o = torch.zeros(1, 60)
    o[0, :3] = torch.tensor(cmd, dtype=torch.float32)
    o[0, wv] = wheel * 0.05
    return o


class TestWheelLock(unittest.TestCase):
    def test_indices(self):
        wv, wa, sc = ed.wheel_lock_indices(DEP)
        self.assertEqual(wv, [28, 32, 36, 40])     # joint_vel_rel starts at 25 in the 60-d frame; wheels 3, 7, 11, 15
        self.assertEqual(wa, [3, 7, 11, 15])
        self.assertAlmostEqual(sc, 0.05)

    def test_locks_at_zero_command_when_still(self):
        p, ref, wv, wa = _pol()
        a, r = p(_obs(wv, wheel=0.5)), ref(_obs(wv, wheel=0.5))
        self.assertTrue(torch.equal(a[0, wa], torch.zeros(4)))
        legs = [i for i in range(16) if i not in wa]
        torch.testing.assert_close(a[0, legs], r[0, legs])

    def test_passes_through_otherwise(self):
        for cmd, wheel in (((0.3, 0.0, 0.0), 0.0), ((0.0, 0.0, 0.0), 5.0), ((0.0, 0.0, 0.2), 0.0)):
            p, ref, wv, _ = _pol()
            torch.testing.assert_close(p(_obs(wv, cmd, wheel)), ref(_obs(wv, cmd, wheel)))

    def test_memory_advances_while_locked(self):
        p, ref, wv, _ = _pol()
        p.reset_state(1); ref.reset_state(1)
        for _ in range(5):                       # locked steps
            p(_obs(wv)); ref(_obs(wv))
        torch.testing.assert_close(p.get_state()[0], ref.get_state()[0])
        torch.testing.assert_close(p(_obs(wv, (1.0, 0.0, 0.0))), ref(_obs(wv, (1.0, 0.0, 0.0))))

    def test_brake_target(self):
        p, _, wv, wa = _pol(w_eps=8.0, brake_k=10.0, act_scale=5.0, target_max=10.0)
        a = p(_obs(wv, wheel=0.5))[0, wa]                       # target -10 * 0.5 = -5 rad/s -> action -1
        torch.testing.assert_close(a, torch.full((4,), -1.0))

    def test_survives_torchscript_save(self):
        import tempfile
        p, _, wv, wa = _pol()
        with tempfile.TemporaryDirectory() as d:
            torch.jit.save(p, f"{d}/f.pt")
            q = torch.jit.load(f"{d}/f.pt")
        q.reset_state(1)
        self.assertTrue(torch.equal(q(_obs(wv))[0, wa], torch.zeros(4)))


if __name__ == "__main__":
    unittest.main()
