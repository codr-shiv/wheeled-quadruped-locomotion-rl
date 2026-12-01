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
        self.assertEqual(self.ci, [0, 1, 2])                   # newest (only) command frame in 60-d nohist
        self.assertEqual(self.wv, [28, 32, 36, 40])             # newest (only) joint_vel frame, wheels
        self.assertEqual(self.wa, [3, 7, 11, 15])

    def _obs(self, cmd=(0.0, 0.0, 0.0), wheel=0.0):
        o = torch.zeros(1, 60)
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

    def test_non_cmd_obs_do_not_unlock(self):
        o = self._obs(); o[0, 3:28] = 3.0                       # non-command/non-wheel-vel obs non-zero
        self.assertTrue(torch.all(self.p(o)[0, self.wa] == 0))


if __name__ == "__main__":
    unittest.main()


class TestPipelineWiring(unittest.TestCase):
    """Every pipeline export carries the lock from configs/pipeline.yaml; slope gates use gates.slope_angles."""

    def setUp(self):
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        self.rp = rp
        self.P = rp.load_cfg()

    def test_export_flags_from_config(self):
        w = self.P["export"]["wheel_lock"]
        self.assertTrue(w["enabled"])
        self.assertEqual(self.rp.export_flags(self.P), ["--wheel-lock", "--lock-cmd-eps", str(float(w["cmd_eps"])),
                                                        "--lock-w-eps", str(float(w["w_eps"]))])
        off = {**self.P, "export": {"wheel_lock": {**w, "enabled": False}}}
        self.assertEqual(self.rp.export_flags(off), [])
        self.assertEqual(self.rp.export_flags({k: v for k, v in self.P.items() if k != "export"}), [])

    def test_slope_gate_angles(self):
        self.assertEqual(self.rp.slope_only(self.P), ["--only", "slope15", "slope20", "slope25"])
        P = {**self.P, "gates": {**self.P["gates"], "slope_angles": None}}
        self.assertEqual(self.rp.slope_only(P), [])

    def test_export_cmd_has_lock(self):
        seen = {}
        old = self.rp._run
        try:
            self.rp._run = lambda cmd, log, env: seen.setdefault("cmd", cmd)
            with self.assertRaises(RuntimeError):     # no final.pt is produced by the stub
                self.rp.export(Path("/x/model_1.pt"), Path("/nonexistent/exp"), 4.19, self.P)
        finally:
            self.rp._run = old
        self.assertIn("--wheel-lock", seen["cmd"])


class TestBrakeK(unittest.TestCase):
    def test_brake_target(self):
        ci, wv, wa, sc = ed.wheel_lock_indices(DEP)
        p = torch.jit.script(ed.WheelLockPolicy(Bias(), ci, wv, wa, sc, 0.05, 8.0, 10.0, 5.0, 10.0))
        o = torch.zeros(1, 60); o[0, wv] = 0.5 * 0.05           # every wheel turning +0.5 rad/s, zero command
        a = p(o)
        self.assertTrue(torch.allclose(a[0, wa], torch.full((4,), -5.0 / 5.0)))   # target -k*w = -5 rad/s -> raw -1
        o[0, wv] = 3.0 * 0.05                                    # 3 rad/s -> -30 clipped to -10 -> raw -2
        self.assertTrue(torch.allclose(p(o)[0, wa], torch.full((4,), -2.0)))
        o[0, ci[0]] = 0.5                                        # command given: untouched
        self.assertTrue(torch.all(p(o) == 0.7))
