"""CPU tests for the Skate10 fine-tune pieces (no simulator).

    PYTHONPATH=. python -m unittest tests.test_skate10 -v
"""

from __future__ import annotations

import copy
import math
import os
import unittest

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.estimator import EST_DIM, EstimatorWindowRNNModel, WideningMLPModel
from xterra_loco.mjlab.rl.window_rnn import WindowRNNModel
from xterra_loco.mjlab.tasks.velocity.mdp import finetune10 as f10
from xterra_loco.mjlab.tasks.velocity.mdp import symmetry as sym

DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 2.0)}
CKPT = "logs/him_rsl_rl/previous_runs/2026-11-08_22-49-12_skate_v14_contact/model_10100.pt"


class HeadingIntegratorTest(unittest.TestCase):
    def test_tracks_and_antiwindup(self):
        z = torch.zeros(1)
        yaw, ref, e = f10.heading_error_update(z, z, torch.tensor([0.0]), torch.tensor([1.0]), 0.02, 0.5)
        self.assertAlmostEqual(float(e), 0.02, places=6)  # commanded turn not followed yet
        for _ in range(200):  # robot never turns: error saturates, no windup beyond e_max
            yaw, ref, e = f10.heading_error_update(yaw, ref, torch.tensor([0.0]), torch.tensor([1.0]), 0.02, 0.5)
        self.assertAlmostEqual(float(e), 0.5, places=6)
        # stick back to zero, robot turns at 1 rad/s: error falls back through zero
        for _ in range(25):
            yaw, ref, e = f10.heading_error_update(yaw, ref, torch.tensor([1.0]), torch.tensor([0.0]), 0.02, 0.5)
        self.assertAlmostEqual(float(e), 0.0, places=5)

    def test_wrap(self):
        yaw, ref, e = f10.heading_error_update(
            torch.tensor([3.1]), torch.tensor([-3.1]), torch.zeros(1), torch.zeros(1), 0.02, 0.5)
        self.assertAlmostEqual(float(e), 2 * math.pi - 6.2, places=5)


class LeanTest(unittest.TestCase):
    def test_left_turn_leans_left(self):
        # forward + left turn -> positive lean (left side down) -> negative roll target
        lean = f10.lean_angle(torch.tensor([5.0]), torch.tensor([0.5]), 0.6, 0.25)
        self.assertGreater(float(lean), 0.0)
        roll = 0.0 - float(lean)
        g_y_target = -math.sin(roll)
        # left side down: gravity has a +y component in the base frame
        self.assertGreater(g_y_target, 0.0)
        self.assertAlmostEqual(float(lean), math.atan(0.6 * 2.5 / 9.81), places=5)

    def test_clipped_and_reverse(self):
        self.assertAlmostEqual(float(f10.lean_angle(torch.tensor([10.0]), torch.tensor([4.0]), 0.6, 0.25)), 0.25)
        self.assertLess(float(f10.lean_angle(torch.tensor([-2.0]), torch.tensor([1.0]), 0.6, 0.25)), 0.0)


class MirrorTest(unittest.TestCase):
    def test_joint_mirror_is_involution(self):
        p, s = sym._joint16()
        p, s = torch.tensor(p), torch.tensor(s)
        x = torch.randn(5, 16)
        self.assertTrue(torch.allclose((x[:, p] * s)[:, p] * s, x))

    def test_heading_slots_mirror_to_negated_error(self):
        p, s = sym._joint16()
        e, k = 0.3, 2.0
        slots = torch.zeros(16)
        for j, sg in zip(f10.WHEEL_SLOTS, f10.WHEEL_SLOT_SIGN):
            slots[j] = sg * k * e
        mirrored = slots[torch.tensor(p)] * torch.tensor(s)
        expect = torch.zeros(16)
        for j, sg in zip(f10.WHEEL_SLOTS, f10.WHEEL_SLOT_SIGN):
            expect[j] = sg * k * (-e)
        self.assertTrue(torch.allclose(mirrored, expect))

    def test_hip_flips_thigh_keeps(self):
        p, s = sym._joint16()
        x = torch.zeros(16)
        x[0], x[1], x[2] = 0.1, 0.2, -0.3  # FL hip, thigh, calf
        m = x[torch.tensor(p)] * torch.tensor(s)
        self.assertAlmostEqual(float(m[4]), -0.1, places=6)  # FR hip flipped
        self.assertAlmostEqual(float(m[5]), 0.2, places=6)
        self.assertAlmostEqual(float(m[6]), -0.3, places=6)

    def test_payload_rule(self):
        perm, sign = sym._term_frame(None, "payload", 8)
        self.assertEqual(sign[3], -1.0)
        self.assertEqual(sum(1 for v in sign if v < 0), 1)


class SegDistTest(unittest.TestCase):
    def test_parallel_and_crossing(self):
        d = f10.seg_seg_dist(torch.tensor([0., 0, 0]), torch.tensor([0., 0, 1]),
                             torch.tensor([0.3, 0, 0]), torch.tensor([0.3, 0, 1]))
        self.assertAlmostEqual(float(d), 0.3, places=5)
        d = f10.seg_seg_dist(torch.tensor([-1., 0, 0]), torch.tensor([1., 0, 0]),
                             torch.tensor([0., -1, 0.2]), torch.tensor([0., 1, 0.2]))
        self.assertAlmostEqual(float(d), 0.2, places=5)


def _est_model():
    obs = TensorDict({"actor": torch.zeros(4, 360)}, batch_size=[4])
    return EstimatorWindowRNNModel(
        obs, {"actor": ["actor"]}, "actor", 16, rnn_type="lstm", rnn_hidden_dim=128,
        hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False,
        distribution_cfg=copy.deepcopy(DIST), estimator_hidden_dims=(256, 128), est_dim=EST_DIM,
    )


class EstimatorLoadTest(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(CKPT), "run-14 checkpoint not on this machine")
    def test_10100_unchanged_at_load(self):
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
        obs = TensorDict({"actor": torch.zeros(4, 360)}, batch_size=[4])
        old = WindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, rnn_type="lstm", rnn_hidden_dim=128,
                             hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False,
                             distribution_cfg=copy.deepcopy(DIST))
        old.load_state_dict(sd)
        new = _est_model()
        new.load_state_dict(sd)
        x = torch.randn(8, 360)
        x[:, [54 + 16 * f + w for f in range(6) for w in (3, 7, 11, 15)]] = 0.0  # wheel slots as 10,100 saw them
        o = TensorDict({"actor": x}, batch_size=[8])
        self.assertTrue(torch.allclose(old.eval()(o), new.eval()(o), atol=1e-5))
        # heading error in the slots changes nothing yet (weights zeroed), estimator columns are zero
        x2 = x.clone()
        x2[:, [54 + 16 * f + 3 for f in range(6)]] = 0.7
        self.assertTrue(torch.allclose(new(TensorDict({"actor": x2}, batch_size=[8])), new(o), atol=1e-6))
        # the exported module computes the same
        jit = torch.jit.script(new.as_jit())
        self.assertTrue(torch.allclose(jit(x), new(o), atol=1e-5))

    def test_widening_critic(self):
        obs = TensorDict({"critic": torch.zeros(2, 422)}, batch_size=[2])
        c = WideningMLPModel(obs, {"critic": ["critic"]}, "critic", 1, hidden_dims=(32,), activation="elu",
                             obs_normalization=False, zero_input_cols=(12,))
        donor = {k: v.clone() for k, v in c.state_dict().items()}
        donor["mlp.0.weight"] = torch.randn(32, 414)
        c.load_state_dict(donor)
        w = c.state_dict()["mlp.0.weight"]
        self.assertTrue(torch.all(w[:, 414:] == 0) and torch.all(w[:, 12] == 0))
        self.assertTrue(torch.allclose(w[:, 13:414], donor["mlp.0.weight"][:, 13:]))


class DeployWrapperTest(unittest.TestCase):
    def test_scriptable_and_matches_training_integrator(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("exp10", "scripts/export_skate10.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)

        class Probe(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[:, :16] * 0 + x[:, 54 + 16 * 5 + 3].unsqueeze(1)  # newest FL wheel slot

        w = torch.jit.script(m.Skate10Deploy(Probe(), vx_max=10.0, k_slot=2.0, e_max=0.5))
        obs = torch.zeros(1, 360)
        obs[:, 15] = 20.0  # newest vx command far above the clamp
        obs[:, 17] = 1.0  # newest yaw command 1 rad/s
        w(obs)  # backfilled first frame: reset
        yaw, ref = torch.zeros(1), torch.zeros(1)
        for i in range(30):
            o = obs.clone()
            o[:, 35] = 0.25 * 0.4  # gyro reads 0.4 rad/s
            o[:, 18] = 0.01 * i  # history frames differ: not a reset
            y = w(o)
            # the 1 rad/s command is clamped to the trained turning cap (0.5 rad/s standing)
            yaw, ref, e = f10.heading_error_update(yaw, ref, torch.tensor([0.4]), torch.tensor([0.5]), 0.02, 0.5)
            self.assertAlmostEqual(float(y[0, 0]), float(2.0 * e), places=5)
        self.assertLessEqual(float(w.vx), 10.0)
        self.assertAlmostEqual(float(w.vx), 0.06 * 31, places=4)  # 3 m/s^2 ramp, 31 steps


if __name__ == "__main__":
    unittest.main()


class TorqueUseTest(unittest.TestCase):
    def _env(self, tau, dq):
        from types import SimpleNamespace as N
        data = N(qfrc_actuator=tau, joint_vel=dq)
        return N(scene={"robot": N(data=data)}, device="cpu")

    def test_curve(self):
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
        tau = torch.zeros(1, 16)
        dq = torch.zeros(1, 16)
        tau[0, 1] = 20.0  # FL thigh, standing still: 20 of 40 N.m
        tau[0, 2] = 40.0  # FL calf at half its no-load speed, motoring: 40 of 40 available
        dq[0, 2] = 0.5 * dc.KNEE_NO_LOAD_SPEED
        tau[0, 6] = -40.0  # FR calf (16-slot 6) braking at the same speed: 40 of 80 (capped at the effort)
        dq[0, 6] = 0.5 * dc.KNEE_NO_LOAD_SPEED
        tau[0, 8] = 5.0  # RL hip (16-slot 8) spun past no-load speed while motoring: nothing available
        dq[0, 8] = 1.1 * dc.HIP_NO_LOAD_SPEED
        u = f10.torque_use(self._env(tau, dq))
        self.assertAlmostEqual(float(u[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(u[0, 2]), 1.0, places=5)
        self.assertAlmostEqual(float(u[0, 5]), 0.5, places=5)  # 12-slot 5 = FR calf
        self.assertGreaterEqual(float(u[0, 6]), 1.0)  # 12-slot 6 = RL hip
        pen = f10.actuator_saturation(self._env(tau, dq), start=0.9)
        self.assertGreaterEqual(float(pen), 2.0)
