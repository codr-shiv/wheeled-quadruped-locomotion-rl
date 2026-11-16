"""CPU tests for the 50-frame CNN predictor (rl/predictor.py, scripts/export_predictor.py).

    PYTHONPATH=. python -m unittest tests.test_predictor -v
"""

from __future__ import annotations

import copy
import importlib.util
import os
import unittest

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.predictor import (
    CONTACT, HEAD_DIM, N_PRED, PredictorWindowRNNModel, TemporalPredictor, frames_to_term_major, predictor_loss,
)
from xterra_loco.mjlab.rl.window_rnn import DHAV1W_TERM_DIMS, WindowRNNModel, term_major_to_frames
from xterra_loco.mjlab.tasks.velocity.mdp import symmetry as sym

DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 2.0)}
CKPT = "logs/him_rsl_rl/previous_runs/2026-11-08_22-49-12_skate_v14_contact/model_10100.pt"
F = 50


def pred_model(frames=F):
    obs = TensorDict({"actor": torch.zeros(2, 60 * frames)}, batch_size=[2])
    return PredictorWindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, rnn_type="lstm", rnn_hidden_dim=128,
                                   hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False,
                                   distribution_cfg=copy.deepcopy(DIST), frames=frames, lstm_frames=6)


def old_model():
    obs = TensorDict({"actor": torch.zeros(2, 360)}, batch_size=[2])
    return WindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, rnn_type="lstm", rnn_hidden_dim=128,
                          hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False,
                          distribution_cfg=copy.deepcopy(DIST))


def newest6(x50: torch.Tensor) -> torch.Tensor:
    seq = term_major_to_frames(x50, list(DHAV1W_TERM_DIMS), F)
    return frames_to_term_major(seq[:, -6:], list(DHAV1W_TERM_DIMS))


class LayoutTest(unittest.TestCase):
    def test_inverse(self):
        x = torch.randn(3, 60 * F)
        seq = term_major_to_frames(x, list(DHAV1W_TERM_DIMS), F)
        self.assertTrue(torch.equal(frames_to_term_major(seq, list(DHAV1W_TERM_DIMS)), x))


class PredictorTest(unittest.TestCase):
    def test_shapes_and_contact_prob(self):
        p = TemporalPredictor(F, 60, 64, (256, 128), 1)
        z, lv = p(torch.randn(5, F, 60))
        self.assertEqual(tuple(z.shape), (5, N_PRED))
        est = p.head_inputs(z, lv)
        self.assertEqual(tuple(est.shape), (5, HEAD_DIM))
        c = est[:, list(CONTACT)]
        self.assertTrue(bool(((c >= 0) & (c <= 1)).all()))

    def test_loss_trains(self):
        torch.manual_seed(0)
        p = TemporalPredictor(F, 60, 32, (64,), 0)
        seq = torch.randn(64, F, 60)
        tgt = torch.zeros(64, N_PRED)
        tgt[:, 0] = seq[:, -10:, 25].mean(1) * 3.0  # a velocity that is a function of the history
        tgt[:, list(CONTACT)] = (seq[:, -1, 41:45] > 0).float()
        opt = torch.optim.Adam(p.parameters(), 3e-3)
        first = None
        for _ in range(150):
            z, lv = p(seq)
            loss, _ = predictor_loss(z, lv, tgt, p.tgt_mean, p.tgt_std)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first if first is not None else float(loss)
        self.assertLess(float(loss), 0.5 * first)


class LoadTest(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(CKPT), "run-14 checkpoint not on this machine")
    def test_10100_unchanged(self):
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
        old = old_model().eval()
        old.load_state_dict(sd)
        new = pred_model().eval()
        new.load_state_dict(sd)
        x = torch.randn(6, 60 * F)
        cols = [9 * F + 16 * f + w for f in range(F) for w in (3, 7, 11, 15)]
        x[:, cols] = 0.0  # wheel slots as 10,100 saw them
        a_new = new(TensorDict({"actor": x}, batch_size=[6]))
        a_old = old(TensorDict({"actor": newest6(x)}, batch_size=[6]))
        self.assertTrue(torch.allclose(a_new, a_old, atol=1e-5))
        # older frames and predictions have no effect yet (zero head weights)
        x2 = x.clone()
        x2[:, :3 * (F - 6)] += 1.0  # change old command frames
        self.assertTrue(torch.allclose(new(TensorDict({"actor": x2}, batch_size=[6])), a_new, atol=1e-6))

    def test_mirror_friction_rule(self):
        perm, sign = sym._term_frame(None, "friction", 1)
        self.assertEqual((perm, sign), ([0], [1.0]))


class ExportTest(unittest.TestCase):
    def test_export_matches_model(self):
        spec = importlib.util.spec_from_file_location("exp_p", "scripts/export_predictor.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        torch.manual_seed(1)
        model = pred_model().eval()
        with torch.no_grad():
            for prm in model.mlp.parameters():
                prm.add_(0.01 * torch.randn_like(prm))
        actor = m.build_actor(model.state_dict(), F)
        x = torch.randn(4, 60 * F)
        ref = model(TensorDict({"actor": x}, batch_size=[4]))
        self.assertTrue(torch.allclose(actor(x), ref, atol=1e-5))
        w = torch.jit.script(m.DeployWrapper(actor, F, vx_max=10.0))
        y = w(torch.zeros(1, 60 * F))
        self.assertEqual(tuple(y.shape), (1, 16))
        self.assertEqual(tuple(w.last_pred.shape), (1, HEAD_DIM))
        # heading slots land on joint_pos wheel columns of every frame
        o = torch.zeros(1, 60 * F)
        o[:, 3 * F - 1] = 1.0  # newest yaw command
        o[:, 3 * F] = 0.1  # make frames differ: not a reset
        w2 = m.DeployWrapper(actor, F, vx_max=10.0)
        w2(torch.zeros(1, 60 * F))
        shaped = w2._shape(o)
        self.assertGreater(float(shaped[0, 9 * F + 16 * (F - 1) + 3]), 0.0)  # FL newest
        self.assertLess(float(shaped[0, 9 * F + 16 * (F - 1) + 7]), 0.0)  # FR newest


class TurnClampTest(unittest.TestCase):
    def test_wz_clamped_like_training(self):
        spec = importlib.util.spec_from_file_location("exp_p2", "scripts/export_predictor.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        actor = m.build_actor(pred_model().eval().state_dict(), F)
        w = m.DeployWrapper(actor, F, vx_max=10.0, wz_cap=0.5, wz_lat_accel=3.0, wz_floor=0.3)
        o = torch.zeros(1, 60 * F)
        o[:, 3 * F - 1] = 2.0  # +2 rad/s spot-turn command (xTerra's yaw sweep)
        w._shape(o)  # backfilled first frame
        o[:, 3 * F] = 0.1  # frames differ: not a reset
        out = w._shape(o)
        self.assertAlmostEqual(float(out[0, 3 * F - 1]), 0.5, places=5)  # standing: the cap
        self.assertTrue(bool((out[0, 2:3 * F:3].abs() <= 0.5 + 1e-6).all()))  # every history slot
        # at speed the rollover limit binds: 3.0 / 7.2 = 0.417 < 0.5
        w2 = m.DeployWrapper(actor, F, vx_max=10.0, ax_up=1000.0, wz_cap=0.5)
        o2 = torch.zeros(1, 60 * F)
        o2[:, 3 * F - 3] = 7.2
        o2[:, 3 * F - 1] = -2.0
        w2._shape(o2)
        o2[:, 3 * F] = 0.1
        out2 = w2._shape(o2)
        self.assertAlmostEqual(float(out2[0, 3 * F - 1]), -3.0 / 7.2, places=4)


if __name__ == "__main__":
    unittest.main()
