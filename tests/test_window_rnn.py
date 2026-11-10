"""CPU tests for the GRU/LSTM window actor (xterra_loco/mjlab/rl/window_rnn.py).

    PYTHONPATH=. python -m unittest tests.test_window_rnn -v
"""

from __future__ import annotations

import copy
import unittest

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.window_rnn import (
    DHAV1W_FRAMES,
    DHAV1W_TERM_DIMS,
    TorchWindowRNNActor,
    WindowRNNModel,
    rnn_from_state_dict,
    term_major_to_frames,
)

DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 4.0)}


def build(kind: str, hidden: int = 32) -> WindowRNNModel:
    obs = TensorDict({"actor": torch.zeros(4, 360)}, batch_size=[4])
    return WindowRNNModel(
        obs, {"actor": ["actor"]}, "actor", 16,
        rnn_type=kind, rnn_hidden_dim=hidden,
        hidden_dims=(64, 32), activation="elu", obs_normalization=False,
        distribution_cfg=copy.deepcopy(DIST),
    )


class LayoutTest(unittest.TestCase):
    def test_term_major_unpack(self):
        # Value = 1000*term + 100*frame + element, laid out term-major, oldest first.
        vals = []
        for t, d in enumerate(DHAV1W_TERM_DIMS):
            for f in range(DHAV1W_FRAMES):
                vals += [1000 * t + 100 * f + e for e in range(d)]
        x = torch.tensor(vals, dtype=torch.float32).unsqueeze(0)
        self.assertEqual(x.shape[1], 360)
        seq = term_major_to_frames(x, list(DHAV1W_TERM_DIMS), DHAV1W_FRAMES)
        self.assertEqual(tuple(seq.shape), (1, 6, 60))
        # Frame 5 (newest), joint_pos (term 3) starts at column 9.
        self.assertEqual(seq[0, 5, 9].item(), 3000 + 500 + 0)
        # Frame 0 (oldest), pose_commands (term 6) is the last 3 columns.
        self.assertEqual(seq[0, 0, 57:].tolist(), [6000.0, 6001.0, 6002.0])


class ModelTest(unittest.TestCase):
    def test_shapes_and_export(self):
        for kind in ("gru", "lstm"):
            m = build(kind).eval()
            obs = TensorDict({"actor": torch.randn(4, 360)}, batch_size=[4])
            a = m(obs, stochastic_output=True)
            self.assertEqual(tuple(a.shape), (4, 16))
            det = m(obs)
            ts = torch.jit.script(m.as_jit())
            with torch.inference_mode():
                self.assertLess((ts(obs["actor"]) - det).abs().max().item(), 1e-5)

    def test_rebuild_from_state_dict(self):
        # The export_final.py path: rnn from weights + the head as a plain MLP.
        for kind, cls in (("gru", torch.nn.GRU), ("lstm", torch.nn.LSTM)):
            m = build(kind, hidden=48).eval()
            sd = m.state_dict()
            rnn = rnn_from_state_dict(sd)
            self.assertIsInstance(rnn, cls)
            self.assertEqual(rnn.hidden_size, 48)
            actor = torch.jit.script(TorchWindowRNNActor(rnn, copy.deepcopy(m.mlp)).eval())
            x = torch.randn(3, 360)
            with torch.inference_mode():
                ref = m(TensorDict({"actor": x}, batch_size=[3]))
                self.assertLess((actor(x) - ref).abs().max().item(), 1e-5)

    def test_rejects_wrong_width(self):
        obs = TensorDict({"actor": torch.zeros(2, 300)}, batch_size=[2])
        with self.assertRaises(ValueError):
            WindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, rnn_type="gru",
                           hidden_dims=(32,), distribution_cfg=copy.deepcopy(DIST))

    def test_uses_history(self):
        # Changing only the oldest frame must change the action (memory is used).
        m = build("gru").eval()
        x = torch.randn(1, 360)
        y = x.clone()
        y[0, 0:3] += 1.0  # command term, oldest frame
        with torch.inference_mode():
            a = m(TensorDict({"actor": x}, batch_size=[1]))
            b = m(TensorDict({"actor": y}, batch_size=[1]))
        self.assertGreater((a - b).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
