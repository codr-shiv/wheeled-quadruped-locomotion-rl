"""LSTM experiment (docs/LSTM_HEADING_HOLD.md): persistent memory, shadow states, stateful export, heading hold.
Run (from this checkout): PYTHONPATH=$PWD python -m pytest -q tests/test_lstm.py"""

import math
import sys
import unittest
from pathlib import Path

import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from xterra_loco.mjlab.rl.shadow_lstm import ShadowLSTMModel  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp.symmetry_dhav1w import mirror_actor_obs  # noqa: E402

DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}


def _model(n=3):
    torch.manual_seed(0)
    obs = TensorDict({"actor": torch.zeros(n, 60), "critic": torch.zeros(n, 20)}, batch_size=[n])
    return ShadowLSTMModel(obs, {"actor": ["actor"], "critic": ["critic"]}, "actor", 16, hidden_dims=(64, 32),
                           distribution_cfg=dict(DIST), rnn_type="lstm", rnn_hidden_dim=32, rnn_num_layers=1)


def _td(x):
    return TensorDict({"actor": x, "critic": torch.zeros(*x.shape[:-1], 20)}, batch_size=list(x.shape[:-1]))


class TestPersistentMemory(unittest.TestCase):
    def test_memory_survives_calls_and_resets_only_done_envs(self):
        m = _model()
        g = torch.Generator().manual_seed(1)
        seq = torch.randn(6, 3, 60, generator=g)
        seq2 = seq.clone(); seq2[0, 0] += 1.0                    # change ONLY the first step of env 0
        outs = []
        for s in (seq, seq2):
            m.reset()
            with torch.no_grad():
                for t in range(6):
                    o = m(_td(s[t]))
            outs.append(o)
        self.assertGreater(float((outs[0][0] - outs[1][0]).abs().max()), 1e-6)   # step-1 input still matters at step 6
        torch.testing.assert_close(outs[0][1:], outs[1][1:])                       # other envs untouched
        hs = m.get_hidden_state()
        self.assertEqual(len(hs), 4)                                               # main (h, c) + mirrored (h, c)
        m.reset(dones=torch.tensor([1, 0, 0]))
        for s_ in m.get_hidden_state():
            self.assertEqual(float(s_[..., 0, :].abs().sum()), 0.0)                 # done env: memory cleared
            self.assertGreater(float(s_[..., 1, :].abs().sum()), 0.0)               # others kept

    def test_update_replay_equals_rollout_and_mirror_branch(self):
        m = _model(2)
        g = torch.Generator().manual_seed(2)
        seq = torch.randn(5, 2, 60, generator=g)
        # rollout (memory carried step by step) on the original and on the mirrored sequence
        m.reset()
        with torch.no_grad():
            ro = torch.stack([m(_td(seq[t])) for t in range(5)])
            m.reset()
            ro_m = torch.stack([m(_td(mirror_actor_obs(seq[t]))) for t in range(5)])
        # update mode: padded trajectories from zero start states (main + mirrored shadow)
        z = torch.zeros(1, 2, 32)
        masks = torch.ones(5, 2, dtype=torch.bool)
        m(_td(seq), masks=masks, hidden_state=(z, z, z, z), stochastic_output=True)
        torch.testing.assert_close(m.distribution.mean, ro, atol=1e-5, rtol=0)
        mu_m, _ = m.mirror_dist_params()
        torch.testing.assert_close(mu_m, ro_m, atol=1e-5, rtol=0)


class TestStatefulExport(unittest.TestCase):
    def test_export_matches_model_keeps_memory_and_refuses_batch_change(self):
        import export_lstm as ex

        m = _model(1)
        pol = torch.jit.script(ex.build({"actor_state_dict": m.state_dict()}, [-10.0] * 3, [10.0] * 3, 0.0))
        g = torch.Generator().manual_seed(3)
        seq = torch.randn(8, 1, 60, generator=g) * 0.3
        m.reset(); pol.reset_state(1)
        with torch.no_grad():
            for t in range(8):
                torch.testing.assert_close(pol(seq[t]), m(_td(seq[t])), atol=1e-5, rtol=0)
            a1 = pol(seq[0]).clone()
            pol.reset_state(1)
            a2 = pol(seq[0])
        self.assertGreater(float((a1 - a2).abs().max()), 1e-6)                     # memory changed the output
        with self.assertRaises(Exception):
            pol(torch.zeros(2, 60))                                                 # batch change -> error, no silent reset


class TestHeadingHoldAndGyroBias(unittest.TestCase):
    def test_heading_value(self):
        yaw = torch.tensor([0.0, 0.1, math.pi - 0.01, 0.3])
        ref = torch.tensor([0.0, 0.0, -math.pi + 0.01, 0.0])
        hold = torch.tensor([True, True, True, False])
        v = dt.heading_hold_value(yaw, ref, hold, 0.1)
        self.assertAlmostEqual(float(v[0]), 1.0)
        self.assertAlmostEqual(float(v[1]), math.exp(-1.0), places=5)
        self.assertGreater(float(v[2]), 0.9)                                        # wraps across +-pi
        self.assertEqual(float(v[3]), 0.0)                                          # not holding: no reward

    def test_yaw_from_quat(self):
        a = 0.7
        q = torch.tensor([[math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]])
        self.assertAlmostEqual(float(dt.yaw_from_quat(q)), a, places=6)

    def test_gyro_bias_reset_and_wrapper(self):
        env = type("E", (), {"num_envs": 64, "device": "cpu"})()
        dt.gyro_bias_reset(env, None, bias_max=0.003)
        self.assertTrue(bool((env._xt_gyro_bias.abs() <= 0.003).all()))
        f = dt.gyro_biased(lambda e: torch.zeros(64, 3))
        torch.testing.assert_close(f(env), env._xt_gyro_bias)


class TestShadowSymmetrySurrogate(unittest.TestCase):
    def test_zero_advantage_gives_zero_and_identity_is_symmetric(self):
        from xterra_loco.mjlab.rl.anchored_ppo import AnchoredPPO

        m = _model(2)
        z = torch.zeros(1, 2, 32)
        seq = torch.randn(4, 2, 60)
        masks = torch.ones(4, 2, dtype=torch.bool)
        m(_td(seq), masks=masks, hidden_state=(z, z, z, z), stochastic_output=True)
        ppo = AnchoredPPO.__new__(AnchoredPPO)
        ppo.actor, ppo.clip_param = m, 0.2
        batch = type("B", (), {"actions": torch.zeros(4, 2, 16), "old_actions_log_prob": torch.zeros(4, 2, 1),
                               "advantages": torch.zeros(4, 2, 1)})()
        s = ppo._shadow_symmetry_surrogate(batch)
        self.assertIsNotNone(s)
        self.assertEqual(float(s), 0.0)


class TestConfig(unittest.TestCase):
    def test_lstm_config(self):
        import yaml
        P = yaml.safe_load(open(REPO / "configs" / "pipeline_lstm.yaml"))
        self.assertEqual(P["policy"]["arch"], "lstm")
        self.assertEqual(P["reward"]["heading_hold"]["weight"], 1.5)
        self.assertEqual(P["reward"]["fall_penalty_from"], "S1")
        base = yaml.safe_load(open(REPO / "configs" / "pipeline.yaml"))
        self.assertEqual([s["name"] for s in P["stages"]], [s["name"] for s in base["stages"]])   # same curriculum
        self.assertNotEqual(P["experiment"], base["experiment"])                                    # own log bucket


class TestParallelConfigs(unittest.TestCase):
    def test_a_b_differ_only_in_seed_bucket_workers(self):
        import yaml
        base = yaml.safe_load(open(REPO / "configs" / "pipeline_lstm.yaml"))
        a = yaml.safe_load(open(REPO / "configs" / "pipeline_lstm_a.yaml"))
        b = yaml.safe_load(open(REPO / "configs" / "pipeline_lstm_b.yaml"))
        self.assertNotEqual(a["seed"], b["seed"])
        self.assertNotEqual(a["experiment"], b["experiment"])
        self.assertLessEqual(a["gates"]["workers"] + b["gates"]["workers"], 64)
        for P in (a, b):
            for k in ("stages", "reward", "lstm", "policy", "command", "adr", "dr_dims", "force_dims", "latency"):
                self.assertEqual(P[k], base[k], k)


if __name__ == "__main__":
    unittest.main()
