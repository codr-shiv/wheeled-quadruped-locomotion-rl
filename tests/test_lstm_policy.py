"""Stateful LSTM policy (CURRICULUM_V2_PLAN.md section 3): StatefulRNNModel memory semantics, the shared zero-state
mask drawn by AnchoredPPO, and the export round trip to runners/policy.py's TorchScript StatefulLSTMPolicy.

CPU only, < 30 s. Run: OMP_NUM_THREADS=1 python -m pytest -q tests/test_lstm_policy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from xterra_loco.mjlab.rl.stateful_rnn import StatefulRNNModel, draw_zero_mask  # noqa: E402
from runners.policy import ACTION_DIM, OBS_DIM, StatefulLSTMPolicy  # noqa: E402

DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
HID = 256


def _obs(n: int, x: torch.Tensor | None = None) -> TensorDict:
    return TensorDict({"actor": torch.zeros(n, OBS_DIM) if x is None else x}, batch_size=[n])


def _actor(n: int = 4, keep_state: bool = True, zero_frac: float = 0.07, seed: int = 0) -> StatefulRNNModel:
    torch.manual_seed(seed)
    return StatefulRNNModel(_obs(n), {"actor": ["actor"]}, "actor", ACTION_DIM, hidden_dims=(512, 256, 128),
                            distribution_cfg=dict(DIST), rnn_type="lstm", rnn_hidden_dim=HID, rnn_num_layers=1,
                            keep_state=keep_state, zero_frac=zero_frac)


def _critic(n: int = 4, seed: int = 1) -> StatefulRNNModel:
    torch.manual_seed(seed)
    return StatefulRNNModel(_obs(n), {"actor": ["actor"], "critic": ["actor"]}, "critic", 1,
                            hidden_dims=(512, 256, 128), rnn_type="lstm", rnn_hidden_dim=HID, rnn_num_layers=1)


def _warm(model: StatefulRNNModel, n: int, steps: int = 3, seed: int = 5) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.inference_mode():
        for _ in range(steps):
            model(_obs(n, torch.randn(n, OBS_DIM, generator=g)))


def _reset(model, dones=None):
    # rsl_rl's runner calls reset inside the rollout's inference mode (the hidden state is an inference tensor)
    with torch.inference_mode():
        model.reset(dones)


def _hc(model):
    h, c = model.get_hidden_state()
    return h.clone(), c.clone()


# --------------------------------------------------------------------------- StatefulRNNModel.reset
class TestStatefulReset:
    N = 6

    def test_state_carried_without_mask(self):
        m = _actor(self.N)
        _warm(m, self.N)
        h0, c0 = _hc(m)
        assert h0.shape == (1, self.N, HID) and h0.abs().sum() > 0
        dones = torch.ones(self.N)
        _reset(m, dones)                    # rsl_rl's own call, no mask set: every done env keeps its memory
        h1, c1 = _hc(m)
        assert torch.equal(h0, h1) and torch.equal(c0, c1)
        assert m.n_resets == self.N and m.n_zeroed == 0

    def test_mask_zeroes_only_masked_and_done(self):
        m = _actor(self.N)
        _warm(m, self.N)
        h0, c0 = _hc(m)
        dones = torch.tensor([1, 1, 0, 0, 1, 0], dtype=torch.float32)
        mask = torch.tensor([1, 0, 1, 0, 1, 1], dtype=torch.bool)   # envs 2 and 5 masked but not done
        m.set_zero_mask(mask)
        _reset(m, dones)
        h1, c1 = _hc(m)
        zeroed = torch.tensor([True, False, False, False, True, False])
        for a0, a1 in ((h0, h1), (c0, c1)):
            assert torch.all(a1[:, zeroed] == 0)
            assert torch.equal(a1[:, ~zeroed], a0[:, ~zeroed])
        assert m.n_zeroed == 2 and m.n_resets == 3

    def test_mask_consumed_after_one_reset(self):
        m = _actor(self.N)
        _warm(m, self.N)
        m.set_zero_mask(torch.ones(self.N, dtype=torch.bool))
        _reset(m, torch.zeros(self.N))      # nobody done: mask consumed, nothing zeroed
        assert m._zero_mask is None
        h0, c0 = _hc(m)
        _reset(m, torch.ones(self.N))       # second reset without a new mask: state kept
        h1, c1 = _hc(m)
        assert torch.equal(h0, h1) and torch.equal(c0, c1)
        assert m.n_zeroed == 0

    def test_keep_state_false_is_rsl_rl(self):
        m = _actor(self.N, keep_state=False)
        _warm(m, self.N)
        h0, _ = _hc(m)
        dones = torch.tensor([1, 0, 1, 0, 0, 1], dtype=torch.float32)
        _reset(m, dones)                    # no mask at all: every done env zeroed, as rsl_rl's RNNModel
        h1, c1 = _hc(m)
        d = dones.bool()
        assert torch.all(h1[:, d] == 0) and torch.all(c1[:, d] == 0)
        assert torch.equal(h1[:, ~d], h0[:, ~d])

    def test_reset_none_clears_everything(self):
        m = _actor(self.N)
        _warm(m, self.N)
        _reset(m)                         # dones None = full reset (rsl_rl semantics kept)
        assert m.get_hidden_state() is None

    def test_mask_before_first_forward_is_harmless(self):
        m = _actor(self.N)
        m.set_zero_mask(torch.ones(self.N, dtype=torch.bool))
        _reset(m, torch.ones(self.N))       # hidden_state is None: nothing to zero, no error
        assert m.get_hidden_state() is None and m._zero_mask is None


# --------------------------------------------------------------------------- draw_zero_mask
class TestDrawZeroMask:
    def test_subset_of_dones(self):
        g = torch.Generator().manual_seed(0)
        dones = (torch.rand(5000, generator=g) < 0.3).float()
        for _ in range(20):
            m = draw_zero_mask(dones, 0.5, generator=g)
            assert m.dtype == torch.bool and m.shape == dones.shape
            assert not torch.any(m & (dones == 0))

    def test_fraction_about_seven_percent(self):
        g = torch.Generator().manual_seed(123)
        dones = torch.ones(4096)
        total = 0
        draws = 50
        for _ in range(draws):
            total += int(draw_zero_mask(dones, 0.07, generator=g).sum())
        n = draws * 4096
        p = total / n
        sigma = (0.07 * 0.93 / n) ** 0.5
        assert abs(p - 0.07) < 5 * sigma, p   # ~0.0028 absolute at 5 sigma

    def test_fraction_relative_to_done_count(self):
        g = torch.Generator().manual_seed(7)
        dones = torch.zeros(20000)
        dones[:2000] = 1
        z = sum(int(draw_zero_mask(dones, 0.07, generator=g).sum()) for _ in range(50))
        p = z / (50 * 2000)
        assert abs(p - 0.07) < 5 * (0.07 * 0.93 / 100000) ** 0.5, p

    def test_edge_fractions(self):
        dones = torch.tensor([1, 0, 1, 1, 0], dtype=torch.float32)
        assert not torch.any(draw_zero_mask(dones, 0.0))
        assert not torch.any(draw_zero_mask(dones, -0.1))
        assert torch.equal(draw_zero_mask(dones, 1.0), dones.bool())
        assert torch.equal(draw_zero_mask(dones, 1.5), dones.bool())

    def test_column_dones_flattened(self):
        dones = torch.ones(8, 1)
        assert draw_zero_mask(dones, 1.0).shape == (8,)


# --------------------------------------------------------------------------- AnchoredPPO shares the mask
class TestAnchoredPPOSharedMask:
    N = 64

    @pytest.fixture
    def ppo(self, monkeypatch):
        monkeypatch.delenv("XT_ANCHOR_BETA", raising=False)
        monkeypatch.delenv("XT_ANCHOR_CKPT", raising=False)
        monkeypatch.delenv("XT_ACT_PERTURB", raising=False)
        from rsl_rl.storage import RolloutStorage

        from xterra_loco.mjlab.rl.anchored_ppo import AnchoredPPO

        obs = _obs(self.N)
        actor, critic = _actor(self.N, zero_frac=0.5), _critic(self.N)
        storage = RolloutStorage("rl", self.N, 4, obs, [ACTION_DIM], "cpu")
        return AnchoredPPO(actor, critic, storage, num_mini_batches=1, device="cpu")

    def _step(self, alg, dones):
        g = torch.Generator().manual_seed(11)
        obs = _obs(self.N, torch.randn(self.N, OBS_DIM, generator=g))
        with torch.inference_mode():
            alg.act(obs)
            alg.process_env_step(obs, torch.zeros(self.N), dones, {})

    def test_same_mask_object_to_actor_and_critic(self, ppo, monkeypatch):
        seen = {}
        for name, m in (("actor", ppo.actor), ("critic", ppo.critic)):
            orig = m.set_zero_mask

            def spy(mask, _n=name, _o=orig):
                seen[_n] = mask
                _o(mask)

            monkeypatch.setattr(m, "set_zero_mask", spy)
        dones = torch.zeros(self.N)
        dones[::2] = 1
        self._step(ppo, dones)
        assert seen["actor"] is seen["critic"]
        assert not torch.any(seen["actor"] & (dones == 0))

    def test_zeroed_envs_identical_in_actor_and_critic(self, ppo):
        torch.manual_seed(3)
        dones = torch.ones(self.N)
        self._step(ppo, dones)
        ha, ca = ppo.actor.get_hidden_state()
        hc, cc = ppo.critic.get_hidden_state()
        za = (ha[0] == 0).all(-1) & (ca[0] == 0).all(-1)
        zc = (hc[0] == 0).all(-1) & (cc[0] == 0).all(-1)
        assert torch.equal(za, zc)
        assert 0 < int(za.sum()) < self.N         # zero_frac 0.5 over 64 done envs: some, not all
        assert ppo.actor.n_zeroed == ppo.critic.n_zeroed == int(za.sum())

    def test_no_mask_when_keep_state_off(self, ppo, monkeypatch):
        ppo.actor.keep_state = False
        called = []
        monkeypatch.setattr(ppo.actor, "set_zero_mask", lambda m: called.append(m))
        monkeypatch.setattr(ppo.critic, "set_zero_mask", lambda m: called.append(m))
        self._step(ppo, torch.ones(self.N))
        assert called == []


# --------------------------------------------------------------------------- export round trip
def _scripted(model: StatefulRNNModel, tmp_path: Path):
    pol = StatefulLSTMPolicy.from_actor_state_dict(model.state_dict())
    sm = torch.jit.script(pol)
    p = tmp_path / "final.pt"
    sm.save(str(p))
    return torch.jit.load(str(p), map_location="cpu")


@pytest.fixture(scope="module")
def trained_actor():
    m = _actor(1, seed=42)
    # non-trivial weights so the comparison means something
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m.eval()


@pytest.fixture(scope="module")
def obs_seq():
    g = torch.Generator().manual_seed(99)
    return torch.randn(200, 1, OBS_DIM, generator=g)


class TestExportRoundTrip:
    def test_200_steps_identical_to_training_actor(self, trained_actor, obs_seq, tmp_path):
        pol = _scripted(trained_actor, tmp_path)
        pol.reset_state(1)
        trained_actor.reset()             # h = c = 0 (None) at power-on
        with torch.inference_mode():
            for t in range(obs_seq.shape[0]):
                ref = trained_actor(_obs(1, obs_seq[t]))   # deterministic mean, sequential single steps
                out = pol(obs_seq[t])
                torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5, msg=f"step {t}")
        h_ref, c_ref = trained_actor.get_hidden_state()
        h, c = pol.get_state()
        torch.testing.assert_close(h, h_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(c, c_ref, rtol=1e-5, atol=1e-5)

    def test_forward_vs_step_agree(self, trained_actor, obs_seq, tmp_path):
        pol = _scripted(trained_actor, tmp_path)
        pol.reset_state(1)
        h = torch.zeros(1, 1, HID)
        c = torch.zeros(1, 1, HID)
        for t in range(30):
            a_fwd = pol(obs_seq[t])
            a_step, h, c = pol.step(obs_seq[t], h, c)
            assert torch.equal(a_fwd, a_step)
        hs, cs = pol.get_state()
        assert torch.equal(hs, h) and torch.equal(cs, c)

    def test_reset_state_restores_power_on_output(self, trained_actor, obs_seq, tmp_path):
        pol = _scripted(trained_actor, tmp_path)
        pol.reset_state(1)
        first = pol(obs_seq[0]).clone()
        for t in range(1, 20):
            pol(obs_seq[t])
        assert not torch.allclose(pol(obs_seq[0]), first)   # the memory matters
        pol.reset_state(1)
        assert torch.equal(pol(obs_seq[0]), first)

    def test_batch_size_change_does_not_raise(self, trained_actor, tmp_path):
        pol = _scripted(trained_actor, tmp_path)
        pol.reset_state(1)
        assert pol(torch.zeros(1, OBS_DIM)).shape == (1, ACTION_DIM)
        out4 = pol(torch.zeros(4, OBS_DIM))
        assert out4.shape == (4, ACTION_DIM)
        assert pol.get_state()[0].shape == (1, 4, HID)
        # a new batch starts from zeros: all rows equal the power-on output
        pol.reset_state(1)
        p0 = pol(torch.zeros(1, OBS_DIM))
        torch.testing.assert_close(out4, p0.expand(4, -1))
        assert pol(torch.zeros(2, OBS_DIM)).shape == (2, ACTION_DIM)

    def test_inside_and_outside_inference_mode(self, trained_actor, obs_seq, tmp_path):
        pol = _scripted(trained_actor, tmp_path)
        pol.reset_state(1)
        ref = [pol(obs_seq[t]).clone() for t in range(6)]
        pol.reset_state(1)
        with torch.inference_mode():
            a = [pol(obs_seq[t]).clone() for t in range(3)]
        b = [pol(obs_seq[t]).clone() for t in range(3, 6)]   # state built in inference mode, used outside it
        for x, y in zip(a + b, ref):
            torch.testing.assert_close(x, y)
        with torch.inference_mode():
            pol.reset_state(1)
            pol(obs_seq[0])
        pol(obs_seq[1])                   # must not raise

    def test_eager_module_matches_scripted(self, trained_actor, obs_seq, tmp_path):
        eager = StatefulLSTMPolicy.from_actor_state_dict(trained_actor.state_dict())
        pol = _scripted(trained_actor, tmp_path)
        eager.reset_state(1)
        pol.reset_state(1)
        for t in range(10):
            torch.testing.assert_close(eager(obs_seq[t]), pol(obs_seq[t]))

    def test_rejects_non_lstm_state_dict(self):
        with pytest.raises(ValueError):
            StatefulLSTMPolicy.from_actor_state_dict({"mlp.0.weight": torch.zeros(3, 3)})


class TestCommandClamp:
    LO = (-1.5, -1.0, -1.5)
    HI = (7.0, 1.0, 1.5)

    def _pair(self, actor):
        a = StatefulLSTMPolicy.from_actor_state_dict(actor.state_dict())
        b = StatefulLSTMPolicy.from_actor_state_dict(actor.state_dict())
        b.set_command_clamp(self.LO, self.HI)
        return a, b

    def test_in_range_unchanged_and_other_slots_untouched(self, trained_actor):
        a, b = self._pair(trained_actor)
        g = torch.Generator().manual_seed(1)
        obs = 50.0 * torch.randn(8, OBS_DIM, generator=g)        # huge values in slots 3..59
        obs[:, 0] = torch.linspace(-1.4, 6.9, 8)
        obs[:, 1] = torch.linspace(-0.9, 0.9, 8)
        obs[:, 2] = torch.linspace(-1.4, 1.4, 8)
        assert torch.equal(b._clamp_obs(obs), obs)
        h = torch.zeros(1, 8, HID)
        assert torch.equal(a.step(obs, h, h)[0], b.step(obs, h, h)[0])

    def test_out_of_range_clamps_first_three_only(self, trained_actor):
        a, b = self._pair(trained_actor)
        g = torch.Generator().manual_seed(2)
        obs = 50.0 * torch.randn(8, OBS_DIM, generator=g)
        obs[:, :3] = torch.tensor([[20.0, -5.0, 9.0]]).expand(8, 3)
        out = b._clamp_obs(obs)
        assert torch.equal(out[:, :3], torch.tensor([[7.0, -1.0, 1.5]]).expand(8, 3))
        assert torch.equal(out[:, 3:], obs[:, 3:])
        pre = obs.clone()
        pre[:, :3] = out[:, :3]
        h = torch.zeros(1, 8, HID)
        assert torch.equal(b.step(obs, h, h)[0], a.step(pre, h, h)[0])

    def test_lateral_acceleration_envelope(self, trained_actor):
        _, b = self._pair(trained_actor)
        b.set_command_clamp(self.LO, self.HI, lat_acc=3.0)
        obs = torch.zeros(3, OBS_DIM)
        obs[:, 0] = torch.tensor([6.0, 1.0, 6.0])
        obs[:, 2] = torch.tensor([1.5, 1.5, -0.2])
        out = b._clamp_obs(obs)
        torch.testing.assert_close(out[:, 2], torch.tensor([0.5, 1.5, -0.2]))   # 3/6 = 0.5 cap; others in range
        assert torch.equal(out[:, :2], obs[:, :2])

    def test_clamp_survives_script_save_load(self, trained_actor, tmp_path):
        _, b = self._pair(trained_actor)
        sm = torch.jit.script(b)
        p = tmp_path / "c.pt"
        sm.save(str(p))
        lo = torch.jit.load(str(p))
        obs = torch.zeros(1, OBS_DIM)
        obs[0, 0] = 30.0
        ref = obs.clone()
        ref[0, 0] = 7.0
        lo.reset_state(1)
        x = lo(obs)
        lo.reset_state(1)
        torch.testing.assert_close(x, lo(ref))


def test_e2e_runner_entropy_and_std_cap_from_config(monkeypatch):
    """2026-12-01: the wheel stds ran to the 4.0 cap under entropy 0.01; both now come from configs policy."""
    import yaml
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import rl_cfg
    monkeypatch.delenv("XT_ENTROPY_COEF", raising=False)
    pc = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"))["policy"]
    cfg = rl_cfg.dhav1w_e2e_lstm_runner_cfg()
    assert cfg.algorithm.entropy_coef == pytest.approx(float(pc["entropy_coef"]))
    assert cfg.actor.distribution_cfg["std_range"][1] == pytest.approx(float(pc["std_max"]))
    monkeypatch.setenv("XT_ENTROPY_COEF", "0")
    assert rl_cfg.dhav1w_e2e_lstm_runner_cfg().algorithm.entropy_coef == 0.0
