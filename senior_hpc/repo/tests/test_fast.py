"""XT_FAST=1 must give the same results as the default code path.

    PYTHONPATH=. python -m unittest tests.test_fast -v
"""
import copy
import os
import types
import unittest

import torch

from xterra_loco.mjlab import _fast
from xterra_loco.mjlab.tasks.velocity.mdp import nan_guard


class _Env:
    def __init__(self, n=64, device="cpu"):
        self.num_envs = n
        self.device = device
        self.common_step_counter = 1


def _term(seed):
    def f(env):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(env.num_envs, 7, generator=g)
        x[3, 2] = float("nan")
        x[10, 0] = float("inf")
        x[11, 6] = -float("inf")
        x[11, 1] = float("nan")
        return x.to(env.device)
    return f


class _FastOn:
    def __enter__(self):
        os.environ["XT_FAST"] = "1"

    def __exit__(self, *a):
        os.environ.pop("XT_FAST", None)


class TestNanGuard(unittest.TestCase):
    def _run(self, fast: bool, device="cpu"):
        env = _Env(device=device)
        safe = nan_guard._make_safe(_term(0), "critic", "t0")
        clean = nan_guard._make_safe(lambda e: torch.ones(e.num_envs, 3, device=e.device), "critic", "t1")
        if fast:
            with _FastOn():
                outs = [safe(env), clean(env), safe(env)]
                flags = nan_guard.nonfinite_obs_reset(env)
                env.common_step_counter = _fast.NAN_FLUSH_STEPS
                nan_guard.nonfinite_obs_reset(env)  # flush
        else:
            outs = [safe(env), clean(env), safe(env)]
            flags = nan_guard.nonfinite_obs_reset(env)
        return outs, flags, getattr(env, "_xt_nonfinite_counts", {})

    def _check(self, device):
        o0, f0, c0 = self._run(False, device)
        o1, f1, c1 = self._run(True, device)
        for a, b in zip(o0, o1):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(bool(torch.isfinite(b).all()))
        self.assertTrue(torch.equal(f0, f1))
        self.assertEqual(sorted(f1.nonzero().flatten().tolist()), [3, 10, 11])
        self.assertEqual(c0, c1)
        self.assertEqual(c1, {"critic/t0": 6})

    def test_cpu(self):
        self._check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda(self):
        self._check("cuda")


class TestDeferredNan(unittest.TestCase):
    def test_raises_once_per_iteration(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        obs = {"actor": torch.zeros(8, 4, device=dev), "critic": torch.zeros(8, 5, device=dev)}
        r = torch.zeros(8, device=dev)
        d = torch.zeros(8, dtype=torch.bool, device=dev)
        with torch.inference_mode():
            _fast.deferred_check_nan(obs, r, d)
        _fast.raise_deferred_nan()  # clean: no error
        bad = dict(obs, critic=obs["critic"].clone())
        bad["critic"][2, 1] = float("nan")
        with torch.inference_mode():
            _fast.deferred_check_nan(obs, r, d)
            _fast.deferred_check_nan(bad, r, d)
            _fast.deferred_check_nan(obs, r, d)
        with self.assertRaisesRegex(ValueError, "'critic'"):
            _fast.raise_deferred_nan()
        _fast.raise_deferred_nan()  # cleared after raising

    def test_rewards(self):
        obs = {"actor": torch.zeros(4, 2)}
        _fast.deferred_check_nan(obs, torch.tensor([0.0, float("nan"), 0.0, 0.0]), torch.zeros(4))
        with self.assertRaisesRegex(ValueError, "rewards"):
            _fast.raise_deferred_nan()


class TestMonitorThrottle(unittest.TestCase):
    def test_cached_between_refreshes(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

        calls = []
        orig = curriculums._one_shot_monitor
        curriculums._one_shot_monitor = lambda env, c, s: calls.append(env.common_step_counter) or {"x": torch.tensor(1.0)}
        try:
            env = types.SimpleNamespace(common_step_counter=0)
            with _FastOn():
                for step in range(3 * _fast.MONITOR_EVERY):
                    env.common_step_counter = step
                    curriculums.one_shot_monitor(env, None)
            self.assertEqual(calls, [0, _fast.MONITOR_EVERY, 2 * _fast.MONITOR_EVERY])
            calls.clear()
            curriculums.one_shot_monitor(env, None)  # default path: every call
            curriculums.one_shot_monitor(env, None)
            self.assertEqual(len(calls), 2)
        finally:
            curriculums._one_shot_monitor = orig


@unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
class TestFusedAdam(unittest.TestCase):
    def _net(self):
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ELU(), torch.nn.Linear(32, 4)).cuda()

    def _train(self, net, opt, steps=20, seed=1):
        g = torch.Generator(device="cuda").manual_seed(seed)
        for _ in range(steps):
            x = torch.randn(256, 16, device="cuda", generator=g)
            loss = (net(x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def test_same_as_unfused_and_survives_resume(self):
        a, b = self._net(), self._net()
        oa = torch.optim.Adam(a.parameters(), lr=1e-3)
        ob = torch.optim.Adam(b.parameters(), lr=1e-3)
        _fast.fuse_adam(ob, "test")
        self._train(a, oa)
        self._train(b, ob)
        for pa, pb in zip(a.parameters(), b.parameters()):
            self.assertLess(float((pa - pb).abs().max()), 1e-5)
        # resume: an unfused checkpoint loaded into the fused optimizer stays fused and keeps going
        ob.load_state_dict(copy.deepcopy(oa.state_dict()))  # like a checkpoint file: no buffers shared with oa
        b.load_state_dict(a.state_dict())
        self.assertTrue(all(g["fused"] for g in ob.param_groups))
        self._train(a, oa, seed=2)
        self._train(b, ob, seed=2)
        for pa, pb in zip(a.parameters(), b.parameters()):
            self.assertLess(float((pa - pb).abs().max()), 1e-5)


def _ref_pack(ph, fU, cU, FU, uU, T, Fr):
    """The default (per-step) loop of CgPPO._phys_rollout, without the reset fix-up."""
    from xterra_loco.mjlab.rl.cg_physics import pack_physics

    out = torch.empty(T, fU.shape[0], Fr * 57 + 34, dtype=torch.float16, device=fU.device)
    for t in range(T):
        f, c, Fh, up = fU[:, t:t + Fr], cU[:, t:t + Fr], FU[:, t:t + Fr], uU[:, t:t + Fr]
        out[t] = pack_physics(f, ph.window_stage(f, c, Fh, up), c[:, -1], Fh[:, -1], up[:, -1]).half()
    return out


class TestBatchedRollout(unittest.TestCase):
    def _check(self, device, T=24, chunk=8):
        from tests.test_numba_gaps import _frames
        from xterra_loco.mjlab.rl.cg_model import pack_rollout_windows
        from xterra_loco.mjlab.rl.cg_physics import PhysicsWrapper

        ph = PhysicsWrapper().to(device)
        Fr, N = 50, 192
        U = _frames(N * (Fr + T - 1), seed=5, device=device).reshape(N, Fr + T - 1, 60)
        with torch.no_grad():
            fU, cU, FU, uU = ph.frame_stage(U)
            ref = _ref_pack(ph, fU, cU, FU, uU, T, Fr)
            got = torch.full_like(ref, float("nan"))
            pack_rollout_windows(ph, fU, cU, FU, uU, T, Fr, got, chunk=chunk)
        self.assertFalse(bool(torch.isnan(got).any()), "slot left unwritten")
        d = (got.float() - ref.float()).abs()
        self.assertLess(float((d / (ref.float().abs() + 1.0)).max()), 2e-3)  # fp16 storage: <= 1 ulp
        self.assertGreater(float((d == 0).float().mean()), 0.999)

    def test_cpu(self):
        self._check("cpu")

    def test_cpu_odd_chunk_and_single_step(self):
        self._check("cpu", T=7, chunk=3)
        self._check("cpu", T=1, chunk=8)

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda(self):
        self._check("cuda")

    def test_torchscript_still_compiles(self):
        from xterra_loco.mjlab.rl.cg_physics import PhysicsWrapper
        from tests.test_numba_gaps import _frames

        ph = PhysicsWrapper()
        s = torch.jit.script(ph)
        fr = _frames(4 * 50, seed=6).reshape(4, 50, 60)
        a, b = s(fr), ph(fr)
        for x, y in zip(a, b):
            self.assertLess(float((x - y).abs().max()), 1e-6)


class TestStageGate(unittest.TestCase):
    def test_off_only_before_first_stage_and_with_switch(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import rewards

        env = types.SimpleNamespace(_xt_speed_stage={"stage": 2}, num_envs=5, device="cpu")
        self.assertFalse(rewards._stage_off(env, 3))  # switch off: always computed
        with _FastOn():
            self.assertTrue(rewards._stage_off(env, 3))
            self.assertFalse(rewards._stage_off(env, 2))
            env._xt_speed_stage["stage"] = 3
            self.assertFalse(rewards._stage_off(env, 3))
            self.assertTrue(torch.equal(rewards._zeros(env), torch.zeros(5)))


if __name__ == "__main__":
    unittest.main()
