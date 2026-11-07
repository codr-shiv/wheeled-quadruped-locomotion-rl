#!/usr/bin/env python3
"""Self-test for the R1 left-right mirror augmentation (no simulator needed).

    python scripts/test_r1_mirror.py

Checks: mirroring twice is the identity; known entries move to the right slot
with the right sign in every history frame; actions mirror consistently with
the joint blocks of the observation; the rsl_rl augmentation function returns
[original; mirrored] with the critic group duplicated unchanged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_R1 = Path(__file__).resolve().parents[1] / "xterra_loco/mjlab/tasks/velocity/mdp/r1.py"


def _load_r1():
    """Import r1.py without mjlab: stub the one import it needs from commands."""
    import types

    stub = types.ModuleType("xterra_loco.mjlab.tasks.velocity.mdp.commands")

    class _Cmd:  # minimal stand-ins; only the mirror code is under test
        pass

    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class _Cfg:
        pass

    stub.XTerraVelocityCommand = _Cmd
    stub.XTerraVelocityCommandCfg = _Cfg
    sys.modules[stub.__name__] = stub
    spec = importlib.util.spec_from_file_location("r1_under_test", _R1)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve types via sys.modules
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    r1 = _load_r1()
    H, F = 6, 60
    widths = r1._TERM_WIDTHS
    offs = [sum(widths[:i]) * H for i in range(len(widths))]  # term block starts

    def at(term: int, frame: int, j: int) -> int:
        return offs[term] + frame * widths[term] + j

    torch.manual_seed(0)
    x = torch.randn(32, H * F)
    m = r1.mirror_actor_obs(x)

    # 1. involution
    assert torch.allclose(r1.mirror_actor_obs(m), x), "mirror twice != identity"

    # 2. specific entries, every frame
    FL_HIP, FR_HIP, FL_THIGH, FR_THIGH, RL_WHEEL, RR_WHEEL = 0, 4, 1, 5, 11, 15
    for f in range(H):
        assert torch.allclose(m[:, at(0, f, 0)], x[:, at(0, f, 0)])        # vx kept
        assert torch.allclose(m[:, at(0, f, 1)], -x[:, at(0, f, 1)])       # vy flipped
        assert torch.allclose(m[:, at(0, f, 2)], -x[:, at(0, f, 2)])       # wz flipped
        assert torch.allclose(m[:, at(1, f, 0)], -x[:, at(1, f, 0)])       # roll rate flipped
        assert torch.allclose(m[:, at(1, f, 1)], x[:, at(1, f, 1)])        # pitch rate kept
        assert torch.allclose(m[:, at(2, f, 1)], -x[:, at(2, f, 1)])       # gravity y flipped
        assert torch.allclose(m[:, at(6, f, 2)], -x[:, at(6, f, 2)])       # roll cmd flipped
        assert torch.allclose(m[:, at(6, f, 1)], x[:, at(6, f, 1)])        # pitch cmd kept
        for t in (3, 4, 5):  # joint_pos, joint_vel, last action
            assert torch.allclose(m[:, at(t, f, FR_HIP)], -x[:, at(t, f, FL_HIP)])
            assert torch.allclose(m[:, at(t, f, FR_THIGH)], x[:, at(t, f, FL_THIGH)])
            assert torch.allclose(m[:, at(t, f, RR_WHEEL)], x[:, at(t, f, RL_WHEEL)])

    # 3. the PRPN newest-frame slice is consistent with per-frame mirroring
    newest = [at(t, H - 1, j) for t in range(len(widths)) for j in range(widths[t])]
    assert newest[:3] == [15, 16, 17] and newest[-3:] == [357, 358, 359]

    # 4. actions mirror like the last-action block
    a = torch.randn(32, 16)
    am = r1.mirror_actions(a)
    assert torch.allclose(r1.mirror_actions(am), a)
    x2 = x.clone()
    x2[:, at(5, H - 1, 0):at(5, H - 1, 0) + 16] = a
    m2 = r1.mirror_actor_obs(x2)
    assert torch.allclose(m2[:, at(5, H - 1, 0):at(5, H - 1, 0) + 16], am)

    # 5. augmentation function contract
    try:
        from tensordict import TensorDict
    except ImportError:
        print("[skip] tensordict not installed: augmentation-function check skipped")
    else:
        obs = TensorDict({"actor": x, "critic": torch.randn(32, 414)}, batch_size=[32])
        o, act = r1.lr_mirror_augmentation(obs=obs, actions=a)
        assert o.batch_size[0] == 64 and act.shape == (64, 16)
        assert torch.allclose(o["actor"][:32], x) and torch.allclose(o["actor"][32:], m)
        assert torch.allclose(o["critic"][32:], o["critic"][:32])
        assert torch.allclose(act[32:], am)

    print("R1 mirror self-test: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
