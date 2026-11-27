"""WP6 mirror maps (mdp/symmetry.py): every map is an involution; heading slots, actions, critic terms,
predictor labels and outputs mirror correctly; unknown terms fail at startup; Layer A + C commute with the
mirror (the physics features of a mirrored history are the mirrored features).

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python tests/test_model_symmetry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from _model_common import FRAMES, actor_obs, fake_env, load_symmetry, run_all  # noqa: E402

S = load_symmetry()


def _involution(table, width, name):
    perm, sign = table
    assert len(perm) == len(sign) == width, (name, len(perm), width)
    assert sorted(perm) == list(range(width)), f"{name}: not a permutation"
    x = torch.randn(7, width, dtype=torch.float64)
    y = S.apply(table, S.apply(table, x))
    assert torch.equal(x, y), f"{name}: mirror twice != identity"


def test_static_maps_are_involutions():
    _involution(S.actor_frame_mirror(), 60, "actor frame")
    _involution(S.actor_obs_mirror(FRAMES), 60 * FRAMES, "actor obs (50 frames)")
    _involution(S.ACTION_MIRROR, 16, "actions")
    _involution(S.P1_HEAD_MIRROR, 20, "P1 head inputs")
    _involution(S.P2_PHYS_MIRROR, 25, "P2 outputs (physical, with h0)")
    _involution(S.P2_HEAD_MIRROR, 31, "P2 head inputs (with log-variances)")
    _involution(S.DERIVED_MIRROR, 31, "Layer C")
    _involution(S.p2_label_mirror(24), 24, "P2 label, v2 width")
    _involution(S.p2_label_mirror(25), 25, "P2 label with h0")


def test_env_groups_are_involutions():
    for w in (24, 25):
        env = fake_env(label_width=w)
        S.build_tables(env)
        for g, d in (("actor", 3000), ("critic", None), ("est_target", 16), ("cg_target", w)):
            perm, sign = S._tables(env, "cpu")[0][g]
            n = perm.numel()
            if d is not None:
                assert n == d, (g, n, d)
            x = torch.randn(5, n)
            assert torch.equal(S.mirror_obs_group(env, g, S.mirror_obs_group(env, g, x)), x), g
    # the env-built actor map equals the env-free one the exporter / tests use
    env = fake_env()
    perm, sign = S._tables(env, "cpu")[0]["actor"]
    p2, s2 = S.actor_obs_mirror(FRAMES)
    assert perm.tolist() == p2 and sign.tolist() == s2


def test_label_h0_and_cg_y():
    lab = torch.arange(25, dtype=torch.float32).unsqueeze(0) + 1.0
    m = S.apply(S.p2_label_mirror(25), lab)[0]
    assert m[24] == lab[0, 24], "h0 must not change"
    assert m[21] == -lab[0, 21], "CG y flips"
    assert m[20] == lab[0, 20] and m[22] == lab[0, 22] and m[23] == lab[0, 23] and m[19] == lab[0, 19]
    assert m[1] == -lab[0, 1], "v_y flips"
    # wheel FL (3:6) <- FR (6:9), side force flips; contact FL <- FR
    assert torch.equal(m[3:6], lab[0, 6:9] * torch.tensor([1.0, 1.0, -1.0]))
    assert m[15] == lab[0, 16] and m[17] == lab[0, 18]


def test_heading_slots_mirror_to_negated_error():
    k, e = 2.0, 0.3
    frame = torch.zeros(1, 60)
    for col, s in zip((12, 16, 20, 24), (1.0, -1.0, 1.0, -1.0)):  # wheel slots of joint_pos: +ke left, -ke right
        frame[0, col] = s * k * e
    m = S.apply(S.actor_frame_mirror(), frame)
    expect = torch.zeros(1, 60)
    for col, s in zip((12, 16, 20, 24), (1.0, -1.0, 1.0, -1.0)):
        expect[0, col] = s * k * (-e)
    assert torch.equal(m, expect), (m[0, 9:25], expect[0, 9:25])


def test_actions_swap_legs_and_flip_hips():
    a = torch.arange(16, dtype=torch.float32).unsqueeze(0) + 1.0
    m = S.apply(S.ACTION_MIRROR, a)[0]
    assert m[0] == -a[0, 4] and m[1] == a[0, 5] and m[2] == a[0, 6] and m[3] == a[0, 7]   # FL <- FR
    assert m[8] == -a[0, 12] and m[11] == a[0, 15]                                         # RL <- RR


def test_unknown_term_fails_at_startup_and_can_be_registered():
    env = fake_env(extra_critic=(("my_new_term", 2),))
    try:
        S.build_tables(env)
    except KeyError as e:
        assert "my_new_term" in str(e)
    else:
        raise AssertionError("an unknown critic term must raise at startup")
    S.register_mirror_rule("my_new_term", lambda env, d: ([1, 0], [1.0, 1.0]))
    env = fake_env(extra_critic=(("my_new_term", 2),))
    S.build_tables(env)
    del S.MIRROR_RULES["my_new_term"]


def test_layer_a_and_c_commute_with_mirror():
    """Physics features of the mirrored history == mirrored physics features (P2 residuals zero)."""
    from xterra_loco.mjlab.rl.cg_physics import CgBand, CgDerived, N_P2, PhysicsWrapper
    from xterra_loco.mjlab.rl.window_rnn import term_major_to_frames

    torch.manual_seed(0)
    ph = PhysicsWrapper(frames=FRAMES).double()
    der = CgDerived(CgBand()).double()
    der.h0_valid.fill_(1.0)
    x = actor_obs(6, seed=3, speed=2.0).double()
    xm = S.apply(S.actor_obs_mirror(FRAMES), x)
    dims = [3, 3, 3, 16, 16, 16, 3]
    outs = []
    for xx in (x, xm):
        seq = term_major_to_frames(xx, dims, FRAMES)
        feats, window, c, F, up = ph(seq)
        est = torch.zeros(seq.shape[0], N_P2, dtype=torch.float64)
        est[:, 22] = 0.38
        est[:, 23] = 0.6
        est[:, 24] = 0.40
        outs.append(der(seq[:, -1], feats[:, -1], window, c, F, up, est, ph.m0))
    want = S.apply(S.DERIVED_MIRROR, outs[0])
    err = (outs[1] - want).abs().max(0).values
    assert float(err.max()) < 1e-6, {i: float(v) for i, v in enumerate(err) if v > 1e-6}


if __name__ == "__main__":
    run_all(sys.modules[__name__])
