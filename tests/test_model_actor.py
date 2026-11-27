"""WP6 actor (rl/cg_model.py): shapes, TorchScript export of the actor alone, determinism, the P2 h0 head,
Layer C's band from h0 (RR 4.1, D11), the band-table push, mirror equivariance at initialisation, the v2
checkpoint widening (CP 14 warm start), parameter count and CPU latency.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python tests/test_model_actor.py
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from _model_common import FRAMES, actor_obs, load_symmetry, make_actor, run_all  # noqa: E402

torch.manual_seed(0)
_ACTOR = None


def _actor():
    global _ACTOR
    if _ACTOR is None:
        _ACTOR = make_actor().eval()
    return _ACTOR


def _td(x):
    return TensorDict({"actor": x}, batch_size=[x.shape[0]])


def test_shapes_train_and_export():
    m = _actor()
    for B in (1, 5):
        x = actor_obs(B)
        assert m(_td(x)).shape == (B, 16)
        assert m(_td(x), stochastic_output=True).shape == (B, 16)
    j = torch.jit.script(m.as_jit().eval())
    assert j(actor_obs(3)).shape == (3, 16)


def test_export_matches_and_is_deterministic():
    m = make_actor()
    with torch.no_grad():  # non-zero head + blended P2 / Layer C, so every path matters
        for p in m.mlp.parameters():
            p.add_(0.01 * torch.randn_like(p))
        m.derived.alpha.fill_(1.0)
        m.derived.h0_valid.fill_(1.0)
    m.eval()
    j = torch.jit.script(m.as_jit().eval())
    buf = io.BytesIO()
    torch.jit.save(j, buf)
    buf.seek(0)
    j2 = torch.jit.load(buf)
    x = actor_obs(4, seed=5)
    with torch.no_grad():
        a = m(_td(x))
        b, c, d = j(x), j(x), j2(x)
    assert torch.equal(b, c) and torch.equal(b, d), "exported actor must be deterministic"
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())
    assert j.cg_estimates(x).shape == (4, 31)
    assert j.p2_estimates(x).shape == (4, 25)


def test_h0_head_shape():
    from xterra_loco.mjlab.rl.cg_physics import N_DERIVED, N_P2, N_P2_HEAD

    m = _actor()
    assert (N_P2, N_P2_HEAD, N_DERIVED) == (25, 31, 31)
    seq = m._seq(_td(actor_obs(3)))
    feats, window, c, F, up, z2, lv2 = m.cg_forward(seq)
    assert z2.shape == (3, 25) and lv2.shape == (3, 6)
    assert m.p2.physical(z2).shape == (3, 25)
    assert m._get_latent_dim() == 128 + 60 + 20 + 57 + 7 + 31 + 31


def test_layer_c_band_from_h0():
    """RR 4.1: h_hi = min(h_safe(v), h0 + 0.04), h_lo = max(h_lo_tab(v), h0 - 0.05); table alone without h0."""
    from xterra_loco.mjlab.rl.cg_physics import DERIVED_NAMES, N_P2

    m = _actor()
    seq = m._seq(_td(actor_obs(2)))
    feats, window, c, F, up = m.physics(seq)
    est = torch.zeros(2, N_P2)
    est[:, 22] = 0.38
    est[:, 23] = 0.6
    est[:, 24] = torch.tensor([0.354, 0.451])
    i_hi, i_lo = DERIVED_NAMES.index("h_hi"), DERIVED_NAMES.index("h_lo")
    i_mhi, i_mlo = DERIVED_NAMES.index("margin_hi"), DERIVED_NAMES.index("margin_lo")
    d = m.derived
    with torch.no_grad():
        d.h0_valid.fill_(0.0)
        off = d(seq[:, -1], feats[:, -1], window, c, F, up, est, m.physics.m0)
        d.h0_valid.fill_(1.0)
        on = d(seq[:, -1], feats[:, -1], window, c, F, up, est, m.physics.m0)
        d.h0_valid.fill_(0.0)
        lo_tab, hs, hl = d.band(off[:, DERIVED_NAMES.index("speed")])
    assert torch.allclose(off[:, i_hi], hs) and torch.allclose(off[:, i_lo], lo_tab)
    assert torch.allclose(on[:, i_hi], torch.minimum(hs, est[:, 24] + 0.04))
    assert torch.allclose(on[:, i_lo], torch.maximum(lo_tab, est[:, 24] - 0.05))
    assert abs(float(on[0, i_hi]) - 0.394) < 1e-6 and abs(float(on[0, i_lo]) - 0.304) < 1e-6  # unloaded robot
    assert torch.allclose(on[:, i_mhi], ((on[:, i_hi] - 0.38) / 0.05).clamp(-5, 5))
    assert torch.allclose(on[:, i_mlo], ((0.38 - on[:, i_lo]) / 0.05).clamp(-5, 5))


def test_set_band_table_reaches_live_and_exported_actor():
    m = make_actor().eval()
    t = m.band_table()
    n = len(t["v"])
    new = {"v": t["v"], "h_safe": [0.45] * n, "h_limit": [0.50] * n, "h_lo": [0.30] * n, "version": 3}
    m.set_band_table(new)
    lo, hs, hl = m.derived.band(torch.tensor([2.0]))
    assert abs(float(hs) - 0.45) < 1e-6 and abs(float(hl) - 0.50) < 1e-6 and abs(float(lo) - 0.30) < 1e-6
    j = torch.jit.script(m.as_jit().eval())
    assert abs(float(j.derived.band.h_safe[0]) - 0.45) < 1e-6
    # h_lo never below the table floor (D1)
    m.set_band_table({**new, "h_lo": [0.1] * n})
    assert float(m.derived.band.h_lo.min()) >= 0.28 - 1e-6


def test_mirrored_state_gives_mirrored_action_at_init():
    S = load_symmetry()
    m = make_actor().eval()
    x = actor_obs(8, seed=11)  # random commands incl. yaw rate, so the feed-forward acts
    xm = S.apply(S.actor_obs_mirror(FRAMES), x)
    with torch.no_grad():
        a, am = m(_td(x)), m(_td(xm))
    assert float(a.abs().max()) > 0.0, "the command feed-forward should act at initialisation"
    assert torch.allclose(am, S.apply(S.ACTION_MIRROR, a), atol=1e-6)


def test_v2_checkpoint_widening():
    """CP 14 warm start: a v2 CG checkpoint (P2 24 means, Layer C 30) loads with zero new columns."""
    m = make_actor()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    base = 128 + 60 + 20 + 57 + 7
    keep = list(range(base)) + [base + i for i in range(24)] + [base + 25 + i for i in range(6)] \
        + [base + 31 + i for i in range(30)]
    v2 = dict(sd)
    v2["mlp.mlp.0.weight"] = sd["mlp.mlp.0.weight"][:, keep]
    last = [k for k in sd if k.startswith("p2.mlp.") and k.endswith(".weight")][-1]
    rows = list(range(24)) + list(range(25, 31))
    v2[last] = sd[last][rows]
    v2[last[:-6] + "bias"] = sd[last[:-6] + "bias"][rows]
    v2["p2.tgt_mean"] = sd["p2.tgt_mean"][:24]
    v2["p2.tgt_std"] = sd["p2.tgt_std"][:24]
    w = make_actor()
    w.load_state_dict(v2)
    hw = w.state_dict()["mlp.mlp.0.weight"]
    assert torch.equal(hw[:, keep], v2["mlp.mlp.0.weight"])
    assert float(hw[:, [base + 24, base + 31 + 30]].abs().max()) == 0.0
    assert float(w.state_dict()[last][24].abs().max()) == 0.0


def test_parameter_count_and_cpu_latency():
    m = make_actor().eval()
    total = sum(p.numel() for p in m.parameters())
    parts = {k: sum(p.numel() for p in getattr(m, k).parameters()) for k in ("rnn", "mlp", "predictor", "p2")}
    j = torch.jit.script(m.as_jit().eval())
    j = torch.jit.optimize_for_inference(torch.jit.freeze(j)) if hasattr(torch.jit, "freeze") else j
    x = actor_obs(1)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(10):
            j(x)
        n = 100
        t0 = time.perf_counter()
        for _ in range(n):
            j(x)
        dt = (time.perf_counter() - t0) / n
    torch.set_num_threads(threads)
    print(f"[INFO] actor parameters {total:,} ({parts}); exported actor CPU latency, batch 1, 1 thread: "
          f"{dt * 1e3:.2f} ms per step (50 Hz budget 20 ms)")
    assert total < 2_000_000
    assert dt < 0.020


if __name__ == "__main__":
    run_all(sys.modules[__name__])
