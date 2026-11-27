"""The fused Numba kernels must match their torch references.

* self-gaps: ``_numba_gaps`` vs ``self_clearance.SelfClearance.gaps_from_frames`` (all RR 9.2 pairs);
* per-step geometry: ``_numba_geom`` vs ``cg_state._geom_torch``;
* Layer A: ``rl/_numba_layer_a`` vs ``PhysicsWrapper.frame_features``.

    PYTHONPATH=.:/home/robotics/numba_lib python -m unittest tests.test_numba_gaps -v
Skipped when numba is not installed.
"""
import os
import unittest
from functools import lru_cache

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import _numba_gaps
from xterra_loco.mjlab.tasks.velocity.mdp import cg_state


@lru_cache(maxsize=1)
def _clearance():
    from pathlib import Path

    import mujoco

    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
    from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance

    m = mujoco.MjModel.from_xml_path(str(Path(dc.__file__).resolve().parent / "xmls" / "dhav1w.xml"))
    return self_clearance.from_mj_model(m)


def _gap_frames(B: int, seed: int = 0):
    """Random base-frame centres and unit axes of the capsule / disk rows (some overlapping)."""
    S = _clearance()
    g = torch.Generator().manual_seed(seed)
    R = len(S.rows)
    c = torch.randn(B, R, 3, generator=g) * 0.15
    a = torch.nn.functional.normalize(torch.randn(B, R, 3, generator=g), dim=-1)
    a[: B // 8, :, 0] = 0.95                     # near-x axes exercise the other disk-basis branch
    a = torch.nn.functional.normalize(a, dim=-1)
    return S, c.float(), a.float()


def _legs(B: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    hip = torch.tensor([[0.22, 0.15, 0.0], [0.22, -0.15, 0.0], [-0.22, 0.15, 0.0], [-0.22, -0.15, 0.0]])
    t_b = hip + 0.03 * torch.randn(B, 4, 3, generator=g)
    k_b = t_b + torch.tensor([0.10, 0.0, -0.17]) + 0.08 * torch.randn(B, 4, 3, generator=g)
    w_b = k_b + torch.tensor([-0.10, 0.0, -0.18]) + 0.08 * torch.randn(B, 4, 3, generator=g)
    return t_b.float(), k_b.float(), w_b.float()


@unittest.skipUnless(_numba_gaps._HAVE_NUMBA, "numba not installed")
class TestNumbaGaps(unittest.TestCase):
    def test_cpu_matches_torch(self):
        S, c, a = _gap_frames(1024)
        ref = S.gaps_from_frames(c, a)
        got = _numba_gaps.self_gaps_cpu(S, c, a)
        self.assertEqual(tuple(got.shape), (1024, len(S.pairs)))
        self.assertGreater(float((ref < 0).float().mean()), 0.0)   # overlaps covered
        self.assertLess(float((got - ref).abs().max()), 1e-5)

    def test_switch_routes_through_numba(self):
        S, c, a = _gap_frames(64, seed=1)
        ref = S.gaps_from_frames(c, a)
        os.environ["XT_NUMBA"] = "1"
        try:
            got = _numba_gaps.try_self_gaps(S, c, a)
        finally:
            os.environ.pop("XT_NUMBA", None)
        self.assertIsNotNone(got)
        self.assertLess(float((got - ref).abs().max()), 1e-5)
        self.assertIsNone(_numba_gaps.try_self_gaps(S, c, a))   # switch off: torch path

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_matches_torch(self):
        S, c, a = _gap_frames(2048, seed=2)
        ref = S.gaps_from_frames(c, a)
        got = _numba_gaps.self_gaps_cuda(S, c.cuda(), a.cuda()).cpu()
        self.assertLess(float((got - ref).abs().max()), 1e-5)


def _geom_inputs(B: int, seed: int = 0, device: str = "cpu"):
    """Random tilted robots: quat (w,x,y,z), base pos, up vector in the base frame, CG, wheel/knee/thigh
    world points, wheel forces, substep-mean sensor readings."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, 4, generator=g)
    q[:, 0] += 3.0  # mostly upright, some strongly tilted
    q = q / q.norm(dim=-1, keepdim=True)
    pos = torch.randn(B, 3, generator=g) + torch.tensor([0.0, 0.0, 0.45])
    up_b = torch.randn(B, 3, generator=g) * 0.2 + torch.tensor([0.0, 0.0, 1.0])
    up_b = up_b / up_b.norm(dim=-1, keepdim=True)
    t_b, k_b, w_b = _legs(B, seed)
    w_w = pos.unsqueeze(1) + w_b + 0.05 * torch.randn(B, 4, 3, generator=g)
    k_w = pos.unsqueeze(1) + k_b
    t_w = pos.unsqueeze(1) + t_b
    cg_w = pos + 0.08 * torch.randn(B, 3, generator=g)  # some CG outside the wheel quad
    F_w = 60.0 * torch.randn(B, 4, 3, generator=g)
    Fm_w = 60.0 * torch.randn(B, 4, 3, generator=g)
    return [x.float().to(device) for x in (q, pos, up_b, cg_w, w_w, k_w, t_w, F_w, Fm_w)]


@unittest.skipUnless(_numba_gaps._HAVE_NUMBA, "numba not installed")
class TestNumbaGeom(unittest.TestCase):
    def _compare(self, device: str):
        from xterra_loco.mjlab.tasks.velocity.mdp import _numba_geom

        q, pos, up_b, cg_w, w_w, k_w, t_w, F_w, Fm_w = _geom_inputs(2048, seed=7, device=device)
        c_w = w_w.clone()
        c_w[..., 2] -= cg_state.WHEEL_R
        for fm in (Fm_w, None):
            ref = cg_state._geom_torch(q, pos, up_b, cg_w, w_w, k_w, t_w, c_w, F_w, fm)
            got = _numba_geom.geometry(q, pos, up_b, cg_w, w_w, k_w, t_w, F_w, fm, cg_state.WHEEL_R)
            for k in _numba_geom.KEYS:
                r, o = ref[k].float(), got[k].float()
                self.assertEqual(tuple(o.shape), tuple(r.shape), k)
                tol = 1e-3 if k.startswith("f") else 1e-5  # forces are ~100 N: compare at 1e-5 relative
                self.assertLess(float((o - r).abs().max()), tol, f"{k} (substep history: {fm is not None})")

    def test_cpu_matches_torch(self):
        self._compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_matches_torch(self):
        self._compare("cuda")


def _frames(N: int, seed: int = 0, device: str = "cpu"):
    """Random 60-d actor frames in realistic ranges (scaled as in the observation)."""
    g = torch.Generator().manual_seed(seed)
    fr = torch.zeros(N, 60)
    fr[:, 0:3] = torch.randn(N, 3, generator=g) * 2
    fr[:, 3:6] = torch.randn(N, 3, generator=g) * 0.25
    gv = torch.tensor([0.0, 0.0, -1.0]) + 0.25 * torch.randn(N, 3, generator=g)
    fr[:, 6:9] = gv / gv.norm(dim=-1, keepdim=True)
    fr[:, 9:25] = torch.randn(N, 16, generator=g) * 0.3
    fr[:, 25:41] = torch.randn(N, 16, generator=g) * 0.6
    fr[:, 41:57] = torch.randn(N, 16, generator=g) * 1.5
    fr[:, 57:60] = torch.randn(N, 3, generator=g) * 0.1
    return fr.to(device)


@unittest.skipUnless(_numba_gaps._HAVE_NUMBA, "numba not installed")
class TestNumbaLayerA(unittest.TestCase):
    def _compare(self, device: str):
        from xterra_loco.mjlab.rl import _numba_layer_a
        from xterra_loco.mjlab.rl.cg_physics import PhysicsWrapper

        ph = PhysicsWrapper().to(device)
        fr = _frames(4096, seed=3, device=device)
        os.environ.pop("XT_NUMBA", None)
        ref = ph.frame_features(fr)
        got = _numba_layer_a.frame_features(ph, fr)
        for nm, r, o in zip(("feats", "c", "F", "up"), ref, got):
            self.assertEqual(tuple(o.shape), tuple(r.shape), nm)
            rel = float(((o - r).abs() / (r.abs() + 1.0)).max())
            self.assertLess(rel, 1e-3, nm)  # float64 kernel vs float32 torch (3x3 solve): ~1e-4

    def test_cpu_matches_torch(self):
        self._compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_matches_torch(self):
        self._compare("cuda")

    def test_torchscript_keeps_torch(self):
        from xterra_loco.mjlab.rl.cg_physics import PhysicsWrapper

        ph = PhysicsWrapper()
        s = torch.jit.script(ph)
        fr = _frames(16, seed=4)
        os.environ["XT_NUMBA"] = "1"
        try:
            a = s.frame_features(fr)
        finally:
            os.environ.pop("XT_NUMBA", None)
        b = ph.frame_features(fr)
        self.assertLess(float((a[0] - b[0]).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
