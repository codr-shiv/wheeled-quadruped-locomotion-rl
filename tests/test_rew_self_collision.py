"""RR 9.2 self-clearance: pair coverage, stance gaps (the stance pays 0 with the chosen r), hips in the 10 deg
free band pay 0, crossed legs pay, primitive distances. Run: python -m unittest tests.test_rew_self_collision"""

import collections
import math
import unittest

import mujoco
import numpy as np
import torch

from _rew_fake import mj_model
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc


def pose_gaps(hip_in: float = 0.0, extra=None):
    """Gaps (P,) at the default stance with every hip rotated ``hip_in`` rad toward the body."""
    m = mj_model()
    d = mujoco.MjData(m)
    d.qpos[3] = 1.0
    d.qpos[2] = 0.6
    for n, q in dc.INIT_STATE.joint_pos.items():
        if "*" not in n:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    for leg, sgn in (("FL", -1), ("RL", -1), ("FR", 1), ("RR", 1)):
        d.qpos[m.jnt_qposadr[m.joint(f"{leg}_hip_joint").id]] = sgn * hip_in
    for n, q in (extra or {}).items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    mujoco.mj_forward(m, d)
    gids = [g for g in range(m.ngeom) if m.geom(g).name]
    quats = []
    for g in gids:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        quats.append(q)
    S = sc.from_mj_model(m, gids)
    b = m.body("base").id
    t = lambda x: torch.tensor(np.array(x), dtype=torch.float32).unsqueeze(0)  # noqa: E731
    g = S.gaps(t([d.geom_xpos[i] for i in gids]), t(quats), t(d.xpos[b]), t(d.xquat[b]))[0]
    return S, g


class SelfClearance(unittest.TestCase):
    def test_pairs_cover_rr_categories(self):
        S, _ = pose_gaps()
        cats = collections.Counter(S.categories)
        for c in ("trunk-thigh", "trunk-calf", "trunk-wheel", "thigh-thigh", "calf-calf", "wheel-wheel", "wheel-calf",
                  "calf-hip"):
            self.assertGreater(cats[c], 0, c)
        self.assertEqual(len(S.pairs), 174)

    def test_stance_pays_nothing_and_gaps(self):
        S, g = pose_gaps()
        r = torch.tensor(S.pair_r)
        self.assertEqual(sc.barrier(g.unsqueeze(0), r).item(), 0.0)
        mins = {}
        for c, v in zip(S.categories, g.tolist()):
            mins[c] = min(mins.get(c, 1.0), v)
        # stance gaps (m) documented in self_clearance.PAIR_R; thigh-trunk is the closest pair
        self.assertAlmostEqual(mins["trunk-thigh"], 0.0336, delta=0.002)
        self.assertEqual(min(mins, key=mins.get), "trunk-thigh")
        for c, v in mins.items():
            self.assertGreater(v, sc.PAIR_R[c], c)

    def test_hip_free_band_pays_nothing_and_extremes_pay(self):
        S, g10 = pose_gaps(math.radians(10.0))
        r = torch.tensor(S.pair_r)
        self.assertEqual(sc.barrier(g10.unsqueeze(0), r).item(), 0.0)
        _, g24 = pose_gaps(0.419)
        self.assertGreater(sc.barrier(g24.unsqueeze(0), r).item(), 0.5)    # thighs near the trunk, legs crossing
        self.assertLess(g24.min().item(), 0.0)

    def test_primitives(self):
        p1, d1 = torch.tensor([[0.0, 0, 0]]), torch.tensor([[0.0, 0, 1]])
        p2, d2 = torch.tensor([[0.1, 0, 0]]), torch.tensor([[0.0, 0, 1]])
        self.assertAlmostEqual(sc.seg_seg(p1, d1, p2, d2).item(), 0.1, places=6)
        half = torch.tensor([0.5, 0.5, 0.5])
        self.assertAlmostEqual(sc.point_box_signed(torch.tensor([[0.55, 0, 0]]), torch.zeros(1, 3), half).item(), 0.05, places=6)
        self.assertLess(sc.point_box_signed(torch.tensor([[0.4, 0, 0]]), torch.zeros(1, 3), half).item(), 0.0)
        n = torch.tensor([[0.0, 1.0, 0.0]])
        self.assertAlmostEqual(sc.disk_point(torch.zeros(1, 3), n, 0.086, 0.027, torch.tensor([[0.0, 0.127, 0.0]])).item(),
                               0.1, places=6)
        self.assertAlmostEqual(sc.disk_point(torch.zeros(1, 3), n, 0.086, 0.027, torch.tensor([[0.186, 0.0, 0.0]])).item(),
                               0.1, places=6)


if __name__ == "__main__":
    unittest.main()
