"""r75 (step 18, docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md): config r75/r75.yaml = speed6_sw2.yaml + blocks; the new
lanes (gap, downhill brake, moving-only edge box, slippery wheels) are off by default, so s75 / sw2 / E75 envs are
unchanged; pure selection helpers behave as specified."""
import sys as _sys, pathlib as _pathlib  # this repo's own code first
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import math
import unittest
from pathlib import Path

import torch
import yaml

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import e2e_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6

REPO = Path(__file__).resolve().parents[2]
BR = REPO / "configs" / "branches"
NEW_KEYS = {"extra_self_clearance", "latency", "slope_terrain", "edge", "brake", "gap"}


class TestR75Config(unittest.TestCase):
    def test_r75_is_sw2_plus_blocks(self):
        sw2 = yaml.safe_load((BR / "speed6_sw2.yaml").read_text())
        r75 = yaml.safe_load((REPO / "r75" / "r75.yaml").read_text())
        self.assertEqual(set(r75["speed6"]) - set(sw2["speed6"]), NEW_KEYS)
        self.assertEqual({k: v for k, v in r75["speed6"].items() if k not in NEW_KEYS}, sw2["speed6"])
        self.assertEqual({k: v for k, v in r75.items() if k != "speed6"}, {k: v for k, v in sw2.items() if k != "speed6"})
        s = r75["speed6"]
        self.assertEqual(s["edge"]["box_yaw_p"], 0.0)          # no at-rest random-yaw spawns on boxes
        self.assertGreater(s["edge"]["box_min_v"], 0.0)
        self.assertGreater(s["edge"]["mid_brake_p"], 0.0)
        self.assertEqual(s["gap"]["cols"], ["flat", "random_rough"])   # never on box columns (L75 failure)
        self.assertEqual(s["impact_relax"], sw2["speed6"]["impact_relax"])   # M1a not applied

    def _build(self, name):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = (REPO / name) if "/" in name else (BR / name)
            return e2e_env_cfg("S4V", play=False)
        finally:
            E.CONFIG_PATH = old

    def test_sw2_lanes_off_by_default(self):
        c = self._build("speed6_sw2.yaml").commands["twist"]
        self.assertEqual((c.gap_share, c.mid_brake_p, c.edge_box_min_v, c.edge_box_share), (0.0, 0.0, 0.0, 0.0))

    def test_r75_builds_with_lanes(self):
        cfg = self._build("r75/r75.yaml")
        c = cfg.commands["twist"]
        self.assertAlmostEqual(c.gap_share, 0.35)
        self.assertEqual(len(c.gap_cols), 2)
        self.assertAlmostEqual(c.mid_brake_p, 0.5)
        self.assertAlmostEqual(c.edge_box_min_v, 2.0)
        self.assertAlmostEqual(c.brake_hi, 1.0)
        self.assertFalse(set(c.gap_cols) & set(c.edge_box_cols))
        self.assertAlmostEqual(cfg.events["tilt_gravity"].params["low_mu_frac"], 0.2)
        self.assertEqual(cfg.events["edge_reset"].params["box_yaw_p"], 0.0)
        self.assertIn("loop_latency", cfg.events)
        self.assertTrue(cfg.rewards["self_clearance"].params.get("extra_pairs"))
        self.assertIn("launch", cfg.curriculum)

    def _relax(self, cfg):
        return {n: t.params["relax_scale"] for n, t in cfg.rewards.items() if "relax_scale" in t.params}

    def test_impact_relax_scale_by_term(self):
        base = self._relax(self._build("r75/r75.yaml"))
        self.assertTrue(base and set(base.values()) == {0.0})          # default: one scale for every term
        for name in ("r75/r75b.yaml", "r75/r75c.yaml"):
            r = self._relax(self._build(name))
            self.assertEqual(r.pop("track_lin_vel_x_progress"), 0.5)   # M1a: only the progress term pays
            self.assertEqual(set(r.values()), {0.0})

    def test_round2_weights(self):
        w = lambda c: (c.rewards["self_clearance"].weight, c.rewards["sustained_torque"].weight)   # noqa: E731
        self.assertEqual(w(self._build("r75/r75b.yaml")), (-1.0, -3.0))   # default: no self_clearance_weight key
        self.assertEqual(w(self._build("r75/r75d.yaml")), (-1.0, -6.0))
        self.assertEqual(w(self._build("r75/r75e.yaml")), (-2.0, -3.0))

    def test_yaw_lane_cols(self):
        box = self._build("r75/r75l.yaml").commands["twist"]
        yaw = self._build("r75/r75r.yaml").commands["twist"]
        self.assertEqual(box.edge_box_share, 0.0)
        self.assertEqual(len(box.edge_box_cols), 4)                 # default: the box columns
        self.assertEqual(set(yaw.edge_box_cols), set(yaw.gap_cols))   # r75r: flat / random_rough
        self.assertEqual((yaw.edge_box_share, yaw.edge_box_min_v, yaw.lat_acc_max), (0.2, 2.0, box.lat_acc_max))

    def test_r75b_r75c_differ_from_r75_only_in_fix(self):
        r75 = yaml.safe_load((REPO / "r75" / "r75.yaml").read_text())["speed6"]
        for name, box in (("r75b.yaml", 0.15), ("r75c.yaml", 0.0)):
            s = yaml.safe_load((REPO / "r75" / name).read_text())["speed6"]
            self.assertEqual(s["gap"], {**r75["gap"], "share": 0.8})
            self.assertEqual(s["edge"], {**r75["edge"], "box_share": box})
            self.assertEqual(s["impact_relax"], {**r75["impact_relax"],
                                                 "scale_by_term": {"track_lin_vel_x_progress": 0.5}})
            self.assertEqual({k: v for k, v in s.items() if k not in ("gap", "edge", "impact_relax")},
                             {k: v for k, v in r75.items() if k not in ("gap", "edge", "impact_relax")})


class TestR75Helpers(unittest.TestCase):
    def test_gap_command(self):
        vx = torch.tensor([0.0, -0.3, 3.0, 6.5])
        lo = s6.gap_command(vx, torch.zeros(4), 7.5, 1.5, 7.5)
        hi = s6.gap_command(vx, torch.ones(4), 7.5, 1.5, 7.5)
        self.assertTrue(torch.allclose(lo, torch.tensor([1.5, 1.5, 4.5, 7.5])))
        self.assertTrue(torch.allclose(hi, torch.full((4,), 7.5)))
        self.assertTrue(bool((s6.gap_command(vx, torch.rand(4), 7.5, 1.5, 7.5) - vx.clamp_min(0)).ge(0).all()))

    def test_downhill_brake_mask(self):
        s10 = math.sin(math.radians(10.0))
        g_x = torch.tensor([s10, s10, -s10, 0.0, s10])     # downhill, downhill, uphill, flat, downhill
        vx = torch.tensor([3.0, 1.0, 3.0, 3.0, 3.0])
        u = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.9])
        m = s6.downhill_brake_mask(g_x, vx, u, 0.3, 5.0, 2.0)
        self.assertEqual(m.tolist(), [True, False, False, False, False])

    def test_slippery_wheel_mask(self):
        sel = torch.tensor([True, True, False])
        m = dt.slippery_wheel_mask(sel, torch.tensor([0.1, 0.9, 0.1]), torch.tensor([0, 2, 1]))
        self.assertEqual(m.tolist(), [[False, False, True, True], [False, False, True, False], [False] * 4])


if __name__ == "__main__":
    unittest.main()
