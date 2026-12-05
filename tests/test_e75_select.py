"""E75 checkpoint selection rule (train/branches/eval_e75.py): vetoes vs S75 without the std limit, +20 ms falls, then
fewest falls at 0 ms + 20 ms, then the faster, then the earlier checkpoint."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train" / "branches"))
import eval_e75 as E  # noqa: E402


def metrics(falls=(10, 10), lat=10, std=1.9, v=6.0):
    return {"std": std, "falls_screen": falls[0], "falls_fresh": falls[1], "falls_lat20": lat, "runs_lat20": 288,
            "speed": {"0kg@6.5": v, "10kg@6.5": v - 0.5}, "obstacle": {"cruise55": 3.0}, "audit_pass": 275,
            "audit_fall_scen": [], "audit_selfc_scen": [], "slope_falls": 0, "slope_runs": 72,
            "thigh_win5s_max": 28.0, "org": {"0kg@6.5": v, "10kg@6.5": v - 0.5}}


class TestE75Select(unittest.TestCase):
    def test_std_not_a_veto(self):
        s = metrics()
        self.assertEqual(E.vetoes(metrics(std=1.9), s), [])

    def test_lat20_veto(self):
        s = metrics(lat=10)
        self.assertTrue(any("+20 ms" in x for x in E.vetoes(metrics(lat=13), s)))
        self.assertEqual(E.vetoes(metrics(lat=12), s), [])

    def test_order(self):
        s = metrics()
        c = {"E75_100": metrics(falls=(9, 9), lat=9), "E75_300": metrics(falls=(8, 8), lat=8),
             "E75_399": metrics(falls=(8, 8), lat=8, v=6.05), "E75_200": metrics(falls=(30, 30))}
        best, rows = E.choose(c, s)
        self.assertEqual(best, "E75_399")                      # same falls, faster
        self.assertTrue(rows["E75_200"]["vetoes"])             # +40 falls
        c["E75_399"] = copy.deepcopy(c["E75_300"])
        self.assertEqual(E.choose(c, s)[0], "E75_300")          # full tie: the earlier checkpoint

    def test_none(self):
        s = metrics()
        self.assertIsNone(E.choose({"E75_100": metrics(v=5.5)}, s)[0])   # every speed cell -0.5


if __name__ == "__main__":
    unittest.main()
