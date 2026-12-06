"""r75 gate (r75/eval_r75.py) and step 19 recipe (train/run_all.py STD): no speed loss vetoes, +20 ms and hw
vetoes, std limit only with --with-std, ranking (falls, hw fixed, speed, earlier checkpoint)."""
import sys as _sys, pathlib as _pathlib  # this repo's own code first
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import importlib.util
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load("eval_r75", "r75/eval_r75.py")
RA = _load("run_all_r75", "train/run_all.py")


def M(falls=30, lat=120, std=1.9, speed=6.5, obst=3.0, org=5.0, hw=("CMD_05", "WFR_26")):
    return {"std": std, "falls_screen": falls // 2, "falls_fresh": falls - falls // 2,
            "speed": {"0kg@7.0": speed, "10kg@7.0": speed - 0.8}, "obstacle": {"cruise55": obst, "steer4": obst + 1},
            "audit_pass": 275, "audit_fall_scen": [], "audit_selfc_scen": [], "audit_errors": [], "slope_errors": [],
            "slope_falls": 0, "thigh_win5s_max": 28.4, "org": {"10kg@5.0": org, "0kg@7.0": org + 1.5},
            "falls_lat20": lat, "runs_lat20": 288, "hw_failed": list(hw)}


class TestGate(unittest.TestCase):
    def test_same_passes_and_speed_loss_vetoed(self):
        s = M()
        self.assertEqual(E.vetoes(M(), s), [])
        self.assertTrue(E.vetoes(M(speed=6.3), s))     # flat cell -0.2 > 0.10
        self.assertTrue(E.vetoes(M(obst=2.8), s))      # obstacle -0.2 > 0.15 and below the 3.0 floor
        self.assertEqual(E.vetoes(M(obst=3.5), M(obst=4.5)), [])   # user: obstacle speed in 3-4 m/s is fine
        self.assertTrue(E.vetoes(M(obst=2.0), M(obst=2.3)))         # start below the floor: relative rule
        self.assertTrue(E.vetoes(M(org=3.9), s))       # organiser 10 kg cell below 0.8 x start (stall)

    def test_lat20_and_new_hw_failures_vetoed_infeasible_ignored(self):
        s = M()
        self.assertTrue(E.vetoes(M(lat=123), s))
        self.assertTrue(E.vetoes(M(hw=("CMD_05", "WFR_26", "ACT_13")), s))
        self.assertEqual(E.vetoes(M(hw=("CMD_05",)), M(hw=("CMD_05",))), [])
        self.assertEqual(E.hw_new(M(hw=("WFR_26",)), M(hw=())), [])   # physically unholdable: never a veto

    def test_std_limit_only_with_flag(self):
        s = M()
        self.assertEqual(E.vetoes(M(std=1.9), s), [])
        self.assertTrue(E.vetoes(M(std=1.9), s, with_std=True))
        self.assertEqual(E.vetoes(M(std=0.25), s, with_std=True), [])

    def test_choice_order(self):
        s = M()
        c = {"r75_300": M(falls=28, lat=110), "r75_399": M(falls=26, lat=110), "r75_200": M(speed=6.2)}
        best, rows = E.choose(c, s)
        self.assertEqual(best, "r75_399")              # fewest falls among passers; r75_200 vetoed (speed)
        self.assertTrue(rows["r75_200"]["vetoes"])
        best, _ = E.choose({"r75_300": M(hw=("WFR_26",)), "r75_399": M()}, s)
        self.assertEqual(best, "r75_300")              # same falls: more hw scenarios fixed
        self.assertEqual(E.choose({"a_1": M(speed=6.0)}, s)[0], None)


class TestStdStep(unittest.TestCase):
    def test_recipe(self):
        S = RA.STD
        self.assertEqual((S["from"], S["cap"], S["beta"], S["anneal"], S["iters"]), ("r75", 7.5, 3.0, 1000, 1200))
        self.assertEqual(RA.std_env()[0], "r75/r75.yaml")
        self.assertIn("7.5", RA.EXPORT_FLAGS)
        self.assertEqual(RA.CHAIN[-1][0], "r75")


if __name__ == "__main__":
    unittest.main()
