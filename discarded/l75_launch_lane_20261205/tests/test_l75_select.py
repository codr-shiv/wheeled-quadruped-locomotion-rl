"""TestL75Select, moved from tests/test_e75_select.py (needs metrics() from that file and eval_l75.py)."""
class TestL75Select(unittest.TestCase):
    def test_target_gain_and_choice(self):
        sys.path.insert(0, str(REPO / "train" / "branches"))
        import eval_l75 as L
        s = metrics()
        s["org"] = {"10kg@4.0": 4.2, "10kg@5.0": 3.6, "10kg@6.0": 5.3, "0kg@6.0": 6.5}
        a = metrics(); a["org"] = {"10kg@4.0": 4.8, "10kg@5.0": 5.5, "10kg@6.0": 5.8, "0kg@6.0": 6.5}
        b = metrics(); b["org"] = {"10kg@4.0": 4.5, "10kg@5.0": 4.0, "10kg@6.0": 5.4, "0kg@6.0": 6.5}
        c = metrics(falls=(30, 30)); c["org"] = dict(a["org"])
        best, rows = L.choose({"L75_100": b, "L75_300": a, "L75_399": c}, s)
        self.assertEqual(best, "L75_300")                         # largest 10 kg gain among the passers
        self.assertTrue(rows["L75_399"]["vetoes"])                # more falls: vetoed despite the gain
        self.assertAlmostEqual(rows["L75_300"]["target_gain_10kg"], (0.6 + 1.9 + 0.5) / 3, places=6)


