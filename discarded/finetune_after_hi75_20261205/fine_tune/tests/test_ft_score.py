"""ft_score.py vetoes (FINE_TUNE_STAGE.md 5)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train" / "branches" / "ft"))
import ft_score as fs  # noqa: E402


def mk(**kw):
    m = {"falls": 3, "runs": 72, "cruise": 4.0, "top0": 5.3, "top10": 5.0, "turn_flat": 0.8, "turn_slope": 0.5,
         "hold": 0.4, "cot": 1.0, "yaw_falls": 0, "ww": 10, "slope_falls": 0,
         "slope_selfc": 0, "audit_pass": 280, "audit_total": 307, "audit_sc": 0, "audit_falls": 0,
         "checks": {"a|hips near 0": True, "b|tracks vx": True}}
    m.update(kw)
    return m


class TestVetoes(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(fs.vetoes(mk(), mk()), [])
        self.assertEqual(fs.vetoes(mk(top0=5.21, ww=14, audit_pass=277, slope_falls=2), mk()), [])

    def test_each(self):
        ref = mk()
        for bad in (dict(audit_sc=1), dict(checks={"a|hips near 0": False, "b|tracks vx": True}), dict(audit_pass=276),
                    dict(slope_falls=3), dict(slope_selfc=1), dict(ww=30), dict(top0=5.1), dict(yaw_falls=1)):
            self.assertTrue(fs.vetoes(mk(**bad), ref), bad)

    def test_noncritical_loss_ok(self):
        self.assertEqual(fs.vetoes(mk(checks={"a|hips near 0": True, "b|tracks vx": False}), mk()), [])


class TestSummariesAndRanking(unittest.TestCase):
    def test_turn_hold(self):
        R = {"syaw0_turn3_up_0kg": {"wz_ratio": 0.8}, "syaw25_turn3_up_0kg": {"wz_ratio": 0.2},
             "syaw15_turn3_across_10kg": {"wz_ratio": 0.6}, "syaw25_hold_up_0kg": {"hold_speed_mps": 0.42},
             "syaw0_hold_up_0kg": {"hold_speed_mps": 0.9}, "syaw20_spin_+1_0kg": {"wz_ratio": 1.0, "fell": True}}
        s = fs.summarize_turn_hold(R)
        self.assertEqual(s["yaw_falls"], 1)
        self.assertAlmostEqual(s["hold"], 0.42)          # flat (0 deg) hold rows are not slope holds
        self.assertAlmostEqual(s["turn_flat"], 0.8)
        self.assertAlmostEqual(s["turn_slope"], 0.4)

    def test_power_per_speed(self):
        row = {"v_cmd": 5.0, "kg": 0.0, "vx_mean": 5.0, **{k: {"power_w": 25.0} for k in ("hip", "thigh", "calf", "wheel")}}
        self.assertAlmostEqual(fs.power_per_speed([row]), 20.0)

    def test_priority_slope_first(self):   # user D2: slope -> falls -> speed -> turning -> CoT
        noise = {k: fl for k, _, _, fl, _ in fs.SCORES}
        ctrl = mk(falls=8)
        W = {"fast": mk(falls=8, top0=5.6, top10=5.3), "holds": mk(falls=8, hold=0.2), "fewer_falls": mk(falls=2)}
        self.assertEqual(fs.rank_winners(W, ctrl, noise), ["holds", "fewer_falls", "fast"])


if __name__ == "__main__":
    unittest.main()
