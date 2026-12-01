"""ft_score.py vetoes (FINE_TUNE_STAGE.md 5)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train" / "branches" / "ft"))
import ft_score as fs  # noqa: E402


def mk(**kw):
    m = {"falls": 3, "runs": 72, "cruise": 4.0, "top0": 5.3, "top10": 5.0, "turn": 0.7, "ww": 10, "slope_falls": 0,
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
                    dict(slope_falls=3), dict(slope_selfc=1), dict(ww=30), dict(top0=5.1)):
            self.assertTrue(fs.vetoes(mk(**bad), ref), bad)

    def test_noncritical_loss_ok(self):
        self.assertEqual(fs.vetoes(mk(checks={"a|hips near 0": True, "b|tracks vx": False}), mk()), [])


if __name__ == "__main__":
    unittest.main()
