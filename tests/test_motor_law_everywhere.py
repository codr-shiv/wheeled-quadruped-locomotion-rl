"""Guard: the leg motor law is the organisers' posted o40 curve EVERYWHERE we train or evaluate (user 2026-12-02:
"make sure the curve is updated everywhere and this issue never arises").

    tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), 0 <= w <= 24.3 rad/s   (hip, thigh)
    knee: 2 tau(2 w); braking = the curve flipped; wheels stay on the DC law (14 N*m, 45 rad/s).

Fails if
  * any of our tools defaults to the organisers' linear DC law ("auto") when run without a law;
  * any training stage puts a hip / thigh / knee on anything but the curve actuator;
  * the training or the evaluation actuator deviates from the posted formula.
The vendored evaluator (third_party/) is the organisers' and stays byte-identical; our wrappers swap the law in.
CPU only.
"""
import argparse
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def posted(w: float) -> float:
    return max(min(38.71, 53.34 - 0.9759 * w - 0.04997 * w * w), 0.0)


class TestNoDcDefault(unittest.TestCase):
    def test_no_tool_defaults_to_dc(self):
        bad = []
        pats = (re.compile(r'XT_ACT_LAW["\']\s*,\s*["\']auto["\']'),
                re.compile(r'--actuator-model["\'][^\n]*default\s*=\s*["\'](auto|dcmotor|ideal)["\']'))
        for root in ("scripts", "train", "runners", "xterra_loco"):
            for f in (REPO / root).rglob("*.py"):
                s = f.read_text(errors="ignore")
                for p in pats:
                    for m in p.finditer(s):
                        bad.append(f"{f.relative_to(REPO)}: {m.group(0)}")
        self.assertEqual(bad, [], "tools must default to xterra2026 (the posted curve)")

    def test_actuator_cli_default(self):
        sys.path.insert(0, str(REPO / "scripts"))
        import _actuator as A
        ap = argparse.ArgumentParser()
        A.add_actuator_args(ap)
        self.assertEqual(ap.parse_args([]).actuator_model, "xterra2026")


class TestCurveValues(unittest.TestCase):
    def test_eval_actuator_matches_posted(self):
        sys.path.insert(0, str(REPO / "scripts"))
        import _actuator as A
        ns = argparse.Namespace(actuator_model="xterra2026", actuator_report=False)
        m = A.ActuatorModel(["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint"], [40, 40, 80, 14], None, ns)
        for w in (0.0, 5.0, 10.0, 15.0, 19.0, 24.0, 24.3):
            lo, hi = m.limits(np.array([w, -w, w / 2, 0.0]))
            self.assertAlmostEqual(float(hi[0]), posted(w), places=2)
            self.assertAlmostEqual(float(-lo[1]), posted(w), places=2)          # braking = flipped curve
            self.assertAlmostEqual(float(hi[2]), 2 * posted(w), places=2)      # knee 2 tau(2 w)
            self.assertAlmostEqual(float(hi[3]), 14.0, places=3)               # wheel stall (DC law)

    def test_training_actuator_matches_posted(self):
        from xterra_loco import actuator_curves as xtc
        for jn, k in (("FL_thigh_joint", 1), ("RR_hip_joint", 1), ("FL_calf_joint", 2)):
            r, _ = xtc.joint_ratio_nominal(jn)
            for w in (0.0, 5.0, 10.0, 15.0, 19.0, 24.0, -15.0):
                lo, hi = xtc.limits_torch(torch.tensor([[w / k]]), torch.tensor([[float(r)]]), torch.tensor([[1.0]]))
                self.assertAlmostEqual(float(hi), k * posted(abs(w)), places=2, msg=f"{jn} w={w}")
                self.assertAlmostEqual(float(-lo), k * posted(abs(w)), places=2, msg=f"{jn} w={w}")


class TestTrainingStages(unittest.TestCase):
    def test_every_stage_uses_the_curve_on_the_legs(self):
        from xterra_loco.mjlab.assets.dhav1w.xt_curve_actuator import XtCurveActuatorCfg
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs" / "pipeline.yaml"
            for st in (*E.STAGES, *E.EXTRA_STAGES):
                for play in (False, True):
                    cfg = E.e2e_env_cfg(st, play=play)
                    for a in cfg.scene.entities["robot"].articulation.actuators:
                        legs = not any("wheel" in e for e in a.target_names_expr)
                        if legs:
                            self.assertIsInstance(a, XtCurveActuatorCfg, f"{st} play={play} {a.target_names_expr}")
        finally:
            E.CONFIG_PATH = old


if __name__ == "__main__":
    unittest.main()
