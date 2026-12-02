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


class TestNoRetiredNumbers(unittest.TestCase):
    def test_constants_are_the_curve(self):
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
        self.assertEqual((C.EFFORT_HIP, C.HIP_NO_LOAD_SPEED), (C.XT_PLATEAU, C.XT_ZERO_SPEED))
        self.assertAlmostEqual(C.EFFORT_KNEE, C.XT_PLATEAU * C.KNEE_REDUCTION)
        self.assertAlmostEqual(C.KNEE_NO_LOAD_SPEED, C.XT_ZERO_SPEED / C.KNEE_REDUCTION)

    def test_no_tracked_yaml_carries_the_retired_law(self):
        import subprocess
        sys.path.insert(0, str(REPO / "scripts"))
        import motor_curve_upgrade as U
        M = U.mapping()
        files = subprocess.run(["git", "ls-files", "*.yaml"], cwd=REPO, capture_output=True, text=True).stdout.split()
        bad = [f for f in files if not f.startswith("third_party/") and (REPO / f).exists()
               and U.upgrade_text((REPO / f).read_text(), M)[1]]
        self.assertEqual(bad, [], "run: python scripts/motor_curve_upgrade.py <file>")

    def test_evaluator_refuses_a_retired_deploy_yaml(self):
        sys.path.insert(0, str(REPO / "scripts"))
        import _actuator as A
        C = A._C
        names = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint"]
        old = {"actuator": {"kind": ["dc_motor"] * 4,
                            "saturation_effort": [C.RETIRED_LEG_EFFORT] * 2 + [C.RETIRED_LEG_EFFORT * 2, C.EFFORT_WHEEL],
                            "velocity_limit": [C.RETIRED_LEG_NO_LOAD_SPEED] * 2 + [C.RETIRED_LEG_NO_LOAD_SPEED / 2,
                                                                                   C.WHEEL_NO_LOAD_SPEED]}}
        ns = argparse.Namespace(actuator_model="xterra2026", actuator_report=False)
        with self.assertRaises(SystemExit):
            A.ActuatorModel(names, [C.RETIRED_LEG_EFFORT] * 4, old, ns)
        new = {"actuator": {"kind": ["dc_motor"] * 4,
                            "saturation_effort": [C.EFFORT_HIP, C.EFFORT_HIP, C.EFFORT_KNEE, C.EFFORT_WHEEL],
                            "velocity_limit": [C.HIP_NO_LOAD_SPEED, C.HIP_NO_LOAD_SPEED, C.KNEE_NO_LOAD_SPEED,
                                               C.WHEEL_NO_LOAD_SPEED]}}
        m = A.ActuatorModel(names, [C.EFFORT_HIP, C.EFFORT_HIP, C.EFFORT_KNEE, C.EFFORT_WHEEL], new, ns)
        lo, hi = m.limits(np.zeros(4))
        self.assertAlmostEqual(float(hi[0]), posted(0.0), places=3)


class TestCurveValues(unittest.TestCase):
    def test_eval_actuator_matches_posted(self):
        sys.path.insert(0, str(REPO / "scripts"))
        import _actuator as A
        ns = argparse.Namespace(actuator_model="xterra2026", actuator_report=False)
        E = [A._C.EFFORT_HIP, A._C.EFFORT_HIP, A._C.EFFORT_KNEE, A._C.EFFORT_WHEEL]   # the curve's stall torques
        m = A.ActuatorModel(["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint"], E, None, ns)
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
