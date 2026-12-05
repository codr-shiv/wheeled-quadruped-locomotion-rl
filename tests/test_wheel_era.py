"""XT_WHEEL_ERA: w35 (default, shipped) vs w40 (the plant S0 -> SX were trained on); run_all sets it per step."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROBE = """
import mujoco, xterra_loco.mjlab.assets.dhav1w.dhav1w_constants as C
m = C.get_spec().compile()
d = [m.dof_damping[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{l}_wheel_joint')]]
     for l in ('FL', 'FR', 'RL', 'RR')]
print(C.WHEEL_NO_LOAD_SPEED, C.WHEEL_MAX_SPEED, round(C.WHEEL_ROLL_LIMIT, 4), round(min(d), 8), round(max(d), 8))
"""


def probe(era):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    env.pop("XT_WHEEL_ERA", None)
    if era is not None:
        env["XT_WHEEL_ERA"] = era
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=REPO, env=env, capture_output=True, text=True, check=True)
    return [float(x) for x in out.stdout.split()[-5:]]


class TestWheelEra(unittest.TestCase):
    def test_default_is_shipped_w35(self):
        self.assertEqual(probe(None), [38.85, 35.0, 3.01, 0.0339, 0.0339])

    def test_w40_plant(self):
        nl, w, roll, dmin, dmax = probe("w40")
        self.assertEqual((nl, w, roll), (45.0, 40.0, 3.44))
        self.assertAlmostEqual(dmin, (14 * (1 - 40 / 45) - 0.2) / 40, places=7)
        self.assertEqual(dmin, dmax)

    def test_parser_sees_shipped_values(self):
        sys.path.insert(0, str(REPO))
        from xterra_loco.actuator_curves import constants
        C = constants()
        self.assertEqual((C.WHEEL_NO_LOAD_SPEED, C.WHEEL_MAX_SPEED), (38.85, 35.0))

    def test_run_all_eras(self):
        sys.path.insert(0, str(REPO / "train"))
        import run_all as R
        self.assertEqual(R.wheel_env("pipeline")["XT_WHEEL_ERA"], "w40")
        for t in R.W40_STEPS:
            self.assertEqual(R.wheel_env(t)["XT_WHEEL_ERA"], "w40")
        for t in ("14_SW1", "15_SW2", "16_S70", "17_S75", "18_E75"):
            self.assertEqual(R.wheel_env(t)["XT_WHEEL_ERA"], "w35")
        self.assertEqual([c[0] for c in R.CHAIN][:6], list(R.W40_STEPS))
        self.assertEqual([c[0] for c in R.CHAIN][-2:], ["17_S75", "18_E75"])   # S75 -> E75 -> C75 (L75 dropped)
        self.assertEqual(R.CHAIN[-1][1:6], ("E75", "configs/branches/E75.yaml", 7.5, 400, 399))
        self.assertEqual(R.CHAIN[-1][6:], ("17_S75", "17_S75", "", 0.35))
        self.assertFalse(hasattr(R, "FT"))                     # the fine-tune is off the path
        self.assertEqual(R.wheel_env(R.STD["dir"])["XT_WHEEL_ERA"], "w35")   # step 19 C75: E75's wheels
        self.assertEqual((R.STD["dir"], R.STD["arms"], R.STD["from"], R.STD["cap"], R.STD["config"],
                          R.STD["anneal"], R.STD["iters"]),
                         ("19_C75", {"C75B": 0.3, "C75A": 3.0}, "18_E75", 7.5, "configs/branches/E75.yaml", 1000, 1200))
        self.assertIn("7.5", R.EXPORT_FLAGS)


if __name__ == "__main__":
    unittest.main()
