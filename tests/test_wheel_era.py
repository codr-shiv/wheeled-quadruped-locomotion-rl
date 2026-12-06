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
        for t in ("14_SW1", "15_SW2", "16_S70", "17_S75", "FT1"):
            self.assertEqual(R.wheel_env(t)["XT_WHEEL_ERA"], "w35")
        self.assertEqual([c[0] for c in R.CHAIN][:6], list(R.W40_STEPS))
        self.assertEqual(R.CHAIN[-1][0], "17_S75")                    # the chain ends at S75, then step 3 = FT stages
        self.assertEqual(R.CHAIN[-1][1:], ("S75", "configs/branches/SW2.yaml", 7.5, 500, 300, "16_S70", "16_S70", "", 0.25))
        self.assertEqual(R.FT, (("FT1", "FT1", "configs/branches/FT1.yaml", 7.0, 501, 300, "17_S75", "17_S75", 0.15, 3001),
                                ("FT2", "FT2b", "configs/branches/FT2b.yaml", 7.0, 400, 399, "FT1", "FT1", 0.35, 42)))
        self.assertEqual((R.CONV["dir"], R.CONV["from"], R.CONV["beta"], R.CONV["used"], R.CONV["anneal"], R.CONV["iters"],
                          R.CONV["cap"], R.CONV["config"], R.CONV["task"]),
                         ("CFT2", "FT2", 3.0, 1000, 1000, 1200, 7.0, "configs/branches/FT2b.yaml",
                          "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT"))   # method A on FT2 = final.pt
        self.assertFalse(hasattr(R, "STD"))
        f = R.export_flags(R.FT[-1][3])
        self.assertEqual((R.EXPORT_VX_MAX, f[f.index("--vx-max") + 1]), (7.0, "7"))   # this branch exports at 7 m/s
        self.assertEqual(R.export_flags(7.5), f)


if __name__ == "__main__":
    unittest.main()
