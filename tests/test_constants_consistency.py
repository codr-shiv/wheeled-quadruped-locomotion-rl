"""dhav1w_constants.py is the single source of truth: every pipeline stage, the deploy contract and the code must
agree with it (user rule 2026-11-29). Run: python -m unittest tests/test_constants_consistency.py"""

import io
import tokenize
import unittest
from pathlib import Path

import yaml

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import STAGES, e2e_env_cfg

REPO = Path(__file__).resolve().parents[1]
JOINTS = [f"{l}_{k}_joint" for l in ("FL", "FR", "RL", "RR") for k in ("hip", "thigh", "calf", "wheel")]
# Distinctive robot / motor numbers that may appear as code literals ONLY in dhav1w_constants.py.
BANNED = {"0.44049", "19.0315", "9.51575", "9.5157", "0.013841", "0.086", "3.44", "3.01", "38.85", "1.37528", "38.71", "53.34",
          "0.9759", "0.04997", "24.3", "0.03388889", "0.0339"}


def _cfgs():
    return {s: e2e_env_cfg(s) for s in STAGES}


class TestStagesUseTheConstants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfgs = _cfgs()

    def test_leg_actuators_official_curve_with_constant_parameters(self):
        for s, cfg in self.cfgs.items():
            acts = cfg.scene.entities["robot"].articulation.actuators
            legs = [a for a in acts if not any("wheel" in e for e in a.target_names_expr)]
            wheels = [a for a in acts if any("wheel" in e for e in a.target_names_expr)]
            self.assertEqual(len(legs), 2, s)
            for a in legs:
                self.assertEqual(type(a).__name__, "XtCurveActuatorCfg", s)
                knee = any("calf" in e for e in a.target_names_expr)
                self.assertEqual(a.stiffness, C.STIFFNESS_KNEE if knee else C.STIFFNESS_HIP)
                self.assertEqual(a.damping, C.DAMPING_KNEE if knee else C.DAMPING_HIP)
                self.assertEqual(a.effort_limit, C.EFFORT_KNEE if knee else C.EFFORT_HIP)
                self.assertEqual(a.velocity_limit, C.KNEE_NO_LOAD_SPEED if knee else C.HIP_NO_LOAD_SPEED)
                self.assertEqual(a.armature, C.ARMATURE_LEG)
                if s in ("S5", "S6"):   # latency stages: capacity 8 substeps (40 ms), lag held per episode
                    self.assertEqual((a.delay_min_lag, a.delay_max_lag, a.delay_hold_prob), (1, 8, 1.0))
                else:
                    self.assertEqual((a.delay_min_lag, a.delay_max_lag),
                                     (C.DHAV1W_HIP_DELAYED_CFG.delay_min_lag, C.DHAV1W_HIP_DELAYED_CFG.delay_max_lag))
            (w,) = wheels
            ref = C.DHAV1W_WHEEL_ACTUATOR_CFG
            for f in ("stiffness", "damping", "effort_limit", "saturation_effort", "velocity_limit", "armature"):
                self.assertEqual(getattr(w, f), getattr(ref, f), (s, f))
            self.assertEqual(type(w).__name__, "DcMotorActuatorCfg")

    def test_collision_init_state_and_contract(self):
        for s, cfg in self.cfgs.items():
            robot = cfg.scene.entities["robot"]
            self.assertEqual(tuple(robot.collisions), (C.FULL_COLLISION,), s)
            self.assertEqual(robot.collisions[0].conaffinity, 1)
            self.assertEqual(robot.init_state, C.INIT_STATE, s)
            self.assertEqual(robot.articulation.soft_joint_pos_limit_factor, C.SOFT_JOINT_POS_LIMIT_FACTOR)
            self.assertAlmostEqual(cfg.rewards["base_height"].params["target_height"], C.STANCE_HEIGHT)
            self.assertAlmostEqual(cfg.rewards["soft_torque_limit"].params["law"] == "plant", True)
            if s == "S0":   # learns to stand and roll first: no fall penalty
                self.assertNotIn("fall_penalty", cfg.rewards)
            else:           # exactly -250 reward units per fall from S1 on
                self.assertAlmostEqual(cfg.rewards["fall_penalty"].weight * cfg.sim.mujoco.timestep * cfg.decimation, -250.0)

    def test_vy_yaw_full_from_s1(self):
        for s, cfg in self.cfgs.items():
            cl = cfg.curriculum["command_levels"]
            r = cfg.commands["twist"].ranges
            if s == "S0":
                self.assertEqual(tuple(cl.params.get("fixed_axes", ())), ())
            else:
                self.assertEqual(tuple(cl.params["fixed_axes"]), ("lin_vel_y", "ang_vel_z"))
                self.assertEqual((tuple(r.lin_vel_y), tuple(r.ang_vel_z)), ((-1.0, 1.0), (-1.5, 1.5)))

    def test_action_scales_and_wheel_clip(self):
        for s, cfg in self.cfgs.items():
            for name, term in cfg.actions.items():
                sc = getattr(term, "scale", None)
                if isinstance(sc, dict):
                    for k, v in sc.items():
                        ref = {**C.DHAV1W_ACTION_SCALE, **C.DHAV1W_WHEEL_ACTION_SCALE}
                        self.assertEqual(v, ref[k], (s, name, k))
                clip = getattr(term, "clip", None)
                if isinstance(clip, dict):
                    for k, v in clip.items():
                        self.assertEqual(tuple(v), (-C.DHAV1W_WHEEL_VEL_LIMIT, C.DHAV1W_WHEEL_VEL_LIMIT), (s, name, k))


class TestDeployContract(unittest.TestCase):
    def _check(self, path: Path):
        d = yaml.safe_load(open(path))
        order = d["joint_names"]
        self.assertEqual(order, JOINTS)
        kp = {"hip": C.STIFFNESS_HIP, "thigh": C.STIFFNESS_HIP, "calf": C.STIFFNESS_KNEE, "wheel": 0.0}
        kd = {"hip": C.DAMPING_HIP, "thigh": C.DAMPING_HIP, "calf": C.DAMPING_KNEE, "wheel": C.WHEEL_DAMPING}
        eff = {"hip": C.EFFORT_HIP, "thigh": C.EFFORT_HIP, "calf": C.EFFORT_KNEE, "wheel": C.EFFORT_WHEEL}
        for i, j in enumerate(order):
            k = j.split("_")[1]
            self.assertAlmostEqual(d["stiffness"][i], kp[k], places=5, msg=j)
            self.assertAlmostEqual(d["damping"][i], kd[k], places=5, msg=j)
            self.assertAlmostEqual(d["effort_limit"][i], eff[k], places=5, msg=j)
            ref = C.INIT_STATE.joint_pos.get(j, 0.0)
            self.assertAlmostEqual(d["default_joint_pos"][i], ref, places=5, msg=j)
        if path in (REPO / "deploy.yaml", REPO / "submission" / "deploy.yaml"):
            vnl = d["actuator"]["velocity_limit"]
            exp_vnl = {"hip": C.HIP_NO_LOAD_SPEED, "thigh": C.HIP_NO_LOAD_SPEED,
                       "calf": C.KNEE_NO_LOAD_SPEED, "wheel": C.WHEEL_NO_LOAD_SPEED}
            for i, j in enumerate(order):
                k = j.split("_")[1]
                self.assertAlmostEqual(vnl[i], exp_vnl[k], places=5, msg=j)
            for l in ("FL", "FR", "RL", "RR"):
                self.assertEqual(tuple(d["actions"][f"Vel_{l}"]["clip"][f"{l}_wheel_joint"]),
                                 (-C.DHAV1W_WHEEL_VEL_LIMIT, C.DHAV1W_WHEEL_VEL_LIMIT))
        self.assertAlmostEqual(d["init_pos_z"], C.INIT_STATE.pos[2])
        self.assertAlmostEqual(d["pose_command"]["nominal_height"], C.STANCE_HEIGHT)

    def test_deploy_yamls(self):
        for p in (REPO / "deploy.yaml", REPO / "submission" / "deploy.yaml", REPO / "baselines" / "best_s2" / "deploy.yaml"):
            if p.exists():
                with self.subTest(path=str(p)):
                    self._check(p)


class TestNoDuplicatedLiterals(unittest.TestCase):
    def test_code_imports_instead_of_copying(self):
        hits = []
        for root in ("xterra_loco", "scripts", "runners", "train"):
            for f in (REPO / root).rglob("*.py"):
                if f.name == "dhav1w_constants.py":
                    continue
                for t in tokenize.generate_tokens(io.StringIO(f.read_text()).readline):
                    if t.type == tokenize.NUMBER and t.string in BANNED:
                        hits.append(f"{f.relative_to(REPO)}:{t.start[0]} {t.string}")
        self.assertEqual(hits, [], "robot constants duplicated as literals; import them from dhav1w_constants")


if __name__ == "__main__":
    unittest.main()
