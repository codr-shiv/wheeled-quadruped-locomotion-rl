"""Wheel top speed 33-35 rad/s (xTerra hardware notice 2026-12-03). CPU only.

The two free-spin laws (training speed6_terms and evaluation scripts/_wheel_limit agree, and MuJoCo really settles at
W), the anneal band, the gate targets, the wheel34 config (= X2's stage5 config + one block), the env wiring (event
last, after the ADR sampler), and the evaluation hook (off unless XT_WHEEL_W is set).
"""
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6  # noqa: E402

_spec = importlib.util.spec_from_file_location("_wl_test", str(REPO / "scripts" / "_wheel_limit.py"))
wl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wl)

HINGE = """<mujoco><option timestep="0.002"/><worldbody><body><inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>
<joint name="FL_wheel_joint" type="hinge" axis="0 1 0" damping="{b}" armature="0.01" frictionloss="0.2"/></body>
</worldbody></mujoco>"""


def free_spin(b: float, vnl: float, seconds: float = 20.0) -> float:
    """Wheel in the air: DC-law torque 14 (1 - w / vnl) against MuJoCo's damping + frictionloss; final speed."""
    m = mujoco.MjModel.from_xml_string(HINGE.format(b=b))
    d = mujoco.MjData(m)
    for _ in range(int(seconds / m.opt.timestep)):
        d.qfrc_applied[0] = 14.0 * (1.0 - d.qvel[0] / vnl)
        mujoco.mj_step(m, d)
    return float(d.qvel[0])


class TestLaws(unittest.TestCase):
    def test_nominal_is_mjcf(self):
        self.assertAlmostEqual(float(s6.wheel_damping_for_w(40.0)), C.WHEEL_JOINT_DAMPING, places=7)
        self.assertAlmostEqual(float(s6.wheel_vnl_for_w(40.0, C.WHEEL_JOINT_DAMPING)), 45.0, places=6)

    def test_train_eval_agree(self):
        for w in (32.5, 33.0, 34.0, 35.0, 35.5):
            self.assertAlmostEqual(float(s6.wheel_damping_for_w(w)), wl.damping_for(w), places=9)
            self.assertAlmostEqual(float(s6.wheel_vnl_for_w(w, wl.B_MJCF)), wl.vnl_for(w), places=6)
        self.assertAlmostEqual(wl.damping_for(34.0), 0.0947712, places=6)

    def test_mujoco_settles_at_w(self):
        for w in (33.0, 34.0, 35.0):
            self.assertAlmostEqual(free_spin(wl.damping_for(w), 45.0), w, delta=0.02)
            self.assertAlmostEqual(free_spin(C.WHEEL_JOINT_DAMPING, wl.vnl_for(w)), w, delta=0.02)
        # ADR-scaled damping (x 1.15) with the vnl solved for it: still W
        b = C.WHEEL_JOINT_DAMPING * 1.15
        self.assertAlmostEqual(free_spin(b, float(s6.wheel_vnl_for_w(34.0, b))), 34.0, delta=0.02)


class TestSchedule(unittest.TestCase):
    def test_band(self):
        self.assertEqual(s6.wheel_band(0, 40.0, 32.5, 35.5, 300, 24), (40.0, 40.0, 0.0))
        lo, hi, f = s6.wheel_band(150 * 24, 40.0, 32.5, 35.5, 300, 24)
        self.assertAlmostEqual(f, 0.5)
        self.assertAlmostEqual(lo, 36.25)
        self.assertAlmostEqual(hi, 37.75)
        self.assertEqual(s6.wheel_band(10 ** 6, 40.0, 32.5, 35.5, 300, 24), (32.5, 35.5, 1.0))
        self.assertEqual(s6.wheel_band(0, 40.0, 33.0, 35.0, 0, 24), (33.0, 35.0, 1.0))   # no anneal: held from 0

    def test_gates(self):
        r0, l0 = s6.roll_gates(0.0, 40.0, 32.5, 35.5)
        self.assertAlmostEqual(r0, C.WHEEL_ROLL_LIMIT)
        self.assertAlmostEqual(l0, 3.0)
        r1, l1 = s6.roll_gates(1.0, 40.0, 32.5, 35.5)
        self.assertAlmostEqual(r1, 34.0 * C.DHAV1W_WHEEL_RADIUS)
        self.assertAlmostEqual(l1, 3.0 * 34.0 / 40.0)


class TestConfigAndEnv(unittest.TestCase):
    def test_config_is_stage5_plus_block(self):
        a = yaml.safe_load(open(REPO / "configs/branches/speed6_stage5.yaml"))
        b = yaml.safe_load(open(REPO / "configs/branches/speed6_wheel34.yaml"))
        w = b["speed6"].pop("wheel_limit")
        self.assertEqual(a, b)
        self.assertEqual((w["start"], w["lo"], w["hi"], w["anneal_iters"], w["p_vnl"]), (40.0, 32.5, 35.5, 300, 0.5))
        self.assertNotIn("wheel_limit", a["speed6"])

    def test_env_wiring(self):
        from tests.test_speed6 import build
        e = build(REPO / "configs/branches/speed6_wheel34.yaml")
        ev = list(e.events)
        self.assertEqual(ev[-1], "wheel_limit")
        self.assertLess(ev.index("xt_adr_sample"), ev.index("wheel_limit"))
        self.assertIs(e.events["wheel_limit"].func, s6.wheel_limit_reset)
        self.assertIn("wheel_limit", e.curriculum)
        x2 = build(REPO / "configs/branches/speed6_stage5.yaml")
        self.assertNotIn("wheel_limit", x2.events)
        self.assertEqual(set(e.rewards), set(x2.rewards))


class TestGateCollection(unittest.TestCase):
    def test_nested_and_defaults(self):
        """A wrapper chain (outer._kw -> inner) and a gate left at its signature default are both found."""
        def inner(env, command_name="twist", v0=C.WHEEL_ROLL_LIMIT, v_wheel_target=3.0, std=0.5):
            return None

        class Wrap:
            def __init__(self, kw, f):
                self._kw, self._inner = kw, f

        class Cfg:
            def __init__(self, func, params):
                self.func, self.params = func, params

        class Cmd:
            acs_floor = C.WHEEL_ROLL_LIMIT

        class Env:
            pass

        env = Env()
        kw = {"command_name": "twist", "std": 0.5}
        env.reward_manager = type("R", (), {"_term_cfgs": [Cfg(Wrap(kw, inner), {"inner": None, "relax_v_gate": C.WHEEL_ROLL_LIMIT, "std": 0.5}),
                                                          Cfg(inner, {"v_lo": 3.0, "v_hi": C.WHEEL_ROLL_LIMIT})]})()
        cmd = type("T", (), {"cfg": Cmd()})()
        env.command_manager = type("M", (), {"get_term": lambda self, n: cmd})()
        g = s6.collect_roll_gates(env)
        keys = sorted((k, kind) for _, k, kind in g)
        self.assertIn(("v0", "roll"), keys)            # default, written into the inner kwargs
        self.assertIn(("v_wheel_target", "lo"), keys)
        self.assertIn(("relax_v_gate", "roll"), keys)
        self.assertIn(("v_lo", "lo"), keys)
        self.assertIn(("v_hi", "roll"), keys)
        self.assertIn(("acs_floor", "roll"), keys)
        self.assertEqual(kw["v0"], C.WHEEL_ROLL_LIMIT)
        roll, lo = s6.roll_gates(1.0, 40.0, 32.5, 35.5)
        for h, k, kind in g:
            s6._set(h, k, roll if kind == "roll" else lo)
        self.assertAlmostEqual(kw["v0"], 2.924)
        self.assertAlmostEqual(Cmd.acs_floor if False else cmd.cfg.acs_floor, 2.924)


class TestEvalHook(unittest.TestCase):
    def test_off_by_default(self):
        old = os.environ.pop("XT_WHEEL_W", None)
        try:
            self.assertIsNone(wl.target())
        finally:
            if old is not None:
                os.environ["XT_WHEEL_W"] = old

    def test_patch_model(self):
        m = mujoco.MjModel.from_xml_string(HINGE.format(b=C.WHEEL_JOINT_DAMPING))
        wl.patch_model(m, 34.0)
        self.assertAlmostEqual(float(m.dof_damping[0]), wl.damping_for(34.0), places=9)


class TestEndToEndPath(unittest.TestCase):
    """run_all.py / tb_sync_final.py carry wheel34 on the one path: X2 -> wheel34 -> std reduction of wheel34."""

    def test_run_all_chain(self):
        sys.path.insert(0, str(REPO / "train"))
        import run_all as R
        w = R.CHAIN[-1]
        self.assertEqual(w[:3], ("14_wheel34", "branch_wheel34", "configs/branches/speed6_wheel34.yaml"))
        self.assertEqual((w[3], w[4], w[5], w[6], w[7], w[8], w[9]), (7.0, 500, None, "13_x2_anchor399", "13_x2_anchor399", "", 0.2))
        self.assertEqual((R.STD["from"], R.STD["dir"], R.STD["config"]),
                         ("14_wheel34", "15_wheel34_std", "configs/branches/speed6_wheel34_hold.yaml"))
        self.assertEqual(R.WHEEL34_CANDIDATES, (300, 400, 499))

    def test_selection_rule_order(self):
        sys.path.insert(0, str(REPO / "train"))
        import run_all as R
        import json, tempfile
        def mk(d, falls, selfc, v10, v0):
            d.mkdir(parents=True)
            json.dump([{"fell": i < falls} for i in range(72)], open(d / "terrain72.json", "w"))
            (d / "audit").mkdir()
            json.dump({"results": {"a": {"fell": False, "self_contact_ticks": selfc}}}, open(d / "audit" / "audit.json", "w"))
            json.dump([{"v_cmd": c, "kg": kg, "vx_mean": v} for c in (6.0, 6.5) for kg, v in ((10.0, v10), (0.0, v0))],
                      open(d / "speed_34_damping.json", "w"))
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            mk(t / "a", 1, 0, 5.5, 6.0)
            mk(t / "b", 2, 0, 6.0, 6.0)
            mk(t / "c", 1, 3, 6.0, 6.0)
            mk(t / "d", 1, 0, 5.0, 6.5)
            k = {n: R.wheel34_score(t / n) for n in "abcd"}
            self.assertEqual(min(k, key=k.get), "a")   # fewest falls, no self-contact, then faster 10 kg

    def test_hold_config(self):
        a = yaml.safe_load(open(REPO / "configs/branches/speed6_wheel34.yaml"))
        b = yaml.safe_load(open(REPO / "configs/branches/speed6_wheel34_hold.yaml"))
        self.assertEqual(b["speed6"]["wheel_limit"]["anneal_iters"], 0)
        b["speed6"]["wheel_limit"]["anneal_iters"] = a["speed6"]["wheel_limit"]["anneal_iters"]
        self.assertEqual(a, b)

    def test_tensorboard_path(self):
        txt = open(REPO / "train/branches/tb_sync_final.py").read()
        self.assertIn('("W34", "14_wheel34", None, "wheel34")', txt)
        self.assertIn('("W34STD", "15_wheel34_std", 999, "wheel34_std")', txt)
        self.assertNotIn('"14_x2_std", 999', txt)


if __name__ == "__main__":
    unittest.main()


class TestPlanA(unittest.TestCase):
    """wheel34 plan A: ACS-exempt instant command steps + progress reward with a fixed normaliser."""

    def test_progress_norm(self):
        import torch
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        v, c = torch.tensor([4.0, 4.0]), torch.tensor([5.0, 7.0])
        old = dt.forward_progress_value(v, c, 1.0)
        self.assertTrue(torch.allclose(old, torch.tensor([0.8, 4.0 / 7.0])))   # unchanged default
        new = dt.forward_progress_value(v, c, 1.0, norm=7.0)
        self.assertTrue(torch.allclose(new, torch.tensor([4.0 / 7.0, 4.0 / 7.0])))   # same pay per m/s
        self.assertAlmostEqual(float(dt.forward_progress_value(torch.tensor([8.0]), torch.tensor([6.0]), 1.0, 7.0)), 6 / 7)

    def test_config_and_env(self):
        from tests.test_speed6 import build
        a = yaml.safe_load(open(REPO / "configs/branches/speed6_wheel34A.yaml"))
        h = yaml.safe_load(open(REPO / "configs/branches/speed6_wheel34_hold.yaml"))
        self.assertEqual(a["speed6"].pop("gap"), {"share": 0.25})
        self.assertEqual(a["speed6"].pop("progress_norm"), 7.0)
        self.assertEqual(a, h)
        e = build(REPO / "configs/branches/speed6_wheel34A.yaml")
        self.assertEqual(e.commands["twist"].gap_share, 0.25)
        t = e.rewards["track_lin_vel_x_progress"]
        self.assertEqual(t.params["norm"], 7.0)
        self.assertEqual(t.func, s6.impact_speed_relax)     # still wrapped by the impact relaxation
        b = build(REPO / "configs/branches/speed6_wheel34.yaml")
        self.assertEqual(b.commands["twist"].gap_share, 0.0)
        self.assertNotIn("norm", b.rewards["track_lin_vel_x_progress"].params)

    def test_gap_mask_skips_acs(self):
        import torch
        from types import SimpleNamespace as NS
        n = 2000
        Cmd = type("Cmd", (s6.Speed6VelocityCommand,), {"device": "cpu", "num_envs": n})
        cmd = Cmd.__new__(Cmd)
        cmd.cfg = NS(acs_delta=1.0, acs_floor=2.924, lane_lo=4.0, dash_lo=5.5, gap_share=0.25, lane_share=0.0,
                     ranges=NS(lin_vel_x=(-1.5, 7.0)))
        cmd.is_lane_env = torch.zeros(n, dtype=torch.bool)
        cmd.is_dash_env = torch.zeros(n, dtype=torch.bool)
        cmd.is_gap_env = torch.zeros(n, dtype=torch.bool)
        cmd.vel_command_b = torch.zeros(n, 3); cmd.vel_command_b[:, 0] = 7.0
        cmd.vel_command_w = cmd.vel_command_b.clone()
        cmd.robot = NS(data=NS(root_link_lin_vel_b=torch.zeros(n, 3)))
        cmd._speed_lanes = lambda ids: None
        torch.manual_seed(0)
        cmd._acs_clip(torch.arange(n))
        x = cmd.vel_command_b[:, 0]
        self.assertTrue(torch.all(x[cmd.is_gap_env] == 7.0))
        self.assertTrue(torch.allclose(x[~cmd.is_gap_env], torch.tensor(3.924)))
        self.assertAlmostEqual(float(cmd.is_gap_env.float().mean()), 0.25, delta=0.03)

    def test_gap_probe_summary(self):
        sys.path.insert(0, str(REPO / "train" / "eval"))
        import gap_probe
        ramp = [{"v_cmd": c, "kg": 10.0, "vx_mean": v} for c, v in ((5.5, 5.2), (6.0, 5.1), (6.5, 4.4))]
        step = [{"v_cmd": 6.5, "kg": 10.0, "vx_mean": 3.9}, {"v_cmd": 7.0, "kg": 10.0, "error": "fell"}]
        s = gap_probe.summarize(ramp, step)
        self.assertAlmostEqual(s["best"][10.0], 5.2)
        self.assertAlmostEqual(s["min_retained"], 3.9 / 5.2)
        self.assertEqual(s["falls"], 1)


class TestPlanB(unittest.TestCase):
    """wheel34 plan B: per-leg thigh drive (rear x2), knee-wall penalty, sweep-match reward."""

    def test_values(self):
        import torch
        w0, k0 = C.XT_ZERO_SPEED, C.KNEE_NO_LOAD_SPEED
        dq = torch.tensor([[0.2 * w0, 0.2 * w0, 0.4 * w0, 0.4 * w0]])
        self.assertAlmostEqual(float(s6.thigh_legs_value(dq, 0.45, torch.tensor([1., 1., 2., 2.]))), (0.4 + 1.6) / 6, places=5)
        self.assertAlmostEqual(float(s6.thigh_legs_value(dq * 3, 0.45, torch.ones(4))), 0.45, places=5)   # capped
        dc = torch.tensor([[0.5 * k0, 0.95 * k0, 1.15 * k0, -1.2 * k0]])
        self.assertAlmostEqual(float(s6.knee_wall_value(dc, 0.9)), 0.05 + 0.25 + 0.30, places=5)
        om = torch.tensor([[30.0, 30.0, 30.0, 30.0]])
        g = torch.tensor([[True, False, True, False]])
        hub = torch.tensor([[30.0 * 0.086, 9.0, 30.0 * 0.086 + 0.5, 9.0]])
        v = float(s6.sweep_match_value(hub, om, g, 0.086, 0.5))
        self.assertAlmostEqual(v, (1.0 + math.exp(-1.0)) / 2, places=5)
        self.assertEqual(float(s6.sweep_match_value(hub, om, torch.zeros(1, 4, dtype=torch.bool), 0.086, 0.5)), 0.0)

    def test_configs_and_env(self):
        from tests.test_speed6 import build
        a = yaml.safe_load(open(REPO / "configs/branches/speed6_wheel34A.yaml"))
        for v, extra in (("B1", {"thigh_legs", "knee_wall"}), ("B2", {"thigh_legs", "knee_wall", "sweep_match"})):
            b = yaml.safe_load(open(REPO / f"configs/branches/speed6_wheel34{v}.yaml"))
            self.assertEqual(set(b["speed6"]) - set(a["speed6"]), extra)
            for k in extra:
                b["speed6"].pop(k)
            self.assertEqual(a, b)
        e = build(REPO / "configs/branches/speed6_wheel34B2.yaml")
        R = e.rewards
        self.assertEqual(R["thigh_drive"].func, s6.impact_speed_relax)          # wrapped, inner = per-leg term
        self.assertIs(R["thigh_drive"].params["inner"], s6.thigh_drive_legs)
        self.assertLess(R["knee_wall"].weight, 0)
        self.assertGreater(R["sweep_match"].weight, 0)
        self.assertNotIn("sweep_match", build(REPO / "configs/branches/speed6_wheel34B1.yaml").rewards)
